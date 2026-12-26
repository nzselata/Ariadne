"""What is each pair of a set's spells worth together, beyond each alone, in our own games -- the table the builder's
shape pass and the drafter's synergy feature read?

Builds on: tools/pair_drawn_value (each measured pair's bonus, both drawn by game turn T beyond each alone, within deck,
with its null and both halves) and mtg_embed/script_features (the card vector's script labels, the features every net
reads). Nothing else values card pairs.

One pair's measured bonus is mostly noise, so the table pools them through the cards' script labels: a pair's features
are its label matches (one card has label l1, the other l2, unordered), and a ridge fit of the measured bonuses on them,
weighted by each estimate's noise, predicts every pair of the set -- also pairs our decks never played together.
  CALIBRATION  per card, the fit without that card's measured pairs predicts them (PairModel.heldout_by_card); the
               slope of their bonus on that prediction, over every card, is how much of a prediction is real for a
               card the fit has not seen -- the case the label part exists for. (A deck-half split is reported beside
               it but cannot calibrate: a label weight borrowed from one card's real effect replicates across halves.) The table
               uses prediction x slope. The ridge is a fixed setting, not tuned per run: one global slope divides every
               label pair alike, so the ridge does the per-weight shrinking (a weakly supported label pair is shrunk
               hard, a well-supported one kept) and the ridge's default is where that slope sits near 1. Too weak a
               ridge and the slope must scale every pair down, a real effect with it (the planted check shows it).
  SHRINKAGE    a measured pair adds its own residual from the calibrated prediction, shrunk by its noise (two-group
               prior, spike_slab) and scaled by how much of it the other half of the decks sees (own_heldout).
  CENTRED      on the average pair of the table: two cards drawn together are slightly sub-additive on average, and the
               builder trades a pair against an average deck-mate, never against nothing.
  CURVE-FREE   the fit carries four mana-cost terms (same cost, cost gap 1, both cost <= 2, both cost >= 4), unpenalised
               and never published: two cards that crowd the same turns draw-for-draw are a curve effect, and the
               builder's goldfish already prices castability, so counting it here too would count it twice. Calibration
               tests the label part on the held-out half less the cost part; a measured pair's own residual is taken
               after both; a rare pair's own measurement loses its cost part. "Both creatures" stays synergy (user).
*** RARES AND MYTHICS COME IN ON EVIDENCE ONLY. *** The label model and its calibration are fitted on commons and
uncommons: a rare is in few decks, and its label matches would mostly carry noise into every pair it touches. A pair
with a rare or mythic in it starts at the average pair (no label prediction) and gets its own measured term under
the same prior and calibration as every measured pair, so it enters the table as our games give it evidence and not
before; an unmeasured one stays at the average pair, plus the tribal term below.
  TRIBAL       one weight, fitted on every measured pair (rares included) and published to every pair where one card
               cares about a creature type the other has (tribes(): read from Forge's scripts): a rare lord gets it
               with partners never measured beside it (user). Unpenalised, and kept only when it clears noise
               and both halves of the decks agree in sign.

UNITS. adj_pp is the pair's bonus in pp of win rate when both are drawn by game turn T. The builder adds it to wwd:
build_wwd = kappa * adj_pp / pp_per_wwd, where kappa = P(both drawn by T) / P(one drawn by T) = (n_T - 1) / 39 for a
40-card deck (n_T the cards seen by T, from the play/draw: 7 plus each own draw step), and pp_per_wwd is the slope of
each card's own within-deck value by T on the served wwd. The drafter's feature reads adj_pp with the rates file.

RATES (the drafter's feature): per card and main colour pair, the share of our decks of those colours that play it,
and per card the builder's play rate when it is in the pool castable in the deck's main colours.

PLANTED CHECK (--plant P): P pp is added to the result of every game where both cards of the pairs matching one label
pair are drawn by T; the measured pairs are refitted and the whole table rebuilt. The planted pairs' adj_pp must rise
by about P (the report gives the recovery, raw and calibrated).

COLOUR ROWS (--pair-colours): a pair's own term is measured again inside each deck colour pair (tools/pair_drawn_value's
cells) and calibrated by its own held-out slope (colour_own); pair_colours.tsv holds, per measured cell, the pair's
label + tribal part plus that cell's own term, which the builder and drafter read for decks of those colours in place
of the pair's row. A cell the games have not measured keeps the pair's row.

Writes into --out: pair_values.tsv (card_a, card_b, adj_pp, build_wwd; header first, flushed per line), pair_colours.tsv
(card_a, card_b, colours, adj_pp, build_wwd: with --pair-colours), pair_rates.tsv,
pair_values.json (every setting and fitted constant) and pair_values.log.

    .venv/Scripts/python.exe -m tools.pair_values --pairs data/az/fdncol/pair_drawn_value_t6.tsv \\
        --drawn "data/az/fdncol/drawn_k0[0-5].npz" --pools "data/az/fdncol/k0[0-5]/FDN/dump/*.deck.txt" \\
        --values data/az/stacks/421b31859e9f6679/build_values.tsv --edition Foundations --out data/az/fdncol/pairs
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.pair_drawn_value import (BASICS, CELL_COLUMNS, COLUMNS, Demeaned, Log, drawn_paths, fit_pairs,  # noqa: E402
                                    land_counts, lands_of, load, main_colours, read_since, since_arg)
from tools.card_play_rates import card_colours  # noqa: E402

COLS = "WUBRG"


def rarity_of(edition: str) -> dict[str, str]:
    from mtg_deckbuild.draft_sim import parse_edition_by_rarity
    from tools.forge_paths import editions_dir
    by = parse_edition_by_rarity(editions_dir() / f"{edition}.txt")
    return {n.lower(): r for r, ns in by.items() for n in ns}


def label_matrix(names: list[str]):
    """(cards, labels) bool over the script labels of the card vector (mtg_embed/script_features)."""
    from mtg_embed.script_features import ScriptFeatureTable
    T = ScriptFeatureTable()
    return np.array([T.vector(n)[:T._n_set] > 0 for n in names], np.float32), T.column_labels()[:T._n_set]


def tribes(names: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(cards x types) each card's creature types, (cards x types) the creature types it CARES ABOUT, and the types: every
    creature type at least 3 of these cards have. The script labels carry no creature types, so without this the label
    model cannot see a tribe.
    *** CARING IS READ FROM FORGE'S SCRIPT, NOT THE RULES TEXT. *** A card cares about type X when its script's deck
    hints name it (DeckHints / DeckNeeds Type$X) or one of its card filters asks for X among cards you control
    (Count$Valid Elf.YouCtrl, IsPresent$ Card.YouCtrl+Other+Elf, ValidTgts$ Vampire.YouCtrl). Reading the English
    text took "non-Hydra" (Wildwood Scourge), "can't be blocked by Walls" (Juggernaut), a card's own types ("if it
    wasn't a Demon", "becomes a Human Faerie") and the tokens a card makes (Cat Collector, Goblin Negotiation) for
    caring; a filter on the card itself (Self) or excluding X (nonX) never counts."""
    import re
    from mtg_deckbuild.card_features import DEFAULT_CARDSFOLDER_ZIP, _iter_card_scripts
    cat = {e["name"].lower(): e.get("segment", "") for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8"))
           if isinstance(e, dict) and e.get("name")}
    from tools.cluster_archetypes import COST_FIELD
    own = []
    for n in names:
        f = [x.strip() for x in cat.get(n, "").split("|")]
        if f and COST_FIELD.match(f[0]):
            f = f[1:]
        typeline = f[0] if f else ""
        parts = re.split(r"\s+[^\x00-\x7f]+\s+|\s+-+\s+", typeline, maxsplit=1)
        own.append(set(parts[1].split()) if len(parts) > 1 and "Creature" in parts[0] else set())
    count = {}
    for s in own:
        for x in s:
            count[x] = count.get(x, 0) + 1
    types = sorted(x for x, c in count.items() if c >= 3)
    T = np.array([[x in s for x in types] for s in own], bool)
    want = {n: i for i, n in enumerate(names)}
    tset = set(types)
    cares = [set() for _ in names]
    found = set()
    skip = re.compile(r"(Description|Prompt|^Types|AddType|RemoveCreatureTypes|^Oracle|^Name|^ManaCost|^PT)$")
    for text in _iter_card_scripts(DEFAULT_CARDSFOLDER_ZIP):
        m = re.search(r"^Name:(.*)$", text, re.M)
        i = want.get(m.group(1).strip().lower()) if m else None
        if i is None or i in found:
            continue
        found.add(i)
        for line in text.splitlines():
            if line.startswith(("DeckHints:", "DeckNeeds:")):
                for v in re.findall(r"Type\$([A-Za-z|,]+)", line):
                    cares[i] |= set(re.split(r"[|,]", v)) & tset
                continue
            if line.startswith(("Oracle:", "Name:", "Types:", "ManaCost:", "PT:", "DeckHas:")):
                continue
            body = line.split(":", 1)[1] if re.match(r"^[A-Za-z]+:", line) else line
            for seg in body.split("|"):
                kv = seg.split("$", 1)
                if len(kv) != 2 or skip.search(kv[0].strip()):
                    continue
                for alt in re.split(r"[\s,]+", kv[1]):
                    props = re.split(r"[.+]", alt)
                    if "Self" in props or not ({"YouCtrl", "YouOwn"} & set(props)):
                        continue
                    cares[i] |= set(props) & tset
    missing = [n for n, i in want.items() if i not in found]
    if missing:
        raise SystemExit("tribes: no Forge script for %d cards (%s): their tribes cannot be read" % (
            len(missing), ", ".join(missing[:5])))
    Rf = np.array([[x in c for x in types] for c in cares], bool)
    return T, Rf, types


class PairFeatures:
    """An intercept and the unordered label matches of a card pair, over the label pairs seen in >= `support` measured
    pairs."""

    def __init__(self, C: np.ndarray, A: np.ndarray, B: np.ndarray, support: int):
        live = C[np.unique(np.concatenate([A, B]))].sum(0) >= 3
        self.live = np.nonzero(live)[0]
        self.C = C[:, live]
        Ca, Cb = sp.csr_matrix(self.C[A]), sp.csr_matrix(self.C[B])
        s = (Ca.T @ Cb + Cb.T @ Ca).toarray()
        s = np.triu(s + s.T - np.diag(np.diag(s)))
        self.li, self.lj = np.nonzero(s >= support)

    def __call__(self, A: np.ndarray, B: np.ndarray) -> sp.csr_matrix:
        Xa, Xb = sp.csr_matrix(self.C[A]), sp.csr_matrix(self.C[B])
        F = (Xa[:, self.li].multiply(Xb[:, self.lj]) + Xa[:, self.lj].multiply(Xb[:, self.li])).tocsr()
        F.data = np.minimum(F.data, 1)
        return sp.hstack([np.ones((len(A), 1)), F]).tocsr()


def tribal(T: np.ndarray, Rf: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """1 where one card of the pair cares about a creature type the other has (tribes()). One column for every tribe of
    the set, because no single tribe has the pairs to be learned alone."""
    return (((Rf[A] & T[B]).any(1)) | ((Rf[B] & T[A]).any(1))).astype(float)


def spike_slab(r: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """*** MOST PAIRS HAVE NO SYNERGY; A FEW HAVE A LOT. *** The residual r (noise s) of a measured pair is drawn from
    "nothing" (N(0, s^2)) with probability 1 - p, or from a real effect N(0, tau^2) seen through the noise
    (N(0, s^2 + tau^2)) with probability p; (p, tau^2) maximise the likelihood of every measured residual. One normal
    spread for every pair, the alternative, both keeps lucky thin pairs (z ~ 3 on a few decks, which do not replicate)
    and crushes real large ones (Elvish Archdruid with Llanowar Elves, which do)."""
    ok = np.isfinite(r) & np.isfinite(s) & (s > 0)
    r, s2 = r[ok], s[ok] ** 2
    best = (-np.inf, 0.0, 0.0)
    for tau in np.geomspace(0.5, 40.0, 60):
        l0 = -0.5 * (np.log(2 * np.pi * s2) + r * r / s2)
        l1 = -0.5 * (np.log(2 * np.pi * (s2 + tau * tau)) + r * r / (s2 + tau * tau))
        for p in np.linspace(0.005, 0.995, 199):
            ll = float(np.logaddexp(np.log(1 - p) + l0, np.log(p) + l1).sum())
            if ll > best[0]:
                best = (ll, p, tau * tau)
    return best[1], best[2]


def slab_mean(r, s, mix) -> np.ndarray:
    """The posterior mean of a pair's real effect under spike_slab's prior: P(real | r) * tau^2 / (tau^2 + s^2) * r."""
    p, tau2 = mix
    r, s2 = np.asarray(r, float), np.asarray(s, float) ** 2
    l0 = np.log(1 - p) - 0.5 * (np.log(s2) + r * r / s2)
    l1 = np.log(p) - 0.5 * (np.log(s2 + tau2) + r * r / (s2 + tau2))
    post = 1.0 / (1.0 + np.exp(l0 - l1))
    return post * tau2 / (tau2 + s2) * r


TRIBE_Z = 2.0
CURVE_TERMS = ["same cost", "cost gap 1", "both cost <= 2", "both cost >= 4"]


def curve_terms(mv: np.ndarray, A: np.ndarray, B: np.ndarray) -> sp.csr_matrix:
    """The pair's mana-cost relation (CURVE_TERMS), from each card's printed mana value (X as 0)."""
    ma, mb = mv[A], mv[B]
    return sp.csr_matrix(np.column_stack([ma == mb, np.abs(ma - mb) == 1, (ma <= 2) & (mb <= 2),
                                          (ma >= 4) & (mb >= 4)]).astype(float))


def mana_values(names: list[str]) -> np.ndarray:
    import re
    cat = {e["name"].lower(): e.get("segment", "") for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8"))
           if isinstance(e, dict) and e.get("name")}
    from tools.cluster_archetypes import COST_FIELD
    out = []
    for n in names:
        f = [x.strip() for x in cat.get(n, "").split("|")]
        c = f[0] if f and COST_FIELD.match(f[0]) else ""
        out.append(sum(int(x) if x.isdigit() else (0 if x == "X" else 1) for x in re.findall(r"\{([^}]*)\}", c)))
    return np.array(out)


def ridge(X: sp.csr_matrix, e: np.ndarray, s: np.ndarray, lam: float, free: int = 0) -> np.ndarray:
    """Noise-weighted ridge; the intercept and the last `free` columns (the curve terms) are not penalised."""
    ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
    w = 1 / s[ok] ** 2; Xo = X[ok]
    A = (Xo.T @ sp.diags(w) @ Xo).toarray() + ridge_penalty(X.shape[1], lam, free)
    rhs = Xo.T @ (w * e[ok])
    # *** AN UNPENALISED COLUMN WITH NO ROW IS LEFT OUT, AT WEIGHT 0. *** A small set's half can hold no pair with a rare
    # or no tribal pair at all; that free column is then all zero, unpenalised, and makes the system singular. Every
    # column with support solves exactly as before.
    live = np.flatnonzero(np.abs(Xo).sum(axis=0).A1 > 0) if free else None
    if live is None or len(live) == X.shape[1]:
        return np.linalg.solve(A, rhs)
    pen = np.diag(ridge_penalty(X.shape[1], lam, free))
    keep = np.flatnonzero((np.abs(Xo).sum(axis=0).A1 > 0) | (pen > 0) | (np.arange(X.shape[1]) == 0))
    b = np.zeros(X.shape[1])
    b[keep] = np.linalg.solve(A[np.ix_(keep, keep)], rhs[keep])
    return b


def ridge_penalty(n: int, lam: float, free: int) -> np.ndarray:
    P = lam * np.eye(n); P[0, 0] = 0
    for k in range(free):
        P[-1 - k, -1 - k] = 0
    return P


def heldout_slope(pred: np.ndarray, e: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(e) & np.isfinite(s) & (s > 0) & np.isfinite(pred)
    w = 1 / s[ok] ** 2
    pc = pred[ok] - np.average(pred[ok], weights=w); ec = e[ok] - np.average(e[ok], weights=w)
    den = np.sum(w * pc * pc)
    b = np.sum(w * pc * ec) / den
    return b, math.sqrt(np.sum((w * pc) ** 2 * (ec - b * pc) ** 2)) / den


class PairModel:
    """*** ONE MODEL FOR THE FULL FIT, THE HALVES AND THE PLANTED CHECK. *** One noise-weighted ridge over every measured
    pair (ca, cb: indices into the set's spells, commons/uncommons first), columns X = [intercept; the label matches
    (commons/uncommons pairs only, 0 for a pair with a rare); then unpenalised: the curve terms, a has-a-rare level and
    tribal]. The tribal column is one weight pooled over every tribe, unpenalised (the label ridge, sized for thousands
    of columns, shrank it to nothing) and judged by its own standard error and each half's fit (tribal_weight).
    Published: the label part x cal (a pair with a rare takes the table's average label part), the tribal part
    x cal_tribe, and each measured pair's own residual under the two-group prior (spike_slab) x cal_own. The curve
    terms and the rare level are fitted and left out. cal and cal_tribe are set once heldout() has measured them."""
    NFREE = len(CURVE_TERMS) + 2

    def __init__(self, X, nl, cu_row, ca, cb, F_tab, tri_tab, AI, BI, tab_cu, n, lam):
        self.X, self.nl, self.cu_row, self.ca, self.cb = X, nl, cu_row, ca, cb
        self.F_tab, self.tri_tab, self.AI, self.BI, self.tab_cu, self.n, self.lam = F_tab, tri_tab, AI, BI, tab_cu, n, lam
        self.tri_col = X[:, -1].toarray().ravel()
        self.cal, self.cal_tribe = None, None

    def fit(self, e, s) -> np.ndarray:
        return ridge(self.X, e, s, self.lam, self.NFREE)

    def parts(self, b):
        """Per measured pair, uncalibrated: (label part, tribal part, the rest: intercept, curve terms, rare level)."""
        lab = self.X[:, 1:self.nl] @ b[1:self.nl]
        tri = self.tri_col * b[-1]
        return lab, tri, self.X @ b - lab - tri

    def predict(self, b) -> np.ndarray:
        lab, tri, rest = self.parts(b)
        return rest + self.cal * lab + self.cal_tribe * tri

    def heldout(self, R, prefix: str = ""):
        """*** HOW MUCH OF THE LABEL PART IS REAL? *** Fit on one half of the decks; the slope of the other half's bonus,
        less the fit's other parts, on the label part (commons/uncommons pairs), both directions. With prefix "null_",
        the same on the within-deck null."""
        out = []
        for hf, ht in ((0, 1), (1, 0)):
            b = self.fit(R["%shalf%d_pp" % (prefix, hf)], R["%shalf%d_se" % (prefix, hf)])
            lab, tri, rest = self.parts(b)
            et, st = R["%shalf%d_pp" % (prefix, ht)], R["%shalf%d_se" % (prefix, ht)]
            c = self.cu_row
            out.append(heldout_slope(lab[c], (et - rest - tri)[c], st[c]))
        return out

    def heldout_by_card(self, e, s, ncu: int) -> tuple[float, float]:
        """*** HOW MUCH OF THE LABEL PART IS REAL FOR A CARD THE FIT HAS NOT SEEN? *** The label part exists to value pairs
        a card has little evidence for, so it is tested that way: per common/uncommon card, the fit without any of that
        card's measured pairs predicts them, and the slope of their bonus (less the fit's other parts) on that label
        part, over every card, is the calibration. A deck-half split cannot see a label weight borrowed from one card's
        real effect -- the card's pairs are in both halves, so the borrowed weight replicates there -- while leaving
        the card out leaves its weight unborrowed (Eaten Alive's sacrifice credit spread to every exile spell).
        Exact, not approximate: the full system is inverted once and each card's rows are removed by a Woodbury update."""
        ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
        w = np.where(ok, 1 / np.where(ok, s, 1.0) ** 2, 0.0)
        X = self.X.tocsr()
        A = (X.T @ sp.diags(w) @ X).toarray() + ridge_penalty(X.shape[1], self.lam, self.NFREE)
        Ainv = np.linalg.inv(A)
        rhs = X.T @ (w * np.where(ok, e, 0.0))
        b_all = Ainv @ rhs
        preds, targs, ses = [], [], []
        for c in range(ncu):
            rows = np.flatnonzero(ok & self.cu_row & ((self.ca == c) | (self.cb == c)))
            if len(rows) == 0:
                continue
            U = X[rows].toarray().T                     # columns x k
            wc = w[rows]
            AU = Ainv @ U
            # (A - U Wc U')^-1 = Ainv + AU (Wc^-1 - U' AU)^-1 AU'
            M = np.diag(1.0 / wc) - U.T @ AU
            rc = rhs - U @ (wc * e[rows])
            b_c = Ainv @ rc + AU @ np.linalg.solve(M, AU.T @ rc)
            lab = X[rows][:, 1:self.nl] @ b_c[1:self.nl]
            tri = self.tri_col[rows] * b_c[-1]
            rest = X[rows] @ b_c - lab - tri
            preds.append(lab); targs.append(e[rows] - rest - tri); ses.append(s[rows])
        if not preds:
            raise SystemExit("leave-one-card-out: no common/uncommon card has a measured pair")
        return heldout_slope(np.concatenate(preds), np.concatenate(targs), np.concatenate(ses))

    def tribal_weight(self, e, s) -> tuple[float, float]:
        """The tribal weight (pp when one card of a pair drawn together cares about the other's creature type) and its
        standard error, from the fit's normal equations. A held-out slope on one constant-times-indicator prediction is
        a ratio of two small numbers, so the halves are compared by their weights instead."""
        ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
        w = 1 / s[ok] ** 2
        Xo = self.X[ok]
        A = (Xo.T @ sp.diags(w) @ Xo).toarray() + ridge_penalty(self.X.shape[1], self.lam, self.NFREE)
        rhs = Xo.T @ (w * e[ok])
        # an unpenalised column with no row (ridge's rule) is left out; a tribal column with none has no weight to give
        pen = np.diag(ridge_penalty(self.X.shape[1], self.lam, self.NFREE))
        keep = np.flatnonzero((np.abs(Xo).sum(axis=0).A1 > 0) | (pen > 0) | (np.arange(self.X.shape[1]) == 0))
        if len(keep) == self.X.shape[1]:
            b = np.linalg.solve(A, rhs)
            return float(b[-1]), float(math.sqrt(np.linalg.inv(A)[-1, -1]))
        if keep[-1] != self.X.shape[1] - 1:
            return 0.0, float("nan")
        Ak = A[np.ix_(keep, keep)]
        b = np.linalg.solve(Ak, rhs[keep])
        return float(b[-1]), float(math.sqrt(np.linalg.inv(Ak)[-1, -1]))

    def table(self, e, s, cal_own, parts: dict | None = None):
        """adj_pp for every pair (AI, BI) of the set's spells, centred on the commons/uncommons pairs' mean; with the
        prior (p, tau2) and the fitted weights. parts, when given, receives the label + tribal part per table pair
        ("base"), the centre subtracted, and the prediction per measured pair ("pred"): what a colour row builds on."""
        b = self.fit(e, s)
        pred = self.predict(b)
        resid = e - pred
        ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
        mix = spike_slab(resid, s)
        lab_t = self.F_tab[:, 1:] @ b[1:self.nl]
        adj = np.full(len(self.AI), self.cal * float(lab_t.mean()))
        adj[self.tab_cu] = self.cal * lab_t
        adj += self.cal_tribe * b[-1] * self.tri_tab
        base = adj.copy()
        # each measured pair's own term, into its table row (the table holds each unordered pair once, AI < BI)
        key = np.minimum(self.ca, self.cb) * self.n + np.maximum(self.ca, self.cb)
        pos = {int(x): t for t, x in enumerate(self.AI * self.n + self.BI)}
        for kk, r_, s_ in zip(key[ok], resid[ok], s[ok]):
            adj[pos[int(kk)]] += cal_own * float(slab_mean(r_, s_, mix))
        centre = float(adj[self.tab_cu].mean())
        if parts is not None:
            parts.update(base=base, centre=centre, pred=pred, pos=pos)
        return adj - centre, mix, b

    def own_heldout(self, R) -> dict:
        """*** DOES A PAIR'S OWN TERM REPLICATE? *** Fit the label, tribal and curve parts and the prior on one half of
        the decks; the slope of the other half's residual (after that half-fit's prediction) on the fit half's own term,
        both directions: about 1 when the own term is what the other half sees, 0 when it is noise. For the two-group
        prior and, beside it, the single-spread shrinkage it replaced."""
        out = {"two_group": [], "single_spread": []}
        for h_fit, h_test in ((0, 1), (1, 0)):
            e, s = R["half%d_pp" % h_fit], R["half%d_se" % h_fit]
            pr = self.predict(self.fit(e, s))
            ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
            r = e - pr
            mix = spike_slab(r, s)
            tau2 = max(0.0, float(np.mean(r[ok] ** 2) - np.mean(s[ok] ** 2)))
            two = np.full(len(r), np.nan); two[ok] = slab_mean(r[ok], s[ok], mix)
            one = np.full(len(r), np.nan); one[ok] = tau2 / (tau2 + s[ok] ** 2) * r[ok]
            rt = R["half%d_pp" % h_test] - pr
            for k, own in (("two_group", two), ("single_spread", one)):
                out[k].append(heldout_slope(own, rt, R["half%d_se" % h_test]))
        return out


def colour_own(model: "PairModel", R: dict, cells: dict, row_of: np.ndarray) -> dict:
    """*** A PAIR'S OWN TERM IN THE DECK'S COLOURS. *** Per (pair, colour pair) cell measured by tools/pair_drawn_value:
    the cell's residual from its pair's label + tribal + curve prediction, at its posterior mean under a two-group prior
    fitted on every cell (spike_slab), scaled by its held-out slope: fit the model and the prior on one half of the
    decks, the slope of the other half's cell residual on it, both directions, clipped to [0, 1]. row_of: each cell's
    measured-pair row. Returns the calibration, the slopes, the prior and the posterior per cell (uncalibrated)."""
    slopes = []
    for hf, ht in ((0, 1), (1, 0)):
        pr = model.predict(model.fit(R["half%d_pp" % hf], R["half%d_se" % hf]))[row_of]
        e, s = cells["half%d_pp" % hf], cells["half%d_se" % hf]
        ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
        r = e - pr
        mix = spike_slab(r[ok], s[ok])
        own = np.full(len(r), np.nan); own[ok] = slab_mean(r[ok], s[ok], mix)
        slopes.append(heldout_slope(own, cells["half%d_pp" % ht] - pr, cells["half%d_se" % ht]))
    cal = float(min(1.0, max(0.0, np.mean([x[0] for x in slopes]))))
    return {"calibration": cal, "slopes": slopes}


def explain(cards: list[str], log, model: "PairModel", beta: np.ndarray, nl: int, feats: PairFeatures,
            label_names: list[str], names_all: list[str], adj: np.ndarray, parts: dict) -> None:
    """--explain: per named card, its biggest pairs with the label part (calibrated), the tribal part and the own measured
    term, and the label-pair weights behind each pair's label part. A diagnostic: nothing reads it."""
    w = model.cal * beta[1:nl]
    lab = [label_names[i] for i in feats.live]
    pairs = sorted(zip(w, feats.li, feats.lj), key=lambda x: -abs(x[0]))
    log("label-pair weights (calibrated pp), the largest: " + "; ".join(
        "%s x %s %+.2f" % (lab[i], lab[j], x) for x, i, j in pairs[:15]))
    ni = {n: k for k, n in enumerate(names_all)}
    rows = {}
    for t, (x, y) in enumerate(zip(model.AI, model.BI)):
        rows.setdefault(int(x), []).append(t)
        rows.setdefault(int(y), []).append(t)
    for card in cards:
        if card not in ni:
            log(f"explain {card}: not one of the set's spells")
            continue
        c = ni[card]
        mine = np.nonzero(feats.C[c])[0] if c < feats.C.shape[0] else []
        log(f"explain {card}: labels {[lab[i] for i in mine]}")
        ts = sorted(rows.get(c, []), key=lambda t: -adj[t])
        for t in ts[:10] + ts[-5:]:
            o = int(model.BI[t]) if int(model.AI[t]) == c else int(model.AI[t])
            base = parts["base"][t]
            used = []
            if c < feats.C.shape[0] and o < feats.C.shape[0]:
                for x, i, j in zip(w, feats.li, feats.lj):
                    if (feats.C[c, i] and feats.C[o, j]) or (feats.C[c, j] and feats.C[o, i]):
                        used.append((x, lab[i], lab[j]))
            used.sort(key=lambda u: -abs(u[0]))
            log("  %-28s adj %+.2f = label+tribal %+.2f, own %+.2f, minus centre %.2f | %s" % (
                names_all[o], adj[t], base, adj[t] + parts["centre"] - base, parts["centre"],
                ", ".join("%s x %s %+.2f" % (u[1], u[2], u[0]) for u in used[:4])))


def keep_chunk(chunk: Path, out: Path, land_facts: Path) -> Path:
    """One loop draft chunk's games, kept where the generation cleanup does not reach, as the drawn table the pair fit
    reads (tools/drawn_sets' draw-log form) plus its decks and pools: <out>/decks/pod<P>s<S>.dck (the draw log's deck
    names), <out>/dump (the pools, for the rates), <out>/games.tsv and <out>/draw_log.tsv, and <out>.npz. BASE games
    only: a rollout replay plays a deliberately changed deck the dump does not hold. Kept as it is when <out>.npz exists."""
    from tools.drawn_sets import from_draw_logs
    from tools.limited_decklist import read_dump_deck
    import shutil
    npz = out.with_suffix(".npz")
    if npz.exists():
        return npz
    (out / "decks").mkdir(parents=True, exist_ok=True)
    (out / "dump").mkdir(exist_ok=True)
    for p in sorted((chunk / "dump").glob("pod*_seat*.deck.txt")):
        d = read_dump_deck(p)
        body = "\n".join("%d %s" % (n, c) for n, c in d["cards"])
        (out / "decks" / ("pod%ds%d.dck" % (d["pod"], d["seat"]))).write_text(
            "[metadata]\nName=pod%ds%d\n[Main]\n%s\n" % (d["pod"], d["seat"], body), encoding="utf-8")
        shutil.copyfile(p, out / "dump" / p.name)
    rows = 0
    with open(out / "games.tsv", "w", encoding="utf-8") as f:
        f.write("label\tdecks\tturns\n")
        for r in csv.DictReader(open(chunk / "deviations.tsv.games.tsv", encoding="utf-8"), delimiter="\t"):
            if r["phase"] != "base":
                continue
            m = re.match(r"pod(\d+) seats (\d+),(\d+)$", r["decks"].strip())
            if not m:
                raise SystemExit(f"{chunk}: a base game's decks read '{r['decks']}', not 'pod<P> seats <A>,<B>'")
            pod = m.group(1)
            decks = ";".join(str(out / "decks" / f"pod{pod}s{s}.dck") for s in (m.group(2), m.group(3)))
            f.write(f"{r['label']}\t{decks}\t{r['turns']}\n")
            rows += 1
    shutil.copyfile(chunk / "draw_log.tsv", out / "draw_log.tsv")
    from_draw_logs([out], npz, land_facts, 4, False)
    return npz


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, required=True, help="tools/pair_drawn_value's .tsv (with its halves)")
    ap.add_argument("--drawn", required=True, nargs="+", help="globs of the drawn_sets tables the pairs were measured on")
    ap.add_argument("--decks", type=Path, nargs="+", default=[ROOT / "data" / "az" / "limited"],
                    help="roots holding each chunk's decks (<root>/<chunk>/decks/<deck>.dck)")
    ap.add_argument("--pools", required=True, nargs="+",
                    help="globs of deck dumps carrying their POOL (DraftPlay's *.deck.txt), for the RATES: the current "
                         "drafter's and builder's decks, since the rates say what a typical deck of ours holds now")
    ap.add_argument("--pair-colours", type=Path, default=None,
                    help="tools/pair_drawn_value's <out>.colours.tsv: each pair inside each deck colour pair; writes "
                         "pair_colours.tsv, the own terms keyed by colour pair")
    ap.add_argument("--previous", type=Path, default=None, help="the table this one replaces: how far it moved")
    ap.add_argument("--values", type=Path, required=True, help="the served wwd table (build_values.tsv)")
    ap.add_argument("--edition", required=True, help="Forge edition file name, for rarity (Foundations)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--turn", type=int, default=12, help="the game turn the pairs were measured by")
    ap.add_argument("--ridge", type=float, default=30.0)
    ap.add_argument("--support", type=int, default=15, help="label pairs seen in at least this many measured pairs")
    ap.add_argument("--plant", type=float, default=0.0, help="planted check: pp added to one label pair's games")
    ap.add_argument("--explain", action="append", default=[],
                    help="a card (lower case): log its biggest pairs split into label, tribal and own parts, and the "
                         "label-pair weights behind them; the table is unchanged (repeatable)")
    ap.add_argument("--threads", type=int, default=8, help="the planted check's pairs fitted at once (pair_drawn_value)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--since", type=Path, default=None,
                    help="the --since the pairs were measured with (pair_drawn_value.read_since): the planted check "
                         "refits the same pairs on the same games")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = Log(a.out / "pair_values.log")
    settings = {k: str(v) for k, v in vars(a).items()}
    log("pair_values: " + json.dumps(settings))
    t0 = time.time()
    rar = rarity_of(a.edition)
    rows = list(csv.DictReader(open(a.pairs, encoding="utf8"), delimiter="\t"))
    assert rows and list(rows[0].keys()) == COLUMNS, "not a pair_drawn_value table with halves"
    # the set's spells, commons/uncommons first (the label model's cards), then rares/mythics: every pair gets a row
    set_cu = sorted(n for n, r in rar.items() if r in ("C", "U") and n not in BASICS)
    names = [n for n, l in zip(set_cu, lands_of(set_cu)) if not l]
    set_rm = sorted(n for n, r in rar.items() if r in ("R", "M") and n not in BASICS)
    rm = [n for n, l in zip(set_rm, lands_of(set_rm)) if not l]
    names_all = names + rm
    ncu = len(names)
    ni = {n: i for i, n in enumerate(names_all)}
    rows = [r for r in rows if r["card_a"] in ni and r["card_b"] in ni]
    R = {c: np.array([float(r[c]) for r in rows]) for c in COLUMNS[4:]}
    ca = np.array([ni[r["card_a"]] for r in rows]); cb = np.array([ni[r["card_b"]] for r in rows])
    cu_row = (ca < ncu) & (cb < ncu)
    log("spells of %s: %d commons/uncommons, %d rares/mythics; measured pairs: %d among commons/uncommons, %d with a "
        "rare" % (a.edition, ncu, len(rm), int(cu_row.sum()), int((~cu_row).sum())))
    C, label_names = label_matrix(names)
    Tt, Rt, tribe_types = tribes(names_all)
    feats = PairFeatures(C, ca[cu_row], cb[cu_row], a.support)
    tri_m = tribal(Tt, Rt, ca, cb)
    log("tribes: %d creature types held by >= 3 spells; %d spells care about one (their Forge script asks for it); %d measured pairs where one cares about the other's type (%d with a rare)" % (
            len(tribe_types), int(Rt.any(1).sum()), int(tri_m.sum()), int(tri_m[~cu_row].sum())))
    log("label pairs with >= %d measured pairs: %d (ridge %g)" % (a.support, len(feats.li), a.ridge))
    mv = mana_values(names_all)
    K_all = curve_terms(mv, ca, cb)
    F_m = feats(ca[cu_row], cb[cu_row])
    nl = F_m.shape[1]
    cu_idx = np.nonzero(cu_row)[0]
    P = sp.csr_matrix((np.ones(len(cu_idx)), (cu_idx, np.arange(len(cu_idx)))), shape=(len(ca), len(cu_idx)))
    X = sp.hstack([sp.csr_matrix(np.ones((len(ca), 1))), P @ F_m[:, 1:], K_all,
                   sp.csr_matrix((~cu_row).astype(float)[:, None]), sp.csr_matrix(tri_m[:, None])]).tocsr()
    AI, BI = np.triu_indices(len(names_all), 1)
    tab_cu = (AI < ncu) & (BI < ncu)
    model = PairModel(X, nl, cu_row, ca, cb, feats(AI[tab_cu], BI[tab_cu]), tribal(Tt, Rt, AI, BI), AI, BI, tab_cu,
                      len(names_all), a.ridge)
    # calibration: fit on one half's bonuses, slope of the other half's on each part
    slopes = model.heldout(R)
    nulls = model.heldout(R, "null_")
    log("deck-half held-out slope (true pair value per unit predicted): %+.3f (se %.3f) / %+.3f (se %.3f); null %+.3f / "
        "%+.3f -- reported only: a weight borrowed from one card's real effect replicates across halves" % (
            slopes[0][0], slopes[0][1], slopes[1][0], slopes[1][1], nulls[0][0], nulls[1][0]))
    loco = model.heldout_by_card(R["bonus_pp"], R["se"], ncu)
    null_loco = model.heldout_by_card(R["null_pp"], R["null_se"], ncu)
    # a label part that does not predict an unseen card's pairs is published at weight 0: the table keeps its measured
    # own terms and the tribal term, which stand on their own evidence
    cal = float(min(1.0, max(0.0, loco[0])))
    log("leave-one-card-out slope (a card's measured pairs on the label part fitted without them): %+.3f (se %.3f); "
        "null %+.3f (se %.3f) -> calibration %.3f%s" % (loco[0], loco[1], null_loco[0], null_loco[1], cal,
                                                       "" if cal > 0 else " (the label part is off)"))
    # *** THE TRIBAL TERM IS KEPT ONLY WHEN IT CLEARS NOISE (z > TRIBE_Z) AND BOTH HALVES OF THE DECKS AGREE IN SIGN. ***
    # It is one weight over every measured pair, rares included, so a rare lord's unmeasured partners take it; a weight
    # the data do not confirm would hand every such pair noise.
    tw = {k: model.tribal_weight(R[k + "_pp"], R[k + "_se" if k != "bonus" else "se"])
          for k in ("bonus", "half0", "half1", "null_half0", "null_half1")}
    t_w, t_se = tw["bonus"]
    keep = t_w > TRIBE_Z * t_se and tw["half0"][0] * t_w > 0 and tw["half1"][0] * t_w > 0
    cal_tribe = 1.0 if keep else 0.0
    log("tribal weight: %+.2f pp (se %.2f); halves %+.2f (se %.2f) / %+.2f (se %.2f); null halves %+.2f / %+.2f -> %s" % (
        t_w, t_se, *tw["half0"], *tw["half1"], tw["null_half0"][0], tw["null_half1"][0], "kept" if keep else "off"))
    model.cal, model.cal_tribe = cal, cal_tribe
    # *** A PAIR'S OWN TERM COUNTS ONLY AS MUCH AS IT REPLICATES. *** Shrunk by its prior, a pair's own residual still
    # claimed far more than the other half of the decks saw (lucky thin pairs: Gleaming Barrier's and Campus Guide's
    # partners); like the label part, it is scaled by its held-out slope, clipped to [0, 1].
    oh = model.own_heldout(R)
    cal_own = float(min(1.0, max(0.0, np.mean([s_[0] for s_ in oh["two_group"]]))))
    parts = {}
    adj, mix, beta = model.table(R["bonus_pp"], R["se"], cal_own, parts)
    curve_w = beta[nl:nl + len(CURVE_TERMS)]
    log("curve terms (pp, fitted, not published): " + ", ".join("%s %+.2f" % (n, v) for n, v in zip(CURVE_TERMS, curve_w)))
    log("tribal term (one card cares about a creature type the other has): %+.2f pp fitted, %+.2f pp published; "
        "a pair with a rare sits %+.2f pp from a commons pair (fitted, not published)" % (
            beta[-1], cal_tribe * beta[-1], beta[-2]))
    log("own terms, two-group prior: %.1f%% of measured pairs carry a real effect, spread %.2f pp" % (
        100 * mix[0], math.sqrt(mix[1])))
    log("own terms held out (slope of the other half's residual on the fit half's own term; 1 = it replicates): "
        "two-group %+.2f (se %.2f) / %+.2f (se %.2f); the single spread it replaced %+.2f / %+.2f" % (
            oh["two_group"][0][0], oh["two_group"][0][1], oh["two_group"][1][0], oh["two_group"][1][1],
            oh["single_spread"][0][0], oh["single_spread"][1][0]) + " -> own calibration %.3f" % cal_own)
    if a.explain:
        explain(a.explain, log, model, beta, nl, feats, label_names, names_all, adj, parts)
    log("table: %d pairs (%d with a rare); adj_pp sd %.2f, 1%% / 99%% %+.2f / %+.2f" % (
        len(adj), int((~tab_cu).sum()), adj.std(), *np.percentile(adj, [1, 99])))
    # ---- the own terms keyed by deck colour pair: a colour row replaces its pair's row for decks of those colours ----
    colour_rows, colour_meta = [], None
    if a.pair_colours:
        crow = list(csv.DictReader(open(a.pair_colours, encoding="utf8"), delimiter="\t"))
        assert crow and list(crow[0].keys()) == CELL_COLUMNS, "not a pair_drawn_value colours table"
        row_at = {(r["card_a"], r["card_b"]): t for t, r in enumerate(rows)}
        crow = [r for r in crow if (r["card_a"], r["card_b"]) in row_at]
        cells = {c: np.array([float(r[c]) for r in crow]) for c in CELL_COLUMNS[5:]}
        row_of = np.array([row_at[(r["card_a"], r["card_b"])] for r in crow], int)
        co = colour_own(model, R, cells, row_of)
        e_c, s_c = cells["bonus_pp"], cells["se"]
        ok_c = np.isfinite(e_c) & np.isfinite(s_c) & (s_c > 0)
        r_c = e_c - parts["pred"][row_of]
        mix_c = spike_slab(r_c[ok_c], s_c[ok_c])
        own_c = np.zeros(len(r_c)); own_c[ok_c] = co["calibration"] * slab_mean(r_c[ok_c], s_c[ok_c], mix_c)
        key = np.minimum(ca[row_of], cb[row_of]) * len(names_all) + np.maximum(ca[row_of], cb[row_of])
        for t in np.nonzero(ok_c)[0]:
            at = parts["pos"][int(key[t])]
            colour_rows.append((names_all[AI[at]], names_all[BI[at]], crow[t]["colours"],
                                float(parts["base"][at] + own_c[t] - parts["centre"])))
        colour_meta = {"cells": int(ok_c.sum()), "pairs": int(len(set(row_of[ok_c].tolist()))),
                       "heldout_slopes": [list(x) for x in co["slopes"]], "calibration": co["calibration"],
                       "prior": {"p_real": mix_c[0], "tau_pp": math.sqrt(mix_c[1])}}
        log("colour-keyed own terms: %d cells over %d pairs; held out %+.3f (se %.3f) / %+.3f (se %.3f) -> calibration "
            "%.3f; prior %.1f%% real, spread %.2f pp; own term sd %.3f pp" % (
                colour_meta["cells"], colour_meta["pairs"], co["slopes"][0][0], co["slopes"][0][1], co["slopes"][1][0],
                co["slopes"][1][1], co["calibration"], 100 * mix_c[0], math.sqrt(mix_c[1]), own_c[ok_c].std()))
    # ---- units: kappa from the play/draw draw steps, pp per wwd from each card's own within-deck value by T ----
    vocab, D, y, play, g, chunk, G = load(drawn_paths(a.drawn), a.decks, a.turn, log)
    vi = {c: i for i, c in enumerate(vocab)}
    n_t = 7 + np.where(play > 0, (a.turn - 1) // 2, a.turn // 2)
    kappa = float((n_t.mean() - 1) / 39.0)
    is_land = lands_of(vocab)
    dm = Demeaned(g, G.shape[0])
    lands = D[:, is_land].sum(1)
    X = np.column_stack([dm(D[:, j].astype(float)) for j in range(len(vocab))]
                        + [dm((lands == k).astype(float)) for k in range(0, 9) if k != 3] + [dm(play)])
    b_t = np.linalg.lstsq(X, dm(y), rcond=None)[0][:len(vocab)]
    wwd = {r["name"].lower(): float(r["wwd"]) for r in csv.DictReader(open(a.values, encoding="utf8"), delimiter="\t")}
    wv = np.array([wwd.get(c, np.nan) for c in vocab])
    ok = np.isfinite(wv) & ~is_land & (D.sum(0) >= 2000)
    pp_per_wwd = float(np.polyfit(wv[ok], b_t[ok], 1)[0])
    log("cards seen by turn %d: %.2f -> kappa %.4f; per-card value by turn %d vs served wwd over %d spells: %.1f pp per "
        "wwd unit (corr %+.2f)" % (a.turn, n_t.mean(), kappa, a.turn, ok.sum(), pp_per_wwd,
                                    np.corrcoef(wv[ok], b_t[ok])[0, 1]))
    if pp_per_wwd <= 0:
        raise SystemExit("per-card value does not rise with wwd: no unit conversion")
    moved = None
    if a.previous and a.previous.is_file():
        # how far the table moved: over the pairs both hold, the correlation and the mean absolute change, so a refit
        # that rewrote the table (rather than refining it) shows in the journal
        old = {(r["card_a"], r["card_b"]): float(r["adj_pp"]) for r in
               csv.DictReader(open(a.previous, encoding="utf8"), delimiter="	")}
        both = [(old[(names_all[i], names_all[j])], v) for i, j, v in zip(AI, BI, adj)
                if (names_all[i], names_all[j]) in old]
        if len(both) > 2:
            o, n_ = np.array(both).T
            moved = {"pairs": len(both), "corr": float(np.corrcoef(o, n_)[0, 1]),
                     "mean_abs_change_pp": float(np.abs(n_ - o).mean()), "sd_old": float(o.std()), "sd_new": float(n_.std())}
            log("moved since %s: %d pairs, corr %+.3f, mean |change| %.3f pp (sd %.3f -> %.3f)" % (
                a.previous, moved["pairs"], moved["corr"], moved["mean_abs_change_pp"], moved["sd_old"], moved["sd_new"]))
    with open(a.out / "pair_values.tsv", "w", encoding="utf8") as f:
        f.write("card_a\tcard_b\tadj_pp\tbuild_wwd\n")
        for i, j, v in zip(AI, BI, adj):
            f.write("%s\t%s\t%.4f\t%.6f\n" % (names_all[i], names_all[j], v, kappa * v / pp_per_wwd))
        f.flush()
    if a.pair_colours:
        with open(a.out / "pair_colours.tsv", "w", encoding="utf8") as f:
            f.write("card_a\tcard_b\tcolours\tadj_pp\tbuild_wwd\n")
            for x, y_, c, v in colour_rows:
                f.write("%s\t%s\t%s\t%.4f\t%.6f\n" % (x, y_, c, v, kappa * v / pp_per_wwd))
            f.flush()
    # ---- rates for the drafter's feature: deck share per main colour pair, builder play rate ----
    cased = {e["name"].lower(): e["name"] for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8"))
             if isinstance(e, dict) and e.get("name")}
    ni = {n: i for i, n in enumerate(names_all)}                  # the rates cover the rares too
    col = card_colours([cased.get(n, n) for n in names_all]) > 0     # the catalog is keyed by printed name
    colour_of = dict(zip(names_all, col))
    decks_by, play_in, play_n = Counter(), Counter(), Counter()
    with_card = Counter()
    for p in drawn_paths(a.pools):
        deck, pool, part = Counter(), Counter(), "deck"
        for line in open(p, encoding="utf8"):
            line = line.rstrip("\n")
            if line.startswith("# POOL"):
                part = "pool"; continue
            if part == "deck":
                m = re.match(r"(\d+) (.+)$", line)
                if m:
                    deck[m.group(2).lower()] += int(m.group(1))
            elif line.startswith("# "):
                pool[line[2:].lower()] += 1
        spells = [c for c in deck if c in ni]
        main = main_colours(deck, colour_of)
        if not main:
            continue
        decks_by[main] += 1
        for c in set(spells):
            with_card[(main, c)] += 1
        for c in set(pool):
            if c in ni and all(COLS[k] in main for k in range(5) if col[ni[c], k]):
                play_n[c] += 1
                play_in[c] += c in deck
    with open(a.out / "pair_rates.tsv", "w", encoding="utf8") as f:
        f.write("card\tcolours\tdeck_rate\tplay_rate\n")
        for c in names_all:
            pr = play_in[c] / play_n[c] if play_n[c] else 0.0
            for main in sorted(decks_by):
                f.write("%s\t%s\t%.5f\t%.5f\n" % (c, main, with_card[(main, c)] / decks_by[main], pr))
            f.flush()
    meta = {"settings": settings, "cards": len(names), "measured_pairs": len(rows), "label_pairs": int(len(feats.li)),
            "heldout_slopes": [list(s) for s in slopes], "null_slopes": [list(s) for s in nulls], "calibration": cal,
            "own_prior": {"p_real": mix[0], "tau_pp": math.sqrt(mix[1])}, "own_heldout": oh, "own_calibration": cal_own,
            "tribal": {"fitted_pp": float(beta[-1]), "calibration": cal_tribe, "published_pp": float(cal_tribe * beta[-1]),
                       "weights": {k: list(v) for k, v in tw.items()},
                       "measured_pairs": int(tri_m.sum())}, "rare_level_pp": float(beta[-2]), "colour_own": colour_meta, "kappa": kappa, "pp_per_wwd": pp_per_wwd, "decks_by_colours": decks_by,
            "moved": moved, "rare_pairs_measured": int((~cu_row).sum()),
            "curve_terms_pp": dict(zip(CURVE_TERMS, map(float, curve_w))), "seat_games": int(len(y)), "drawn_tables": drawn_paths(a.drawn)}
    # ---- planted check ----
    if a.plant:
        lab = len(feats.li) // 2                                     # a label pair of middling support
        l1, l2 = feats.li[lab], feats.lj[lab]
        planted_pairs = [(vi[r["card_a"]], vi[r["card_b"]]) for r, cu_ in zip(rows, cu_row) if cu_ and (
                         (feats.C[ni[r["card_a"]], l1] and feats.C[ni[r["card_b"]], l2])
                         or (feats.C[ni[r["card_a"]], l2] and feats.C[ni[r["card_b"]], l1]))]
        # the plant adds per matching pair drawn together, as the pair model assumes pair effects add; a game drawing
        # any one of them once ("or") would dilute each pair's own contrast in decks holding several
        both = np.zeros(len(y))
        for i, j in planted_pairs:
            both += D[:, i] & D[:, j]
        log("planted check: +%g pp on the %d games drawing a label-%d x label-%d pair by turn %d (%d measured pairs match)"
            % (a.plant, int((both > 0).sum()), l1, l2, a.turn, len(planted_pairs)))
        cand = [(vi[r["card_a"]], vi[r["card_b"]]) for r in rows]
        res = fit_pairs(vocab, D, y + a.plant * both, play, g, chunk, G, 0, a.seed, log, pairs=cand, threads=a.threads,
                        lands=land_counts(drawn_paths(a.drawn), a.turn),
                        since=since_arg(read_since(a.since), vocab, drawn_paths(a.drawn), a.turn))
        Rp = {c: np.array([r[k + 2] for r in res], float) for k, c in enumerate(COLUMNS[2:])}
        mrow = np.array([(vi[r["card_a"]], vi[r["card_b"]]) in set(planted_pairs) for r in rows])
        shift = lambda new, old, m: float(np.nanmean((new - old)[m]) - np.nanmean((new - old)[~m]))
        log("planted check: measured bonuses of the matching pairs rose %+.3f pp against the rest" % shift(
            Rp["bonus_pp"], R["bonus_pp"], mrow))
        mask = np.zeros(len(AI), bool)
        mask[tab_cu] = model.F_tab[:, 1 + lab].toarray().ravel() > 0
        out = {}
        for name, c in (("uncalibrated", 1.0), ("table", cal)):
            m_ = copy.copy(model)
            m_.cal = c
            new = m_.table(Rp["bonus_pp"], Rp["se"], cal_own)[0]
            old = m_.table(R["bonus_pp"], R["se"], cal_own)[0]
            out[name] = shift(new, old, mask)
            log("planted check: %-12s matching table pairs rose %+.3f pp against the rest: recovery %.2f of %g" % (
                name, out[name], out[name] / a.plant, a.plant))
        meta["planted"] = {"pp": a.plant, "label_pair": [int(l1), int(l2)], "games": int((both > 0).sum()),
                           "recovered_pp": out}
    json.dump(meta, open(a.out / "pair_values.json", "w", encoding="utf8"), indent=1)
    log("done (%.0fs)" % (time.time() - t0))


if __name__ == "__main__":
    main()
