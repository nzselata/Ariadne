"""What is each card worth in each identity, from paired swaps and draws?

A card's VALUE in an identity is the change in game-1 win probability when it is the card seen in a slot instead of a
card worth zero on the identity's scale: only differences are identified, so each identity's values are relative. Two
kinds of evidence, both from games the card was actually seen or drawn in, never from deck results that include games
where it sat in the library:

  PAIRS (paired swaps; the primary evidence). A variant of an identity's build plays the base build's deal on the same
  seed against the same opponent, each swapped card in the replaced card's library slot. On a deal where some swapped
  slots were seen, result(variant) - result(base) has expectation sum over the seen swaps of v(in) - v(out); swaps whose
  slots were not seen contribute nothing (the two games are identical until a changed slot is seen). Several swaps in
  one variant are separated by the regression below.

  DRAWS (screening). In each deck, a card's whole-game contrast: its deck's win rate in the games it was drawn at all
  minus the games it was never drawn. Every copy's library position is random, so the game-length bias of that contrast
  is the same for every card with the same number of copies; each contrast is therefore centred on the mean contrast
  of its deck's cards with the same copy count, and enters as an observation of v(card) minus that group's mean value.

THE MODEL. v(i, c) = g(c) + h(s, c) + e(i, c): a global value, a colour-structure deviation (s = the identity's colour
structure) and an identity deviation, each shrunk toward zero with a prior variance estimated from the data (method of
moments over the cards the data measures well). Fitted top-down: g on all evidence, h on what g leaves within each
colour structure, e on what g + h leave within each identity. Every observation is weighted by 1 / (its variance + q *
its age in rounds): q, the per-round drift, is measured from how much well-measured values moved between the last two
rounds' tables, so old evidence counts for less exactly as fast as values are seen to move. Nothing is carried between
rounds but the evidence on disk and the last table (for q): a killed fit is simply rerun.

The posterior sd reported is the sum of the three stages' variances (the top-down fit ignores their covariance).

    .venv\\Scripts\\python.exe -m tools.card_values validate-whip      # the Wayfinder/Ranger swap, from data on disk
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
csv.field_size_limit(10 ** 8)

# Prior sd of a card's value at a level the data cannot yet measure (no card with a small enough se): the spread of
# well-measured cards' relative values in league play. Replaced by the method-of-moments estimate as soon as at least
# MIN_TAU_CARDS cards are measured to MAX_TAU_SE.
TAU_START = 0.05
MIN_TAU_CARDS = 20
MAX_TAU_SE = 0.03
TAU_FLOOR = 1e-3


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------- observations

@dataclass
class Obs:
    """One linear observation: y ~ sum_c w_c v(identity, c), with variance var, `age` rounds old."""
    identity: str
    terms: dict[str, float]
    y: float
    var: float
    age: int
    kind: str                     # "pair" or "draw"


def pair_observations(rows: list[dict], var_pair: float | None = None) -> list[Obs]:
    """Pair rows -> observations. A row: identity, base_won, variant_won (1, 0, or 0.5 for a drawn game), age,
    swaps: a list of (out card, in card, seen), and optionally mana: weighted terms of keys that are not cards (the
    identity's mana rates, already conditioned on a seen slot). Rows with no seen term carry no information and are
    dropped. The variance
    of a pair's result difference is measured from the rows themselves (its mean square over informative pairs) unless
    given."""
    use = []
    for r in rows:
        terms = defaultdict(float)
        for out_c, in_c, seen in r["swaps"]:
            if seen:
                terms[in_c] += 1.0
                terms[out_c] -= 1.0
        for k, w in (r.get("mana") or {}).items():
            terms[k] += w
        terms = {c: w for c, w in terms.items() if w != 0.0}
        if terms:
            use.append((r, terms, float(r["variant_won"]) - float(r["base_won"])))
    if not use:
        return []
    if var_pair is None:
        var_pair = max(float(np.mean([y * y for _, _, y in use])), 0.05)
    return [Obs(r["identity"], t, y, var_pair, int(r.get("age", 0)), "pair") for r, t, y in use]


def draw_observations(games: list[dict], decks: dict[str, Counter], identity_of: dict[str, str],
                      lands: set[str], min_games: int = 20) -> list[Obs]:
    """Draw-log rows -> within-copy-group centred whole-game contrasts. A game row: deck, won (1/0), drawn (set of card
    names), age. decks: deck -> main-deck copies. Lands are left out (their value is the land count's business)."""
    return [Obs(identity_of[d], terms, y, var, age, "draw")
            for d, age, terms, y, var in draw_contrast_rows(games, decks, lands, min_games) if d in identity_of]


def draw_contrast_rows(games: list[dict], decks: dict[str, Counter], lands: set[str], min_games: int = 20) -> list:
    """draw_observations without the identity: (deck, age, terms, y, var) per contrast, decks in the order their games
    first appear. A deck's contrasts read only its own games, so a round's rows can be computed once and kept."""
    by_deck = defaultdict(list)
    for g in games:
        if g["deck"] in decks and g["won"] in (0, 1):
            by_deck[g["deck"]].append(g)
    out = []
    for d, gs in by_deck.items():
        if len(gs) < min_games:
            continue
        won = np.array([g["won"] for g in gs], float)
        age = int(round(np.mean([g.get("age", 0) for g in gs])))
        groups = defaultdict(list)
        for c, n in decks[d].items():
            if c in lands:
                continue
            m = np.array([c in g["drawn"] for g in gs])
            k1, k0 = int(m.sum()), int((~m).sum())
            if k1 < 3 or k0 < 3:
                continue
            p1, p0 = won[m].mean(), won[~m].mean()
            var = max(p1 * (1 - p1), 0.05) / k1 + max(p0 * (1 - p0), 0.05) / k0
            groups[n].append((c, p1 - p0, var))
        for n, cs in groups.items():
            if len(cs) < 2:
                continue
            mean_y = float(np.mean([y for _, y, _ in cs]))
            k = len(cs)
            for c, y, var in cs:
                terms = {c2: -1.0 / k for c2, _, _ in cs}
                terms[c] += 1.0
                out.append((d, age, terms, y - mean_y, var))
    return out


# ---------------------------------------------------------------------------------------------------- the fit

@dataclass
class Block:
    """One ridge fit's posterior: its unknowns' keys, mean and full covariance. Pairs measure DIFFERENCES between cards,
    so a card's own variance can be large while its difference from another is tight; only joint draws from the full
    covariance carry that."""
    keys: list
    mean: np.ndarray
    cov: np.ndarray

    def as_dict(self) -> dict:
        return {k: (float(self.mean[j]), float(self.cov[j, j])) for j, k in enumerate(self.keys)}

    def draw(self, rng: np.random.Generator) -> dict:
        n = len(self.keys)
        L = np.linalg.cholesky(self.cov + 1e-12 * np.eye(n))
        x = self.mean + L @ rng.standard_normal(n)
        return dict(zip(self.keys, x.tolist()))


class Terms:
    """Every observation's terms as integer arrays, indexed once per fit: per term its observation, card and weight;
    per observation its identity and colour structure. A level's unknown for a term is its card (global), its
    (structure, card) or its (identity, card); blocks are cut from these arrays, never by walking the observations.

    *** A FIT BUILDS MANY BLOCKS FROM THE SAME TERMS. *** Each prior width is estimated from one ridge block per group,
    and each block once rebuilt its matrix by a Python walk over every observation's terms -- the whole evidence, every
    block, every level, every round."""

    def __init__(self, obs: list[Obs], colour_of: dict[str, str]):
        cards, idents, cols = {}, {}, {}
        to, tc, tw = [], [], []
        self.o_ident = np.empty(len(obs), np.int64)
        self.o_col = np.empty(len(obs), np.int64)
        for r, o in enumerate(obs):
            self.o_ident[r] = idents.setdefault(o.identity, len(idents))
            self.o_col[r] = cols.setdefault(colour_of[o.identity], len(cols))
            for c, wt in o.terms.items():
                to.append(r), tc.append(cards.setdefault(c, len(cards))), tw.append(wt)
        self.y = np.array([o.y for o in obs])
        self.t_obs = np.array(to, np.int64)
        self.t_card = np.array(tc, np.int64)
        self.t_w = np.array(tw, float)
        self.cards, self.idents, self.cols = list(cards), list(idents), list(cols)
        self.nc = len(cards)

    def group(self, level: str) -> np.ndarray | None:
        """Per observation its group's code at `level` (None: one group of everything)."""
        return None if level == "g" else self.o_col if level == "s" else self.o_ident

    def group_name(self, level: str, g: int) -> str:
        return (self.cols if level == "s" else self.idents)[g]

    def key(self, level: str) -> np.ndarray:
        """Per term its unknown's code at `level`."""
        grp = self.group(level)
        return self.t_card if grp is None else grp[self.t_obs] * self.nc + self.t_card

    def key_name(self, level: str, code: int) -> tuple[str, str]:
        c = self.cards[code % self.nc]
        return ("*", c) if level == "g" else (self.group_name(level, code // self.nc), c)


def ridge_block(T: Terms, level: str, ti: np.ndarray, R: np.ndarray, off_t: np.ndarray, weights: np.ndarray,
                tau: float) -> tuple[np.ndarray, Block]:
    """Weighted ridge over the unknowns the terms `ti` (in observation order) touch, for the observations R (ascending):
    y - offset ~ X u, u ~ N(0, tau^2). Returns the unknowns' codes (in order of first appearance) and their posterior."""
    if len(ti) == 0:
        return np.zeros(0, np.int64), Block([], np.zeros(0), np.zeros((0, 0)))
    from scipy import sparse
    kc = T.key(level)[ti]
    uniq, first = np.unique(kc, return_index=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    col = rank[np.searchsorted(uniq, kc)]
    row = np.searchsorted(R, T.t_obs[ti])
    n = len(uniq)
    y = T.y[R] - np.bincount(row, weights=T.t_w[ti] * off_t[ti], minlength=len(R))
    # sparse: an observation touches a handful of cards, and a round holds far more observations than cards
    X = sparse.csr_matrix((T.t_w[ti], (row, col)), shape=(len(R), n))
    XtW = X.T.multiply(weights[R][None, :]).tocsr()
    A = (XtW @ X).toarray() + np.eye(n) / (tau * tau)
    Ai = np.linalg.inv(A)
    codes = uniq[order]
    return codes, Block([T.key_name(level, int(k)) for k in codes], Ai @ (XtW @ y), (Ai + Ai.T) / 2)


def blocks_by(T: Terms, level: str, off_t: np.ndarray, weights: np.ndarray, tau: float) -> list[tuple]:
    """One ridge block per group of `level` (all observations for the global level), groups in name order:
    observations of different groups never share an unknown (each belongs to one identity, hence one colour
    structure), so the joint posterior is block diagonal."""
    grp = T.group(level)
    if grp is None:
        return [ridge_block(T, level, np.arange(len(T.t_w)), np.arange(len(T.y)), off_t, weights, tau)]
    g_t = grp[T.t_obs]
    t_order = np.argsort(g_t, kind="stable")
    o_order = np.argsort(grp, kind="stable")
    t_cut = np.searchsorted(g_t[t_order], np.arange(grp.max() + 2))
    o_cut = np.searchsorted(grp[o_order], np.arange(grp.max() + 2))
    out = []
    for g in sorted(range(grp.max() + 1), key=lambda g: T.group_name(level, g)):
        ti = t_order[t_cut[g]:t_cut[g + 1]]
        R = o_order[o_cut[g]:o_cut[g + 1]]
        out.append(ridge_block(T, level, ti, R, off_t, weights, tau))
    return out


def estimate_tau(T: Terms, level: str, off_t: np.ndarray, weights: np.ndarray) -> float:
    """Method of moments: among the unknowns an almost unregularised fit measures to MAX_TAU_SE, the spread of their
    estimates beyond their own noise. TAU_START until MIN_TAU_CARDS such unknowns exist. Each unknown is measured as
    its CONTRAST with the mean of the unknowns in its block, since pairs identify only differences."""
    good = []
    for _, B in blocks_by(T, level, off_t, weights, 10.0):
        n = len(B.keys)
        if n < 2:
            continue
        C = np.eye(n) - 1.0 / n
        m, v = C @ B.mean, np.diag(C @ B.cov @ C.T)
        good += [(m[j], v[j]) for j in range(n) if v[j] < MAX_TAU_SE ** 2]
    if len(good) < MIN_TAU_CARDS:
        return TAU_START
    ms = np.array([m for m, _ in good])
    vs = np.array([v for _, v in good])
    return max(math.sqrt(max(float(ms.var()) - float(vs.mean()), 0.0)), TAU_FLOOR)


def measure_drift(prev: dict[tuple[str, str], tuple[float, float]], cur: dict[tuple[str, str], tuple[float, float]],
                  gap: float = 1.0) -> float:
    """q: the per-round variance of real change, from the values two tables share: their squared difference less the
    part their own noise explains, precision-weighted, per round of `gap` (how many rounds apart the two tables'
    evidence sits on average). 0 when they share too few values.

    *** THE TWO TABLES MUST BE FITTED ON DISJOINT EVIDENCE. *** Their noise is subtracted as independent; a table and
    its successor share most of their evidence, their errors nearly coincide, the difference is far smaller than the
    summed noise, and the drift reads as zero however much the values moved."""
    common = [k for k in cur if k in prev]
    if len(common) < MIN_TAU_CARDS:
        return 0.0
    d2 = np.array([(cur[k][0] - prev[k][0]) ** 2 for k in common])
    nv = np.array([cur[k][1] + prev[k][1] for k in common])
    w = 1.0 / nv ** 2
    return max(float(((d2 - nv) * w).sum() / w.sum()) / max(gap, 1e-9), 0.0)


class BlockSolver:
    """Solves the value model's system A x = b (A symmetric positive definite), by its structure.

    *** THE SYSTEM IS BLOCK-ARROWHEAD; A GENERAL SPARSE FACTORIZATION FILLS IT IN. *** Every observation belongs to one
    identity, hence one colour structure, so a structure's colour-level and identity-level unknowns couple to each
    other and to the global level, never to another structure's. Eliminating each structure's block (dense Cholesky)
    leaves a dense system on the global unknowns (the Schur complement): the same solution, at the cost of the blocks
    alone, where a general sparse LU fills the whole matrix in through the global level."""

    def __init__(self, A, groups: list[np.ndarray], G: np.ndarray):
        from scipy.linalg import cho_factor, cho_solve
        self._solve = cho_solve
        self.G = G
        S = A[G][:, G].toarray()
        self.blocks = []
        for idx in groups:
            B = A[idx][:, idx].toarray()
            C = A[idx][:, G].toarray()
            cB = cho_factor(B, lower=True)
            S -= C.T @ cho_solve(cB, C)
            self.blocks.append((idx, cB, C))
        self.cS = cho_factor(S, lower=True)

    def solve(self, b: np.ndarray) -> np.ndarray:
        one = b.ndim == 1
        b2 = b[:, None] if one else b
        rhs = b2[self.G].copy()
        zs = []
        for idx, cB, C in self.blocks:
            z = self._solve(cB, b2[idx])
            zs.append(z)
            rhs -= C.T @ z
        xg = self._solve(self.cS, rhs)
        x = np.empty(b2.shape)
        x[self.G] = xg
        for (idx, cB, C), z in zip(self.blocks, zs):
            x[idx] = z - self._solve(cB, C @ xg)
        return x[:, 0] if one else x


class Table:
    """The posterior of every level at once: unknowns g(c), h(s, c), e(i, c) for every key some observation touches,
    each observation's term on card c in identity i reading g(c) + h(s(i), c) + e(i, c). One sparse Gaussian system,
    factored once. A draw solves it again with the observations and the prior perturbed by their own noise (exact for a
    linear Gaussian model), so a draw carries the full joint uncertainty: pairs measure differences, and two cards'
    difference is exactly as uncertain as the evidence makes it, however uncertain each is alone. A level an identity
    has no evidence for is drawn from its prior."""

    def __init__(self, obs: list[Obs], colour_of: dict[str, str], taus: tuple[float, float, float], w: np.ndarray,
                 offset: dict[tuple[str, str], float] | None = None):
        from scipy import sparse
        self.colour_of = colour_of
        self.taus = taus
        # the value net's prediction per (identity, card), under every value this table gives (0 when absent); the
        # observations were fitted on what it leaves (fit)
        self.offset = offset or {}
        self.idx: dict[tuple, int] = {}
        rows, cols, vals = [], [], []
        for r, o in enumerate(obs):
            s = colour_of[o.identity]
            for c, wt in o.terms.items():
                for key in (("g", c), ("h", s, c), ("e", o.identity, c)):
                    rows.append(r), cols.append(self.idx.setdefault(key, len(self.idx))), vals.append(wt)
        n = len(self.idx)
        self.X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(obs), n))
        self.y = np.array([o.y for o in obs])
        self.w = w
        tau_of = {"g": taus[0], "h": taus[1], "e": taus[2]}
        ordered = sorted(self.idx, key=self.idx.get)
        self.prior_var = np.array([tau_of[k[0]] ** 2 for k in ordered])
        XtW = self.X.T.multiply(w[None, :]).tocsc()
        A = (XtW @ self.X + sparse.diags(1.0 / self.prior_var)).tocsr()
        groups = defaultdict(list)
        for k, j in self.idx.items():
            if k[0] == "h":
                groups[k[1]].append(j)
            elif k[0] == "e":
                groups[colour_of[k[1]]].append(j)
        G = np.array(sorted(j for k, j in self.idx.items() if k[0] == "g"), dtype=np.int64)
        self.lu = BlockSolver(A, [np.array(sorted(v), dtype=np.int64) for _, v in sorted(groups.items())], G)
        self.XtW = XtW
        self.mean_x = self.lu.solve(XtW @ self.y)

    def _levels(self, keys) -> tuple[np.ndarray, np.ndarray]:
        """Per key (identity, card) its three levels' unknown indices, -1 where that level has no evidence, and the
        prior sd of each level."""
        J = np.full((len(keys), 3), -1, dtype=np.int64)
        for n, (i, c) in enumerate(keys):
            s = self.colour_of[i]
            for lvl, key in enumerate((("g", c), ("h", s, c), ("e", i, c))):
                j = self.idx.get(key)
                if j is not None:
                    J[n, lvl] = j
        return J, np.array(self.taus, dtype=float)

    def _value(self, x: np.ndarray, i: str, c: str, rng: np.random.Generator | None) -> float:
        s = self.colour_of[i]
        out = 0.0
        for lvl, key in enumerate((("g", c), ("h", s, c), ("e", i, c))):
            j = self.idx.get(key)
            if j is not None:
                out += x[j]
            elif rng is not None:
                out += rng.normal(0.0, self.taus[lvl])
        return out + self.offset.get((i, c), 0.0)

    def draw_many(self, rng: np.random.Generator, n: int, keys=None) -> list[dict[tuple[str, str], float]]:
        """n joint posterior draws, the same numbers n successive draw() calls give: each draw's random numbers are
        taken in draw()'s order (observation noise, prior noise, then the missing levels key by key), and the n solves
        run as one solve with n right-hand sides."""
        keys = keys or self.keys()
        J, taus = self._levels(keys)
        miss = J < 0
        miss_sd = np.broadcast_to(taus, J.shape)[miss]          # row-major: key by key, level by level, as _value
        off = np.array([self.offset.get(k, 0.0) for k in keys])
        sw, sp = np.sqrt(self.w), np.sqrt(self.prior_var)
        B, M = np.empty((len(self.prior_var), n)), []
        for d in range(n):
            ys = self.y + rng.standard_normal(len(self.y)) / sw
            m0 = rng.standard_normal(len(self.prior_var)) * sp
            B[:, d] = self.XtW @ ys + m0 / self.prior_var
            M.append(rng.normal(0.0, miss_sd) if miss_sd.size else np.zeros(0))
        X = self.lu.solve(B)
        out = []
        for d in range(n):
            v = np.where(miss, 0.0, X[np.where(miss, 0, J), d])
            v[miss] = M[d]
            out.append(dict(zip(keys, (v.sum(1) + off).tolist())))
        return out

    def keys(self) -> list[tuple[str, str]]:
        return sorted((k[1], k[2]) for k in self.idx if k[0] == "e")

    def means(self, keys=None) -> dict[tuple[str, str], float]:
        return {(i, c): self._value(self.mean_x, i, c, None) for i, c in (keys or self.keys())}

    def draw(self, rng: np.random.Generator, keys=None) -> dict[tuple[str, str], float]:
        """One joint posterior draw of the values at `keys` (identity, card); keys with no evidence draw their missing
        levels from the prior."""
        return self.draw_many(rng, 1, keys)[0]

    def centred(self, samples: int = 400, seed: int = 0) -> dict[tuple[str, str], tuple[float, float]]:
        """Each value relative to its identity's mean over the cards it holds evidence on: (mean, variance), by joint
        draws -- the quantity the data identifies."""
        rng = np.random.default_rng(seed)
        keys = self.keys()
        by_i = defaultdict(list)
        for j, (i, _) in enumerate(keys):
            by_i[i].append(j)
        X = np.array([[d[k] for k in keys] for d in self.draw_many(rng, samples, keys)])
        for js in by_i.values():
            X[:, js] -= X[:, js].mean(1, keepdims=True)
        return {k: (float(X[:, j].mean()), float(X[:, j].var())) for j, k in enumerate(keys)}

    def level_means(self) -> dict[tuple, float]:
        return {k: float(self.mean_x[j]) for k, j in self.idx.items()}


def embedding_features(names: list[str], zdir: Path, which: str = "z_standard") -> dict[str, np.ndarray]:
    """Per card (lower-case name): its Standard-family vector from the cross-format card embedding
    (tools/train_card_embedding --export-z: <zdir>/z_standard.npy, rows named by <zdir>/z_names.txt), or with
    which="x_input" the encoder's input (<zdir>/x_input.npy: the frozen PCA of the script block and the structured
    columns, nothing learned from decks).
    *** EVERY CARD MUST HAVE ONE. *** A card the embedding never saw has no vector, and a fallback to the script
    features would put it in a different space from every other card: such a card stops the build."""
    if which in ("ladder", "ladder_mv"):
        # ONE NUMBER PER CARD: the embedding's Standard ladder (how close the card sits to what Standard played), the
        # deep encoder's output read through a one-dimensional bottleneck; ladder_mv adds the mana value
        lad = {}
        for r in csv.DictReader(open(Path(zdir) / "frf_ladder.tsv", encoding="utf-8"), delimiter="\t"):
            lad[r["card"].lower()] = float(r.get("ladder") or r["power"])
        missing = [n for n in names if n not in lad]
        if missing:
            raise SystemExit(f"{len(missing)} cards have no ladder score in {zdir}: {missing[:10]}")
        if which == "ladder":
            return {n: np.array([lad[n]]) for n in names}
        from mtg_deckbuild.card_features import STRUCTURED_DIM
        full = card_features(names, ROOT / "data/card_scripts_fx.jsonl")
        return {n: np.array([lad[n], full[n][len(full[n]) - STRUCTURED_DIM] * 10.0]) for n in names}
    Z = np.load(Path(zdir) / f"{which}.npy")
    rows = {n: i for i, n in enumerate((Path(zdir) / "z_names.txt").read_text(encoding="utf-8").splitlines()) if n}
    missing = [n for n in names if n not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} cards have no embedding vector in {zdir}: {missing[:10]}")
    return {n: Z[rows[n]].astype(float) for n in names}


def card_features(names: list[str], scripts: Path, min_cards: int | None = None,
                  extra: list[str] = ()) -> dict[str, np.ndarray]:
    """Per card (lower-case name): its Forge script vector (mtg_embed.script_features, the vocabulary pruned to these
    cards) followed by its structured cost / type / body vector (mtg_deckbuild.card_features) -- the two halves the
    draft's card matrix carries. `extra` cards are vectorised in the SAME vocabulary without entering the pruning, so a
    model trained on `names` can read cards it never saw: pruning on them too would shift every column."""
    from mtg_embed.script_features import ScriptFeatureTable, load_scripts
    from mtg_deckbuild.card_features import feature_vector, parse_segment
    cat = {str(c["name"]).lower(): (str(c["name"]), c.get("segment", ""))
           for c in json.load(open(ROOT / "data/catalog.json", encoding="utf-8")) if isinstance(c, dict) and c.get("name")}
    tab = (ScriptFeatureTable(load_scripts(scripts), prune_to=names) if min_cards is None
           else ScriptFeatureTable(load_scripts(scripts), prune_to=names, min_cards=min_cards))
    out = {}
    have = set(names)
    for n in list(names) + [e for e in extra if e not in have]:
        proper, seg = cat.get(n, (n, ""))
        out[n] = np.concatenate([tab.vector(n), feature_vector(parse_segment(proper, seg))]).astype(float)
    return out


def fit(obs: list[Obs], colour_of: dict[str, str], q: float = 0.0,
        offset: dict[tuple[str, str], float] | None = None) -> Table | None:
    """The three-level fit (module docstring). colour_of: identity -> colour structure. The prior width of each level is
    estimated top-down by method of moments (global on all evidence, then each colour structure on what the global
    level leaves, then each identity on what both leave); the posterior is then one joint solve with those widths."""
    if not obs:
        return None
    if offset:
        # the levels are fitted on what the value net leaves: each observation less its terms' predictions
        obs = [Obs(o.identity, o.terms, o.y - sum(wt * offset.get((o.identity, c), 0.0) for c, wt in o.terms.items()),
                   o.var, o.age, o.kind) for o in obs]
    w = np.array([1.0 / (o.var + q * o.age) for o in obs])
    T = Terms(obs, colour_of)
    zero = np.zeros(len(T.t_w))
    tau_g = estimate_tau(T, "g", zero, w)
    codes, g = blocks_by(T, "g", zero, w, tau_g)[0]
    gm = np.zeros(T.nc)
    gm[codes] = g.mean
    off = gm[T.t_card]                                   # per term: its card's global mean
    tau_s = estimate_tau(T, "s", off, w)
    hm = {}
    for codes, B in blocks_by(T, "s", off, w, tau_s):
        hm.update(zip(codes.tolist(), B.mean.tolist()))
    sk = T.key("s")
    off2 = off + np.array([hm[k] for k in sk.tolist()])  # plus its (structure, card) deviation
    tau_i = estimate_tau(T, "i", off2, w)
    t = Table(obs, colour_of, (tau_g, tau_s, tau_i), w, offset)
    t.info = {"tau_global": tau_g, "tau_colour": tau_s, "tau_identity": tau_i, "q": q, "offset": bool(offset),
              "pairs": sum(o.kind == "pair" for o in obs), "draw_contrasts": sum(o.kind == "draw" for o in obs)}
    return t


def write_table(t: Table, path: Path, evidence: dict[tuple[str, str], Counter]) -> None:
    """One row per (identity, card): its value relative to its identity's mean and that difference's sd (the
    identified quantities), then the three levels' means and the evidence behind it. Written whole, then renamed."""
    cen = t.centred()
    lv = t.level_means()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("identity\tcolours\tcard\tvalue\tsd\tglobal\tcolour_dev\tidentity_dev\tpair_obs\tdraw_obs\n")
        for (i, c), (m, v) in sorted(cen.items(), key=lambda kv: (kv[0][0], -kv[1][0])):
            ev = evidence.get((i, c), Counter())
            s = t.colour_of[i]
            f.write(f"{i}\t{s}\t{c}\t{m:.5f}\t{math.sqrt(v):.5f}\t{lv.get(('g', c), 0.0):.5f}\t"
                    f"{lv.get(('h', s, c), 0.0):.5f}\t{lv.get(('e', i, c), 0.0):.5f}\t{ev['pair']}\t{ev['draw']}\n")
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(t.info, indent=1), encoding="utf-8")


def read_table(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    """A written table's (identity, card) -> (value relative to the identity's mean, its variance)."""
    out = {}
    if path.exists():
        for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
            out[(r["identity"], r["card"])] = (float(r["value"]), float(r["sd"]) ** 2)
    return out


def evidence_counts(obs: list[Obs]) -> dict[tuple[str, str], Counter]:
    ev = defaultdict(Counter)
    for o in obs:
        for c, w in o.terms.items():
            if w > 0:
                ev[(o.identity, c)][o.kind] += 1
    return ev


# ---------------------------------------------------------------------------------------------------- validation

OLD = Path(r"C:\Users\nadav\AppData\Local\Temp\claude\d9ddcf9cc5e6be73\ef764698-df67-423c-ba70-bf7010aa9861\scratchpad")


def _whip_arm(decklist: Path, log_name: str):
    """deal -> (focal won, set of drawn card names, deck stem) for one arm of the 11-10 Wayfinder/Ranger games."""
    n_field = len(json.loads((OLD / "ktkbase" / "field.json").read_text()))
    pairs = [l.split()[1:] for l in decklist.read_text(encoding="utf-8").splitlines() if l.startswith("pair ")]
    out = {}
    for r in csv.DictReader(open(ROOT / "data/az" / log_name, encoding="utf-8"), delimiter="\t"):
        g, s = int(r["game"]), int(r["seat"])
        if g >= len(pairs) or g in out:
            continue
        a, _ = pairs[g]
        if s != (0 if int(a) >= n_field else 1):
            continue
        drawn = {x.rsplit("@", 1)[0] for x in r["drawn_t"].split("|") if "@" in x}
        out[g] = (int(r["won"]), drawn, r["deck"])
    return out


def cmd_validate_whip(a) -> None:
    """The 157 real KTK Whip lists on the same 10,000 deals with Satyr Wayfinder and with Sylvan Ranger in its slots:
    the pair evidence alone should give v(Wayfinder) - v(Ranger) per seen deal near the paired deck difference divided
    by the share of deals the card was seen in (+0.0228 / ~0.72); the draw evidence of each arm alone gives the same
    difference from each arm's own games."""
    W = _whip_arm(OLD / "whipgames/decklist.txt", "whipgames_draw_log.tsv")
    R = _whip_arm(OLD / "whipranger/decklist.txt", "whipranger_draw_log.tsv")
    common = sorted(set(W) & set(R))
    rows = [{"identity": "whip", "base_won": R[g][0], "variant_won": W[g][0], "age": 0,
             "swaps": [("Sylvan Ranger", "Satyr Wayfinder", "Satyr Wayfinder" in W[g][1])]} for g in common]
    po = pair_observations(rows)
    t = fit(po, {"whip": "BG"})
    rng = np.random.default_rng(0)
    d = np.array([s[("whip", "Satyr Wayfinder")] - s[("whip", "Sylvan Ranger")] for s in (t.draw(rng) for _ in range(2000))])
    seen = np.mean([r["swaps"][0][2] for r in rows])
    log(f"PAIRS: {len(po)} informative pairs of {len(rows)} deals (seen in {seen:.1%}); "
        f"v(Wayfinder) - v(Ranger) = {d.mean():+.4f} +- {d.std():.4f} (joint draws); "
        f"times the seen share {seen * d.mean():+.4f} +- {seen * d.std():.4f}; "
        f"measured paired deck difference +0.0228 +- 0.0046")
    lands = {n for n in set().union(*[set(x[1]) for x in W.values()]) if _is_land(n)}
    for arm, X, card in (("Wayfinder arm", W, "Satyr Wayfinder"), ("Ranger arm", R, "Sylvan Ranger")):
        decks = {}
        for _, (_, _, d) in X.items():
            if d not in decks:
                p = _deck_path(d, arm)
                decks[d] = Counter({k: v for k, v in _read_main(p).items()})
        games = [{"deck": d, "won": w, "drawn": dr, "age": 0} for w, dr, d in X.values()]
        do = draw_observations(games, decks, {d: "whip" for d in decks}, lands)
        td = fit(do, {"whip": "BG"})
        v = td.centred().get(("whip", card), (float("nan"), float("nan")))
        log(f"DRAWS, {arm} alone: {len(do)} centred contrasts; v({card}) relative to the identity's mean "
            f"{v[0]:+.4f} +- {math.sqrt(v[1]):.4f}")


def _is_land(name: str) -> bool:
    from tools.cluster_archetypes import is_land
    return bool(is_land([name])[0])


def _read_main(p: Path) -> Counter:
    from tools.cluster_archetypes import read_dck
    return read_dck(p)


def _deck_path(stem: str, arm: str) -> Path:
    if arm.startswith("Ranger"):
        p = OLD / "whipranger" / "decks" / f"{stem}.dck"
        if p.exists():
            return p
    return ROOT / "data/constructed/std_ktk_2014/dck" / f"{stem}.dck"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate-whip")
    a = ap.parse_args()
    {"validate-whip": cmd_validate_whip}[a.cmd](a)


if __name__ == "__main__":
    main()
