"""Measure the CETERIS-PARIBUS slopes of the castability axes (mana value, coloured pips, P/T)
against 17lands strength -- the numbers `mtg_embed/train_light_strength.py` pins its structured
head to.

*** WHY A DEDICATED ESTIMATOR AND NOT JUST "READ THE MODEL'S COEFFICIENT" ***
The trained net prices +1 mana at roughly zero and +1 coloured pip POSITIVE (i.e. harder to cast
reads as STRONGER). Both are faithful to the population and both are the wrong quantity:

  The marginal MV slope over all cards is POSITIVE (expensive cards ARE better, they cost more because
  they DO more); controlling P/T takes it to ~zero; on vanillas, with text held fixed, it is strongly
  NEGATIVE -- the quantity we actually want.
Across 12k cards mana value predicts nothing once P/T is controlled, because expensive cards carry
better text. Pointwise MSE has no reason to fit the few text-matched cards rather than the other
thousands. The text embedding cannot be cleaned to fix this: `oracle_text_only` already strips cost,
type line and P/T, so the input really is only the textbox. The leak is SEMANTIC -- "draw four cards"
predicts six mana because that is how the card was priced.

*** THE TWO ESTIMATORS, AND WHY EACH AXIS NEEDS A DIFFERENT ONE ***

[Finding 2] TEXT-CLUSTER FIXED EFFECTS recovers mana value. Cluster cards by what their textbox says
in English, add one dummy per cluster, and read the coefficients off the WITHIN-cluster variation.
This is exact-text matching generalised to all cards, and it moves MV monotonically toward the
matched-pair value as clusters refine. It supersedes dominance-pair mining.

  Cluster with RAW, NEVER-FINE-TUNED DistilBERT. Both light encoders trained on pick-vs-pass rate,
  which is an evaluation signal -- clustering on them means partially conditioning on the OUTCOME.
  Raw DistilBERT has no Magic association, so it can only encode "is this similar as read in
  English", which is the one property a matching variable needs. Verified: it retrieves
  Tidings/Concentrate/Harmonize for every "draw N cards" probe and preserves ordinality
  (sim(d4,d5) > sim(d4,d7) > sim(d4,d1)), where the strength-tuned light encoder returns Unsummon
  and Repulse.

[Finding 3b] PIPS NEEDS PICK ORDER NET OF REALIZED POWER. Text clustering does NOT fix pips
(it barely moves across a large granularity increase) and the reason is structural: GIH win rate is
computed only over decks that PLAYED the card, so a {U}{U} card is measured exclusively inside decks
already heavy in blue, where it casts fine. That target conditions the castability penalty away.
Pick order does not -- at pick time colours are not yet locked. So:

    castability penalty = the pick-order residual after controlling for realized power

  [A] pick order alone                    power and castability tangled
  [B] pick order, controlling gih         the castability penalty (negative, significant)
  [C] take rate, controlling gih          independent replication of [B]
  [D] gih alone (castability-blind)       pure power confound, WRONG SIGN

  => mv / power / toughness come from [D]; pips comes from [B], cross-checked against [C].
     Mana value behaves oppositely to pips: its penalty is ALREADY priced into win rate and the
     pick-order residual adds nothing, so reading pips off [D] or mv off [B] both give
     the wrong answer. Do not collapse this into one regression.

[Finding 5] THE PIP PENALTY IS A DENSITY THRESHOLD, NOT A PER-PIP COST. Counting pips was the wrong
functional form, and the error was not small -- see the [SHAPE] panel, which re-derives it on every
run. Within a FIXED mana value, where no mv curvature can possibly masquerade as a colour effect,
the penalty is strong at mv=2 and then simply is not there at higher mana values. That is a
density statement -- at mv=2 an extra pip moves pips/mv from 0.5 to 1.0, while at mv=4 it moves
0.25 to 0.5 and costs nothing.

  The decisive test is a PLACEBO: 1/mv carries no colour information at all, so a pip specification
  only identifies a colour cost if it drives 1/mv to insignificance. It does not for count, pips^2
  or linear pips/mv; `max(0, pips/mv - 0.5)` collapses it to noise while itself fitting strongly.
  So what looked like MANA-VALUE CURVATURE in the raw mv level
  profile was this colour threshold all along, and the hinge is what separates the two. On ata the
  hinge fully subsumes raw count -- the shipped beta duly reports pips near zero. `pips` is kept as
  its own axis anyway, because the take-rate outcome DISAGREES (count survives there strongly) and
  pinning it to zero by fiat would bury that.

CAVEAT TO CARRY: gih is a noisy, endogenous regressor, so [B] is "revealed preference net of
realized outcome", not a clean causal castability cost, and measurement error in gih attenuates the
pips residual toward zero. The sign flip replicating on take rate is what supports it.

TRAP: DFC/adventure cards. A naive segment parse reads `Emeritus of Ideation // Ancestral Recall` as
a vanilla 5/5 for 6 mana, which alone flips the sign of the vanilla MV slope. `//` names
are excluded throughout; `CardFeatureTable` (which patches per-face costs from Forge's
cardsfolder.zip) supplies every structured value so nothing is re-parsed by hand here.

*** FUNCTIONAL FORM IS MEASURED HERE, NOT ASSUMED. *** Every axis is fitted in the units declared by
`mtg_embed.train_light_strength.CAST_TRANSFORM`, and the [SHAPE] panel re-derives those choices each
run (level dummies -> the model-free curve; a sweep of c in log(x+c), which nests logarithmic at
c->0 and linear at c->inf; then the placebo above). The verdicts are NOT uniform -- `mass` is
logarithmic on the vanilla base (small best c, better R2 than linear at equal parameter count),
`mana value` is linear (large best c, i.e. straight over the observed range), and `pip_density`
is a hinge. Assuming one shape for all three would be wrong three different ways. The chosen
transform is written into rate_axis.json, and the trainer REFUSES to load a file whose
parameterisation no longer matches, since a slope fitted on max(0,d-0.5) and applied to raw d
misprices every card in the format.

    python -m tools.estimate_rate_axis
    python -m tools.estimate_rate_axis --clusters 300 1500 4000 --out data/17lands/rate_axis.json
    python -m tools.estimate_rate_axis --no-shape        # skip the functional-form re-derivation
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_embed.parse import oracle_text_only
# one definition, shared with the head that consumes the slope this tool measures
from mtg_embed.train_light_strength import (CAST_AXES, CAST_TRANSFORM, alt_pips, apply_transform,
                                            strict_pips)

ROOT = Path(__file__).resolve().parent.parent

# indices into the structured vector (layout comment at card_features.py:286)
I_CMC, I_GENERIC = 0, 1
I_PIPS = 2          # 6 -> WUBRGC
I_TYPES = 15        # 7 -> land, creature, instant, sorcery, enchantment, artifact, planeswalker
I_POWER, I_TOUGH = 23, 24
I_HYBRID_PIPS = 34  # 6 -> WUBRGC, optional/alternative-payment colour symbols

AXES = CAST_AXES     # one definition; the head consumes exactly the axes measured here
# How the Phase-2 head recovers each axis in NATURAL units from what it is given, so a slope
# measured here can be applied there. `pips` stays a raw-cost recount rather than a slot read: it
# now AGREES with slots 2..7 (card_features' `pips` became strict on the back of this finding), and
# keeping it independent is what makes that agreement a check rather than a tautology.
AXIS_SLOT = {"mv": {"slot": I_CMC, "scale": 10.0},
             "pips": {"slot": None, "scale": 1.0, "compute": "strict_pips(mana_cost)"},
             "pip_density": {"slot": None, "scale": 1.0,
                             "compute": "strict_pips(mana_cost) / max(cmc, 1)"},
             "hybrid": {"slot": None, "scale": 1.0, "compute": "alt_pips(mana_cost)[0]"},
             "twobrid": {"slot": None, "scale": 1.0, "compute": "alt_pips(mana_cost)[1]"},
             "phyrexian": {"slot": None, "scale": 1.0, "compute": "alt_pips(mana_cost)[2]"},
             "mass": {"slot": None, "scale": 1.0, "compute": "power + toughness"},
             "defensive": {"slot": None, "scale": 1.0, "compute": "max(0, toughness - power)"},
             "aggressive": {"slot": None, "scale": 1.0, "compute": "max(0, power - toughness)"}}


def tx(card, axis):
    """A card's value on `axis` in the units its SLOPE lives in (CAST_TRANSFORM). Every design
    matrix in this file goes through here -- fitting a slope in one parameterisation and applying
    it in another is the failure mode the shared table exists to prevent.

    Diagnostic-only columns (power, toughness, asym, pips_union) are not head axes and so carry no
    entry; they pass through linearly.
    """
    return apply_transform(card[axis], CAST_TRANSFORM.get(axis, ("linear", 0.0)))


# --------------------------------------------------------------------------------------- cards

def load_cards(catalog: Path):
    """-> list of dicts with natural-unit structured values + oracle-only text, DFCs excluded."""
    feats = CardFeatureTable(catalog)
    out = []
    for c in json.loads(catalog.read_text(encoding="utf-8")):
        nm = c.get("name", "")
        if "//" in nm:                       # DFC / split / adventure -- see module docstring
            continue
        v = feats.vector(nm)
        if v[I_TYPES] > 0:                   # land: nothing to sweep on these axes
            continue
        if v[I_CMC] <= 0:                    # no cost parsed -> would anchor the intercept on junk
            continue
        cost = c.get("segment", "").split(" | ")[0]
        out.append({
            "name": nm, "key": nm.lower(),
            "mv": float(v[I_CMC] * 10.0),
            "pips": strict_pips(cost),
            # RAW density; the 0.5 hinge lives in CAST_TRANSFORM so the shape is declared in exactly
            # one place and the nonparametric panels can still bucket on the natural value
            "pip_density": strict_pips(cost) / max(float(v[I_CMC] * 10.0), 1.0),
            **dict(zip(("hybrid", "twobrid", "phyrexian"), alt_pips(cost))),
            # The SUPERSEDED union definition (hybrid {W/U} -> 2), kept only so the definition
            # check below can still show what it cost. card_features' slots 2..7 are now strict,
            # so the union has to be reconstructed as strict + the hybrid channel (slots 34..39).
            "pips_union": float(v[I_PIPS:I_PIPS + 6].sum() + v[I_HYBRID_PIPS:I_HYBRID_PIPS + 6].sum()),
            "power": float(v[I_POWER] * 10.0),
            "toughness": float(v[I_TOUGH] * 10.0),
            "mass": float(v[I_POWER] * 10.0) + float(v[I_TOUGH] * 10.0),
            "defensive": max(0.0, float(v[I_TOUGH] * 10.0) - float(v[I_POWER] * 10.0)),
            "aggressive": max(0.0, float(v[I_POWER] * 10.0) - float(v[I_TOUGH] * 10.0)),
            "creature": float(v[I_TYPES + 1]),
            "text": oracle_text_only(c.get("segment", "")),
        })
    return out


# ------------------------------------------------------------------------------- text clusters

def distilbert_embed(texts, model_name, cache: Path | None, cache_key):
    """Mean-pooled raw DistilBERT. Cached to .npy; the key file guards against a stale cache."""
    if cache and cache.exists() and cache.with_suffix(".key.json").exists():
        if json.loads(cache.with_suffix(".key.json").read_text(encoding="utf-8")) == cache_key:
            return np.load(cache)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModel, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk = AutoTokenizer.from_pretrained(model_name)
    md = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            b = tk([t or " " for t in texts[i:i + 256]], padding=True, truncation=True,
                   max_length=64, return_tensors="pt").to(device)
            h = md(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, E)
        cache.with_suffix(".key.json").write_text(json.dumps(cache_key), encoding="utf-8")
    return E


def normalize_emb(E):
    """Mean-center then L2-normalize. Mean-pooled BERT is ANISOTROPIC (every pair sits near cosine 1),
    so centering is what makes cosine distance discriminative enough to cluster on."""
    E = E - E.mean(0)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def kmeans(X, k, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), min(k, len(X)), replace=False)].copy()
    a = np.zeros(len(X), dtype=np.int64)
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        for j in range(len(C)):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    return a


# ------------------------------------------------------------------------------------ estimator

def absorb_wls(y, Z, groups, w, cluster=None):
    """Weighted least squares with group fixed effects absorbed by the within-transform.

    Absorbing rather than building dummies matters: the raw panel has ~100 formats x 5 rarities x
    thousands of text clusters, and a dense design plus an SVD rank check runs for tens of minutes.

    *** PASS `cluster` (card id) ON THE RAW PANEL. *** Each card contributes one cell per format it
    was measured in, and those cells share the card's text, cost and body -- so they are anything
    but independent draws. Classical errors treat every cell as an observation and report a
    precision the cards cannot support; the damage is worst exactly where a mechanic is rare
    (2-brid appears on a handful of cards yet classical SEs made its coefficient look decisive).
    Cluster-robust (CR0) errors on the card fix that.

    -> (beta, se) for the columns of Z only.
    """
    y = np.asarray(y, float); Z = np.asarray(Z, float); w = np.asarray(w, float)
    w = w / w.mean()
    uniq, g = np.unique(groups, return_inverse=True)
    G = len(uniq)
    sw = np.bincount(g, weights=w, minlength=G)

    def demean(A):
        A = A.reshape(len(A), -1)
        M = np.stack([np.bincount(g, weights=w * A[:, j], minlength=G) / np.maximum(sw, 1e-9)
                      for j in range(A.shape[1])], axis=1)
        return A - M[g]

    Zd, yd = demean(Z), demean(y).ravel()
    A = (Zd * w[:, None]).T @ Zd
    Ainv = np.linalg.inv(A)
    beta = Ainv @ ((Zd * w[:, None]).T @ yd)
    res = yd - Zd @ beta
    if cluster is None:
        dof = max(len(y) - G - Z.shape[1], 1)
        return beta, np.sqrt(np.diag(Ainv * ((w * res ** 2).sum() / dof)))
    _, ci = np.unique(cluster, return_inverse=True)
    nc = ci.max() + 1
    scores = (Zd * (w * res)[:, None])                       # (n, k)
    S = np.zeros((nc, Z.shape[1]))
    for j in range(Z.shape[1]):
        S[:, j] = np.bincount(ci, weights=scores[:, j], minlength=nc)
    meat = S.T @ S
    adj = nc / max(nc - 1, 1)
    return beta, np.sqrt(np.maximum(np.diag(Ainv @ meat @ Ainv) * adj, 0.0))


def fmt(beta, se, cols):
    return "  ".join(f"{c}={b:+.4f}+-{s:.4f}" for c, b, s in zip(cols, beta, se))


# ------------------------------------------------------------------------------------ panel [2]

def panel_crossset(cards, targets, clusters, granularities):
    """Finding 2: cross-set strength_shrunk ~ axes | text-cluster FE, swept over granularity."""
    print("\n" + "=" * 100)
    print("[FINDING 2] cross-set strength ~ mv + pips + P/T, with TEXT-CLUSTER fixed effects")
    print("  units: cross-set strength sd (population sd ~1.0). Higher = stronger.")
    print("=" * 100)
    res = {}
    for tgt in ("gih", "ata"):
        rows = [c for c in cards if targets.get(c["key"], {}).get(tgt) is not None]
        y = np.array([targets[c["key"]][tgt] for c in rows])
        w = np.array([1.0 / max(targets[c["key"]].get(f"{tgt}_se", 1.0), 0.05) ** 2 for c in rows])
        Z = np.column_stack([[tx(c, a) for c in rows] for a in AXES])
        print(f"\n  target {tgt}  (n={len(rows)} cards)")
        for k in granularities:
            g = (np.zeros(len(rows), dtype=np.int64) if k <= 1
                 else np.array([clusters[k][c["key"]] for c in rows]))
            b, s = absorb_wls(y, Z, g, w)
            lab = "no text control" if k <= 1 else f"{k} text clusters"
            print(f"    {lab:22s} {fmt(b, s, AXES)}")
            res[f"{tgt}@{k}"] = {a: [float(bi), float(si)] for a, bi, si in zip(AXES, b, s)}
    return res


# ----------------------------------------------------------------------------------- panel [3b]

def panel_raw(cells, clusters, k):
    """Finding 3b: raw within-format panel, the [A]-[D] decomposition.

    Everything is standardized by the mean WITHIN-FORMAT population sd so the four regressions are
    directly comparable despite living in pick-numbers / win-rate / take-rate units.
    """
    print("\n" + "=" * 100)
    print(f"[FINDING 3b] raw within-format panel  (format x rarity x {k} text clusters absorbed)")
    print("  all outcomes standardized to within-format sd. Higher = picked EARLIER / better.")
    print("=" * 100)

    def sd_of(col):
        by = {}
        for c in cells:
            by.setdefault(c["fmt"], []).append(c[col])
        return float(np.mean([np.std(v) for v in by.values() if len(v) > 30]))

    SD = {c: sd_of(c) for c in ("ata", "gih", "take")}
    print(f"  within-format sd: " + "  ".join(f"{k2}={v:.4f}" for k2, v in SD.items()))
    print(f"  cells {len(cells)}  cards {len({c['key'] for c in cells})}  "
          f"formats {len({c['fmt'] for c in cells})}")

    grp = np.array([f'{c["fmt"]}|{c["rar"]}|{int(clusters[k][c["key"]])}' for c in cells])
    w = np.array([c["n"] for c in cells], float)
    clu = np.array([c["key"] for c in cells])   # a card's per-format cells are NOT independent
    out = {}

    def run(ycol, controls, tag, note):
        y = np.array([c[ycol] for c in cells]) / SD[ycol]
        Z = np.column_stack([[(c[col] / SD["gih"] if col == "gih" else tx(c, col)) for c in cells]
                             for col in controls])
        b, s = absorb_wls(y, Z, grp, w, cluster=clu)
        print(f"\n  [{tag}] {note}\n      {fmt(b, s, controls)}")
        out[tag] = {c: [float(bi), float(si)] for c, bi, si in zip(controls, b, s)}
        return b, s

    run("ata", list(AXES), "A", "pick order alone -- power and castability TANGLED")
    bB, sB = run("ata", list(AXES) + ["gih"], "B",
                 "pick order controlling realized power  <-- pips castability penalty")
    run("take", list(AXES) + ["gih"], "C", "take rate controlling realized power -- replication")
    bD, sD = run("gih", list(AXES), "D", "gih alone -- castability-BLIND by construction")

    # Does the pip DEFINITION matter? It is worth much of the coefficient -- see strict_pips().
    print("\n  [pips definition check] same panel, swapping only how pips is counted:")
    for name, col in (("strict (used above)", "pips"),
                      ("union, SUPERSEDED (hybrid->2)", "pips_union")):
        line = []
        for tag, ycol in (("B", "ata"), ("C", "take")):
            ctl = ["mv", col, "power", "toughness", "gih"]
            y = np.array([c[ycol] for c in cells]) / SD[ycol]
            Z = np.column_stack([[(c[cc] / SD["gih"] if cc == "gih" else tx(c, cc)) for c in cells]
                                 for cc in ctl])
            b, s = absorb_wls(y, Z, grp, w, cluster=clu)
            line.append(f"[{tag}] {b[1]:+.4f}+-{s[1]:.4f} ({b[1]/max(s[1],1e-9):+.1f}s)")
        print(f"    {name:28s} " + "   ".join(line))
    return out, dict(zip(AXES, zip(bB, sB))), dict(zip(AXES, zip(bD, sD)))


# ---------------------------------------------------------------------------------- P/T basis

def panel_pt_basis(cells, clusters, k):
    """Is the NEGATIVE toughness coefficient really 'toughness is bad', or stat ASYMMETRY smeared
    across the two slots?

    (power, toughness) and (mass, asym) = (P+T, P-T) span the same space, so swapping basis cannot
    change the fit -- but it separates two things the P/T basis reports jointly: what stats are
    worth, and how much a defensive body is discounted. b_P = mass + asym, b_T = mass - asym, so a
    negative b_T needs only asym > mass; it does NOT require toughness to be worth less than nothing.

    `defensive` = max(0, T-P) adds a KINK at P=T, which is NOT in the linear span, so it tests the
    stronger reading directly: is the discount specific to over-toughness, or linear in P-T?
    Creatures only -- P/T on a noncreature is a structural zero and would anchor the fit on it.
    """
    cre = [c for c in cells if c["power"] > 0 or c["toughness"] > 0]
    for c in cre:
        c["mass"] = c["power"] + c["toughness"]
        c["asym"] = c["power"] - c["toughness"]
        c["defensive"] = max(0.0, c["toughness"] - c["power"])
        c["aggressive"] = max(0.0, c["power"] - c["toughness"])
    print("\n" + "=" * 100)
    print(f"[P/T BASIS] is the negative toughness slope really stat ASYMMETRY? ({len(cre)} creature cells)")
    print("=" * 100)

    def sd_of(col):
        by = {}
        for c in cre:
            by.setdefault(c["fmt"], []).append(c[col])
        return float(np.mean([np.std(v) for v in by.values() if len(v) > 30]))

    SD = {c: sd_of(c) for c in ("ata", "gih")}
    grp = np.array([f'{c["fmt"]}|{c["rar"]}|{int(clusters[k][c["key"]])}' for c in cre])
    w = np.array([c["n"] for c in cre], float)
    clu = np.array([c["key"] for c in cre])
    out = {}
    for ycol in ("gih", "ata"):
        y = np.array([c[ycol] for c in cre]) / SD[ycol]
        print(f"\n  target {ycol}")
        # NOTE on why the last spec drops the linear terms: max(0,T-P) - max(0,P-T) = T-P exactly,
        # so {power, toughness, defensive, aggressive} spans only 3 dimensions and is rank
        # deficient. {mass, defensive, aggressive} spans the same space with no redundancy and
        # separates the two directions, which is the question being asked.
        for label, ctl in (("power, toughness  (original)", ["mv", "pips", "power", "toughness"]),
                           ("mass, asym        (same fit)", ["mv", "pips", "mass", "asym"]),
                           ("+ defensive kink  (new d.o.f.)",
                            ["mv", "pips", "mass", "asym", "defensive"]),
                           ("mass + BOTH kinks (full shape)",
                            ["mv", "pips", "mass", "defensive", "aggressive"])):
            Z = np.column_stack([[tx(c, col) for c in cre] for col in ctl])
            b, s = absorb_wls(y, Z, grp, w, cluster=clu)
            print(f"    {label:32s} " + "  ".join(f"{c}={bi:+.4f}+-{si:.4f}"
                                                  for c, bi, si in zip(ctl, b, s)))
            out[f"{ycol}|{ctl[-1]}"] = {c: [float(bi), float(si)]
                                        for c, bi, si in zip(ctl, b, s)}
    print("\n  Read: if `mass` > 0 and `asym` > 0, stats ARE worth something and the negative\n"
          "  toughness slope is the asymmetry discount showing through the basis, not a claim\n"
          "  that toughness hurts. If `defensive` is significant, the discount is specifically\n"
          "  about EXCESS toughness rather than linear in P-T.")
    return out


# --------------------------------------------------------------------------------------- shape

def panel_shape(cells, cards, targets, segments, clusters, k):
    """Re-derive the FUNCTIONAL FORM of each axis, rather than trusting CAST_TRANSFORM's comment.

    Three questions, each with its own estimator:
      [level]     one dummy per integer level, so the response curve is read off model-free
      [curvature] sweep c in log(x+c), which nests logarithmic (c->0) and linear (c->inf)
      [placebo]   1/mv carries NO colour information, so any pip spec that leaves it significant is
                  picking up mana-value curvature rather than a colour cost

    The placebo is the load-bearing one. Raw pip count, pips^2 and linear pips/mv all leave 1/mv
    strongly significant; the 0.5 hinge collapses it to noise, which is what identifies the pip
    penalty as a density THRESHOLD and not a smooth function of anything.
    """
    print("\n" + "=" * 100)
    print("[SHAPE] is each axis linear, logarithmic, or something else?")
    print("=" * 100)
    out = {}

    def sd_of(rows, col):
        by = {}
        for c in rows:
            by.setdefault(c["fmt"], []).append(c[col])
        return float(np.mean([np.std(v) for v in by.values() if len(v) > 30]))

    SD = {c: sd_of(cells, c) for c in ("ata", "gih")}
    w = np.array([c["n"] for c in cells], float)
    clu_id = np.array([c["key"] for c in cells])
    coarse = np.array([f'{c["fmt"]}|{c["rar"]}' for c in cells])
    fine = np.array([f'{c["fmt"]}|{c["rar"]}|{int(clusters[k][c["key"]])}' for c in cells])

    # ---- [level] nonparametric mana-value profile
    lv = [L for L in range(1, 9) if sum(1 for c in cells if round(c["mv"]) == L) >= 100]
    Zd = np.column_stack([[1.0 if round(c["mv"]) == L else 0.0 for c in cells] for L in lv[1:]])
    Zx = np.column_stack([[tx(c, a) for c in cells] for a in AXES if a != "mv"])
    b, _ = absorb_wls(np.array([c["gih"] for c in cells]) / SD["gih"],
                      np.column_stack([Zd, Zx]), fine, w, cluster=clu_id)
    prof = np.concatenate([[0.0], b[:len(lv) - 1]])
    print("\n  [level] gih by mana value, one dummy per level (model-free):")
    print("    mv   " + " ".join(f"{L:>7d}" for L in lv))
    print("    coef " + " ".join(f"{p:+7.3f}" for p in prof))
    print("    n    " + " ".join(f"{sum(1 for c in cells if round(c['mv']) == L):>7d}" for L in lv))
    print("    NOTE any concavity here is suspect: low-mv cards are disproportionately pip-DENSE,")
    print("    so these dummies absorb the colour threshold unless pip_density is in the model.")
    out["mv_level"] = {str(L): float(p) for L, p in zip(lv, prof)}

    # ---- [curvature] offset sweep on EXACT-TEXT groups, where text is literally constant.
    # Deliberately NOT the vanilla-only subset: that base is a few dozen creatures and it reported
    # log-mass as a decisive win that does not replicate here.
    CURV = ("mv", "pips", "hybrid", "mass", "defensive", "aggressive")
    offs = [0.25, 0.5, 1, 2, 3, 5, 8, 15, 30, 100]
    print("\n  [curvature] exact-text groups, log(x+c): c->0 fully LOG, c->inf LINEAR")
    for tgt in ("gih", "ata"):
        rows = [c for c in cards if targets.get(c["key"], {}).get(tgt) is not None]
        for c in rows:
            c["grp"] = exact_text_key(c, segments.get(c["name"], ""))
        cnt = collections.Counter(c["grp"] for c in rows)
        v = [c for c in rows if cnt[c["grp"]] >= 2]
        if len(v) < 50:
            continue
        y = np.array([targets[c["key"]][tgt] for c in v])
        wv = np.array([1.0 / max(targets[c["key"]].get(f"{tgt}_se", 1.0), 0.05) ** 2 for c in v])
        g = np.array([c["grp"] for c in v])
        uniq, gi = np.unique(g, return_inverse=True)
        ww = wv / wv.mean()
        sw = np.bincount(gi, weights=ww, minlength=len(uniq))

        def demean(A):
            """*** R2 HAS TO BE MEASURED IN THE WITHIN-TRANSFORMED SPACE. *** absorb_wls returns
            beta for the DEMEANED problem, so `y - Z @ beta` still carries the entire fixed-effect
            component; scoring that against raw total variance drives R2 negative and makes the
            whole sweep unreadable."""
            A = np.asarray(A, float).reshape(len(g), -1)
            M = np.stack([np.bincount(gi, weights=ww * A[:, j], minlength=len(uniq))
                          / np.maximum(sw, 1e-9) for j in range(A.shape[1])], axis=1)
            return A - M[gi]

        yd = demean(y).ravel()

        def r2(cols):
            Z = np.column_stack(cols)
            bb, _ = absorb_wls(y, Z, g, wv)
            r = yd - demean(Z) @ bb
            return 1 - (ww * r ** 2).sum() / (ww * yd ** 2).sum()

        for axis in ("mv", "mass"):
            def others(a=axis):
                return [[tx(c, o) for c in v] for o in CURV if o != a]
            row = [r2([[float(np.log(c[axis] + c0)) for c in v]] + others()) for c0 in offs]
            lin = r2([[c[axis] for c in v]] + others())
            best = offs[int(np.argmax(row))]
            # A large offset is not "logarithmic" in any useful sense: log(x+30) over x in 0..20 is
            # affine to within a rounding error, so a hair of R2 there is a distinction without a
            # difference. Require BOTH a real gain and a small offset before calling it LOG.
            verdict = "LOG" if (max(row) > lin + 0.01 and best <= 8) else "LINEAR"
            print(f"    {tgt:4s} {axis:5s} c=" + " ".join(f"{c0:>6g}" for c0 in offs) + "  | linear")
            print(f"    {'':4s} {'':5s} R2=" + " ".join(f"{r:+6.3f}" for r in row) +
                  f"  | {lin:+.3f}   best c={best}   -> {verdict}")
            out[f"curv_{tgt}_{axis}"] = {"best_c": best, "r2_log": float(max(row)),
                                         "r2_linear": float(lin), "n_cards": len(v)}

    # ---- [placebo] the pip specification test
    print("\n  [placebo] pip spec fitted ALONGSIDE 1/mv, which has NO colour content.")
    print("  A spec only identifies a COLOUR cost if it drives the placebo to insignificance.")
    for c in cells:
        c["_invmv"] = 1.0 / max(c["mv"], 1.0)
        c["_pips2"] = c["pips"] ** 2
        c["_dens"] = c["pip_density"]
        c["_dens2"] = c["pip_density"] ** 2
        c["_hinge"] = max(0.0, c["pip_density"] - 0.5)
    rest = [a for a in AXES if a not in ("pips", "pip_density")]
    for grp, gname in ((coarse, "format|rarity"), (fine, f"+{k} text clusters")):
        print(f"\n    FE = {gname}   (outcome ata, controlling gih)")
        for name, col in (("count     pips", "pips"), ("convex    pips^2", "_pips2"),
                          ("density   pips/mv", "_dens"), ("density^2 (pips/mv)^2", "_dens2"),
                          ("HINGE     max(0,d-0.5)", "_hinge")):
            Z = np.column_stack([[c[col] for c in cells], [c["_invmv"] for c in cells]] +
                                [[(c[a] / SD["gih"] if a == "gih" else tx(c, a)) for c in cells]
                                 for a in rest + ["gih"]])
            b, s = absorb_wls(np.array([c["ata"] for c in cells]) / SD["ata"], Z, grp, w,
                              cluster=clu_id)
            print(f"      {name:24s} spec={b[0]:+.4f}+-{s[0]:.4f} ({b[0]/max(s[0],1e-9):+.1f}s)"
                  f"   placebo 1/mv={b[1]:+.4f}+-{s[1]:.4f} ({b[1]/max(s[1],1e-9):+.1f}s)")
            out[f"placebo_{gname}_{name.split()[0]}"] = [float(b[0]), float(s[0]),
                                                         float(b[1]), float(s[1])]

    # ---- within fixed mv: no mv curvature can exist by construction
    print("\n  [within fixed mv] pip COUNT, where mv is literally constant (FE = format|rarity)")
    for mv in (2, 3, 4, 5, 6):
        sub = [c for c in cells if round(c["mv"]) == mv]
        if len(sub) < 300:
            continue
        Z = np.column_stack([[c["pips"] for c in sub]] +
                            [[(c[a] / SD["gih"] if a == "gih" else tx(c, a)) for c in sub]
                             for a in [a for a in AXES if a not in ("mv", "pips", "pip_density")]
                             + ["gih"]])
        keep = [0] + [j for j in range(1, Z.shape[1]) if Z[:, j].std() > 1e-9]
        b, s = absorb_wls(np.array([c["ata"] for c in sub]) / sd_of(sub, "ata"), Z[:, keep],
                          np.array([f'{c["fmt"]}|{c["rar"]}' for c in sub]),
                          np.array([c["n"] for c in sub], float),
                          cluster=np.array([c["key"] for c in sub]))
        print(f"      mv={mv}  n={len(sub):5d}  pips={b[0]:+.4f}+-{s[0]:.4f} "
              f"({b[0]/max(s[0],1e-9):+.1f}s)")
        out[f"within_mv{mv}"] = [float(b[0]), float(s[0])]
    print("      Read: the penalty concentrated at mv=2 and absent at mv>=3 is what makes this a")
    print("      DENSITY threshold rather than a per-pip cost -- at mv=2 one extra pip moves")
    print("      density 0.5 -> 1.0, at mv=4 it moves 0.25 -> 0.5 and nothing happens.")

    # ---- [selection] is mv linearity survivorship?
    print("\n  [selection] gih exists only for cards that were PLAYED, so bad expensive cards are")
    print("  censored and the surviving 7-drops are the good ones -- which would flatten the top")
    print("  end whatever the truth is. TAKE RATE (n_picked/n_seen) is defined for every card ever")
    print("  SEEN, so it carries no such censoring. Same profile, both outcomes:")
    for ycol in ("gih", "take"):
        lv2 = [L for L in range(1, 9) if sum(1 for c in cells if round(c["mv"]) == L) >= 100]
        Zd2 = np.column_stack([[1.0 if round(c["mv"]) == L else 0.0 for c in cells]
                               for L in lv2[1:]])
        Zx2 = np.column_stack([[tx(c, a) for c in cells] for a in AXES if a != "mv"])
        sd2 = sd_of(cells, ycol)
        b2, _ = absorb_wls(np.array([c[ycol] for c in cells]) / sd2,
                           np.column_stack([Zd2, Zx2]), coarse, w, cluster=clu_id)
        p2 = np.concatenate([[0.0], b2[:len(lv2) - 1]])
        ns = np.sqrt([sum(1 for c in cells if round(c["mv"]) == L) for L in lv2])
        fits = {}
        for nm, f in (("linear", lambda x: x), ("log1p", np.log1p)):
            X = np.column_stack([np.ones(len(lv2)), f(np.array(lv2, float))])
            bb = np.linalg.lstsq(X * ns[:, None], p2 * ns, rcond=None)[0]
            r = p2 - X @ bb
            fits[nm] = 1 - (ns ** 2 * r ** 2).sum() / \
                (ns ** 2 * (p2 - np.average(p2, weights=ns ** 2)) ** 2).sum()
        print(f"    {ycol:5s} " + " ".join(f"{p:+6.3f}" for p in p2) +
              f"   linear R2={fits['linear']:+.3f}  log1p R2={fits['log1p']:+.3f}"
              f"  -> {'LOG' if fits['log1p'] > fits['linear'] else 'LINEAR'}")
        out[f"selection_{ycol}"] = {"levels": lv2, "profile": [float(x) for x in p2],
                                    "r2_linear": float(fits["linear"]),
                                    "r2_log": float(fits["log1p"])}
    print("    CAVEAT both ways: these cells are ALREADY the gih-filtered sample, so the difference")
    print("    above is about the OUTCOME, not the sample -- take rate reads concave even on the")
    print("    identical cards. And take rate is a bounded proportion, so part of its curvature is")
    print("    a link artifact rather than a statement about what mana is worth.")
    return out


# -------------------------------------------------------------------------------- exact-text FE

def norm_text(t: str, name: str) -> str:
    """Oracle text with the card's own name and reminder text removed. NUMBERS ARE LEFT ALONE --
    keeping "draw two" apart from "draw three" is the entire advantage over embedding clusters."""
    t = t.replace(name, "CARDNAME")
    t = re.sub(r"\([^)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def exact_text_key(card, segment):
    parts = [x.strip() for x in (segment or "").split(" | ")]
    coarse = parts[1].split("—")[0].strip().lower() if len(parts) > 1 else ""
    return f'{coarse}||{norm_text(card["text"], card["name"])}'


def panel_exact_text(cards, targets, segments, cols=("mv", "pips", "hybrid", "mass", "defensive",
                                                     "aggressive")):
    """*** THE ANCHOR FOR mv AND THE BODY AXES. Generalises the vanilla anchor, and supersedes it.***

    The vanilla anchor held text constant by using cards with NO text, which is clean but rests on
    47-58 creatures that are not representative of anything. This groups every set of cards whose
    normalised oracle text matches CHARACTER FOR CHARACTER -- "flying" across mv 1-7, "deathtouch"
    1-6, "lifelink" 2-5 -- and absorbs one fixed effect per group. Text is still literally constant
    within a group, but there are now 652 cards in 238 groups, and the vanillas are simply the
    largest single group rather than the whole sample.

    Two properties worth stating because they are why this is not circular:
      * NO EMBEDDING IS INVOLVED. Grouping is string equality, so unlike the k-means text clusters
        it cannot be contaminated by a representation that was itself trained on pick rate.
      * numbers are preserved, so "draw two" and "draw three" are different groups. Any embedding
        tight enough to separate those would be too tight to group anything else.

    It also OVERTURNED a result: on vanillas alone log-mass beat linear decisively and was briefly
    shipped. Here linear wins on both targets, so the diminishing return on body size was a
    small-sample artifact.

    DO NOT read pip_density off this panel. The target is gih-derived and therefore castability
    BLIND, and it duly reports pip density with the WRONG SIGN. Castability still comes
    from [B]; only mv and the body axes are taken from here.
    """
    print("\n" + "=" * 100)
    print("[EXACT TEXT] anchor axes from character-identical oracle text (no embedding involved)")
    print("=" * 100)
    out = {}
    for tgt in ("gih", "ata"):
        rows = [c for c in cards if targets.get(c["key"], {}).get(tgt) is not None]
        for c in rows:
            c["grp"] = exact_text_key(c, segments.get(c["name"], ""))
        cnt = collections.Counter(c["grp"] for c in rows)
        v = [c for c in rows if cnt[c["grp"]] >= 2]
        if len(v) < 50:
            continue
        y = np.array([targets[c["key"]][tgt] for c in v])
        w = np.array([1.0 / max(targets[c["key"]].get(f"{tgt}_se", 1.0), 0.05) ** 2 for c in v])
        g = np.array([c["grp"] for c in v])
        Z = np.column_stack([[tx(c, a) for c in v] for a in cols])
        b, s = absorb_wls(y, Z, g, w)
        print(f"\n  {tgt}: {len(v)} cards in {len(set(g))} groups "
              f"(vanillas are {sum(1 for c in v if c['grp'].endswith('||'))} of them)")
        print(f"    {fmt(b, s, cols)}")
        out[tgt] = {a: [float(bi), float(si)] for a, bi, si in zip(cols, b, s)}

        van = [c for c in v if c["grp"].endswith("||")]
        if len(van) >= 20:
            # A vanilla has no hybrid symbols at all, so that column is structurally zero on this
            # subset and the design is singular. Drop whatever does not vary here rather than
            # skipping the comparison -- it is the number the shipped anchor used to come from.
            vcols = [a for a in cols if np.std([tx(c, a) for c in van]) > 1e-9]
            Zv = np.column_stack([[tx(c, a) for c in van] for a in vcols])
            bv, sv = absorb_wls(np.array([targets[c["key"]][tgt] for c in van]), Zv,
                                np.zeros(len(van), dtype=np.int64),
                                np.array([1.0 / max(targets[c["key"]].get(f"{tgt}_se", 1.0),
                                                    0.05) ** 2 for c in van]))
            print(f"    vanillas only (n={len(van)}, the SUPERSEDED anchor):\n    "
                  f"{fmt(bv, sv, vcols)}")
            out[f"{tgt}_vanilla_only"] = {a: [float(bi), float(si)]
                                          for a, bi, si in zip(vcols, bv, sv)}
    return out


# ------------------------------------------------------------------------------------- anchors

def anchors(cards, targets, strength_files):
    """Validation anchors -- never training data. The fine-cluster estimate should approach these."""
    print("\n" + "=" * 100)
    print("[ANCHORS] independent checks the regression should approach")
    print("=" * 100)
    out = {}

    van = [c for c in cards if not c["text"].strip() and c["creature"] > 0
           and targets.get(c["key"])]
    for c in van:
        c["mass"] = c["power"] + c["toughness"]
        c["defensive"] = max(0.0, c["toughness"] - c["power"])
        c["aggressive"] = max(0.0, c["power"] - c["toughness"])
    print(f"\n  true vanilla creatures with targets: {len(van)}  (text is literally constant here,")
    print("  so this is the cleanest identification available -- but it must be fit in the SAME")
    print("  basis as the panel, or the linear terms absorb the kink and the two look contradictory)")
    for tgt in ("gih", "ata"):
        v = [c for c in van if targets[c["key"]].get(tgt) is not None]
        if len(v) < 20:
            continue
        y = np.array([targets[c["key"]][tgt] for c in v])
        w = np.array([1.0 / max(targets[c["key"]].get(f"{tgt}_se", 1.0), 0.05) ** 2 for c in v])
        for cols in (("mv", "power", "toughness"), ("mv", "mass", "defensive", "aggressive")):
            Z = np.column_stack([[tx(c, a) for c in v] for a in cols])
            b, s = absorb_wls(y, Z, np.zeros(len(v), dtype=np.int64), w)
            print(f"    {tgt:4s} n={len(v):3d}  {fmt(b, s, cols)}")
            out[f"vanilla_{tgt}_{len(cols)}"] = {a: [float(bi), float(si)]
                                                 for a, bi, si in zip(cols, b, s)}

    # Arena rebalanced pairs: A-X vs X, both measured independently by 17lands. build_strength_targets
    # drops A- cards from the POINTWISE targets (correctly -- they are different cards); they are
    # only ever used here, as a held-out sign check.
    S = {}
    for tag, path in strength_files.items():
        if path.exists():
            for line in path.open(encoding="utf-8"):
                r = json.loads(line)
                S.setdefault(r["card"].lower(), {})[tag] = r["strength_shrunk"]
    by_name = {c["key"]: c for c in cards}
    reb = []
    raw = {c["name"]: c for c in cards}
    for nm in list(raw):
        if not nm.startswith("A-"):
            continue
        base = nm[2:]
        a, b_ = raw.get(nm), raw.get(base)
        if not a or not b_ or a["text"] != b_["text"]:
            continue
        if (a["mv"], a["pips"], a["power"], a["toughness"]) == \
           (b_["mv"], b_["pips"], b_["power"], b_["toughness"]):
            continue
        sa, sb = S.get(a["key"], {}), S.get(b_["key"], {})
        if "gih" not in sa or "gih" not in sb:
            continue
        cheaper = a if a["mv"] < b_["mv"] else (b_ if b_["mv"] < a["mv"] else None)
        bigger = None
        if cheaper is None:
            if a["power"] + a["toughness"] != b_["power"] + b_["toughness"]:
                bigger = a if a["power"] + a["toughness"] > b_["power"] + b_["toughness"] else b_
        better = cheaper or bigger
        if better is None:
            continue
        worse = b_ if better is a else a
        reb.append((base, S[better["key"]]["gih"] - S[worse["key"]]["gih"]))
    ok = sum(1 for _, d in reb if d > 0)
    print(f"\n  Arena rebalance pairs (same text, cost or body changed): {len(reb)}")
    for nm, d in sorted(reb, key=lambda t: -t[1]):
        print(f"    {nm[:40]:40s}  better-minus-worse gih {d:+.2f}  {'OK' if d > 0 else 'WRONG SIGN'}")
    if reb:
        print(f"  sign accuracy {ok}/{len(reb)}")
        out["rebalance_sign"] = [ok, len(reb)]
    return out


# ------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--card-stats", type=Path, default=ROOT / "data/17lands/card_stats_all.jsonl")
    ap.add_argument("--clusters", type=int, nargs="+", default=[1, 300, 1500, 4000])
    ap.add_argument("--pips-clusters", type=int, default=1500,
                    help="granularity used for the [A]-[D] panel")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--emb-cache", type=Path, default=ROOT / "data/17lands/oracle_distilbert.npy")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/rate_axis.json")
    ap.add_argument("--min-gih-n", type=int, default=200)
    ap.add_argument("--anchor-target", default="gih", choices=["gih", "ata"],
                    help="which target's vanilla-anchor slopes to pin mv/mass/defensive/aggressive to")
    ap.add_argument("--min-cards", type=int, default=50,
                    help="an axis carried by fewer distinct cards than this is pinned to 0 rather "
                         "than to an unreliable coefficient (few-cluster bias)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shape", action="store_true",
                    help="skip the [SHAPE] panel that re-derives each axis's functional form")
    args = ap.parse_args()

    cards = load_cards(args.catalog)
    segments = {c.get("name", ""): c.get("segment", "")
                for c in json.loads(args.catalog.read_text(encoding="utf-8"))}
    print(f"catalog: {len(cards)} costed nonland cards (DFC/split excluded)", flush=True)

    targets = {}
    for line in args.strength.open(encoding="utf-8"):
        r = json.loads(line)
        targets[r["card"].lower()] = r

    by_key = {c["key"]: c for c in cards}
    cells = []
    for line in args.card_stats.open(encoding="utf-8"):
        r = json.loads(line)
        card = by_key.get(r["card"].lower())
        if card is None:
            continue
        if not r.get("ata") or not r.get("n_picked") or not r.get("n_seen"):
            continue
        if r.get("gih_wr") is None or (r.get("n_gih") or 0) < args.min_gih_n:
            continue
        # ata is a PICK NUMBER (lower = taken earlier), so negate to make "higher = better"
        # match the other two outcomes and the strength scale
        cells.append({"key": card["key"], "fmt": f"{r['expansion']}|{r['event_type']}",
                      "rar": r.get("rarity", "?"), "ata": -r["ata"], "gih": r["gih_wr"],
                      "take": r["n_picked"] / r["n_seen"], "n": float(r["n_picked"]),
                      # power/toughness are no longer AXES (the head uses mass + the two kinks)
                      # but the [P/T BASIS] panel refits in the old basis to show what it hid
                      **{a: card[a] for a in (*AXES, "pips_union", "power", "toughness")}})

    # embed every card we might cluster, once
    need = sorted({c["key"] for c in cards})
    # stable digest, NOT hash(): Python randomizes string hashes per process, so a hash()-keyed
    # cache would miss every run and re-embed 12k cards for nothing
    digest = hashlib.sha1("\n".join(need).encode("utf-8")).hexdigest()
    E = distilbert_embed([by_key[k]["text"] for k in need], args.model, args.emb_cache,
                         {"model": args.model, "n": len(need), "sha1": digest})
    E = normalize_emb(E)
    clusters = {}
    for k in set(args.clusters) | {args.pips_clusters}:
        if k <= 1:
            continue
        clusters[k] = dict(zip(need, kmeans(E, k, seed=args.seed)))
        print(f"  k-means k={k}: {len(set(clusters[k].values()))} non-empty clusters", flush=True)

    cross = panel_crossset(cards, targets, clusters, args.clusters)
    raw, B, D = panel_raw(cells, clusters, args.pips_clusters)
    pt = panel_pt_basis(cells, clusters, args.pips_clusters)
    shape = ({} if args.no_shape
             else panel_shape(cells, cards, targets, segments, clusters, args.pips_clusters))
    exact = panel_exact_text(cards, targets, segments)
    anc = anchors(cards, targets, {
        "gih": ROOT / "data/17lands/card_strength.jsonl",
        "ata": ROOT / "data/17lands/card_strength_ata.jsonl"})

    # ---- the deliverable: one slope per axis, each from the regression that can SEE it
    # Axes carried by too few cards get pinned to 0 rather than to a number. With ~12 distinct
    # cards even cluster-robust SEs are unreliable (CR0 is badly biased at few clusters), so a
    # tight-looking coefficient there is an artifact. 0 is also the right prior for {2/W} and
    # {W/P}: both are payable WITHOUT the colour, so neither is a colour requirement at all.
    # Per-axis source, because no single regression identifies all of them:
    #   pips/hybrid/twobrid/phyrexian <- [B], the only panel where castability is visible at all
    #                                     (gih conditions it away and reports pips with the WRONG sign)
    #   mv/mass/defensive/aggressive  <- the VANILLA anchor, where text is literally constant. The
    #                                     panel's 1500 text clusters hold only a few cards each, which
    #                                     leaves within-cluster text variation correlated with the
    #                                     body and attenuates these toward 0 (it reports mass near 0,
    #                                     i.e. "a 4/4 is no better than a 2/2", which the anchor
    #                                     rejects decisively).
    # mv and the body axes come from EXACT-TEXT groups, which supersedes the vanilla anchor: same
    # "text held constant" identification, many times the cards, no embedding, and a base that is not
    # a few dozen creatures with empty rules boxes. The vanilla numbers are still printed above for
    # comparison -- they differ enough to matter.
    ANCHOR_AXES = ("mv", "mass", "defensive", "aggressive")
    van = exact.get(args.anchor_target, {})
    n_cards = {a: len({c["key"] for c in cards if c[a] > 0}) for a in AXES}
    beta = {}
    for a in AXES:
        if a in ANCHOR_AXES and a in van:
            src, (b, s) = f"exact/{args.anchor_target}", van[a]
        else:
            src, (b, s) = "B", B[a]
        ident = n_cards[a] >= args.min_cards
        beta[a] = {"slope": float(b) if ident else 0.0, "se": float(s), "source": src,
                   "identified": bool(ident), "n_cards": n_cards[a],
                   "measured_slope": float(b), "input": AXIS_SLOT[a],
                   # the parameterisation the slope was FITTED in; train_light_strength refuses to
                   # load this file if its CAST_TRANSFORM no longer matches
                   "transform": list(CAST_TRANSFORM[a])}
    print("\n" + "=" * 100)
    print("[BETA] per-axis slope, each read off the regression that can identify it")
    print("=" * 100)
    print(f"  {'axis':11s}{'slope':>9s}{'se':>9s}{'cards':>7s}  source  note")
    note = {
            "pips": "raw count -- expect ~0: the density hinge subsumes it on ata",
            "pip_density": "max(0, pips/mv - 0.5): the threshold that kills the 1/mv placebo",
            "hybrid": "a castability BONUS: goes in more decks than a strict pip",
            "twobrid": "{2/W} payable with generic -- no colour requirement",
            "phyrexian": "{W/P} payable with life -- no colour requirement",
            "mass": "P+T linear: log looked better on vanillas alone, did not replicate",
            "mv": "exact-text anchor; the k-means panel attenuates this ~5x",
            "defensive": "max(0,T-P): a 2/5 is discounted",
            "aggressive": "max(0,P-T): a 5/2 is discounted too -- square stats win"}
    for a in AXES:
        d = beta[a]
        flag = "" if d["identified"] else f"  PINNED 0 (measured {d['measured_slope']:+.3f}, too few cards)"
        kind, p = CAST_TRANSFORM[a]
        form = {"linear": "x", "log": f"log(x+{p:g})", "pow": f"x^{p:g}",
                "hinge": f"max(0,x-{p:g})"}[kind]
        print(f"  {a:12s}{d['slope']:+9.4f}{d['se']:9.4f}{d['n_cards']:7d}  [{d['source']}] "
              f"{form:14s} {note[a]}{flag}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"beta": beta, "crossset_panel": cross, "raw_panel": raw, "pt_basis": pt, "anchors": anc,
         "shape": shape,
         "config": {"clusters": args.clusters, "pips_clusters": args.pips_clusters,
                    "model": args.model, "min_gih_n": args.min_gih_n, "seed": args.seed,
                    "transform": {a: list(CAST_TRANSFORM[a]) for a in AXES}}},
        indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
