"""Fit the pooled cube opener-value data (tools/collect_cube_opener_value.py's obs.jsonl).

--mode linear : the clean causal identifier. Opener membership is randomized by the shuffle, so
    regressing win on the opener's aggregate structured features (with per-cube difficulty + play/draw
    covariates) gives CAUSAL coefficients. The headline test the whole cube exercise was for: does the
    cross-cube power spread finally pull mana value (expected NEGATIVE) apart from power/toughness
    (expected POSITIVE), which single-power-level data couldn't. Linear-probability OLS (no sklearn
    dependency); features z-scored so coefficients are comparable.

Sub-7 (mulligan) openers are excluded (structural win penalty unrelated to the cards).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mtg_deckbuild.card_features import CardFeatureTable

BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}


def opener_summary(names, feats: CardFeatureTable):
    """Aggregate an opening hand into interpretable, causally-separable features. Note: noncreature-
    spell count is deliberately OMITTED -- lands + creatures + spells == 7 for every kept-7 hand, so
    including all three is perfectly collinear with the intercept (singular design). Spells is the
    implicit reference."""
    n_land = n_cre = 0
    tot_cmc = tot_pow = tot_tou = 0.0
    for nm in names:
        low = nm.lower()
        f = feats.features(nm)
        is_land = low in BASICS or (f and ("land" in f.types or f.is_basic))
        if is_land:
            n_land += 1
            continue
        if f and "creature" in f.types:
            n_cre += 1
            tot_pow += f.power
            tot_tou += f.toughness
        if f:
            tot_cmc += f.cmc
    # power+toughness folded into one "body" feature: P and T are near-collinear across creatures,
    # so separate coefficients suffer suppression (one goes +, the other -); their sum is the
    # meaningful, identifiable "how big are my creatures" signal.
    return [n_land, n_cre, tot_cmc, tot_pow + tot_tou]


FEAT_NAMES = ["lands", "creatures", "total_MV", "total_body_PplusT"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("linear",), default="linear")
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_opener/obs.jsonl")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    args = ap.parse_args()

    feats = CardFeatureTable(args.catalog)
    rows = [json.loads(l) for l in args.obs.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("opener")]            # keep mulligans; hand size is a covariate
    cubes = sorted({r["cube_idx"] for r in rows})
    print(f"{len(rows)} observations (incl. mulligans) across {len(cubes)} cubes", flush=True)

    X_feat = np.array([opener_summary(r["opener"], feats) for r in rows], dtype=float)  # (N, 6)
    y = np.array([r["won"] for r in rows], dtype=float)
    # covariates: play/draw + opening hand size (mulligan depth), so sub-7 hands aren't discarded
    on_play = np.array([[r.get("on_play") or 0, r.get("hand_size", 7) - 7] for r in rows], dtype=float)
    # per-cube dummies (drop the first cube as reference) = format difficulty
    cube_d = np.zeros((len(rows), len(cubes) - 1))
    idx = {c: i for i, c in enumerate(cubes)}
    for r_i, r in enumerate(rows):
        j = idx[r["cube_idx"]]
        if j > 0:
            cube_d[r_i, j - 1] = 1.0

    # z-score the opener features so coefficients compare directly
    mu, sd = X_feat.mean(0), X_feat.std(0) + 1e-9
    Xz = (X_feat - mu) / sd
    X = np.hstack([np.ones((len(rows), 1)), Xz, on_play, cube_d])
    names = ["intercept"] + FEAT_NAMES + ["on_play", "hand_size"] + [f"cube{c}" for c in cubes[1:]]

    # linear-probability OLS + coefficient SEs
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(rows) - X.shape[1]
    sigma2 = (resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))

    print("\n=== CAUSAL opener-value coefficients (linear-probability, per +1 SD; z = coef/SE) ===")
    print(f"{'feature':20s} {'coef(pp)':>9s} {'SE(pp)':>7s} {'z':>7s}")
    for i, nm in enumerate(names):
        if nm.startswith("cube") or nm == "intercept":
            continue
        print(f"{nm:20s} {100*beta[i]:>+8.2f} {100*se[i]:>7.2f} {beta[i]/se[i]:>+7.2f}")
    print("\n  (format-difficulty cube terms omitted above; they absorb per-cube win-rate baselines)")
    print("  HEADLINE: total_MV should be NEGATIVE, total_power / total_toughness POSITIVE, and")
    print("            separable -- that's the cross-cube spread decorrelating cost from body.")
    print(f"\n  raw feature means (per opener): " +
          "  ".join(f"{FEAT_NAMES[k]}={mu[k]:.2f}" for k in range(len(FEAT_NAMES))))


if __name__ == "__main__":
    main()
