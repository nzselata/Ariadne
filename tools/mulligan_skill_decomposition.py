"""Does the skill->mulligan gradient come from better DECKS or better JUDGMENT?

Humans mulligan monotonically less as skill rises. Two mechanisms predict that equally well:

  (a) JUDGMENT -- stronger players apply a different keep threshold to the same hand.
  (b) DECKS    -- stronger players build better manabases/curves, so their decks deal keepable
                  hands more often, with identical judgment.

Identification. Every game had a first seven drawn from a KNOWN deck, so the prior over its land
count is exactly hypergeometric. For a k=0 game the recorded hand IS that first seven; for a k>=1
game the first seven was thrown back and is unobserved. Therefore

    acceptance(L) = #(k=0 games whose hand has L lands) / SUM_games P_hypergeom(L | that game's deck)

recovers P(keep | L lands) non-parametrically, per skill band, WITHOUT ever seeing a mulliganed
hand. The denominator runs over all games -- mulliganed ones included -- which is what makes it work.

Given acceptance curves and priors per band, an Oaxaca decomposition splits the gap:

    rate_s - rate_w = SUM_L [prior_s(L) - prior_w(L)] * acc_w(L)      <- DECK term
                    + SUM_L prior_s(L) * [acc_s(L) - acc_w(L)]        <- JUDGMENT term

Caveat this does NOT resolve: land count is the dominant axis of hand keepability but not the only
one (colour access, curve, spell quality). A gap that lands in the "judgment" term could still be a
deck property this measure is blind to. It bounds the land-mediated share, which is the part the
deck story leans on hardest.

    python -m tools.mulligan_skill_decomposition
"""
from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_az.mulligan_features import build_land_lookup

HAND = 7
BANDS = [(0.00, 0.45, "weak   <0.45"),
         (0.45, 0.55, "mid  .45-.55"),
         (0.55, 0.65, "good .55-.65"),
         (0.65, 1.01, "strong >=0.65")]


def hypergeom_table(max_deck: int = 64) -> dict[tuple[int, int], np.ndarray]:
    """(deck_size, n_lands) -> pmf over land count in an opening seven."""
    cache: dict[tuple[int, int], np.ndarray] = {}
    for n in range(HAND, max_deck + 1):
        denom = comb(n, HAND)
        for d in range(0, n + 1):
            pmf = np.zeros(HAND + 1)
            for L in range(0, HAND + 1):
                if L <= d and HAND - L <= n - d:
                    pmf[L] = comb(d, L) * comb(n - d, HAND - L) / denom
            cache[(n, d)] = pmf
    return cache


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "17lands" / "mulligan")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    args = ap.parse_args()

    import json
    land_lookup = build_land_lookup(args.catalog)
    hyp = hypergeom_table()

    nb = len(BANDS)
    expected = np.zeros((nb, HAND + 1))   # expected first-hand land counts over ALL games
    kept = np.zeros((nb, HAND + 1))       # observed kept-at-seven hands (k == 0)
    games = np.zeros(nb)
    mulls = np.zeros(nb)
    deck_lands_sum = np.zeros(nb)

    for p in sorted(args.data.glob("*.npz")):
        tag = p.stem
        pool = json.loads((args.data / f"{tag}.pool.json").read_text(encoding="utf-8"))["cards"]
        is_land = np.array([land_lookup.get(n.lower(), False) for n in pool], dtype=bool)

        z = np.load(p)
        v = z["valid"].astype(bool)
        if not v.any():
            continue
        skill = z["skill_bucket"][v]
        k = z["num_mulligans"][v]
        hand = z["hand"][v]
        ref = z["deck_ref"][v]
        deck = z["deck_cards"]

        # Per-deck land count and size, then per-game via the ref.
        dmask = deck >= 0
        dl = np.where(dmask, is_land[np.clip(deck, 0, len(is_land) - 1)], False).sum(1)
        dn = dmask.sum(1)
        g_lands, g_size = dl[ref], dn[ref]

        hmask = hand >= 0
        h_lands = np.where(hmask, is_land[np.clip(hand, 0, len(is_land) - 1)], False).sum(1)

        for bi, (lo, hi, _) in enumerate(BANDS):
            sel = np.isfinite(skill) & (skill >= lo) & (skill < hi)
            if not sel.any():
                continue
            games[bi] += sel.sum()
            mulls[bi] += (k[sel] > 0).sum()
            deck_lands_sum[bi] += g_lands[sel].sum()

            # Expected first-hand land distribution: every game contributes its deck's prior,
            # including games that went on to mulligan.
            pairs = np.stack([g_size[sel], g_lands[sel]], axis=1)
            uniq, cnts = np.unique(pairs, axis=0, return_counts=True)
            for (n_, d_), cnt in zip(uniq, cnts):
                expected[bi] += hyp[(int(n_), int(d_))] * cnt

            k0 = sel & (k == 0)
            if k0.any():
                counts = np.bincount(h_lands[k0], minlength=HAND + 1)[:HAND + 1]
                kept[bi] += counts

    acc = np.divide(kept, expected, out=np.zeros_like(kept), where=expected > 0)
    prior = expected / expected.sum(1, keepdims=True)

    print(f"\n{'band':>14} {'games':>12} {'mull rate':>10} {'deck lands':>11}")
    for bi, (_, _, name) in enumerate(BANDS):
        print(f"{name:>14} {int(games[bi]):12,} {mulls[bi]/games[bi]:10.4f} "
              f"{deck_lands_sum[bi]/games[bi]:11.2f}")

    print(f"\nP(keep | hand land count), by skill band  [the JUDGMENT curve]")
    print(f"{'lands':>6}" + "".join(f"{n.split()[0]:>10}" for _, _, n in BANDS))
    for L in range(HAND + 1):
        if expected[:, L].min() < 500:
            continue
        print(f"{L:6d}" + "".join(f"{acc[bi, L]:10.3f}" for bi in range(nb)))

    print(f"\nP(hand has L lands), by skill band  [the DECK curve]")
    print(f"{'lands':>6}" + "".join(f"{n.split()[0]:>10}" for _, _, n in BANDS))
    for L in range(HAND + 1):
        if expected[:, L].min() < 500:
            continue
        print(f"{L:6d}" + "".join(f"{prior[bi, L]:10.4f}" for bi in range(nb)))

    # Oaxaca: weakest band vs strongest.
    w, s = 0, nb - 1
    keep_w, keep_s = (prior[w] * acc[w]).sum(), (prior[s] * acc[s]).sum()
    deck_term = ((prior[s] - prior[w]) * acc[w]).sum()
    judg_term = (prior[s] * (acc[s] - acc[w])).sum()
    total = keep_s - keep_w
    print(f"\n=== Decomposition: {BANDS[w][2].strip()} -> {BANDS[s][2].strip()} ===")
    print(f"  keep rate {keep_w:.4f} -> {keep_s:.4f}   (total {total:+.4f})")
    print(f"  DECK term     {deck_term:+.4f}  ({deck_term/total*100:5.1f}% of the gap)")
    print(f"  JUDGMENT term {judg_term:+.4f}  ({judg_term/total*100:5.1f}% of the gap)")
    print("\n  Land count is the dominant keepability axis but not the only one, so the JUDGMENT")
    print("  term is an upper bound on judgment -- it absorbs any deck property this is blind to.")


if __name__ == "__main__":
    main()
