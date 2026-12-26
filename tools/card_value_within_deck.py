"""Per-card value as a WITHIN-DECK contrast -- the deck-quality-controlled ranking.

Why not the other two estimators:
  * marginal "win rate when drawn" silently absorbs DECK QUALITY. Forge's draft AI over-drafts raw
    power, so Legacy/Vintage decks holding the Power Nine win clearly less often than decks
    without -- and they lose EVEN IN GAMES WHERE THE POWER CARD NEVER APPEARED. The card
    gets blamed for the deck it landed in.
  * substituting a card into a FROZEN draw sequence (card_value_readout_matchup.py) additionally
    conditions on the whole sequence, netting out anything the card would have caused.

Here each card is judged only against ITS OWN DECK: among games played by decks containing the card,
compare games where the deck DREW it against games where it did not. Whether you draw a given card is
shuffle-randomised given the deck, so this contrast is causal and deck quality cancels exactly.

Also adjusts for DRAW DEPTH (n_drawn): longer games draw more cards and longer games are won slightly
more often, so without it a card would be credited for merely appearing in long games.

Fits, per card, a linear probability model
    won ~ drew_card + n_drawn + <deck fixed effects>
by least squares (no sklearn per CLAUDE.md), and reports the drew_card coefficient in win-rate points.

    python -m tools.card_value_within_deck --min-drew 12 --top-n 20
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn_v2/obs.jsonl")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/deckbuild/cube_opener_v2/manifest.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn_v2/card_values_within_deck.csv")
    ap.add_argument("--compare", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn_v2/card_values.csv",
                    help="substitution-readout values to correlate against (optional)")
    ap.add_argument("--min-drew", type=int, default=12, help="min games where the card was drawn")
    ap.add_argument("--min-not", type=int, default=6, help="min games (same decks) where it was NOT drawn")
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    cat = {c["name"]: c.get("segment", "") for c in json.load(args.catalog.open(encoding="utf-8"))}

    def is_land(nm):
        p = cat.get(nm, "").split("|")
        return nm.lower() in BASICS or (len(p) > 1 and "land" in p[1].lower())

    def cmc(nm):
        p = cat.get(nm, "").split("|")
        try:
            import re
            return float(sum(int(x) if x.isdigit() else 1 for x in re.findall(r"\{([^}]+)\}", p[0]))) if p and p[0] else float("nan")
        except Exception:
            return float("nan")

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    deck_cube = {d["deck_id"]: d["cube_idx"] for d in man["decks"]}
    cube_name = {d["cube_idx"]: d["cube"] for d in man["decks"]}

    # seat-level rows: (deck_id, set(drawn), n_drawn, won)
    seats = []
    for line in args.obs.open(encoding="utf-8"):
        r = json.loads(line)
        if len(r.get("seats", [])) != 2:
            continue
        for s in r["seats"]:
            seats.append((s["deck_id"], set(s["drawn"]), len(s["drawn"]), 1.0 if r["winner"] == s["seat"] else 0.0))
    by_deck = defaultdict(list)
    for i, (did, drawn, nd, w) in enumerate(seats):
        by_deck[did].append(i)
    print(f"{len(seats)} seat-observations across {len(by_deck)} decks", flush=True)

    # which decks ever drew each card (a card can only be judged inside decks that contain it)
    decks_with = defaultdict(set)
    for did, drawn, nd, w in seats:
        for nm in drawn:
            decks_with[nm].add(did)

    results = []
    for nm, dids in decks_with.items():
        idxs = [i for d in dids for i in by_deck[d]]
        if len(idxs) < args.min_drew + args.min_not:
            continue
        drew = np.array([1.0 if nm in seats[i][1] else 0.0 for i in idxs])
        n_drew = int(drew.sum()); n_not = int(len(drew) - n_drew)
        if n_drew < args.min_drew or n_not < args.min_not:
            continue
        y = np.array([seats[i][3] for i in idxs])
        nd = np.array([float(seats[i][2]) for i in idxs])
        dk = [seats[i][0] for i in idxs]
        uniq = sorted(set(dk))
        if len(uniq) < 1:
            continue
        # design: intercept, drew, n_drawn(centred), deck dummies (drop first => fixed effects)
        cols = [np.ones(len(idxs)), drew, nd - nd.mean()]
        for d in uniq[1:]:
            cols.append(np.array([1.0 if x == d else 0.0 for x in dk]))
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = max(len(idxs) - X.shape[1], 1)
        s2 = float(resid @ resid) / dof
        try:
            cov = s2 * np.linalg.pinv(X.T @ X)
            se = float(np.sqrt(max(cov[1, 1], 0.0)))
        except Exception:
            se = float("nan")
        raw = float(y[drew == 1].mean() - y[drew == 0].mean())
        results.append({"card": nm, "effect": float(beta[1]), "se": se, "raw_diff": raw,
                        "n_drew": n_drew, "n_not": n_not, "n_decks": len(uniq),
                        "deck_base": float(y[drew == 0].mean()),
                        "cube": cube_name.get(deck_cube.get(uniq[0], -1), "?"),
                        "is_land": int(is_land(nm))})
    print(f"{len(results)} cards with >= {args.min_drew} drawn / >= {args.min_not} not-drawn games\n", flush=True)

    results.sort(key=lambda r: -r["effect"])
    with args.out.open("w", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        wcsv.writeheader()
        for r in results:
            wcsv.writerow(r)
    print(f"wrote {len(results)} -> {args.out}\n")

    def show(title, rows):
        print(f"=== {title} ===")
        print(f"  {'effect':>9s} {'+-95%':>7s} {'n_drew':>6s} {'deck base':>9s}  card")
        for r in rows:
            print(f"  {100*r['effect']:+8.2f}pp {100*1.96*r['se']:6.2f} {r['n_drew']:6d} {r['deck_base']:9.3f}  {r['card']}")
        print()

    show(f"TOP {args.top_n} (within-deck, deck+depth controlled)", results[:args.top_n])
    show(f"BOTTOM {args.top_n}", results[-args.top_n:])

    eff = np.array([r["effect"] for r in results])
    print(f"spread: mean {100*eff.mean():+.2f}pp  sd {100*eff.std():.2f}pp")
    lands = np.array([r["is_land"] for r in results], bool)
    if lands.sum() >= 5:
        print(f"lands mean {100*eff[lands].mean():+.2f}pp (n={lands.sum()})   "
              f"nonlands {100*eff[~lands].mean():+.2f}pp (n={(~lands).sum()})")

    if args.compare and args.compare.exists():
        sub = {r["card"]: float(r["value_pp"]) for r in csv.DictReader(args.compare.open(encoding="utf-8"))}
        pair = [(r["effect"] * 100, sub[r["card"]]) for r in results if r["card"] in sub]
        if len(pair) >= 20:
            a = np.array([p[0] for p in pair]); b = np.array([p[1] for p in pair])
            print(f"\ncorrelation with the substitution readout: r={np.corrcoef(a, b)[0,1]:+.3f} (n={len(pair)})")
            print("  (low correlation => the two estimators disagree about what 'card value' means)")


if __name__ == "__main__":
    main()
