"""Model-free check: how much does simply DRAWING LANDS decide the game?

With the (since fixed) dict-collapse bug every cube deck was ~26 cards
with ~4 lands, so games were decided almost entirely by who drew their handful of lands -- which is
why every card-value readout put lands on top. That was a faithful reading of a broken world.

This measures the effect WITHOUT any trained model, so it can't be confounded by modelling choices:
  - land fraction of each seat's opener and of everything they ever drew
  - win rate split by lands-in-opener
  - point-biserial correlation between (lands drawn) and (won)
Run it on the old and new collections and compare -- a healthy 40-card/17-land format should show a
much weaker land->win relationship (lands still matter, but they stop being the whole game).

    python -m tools.check_land_dominance --obs data/deckbuild/cube_everdrawn/obs.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, nargs="+", required=True, help="one or more obs.jsonl to compare")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    args = ap.parse_args()

    cat = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}

    def is_land(nm):
        parts = cat.get(nm, {}).get("segment", "").split("|")
        return nm.lower() in BASICS or (len(parts) > 1 and "land" in parts[1].lower())

    land_cache = {}

    def land(nm):
        if nm not in land_cache:
            land_cache[nm] = is_land(nm)
        return land_cache[nm]

    for path in args.obs:
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if len(r.get("seats", [])) == 2]
        op_frac, dr_frac, by_open = [], [], defaultdict(list)
        nl_drawn, won = [], []
        for r in rows:
            for s in r["seats"]:
                w = 1 if r["winner"] == s["seat"] else 0
                op = list(s["opener"]); dr = list(s["drawn"])
                lo = sum(1 for nm in op if land(nm))
                ld = sum(1 for nm in dr if land(nm))
                op_frac.append(lo / max(len(op), 1)); dr_frac.append(ld / max(len(dr), 1))
                by_open[lo].append(w)
                nl_drawn.append(ld); won.append(w)
        nl_drawn = np.array(nl_drawn, float); won = np.array(won, float)
        r_pb = float(np.corrcoef(nl_drawn, won)[0, 1]) if nl_drawn.std() > 0 else float("nan")
        print(f"\n=== {path} ===")
        print(f"  {len(rows)} games ({2*len(rows)} seat-observations)")
        print(f"  opener land fraction   mean {100*np.mean(op_frac):.1f}%")
        print(f"  ever-drawn land frac   mean {100*np.mean(dr_frac):.1f}%")
        print(f"  corr(lands ever drawn, won)  r={r_pb:+.3f}   <- how much drawing lands decides games")
        print("  win rate by lands in opening hand:")
        for k in sorted(by_open):
            v = by_open[k]
            if len(v) >= 15:
                print(f"    {k} lands: n={len(v):5d}  win={np.mean(v):.3f}")


if __name__ == "__main__":
    main()
