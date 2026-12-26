"""What does a HUMAN's draft pool look like, by colour concentration? The baseline for our drafter.

*** WHY THIS IS A BASELINE: POOL TOP-2 IS NOT A SKILL AXIS FOR HUMANS. *** The per-rank table this
prints shows how flat it is across the ladder: humans of every rank end up with most of their pool
in two colours. That is exactly what makes it a good detector -- a drafter that sits well below the
WORST human bracket has lost colour discipline, and a drop there is walking AWAY from the whole
human distribution rather than regressing to a human mean. Compare our drafter with
`tools/pool_concentration.py`, which uses the same metric.

*** TWO TRAPS IN THE DUMP THAT SILENTLY GIVE A WRONG ANSWER. ***
 1. Card names contain COMMAS ("Alania, Divergent Storm"), so the header must be parsed with a real
    csv reader. A naive split turns one pool_ column into two junk ones.
 2. Pack size is NOT 15 and NOT constant across sets -- BLB Play Boosters give pick_number 0..12,
    so filtering on `pick_number == 14` matched ZERO rows and silently reported n=0. Take the LAST
    ROW PER draft_id instead (rows for a draft are contiguous, so it streams).

Format caveat when comparing: Play Booster pools are smaller than M10-M15's 45 cards (the tool
prints the mean pool size). More picks means a longer off-colour tail, so a like-for-like M10-M15
human baseline sits somewhat below what this prints. Gold cards count toward BOTH colours here, the
same convention our own measurement uses.

    .venv\\Scripts\\python.exe -m tools.human_pool_concentration --expansion BLB
"""
import argparse
import collections
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WUBRG = "WUBRG"
RANKS = ["mythic", "diamond", "platinum", "gold", "silver", "bronze"]


def colour_map(expansion: str, stats: Path) -> dict[str, str]:
    out = {}
    for line in stats.open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("expansion") == expansion and d.get("card"):
            out[d["card"]] = d.get("color") or ""
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expansion", default="BLB")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--limit", type=int, default=8000, help="drafts to measure")
    ap.add_argument("--data", type=Path, default=ROOT / "data/17lands")
    a = ap.parse_args()

    col = colour_map(a.expansion, a.data / "card_stats_all.jsonl")
    src = a.data / "draft_data" / f"draft_data_public.{a.expansion}.{a.event}.csv.gz"
    if not col or not src.exists():
        raise SystemExit(f"missing colour map ({len(col)} cards) or {src}")

    by_rank: dict[str, list] = collections.defaultdict(list)
    allv, sizes = [], []

    def emit(row, idx, pool_cols):
        cnt = np.zeros(5)
        tot = 0
        for i, name in pool_cols:
            q = row[i]
            if q and q != "0":
                qq = int(q)
                tot += qq
                for c in col.get(name, ""):
                    k = WUBRG.find(c)
                    if k >= 0:
                        cnt[k] += qq
        tot += 1
        for c in col.get(row[idx["pick"]], ""):
            k = WUBRG.find(c)
            if k >= 0:
                cnt[k] += 1
        if cnt.sum() > 0:
            v = float(np.sort(cnt)[-2:].sum() / cnt.sum())
            allv.append(v)
            by_rank[row[idx["rank"]]].append(v)
            sizes.append(tot)

    with gzip.open(src, "rt", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        idx = {h: i for i, h in enumerate(hdr)}
        pool_cols = [(i, h[len("pool_"):]) for h, i in idx.items() if h.startswith("pool_")]
        idr = idx["draft_id"]
        cur = prev = None
        for row in rd:
            if cur is not None and row[idr] != cur:      # LAST row of the previous draft
                emit(prev, idx, pool_cols)
                if len(allv) >= a.limit:
                    break
            cur, prev = row[idr], row

    print(f"{a.expansion} {a.event}: {len(allv)} drafts, mean pool {np.mean(sizes):.1f} cards")
    print(f"{'rank':12s} {'n':>6s} {'pool top-2':>11s}")
    for r in RANKS:
        v = by_rank.get(r)
        if v:
            print(f"{r:12s} {len(v):6d} {np.mean(v):11.4f}")
    top = [x for r in ("mythic", "diamond") for x in by_rank.get(r, [])]
    if top:
        print(f"\nTOP SKILL (mythic+diamond) n={len(top):6d}  {np.mean(top):.4f}")
    print(f"ALL HUMANS                 n={len(allv):6d}  {np.mean(allv):.4f}")


if __name__ == "__main__":
    main()
