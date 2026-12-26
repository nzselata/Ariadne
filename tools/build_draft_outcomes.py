"""Per-draft match outcomes (wins/losses/rank) for the 17lands draft dumps.

*** WHY A SIDE FILE AND NOT A COLUMN IN picks/*.npz. ***
The pick stores carry no draft_id, so there is nothing to join an outcome onto. Regenerating them
with an extra column means recompressing 125 multi-GB files. The drafts appear CONTIGUOUSLY and in
the same order in both the CSV and the npz, so an index-aligned side file is equivalent -- provided
the draft COUNT matches, which is checked rather than assumed (see verify_alignment). That check is
the whole safety argument: build_17lands_picks drops short/unparseable rows, and if it ever dropped
the row that starts a draft, two drafts would silently merge and every outcome after it would be
attached to the wrong draft.

Outcome semantics: Premier Draft runs until 7 wins or 3 losses, so `wins` is a censored 0..7 count
and is the natural "how far did this deck get" measure.

    python -m tools.build_draft_outcomes --only FDN BLB
    python -m tools.build_draft_outcomes            # all sets
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.build_17lands_picks import RANK_TO_CODE  # noqa: E402

csv.field_size_limit(10_000_000)


def scan(path: Path):
    """-> (wins, losses, rank_code, n_rows) per draft, in CSV order."""
    wins, losses, ranks, nrows = [], [], [], []
    cur = None
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        try:
            i_id = header.index("draft_id")
            i_w = header.index("event_match_wins")
            i_l = header.index("event_match_losses")
        except ValueError:
            return None
        i_rk = header.index("rank") if "rank" in header else None
        need = max(i_id, i_w, i_l, i_rk or 0) + 1
        for row in r:
            if len(row) < need:
                continue
            did = row[i_id]
            if did != cur:
                cur = did
                wins.append(int(row[i_w]) if row[i_w].isdigit() else 255)
                losses.append(int(row[i_l]) if row[i_l].isdigit() else 255)
                ranks.append(RANK_TO_CODE.get((row[i_rk] or "").lower(), 0) if i_rk is not None else 0)
                nrows.append(0)
            nrows[-1] += 1
    return (np.array(wins, np.uint8), np.array(losses, np.uint8),
            np.array(ranks, np.uint8), np.array(nrows, np.uint16))


def detected_drafts(picks_npz: Path) -> int:
    """Number of CSV drafts this picks file represents.

    Prefers `draft_idx` (exact). The pack_no-wrap fallback slightly UNDERCOUNTS: a draft whose
    first row was dropped has no pack_no==0 row left, so it merges into its predecessor. That is
    tolerable for pooling but fatal for an outcome join, which is why alignment is checked here.
    """
    with np.load(picks_npz, allow_pickle=True) as z:
        if "draft_idx" in z:
            return int(z["draft_idx"].max()) + 1
        pno = z["pack_no"].astype(int)
    prev = np.concatenate([[-1], pno[:-1]])
    return int(((pno == 0) & (prev != 0)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft-dir", type=Path, default=ROOT / "data/17lands/draft_data")
    ap.add_argument("--picks-dir", type=Path, default=ROOT / "data/17lands/picks")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/outcomes")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ok = mismatch = 0
    for p in sorted(a.draft_dir.glob("*.csv.gz")):
        parts = p.name.split(".")
        sc, evt = parts[1], parts[2]
        if evt != a.event or (a.only and sc not in a.only):
            continue
        picks = a.picks_dir / f"draft_data_public.{sc}.{evt}.npz"
        if not picks.exists():
            print(f"  {sc:5s} no picks npz -- skipped", flush=True)
            continue
        res = scan(p)
        if res is None:
            print(f"  {sc:5s} missing outcome columns -- skipped", flush=True)
            continue
        w, l, rk, nr = res
        nd = detected_drafts(picks)
        if nd != len(w):
            # Refuse rather than attach outcomes to the wrong drafts.
            print(f"  {sc:5s} *** MISALIGNED: csv has {len(w)} drafts, picks npz detects {nd} "
                  f"-- NOT written ***", flush=True)
            mismatch += 1
            continue
        valid = w != 255
        np.savez(a.out / f"{sc}.{evt}.npz", wins=w, losses=l, rank=rk, n_rows=nr)
        print(f"  {sc:5s} {len(w):7d} drafts  mean_wins={w[valid].mean():.2f}  "
              f"valid={int(valid.sum())}", flush=True)
        ok += 1
    print(f"\n{ok} set(s) written, {mismatch} refused for misalignment")


if __name__ == "__main__":
    main()
