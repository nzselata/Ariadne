"""Attach `user_game_win_rate_bucket` to the per-draft outcome files.

*** WHY BUCKET AND NOT RANK. ***
Rank barely predicts game outcome and is slightly INVERTED (Arena matchmaking pins everyone near
50%, so ladder tier reflects volume as much as skill). The bucket predicts it several times better
AND is nearly orthogonal to rank, so normalising returns within RANK leaves essentially all
player-skill variance in the signal -- an AWR return built on it is still mostly "how good was
this player".

Sanity check that the bucket is a real skill measure rather than a noisy proxy: for a noiseless
measure of a player's true win probability, r(bucket, won) should be sd(bucket)/sd(won), and the
observed correlation sits right at that value. It also argues against circularity -- a
bucket computed FROM these games would correlate far more strongly.

The bucket lives in game_data, not in Premier draft_data, so it has to be joined on draft_id. This
appends to the existing outcome npz rather than rebuilding them (the draft_data scan is expensive
and already done).

    python -m tools.add_skill_buckets --only FDN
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

from tools.lands17_schema import bucket_column, find_column  # noqa: E402

csv.field_size_limit(10_000_000)


def buckets_by_draft(game_csv: Path) -> dict[str, float]:
    """draft_id -> user_game_win_rate_bucket (constant per draft)."""
    out: dict[str, float] = {}
    with gzip.open(game_csv, "rt", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        # Suffix-tolerant: five dumps are tar-in-gz and name the column differently, which silently
        # cost 8 shards their entire return. See tools/lands17_schema.py.
        i_id, i_b = find_column(h, "draft_id"), bucket_column(h)
        if i_id is None or i_b is None:
            return out
        need = max(i_id, i_b) + 1
        for row in r:
            if len(row) < need or row[i_b] == "":
                continue
            d = row[i_id]
            if d not in out:
                out[d] = float(row[i_b])
    return out


def draft_ids_in_order(draft_csv: Path) -> list[str]:
    """draft_id per draft, in CSV order -- matches the outcome file's row order exactly."""
    ids: list[str] = []
    cur = None
    with gzip.open(draft_csv, "rt", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        i_id = find_column(h, "draft_id")
        for row in r:
            if len(row) <= i_id:
                continue
            if row[i_id] != cur:
                cur = row[i_id]
                ids.append(cur)
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft-dir", type=Path, default=ROOT / "data/17lands/draft_data")
    ap.add_argument("--game-dir", type=Path, default=ROOT / "data/17lands/game_data")
    ap.add_argument("--outcomes", type=Path, default=ROOT / "data/17lands/outcomes")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()

    done = skipped = 0
    for op in sorted(a.outcomes.glob(f"*.{a.event}.npz")):
        sc = op.stem.split(".")[0]
        if a.only and sc not in a.only:
            continue
        with np.load(op) as z:
            cur = {k: z[k] for k in z.files}
        if "bucket" in cur:
            print(f"  {sc:5s} already has buckets -- skipped", flush=True)
            skipped += 1
            continue
        gcsv = a.game_dir / f"game_data_public.{sc}.{a.event}.csv.gz"
        dcsv = a.draft_dir / f"draft_data_public.{sc}.{a.event}.csv.gz"
        if not gcsv.exists() or not dcsv.exists():
            print(f"  {sc:5s} missing csv -- skipped", flush=True)
            skipped += 1
            continue
        bmap = buckets_by_draft(gcsv)
        ids = draft_ids_in_order(dcsv)
        n = len(cur["wins"])
        if len(ids) != n:
            # Same alignment discipline as build_draft_outcomes: refuse rather than mis-join.
            print(f"  {sc:5s} *** MISALIGNED: draft csv has {len(ids)} drafts, outcomes has {n} "
                  f"-- NOT written ***", flush=True)
            skipped += 1
            continue
        buck = np.array([bmap.get(d, np.nan) for d in ids], dtype=np.float32)
        cov = float(np.isfinite(buck).mean())
        cur["bucket"] = buck
        np.savez(op, **cur)
        print(f"  {sc:5s} {n:7d} drafts  bucket coverage {100*cov:5.1f}%  "
              f"mean {np.nanmean(buck):.3f}", flush=True)
        done += 1
    print(f"\n{done} set(s) updated, {skipped} skipped")


if __name__ == "__main__":
    main()
