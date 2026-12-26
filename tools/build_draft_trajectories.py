"""Convert 17lands pick stores into the trajectory format DraftNet trains on.

    {"set_code": "DSK", "rank": "platinum",
     "picks": [{"pool_before": {name: count}, "pack": [names], "chosen": name}, ...]}

*** WHY THIS DID NOT EXIST ALREADY. *** `--pick-data data/17lands/picks` on the ENCODER trainer
feeds the pick-vs-pass loss, which only needs (pack, chosen) and resolves names through
name_to_oracle. The DRAFTER is a different consumer: it needs the running pool and one
DraftUniverse per set, and its universes come from Forge edition files via
`set_code_to_edition_name`, which knows none of the 32 17lands set codes. So the drafter has only
ever seen Forge-generated M10-M13 drafts. This is the missing half of that bridge; the other half
is the universe-from-data fallback in train_draft.build_set_universes.

RANK IS CARRIED PER DRAFT, not filtered away, so a held-out set can be scored BY PLAYER QUALITY --
the whole point of using human picks rather than Forge's. Note rank is absent from every TradDraft
file (traditional draft is unranked) and from AFR/MID/STX/VOW Premier, so those stores contribute
nothing under --min-rank.

    python -m tools.build_draft_trajectories --exclude FDN --min-rank platinum \
        --drafts-per-set 250 --out data/deckbuild/17lands_train.jsonl
    python -m tools.build_draft_trajectories --only FDN --drafts-per-set 1500 \
        --out data/deckbuild/17lands_fdn_eval.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np

from mtg_deckbuild.card_features import CardFeatureTable
from tools.build_17lands_picks import RANK_CODES, RANK_TO_CODE

ROOT = Path(__file__).resolve().parent.parent


def drafts_from(path: Path, min_rank: str | None):
    """Yield (rank_code, [(pool_list, pack, chosen)]). Mirrors build_17lands_picks.iter_drafts but
    also surfaces the RANK, which that generator consumes as a filter and discards."""
    lo = RANK_TO_CODE[min_rank] if min_rank else None
    with np.load(path, allow_pickle=True) as z:
        names = [str(n) for n in z["names"]]
        flat, plen, chosen = z["pack_flat"], z["pack_len"], z["chosen"]
        rank, pno, kno = z["rank"], z["pack_no"], z["pick_no"]
        ends = np.cumsum(plen.astype(np.int64))
        starts = ends - plen
        draft, pool, rk = [], [], 0
        for k in range(len(plen)):
            if pno[k] == 0 and kno[k] == 0 and draft:
                yield rk, draft
                draft, pool = [], []
            rk = int(rank[k])
            if (lo is None or rk >= lo) and plen[k] >= 2:
                draft.append((list(pool),
                              [names[int(j)] for j in flat[starts[k]:ends[k]]],
                              names[int(chosen[k])]))
            pool.append(names[int(chosen[k])])
        if draft:
            yield rk, draft


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", type=Path, default=ROOT / "data/17lands/picks")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--only", nargs="*", default=None, help="set codes to INCLUDE (default: all)")
    ap.add_argument("--exclude", nargs="*", default=[], help="set codes to hold out")
    ap.add_argument("--min-rank", default="platinum", choices=RANK_CODES[1:] + [""])
    ap.add_argument("--drafts-per-set", type=int, default=250)
    ap.add_argument("--event", default="PremierDraft",
                    help="TradDraft is UNRANKED, so it contributes nothing under --min-rank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    known = set(CardFeatureTable(args.catalog).name_to_idx) \
        if hasattr(CardFeatureTable(args.catalog), "name_to_idx") else None
    cat = {c.get("name", "") for c in json.loads(args.catalog.read_text(encoding="utf-8"))}

    files = sorted(args.picks.glob("*.npz"))
    rng = random.Random(args.seed)
    n_written = n_drafts = 0
    seen_names: collections.Counter = collections.Counter()
    missing: collections.Counter = collections.Counter()
    per_set: dict[str, int] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for p in files:
            parts = p.stem.split(".")
            sc, evt = parts[1], parts[2]
            if evt != args.event:
                continue
            if args.only and sc not in args.only:
                continue
            if sc in args.exclude:
                continue
            kept = 0
            for rk, draft in drafts_from(p, args.min_rank or None):
                if not draft:
                    continue
                n_drafts += 1
                # reservoir-free: take the first N eligible drafts but shuffle the file order of
                # sets so no single set dominates; drafts within a file are chronological, which is
                # fine because the target is a card representation, not a metagame snapshot
                if kept >= args.drafts_per_set:
                    break
                picks = []
                for pool, pack, chosen in draft:
                    for nm in pack:
                        seen_names[nm] += 1
                        if nm not in cat:
                            missing[nm] += 1
                    picks.append({"pool_before": dict(collections.Counter(pool)),
                                  "pack": pack, "chosen": chosen})
                fh.write(json.dumps({"set_code": sc, "rank": RANK_CODES[rk],
                                     "picks": picks}) + "\n")
                kept += 1
                n_written += 1
            per_set[sc] = kept
            print(f"  {sc:5s} {evt:13s} {kept:6d} drafts", flush=True)

    print(f"\n{n_written} drafts written from {len(per_set)} sets -> {args.out}")
    miss_frac = sum(missing.values()) / max(sum(seen_names.values()), 1)
    print(f"card coverage: {len(seen_names)} distinct names seen, {len(missing)} absent from the "
          f"catalog ({100*miss_frac:.2f}% of pack slots)")
    if missing:
        print("  most common missing: " +
              ", ".join(f"{n} ({c})" for n, c in missing.most_common(6)))
        print("  NOTE cards absent from the catalog have no embedding and no feature row, so they "
              "cannot be scored -- a high number here invalidates the comparison.")


if __name__ == "__main__":
    main()
