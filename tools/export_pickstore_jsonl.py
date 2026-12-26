"""Pick-vs-pass jsonl for the encoder, drawn from the pick STORE rather than the raw dumps.

*** WHY NOT data/deckbuild/17lands_picks.jsonl. *** That file predates the 2026-08-10 corpus
rebuild, carries no `set_code`, and therefore cannot be shown to exclude FDN -- which is the
held-out evaluation set for the entire drafter stack. "Verify exclusions in the artifact, not the
command": `data/deckbuild/pickstore_all` has no FDN shard at all, so a jsonl derived from it cannot
contain FDN no matter what flags were typed.

It is also the corpus the drafter actually trains on (all ranks, Premier + Traditional), so the
encoder and the policy see the same distribution of packs.

    python -m tools.export_pickstore_jsonl --picks 600000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.draft_stream import DraftPickStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=ROOT / "data/deckbuild/pickstore_all")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/17lands_picks_v2.jsonl")
    ap.add_argument("--picks", type=int, default=600_000, help="total picks to emit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    store = DraftPickStore(a.store)
    sets = store.sets
    # Uniform over SHARDS, not proportional to size: the encoder wants pack diversity, and a
    # 9M-pick set would otherwise supply a third of the signal on its own.
    per = max(1, a.picks // len(sets))
    rng = random.Random(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".part.jsonl")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for sc in sets:
            wrote = 0
            for ex in store.sample(sc, per, rng):
                pack = ex["pack"]
                if len(pack) < 2 or ex["chosen"] not in pack:
                    continue
                fh.write(json.dumps({"set_code": sc, "rank": ex.get("rank") or "",
                                     "picks": [{"pack": pack, "chosen": ex["chosen"]}]}) + "\n")
                wrote += 1
            n += wrote
            print(f"  {sc:12s} {wrote:7d} picks", flush=True)
    tmp.replace(a.out)
    print(f"\n{n} picks from {len(sets)} shards -> {a.out} "
          f"({a.out.stat().st_size/1e6:.0f} MB); FDN absent from the store by construction")


if __name__ == "__main__":
    main()
