"""Human 17lands limited decks as jsonl, for the encoder's co-play contrastive task.

*** WHY THIS EXISTS: THE ONLY DECK CORPORA IN jsonl ARE FORGE'S. ***
`mtg_embed.train_light_strength` takes `--limited-decks` as jsonl, and the three files that
matched (selfplay_all, m11_limited_deckbuild, forgerr_deckbuild_awr) are all Forge self-play or
forgerr -- a few thousand bot decks. Meanwhile `data/17lands/deckbuilds/*.npz` holds millions of
decks built by humans, which is the co-play signal actually wanted: which cards real players put together.

The contrastive task is a REGULARIZER (see train_light_strength's docstring -- a pure-regression
run collapses the geometry pointer scoring depends on), so it does not need all of them. It needs a
representative sample, which is what --per-set draws.

FDN is excluded by default: it is the held-out evaluation set for the whole drafter stack, and
co-play structure is exactly the kind of set knowledge that would leak into it.

    python -m tools.export_17lands_decks_jsonl --per-set 8000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASICS = {"plains", "island", "swamp", "mountain", "forest"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deckbuilds", type=Path, default=ROOT / "data/17lands/deckbuilds")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/17lands_decks.jsonl")
    ap.add_argument("--per-set", type=int, default=8000,
                    help="decks sampled per (set, event) shard; uniform over shards so a big set "
                         "does not dominate the co-play geometry")
    ap.add_argument("--exclude", nargs="*", default=["FDN"])
    ap.add_argument("--min-games", type=int, default=1,
                    help="a deck with no recorded game still has co-play structure, so this is 1, "
                         "not the builder's 3")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    excl = {s.upper() for s in a.exclude}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".part.jsonl")
    n_rows = n_shards = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for p in sorted(a.deckbuilds.glob("*.npz")):
            sc = p.stem.split(".")[0]
            if sc.upper() in excl:
                continue
            with np.load(p, allow_pickle=True) as z:
                names = [str(x) for x in z["names"]]
                elen = z["entry_len"].astype(np.int64)
                off = np.concatenate([np.zeros(1, np.int64), np.cumsum(elen)])
                ent, dcnt = z["entries"], z["deck_cnt"]
                wins, games = z["wins"].astype(float), z["games"].astype(float)
            n = len(elen)
            idx = list(range(n))
            rng.shuffle(idx)
            kept = 0
            for i in idx:
                if kept >= a.per_set:
                    break
                if games[i] < a.min_games:
                    continue
                s, e = int(off[i]), int(off[i + 1])
                deck = {}
                for j, c in zip(ent[s:e], dcnt[s:e]):
                    if int(c) <= 0:
                        continue
                    nm = names[int(j)]
                    if nm.lower() in BASICS:
                        continue
                    deck[nm] = int(c)
                if len(deck) < 2:
                    continue
                fh.write(json.dumps({
                    "set_code": sc, "deck": deck,
                    "winrate": (wins[i] / games[i]) if games[i] > 0 else None,
                }) + "\n")
                kept += 1
            n_rows += kept
            n_shards += 1
            print(f"  {p.stem:26s} {kept:6d} decks", flush=True)
    tmp.replace(a.out)
    print(f"\n{n_rows} decks from {n_shards} shards -> {a.out} "
          f"({a.out.stat().st_size/1e6:.0f} MB), excluding {sorted(excl)}")


if __name__ == "__main__":
    main()
