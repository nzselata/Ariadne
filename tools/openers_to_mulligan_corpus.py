"""Which hands did our pilot keep, and did it win? Convert natural opener logs (-Daz.openerlog) into the mulligan-v2
corpus format tools/train_mulligan_v2.py reads (<SET>.<event>.npz + .pool.json, mtg_az/mulligan_data.py).

An opener-log row is one KEPT hand: its size n after the London bottoming, the result, play/draw, both lists. In the
corpus it is a keep after k = 7 - n mulligans with nothing left to bottom (n_to_bottom 0) -- the form the Java head is
asked in (MulliganHead: at k >= 1 the hand is already the post-bottom 7-k). Mulliganed hands are not logged, so the
corpus is censored at the tails (train with --land-reweight). Every log goes into ONE set: its pool, the format
encoder's input, is every main-deck card of the lists the logs name.

    .venv\\Scripts\\python.exe -m tools.openers_to_mulligan_corpus --logs "data/az/openers/pool50/c*.tsv" \\
        "data/az/openers/frf2eot8gvfit/c*.tsv" --dck data/constructed/std_frf_2015/dck --set FRF --event Forge \\
        --out data/az/mulligan_frf_pool
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

MAX_DECK = 64


def read_main(path: Path) -> list[str]:
    out, sec = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            sec = line.lower()
            continue
        m = re.match(r"(\d+)\s+(.+?)(\|.*)?$", line)
        if m and sec == "[main]":
            out += [m.group(2).strip()] * int(m.group(1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True, help="opener-log TSVs (globs)")
    ap.add_argument("--dck", type=Path, required=True, help="the lists' .dck directory")
    ap.add_argument("--set", default="FRF")
    ap.add_argument("--event", default="Forge", help="'Forge' marks the hypergeometric (Bo3) shuffle")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    files = sorted({p for g in a.logs for p in glob.glob(g)})
    rows = []
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
            rows.append(r)
    print(f"{len(rows):,} kept hands from {len(files)} logs", flush=True)
    decks = sorted({r["deck"] for r in rows})
    lists = {d: read_main(a.dck / f"{d}.dck") for d in decks}
    names = sorted({c for d in decks for c in lists[d]} | {c for r in rows for c in r["hand"].split("|")})
    cid = {n: i for i, n in enumerate(names)}
    deck_cards = np.full((len(decks), MAX_DECK), -1, np.int32)
    deck_size = np.zeros(len(decks), np.int16)
    for i, d in enumerate(decks):
        ids = [cid[c] for c in lists[d]][:MAX_DECK]
        deck_cards[i, :len(ids)] = ids
        deck_size[i] = len(lists[d])
    dref = {d: i for i, d in enumerate(decks)}
    n = len(rows)
    hand = np.full((n, 7), -1, np.int32)
    deck_ref = np.zeros(n, np.int32)
    on_play = np.zeros(n, np.uint8)
    mulls = np.zeros(n, np.uint8)
    won = np.zeros(n, np.uint8)
    # a hand kept after more than four mulligans (an empty "hand" in the log) is never asked of the head: invalid
    for i, r in enumerate(rows):
        h = [cid[c] for c in r["hand"].split("|") if c]
        hand[i, :len(h)] = h
        deck_ref[i] = dref[r["deck"]]
        on_play[i] = int(r["on_play"])
        mulls[i] = 7 - int(r["n"])
        won[i] = int(r["won"])
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"{a.set}.{a.event}"
    np.savez(str(stem) + ".npz", hand=hand, deck_cards=deck_cards, deck_size=deck_size, deck_ref=deck_ref,
             on_play=on_play, num_mulligans=mulls, n_to_bottom=np.zeros(n, np.uint8), won=won,
             skill_bucket=np.full(n, np.nan, np.float32), valid=(mulls <= 4).astype(np.uint8),
             # the lists by name, for opponent-aware heads (mtg_az.mulligan_data ignores them)
             deck_names=np.array(decks), deck_name=np.array([r["deck"] for r in rows]),
             opp_deck=np.array([r["opp_deck"] for r in rows]))
    (a.out / f"{a.set}.{a.event}.pool.json").write_text(json.dumps({"cards": names}), encoding="utf-8")
    print(f"wrote {stem}.npz: {n:,} hands, {len(decks):,} lists, {len(names)} cards; mulligans "
          f"{np.bincount(mulls).tolist()}, win {won.mean():.3f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
