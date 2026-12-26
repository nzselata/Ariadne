"""Which hands did the loop's seats keep, and did they win -- as a mulligan-v2 opener corpus, from its kept draw logs?

Builds on: the opener format tools/openers_to_mulligan_corpus.py writes and mtg_az.mulligan_data.load_corpus reads
(<SET>.<event>.npz + .pool.json), and the kept chunks phase4_loop leaves under <work>/pairs/gNNN_s0 (draw_log.tsv, decks/).

Per seat-game of each chunk: the hand is the cards the draw log records at game turn 0 -- the hand KEPT after the
mulligans, so the corpus is post-bottom (n_to_bottom 0), as the head's earlier FDN refit was; num_mulligans is the log's
own column; on_play reads the seat's draw turns (the seat on the play draws on odd game turns, its first at turn 3);
the opponent's mulligans come from the other seat's row of the same game. A row whose turn-0 count is not 7 less its
mulligans (a card that left the hand at turn 0) is dropped and counted. One file per chunk, written as it finishes;
a chunk already written is skipped, so a rerun resumes.

    .venv/Scripts/python.exe -m tools.drawlog_openers --chunks data/az/fdnloop/pairs/g0[1-5][0-9]_s0 --out data/az/openers/fdnloop_train
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

HAND = 7
DECK_SLOTS = 64


def read_dck(p: Path) -> list[str]:
    out = []
    main = True
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s.startswith("["):
            main = s.lower() == "[main]"
            continue
        m = re.match(r"^(\d+)\s+(.+?)(\|.*)?$", s)
        if main and m:
            out += [m.group(2).strip()] * int(m.group(1))
    return out


def convert(chunk: Path, out: Path, tag: str) -> dict:
    rows = list(csv.DictReader(open(chunk / "draw_log.tsv", encoding="utf-8"), delimiter="\t"))
    by_game: dict[str, dict[int, dict]] = {}
    for r in rows:
        by_game.setdefault(r["game"], {})[int(r["seat"])] = r
    names: dict[str, int] = {}
    idx = lambda n: names.setdefault(n, len(names))
    decks: dict[str, int] = {}
    deck_cards: list[list[int]] = []
    hand, deck_ref, on_play, mull, opp_mull, won, game, seat = [], [], [], [], [], [], [], []
    dropped = 0
    for gi, (g, seats) in enumerate(by_game.items()):
        for s, r in seats.items():
            pairs = [x.rsplit("@", 1) for x in r["drawn_t"].split("|") if "@" in x]
            kept = [c for c, t in pairs if t == "0"]
            k = int(r["mulligans"])
            if len(kept) != HAND - k or len(kept) == 0:
                dropped += 1
                continue
            later = sorted(int(t) for _, t in pairs if t != "0")
            if not later:
                dropped += 1
                continue
            if r["deck"] not in decks:
                cards = read_dck(chunk / "decks" / (r["deck"] + ".dck"))
                decks[r["deck"]] = len(deck_cards)
                ids = [idx(c) for c in cards][:DECK_SLOTS]
                deck_cards.append(ids + [-1] * (DECK_SLOTS - len(ids)))
            hand.append([idx(c) for c in kept] + [-1] * (HAND - len(kept)))
            deck_ref.append(decks[r["deck"]])
            on_play.append(1 if later[0] % 2 == 1 else 0)
            mull.append(k)
            o = seats.get(1 - s)
            opp_mull.append(int(o["mulligans"]) if o is not None else 0)
            won.append(int(r["won"]))
            game.append(gi)
            seat.append(s)
    n = len(hand)
    stem = out / f"{tag}.Forge"
    np.savez(str(stem) + ".npz", hand=np.array(hand, np.int32), deck_cards=np.array(deck_cards, np.int32),
             deck_ref=np.array(deck_ref, np.int32),
             deck_size=np.array([sum(1 for x in d if x >= 0) for d in deck_cards], np.int16),
             on_play=np.array(on_play, np.uint8), num_mulligans=np.array(mull, np.uint8),
             n_to_bottom=np.zeros(n, np.uint8), won=np.array(won, np.uint8),
             skill_bucket=np.full(n, np.nan, np.float32), valid=np.ones(n, np.uint8),
             forge_keep=np.ones(n, np.uint8), opp_mulligans=np.array(opp_mull, np.uint8),
             game=np.array(game, np.int64), seat=np.array(seat, np.uint8), batch=np.zeros(n, np.int16))
    pool = sorted(names, key=names.get)
    (out / f"{tag}.Forge.pool.json").write_text(json.dumps({"cards": pool}), encoding="utf-8")
    return {"rows": n, "dropped": dropped, "decks": len(deck_cards)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", nargs="+", required=True, help="kept chunk dirs (globs) holding draw_log.tsv and decks/")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print("drawlog_openers:", {k: str(v) for k, v in vars(a).items()}, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    chunks = sorted({Path(p) for pat in a.chunks for p in glob.glob(pat)})
    total = 0
    for c in chunks:
        tag = c.name.split("_")[0].upper()
        if (a.out / f"{tag}.Forge.pool.json").exists():
            print(f"{c.name}: written already", flush=True)
            continue
        r = convert(c, a.out, tag)
        total += r["rows"]
        print(f"{c.name}: {r['rows']} openers ({r['dropped']} dropped), {r['decks']} decks", flush=True)
    print(f"drawlog_openers: {len(chunks)} chunks, {total} openers written this run -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
