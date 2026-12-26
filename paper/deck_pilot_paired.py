"""How much of a draft-and-play match is the deck and how much the pilot, scored as pilot-swapped pairs?

The full-stack arm (our deck + our pilot vs Forge's deck + Forge's pilot) and the inverted arm (our deck + Forge's pilot
vs Forge's deck + our pilot) play the same pods, the same decks and the same match schedule, so one match key
(pod, seat_a, seat_b, g) is one deck pair seen with the pilots swapped: the gameplay eval's mirror, applied to decks.
Per pair, with x = our deck's match result (1 win, 0.5 level, 0 loss) in each arm:

    deck score  = x_full + x_inv - 1   (+1: our deck wins whichever pilot has it)
    pilot score = x_full - x_inv       (+1: whoever has our pilot wins both)

The deck-only arm (Forge pilots both seats) pairs the same way against each: full - deckonly is our pilot on our deck,
deckonly - inv is our pilot on Forge's deck.

--both adds the fourth cell, our pilot on both seats (-Daz.pilotboth), and scores the deck x pilot table: the deck edge
with Forge piloting both seats (deckonly) and with our pilot on both (both), our pilot's gain on each deck against each
opposing pilot, and the interaction full - deckonly - both + inv (0 when deck and pilot add up), each paired on the
match key with its se clustered by pod.

Edge vs luck: luck that favours either side equally decides as many pairs for Forge's deck (or pilot) as for ours, so
a pair won both ways by Forge's side and as many of ours are luck, and only the excess is the edge
(edge = ours_both - theirs_both, luck = 2 * theirs_both). The luck share is a lower bound: it assumes an edge never
loses its own pair. A seat is ours when its dumped deck is not named by Forge's builder
(Forge names its bots' decks DeckColors@<hash>). The se is clustered by pod: a pod's matches share its decks.

    .venv\\Scripts\\python.exe paper\\deck_pilot_paired.py [--root logs/paper_b3bda53] [--sets M10,...] [--out TSV] [--game1 | --both]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def our_seats(dump):
    ours = set()
    for f in dump.glob("pod*_seat*.deck.txt"):
        with open(f, encoding="utf-8") as fh:
            head = "".join(fh.readline() for _ in range(3))
        if "DeckColors@" not in head:
            pod, seat = f.name.split("_")[:2]
            ours.add((int(pod[3:]), int(seat[4:].split(".")[0])))
    return ours


def matches(dump):
    """{(pod, a, b, g): our deck's match result}, only for matches of one of our seats against a Forge seat."""
    ours = our_seats(dump)
    wins = defaultdict(lambda: [0, 0])
    sides = {}
    with open(dump / "games.tsv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            pod, a, b = int(r["pod"]), int(r["seat_a"]), int(r["seat_b"])
            oa, ob = (pod, a) in ours, (pod, b) in ours
            if oa == ob:
                continue
            k = (pod, a, b, int(r["g"]))
            us = a if oa else b
            sides[k] = us
            w = int(r["winner_seat"])
            if w == us:
                wins[k][0] += 1
            elif w >= 0:
                wins[k][1] += 1
    return {k: 1.0 if u > t else 0.0 if t > u else 0.5 for k, (u, t) in wins.items()}


def first_games(dump):
    """{(pod, a, b, g): (our deck's game-1 result, game-1 seed, our deck on the play)}. Game 1 is the match's lowest
    seed: games.tsv rows are sorted as strings, so file order is not game order."""
    ours = our_seats(dump)
    first = {}
    with open(dump / "games.tsv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            pod, a, b = int(r["pod"]), int(r["seat_a"]), int(r["seat_b"])
            oa, ob = (pod, a) in ours, (pod, b) in ours
            if oa == ob:
                continue
            k = (pod, a, b, int(r["g"]))
            seed = int(r["game_seed"])
            if k in first and first[k][1] <= seed:
                continue
            us = a if oa else b
            w = int(r["winner_seat"])
            x = 1.0 if w == us else 0.5 if w < 0 else 0.0
            first[k] = (x, seed, int(r["on_play_seat"]) == us)
    return first


def clustered(vals, pods):
    v = np.asarray(vals, float)
    m = v.mean()
    by = defaultdict(float)
    for x, p in zip(v, pods):
        by[p] += x - m
    s = np.array(list(by.values()))
    g = len(s)
    return m, np.sqrt(g / (g - 1) * (s ** 2).sum()) / len(v)


def paired(x, y):
    keys = sorted(set(x) & set(y))
    pods = [k[0] for k in keys]
    a = np.array([x[k] for k in keys])
    b = np.array([y[k] for k in keys])
    return keys, pods, a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT / "logs/paper_b3bda53"))
    ap.add_argument("--sets", default="M10,M11,M12,M13,M14,M15")
    ap.add_argument("--out", default=str(ROOT / "logs/paper_b3bda53/deck_pilot_paired.tsv"))
    ap.add_argument("--game1", action="store_true",
                    help="score game 1 of each match alone (same seed in both arms), the gameplay eval's unit")
    ap.add_argument("--both", action="store_true", help="the deck x pilot table with the both-seats arm")
    args = ap.parse_args()
    root = Path(args.root)
    if args.both:
        return table2x2(root, args.sets.split(","), args.out.replace(".tsv", "_2x2.tsv"))
    if args.game1:
        return game1(root, args.sets.split(","), args.out.replace(".tsv", "_game1.tsv"))
    cols = ["set", "table", "pairs", "full", "inv", "deckonly", "deck", "deck_se", "pilot", "pilot_se",
            "deck_decides", "pilot_decides", "split_other", "pilot_on_ours", "pilot_on_ours_se",
            "pilot_on_theirs", "pilot_on_theirs_se",
            "deck_ours_both", "deck_theirs_both", "pilot_ours_both", "pilot_theirs_both",
            "deck_edge", "deck_luck", "pilot_edge", "pilot_luck"]
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        out.write("\t".join(cols) + "\n")
        out.flush()
        print("\t".join(cols), flush=True)
        for s in args.sets.split(","):
            for t in ("1v7", "7v1"):
                d = {arm: root / f"{arm}_{s.lower()}_dump" / f"{s}_{t}_T0" for arm in ("full", "inv", "deck")}
                if not all((p / "games.tsv").exists() for p in d.values()):
                    print(f"{s} {t}: an arm is missing, skipped", flush=True)
                    continue
                F, I, D = (matches(d[a]) for a in ("full", "inv", "deck"))
                keys, pods, f, i = paired(F, I)
                deck_m, deck_se = clustered(f + i - 1, pods)
                pil_m, pil_se = clustered(f - i, pods)
                deck_ours = float(np.mean((f == 1) & (i == 1)))
                deck_theirs = float(np.mean((f == 0) & (i == 0)))
                pil_ours = float(np.mean((f == 1) & (i == 0)))
                pil_theirs = float(np.mean((f == 0) & (i == 1)))
                deck_dec = deck_ours + deck_theirs
                pil_dec = pil_ours + pil_theirs
                _, p2, f2, d2 = paired(F, D)
                on_ours = clustered(f2 - d2, p2)
                _, p3, d3, i3 = paired(D, I)
                on_theirs = clustered(d3 - i3, p3)
                row = [s, t, len(keys), f.mean(), i.mean(), np.mean(list(D.values())), deck_m, deck_se, pil_m, pil_se,
                       deck_dec, pil_dec, 1 - deck_dec - pil_dec, *on_ours, *on_theirs,
                       deck_ours, deck_theirs, pil_ours, pil_theirs, deck_ours - deck_theirs, 2 * deck_theirs,
                       pil_ours - pil_theirs, 2 * pil_theirs]
                line = "\t".join(str(v) if isinstance(v, (str, int)) else f"{v:.4f}" for v in row)
                out.write(line + "\n")
                out.flush()
                print(line, flush=True)


def table2x2(root, sets, out_path):
    """Cells by (our deck's pilot, Forge's deck's pilot): OF = full, FO = inv, FF = deck, OO = both, each scored as our
    deck's match result on the match keys all four arms share."""
    cols = ["set", "table", "pairs", "OF", "FO", "FF", "OO",
            "deck_ff", "deck_ff_se", "deck_oo", "deck_oo_se", "oo_minus_ff", "oo_minus_ff_se",
            "pilot_ours_vs_forge", "pilot_ours_vs_forge_se", "pilot_ours_vs_ours", "pilot_ours_vs_ours_se",
            "pilot_theirs_vs_forge", "pilot_theirs_vs_forge_se", "pilot_theirs_vs_ours", "pilot_theirs_vs_ours_se",
            "interaction", "interaction_se"]
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("\t".join(cols) + "\n")
        out.flush()
        print("\t".join(cols), flush=True)
        for s in sets:
            for t in ("1v7", "7v1"):
                d = {arm: root / f"{arm}_{s.lower()}_dump" / f"{s}_{t}_T0" for arm in ("full", "inv", "deck", "both")}
                if not all((p / "games.tsv").exists() for p in d.values()):
                    print(f"{s} {t}: an arm is missing, skipped", flush=True)
                    continue
                M = {a: matches(d[a]) for a in d}
                keys = sorted(set.intersection(*(set(m) for m in M.values())))
                pods = [k[0] for k in keys]
                of, fo, ff, oo = (np.array([M[a][k] for k in keys]) for a in ("full", "inv", "deck", "both"))
                cl = lambda v: clustered(v, pods)
                row = [s, t, len(keys), of.mean(), fo.mean(), ff.mean(), oo.mean(),
                       *cl(2 * ff - 1), *cl(2 * oo - 1), *cl(oo - ff),
                       *cl(of - ff), *cl(oo - fo), *cl(ff - fo), *cl(of - oo), *cl(of - ff - oo + fo)]
                line = "\t".join(str(v) if isinstance(v, (str, int)) else f"{v:.4f}" for v in row)
                out.write(line + "\n")
                out.flush()
                print(line, flush=True)


def game1(root, sets, out_path):
    """Per-game pilot-swap pairs: game 1 of each match in the full and inverted arms. A pair whose seeds or play/draw
    differ between the arms is not a mirror and is counted, then left out."""
    cols = ["set", "table", "pairs", "mismatched", "full", "inv", "deck", "deck_se", "pilot", "pilot_se",
            "deck_ours_both", "deck_theirs_both", "pilot_ours_both", "pilot_theirs_both", "other",
            "deck_edge", "deck_luck", "pilot_edge", "pilot_luck", "pilot_share"]
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("\t".join(cols) + "\n")
        out.flush()
        print("\t".join(cols), flush=True)
        for s in sets:
            for t in ("1v7", "7v1"):
                d = {arm: root / f"{arm}_{s.lower()}_dump" / f"{s}_{t}_T0" for arm in ("full", "inv")}
                if not all((p / "games.tsv").exists() for p in d.values()):
                    print(f"{s} {t}: an arm is missing, skipped", flush=True)
                    continue
                F, I = first_games(d["full"]), first_games(d["inv"])
                both = sorted(set(F) & set(I))
                keys = [k for k in both if F[k][1:] == I[k][1:]]
                f = np.array([F[k][0] for k in keys])
                i = np.array([I[k][0] for k in keys])
                pods = [k[0] for k in keys]
                deck_m, deck_se = clustered(f + i - 1, pods)
                pil_m, pil_se = clustered(f - i, pods)
                do, dt = np.mean((f == 1) & (i == 1)), np.mean((f == 0) & (i == 0))
                po, pt = np.mean((f == 1) & (i == 0)), np.mean((f == 0) & (i == 1))
                row = [s, t, len(keys), len(both) - len(keys), f.mean(), i.mean(), deck_m, deck_se, pil_m, pil_se,
                       do, dt, po, pt, 1 - do - dt - po - pt, do - dt, 2 * dt, po - pt, 2 * pt, po / (po + pt)]
                line = "\t".join(str(v) if isinstance(v, (str, int)) else f"{v:.4f}" for v in row)
                out.write(line + "\n")
                out.flush()
                print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
