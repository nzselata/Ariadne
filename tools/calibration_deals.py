"""Which deals does a calibration comparison play, and what job list does each engine's runner get for a pair of players?

Builds on: the deck list tools/limited_decklist writes (its .dck lines and within-pod `pair i j` lines, i on the play) and
tools/xmage_deck_coverage.deck_paths (resolving the junction's old spelling).

A DEAL is (deck on the play, deck on the draw, seed). The same deals go to both engines, so an AI's result against random
in XMage and in Forge is measured on identical deck pairs and play orders (docs/design_calibration_2026-12-09.md). Deals
are drawn from the deck list's pair lines with a fixed seed, the same number from each set (the deck's d<k> group), so no
set dominates. Each deal is played MIRRORED: player X pilots the deck on the play and Y the deck on the draw, then the
seats swap, with the same seed, so the deal's luck cancels in the pair (mtg_az/pair_score's scoring).

Writes <out>/deals.tsv (deal, set, deck on play, deck on draw, seed) and, for --players X,Y, <out>/jobs_X_vs_Y.tsv in the
XMage runner's format (id, deck A on the play, deck B, seed, kind A, kind B). Paths are written with forward slashes.

    .venv/Scripts/python.exe -m tools.calibration_deals --decklist data/az/limited/p4_g053/decklist.txt \
        --per-set 50 --out data/az/calibration/deals --players mad,random
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.xmage_deck_coverage import deck_paths   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decklist", type=Path, required=True)
    ap.add_argument("--per-set", type=int, default=50, help="deals drawn from each set")
    ap.add_argument("--seed", type=int, default=20261209, help="draws the deals and each deal's game seed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--players", action="append", default=[], help="X,Y: also write the mirrored job list X vs Y")
    a = ap.parse_args()
    print(f"resolved: decklist={a.decklist.resolve()} per_set={a.per_set} seed={a.seed} out={a.out.resolve()} "
          f"players={a.players}", flush=True)

    decks = deck_paths(a.decklist)
    pairs = [tuple(int(x) for x in ln.split()[1:3]) for ln in a.decklist.read_text(encoding="utf-8").splitlines()
             if ln.startswith("pair ")]
    by_set = defaultdict(list)
    for i, j in pairs:
        m = re.match(r"(d\d+)_", decks[i].name)
        by_set[m.group(1) if m else "?"].append((i, j))
    rng = random.Random(a.seed)
    deals = []
    for st in sorted(by_set):
        pick = rng.sample(by_set[st], min(a.per_set, len(by_set[st])))
        for i, j in pick:
            deals.append((st, decks[i], decks[j], rng.randrange(1, 2**31)))
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "deals.tsv").open("w", encoding="utf-8") as f:
        f.write("deal\tset\ton_play\ton_draw\tseed\n")
        for k, (st, p, d, s) in enumerate(deals):
            f.write(f"{k}\t{st}\t{p.as_posix()}\t{d.as_posix()}\t{s}\n")
    print(f"{len(deals)} deals over {len(by_set)} sets -> {a.out / 'deals.tsv'}", flush=True)
    for spec in a.players:
        x, y = spec.split(",")
        jf = a.out / f"jobs_{x}_vs_{y}.tsv"
        with jf.open("w", encoding="utf-8") as f:
            for k, (st, p, d, s) in enumerate(deals):
                f.write(f"{k}a\t{p.as_posix()}\t{d.as_posix()}\t{s}\t{x}\t{y}\n")
                f.write(f"{k}b\t{p.as_posix()}\t{d.as_posix()}\t{s}\t{y}\t{x}\n")
        print(f"  mirrored {x} vs {y}: {2 * len(deals)} games -> {jf}", flush=True)


if __name__ == "__main__":
    main()
