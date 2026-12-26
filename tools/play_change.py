"""Which cards does one build play differently from another on the same decks? Per card, the share of the games it was
drawn in that it was CAST and that its abilities were ACTIVATED, in two sets of draw logs, with a two-proportion z.

Builds on: the -Daz.drawlog format (DrawLog: drawn_t, cast and activated, "name@turn|..." per seat-game). Searched:
gen_play_rate (the builder's play rate, not play in games), behaviour_divergence (agent against teacher per decision
type), compare_decision_streams (move-for-move identity of two runs).

A card whose play changed between two engines on the same decks (a search that now plays its ability, a rule that
now holds it back) moves in one of these rates; such a card's value was measured on play the engine no longer makes.
Activations count once per game, so a rate is "drawn and used at least once".

    .venv/Scripts/python.exe -m tools.play_change --old data/az/wwdswaprank/g024/s0/draw_log.tsv \\
        --new data/az/limited/g024_pods_today/draw_log.tsv --out data/az/limited/g024_pods_today/play_change.tsv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def names_at(field: str) -> set[str]:
    """The distinct card names of a "name@turn|name@turn|..." draw-log field."""
    return {x.rsplit("@", 1)[0] for x in (field or "").split("|") if x}


def rates(paths: list[Path]) -> dict[str, list[int]]:
    """card -> [games drawn, games cast, games activated] over every seat-game of the logs."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for p in paths:
        with p.open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                cast, act = names_at(r.get("cast", "")), names_at(r.get("activated", ""))
                for c in names_at(r.get("drawn_t", "")):
                    e = out[c]
                    e[0] += 1
                    e[1] += c in cast
                    e[2] += c in act
    return out


def z2(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-proportion z of k2/n2 against k1/n1 (pooled variance); 0 when either side is empty or the pool is 0 or 1."""
    if n1 == 0 or n2 == 0:
        return 0.0
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return 0.0 if se == 0 else (k2 / n2 - k1 / n1) / se


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, nargs="+", required=True, help="the old build's draw logs")
    ap.add_argument("--new", type=Path, nargs="+", required=True, help="the new build's draw logs")
    ap.add_argument("--out", type=Path, required=True, help="one row per card drawn on both sides")
    ap.add_argument("--min-drawn", type=int, default=50, help="draws a card needs on each side to be listed")
    ap.add_argument("--show", type=int, default=30, help="rows printed, largest |z| first")
    a = ap.parse_args()
    old, new = rates(a.old), rates(a.new)
    rows = []
    for c in sorted(set(old) & set(new)):
        o, n = old[c], new[c]
        if o[0] < a.min_drawn or n[0] < a.min_drawn:
            continue
        zc, za = z2(o[1], o[0], n[1], n[0]), z2(o[2], o[0], n[2], n[0])
        rows.append((c, o[0], n[0], o[1] / o[0], n[1] / n[0], zc, o[2] / o[0], n[2] / n[0], za))
    rows.sort(key=lambda r: -max(abs(r[5]), abs(r[8])))
    with a.out.open("w", encoding="utf-8") as f:
        f.write("card\tdrawn_old\tdrawn_new\tcast_old\tcast_new\tz_cast\tact_old\tact_new\tz_act\n")
        for r in rows:
            f.write("%s\t%d\t%d\t%.4f\t%.4f\t%+.2f\t%.4f\t%.4f\t%+.2f\n" % r)
            f.flush()
    print("%d cards drawn at least %d times on both sides -> %s" % (len(rows), a.min_drawn, a.out), flush=True)
    print("card\tdrawn old/new\tcast old->new (z)\tactivated old->new (z)", flush=True)
    for r in rows[:a.show]:
        print("%s\t%d/%d\t%.2f->%.2f (%+.1f)\t%.2f->%.2f (%+.1f)" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]),
              flush=True)


if __name__ == "__main__":
    main()
