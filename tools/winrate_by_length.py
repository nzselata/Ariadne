"""Are we losing the EARLY race and winning the grind? Win rate vs Forge by game length.

The combat solver's value head can be refit each generation with the pilot training against it, and
that changes how the games go: longer games, more decisions. The question that decides whether a refit
is worth its wall-clock is not the headline score but its SHAPE over game length, because the two
stories look identical in the mean:

  * a pilot that grinds better  -> win rate RISES with length (the solver's edge cashes out late);
  * a pilot that is merely passive -> flat, or falling, with more long games and no gain in them.

A configuration can win the long games and still lose overall, because Forge's early race decides
most games before the grind arrives.

So the thing to watch as the pilot TRAINS with the solver -- as it learns to cast spells appropriately
alongside it, the early games should go better too -- is the EARLY buckets, not the mean and not the turn count: the hoped-for result is 16-20 lifting while
41+ holds. A run that only deepens the long-game edge is building a grinder that never survives to
grind.

NB raw win rate, NOT the paired trinomial score -- this reads the shape over length, which pairing
cannot express. Read tools/paired_deals.py's family for the strength claim itself.

    .venv\\Scripts\\python.exe tools\\winrate_by_length.py logs\\p4_play_g029_eval1
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUCKETS = ((0, 15), (16, 20), (21, 25), (26, 30), (31, 40), (41, 10_000))


def our_seat(log: Path) -> int | None:
    """Which GAME seat we piloted: the eval log says which seat(s) Forge took."""
    if not log.exists():
        return None
    for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "EVAL MODE: Forge AI pilots seat" in ln:
            for tok in ln.split("seat(s)")[-1].split():
                if tok.isdigit():
                    return 1 - int(tok)
    return None


def games(stem: Path) -> list[tuple[int, bool]]:
    tsv, log = Path(str(stem) + ".games.tsv"), Path(str(stem) + ".log")
    seat = our_seat(log)
    if seat is None or not tsv.exists():
        return []
    out = []
    with tsv.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("turns") and r.get("winner") in ("0", "1"):
                out.append((int(r["turns"]), int(r["winner"]) == seat))
    return out


def report(name: str, g: list[tuple[int, bool]]) -> dict:
    n = len(g)
    if not n:
        print(f"{name}: no decided games found")
        return {}
    print(f"{name}: {n} decided games vs Forge, overall {100 * sum(w for _, w in g) / n:.1f}%")
    out = {"n": n, "win": round(sum(w for _, w in g) / n, 4), "by_turns": {}}
    for lo, hi in BUCKETS:
        b = [w for t, w in g if lo <= t <= hi]
        if len(b) < 15:
            continue
        label = f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
        out["by_turns"][label] = [len(b), round(sum(b) / len(b), 4)]
        print(f"   turns {label:>6}  n {len(b):5d}  win {100 * sum(b) / len(b):5.1f}%")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", nargs="+", help="eval log stems, e.g. logs/p4_play_g029_eval1 "
                                             "(the _a/_b legs are pooled automatically)")
    ap.add_argument("--json", action="store_true", help="emit one JSON line (for a loop's journal)")
    a = ap.parse_args()
    import json
    for stem in a.stems:
        s = Path(stem)
        g = []
        for leg in ("_a", "_b", ""):
            g += games(Path(str(s) + leg))
        r = report(s.name, g)
        if a.json and r:
            print(json.dumps({"winrate_by_length": {"eval": s.name, **r}}))


if __name__ == "__main__":
    sys.exit(main())
