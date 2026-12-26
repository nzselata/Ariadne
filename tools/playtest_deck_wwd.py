"""What is the served win-when-drawn of each deck in a playtest event: the tester's and every bot's it played?

A deck is the multiset of names in its player's opening library of a round's first game (tools/playtest_deals.logged_games:
the deck as played, after the build, never a reconstruction), so a round's two rows are the two decks that met in it.
Each deck is scored by the build value table the served builder ranks cards by (the bundle's build_values.tsv,
NetBuilder.readValueTable): the sum and the mean of its spells' wwd, basic lands excluded. A spell missing from the
table is listed, never scored as 0.

*** WWD ONLY. *** The table's third column ("measured") is not reported: it is the value filter's evidence threshold
(card_value_filter.measured_cards), the builder never reads it, and every value in the table is the one the bots
built with.

    .venv\\Scripts\\python.exe -m tools.playtest_deck_wwd --log <event>/log.jsonl --table <bundle>/build_values.tsv [--cards]
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.playtest_deals import logged_games  # noqa: E402

BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest"}


def read_wwd(table: Path) -> dict:
    """name -> wwd from a build value table ("name TAB wwd ...", header and # lines skipped), as NetBuilder reads it."""
    out = {}
    for line in table.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) >= 2 and not line.startswith("#") and f[0] != "name":
            out[f[0]] = float(f[1])
    return out


def decks_by_round(log: Path) -> list:
    """(round, role, deck names) for each round's first logged game, tester first."""
    seen, out = set(), []
    for rnd, game, _first, libs, _res in sorted(logged_games(log), key=lambda g: (g[0], g[1])):
        if rnd in seen:
            continue
        seen.add(rnd)
        for role in ("tester", "bot"):
            if 0 in libs.get(role, {}):
                out.append((rnd, role, libs[role][0]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, required=True, help="the event's log.jsonl")
    ap.add_argument("--table", type=Path, required=True, help="the served bundle's build value table")
    ap.add_argument("--cards", action="store_true", help="also each of the tester's spells, by wwd")
    a = ap.parse_args()
    wwd = read_wwd(a.table)
    print(f"table {a.table}: {len(wwd)} cards; log {a.log}", flush=True)
    print("round\trole\tspells\tsum_wwd\tmean_wwd\tmissing", flush=True)
    tester = None
    for rnd, role, cards in decks_by_round(a.log):
        spells = [c for c in cards if c not in BASICS]
        vals = [wwd[c] for c in spells if c in wwd]
        missing = sorted({c for c in spells if c not in wwd})
        mean = sum(vals) / len(vals) if vals else float("nan")
        print(f"{rnd}\t{role}\t{len(spells)}\t{sum(vals):+.3f}\t{mean:+.4f}\t{','.join(missing)}", flush=True)
        if role == "tester" and tester is None:
            tester = spells
    if a.cards and tester:
        print("\nthe tester's spells (round 0):", flush=True)
        for c, n in sorted(collections.Counter(tester).items(), key=lambda kv: -wwd.get(kv[0], float("-inf"))):
            print(f"  {n} {c:30s} {wwd[c]:+.4f}" if c in wwd else f"  {n} {c:30s} (not in the table)", flush=True)


if __name__ == "__main__":
    main()
