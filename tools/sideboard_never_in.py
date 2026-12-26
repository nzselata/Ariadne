"""Which sideboard cards does the sideboarder never bring in, and does it bring cards in against the right opponents?
Reads the match logs (SelfPlay's MatchLog, match.tsv) of Bo3 corpora with -Daz.sideboarder: every game 2 or 3 a net seat
(not a Forge seat) played, its board ("+2 Feed the Clan, -2 Thoughtseize") and both decks. A card is "offered" in a game
when it is in the boarding list's 15, and "in" when the board brought at least one copy of it in.

  never in, by name   the share of distinct sideboard SPELL names, over every list the net boarded, that no board
                      brought in (the board should learn a use for every card a list sideboards)
  never in, by slot   the same over (list, name): a misbuilt 15 can hold a card its list never wants
  vs red aggro        per name, the in-rate against red-aggro opponents (tools/meta_report.RED_AGGRO) next to the rest
  --cards             the named cards' in-rates per opponent archetype

    .venv\\Scripts\\python.exe -m tools.sideboard_never_in --corpus data/az/c_bl2_e005_eval102_a data/az/c_bl2_e005_eval102_b
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.meta_report import FMT  # noqa: E402
from tools.cluster_archetypes import is_land, read_dck  # noqa: E402
from tools.meta_report import RED_AGGRO, deck_archetypes  # noqa: E402

# one move of a board string; a card name may itself hold ", " so a move ends only where the next "+N "/"-N " starts
MOVE = re.compile(r"([+-])(\d+) (.+?)(?=, [+-]\d+ |$)")


def brought_in(board: str) -> set[str]:
    return {m.group(3) for m in MOVE.finditer(board) if m.group(1) == "+"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", nargs="+", type=Path, required=True, help="corpus directories holding match.tsv, or match.tsv copies")
    ap.add_argument("--cards", nargs="*", default=["Negate", "Feed the Clan"])
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    arch = deck_archetypes()
    rows = []
    for c in a.corpus:
        with open(c / "match.tsv" if c.is_dir() else c, encoding="utf-8") as fh:
            rows += [r for r in csv.DictReader(fh, delimiter="\t") if int(r["game"]) >= 2]
    decks = {r[f"deck_seat{s}"] for r in rows for s in (0, 1) if not int(r[f"forge_seat{s}"])}
    raw = {d: sorted(read_dck(FMT / "dck" / f"{d}.dck", section="Sideboard")) for d in decks}
    every = sorted({x for nm in raw.values() for x in nm})
    land = dict(zip(every, is_land(every).tolist()))         # one catalog read for every name
    # spells only: a board fills spell slots (the lands are pre-slotted), so a sideboard land never comes in
    sbs = {d: {x for x in nm if not land[x]} for d, nm in raw.items()}

    offered, came = Counter(), Counter()                       # (deck, name)
    off_cls, in_cls = Counter(), Counter()                     # (name, opponent class)
    off_arch, in_arch = Counter(), Counter()                   # (name, opponent archetype)
    games = boarded = 0
    for r in rows:
        for s in (0, 1):
            if int(r[f"forge_seat{s}"]):
                continue
            deck, opp = r[f"deck_seat{s}"], r[f"deck_seat{1 - s}"]
            ins = brought_in(r[f"board_seat{s}"])
            games += 1
            boarded += bool(ins)
            oa = arch.get(opp, "?")
            cls = "red aggro" if oa in RED_AGGRO else "other"
            for nm in sbs[deck]:
                hit = nm in ins
                offered[deck, nm] += 1
                came[deck, nm] += hit
                off_cls[nm, cls] += 1
                in_cls[nm, cls] += hit
                off_arch[nm, oa] += 1
                in_arch[nm, oa] += hit
    names = {nm for _, nm in offered}
    never_names = sorted(nm for nm in names if not any(came[d, n] for d, n in offered if n == nm))
    never_slots = sum(1 for k in offered if came[k] == 0)
    print(f"{games:,} net-seat games 2/3 over {len(sbs):,} lists; a board brought a card in in {boarded:,}", flush=True)
    print(f"NEVER IN, BY NAME: {100 * len(never_names) / max(len(names), 1):.1f}% of {len(names):,} sideboard card names "
          f"({len(never_names):,})", flush=True)
    print(f"never in, by (list, card): {100 * never_slots / max(len(offered), 1):.1f}% of {len(offered):,}", flush=True)
    print("  never in: " + "; ".join(never_names), flush=True)

    def rate(i, o):
        return f"{100 * i / o:5.1f}% of {o:,}" if o else "      -"

    print("in-rate vs red aggro | vs other, the names brought in most against red aggro:", flush=True)
    for nm in sorted(names, key=lambda n: -in_cls[n, "red aggro"] / max(off_cls[n, "red aggro"], 1))[:a.top]:
        print(f"  {nm:32s} {rate(in_cls[nm, 'red aggro'], off_cls[nm, 'red aggro'])} | "
              f"{rate(in_cls[nm, 'other'], off_cls[nm, 'other'])}", flush=True)
    for nm in a.cards:
        if not any(n == nm for n, _ in off_arch):
            print(f"{nm}: in no boarding list's 15", flush=True)
            continue
        print(f"{nm}: in-rate by opponent archetype (vs red aggro {rate(in_cls[nm, 'red aggro'], off_cls[nm, 'red aggro'])},"
              f" vs other {rate(in_cls[nm, 'other'], off_cls[nm, 'other'])})", flush=True)
        for (n, oa), o in sorted(off_arch.items(), key=lambda kv: -kv[1]):
            if n == nm and o >= 5:
                print(f"  {oa:32s} {rate(in_arch[n, oa], o)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
