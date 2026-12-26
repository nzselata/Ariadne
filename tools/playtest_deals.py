"""Did our pilot do better or worse than the tester on the very deals the tester played? Playtest deals -> replay inputs, then the paired comparison.

The playtest server logs every game's deal (forge.azbridge.Deal: who went first, each player's library at the opening
draw, each mulligan's reshuffle) as "deal" lines in the event's log.jsonl. `make` turns every logged game into a
self-play pairing whose game 1 is dealt exactly that way (SelfPlay -Daz.dealplans), with the tester's deck on seat 0
and the bot's deck on seat 1, both played by the pilot; `compare` pairs each replayed game with the tester's own
result on the same deal.

A deck is the multiset of names in its player's opening library, so it is the deck as that game was played (after
sideboarding), never a reconstruction from the build and board records. Only games whose deal is complete in the log
(first player, both opening libraries) are made; each mulligan the tester took is replayed only if the pilot takes it
too, and a mulligan the pilot takes that the tester did not draws a fresh shuffle (counted in the run's DEAL PLANS line).

    .venv\\Scripts\\python.exe -m tools.playtest_deals make --logs /var/lib/playtest-copy --name pt_deals
    .venv\\Scripts\\python.exe -m tools.collect_value_corpus --name pt_deals --no-guard ... \\
        --decklist data/az/limited/pt_deals/decklist.txt --games <pairs> --pair-offset 0 \\
        --jvm-flags "... -Daz.dealplans=<abs path>/data/az/limited/pt_deals/dealplans.tsv"
    .venv\\Scripts\\python.exe -m tools.playtest_deals compare --name pt_deals --games data/az/c_pt_deals/games.tsv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTER, BOT = "You", "Ariadne"           # the server's names for the two seats (PlaySession)


def logged_games(log: Path):
    """Each game of one event log with a complete deal: (round, game, first role, {role: [libraries by mulligan]},
    the tester's result 1/0/0.5 or None if the game never ended)."""
    deals = collections.defaultdict(lambda: {"first": None, "libs": collections.defaultdict(dict)})
    ends = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue                                   # a torn last line
        t = r.get("type")
        if t == "deal":
            d = deals[(r["round"], r["game"])]
            if r["what"] == "first":
                d["first"] = r["role"]
            elif r["what"] == "library":
                d["libs"][r["role"]][int(r["mulligan"])] = r["cards"]
        elif t == "game_end":
            w = r.get("winner")
            ends[(r["round"], r["game"])] = 1.0 if w == TESTER else 0.0 if w == BOT else 0.5
    for k in sorted(deals):
        d = deals[k]
        if d["first"] and all(0 in d["libs"][role] for role in ("tester", "bot")):
            yield k[0], k[1], d["first"], d["libs"], ends.get(k)


def make(a) -> None:
    known = set()
    for line in a.card_index.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            known.add(line.split("\t", 1)[1].strip().strip('"').lower())
    out = ROOT / "data" / "az" / "limited" / a.name
    (out / "decks").mkdir(parents=True, exist_ok=True)
    paths, plans, manifest, unknown = [], [], [], collections.Counter()
    for log in sorted(Path(a.logs).glob("*/log.jsonl")):
        event = log.parent.name
        for rnd, game, first, libs, result in logged_games(log):
            pair = len(manifest)
            seats = ("tester", "bot")
            idx = []
            for role in seats:
                cards = collections.Counter(libs[role][0])
                for c in cards:
                    if c.lower() not in known:
                        unknown[c] += 1
                dck = out / "decks" / f"g{pair}_{role}.dck"
                body = "\n".join(f"{n} {c}" for c, n in sorted(cards.items()))
                dck.write_text(f"[metadata]\nName={a.name} {event} r{rnd} g{game} {role}\n[Main]\n{body}\n",
                               encoding="utf-8")
                idx.append(len(paths))
                paths.append(str(dck.resolve()))
            plans.append(f"P\t{pair}\t{first}\t{seats[0]}\t{seats[1]}")
            for role in seats:
                for k in sorted(libs[role]):
                    plans.append("\t".join(["L", str(pair), role, str(k)] + libs[role][k]))
            manifest.append((pair, event, rnd, game, first, "" if result is None else result, idx[0], idx[1]))
    if unknown:
        raise SystemExit(f"*** {len(unknown)} card names not in {a.card_index} (would be padding): "
                         f"{unknown.most_common(10)}")
    (out / "decklist.txt").write_text(
        f"# {a.name}: {len(manifest)} logged playtest games from {a.logs}, tester deck on seat 0\n"
        + "\n".join(paths) + "\n" + "\n".join(f"pair {m[6]} {m[7]}" for m in manifest) + "\n", encoding="utf-8")
    (out / "dealplans.tsv").write_text("\n".join(plans) + "\n", encoding="utf-8")
    with open(out / "manifest.tsv", "w", encoding="utf-8", newline="") as fh:
        fh.write("pair\tevent\tround\tgame\tfirst\ttester_result\ttester_deck\tbot_deck\n")
        for m in manifest:
            fh.write("\t".join(str(x) for x in m) + "\n")
    print(f"{len(manifest)} games with a complete deal -> {out} (decklist.txt, dealplans.tsv, manifest.tsv); "
          f"every card resolves in {a.card_index.name}", flush=True)


def compare(a) -> None:
    out = ROOT / "data" / "az" / "limited" / a.name
    man = list(csv.DictReader(open(out / "manifest.tsv", encoding="utf-8"), delimiter="\t"))
    deck_paths = [l for l in (out / "decklist.txt").read_text(encoding="utf-8").splitlines()
                  if l and not l.startswith("#") and not l.startswith("pair ")]
    by_decks = {(deck_paths[int(m["tester_deck"])], deck_paths[int(m["bot_deck"])]): m for m in man}
    pilot = {}
    for r in csv.DictReader(open(a.games, encoding="utf-8"), delimiter="\t"):
        ds = tuple(r.get("decks", "").split(";"))
        if ds in by_decks:                             # seat 0 holds the tester's deck
            w = int(r["winner"])
            pilot[by_decks[ds]["pair"]] = 1.0 if w == 0 else 0.0 if w == 1 else 0.5
    rows = [(m, pilot[m["pair"]]) for m in man if m["pair"] in pilot and m["tester_result"] != ""]
    print("pair\tevent\tround\tgame\ttester\tpilot_in_tester_seat", flush=True)
    for m, p in rows:
        print(f"{m['pair']}\t{m['event']}\t{m['round']}\t{m['game']}\t{m['tester_result']}\t{p}", flush=True)
    if not rows:
        print("no replayed game has a logged result yet", flush=True)
        return
    d = [float(m["tester_result"]) - p for m, p in rows]
    n = len(d)
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
    both = collections.Counter((float(m["tester_result"]), p) for m, p in rows)
    print(f"\n{n} deals: tester won {sum(float(m['tester_result']) for m, _ in rows):.1f}, pilot in his seat won "
          f"{sum(p for _, p in rows):.1f}; tester minus pilot per deal {mean:+.3f} (se {se:.3f})", flush=True)
    print(f"both won {both[(1.0, 1.0)]}, only tester {both[(1.0, 0.0)]}, only pilot {both[(0.0, 1.0)]}, "
          f"both lost {both[(0.0, 0.0)]}", flush=True)
    print(f"replays: {len(pilot)} of {len(man)} logged games", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--logs", required=True, help="a playtest data folder: one folder per event, each with log.jsonl")
    m.add_argument("--name", required=True, help="output: data/az/limited/<name>/")
    m.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    c = sub.add_parser("compare")
    c.add_argument("--name", required=True)
    c.add_argument("--games", required=True, help="the replay batch's games.tsv")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else compare(a)


if __name__ == "__main__":
    main()
