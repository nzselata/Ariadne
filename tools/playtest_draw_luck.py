"""Who drew better in each playtest game: the served wwd of the cards each player drew, against their deck's?

The server logs each game's deal (tools/playtest_deals.logged_games: who went first, each player's library at the opening
draw and at every mulligan) but not the draws. So the draws are RECONSTRUCTED: the opening seven are the top seven of
the kept library, and each draw step (but the first one of the player on the play) takes the next card. That holds
until something draws, searches, mills or reorders that player's library. The game log's resolution lines say when
("You draw two cards", "When Borderland Ranger enters, you may search your library"), and the player's EXACT WINDOW
ends at the first one. A line naming no player is charged to whoever last cast the card it names, and one that is still
ambiguous ("its owner's library") ends both windows.

Every card a player played or cast is a card they drew (the CHECK: one played inside the window that the reconstruction
does not hold ends the window there, and is counted), and after the window the played-and-cast cards are the cards
known to have been drawn: SEEN = the window plus those. A recast from the graveyard counts again. After a mulligan the
bottomed cards are unknown, so the opening hand counts only the top-seven cards that were later played or cast.

Per player: d_window and d_seen, the mean wwd of those cards minus the mean wwd of the whole deck (lands included,
every card at the served build table's value, tools/playtest_deck_wwd.read_wwd). The tester's minus the bot's is the
game's draw edge: positive, the tester drew better relative to their own deck.

    .venv\\Scripts\\python.exe -m tools.playtest_draw_luck --log <event>/log.jsonl --table <bundle>/build_values.tsv
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.playtest_deals import BOT, TESTER, logged_games  # noqa: E402
from tools.playtest_deck_wwd import read_wwd  # noqa: E402

ROLE = {TESTER: "tester", BOT: "bot"}
# a resolved effect that draws, searches, mills or reorders a library (the draw step's own line is "X's Draw step")
LIBRARY = re.compile(r"\bdraws?\b|\bsearch(es)?\b|top of|look at the top|shuffl|\bmills?\b|\bscry\b", re.I)
CAST = re.compile(r"^(You|Ariadne) cast (.+?)(?: targeting .*)?$")
PLAYED = re.compile(r"^(You|Ariadne) played (.+?) \(\d+\)$")
TURN = re.compile(r"^Turn (\d+) \((You|Ariadne)\)$")
DRAW_STEP = re.compile(r"^(Your|Ariadne's) Draw step$")
KEPT = re.compile(r"^(You|Ariadne) has kept a hand of (\d+) cards$")
NAMED = re.compile(r"^(?:When(?:ever)? )?([^(\-,]+?)(?: \(\d+\))?(?: enters| -|,)")


def game_logs(log: Path) -> dict:
    """(round, game) -> the game_end record's Forge game log lines."""
    out = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "game_end":
            out[(e["round"], e["game"])] = e.get("log") or []
    return out


def affected(line: str, last_caster: dict) -> set:
    """The roles whose library a resolution line touches."""
    who = set()
    if re.search(r"\bAriadne\b", line):
        who.add("bot")
    if re.search(r"\bYou (draw|search|mill|look|shuffle|put)", line):
        who.add("tester")
    if who:
        return who
    if "owner's library" in line:
        return {"tester", "bot"}
    m = NAMED.match(line)
    if m and m.group(1).strip() in last_caster:
        return {last_caster[m.group(1).strip()]}
    return {"tester", "bot"}


def reconstruct(lines: list, first: str, libs: dict) -> dict:
    """role -> {window: [names], seen: [names], end: turn the window ended or None, misses: count, mull: k}."""
    st = {}
    for role in ("tester", "bot"):
        k = max(libs[role])
        st[role] = {"lib": libs[role][k], "drawn": 7, "first_draw": role == first, "open": True, "end": None,
                    "misses": 0, "mull": k, "played": [], "window_played": collections.Counter()}
    turn, last_caster = 0, {}
    for x in lines:
        m = TURN.match(x)
        if m:
            turn = int(m.group(1))
            continue
        m = DRAW_STEP.match(x)
        if m:
            s = st["tester" if m.group(1) == "Your" else "bot"]
            if s["first_draw"]:
                s["first_draw"] = False                # the player on the play skips their first draw
            else:
                s["drawn"] += 1
            continue
        m = CAST.match(x) or PLAYED.match(x)
        if m:
            role, name = ROLE[m.group(1)], m.group(2).strip()
            if CAST.match(x):
                last_caster[name] = role
            s = st[role]
            s["played"].append(name)
            if s["open"]:
                known = collections.Counter(s["lib"][:min(s["drawn"], len(s["lib"]))])
                s["window_played"][name] += 1
                if s["window_played"][name] > known[name]:
                    s["misses"] += 1
                    s["open"], s["end"], s["at"] = False, turn, s["drawn"]
            continue
        if LIBRARY.search(x) and not x.startswith("Whenever an opponent casts"):
            for role in affected(x, last_caster):
                if st[role]["open"]:
                    st[role]["open"], st[role]["end"], st[role]["at"] = False, turn, st[role]["drawn"]
    out = {}
    for role, s in st.items():
        n = s["drawn"] if s["open"] else s["at"]
        window = list(s["lib"][:min(n, len(s["lib"]))])
        if s["mull"] > 0:                               # the bottomed cards are unknown: keep the played ones only
            hand = collections.Counter(window[:7])
            kept = collections.Counter()
            for nm in s["played"]:
                if kept[nm] < hand[nm]:
                    kept[nm] += 1
            window = list(kept.elements()) + window[7:]
        seen = collections.Counter(window)
        for nm, c in collections.Counter(s["played"]).items():
            if c > seen[nm]:
                seen[nm] = c
        out[role] = {"window": window, "seen": list(seen.elements()), "end": s["end"], "misses": s["misses"],
                     "mull": s["mull"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, required=True, help="the event's log.jsonl")
    ap.add_argument("--table", type=Path, required=True, help="the served bundle's build value table")
    a = ap.parse_args()
    wwd = read_wwd(a.table)
    logs = game_logs(a.log)

    def mean(cards):
        v = [wwd[c] for c in cards if c in wwd]
        return sum(v) / len(v) if v else float("nan")

    print("round\tgame\twinner\tfirst\t" + "\t".join(
        f"{r}_{c}" for r in ("tester", "bot") for c in ("end", "n_window", "d_window", "n_seen", "d_seen", "misses"))
          + "\tedge_window\tedge_seen", flush=True)
    rows = []
    for rnd, game, first, libs, res in sorted(logged_games(a.log), key=lambda g: (g[0], g[1])):
        if (rnd, game) not in logs or res is None:
            continue
        r = reconstruct(logs[(rnd, game)], first, libs)
        d = {}
        cells = []
        for role in ("tester", "bot"):
            deck = mean(libs[role][0])
            d[role] = (mean(r[role]["window"]) - deck, mean(r[role]["seen"]) - deck)
            cells += [str(r[role]["end"] if r[role]["end"] is not None else "-"), str(len(r[role]["window"])),
                      f"{d[role][0]:+.4f}", str(len(r[role]["seen"])), f"{d[role][1]:+.4f}", str(r[role]["misses"])]
        edge = (d["tester"][0] - d["bot"][0], d["tester"][1] - d["bot"][1])
        rows.append((res, edge))
        print(f"{rnd + 1}\t{game}\t{'tester' if res == 1 else 'bot' if res == 0 else 'draw'}\t{first}\t"
              + "\t".join(cells) + f"\t{edge[0]:+.4f}\t{edge[1]:+.4f}", flush=True)
    for label, want in (("tester won", 1), ("bot won", 0)):
        e = [x for res, x in rows if res == want]
        if e:
            print(f"# {label}: {len(e)} games, mean edge window {sum(x[0] for x in e) / len(e):+.4f}, "
                  f"seen {sum(x[1] for x in e) / len(e):+.4f}", flush=True)


if __name__ == "__main__":
    main()
