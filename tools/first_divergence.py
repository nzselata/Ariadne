"""Same deal, same state, different pilot: where did the agent's play first differ from Forge's?

The current-system counterpart of rr_postmortem's first-divergence readout, for Forge game logs written by
-Daz.trace=dumpgamelog (<tracedir>/dumpgamelog/, one file per game, `deal<NNNNN>_forge<seat0>,<seat1>.txt`). A paired eval plays each deal twice with
the pilots swapped: in one leg the agent pilots seat 0 and Forge seat 1, in the other the reverse, from the same seed.
Both games therefore begin identically -- same libraries, same opening hands -- and stay identical until a pilot
chooses differently. The first differing log line is that choice, made on an identical state, by the agent in one game
and by Forge in the other: a direct comparison no aggregate can give.

*** ONLY THE FIRST DIVERGENCE IS A CLEAN COMPARISON. *** After it the two games are different games; later
differences are consequences, not decisions to compare.

    .venv/Scripts/python.exe tools/first_divergence.py logs/lb_both8_games [--context 6]
"""
import argparse
import re
from pathlib import Path

NOISE = ("PHASE", "PLAYER_CONTROL", "MANA")        # phase ticks and mana taps are not choices


BASIC = re.compile(r"(Plains|Island|Swamp|Mountain|Forest) \(\d+\)")


def events(path: Path, ignore_basics: bool = False) -> list:
    """The game's choices and their visible results, in order. A combat declaration (a COMBAT line plus its
    untagged continuation lines) is ONE event whose attackers/blockers are compared as a set: the log's order within a
    declaration is not a choice, and reading it as one reported divergences that were only reorderings."""
    out = []
    for ln in path.read_text(encoding="utf8", errors="replace").splitlines()[1:]:
        kind = ln.split("\t", 1)[0] if "\t" in ln else ""
        # the main-phase markers stay: a declaration with no attackers writes no COMBAT line, so without them a
        # postcombat cast after no attack reads as a precombat cast
        if kind in NOISE and not (kind == "PHASE" and "Main phase" in ln):
            continue
        if ignore_basics:
            ln = BASIC.sub("a basic", ln)                # which basic was played is not the choice under study
        if kind == "COMBAT":
            out.append(["COMBAT", ln.split("\t", 1)[1]])
            continue
        if kind == "MULLIGAN":
            # the two seats' mulligan lines interleave in an order that differs between legs, so the run of them is
            # ONE event compared as a set; read line by line, seat 0's keep was compared against seat 1's
            if out and isinstance(out[-1], tuple):
                out[-1] = tuple(sorted(out[-1] + (ln,)))
            else:
                out.append((ln,))
            continue
        if not kind and out and isinstance(out[-1], list):
            out[-1].append(ln)                         # a continuation of the declaration above
            continue
        out.append(ln)
    norm = []
    for e in out:
        if isinstance(e, list):
            parts = []
            for p in e[1:]:
                m = re.match(r"(Agent-\d assigned )(.+)( to attack .*)", p)
                if m:
                    p = m.group(1) + " and ".join(sorted(re.split(r", | and ", m.group(2)))) + m.group(3)
                parts.append(p)
            e = "COMBAT\t" + " | ".join(sorted(parts))
        elif isinstance(e, tuple):
            e = "MULLIGAN\t" + " | ".join(x.split("\t", 1)[1] for x in e)
        norm.append(e)
    return norm


def seat_of(line: str):
    m = re.search(r"Agent-(\d)", line)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--context", type=int, default=6, help="lines of shared history printed before the divergence")
    ap.add_argument("--ignore-basics", action="store_true",
                    help="treat every basic land as the same card, so a different basic played is not a divergence "
                         "(the first divergence past a basic-land choice; the games already differ in their mana there)")
    a = ap.parse_args()
    legs = {}
    for f in sorted(a.dir.glob("deal*_forge*.txt")):
        m = re.match(r"deal(\d+)_forge(\w+),(\w+)\.txt", f.name)
        legs.setdefault(int(m.group(1)), {})[(m.group(2), m.group(3))] = f
    summary = []
    for deal, g in sorted(legs.items()):
        if len(g) != 2:
            continue
        fa = g[("false", "true")]            # agent seat 0, Forge seat 1
        fb = g[("true", "false")]            # Forge seat 0, agent seat 1
        ea, eb = events(fa, a.ignore_basics), events(fb, a.ignore_basics)
        heads = [f.read_text(encoding="utf8", errors="replace").splitlines()[0] for f in (fa, fb)]
        wins = [int(re.search(r"winner=(-?\d+)", h).group(1)) for h in heads]
        i = 0
        while i < min(len(ea), len(eb)) and ea[i] == eb[i]:
            i += 1
        turn = "?"
        for ln in ea[:i][::-1]:
            m = re.match(r"TURN\tTurn (\d+) \((Agent-\d)\)", ln)
            if m:
                turn = f"{m.group(1)} ({m.group(2)}'s)"
                break
        la = ea[i] if i < len(ea) else "(game over)"
        lb = eb[i] if i < len(eb) else "(game over)"
        # A TURN line names the player whose turn BEGINS: the one who passed is the previous turn's active player, so
        # a play-vs-pass divergence must take its seat from the play, or from the turn in progress when both passed.
        active = None
        for ln in ea[:i][::-1]:
            m = re.match(r"TURN\tTurn \d+ \(Agent-(\d)\)", ln)
            if m:
                active = int(m.group(1))
                break
        acts = [seat_of(x) for x in (la, lb) if not x.startswith("TURN") and seat_of(x) is not None]
        s = acts[0] if acts else active
        # in leg a seat 0 is the agent; in leg b seat 1 is
        agent_line, forge_line = (la, lb) if s == 0 else (lb, la)
        summary.append((deal, turn, s, agent_line, forge_line))
        print(f"=== deal {deal}: agent lost {'both' if wins == [1, 0] else 'not both'}; first divergence after {i} shared "
              f"events, turn {turn}, seat {s} -- the agent pilots it in {'leg a' if s == 0 else 'leg b'}")
        for ln in ea[max(0, i - a.context):i]:
            print(f"    shared | {ln}")
        print(f"    AGENT  | {agent_line}")
        print(f"    FORGE  | {forge_line}")
        print(flush=True)


if __name__ == "__main__":
    main()
