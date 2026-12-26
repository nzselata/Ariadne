"""Do two runs make the SAME DECISIONS, move for move -- not just reach the same winners?

A performance flag that is meant to be behaviour-neutral must be checked against that claim, and
"same winner" is far too weak: a change can flip decisions all game and still land on the same
result, especially in a format where most deals are decided by the deal rather than the pilot.
This compares the recorded decision STREAM of matched games.

*** IT NEEDS A CONTROL ARM, AND THAT IS THE WHOLE POINT. ***
Identical seeds already diverge on their own: `MyRandom` is JVM-global, so a game's shuffle depends
on what else that JVM has run, so some same-seed games come out non-identical with NO code
change. Comparing ON against OFF alone therefore
cannot tell a flag's effect from that floor. Run three arms:

    A = flags OFF        B = flags OFF (second JVM)        C = flags ON

`A vs B` measures the engine's own divergence floor. `A vs C` measures the flag. The flag is
behaviour-neutral when the two rates agree; a flag that diverges MORE than the floor has changed
play, however good its win rate looks.

Games are matched on (on_play_deck, on_draw_deck, game_seed) -- the deal identity -- and never on
file order or index, which would silently pair unrelated games as soon as one arm's game count
differs.

*** COMPARE WHAT WAS CHOSEN, NOT ITS INDEX. *** `move_id` is a position in that decision's candidate
list, so two arms can record the same id for different actions whenever the list is built in a
different order. Three levels are reported and they answer different questions:

    actual move     (option_type, entity_id, description) -- what the pilot really did
    candidate list  the legal options it chose among -- a difference here is a LEGALITY difference
    state           the board after identical actual moves -- a difference here is the engine
                    computing something different from the same inputs

The candidate list is the one that localises a bug. `-Daz.pinstatics`, for example, produced deals
with identical moves but different state, and the cause was legible only there: some deals had the
same chosen moves over DIFFERENT candidate lists, i.e. a stale pinned static ability changed a creature's
attack/block legality, so it never attacked and stayed untapped. State alone said "corruption";
the candidate lists said which subsystem.

    .venv\\Scripts\\python.exe -m tools.compare_decision_streams \\
        --a data/replays/idA --b data/replays/idB --c data/replays/idC
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_streams(d: Path) -> dict[tuple, dict]:
    """(on_play, on_draw, seed) -> {moves, states, opening} for each completed game.

    States are carried as well as moves because MOVES ALONE CANNOT SEPARATE the two failure modes.
    Same-seed games already diverge on their own (JVM-global MyRandom), so a differing move stream
    proves nothing. The sharp question is the other one: where two runs made the IDENTICAL moves,
    did the engine end up in the identical state? A "no" there is not randomness -- it is the
    engine computing something different from the same inputs, i.e. corruption.
    """
    out: dict[tuple, list] = {}
    for path in sorted(d.glob("*.json")):
        try:
            g = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue                      # a replay still being written; skip rather than crash
        if g.get("status") != "completed":
            continue
        key = (g.get("on_play_deck"), g.get("on_draw_deck"), g.get("game_seed"))
        if None in key:
            continue
        steps = g.get("steps") or []
        moves = [st.get("move") or {} for st in steps]
        rec = {
            # WHAT was chosen, not where it sat in the list -- see the module docstring.
            "moves": [(m.get("decision_type"), m.get("option_type"), m.get("entity_id"),
                       m.get("description")) for m in moves],
            "ids": [(m.get("decision_type"), m.get("move_id")) for m in moves],
            "cands": [[(c.get("option_type"), c.get("entity_id"), c.get("secondary_entity_id"),
                        c.get("card_name")) for c in (m.get("legal_candidates") or [])]
                      for m in moves],
            "states": [json.dumps(st.get("board_summary"), sort_keys=True) for st in steps],
            "opening": json.dumps(steps[0].get("board_summary") if steps else None, sort_keys=True),
        }
        stream = rec
        # A seed can legitimately repeat across agent_seat values; keep the longer stream rather
        # than letting dict order decide which one is compared.
        if key not in out or len(stream["moves"]) > len(out[key]["moves"]):
            out[key] = stream
    return out


def compare(x: dict[tuple, list], y: dict[tuple, list], label: str) -> dict:
    shared = sorted(set(x) & set(y))
    identical = 0
    first_div = []
    decisions = 0
    same_open = 0
    bad_state = []
    bad_cands = []
    alias = []
    for k in shared:
        a, b = x[k]["moves"], y[k]["moves"]
        decisions += min(len(a), len(b))
        if x[k]["opening"] == y[k]["opening"]:
            same_open += 1
        if x[k]["ids"] == y[k]["ids"] and a != b:
            alias.append(k)           # same index, different action
        if a == b:
            identical += 1
            # *** THE ONE THAT MATTERS: identical moves must give identical state. ***
            if x[k]["states"] != y[k]["states"]:
                bad_state.append(k)
            # A legality difference under identical play -- what localises the subsystem.
            if x[k]["cands"] != y[k]["cands"]:
                bad_cands.append(k)
            continue
        for i, (p, q) in enumerate(zip(a, b)):
            if p != q:
                first_div.append(i)
                break
        else:
            first_div.append(min(len(a), len(b)))   # identical prefix, different length
    n = len(shared)
    rate = 100.0 * (n - identical) / n if n else float("nan")
    print(f"{label}: {n} matched deals | identical {identical} | diverged {n - identical} "
          f"({rate:.1f}%) | decisions compared {decisions:,}")
    if first_div:
        med = sorted(first_div)[len(first_div) // 2]
        print(f"    first divergence at decision: min {min(first_div)} median {med} "
              f"max {max(first_div)}")
    print(f"    same opening state: {same_open}/{n}   "
          f"*** identical moves but DIFFERENT state: {len(bad_state)} ***")
    print(f"    identical moves over DIFFERENT candidate lists (legality): {len(bad_cands)}"
          + (f"   | same move_id meaning a different action: {len(alias)}" if alias else ""))
    return {"n": n, "identical": identical, "diverged": n - identical, "rate": rate,
            "bad_state": len(bad_state), "bad_keys": bad_state, "bad_cands": len(bad_cands)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True, help="arm A replays (flags OFF)")
    ap.add_argument("--b", type=Path, help="arm B replays (flags OFF, second JVM) -- the CONTROL")
    ap.add_argument("--c", type=Path, help="arm C replays (flags ON)")
    args = ap.parse_args()

    A = load_streams(args.a)
    print(f"A (off):  {len(A)} completed games")
    ctrl = flag = None
    if args.b:
        B = load_streams(args.b)
        print(f"B (off):  {len(B)} completed games")
        ctrl = compare(A, B, "A vs B  [control: engine's own divergence floor]")
    if args.c:
        C = load_streams(args.c)
        print(f"C (on):   {len(C)} completed games")
        flag = compare(A, C, "A vs C  [flag under test]")

    if ctrl and flag and ctrl["n"] and flag["n"]:
        print()
        if flag["bad_state"] > ctrl["bad_state"]:
            print(f"VERDICT: STATE CORRUPTION -- {flag['bad_state']} deals reached a different "
                  f"state from identical moves (control: {ctrl['bad_state']}). This is not RNG. "
                  "Do not ship.")
            if flag["bad_cands"] > ctrl["bad_cands"]:
                print(f"         {flag['bad_cands']} of them also differ in the CANDIDATE LIST "
                      "(control: "
                      f"{ctrl['bad_cands']}) -- the flag changed what was LEGAL, so look at the "
                      "legality path (statics/keywords), not the state writer.")
        elif flag["rate"] <= ctrl["rate"] + 1e-9:
            print(f"VERDICT: flag divergence {flag['rate']:.1f}% <= control {ctrl['rate']:.1f}% -- "
                  "no evidence the flag changes decisions.")
        else:
            print(f"VERDICT: flag divergence {flag['rate']:.1f}% EXCEEDS control "
                  f"{ctrl['rate']:.1f}% -- the flag changes play. Do not ship on a win-rate "
                  "argument.")
        print("Read the control first: if it is already high, the comparison has little power and "
              "the arms need to run one game per JVM to remove the shared RNG.")


if __name__ == "__main__":
    main()
