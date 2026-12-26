"""Does the recorded corpus obey the rules of Magic? Offline, no bridge, no model.

Every other integrity tool here was written the day after a bug cost us a corpus, so each one
encodes a mistake we already made. This one encodes the GAME instead: facts that were true before
we wrote any of this and would have been checkable from the first replay ever recorded.

The motivating example is `active_player == player_index` on a combat_block row. You block on your
opponent's turn -- that is not a regression test, it is a rule -- and it was wrong on every block
row for as long as combat had been recorded. It cost a retrain to find by inference from behaviour.

Re-checked against the known recorder bugs, the invariants below catch several of them
outright: the block active_player, combat filed under seat 0, the phantom scry rows, and the
post-move board_summary. That is the argument for the approach -- the hit rate comes from the rules
being independent of our bug history, not from hindsight.

A violation here is a BUG, not a heuristic to weigh. Each check is written so that no legal game
state can trip it; where a Magic card COULD legitimately break a rule of thumb (vigilance,
flash, instant-speed effects) the check is either narrowed until it is airtight or left out. A
check that fires on legal play is worse than no check, because it trains you to skim the output.

Usage:
    .venv/Scripts/python.exe -m tools.rules_invariants data/replays/m19_v4 --limit 400
    .venv/Scripts/python.exe -m tools.rules_invariants data/replays/m19_v4 data/replays/rr_v10
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MULLIGAN_FAMILY = {"mulligan", "mulligan_scry", "mulligan_bottom", "scry"}


class Report:
    """Violations per check, with one worked example each -- a count alone is not actionable."""

    def __init__(self) -> None:
        self.hits: Counter = Counter()
        self.seen: Counter = Counter()
        self.example: dict = {}

    def check(self, name: str, ok: bool, ctx: str) -> None:
        self.seen[name] += 1
        if not ok:
            self.hits[name] += 1
            self.example.setdefault(name, ctx)

    def render(self, title: str) -> None:
        print(f"\n===== {title} =====")
        if not self.seen:
            print("  no decisions read")
            return
        width = max(len(k) for k in self.seen)
        for name in sorted(self.seen, key=lambda k: (-self.hits[k], k)):
            n, d = self.hits[name], self.seen[name]
            flag = "  VIOLATED" if n else "  ok"
            print(f"  {name:{width}}  {n:>7}/{d:<7} {n / d:>7.1%}{flag}")
            if n:
                print(f"  {'':{width}}    e.g. {self.example[name]}")


def cards(player: dict | None, zone: str) -> list:
    return [c for c in ((player or {}).get(zone) or []) if isinstance(c, dict)]


def scan(replay_dir: Path, limit: int) -> tuple[Report, Counter]:
    rep = Report()
    seat_of_type: dict = defaultdict(Counter)
    for path in sorted(replay_dir.glob("*.json"))[:limit]:
        try:
            g = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if g.get("winner") is None:
            continue
        steps = g.get("steps") or []
        gid = path.stem[:8]
        prev_turn = None
        prev_active = None
        i = 0
        while i < len(steps):
            s = steps[i]
            mv = s.get("move") or {}
            dt = mv.get("decision_type")
            me = s.get("player_index")
            if not dt or me is None:
                i += 1
                continue
            me = int(me)
            ap = s.get("active_player")
            players = (s.get("board_summary") or {}).get("players") or []
            turn = s.get("turn")
            where = f"{gid} step {s.get('step_index')} turn {turn} {dt}"
            seat_of_type[dt][me] += 1

            legal = mv.get("legal_move_ids") or []
            rep.check("chosen move is legal", mv.get("move_id") in legal if legal else True,
                      f"{where}: move_id={mv.get('move_id')} not in {legal[:6]}")

            if ap is not None and int(ap) >= 0:
                if dt == "combat_block":
                    rep.check("block is on the opponent's turn", int(ap) != me,
                              f"{where}: active_player={ap} == blocker seat {me}")
                if dt == "combat_attack":
                    rep.check("attack is on your own turn", int(ap) == me,
                              f"{where}: active_player={ap} != attacker seat {me}")

            if prev_turn is not None and isinstance(turn, int):
                rep.check("turn never goes backwards", turn >= prev_turn,
                          f"{where}: turn {prev_turn} -> {turn}")
            # The active player changes only at a turn boundary. Stated over CONSECUTIVE recorded
            # steps, so it holds regardless of how many decisions a turn contains.
            if (prev_active is not None and ap is not None and isinstance(turn, int)
                    and isinstance(prev_turn, int) and int(ap) >= 0 and prev_active >= 0):
                rep.check("active player changes only on a new turn",
                          (int(ap) == prev_active) or (turn != prev_turn),
                          f"{where}: active {prev_active} -> {ap} within turn {turn}")
            if isinstance(turn, int):
                prev_turn = turn
            if ap is not None and int(ap) >= 0:
                prev_active = int(ap)

            if len(players) >= 2:
                mine, theirs = players[me], players[1 - me]
                empty_board = not cards(mine, "battlefield") and not cards(theirs, "battlefield")
                empty_yard = not cards(mine, "graveyard") and not cards(theirs, "graveyard")
                # turn == 0 is load-bearing, not decoration. An empty board with a full hand is
                # ALSO what turn 1 looks like before the first land drop, so the state alone cannot
                # tell pre-game from the opening play: without the turn clause this fires on
                # perfectly legal turn-1 spells. A check that fires on legal play is worse
                # than no check -- it teaches you to skim the output.
                if (turn == 0 and empty_board and empty_yard
                        and len(cards(mine, "hand")) >= 6):
                    rep.check("a pre-game decision is mulligan-family", dt in MULLIGAN_FAMILY,
                              f"{where}: {dt} before turn 1 with empty boards, "
                              f"hand={len(cards(mine, 'hand'))} -- nothing has been played yet")

                # A tapped creature cannot be declared as an attacker or a blocker. Checked on the
                # OFFERED candidates, which is where an engine would have filtered them out.
                if dt in ("combat_attack", "combat_block"):
                    by_id = {c.get("id"): c for c in cards(mine, "battlefield")}
                    bad = [c.get("card_name") for c in (mv.get("legal_candidates") or [])
                           if isinstance(c, dict) and c.get("option_type") not in ("pass", None)
                           and (by_id.get(c.get("entity_id")) or {}).get("tapped") is True]
                    rep.check("no tapped creature is offered for combat", not bad,
                              f"{where}: offered tapped {bad[:3]}")

                if dt == "combat_block":
                    attacking = [c for c in cards(theirs, "battlefield") if c.get("attacking")]
                    rep.check("a block happens only against an attacker", bool(attacking),
                              f"{where}: no opposing creature is flagged attacking")

            # A discard DECLARATION must actually reduce the hand. Grouped, because the recorder
            # emits one row per card plus a terminator and the hand only changes once at the end.
            if dt == "discard" and len(players) >= 2:
                h0 = len(cards(players[me], "hand"))
                j = i
                while (j < len(steps) and (steps[j].get("move") or {}).get("decision_type") == "discard"
                       and int(steps[j].get("player_index", -1)) == me):
                    j += 1
                after = None
                for t in steps[j:]:
                    p2 = (t.get("board_summary") or {}).get("players") or []
                    if len(p2) > me and p2[me].get("hand") is not None:
                        after = len(cards(p2[me], "hand"))
                        break
                if after is not None:
                    rep.check("a discard reduces the hand", after < h0,
                              f"{where}: hand {h0} -> {after} across the whole declaration")
                i = j
                continue
            i += 1
    return rep, seat_of_type


def seat_balance(seat_of_type: Counter, rep: Report) -> None:
    """Both players make every kind of decision. A type filed entirely under one seat is the
    signature of the combat-rows-under-seat-0 bug, and needs no knowledge of that bug to flag."""
    print("\n  -- seat balance (a decision type that only ever one seat makes) --")
    for dt in sorted(seat_of_type):
        c = seat_of_type[dt]
        tot = sum(c.values())
        if tot < 30:
            continue
        top = max(c.values()) / tot
        mark = "   <<< one seat only" if top > 0.98 else ""
        print(f"     {dt:18} seat0={c[0]:>7} seat1={c[1]:>7}  max share {top:.1%}{mark}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir", type=Path, nargs="+")
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()
    for d in args.replay_dir:
        if not d.exists():
            print(f"\n(skipping {d} -- does not exist)")
            continue
        rep, seats = scan(d, args.limit)
        rep.render(str(d))
        seat_balance(seats, rep)


if __name__ == "__main__":
    main()
