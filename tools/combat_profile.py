"""Combat behaviour profile from recorded round-robin replays, agent vs Forge, side by side.

Written to measure whether removing the `attacking`/`blocking` decision leak (see
dataset.strip_combat_decision_leak) actually changed how the agent fights.

Two things this has to get right, both of which quietly corrupt the numbers otherwise:

1. **A terminal "done" is not a refusal.** Forge declares attackers through the same pick loop the
   agent does, so declaring 3 attackers produces 3 commit rows and 1 "done" row. Counting every
   "done" as a decline makes Forge look like it refuses safe attacks several times more often than
   it really does. A refusal is declining at the FIRST window of that side's combat phase, with nothing
   committed yet -- so only the first window per (side, turn) is scored.

2. **The chosen move does not record its target.** `secondary_entity_id` is null on every chosen
   move in these replays; the blocked attacker only exists in `legal_candidates`. Resolving the
   chosen `move_id` against that list is the only way to tell "blocked one attacker twice"
   (a multi-block) from "blocked two different attackers".

"Safe" means the defender controls no untapped creature that could block.

Usage:
    python -m tools.combat_profile data/replays/rr_swept data/replays/rr_v3
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SIDES = ("agent", "forge")


def creatures(player: dict | None) -> list[dict]:
    return [c for c in ((player or {}).get("battlefield") or [])
            if isinstance(c, dict) and "power" in c]


def by_id(player: dict | None, entity_id) -> dict | None:
    for c in creatures(player):
        if c.get("id") == entity_id:
            return c
    return None


def kills(attacker: dict, defender: dict) -> bool:
    """Would `attacker`'s combat damage destroy `defender` this turn?"""
    kw = {str(k).lower() for k in (attacker.get("keywords") or ())}
    power = float(attacker.get("power") or 0)
    if power <= 0:
        return False
    if "deathtouch" in kw:
        return True
    remaining = float(defender.get("toughness") or 0) - float(defender.get("damage") or 0)
    return power >= remaining


def strikes_first(a: dict, b: dict) -> bool:
    """True if `a` deals its damage in a step before `b` does."""
    ka = {str(k).lower() for k in (a.get("keywords") or ())}
    kb = {str(k).lower() for k in (b.get("keywords") or ())}
    a_fs = "first_strike" in ka or "double_strike" in ka
    b_fs = "first_strike" in kb or "double_strike" in kb
    return a_fs and not b_fs


def classify_block(blocker: dict, attacker: dict) -> str:
    """One 1-v-1 block -> chump | trade | favourable | stall.

    A chump block is the thing worth counting: the blocker dies and the attacker lives, i.e. a
    creature spent purely to absorb damage. Uses the recorded keyword list rather than raw P/T,
    since deathtouch and first strike invert the result outright, and subtracts damage already
    marked so a creature that has been burned is not scored as though it were fresh.

    Approximations, both bounded by what the snapshot records: damage assignment in a MULTI-block
    is not modelled (each pairing is scored 1-v-1, and multi-blocks are counted separately so the
    distortion is visible), and pump/trick spells cast after blockers are ignored.
    """
    a_kills_b = kills(attacker, blocker)
    b_kills_a = kills(blocker, attacker)
    # A first-striker that kills its opposite number never takes damage back.
    if a_kills_b and strikes_first(attacker, blocker):
        b_kills_a = False
    elif b_kills_a and strikes_first(blocker, attacker):
        a_kills_b = False
    if a_kills_b and b_kills_a:
        return "trade"
    if a_kills_b:
        return "chump"
    if b_kills_a:
        return "favourable"
    return "stall"


def chosen_candidate(move: dict) -> dict | None:
    """The candidate the move actually selected, recovered by move_id (see module docstring)."""
    mid = move.get("move_id")
    for c in (move.get("legal_candidates") or []):
        if isinstance(c, dict) and c.get("move_id") == mid:
            return c
    return None


def profile(replay_dir: Path) -> dict:
    agg: dict = {s: defaultdict(float) for s in SIDES}
    games = 0
    for path in sorted(replay_dir.glob("*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("winner") is None:
            continue
        # A collection replay has agent_seat=None: both seats are forge_ai, so there is no agent
        # and every row belongs in the `forge` column. Skipping those (which this did) silently
        # excluded the whole TRAINING CORPUS -- 18k games -- from a tool whose numbers are only
        # interpretable against it, and reported it as "0 decisive replays" rather than an error.
        seat = d.get("agent_seat")
        seat = int(seat) if seat is not None else None
        games += 1
        seen_first: set = set()          # (side, turn, dtype) whose first window is already scored
        combat_turns = {s: set() for s in SIDES}
        blockers_on: dict = defaultdict(int)   # (side, turn, attacker_id) -> blockers committed
        offered_seen: set = set()              # (side, turn, blocker_id, attacker_id) already counted

        for s in d.get("steps") or []:
            mv = s.get("move") or {}
            dtype = mv.get("decision_type")
            if dtype not in ("combat_attack", "combat_block"):
                continue
            me = s.get("player_index")
            players = (s.get("board_summary") or {}).get("players") or []
            if me is None or len(players) < 2:
                continue
            me = int(me)
            side = "agent" if (seat is not None and me == seat) else "forge"
            a = agg[side]
            turn = s.get("turn")
            declined = bool(mv.get("is_pass")) or mv.get("option_type") == "pass"

            if dtype == "combat_attack":
                combat_turns[side].add(turn)
                if not declined:
                    a["attacks_declared"] += 1
                key = (side, turn, dtype)
                if key not in seen_first:                    # first window only -- see docstring
                    seen_first.add(key)
                    defenders = [c for c in creatures(players[1 - me]) if not c.get("tapped")]
                    if not defenders and creatures(players[me]):
                        a["safe_windows"] += 1
                        a["safe_declined"] += declined
            else:
                a["block_windows"] += 1
                # What was on OFFER, not just what was taken. Composition of the chosen blocks
                # alone cannot separate "blocks differently" from "was dealt different boards" --
                # a side that never sees a favourable block cannot take one. Deduped per
                # (turn, blocker, attacker) because an unassigned pairing is re-offered at every
                # window of the same combat, which would otherwise deflate every take-rate.
                for c in (mv.get("legal_candidates") or []):
                    if c.get("option_type") != "block":
                        continue
                    bid, aid = c.get("entity_id"), c.get("secondary_entity_id")
                    okey = (side, turn, bid, aid)
                    if okey in offered_seen:
                        continue
                    offered_seen.add(okey)
                    b_c, a_c = by_id(players[me], bid), by_id(players[1 - me], aid)
                    if b_c and a_c:
                        a["offer_" + classify_block(b_c, a_c)] += 1
                if not declined:
                    a["blocks_declared"] += 1
                    cand = chosen_candidate(mv)
                    atk = (cand or {}).get("secondary_entity_id")
                    if atk is not None:
                        blockers_on[(side, turn, atk)] += 1
                        blocker = by_id(players[me], (cand or {}).get("entity_id"))
                        attacker = by_id(players[1 - me], atk)
                        if blocker and attacker:
                            a["block_" + classify_block(blocker, attacker)] += 1
                        else:
                            a["block_unresolved"] += 1
                    else:
                        a["blocks_unattributed"] += 1

        for side in SIDES:
            agg[side]["turns_with_combat"] += len(combat_turns[side])
        for (side, _t, _atk), n in blockers_on.items():
            if n > 1:
                agg[side]["multi_blocks"] += 1
    agg["games"] = games
    return agg


def _scored(a: dict) -> float:
    """Blocks whose outcome we could actually classify (the chump-rate denominator)."""
    return a["block_chump"] + a["block_trade"] + a["block_favourable"] + a["block_stall"]


def report(name: str, agg: dict) -> None:
    print(f"\n===== {name}   ({agg['games']} decisive replays) =====")
    print(f"  {'':28s} {'agent':>12s} {'forge':>12s}")
    rows = [
        ("refused a safe attack", lambda a: (a["safe_declined"] / a["safe_windows"]
                                             if a["safe_windows"] else float("nan"), "%")),
        ("  (safe openings seen)", lambda a: (a["safe_windows"], "n")),
        ("attacks per combat turn", lambda a: (a["attacks_declared"] / a["turns_with_combat"]
                                               if a["turns_with_combat"] else float("nan"), "f")),
        ("block windows", lambda a: (a["block_windows"], "n")),
        ("blocks declared", lambda a: (a["blocks_declared"], "n")),
        ("multi-blocks", lambda a: (a["multi_blocks"], "n")),
        ("  blocks w/o attacker id", lambda a: (a["blocks_unattributed"], "n")),
        ("CHUMP blocks", lambda a: (a["block_chump"], "n")),
        ("  chump rate", lambda a: (a["block_chump"] / _scored(a) if _scored(a) else float("nan"), "%")),
        ("  trades", lambda a: (a["block_trade"], "n")),
        ("  favourable", lambda a: (a["block_favourable"], "n")),
        ("  stalls (no kill)", lambda a: (a["block_stall"], "n")),
        ("  unresolved", lambda a: (a["block_unresolved"], "n")),
    ]
    for kind in ("favourable", "trade", "stall", "chump"):
        rows.append((f"{kind:<10s} offered -> taken",
                     lambda a, k=kind: (a["offer_" + k], "n")))
        rows.append((f"  take-rate ({kind})",
                     lambda a, k=kind: (a["block_" + k] / a["offer_" + k]
                                        if a["offer_" + k] else float("nan"), "%")))
    for label, fn in rows:
        cells = []
        for side in SIDES:
            v, kind = fn(agg[side])
            cells.append(f"{v:11.1%}" if kind == "%"
                         else f"{v:12.2f}" if kind == "f" else f"{int(v):12d}")
        print(f"  {label:28s} {cells[0]:>12s} {cells[1]:>12s}")


def main() -> None:
    dirs = [Path(p) for p in sys.argv[1:]] or [Path("data/replays/rr_swept")]
    for d in dirs:
        if not d.exists():
            print(f"\n(skipping {d} -- does not exist yet)")
            continue
        report(str(d), profile(d))


if __name__ == "__main__":
    main()
