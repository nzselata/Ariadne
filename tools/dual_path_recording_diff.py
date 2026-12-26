"""Does the SAME situation get recorded differently depending on who was in the seat? Offline.

A round-robin replay is a natural experiment we were not using. Both seats play the same decks in
the same games, written by the same writer to the same file -- but the agent's rows come from the
live decision path and the Forge seat's come from bulk declarations replayed through
`self_play._combat_log_steps` / `_entity_pick_log_steps`. Any field that differs SYSTEMATICALLY
between those two paths is a recording bug, because the game situation does not know which pilot is
sitting in the chair.

Two earlier recording bugs were this shape, and both were found by querying this control by hand,
one field at a time:

  * `combat_block.active_player` -- decider on the Forge path, the true opponent on the agent path.
    100% vs 0%. The net then met a value at serve time it had seen zero times in training and
    stopped blocking.
  * `scry` -- 134 rows on the Forge path, 0 on the agent's, because `willPutCardOnTop` had no
    re-entrancy guard and Forge's private mulligan deliberation was being recorded as decisions.

So sweep every field instead of guessing which one to look at.

WHAT IS AND IS NOT A FINDING. The two pilots genuinely play differently, so fields that describe the
POSITION (life, board size, turn) legitimately diverge and are reported as `behaviour`. Fields that
describe the RECORDING -- whose decision it was, what phase it happened in, whether the active
player was the decider -- cannot legitimately depend on the pilot, and divergence there is
`STRUCTURAL` and is a bug until proven otherwise. The split is by field, declared below, because
"the agent reaches different boards" is the explanation that makes every real bug look acceptable.

Usage:
    .venv/Scripts/python.exe -m tools.dual_path_recording_diff --replay-dir data/replays/core2019-forge-rr-v10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Fields whose value is a property of the RECORDING, not of how well someone is playing. A pilot
# cannot change whose turn it is at a declare-blockers step, or which phase a discard happens in.
STRUCTURAL = {
    "active_is_decider", "phase", "option_type", "n_legal", "is_pass",
    "secondary_is_player_entity", "secondary_owned_by_decider",
    "is_player_entity", "owned_by_decider", "has_secondary",
    "board_players", "life_len",
}


def row_fields(step: dict, aseat: int) -> dict:
    """Flatten one recorded step into comparable scalar/categorical fields."""
    mv = step.get("move") or {}
    me = int(step.get("player_index"))
    ap = step.get("active_player")
    players = (step.get("board_summary") or {}).get("players") or []
    cands = [c for c in (mv.get("legal_candidates") or []) if isinstance(c, dict)]
    chosen = next((c for c in cands if c.get("move_id") == mv.get("move_id")), {})
    life = step.get("life_totals") or []
    f = {
        # structural -- must not depend on the pilot
        "active_is_decider": (int(ap) == me) if ap is not None else None,
        "phase": step.get("phase", ""),
        "option_type": chosen.get("option_type") or mv.get("option_type") or "",
        "n_legal": len(mv.get("legal_move_ids") or []),
        "is_pass": bool(mv.get("is_pass")),
        "board_players": len(players),
        "life_len": len(life),
        "has_secondary": chosen.get("secondary_entity_id") not in (None, -1),
        "secondary_is_player_entity": chosen.get("secondary_is_player_entity"),
        "secondary_owned_by_decider": chosen.get("secondary_owned_by_decider"),
        "is_player_entity": chosen.get("is_player_entity"),
        "owned_by_decider": chosen.get("owned_by_decider"),
        # behavioural -- divergence here is the two pilots playing differently
        "turn": step.get("turn", 0),
        "my_life": life[me] if me < len(life) else None,
        "my_board": len((players[me].get("battlefield") or [])) if me < len(players) else None,
        "my_hand": len((players[me].get("hand") or [])) if me < len(players) else None,
    }
    return f


def collect(replay_dir: Path, limit: int):
    """dtype -> side -> field -> Counter(value). Also dtype -> side -> row count."""
    vals: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    rows: dict = defaultdict(Counter)
    for path in sorted(replay_dir.glob("*.json"))[:limit]:
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        aseat = rep.get("agent_seat")
        if rep.get("winner") is None or aseat is None:
            continue
        aseat = int(aseat)
        for st in rep.get("steps") or []:
            mv = st.get("move") or {}
            dt = mv.get("decision_type")
            me = st.get("player_index")
            if not dt or me is None:
                continue
            side = "agent" if int(me) == aseat else "forge"
            rows[dt][side] += 1
            for k, v in row_fields(st, aseat).items():
                if v is not None:
                    vals[dt][side][k][v] += 1
    return vals, rows


def tvd(a: Counter, b: Counter) -> float:
    """Total variation distance between two categorical distributions. 1.0 = disjoint support."""
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb:
        return float("nan")
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--min-rows", type=int, default=25, help="skip a (dtype, side) thinner than this")
    ap.add_argument("--tvd", type=float, default=0.25, help="report a field above this divergence")
    args = ap.parse_args()

    vals, rows = collect(args.replay_dir, args.limit)
    print(f"{args.replay_dir}  --  agent path vs forge path, same games\n")

    hard = []
    for dt in sorted(rows):
        a_n, f_n = rows[dt]["agent"], rows[dt]["forge"]
        if not a_n or not f_n:
            side = "agent" if a_n else "forge"
            hard.append(f"{dt}: recorded ONLY on the {side} path "
                        f"({a_n} agent / {f_n} forge) -- the pilot decides whether the row EXISTS")
            continue
        if a_n < args.min_rows or f_n < args.min_rows:
            continue
        findings = []
        for field in sorted(set(vals[dt]["agent"]) | set(vals[dt]["forge"])):
            d = tvd(vals[dt]["agent"][field], vals[dt]["forge"][field])
            if math.isnan(d) or d < args.tvd:
                continue
            kind = "STRUCTURAL" if field in STRUCTURAL else "behaviour "
            a_top = vals[dt]["agent"][field].most_common(2)
            f_top = vals[dt]["forge"][field].most_common(2)
            findings.append((field in STRUCTURAL, d, kind, field, a_top, f_top))
        findings.sort(reverse=True)
        print(f"### {dt}   agent {a_n} rows / forge {f_n} rows")
        if not findings:
            print("    no field diverges")
        for _, d, kind, field, a_top, f_top in findings:
            mark = "  <<< BUG UNTIL PROVEN OTHERWISE" if kind == "STRUCTURAL" and d > 0.9 else ""
            print(f"    [{kind}] {field:28} tvd={d:.2f}   agent{a_top}  forge{f_top}{mark}")
        print()

    if hard:
        print("## recorded on ONE PATH ONLY")
        for h in hard:
            print(f"    {h}")


if __name__ == "__main__":
    main()
