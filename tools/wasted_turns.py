"""Does a player ever pass a WHOLE TURN while a playable action was available?

A wasted turn is a large, legible tempo loss, and it is the kind of error that would bite hardest
ON THE PLAY where there is no extra card to absorb it. Measured directly rather than inferred from
win rates.

Read from each recorded step's `move`:
  legal_candidates[].option_type  -- 'pass' | 'land' | 'spell' (what was AVAILABLE)
  option_type                     -- what was CHOSEN
  forge_eval[].value_raw          -- Forge's own score per candidate (the counterfactual)

Per (game, player, turn):
  WASTED      = some decision offered a non-pass option, and every decision chose pass
  MISSED LAND = a land was legal at some point that turn and no land was played. A land drop is
                the least ambiguous play in Magic; in a welcome-deck matchup there is essentially
                never a reason to skip one. Note a land is only offered while the turn's land drop
                is unused, so this cannot fire twice for one turn.

Both seats are scored. An agent-vs-Forge replay is therefore its OWN control: the Forge seat's
rates come from the same games and the same boards, so no cross-run comparison is needed.

Usage:
    .venv/Scripts/python.exe tools/wasted_turns.py --dir data/replays/rr_instr
    .venv/Scripts/python.exe tools/wasted_turns.py --dir data/replays/m19_forgeB_clone --limit 400
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path


def analyse(path: str) -> list[dict]:
    try:
        d = json.load(open(path))
    except Exception:
        return []
    steps = d.get("steps") or []
    if not steps:
        return []
    agent_seat = d.get("agent_seat")
    per: dict[tuple, dict] = {}
    for s in steps:
        mv = s.get("move") or {}
        if (mv.get("decision_type") or mv.get("type")) != "spell":
            continue
        pi, turn = s.get("player_index"), s.get("turn")
        if pi not in (0, 1) or turn is None:
            continue
        r = per.setdefault((pi, int(turn)), {
            "decisions": 0, "nonpass_avail": False, "acted": False,
            "land_avail": False, "played_land": False,
            "fe_total": 0, "fe_agree": 0,
        })
        r["decisions"] += 1
        cands = mv.get("legal_candidates") or []
        types = {c.get("option_type") for c in cands if isinstance(c, dict)}
        if types - {"pass", None}:
            r["nonpass_avail"] = True
        if "land" in types:
            r["land_avail"] = True
        chosen_type = mv.get("option_type")
        if mv.get("move_id", 0) != 0:
            r["acted"] = True
        if chosen_type == "land":
            r["played_land"] = True
        # counterfactual: did the player pick Forge's own top-scored candidate?
        fe = s.get("forge_eval")
        if isinstance(fe, list) and len(fe) > 1:
            best, best_v = None, None
            for c in fe:
                if not isinstance(c, dict) or not c.get("playable"):
                    continue
                v = c.get("value_raw")
                if v is not None and (best_v is None or v > best_v):
                    best, best_v = c.get("move_id"), v
            if best is not None:
                r["fe_total"] += 1
                r["fe_agree"] += int(best == mv.get("move_id"))
    out = []
    for (pi, turn), r in per.items():
        r.update(player=pi, turn=turn, agent_seat=agent_seat,
                 is_agent=(agent_seat is not None and pi == agent_seat))
        out.append(r)
    return out


def report(label: str, rs: list[dict]) -> None:
    if not rs:
        print(f"  {label:<30}{'-':>8}")
        return
    avail = [r for r in rs if r["nonpass_avail"]]
    wasted = [r for r in avail if not r["acted"]]
    lands = [r for r in rs if r["land_avail"]]
    missed = [r for r in lands if not r["played_land"]]
    fe_t = sum(r["fe_total"] for r in rs)
    fe_a = sum(r["fe_agree"] for r in rs)
    # forge_eval is only present in corpora recorded before 2026-08-03; the side-query that produced
    # it was removed for perturbing play. Print "-" rather than a hard 0.0%, which reads as "the
    # agent never agrees with Forge" when it actually means "there is nothing to compare against".
    fe_col = f"{100*fe_a/fe_t:>10.1f}%" if fe_t else f"{'-':>11}"
    print(f"  {label:<30}{len(avail):>8}{len(wasted):>7} {100*len(wasted)/max(len(avail),1):>5.1f}%"
          f"{len(missed):>7}/{len(lands):<5}{100*len(missed)/max(len(lands),1):>6.1f}%"
          f"{fe_col}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()
    files = glob.glob(str(Path(args.dir) / "*.json"))
    random.seed(0)
    if len(files) > args.limit:
        files = random.sample(files, args.limit)
    rows = [r for f in files for r in analyse(f)]
    if not rows:
        print(f"no rows from {args.dir}")
        return
    print(f"{len(files)} replays from {args.dir}\n")
    print(f"  {'group':<30}{'turns':>8}{'WASTED':>13}{'missed land':>14}{'':>6}{'agrees w/ forge_eval':>10}")
    if any(r["agent_seat"] is not None for r in rows):
        report("AGENT on the play", [r for r in rows if r["is_agent"] and r["agent_seat"] == 0])
        report("AGENT on the draw", [r for r in rows if r["is_agent"] and r["agent_seat"] == 1])
        report("FORGE opp (agent was on play)", [r for r in rows if not r["is_agent"] and r["agent_seat"] == 0])
        report("FORGE opp (agent was on draw)", [r for r in rows if not r["is_agent"] and r["agent_seat"] == 1])
    else:
        report("seat 0 (on the play)", [r for r in rows if r["player"] == 0])
        report("seat 1 (on the draw)", [r for r in rows if r["player"] == 1])
    print("\n  turns = turns where a non-pass option existed (the denominator for WASTED)")


if __name__ == "__main__":
    main()
