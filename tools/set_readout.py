"""Human-readable turn-by-turn readout of ONE set (both legs), agent and Forge side by side.

A set is the same two decks and the same pair_seed played twice with the seats exchanged. Printing
both legs together is the only way to see whether a loss came from the agent's choices or from the
matchup, because everything except the seat is held fixed.

For each turn it prints what each side actually DID (passes are omitted; they are the overwhelming
majority of decisions and carry no information here), the life totals, and -- where the agent
departed from the candidate Forge's own evaluator scored highest -- what Forge would have played
instead.

*** forge_eval CARRIES SENTINELS. ***
Terminal/lethal candidates score in the tens of millions, so a raw mean over value gaps is
meaningless (a single such row swamps a "mean value forgone"). Anything at or beyond
SENTINEL is printed as a label rather than a number and excluded from the gap arithmetic.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

SENTINEL = 1e6


def deck_label(s: str) -> str:
    return (s or "").split()[-1]


def best_candidate(fe):
    """Highest-scoring playable candidate, plus whether it is a sentinel (terminal) score."""
    if not isinstance(fe, list):
        return None, False
    playable = [c for c in fe if isinstance(c, dict) and c.get("playable") and c.get("value_raw") is not None]
    if not playable:
        return None, False
    best = max(playable, key=lambda c: c["value_raw"])
    return best, abs(best["value_raw"]) >= SENTINEL


def chosen_candidate(mv: dict) -> dict | None:
    mid = mv.get("move_id")
    for c in mv.get("legal_candidates") or []:
        if c.get("move_id") == mid:
            return c
    return None


def describe(mv: dict) -> str:
    """What this decision actually DID, spell or combat.

    Combat is included deliberately. A spell-only readout can make a loss unreadable: both legs
    cast near-identical spells on the same turns while one side's life collapses and the other's
    climbs. None of that swing is a spell. A DECLINED attack or block is printed too -- it is a decision, and an omitted
    one looks like a turn where nothing happened.
    """
    dt = mv.get("decision_type") or mv.get("type")
    if dt in ("combat_attack", "combat_block"):
        verb = "attack" if dt == "combat_attack" else "block"
        c = chosen_candidate(mv)
        opts = [x for x in (mv.get("legal_candidates") or []) if x.get("option_type") != "pass"]
        if c is not None and c.get("option_type") != "pass":
            return f"{verb.upper():<7} {c.get('card_name') or describe_fallback(mv)}"
        return f"{verb.upper():<7} -- declined ({len(opts)} option(s) available)"
    d = (mv.get("description") or "").strip()
    return d or mv.get("option_type") or "?"


def describe_fallback(mv: dict) -> str:
    return (mv.get("description") or "").strip() or "?"


def readout(path: str, min_gap: float) -> None:
    d = json.load(open(path))
    seat = d.get("agent_seat")
    on_play, on_draw = deck_label(d["on_play_deck"]), deck_label(d["on_draw_deck"])
    winner = d.get("winner")
    who_won = "AGENT" if winner == seat else "FORGE" if winner in (0, 1) else f"({winner})"
    side = "PLAY" if seat == 0 else "DRAW"
    print(f"\n=== agent on the {side} (seat {seat}) | on_play={on_play} on_draw={on_draw} "
          f"| winner: {who_won} | reason: {d.get('win_reason')} ===")
    print(f"  {'turn':<5}{'who':<7}{'action':<46}{'life (P0/P1)':>14}")
    last_turn = None
    for s in d.get("steps") or []:
        mv = s.get("move") or {}
        dt = mv.get("decision_type") or mv.get("type")
        if dt not in ("spell", "combat_attack", "combat_block"):
            continue
        pi, turn = s.get("player_index"), s.get("turn")
        if pi not in (0, 1) or turn is None:
            continue
        who = "AGENT" if pi == seat else "FORGE"
        # A declined attack/block is worth a line; a passed priority window is not. Combat rows are
        # therefore always printed, spells only when something was cast.
        acted = mv.get("move_id", 0) != 0 or dt in ("combat_attack", "combat_block")
        best, is_sent = best_candidate(s.get("forge_eval"))
        life = s.get("life_totals") or []
        lifestr = f"{life[0]}/{life[1]}" if len(life) == 2 else ""
        if acted:
            if turn != last_turn:
                print(f"  {'-'*70}")
                last_turn = turn
            print(f"  {turn:<5}{who:<7}{describe(mv)[:44]:<46}{lifestr:>14}")
        # divergence: only for the AGENT, only when Forge's top pick differs materially
        if who == "AGENT" and best is not None and best.get("move_id") != mv.get("move_id"):
            fe = s.get("forge_eval")
            chosen = next((c for c in fe if isinstance(c, dict) and c.get("move_id") == mv.get("move_id")), None)
            if chosen is None or chosen.get("value_raw") is None:
                continue
            gap = best["value_raw"] - chosen["value_raw"]
            if is_sent:
                if turn != last_turn:
                    print(f"  {'-'*70}"); last_turn = turn
                print(f"  {turn:<5}{'':<7}! agent chose {describe(mv)[:28]:<30} "
                      f"forge saw a TERMINAL/lethal line instead")
            elif gap >= min_gap:
                if turn != last_turn:
                    print(f"  {'-'*70}"); last_turn = turn
                bname = next((c.get("card_name") for c in (mv.get("legal_candidates") or [])
                              if c.get("move_id") == best.get("move_id")), None)
                print(f"  {turn:<5}{'':<7}! agent {('passed' if not acted else 'chose ' + describe(mv)[:20]):<30} "
                      f"forge preferred {(bname or 'move ' + str(best.get('move_id')))[:18]:<20} (+{gap:.0f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", default="data/replays/rr_instr")
    # *** SELECT BY DEAL, NOT BY ORDERED PAIR. ***
    # --net/--opp used to select the two games in which the agent piloted the SAME deck. Those are
    # two DIFFERENT deals (different pair_seeds), so contrasting them says nothing -- it was the old
    # mistaken notion of a "set". The identical-deal pair is the two games sharing a deck-to-seat
    # assignment and a seed: the agent pilots the on-play deck in one and the on-draw deck in the
    # other, so the SAME hand is piloted once by the agent and once by Forge.
    ap.add_argument("--on-play", required=True, help="deck on the play, e.g. BG")
    ap.add_argument("--on-draw", required=True, help="deck on the draw, e.g. GU")
    ap.add_argument("--min-gap", type=float, default=100.0,
                    help="only report divergences where forge_eval says this much value was given up")
    args = ap.parse_args()
    found = []
    for f in glob.glob(str(Path(args.replays) / "*.json")):
        d = json.load(open(f))
        seat = d.get("agent_seat")
        if seat is None:
            continue
        if (deck_label(d.get("on_play_deck")), deck_label(d.get("on_draw_deck"))) == (args.on_play, args.on_draw):
            found.append((seat, f))
    if not found:
        print(f"no instrumented games for deal on_play={args.on_play} on_draw={args.on_draw}")
        return
    print(f"DEAL: on_play={args.on_play}  on_draw={args.on_draw}   ({len(found)} legs instrumented)")
    print(f"  Same libraries and same opening hands in both legs. The only difference is WHO")
    print(f"  pilots which side, so any divergence is a decision, not a shuffle.")
    for seat, f in sorted(found):
        readout(f, args.min_gap)


if __name__ == "__main__":
    main()
