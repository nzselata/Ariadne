"""Post-mortem for a mirrored-pair round robin.

Two questions, both answerable from the replays alone:

  1. THE 0-2 SETS -- pairs where Forge won BOTH games, i.e. it outplayed the agent on that deal
     from either side. For each, find the FIRST DIVERGENCE: the two games share one deal, so they
     begin identically and stay identical until a pilot chooses differently. That first differing
     decision is where the game was handed over, and because the same seat is piloted by the agent
     in one game and by Forge in the other, the divergence is a direct agent-vs-Forge comparison on
     an identical state.

  2. MULLIGANS -- how many losses followed a hand Forge would have thrown back. No guesswork and no
     engine call needed: in the mirrored game Forge piloted that same deck off the same opening
     seven, so its real keep/mulligan decision is already recorded. This scopes how much a working
     mulligan policy is worth, given the agent currently decides mulligans with an untrained flat
     policy head (mulligan is in SEARCH_EXCLUDE and the corpus carries no mulligan supervision --
     every row is single-option, so it teaches nothing either way).

Usage:
    .venv\\Scripts\\python.exe -m tools.rr_postmortem --replay-dir data/replays/rr_v4
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os


def load(replay_dir):
    deals = {}
    for f in glob.glob(os.path.join(replay_dir, "*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception:
            continue
        if r.get("winner") is None:
            continue
        key = (str(r.get("on_play_deck"))[-2:], str(r.get("on_draw_deck"))[-2:], r.get("game_seed"))
        deals.setdefault(key, {})[int(r.get("agent_seat", 0))] = r
    return {k: v for k, v in deals.items() if len(v) == 2}


def classify(pair):
    """+1 agent won both, -1 Forge won both, 0 split."""
    a_play = int(pair[0]["winner"]) == 0      # agent was seat 0 (on the play)
    a_draw = int(pair[1]["winner"]) == 1      # agent was seat 1 (on the draw)
    if a_play and a_draw:
        return 1
    if not a_play and not a_draw:
        return -1
    return 0


def sig(step):
    """Identity of a decision, for aligning the two games of a pair."""
    mv = step.get("move") or {}
    return (step.get("turn"), step.get("phase"), step.get("player_index"),
            mv.get("decision_type"))


def chosen_label(step):
    mv = step.get("move") or {}
    cands = mv.get("legal_candidates") or mv.get("options") or []
    sel = next((c for c in cands if c.get("move_id") == mv.get("move_id")), None)
    lab = (sel or {}).get("card_name") or mv.get("description") or ""
    return f"{mv.get('decision_type')}={mv.get('move_id')}" + (f" ({lab})" if lab else "")


def first_divergence(g_play, g_draw):
    """First step where the two games differ. In g_play the agent is seat 0; in g_draw seat 1."""
    a, b = g_play.get("steps", []), g_draw.get("steps", [])
    for i in range(min(len(a), len(b))):
        sa, sb = a[i], b[i]
        if sig(sa) != sig(sb):
            return i, sa, sb, "structure"       # states already differ
        if (sa.get("move") or {}).get("move_id") != (sb.get("move") or {}).get("move_id"):
            return i, sa, sb, "choice"
    return None



def turn_sig(step):
    """Canonical board state, name-based so it survives differing entity ids across games."""
    bs = step.get("board_summary") or {}
    out = []
    for pl in (bs.get("players") or []):
        bf = tuple(sorted(str(c.get("name")) for c in (pl.get("battlefield") or [])))
        gy = tuple(sorted(str(c.get("name")) for c in (pl.get("graveyard") or [])))
        out.append((pl.get("life"), bf, gy, len(pl.get("hand") or [])))
    return tuple(out)


def first_state_divergence(g_play, g_draw):
    """First TURN whose opening board state differs -- the state-based replacement for index
    alignment.

    Index alignment cannot work here: the two games of a pair raise DIFFERENT decisions depending
    on who pilots each seat (a card-selection effect routed through forgeAiCardChoice is recorded
    for one pilot and resolved invisibly for the other, exactly as mulligan_bottom is), so the step
    lists are not the same event sequence even when the deal is identical. Comparing board state at
    turn boundaries compares something both games actually have.
    """
    def by_turn(g):
        d = {}
        for st in g.get("steps", []):
            t = st.get("turn")
            if t not in d:
                d[t] = st
        return d
    a, b = by_turn(g_play), by_turn(g_draw)
    for t in sorted(set(a) & set(b)):
        if turn_sig(a[t]) != turn_sig(b[t]):
            return t, a[t], b[t]
    return None


def pilot_of(replay, seat):
    """'agent' or 'forge' for `seat` in THIS replay.

    Derive it; never assume. The agent holds `agent_seat`, so the game with agent_seat=0 has the
    AGENT on seat 0 and FORGE on seat 1 -- and the mirror game has it the other way round. Labelling
    the agent_seat=0 game "agent" for both seats inverts every seat-1 attribution, which produced
    two backwards findings on 2026-08-03 ("the agent declined to cast Llanowar Elves" was Forge, and
    "the agent played Mountain over Forest" was Forge).
    """
    return "agent" if int(replay.get("agent_seat", 0)) == seat else "forge"


def _phase_key(step):
    """(turn, phase_id) -- a point both games of a pair genuinely pass through."""
    from mtg_az.encoding import phase_name_to_id
    t = step.get("turn")
    return (t, phase_name_to_id(step.get("phase") or "")) if t is not None else None


def full_sig(step):
    """Both seats' life / battlefield / graveyard / hand SIZE, name-based."""
    bs = step.get("board_summary") or {}
    out = []
    for pl in (bs.get("players") or []):
        out.append((
            pl.get("life"),
            tuple(sorted(str(c.get("name")) for c in (pl.get("battlefield") or []))),
            tuple(sorted(str(c.get("name")) for c in (pl.get("graveyard") or []))),
            len(pl.get("hand") or []),
        ))
    return tuple(out)


def phase_anchored_divergence(ga, gb):
    """First (turn, phase) whose board state differs. -> (key, step_a, step_b) or None.

    Replaces aligning on "first step with turn == t". The two games raise DIFFERENT decisions
    depending on who pilots each seat, so the first step of a turn can sit at different points
    inside it -- one before that turn's draw and one after -- and the comparison then reports a
    draw-timing artifact as a divergence (UB vs RG seed 3100, where both pilots had in fact played
    identically). A (turn, phase) pair is a point both games actually reach.

    Hand SIZE only, never contents: a hand is hidden from the opponent, but its size is public and
    is what a snapshot can compare across two games without leaking.
    """
    def index(g):
        d = {}
        for st in g.get("steps", []):
            k = _phase_key(st)
            if k is not None and k not in d:
                d[k] = st
        return d
    A, B = index(ga), index(gb)
    for k in sorted(set(A) & set(B)):
        if full_sig(A[k]) != full_sig(B[k]):
            return k, A[k], B[k]
    return None


def play_sequence(g, seat):
    """Ordered board-affecting plays by `seat`: [(turn, phase, description)].

    Only real plays -- lands and spells. Forge-piloted seats additionally emit `target for ...`
    declaration rows that an agent-piloted seat never raises, so including those would make two
    identical lines look different purely from who piloted them.
    """
    out = []
    for st in g.get("steps", []):
        if int(st.get("player_index", -1)) != seat:
            continue
        mv = st.get("move") or {}
        if mv.get("is_pass") or mv.get("decision_type") != "spell":
            continue
        desc = mv.get("description")
        if desc:
            out.append((st.get("turn"), st.get("phase"), desc))
    return out


def first_play_divergence(ga, gb, seat):
    """First index where the two pilots of `seat` made different plays. -> (i, a_or_None, b_or_None)."""
    a, b = play_sequence(ga, seat), play_sequence(gb, seat)
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else None
        y = b[i] if i < len(b) else None
        if x != y:
            return i, x, y
    return None


def describe_state_diff(sa, sb):
    ta, tb = turn_sig(sa), turn_sig(sb)
    lines = []
    for seat, (x, y) in enumerate(zip(ta, tb)):
        if x == y:
            continue
        if x[0] != y[0]:
            lines.append(f"seat{seat} life {x[0]} vs {y[0]}")
        if x[1] != y[1]:
            only_a = [c for c in x[1] if c not in y[1]]
            only_b = [c for c in y[1] if c not in x[1]]
            lines.append(f"seat{seat} battlefield only-in-play={only_a} only-in-draw={only_b}")
        if x[2] != y[2]:
            only_a = [c for c in x[2] if c not in y[2]]
            only_b = [c for c in y[2] if c not in x[2]]
            lines.append(f"seat{seat} graveyard only-in-play={only_a} only-in-draw={only_b}")
        if x[3] != y[3]:
            lines.append(f"seat{seat} hand size {x[3]} vs {y[3]}")
    return lines


def first_mulligans(game):
    """seat -> True if that seat mulliganed its opening hand (first mulligan decision)."""
    out = {}
    for st in game.get("steps", []):
        mv = st.get("move") or {}
        if mv.get("decision_type") != "mulligan":
            continue
        seat = int(st.get("player_index", -1))
        if seat in out:
            continue
        out[seat] = (mv.get("move_id") == 0)      # yesNo-style: 1 = keep, 0 = mulligan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay-dir", default="data/replays/rr_v4")
    ap.add_argument("--max-divergence-detail", type=int, default=12)
    args = ap.parse_args()

    deals = load(args.replay_dir)
    tally = collections.Counter()
    for k, v in deals.items():
        tally[classify(v)] += 1
    n = len(deals)
    print("=" * 78)
    print(f"RR POST-MORTEM  ({args.replay_dir})")
    print("=" * 78)
    print(f"complete pairs: {n}/90   agent-both={tally[1]}  split={tally[0]}  forge-both={tally[-1]}")
    if n:
        print(f"score = ({tally[1]} - {tally[-1]})/{n} = {(tally[1]-tally[-1])/n:+.3f}")

    # ---------------- 1. the 0-2 sets ----------------
    print("\n" + "=" * 78)
    print("1. THE 0-2 SETS  (Forge won both games of the deal)")
    print("=" * 78)
    losses = [(k, v) for k, v in deals.items() if classify(v) == -1]
    if not losses:
        print("  none")
    for (pd, dd, seed), v in sorted(losses):
        gp, gd = v[0], v[1]     # agent on the play / agent on the draw
        print(f"\n  deal: {pd} on the play vs {dd} on the draw   seed={seed}")
        for tag, g, aseat in (("agent piloted " + pd, gp, 0), ("agent piloted " + dd, gd, 1)):
            steps = g.get("steps", [])
            last = steps[-1] if steps else {}
            print(f"    {tag:<22} turns={last.get('turn')} steps={len(steps)} "
                  f"final_life={last.get('life_totals')}")
        div = first_divergence(gp, gd)
        if div is not None and div[3] == "choice":
            i, sa, sb, _ = div
            seat = sa.get("player_index")
            who_play = "AGENT" if seat == 0 else "forge"
            who_draw = "forge" if seat == 0 else "AGENT"
            print(f"    first CHOICE divergence at step {i}, turn {sa.get('turn')}, seat {seat}")
            print(f"       game(agent on play):  {who_play:<5} -> {chosen_label(sa)}")
            print(f"       game(agent on draw):  {who_draw:<5} -> {chosen_label(sb)}")
        sdiv = first_state_divergence(gp, gd)
        if sdiv is None:
            print("    board state: identical at every shared turn boundary")
        else:
            t, sa, sb = sdiv
            print(f"    first STATE divergence at turn {t}:")
            for ln in describe_state_diff(sa, sb) or ["(differs, no field-level detail)"]:
                print(f"       {ln}")

    # WHY each 0-2 set was lost, tallied. The per-deal blocks above are the evidence; this is the
    # answer. A pair is "mulligan" when the first CHOICE divergence (same decision, different
    # move_id -- the only attributable kind) is a mulligan; otherwise it is a play divergence and we
    # report the turn and what differed on board.
    print()
    print("  ---- WHY WE LOST THESE PAIRS ----")
    causes = collections.Counter(); detail = []
    for (pd, dd, seed), v in sorted(losses):
        gp, gd = v[0], v[1]
        div = first_divergence(gp, gd)
        is_mull = (div is not None and div[3] == "choice"
                   and (div[1].get("move") or {}).get("decision_type") == "mulligan")
        if is_mull:
            causes["mulligan"] += 1
            detail.append(f"{pd}/{dd} seed={seed}: MULLIGAN -- Forge threw the hand, agent kept it")
        else:
            sd = first_state_divergence(gp, gd)
            if sd is None:
                causes["unexplained"] += 1
                detail.append(f"{pd}/{dd} seed={seed}: UNEXPLAINED -- boards never differ at a turn boundary")
            else:
                t, sa, sb = sd
                causes["play"] += 1
                diffs = describe_state_diff(sa, sb)
                detail.append(f"{pd}/{dd} seed={seed}: PLAY -- boards identical until turn {t}; "
                              + ("; ".join(diffs) if diffs else "state differs"))
    for c, n in causes.most_common():
        print(f"    {n:2d}  {c}")
    for d in detail:
        print(f"      {d}")

    # ---------------- 2. mulligans ----------------
    print("\n" + "=" * 78)
    print("2. MULLIGANS -- did the agent keep hands Forge threw back?")
    print("=" * 78)
    print("  For each deck in each pair the SAME opening seven is seen twice: once by the agent,")
    print("  once by Forge. Comparing the two gives Forge's counterfactual directly.\n")

    cells = collections.Counter()     # (agent_kept, forge_kept, agent_won) -> count
    disagree_losses = []
    for (pd, dd, seed), v in deals.items():
        gp, gd = v[0], v[1]
        mp, md = first_mulligans(gp), first_mulligans(gd)
        for seat, deck in ((0, pd), (1, dd)):
            # agent pilots seat 0 in gp and seat 1 in gd
            if seat == 0:
                agent_mull, forge_mull = mp.get(0), md.get(0)
                agent_won = int(gp["winner"]) == 0
            else:
                agent_mull, forge_mull = md.get(1), mp.get(1)
                agent_won = int(gd["winner"]) == 1
            if agent_mull is None or forge_mull is None:
                cells[("?", "?", agent_won)] += 1
                continue
            cells[(not agent_mull, not forge_mull, agent_won)] += 1
            if (not agent_mull) and forge_mull and not agent_won:
                disagree_losses.append((deck, seat, seed))

    kept_kept = sum(c for k, c in cells.items() if k[0] is True and k[1] is True)
    kept_mull = sum(c for k, c in cells.items() if k[0] is True and k[1] is False)
    mull_kept = sum(c for k, c in cells.items() if k[0] is False and k[1] is True)
    mull_mull = sum(c for k, c in cells.items() if k[0] is False and k[1] is False)
    unknown = sum(c for k, c in cells.items() if k[0] == "?")
    total = kept_kept + kept_mull + mull_kept + mull_mull + unknown
    print(f"  {'':<26}{'Forge KEPT':>12}{'Forge MULLED':>14}")
    print(f"  {'agent KEPT':<26}{kept_kept:>12}{kept_mull:>14}")
    print(f"  {'agent MULLED':<26}{mull_kept:>12}{mull_mull:>14}")
    if unknown:
        print(f"  (no mulligan row recorded for one side: {unknown})")
    print(f"  total deck-instances: {total}")

    agent_losses = sum(c for k, c in cells.items() if k[2] is False and k[0] != "?")
    print(f"\n  agent losses (deck-instances): {agent_losses}")
    print(f"  ...of which the agent KEPT a hand Forge MULLED: {len(disagree_losses)}"
          + (f"  ({100*len(disagree_losses)/agent_losses:.0f}%)" if agent_losses else ""))
    print("\n  ^ THIS is the number that scopes the mulligan work. It is an UPPER bound on what a")
    print("    correct mulligan policy could recover: those games might have been lost anyway.")
    if disagree_losses:
        print("\n  instances (deck, seat, seed):")
        for d, s, sd in sorted(disagree_losses)[:30]:
            print(f"    {d}  seat={s}  seed={sd}")


if __name__ == "__main__":
    main()
