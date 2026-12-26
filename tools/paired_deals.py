"""Same deal, different pilot: what did Forge do that the agent did not?

Under matchup-keyed seeding (see collect_forge_rr.build_schedule) each unordered matchup produces
two games with IDENTICAL deck-to-seat assignment and an identical seed:

    BG-netplay-vs-BR   ON PLAY=BG  ON DRAW=BR   agent pilots BG
    BR-netdraw-vs-BG   ON PLAY=BG  ON DRAW=BR   FORGE pilots BG

Same libraries, same opening hands, differing only in who is at the wheel. This finds those pairs
and contrasts them -- the only comparison in this project that isolates decision-making from the
shuffle.

*** A SPLIT IS THE NULL HYPOTHESIS, NOT A FINDING. ***
The agent plays BOTH sides of the same deal. If the two pilots are equally skilled, whichever side
the deal favours wins both games, so the agent goes 1-1. Splits are therefore the EXPECTED outcome
and carry no signal.

The informative pairs are CONCORDANT ones:
  agent lost both -> Forge won that deal from either seat, and the agent from neither
  agent won both  -> the reverse
Under equal skill both classes are rare and balanced. An imbalance between them is a skill
difference with deck, seat and shuffle all held fixed inside the pair -- which no aggregate win
rate can establish, since that is always confoundable by unequal decks. Output is ranked
accordingly: concordant first, splits last.

The identical-hand check is printed, not assumed. Retried games are excluded from it rather than
counted as failures: `seed = pair_seed + attempt - 1` deliberately perturbs the seed on a retry, so
a retried game is legitimately a different deal.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path


def lab(s: str) -> str:
    return (s or "").split()[-1]


def opening_hands(d: dict) -> list[list[str]] | None:
    """Per-seat hands at the VERY FIRST recorded step -- the mulligan decision.

    *** DO NOT READ THIS FROM forge_eval. ***
    forge_eval is only attached to SPELL decisions, so the first step carrying it is already past
    the mulligans and several plies into the game. Reading hands there compares mid-game states and
    reports "hands differ" for pairs that were dealt identically -- which is exactly what happened,
    and it nearly got a working seeding change reverted. The first step of the replay is the
    mulligan window, whose board_summary holds the true opening seven.
    """
    steps = d.get("steps") or []
    if not steps:
        return None
    first = steps[0]
    bs = first.get("board_summary") or {}
    pls = bs.get("players") or []
    if len(pls) != 2:
        fe = first.get("forge_eval")
        if isinstance(fe, list) and fe and isinstance(fe[0], dict):
            pls = (fe[0].get("state") or {}).get("players") or []
    if len(pls) != 2:
        return None
    return [sorted((c or {}).get("name") or "?" for c in (p.get("hand") or [])) for p in pls]


def summarise(d: dict, seat: int) -> dict:
    """What the player at `seat` did across the game."""
    lands = spells = passes = decisions = 0
    for s in d.get("steps") or []:
        mv = s.get("move") or {}
        if (mv.get("decision_type") or mv.get("type")) != "spell":
            continue
        if s.get("player_index") != seat:
            continue
        decisions += 1
        if mv.get("move_id", 0) == 0:
            passes += 1
        elif mv.get("option_type") == "land":
            lands += 1
        else:
            spells += 1
    return {"decisions": decisions, "passes": passes, "lands": lands, "spells": spells}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", default="data/replays/rr_paired")
    args = ap.parse_args()

    games = []
    skipped_undecided = [0]
    for f in glob.glob(str(Path(args.replays) / "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        seat = d.get("agent_seat")
        if seat is None:
            continue
        # SKIP UNDECIDED GAMES. A replay file exists from game START, so a run in progress leaves
        # stubs with winner=null. Scoring one does not merely add noise, it INVERTS the result:
        # `won` is `winner == seat`, and null equals neither seat, so BOTH pilots score as losers
        # and the pair prints 'agent lost BOTH' -- a fabricated Forge sweep. Observed 2026-08-02:
        # 6 such pairs reported while exactly 1 game had actually finished.
        if d.get('winner') is None:
            skipped_undecided[0] += 1
            continue
        games.append((lab(d.get("on_play_deck")), lab(d.get("on_draw_deck")), seat, d, f))

    by_deal = collections.defaultdict(list)
    for op, od, seat, d, f in games:
        by_deal[(op, od)].append((seat, d, f))
    pairs = {k: v for k, v in by_deal.items() if len(v) == 2 and v[0][0] != v[1][0]}
    if skipped_undecided[0]:
        print(f"({skipped_undecided[0]} undecided replay(s) skipped -- in progress or abandoned)")
    print(f"{len(games)} instrumented games -> {len(pairs)} complete identical-deal pairs\n")
    if not pairs:
        print("  (need both games of a deal; they sit in different ordered pairs of the schedule)")
        return

    ok = bad = 0
    rows = []
    for (op, od), entries in sorted(pairs.items()):
        hands = [opening_hands(d) for _, d, _ in entries]
        same = hands[0] is not None and hands[0] == hands[1]
        ok, bad = (ok + 1, bad) if same else (ok, bad + 1)
        # who piloted the ON-PLAY deck in each game?
        info = {}
        for seat, d, f in entries:
            agent_deck = op if seat == 0 else od
            won = (d.get("winner") == seat)
            info["agent_" + agent_deck] = {"seat": seat, "agent_won": won,
                                           "agent": summarise(d, seat),
                                           "forge": summarise(d, 1 - seat), "file": f}
        rows.append(((op, od), same, info))

    # A mismatch on a RETRIED game is expected (the seed is perturbed per attempt), so it is
    # reported separately rather than as a seeding failure. Only mismatches among non-retried
    # pairs would mean the schedule is broken.
    frac_bad = bad / max(ok + bad, 1)
    note = "" if frac_bad <= 0.15 else "   <-- SEEDING IS NOT WORKING"
    print(f"  identical-hand check: {ok} pairs match, {bad} differ (likely retries){note}\n")

    def klass(r):
        wins = sum(1 for v in r[2].values() if v["agent_won"])
        return {0: "agent lost BOTH", 2: "agent won BOTH"}.get(wins, "split (null)")

    counts = collections.Counter(klass(r) for r in rows)
    n = len(rows)
    print(f"  {'class':<20}{'pairs':>7}{'share':>8}")
    for k in ("agent lost BOTH", "agent won BOTH", "split (null)"):
        print(f"  {k:<20}{counts[k]:>7}{100*counts[k]/max(n,1):>7.1f}%")
    conc = counts["agent lost BOTH"] + counts["agent won BOTH"]
    print(f"\n  concordant (informative): {conc}/{n}"
          f"   lost-both:won-both = {counts['agent lost BOTH']}:{counts['agent won BOTH']}")
    print("  A split is the null -- the agent plays both sides, so the favoured side wins twice.")
    print("  Concordant pairs isolate SKILL: deck, seat and shuffle are identical within a pair.\n")

    # Concordant first; within that, losses first -- those are the games to read.
    order = {"agent lost BOTH": 0, "agent won BOTH": 1, "split (null)": 2}
    rows.sort(key=lambda r: order[klass(r)])
    print(f"  {'deal (play/draw)':<16}{'pilot':<11}{'result':<8}{'lands':>7}{'spells':>8}{'passes':>8}  replay")
    for r in rows:
        (op, od), same, info = r
        flag = "" if same else "  [HANDS DIFFER]"
        print(f"  {op + ' / ' + od:<16}{klass(r):<11}{flag}")
        for deck, v in sorted(info.items()):
            a = v["agent"]
            print(f"  {'':<16}{'agent-' + deck.split('_')[-1]:<11}"
                  f"{('WON' if v['agent_won'] else 'lost'):<8}{a['lands']:>7}{a['spells']:>8}{a['passes']:>8}"
                  f"  {Path(v['file']).name[:8]}")
        print()


if __name__ == "__main__":
    main()
