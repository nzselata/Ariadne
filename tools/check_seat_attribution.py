"""Does each recorded decision credit the seat that actually made it?

THE CHEAP INDEPENDENT CROSS-CHECK. This is the test that caught
combat rows being filed under seat 0: the bridge accepted the deciding Player and never emitted it, so
`_combat_log_steps`' `entry.get("player", 0)` filed every attack and block under seat 0, and roughly
half of them trained on the OPPONENT's value target (dataset.py signs the target by player_index).
Nothing raised. Shapes were right, values were in range, training converged.

The check needs no bridge and no knowledge of the rules: a player can only cast, attack with, or
block using a card from THEIR OWN deck. So take the card the step says was chosen, and ask whether
it appears in the decklist of the seat the step credits.

Two things make this honest rather than decorative:

  * ONLY CARDS UNIQUE TO ONE DECK ARE INFORMATIVE. Both M19 welcome decks run Mountain, so a
    Mountain proves nothing about which seat played it. Steps whose card sits in both decklists are
    counted as `ambiguous` and excluded from the rate. This is why a fully-broken corpus scores well
    below 50%: part of it hides behind shared cards. Read the wrong rate as a LOWER BOUND.
  * `spell` IS THE CONTROL. Spell steps go through a different recording path that always wrote the
    decider, so they establish the corpus's own noise floor (small, from cards that legitimately
    change zones -- a creature stolen or reanimated by the other seat is not a recording bug). A
    combat rate near the spell rate is a pass; a combat rate far above it is the bug.

The seat-0 monopoly is checked separately and is the louder signal: on a corpus where combat
attribution works, both seats attack. If every combat step in a corpus lands on seat 0, the bridge
is running stale classes no matter what the wrong-card rate says.

Usage:
    python -m tools.check_seat_attribution data/replays/m19_v4
    python -m tools.check_seat_attribution data/replays/m19_v4 --limit 500
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import forge_paths

# The types worth checking are the ones where the chosen option names a card the DECIDER owns.
COMBAT_TYPES = ("combat_attack", "combat_block")
CONTROL_TYPE = "spell"


def read_dck(path: Path) -> set[str]:
    """Card names in a Forge .dck's [Main] section. Counts and set codes are irrelevant here -- the
    question is only membership."""
    names: set[str] = set()
    section = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.lower()
            continue
        if section != "[main]":
            continue
        # "4 Island|M19" -> "Island"
        rest = line.split(" ", 1)[1] if line.split(" ", 1)[0].isdigit() else line
        names.add(rest.split("|", 1)[0].strip())
    return names


def resolve_deck(recorded: str) -> Path | None:
    """Deck paths in old replays point at whichever Forge install was live at collection time, and
    two exist (see the Forge-install note in CLAUDE.md). Re-resolve by FILENAME under the CURRENT
    FORGE_HOME so this runs against either corpus, falling back to the literal path."""
    name = Path(recorded).name
    try:
        cand = forge_paths.precons_dir() / name
        if cand.exists():
            return cand
    except Exception:
        pass
    lit = Path(recorded)
    return lit if lit.exists() else None


def chosen_card(move: dict) -> str | None:
    """The card_name of the candidate the step says was picked."""
    mid = move.get("move_id")
    for cand in move.get("legal_candidates") or []:
        if cand.get("move_id") == mid:
            return cand.get("card_name")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay_dir", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="stop after N replays (0 = all)")
    args = ap.parse_args()

    files = sorted(args.replay_dir.glob("*.json"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no replays under {args.replay_dir}")

    deck_cache: dict[str, set[str]] = {}
    # per decision type: seat histogram, and card-membership verdicts
    seats: dict[str, Counter] = defaultdict(Counter)
    verdict: dict[str, Counter] = defaultdict(Counter)
    unreadable = 0
    used = 0

    for f in files:
        try:
            rep = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            unreadable += 1
            continue
        paths = rep.get("deck_paths") or []
        if len(paths) != 2:
            continue
        decks: list[set[str]] = []
        for p in paths:
            if p not in deck_cache:
                r = resolve_deck(p)
                deck_cache[p] = read_dck(r) if r else set()
            decks.append(deck_cache[p])
        if not decks[0] or not decks[1]:
            continue
        used += 1

        for step in rep.get("steps") or []:
            move = step.get("move") or {}
            dt = move.get("decision_type")
            if dt not in COMBAT_TYPES and dt != CONTROL_TYPE:
                continue
            seat = int(step.get("player_index", 0) or 0)
            seats[dt][seat] += 1
            card = chosen_card(move)
            if not card:
                continue  # a pass, or an option with no card (nothing to check)
            in_own = card in decks[seat % 2]
            in_other = card in decks[(seat + 1) % 2]
            if in_own and in_other:
                verdict[dt]["ambiguous"] += 1
            elif in_own:
                verdict[dt]["right"] += 1
            elif in_other:
                verdict[dt]["WRONG"] += 1
            else:
                # A token, or a card not on either decklist. Not evidence either way.
                verdict[dt]["off-decklist"] += 1

    print(f"replays: {used} used, {len(files)} found, {unreadable} unreadable\n")
    print(f"{'type':<14} {'steps':>7} {'seat0':>7} {'seat1':>7} "
          f"{'decisive':>9} {'wrong':>7} {'rate':>8}")
    print("-" * 66)
    rates: dict[str, float] = {}
    for dt in (CONTROL_TYPE,) + COMBAT_TYPES:
        s, v = seats[dt], verdict[dt]
        decisive = v["right"] + v["WRONG"]
        rate = (v["WRONG"] / decisive) if decisive else float("nan")
        rates[dt] = rate
        print(f"{dt:<14} {sum(s.values()):>7} {s[0]:>7} {s[1]:>7} "
              f"{decisive:>9} {v['WRONG']:>7} {rate:>7.1%}")
    print()
    for dt in (CONTROL_TYPE,) + COMBAT_TYPES:
        v = verdict[dt]
        print(f"  {dt}: ambiguous(in both decks) {v['ambiguous']}, "
              f"off-decklist {v['off-decklist']}")

    # ---- the gate ----
    print()
    fail = []
    combat_steps = sum(sum(seats[dt].values()) for dt in COMBAT_TYPES)
    if combat_steps == 0:
        fail.append("no combat steps at all -- see the combat-was-never-in-training-data memory")
    else:
        for dt in COMBAT_TYPES:
            s = seats[dt]
            n = sum(s.values())
            if n and (s[0] == 0 or s[1] == 0):
                fail.append(f"{dt}: every step on ONE seat ({dict(s)}) -- the decider is not being "
                            f"recorded; the bridge is almost certainly running stale classes")
        ctrl = rates[CONTROL_TYPE]
        for dt in COMBAT_TYPES:
            r = rates[dt]
            if r == r and ctrl == ctrl and r > max(0.05, 4 * ctrl):
                fail.append(f"{dt}: wrong-seat rate {r:.1%} vs the {ctrl:.1%} spell control -- "
                            f"attribution is still broken")
    if fail:
        print("FAIL")
        for x in fail:
            print(f"  - {x}")
        raise SystemExit(1)
    print("PASS: combat decisions appear on both seats and match the spell control's wrong rate")


if __name__ == "__main__":
    main()
