"""Where does the agent behave unlike its teacher, per decision type? Offline, no bridge.

Training loss was healthy through every recorder bug this project has found. What actually
surfaced the block bug was BEHAVIOUR: the agent took a small fraction of the free blocks it was
offered where Forge took many, on the same boards in the same games. `combat_profile` measures
that for combat, by hand. This does it for every decision type at once, so the next bug of that
shape does not need someone to go looking for it in the right place.

WHY IT IS CAUSE-AGNOSTIC. It compares what the two pilots DO, so it fires whether the underlying
fault is a mislabelled corpus, an untrained head, a serving mismatch, or a genuine skill gap. That
is the point: a symptom detector does not need a hypothesis, and every bug here was found only
after someone guessed where to look.

THE COMPARISON HAS TO BE OFFER-CONDITIONED. Raw action frequencies are not comparable between two
pilots, because they reach different boards and are therefore offered different menus -- the agent
sees fewer blocks partly because it is behind. So this scores, for each decision type, the rate at
which each side ACCEPTS what it was offered (took a non-pass option) and how far into the option
list it reaches, both conditioned on the offer being available. Composition of chosen actions alone
cannot separate "plays differently" from "was dealt a different game", which is the mistake that
made the block gap look mild until the take-rate was computed.

READ IT AS A RANKED LIST OF PLACES TO LOOK, NOT AS A VERDICT. A real skill gap and a wiring bug
both show up here; what distinguishes them is size and shape. `pass_rate` differing by 0.5 is a
skill difference. `pass_rate` at 1.00 versus 0.20, or a decision type the agent never acts on at
all, is a bug.

Usage:
    .venv/Scripts/python.exe -m tools.behaviour_divergence --replay-dir data/replays/core2019-forge-rr-v10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class Side:
    def __init__(self) -> None:
        self.windows = 0          # decisions faced, with a real choice on the table
        self.acted = 0            # chose something other than pass
        self.offers = 0           # non-pass options summed over windows
        self.depth: list = []     # 0-based index of the chosen option among non-pass options
        self.first = 0            # chose the FIRST offered option

    def add(self, n_nonpass: int, chosen_rank: int | None) -> None:
        self.windows += 1
        self.offers += n_nonpass
        if chosen_rank is not None:
            self.acted += 1
            self.depth.append(chosen_rank)
            self.first += int(chosen_rank == 0)

    @property
    def act_rate(self) -> float:
        return self.acted / self.windows if self.windows else float("nan")

    @property
    def mean_offers(self) -> float:
        return self.offers / self.windows if self.windows else float("nan")

    @property
    def mean_depth(self) -> float:
        return sum(self.depth) / len(self.depth) if self.depth else float("nan")

    @property
    def first_rate(self) -> float:
        """Share of actions that took option 0. Near 1.0 is the autoPick signature: a seat whose
        'choice' is really a positional default, which is how ~60k fake labels got recorded once."""
        return self.first / len(self.depth) if self.depth else float("nan")


def collect(replay_dir: Path, limit: int):
    sides: dict = defaultdict(lambda: {"agent": Side(), "forge": Side()})
    for path in sorted(replay_dir.glob("*.json"))[:limit]:
        try:
            g = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        aseat = g.get("agent_seat")
        if g.get("winner") is None or aseat is None:
            continue
        aseat = int(aseat)
        for s in g.get("steps") or []:
            mv = s.get("move") or {}
            dt = mv.get("decision_type")
            me = s.get("player_index")
            if not dt or me is None:
                continue
            legal = mv.get("legal_move_ids") or []
            if len(legal) < 2:
                continue                     # forced: no behaviour to compare
            cands = [c for c in (mv.get("legal_candidates") or []) if isinstance(c, dict)]
            nonpass = [c for c in cands if c.get("option_type") not in ("pass", None)]
            if not nonpass:
                continue
            chosen_id = mv.get("move_id")
            rank = next((i for i, c in enumerate(nonpass) if c.get("move_id") == chosen_id), None)
            side = "agent" if int(me) == aseat else "forge"
            sides[dt][side].add(len(nonpass), rank)
    return sides


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--min-windows", type=int, default=25)
    args = ap.parse_args()

    sides = collect(args.replay_dir, args.limit)
    print(f"{args.replay_dir}\n")
    print(f"  {'decision type':17}{'windows a/f':>14}{'act rate a/f':>18}"
          f"{'gap':>8}{'mean depth a/f':>17}{'first-option a/f':>19}")
    rows = []
    for dt, d in sides.items():
        a, f = d["agent"], d["forge"]
        if a.windows < args.min_windows or f.windows < args.min_windows:
            continue
        gap = abs(a.act_rate - f.act_rate)
        rows.append((gap, dt, a, f))
    for gap, dt, a, f in sorted(rows, reverse=True):
        # 0.20, not 0.25. Calibrated against the case this tool was built for: the block bug's
        # act-rate gap sat just above 0.20, so a 0.25 threshold would have stayed silent on the very
        # failure that motivated it. The list is ranked anyway -- the threshold only decides what
        # gets shouted at, and it should shout at something the size of a known corpus-killer.
        mark = "   <<< LOOK HERE" if gap > 0.20 else ""
        print(f"  {dt:17}{a.windows:>6}/{f.windows:<7}"
              f"{a.act_rate:>9.1%}/{f.act_rate:<8.1%}{gap:>8.2f}"
              f"{a.mean_depth:>8.2f}/{f.mean_depth:<8.2f}"
              f"{a.first_rate:>9.1%}/{f.first_rate:<9.1%}{mark}")
    skipped = [dt for dt, d in sides.items()
               if d["agent"].windows < args.min_windows or d["forge"].windows < args.min_windows]
    if skipped:
        print(f"\n  too thin to compare (<{args.min_windows} windows on a side): {', '.join(sorted(skipped))}")
    print("\n  act rate   = chose a real option rather than passing, given something was offered")
    print("  mean depth = how far down the offered list the choice sat (0 = the first option)")
    print("  first-option near 100% on one side is the autoPick signature, not a preference")


if __name__ == "__main__":
    main()
