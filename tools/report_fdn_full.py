"""Readout for the FDN full-loop run: does the whole pipeline beat Forge at the task?

The claim is agent draft + build + sideboard + PLAY against the same pod's Forge-drafted decks
piloted by Forge AI, so the null is 50%. It is NOT comparable to a draft_play_eval FDN figure --
that had Forge AI on BOTH sides and therefore measured deck quality with play held constant.
Quoting it as the comparator here would be comparing against a number for a different question.

*** HEALTH BEFORE THE WIN RATE, EVERY TIME. ***
An abandoned game breaks the match in play_match and scores as a match loss with games < 2, so a
run that dies quietly reports a crash rate as a win rate. This prints games/match and the count of
zero-game records FIRST, and refuses to lead with a headline number when the Bo3 floor is breached.

Usage:
    .venv/Scripts/python.exe tools/report_fdn_full.py data/eval/fdn_full [<logs>/fdnfull_s*.log]
"""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return float("nan"), float("nan")
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    out_dir = Path(sys.argv[1])
    rows = []
    for f in sorted(out_dir.glob("results.shard*.jsonl")):
        for line in f.open(encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        print(f"no records under {out_dir}")
        return

    games = sum(r["games"] for r in rows)
    wins = sum(r["wins"] for r in rows)
    matches = sum(r.get("matches", 0) for r in rows)
    mwins = sum(r.get("matches_won", 0) for r in rows)
    zero = [r for r in rows if r["games"] == 0]
    gpm = games / max(matches, 1)

    print("=== HEALTH (read this before the win rate) ===")
    print(f"  records                {len(rows)}")
    print(f"  games / match          {gpm:.2f}      (Bo3 floor 2.0)")
    print(f"  zero-game records      {len(zero)}   ({100*len(zero)/len(rows):.1f}% of records)")
    pods = sorted({r["pod"] for r in rows})
    print(f"  pods represented       {len(pods)}  {pods}")

    # Per-log abandonment accounting, when the shard logs are supplied.
    if len(sys.argv) > 2:
        logs = [p for pat in sys.argv[2:] for p in glob.glob(pat)]
        text = "".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in logs)
        ab = text.count("ABANDONED")
        played = text.count("[game]")
        print(f"  games attempted        {played}")
        print(f"  abandoned              {ab}   ({100*ab/max(played,1):.1f}% of attempts)")
        print(f"  livelock guard fires   {text.count('guard overrode')}")

    healthy = gpm >= 2.0 and not zero
    if not healthy:
        print()
        print("  *** THE HEADLINE NUMBER BELOW IS BIASED DOWN. ***")
        print("  Abandoned games score as match losses, so both rates understate the agent by an")
        print("  amount set by the abandonment rate, not by play. The clean-subset row is the")
        print("  honest read; the raw row is reported only so the gap is visible.")

    def line(label: str, w: int, n: int) -> None:
        if not n:
            print(f"  {label:<26} n=0")
            return
        lo, hi = wilson(w, n)
        p = w / n
        se = math.sqrt(0.25 / n)                      # SE under the 50% null
        z = (p - 0.5) / se if se else float("nan")
        verdict = "beats Forge" if lo > 0.5 else ("inconclusive" if hi > 0.5 else "LOSES to Forge")
        print(f"  {label:<26} {w:4d}/{n:<4d} = {100*p:5.1f}%  "
              f"95% CI [{100*lo:4.1f}, {100*hi:4.1f}]  z={z:+.2f}  {verdict}")

    print()
    print("=== vs FORGE, null = 50% ===")
    line("game level (raw)", wins, games)
    line("match level (raw)", mwins, matches)

    clean = [r for r in rows if r["games"] >= 2]
    if len(clean) != len(rows):
        cg = sum(r["games"] for r in clean); cw = sum(r["wins"] for r in clean)
        cm = sum(r.get("matches", 0) for r in clean); cmw = sum(r.get("matches_won", 0) for r in clean)
        print(f"  -- clean records only ({len(clean)}/{len(rows)}, games>=2) --")
        line("game level (clean)", cw, cg)
        line("match level (clean)", cmw, cm)

    print()
    print("=== per pod (spread shows how much one pod would have misled) ===")
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["pod"]][0] += r["wins"]
        per[r["pod"]][1] += r["games"]
    vals = []
    for pod in sorted(per):
        w, n = per[pod]
        if n:
            vals.append(100 * w / n)
            print(f"  pod {pod:<3} {w:3d}/{n:<3d} = {100*w/n:5.1f}%")
    if vals:
        vals.sort()
        print(f"  min {vals[0]:.1f}  median {vals[len(vals)//2]:.1f}  max {vals[-1]:.1f}")

    print()
    print("  NOTE: not comparable to any draft_play_eval number --")
    print("  those had Forge AI on both sides, isolating deck quality. This measures the whole loop.")


if __name__ == "__main__":
    main()
