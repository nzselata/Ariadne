"""Where does a step's wall go to stragglers? Per-phase utilisation, the idle TAIL, and the slowest games.

Reads the per-game wall times the harnesses write (forge-bridge GameTimes): the draft step's
<gen>/s0/deviations.tsv.games.tsv and the pilot step's logs/<run>_g<NNN>.games.tsv. Per phase (base / replay):

  span      first start -> last end
  util      summed game time / (threads x span)
  tail      from the LAST moment every thread was busy to the phase's end, and the thread-seconds idle in it --
            the wall a phase loses waiting on its slowest games
  p50/p90/p99/max game seconds, and the slowest games (turns, decisions)

For the pilot's rollout mode it also ranks DEAL CHAINS (a deal's base + replays run back to back on one worker),
which is what a straggling deal costs.

    .venv\\Scripts\\python.exe tools\\straggler_readout.py data\\az\\p4\\g015\\s0\\deviations.tsv.games.tsv
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(p: Path) -> list[dict]:
    with p.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["start_s"], r["end_s"] = float(r["start_s"]), float(r["end_s"])
        r["dur"] = r["end_s"] - r["start_s"]
        r["turns"], r["decisions"] = int(r["turns"]), int(r["decisions"])
    return rows


def phase_report(name: str, rows: list[dict], threads: int, top: int) -> None:
    s = np.array([r["start_s"] for r in rows])
    e = np.array([r["end_s"] for r in rows])
    d = e - s
    t0, t1 = s.min(), e.max()
    span = t1 - t0
    busy = d.sum()
    # concurrency over time: +1 at start, -1 at end
    ev = sorted([(x, 1) for x in s] + [(x, -1) for x in e], key=lambda z: (z[0], z[1]))
    conc, last_full = 0, t0
    for t, k in ev:
        conc += k
        if conc >= threads:
            last_full = t
    tail = t1 - last_full
    busy_tail = float(np.clip(np.minimum(e, t1) - np.maximum(s, last_full), 0, None).sum())
    idle_tail = threads * tail - busy_tail
    print(f"\n== {name}: {len(rows)} games on {threads} threads, span {span:.0f} s, util {busy / (threads * span):.1%}")
    print(f"   tail: {tail:.0f} s after the last all-threads-busy moment ({tail / span:.1%} of the span), "
          f"{idle_tail:.0f} thread-s idle = {idle_tail / threads:.0f} s of wall")
    print(f"   game seconds: mean {d.mean():.2f}  p50 {np.percentile(d, 50):.2f}  p90 {np.percentile(d, 90):.2f}  "
          f"p99 {np.percentile(d, 99):.2f}  max {d.max():.1f}  | >10 s: {(d > 10).sum()}  >30 s: {(d > 30).sum()}")
    order = np.argsort(-d)[:top]
    print("   slowest:")
    for i in order:
        r = rows[i]
        print(f"     {d[i]:7.1f} s  start {s[i] - t0:6.0f}  turns {r['turns']:3d}  decisions {r['decisions']:5d}  "
              f"winner {r['winner']:>2}  {r['label']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--threads", type=int, default=0, help="default: distinct thread names in the file")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    for f in a.files:
        rows = load(f)
        if not rows:
            print(f"{f}: empty")
            continue
        th = a.threads or len({r["thread"] for r in rows})
        print(f"##### {f}  ({len(rows)} games)")
        by = defaultdict(list)
        for r in rows:
            by[r["phase"]].append(r)
        for ph in sorted(by, key=lambda p: min(r["start_s"] for r in by[p])):
            phase_report(ph, by[ph], th, a.top)
        allr = rows
        t0 = min(r["start_s"] for r in allr)
        t1 = max(r["end_s"] for r in allr)
        print(f"\n== whole file: {t1 - t0:.0f} s from first start to last end; "
              f"busy {sum(r['dur'] for r in allr) / (th * (t1 - t0)):.1%} of {th} threads")
        # rollout-mode deal chains: rollout-<deal>-<role>
        chains = defaultdict(float)
        for r in allr:
            m = re.match(r"rollout-(\d+)-(\d+)$", r["label"])
            if m:
                chains[int(m.group(1))] += r["dur"]
        if chains:
            v = np.array(list(chains.values()))
            print(f"   deal chains: {len(v)}, mean {v.mean():.1f} s, p99 {np.percentile(v, 99):.1f}, max {v.max():.1f}")
            for dl, sec in sorted(chains.items(), key=lambda z: -z[1])[:a.top]:
                print(f"     deal {dl:5d}: {sec:7.1f} s")


if __name__ == "__main__":
    main()
