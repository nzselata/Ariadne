"""Is the combat solver's RANKING right? Same-seed pairs where it played its runner-up instead.

The solver picks the plan its value head scores highest. Nothing ever tested that: combat is declared
by the solver rather than the policy, so it never reached the corpus and no replay deviated on it
(memory combat-is-absent-from-the-deviations). `-Daz.rollcombat=N` replays each base game N times
taking the RUNNER-UP at one declaration, which makes each pair a direct test of one ranking decision
with the deal luck cancelled by the shared seed.

Read it as:

  * `adv` = the declaring seat's outcome with the runner-up MINUS its outcome in the base game, so
    -2 means the chosen plan won and the runner-up lost. **If the head ranks combat well, the mean
    advantage of switching is NEGATIVE**, and it should get more negative as the head's own margin
    between the two plans grows.
  * a mean near 0 at every margin means the ranking carries no signal at the distances the solver
    actually decides by -- the plans are interchangeable, or the head cannot tell them apart.
  * a POSITIVE mean means the runner-up is systematically better: the head is ranking backwards.

The margin buckets are the interesting part. A head can be a fine outcome predictor and still
separate adjacent plans by only a tiny margin (tools/value_separation.py measures that directly); this asks
whether those small margins mean anything.

    .venv\\Scripts\\python.exe tools\\combat_pair_readout.py data\\az\\c_combatchk_g000\\rollouts.tsv
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
from pathlib import Path

BUCKETS = ((0.0, 0.01), (0.01, 0.03), (0.03, 0.10), (0.10, 0.30), (0.30, 9e9))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollouts", type=Path, nargs="+")
    ap.add_argument("--min-pairs", type=int, default=10, help="skip a bucket thinner than this")
    a = ap.parse_args()

    base: dict[tuple[str, str], int] = {}
    rows = []
    for p in a.rollouts:
        with p.open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["role"] == "0":
                    base[(str(p), r["deal"])] = int(r["winner"])
                elif r.get("type", "").startswith("combat_"):
                    r["_src"] = str(p)
                    rows.append(r)

    pairs = []
    dropped = 0
    for r in rows:
        bw = base.get((r["_src"], r["deal"]))
        w = int(r["winner"])
        if bw is None or bw < 0 or w < 0 or r["diverged"] == "1":
            dropped += 1
            continue
        seat = int(r["dev_seat"])
        adv = (1 if w == seat else -1) - (1 if bw == seat else -1)
        margin = float(r["p_base"]) - float(r["p_alt"])          # vChosen - vAlt, >= 0 by construction
        pairs.append((margin, adv, r["type"], int(r["base_pick"])))

    if not pairs:
        print(f"no usable combat pairs ({len(rows)} rows, {dropped} dropped)")
        return
    adv = [p[1] for p in pairs]
    se = st.stdev(adv) / math.sqrt(len(adv)) if len(adv) > 1 else float("nan")
    print(f"{len(pairs)} combat pairs ({dropped} dropped: undecided or the deviation never landed)")
    print(f"changed the winner: {100 * sum(1 for x in adv if x != 0) / len(adv):.1f}%")
    print(f"\nmean advantage of taking the RUNNER-UP: {st.mean(adv):+.4f} +- {se:.4f}"
          f"   (negative = the head's pick was better)")
    print(f"\n{'V margin':>12} {'n':>6} {'mean adv':>10} {'+-':>7} {'chosen won':>11}")
    for lo, hi in BUCKETS:
        b = [p for p in pairs if lo <= p[0] < hi]
        if len(b) < a.min_pairs:
            continue
        v = [x[1] for x in b]
        dec = [x for x in v if x != 0]
        s = st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
        won = f"{100 * sum(1 for x in dec if x < 0) / len(dec):.0f}%" if dec else "-"
        lab = f"{lo:.2f}-{hi:.2f}" if hi < 9e9 else f"{lo:.2f}+"
        print(f"{lab:>12} {len(b):6d} {st.mean(v):+10.4f} {s:7.4f} {won:>11}")
    print(f"\n{'kind':>14} {'n':>6} {'mean adv':>10}")
    for kind in sorted({p[2] for p in pairs}):
        v = [x[1] for x in pairs if x[2] == kind]
        print(f"{kind:>14} {len(v):6d} {st.mean(v):+10.4f}")


if __name__ == "__main__":
    main()
