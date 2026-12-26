"""Is the run still improving against Forge, or has it flatlined?

*** ONLY EVALUATIONS FROM GENERATION 20 ONWARD ARE REAL. *** Before that the loop passed
-Daz.forgeai without -Daz.autopilot, which delegates COMBAT ONLY -- the net played spells for both
seats, so improvement cancelled and the series was a combat ablation that could not move. Those
rows are excluded here rather than corrected, because they measure a different quantity.

THE SPAN IS 20 GENERATIONS -- the question is whether twenty generations bought anything -- but the
comparison is TWO TEN-GENERATION HALVES, not two points. Reading generation G against G-20 directly
carries the se of two single evals, which is about the size of the gain twenty generations might
plausibly buy. Averaging the several evals in each half cuts that substantially while covering the
same span, and the verdict arrives a whole window sooner. A run is
called FLAT when the later half fails to beat the earlier by two of those standard errors.

    tools\\rnad_progress.py m19_rnad_big
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST_REAL_GEN = 20          # before this, -Daz.autopilot was not set; see the module docstring
WINDOW = 10                  # generations per HALF; the comparison spans 2 * WINDOW
EVAL_SE = 0.030              # se of ONE paired-score evaluation; sizes every comparison below


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "m19_rnad_big"
    journal = ROOT / "checkpoints" / run / "journal.jsonl"
    rows = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()]
    evals = [(r["gen"], r["eval"]["paired_score"]) for r in rows
             if r.get("eval") and r["gen"] >= FIRST_REAL_GEN]

    print("%s: %d generations, %d real evaluations (gen >= %d)"
          % (run, len(rows), len(evals), FIRST_REAL_GEN))
    for g, s in evals[-12:]:
        print("   gen %-4d %+.4f" % (g, s))
    if not evals:
        print("no real evaluations yet -- the first lands at the next anchor past generation %d"
              % FIRST_REAL_GEN)
        return

    latest = evals[-1][0]
    late = [s for g, s in evals if g > latest - WINDOW]
    early = [s for g, s in evals if latest - 2 * WINDOW < g <= latest - WINDOW]
    # Both windows need enough evaluations for the comparison to mean anything. With one eval
    # a side a real 20-generation gain would not clear the se, so a verdict
    # then would be a coin flip wearing a z-score.
    MIN_PER_WINDOW = 4
    if len(early) < MIN_PER_WINDOW or len(late) < MIN_PER_WINDOW:
        print("\nnot enough history: %d early / %d late evaluations, need %d each."
              % (len(early), len(late), MIN_PER_WINDOW))
        if len(late) >= MIN_PER_WINDOW:
            base = evals[0][1]
            gain = sum(late) / len(late) - base
            se = EVAL_SE * math.sqrt(1.0 / len(late) + 1.0)
            print("INTERIM (weak, one anchor point): last %d evals mean %+.4f vs the "
                  "generation-%d anchor %+.4f -> %+.4f, se %.4f, z %+.2f"
                  % (len(late), sum(late) / len(late), evals[0][0], base, gain, se,
                     gain / se if se else 0.0))
        return

    gain = sum(late) / len(late) - sum(early) / len(early)
    se = EVAL_SE * math.sqrt(1.0 / len(late) + 1.0 / len(early))
    print("\nlast %d gens (n=%d) mean %+.4f  vs  previous %d (n=%d) mean %+.4f"
          % (WINDOW, len(late), sum(late) / len(late), WINDOW, len(early), sum(early) / len(early)))
    print("gain %+.4f  se %.4f  z %+.2f" % (gain, se, gain / se if se else 0.0))
    # THREE STATES, BECAUSE 'NOT PROVEN' IS NOT 'NO IMPROVEMENT'. Calling anything under 2 se
    # FLAT fires on a clearly positive point estimate that merely misses significance, and acting
    # on that would kill a run that is probably still improving. Only a gain that is ZERO OR NEGATIVE means more of the same is
    # buying nothing, and only that should trigger a change of approach.
    if gain <= 0.0:
        print("\nFLATLINE: %d generations bought nothing (gain %+.4f). More of the "
              "same is not buying strength." % (2 * WINDOW, gain))
    elif gain < 2 * se:
        print("\nUNCLEAR: gain %+.4f over %d generations, z %+.2f -- positive but "
              "not established. Not a flatline; keep going." % (gain, 2 * WINDOW, gain / se))
    else:
        print("\nstill improving")


if __name__ == "__main__":
    main()
