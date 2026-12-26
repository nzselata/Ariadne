"""At what margin should a pre-combat window play? Each threshold's paired score vs the base, estimated from the fire log.

An arm run with its window's gap at 0 logs every play it made (-Daz.trace=precombatlog, <tracedir>/precombatlog.tsv: deal, our seat, window, margin). A
higher gap would have skipped the plays below it. Per leg (deal, our seat) and threshold t, of the plays in the scanned
window(s):
  - every play >= t: the leg is the arm's game, which made exactly those plays;
  - every play <  t: the leg is the base's game. This assumes a window that plays nothing leaves the game as the base
    played it, which holds when the arm's only change is the window;
  - mixed: neither game is the one the threshold would have played (it diverges at the first skipped play). These legs
    are counted, and the score is given both ways: taking the arm's game and taking the base's.
Plays of a window not scanned are always kept. Each deal is the mean of its two legs (pair_score), and every row is
reported against the base per set, never pooled only.

    python -m tools.window_margin_scan logs g27tsta1_eval101 g27ply1_eval101 logs/fire_g27ply1.tsv [precombat,oppprecombat]
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtg_az.pair_score import leg_score  # noqa: E402
from tools.eval_paired_diff import deal_sets, winners  # noqa: E402


def legs(logs: Path, tag: str) -> dict[tuple[int, int], int]:
    """(deal, our seat) -> leg score: leg a has the net on seat 0, leg b on seat 1."""
    out = {}
    for seat, leg in ((0, "_a.log"), (1, "_b.log")):
        for g, w in winners(Path(logs) / (tag + leg)).items():
            out[(g, seat)] = leg_score(w, seat)
    return out


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    logs, base_tag, arm_tag, fire = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    windows = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else {"precombat", "oppprecombat"}
    base, arm = legs(logs, base_tag), legs(logs, arm_tag)
    keys = sorted(set(base) & set(arm))
    deals = sorted({g for g, _ in keys if (g, 0) in arm and (g, 1) in arm and (g, 0) in base and (g, 1) in base})
    sets = deal_sets(logs, base_tag)
    margins = defaultdict(list)
    allm = []
    with open(fire, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["window"] in windows:
                m = float(r["margin"])
                margins[(int(r["game"]), int(r["seat"]))].append(m)
                allm.append(m)
    if not allm:
        raise SystemExit("no plays of %s in %s" % (sorted(windows), fire))
    allm = np.array(allm)
    print("base %s, arm %s: %d deals; %d plays of %s in %d legs; margin percentiles 10/50/90: %s"
          % (base_tag, arm_tag, len(deals), len(allm), ",".join(sorted(windows)), len(margins),
             " / ".join("%.3f" % np.percentile(allm, p) for p in (10, 50, 90))), flush=True)
    names = sorted({sets.get(g, "?") for g in deals})
    print("%-9s %6s %6s %6s  %-26s %-26s  %s" % ("t", "arm", "base", "mixed", "diff (mixed as arm)",
                                                 "diff (mixed as base)", "  ".join(names)), flush=True)
    for t in [-np.inf] + [float(np.percentile(allm, p)) for p in range(10, 100, 10)] + [np.inf]:
        n = {"arm": 0, "base": 0, "mixed": 0}
        dd = {}
        for mixed_as in ("arm", "base"):
            d = []
            for g in deals:
                s = 0.0
                for seat in (0, 1):
                    ms = margins.get((g, seat), [])
                    above = sum(m >= t for m in ms)
                    kind = "arm" if above == len(ms) else ("base" if above == 0 else "mixed")
                    if mixed_as == "arm":
                        n[kind] += 1
                    src = arm if (kind == "arm" or (kind == "mixed" and mixed_as == "arm")) else base
                    s += src[(g, seat)]
                d.append(s / 2.0 - (base[(g, 0)] + base[(g, 1)]) / 2.0)
            dd[mixed_as] = np.array(d)
        per = []
        for nm in names:
            idx = [i for i, g in enumerate(deals) if sets.get(g, "?") == nm]
            per.append("%s %+.4f" % (nm, dd["arm"][idx].mean()))

        def fmt(d):
            se = d.std(ddof=1) / np.sqrt(len(d))
            return "%+.4f (se %.4f, z %+.2f)" % (d.mean(), se, d.mean() / se if se > 0 else 0.0)

        print("%-9s %6d %6d %6d  %-26s %-26s  %s" % ("%.3f" % t if np.isfinite(t) else ("all" if t < 0 else "none"),
                                                      n["arm"], n["base"], n["mixed"], fmt(dd["arm"]),
                                                      fmt(dd["base"]), "  ".join(per)), flush=True)


if __name__ == "__main__":
    main()
