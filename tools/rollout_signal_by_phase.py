"""Where in a game does rollout signal live? Graded |A| and winner-changed rate of rollout deviations, by game phase.

Reads a kept rollout corpus (rnad_loop --rollouts; `rollouts.tsv` + the corpus) and bins every usable
deviation by its position in the base game (decision index / decisions) and by turn, reporting the share
of replays, mean graded |A| (the deviating seat's value-head estimate 2 turns later, replay minus base),
the share with |A| > 0.1, how often the winner changed, and each bin's share of the total |A| mass --
i.e. where replays buy signal. This is the readout behind rnad_loop --roll-decided-w.

    python tools/rollout_signal_by_phase.py c_<run>_gNNN [horizon]
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.rnad_corpus import RnadCorpus   # noqa: E402
from tools import train_rollout as TR       # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cdir = ROOT / "data" / "az" / sys.argv[1]
    horizon = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    c = RnadCorpus(cdir)
    D = TR.load_deviations(c, cdir / "rollouts.tsv", horizon=horizon)
    rows, A, O = D["rows"], D["adv"], D["adv_outcome"]
    pos = {}
    with (cdir / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] != "0" and r["diverged"] == "0":
                pos[(int(r["game"]), int(r["dev_t"]))] = int(r["dev_t"]) / max(1, int(r["n_decisions"]))
    P = np.array([pos.get((int(c.game[i]), int(c.decision_index[i])), np.nan) for i in rows])
    T = c.turn[rows]
    print("%d deviations (horizon %d); mean|A| %.3f, |A|>0.1 %.3f, winner changed %.3f"
          % (len(A), horizon, np.abs(A).mean(), (np.abs(A) > 0.1).mean(), (O != 0).mean()))
    tot = np.abs(A).sum()

    def table(name, v, edges):
        print("\n" + name)
        print("  %-14s %6s %8s %9s %9s %9s" % ("bin", "share", "mean|A|", "|A|>0.1", "changed", "|A| mass"))
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (v >= lo) & (v < hi)
            if m.sum() < 30:
                continue
            print("  [%5.2g,%5.2g)  %6.3f %8.3f %9.3f %9.3f %9.3f" % (
                lo, hi, m.mean(), np.abs(A[m]).mean(), (np.abs(A[m]) > 0.1).mean(), (O[m] != 0).mean(),
                np.abs(A[m]).sum() / tot))

    table("position in game (decision index / decisions)", P, [0, 0.2, 0.4, 0.6, 0.8, 1.01])
    table("turn", T, [0, 3, 5, 7, 9, 11, 14, 99])


if __name__ == "__main__":
    main()
