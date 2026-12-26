"""How did each constructed fill do against its group-mates in the same matches? The reward of every fill from the
fill_matches.tsv of one or more -Daz.fillgroups batches (forge.azbridge.FillMatches), for the builder's update
(tools/train_draft_rnad.py --build-rewards).

A fill PAIR is two best-of-3 matches -- fill a and fill b of one group against the same league deck, the fill on the same
seat, on the same seeds, game 1 slot-aligned (SelfPlay -Daz.fillgroups) -- sharing a (group, key). Their match results'
difference, result_b - result_a, measures b - a with the opponent and the deals held fixed. A pair whose either match
did not finish is dropped (reported): a missing result is not a loss.

Per group, a linear paired-comparison model: theta_b - theta_a = d over every line, least squares with sum(theta) = 0,
so each fill's reward is its strength relative to its group's average, from every pair it played in, directly or
through its mates. The standard error comes from the residual spread. A group or fill with no pair is reported and
refused (a missing reward must not read as an average one).

*** THE REWARD MOVES ONLY AS FAR AS ITS EVIDENCE. *** The reward written is theta shrunk toward the group's average,
theta * tau^2 / (tau^2 + se^2) (empirical Bayes), tau^2 the spread of the fills' true strengths: the variance of theta
across every fill scored here minus their mean se^2, floored at 0. A fill the games did not resolve then barely moves
the builder, and noise alone cannot walk it anywhere. The raw theta is written beside it.

    .venv\\Scripts\\python.exe -m tools.fill_pair_rewards --matches data/az/c_<batch>/fill_matches.tsv \\
        --out <work>/rewards.tsv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def fit_group(pairs: list[tuple[int, int, float]], fills: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """theta (sum 0), its standard error, and the pair count, per fill in `fills` order."""
    idx = {k: i for i, k in enumerate(fills)}
    K, n = len(fills), len(pairs)
    X = np.zeros((n + 1, K))
    y = np.zeros(n + 1)
    for r, (a, b, d) in enumerate(pairs):
        X[r, idx[b]] += 1.0
        X[r, idx[a]] -= 1.0
        y[r] = d
    X[n, :] = 1.0                                  # sum(theta) = 0: the model fixes only differences
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y[:n] - X[:n] @ theta
    dof = max(1, n - (K - 1))
    s2 = float(resid @ resid) / dof
    # the covariance of the OBSERVATIONS' fit only: the sum-zero row is an exact constraint, not a measurement, and
    # left in X'X it adds 1/K^2 of phantom variance to every fill, which does not fall with more pairs and so swamps the
    # real se, and the shrinkage then zeroes every reward. pinv of the observations' X'X is already the sum-zero gauge's
    # covariance.
    cov = s2 * np.linalg.pinv(X[:n].T @ X[:n])
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    count = np.zeros(K)
    for a, b, _ in pairs:
        count[idx[a]] += 1
        count[idx[b]] += 1
    return theta, se, count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=Path, nargs="+", required=True, help="fill_matches.tsv files")
    ap.add_argument("--groups", type=int, nargs="*", default=None,
                    help="the groups that must all be scored (default: every group in the pairs)")
    ap.add_argument("--fills", type=int, default=None, help="fills per group: each must have at least one pair")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group-out", type=Path, default=None,
                    help="also write each GROUP's result against the league: its fills' match win rate, centred across "
                         "the groups and shrunk by its evidence as the fill rewards are (a journal readout)")
    a = ap.parse_args()
    by: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    base: dict[int, list[float]] = defaultdict(list)
    halves: dict[tuple[int, int], dict[int, float]] = defaultdict(dict)
    for p in a.matches:
        for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"):
            halves[(int(r["group"]), int(r["key"]))][int(r["k"])] = float(r["result"])
            if float(r["result"]) >= 0:
                base[int(r["group"])].append(float(r["result"]))
    total = seen_n = 0
    for (g, _), h in sorted(halves.items()):
        if len(h) == 2 and min(h.values()) >= 0:
            ka, kb = sorted(h)
            by[g].append((ka, kb, h[kb] - h[ka]))
            total += 1
            seen_n += int(h[ka] != h[kb])
    dropped = len(halves) - total
    groups = sorted(by) if a.groups is None else sorted(a.groups)
    missing = [g for g in groups if g not in by]
    if missing:
        raise SystemExit(f"no pairs for group(s) {missing[:10]}")
    fits = []
    for g in groups:
        fills = sorted({k for a_, b_, _ in by[g] for k in (a_, b_)})
        if a.fills is not None and fills != list(range(a.fills)):
            raise SystemExit(f"group {g}: pairs cover fills {fills}, expected 0..{a.fills - 1}")
        fits.append((g, fills, *fit_group(by[g], fills)))
    th = np.concatenate([f[2] for f in fits])
    se_all = np.concatenate([f[3] for f in fits])
    tau2 = max(0.0, float(th.var()) - float(np.mean(se_all ** 2)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("pod\tseat\treward\ttheta\tse\tpairs\n")
        for g, fills, theta, se, count in fits:
            for k, t, s, c in zip(fills, theta, se, count):
                w = tau2 / (tau2 + s * s) if tau2 + s * s > 0 else 0.0
                fh.write(f"{g}\t{k}\t{t * w:.6f}\t{t:.6f}\t{s:.6f}\t{int(c)}\n")
            fh.flush()
    print(f"wrote {a.out}: {len(groups)} groups from {total} paired matches ({seen_n} with different results, "
          f"{dropped} pairs dropped: a match unfinished or unplayed); theta sd {th.std():.4f}, rms se {np.sqrt(np.mean(se_all ** 2)):.4f}, tau "
          f"{np.sqrt(tau2):.4f}: rewards kept {np.mean(tau2 / (tau2 + se_all ** 2 + 1e-12)):.2f} of theta on average",
          flush=True)
    if a.group_out:
        wr = np.array([np.mean(base[g]) for g in groups])
        n = np.array([len(base[g]) for g in groups], dtype=np.float64)
        gse = np.sqrt(np.array([np.var(base[g]) for g in groups]) / np.maximum(n - 1, 1))
        gtau2 = max(0.0, float(wr.var()) - float(np.mean(gse ** 2)))
        c = wr - wr.mean()
        with open(a.group_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("group\treward\twin_rate\tse\tgames\n")
            for g, ci, w, s, k in zip(groups, c, wr, gse, n):
                sh = gtau2 / (gtau2 + s * s) if gtau2 + s * s > 0 else 0.0
                fh.write(f"{g}\t{ci * sh:.6f}\t{w:.6f}\t{s:.6f}\t{int(k)}\n")
        print(f"wrote {a.group_out}: group win rates sd {wr.std():.4f}, rms se {np.sqrt(np.mean(gse ** 2)):.4f}, tau "
              f"{np.sqrt(gtau2):.4f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
