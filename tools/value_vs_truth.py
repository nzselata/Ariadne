"""Score value heads against the MEASURED value of a state, not against one sampled outcome.

`forge.azbridge.Branch` replays a deal N times, identical until turn N and independent after, so the
win fraction over those rollouts is the state's true value `v* = 2p-1`. That makes this the only
place in the repo where a value head can be graded against ground truth: everywhere else the target
is a single +-1 realisation, in which a perfect head still looks wrong a large fraction of the time.

Reported per checkpoint:

    head err     E[(V - v*)^2]  -- the REDUCIBLE error, all that training can remove
    compression  mean|V| / mean|v*|  -- <1 means the head hedges toward zero, which is the
                 signature of regressing on a noisy target
    corr         correlation with v*
    AUC          against the realised rollout outcomes, comparable to the achievable ceiling

    tools\value_vs_truth.py <corpus-spec>... -- <checkpoint>...
    where a corpus-spec is name:branch_turn:rollouts, e.g. c_nf_t5:5:50
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH                         # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus                      # noqa: E402
from mtg_az.rnad_feed import NetFeed                           # noqa: E402
from tools.train_rnad import build_net, heads                  # noqa: E402


def auc(score: np.ndarray, label: np.ndarray) -> float:
    if label.sum() in (0, len(label)):
        return float("nan")
    o = np.argsort(score, kind="mergesort")
    r = np.empty(len(score), np.float64)
    r[o] = np.arange(1, len(score) + 1)
    npos = int(label.sum())
    return float((r[label == 1].sum() - npos * (npos + 1) / 2.0) / (npos * (len(label) - npos)))


def truth(corpus: RnadCorpus, branch_turn: int, rollouts: int):
    """(pre-branch rows, measured p, rollout outcomes) for each deal in one branch corpus."""
    g, s = corpus.game, np.asarray(np.load(corpus.dir / "seat.npy"))
    tu, res = np.asarray(np.load(corpus.dir / "turn.npy")), corpus.result
    won: dict[int, list[int]] = {}
    for gid in np.unique(g):
        m0 = np.flatnonzero((g == gid) & (s == 0))
        if len(m0):
            won.setdefault(int(gid) // rollouts, []).append(1 if res[m0[0]] > 0 else 0)
    rows, ps, outs = [], [], []
    for d, o in sorted(won.items()):
        # The last seat-0 decision STRICTLY BEFORE the branch: every rollout of a deal is identical
        # there, and after it the library has been reshuffled -- which the encoder can see.
        m = np.flatnonzero((g == d * rollouts) & (s == 0) & (tu < branch_turn))
        if len(m) and len(o) > 1:
            rows.append(m[-1])
            ps.append(float(np.mean(o)))
            outs.append(o)
    return np.array(rows), np.array(ps), outs


def main() -> None:
    argv = sys.argv[1:]
    cut = argv.index("--")
    specs, cks = argv[:cut], [Path(x) for x in argv[cut + 1:]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print("%-22s %6s %10s %12s %8s %8s" % ("checkpoint", "turn", "head err", "compression",
                                           "corr", "AUC"))
    agg: dict[str, list] = {}
    for spec in specs:
        name, bt, ro = spec.split(":")
        c = RnadCorpus(ROOT / "data" / "az" / name, expect_layout_hash=LAYOUT_HASH)
        feed = NetFeed(torch, dev, c, ROOT / "data" / "az" / "card_matrix.bin")
        rows, p, outs = truth(c, int(bt), int(ro))
        star = 2.0 * p - 1.0
        lab = np.array([w for o in outs for w in o])
        for ck in cks:
            pl = torch.load(ck, map_location=dev, weights_only=False)
            net = build_net(c, feed, dev, pl["trunk_depth"], pl["hidden_dim"])
            net.load_state_dict(pl["model_state_dict"])
            net.eval()
            v = np.zeros(len(rows))
            at = 0
            with torch.no_grad():
                for b in c.iter_batches(rows, 256, shuffle=False):
                    d = b.to_torch(torch, dev)
                    _, val = heads(net, feed, d)
                    v[at:at + len(b.row)] = val.double().cpu().numpy()
                    at += len(b.row)
            sc = np.array([v[i] for i, o in enumerate(outs) for _ in o])
            e = float(np.mean((v - star) ** 2))
            comp = float(np.abs(v).mean() / max(1e-9, np.abs(star).mean()))
            print("%-22s %6s %10.4f %12.3f %8.3f %8.4f"
                  % (ck.stem, bt, e, comp, float(np.corrcoef(v, star)[0, 1]), auc(sc, lab)))
            agg.setdefault(ck.stem, []).append((e, comp, len(rows)))
        print()

    print("%-22s %10s %12s   (pooled over all branch turns)" % ("checkpoint", "head err", "compression"))
    for k, vals in agg.items():
        n = sum(x[2] for x in vals)
        print("%-22s %10.4f %12.3f"
              % (k, sum(x[0] * x[2] for x in vals) / n, sum(x[1] * x[2] for x in vals) / n))


if __name__ == "__main__":
    main()
