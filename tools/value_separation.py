"""Does this value head SEPARATE nearby board states, or does it rate them all the same?

The combat solver's quality IS its ranking function: it enumerates attack/block plans, resolves them
with Forge's combat prediction, and picks by the value head's score of the resulting boards. Those
boards differ by one block or one trade, so what matters is not global accuracy but LOCAL SPREAD --
how far apart the head places states that are one combat decision apart. The failure mode on record
was exactly this: a head with fine aggregate numbers barely separated combat options and preferred
chump blocks at high life, which makes the solver's choice effectively arbitrary.

So a head can fit better and rank worse, and this reports both halves side by side:

  * FIT         -- MSE and sign accuracy against the row's own target (what train_value.py optimises)
  * DISCRIMINATION -- AUC against the eventual winner, invariant to any monotone rescaling
  * SEPARATION  -- the spread of the head's scores WITHIN one (game, turn): std, and the median gap
                   between the best and second-best state in that group

A head whose separation collapses relative to the head it replaces is ranking by noise, however good
its MSE. That is the number to read before spending a paired eval on it.

    .venv\\Scripts\\python.exe tools\\value_separation.py --corpus data\\az\\c_p4pilot_g020 \\
        --model checkpoints\\value\\forgevf_m10.pt --model checkpoints\\p4pilot\\solver_value_g026.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH               # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus           # noqa: E402
from mtg_az.rnad_feed import NetFeed                # noqa: E402
from tools.train_rnad import build_net              # noqa: E402
from tools.train_value import value_of              # noqa: E402


def auc(pred: np.ndarray, label: np.ndarray) -> float:
    """Rank AUC of pred against a 0/1 label, ties averaged."""
    if label.min() == label.max():
        return float("nan")
    order = np.argsort(pred, kind="mergesort")
    ranks = np.empty(len(pred), dtype=np.float64)
    ranks[order] = np.arange(1, len(pred) + 1)
    pos = label > 0
    npos, nneg = int(pos.sum()), int((~pos).sum())
    return (ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def separation(pred: np.ndarray, group: np.ndarray) -> tuple[float, float, float]:
    """Within-group spread: mean std, median best-minus-second gap, and the share of flat groups."""
    order = np.argsort(group, kind="mergesort")
    p, g = pred[order], group[order]
    cuts = np.flatnonzero(np.diff(g)) + 1
    stds, gaps = [], []
    for blk in np.split(np.arange(len(p)), cuts):
        if len(blk) < 2:
            continue
        v = np.sort(p[blk])[::-1]
        stds.append(float(v.std()))
        gaps.append(float(v[0] - v[1]))
    if not stds:
        return float("nan"), float("nan"), float("nan")
    flat = float(np.mean(np.array(gaps) < 0.01))
    return float(np.mean(stds)), float(np.median(gaps)), flat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, nargs="+", required=True)
    ap.add_argument("--model", action="append", required=True, help="value checkpoint(s); repeat the flag")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--limit", type=int, default=60000, help="rows scored per corpus")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    for cp in a.corpus:
        c = RnadCorpus(cp, expect_layout_hash=LAYOUT_HASH)
        f = NetFeed(torch, a.device, c, a.matrix)
        rng = np.random.default_rng(a.seed)
        # Sample whole (game, turn) GROUPS, so the separation statistic sees complete groups.
        keys = c.game.astype(np.int64) * 1000 + c.turn.astype(np.int64)
        uniq = np.unique(keys)
        take = uniq if len(uniq) <= a.limit // 6 else rng.choice(uniq, a.limit // 6, replace=False)
        rows = np.flatnonzero(np.isin(keys, take))
        if len(rows) > a.limit:
            rows = rows[:a.limit]
        print(f"\n== {cp.name}: {len(rows):,} rows over {len(np.unique(keys[rows])):,} (game, turn) groups")
        print(f"{'model':38s} {'MSE':>7} {'sign':>6} {'AUC':>6} {'sep std':>8} {'gap p50':>8} {'flat<.01':>9}")
        for m in a.model:
            net = build_net(c, f, a.device, a.trunk_depth, a.hidden_dim)
            net.load_state_dict(torch.load(m, map_location=a.device, weights_only=False)["model_state_dict"])
            net.eval()
            preds, got = [], []
            with torch.no_grad():
                for b in c.iter_batches(rows, a.batch_size, shuffle=False):
                    d = b.to_torch(torch, a.device)
                    preds.append(value_of(net, f, d).float().cpu().numpy())
                    got.append(b.row)
            p = np.concatenate(preds)
            r = np.concatenate(got)                 # the rows actually scored, in the order scored
            tgt = c.result[r].astype(np.float64)    # seat-relative +-1, the target train_value fits
            win = (tgt > 0).astype(np.float64)
            mse = float(np.mean((p - tgt) ** 2))
            sign = float(np.mean(np.sign(p) == np.sign(tgt)))
            s, gap, flat = separation(p, keys[r])
            print(f"{Path(m).name:38s} {mse:7.3f} {sign:6.3f} {auc(p, win):6.3f} "
                  f"{s:8.4f} {gap:8.4f} {flat:8.1%}")


if __name__ == "__main__":
    main()
