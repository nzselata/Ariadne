"""What is the BEST a value head could do from turn N? The irreducible-noise floor, measured.

Every AUC and MSE quoted for a value head is scored against ONE realised outcome, so none of them
separates "the head is wrong" from "the game was not decided yet". A state at turn 5 that truly wins
60% of the time will be scored wrong 40% of the time by a perfect evaluator. Without that floor, a
value loss of any size is uninterpretable and "more iterations will sharpen it" is untestable.

*** THE FLOOR IS MEASURED, NOT ASSUMED. *** `-Daz.branchturn` replays one deal N times, identical
until turn N and independent after (see forge.azbridge.Branch: no snapshot needed, because a game is
a deterministic function of its per-game seed). The win fraction over those rollouts IS the state's
true value under Forge-vs-Forge play, and the spread around it is what no evaluator can remove.

That gives an exact decomposition of any head's squared error on these states:

    E[(V - y)^2]  =  E[(V - v*)^2]   +   E[Var(y | s)]
     what we measure   what the head    THE FLOOR: 4p(1-p),
                       gets wrong       irreducible

`p(1-p)` from a finite sample is biased low, so the floor uses the unbiased N/(N-1) correction --
without it the floor is understated and the head looks worse than it is.

    tools\value_noise_floor.py <checkpoint> <corpus...>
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
    s = np.sort(score)
    i = 0
    while i < len(s):                       # average ranks within ties, or a constant scores 1.0
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    npos = int(label.sum())
    return float((r[label == 1].sum() - npos * (npos + 1) / 2.0) / (npos * (len(label) - npos)))


def main() -> None:
    ck = Path(sys.argv[1])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(ck, map_location=dev, weights_only=False)
    print("checkpoint %s\n" % ck.name)
    print("%-6s %7s %7s %9s %9s %9s %9s %9s"
          % ("turn", "deals", "rolls", "floor MSE", "head MSE", "head err", "floor AUC", "head AUC"))

    for spec in sys.argv[2:]:
        name, turn, rollouts = spec.split(":")
        turn, rollouts = int(turn), int(rollouts)
        c = RnadCorpus(ROOT / "data" / "az" / name, expect_layout_hash=LAYOUT_HASH)
        feed = NetFeed(torch, dev, c, ROOT / "data" / "az" / "card_matrix.bin")
        net = build_net(c, feed, dev, payload["trunk_depth"], payload["hidden_dim"])
        net.load_state_dict(payload["model_state_dict"])
        net.eval()

        game = c.game
        seat = np.asarray(np.load(c.dir / "seat.npy"))
        turns = np.asarray(np.load(c.dir / "turn.npy"))
        result = c.result

        # One outcome per GAME, from seat 0's perspective. Read off the rows rather than the log:
        # an unfinished game has no rows at all, so a missing rollout cannot be silently counted.
        gids = np.unique(game)
        won0, deal_of = {}, {}
        for g in gids:
            m = (game == g) & (seat == 0)
            if not m.any():
                continue
            won0[int(g)] = 1 if result[np.flatnonzero(m)[0]] > 0 else 0
            deal_of[int(g)] = int(g) // rollouts

        deals: dict[int, list[int]] = {}
        for g, w in won0.items():
            deals.setdefault(deal_of[g], []).append(w)

        # The PRE-BRANCH state: the last seat-0 decision strictly before the branch turn, taken from
        # the deal's first rollout. Every rollout of a deal is identical there by construction, so
        # which one it comes from does not matter -- but it must be BEFORE the branch, because the
        # branch reshuffles the library and the library is an encoder input.
        rows, ps, ns, kept = [], [], [], []
        for d, outcomes in sorted(deals.items()):
            g0 = d * rollouts
            m = np.flatnonzero((game == g0) & (seat == 0) & (turns < turn))
            if not len(m) or len(outcomes) < 2:
                continue
            rows.append(m[-1])
            ps.append(float(np.mean(outcomes)))
            ns.append(len(outcomes))
            kept.append(d)
        if not rows:
            print("%-6d  no usable deals in %s" % (turn, name))
            continue
        rows = np.array(rows)
        p = np.array(ps)
        n = np.array(ns, dtype=np.float64)

        v = np.zeros(len(rows))
        at = 0
        with torch.no_grad():
            for b in c.iter_batches(rows, 256, shuffle=False):
                d_ = b.to_torch(torch, dev)
                _, val = heads(net, feed, d_)
                v[at:at + len(b.row)] = val.double().cpu().numpy()
                at += len(b.row)

        star = 2.0 * p - 1.0                                   # the best possible prediction
        floor = float(np.mean(4.0 * p * (1.0 - p) * n / np.maximum(1.0, n - 1.0)))
        head_err = float(np.mean((v - star) ** 2))             # the REDUCIBLE part
        head_mse = float(np.mean((v - star) ** 2 + 4.0 * p * (1.0 - p)))

        # AUC over every ROLLOUT, so both predictors are scored against real sampled outcomes and
        # the ceiling is directly comparable to the head's number.
        # Indexed by the KEPT deals, not by the enumeration of all of them: deals are dropped when
        # they have no pre-branch row, so the two orders diverge and the scores would be attached to
        # the wrong deals -- silently, since both arrays are the right length.
        sc_star, sc_head, lab = [], [], []
        for i, d in enumerate(kept):
            for w in deals[d]:
                sc_star.append(star[i])
                sc_head.append(v[i])
                lab.append(w)
        lab = np.array(lab)
        print("%-6d %7d %7.1f %9.4f %9.4f %9.4f %9.4f %9.4f"
              % (turn, len(rows), n.mean(), floor, head_mse, head_err,
                 auc(np.array(sc_star), lab), auc(np.array(sc_head), lab)))

    print("\nfloor MSE = E[4p(1-p)], unbiased; head err = E[(V - (2p-1))^2] is what training can "
          "still remove.\nhead MSE = floor + head err, the number a normal validation run reports.")


if __name__ == "__main__":
    main()
