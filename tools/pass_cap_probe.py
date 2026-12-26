"""Is the net's decline-to-block (pass) probability CAPPED -- by the NeuRD gate, or by how the pass option is scored?

The symptom: on identical states Forge declines to block far more often than the net; the net's
p(decline) RANKS the right states but stays low, so greedy play never takes it. Two structural explanations are
possible, and this separates them on any corpus + the checkpoint that played it:

  1. THE GATE. Under the reference's centred band a logit above +2 (centred) can only be pushed
     down. If the pass sat against that ceiling, its upward pushes would be blocked. Read: the
     pass's centred logit, and the share of its UP-pushes each gate blocks, using the SHIPPED gate
     (rnad.neurd_loss's blocked_mask) on the trainer's own advantages.
  2. THE SCORING. Blocking is a LOOP -- each step offers "done blocking" plus every remaining legal
     (blocker, attacker) pair -- so declining to block at all is "done" at STEP 0, competing with
     the SUM over every pair. And the pass row's scorer input is the same fixed vector in every
     decision type (pad entities, is_pass, opt_pass): its logit differs from the pairs' only
     through the hidden state. Read: p(pass) and pass-minus-logsumexp(others) by candidate count,
     step 0 against later steps, and how many distinct pass input vectors the corpus holds.

*** SECTION 3 CANNOT CONVICT THE SCORING ON ITS OWN. *** A fixed pass vector is the standard design
(Terraforming Mars uses it and learns): the hidden state encodes the whole board, so the pass logit
can depend on anything. And p(pass) falling with the candidate count is also what CORRECT play looks
like -- more legal pairs means more blockers, where declining is less often right. Ruling the gate
out does not rule the scoring in. Compare against Forge's decline rate by
candidate count on the same states before calling it a cap.

    .venv\\Scripts\\python.exe tools\\pass_cap_probe.py --corpus data\\az\\c_<run>_g<N> \\
        --init checkpoints\\<run>\\gen<N-1>.pt [--type combat_block]

`--init` must be the net that played the corpus (checked: is_ratio is printed). Anything after the
probe's own flags goes to the trainer's parser (e.g. --eta).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH                              # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus                          # noqa: E402
from mtg_az.rnad_feed import NetFeed                               # noqa: E402
from tools import train_rnad as T                                  # noqa: E402


def loop_step(corpus, rows_sorted, type_id) -> np.ndarray:
    """0 for the first row of a run of consecutive `type_id` rows by the same seat on the same
    turn of the same game (the first 'add a block, or done?' of a declare-blockers step), 1, 2, ...
    for the later ones. `rows_sorted` is every row in (game, decision_index) order."""
    step = np.zeros(len(corpus), dtype=np.int64)
    prev = None
    run = 0
    for r in rows_sorted:
        key = (corpus.game[r], corpus.seat[r], corpus.turn[r])
        if corpus.decision_type[r] == type_id:
            run = run + 1 if prev == key else 0
            step[r] = run
            prev = key
        else:
            prev = None
    return step


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="the net that PLAYED the corpus")
    ap.add_argument("--type", default="combat_block", help="decision type to probe")
    mine, rest = ap.parse_known_args()
    args = T.build_parser().parse_args(["--corpus", str(mine.corpus), "--out", "unused"] + rest)

    corpus = RnadCorpus(mine.corpus, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, args.device, corpus, args.matrix)
    net = T.build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
    net.load_state_dict(torch.load(mine.init, map_location=args.device,
                                   weights_only=False)["model_state_dict"])
    target = net
    rows_all = np.arange(len(corpus))
    lp_reg = T.anchor_log_probs(net, corpus, feed, rows_all, args.batch_size, args.device)
    corr, _, st = T.compute_targets(net, target, corpus, feed, rows_all, lp_reg, args)
    print("is_ratio mean/p99/max %.4f / %.4f / %.4f (must be ~1)"
          % (st["ratio_mean"], st["ratio_p99"], st["ratio_max"]))

    vocab = corpus.fmt["decision_types"]
    tid = vocab.index(mine.type)
    order = np.lexsort((corpus.decision_index, corpus.game))
    step = loop_step(corpus, order, tid)
    rows = np.flatnonzero(corpus.decision_type == tid)
    print("%s: %d rows of %d (%.1f%%)" % (mine.type, len(rows), len(corpus),
                                        100.0 * len(rows) / len(corpus)))

    net.eval()
    rec = {k: [] for k in ("row", "n", "p_pass", "c_pass", "margin", "chosen_pass", "greedy_pass",
                           "adv", "blk_centred", "blk_floor")}
    pass_vecs = set()
    with torch.no_grad():
        for b in corpus.iter_batches(rows, args.batch_size, shuffle=False):
            d = b.to_torch(torch, args.device)
            mask = d["cand_mask"]
            is_pass = (d["cand_feat"][..., 0] > 0.5) & (mask > 0)
            has = is_pass.any(-1)
            logits, _ = T.heads(net, feed, d)
            res = {}
            for gate in ("centred", "floor"):
                s = {}
                T.policy_loss(logits, d, b.row, corpus, corr, lp_reg,
                              T.build_parser().parse_args(["--corpus", "x", "--out", "y", "--gate",
                                                           gate] + rest), stats=s)
                res[gate] = s
            lg = logits.masked_fill(mask <= 0, float("-inf"))
            pi = torch.softmax(lg, -1)
            n_legal = mask.sum(-1)
            centre = (logits * mask).sum(-1, keepdim=True) / n_legal.clamp(min=1).unsqueeze(-1)
            pidx = is_pass.float().argmax(-1)
            ar = torch.arange(len(pidx), device=pidx.device)
            l_pass = logits[ar, pidx]
            others = lg.clone()
            others[ar, pidx] = float("-inf")
            margin = l_pass - torch.logsumexp(others, -1)
            cf = d["cand_feat"][ar, pidx].cpu().numpy()
            for i in np.flatnonzero(has.cpu().numpy())[:2000]:
                pass_vecs.add(cf[i].round(5).tobytes())
            keep = has.cpu().numpy()
            rec["row"].append(b.row[keep])
            rec["n"].append(n_legal.cpu().numpy()[keep])
            rec["p_pass"].append(pi[ar, pidx].cpu().numpy()[keep])
            rec["c_pass"].append((l_pass - centre.squeeze(-1)).cpu().numpy()[keep])
            rec["margin"].append(margin.cpu().numpy()[keep])
            rec["chosen_pass"].append((d["chosen"] == pidx).cpu().numpy()[keep])
            rec["greedy_pass"].append((pi.argmax(-1) == pidx).cpu().numpy()[keep])
            rec["adv"].append(res["floor"]["adv"][ar, pidx].cpu().numpy()[keep])
            rec["blk_centred"].append(res["centred"]["blocked_mask"][ar, pidx].cpu().numpy()[keep])
            rec["blk_floor"].append(res["floor"]["blocked_mask"][ar, pidx].cpu().numpy()[keep])
    R = {k: np.concatenate(v) for k, v in rec.items()}
    s0 = step[R["row"]] == 0
    print("rows with a pass option: %d of %d; first loop step (the 'decline to block at all' "
          "decision): %d" % (len(R["row"]), len(rows), int(s0.sum())))

    print("\n-- 1. how high does p(pass) go? --")
    for label, m in (("step 0", s0), ("later steps", ~s0)):
        p = R["p_pass"][m]
        if not len(p):
            continue
        print("  %-12s n %6d  p(pass) mean %.4f p50 %.4f p90 %.4f p99 %.4f max %.4f  "
              "share>0.07 %.3f  share>0.145 %.3f  sampled-decline %.3f  greedy-decline %.4f"
              % (label, len(p), p.mean(), q(p, 50), q(p, 90), q(p, 99), p.max(),
                 (p > 0.07).mean(), (p > 0.145).mean(), R["chosen_pass"][m].mean(),
                 R["greedy_pass"][m].mean()))

    print("\n-- 2. the GATE: is the pass against the centred band's +2 ceiling? --")
    c = R["c_pass"][s0]
    print("  step 0: pass CENTRED logit p10 %+.2f p50 %+.2f p90 %+.2f max %+.2f; share >= +2: %.4f; "
          "share <= -2: %.4f" % (q(c, 10), q(c, 50), q(c, 90), c.max() if len(c) else np.nan,
                                 (c >= 2).mean(), (c <= -2).mean()))
    for label, m in (("step 0", s0), ("all steps", np.ones_like(s0))):
        a = R["adv"][m]
        up, dn = a > 0, a < 0
        print("  %-9s pass pushed UP on %.3f of rows; of those the centred gate blocks %.4f, the "
              "floor gate %.4f | pushed DOWN on %.3f; blocked centred %.4f, floor %.4f"
              % (label, up.mean(), R["blk_centred"][m][up].mean() if up.any() else 0,
                 R["blk_floor"][m][up].mean() if up.any() else 0, dn.mean(),
                 R["blk_centred"][m][dn].mean() if dn.any() else 0,
                 R["blk_floor"][m][dn].mean() if dn.any() else 0))

    print("\n-- 3. the SCORING: pass against the SUM of the pairs, by candidate count (step 0) --")
    print("  %-8s %7s %9s %22s %14s" % ("n_cand", "rows", "p(pass)", "logit(pass)-LSE(others)",
                                        "centred pass"))
    n0 = R["n"][s0]
    for lo, hi in ((2, 2), (3, 3), (4, 5), (6, 9), (10, 99)):
        m = (n0 >= lo) & (n0 <= hi)
        if m.sum() == 0:
            continue
        print("  %-8s %7d %9.4f %22.3f %14.3f"
              % ("%d-%d" % (lo, hi) if lo != hi else str(lo), m.sum(), R["p_pass"][s0][m].mean(),
                 R["margin"][s0][m].mean(), R["c_pass"][s0][m].mean()))
    print("  uniform would give p(pass) = 1/n_cand; a pass logit that tracks the pairs' SUM would "
          "hold p(pass) flat as n_cand grows")
    print("  distinct pass-candidate input vectors in these rows: %d (1 = the pass carries no "
          "information of its own; only the hidden state moves its logit)" % len(pass_vecs))


if __name__ == "__main__":
    main()
