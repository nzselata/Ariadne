"""Is the rollout trainer's policy gradient reward SIGNAL or a fixed push, per game played -- the rollout twin of grad_snr?

tools/grad_snr.py measures the R-NaD update; this measures train_rollout's. It splits a rollout corpus's labelled pairs
into K DEAL-disjoint parts (a deal's base game and replays stay together, since siblings share their luck), computes
each part's full gradient of train_rollout's own pairwise term (mtg_az.rollout_loss.pairwise_pg, with the labels
train_rollout.load_deviations builds), and takes the pairwise cosine between parts. The null permutes the labels among
pairs, as train_rollout --shuffle-adv does: what still agrees across parts is a push that does not depend on which
deviation was better. S = cos(real) - cos(null) and B = cos(null) are shares of one part's squared norm, as in grad_snr.

The KL terms are left out: their reference is the net that played, so their gradient is zero at the start of a step.
Games per part (bases and replays) are printed, so S can be compared per game played with grad_snr's.

    python tools/rollout_grad_snr.py --corpus data/az/c_frf2eot8g_g050 --init checkpoints/frf2eot8g/gen049.pt \
        --values leverage/out/judge_v3_frf2eot8g_g050.npy --horizon 8 --parts 4 --shuffles 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.layout import LAYOUT_HASH                    # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus                # noqa: E402
from mtg_az.rnad_feed import NetFeed                     # noqa: E402
from mtg_az.rollout_loss import pairwise_pg              # noqa: E402
from tools import train_rnad as T                        # noqa: E402
from tools.grad_snr import cosines, signal_share         # noqa: E402
from tools.train_rollout import load_deviations          # noqa: E402


def part_gradient(net, corpus, feed, rows, alt_of, grd_of, adv_of, neg_floor, params, dev, batch) -> torch.Tensor:
    """The full gradient of the mean pairwise term over `rows`, by row-share-weighted batches (grouping-independent)."""
    net.zero_grad(set_to_none=True)
    net.train()
    n = len(rows)
    for b, _ in T._width_budget_batches(corpus, np.sort(rows), batch):
        d = b.to_torch(torch, dev)
        mask = d["cand_mask"]
        logits, _ = T.heads(net, feed, d)
        lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
        a = torch.as_tensor(alt_of[b.row], device=dev)
        g = torch.as_tensor(grd_of[b.row], device=dev)
        A = torch.as_tensor(adv_of[b.row], device=dev)
        (pairwise_pg(lp, a, g, A, neg_floor=neg_floor) * (len(b.row) / n)).backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
                      for p in params]).float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="the net that PLAYED the rollouts")
    ap.add_argument("--values", type=Path, required=True,
                    help="per-row label-net values (judge_rescore.py output), as train_rollout --label-net reads them")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--no-tail-v", action="store_true")
    ap.add_argument("--neg-floor", type=float, default=0.02)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--shuffles", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None)
    mine = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        # A spill must raise, not crawl (see grad_snr).
        torch.cuda.set_per_process_memory_fraction(0.95, 0)
    targs = T.build_parser().parse_args(["--corpus", str(mine.corpus), "--out", "unused"])
    t0 = time.time()

    def stage(msg):
        print("[%6.1fs] %s" % (time.time() - t0, msg), flush=True)

    corpus = RnadCorpus(mine.corpus, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, dev, corpus, targs.matrix)
    values = np.load(mine.values)
    if len(values) != len(corpus.game):
        raise SystemExit("%s has %d values, the corpus %d rows" % (mine.values, len(values), len(corpus.game)))
    D = load_deviations(corpus, mine.corpus / "rollouts.tsv", horizon=mine.horizon, values=values,
                        tail_v=not mine.no_tail_v)
    rows = np.asarray(D["rows"])
    n = len(corpus.game)
    alt_of = np.zeros(n, dtype=np.int64)
    grd_of = np.zeros(n, dtype=np.int64)
    adv_of = np.zeros(n, dtype=np.float32)
    alt_of[rows], grd_of[rows], adv_of[rows] = D["alt"], D["greedy"], D["adv"]
    deal = np.asarray(D["deal"])
    stage("labelled pairs: %d on %d deals; |adv| mean %.4f; readout %s"
          % (len(rows), len(np.unique(deal)), float(np.abs(D["adv"]).mean()), json.dumps(D["readout"])))

    net = T.build_net(corpus, feed, dev, targs.trunk_depth, targs.hidden_dim)
    net.load_state_dict(torch.load(mine.init, map_location=dev, weights_only=False)["model_state_dict"])
    T.train_speed.compile_heads(net, targs.compile)
    params, _ = T.trained_parameters(net)

    rng = np.random.default_rng(mine.seed)
    deals = np.unique(deal)
    part_of = dict(zip(rng.permutation(deals).tolist(), np.arange(len(deals)) % mine.parts))
    pk = np.array([part_of[d] for d in deal])
    parts = [rows[pk == k] for k in range(mine.parts)]
    # Games played for a part: every game (base and replays) of its deals.
    deal_games = {}
    import csv
    with (mine.corpus / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            deal_games.setdefault(r["deal"], 0)
            deal_games[r["deal"]] += 1
    games_per_part = [sum(deal_games.get(str(d), 0) for d in deals if part_of[d] == k) for k in range(mine.parts)]
    stage("%d deal-disjoint parts: pairs %s, games played %s"
          % (mine.parts, [len(p) for p in parts], games_per_part))

    def grads(adv, label):
        gs = []
        for k, p in enumerate(parts):
            gs.append(part_gradient(net, corpus, feed, p, alt_of, grd_of, adv, mine.neg_floor, params, dev,
                                    mine.batch_size))
            stage("%s: part %d/%d gradient done (%d pairs)" % (label, k + 1, len(parts), len(p)))
        return gs

    g_real = grads(adv_of, "REAL")
    c_real = cosines(g_real)
    c_null = []
    for s in range(mine.shuffles):
        adv_s = adv_of.copy()
        adv_s[rows] = np.random.default_rng(1000 + s).permutation(adv_of[rows])
        c_null += cosines(grads(adv_s, "NULL %d/%d" % (s + 1, mine.shuffles)))
    r, rse = float(np.mean(c_real)), float(np.std(c_real) / np.sqrt(len(c_real)))
    z, zse = float(np.mean(c_null)), float(np.std(c_null) / np.sqrt(len(c_null)))
    S, B = r - z, max(0.0, z)
    gpp = float(np.mean(games_per_part))
    print("\npairwise cosine, REAL labels     : %+.4f (se %.4f, %d pairs)" % (r, rse, len(c_real)))
    print("pairwise cosine, SHUFFLED labels : %+.4f (se %.4f, %d pairs)" % (z, zse, len(c_null)))
    print("S (label-signal share of one part's |g|^2): %+.4f (se ~%.4f);  B (label-independent consistent share): %.3f"
          % (S, float(np.hypot(rse, zse)), B))
    print("one part = %.0f games played (bases + replays), %.0f labelled pairs" % (gpp, np.mean([len(p) for p in parts])))
    for m in (1, mine.parts, 2 * mine.parts, 4 * mine.parts):
        print("  signal share at %dx a part (%.0f games): %.3f" % (m, m * gpp, signal_share(S, B, m)))
    if mine.json:
        mine.json.write_text(json.dumps(dict(corpus=mine.corpus.name, S=S, B=B, cos_real=r, cos_null=z,
                                             games_per_part=gpp, pairs=len(rows), horizon=mine.horizon)))


if __name__ == "__main__":
    main()
