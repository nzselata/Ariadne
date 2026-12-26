"""Does a value head predict outcomes on games it NEVER trained on -- or did its held-out number leak?

A rollout corpus is mostly replay games that share a seed and a prefix with their base game, so a
holdout split by GAME leaves each held game's siblings in training and the held-out MSE is partly
recall. This scores heads on corpora none of them saw,
BASE games only (a replay records only its post-deviation suffix, which skews late), and pairs the
comparison by game.

    .venv\\Scripts\\python.exe -m tools.value_head_on_unseen \\
        --corpora data/az/c_p4pilot_g030 data/az/c_p4pilot_g040 data/az/c_p4pilot_g050 \\
        --heads checkpoints/value/forgevf_m10.pt checkpoints/value/joint_ours.pt \\
        --matrix .claude/worktrees/gameplay-rnad-prep/data/az/card_matrix.bin

*** THE MATRIX MUST BE THE ONE THE CORPORA AND HEADS WERE BUILT WITH. *** NetFeed refuses a
mismatch; pass the archived matrix for pre-regeneration corpora rather than the live one.

Outcome MSE is the claim under test ("the refit is a better predictor"). It is NOT the solver's job
-- the solver takes an argmax over boards, so only ORDER matters. A head can pass this and still
rank worse.
"""
from __future__ import annotations

import argparse
import csv
import json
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
from tools import train_rollout as R                               # noqa: E402


def base_rows(corpus, cdir: Path) -> np.ndarray:
    tsv = cdir / "rollouts.tsv"
    if not tsv.exists():
        return np.arange(len(corpus.game))
    base = set()
    with tsv.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] == "0":
                base.add(int(r["game"]))
    return np.flatnonzero(np.isin(corpus.game, list(base)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", type=Path, nargs="+", required=True)
    ap.add_argument("--heads", type=Path, nargs="+", required=True, help="first one is the reference")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--all-rows", action="store_true", help="score replay rows too (default: base only)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    mine = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    sq = {h.stem: [] for h in mine.heads}           # per-row squared error, pooled across corpora
    hit = {h.stem: [] for h in mine.heads}
    games = []
    for cdir in mine.corpora:
        corpus = RnadCorpus(cdir, expect_layout_hash=LAYOUT_HASH)
        feed = NetFeed(torch, dev, corpus, mine.matrix)
        rows = np.arange(len(corpus.game)) if mine.all_rows else base_rows(corpus, cdir)
        y = corpus.result[rows].astype(np.float64)
        g = corpus.game[rows].astype(np.int64) + 10_000_000 * len(games)   # unique across corpora
        games.append(g)
        print("%s: %d rows over %d games (%s)" % (cdir.name, len(rows), len(np.unique(g)),
                                                   "all rows" if mine.all_rows else "BASE games only"),
              flush=True)
        for h in mine.heads:
            ck = torch.load(h, map_location=dev, weights_only=False)
            if ck.get("layout_hash") != LAYOUT_HASH:
                raise SystemExit("%s layout %s != %s" % (h, ck.get("layout_hash"), LAYOUT_HASH))
            if ck.get("card_matrix") and ck["card_matrix"] != corpus.fmt.get("card_matrix"):
                raise SystemExit("%s was trained on matrix %s, corpus is %s"
                                 % (h, ck["card_matrix"], corpus.fmt.get("card_matrix")))
            net = T.build_net(corpus, feed, dev, int(ck.get("trunk_depth", 3)), int(ck.get("hidden_dim", 1024)))
            net.load_state_dict(ck["model_state_dict"])
            net.eval()
            v = R._succ_values(net, corpus, feed, rows, dev).astype(np.float64)
            sq[h.stem].append((v - y) ** 2)
            hit[h.stem].append((np.sign(v) == np.sign(y)).astype(np.float64))
            print("   %-18s MSE %.4f   sign acc %.4f   V sd %.3f"
                  % (h.stem, float(((v - y) ** 2).mean()), float(hit[h.stem][-1].mean()), float(v.std())),
                  flush=True)
            del net
            torch.cuda.empty_cache()

    g = np.concatenate(games)
    ug, gi = np.unique(g, return_inverse=True)
    n_per = np.bincount(gi, minlength=len(ug)).astype(np.float64)
    ref = mine.heads[0].stem
    ref_sq = np.concatenate(sq[ref])
    print("\nPOOLED over %d unseen games; paired bootstrap BY GAME vs '%s' (negative = better):" % (len(ug), ref))
    out = []
    for h in mine.heads:
        s = np.concatenate(sq[h.stem])
        row = {"head": h.stem, "mse": round(float(s.mean()), 4),
               "sign_acc": round(float(np.concatenate(hit[h.stem]).mean()), 4)}
        if h.stem != ref:
            per = np.bincount(gi, weights=s - ref_sq, minlength=len(ug))
            rb = np.random.default_rng(mine.seed)
            bs = np.array([per[p].sum() / n_per[p].sum()
                           for p in (rb.integers(0, len(ug), len(ug)) for _ in range(mine.boot))])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row.update(dmse=round(float((s - ref_sq).mean()), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])
            verdict = "BETTER" if hi < 0 else ("WORSE" if lo > 0 else "indistinguishable")
            print("  %-18s MSE %.4f  sign %.4f   dMSE %+.4f  CI [%+.4f, %+.4f]  %s"
                  % (h.stem, row["mse"], row["sign_acc"], row["dmse"], lo, hi, verdict), flush=True)
        else:
            print("  %-18s MSE %.4f  sign %.4f   (reference)" % (h.stem, row["mse"], row["sign_acc"]), flush=True)
        out.append(row)
    print()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
