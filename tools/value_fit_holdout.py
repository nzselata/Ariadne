"""Does a TD(lambda)-fitted value head predict HELD-OUT outcomes better than a Monte-Carlo one?

Split the corpus by GAME, fit the value head on the training games with each mode, then score every
mode the same way: mean squared error of V against the REALISED OUTCOME on held-out games. The fit
target differs per mode; the score never does, so bootstrapping cannot win by being graded on its
own target.

    .venv\\Scripts\\python.exe -m tools.value_fit_holdout --corpus data/az/c_p5pilot_g052 \\
        --init checkpoints/p5pilot/gen051.pt

Reported per mode: held-out MSE (lower is better), R^2 against predicting the corpus mean, and the
head's value spread -- a collapsed head has a fine training MSE and no spread, so sd is the guard.
"""
from __future__ import annotations

import argparse
import copy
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="the net that PLAYED the corpus")
    ap.add_argument("--modes", default="mc,td,lam:0.5,lam:0.9,lam:0.95")
    ap.add_argument("--epochs", type=int, default=120, help="a CAP -- the fit early-stops")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target-refresh", type=int, default=4,
                    help="steps between bootstrap-target refreshes (Root: 200 against ~600/gen)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--max-rows", type=int, default=600_000,
                    help="cap on rows cached for the fit; 0 = every training row")
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--max-games", type=int, default=0,
                    help="subsample to this many games (0 = all). Iterated TD needs many sweeps "
                         "-- the outcome travels ~1/(1-lam) states per sweep -- so the corpus has "
                         "to be small enough to afford them")
    ap.add_argument("--seed", type=int, default=0)
    mine = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = RnadCorpus(mine.corpus, expect_layout_hash=LAYOUT_HASH)
    matrix = ROOT / "data/az/card_matrix.bin"
    feed = NetFeed(torch, dev, corpus, matrix)

    rng = np.random.default_rng(mine.seed)
    games = np.unique(corpus.game)
    if mine.max_games and mine.max_games < len(games):
        games = np.sort(rng.choice(games, size=mine.max_games, replace=False))
        _keep = np.isin(corpus.game, games)
    else:
        _keep = np.ones(len(corpus.game), dtype=bool)
    held_games = set(rng.choice(games, size=int(len(games) * mine.holdout_frac), replace=False).tolist())
    held = np.flatnonzero(_keep & np.isin(corpus.game, list(held_games)))
    train = np.flatnonzero(_keep & ~np.isin(corpus.game, list(held_games)))
    y_held = corpus.result[held].astype(np.float64)
    print("corpus %s: %d games, %d rows -> train %d rows / held %d rows (%d games)"
          % (mine.corpus.name, len(games), len(corpus), len(train), len(held), len(held_games)),
          flush=True)
    # The constant predictor is the bar every fit has to clear.
    base_mse = float(((y_held - y_held.mean()) ** 2).mean())
    print("held-out baseline (predict the mean %.4f): MSE %.4f" % (y_held.mean(), base_mse), flush=True)

    _ck = torch.load(mine.init, map_location=dev, weights_only=False)
    # Net shape comes from the CHECKPOINT, not a parser default -- the head must match the
    # weights being loaded, and the checkpoint is the only thing that actually knows.
    trunk_depth = int(_ck.get("trunk_depth", 3))
    hidden_dim = int(_ck.get("hidden_dim", 1024))
    init_sd = _ck["model_state_dict"]
    out = []
    sq = {}                       # mode -> per-held-row squared error, for the paired test below
    for mode in [m for m in mine.modes.split(",") if m]:
        net = T.build_net(corpus, feed, dev, trunk_depth, hidden_dim)
        net.load_state_dict(copy.deepcopy(init_sd))          # fresh head for every mode
        net.train()
        fit = R.fit_value_head(net, corpus, feed, train, mine.epochs, mine.lr, dev,
                               np.random.default_rng(mine.seed), mode=mode,
                               target_refresh=mine.target_refresh, patience=mine.patience,
                               max_rows=mine.max_rows)
        net.eval()
        v = R._succ_values(net, corpus, feed, held, dev).astype(np.float64)
        mse = float(((v - y_held) ** 2).mean())
        r2 = 1.0 - mse / base_mse
        row = {"mode": mode, "held_mse": round(mse, 4), "held_r2": round(r2, 4),
               "held_v_sd": round(float(v.std()), 4), "fit_train_mse": fit["mse_last_epoch"],
               "fit_v_sd": fit.get("v_sd")}
        sq[mode] = (v - y_held) ** 2
        out.append(row)
        row.update(epochs_run=fit["epochs"], refreshes=fit["refreshes"],
                   inner_held=fit["held_outcome_mse_best"])
        print("  %-10s held MSE %.4f  R^2 %+.4f  held V sd %.4f  | %d ep (%d refresh), "
              "inner held %.4f->%.4f, fit target mse %.4f"
              % (mode, mse, r2, v.std(), fit["epochs"], fit["refreshes"],
                 fit["held_outcome_mse_before"], fit["held_outcome_mse_best"],
                 fit["mse_last_epoch"]), flush=True)
        print("             inner held trace: %s" % fit["held_trace"], flush=True)
    # ---- PAIRED bootstrap over held GAMES, against the first mode.
    # Paired because both heads score the SAME rows, so everything about how hard a row is cancels
    # and only the model difference survives. Resampled by GAME, not by row: rows in a game share an
    # outcome, so a row-wise bootstrap would treat a game's many correlated rows as independent ones
    # and report an interval several times too narrow.
    modes = [r["mode"] for r in out]
    if len(modes) > 1:
        gh = corpus.game[held]
        ug, gi = np.unique(gh, return_inverse=True)
        base_m = modes[0]
        n_boot = 2000
        print("\npaired bootstrap over %d held games, %d resamples, vs '%s':" % (len(ug), n_boot, base_m))
        for m in modes[1:]:
            d = sq[m] - sq[base_m]                       # negative => m is BETTER
            per_game_sum = np.bincount(gi, weights=d, minlength=len(ug))
            per_game_n = np.bincount(gi, minlength=len(ug)).astype(np.float64)
            bs = np.empty(n_boot)
            rb = np.random.default_rng(mine.seed + 5)
            for i in range(n_boot):
                pick = rb.integers(0, len(ug), len(ug))
                bs[i] = per_game_sum[pick].sum() / per_game_n[pick].sum()
            lo, hi = np.percentile(bs, [2.5, 97.5])
            obs = d.mean()
            verdict = ("%s BETTER" % m) if hi < 0 else (("%s WORSE" % m) if lo > 0 else "INDISTINGUISHABLE")
            print("  %-10s dMSE %+.4f   95%% CI [%+.4f, %+.4f]   %s" % (m, obs, lo, hi, verdict), flush=True)
            for r in out:
                if r["mode"] == m:
                    r["dmse_vs_%s" % base_m] = round(float(obs), 4)
                    r["ci95"] = [round(float(lo), 4), round(float(hi), 4)]
    print()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
