"""What did each seat believe the opponent's 60 was at the end of a game? Per (chunk, game, seat): the cards the
opponent showed publicly plus the stateless estimator's expected copies of what stayed unseen, at that seat's last
decision -- the knowledge a seat carries into game 2 (the mulligan head 2 and sideboarder input).

Read through tools.opp_pool_estimator.batch_features, so the estimator sees exactly the inputs it trained and backfilled
on. Written sparse: each row's heaviest entries over the estimator vocabulary, and the revealed (public) counts apart.

    .venv\\Scripts\\python.exe -m tools.end_of_game_estimates --corpora "data/az/c_pool50_c*" \\
        --vocab data/constructed/std_frf_2015/opp_prior.tsv --model checkpoints/opp_pool/pool50sp/all.pt \\
        --out data/az/eog_estimates_pool50.npz
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.opp_pool_estimator import (batch_features, counts, expected_copies, load_net, read_vocab,  # noqa: E402
                                      unlimited_mask)

K_EST = 96          # estimate entries kept per row (a 60-card list has far fewer distinct cards)
K_SEEN = 40


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="the pool estimator (all.pt)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = read_vocab(a.vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    V = len(vocab)
    net, _ = load_net(a.model, dev)
    unl = unlimited_mask(vocab, dev)
    dirs = sorted({p for g in a.corpora for p in glob.glob(g)})
    cols = {k: [] for k in ("chunk", "game", "seat", "turn", "my_deck", "opp_deck", "est_idx", "est_val",
                            "seen_idx", "seen_val")}
    for ci, d in enumerate(dirs):
        t0 = time.time()
        f = batch_features(d, vidx, last_only=True)
        key = f["game"].astype(np.int64) * 2 + f["seat"].astype(np.int64)
        # the last example of each (game, seat): examples follow row order, so the last occurrence of the key
        _, rev = np.unique(key[::-1], return_index=True)
        last = np.sort(len(key) - 1 - rev)
        seen = torch.from_numpy(f["seen"][last]).to(dev)
        scal = torch.from_numpy(f["scal"][last]).to(dev)
        known = torch.from_numpy(f["known"][last]).to(dev)
        n_unseen = torch.from_numpy((f["unseen"][last] >= 0).sum(1)).to(dev)
        est_i, est_v, seen_i, seen_v = [], [], [], []
        for s in range(0, len(last), 4096):
            sl = slice(s, s + 4096)
            order, val, _ = expected_copies(net, seen[sl], scal[sl], n_unseen[sl], V, dev, known=known[sl],
                                            unlimited=unl)
            sc = counts(seen[sl], V).double()                       # revealed copies over the vocabulary
            full = torch.zeros_like(sc).scatter_(1, order, val) + sc
            v, i = torch.sort(-full, dim=1, stable=True)
            est_i.append(i[:, :K_EST].int().cpu().numpy())
            est_v.append((-v[:, :K_EST]).float().cpu().numpy())
            sv, si = torch.sort(-sc, dim=1, stable=True)
            seen_i.append(si[:, :K_SEEN].int().cpu().numpy())
            seen_v.append((-sv[:, :K_SEEN]).float().cpu().numpy())
        decks = {}
        for r in csv.DictReader(open(Path(d) / "games.tsv", encoding="utf-8"), delimiter="\t"):
            if r.get("corpus_game"):
                decks[int(r["corpus_game"])] = [Path(x).stem for x in r["decks"].split(";")]
        g, st = f["game"][last], f["seat"][last]
        cols["chunk"].append(np.full(len(last), ci, np.int16))
        cols["game"].append(g.astype(np.int32))
        cols["seat"].append(st.astype(np.int8))
        cols["turn"].append(f["turn"][last].astype(np.int16))
        cols["my_deck"].append(np.array([decks.get(int(x), ["?", "?"])[int(s_)] for x, s_ in zip(g, st)]))
        cols["opp_deck"].append(np.array([decks.get(int(x), ["?", "?"])[1 - int(s_)] for x, s_ in zip(g, st)]))
        cols["est_idx"].append(np.concatenate(est_i))
        cols["est_val"].append(np.concatenate(est_v))
        cols["seen_idx"].append(np.concatenate(seen_i))
        cols["seen_val"].append(np.concatenate(seen_v))
        print(f"{Path(d).name}: {len(last):,} (game, seat) estimates, {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez(a.out, vocab=np.array(vocab), chunks=np.array([Path(d).name for d in dirs]), **out)
    mass = out["est_val"].sum(1)
    print(f"wrote {a.out}: {len(out['game']):,} rows; estimated copies per row {mass.mean():.1f} "
          f"(min {mass.min():.1f}, max {mass.max():.1f})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
