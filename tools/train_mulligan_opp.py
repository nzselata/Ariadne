"""How much is knowing the opponent's list worth to the mulligan? Fine-tune mulligan head 2 (MulliganNetOpp: the hand
and deck cross-attend to the opponent's estimated 60) from head 1 on the same kept hands, and score both on head 1's
validation rows.

The opponent input for a hand is a seat's END-OF-GAME estimate of that same opponent list from a DIFFERENT game
(tools/end_of_game_estimates.py: the cards they showed plus the estimator's unseen copies) -- what game 1 teaches
before game 2. Never the hand's own game: what an opponent reveals in a game correlates with how that game went.
--control gives each hand a random OTHER list's estimate instead: the same extra training, no information, so the
difference between the two arms is what the opponent's list is worth.

    .venv\\Scripts\\python.exe -m tools.train_mulligan_opp --data data/az/mulligan_frf_pool \\
        --eog data/az/eog_estimates_pool50.npz --init data/az/mulligan_frf_pool_v1.pt \\
        --out data/az/mulligan_frf_opp_v1.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.mulligan_data import load_corpus  # noqa: E402
from mtg_az.mulligan_features import MulliganCardTable  # noqa: E402
from mtg_az.mulligan_v2 import MulliganNetOpp  # noqa: E402
import tools.train_mulligan_v2 as T  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--eog", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="mulligan head 1 (MulliganNetV2) checkpoint")
    ap.add_argument("--embed", type=Path, default=ROOT / "data/az/card_embeddings_script_pruned.bin")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.05, help="must match head 1's, so the split is the same")
    ap.add_argument("--seed", type=int, default=42, help="must match head 1's")
    ap.add_argument("--land-reweight", type=float, default=10.0)
    ap.add_argument("--land-pivot", type=float, default=2.9)
    ap.add_argument("--control", action="store_true", help="a random OTHER list's estimate for every hand")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    corpus = load_corpus(a.data, events=["Forge"])
    raw = np.load(a.data / "FRF.Forge.npz")
    keep = raw["valid"].astype(bool)
    deck_name, opp_deck = raw["deck_name"][keep], raw["opp_deck"][keep]
    assert len(deck_name) == len(corpus), "the corpus rows and the npz's valid rows must align"
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    table = MulliganCardTable(corpus.names, a.catalog, a.embed)
    b = T.Batcher(corpus, table, dev, skill_default=ck.get("skill_mean"))
    if a.land_reweight != 1.0:
        b.set_land_reweight(a.land_reweight, a.land_pivot)

    # head 1's split, reproduced: the same seed, the same first shuffle
    pool = np.arange(len(corpus))
    rng.shuffle(pool)
    n_val = int(len(pool) * a.val_frac)
    val_idx, train_idx = pool[:n_val], pool[n_val:]

    # the opponent tokens: the estimate table's vocabulary (lowercase) mapped to catalog names, featurised like cards.
    # Every npz array is read ONCE: an NpzFile re-reads an array from the archive on every subscript.
    eog = dict(np.load(a.eog))
    vocab = [str(v) for v in eog["vocab"]]
    cat = json.loads(a.catalog.read_text(encoding="utf-8"))
    proper = {it["name"].strip('"').lower(): it["name"].strip('"') for it in cat if isinstance(it, dict) and "name" in it}
    vnames = [proper.get(v, v) for v in vocab]
    vt = MulliganCardTable(vnames, a.catalog, a.embed)
    vfeat = np.concatenate([vt.embed, vt.struct], axis=1).astype(np.float32)
    vfeat = torch.from_numpy(np.concatenate([vfeat, np.zeros((1, vfeat.shape[1]), np.float32)])).to(dev)
    PAD = len(vnames)
    est_val = eog["est_val"].astype(np.float32)
    est_idx = np.where(est_val > 0, eog["est_idx"].astype(np.int64), PAD)
    seen_idx, seen_val = eog["seen_idx"].astype(np.int64), eog["seen_val"]
    rev = np.zeros_like(est_val)
    for j in range(seen_idx.shape[1]):                      # revealed: the card is among the row's public cards
        rev = np.maximum(rev, ((est_idx == seen_idx[:, j:j + 1]) & (seen_val[:, j:j + 1] > 0)).astype(np.float32))
    e_idx, e_val, e_rev = (torch.from_numpy(x).to(dev) for x in (est_idx, est_val, rev))

    # each hand's estimate row: the same opponent list, seen from a game this hand's deck did not play (vectorised:
    # rows grouped by opponent list, a random row per hand, redrawn where it is the hand's own deck)
    names = np.unique(np.concatenate([eog["my_deck"], eog["opp_deck"], deck_name, opp_deck]).astype(str))
    code = lambda x: np.searchsorted(names, np.asarray(x).astype(str))
    e_my, e_opp, h_deck, h_opp = code(eog["my_deck"]), code(eog["opp_deck"]), code(deck_name), code(opp_deck)
    order = np.argsort(e_opp, kind="stable")
    so = e_opp[order]
    start = np.searchsorted(so, np.arange(len(names)), side="left")
    count = np.searchsorted(so, np.arange(len(names)), side="right") - start
    target = h_opp.copy()
    if a.control:
        lists = np.flatnonzero(count > 0)
        target = lists[rng.integers(len(lists), size=len(target))]
        same = target == h_opp
        while same.any():
            target[same] = lists[rng.integers(len(lists), size=int(same.sum()))]
            same = target == h_opp
    n_t = count[target]
    pick = np.full(len(corpus), -1, np.int64)
    for _ in range(8):
        todo = (pick < 0) & (n_t > 0)
        if not todo.any():
            break
        r = order[start[target[todo]] + (rng.random(int(todo.sum())) * n_t[todo]).astype(np.int64)]
        ok = e_my[r] != h_deck[todo]
        idx = np.flatnonzero(todo)
        pick[idx[ok]] = r[ok]
    left = (pick < 0) & (n_t > 0)                          # only own-deck games against that list: take one anyway
    if left.any():
        pick[left] = order[start[target[left]] + (rng.random(int(left.sum())) * n_t[left]).astype(np.int64)]
    have = pick >= 0
    print(f"{have.sum():,} of {len(corpus):,} hands have an estimate of their opponent's list "
          f"({'CONTROL: a random other list' if a.control else 'the real opponent'})", flush=True)
    train_idx, val_idx = train_idx[have[train_idx]], val_idx[have[val_idx]]
    pick_t = torch.from_numpy(pick).to(dev)

    kw = dict(embed_dim=ck["embed_dim"], struct_dim=ck["struct_dim"], n_deck_scalars=ck["n_deck_scalars"],
              n_scalars=ck["n_scalars"], n_query_scalars=ck.get("n_query_scalars", 0))
    net = MulliganNetOpp(**kw).to(dev)
    net.load_state_dict(ck["model_state_dict"], strict=False)

    def opp_args(idx):
        r = pick_t[torch.as_tensor(idx, device=dev)]
        return dict(opp_feats=vfeat[e_idx[r]], opp_w=e_val[r], opp_rev=e_rev[r])

    crit = nn.BCEWithLogitsLoss(reduction="none")

    @torch.no_grad()
    def val_loss():
        net.eval()
        fmt = b.format_vectors(net)
        tot, n = 0.0, 0
        for s in range(0, len(val_idx), 4096):
            ix = val_idx[s:s + 4096]
            *inputs, y, _w = b.batch(ix, fmt)
            tot += float(nn.functional.binary_cross_entropy_with_logits(net(*inputs, **opp_args(ix)), y,
                                                                        reduction="sum"))
            n += len(ix)
        return tot / n

    v0 = val_loss()
    print(f"head 1 (init) on these {len(val_idx):,} validation hands: log-loss {v0:.5f}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    best = v0
    for ep in range(a.epochs):
        net.train()
        rng.shuffle(train_idx)
        t0 = time.time()
        for s in range(0, len(train_idx) - a.batch_size + 1, a.batch_size):
            ix = train_idx[s:s + a.batch_size]
            fmt = b.format_vectors(net)
            *inputs, y, w = b.batch(ix, fmt)
            loss = (crit(net(*inputs, **opp_args(ix)), y) * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val_loss()
        flag = ""
        if v < best:
            best = v
            flag = "  (best; saved)"
            torch.save({**ck, "model_state_dict": net.state_dict(), "val_loss": v, "opp_heads": net.opp_heads,
                        "kind": "MulliganNetOpp", "control": a.control}, a.out)
        print(f"epoch {ep + 1}/{a.epochs}: validation log-loss {v:.5f} (head 1 {v0:.5f}, {v - v0:+.5f})"
              f"  {time.time() - t0:.0f}s{flag}", flush=True)
    print(f"best {best:.5f} vs head 1 {v0:.5f}: {best - v0:+.5f} nats per hand", flush=True)


if __name__ == "__main__":
    sys.exit(main())
