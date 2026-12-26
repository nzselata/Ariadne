"""Ordered both-players draw-sequence matchup model -- P(seat 0 wins | both players' draws, in order).

Why this over the single-player opener/ever-drawn pools: half of any outcome is what the OPPONENT
drew. Modelling one side averages that into noise, which is the likely ceiling on opener-value's
AUC (it cannot see why it lost to their bomb). Feeding BOTH seats' draws lets the model explain
those games and estimate a card's value CONTROLLING for the opposition.

Why ORDER: the collector records draws in true draw order, so tempo is available -- removal drawn
before vs after their threat is a different game. Each event is a token
    [card_embedding ++ structured_features ++ side_flag ++ opening-hand marker ++ normalized position]
in a single interleaved stream (seat 0 and seat 1 events tagged by side), so a transformer can model
the race between the two sequences rather than two independent bags.

Interleaving: both seats' openers first (marked), then in-game draws alternated in turn order
(on-the-play seat draws first each round), which reconstructs the real temporal sequence.

Trained with BCE on the paired rows from tools/collect_ever_drawn.py. Symmetry: seat labels are
arbitrary, so each game is also fed side-swapped (label flipped) -- the model must be antisymmetric,
which doubles data and kills seat bias.

    python -m mtg_embed.train_matchup_seq --obs data/deckbuild/cube_everdrawn/obs.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only

# per-event extras appended to [card_emb ++ features]: side flag, is-opener flag, normalized position
EXTRA_DIM = 3


class MatchupSeqNet(nn.Module):
    """Transformer over the interleaved draw stream -> P(side-0 wins).

    A learned CLS token pools the sequence (attention decides which draws mattered), then the head
    adds the per-side scalars (opening hand sizes, on_play) and a cube/format embedding.
    """

    def __init__(self, card_dim, feat_dim, n_cubes, d_model=96, n_heads=4, n_layers=2, dropout=0.2, max_len=96):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(card_dim + feat_dim + EXTRA_DIM, d_model),
                                  nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model)); nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.cube_emb = nn.Embedding(n_cubes, 8)
        # scalars: hand_size(side0,side1) centered at 7, on_play(side0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model + 3 + 8, d_model), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.max_len = max_len

    def forward(self, embs, feats, extras, pad_mask, scalars, cube_idx):
        tok = self.proj(torch.cat([embs, feats, extras], dim=-1))          # (B, L, d)
        B = tok.shape[0]
        tok = torch.cat([self.cls.expand(B, -1, -1), tok], dim=1)          # prepend CLS
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tok.device), pad_mask], dim=1)
        h = self.enc(tok, src_key_padding_mask=mask)[:, 0]                 # CLS output
        x = torch.cat([h, scalars, self.cube_emb(cube_idx)], dim=-1)
        return self.head(x).squeeze(-1)                                     # logit P(side 0 wins)


def build_stream(seats, on_play_seat, order):
    """Interleave both seats into one ordered event list.

    order: (a, b) = which raw seat plays the role of side 0 / side 1 (for the symmetry swap).
    Returns [(card_name, side, is_opener)] -- both openers first (marked), then in-game draws
    alternated with the on-the-play side drawing first each round.
    """
    ev = []
    for side, s in enumerate(order):
        for nm in seats[s]["opener"]:
            ev.append((nm, side, 1))
    draws = [list(seats[s].get("draws") or []) for s in order]
    first = 0 if order[0] == on_play_seat else 1          # on-the-play side draws first each round
    i = [0, 0]
    while i[0] < len(draws[0]) or i[1] < len(draws[1]):
        for side in (first, 1 - first):
            if i[side] < len(draws[side]):
                ev.append((draws[side][i[side]], side, 0))
                i[side] += 1
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints/matchup_seq.pt")
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--max-events", type=int, default=96, help="truncate the stream to the first N events")
    ap.add_argument("--weight-decay", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}
    games = [json.loads(l) for l in args.obs.open(encoding="utf-8")]
    games = [g for g in games if len(g.get("seats", [])) == 2]
    cubes = sorted({g["cube_idx"] for g in games}); cube_ix = {c: i for i, c in enumerate(cubes)}
    print(f"{len(games)} paired games, {len(cubes)} cubes", flush=True)

    names = sorted({nm for g in games for s in g["seats"] for nm in (list(s["opener"]) + list(s.get("draws") or []))})
    name_ix = {nm: i for i, nm in enumerate(names)}
    ck = torch.load(args.light, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(ck)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ck["embedding_dim"], d_model=ck["d_model"],
                           n_layers=ck["n_layers"], max_len=ck["max_len"]).to(device)
    enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
    with torch.no_grad():
        emb_cache = F.normalize(enc(tok.batch(
            [oracle_text_only(catalog.get(nm, {}).get("segment", "")) for nm in names],
            ck["max_len"], device)), dim=-1)
    feat_cache = torch.tensor(np.stack([feats.vector(nm) for nm in names]), dtype=torch.float32, device=device)
    card_dim = emb_cache.shape[1]
    print(f"{len(names)} distinct cards cached", flush=True)

    # vectorize: each game yields TWO samples (identity + side-swapped, label flipped) for antisymmetry
    L = args.max_events
    idx = np.zeros((2 * len(games), L), np.int64)
    ex = np.zeros((2 * len(games), L, EXTRA_DIM), np.float32)
    pad = np.ones((2 * len(games), L), bool)
    sca = np.zeros((2 * len(games), 3), np.float32)
    cub = np.zeros(2 * len(games), np.int64)
    y = np.zeros(2 * len(games), np.float32)
    for gi, g in enumerate(games):
        seats = {s["seat"]: s for s in g["seats"]}
        on_play_seat = 0 if seats[0].get("on_play") else 1
        for k, order in enumerate([(0, 1), (1, 0)]):
            r = 2 * gi + k
            stream = build_stream(seats, on_play_seat, order)[:L]
            for j, (nm, side, is_open) in enumerate(stream):
                idx[r, j] = name_ix[nm]
                ex[r, j] = (1.0 if side == 0 else -1.0, float(is_open), j / max(L - 1, 1))
                pad[r, j] = False
            a, b = order
            sca[r] = (seats[a]["hand_size"] - 7, seats[b]["hand_size"] - 7, float(seats[a].get("on_play") or 0))
            cub[r] = cube_ix[g["cube_idx"]]
            y[r] = 1.0 if g["winner"] == a else 0.0
    idx_t = torch.from_numpy(idx); ex_t = torch.from_numpy(ex); pad_t = torch.from_numpy(pad)
    sca_t = torch.from_numpy(sca); cub_t = torch.from_numpy(cub); y_t = torch.from_numpy(y)
    print(f"{2*len(games)} samples (side-swap augmented); mean stream length "
          f"{(~pad).sum(1).mean():.1f} events", flush=True)

    # split BY GAME (both augmentations of a game stay on the same side of the split -- no leakage)
    rng = random.Random(42); gorder = list(range(len(games))); rng.shuffle(gorder)
    nval = int(len(gorder) * args.val_fraction)
    vg, tg = set(gorder[:nval]), gorder[nval:]
    val_i = torch.tensor([2 * g + k for g in sorted(vg) for k in (0, 1)])
    tr_i = torch.tensor([2 * g + k for g in tg for k in (0, 1)])
    print(f"split: {len(tr_i)} train / {len(val_i)} val samples ({len(tg)}/{len(vg)} games)", flush=True)

    net = MatchupSeqNet(card_dim, STRUCTURED_DIM, len(cubes), d_model=args.d_model,
                        n_layers=args.n_layers, dropout=args.dropout, max_len=L).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grng = torch.Generator().manual_seed(0)

    def fwd(bi):
        ii = idx_t[bi].to(device)
        return net(emb_cache[ii], feat_cache[ii], ex_t[bi].to(device), pad_t[bi].to(device),
                   sca_t[bi].to(device), cub_t[bi].to(device))

    def val_metrics():
        net.eval()
        with torch.no_grad():
            ps, ys = [], []
            for i in range(0, len(val_i), 256):
                b = val_i[i:i + 256]
                ps.append(torch.sigmoid(fwd(b))); ys.append(y_t[b].to(device))
            p = torch.cat(ps); yv = torch.cat(ys)
            bce = F.binary_cross_entropy(p, yv).item()
            acc = ((p > 0.5).float() == yv).float().mean().item()
            o = torch.argsort(p); ranks = torch.empty_like(o, dtype=torch.float)
            ranks[o] = torch.arange(len(p), device=device).float()
            npos = yv.sum().item(); nneg = len(yv) - npos
            auc = ((ranks[yv == 1].sum() - npos * (npos - 1) / 2) / (npos * nneg)).item() if npos and nneg else float("nan")
        net.train()
        return bce, acc, auc

    best = 0.0
    for step in range(1, args.steps + 1):
        b = tr_i[torch.randint(len(tr_i), (args.batch,), generator=grng)]
        loss = F.binary_cross_entropy_with_logits(fwd(b), y_t[b].to(device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            bce, acc, auc = val_metrics()
            mark = ""
            if auc > best:
                best = auc; mark = " *best*"
                torch.save({"model_state_dict": net.state_dict(), "cubes": cubes, "d_model": args.d_model,
                            "n_layers": args.n_layers, "card_dim": card_dim, "max_events": L}, args.out)
            print(f"step {step:5d}  train_bce={loss.item():.4f}  |  val_bce={bce:.4f}  acc={acc:.3f}  "
                  f"AUC={auc:.4f}{mark}", flush=True)
    print(f"\nbest val AUC {best:.4f}  (single-player opener baseline 0.72)", flush=True)


if __name__ == "__main__":
    main()
