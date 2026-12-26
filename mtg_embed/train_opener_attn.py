"""Attention-pooled opener-value model -- the payoff stage.

Learns P(win | opening hand) by attention-pooling the opener's cards, each represented as
[light text-embedding ++ structured features], plus play/draw and per-cube (format-difficulty)
terms. Because opener membership is randomized by the shuffle, this is a CAUSAL model of card value
that (unlike the linear feature fit) can capture PER-CARD and curve/composition signal -- attention
pooling (not sum) so a good curve / early-play-plus-payoff opener is distinguishable from a clump.

The light encoder is FROZEN by default (9k observations is thin for fine-tuning it; validate the
pooled head first, then --unfreeze-encoder gently). Per-card value is read out afterward as a
card's marginal contribution to P(win) averaged over sampled real openers.

Usage:
    python -m mtg_embed.train_opener_attn --obs data/deckbuild/cube_opener/obs.jsonl \
        --light checkpoints/light/checkpoint-latest.pt --out checkpoints/opener_attn.pt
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
from mtg_deckbuild.net import SetPool
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only


class OpenerValueNet(nn.Module):
    def __init__(self, card_dim, feat_dim, n_cubes, d_model=64, n_heads=4, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(card_dim + feat_dim, d_model), nn.LayerNorm(d_model),
                                  nn.GELU(), nn.Dropout(dropout))
        self.pool = SetPool(d_model, n_heads)
        self.cube_emb = nn.Embedding(n_cubes, 8)
        # scalar covariates: on_play, hand_size (mulligan depth). Keeping sub-7 hands and controlling
        # for size avoids tossing ~half the games (mulligans lose more for a structural reason).
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model + 2 + 8, d_model),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, embs, feats, valid, on_play, hand_size, cube_idx):
        tok = self.proj(torch.cat([embs, feats], dim=-1))     # (B, N, d)
        ctx = self.pool(tok, valid)                            # (B, d)
        x = torch.cat([ctx, on_play, hand_size, self.cube_emb(cube_idx)], dim=-1)
        return self.head(x).squeeze(-1)                        # (B,) win logit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_opener/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints/opener_attn.pt")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--unfreeze-encoder", action="store_true",
                    help="fine-tune the light encoder so win-rate flows into the text embedding")
    ap.add_argument("--encoder-lr", type=float, default=1e-4)
    ap.add_argument("--anchor-weight", type=float, default=1.0,
                    help="pull fine-tuned embeddings toward their frozen contrastive init (1-cosine)")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--card-field", default="opener", help="obs key holding the card set (opener | drawn)")
    ap.add_argument("--depth-field", default="hand_size",
                    help="obs key for the size/depth covariate; 'hand_size' is centered at 7, else z-scored")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}

    cf = args.card_field
    rows = [json.loads(l) for l in args.obs.open(encoding="utf-8")]
    rows = [r for r in rows if r.get(cf)]                  # keep mulligans; size/depth is a covariate
    cubes = sorted({r["cube_idx"] for r in rows})
    cube_ix = {c: i for i, c in enumerate(cubes)}
    import numpy as _np
    depth_raw = _np.array([r.get(args.depth_field, 7) for r in rows], dtype=float)
    print(f"{len(rows)} observations, {len(cubes)} cubes; card-field='{cf}' depth='{args.depth_field}' "
          f"(mean {depth_raw.mean():.1f}, range {depth_raw.min():.0f}-{depth_raw.max():.0f})", flush=True)

    # distinct cards -> cached light embedding + feature vector
    names = sorted({nm for r in rows for nm in r[cf]})
    name_ix = {nm: i for i, nm in enumerate(names)}
    ckpt = torch.load(args.light, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(ckpt)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ckpt["embedding_dim"], d_model=ckpt["d_model"],
                           n_layers=ckpt["n_layers"], max_len=ckpt["max_len"]).to(device)
    enc.load_state_dict(ckpt["encoder_state_dict"])
    oracles = [oracle_text_only(catalog.get(nm, {}).get("segment", "")) for nm in names]
    all_ids = tok.batch(oracles, ckpt["max_len"], device)            # (C, L) -- fixed, re-encoded each step

    def encode_all():
        return F.normalize(enc(all_ids), dim=-1)                     # (C, emb_dim), differentiable

    enc.eval()
    with torch.no_grad():
        emb_cache = encode_all()                                     # frozen init
    emb_init = emb_cache.clone()                                     # anchor target
    feat_cache = torch.tensor(np.stack([feats.vector(nm) for nm in names]),
                              dtype=torch.float32, device=device)     # (C, 34)
    card_dim = emb_cache.shape[1]
    slots = sum(len(r[cf]) for r in rows)
    print(f"{len(names)} distinct cards cached ({slots} card-slots, ~{slots/len(names):.0f}/card)", flush=True)

    # vectorize observations: padded (N,maxN) card indices + valid mask, on_play, depth, cube, y
    maxN = max(len(r[cf]) for r in rows)
    idx = np.zeros((len(rows), maxN), dtype=np.int64)
    valid = np.zeros((len(rows), maxN), dtype=bool)
    for i, r in enumerate(rows):
        for j, nm in enumerate(r[cf]):
            idx[i, j] = name_ix[nm]; valid[i, j] = True
    idx = torch.from_numpy(idx); valid = torch.from_numpy(valid)
    on_play = torch.tensor([[r.get("on_play") or 0] for r in rows], dtype=torch.float32)
    # depth covariate: hand_size centered at 7 (opener); anything else z-scored (e.g. n_drawn for ever-drawn)
    if args.depth_field == "hand_size":
        depth = (depth_raw - 7.0)
    else:
        depth = (depth_raw - depth_raw.mean()) / (depth_raw.std() + 1e-9)
    hand_size = torch.tensor(depth.reshape(-1, 1), dtype=torch.float32)
    cube_idx = torch.tensor([cube_ix[r["cube_idx"]] for r in rows], dtype=torch.long)
    y = torch.tensor([r["won"] for r in rows], dtype=torch.float32)

    rng = random.Random(42)
    order = list(range(len(rows))); rng.shuffle(order)
    n_val = int(len(order) * args.val_fraction)
    val_i = torch.tensor(order[:n_val]); tr_i = torch.tensor(order[n_val:])
    base = y[val_i].mean().item()
    print(f"split: {len(tr_i)} train / {len(val_i)} val (val base win rate {base:.3f})", flush=True)

    net = OpenerValueNet(card_dim, STRUCTURED_DIM, len(cubes), d_model=args.d_model, dropout=args.dropout).to(device)
    groups = [{"params": net.parameters(), "lr": args.lr}]
    if args.unfreeze_encoder:
        groups.append({"params": enc.parameters(), "lr": args.encoder_lr})
        print(f"encoder UNFROZEN (lr {args.encoder_lr}, cosine anchor {args.anchor_weight})", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    grng = torch.Generator().manual_seed(0)

    def batch_forward(bi, emb):
        e = emb[idx[bi].to(device)]                # (B, N, card_dim)
        fe = feat_cache[idx[bi].to(device)]        # (B, N, 34)
        return net(e, fe, valid[bi].to(device), on_play[bi].to(device), hand_size[bi].to(device),
                   cube_idx[bi].to(device))

    def val_metrics():
        net.eval(); enc.eval()
        with torch.no_grad():
            emb = encode_all() if args.unfreeze_encoder else emb_cache
            logit = batch_forward(val_i, emb)
            p = torch.sigmoid(logit)
            yv = y[val_i].to(device)
            bce = F.binary_cross_entropy(p, yv).item()
            acc = ((p > 0.5).float() == yv).float().mean().item()
            # AUC (rank-based)
            order2 = torch.argsort(p)
            ranks = torch.empty_like(order2, dtype=torch.float); ranks[order2] = torch.arange(len(p), device=device).float()
            npos = yv.sum().item(); nneg = len(yv) - npos
            auc = ((ranks[yv == 1].sum() - npos*(npos-1)/2) / (npos*nneg)).item() if npos and nneg else float("nan")
        net.train()
        if args.unfreeze_encoder:
            enc.train()
        return bce, acc, auc

    best_auc = 0.0
    for step in range(1, args.steps + 1):
        bi = tr_i[torch.randint(len(tr_i), (args.batch,), generator=grng)]
        if args.unfreeze_encoder:
            emb = encode_all()
            anchor = (1.0 - (emb * emb_init).sum(-1)).mean()   # 1 - cosine to frozen init
        else:
            emb, anchor = emb_cache, torch.zeros((), device=device)
        logit = batch_forward(bi, emb)
        loss = F.binary_cross_entropy_with_logits(logit, y[bi].to(device)) + args.anchor_weight * anchor
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0 or step == args.steps:
            bce, acc, auc = val_metrics()
            mark = ""
            if auc > best_auc:
                best_auc = auc
                payload = {"model_state_dict": net.state_dict(), "cubes": cubes, "d_model": args.d_model,
                           "card_dim": card_dim, "card_field": cf, "depth_field": args.depth_field}
                if args.unfreeze_encoder:
                    payload.update({"encoder_state_dict": enc.state_dict(), "vocab": ckpt["vocab"],
                                    "embedding_dim": ckpt["embedding_dim"], "d_model_enc": ckpt["d_model"],
                                    "n_layers": ckpt["n_layers"], "max_len": ckpt["max_len"], "light": True})
                torch.save(payload, args.out)
                mark = " *best*"
            anc = f"  anchor={anchor.item():.4f}" if args.unfreeze_encoder else ""
            print(f"step {step:5d}  train_bce={loss.item():.4f}{anc}  |  val_bce={bce:.4f}  acc={acc:.3f}  AUC={auc:.4f}{mark}", flush=True)

    print(f"\nbest val AUC {best_auc:.4f}  (0.5 = chance; opener alone can't fully predict a game)", flush=True)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
