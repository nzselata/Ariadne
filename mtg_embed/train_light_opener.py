"""Corpus-regularized rate-into-embedding training -- the principled fix for the opener-only overfit.

Fine-tuning the light encoder on opener->win ALONE overfits (the frozen encoder beats any unfrozen
variant): the causal openers are too thin to reshape a text encoder.
Fix: train the SAME encoder on three tasks at once, so the big corpus regularizes while the causal
opener signal shapes the embedding:
  - PRIMARY (causal rate): opener attention-pool -> P(win) BCE  [trains encoder + pool]
  - REGULARIZER: contrastive co-play over decks (core limited + CUBE)  [keeps "similar cards cluster"]
  - REGULARIZER: pick-vs-pass listwise rate over draft packs (core + CUBE)  [dense card-quality prior]

Cube co-occurrence + pick/pass (tools/collect_cube_picks.py) cover exactly the cube cards the opener
data is about, so they anchor those cards' embeddings instead of letting them memorize cube text.

Metric: held-out opener val AUC, compared against the frozen-encoder baseline. Saves the
encoder in the same format as train_light (gen_embedding_matrix --light regenerates the matrix).

    python -m mtg_embed.train_light_opener \
        --limited-decks data/deckbuild/*_limited_deckbuild.jsonl data/deckbuild/cube_picks/cube_decks.jsonl \
        --pick-data data/deckbuild/*_draft_trajectories.jsonl data/deckbuild/cube_picks/cube_draft_trajectories.jsonl \
        --opener-data data/deckbuild/cube_opener/obs.jsonl --out-dir checkpoints/light_opener
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.model import RateHead, deck_labeled_loss
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_functional import (MixedDeckStream, build_name_to_oracle,
                                        load_limited_decks, load_pick_data)
from mtg_embed.train_light import contrastive_step, pickpass_step
from mtg_embed.train_opener_attn import OpenerValueNet

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limited-decks", type=Path, nargs="+", required=True)
    ap.add_argument("--pick-data", type=Path, nargs="+", required=True)
    ap.add_argument("--opener-data", type=Path, default=ROOT / "data/deckbuild/cube_opener/obs.jsonl")
    ap.add_argument("--constructed", type=Path, default=ROOT / "Decklists.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--index-cache", type=Path, default=ROOT / "data" / "deck_offsets.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "light_opener")
    ap.add_argument("--init-from", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt",
                    help="warm-start encoder from the existing contrastive/pickpass checkpoint")
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--pool-dim", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cards-per-deck", type=int, default=4)
    ap.add_argument("--limited-frac", type=float, default=0.5)
    ap.add_argument("--pick-batch", type=int, default=48)
    ap.add_argument("--opener-batch", type=int, default=256)
    ap.add_argument("--max-picks", type=int, default=1_000_000)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--contrastive-weight", type=float, default=1.0)
    ap.add_argument("--opener-weight", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rate-lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    features = CardFeatureTable(args.catalog)
    name_to_oracle = build_name_to_oracle(args.catalog, features)
    cat = json.load(open(args.catalog, encoding="utf-8"))
    catalog = {c["name"]: c for c in cat}
    tokenizer = MtgTokenizer.build([oracle_text_only(c.get("segment", "")) for c in cat])
    print(f"tokenizer vocab: {tokenizer.vocab_size}", flush=True)

    # --- corpus (regularizers) ---
    limited = load_limited_decks(args.limited_decks, name_to_oracle)
    stream = MixedDeckStream(limited, args.constructed, args.index_cache,
                             args.limited_frac, args.cards_per_deck, seed=args.seed)
    pick_data = load_pick_data(args.pick_data, name_to_oracle, args.max_picks)
    print(f"{len(limited)} limited decks, {len(stream.offsets)} constructed, {len(pick_data)} picks", flush=True)

    # --- opener data (causal rate target) ---
    rows = [json.loads(l) for l in args.opener_data.open(encoding="utf-8") if json.loads(l).get("opener")]
    cubes = sorted({r["cube_idx"] for r in rows}); cube_ix = {c: i for i, c in enumerate(cubes)}
    onames = sorted({nm for r in rows for nm in r["opener"]}); name_ix = {nm: i for i, nm in enumerate(onames)}
    o_ids = tokenizer.batch([oracle_text_only(catalog.get(nm, {}).get("segment", "")) for nm in onames],
                            args.max_len, device)                                  # (C, L) re-encoded each step
    o_feat = torch.tensor(np.stack([features.vector(nm) for nm in onames]), dtype=torch.float32, device=device)
    maxN = max(len(r["opener"]) for r in rows)
    oidx = np.zeros((len(rows), maxN), np.int64); ovalid = np.zeros((len(rows), maxN), bool)
    for i, r in enumerate(rows):
        for j, nm in enumerate(r["opener"]):
            oidx[i, j] = name_ix[nm]; ovalid[i, j] = True
    oidx = torch.from_numpy(oidx); ovalid = torch.from_numpy(ovalid)
    o_onp = torch.tensor([[r.get("on_play") or 0] for r in rows], dtype=torch.float32)
    o_hs = torch.tensor([[r.get("hand_size", 7) - 7] for r in rows], dtype=torch.float32)
    o_cube = torch.tensor([cube_ix[r["cube_idx"]] for r in rows], dtype=torch.long)
    o_y = torch.tensor([r["won"] for r in rows], dtype=torch.float32)
    vrng = random.Random(7); order = list(range(len(rows))); vrng.shuffle(order)
    nval = int(len(order) * args.val_fraction)
    val_i = torch.tensor(order[:nval]); tr_i = torch.tensor(order[nval:])
    print(f"opener: {len(rows)} obs ({len(onames)} cards), {len(tr_i)} train / {len(val_i)} val "
          f"(val base {o_y[val_i].mean():.3f})", flush=True)

    # --- models ---
    encoder = LightCardEncoder(tokenizer.vocab_size, embedding_dim=args.embedding_dim,
                               d_model=args.d_model, n_layers=args.n_layers, max_len=args.max_len).to(device)
    if args.init_from and args.init_from.exists():
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder_state_dict"]); print(f"warm-started encoder from {args.init_from}", flush=True)
    rate_head = RateHead(args.embedding_dim, feature_dim=STRUCTURED_DIM).to(device)
    opener_net = OpenerValueNet(args.embedding_dim, STRUCTURED_DIM, len(cubes), d_model=args.pool_dim).to(device)
    print(f"encoder {sum(p.numel() for p in encoder.parameters())/1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": args.lr},
        {"params": rate_head.parameters(), "lr": args.rate_lr},
        {"params": opener_net.parameters(), "lr": args.rate_lr},
    ], weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    pick_rng = random.Random(args.seed + 1)
    grng = torch.Generator().manual_seed(0)

    def opener_forward(bi, emb_all):
        e = emb_all[oidx[bi].to(device)]; fe = o_feat[oidx[bi].to(device)]
        return opener_net(e, fe, ovalid[bi].to(device), o_onp[bi].to(device), o_hs[bi].to(device),
                          o_cube[bi].to(device))

    @torch.no_grad()
    def opener_val_auc():
        encoder.eval(); opener_net.eval()
        emb_all = F.normalize(encoder(o_ids), dim=-1)
        p = torch.sigmoid(opener_forward(val_i, emb_all)); yv = o_y[val_i].to(device)
        o = torch.argsort(p); ranks = torch.empty_like(o, dtype=torch.float)
        ranks[o] = torch.arange(len(p), device=device).float()
        npos = yv.sum().item(); nneg = len(yv) - npos
        auc = ((ranks[yv == 1].sum() - npos*(npos-1)/2) / (npos*nneg)).item() if npos and nneg else float("nan")
        encoder.train(); opener_net.train()
        return auc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out_dir / "tokenizer.json")
    run_c = run_r = run_o = 0.0; t0 = time.time(); best_auc = 0.0
    encoder.train(); rate_head.train(); opener_net.train()
    for step in range(1, args.max_steps + 1):
        c_loss = contrastive_step(encoder, tokenizer, stream, args.batch_size, args.max_len,
                                  args.temperature, device)
        batch_picks = [pick_data[pick_rng.randrange(len(pick_data))] for _ in range(args.pick_batch)]
        r_loss = pickpass_step(encoder, tokenizer, rate_head, batch_picks, name_to_oracle, args.max_len, device)
        emb_all = F.normalize(encoder(o_ids), dim=-1)                       # re-encode opener cards (grad)
        bi = tr_i[torch.randint(len(tr_i), (args.opener_batch,), generator=grng)]
        o_loss = F.binary_cross_entropy_with_logits(opener_forward(bi, emb_all), o_y[bi].to(device))
        loss = args.contrastive_weight * c_loss + args.rate_weight * r_loss + args.opener_weight * o_loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step(); sched.step()

        run_c += c_loss.item(); run_r += r_loss.item(); run_o += o_loss.item()
        if step % args.log_every == 0:
            sps = args.log_every / (time.time() - t0)
            print(f"step {step:5d}  contrastive={run_c/args.log_every:.3f}  pickpass={run_r/args.log_every:.3f}  "
                  f"opener_bce={run_o/args.log_every:.3f}  {sps:.1f} it/s", flush=True)
            run_c = run_r = run_o = 0.0; t0 = time.time()
        if step % args.eval_every == 0 or step == args.max_steps:
            auc = opener_val_auc()
            mark = ""
            if auc > best_auc:
                best_auc = auc; mark = " *best*"
                torch.save({"step": step, "encoder_state_dict": encoder.state_dict(),
                            "rate_head_state_dict": rate_head.state_dict(),
                            "opener_net_state_dict": opener_net.state_dict(),
                            "vocab": tokenizer.vocab, "embedding_dim": args.embedding_dim,
                            "d_model": args.d_model, "n_layers": args.n_layers, "max_len": args.max_len,
                            "light": True, "args": vars(args)}, args.out_dir / "checkpoint-latest.pt")
            print(f"  step {step}: opener val AUC={auc:.4f}  (compare to the frozen-encoder baseline){mark}", flush=True)
    print(f"done. best opener val AUC {best_auc:.4f}", flush=True)


if __name__ == "__main__":
    main()
