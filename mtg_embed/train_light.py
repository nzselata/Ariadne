"""Train the light MTG-native card encoder end-to-end, MULTI-TASK, with the encoder UNFROZEN so
the rate signal flows all the way back into the text embedding.

Two losses, both backprop into the light encoder (light enough to keep in the loop, unlike
DistilBERT):
  - PRIMARY: pick-vs-pass listwise rate (dense: ~1M draft picks, each a ranking of chosen>passed
    over a pack). rate = f(text_embedding, structured_features); the gradient shapes the text
    embedding toward value. This is the signal that cleanly learned the cost axis before.
  - SECONDARY: contrastive co-play (cards in the same decklist are mutual positives), on the
    L2-normalized text embedding only -- keeps the "similar cards cluster" geometry that helps
    pointer-scoring, which pure rate training would lose.

Reuses train_functional's corpus loaders (limited + constructed decks for contrastive; oracle draft
trajectories for pick-vs-pass). Saves the encoder state + tokenizer vocab + rate head; the embedding
matrix is regenerated from these with mtg_embed/gen_embedding_matrix.py (--light).

Usage:
    python -m mtg_embed.train_light --limited-decks ... --pick-data ... --out-dir checkpoints/light
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parent.parent


def encode(encoder, tokenizer, texts, max_len, device):
    return encoder(tokenizer.batch(texts, max_len, device))


def contrastive_step(encoder, tokenizer, stream, batch_size, max_len, temperature, device):
    decks = [stream.next_deck() for _ in range(batch_size)]
    decks = [d for d in decks if d[0]]
    texts, deck_ids = [], []
    for i, (cards, _) in enumerate(decks):
        for oracle, _feat in cards:
            texts.append(oracle)  # "" -> VANILLA token
            deck_ids.append(i)
    emb = F.normalize(encode(encoder, tokenizer, texts, max_len, device), dim=-1)
    return deck_labeled_loss(emb, torch.tensor(deck_ids, device=device), temperature=temperature)


def pickpass_step(encoder, tokenizer, rate_head, pick_batch, name_to_oracle, max_len, device):
    uniq: dict[str, int] = {}
    for names, _ in pick_batch:
        for nm in names:
            if nm not in uniq:
                uniq[nm] = len(uniq)
    texts = [None] * len(uniq)
    feats = [None] * len(uniq)
    for nm, i in uniq.items():
        oracle, feat = name_to_oracle[nm]
        texts[i] = oracle
        feats[i] = feat
    emb = encode(encoder, tokenizer, texts, max_len, device)
    scores = rate_head.score(emb, torch.tensor(np.stack(feats), dtype=torch.float32, device=device))
    P = len(pick_batch)
    max_pack = max(len(names) for names, _ in pick_batch)
    idx = np.zeros((P, max_pack), dtype=np.int64)
    valid = np.zeros((P, max_pack), dtype=bool)
    tgt = np.zeros(P, dtype=np.int64)
    for i, (names, ch) in enumerate(pick_batch):
        for j, nm in enumerate(names):
            idx[i, j] = uniq[nm]
            valid[i, j] = True
        tgt[i] = ch
    logits = scores[torch.from_numpy(idx).to(device)].masked_fill(
        ~torch.from_numpy(valid).to(device), -1e4)
    return F.cross_entropy(logits, torch.from_numpy(tgt).to(device))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limited-decks", type=Path, nargs="+", required=True)
    ap.add_argument("--pick-data", type=Path, nargs="+", required=True)
    ap.add_argument("--constructed", type=Path, default=ROOT / "Decklists.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--index-cache", type=Path, default=ROOT / "data" / "deck_offsets.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "light")
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cards-per-deck", type=int, default=4)
    ap.add_argument("--limited-frac", type=float, default=0.5)
    ap.add_argument("--pick-batch", type=int, default=48)
    ap.add_argument("--max-picks", type=int, default=300_000)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rate-lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    features = CardFeatureTable(args.catalog)
    name_to_oracle = build_name_to_oracle(args.catalog, features)

    # tokenizer vocab from every card's oracle text
    import json
    cat = json.load(open(args.catalog, encoding="utf-8"))
    tokenizer = MtgTokenizer.build([oracle_text_only(c.get("segment", "")) for c in cat])
    print(f"tokenizer vocab: {tokenizer.vocab_size}", flush=True)

    limited = load_limited_decks(args.limited_decks, name_to_oracle)
    stream = MixedDeckStream(limited, args.constructed, args.index_cache,
                             args.limited_frac, args.cards_per_deck, seed=args.seed)
    pick_data = load_pick_data(args.pick_data, name_to_oracle, args.max_picks)
    print(f"{len(limited)} limited decks, {len(stream.offsets)} constructed, {len(pick_data)} picks", flush=True)

    encoder = LightCardEncoder(tokenizer.vocab_size, embedding_dim=args.embedding_dim,
                               d_model=args.d_model, n_layers=args.n_layers, max_len=args.max_len).to(device)
    rate_head = RateHead(args.embedding_dim, feature_dim=STRUCTURED_DIM).to(device)
    print(f"encoder params: {sum(p.numel() for p in encoder.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": args.lr},
        {"params": rate_head.parameters(), "lr": args.rate_lr},
    ], weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    rng = random.Random(args.seed)
    pick_rng = random.Random(args.seed + 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out_dir / "tokenizer.json")
    run_c = run_r = 0.0
    t0 = time.time()
    encoder.train(); rate_head.train()
    for step in range(1, args.max_steps + 1):
        c_loss = contrastive_step(encoder, tokenizer, stream, args.batch_size, args.max_len,
                                  args.temperature, device)
        batch_picks = [pick_data[pick_rng.randrange(len(pick_data))] for _ in range(args.pick_batch)]
        r_loss = pickpass_step(encoder, tokenizer, rate_head, batch_picks, name_to_oracle, args.max_len, device)
        loss = c_loss + args.rate_weight * r_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step(); sched.step()

        run_c += c_loss.item(); run_r += r_loss.item()
        if step % args.log_every == 0:
            sps = args.log_every / (time.time() - t0)
            print(f"step {step:5d}  contrastive={run_c/args.log_every:.4f}  pickpass={run_r/args.log_every:.4f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}  {sps:.1f} it/s", flush=True)
            run_c = run_r = 0.0; t0 = time.time()
        if step % args.save_every == 0 or step == args.max_steps:
            torch.save({"step": step, "encoder_state_dict": encoder.state_dict(),
                        "rate_head_state_dict": rate_head.state_dict(),
                        "vocab": tokenizer.vocab, "embedding_dim": args.embedding_dim,
                        "d_model": args.d_model, "n_layers": args.n_layers, "max_len": args.max_len,
                        "light": True, "args": vars(args)}, args.out_dir / "checkpoint-latest.pt")
            print(f"  saved at step {step}", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
