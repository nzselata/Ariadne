"""Corpus-regularized rate-into-embedding training, take 2 -- using the matchup-seq signal.

The first attempt unfroze the encoder against the single-player OPENER task and lost to the frozen
baseline every way we tried it (unfrozen alone, corpus-regularized joint) -- few causal openers,
thin signal, couldn't out-shape an encoder already warm from a large pick and deck corpus.

The ordered BOTH-PLAYERS draw-sequence model (controlling for the opponent's draws) discriminates
better on the same underlying games -- a much cleaner win-rate signal (much of the
opener/ever-drawn model's unexplained variance was literally what the opponent drew). This script
re-runs the exact same experiment design as train_light_opener.py
(three tasks jointly: contrastive co-play regularizer, pick-vs-pass rate regularizer, PRIMARY causal
rate signal) but swaps the primary task for the matchup-seq model instead of the opener pool, on the
theory that a stronger/cleaner rate signal might productively reshape the embedding where the weaker
opener signal could not.

    python -m mtg_embed.train_light_matchup \
        --limited-decks data/deckbuild/*_limited_deckbuild.jsonl data/deckbuild/cube_picks/cube_decks.jsonl \
        --pick-data data/deckbuild/*_draft_trajectories.jsonl data/deckbuild/cube_picks/cube_draft_trajectories.jsonl \
        --matchup-data data/deckbuild/cube_everdrawn/obs.jsonl --out-dir checkpoints/light_matchup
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
from mtg_embed.model import RateHead
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_functional import (MixedDeckStream, build_name_to_oracle,
                                        load_limited_decks, load_pick_data)
from mtg_embed.train_light import contrastive_step, pickpass_step
from mtg_embed.train_matchup_seq import EXTRA_DIM, MatchupSeqNet, build_stream

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limited-decks", type=Path, nargs="+", required=True)
    ap.add_argument("--pick-data", type=Path, nargs="+", required=True)
    ap.add_argument("--matchup-data", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/obs.jsonl")
    ap.add_argument("--constructed", type=Path, default=ROOT / "Decklists.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--index-cache", type=Path, default=ROOT / "data" / "deck_offsets.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "light_matchup")
    ap.add_argument("--init-from", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt",
                    help="warm-start encoder from the existing contrastive/pickpass checkpoint")
    ap.add_argument("--from-scratch", action="store_true",
                    help="ignore --init-from and train the encoder from random init. The warm-start "
                         "runs failed because the regularizer losses start AT THEIR FLOOR (weak "
                         "gradients) so only the tiny win-rate task drove the encoder; from scratch "
                         "the big corpus tasks genuinely dominate throughout training.")
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seq-d-model", type=int, default=96, help="matchup-seq transformer width")
    ap.add_argument("--seq-n-layers", type=int, default=2)
    ap.add_argument("--seq-dropout", type=float, default=0.2)
    ap.add_argument("--max-events", type=int, default=96, help="truncate the draw stream to the first N events")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cards-per-deck", type=int, default=4)
    ap.add_argument("--limited-frac", type=float, default=0.5)
    ap.add_argument("--pick-batch", type=int, default=48)
    ap.add_argument("--matchup-batch", type=int, default=64)
    ap.add_argument("--max-picks", type=int, default=1_000_000)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--contrastive-weight", type=float, default=1.0)
    ap.add_argument("--matchup-weight", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rate-lr", type=float, default=1e-3)
    ap.add_argument("--matchup-lr", type=float, default=1e-3)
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

    # --- matchup data (causal rate target: P(side-0 wins), opponent's draws visible) ---
    games = [json.loads(l) for l in args.matchup_data.open(encoding="utf-8")]
    games = [g for g in games if len(g.get("seats", [])) == 2]
    cubes = sorted({g["cube_idx"] for g in games}); cube_ix = {c: i for i, c in enumerate(cubes)}
    mnames = sorted({nm for g in games for s in g["seats"] for nm in (list(s["opener"]) + list(s.get("draws") or []))})
    name_ix = {nm: i for i, nm in enumerate(mnames)}
    m_ids = tokenizer.batch([oracle_text_only(catalog.get(nm, {}).get("segment", "")) for nm in mnames],
                            args.max_len, device)                                  # (C, L) re-encoded each step
    m_feat = torch.tensor(np.stack([features.vector(nm) for nm in mnames]), dtype=torch.float32, device=device)
    print(f"matchup: {len(games)} paired games, {len(mnames)} distinct cards, {len(cubes)} cubes", flush=True)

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
            stream_ev = build_stream(seats, on_play_seat, order)[:L]
            for j, (nm, side, is_open) in enumerate(stream_ev):
                idx[r, j] = name_ix[nm]
                ex[r, j] = (1.0 if side == 0 else -1.0, float(is_open), j / max(L - 1, 1))
                pad[r, j] = False
            a, b = order
            sca[r] = (seats[a]["hand_size"] - 7, seats[b]["hand_size"] - 7, float(seats[a].get("on_play") or 0))
            cub[r] = cube_ix[g["cube_idx"]]
            y[r] = 1.0 if g["winner"] == a else 0.0
    idx_t = torch.from_numpy(idx); ex_t = torch.from_numpy(ex); pad_t = torch.from_numpy(pad)
    sca_t = torch.from_numpy(sca); cub_t = torch.from_numpy(cub); y_t = torch.from_numpy(y)
    print(f"{2*len(games)} matchup samples (side-swap augmented); mean stream length "
          f"{(~pad).sum(1).mean():.1f} events", flush=True)

    vrng = random.Random(42); gorder = list(range(len(games))); vrng.shuffle(gorder)
    nval = int(len(gorder) * args.val_fraction)
    vg, tg = set(gorder[:nval]), gorder[nval:]
    val_i = torch.tensor([2 * gi + k for gi in sorted(vg) for k in (0, 1)])
    tr_i = torch.tensor([2 * gi + k for gi in tg for k in (0, 1)])
    print(f"matchup split: {len(tr_i)} train / {len(val_i)} val samples ({len(tg)}/{len(vg)} games)", flush=True)

    # --- models ---
    encoder = LightCardEncoder(tokenizer.vocab_size, embedding_dim=args.embedding_dim,
                               d_model=args.d_model, n_layers=args.n_layers, max_len=args.max_len).to(device)
    if args.from_scratch:
        print("encoder FROM SCRATCH (random init) -- corpus tasks are far from converged, so they "
              "actually regularize instead of sitting at their floor", flush=True)
    elif args.init_from and args.init_from.exists():
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder_state_dict"]); print(f"warm-started encoder from {args.init_from}", flush=True)
    rate_head = RateHead(args.embedding_dim, feature_dim=STRUCTURED_DIM).to(device)
    matchup_net = MatchupSeqNet(args.embedding_dim, STRUCTURED_DIM, len(cubes), d_model=args.seq_d_model,
                                n_layers=args.seq_n_layers, dropout=args.seq_dropout, max_len=L).to(device)
    print(f"encoder {sum(p.numel() for p in encoder.parameters())/1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": args.lr},
        {"params": rate_head.parameters(), "lr": args.rate_lr},
        {"params": matchup_net.parameters(), "lr": args.matchup_lr},
    ], weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    pick_rng = random.Random(args.seed + 1)
    grng = torch.Generator().manual_seed(0)

    def matchup_forward(bi, emb_all):
        ii = idx_t[bi].to(device)
        return matchup_net(emb_all[ii], m_feat[ii], ex_t[bi].to(device), pad_t[bi].to(device),
                           sca_t[bi].to(device), cub_t[bi].to(device))

    @torch.no_grad()
    def matchup_val_auc():
        encoder.eval(); matchup_net.eval()
        emb_all = F.normalize(encoder(m_ids), dim=-1)
        ps, ys = [], []
        for i in range(0, len(val_i), 256):
            b = val_i[i:i + 256]
            ps.append(torch.sigmoid(matchup_forward(b, emb_all))); ys.append(y_t[b].to(device))
        p = torch.cat(ps); yv = torch.cat(ys)
        o = torch.argsort(p); ranks = torch.empty_like(o, dtype=torch.float)
        ranks[o] = torch.arange(len(p), device=device).float()
        npos = yv.sum().item(); nneg = len(yv) - npos
        auc = ((ranks[yv == 1].sum() - npos*(npos-1)/2) / (npos*nneg)).item() if npos and nneg else float("nan")
        encoder.train(); matchup_net.train()
        return auc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out_dir / "tokenizer.json")
    run_c = run_r = run_m = 0.0; t0 = time.time(); best_auc = 0.0
    encoder.train(); rate_head.train(); matchup_net.train()
    for step in range(1, args.max_steps + 1):
        c_loss = contrastive_step(encoder, tokenizer, stream, args.batch_size, args.max_len,
                                  args.temperature, device)
        batch_picks = [pick_data[pick_rng.randrange(len(pick_data))] for _ in range(args.pick_batch)]
        r_loss = pickpass_step(encoder, tokenizer, rate_head, batch_picks, name_to_oracle, args.max_len, device)
        emb_all = F.normalize(encoder(m_ids), dim=-1)                       # re-encode matchup cards (grad)
        bi = tr_i[torch.randint(len(tr_i), (args.matchup_batch,), generator=grng)]
        m_loss = F.binary_cross_entropy_with_logits(matchup_forward(bi, emb_all), y_t[bi].to(device))
        loss = args.contrastive_weight * c_loss + args.rate_weight * r_loss + args.matchup_weight * m_loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step(); sched.step()

        run_c += c_loss.item(); run_r += r_loss.item(); run_m += m_loss.item()
        if step % args.log_every == 0:
            sps = args.log_every / (time.time() - t0)
            print(f"step {step:5d}  contrastive={run_c/args.log_every:.3f}  pickpass={run_r/args.log_every:.3f}  "
                  f"matchup_bce={run_m/args.log_every:.3f}  {sps:.1f} it/s", flush=True)
            run_c = run_r = run_m = 0.0; t0 = time.time()
        if step % args.eval_every == 0 or step == args.max_steps:
            auc = matchup_val_auc()
            mark = ""
            if auc > best_auc:
                best_auc = auc; mark = " *best*"
                torch.save({"step": step, "encoder_state_dict": encoder.state_dict(),
                            "rate_head_state_dict": rate_head.state_dict(),
                            "matchup_net_state_dict": matchup_net.state_dict(),
                            "vocab": tokenizer.vocab, "embedding_dim": args.embedding_dim,
                            "d_model": args.d_model, "n_layers": args.n_layers, "max_len": args.max_len,
                            "light": True, "args": vars(args)}, args.out_dir / "checkpoint-latest.pt")
            print(f"  step {step}: matchup val AUC={auc:.4f}  (frozen-encoder baseline 0.8118){mark}", flush=True)

    # ALSO save the end-of-training encoder, separate from the best-matchup-AUC one above. For
    # judging the EMBEDDING (via a frozen matchup-head re-eval) the fully-corpus-trained final
    # encoder is the right artifact -- "best matchup AUC" selects on the tiny win-rate task and can
    # fire early, before the corpus tasks have converged.
    torch.save({"step": args.max_steps, "encoder_state_dict": encoder.state_dict(),
                "rate_head_state_dict": rate_head.state_dict(),
                "matchup_net_state_dict": matchup_net.state_dict(),
                "vocab": tokenizer.vocab, "embedding_dim": args.embedding_dim,
                "d_model": args.d_model, "n_layers": args.n_layers, "max_len": args.max_len,
                "light": True, "args": vars(args)}, args.out_dir / "checkpoint-final.pt")
    print(f"done. best matchup val AUC {best_auc:.4f}  (final-step encoder -> checkpoint-final.pt)", flush=True)


if __name__ == "__main__":
    main()
