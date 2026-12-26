"""Train the redesigned 'functional' card embedding (multi-set-generalization plan, embedding step).

Three changes vs mtg_embed/train.py, all aimed at making the embedding encode what a card DOES
(so it transfers across sets) instead of surface stats + constructed-archetype co-occurrence:

  1. ORACLE-TEXT ONLY input (parse.oracle_text_only): mana cost / type line / P-T are stripped,
     because those already live in the structured feature vector and, left in the text, dominate
     the encoder (see tools/embed_transfer_probe.py: the old space barely separated function).
  2. LIMITED co-occurrence in the contrastive corpus: our self-play drafted decks (+ optional
     Forge-bot limited decks) are mixed in with the constructed Decklists.txt, so the commons /
     filler that make up limited pools finally get positive signal (they were a tiny share of the
     old corpus).
  3. AUXILIARY WIN-RATE head (model.RateHead): a masked regression that pulls a 'good ability vs
     bad ability' axis into the geometry, trained on the self-play decks' per-deck win rates.

The saved checkpoint stores ONLY the encoder state (same shape mtg_embed.embed.load_encoder
expects), so the embedding matrix is regenerated with the existing tooling; the rate head is a
training-time auxiliary saved alongside for inspection but not needed downstream.

Usage:
    python -m mtg_embed.train_functional \
        --limited-decks data/deckbuild/multiset/iter1_m10_decks.jsonl ... \
        --out-dir checkpoints/functional --max-steps 4000
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from transformers import get_cosine_schedule_with_warmup

import numpy as np

from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.model import CardTextEncoder, RateHead, deck_labeled_loss, rate_loss
from mtg_embed.parse import (card_text_to_model_input, load_deck_line_index,
                             oracle_text_only, read_deck_at_offset)

ROOT = Path(__file__).resolve().parent.parent
BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}
_ZERO_FEAT = np.zeros(STRUCTURED_DIM, dtype=np.float32)


def build_name_to_oracle(catalog_path: Path, features: CardFeatureTable) -> dict[str, tuple[str, np.ndarray]]:
    """Lowercased card name -> (oracle-only text, structured feature vector), for mapping self-play
    deck card names to the encoder input + the rate head's feature side. Front-face alias for
    'Front // Back' cards so DFC/split names resolve."""
    out: dict[str, tuple[str, np.ndarray]] = {}
    for c in json.load(catalog_path.open(encoding="utf-8")):
        nm = c.get("name", "")
        val = (oracle_text_only(c.get("segment", "")), features.vector(nm))
        out[nm.lower()] = val
        if " // " in nm:
            out.setdefault(nm.split(" // ", 1)[0].lower(), val)
    return out


def load_limited_decks(paths: list[Path], name_to_oracle: dict) -> list[dict]:
    """Each self-play deck jsonl row -> {"cards": [(oracle_text, feat),...], "winrate": float|None}.
    Basic lands dropped (universal co-occurrence, no signal). Cards not in the catalog skipped."""
    decks: list[dict] = []
    for p in paths:
        if not p.exists():
            print(f"  WARNING: {p} missing, skipping")
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                cards = []
                # *** TWO DECK SHAPES EXIST IN THIS REPO AND BOTH ARE LOAD-BEARING. ***
                # `[{"name":..,"count":..}]` (m11_limited_deckbuild, forgerr_deckbuild_awr) and
                # `{"name": count}` (selfplay_all, the largest of them). Reading
                # only the first shape raised "string indices must be integers" from deep inside a
                # loader, three frames from anything naming the file -- so the practical outcome
                # was dropping the biggest corpus rather than diagnosing it.
                deck = row.get("deck") or []
                entries = (deck.items() if isinstance(deck, dict)
                           else ((e["name"], e.get("count", 1)) for e in deck))
                for name, _count in entries:
                    nm = str(name).lower()
                    if nm in BASICS:
                        continue
                    got = name_to_oracle.get(nm)
                    if got is not None:
                        cards.append(got)
                if len(cards) >= 2:
                    decks.append({"cards": cards, "winrate": row.get("winrate")})
    return decks


def load_pick_data(paths: list[Path], name_to_oracle: dict, max_picks: int) -> list[tuple[list[str], int]]:
    """Every draft pick -> (lowercased pack card names kept in catalog, index of the chosen card).
    This is the pick-vs-pass signal: 'chosen' should out-rank every 'passed' card in the pack. Bad
    cards appear here as the repeatedly-passed options, so they get a low learned rate WITHOUT ever
    needing to be played -- the coverage deck-level win% lacks (see the discussion this implements).
    Oracle trajectories (Forge's own picks) are the cleanest source."""
    picks: list[tuple[list[str], int]] = []
    for p in paths:
        if not p.exists():
            print(f"  WARNING: {p} missing, skipping"); continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                traj = json.loads(line)
                for pick in traj.get("picks", []):
                    kept, chosen_idx = [], None
                    for nm in pick["pack"]:
                        low = nm.lower()
                        if low in BASICS or low not in name_to_oracle:
                            continue
                        if nm == pick["chosen"]:
                            chosen_idx = len(kept)
                        kept.append(low)
                    if chosen_idx is not None and len(kept) >= 2:
                        picks.append((kept, chosen_idx))
    if len(picks) > max_picks:
        random.Random(0).shuffle(picks)
        picks = picks[:max_picks]
    return picks


def pickpass_loss(encoder, rate_head, pick_batch, name_to_oracle, max_length, device):
    """Listwise (Plackett-Luce) ranking loss: for each pick, softmax the rate head's raw scores over
    the whole pack and maximize the chosen card's probability. The rate is context-free (card
    embedding + features only, no pool/format), so averaged over all contexts it becomes a marginal
    'pure rate' -- how often this card is taken when offered.

    Vectorized: cards are DEDUPED across the batch (a set has ~250 cards, so 48 packs reuse the same
    ~150), encoded ONCE, then scores are gathered into a padded (P, max_pack) matrix for a single
    cross_entropy -- no per-pick CUDA sync loop, no re-encoding duplicates."""
    uniq: dict[str, int] = {}
    for names, _ in pick_batch:
        for nm in names:
            if nm not in uniq:
                uniq[nm] = len(uniq)
    texts = [None] * len(uniq)
    feats = [None] * len(uniq)
    for nm, i in uniq.items():
        oracle, feat = name_to_oracle[nm]
        texts[i] = oracle if oracle else "[vanilla]"
        feats[i] = feat
    enc = encoder.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    emb = encoder(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    scores = rate_head.score(emb, torch.tensor(np.stack(feats), dtype=torch.float32, device=device))  # (U,)

    P = len(pick_batch)
    max_pack = max(len(names) for names, _ in pick_batch)
    idx = np.zeros((P, max_pack), dtype=np.int64)
    valid = np.zeros((P, max_pack), dtype=bool)
    targets = np.zeros(P, dtype=np.int64)
    for i, (names, ch) in enumerate(pick_batch):
        for j, nm in enumerate(names):
            idx[i, j] = uniq[nm]
            valid[i, j] = True
        targets[i] = ch
    logits = scores[torch.from_numpy(idx).to(device)]                       # (P, max_pack) gather
    logits = logits.masked_fill(~torch.from_numpy(valid).to(device), -1e4)  # pad slots -> -inf
    return torch.nn.functional.cross_entropy(logits, torch.from_numpy(targets).to(device))


class MixedDeckStream:
    """Yields (cards, winrate) decks, drawing each from the in-memory limited pool with prob
    ``limited_frac`` else streaming a random constructed deck (oracle-only, winrate=None)."""

    def __init__(self, limited: list[dict], constructed_path: Path, index_cache: Path,
                 limited_frac: float, cards_per_deck: int, seed: int = 42) -> None:
        self.limited = limited
        self.constructed_path = constructed_path
        self.limited_frac = limited_frac if limited else 0.0
        self.cards_per_deck = cards_per_deck
        self.rng = random.Random(seed)
        self.offsets = load_deck_line_index(constructed_path, index_cache) if constructed_path else []
        # Decoded constructed decks, keyed by offset, filled LAZILY. Uncached, the constructed
        # branch dominated the training step, because it re-opened Decklists.txt, seeked, and
        # re-ran _undo_model_input + oracle_text_only over every card of the deck, every single
        # draw, to then keep a handful (--cards-per-deck). The constructed corpus is finite, so a
        # long run redraws each deck several times and the parse is pure repeat work.
        # Lazy rather than upfront: it costs nothing at startup and never parses a deck that is
        # never sampled. Bounded by the corpus (the card tuples are shared), and
        # the RNG stream is untouched -- same rng.choice, same rng.sample, same decks in the same
        # order -- so training is bit-identical, only faster.
        self._deck_cache: dict[int, list[tuple[str, np.ndarray]]] = {}
        self._card_interned: dict[str, tuple[str, np.ndarray]] = {}

    def next_deck(self) -> tuple[list[tuple[str, np.ndarray]], float | None]:
        """Returns ([(oracle_text, feature_vec), ...], winrate|None). Constructed cards carry a
        zero feature vector -- harmless, since their rate is masked out (no per-deck outcome)."""
        if self.limited and (not self.offsets or self.rng.random() < self.limited_frac):
            d = self.limited[self.rng.randrange(len(self.limited))]
            cards, wr = d["cards"], d["winrate"]
        else:
            off = self.rng.choice(self.offsets)
            cards = self._deck_cache.get(off)
            if cards is None:
                raw = read_deck_at_offset(self.constructed_path, off)  # model_input strings
                # read_deck_at_offset ran card_text_to_model_input; re-extract oracle-only.
                # Tuples are interned across decks so every deck shares one object per distinct
                # card instead of allocating one per card occurrence.
                cards = []
                for s in raw:
                    card = self._card_interned.get(s)
                    if card is None:
                        card = (oracle_text_only(_undo_model_input(s)), _ZERO_FEAT)
                        self._card_interned[s] = card
                    if card[0]:
                        cards.append(card)
                self._deck_cache[off] = cards
            wr = None
        k = min(self.cards_per_deck, len(cards))
        return (self.rng.sample(cards, k) if k else []), wr


def _undo_model_input(mi: str) -> str:
    """read_deck_at_offset returns 'Mana: .. Type: .. Text: .. Stats: ..' model-input strings;
    turn one back into a pipe segment so oracle_text_only can pull just the rules text."""
    seg = mi
    for tag, sep in (("Mana: ", ""), ("Type: ", " | "), ("Text: ", " | "), ("Stats: ", " | ")):
        seg = seg.replace(tag, sep, 1)
    return seg.strip(" |")


def collate(decks, tokenizer, max_length: int, device):
    texts, deck_ids, rates, mask, feats = [], [], [], [], []
    for i, (cards, wr) in enumerate(decks):
        for oracle, feat in cards:
            texts.append(oracle if oracle else "[vanilla]")  # empty oracle -> shared sentinel
            deck_ids.append(i)
            rates.append(wr if wr is not None else 0.0)
            mask.append(wr is not None)
            feats.append(feat)
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return (enc["input_ids"].to(device), enc["attention_mask"].to(device),
            torch.tensor(deck_ids, device=device),
            torch.tensor(rates, dtype=torch.float32, device=device),
            torch.tensor(mask, dtype=torch.bool, device=device),
            torch.tensor(np.stack(feats), dtype=torch.float32, device=device))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limited-decks", type=Path, nargs="+", required=True,
                    help="Self-play deck jsonl files (with win rates)")
    ap.add_argument("--constructed", type=Path, default=ROOT / "Decklists.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--index-cache", type=Path, default=ROOT / "data" / "deck_offsets.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "functional")
    ap.add_argument("--model-name", default="distilbert-base-uncased")
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cards-per-deck", type=int, default=4)
    ap.add_argument("--limited-frac", type=float, default=0.5,
                    help="Fraction of each batch's decks drawn from the limited pool")
    ap.add_argument("--rate-mode", choices=("pickpass", "winrate"), default="pickpass",
                    help="Signal for the rate head: pickpass (listwise rank of chosen>passed over "
                         "draft packs -- covers bad cards) or winrate (deck-level MSE -- weak/confounded)")
    ap.add_argument("--pick-data", type=Path, nargs="+", default=None,
                    help="Draft trajectory files (pack+chosen per pick) for the pickpass rate signal")
    ap.add_argument("--max-picks", type=int, default=200_000)
    ap.add_argument("--pick-batch", type=int, default=48, help="Picks per step (pickpass mode)")
    ap.add_argument("--rate-weight", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=2e-5, help="Encoder (DistilBERT) learning rate")
    ap.add_argument("--rate-lr", type=float, default=1e-3,
                    help="Rate-head learning rate -- much higher than the backbone's, since it's a "
                         "fresh small MLP that won't learn at DistilBERT's 2e-5")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    features = CardFeatureTable(args.catalog)
    name_to_oracle = build_name_to_oracle(args.catalog, features)
    limited = load_limited_decks(args.limited_decks, name_to_oracle)
    n_rated = sum(1 for d in limited if d["winrate"] is not None)
    print(f"{len(limited)} limited decks ({n_rated} win-rate labeled)", flush=True)

    stream = MixedDeckStream(limited, args.constructed, args.index_cache,
                             args.limited_frac, args.cards_per_deck, seed=args.seed)
    print(f"constructed decks indexed: {len(stream.offsets)}  limited_frac={stream.limited_frac}", flush=True)

    pick_data: list = []
    if args.rate_mode == "pickpass":
        if not args.pick_data:
            raise SystemExit("--rate-mode pickpass requires --pick-data")
        pick_data = load_pick_data(args.pick_data, name_to_oracle, args.max_picks)
        print(f"pick-vs-pass: {len(pick_data)} draft picks loaded", flush=True)
    pick_rng = random.Random(args.seed + 1)

    encoder = CardTextEncoder(model_name=args.model_name, embedding_dim=args.embedding_dim,
                              max_length=args.max_length).to(device)
    rate_head = RateHead(args.embedding_dim, feature_dim=STRUCTURED_DIM).to(device)
    opt = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": args.lr},
        {"params": rate_head.parameters(), "lr": args.rate_lr},
    ], weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    use_fp16 = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_fp16)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_c = run_r = 0.0
    t0 = time.time()
    encoder.train(); rate_head.train()
    for step in range(1, args.max_steps + 1):
        decks = [stream.next_deck() for _ in range(args.batch_size)]
        decks = [d for d in decks if d[0]]
        ids, amask, deck_ids, rates, rmask, feats = collate(decks, encoder.tokenizer, args.max_length, device)
        with autocast("cuda", enabled=use_fp16):
            emb = encoder(ids, amask)
            c_loss = deck_labeled_loss(emb, deck_ids, temperature=args.temperature)
            if args.rate_mode == "pickpass":
                batch_picks = [pick_data[pick_rng.randrange(len(pick_data))] for _ in range(args.pick_batch)]
                r_loss = pickpass_loss(encoder, rate_head, batch_picks, name_to_oracle, args.max_length, device)
            else:
                r_loss = rate_loss(rate_head(emb, feats), rates, rmask)
            loss = c_loss + args.rate_weight * r_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()

        run_c += c_loss.item(); run_r += r_loss.item()
        if step % args.log_every == 0:
            sps = args.log_every / (time.time() - t0)
            print(f"step {step:5d}  contrastive={run_c/args.log_every:.4f}  "
                  f"rate={run_r/args.log_every:.4f}  lr={sched.get_last_lr()[0]:.2e}  "
                  f"{sps:.1f} it/s", flush=True)
            run_c = run_r = 0.0; t0 = time.time()
        if step % args.save_every == 0 or step == args.max_steps:
            ckpt = {"step": step, "model_state_dict": encoder.state_dict(),
                    "rate_head_state_dict": rate_head.state_dict(),
                    "model_name": encoder.model_name, "embedding_dim": args.embedding_dim,
                    "max_length": args.max_length, "oracle_only": True, "args": vars(args)}
            torch.save(ckpt, args.out_dir / "checkpoint-latest.pt")
            print(f"  saved checkpoint at step {step}", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
