"""Fast, isolated test of the pick-vs-pass rate signal.

Trains ONLY a RateHead on top of FROZEN cached card embeddings (data/az/card_embeddings_fn.bin) +
structured features, via the listwise pick-vs-pass loss (chosen out-ranks passed over each draft
pack). No DistilBERT in the loop -> thousands of steps in seconds. This decisively answers:
  (a) is the pick signal learnable by the rate head? (does the CE drop below the random ln(pack)?)
  (b) does the learned rate move sensibly with mana value / P-T / instant-vs-sorcery? (the sweep the
      deck-winrate head failed)

If yes, we've validated the signal cheaply and can decide whether folding it back into joint
encoder training is worth the cost.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtg_az.embeddings import MatrixEmbeddingTable
from mtg_deckbuild.card_features import CARD_TYPES, COLORS_C, STRUCTURED_DIM, CardFeatureTable
from mtg_embed.model import RateHead

ROOT = Path(__file__).resolve().parent.parent
BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}

# feature-vector layout (mirrors card_features.feature_vector)
CMC_I, GEN_I, PIPS_I = 0, 1, 2
PROD_I = PIPS_I + len(COLORS_C)
TYPES_I = PROD_I + len(COLORS_C) + 1
POW_I = TYPES_I + len(CARD_TYPES) + 1
TOU_I = POW_I + 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed", type=Path, default=ROOT / "data" / "az" / "card_embeddings_fn.bin")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--pick-data", type=Path, nargs="+", required=True)
    ap.add_argument("--max-picks", type=int, default=300_000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedder = MatrixEmbeddingTable(args.embed, device)
    features = CardFeatureTable(args.catalog)

    # ---- vocab + cached (emb, feat) matrices over cards appearing in the pick data ----
    vocab: dict[str, int] = {}
    picks: list[tuple[list[int], int]] = []
    for p in args.pick_data:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                for pick in json.loads(line).get("picks", []):
                    ids, chosen = [], None
                    for nm in pick["pack"]:
                        low = nm.lower()
                        if low in BASICS:
                            continue
                        emb = embedder.embed_name(low)
                        if float(emb.abs().sum()) == 0.0:
                            continue
                        if low not in vocab:
                            vocab[low] = len(vocab)
                        if nm == pick["chosen"]:
                            chosen = len(ids)
                        ids.append(vocab[low])
                    if chosen is not None and len(ids) >= 2:
                        picks.append((ids, chosen))
    if len(picks) > args.max_picks:
        random.Random(0).shuffle(picks); picks = picks[:args.max_picks]
    idx_to_name = {i: n for n, i in vocab.items()}
    emb_mat = torch.stack([embedder.embed_name(idx_to_name[i]) for i in range(len(vocab))]).to(device)
    feat_mat = torch.tensor(np.stack([features.vector(idx_to_name[i]) for i in range(len(vocab))]),
                            dtype=torch.float32, device=device)
    print(f"{len(vocab)} cards, {len(picks)} picks, emb dim {emb_mat.shape[1]}", flush=True)

    head = RateHead(emb_mat.shape[1], feature_dim=STRUCTURED_DIM).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(0)

    head.train()
    run = 0.0
    for step in range(1, args.steps + 1):
        batch = [picks[rng.randrange(len(picks))] for _ in range(args.batch)]
        max_pack = max(len(ids) for ids, _ in batch)
        idx = np.zeros((args.batch, max_pack), dtype=np.int64)
        valid = np.zeros((args.batch, max_pack), dtype=bool)
        tgt = np.zeros(args.batch, dtype=np.int64)
        for b, (ids, ch) in enumerate(batch):
            idx[b, :len(ids)] = ids
            valid[b, :len(ids)] = True
            tgt[b] = ch
        idx_t = torch.from_numpy(idx).to(device)
        scores = head.score(emb_mat[idx_t], feat_mat[idx_t])          # (B, max_pack)
        scores = scores.masked_fill(~torch.from_numpy(valid).to(device), -1e4)
        loss = torch.nn.functional.cross_entropy(scores, torch.from_numpy(tgt).to(device))
        opt.zero_grad(); loss.backward(); opt.step()
        run += loss.item()
        if step % 250 == 0 or step == 1:
            print(f"step {step:5d}  pickpass_CE={run/(250 if step>1 else 1):.4f}", flush=True)
            run = 0.0

    # ---- sensitivity sweeps ----
    head.eval()
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}

    def emb_of(name):
        return embedder.embed_name(name.lower()).to(device)

    def rate(name, feat):
        with torch.no_grad():
            f = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
            return 100 * head(emb_of(name).unsqueeze(0), f).item()

    def sweep_cmc(name, lo=1, hi=8):
        base = features.vector(name).copy()
        colored = float(sum(base[PIPS_I:PIPS_I + len(COLORS_C)]))
        print(f"\n  [{name}] mana-value sweep:")
        for T in range(lo, hi + 1):
            f = base.copy(); f[CMC_I] = T / 10.0; f[GEN_I] = max(0.0, T - colored) / 10.0
            print(f"    MV {T}: rate={rate(name, f):.2f}%")

    def sweep_pt(name, lo=1, hi=7):
        base = features.vector(name).copy()
        print(f"\n  [{name}] P/T sweep:")
        for s in range(lo, hi + 1):
            f = base.copy(); f[POW_I] = s / 10.0; f[TOU_I] = s / 10.0
            print(f"    {s}/{s}: rate={rate(name, f):.2f}%")

    def inst_vs_sorc(name):
        base = features.vector(name).copy()
        print(f"\n  [{name}] instant vs sorcery:")
        for t in ("instant", "sorcery"):
            f = base.copy()
            f[TYPES_I + CARD_TYPES.index("instant")] = 0.0
            f[TYPES_I + CARD_TYPES.index("sorcery")] = 0.0
            f[TYPES_I + CARD_TYPES.index(t)] = 1.0
            print(f"    as {t:8s}: rate={rate(name, f):.2f}%")

    print("\n===== SENSITIVITY =====")
    for s in ["Reduce to Ashes", "Divination", "Cancel"]:
        if s in catalog:
            sweep_cmc(s); inst_vs_sorc(s)
    for c in ["Silvercoat Lion", "Serra Angel"]:
        if c in catalog:
            sweep_pt(c); sweep_cmc(c)


if __name__ == "__main__":
    main()
