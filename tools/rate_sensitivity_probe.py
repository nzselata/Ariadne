"""Counterfactual sensitivity test for the functional embedding's RateHead.

Holds a card's oracle-text embedding FIXED and sweeps one structured feature at a time through the
rate head, to check the learned rate moves in sensible, monotonic directions:
  - mana value up  -> rate should fall (more expensive = worse, all else equal)
  - power/toughness up (creatures) -> rate should rise (bigger body = better)
  - instant vs sorcery -> instant should be >= sorcery (flexibility)

The rate head takes [oracle-text embedding (256) ++ structured features (34)]; here we vary only the
feature side. These are deliberately off-the-training-manifold edits (e.g. a fixed removal text at
different costs), which is exactly the point -- we're isolating the head's response to each feature.

Run after training + gen_embedding_matrix:
    python -m tools.rate_sensitivity_probe --checkpoint checkpoints/functional/checkpoint-latest.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtg_deckbuild.card_features import CARD_TYPES, COLORS_C, STRUCTURED_DIM, CardFeatureTable
from mtg_embed.embed import embed_texts, load_encoder
from mtg_embed.model import RateHead
from mtg_embed.parse import oracle_text_only

ROOT = Path(__file__).resolve().parent.parent

# feature-vector layout (mirrors card_features.feature_vector)
CMC_I = 0
GEN_I = 1
PIPS_I = 2
PROD_I = PIPS_I + len(COLORS_C)
PRODANY_I = PROD_I + len(COLORS_C)
TYPES_I = PRODANY_I + 1
POW_I = TYPES_I + len(CARD_TYPES) + 1
TOU_I = POW_I + 1


def type_index(t: str) -> int:
    return TYPES_I + CARD_TYPES.index(t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "functional" / "checkpoint-latest.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    rate_head = RateHead(ckpt.get("embedding_dim", 256), feature_dim=STRUCTURED_DIM).to(device)
    rate_head.load_state_dict(ckpt["rate_head_state_dict"])
    rate_head.eval()

    features = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}

    if ckpt.get("light"):
        import torch.nn.functional as F
        from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
        tok = MtgTokenizer.from_checkpoint(ckpt)
        lenc = LightCardEncoder(tok.vocab_size, embedding_dim=ckpt["embedding_dim"],
                                d_model=ckpt["d_model"], n_layers=ckpt["n_layers"], max_len=ckpt["max_len"]).to(device)
        lenc.load_state_dict(ckpt["encoder_state_dict"]); lenc.eval()

        def text_emb(name: str) -> torch.Tensor:
            oracle = oracle_text_only(catalog.get(name, {}).get("segment", ""))
            with torch.no_grad():
                return F.normalize(lenc(tok.batch([oracle], ckpt["max_len"], device)), dim=-1)[0]
    else:
        encoder = load_encoder(args.checkpoint, device)

        def text_emb(name: str) -> torch.Tensor:
            oracle = oracle_text_only(catalog.get(name, {}).get("segment", "")) or "[vanilla]"
            with torch.no_grad():
                return embed_texts(encoder, [oracle], device)[0]

    def rate(emb: torch.Tensor, feat: np.ndarray) -> float:
        with torch.no_grad():
            f = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
            return rate_head(emb.unsqueeze(0), f).item()

    def sweep_cmc(name: str, lo=1, hi=8):
        base = features.vector(name).copy()
        emb = text_emb(name)
        colored = float(sum(base[PIPS_I:PIPS_I + len(COLORS_C)]))
        print(f"\n  [{name}]  mana-value sweep (colored pips held at {int(colored)}):")
        for T in range(lo, hi + 1):
            f = base.copy()
            f[CMC_I] = T / 10.0
            f[GEN_I] = max(0.0, T - colored) / 10.0
            print(f"    MV {T}:  rate={100*rate(emb, f):.2f}%")

    def sweep_pt(name: str, lo=1, hi=7):
        base = features.vector(name).copy()
        emb = text_emb(name)
        print(f"\n  [{name}]  power/toughness sweep:")
        for s in range(lo, hi + 1):
            f = base.copy()
            f[POW_I] = s / 10.0
            f[TOU_I] = s / 10.0
            print(f"    {s}/{s}:  rate={100*rate(emb, f):.2f}%")

    def instant_vs_sorcery(name: str):
        base = features.vector(name).copy()
        emb = text_emb(name)
        print(f"\n  [{name}]  instant vs sorcery:")
        for t in ("instant", "sorcery"):
            f = base.copy()
            f[type_index("instant")] = 0.0
            f[type_index("sorcery")] = 0.0
            f[type_index(t)] = 1.0
            print(f"    as {t:8s}:  rate={100*rate(emb, f):.2f}%")

    # Removal spell: cost + instant/sorcery sensitivity.  Creature: P/T sensitivity.
    for spell in ["Reduce to Ashes", "Divination", "Cancel"]:
        if spell in catalog:
            sweep_cmc(spell)
            instant_vs_sorcery(spell)
    for creature in ["Silvercoat Lion", "Serra Angel", "Kitesail Freebooter"]:
        if creature in catalog:
            sweep_pt(creature)
            sweep_cmc(creature)


if __name__ == "__main__":
    main()
