"""Regenerate the name->vector embedding matrix (card_embeddings.bin format) from a trained
encoder, using ORACLE-TEXT-ONLY input (parse.oracle_text_only) to match how train_functional.py
trained. Writes to a SEPARATE output path by default so the production embedding stays intact.

Binary format (matches mtg_az.embeddings.MatrixEmbeddingTable):
    int32 count, int32 dim, repeated: int32 nameLen, name UTF-8, dim*float32
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

from mtg_embed.embed import embed_texts, load_encoder
from mtg_embed.parse import oracle_text_only

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "functional" / "checkpoint-latest.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "card_embeddings_fn.bin")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    is_light = bool(ckpt.get("light"))

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    by_name: dict[str, str] = {}
    for entry in catalog:
        key = str(entry["name"]).lower()
        if key not in by_name:
            by_name[key] = oracle_text_only(entry.get("segment", ""))
    names = list(by_name.keys())

    if is_light:
        from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
        dim = ckpt["embedding_dim"]
        # `numeric` MUST be read from the checkpoint. A numeric-channel encoder carries num_proj
        # weights and a tokenizer that emits (ids, values); rebuilding it without the flag fails
        # with "Unexpected key(s): num_proj.*" -- and would silently produce a DIFFERENT encoder if
        # the state dict were ever loaded non-strictly.
        numeric = bool(ckpt.get("numeric", False))
        tok = MtgTokenizer(ckpt["vocab"], numeric=numeric)
        model = LightCardEncoder(tok.vocab_size, embedding_dim=dim, d_model=ckpt["d_model"],
                                 n_layers=ckpt["n_layers"], max_len=ckpt["max_len"],
                                 numeric_channel=numeric).to(device)
        model.load_state_dict(ckpt["encoder_state_dict"]); model.eval()
        print(f"loaded LIGHT encoder from {args.checkpoint} (dim {dim}, vocab {tok.vocab_size}, "
              f"numeric={numeric})", flush=True)
        inputs = [by_name[n] for n in names]  # "" -> VANILLA token, handled by tokenizer
        vecs = []
        with torch.no_grad():
            for i in range(0, len(inputs), args.batch):
                ids = tok.batch(inputs[i:i + args.batch], ckpt["max_len"], device)
                vecs.append(F.normalize(model(ids), dim=-1).cpu())
        allvecs = torch.cat(vecs, 0)
    else:
        model = load_encoder(args.checkpoint, device)
        dim = model.projection[-1].out_features
        print(f"loaded encoder from {args.checkpoint} (dim {dim})", flush=True)
        inputs = [by_name[n] if by_name[n] else "[vanilla]" for n in names]
        vecs = []
        with torch.no_grad():
            for i in range(0, len(inputs), args.batch):
                vecs.append(embed_texts(model, inputs[i:i + args.batch], device).cpu())
        allvecs = torch.cat(vecs, 0)
    print(f"embedded {len(names)} cards (oracle-only, dim {dim})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(struct.pack(">ii", len(names), dim))
        for name, vec in zip(names, allvecs):
            nb = name.encode("utf-8")
            f.write(struct.pack(">i", len(nb)))
            f.write(nb)
            f.write(struct.pack(f">{dim}f", *vec.tolist()))
    print(f"saved -> {args.out} ({len(names)} cards, {args.out.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
