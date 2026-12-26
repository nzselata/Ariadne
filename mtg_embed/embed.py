"""Load a trained CardTextEncoder checkpoint and embed raw card text -- the two functions
other modules actually import and depend on (mtg_az/embeddings.py's CardEmbeddingTable,
mtg_embed/gen_embedding_matrix.py's embedding export); the __main__ CLI below is just a manual
smoke-test for eyeballing a few embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mtg_embed.model import CardTextEncoder
from mtg_embed.parse import card_text_to_model_input


def load_encoder(checkpoint_path: Path, device: torch.device) -> CardTextEncoder:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = checkpoint.get("args", {})
    model = CardTextEncoder(
        model_name=checkpoint.get("model_name", args.get("model_name", "distilbert-base-uncased")),
        embedding_dim=checkpoint.get("embedding_dim", args.get("embedding_dim", 256)),
        max_length=checkpoint.get("max_length", args.get("max_length", 256)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def embed_texts(
    model: CardTextEncoder,
    texts: list[str],
    device: torch.device,
) -> torch.Tensor:
    encoded = model.tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=model.max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        return model.encode(input_ids, attention_mask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_checkpoint = (
        Path(__file__).resolve().parent.parent / "checkpoints" / "checkpoint-latest.pt"
    )
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument("--text", action="append", default=[], help="Raw card segment or model input")
    parser.add_argument("--file", type=Path, help="File with one card text per line")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_encoder(args.checkpoint, device)

    texts: list[str] = []
    for raw in args.text:
        normalized = card_text_to_model_input(raw)
        texts.append(normalized if normalized else raw)

    if args.file:
        with args.file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    texts.append(card_text_to_model_input(line) or line)

    if not texts:
        parser.error("Provide --text and/or --file")

    embeddings = embed_texts(model, texts, device)
    for text, vector in zip(texts, embeddings):
        preview = text[:120] + ("..." if len(text) > 120 else "")
        print(f"{preview}\n  dim={vector.shape[0]} norm={vector.norm().item():.4f}")
        print(f"  first5={vector[:5].tolist()}\n")


if __name__ == "__main__":
    main()
