"""Entry points for mtg-embed."""

from mtg_embed.embed import main as embed_main
from mtg_embed.train import train

__all__ = ["train", "embed_main"]
