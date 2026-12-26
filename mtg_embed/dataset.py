"""Streaming dataset for deck_labeled_loss: each __iter__ step samples one random decklist (via
parse.py's byte-offset index) and a few of its cards, tagging them with a shared deck_id so
collate_deck_batch can mark every card from the same deck as a mutual positive within the batch."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import IterableDataset

from mtg_embed.parse import load_deck_line_index, read_deck_at_offset


class DeckContrastiveDataset(IterableDataset):
    """
    Yields a random subset of cards from one decklist.

    During training, all cards sharing a deck_id in the batch are mutual positives;
    cards from other decks in the batch are negatives.
    """

    def __init__(
        self,
        decklists_path: str | Path,
        *,
        index_cache_path: str | Path | None = None,
        seed: int = 42,
        max_decks: int | None = None,
        cards_per_deck: int = 4,
    ) -> None:
        super().__init__()
        self.decklists_path = Path(decklists_path)
        if index_cache_path is None:
            index_cache_path = self.decklists_path.parent / "data" / "deck_offsets.json"
        self.index_cache_path = Path(index_cache_path)
        self.seed = seed
        self.max_decks = max_decks
        self.cards_per_deck = cards_per_deck
        self._offsets: list[int] | None = None

    def _get_offsets(self) -> list[int]:
        if self._offsets is None:
            offsets = load_deck_line_index(self.decklists_path, self.index_cache_path)
            if self.max_decks is not None:
                offsets = offsets[: self.max_decks]
            self._offsets = offsets
        return self._offsets

    def __iter__(self) -> Iterator[list[str]]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        rng = random.Random(self.seed + worker_id)
        offsets = self._get_offsets()

        while True:
            offset = rng.choice(offsets)
            deck = read_deck_at_offset(self.decklists_path, offset)
            if len(deck) < 2:
                continue
            sample_size = min(self.cards_per_deck, len(deck))
            yield rng.sample(deck, sample_size)


def collate_deck_batch(
    batch: list[list[str]],
    tokenizer,
    max_length: int = 256,
) -> dict[str, torch.Tensor]:
    """Tokenize multiple cards per deck with deck_id labels."""
    all_texts: list[str] = []
    deck_ids: list[int] = []
    for deck_idx, deck_cards in enumerate(batch):
        for card in deck_cards:
            all_texts.append(card)
            deck_ids.append(deck_idx)

    encoded = tokenizer(
        all_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "deck_ids": torch.tensor(deck_ids, dtype=torch.long),
    }
