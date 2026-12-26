"""Turn Decklists.txt's raw lines into training text, and Scryfall's pipe segments into the
encoder's model input. Decklists.txt stores one deck per line as `[~]`-separated card segments
(the corpus of "these cards were played together" used as contrastive-learning positives);
parenthetical reminder text is stripped since it's tokenizer noise, not card-defining signal.
The byte-offset index (build/load_deck_line_index) exists so DeckContrastiveDataset can sample a
random deck from a 128k-line file without holding it all in memory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

CARD_SEPARATOR = "[~]"


def strip_parenthetical_text(text: str) -> str:
    """Remove parenthetical segments (reminder text) from card text."""
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\([^()]*\)", "", text)
    return text


def normalize_card_text(text: str) -> str:
    """Collapse whitespace and normalize common MTG symbols for tokenization."""
    text = text.strip()
    text = strip_parenthetical_text(text)
    text = re.sub(r"\s+", " ", text)
    text = text.replace("—", "-")
    text = re.sub(r"\s*/\s*", "/", text)
    return text


def card_text_to_model_input(text: str) -> str:
    """
    Convert a raw decklist card segment into a single string for the encoder.

    Decklist segments look like:
      {G} | Creature - Bird | Flying {T}: Add one mana... | 0/1
      Land | {T}: Add {C}. ...
      Basic Land - ~ | ({T}: Add {G}.) ...
    """
    text = normalize_card_text(text)
    if not text:
        return ""

    parts = [p.strip() for p in text.split("|")]
    if len(parts) == 1:
        return parts[0]

    mana = parts[0] if parts[0] else ""
    type_line = parts[1] if len(parts) > 1 else ""
    oracle = parts[2] if len(parts) > 2 else ""
    pt = parts[3] if len(parts) > 3 else ""

    segments: list[str] = []
    if mana:
        segments.append(f"Mana: {mana}")
    if type_line:
        segments.append(f"Type: {type_line}")
    if oracle:
        segments.append(f"Text: {oracle}")
    if pt:
        segments.append(f"Stats: {pt}")
    return " ".join(segments)


_MANA_ONLY = re.compile(r"^(\{[^}]+\}|\s|//)+$")
_PT_ONLY = re.compile(r"^-?\d+/-?\d+$")




def oracle_text_only(segment: str) -> str:
    """Extract ONLY the oracle rules text from a card segment, dropping the mana cost, type line,
    and P/T. Those static attributes are handled by the separate structured-feature vector
    (mtg_deckbuild.card_features), so keeping them in the encoder's input just lets the text model
    latch onto easy surface stats (color/cmc/P-T) and drown out the harder-to-learn functional
    semantics (see the embed_transfer_probe finding). Vanilla creatures correctly return "" -- all
    their signal is their stats, which live in the feature vector.

    Segment shapes (pipe-delimited): "{cost} | Type | oracle | P/T", "{cost} | Type | oracle",
    "Basic Land - ~ | oracle", or a single unstructured string."""
    text = normalize_card_text(segment)
    if not text:
        return ""
    parts = [p.strip() for p in text.split("|")]
    if len(parts) == 1:
        # *** A PIPE-LESS SEGMENT IS NOT ORACLE TEXT. ***
        # It means the card has no mana cost AND no rules text, so what is left is the TYPE LINE:
        # "Land - Swamp Mountain" (Badlands), "Basic Land - Forest", "Creature - Spirit //
        # Enchantment - Aura" (DFCs), or a bare "Card" placeholder. Returning it verbatim leaked the
        # type line into the encoder's input for every such card (including every basic and
        # dual land) -- redundant with the structured vector, inconsistent with how every
        # other card is represented, and an easy shortcut ("text that looks like a type line" =
        # land). Badlands truly has no text; all of its signal is the type line.
        # Decided POSITIONALLY, from the segment invariant: the type line is ALWAYS present and
        # always precedes the rules text, so a lone field IS the type line. No pattern matching.
        #
        # Two rules were tried and rejected. "Rules text always has a period or colon" is FALSE --
        # many cards are keyword-only ("Flying", "Flying, vigilance", "Fabricate 1"); it was safe
        # only because none of those happen to be pipe-less. Matching a closed list of card types is
        # also wrong: it misses odd cards ("Summon Legend" in old Portal wording, "Hero Artifact -
        # Equipment", "Eaturecray - Igpay", lowercase "instant") and needs maintenance every time a
        # type is added (Battle 2023, Kindred renaming Tribal 2024). Position needs neither.
        return ""
    idx = 1 if _MANA_ONLY.match(parts[0]) else 0  # skip a leading pure-mana cost field
    oracle_parts = parts[idx + 1:]                 # everything after the type line
    if oracle_parts and _PT_ONLY.match(oracle_parts[-1]):
        oracle_parts = oracle_parts[:-1]           # drop a trailing "N/M" power/toughness
    return " ".join(p for p in oracle_parts if p).strip()


def parse_deck(line: str) -> list[str]:
    """Return normalized model-input strings for each card in a decklist line."""
    cards = []
    for segment in line.split(CARD_SEPARATOR):
        model_input = card_text_to_model_input(segment)
        if model_input:
            cards.append(model_input)
    return cards


def build_deck_line_index(path: str | Path) -> list[int]:
    """Return byte offsets for each decklist line."""
    path = Path(path)
    offsets: list[int] = []
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if CARD_SEPARATOR.encode("utf-8") in line:
                offsets.append(offset)
    return offsets


def load_deck_line_index(path: str | Path, cache_path: str | Path) -> list[int]:
    """Load cached deck line offsets, building the cache file if needed."""
    path = Path(path)
    cache_path = Path(cache_path)
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("source") == str(path.resolve()):
            return payload["offsets"]

    print(f"Building deck line index for {path} ...", flush=True)
    offsets = build_deck_line_index(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump({"source": str(path.resolve()), "offsets": offsets}, handle)
    print(f"Indexed {len(offsets)} decklists.", flush=True)
    return offsets


def read_deck_at_offset(path: str | Path, offset: int) -> list[str]:
    with Path(path).open("rb") as handle:
        handle.seek(offset)
        line = handle.readline().decode("utf-8", errors="replace")
    return parse_deck(line)
