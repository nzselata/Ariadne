"""Load Forge .dck lists into shuffled libraries for the simple engine."""

from __future__ import annotations

import random
import re
from pathlib import Path

from mtg_az.engine.cards import template_for

_CARD_LINE = re.compile(r"^\s*(\d+)\s+(.+?)(?:\||$)")


def parse_dck_main(path: str | Path) -> list[str]:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    in_main = False
    cards: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "[Main]":
            in_main = True
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            in_main = False
            continue
        if not in_main or not stripped or stripped.startswith("#"):
            continue
        match = _CARD_LINE.match(stripped)
        if not match:
            continue
        count = int(match.group(1))
        name = match.group(2).strip()
        template_for(name)  # fail fast on unsupported cards
        cards.extend([name] * count)
    if not cards:
        raise ValueError(f"No main-deck cards parsed from {path}")
    return cards


def shuffled_library(path: str | Path, rng: random.Random) -> list[str]:
    library = parse_dck_main(path)
    rng.shuffle(library)
    return library


def deck_is_compatible(path: str | Path) -> bool:
    ok, _ = validate_deck(path)
    return ok


def validate_deck(path: str | Path) -> tuple[bool, str | None]:
    try:
        parse_dck_main(path)
        return True, None
    except KeyError as exc:
        return False, f"Unsupported card: {exc.args[0]}"
    except (ValueError, OSError) as exc:
        return False, str(exc)


def compatible_decks(decks: list[dict[str, str]]) -> list[dict[str, str]]:
    compatible: list[dict[str, str]] = []
    for deck in decks:
        ok, _ = validate_deck(deck["path"])
        if ok:
            compatible.append({**deck, "engine_compatible": True})
    return compatible
