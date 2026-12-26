"""
Simplified Python rules engine for Burn vs Goblins starter decks.

Designed for fast MCTS (copy/restore) and self-play — not full Oracle rules.
Use Forge bridge when you need exact legality on complex interactions.
"""

from mtg_az.engine.bridge_view import to_bridge_state
from mtg_az.engine.cards import CARD_REGISTRY, CardTemplate
from mtg_az.engine.decks import compatible_decks, deck_is_compatible, parse_dck_main, validate_deck
from mtg_az.engine.rules import LegalMove, apply_move, legal_moves, new_game
from mtg_az.engine.session import SimpleGameSession
from mtg_az.engine.state import GameState, Phase

__all__ = [
    "CARD_REGISTRY",
    "CardTemplate",
    "GameState",
    "LegalMove",
    "Phase",
    "SimpleGameSession",
    "apply_move",
    "legal_moves",
    "new_game",
    "compatible_decks",
    "deck_is_compatible",
    "parse_dck_main",
    "validate_deck",
    "to_bridge_state",
]
