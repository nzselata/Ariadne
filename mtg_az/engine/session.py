"""In-process game session — drop-in replacement for ForgeClient during MCTS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from mtg_az.engine.bridge_view import to_bridge_state
from mtg_az.engine.rules import LegalMove, apply_move, legal_moves, new_game
from mtg_az.engine.state import GameState


@dataclass
class SimpleDecision:
    decision_type: str
    prompt: str
    moves: list[LegalMove]


class SimpleGameSession:
    """
    One game in memory. MCTS uses copy() instead of checkpoint/restore:

        root = SimpleGameSession(deck_paths)
        sim = root.copy()
        sim.apply(move_id)
        value = evaluate(sim.to_bridge_state())
    """

    def __init__(self, deck_paths: list[str], seed: int | None = None) -> None:
        self.deck_paths = list(deck_paths)
        self.state: GameState = new_game(deck_paths, seed=seed)

    def copy(self) -> SimpleGameSession:
        fork = SimpleGameSession.__new__(SimpleGameSession)
        fork.deck_paths = list(self.deck_paths)
        fork.state = self.state.copy()
        return fork

    def legal_decision(self) -> SimpleDecision:
        decision_type, moves = legal_moves(self.state)
        prompt = {
            "mulligan": "Keep hand?",
            "spell": "Choose a spell or ability to play",
            "attack": "Declare attackers",
            "block": "Declare blockers",
            "discard": "Discard to hand size",
            "terminal": "",
            "wait": "",
        }.get(decision_type, "")
        return SimpleDecision(decision_type, prompt, moves)

    def apply(self, move_id: int) -> dict[str, Any]:
        self.state = apply_move(self.state, move_id)
        return to_bridge_state(self.state)

    def to_bridge_state(self) -> dict[str, Any]:
        return to_bridge_state(self.state)

    @property
    def terminal(self) -> bool:
        return self.state.terminal
