"""Stack resolution."""

from __future__ import annotations

from mtg_az.engine.cards import CardKind
from mtg_az.engine.state import GameState


def resolve_top(state: GameState) -> None:
    if not state.stack:
        return
    obj = state.stack.pop()
    card = obj.card
    controller = obj.controller
    player = state.players[controller]

    if card.template.kind == CardKind.CREATURE:
        card.entered_this_turn = True
        card.damage = 0
        player.battlefield.append(card)
    else:
        from mtg_az.engine.effects import resolve_spell_effect

        resolve_spell_effect(state, controller, card, obj)
        player.graveyard.append(card)

    state.passes_in_row = 0
    state.priority_player = controller
