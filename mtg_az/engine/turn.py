"""Beginning/end-of-turn automation."""

from __future__ import annotations

from mtg_az.engine.combat import resolve_combat_damage
from mtg_az.engine.state import CombatState, GameState, Phase, TurnStep


def process_auto_steps(state: GameState) -> None:
    """Advance through steps with no player decisions until one is required."""
    while not state.terminal:
        if state.step == TurnStep.UNTAP:
            state.untap_all(state.active_player)
            state.step = TurnStep.UPKEEP
            state.priority_player = state.active_player
            state.passes_in_row = 0
            continue

        if state.step == TurnStep.DRAW:
            if not (state.turn == 1 and state.active_player == 0):
                state.draw_card(state.active_player)
            if state.terminal:
                return
            state.step = TurnStep.MAIN1
            state.priority_player = state.active_player
            state.passes_in_row = 0
            continue

        if state.step == TurnStep.COMBAT_DAMAGE:
            resolve_combat_damage(state)
            if state.terminal:
                return
            if state.extra_combat:
                state.extra_combat = False
                state.step = TurnStep.DECLARE_ATTACKERS
                state.combat = CombatState()
                state.priority_player = state.active_player
                state.passes_in_row = 0
                continue
            state.step = TurnStep.MAIN2
            state.priority_player = state.active_player
            state.passes_in_row = 0
            continue

        if state.step == TurnStep.CLEANUP:
            if _needs_cleanup_discard(state):
                return
            _finish_cleanup(state)
            continue

        return


def _needs_cleanup_discard(state: GameState) -> bool:
    return len(state.players[state.active_player].hand) > 7


def _finish_cleanup(state: GameState) -> None:
    active = state.active_player
    for card in state.players[active].battlefield:
        if card.template.kind.value == "creature":
            card.damage = 0
    state.clear_entered_flags(active)
    state.players[active].land_played_this_turn = False
    state.active_player = 1 - active
    if state.active_player == 0:
        state.turn += 1
    state.combat = None
    state.passes_in_row = 0
    if state.terminal:
        return
    state.step = TurnStep.UNTAP
    process_auto_steps(state)


def start_play_after_mulligan(state: GameState) -> None:
    state.phase = Phase.PLAY
    state.turn = 1
    state.active_player = 0
    state.step = TurnStep.UNTAP
    state.priority_player = 0
    state.passes_in_row = 0
    process_auto_steps(state)
