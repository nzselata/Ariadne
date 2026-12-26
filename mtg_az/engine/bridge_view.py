"""Convert simple engine state to the JSON shape used by encoders and replays."""

from __future__ import annotations

from mtg_az.engine.rules import legal_moves
from mtg_az.engine.state import CardInstance, GameState, Phase, TurnStep


def _zone_card(card: CardInstance) -> dict:
    payload: dict = {
        "id": card.uid,
        "name": card.name,
        "tapped": card.tapped,
    }
    tmpl = card.template
    if tmpl.kind.value in ("creature",):
        payload["power"] = tmpl.power
        payload["toughness"] = tmpl.toughness
        payload["damage"] = card.damage
    return payload


def _player_view(player_index: int, state: GameState) -> dict:
    player = state.players[player_index]
    return {
        "hand": [_zone_card(c) for c in player.hand],
        "battlefield": [_zone_card(c) for c in player.battlefield],
        "graveyard": [_zone_card(c) for c in player.graveyard],
    }


def _phase_label(state: GameState) -> str:
    if state.phase == Phase.MULLIGAN:
        return "Mulligan"
    if state.phase == Phase.TERMINAL:
        return "Game over"
    labels = {
        TurnStep.UNTAP: "Untap step",
        TurnStep.UPKEEP: "Upkeep",
        TurnStep.DRAW: "Draw step",
        TurnStep.MAIN1: "Main phase, precombat",
        TurnStep.BEGINNING_OF_COMBAT: "Beginning of combat",
        TurnStep.DECLARE_ATTACKERS: "Combat — declare attackers",
        TurnStep.POST_ATTACKERS_PRIORITY: "Combat — post-attackers priority",
        TurnStep.DECLARE_BLOCKERS: "Combat — declare blockers",
        TurnStep.POST_BLOCKERS_PRIORITY: "Combat — post-blockers priority",
        TurnStep.COMBAT_DAMAGE: "Combat — damage",
        TurnStep.MAIN2: "Main phase, postcombat",
        TurnStep.END_STEP: "End step",
        TurnStep.CLEANUP: "Cleanup step",
    }
    return labels.get(state.step, state.step.value)


def to_bridge_state(state: GameState) -> dict:
    decision_type, moves = legal_moves(state)
    combat_view = None
    if state.combat is not None:
        combat_view = {
            "attackers": list(state.combat.attackers),
            "blockers": {str(k): list(v) for k, v in state.combat.blockers.items()},
        }
    return {
        "terminal": state.terminal,
        "phase": _phase_label(state),
        "turn": state.turn,
        "active_player": state.active_player,
        "deciding_player": state.deciding_player(),
        "priority_player": state.priority_player,
        "life": [state.players[0].life, state.players[1].life],
        "players": [_player_view(0, state), _player_view(1, state)],
        "stack": [
            {
                "id": obj.card.uid,
                "name": obj.card.name,
                "controller": obj.controller,
                "target_player": obj.target_player,
                "target_creature_uid": obj.target_creature_uid,
            }
            for obj in state.stack
        ],
        "combat": combat_view,
        "winner": state.winner,
        "win_reason": state.win_reason,
        "decision_type": decision_type,
        "legal_moves": [
            {
                "move_id": m.move_id,
                "description": m.description,
                "option_type": m.option_type,
                "entity_id": m.entity_id,
                "target_id": m.target_id,
                "target_player": m.target_player,
                "target_creature_uid": m.target_creature_uid,
            }
            for m in moves
        ],
    }
