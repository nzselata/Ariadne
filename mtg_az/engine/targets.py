"""Target selection for spells."""

from __future__ import annotations

from mtg_az.engine.cards import CardKind, CardTemplate, TargetKind
from mtg_az.engine.state import GameState


def spell_needs_target_choice(tmpl: CardTemplate) -> bool:
    return tmpl.target_kind == TargetKind.PLAYER_OR_CREATURE


def legal_spell_targets(state: GameState, controller: int, tmpl: CardTemplate) -> list[tuple[str, int | None, int | None]]:
    """Return (label_suffix, target_player, target_creature_uid) tuples."""
    if tmpl.target_kind == TargetKind.OPPONENT:
        return [("opponent", 1 - controller, None)]
    if tmpl.target_kind != TargetKind.PLAYER_OR_CREATURE:
        return []

    options: list[tuple[str, int | None, int | None]] = []
    for pi in (0, 1):
        options.append((f"player {pi}", pi, None))
    for pi in (0, 1):
        for creature in state.players[pi].battlefield:
            if creature.template.kind == CardKind.CREATURE:
                options.append((creature.name, pi, creature.uid))
    return options


def describe_target(state: GameState, target_player: int | None, creature_uid: int | None) -> str:
    if creature_uid is not None and target_player is not None:
        for card in state.players[target_player].battlefield:
            if card.uid == creature_uid:
                return card.name
    if target_player is not None:
        return f"player {target_player}"
    return "unknown"
