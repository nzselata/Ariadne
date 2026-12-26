"""Spell and ability resolution."""

from __future__ import annotations

from mtg_az.engine.cards import CardKind
from mtg_az.engine.state import CardInstance, GameState, StackObject


def _is_goblin(name: str) -> bool:
    return name.startswith("Goblin")


def damage_creature(creature: CardInstance, amount: int) -> None:
    creature.damage += amount


def cleanup_dead_creatures(state: GameState) -> None:
    for pi in (0, 1):
        player = state.players[pi]
        survivors: list[CardInstance] = []
        for card in player.battlefield:
            if card.template.kind == CardKind.CREATURE and card.damage >= card.template.toughness:
                player.graveyard.append(card)
            else:
                survivors.append(card)
        player.battlefield = survivors


def check_life(state: GameState) -> None:
    from mtg_az.engine.state import Phase

    for pi in (0, 1):
        if state.players[pi].life <= 0:
            state.winner = 1 - pi
            state.win_reason = "life"
            state.phase = Phase.TERMINAL
            return


def _find_creature(state: GameState, owner: int, uid: int) -> CardInstance | None:
    for card in state.players[owner].battlefield:
        if card.uid == uid:
            return card
    return None


def resolve_spell_effect(state: GameState, player_index: int, card: CardInstance, stack_obj: StackObject) -> None:
    tmpl = card.template
    opponent = 1 - player_index

    if tmpl.damage_to_target:
        dmg = tmpl.damage_to_target
        if stack_obj.target_creature_uid is not None and stack_obj.target_creature_owner is not None:
            creature = _find_creature(
                state, stack_obj.target_creature_owner, stack_obj.target_creature_uid
            )
            if creature is not None:
                damage_creature(creature, dmg)
                cleanup_dead_creatures(state)
        elif stack_obj.target_player is not None:
            state.players[stack_obj.target_player].life -= dmg
    elif tmpl.damage_opponent:
        state.players[opponent].life -= tmpl.damage_opponent

    if tmpl.damage_all_players_and_creatures:
        dmg = tmpl.damage_all_players_and_creatures
        for pi in (0, 1):
            state.players[pi].life -= dmg
            for creature in list(state.players[pi].battlefield):
                if creature.template.kind == CardKind.CREATURE:
                    damage_creature(creature, dmg)
        cleanup_dead_creatures(state)
    if tmpl.damage_each_non_flying_creature:
        dmg = tmpl.damage_each_non_flying_creature
        for pi in (0, 1):
            for creature in list(state.players[pi].battlefield):
                if creature.template.kind == CardKind.CREATURE and not creature.template.flying:
                    damage_creature(creature, dmg)
        cleanup_dead_creatures(state)
    if tmpl.damage_per_goblin_you_control:
        goblins = sum(
            1
            for c in state.players[player_index].battlefield
            if c.template.kind == CardKind.CREATURE and _is_goblin(c.name)
        )
        state.players[opponent].life -= goblins * tmpl.damage_per_goblin_you_control
    if card.name == "Relentless Assault":
        state.extra_combat = True
    check_life(state)
