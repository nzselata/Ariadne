"""Declare attackers/blockers and combat damage."""

from __future__ import annotations

from mtg_az.engine.cards import CardKind
from mtg_az.engine.effects import cleanup_dead_creatures, damage_creature, check_life
from mtg_az.engine.state import CardInstance, GameState


def legal_attackers(state: GameState) -> list[CardInstance]:
    player = state.players[state.active_player]
    out: list[CardInstance] = []
    for card in player.battlefield:
        tmpl = card.template
        if tmpl.kind != CardKind.CREATURE or tmpl.defender:
            continue
        if card.tapped:
            continue
        if card.entered_this_turn and not tmpl.haste:
            continue
        out.append(card)
    return out


def can_block(blocker: CardInstance, attacker: CardInstance) -> bool:
    if blocker.template.kind != CardKind.CREATURE:
        return False
    if blocker.tapped:
        return False
    if attacker.template.flying and not blocker.template.flying:
        return False
    return True


def assign_blocker(state: GameState, blocker_uid: int, attacker_uid: int) -> None:
    combat = state.combat
    if combat is None:
        raise ValueError("no combat")
    defender = 1 - state.active_player
    blocker = _find_on_battlefield(state.players[defender], blocker_uid)
    attacker = _find_on_battlefield(state.players[state.active_player], attacker_uid)
    if blocker is None or attacker is None:
        raise ValueError("invalid block assignment")
    if attacker_uid not in combat.attackers:
        raise ValueError("attacker not attacking")
    if not can_block(blocker, attacker):
        raise ValueError("illegal block")
    for blockers in combat.blockers.values():
        if blocker_uid in blockers:
            blockers.remove(blocker_uid)
    combat.blockers.setdefault(attacker_uid, [])
    if blocker_uid not in combat.blockers[attacker_uid]:
        combat.blockers[attacker_uid].append(blocker_uid)


def resolve_combat_damage(state: GameState) -> None:
    combat = state.combat
    if combat is None:
        return
    attacker_index = state.active_player
    defender_index = 1 - attacker_index
    blocked_attackers: set[int] = set()
    for a_uid, b_uids in combat.blockers.items():
        if b_uids:
            blocked_attackers.add(a_uid)
        attacker = _find_on_battlefield(state.players[attacker_index], a_uid)
        if attacker is None:
            continue
        for b_uid in b_uids:
            blocker = _find_on_battlefield(state.players[defender_index], b_uid)
            if blocker is None:
                continue
            damage_creature(blocker, attacker.template.power)
            damage_creature(attacker, blocker.template.power)

    for a_uid in combat.attackers:
        attacker = _find_on_battlefield(state.players[attacker_index], a_uid)
        if attacker is None:
            continue
        attacker.tapped = True
        if a_uid not in blocked_attackers:
            state.players[defender_index].life -= attacker.template.power

    cleanup_dead_creatures(state)
    check_life(state)
    state.combat = None


def _find_on_battlefield(player, uid: int) -> CardInstance | None:
    for card in player.battlefield:
        if card.uid == uid:
            return card
    return None
