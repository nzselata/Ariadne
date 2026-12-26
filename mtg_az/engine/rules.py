"""Rules and move generation for the simple Burn vs Goblins engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from mtg_az.engine.cards import CardKind, CardSpeed, TargetKind
from mtg_az.engine.combat import assign_blocker, can_block, legal_attackers
from mtg_az.engine.decks import shuffled_library
from mtg_az.engine.state import (
    CardInstance,
    CombatState,
    GameState,
    Phase,
    PlayerState,
    StackObject,
    TurnStep,
)
from mtg_az.engine.stack import resolve_top
from mtg_az.engine.targets import legal_spell_targets, spell_needs_target_choice
from mtg_az.engine.turn import process_auto_steps, start_play_after_mulligan

OPENING_HAND_SIZE = 7

PRIORITY_STEPS = frozenset(
    {
        TurnStep.UPKEEP,
        TurnStep.MAIN1,
        TurnStep.BEGINNING_OF_COMBAT,
        TurnStep.MAIN2,
        TurnStep.END_STEP,
        TurnStep.POST_ATTACKERS_PRIORITY,
        TurnStep.POST_BLOCKERS_PRIORITY,
    }
)

INSTANT_PRIORITY_STEPS = frozenset(
    {
        TurnStep.UPKEEP,
        TurnStep.BEGINNING_OF_COMBAT,
        TurnStep.END_STEP,
        TurnStep.POST_ATTACKERS_PRIORITY,
        TurnStep.POST_BLOCKERS_PRIORITY,
    }
)


@dataclass
class LegalMove:
    move_id: int
    description: str
    option_type: str
    entity_id: Optional[int] = None
    target_id: Optional[int] = None
    target_player: Optional[int] = None
    target_creature_uid: Optional[int] = None
    target_creature_owner: Optional[int] = None


def new_game(deck_paths: list[str], seed: int | None = None) -> GameState:
    import random

    rng = random.Random(seed)
    libraries = [shuffled_library(path, rng) for path in deck_paths]
    state = GameState(
        players=(PlayerState(library=libraries[0]), PlayerState(library=libraries[1])),
        phase=Phase.MULLIGAN,
        mulligans_done=0,
    )
    for player_index in (0, 1):
        for _ in range(OPENING_HAND_SIZE):
            state.draw_card(player_index)
            if state.terminal:
                return state
    return state


def _untapped_mana_sources(player: PlayerState) -> list[CardInstance]:
    return [
        c
        for c in player.battlefield
        if c.template.kind == CardKind.LAND and not c.tapped
    ]


def _can_pay(player: PlayerState, cost: int) -> bool:
    return len(_untapped_mana_sources(player)) >= cost


def _pay_mana(player: PlayerState, cost: int) -> None:
    for source in _untapped_mana_sources(player)[:cost]:
        source.tapped = True


def _find_in_hand(player: PlayerState, uid: Optional[int]) -> Optional[CardInstance]:
    if uid is None:
        return None
    for card in player.hand:
        if card.uid == uid:
            return card
    return None


def _in_main_step(state: GameState) -> bool:
    return state.step in (TurnStep.MAIN1, TurnStep.MAIN2)


def _stack_empty(state: GameState) -> bool:
    return len(state.stack) == 0


def _cast_legal(state: GameState, player_index: int, card: CardInstance) -> bool:
    if state.step not in PRIORITY_STEPS:
        return False
    if not _can_pay(state.players[player_index], card.template.mana_cost):
        return False
    tmpl = card.template
    if tmpl.kind == CardKind.LAND:
        return False
    if tmpl.speed == CardSpeed.INSTANT:
        return True
    return (
        _stack_empty(state)
        and _in_main_step(state)
        and player_index == state.active_player
    )


def _spell_cast_moves(
    state: GameState,
    player_index: int,
    card: CardInstance,
    move_id_start: int,
) -> tuple[list[LegalMove], int]:
    tmpl = card.template
    speed = "instant" if tmpl.speed == CardSpeed.INSTANT else "spell"
    moves: list[LegalMove] = []
    next_id = move_id_start

    if spell_needs_target_choice(tmpl):
        for label, target_player, creature_uid in legal_spell_targets(state, player_index, tmpl):
            if creature_uid is None:
                moves.append(
                    LegalMove(
                        next_id,
                        f"{card.name} [{tmpl.mana_cost}] → {label}",
                        speed,
                        entity_id=card.uid,
                        target_player=target_player,
                    )
                )
            else:
                moves.append(
                    LegalMove(
                        next_id,
                        f"{card.name} [{tmpl.mana_cost}] → {label}",
                        speed,
                        entity_id=card.uid,
                        target_creature_uid=creature_uid,
                        target_creature_owner=target_player,
                    )
                )
            next_id += 1
        return moves, next_id

    moves.append(
        LegalMove(
            next_id,
            f"{card.name} [{tmpl.mana_cost}]",
            speed,
            entity_id=card.uid,
        )
    )
    return moves, next_id + 1


def _instant_priority_moves(state: GameState) -> list[LegalMove]:
    player_index = state.priority_player
    player = state.players[player_index]
    moves: list[LegalMove] = [LegalMove(0, "pass", "pass")]
    next_id = 1
    for card in player.hand:
        if _cast_legal(state, player_index, card) and card.template.speed == CardSpeed.INSTANT:
            cast_moves, next_id = _spell_cast_moves(state, player_index, card, next_id)
            moves.extend(cast_moves)
    return moves


def _priority_moves(state: GameState) -> list[LegalMove]:
    player_index = state.priority_player
    player = state.players[player_index]
    moves: list[LegalMove] = [LegalMove(0, "pass", "pass")]
    next_id = 1

    if _stack_empty(state) and _in_main_step(state) and player_index == state.active_player:
        if not player.land_played_this_turn:
            for card in player.hand:
                if card.template.kind == CardKind.LAND:
                    moves.append(
                        LegalMove(
                            next_id,
                            f"{card.name} (play land)",
                            "land",
                            entity_id=card.uid,
                        )
                    )
                    next_id += 1

    for card in player.hand:
        if _cast_legal(state, player_index, card):
            cast_moves, next_id = _spell_cast_moves(state, player_index, card, next_id)
            moves.extend(cast_moves)
    return moves


def _declare_attackers_moves(state: GameState) -> list[LegalMove]:
    moves: list[LegalMove] = [LegalMove(0, "pass (no attackers)", "pass")]
    combat = state.combat or CombatState()
    chosen = set(combat.attackers)
    for creature in legal_attackers(state):
        if creature.uid not in chosen:
            moves.append(
                LegalMove(
                    len(moves),
                    f"Attack with {creature.name}",
                    "attack",
                    entity_id=creature.uid,
                )
            )
    if chosen:
        moves.append(LegalMove(len(moves), "confirm attackers", "confirm_attackers"))
    return moves


def _declare_blockers_moves(state: GameState) -> list[LegalMove]:
    moves: list[LegalMove] = [LegalMove(0, "pass (confirm blocks)", "pass")]
    if state.combat is None:
        return moves
    defender = 1 - state.active_player
    defender_bf = state.players[defender].battlefield
    attacker_bf = state.players[state.active_player].battlefield
    assigned_blockers: set[int] = set()
    for blockers in state.combat.blockers.values():
        assigned_blockers.update(blockers)

    for a_uid in state.combat.attackers:
        attacker = next((c for c in attacker_bf if c.uid == a_uid), None)
        if attacker is None:
            continue
        for blocker in defender_bf:
            if blocker.uid in assigned_blockers:
                continue
            if can_block(blocker, attacker):
                moves.append(
                    LegalMove(
                        len(moves),
                        f"{blocker.name} blocks {attacker.name}",
                        "block",
                        entity_id=blocker.uid,
                        target_id=a_uid,
                    )
                )
    return moves


def _cleanup_discard_moves(state: GameState) -> list[LegalMove]:
    player = state.players[state.active_player]
    return [
        LegalMove(i, f"Discard {card.name}", "discard", entity_id=card.uid)
        for i, card in enumerate(player.hand)
    ]


def legal_moves(state: GameState) -> tuple[str, list[LegalMove]]:
    if state.terminal:
        return "terminal", []

    if state.phase == Phase.MULLIGAN:
        return "mulligan", [LegalMove(1, "keep hand", "keep")]

    if state.phase != Phase.PLAY:
        return "wait", []

    if state.step == TurnStep.CLEANUP and len(state.players[state.active_player].hand) > 7:
        return "discard", _cleanup_discard_moves(state)

    if state.step == TurnStep.DECLARE_ATTACKERS:
        return "attack", _declare_attackers_moves(state)
    if state.step in (TurnStep.POST_ATTACKERS_PRIORITY, TurnStep.POST_BLOCKERS_PRIORITY):
        return "spell", _instant_priority_moves(state)
    if state.step == TurnStep.DECLARE_BLOCKERS:
        return "block", _declare_blockers_moves(state)
    if state.step in INSTANT_PRIORITY_STEPS:
        return "spell", _instant_priority_moves(state)
    if state.step in (TurnStep.MAIN1, TurnStep.MAIN2):
        return "spell", _priority_moves(state)
    if state.step in (TurnStep.COMBAT_DAMAGE, TurnStep.UNTAP, TurnStep.DRAW):
        return "wait", []

    return "wait", []


def _cast_to_stack(state: GameState, player_index: int, card: CardInstance, move: LegalMove) -> None:
    if not _cast_legal(state, player_index, card):
        raise ValueError("illegal cast")
    tmpl = card.template
    target_player = move.target_player
    target_creature_uid = move.target_creature_uid
    target_creature_owner = move.target_creature_owner
    if tmpl.target_kind == TargetKind.OPPONENT:
        target_player = 1 - player_index
    if spell_needs_target_choice(tmpl) and target_player is None and target_creature_uid is None:
        raise ValueError("spell requires a target")

    player = state.players[player_index]
    _pay_mana(player, tmpl.mana_cost)
    player.hand.remove(card)
    state.stack.append(
        StackObject(
            card=card,
            controller=player_index,
            target_player=target_player,
            target_creature_uid=target_creature_uid,
            target_creature_owner=target_creature_owner,
        )
    )
    state.passes_in_row = 0
    state.priority_player = 1 - player_index


def _handle_pass(state: GameState) -> None:
    state.passes_in_row += 1
    if state.passes_in_row < 2:
        state.priority_player = 1 - state.priority_player
        return
    state.passes_in_row = 0
    if state.stack:
        resolve_top(state)
        if state.terminal:
            return
        state.priority_player = state.active_player
        return
    _advance_step(state)


def _advance_step(state: GameState) -> None:
    if state.terminal:
        return

    if state.step == TurnStep.UPKEEP:
        state.step = TurnStep.DRAW
        process_auto_steps(state)
        return

    if state.step == TurnStep.MAIN1:
        state.step = TurnStep.BEGINNING_OF_COMBAT
        state.priority_player = state.active_player
        state.passes_in_row = 0
        return

    if state.step == TurnStep.BEGINNING_OF_COMBAT:
        state.step = TurnStep.DECLARE_ATTACKERS
        state.combat = CombatState()
        state.priority_player = state.active_player
        return

    if state.step == TurnStep.DECLARE_ATTACKERS:
        state.step = TurnStep.POST_ATTACKERS_PRIORITY
        state.priority_player = state.active_player
        state.passes_in_row = 0
        return

    if state.step == TurnStep.POST_ATTACKERS_PRIORITY:
        state.step = TurnStep.DECLARE_BLOCKERS
        state.priority_player = 1 - state.active_player
        state.passes_in_row = 0
        return

    if state.step == TurnStep.DECLARE_BLOCKERS:
        state.step = TurnStep.POST_BLOCKERS_PRIORITY
        state.priority_player = state.active_player
        state.passes_in_row = 0
        return

    if state.step == TurnStep.POST_BLOCKERS_PRIORITY:
        state.step = TurnStep.COMBAT_DAMAGE
        process_auto_steps(state)
        return

    if state.step == TurnStep.MAIN2:
        state.step = TurnStep.END_STEP
        state.priority_player = state.active_player
        state.passes_in_row = 0
        return

    if state.step == TurnStep.END_STEP:
        state.step = TurnStep.CLEANUP
        process_auto_steps(state)
        return


def apply_move(state: GameState, move_id: int) -> GameState:
    decision_type, moves = legal_moves(state)
    if state.terminal:
        return state
    move = next((m for m in moves if m.move_id == move_id), None)
    if move is None:
        raise ValueError(f"illegal move_id {move_id} for {decision_type}")

    game = state.copy()

    if game.phase == Phase.MULLIGAN:
        game.mulligans_done += 1
        if game.mulligans_done >= 2:
            start_play_after_mulligan(game)
        return game

    if move.option_type == "pass":
        if game.step == TurnStep.DECLARE_ATTACKERS:
            _advance_step(game)
            return game
        if game.step == TurnStep.DECLARE_BLOCKERS:
            game.step = TurnStep.POST_BLOCKERS_PRIORITY
            game.priority_player = game.active_player
            game.passes_in_row = 0
            return game
        _handle_pass(game)
        return game

    if move.option_type == "confirm_attackers":
        _advance_step(game)
        return game

    if move.option_type == "attack":
        if game.combat is None:
            game.combat = CombatState()
        uid = move.entity_id
        if uid is None or uid in game.combat.attackers:
            raise ValueError("illegal attack")
        game.combat.attackers.append(uid)
        return game

    if move.option_type == "block":
        assign_blocker(game, move.entity_id, move.target_id)
        return game

    if move.option_type == "discard":
        player = game.players[game.active_player]
        card = _find_in_hand(player, move.entity_id)
        if card is None:
            raise ValueError("illegal discard")
        player.hand.remove(card)
        player.graveyard.append(card)
        process_auto_steps(game)
        return game

    player_index = game.priority_player
    player = game.players[player_index]

    if move.option_type == "land":
        if player_index != game.active_player or not _stack_empty(game) or not _in_main_step(game):
            raise ValueError("illegal land play")
        card = _find_in_hand(player, move.entity_id)
        if card is None or player.land_played_this_turn or card.template.kind != CardKind.LAND:
            raise ValueError("illegal land play")
        player.hand.remove(card)
        card.entered_this_turn = True
        player.battlefield.append(card)
        player.land_played_this_turn = True
        game.passes_in_row = 0
        game.priority_player = 1 - player_index
        return game

    if move.option_type in ("spell", "instant"):
        card = _find_in_hand(player, move.entity_id)
        if card is None:
            raise ValueError("card not in hand")
        _cast_to_stack(game, player_index, card, move)
        return game

    raise ValueError(f"unsupported option_type {move.option_type!r}")
