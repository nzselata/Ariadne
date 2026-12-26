"""Copyable game state for simple Burn vs Goblins."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Optional

from mtg_az.engine.cards import CardTemplate, template_for


class Phase(str, Enum):
    MULLIGAN = "mulligan"
    PLAY = "play"
    TERMINAL = "terminal"


class TurnStep(str, Enum):
    UNTAP = "untap"
    UPKEEP = "upkeep"
    DRAW = "draw"
    MAIN1 = "main1"
    BEGINNING_OF_COMBAT = "beginning_of_combat"
    DECLARE_ATTACKERS = "declare_attackers"
    POST_ATTACKERS_PRIORITY = "post_attackers_priority"
    DECLARE_BLOCKERS = "declare_blockers"
    POST_BLOCKERS_PRIORITY = "post_blockers_priority"
    COMBAT_DAMAGE = "combat_damage"
    MAIN2 = "main2"
    END_STEP = "end_step"
    CLEANUP = "cleanup"


@dataclass
class CardInstance:
    uid: int
    name: str
    tapped: bool = False
    damage: int = 0
    entered_this_turn: bool = False

    @property
    def template(self) -> CardTemplate:
        return template_for(self.name)

    def copy(self) -> CardInstance:
        return replace(self)


@dataclass
class PlayerState:
    library: list[str]
    hand: list[CardInstance] = field(default_factory=list)
    battlefield: list[CardInstance] = field(default_factory=list)
    graveyard: list[CardInstance] = field(default_factory=list)
    life: int = 20
    land_played_this_turn: bool = False

    def copy(self) -> PlayerState:
        return PlayerState(
            library=list(self.library),
            hand=[c.copy() for c in self.hand],
            battlefield=[c.copy() for c in self.battlefield],
            graveyard=[c.copy() for c in self.graveyard],
            life=self.life,
            land_played_this_turn=self.land_played_this_turn,
        )


@dataclass
class StackObject:
    card: CardInstance
    controller: int
    target_player: Optional[int] = None
    target_creature_uid: Optional[int] = None
    target_creature_owner: Optional[int] = None

    def copy(self) -> StackObject:
        return StackObject(
            card=self.card.copy(),
            controller=self.controller,
            target_player=self.target_player,
            target_creature_uid=self.target_creature_uid,
            target_creature_owner=self.target_creature_owner,
        )


@dataclass
class CombatState:
    attackers: list[int] = field(default_factory=list)
    blockers: dict[int, list[int]] = field(default_factory=dict)

    def copy(self) -> CombatState:
        return CombatState(
            attackers=list(self.attackers),
            blockers={k: list(v) for k, v in self.blockers.items()},
        )


@dataclass
class GameState:
    players: tuple[PlayerState, PlayerState]
    active_player: int = 0
    turn: int = 1
    phase: Phase = Phase.MULLIGAN
    step: TurnStep = TurnStep.MAIN1
    mulligans_done: int = 0
    winner: Optional[int] = None
    win_reason: str = ""
    stack: list[StackObject] = field(default_factory=list)
    priority_player: int = 0
    passes_in_row: int = 0
    combat: Optional[CombatState] = None
    extra_combat: bool = False
    _next_uid: int = 1

    def copy(self) -> GameState:
        return GameState(
            players=(self.players[0].copy(), self.players[1].copy()),
            active_player=self.active_player,
            turn=self.turn,
            phase=self.phase,
            step=self.step,
            mulligans_done=self.mulligans_done,
            winner=self.winner,
            win_reason=self.win_reason,
            stack=[s.copy() for s in self.stack],
            priority_player=self.priority_player,
            passes_in_row=self.passes_in_row,
            combat=self.combat.copy() if self.combat else None,
            extra_combat=self.extra_combat,
            _next_uid=self._next_uid,
        )

    @property
    def terminal(self) -> bool:
        return self.phase == Phase.TERMINAL or self.winner is not None

    def deciding_player(self) -> int:
        if self.phase == Phase.MULLIGAN:
            return self.mulligans_done % 2
        if self.step == TurnStep.DECLARE_ATTACKERS:
            return self.active_player
        if self.step == TurnStep.DECLARE_BLOCKERS:
            return 1 - self.active_player
        if self.step == TurnStep.CLEANUP:
            return self.active_player
        return self.priority_player

    def new_uid(self) -> int:
        uid = self._next_uid
        self._next_uid += 1
        return uid

    def draw_card(self, player_index: int) -> None:
        player = self.players[player_index]
        if not player.library:
            self.winner = 1 - player_index
            self.win_reason = "deck_out"
            self.phase = Phase.TERMINAL
            return
        name = player.library.pop()
        player.hand.append(CardInstance(uid=self.new_uid(), name=name))

    def untap_all(self, player_index: int) -> None:
        for card in self.players[player_index].battlefield:
            card.tapped = False

    def clear_entered_flags(self, player_index: int) -> None:
        for card in self.players[player_index].battlefield:
            card.entered_this_turn = False
