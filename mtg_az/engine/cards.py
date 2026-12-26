"""Card templates for the Burn vs Goblins starter pool (simplified rules)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TargetKind(str, Enum):
    NONE = "none"
    OPPONENT = "opponent"
    PLAYER_OR_CREATURE = "player_or_creature"


class CardKind(str, Enum):
    LAND = "land"
    CREATURE = "creature"
    SORCERY = "sorcery"
    INSTANT = "instant"


class CardSpeed(str, Enum):
    SORCERY = "sorcery"
    INSTANT = "instant"


@dataclass(frozen=True)
class CardTemplate:
    name: str
    kind: CardKind
    speed: CardSpeed = CardSpeed.SORCERY
    # Total mana to cast (all generic costs treated as {R} — fine for these mono-red decks).
    mana_cost: int = 0
    power: int = 0
    toughness: int = 0
    haste: bool = False
    flying: bool = False
    defender: bool = False
    target_kind: TargetKind = TargetKind.NONE
    # Effect magnitudes (see effects.py).
    damage_opponent: int = 0
    damage_to_target: int = 0
    damage_all_players_and_creatures: int = 0
    damage_each_non_flying_creature: int = 0
    damage_per_goblin_you_control: int = 0


CARD_REGISTRY: dict[str, CardTemplate] = {
    "Mountain": CardTemplate("Mountain", CardKind.LAND),
    # Burn
    "Blaze": CardTemplate(
        "Blaze",
        CardKind.SORCERY,
        mana_cost=2,
        target_kind=TargetKind.OPPONENT,
        damage_opponent=4,
    ),
    "Burning Fields": CardTemplate("Burning Fields", CardKind.LAND),
    "Earthquake": CardTemplate(
        "Earthquake", CardKind.SORCERY, mana_cost=2, damage_all_players_and_creatures=2
    ),
    "Fire Ambush": CardTemplate(
        "Fire Ambush",
        CardKind.INSTANT,
        speed=CardSpeed.INSTANT,
        mana_cost=2,
        target_kind=TargetKind.PLAYER_OR_CREATURE,
        damage_to_target=2,
    ),
    "Fire Tempest": CardTemplate(
        "Fire Tempest", CardKind.SORCERY, mana_cost=7, damage_each_non_flying_creature=5
    ),
    "Forked Lightning": CardTemplate(
        "Forked Lightning",
        CardKind.INSTANT,
        speed=CardSpeed.INSTANT,
        mana_cost=1,
        target_kind=TargetKind.PLAYER_OR_CREATURE,
        damage_to_target=2,
    ),
    "Lava Axe": CardTemplate(
        "Lava Axe",
        CardKind.SORCERY,
        mana_cost=2,
        target_kind=TargetKind.OPPONENT,
        damage_opponent=3,
    ),
    "Ma Chao, Western Warrior": CardTemplate(
        "Ma Chao, Western Warrior", CardKind.CREATURE, mana_cost=5, power=3, toughness=3
    ),
    "Ogre Berserker": CardTemplate(
        "Ogre Berserker", CardKind.CREATURE, mana_cost=5, power=4, toughness=2, haste=True
    ),
    "Rolling Earthquake": CardTemplate(
        "Rolling Earthquake", CardKind.SORCERY, mana_cost=3, damage_all_players_and_creatures=2
    ),
    "Volcanic Hammer": CardTemplate(
        "Volcanic Hammer",
        CardKind.SORCERY,
        mana_cost=2,
        target_kind=TargetKind.OPPONENT,
        damage_opponent=3,
    ),
    "Wall of Granite": CardTemplate(
        "Wall of Granite", CardKind.CREATURE, mana_cost=3, power=0, toughness=7, defender=True
    ),
    # Goblins
    "Goblin Bully": CardTemplate("Goblin Bully", CardKind.CREATURE, mana_cost=3, power=2, toughness=1),
    "Goblin Cavaliers": CardTemplate(
        "Goblin Cavaliers", CardKind.CREATURE, mana_cost=4, power=3, toughness=2
    ),
    "Goblin Chariot": CardTemplate(
        "Goblin Chariot", CardKind.CREATURE, mana_cost=3, power=2, toughness=2, haste=True
    ),
    "Goblin General": CardTemplate(
        "Goblin General", CardKind.CREATURE, mana_cost=3, power=1, toughness=1
    ),
    "Goblin Glider": CardTemplate(
        "Goblin Glider", CardKind.CREATURE, mana_cost=2, power=1, toughness=1, flying=True
    ),
    "Goblin Piker": CardTemplate("Goblin Piker", CardKind.CREATURE, mana_cost=2, power=2, toughness=1),
    "Goblin Raider": CardTemplate(
        "Goblin Raider", CardKind.CREATURE, mana_cost=2, power=2, toughness=2, haste=True
    ),
    "Goblin War Strike": CardTemplate(
        "Goblin War Strike",
        CardKind.INSTANT,
        speed=CardSpeed.INSTANT,
        mana_cost=1,
        damage_per_goblin_you_control=1,
    ),
    "Hulking Goblin": CardTemplate("Hulking Goblin", CardKind.CREATURE, mana_cost=3, power=2, toughness=2),
    "Raging Goblin": CardTemplate(
        "Raging Goblin", CardKind.CREATURE, mana_cost=1, power=1, toughness=1, haste=True
    ),
    "Relentless Assault": CardTemplate("Relentless Assault", CardKind.SORCERY, mana_cost=4),
}


def template_for(name: str) -> CardTemplate:
    card = CARD_REGISTRY.get(name)
    if card is None:
        raise KeyError(f"Unknown card for simple engine: {name!r}")
    return card
