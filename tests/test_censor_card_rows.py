"""tools/censor_card_rows.censor: which script lines a Pithing Needle's or a Phyrexian Revoker's censored row drops."""
from tools.censor_card_rows import censor, words_removed

PUMPER = """Name:Test Dragon
ManaCost:4 R R
Types:Creature Dragon
PT:5/5
K:Flying
A:AB$ Pump | Cost$ R | Defined$ Self | NumAtt$ +1 | SpellDescription$ CARDNAME gets +1/+0 until end of turn.
A:AB$ Mana | Cost$ T | Produced$ R | SpellDescription$ Add {R}.
A:AB$ Draw | Cost$ 2 T | NumCards$ 1 | SubAbility$ DBDiscard | SpellDescription$ Draw a card, then discard a card.
SVar:DBDiscard:DB$ Discard | Defined$ You | NumCards$ 1 | Mode$ TgtChoose
SVar:PlayMain1:TRUE
Oracle:Flying
"""

SPELL = """Name:Test Bolt
ManaCost:R
Types:Instant
A:SP$ DealDamage | ValidTgts$ Any | NumDmg$ 3 | SpellDescription$ CARDNAME deals 3 damage to any target.
Oracle:Test Bolt deals 3 damage to any target.
"""

EQUIP = """Name:Test Sword
ManaCost:2
Types:Artifact Equipment
K:Equip:2
S:Mode$ Continuous | Affected$ Creature.EquippedBy | AddPower$ 2 | Description$ Equipped creature gets +2/+0.
Oracle:Equipped creature gets +2/+0.\\nEquip {2}
"""


def test_needle_keeps_mana_abilities_and_drops_the_rest_with_their_chains():
    body, removed = censor(PUMPER, keep_mana=True)
    assert "AB$ Pump" not in body and "AB$ Draw" not in body
    assert "AB$ Mana" in body                       # Needle spares mana abilities
    assert "SVar:DBDiscard" not in body             # reached only by the removed Draw
    assert "SVar:PlayMain1:TRUE" in body            # an AI hint no ability names stays
    assert "K:Flying" in body and "PT:5/5" in body
    assert sum(1 for x in removed if x.startswith("A:")) == 2


def test_revoker_drops_mana_abilities_too():
    body, removed = censor(PUMPER, keep_mana=False)
    assert "AB$ Mana" not in body and "AB$ Pump" not in body
    assert sum(1 for x in removed if x.startswith("A:")) == 3


def test_a_spell_line_is_not_an_activated_ability():
    body, removed = censor(SPELL, keep_mana=False)
    assert removed == [] and body == SPELL


def test_equip_is_an_activated_ability_and_counts_its_words():
    body, removed = censor(EQUIP, keep_mana=True)
    assert "K:Equip" not in body and "S:Mode$ Continuous" in body
    assert removed == ["K:Equip:2"] and words_removed(removed) == 2
