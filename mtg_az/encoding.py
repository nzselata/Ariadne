"""Converts live bridge JSON (from ForgeClient) or recorded replay steps into the tensors
PolicyValueNet consumes -- one code path for both training and inference so they can never
silently diverge. Encodes state from the DECIDING player's perspective only (mirrors board for
player 2) rather than feeding an absolute seat, and includes only information that's actually
public in Magic (both players' battlefields/graveyards/mana availability; opponent hand
contents are deliberately never encoded). See CARD_FEAT_DIM/SCALAR_DIM comments below for what
each slot carries and why it was added."""

from __future__ import annotations

import contextlib

from collections import Counter
from typing import Any

import numpy as np
import torch

from mtg_az.embeddings import CardEmbeddingTable

MAX_CARDS = 20
MAX_ACTIONS = 512

# Decision types whose priors come from net.score_candidates (per-candidate entity embedding)
# instead of the flat MAX_ACTIONS policy head.
#
# *** ONE DEFINITION. IT LIVES HERE BECAUSE THE TWO COPIES DRIFTED AND NOTHING NOTICED. ***
# dataset.py and az_search.py each held their own frozenset, az_search's under a comment saying it
# "must match mtg_az.dataset.CANDIDATE_DECISION_TYPES". On 2026-08-02 dataset gained target,
# discard and mulligan_bottom; az_search was not updated, and the two sides then did OPPOSITE things
# with the same name for a month:
#   * training (dataset -> train_large's `policy_loss(..., exclude=is_candidate)`) EXCLUDED those
#     three types from the flat head's loss, training them only through score_candidates;
#   * serving (self_play, importing az_search's shorter copy) routed them TO the flat head.
# So those decisions were made by an output that was deliberately never trained on them -- the exact
# "always slot 0" positional prior that admitting them to score_candidates was meant to fix. Nothing
# raised: the shapes match and the priors are plausible floats.
CANDIDATE_DECISION_TYPES = frozenset({
    "spell", "combat_attack", "combat_block", "target", "discard", "mulligan_bottom",
    # zone_change (library search: tutors, land fetch) added 2026-08-05. The decision is ENTIRELY
    # "which card", so the flat policy head -- which reads a fixed move_id slot, i.e. "what usually
    # occupies slot k" -- is exactly the wrong instrument: it sees a position, never a card. Every
    # option here names a card, so it belongs on the head that scores card embeddings.
    #
    # Works without any new machinery because a library card is on no battlefield, so
    # resolve_candidate_slots falls back to the recorded card_name and carries zero live features --
    # the same path a spell cast from hand already takes (see test_candidate_builders_agree's
    # test_primary_resolves_by_recorded_name_when_not_on_board).
    "zone_change",
    # scry / scry_order / surveil_order added 2026-08-05, same rule: the options name CARDS.
    #
    #   scry        "Put Excommunicate on top or bottom?" -- ONE card, two options that differ only
    #               by option_type (scry_top / scry_bottom). The flat head can learn the positional
    #               habit here ("slot 1 is top") because the binary is consistent, which is why this
    #               is less broken than zone_change was -- but it can only ever learn a GLOBAL keep
    #               rate, never "keep a land when I am short on lands", because it never sees which
    #               card it is deciding about.
    #   scry_order  "Which card goes on top?" -- different cards, so the flat head is meaningless.
    #   surveil_order  the same decision with a graveyard instead of a bottom; absent from these
    #               sets, included so it does not have to be discovered later by a warn-once.
    #
    # scry_order and surveil_order stay in SEARCH_EXCLUDE -- being candidate-SCORED and being
    # SEARCHED are independent, and mulligan_bottom is already both excluded from search and scored
    # here. The card is in the library, so the primary resolves by recorded name exactly as above.
    "scry", "scry_order", "surveil_order",
})
# Zones fed to the net: my hand, my board, opp board, stack, my graveyard, opp graveyard.
# Graveyards were dropped entirely until it was noticed the net can't see what a Gravedigger-style
# effect is even choosing from -- both graveyards are fully PUBLIC zones in Magic (unlike hands),
# so there's no hidden-info reason to omit them. Opp hand contents remain deliberately unencoded.
# my hand, my battlefield, opp battlefield, stack, my graveyard, opp graveyard, my exile, opp exile.
# Exile joined 2026-08-05: it is PUBLIC in Magic, like a graveyard, and it is where a whole class of
# cards lives -- suspended cards accruing counters, adventure halves, "exiled with" payoffs, and
# anything an Oblivion Ring is holding hostage. It was previously emitted as a bare COUNT, so it was
# neither encodable nor subtractable from a player's remaining pool.
NUM_ZONES = 8
# Scalars: my life, opp life, turn, is_my_turn, phase_id, my hand size, my board size,
# opp hand SIZE (public), opp board size, [my: mana total + W/U/B/R/G pips available],
# [opp: mana total + W/U/B/R/G pips available]. Keep NUM_ZONES/SCALAR_DIM in sync with network.py.
#
# is_my_turn replaces two RAW seat numbers (`me`, `active_player`) that used to be fed straight
# through -- every other scalar/zone here is already perspective-relativized (my life vs opp life,
# my hand vs opp hand, ...), so the net never needed its own absolute seat number, only whether
# it's currently the mover's turn. Mana total/pips are new: previously mana availability was only
# INDIRECTLY inferable (untapped-land count via the zone encoder + hand contents via name
# embeddings) -- the value head had no direct signal for it at all. "Pips available" for a color
# counts untapped mana sources that COULD produce that color right now (Forge's own
# AbilityManaPart.canProduce, not a reimplementation of mana-ability rules); a dual source counts
# toward every color it could make. Mana is fully public info (untapped permanents are visible to
# both players), so both sides are encoded, same as hand/board size.
# ...then [my: floating total + W/U/B/R/G/C in the mana pool], APPENDED at the end (21 -> 28).
# Floating mana was invisible to the net on both sides -- neither encoder read the mana pool, so
# "I have {G} up" and "my pool is empty" were the same input, and the value head could not perceive
# a payment already half-made. The `mana` block above counts untapped SOURCES (what could be
# produced); this counts what HAS been. Colorless is included because it is the common surplus (a
# two-mana rock spent on a one-mana spell) and it still pays generic.
#
# Only MY pool: the opponent's is public but empty at every state we ever encode (pools empty at
# end of step, and we never observe a state part-way through their payment), so encoding it would
# spend seven scalars on a constant.
#
# *** THESE SEVEN SLOTS ARE CURRENTLY IDENTICALLY ZERO. DO NOT DELETE THEM. ***
# Measured over a whole corpus's encoded states: 0 non-zero, every slot.
# The reasoning above about the OPPONENT's pool applies to ours as well -- we only encode states at
# decision points, and a pool is empty at every decision point, being non-empty only mid-payment,
# which the bridge never surfaces as a decision. So the block is inert on today's sets and card
# pool. It is kept deliberately, for forward compatibility with interactions that do stop mid-
# payment; the cost is seven constant inputs a trained net zeroes out by itself. Nobody noticed
# they were constant until 2026-08-03 because train_large built the net at scalar_dim=21 and
# _fit_scalars trimmed them off before anything could look (see train_large's note).
#
# Appended rather than inserted so the change is backward-compatible: a checkpoint records its own
# scalar_dim and PolicyValueNet trims a wider vector to it, which leaves an older net reading
# exactly the 21 scalars it was trained on.
#
# ...then [phase ONE-HOT, one slot per PHASE_NAMES entry], APPENDED at the end (28 -> 41).
# The `phase_id` scalar at index 4 is an ORDINAL: precombat main is 4/12 = 0.333 and postcombat
# main is 10/12 = 0.833, with all five combat steps wedged between them. Those two are the most
# functionally similar pair in the list -- same legal actions, same priority, differing only in
# whether combat has happened -- yet they sit at opposite ends of the axis, so the net has to carve
# that range into bands to tell "sorcery speed" from "combat step". On one real position, an
# identical hand and empty board evaluated at the two main phases FLIPPED the land choice, and only
# the postcombat pick was right (it cast the one-drop in hand). One position is a hypothesis rather
# than proof the ordinal caused it, but a one-hot costs a handful of scalars and removes the
# confound.
#
# The ordinal is KEPT at index 4, now redundant, purely so the prefix contract holds. Index 4 is
# inside the prefix that every scalar_dim=28 checkpoint trims to and _SCALAR_PREFIX_FLOOR is 21, so
# replacing it in place would let those checkpoints read shifted garbage from index 4 onward and
# score confidently on it -- no shape error, no warning. A new net can learn to ignore it.
# (literal, not len(PHASE_NAMES): that tuple is defined ~90 lines below. Asserted there.)
# ...then [DECISION TYPE one-hot, one slot per DECISION_TYPES entry], APPENDED (41 -> 69).
# See DECISION_TYPES for the measurement that forced it: with decision type only
# INFERRABLE, combat_block rows collapsed into the opponent-turn spell population and
# the net stopped blocking (agreement with Forge on blocks roughly halved).
# (literal, not len(DECISION_TYPES): that tuple is defined ~140 lines below, same as
# PHASE_NAMES above. Asserted there.)
SCALAR_DIM = 103
MANA_COLORS: tuple[str, ...] = ("W", "U", "B", "R", "G")
FLOATING_COLORS: tuple[str, ...] = ("W", "U", "B", "R", "G", "C")


def _mana_scalars(player: dict) -> list[float]:
    """[total, W, U, B, R, G] mana-pip-availability scalars for one player, normalized by /10."""
    mana = player.get("mana") or {}
    return [float(mana.get("total", 0)) / 10.0] + [
        float(mana.get(c, 0)) / 10.0 for c in MANA_COLORS
    ]


def _floating_scalars(player: dict) -> list[float]:
    """[total, W, U, B, R, G, C] mana FLOATING in one player's pool, normalized by /10."""
    pool = player.get("floating") or {}
    return [float(pool.get("total", 0)) / 10.0] + [
        float(pool.get(c, 0)) / 10.0 for c in FLOATING_COLORS
    ]

# Per-card state features appended to each card's NAME embedding, so the net can perceive the
# *current* board instance, not just the card identity. The name embedding already carries the
# card's printed characteristics (via its oracle text), but not its live in-game state.
# Layout: [tapped, power/10, toughness/10, is_creature, can_attack, can_block, damage/10,
#          is_attacking, is_blocking, flying, reach, first_strike]. All zero for padding rows and
# for zone entries that are plain name strings (e.g. some stack items) rather than {name,...}
# objects.
# - tapped: the entire consequence of attacking (a creature that attacked stays on the battlefield
#   -- same name embedding -- but is now tapped and can no longer block). Without it, "attacked
#   with my only flying blocker" and "held it back" were identical net inputs.
# - can_attack/can_block: reuse Forge's OWN CombatUtil eligibility checks (summoning sickness,
#   Defender, pacify-style "can't attack/block" effects, current tapped state) instead of
#   reimplementing MTG rules -- previously a summoning-sick or pacified creature was byte-identical
#   to a normal one.
# - damage: marked combat damage not otherwise visible (getNetToughness stays the printed value).
# - is_attacking/is_blocking: per-card combat-assignment flags. Previously the shared trunk/value
#   head had zero visibility into combat assignments (only the candidate scorer saw one creature
#   at a time) -- "attacked with everything" and "held everything back" looked identical mid-combat.
# - flying/reach/first_strike: LIVE evasion keywords, read from the bridge's `keywords` list rather
#   than inferred from oracle text. Printed keywords are already recoverable from the name
#   embedding, so these earn their slots only where live state DIVERGES from the printed reading --
#   Kargan Dragonrider ("{R}: gains flying until end of turn") appears with and without flying on
#   the battlefield, which no name embedding can distinguish, and a handful of cards vary this
#   way. This does NOT gate legality -- Forge enumerates only legal blocks, so
#   the net cannot make an illegal block either way; the value is in EVALUATION (seeing that a
#   creature is currently unblockable by the ground board).
#   first_strike is the OR of first strike and double strike: both mean "deals damage in the
#   first-strike step", which is the only distinction that changes combat math here. Note M19's
#   welcome decks contain neither, so this slot is all-zero on the current corpus and is carried
#   for wider pools (Foundations, cube) where it does appear.
#   controlled_by_decider (slot 12) is what makes the shared STACK legible. Every other zone
#   encodes ownership by BEING a separate zone, but the stack is one zone holding both players'
#   spells, so without this the net sees "a removal spell is on the stack" and cannot tell whether
#   it answers its threat or kills its creature. Fixed per zone elsewhere (1.0 for my hand/board/
#   graveyard, 0.0 for the opponent's), per ENTRY on the stack via controller_seat.
# Slots 13-15, added 2026-08-04: WHAT is already blocking this attacker?
# A boolean "blocked" was tried first and is not enough. Double-blocking turns entirely on what is
# already assigned -- an Ogre held by a 0/4 Wall wants a second blocker to finish it, an Ogre held
# by a 5/5 does not -- and a yes/no cannot express that. So an attacker carries the COUNT of its
# assigned blockers plus their summed power and toughness, which is what "will one more kill it,
# and will it survive" needs. The pairing for the option being SCORED already exists (candidates
# carry primary=blocker, secondary=attacker with full features); what was missing is the state of
# the blocks already committed earlier in the same pick loop.
# The original one-slot version, and why any of this is needed:
# `blocking` says my creature is blocking something; nothing said which attacker it covers, so in
# the declare-blockers pick loop the net saw "my Falcon is blocking" and "Bogstomper is attacking"
# with no link between them. Every terminating "done blocking" row therefore looked like a state
# where blocking was still available and needed, but was labelled pass -- and the net learned to
# pass at block windows almost unconditionally: given ONE blocker and one attacker and a teacher
# who blocked, it still mostly passed, with far more mass on pass than the teacher. Not
# fragmentation (few pass-argmaxes had more summed mass on blocking) and not lost ranking (MRR flat
# while the threshold moved).
# Slots 16-21, added 2026-08-05: ATTACHMENT (auras and equipment).
# The bridge emits ONE fact per card -- `attached_to` (host card id) and `attached_to_player`
# (seat, for auras that enchant a player), -1 for neither. Both ends of the edge are derived here
# by annotate_attachments, so there is a single source of truth on the wire and the two directions
# cannot disagree.
#
# WHY THE LINK AND NOT JUST THE STATS. A creature's CURRENT power/toughness and keywords already
# include what its auras grant (GameSession reports live state, not printed), so the net can see
# that a 2/1 is a 4/3. What it cannot see is WHY: that killing one permanent removes the buff, that
# the aura is a 2-for-1 if the creature dies in response, or that a Pacifism on my creature is the
# opponent's card rather than mine.
#
# THE LINKAGE IS A PER-CARD FEATURE, NOT A GRAPH. Each aura carries WHICH card it is attached to
# (slot 18, the host's slot in its zone) and each host carries what is attached to IT (slots
# 20-21). No separate edge array and no gather -- the pairing rides on the two cards themselves.
# Aggregate counts alone are NOT enough: two auras on two different creatures would encode exactly
# like two auras on one. The aura -> host direction is authoritative, since a host with several
# auras can only summarise them as counts.
#
# HOSTILE, NOT "MINE". Slot 17 asks whether the host belongs to the OPPONENT OF THE CARD'S OWN
# CONTROLLER, which is perspective-free: it means the same thing regardless of which seat is
# deciding. Slot 15 (`mine`) already carries the decider's perspective, so the pair is complete,
# and a perspective-free feature cannot be corrupted by the seat-attribution class of bug that has
# cost this repo several corpora.
#
# *** SLOT 18 IS RESOLVED THROUGH _named_cards, NOT LIST POSITION. ***
# A zone is sorted by (name, tapped, power, toughness) before encoding, so a host slot taken from
# raw list order would point at a DIFFERENT card than the features sitting at that slot -- the same
# silent failure as the positional move-id bug. Ids are used only WITHIN one snapshot, never across
# a clone, because Forge does not guarantee id stability across GameCopier.
#   16 is_attached        -- this card is attached to a permanent or a player
#   17 host_hostile       -- its host belongs to this card's opponent (removal/curse)
#   18 host_slot          -- WHICH card it is attached to: host's slot in its zone (/MAX_CARDS)
#   19 host_is_player     -- the host is a PLAYER, not a permanent (enchant player)
#   20 n_attached_here    -- how many permanents are attached TO this card (/5)
#   21 n_attached_hostile -- how many of those are enemy-controlled (/5)
#
# Slots 23-26, added 2026-08-05: EXILED BY WHAT.
# The same edge idea as attachment, for a different relation. Card.getExiledWith() names the
# permanent responsible, and that permanent decides whether the exiled card ever comes back --
# destroy the Oblivion Ring and the creature returns, so an exiled card is only as gone as its
# exiler is safe. Adventure, craft and suspend payoffs read the same link.
#
# WHY IT NEEDS A ZONE AND ATTACHMENT DOES NOT. An aura's host is always on a battlefield, so slot 18
# is a bare slot index. An exiler can be on a battlefield, in a GRAVEYARD, or itself exiled -- and
# "the Ring that exiled my creature is now in the graveyard" is exactly the case that matters (the
# creature is never coming back). So the reference carries which zone to look in.
#   23 is_exiled       -- this card was exiled BY something (not merely in exile)
#   24 exiled_by_slot  -- the exiler's slot within its zone (/MAX_CARDS)
#   25 exiled_by_zone  -- that zone's index (/NUM_ZONES)
#   26 exiled_by_mine  -- the exiler is controlled by this card's controller
##
# Slot 22, added 2026-08-05: TOTAL COUNTERS on this card (/5).
# One count, not a per-type breakdown -- most cards only ever carry one kind, so the extra width
# would buy very little. +1/+1 counters were ALREADY visible indirectly, because slots 1-2 report
# live power/toughness; what this adds is every counter that changes nothing else the encoder can
# see (charge on an artifact, quest, level). Those were invisible, which meant two such permanents
# fed byte-identical inputs and _dedupe_candidates merged them into a single PUCT arm -- so search
# could not even discover the difference by simulation, because only one arm was ever played out.
# It also separates a 3/3 that got there from a counter from a 3/3 wearing an aura: same stats,
# different answer to removal.
CARD_FEAT_DIM = 74

# Rarity USED to occupy slots 27-31, one-hot over (common, uncommon, rare, mythic, land/special).
# The argument for it was real and is worth keeping: in limited you open one mythic per pack and
# can wheel four commons, so rarity predicts COPY COUNT almost directly, which is the deck head's
# weakest job. It was also already sitting parsed-and-discarded in the edition file the format pool
# is built from.
#
# *** RARITY WAS REMOVED FROM THE ENCODER, 2026-09-04. ***
# It was five one-hot slots filled from a PROCESS-GLOBAL table that only train_large populated, by
# calling load_rarity_table with a hardcoded set list under a first-set-wins rule. Three problems,
# and together they made it the least trustworthy feature in the vector:
#   * an unloaded table is silently all-zero, and this file's own test called that undetectable;
#   * the value depended on the ORDER of that set list, so it was not a function of the game state;
#   * layout_hash could not cover it, so two corpora built with different lists were
#     indistinguishable while their rarity features differed completely.
# It also could not be ported: Forge's Card.getRarity() is the rarity of the PRINTING IN PLAY,
# which is a different quantity from "first set in this list wins". Dropped rather than reconciled.
# Set rarity lives on in mtg_deckbuild, which reads it from the edition files directly.

KEYWORD_SLOT_START = 27
# *** THE ENUMERATED KEYWORDS WERE MISAIMED FOR THIS FORMAT. ***
# On a full M19 corpus: deathtouch, first_strike, menace, lifelink, indestructible, hexproof and
# protection never fire -- the pool contains none of them --
# while the keywords that DO change positions here had no slot at all. Printed keywords survive
# through the card identity vector, so what a slot buys is the GRANTED/dynamic case:
#   haste        Goblin Motivator's `AB$ Pump | KW$ Haste`
#   cant_untap   Sleep applies "doesn't untap during your next untap step" as a HIDDEN keyword to
#                every creature its target controls. It is the most position-changing card in the
#                format and a board tapped down by it was byte-identical to one that will untap.
#   defender     Wall of Mist / Wall of Vines, only implied via can_attack=0 before
#   double_strike / flash  absent from the enumeration entirely
_ENCODED_KEYWORDS = ("deathtouch", "trample", "vigilance", "menace", "lifelink",
                     "indestructible", "hexproof", "protection",
                     "haste", "defender", "double_strike", "cant_untap")


def keyword_flags(card: dict | None) -> list[float]:
    """One flag per _ENCODED_KEYWORDS entry, from the bridge's live keyword list.

    All-zero for a non-creature (the bridge emits `keywords` only where it queried them) and for
    pre-2026-08-01 replays that carry no `keywords` key at all -- in both cases 'no keywords' is
    the truth, but for the old replays it is indistinguishable from 'not recorded', which is why
    those stay quarantined."""
    if not isinstance(card, dict):
        return [0.0] * len(_ENCODED_KEYWORDS)
    kw = {str(k).lower() for k in (card.get("keywords") or ())}
    return [1.0 if k in kw else 0.0 for k in _ENCODED_KEYWORDS]
_RARITY_ORDER = ("C", "U", "R", "M", "L")
# name (lowercased) -> rarity letter. Populated by load_rarity_table(); empty by default so a
# caller that never loads it gets all-zero (unknown) rather than a wrong guess.
_RARITY_TABLE: dict[str, str] = {}


def load_rarity_table(set_codes) -> int:
    """Populate the name -> rarity map from Forge's edition files. Returns the number of cards.

    Idempotent and additive: call it once per process with the sets in play. A card printed at
    different rarities in different sets keeps the FIRST set's rarity, which is a real ambiguity --
    for single-set limited, which is what this corpus is, the first is the right one.
    """
    from mtg_deckbuild.deck_io import format_card_rarity

    for code in set_codes:
        for name, r in format_card_rarity(code).items():
            _RARITY_TABLE.setdefault(str(name).lower(), r)
    return len(_RARITY_TABLE)


def rarity_one_hot(name: str) -> list[float]:
    """5 slots; all zero when the card's rarity is unknown."""
    out = [0.0] * len(_RARITY_ORDER)
    r = _RARITY_TABLE.get((name or "").lower())
    if r in _RARITY_ORDER:
        out[_RARITY_ORDER.index(r)] = 1.0
    elif r == "S":                      # special/bonus sheets sit with land-and-other
        out[4] = 1.0
    return out

# Keys annotate_attachments writes onto battlefield card dicts. Underscore-prefixed because they
# are DERIVED, not from the bridge: anything reading the wire format should ignore them.
_ATT_IS, _ATT_HOSTILE, _ATT_N, _ATT_N_HOSTILE = "_att_is", "_att_hostile", "_att_n", "_att_n_hostile"
_ATT_HOST_SLOT, _ATT_HOST_IS_PLAYER = "_att_host_slot", "_att_host_is_player"
_EX_IS, _EX_BY_SLOT, _EX_BY_ZONE, _EX_BY_MINE = "_ex_is", "_ex_by_slot", "_ex_by_zone", "_ex_by_mine"

# Per-candidate mana-plan features for score_candidates:
#   [has_plan, residual W/U/B/R/G/C after the payment (/10), forgone side effects (/5)]
# Only a candidate that bundles a payment plan ever sets these; every other candidate is all-zero,
# which is why has_plan is a slot of its own -- "no plan" and "a plan leaving nothing" are different
# things and would otherwise encode identically.
#
# Deliberately COARSER than az_search._candidate_key, which keeps the side effects' NAMES: the key
# has to keep tapping a 5/5 distinct from tapping a 1/1 (they get separate PUCT arms and the value
# head prices them), while this feature only has to help the PRIOR point the right way.
PLAN_FEAT_DIM = 8


def plan_feat_vector(c: dict) -> list[float]:
    """The PLAN_FEAT_DIM per-candidate plan features for one candidate dict (all zero if no plan)."""
    residual = c.get("plan_residual") or ()
    if not residual:
        return [0.0] * PLAN_FEAT_DIM
    out = [1.0] + [float(x) / 10.0 for x in list(residual)[:6]]
    out += [0.0] * (7 - len(out))
    out.append(float(c.get("plan_side_effects") or 0) / 5.0)
    return out


# Width self-checks, run once at import. The two asserts this project already had -- SCALAR_DIM
# below and STRUCTURED_DIM in card_features -- are the reason those two constants are the only
# composed widths that have never silently drifted. CARD_FEAT_DIM had none, and card_feat_vector's
# creature branch returns a 13-element LITERAL: change the constant and that literal does not
# follow, producing rows of the wrong width with no error at the point of the mistake.
#
# Both branches of each function are exercised, because the bug shape is a branch that was missed
# when a slot was appended -- not the function as a whole being wrong.
assert len(plan_feat_vector({})) == PLAN_FEAT_DIM, "plan_feat_vector (no plan) != PLAN_FEAT_DIM"
assert len(plan_feat_vector({"plan_residual": [1, 2, 3, 4, 5, 6], "plan_side_effects": 2})) \
    == PLAN_FEAT_DIM, "plan_feat_vector (with plan) != PLAN_FEAT_DIM"


MAX_LIB_CARDS = 60
NUM_LIB_ZONES = 2  # my_library (exact), opp_unseen (deck - visible)

# Canonical phase-name -> id mapping for the "phase_id" scalar (state_to_tensors/state_scalars).
# Previously that scalar was hardcoded to 0 everywhere (training AND inference never populated a
# real value), so the net had zero direct signal distinguishing any phase from any other. Order is
# arbitrary but must stay FIXED once a checkpoint has been trained against it -- changing it would
# silently relabel every phase to a different id for anyone warm-starting from an older checkpoint.
# Any phase string not in this list (older replay format, or a name variant not seen yet) falls
# back to id 0, the same bucket as "unknown/pre-game" -- harmless since it's rare and the model
# still gets a consistent (if uninformative) value rather than an error.
# *** THESE ARE forge.game.phase.PhaseType ENUM NAMES, NOT DISPLAY STRINGS. ***
# They used to be `PhaseType.nameForUi`, which resolves through Localizer against
# res/languages/en-US.properties -- text owned by Forge and translated per locale. Three entries
# did not match ("Draw Step" against Forge's "Draw step", same for Untap and Cleanup) and the
# first-strike damage step was missing: phase_is_Draw Step and phase_is_Cleanup Step never fired,
# and a real share of rows landed in slot 0 -- the same bucket as pre-game/mulligan -- including
# mid-game spell decisions.
#
# The layout guard could not catch it: EncoderLayout compares this tuple against Java's, and both
# carried the same wrong strings. An enum name is compiled in on the Java side, so a rename breaks
# the build instead of the data.
PHASE_NAMES: tuple[str, ...] = (
    "",  # unknown / pre-game / mulligan (no real phase yet)
    "UNTAP",
    "UPKEEP",
    "DRAW",
    "MAIN1",
    "COMBAT_BEGIN",
    "COMBAT_DECLARE_ATTACKERS",
    "COMBAT_DECLARE_BLOCKERS",
    "COMBAT_FIRST_STRIKE_DAMAGE",
    "COMBAT_DAMAGE",
    "COMBAT_END",
    "MAIN2",
    "END_OF_TURN",
    "CLEANUP",
)
_PHASE_NAME_TO_ID = {name: i for i, name in enumerate(PHASE_NAMES)}
_NUM_PHASES = len(PHASE_NAMES)

# SCALAR_DIM is written as a literal above because it is needed before this tuple exists. Adding a
# phase without widening it would silently drop the new phase's one-hot slot off the end of the
# scalar vector, so tie the two together here rather than trusting them to be edited in step.


def phase_onehot(name: str | None) -> list[float]:
    """One slot per phase, 1.0 on the current one. Unknown/pre-game falls in slot 0, the same
    bucket phase_name_to_id uses, so the two representations never disagree."""
    out = [0.0] * _NUM_PHASES
    out[phase_name_to_id(name)] = 1.0
    return out


# *** WHAT KIND OF DECISION IS THIS? *** Slot 0 is "unknown", every other slot is one decision
# type. Until 2026-08-04 this was not an input at all: the net inferred the decision type from
# phase and board state, and where that inference is ambiguous it collapsed.
#
# The measured collapse: repairing `active_player` on combat_block rows (which was simply wrong --
# you block on the opponent's turn) moved those rows from is_my_turn=1 to is_my_turn=0, where they
# became a small minority inside a population that is mostly opponent-turn SPELL windows with a
# very high pass rate. The net learned "is_my_turn=0 -> pass" and stopped blocking: agreement with
# Forge on training block positions roughly halved, choosing a small fraction of the blocks the
# teacher chose. The only thing separating the two populations was a phase one-hot the net had no
# reason to prefer.
#
# So decision type is now explicit rather than inferred. This does not encode a bug we hit; it
# removes a bug we can hit again in any set where two decision types share a phase.
DECISION_TYPES: tuple[str, ...] = (
    "unknown",
    "spell", "combat_attack", "combat_block", "target", "discard", "mulligan_bottom",
    "mulligan", "mulligan_scry", "scry", "scry_order", "surveil_order",
    "confirm_trigger", "confirm_pay", "confirm_replacement", "confirm", "binary",
    "cards", "permanents", "reveal", "replacement", "spell_choice",
    "number", "mode", "optional_cost", "color", "colors", "type",
    # Library search (tutors, land fetch): "Select a card from your library", 2-29 options, the
    # chosen card named in the description. Added 2026-08-05 after the warn-once backstop flagged it
    # on the M11-M15/ORI corpus -- M19 welcome decks contain no tutors, so it had never appeared and
    # every such row was being conditioned as "unknown".
    #
    # SEARCHABLE, and already was: searchability is opt-OUT (see self_play.SEARCH_EXCLUDE), and this
    # is not on that list, so no Java change and no effect on the AZ_SEARCH_EXCLUDE parity test.
    # That is the right default -- it is a real multi-option choice, resume_line drives every type
    # uniformly through waitForChoice, and although determinization reshuffles the library the
    # option SET is the same cards (only the order moves), with move ids content-keyed since the
    # positional-move-id fix.
    "zone_change",
)
_DECISION_INDEX = {name: i for i, name in enumerate(DECISION_TYPES)}
_UNKNOWN_DECISION_SEEN: set = set()


def decision_type_onehot(name: str | None, *, warn: bool = True) -> list[float]:
    """One slot per decision type, 1.0 on the current one; slot 0 for absent/unrecognised.

    An absent decision type is NOT silently benign -- it is the conditioning-omission failure this
    project keeps paying for, and it produces plausible wrong numbers rather than an error. So a
    caller that never sets it lands in slot 0 and says so ONCE per distinct value, on stderr. If
    that line appears in a training or serving log, a call site is missing `decision_type` and the
    net is being conditioned on nothing.
    """
    out = [0.0] * len(DECISION_TYPES)
    idx = _DECISION_INDEX.get(name or "", 0)
    if warn and idx == 0 and name not in _UNKNOWN_DECISION_SEEN:
        _UNKNOWN_DECISION_SEEN.add(name)
        import sys as _sys
        import traceback as _tb
        # NAME THE CALLER. Without this the warning says a site forgot but not which, and finding
        # it costs a guess-and-smoke cycle per candidate site -- three of them, the first time.
        # The encoder frames themselves are dropped; what is wanted is the caller that built the
        # state dict.
        _frames = [f for f in _tb.extract_stack()[:-1] if not f.filename.endswith("encoding.py")]
        _where = " <- ".join(f"{f.filename.rsplit(chr(92), 1)[-1]}:{f.lineno}({f.name})"
                             for f in _frames[-3:]) or "?"
        print(f"[encoding] decision_type={name!r} is not in DECISION_TYPES -- encoding it as "
              f"'unknown'. If this is a real type, ADD IT; if it is None, a call site forgot to "
              f"pass decision_type and the net is conditioned on nothing.\n"
              f"[encoding]   called from: {_where}", file=_sys.stderr)
    out[idx] = 1.0
    return out


# THE RACE, appended last (forge.azbridge.RaceFeatures computes them; Java is the only gameplay encoder).
# From the side to act: 1/turns until the opponent's board kills it, 1/turns until its board kills the opponent
# (0 = no clock), who wins the race given whose attack comes next (+1 / -1 / 0), and the clock margin. Each clock is
# simulated turn by turn -- optimal blocks, chump blockers used up, regenerators kept -- the same arithmetic the
# combat solver's race rule uses, read through the combat overlay so a hypothetical board gets its own race.
RACE_SLOT_NAMES: tuple[str, ...] = ("race_my_clock_inv", "race_opp_clock_inv", "race_i_win", "race_margin")

# THIS TURN'S HISTORY, appended after the race: a land drop still available (on my turn), spells each side cast and
# cards I drew this turn, and each side's command-zone effects (Forge implements Fog-type prevention and emblems as
# effect cards there). The value head reads a main-phase board without knowing whether the land drop is spent.
TURN_SLOT_NAMES: tuple[str, ...] = (
    "my_land_drop_left", "my_spells_cast_this_turn", "opp_spells_cast_this_turn", "my_cards_drawn_this_turn",
    "my_command_effects", "opp_command_effects",
)

# The trailing +3 is the sideboard flag and the two format slots below.
_TAIL = 5 + 17 + len(RACE_SLOT_NAMES) + len(TURN_SLOT_NAMES)
assert SCALAR_DIM == 28 + _NUM_PHASES + len(DECISION_TYPES) + _TAIL, (
    f"SCALAR_DIM ({SCALAR_DIM}) must be 28 + len(PHASE_NAMES) + len(DECISION_TYPES) + {_TAIL} "
    f"({28 + _NUM_PHASES + len(DECISION_TYPES) + _TAIL}); a phase or decision type was added or removed without "
    f"updating it.")

# *** THE SCALAR SLOTS, BY NAME. Must mirror state_scalars() in order. ***
#
# A positional layout with the names only in comments cannot be ported, hashed, or reviewed: the
# Java encoder needs to know what slot 34 IS, and `layout_hash` needs something to hash that changes
# when the meaning changes. These names are built from the SAME constants state_scalars uses, so a
# colour or phase added in one place moves both, and the length assert below fails if it does not.
#
# Derived, never hand-counted -- a hand-written spec is a THIRD implementation that can drift from
# the other two, which is the failure this exists to prevent.
SCALAR_SLOT_NAMES: tuple[str, ...] = (
    "my_life", "opp_life", "turn", "is_my_turn", "phase_id",
    "my_hand_size", "my_battlefield_size", "opp_hand_size", "opp_battlefield_size",
    "my_mana_total", *(f"my_mana_{c}" for c in MANA_COLORS),
    "opp_mana_total", *(f"opp_mana_{c}" for c in MANA_COLORS),
    "my_floating_total", *(f"my_floating_{c}" for c in FLOATING_COLORS),
    *(f"phase_is_{n}" for n in PHASE_NAMES),
    *(f"decision_is_{d}" for d in DECISION_TYPES),
    "sideboard_allowed", "deck_size", "is_limited",
    # LIBRARY KNOWLEDGE, added 2026-09-04. How many cards at the top / bottom of my
    # own library I legitimately know, from scry, surveil and the London mulligan.
    # Only MINE: how many the opponent chose to keep on top is private, and encoding
    # it would be reasoning from information no player has.
    "my_known_top", "my_known_bottom",
    # *** AGGREGATES, added 2026-09-08. THE POOLING CANNOT PRODUCE THESE. ***
    # Every zone reaches the trunk as a softmax-weighted MEAN (network.py:569), which is a convex
    # combination and therefore scale-free: one 5/5 and five 5/5s pool to the same vector. Before
    # this, the only cardinality anywhere in the input was four sizes (hand and battlefield, per
    # side) -- no total power, no untapped blocker count, no graveyard or library size, so decking
    # was invisible. Recovering a total from a mean needs a PRODUCT with a count, which is exactly
    # the discrete arithmetic this repo has documented nets failing at.
    #
    # Magic positions are judged on sums: lethal on board, blockers outnumbered, who wins the race.
    # An audit measured the value head reaching well short of its achievable discrimination, with
    # its own error FLAT across the game -- it does not improve where the board becomes decisive,
    # which is the shape this would produce.
    "my_creature_count", "opp_creature_count",
    "my_total_power", "opp_total_power",
    "my_total_toughness_left", "opp_total_toughness_left",
    "my_untapped_creatures", "opp_untapped_creatures",
    "my_lands", "opp_lands",
    # Mana CAPACITY, distinct from the my_mana_* block above, which counts producers untapped RIGHT
    # NOW: opp_mana_total is 0 on a real share of rows where the opponent has a non-empty
    # battlefield -- their lands are tapped from their own turn -- so a tapped-out seven-land board
    # was indistinguishable from a landless one.
    "my_mana_capacity", "opp_mana_capacity",
    "my_graveyard_size", "opp_graveyard_size",
    "my_library_size", "opp_library_size",
    "stack_depth",
    *RACE_SLOT_NAMES,
    *TURN_SLOT_NAMES,
)

assert len(SCALAR_SLOT_NAMES) == SCALAR_DIM, (
    f"SCALAR_SLOT_NAMES has {len(SCALAR_SLOT_NAMES)} entries but SCALAR_DIM is {SCALAR_DIM}; "
    f"state_scalars() and the names have diverged. The first 28 are the base prefix -- see the "
    f"assert above -- and everything after is the two one-hots plus three format flags."
)

assert len(set(SCALAR_SLOT_NAMES)) == len(SCALAR_SLOT_NAMES), (
    "duplicate scalar slot names; a name is an identity and two slots cannot share one"
)


# Slot 69, added 2026-08-05: IS SIDEBOARDING ALLOWED IN THIS MATCH?
#
# Nothing in the current corpus sets it -- `collect_forge_pure` plays a fixed 40 against a fixed 40,
# so every row is 0.0 and the flag is inert. It exists now, rather than later, because it changes
# what the OTHER predictions mean, and adding it after training would silently redefine them.
#
# Specifically, it conditions the deck head (see network.deck_head and belief.DeckPrior): with
# sideboarding off, a card seen in an earlier game of the match is nearly certain to still be in the
# deck; with it on, the cards most likely to have been CUT are exactly the ones that underperformed
# against us, which are the ones we saw. Those are opposite inferences from the same evidence, and a
# net with no way to tell the two regimes apart has to average them -- learning neither.
#
# So a corpus WITH sideboarding can be mixed with this one without poisoning it: the flag separates
# the regimes. Collecting matches (rather than independent games) is what makes it non-inert; see
# the note in collect_forge_pure.round_robin about decks being fixed across games_per_match.
SIDEBOARD_ALLOWED_SLOT = SCALAR_SLOT_NAMES.index("sideboard_allowed")

# Slots 70-71, added 2026-08-05: WHAT FORMAT IS THIS?
#
# `lambda` from the deck head means EXPECTED COPIES, which is not a format-free quantity: a good
# spell is 1 copy in a 40-card limited deck and 4 in a 60-card constructed one, and basics run ~9
# of a single type in limited against ~4 each of two in constructed. A head that cannot tell the
# regimes apart has to average them.
#
# It matters more than it looks because decode_decklist RENORMALISES to whatever deck_size it is
# handed, so a systematically wrong lambda still decodes to a plausible, correctly-sized decklist.
# Wrong counts, right total, no error raised -- the conditioning-omission shape that has been the
# costliest bug class in this repo.
#
# Deck size is continuous rather than a 40/60 one-hot so that 41-card and singleton formats are
# representable instead of being forced into the nearest special case; `is_limited` carries the
# conventions that do NOT follow from size (near-singleton spell counts, one dominant basic).
# Both also reach value and policy, which is correct: topdeck equity in a 40-card deck is not the
# same as in a 60.
DECK_SIZE_SLOT = SCALAR_SLOT_NAMES.index("deck_size")
IS_LIMITED_SLOT = SCALAR_SLOT_NAMES.index("is_limited")

# Where each appended block STARTS, exported so nothing has to infer it from SCALAR_DIM.
# Callers used to write `SCALAR_DIM - len(DECISION_TYPES)`, which silently means "the decision-type
# one-hot is the last block" -- true until the sideboard flag was appended after it, at which point
# train_large's block-agreement metric would have read the wrong column and reported a plausible
# wrong number instead of failing. Append-only layouts need an explicit offset, not arithmetic from
# the end.
PHASE_SLOT_START = 28
DECISION_TYPE_SLOT_START = PHASE_SLOT_START + _NUM_PHASES
# Both one-hots are exercised, for the reason given above the plan_feat_vector asserts: the bug
# shape is a slot appended to the tuple while the builder that emits it is not updated.
assert len(decision_type_onehot("combat_block", warn=False)) == len(DECISION_TYPES)
assert len(decision_type_onehot(None, warn=False)) == len(DECISION_TYPES)
assert decision_type_onehot("combat_block", warn=False)[_DECISION_INDEX["combat_block"]] == 1.0
assert decision_type_onehot("x-not-a-type", warn=False)[0] == 1.0, "unknown -> slot 0"


def phase_name_to_id(name: str | None) -> int:
    """Map a Forge phase string (e.g. "Declare Attackers Step") to a small fixed integer id, or 0
    for any variant not in PHASE_NAMES above (same bucket as "unknown")."""
    return _PHASE_NAME_TO_ID.get(name or "", 0)


def _card_sort_key(item: tuple[str, dict | None]) -> tuple:
    name, card = item
    if isinstance(card, dict):
        tapped = 1 if card.get("tapped") else 0
        power = card.get("power") or 0
        toughness = card.get("toughness") or 0
    else:
        tapped = power = toughness = 0
    return (name.lower(), tapped, power, toughness)


# *** THE CANONICAL ORDER IS COMPUTED THREE TIMES PER ZONE PER ROW. ***
# _named_cards has four callers -- zone_card_names, slot_index, zone_feature_matrix and
# state_to_indices -- and encoding one state runs three of them over the SAME list objects.
# Profiled on a single-threaded build: many calls per row against few zones, each doing a sort
# whose key calls str.lower.
#
# The result is a pure function of the list's contents, so it is memoised for the duration of ONE
# encode. Keyed on id(cards): safe only because the memo is scoped -- every list it keys is
# referenced by the live state for the whole scope, so an id cannot be recycled underneath it.
# Outside a scope the memo is None and nothing is cached, which is why this is opt-in per call
# site rather than a module-level lru_cache (that would key on a list, which is unhashable, and
# a global keyed on id() with no lifetime bound is exactly how a stale-entry bug is written).
#
# annotate_attachments mutates the card DICTS after slot_index has run. That is fine and is the
# reason this returns the same dict objects rather than copies: the mutation is visible through a
# memoised result too, and none of the sort keys (name/tapped/power/toughness) are touched by it.
_NAMED_MEMO: dict | None = None


@contextlib.contextmanager
def named_cards_memo():
    """Scope within which _named_cards results are reused. Re-entrant; restores the outer memo."""
    global _NAMED_MEMO
    prev = _NAMED_MEMO
    _NAMED_MEMO = {}
    try:
        yield
    finally:
        _NAMED_MEMO = prev


def _named_cards(cards: list, preserve_order: bool = False) -> list[tuple[str, dict | None]]:
    """(name, card_object|None) for each zone entry that has a name, in a CANONICAL order.

    A zone (hand, battlefield, ...) is a SET, not a sequence -- but the zone encoder is a dense
    Linear over concatenated card slots, which is order-VARIANT (slot 0's weights differ from slot
    7's). Without a fixed sort, the exact same board encodes to a DIFFERENT tensor depending on
    incidental object/list order -- confirmed directly: a live root state and a resume_line leaf
    one ply later, for an otherwise-identical board, listed cards in different orders. Sorted only
    by properties already fed to the net (name, tapped, power, toughness) -- deliberately NOT by
    internal card id, which isn't guaranteed stable across a GameCopier clone -- so two encodings
    of the same logical state always match, and reordering two feature-identical copies of a card
    (the common case) is a no-op by construction.

    Shared basis for zone_card_names and the per-card feature extraction so the two are always
    index-aligned (same entries, same order) -- features[i] describes the card whose name is
    embedded at slot i."""
    memo = _NAMED_MEMO
    key = None
    if memo is not None:
        key = (id(cards), bool(preserve_order))
        hit = memo.get(key)
        if hit is not None:
            return hit
    out: list[tuple[str, dict | None]] = []
    for card in cards or []:
        if isinstance(card, str):
            out.append((card, None))
        elif isinstance(card, dict):
            name = card.get("name")
            if name:
                out.append((str(name), card))
    # The canonical sort exists because a zone is a SET and the encoder is order-variant. The
    # STACK is not a set -- it resolves last-in-first-out, so "my removal on top of their creature
    # spell" and the reverse are different positions. Sorting it discarded exactly that. Callers
    # that pass a sequence set preserve_order and keep engine order.
    if not preserve_order:
        out.sort(key=_card_sort_key)
    if key is not None:
        memo[key] = out
    return out


def zone_card_names(cards: list, preserve_order: bool = False) -> list[str]:
    """Extract card names from bridge zone data (strings or {id,name,...} objects)."""
    return [name for name, _ in _named_cards(cards, preserve_order)]


def card_feat_vector(card: dict | None, mine: float = 0.0) -> list[float]:
    """Per-card state features (see CARD_FEAT_DIM's docstring for the full layout) from bridge
    card JSON. `power`/`toughness`/`damage`/`can_attack`/`can_block`/`attacking`/`blocking` are
    present only on creatures (see the bridge's cardJson), and reflect *current* (post-buff,
    post-combat-assignment) state, which the printed-text embedding cannot. All-zero when the
    entry is a bare name string or a non-creature without these fields.

    `keywords` is the bridge's live keyword list (GameSession.TRACKED_KEYWORDS, emitted as
    Keyword.name().toLowerCase(), hence the UNDERSCORED "first_strike"/"double_strike"). Replays
    collected before 2026-08-01 have no `keywords` key at all, which reads as all-zero here rather
    than raising -- those are the quarantined replays-old corpus and must not be mixed in, since
    absent-and-zero is indistinguishable from present-and-false to the net."""
    if not isinstance(card, dict):
        return [0.0] * 15 + [float(mine)] + [0.0] * (CARD_FEAT_DIM - 16)
    tapped = 1.0 if card.get("tapped") else 0.0
    # Attachment slots 16-21. Zero unless annotate_attachments has run over this card's
    # battlefield, which is the truth for a card that is not on a battlefield at all (a spell on
    # the stack, a card in hand) -- those cannot be attached to anything.
    att = [float(card.get(_ATT_IS) or 0.0),
           float(card.get(_ATT_HOSTILE) or 0.0),
           float(card.get(_ATT_HOST_SLOT) or 0.0) / float(MAX_CARDS),
           float(card.get(_ATT_HOST_IS_PLAYER) or 0.0),
           float(card.get(_ATT_N) or 0.0) / 5.0,
           float(card.get(_ATT_N_HOSTILE) or 0.0) / 5.0,
           float(card.get("counters") or 0.0) / 5.0,
           float(card.get(_EX_IS) or 0.0),
           float(card.get(_EX_BY_SLOT) or 0.0) / float(MAX_CARDS),
           float(card.get(_EX_BY_ZONE) or 0.0) / float(NUM_ZONES),
           float(card.get(_EX_BY_MINE) or 0.0)]
    if "power" in card:
        power = float(card.get("power") or 0) / 10.0
        toughness = float(card.get("toughness") or 0) / 10.0
        damage = float(card.get("damage") or 0) / 10.0
        can_attack = 1.0 if card.get("can_attack") else 0.0
        can_block = 1.0 if card.get("can_block") else 0.0
        attacking = 1.0 if card.get("attacking") else 0.0
        blocking = 1.0 if card.get("blocking") else 0.0
        kw = {str(k).lower() for k in (card.get("keywords") or ())}
        flying = 1.0 if "flying" in kw else 0.0
        reach = 1.0 if "reach" in kw else 0.0
        first_strike = 1.0 if ("first_strike" in kw or "double_strike" in kw) else 0.0
        # `blocked` is only meaningful on an attacker; it is false everywhere else, which is the
        # truth rather than a padding value.
        # Only meaningful on an attacker; zero elsewhere, which is the truth rather than padding.
        n_blockers = float(card.get("blocked_by") or 0) / 10.0
        blk_power = float(card.get("blockers_power") or 0) / 10.0
        blk_tough = float(card.get("blockers_toughness") or 0) / 10.0
        return ([tapped, power, toughness, 1.0, can_attack, can_block, damage, attacking, blocking,
                 flying, reach, first_strike, n_blockers, blk_power, blk_tough, float(mine)]
                + att + keyword_flags(card)
                + [1.0 if card.get("summoning_sick") else 0.0]
                + [0.0] * len(CARD_FEAT_LIVE_EXTRA))
    # Non-creature permanents take the attachment slots too -- an aura or equipment IS one, so this
    # branch is where is_attached / host_slot actually fire. `mine` stays at index 15: the layout is
    # append-only, so new slots go after it rather than displacing it.
    return ([tapped] + [0.0] * 14 + [float(mine)] + att + keyword_flags(card) + [0.0]
            + [0.0] * len(CARD_FEAT_LIVE_EXTRA))


# *** LIVE STATE THE CARD VECTOR CANNOT CARRY, appended 2026-09-26 (forge.azbridge.ZoneEncode fills them; the legacy
# card_feat_vector emits zeros). ***
#   eot_power_boost / eot_toughness_boost  the part of power/toughness that ends this turn (a Giant Growth), so a
#                                          post-combat board does not read a pumped creature as permanently big
#   pump_capacity      power the card can add to itself this turn from its controller's untapped, colour-able mana
#                      (firebreathing, shades); a 2/2 Hellhound on six Mountains is an eight-point threat
#   regen_shield / regen_available         a regeneration shield is up / a regeneration is payable now
#   kw_intimidate .. kw_cant_block         evasion and blocking restrictions a card may be GRANTED (an aura, a lord)
#   loyalty            a planeswalker's current loyalty
#   attacks_planeswalker / is_blocked      combat: attacking a walker, not the player; blocked, even once the
#                      blocker is gone (no damage reaches the player then)
#   stack_index / stack_is_activated / stack_is_trigger   stack ORDER (0 = top) and what kind of object it is -- the
#                      zone pool ignores slot order, and an ability read exactly like casting its source card
#   p1p1_counters / m1m1_counters          counters by sign; `counters` alone sums every type
#   attack_prevented / block_prevented     the creature could not attack / block on its controller's NEXT turn, for a
#                      reason other than summoning sickness (an aura like Pacifism, a static). Separate from
#                      is_summoning_sick because sickness always wears off and these do not
#   eot_effect_power / eot_effect_toughness   the part of power/toughness from EFFECTS (a pump spell), not statics;
#                      eot_power_boost also counts static boosts (a lord, an aura), which do not end
#   eot_keyword        a keyword granted by an effect rather than a static
#                      These three sit on the BUFFED creature, so a board where a pump was spent reads as temporary.
#                      Forge keys every effect alike, so the rare effect that outlasts the turn (a permanent grant,
#                      an animated land) reads here too
CARD_FEAT_LIVE_EXTRA: tuple[str, ...] = (
    "eot_power_boost", "eot_toughness_boost", "pump_capacity", "regen_shield", "regen_available",
    "kw_intimidate", "kw_fear", "kw_landwalk", "kw_unblockable", "kw_shroud", "kw_cant_block",
    "loyalty", "attacks_planeswalker", "is_blocked", "stack_index", "stack_is_activated", "stack_is_trigger",
    "p1p1_counters", "m1m1_counters",
    "attack_prevented", "block_prevented", "eot_effect_power", "eot_effect_toughness", "eot_keyword",
    # what its controller can activate right now to save it, by what each save beats (forge.azbridge.Saves): a
    # targeted spell, a destroy, damage, -X/-X, or everything (a blink that keeps it out until the end step)
    "save_targeted", "save_destroy", "save_damage", "save_shrink", "save_all",
    # a bloodthirst card in hand or on the stack whose controller has dealt an opponent damage this turn (its counters
    # would be on), under a combat overlay an opponent's life below the live one; so the policy can learn to hold one
    "bloodthirst_on",
    # ward and prowess as the card has them now, a granted one included (the card vector carries only the printed
    # keywords); ward's cost as mana value /10 and life /10, the larger of each when it has two
    "kw_ward", "ward_mana", "ward_life", "kw_prowess",
)

# *** THE CARD-FEATURE SLOTS, BY NAME. Must mirror card_feat_vector() in order. ***
#
# Same reason as SCALAR_SLOT_NAMES: the Java encoder has to know what slot 27 IS, and layout_hash
# needs something to hash that changes when the meaning changes. Composed from the same constants
# the vector is built from, so a keyword or rarity added in one place moves both.
#
# 16 base + 11 attachment/exile + 5 rarity + 8 keyword = CARD_FEAT_DIM.
CARD_FEAT_SLOT_NAMES: tuple[str, ...] = (
    "tapped", "power", "toughness", "is_creature", "can_attack", "can_block", "damage",
    "is_attacking", "is_blocking", "flying", "reach", "first_strike",
    "n_blockers", "blockers_power", "blockers_toughness", "mine",
    "is_attached", "attached_hostile", "host_slot", "host_is_player",
    "n_attached", "n_attached_hostile", "counters",
    "exiled_is", "exiled_by_slot", "exiled_by_zone", "exiled_by_mine",
    *(f"kw_{k}" for k in _ENCODED_KEYWORDS),
    # *** SUMMONING SICKNESS, added 2026-09-08. *** can_attack conflates it with
    # "tapped" and "wrong phase" -- off-turn, which is a large share of rows, and after the
    # declare-attackers step, every one of those reads as a plain zero. Whether a
    # creature will be able to attack NEXT turn is a different fact from whether it
    # can right now, and only the first is a property of the board.
    "is_summoning_sick",
    *CARD_FEAT_LIVE_EXTRA,
)

assert len(CARD_FEAT_SLOT_NAMES) == CARD_FEAT_DIM, (
    f"CARD_FEAT_SLOT_NAMES has {len(CARD_FEAT_SLOT_NAMES)} entries but CARD_FEAT_DIM is "
    f"{CARD_FEAT_DIM}; card_feat_vector() and the names have diverged."
)

# The layout is APPEND-ONLY and the keyword block's START is load-bearing (KEYWORD_SLOT_START is
# read elsewhere), so pin it here too: an inserted slot would shift the keywords and silently
# redefine every one of them.
assert CARD_FEAT_SLOT_NAMES.index(f"kw_{_ENCODED_KEYWORDS[0]}") == KEYWORD_SLOT_START, (
    f"keyword flags must start at KEYWORD_SLOT_START ({KEYWORD_SLOT_START}); a slot was inserted "
    f"before them rather than appended after."
)

assert len(set(CARD_FEAT_SLOT_NAMES)) == len(CARD_FEAT_SLOT_NAMES), (
    "duplicate card-feature slot names; a name is an identity and two slots cannot share one"
)


# ---------------------------------------------------------------------------
# Packed card features: 28 flag BITS + 12 biased-uint8 quantities, 80 B -> 16 B per card
# ---------------------------------------------------------------------------
# *** THE 40 FLOATS ARE NOT 40 FLOATS' WORTH OF INFORMATION. ***
# card_feat_vector returns exactly two kinds of number, and reading its source says which is which:
# divided by a fixed constant (power/10, counters/5, host_slot/MAX_CARDS). Stored as f16 that was
# 80 bytes a card; stored as bits and small integers it is 16, and the packed form is LOSSLESS --
# more accurate than the f16 it replaces, which cannot represent 0.1 exactly.
#
# Verified on 23.3M card rows from the m19_v4 corpus (zone_feat + both candidate blocks): every one
# of the 28 flag slots holds only {0, 1}, and every quantity slot is an exact integer multiple of
# its denominator, raw range [-2, 19].
#
# CLASSIFICATION COMES FROM THE LAYOUT, NOT FROM SAMPLING THE DATA. A column that happens to be all
# zeros in one corpus looks exactly like a flag that never fired, and would then break the first
# time it held 0.3. The slot lists below are read off card_feat_vector's own construction, and the
# assert underneath fails at import if a newly appended slot is left unclassified -- CARD_FEAT_DIM
# is append-only, so that is the mistake this guards.
CARD_FEAT_FLAG_SLOTS = (
    0, 3, 4, 5, 7, 8, 9, 10, 11, 15,        # tapped, is_creature, combat state, mine
    16, 17, 19, 23, 26,                      # attachment / exile booleans
    27, 28, 29, 30, 31, 32, 33, 34,          # tracked keywords
    35, 36, 37, 38,                          # haste, defender, double_strike, cant_untap
    39,                                      # is_summoning_sick
    43, 44,                                  # regen_shield, regen_available
    45, 46, 47, 48, 49, 50,                  # granted evasion / blocking restrictions
    52, 53, 55, 56,                          # attacks_planeswalker, is_blocked, stack_is_activated, stack_is_trigger
    59, 60, 63,                              # attack_prevented, block_prevented, eot_keyword
    64, 65, 66, 67, 68,                      # save_targeted, save_destroy, save_damage, save_shrink, save_all
    69,                                      # bloodthirst_on
    70, 73,                                  # kw_ward, kw_prowess
)
# slot -> the constant card_feat_vector divided by, so the stored integer is value * denominator.
CARD_FEAT_QUANT_DENOM = {
    1: 10.0, 2: 10.0, 6: 10.0, 12: 10.0, 13: 10.0, 14: 10.0,   # power/toughness/damage/blockers
    18: float(MAX_CARDS), 24: float(MAX_CARDS),                 # host slot, exiled-by slot
    20: 5.0, 21: 5.0, 22: 5.0,                                  # attachment counts, counters
    25: float(NUM_ZONES),                                       # exiled-by zone
    40: 10.0, 41: 10.0, 42: 10.0,                               # end-of-turn boosts, pump capacity
    51: 10.0, 54: 10.0,                                         # loyalty, stack index
    57: 5.0, 58: 5.0,                                           # +1/+1 and -1/-1 counters
    61: 10.0, 62: 10.0,                                         # end-of-turn effect boosts
    71: 10.0, 72: 10.0,                                         # ward's cost: mana value, life
}
CARD_FEAT_QUANT_SLOTS = tuple(sorted(CARD_FEAT_QUANT_DENOM))
CARD_FEAT_FLAG_BYTES = (len(CARD_FEAT_FLAG_SLOTS) + 7) // 8
CARD_FEAT_PACKED_DIM = CARD_FEAT_FLAG_BYTES + len(CARD_FEAT_QUANT_SLOTS)
# Quantities go negative (a -1/-1 creature reads -2 raw), so they are stored biased into uint8
# rather than as int8 -- that keeps the whole packed row one unsigned dtype and removes every
# signed/unsigned reinterpret from the decode path.
CARD_FEAT_QUANT_BIAS = 128

assert sorted(CARD_FEAT_FLAG_SLOTS + CARD_FEAT_QUANT_SLOTS) == list(range(CARD_FEAT_DIM)), (
    "every CARD_FEAT_DIM slot must be classified as a flag or a quantity; a slot appended to "
    "card_feat_vector without being added to one of these lists would be silently dropped by "
    "pack_card_feats and read back as zero")
assert CARD_FEAT_PACKED_DIM != CARD_FEAT_DIM,     "packed and dense widths must differ; unpack_card_feats tells them apart by width"


def pack_card_feats(dense: "np.ndarray") -> "np.ndarray":
    """(..., CARD_FEAT_DIM) float -> (..., CARD_FEAT_PACKED_DIM) uint8. Raises rather than wrapping.

    Both checks matter: a flag slot holding something other than 0/1, or a quantity outside the
    uint8 window, means the layout assumption above has been invalidated. Casting first and
    checking after is how int8 card-edge indices once wrapped silently, so the checks come first.
    """
    a = np.asarray(dense, dtype=np.float32)
    lead = a.shape[:-1]
    flat = a.reshape(-1, CARD_FEAT_DIM)
    flags = flat[:, list(CARD_FEAT_FLAG_SLOTS)]
    # `(x == 0) | (x == 1)` rather than np.isin: isin builds a sorted lookup and was a measurable
    # share of the whole build for a two-value membership test on a small array. The check is per
    # row and has to be nearly free or it stops being worth having.
    binary = (flags == 0.0) | (flags == 1.0)
    if not binary.all():
        bad = [CARD_FEAT_FLAG_SLOTS[j] for j in np.unique(np.nonzero(~binary)[1])]
        raise ValueError(f"card feature slots {bad} are classified as flags but hold non-binary "
                         f"values; fix CARD_FEAT_FLAG_SLOTS rather than the data")
    packed_bits = np.packbits(flags.astype(np.uint8), axis=1)      # (n, CARD_FEAT_FLAG_BYTES)

    denoms = np.array([CARD_FEAT_QUANT_DENOM[j] for j in CARD_FEAT_QUANT_SLOTS], dtype=np.float32)
    raw = np.rint(flat[:, list(CARD_FEAT_QUANT_SLOTS)] * denoms)
    biased = raw + CARD_FEAT_QUANT_BIAS
    if biased.min() < 0 or biased.max() > 255:
        j = int(np.argmax(np.abs(raw - np.clip(raw, -CARD_FEAT_QUANT_BIAS, 255 - CARD_FEAT_QUANT_BIAS))))
        raise ValueError(
            f"quantity out of the uint8 window: raw range [{raw.min():.0f}, {raw.max():.0f}] at "
            f"slot {CARD_FEAT_QUANT_SLOTS[j % len(CARD_FEAT_QUANT_SLOTS)]}. Widen the storage "
            f"dtype; do not clamp.")
    return np.concatenate([packed_bits, biased.astype(np.uint8)],
                          axis=1).reshape(*lead, CARD_FEAT_PACKED_DIM)


_UNPACK_CACHE: dict = {}


def unpack_card_feats(packed: "torch.Tensor") -> "torch.Tensor":
    """(..., CARD_FEAT_PACKED_DIM) uint8 -> (..., CARD_FEAT_DIM) float32. The GPU half of the codec.

    Idempotent on already-dense input, so a caller that runs twice (or a corpus predating the
    codec) is a no-op rather than a corruption.
    """
    if packed.shape[-1] == CARD_FEAT_DIM:
        return packed.float()
    if packed.shape[-1] != CARD_FEAT_PACKED_DIM:
        raise ValueError(f"expected width {CARD_FEAT_PACKED_DIM} or {CARD_FEAT_DIM}, "
                         f"got {packed.shape[-1]}")
    dev = packed.device
    key = (dev,)
    if key not in _UNPACK_CACHE:
        _UNPACK_CACHE[key] = (
            torch.arange(7, -1, -1, device=dev, dtype=torch.uint8),          # packbits is MSB-first
            torch.tensor(CARD_FEAT_FLAG_SLOTS, device=dev, dtype=torch.long),
            torch.tensor(CARD_FEAT_QUANT_SLOTS, device=dev, dtype=torch.long),
            torch.tensor([CARD_FEAT_QUANT_DENOM[j] for j in CARD_FEAT_QUANT_SLOTS],
                         device=dev, dtype=torch.float32),
        )
    shifts, flag_slots, quant_slots, denoms = _UNPACK_CACHE[key]
    lead = packed.shape[:-1]
    u8 = packed if packed.dtype == torch.uint8 else packed.to(torch.uint8)
    bits = (u8[..., :CARD_FEAT_FLAG_BYTES].unsqueeze(-1) >> shifts) & 1
    bits = bits.reshape(*lead, CARD_FEAT_FLAG_BYTES * 8)[..., :len(CARD_FEAT_FLAG_SLOTS)]
    out = torch.zeros(*lead, CARD_FEAT_DIM, dtype=torch.float32, device=dev)
    out[..., flag_slots] = bits.float()
    out[..., quant_slots] = (u8[..., CARD_FEAT_FLAG_BYTES:].float()
                             - CARD_FEAT_QUANT_BIAS) / denoms
    return out


# See the plan_feat_vector self-checks above for why these exist. All three branches: absent card,
# creature (the hardcoded 13-element literal), and non-creature permanent.
assert len(card_feat_vector(None)) == CARD_FEAT_DIM, "card_feat_vector(None) != CARD_FEAT_DIM"
assert len(card_feat_vector({"tapped": False, "power": 2, "toughness": 2, "keywords": ["flying"]})) \
    == CARD_FEAT_DIM, "card_feat_vector (creature branch) != CARD_FEAT_DIM"
assert len(card_feat_vector({"tapped": True})) == CARD_FEAT_DIM, \
    "card_feat_vector (non-creature branch) != CARD_FEAT_DIM"


# Name substituted for a card whose IDENTITY the decider is not entitled to. Deliberately not a
# real card name, so name_to_idx misses it and it lands on the pad embedding row.
FACE_DOWN_NAME = "__face_down__"


def hide_face_down(cards, mine: float) -> list:
    """Blank the NAMES of the opponent's face-down cards, keeping their bodies.

    A face-down card is a real object with public physical state -- a morph is a visible 2/2 that
    can attack and block -- but its IDENTITY is not public. The bridge emits the true name (it is
    the engine, it knows), so anything feeding those names to the embedding matrix hands the net an
    observation no player has. That applies on the BATTLEFIELD as much as in exile: a face-down
    morph sits there for turns.
    
    Only the opponent's are masked. Our own face-down cards are ours -- we knew what we played -- so
    blanking them would discard information we are entitled to. That makes this one of the few
    perspective-DEPENDENT rules in the encoder, which is a known bug source here, so `mine` comes
    from the zone_spec that already computes it rather than being re-derived.

    Features are preserved: the 2/2 body, tapped state and counters stay visible. Only the name
    moves to the pad row.
    """
    if mine or callable(mine):
        return _zone_cards(cards)
    out = []
    for c in _zone_cards(cards):
        if isinstance(c, dict) and c.get("face_down"):
            c = {**c, "name": FACE_DOWN_NAME}
        out.append(c)
    return out


def face_up_cards(zone) -> list:
    """Only the cards in `zone` whose identity is PUBLIC.

    A face-down exiled card (suspend under a cover, "exile face down until", morph) has a name the
    engine knows and the players do not. Subtracting it by name from a remaining-card pool would be
    reasoning from information no player has -- and for the OPPONENT's face-down cards it would be
    a straight leak into belief and determinization. So every "what is provably gone" computation
    filters through here, for BOTH players: symmetric, and never dependent on whose card it is.
    """
    return [c for c in _zone_cards(zone)
            if not (isinstance(c, dict) and c.get("face_down"))]


def _zone_cards(zone) -> list:
    """A zone's card list, tolerating the COUNT-only form older replays used.

    `exile` was an int until 2026-08-05. Encoding a count as an empty zone is the honest reading --
    we genuinely do not know which cards those were -- and it keeps pre-change corpora loadable
    instead of raising deep inside the packer.
    """
    return zone if isinstance(zone, list) else []


# Which seat, RELATIVE to the decider (0 = mine, 1 = theirs), owns each zone index. The stack is
# absent: its entries carry controller_seat per card.
_ZONE_SEAT = {0: 0, 1: 0, 4: 0, 6: 0, 2: 1, 5: 1, 7: 1}


def annotate_attachments(placed: list, where: dict[int, tuple[int, int]]) -> None:
    """Derive both ends of the attachment edge onto each battlefield card, IN PLACE.

    Idempotent and deterministic given the state, so re-running it on the same dict is harmless.
    Mutating rather than threading a context through six card_feat_vector call sites keeps ONE
    definition of the derivation -- and the candidate builders resolve their cards out of these
    very same battlefield dicts, so they inherit it instead of needing a parallel implementation
    that could drift (which is how the block-assignment features nearly went wrong).

    Takes the already-placed (zone, slot, card) walk rather than the raw players list. It used to
    take players and re-sort the battlefields itself, and that was WRONG whenever the opponent had a
    face-down permanent: hide_face_down rewrites the name to __face_down__, which sorts before every
    real card, so the masked order the feature matrix uses and the unmasked order the annotator
    walked disagreed -- and slot 18 then named a different card than the one it meant. Reproduced
    directly with a morph whose true name sorted late: feature said host slot 0, host was at slot 1.
    """
    controller: dict[int, int] = {}
    cards: list[tuple[int, dict]] = []
    for (z, _slot), c in placed:
        seat = _ZONE_SEAT.get(z)
        if seat is None or c.get("id") is None:
            continue
        controller[int(c["id"])] = seat
        if z in (1, 2):                     # battlefields only -- an aura attaches from play
            cards.append((seat, c))
    n_here: dict[int, int] = {}
    n_hostile: dict[int, int] = {}
    for seat, c in cards:
        host = c.get("attached_to")
        if host is None or int(host) < 0:
            continue
        host = int(host)
        n_here[host] = n_here.get(host, 0) + 1
        if controller.get(host, seat) != seat:
            n_hostile[host] = n_hostile.get(host, 0) + 1
    slot_of = {cid: sl for cid, (_z, sl) in where.items()}
    for seat, c in cards:
        host, host_player = c.get("attached_to"), c.get("attached_to_player")
        on_card = host is not None and int(host) >= 0
        on_player = host_player is not None and int(host_player) >= 0
        if on_card:
            hostile = controller.get(int(host), seat) != seat
            host_slot = slot_of.get(int(host), -1)
        elif on_player:
            hostile = int(host_player) != seat
            host_slot = -1
        else:
            hostile, host_slot = False, -1
        cid = int(c["id"]) if c.get("id") is not None else None
        c[_ATT_IS] = 1.0 if (on_card or on_player) else 0.0
        c[_ATT_HOSTILE] = 1.0 if hostile else 0.0
        # A missing host (none, or one that left the battlefield mid-resolution) stores 0, which is
        # only distinguishable from "host in slot 0" via is_attached -- that is why slot 16 exists
        # rather than encoding absence as a sentinel slot value.
        c[_ATT_HOST_SLOT] = float(host_slot) if host_slot >= 0 else 0.0
        c[_ATT_HOST_IS_PLAYER] = 1.0 if (on_player and not on_card) else 0.0
        c[_ATT_N] = float(n_here.get(cid, 0))
        c[_ATT_N_HOSTILE] = float(n_hostile.get(cid, 0))


def annotate_exiled_by(placed: list, where: dict[int, tuple[int, int]]) -> None:
    """Resolve each exiled card's `exiled_with` to its exiler's (zone, slot), IN PLACE.

    Mirrors annotate_attachments, with one structural difference: an aura's host is always on a
    battlefield, but an EXILER can be on a battlefield, in a graveyard, or itself in exile. The
    graveyard case is the one that carries the most meaning -- an Oblivion Ring in the graveyard has
    already given the creature back, or never will -- so the reference records the zone as well as
    the slot.

    Same reason as annotate_attachments for taking the placed walk: the reference and the features
    at the slot it names have to come from one ordering, and the masked one is what the net sees.
    """
    lookup = where                                  # card id -> (zone index, slot), masked order
    controller = {int(c["id"]): _ZONE_SEAT.get(z, 0)
                  for (z, _s), c in placed if c.get("id") is not None}
    for (z, _slot), c in placed:
        if z not in (6, 7):                         # exile zones only
            continue
        seat = _ZONE_SEAT[z]
        ex = c.get("exiled_with")
        if ex is None or int(ex) < 0:
            c[_EX_IS] = 0.0
            c[_EX_BY_SLOT] = c[_EX_BY_ZONE] = c[_EX_BY_MINE] = 0.0
            continue
        at = lookup.get(int(ex))
        c[_EX_IS] = 1.0
        c[_EX_BY_ZONE] = float(at[0]) if at else 0.0
        c[_EX_BY_SLOT] = float(at[1]) if at else 0.0
        # "Mine" relative to the EXILED card's controller, not the decider -- perspective-free,
        # for the same reason attachment uses hostility rather than ownership.
        c[_EX_BY_MINE] = 1.0 if controller.get(int(ex), seat) == seat else 0.0


# ---------------------------------------------------------------------------
# Card-to-card edges, for one round of message passing in the network
# ---------------------------------------------------------------------------
# Attachment and exile are RELATIONS between two specific cards, and a relation cannot be expressed
# in a per-card feature vector. A slot index cannot either: zones are pooled to one vector each
# before the trunk sees them, so "my host is at slot 3" points into a structure that no longer
# exists downstream. And the thing that matters most about an aura is its IDENTITY -- Pacifism and
# Armored Ascension have near-identical features and opposite meanings -- which lives only in the
# name embedding.
#
# So the edges are emitted here as (dst, src) index pairs and consumed in network.encode_state,
# where embeddings exist: each card pools its neighbours' projected vectors and adds them to its
# own. See PolicyValueNet.encode_state for why that update is a ZERO-INITIALISED RESIDUAL.
#
# Both directions of every edge are emitted, derived from the single fact on the wire
# (`attached_to` / `exiled_with`), so the two directions cannot disagree.
MAX_CARD_EDGES = 24
CARD_EDGE_COLS = 5          # [dst_zone, dst_slot, src_zone, src_slot, rel]

# *** EDGES ARE TYPED. AN UNTYPED CHANNEL CONFLATES OPPOSITE FACTS. ***
# `attached_to` (an aura buffing a creature) and `targets` (a removal spell aimed at one) both
# connect the same two slots, and message passing without a relation id makes them the same input.
# The bridge's own stack serialiser makes the point one level down: "a pump spell aimed at my
# creature and one aimed at theirs are opposite facts about the position".
#
# EDGE_REL_TARGETS is why this exists at all. With a 1-ply lookahead that does not RESOLVE, a spell
# sits on the stack and the only thing distinguishing two casts of the same card is which permanent
# it points at -- most multi-candidate spell decisions contain a same-card/different-target group.
# Without this edge those
# candidates encode IDENTICALLY and the value head cannot rank them even in principle.
#
# Append new relations at the end; the ids are stored in cached datasets.
EDGE_REL_ATTACHED = 0
EDGE_REL_EXILED_WITH = 1
EDGE_REL_TARGETS = 2
# *** PLAYER TARGETS ARE AN EDGE TO A LEARNED EMBEDDING, NOT A HAND-CODED FLAG. ***
# A spell on the stack aimed at a PLAYER has no card slot to point at, so the slot-to-slot edge
# cannot express it and the fact was being dropped entirely -- and player targets actually
# OUTNUMBER card targets, so the majority of targeting was invisible.
#
# Rather than adding "targets_self"/"targets_opp" columns to card_feat_vector (a hand-specified
# meaning), these are emitted as a SELF-LOOP on the stacked spell carrying a distinct relation id.
# Message passing then adds `edge_rel_embed[rel]` to that card's vector, so the learned relation
# vector IS the "opponent" embedding -- the net decides what it means, exactly like
# self_target_embed/opponent_target_embed already do for attackers on the candidate-scoring side.
# Perspective-relative, like every other encoded fact: SELF/OPP, never raw seat numbers.
EDGE_REL_TARGETS_SELF = 3
EDGE_REL_TARGETS_OPP = 4
# *** WHICH BLOCKER IS BLOCKING WHICH ATTACKER, added 2026-09-08. ***
# Before this the assignment was UNRECOVERABLE. An attacker carried n_blockers, blockers_power and
# blockers_toughness -- sums -- and a blocker carried only the flag `is_blocking`, with nothing
# saying whom it blocks. With two or more attackers the graph is destroyed: a 2/2 blocking a 5/5 and
# a 2/2 blocking a 1/1 encode identically, and the attackers' aggregates cannot be reattributed.
#
# That makes the STATE after a block ambiguous, which is worse than it sounds -- the return signal
# for every block decision is then partly noise, because V(s') cannot distinguish a good assignment
# from a bad one. It is a plausible reason the per-candidate pairing features measured a null: they
# described the DECISION correctly while the resulting POSITION stayed unrepresentable.
#
# Both directions, because message passing is directional and each side needs the other: the
# blocker must see what it is facing, the attacker what is in front of it.
EDGE_REL_BLOCKS = 5          # blocker -> the attacker it blocks
EDGE_REL_BLOCKED_BY = 6      # attacker -> a creature blocking it
NUM_EDGE_RELATIONS = 7
# The wire key each relation is derived from. `target_id` rides on stack entries only; it can name a
# PLAYER rather than a card, and slot_index maps cards only, so a player-directed spell simply emits
# no edge (dropping it loses a fact, whereas pointing it at a card slot would teach a fiction).
EDGE_KEY_TO_REL = {
    "attached_to": EDGE_REL_ATTACHED,
    "exiled_with": EDGE_REL_EXILED_WITH,
    "target_id": EDGE_REL_TARGETS,
}


def zone_spec_for(state: dict[str, Any], me: int) -> list[tuple[list, Any, bool]]:
    """THE zone layout: one (cards, controlled_by_decider, preserve_order) per zone, in the order
    that IS the wire format -- zone indices are read by the per-zone attention queries, by the
    attachment/exile slot references, and by the card-edge list.

    This exists as one function because the layout was written out four times -- state_to_indices'
    zone_spec, annotate_attachments' slot_of, annotate_exiled_by's lookup, and build_card_edges --
    each re-deriving `me: (1,4,6) / opp: (2,5,7)` and re-running the canonical sort. Four copies of
    a sort is four chances to disagree, and a disagreement here is silent in the worst way: the
    features would describe one card while the reference pointed at another, which is exactly the
    positional-move-id failure that made tree edges resolve to PASSes. Callers that need slots ask
    slot_index() rather than walking zones themselves.

    Ordering is load-bearing and enforced here rather than left to callers. Masking comes FIRST,
    then slots, then annotation: hide_face_down shallow-COPIES the cards it masks and rewrites the
    name, so the masked list sorts differently AND the annotations must land on the copies the spec
    actually holds. Annotating the raw players first gets both wrong at once.
    """
    me = int(me) % 2
    players = state.get("players") or [{}, {}]
    my = players[me] if me < len(players) else {}
    op = players[1 - me] if (1 - me) < len(players) else {}
    # Ownership is fixed by zone everywhere except the stack, which holds BOTH players' spells in
    # resolution order -- so it is tagged per entry from controller_seat and must not be sorted.
    _stack_mine = lambda c: 1.0 if (isinstance(c, dict) and c.get("controller_seat") == me) else 0.0
    spec = [
        (_zone_cards(my.get("hand")), 1.0, False),
        (_zone_cards(my.get("battlefield")), 1.0, False),
        (hide_face_down(op.get("battlefield"), 0.0), 0.0, False),
        (_zone_cards(state.get("stack")), _stack_mine, True),
        (_zone_cards(my.get("graveyard")), 1.0, False),
        (_zone_cards(op.get("graveyard")), 0.0, False),
        # Appended AFTER the graveyards so existing zone indices do not move.
        (_zone_cards(my.get("exile")), 1.0, False),
        (hide_face_down(op.get("exile"), 0.0), 0.0, False),
    ]
    where, placed = slot_index(spec)
    annotate_attachments(placed, where)
    annotate_exiled_by(placed, where)
    return spec


def slot_index(zone_spec: list) -> tuple[dict[int, tuple[int, int]], list]:
    """(card id -> (zone, slot), [((zone, slot), card), ...]) over the canonical, TRUNCATED walk.

    Truncation is part of the contract: a card past MAX_CARDS has no slot, so it is absent from the
    map. Callers must treat a miss as "no reference" and drop the relation -- a slot that outlives
    its referent points at whatever the sort left in that position, which is a confident statement
    about the wrong card.
    """
    where: dict[int, tuple[int, int]] = {}
    placed: list[tuple[tuple[int, int], dict]] = []
    for z, (cards, _mine, preserve) in enumerate(zone_spec):
        for i, (_name, card) in enumerate(_named_cards(cards, preserve)[:MAX_CARDS]):
            if isinstance(card, dict):
                placed.append(((z, i), card))
                if card.get("id") is not None:
                    where[int(card["id"])] = (z, i)
    return where, placed


def edges_from_zone_spec(zone_spec: list, me: int | None = None) -> np.ndarray:
    """(MAX_CARD_EDGES, 4) int32 edge list over one zone_spec. Unused rows are all -1.

    Takes the SPEC rather than the players so it cannot resolve slots against a different layout
    than the one that produced the features -- they are the same object, walked the same way.

    Face-down masking is already applied in the spec, so a card whose identity is hidden contributes
    the pad embedding to its neighbour's message rather than its real name. Building edges from raw
    players would make message passing a side channel around hide_face_down.
    """
    def _player_target_rel(entity_id: int):
        if me is None or entity_id not in (0, 1):
            return None
        return EDGE_REL_TARGETS_SELF if entity_id == (me % 2) else EDGE_REL_TARGETS_OPP

    edges = np.full((MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=np.int32)
    where, placed = slot_index(zone_spec)
    n = 0
    for self_at, card in placed:
        for key, rel in EDGE_KEY_TO_REL.items():
            other = card.get(key)
            if other is None or int(other) < 0:
                continue
            at = where.get(int(other))
            if at is None:
                # *** CARD FIRST, THEN PLAYER. THE ID SPACES OVERLAP. ***
                # target_id names a GameEntity, and the bridge does not say which kind it is.
                # Card ids start at 1 and player ids are seat numbers, so `1` is ambiguous in
                # isolation -- resolved card-first, which is the order Forge itself resolves, so a
                # real card always wins and only a genuinely unmatched id falls through to a seat.
                # (A bridge-side `target_is_player` would remove the ambiguity outright; until then
                # this reads the corpus already on disk without a re-collection.)
                if rel == EDGE_REL_TARGETS and _player_target_rel is not None:
                    prel = _player_target_rel(int(other))
                    if prel is not None and n < MAX_CARD_EDGES:
                        # Self-loop: the message is this card's own vector plus the relation
                        # embedding, so the learned relation vector carries the whole meaning.
                        edges[n] = (self_at[0], self_at[1], self_at[0], self_at[1], prel)
                        n += 1
                continue                        # referent truncated or gone: drop, never repoint
            for dst, src in ((self_at, at), (at, self_at)):   # both directions from one fact
                if n < MAX_CARD_EDGES:
                    edges[n] = (dst[0], dst[1], src[0], src[1], rel)
                    n += 1
    return edges


def build_card_edges(players: list | None, me: int) -> np.ndarray:
    """Edges for a raw players list. Convenience over zone_spec_for + edges_from_zone_spec, for
    callers holding players rather than a state dict."""
    if not players:
        return np.full((MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=np.int32)
    return edges_from_zone_spec(zone_spec_for({"players": players}, me))


def zone_feature_matrix(cards: list, max_cards: int, mine=0.0,
                        preserve_order: bool = False) -> np.ndarray:
    """(max_cards, CARD_FEAT_DIM) float array, index-aligned with zone_card_names/embed_zone.

    `mine` fills the controlled-by-decider slot: a float for zones whose owner is fixed by which
    zone they are, or a callable(card)->float for the stack, where each entry carries its own
    controller_seat.
    """
    feats = np.zeros((max_cards, CARD_FEAT_DIM), dtype=np.float32)
    for i, (_, card) in enumerate(_named_cards(cards, preserve_order)[:max_cards]):
        feats[i] = card_feat_vector(card, mine(card) if callable(mine) else mine)
    return feats


def merge_candidate_state(base: dict | None, cand: dict | None) -> dict | None:
    """Resolve a candidate state that may be a DELTA against `base` (move_id 0's full state).

    The bridge omits any zone a candidate did not change (-Daz.statedelta), because re-serialising
    both players' hand/battlefield/graveyard/exile per candidate was the dominant cost of collecting
    per-candidate states, several times slower than collecting without them.

    *** AN OMITTED ZONE MEANS "UNCHANGED", NEVER "EMPTY". ***
    Those two readings are indistinguishable from the JSON alone, and confusing them would silently
    encode a player as having no battlefield -- a legal, plausible, completely wrong state. The
    bridge therefore stamps `delta: true`, and this function refuses to guess: a state without that
    marker is returned untouched, so a full state can never be accidentally merged and a delta can
    never be accidentally read raw.
    """
    if not cand or not cand.get("delta"):
        return cand                      # already a full state (or absent): nothing to merge
    if not base:
        return None                      # a delta with no base is unusable; drop rather than invent
    out = dict(base)
    for k, v in cand.items():
        if k in ("delta", "players"):
            continue
        out[k] = v
    base_players = base.get("players") or []
    merged = []
    for i, cp in enumerate(cand.get("players") or []):
        bp = dict(base_players[i]) if i < len(base_players) else {}
        bp.update(cp)                    # only the zones the candidate actually changed are present
        merged.append(bp)
    if merged:
        out["players"] = merged
    return out


def bridge_state_to_dict(state: dict, player_index: int) -> dict[str, Any]:
    """Normalize bridge / replay state for encoding from acting player's perspective."""
    players = state.get("players", [{}, {}])
    return {
        "player_index": player_index,
        # *** CARRY deciding_player. ***
        # self_play._deciding_player falls back to `active_player` when this key is absent, and
        # that fallback was silently CORRECT only while combat_block rows wrongly claimed the
        # blocker was the active player. Repairing active_player (2026-08-04) turned the fallback
        # into "encode the board from the ATTACKER's perspective" for every offline block readout.
        # The serving path scored far lower top-1 on block rows than the raw score_candidates
        # path, on the same checkpoint and the same rows.
        # Live states from the bridge already carry deciding_player, so live play was unaffected --
        # this only ever hit replay-driven tooling, which is most of how the net gets judged.
        "deciding_player": state.get("deciding_player", player_index),
        "players": players,
        "stack": state.get("stack", []),
        "life": state.get("life", [20, 20]),
        "turn": state.get("turn", 0),
        "active_player": state.get("active_player", player_index),
        "phase": state.get("phase", ""),
        # Conditioning, not decoration -- see decision_type_onehot. Threaded through
        # the state dict so every caller that builds state the normal way gets it.
        "decision_type": state.get("decision_type"),
    }


def replay_step_to_state(step) -> dict[str, Any]:
    """Build encoder input dict from a stored replay step.

    turn/phase come from the replay step itself (turn was added after it was noticed that this
    function hardcoded turn=0 for every training sample while live inference fed the real turn
    number into the same scalar -- a train/inference distribution mismatch; getattr covers replays
    recorded before the `turn` field existed, which keeps encoding those exactly as before: 0)."""
    board = step.board_summary or {}
    return bridge_state_to_dict(
        {
            "players": board.get("players", [{}, {}]),
            "stack": board.get("stack", []),
            "life": step.life_totals,
            "turn": getattr(step, "turn", 0),
            "active_player": step.active_player,
            "phase": step.phase,
            # The TRAINING half of the decision-type conditioning. Read straight off the recorded
            # move, so every training row is conditioned on the type it actually was. The serving
            # half is in self_play/az_search, and the two must not diverge -- a type present here
            # and absent there is precisely the conditioning-omission failure this input exists to
            # remove, and it would be silent.
            "decision_type": (step.move or {}).get("decision_type"),
        },
        step.player_index,
    )


def state_to_tensors(
    state: dict[str, Any],
    embedder: CardEmbeddingTable,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    me = int(state.get("player_index", 0)) % 2
    opp = 1 - me
    players = state.get("players") or [{}, {}]
    # One definition of the layout, shared with state_to_indices -- and it runs the annotators in
    # the required mask-then-slot-then-annotate order.
    zone_spec = zone_spec_for(state, me)
    my = players[me] if me < len(players) else {}
    op = players[opp] if opp < len(players) else {}

    def zone_tensor(cards: list, mine=0.0, preserve_order: bool = False) -> torch.Tensor:
        emb = embedder.embed_zone(zone_card_names(cards, preserve_order), MAX_CARDS)   # (MAX_CARDS, dim)
        feats = torch.from_numpy(
            zone_feature_matrix(cards, MAX_CARDS, mine, preserve_order)).to(emb.device)  # (MAX_CARDS, F)
        return torch.cat([emb, feats], dim=-1)                                # (MAX_CARDS, dim+F)

    zones = torch.stack([zone_tensor(c, m, o) for c, m, o in zone_spec], dim=0).unsqueeze(0)

    life = state.get("life", [20, 20])
    if not isinstance(life, list):
        life = [20, 20]
    while len(life) < 2:
        life.append(20)
    # Opponent hand COUNT is public and useful (resources available), but its contents are never
    # encoded — that stays hidden. Opp graveyard (a public zone) is encoded above.
    is_my_turn = 1.0 if int(state.get("active_player", -1)) == me else 0.0
    scalars = torch.tensor(
        [
            [
                life[me] / 20.0,
                life[opp] / 20.0,
                state.get("turn", 0) / 50.0,
                is_my_turn,
                float(phase_name_to_id(state.get("phase"))) / max(1, _NUM_PHASES - 1),
                len(my.get("hand", [])) / 10.0,
                len(my.get("battlefield", [])) / 20.0,
                len(op.get("hand", [])) / 10.0,
                len(op.get("battlefield", [])) / 20.0,
                *_mana_scalars(my),
                *_mana_scalars(op),
                *_floating_scalars(my),
                *phase_onehot(state.get("phase")),
            *decision_type_onehot(state.get("decision_type")),
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    return zones, scalars


def _aggregate_scalars(my: dict, op: dict, state: dict[str, Any]) -> list[float]:
    """Counts and sums the attention pool cannot produce; see SCALAR_SLOT_NAMES.

    *** SCALES ARE COPIED FROM THE JAVA ENCODER AND MUST NOT DRIFT. *** Java writes the corpus;
    this path survives for the drafter and for tests. Two encoders describing one vector at
    different scales is a silent mis-encoding that no shape check can catch.
    """
    out: list[float] = []

    def board(side: dict) -> list:
        return side.get("battlefield", []) or []

    def creatures(side: dict) -> list:
        return [c for c in board(side) if _is_creature(c)]

    def lands(side: dict) -> list:
        return [c for c in board(side) if "land" in str(c.get("type", "")).lower()]

    for f, denom in ((lambda s_: len(creatures(s_)), 10.0),
                     (lambda s_: sum(_num(c.get("power")) for c in creatures(s_)), 20.0),
                     (lambda s_: sum(max(0.0, _num(c.get("toughness")) - _num(c.get("damage")))
                                     for c in creatures(s_)), 20.0),
                     (lambda s_: sum(1 for c in creatures(s_) if not c.get("tapped")), 10.0),
                     (lambda s_: len(lands(s_)), 10.0),
                     (lambda s_: len(lands(s_)), 10.0),          # capacity ~ lands on this path
                     (lambda s_: len(s_.get("graveyard", []) or []), 20.0),
                     (lambda s_: float(s_.get("library_size", 0) or 0), 60.0)):
        out.append(f(my) / denom)
        out.append(f(op) / denom)
    out.append(len(state.get("stack", []) or []) / 5.0)
    # Interleaved my/opp above; SCALAR_SLOT_NAMES lists them in that order.
    return out


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _is_creature(card: dict) -> bool:
    return "creature" in str(card.get("type", "")).lower()


def state_scalars(state: dict[str, Any], me: int, my: dict, op: dict) -> np.ndarray:
    """The SCALAR_DIM scalar features, matching state_to_tensors exactly."""
    opp = 1 - me
    life = state.get("life", [20, 20])
    if not isinstance(life, list):
        life = [20, 20]
    while len(life) < 2:
        life.append(20)
    is_my_turn = 1.0 if int(state.get("active_player", -1)) == me else 0.0
    return np.array(
        [
            life[me] / 20.0,
            life[opp] / 20.0,
            state.get("turn", 0) / 50.0,
            is_my_turn,
            float(phase_name_to_id(state.get("phase"))) / max(1, _NUM_PHASES - 1),
            len(my.get("hand", [])) / 10.0,
            len(my.get("battlefield", [])) / 20.0,
            len(op.get("hand", [])) / 10.0,
            len(op.get("battlefield", [])) / 20.0,
            *_mana_scalars(my),
            *_mana_scalars(op),
            *_floating_scalars(my),
            *phase_onehot(state.get("phase")),
            *decision_type_onehot(state.get("decision_type")),
            # 0.0 for every row in today's corpora -- see SIDEBOARD_ALLOWED_SLOT.
            1.0 if state.get("sideboard_allowed") else 0.0,
            # Defaults describe limited, which is every corpus collected so far, so the flags are
            # ACCURATE rather than inert -- an unset format must not read as "constructed".
            float(state.get("deck_size", 40)) / 60.0,
            1.0 if state.get("is_limited", True) else 0.0,
            # *** SEARCH WAS THEIR ONLY CONSUMER, AND SEARCH IS GONE. ***
            # Determinization used these so a scried card stayed where it was put; with the policy
            # deciding directly, the agent was scrying and then unable to see what it had learned.
            # COUNTS, not identities: the library zone already carries what is left in the deck, and
            # "the first K are known" is what the engine actually tracks (GameSession.libKnowledge,
            # stored as counts because a clone preserves zone ORDER but not card ids).
            float(state.get("known_top", 0) or 0.0) / float(MAX_LIB_CARDS),
            float(state.get("known_bottom", 0) or 0.0) / float(MAX_LIB_CARDS),
            # AGGREGATES. Denominators must match forge.azbridge.StateEncoder.aggregates exactly --
            # these two encoders describe ONE feature vector and a scale that disagrees is a silent
            # mis-encoding, not a rounding difference.
            *_aggregate_scalars(my, op, state),
            # THE RACE is computed only by the Java encoder (RaceFeatures: a turn-by-turn block search over
            # keywords, regeneration and the combat overlay, which the board summary does not carry). This legacy
            # encoder emits zeros there, so a Java/Python parity check must leave these slots out.
            *([0.0] * len(RACE_SLOT_NAMES)),
            *([0.0] * len(TURN_SLOT_NAMES)),
        ],
        dtype=np.float32,
    )


def state_to_indices(
    state: dict[str, Any],
    name_to_idx: dict[str, int],
    pad_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Memory-efficient encoding: zone CARD INDICES (NUM_ZONES, MAX_CARDS) + per-card FEATURES
    (NUM_ZONES, MAX_CARDS, CARD_FEAT_DIM) + scalars + card EDGES (MAX_CARD_EDGES, 4).

    Same zone and scalar layout as state_to_tensors, but zones are stored as int indices
    into a shared embedding matrix (gathered at batch time) instead of embedded here, so a
    large dataset holds ~int32*NUM_ZONES*MAX_CARDS per sample instead of a 256-dim float
    tensor per card. Unknown/empty slots use pad_idx (points at the matrix's zero row). The
    per-card feature array is concatenated onto the gathered embeddings at collate time.

    Edges come out of the SAME zone_spec object the features do, so a slot reference and the
    features at that slot cannot describe different cards.
    """
    me = int(state.get("player_index", 0)) % 2
    zone_spec = zone_spec_for(state, me)        # also runs the annotators, in the required order
    players = state.get("players") or [{}, {}]
    my = players[me] if me < len(players) else {}
    op = players[1 - me] if (1 - me) < len(players) else {}
    idx = np.full((NUM_ZONES, MAX_CARDS), pad_idx, dtype=np.int32)
    feat = np.zeros((NUM_ZONES, MAX_CARDS, CARD_FEAT_DIM), dtype=np.float32)
    for z, (cards, mine, preserve) in enumerate(zone_spec):
        named = _named_cards(cards, preserve)
        for i, (name, card) in enumerate(named[:MAX_CARDS]):
            idx[z, i] = name_to_idx.get(name.lower(), pad_idx)
            feat[z, i] = card_feat_vector(card, mine(card) if callable(mine) else mine)
    return (idx, feat, state_scalars(state, me, my, op), edges_from_zone_spec(zone_spec, me))


# ---------------------------------------------------------------------------
# Library / unseen-pool encoding (remaining-deck context for the value head)
# ---------------------------------------------------------------------------

def _names_from_zone(cards: list) -> list[str]:
    """Lowercased card names from a zone's card list (strings or {name,...} dicts)."""
    out: list[str] = []
    for c in cards or []:
        if isinstance(c, str):
            out.append(c.lower())
        elif isinstance(c, dict):
            name = c.get("name")
            if name:
                out.append(str(name).lower())
    return out


def _remaining_cards(deck: Counter, *visible_zones: list) -> list[str]:
    """Decklist (Counter name->count) minus cards visible in the listed zones.
    Returns one lowercased name per remaining copy."""
    remaining = Counter(deck)
    for zone in visible_zones:
        for name in _names_from_zone(zone):
            if name in remaining and remaining[name] > 0:
                remaining[name] -= 1
    return [name for name, count in remaining.items() for _ in range(count) if count > 0]


def library_indices(
    state: dict[str, Any],
    me: int,
    my_deck: Counter,
    opp_deck: Counter | None,
    name_to_idx: dict[str, int],
    pad_idx: int,
) -> np.ndarray:
    """(NUM_LIB_ZONES, MAX_LIB_CARDS) card-name indices.

    Zone 0 = my remaining library (exact: deck - hand - battlefield - graveyard).
    Zone 1 = opponent's unseen pool (deck - battlefield - graveyard; includes their hand,
             since we can't distinguish hand from library).
    """
    opp = 1 - me
    players = state.get("players", [{}, {}])
    my = players[me] if me < len(players) else {}
    op = players[opp] if opp < len(players) else {}

    # EXILE IS SUBTRACTED TOO, FACE-UP ONLY. Until 2026-08-05 exile was emitted as a bare count, so
    # a provably-gone card still counted as drawable in my library and as available in the
    # opponent's unseen pool -- and therefore in the belief head's targets and in what
    # determinization could deal them. A real share of steps had a non-empty exile.
    # Face-down exiled cards are deliberately NOT subtracted: their identity is not public, so
    # removing them by name would be reasoning from information no player has.
    my_lib = _remaining_cards(
        my_deck, my.get("hand", []), my.get("battlefield", []), my.get("graveyard", []),
        face_up_cards(my.get("exile")),
    )
    opp_unseen = _remaining_cards(
        # None -> an empty zone: we do not know their list. See library_to_tensors.
        opp_deck or Counter(), op.get("battlefield", []), op.get("graveyard", []),
        face_up_cards(op.get("exile")),
    )

    result = np.full((NUM_LIB_ZONES, MAX_LIB_CARDS), pad_idx, dtype=np.int32)
    for i, name in enumerate(my_lib[:MAX_LIB_CARDS]):
        result[0, i] = name_to_idx.get(name, pad_idx)
    for i, name in enumerate(opp_unseen[:MAX_LIB_CARDS]):
        result[1, i] = name_to_idx.get(name, pad_idx)
    return result


def library_to_tensors(
    state: dict[str, Any],
    embedder: CardEmbeddingTable,
    device: torch.device,
    my_deck: Counter,
    opp_deck: Counter | None,
) -> torch.Tensor:
    """(1, NUM_LIB_ZONES, MAX_LIB_CARDS, card_dim+card_feat_dim) library context tensor.

    Zone 0 = my remaining library.  Zone 1 = opponent's unseen pool.
    Card features are all zero (library cards are face-down, no visible state).

    `opp_deck` None leaves zone 1 EMPTY, which is the correct encoding when the opponent's list is
    unknown -- closed-decklist play, or before a deck head has been trained to estimate it. Passing
    their real decklist is open-decklist play and must be a deliberate choice by the caller; see
    SelfPlayAgent._lib_zones_for_state.
    """
    me = int(state.get("player_index", 0)) % 2
    opp = 1 - me
    players = state.get("players", [{}, {}])
    my = players[me] if me < len(players) else {}
    op = players[opp] if opp < len(players) else {}

    my_lib = _remaining_cards(
        my_deck, my.get("hand", []), my.get("battlefield", []), my.get("graveyard", []),
    )
    opp_unseen = _remaining_cards(
        opp_deck, op.get("battlefield", []), op.get("graveyard", []),
    )

    lib_zones = []
    for names in [my_lib, opp_unseen]:
        emb = embedder.embed_zone(names[:MAX_LIB_CARDS], MAX_LIB_CARDS)
        pad = torch.zeros(MAX_LIB_CARDS, CARD_FEAT_DIM, device=emb.device)
        lib_zones.append(torch.cat([emb, pad], dim=-1))

    return torch.stack(lib_zones, dim=0).unsqueeze(0).to(device)


# Cap on legal options fed to the candidate scorer for spell/combat_attack/combat_block
# decisions (bundled target expansion can produce many rows -- one per legal target).
MAX_CANDIDATES = 32


def candidates_have_real_entity(candidates: list[dict]) -> bool:
    """False when every candidate has entity_id=-1 AND secondary_entity_id=-1 -- e.g. the combat
    gate stage ("Block this step?": done blocking vs Block), which shares its decision_type
    string ("combat_block"/"combat_attack") with the later pick stage but carries no entity at
    all. score_candidates would then receive IDENTICAL inputs for every option (same hidden
    state, same all-zero primary/secondary embeddings), making the choice unlearnable noise --
    such decisions must stay on the flat MAX_ACTIONS policy head instead."""
    for c in candidates:
        entity_id = c.get("entity_id")
        secondary_id = c.get("secondary_entity_id")
        if (entity_id is not None and int(entity_id) >= 0) or (secondary_id is not None and int(secondary_id) >= 0):
            return True
    return False


def _find_entity_in_board(board_summary: dict | None, entity_id: int | None) -> dict | None:
    """Locate a card dict ({id,name,tapped,power,toughness,...}) anywhere in board_summary
    (either player's hand/battlefield/graveyard, or the stack) by id."""
    if not board_summary or entity_id is None or entity_id < 0:
        return None
    for p in board_summary.get("players", []) or []:
        for zone in ("hand", "battlefield", "graveyard"):
            for c in p.get(zone, []) or []:
                if isinstance(c, dict) and c.get("id") == entity_id:
                    return c
    for c in board_summary.get("stack", []) or []:
        if isinstance(c, dict) and c.get("id") == entity_id:
            return c
    return None


def candidate_entity_repr(
    entity_id: int | None,
    is_player_entity: bool,
    owned_by_decider: bool,
    card_name: str | None,
    board_summary: dict | None,
    name_to_idx: dict[str, int],
    pad_idx: int,
) -> tuple[int, bool, bool, list[float]]:
    """(name_idx, is_player_entity, owned_by_decider, feat_vector) for ONE candidate entity.

    name_idx indexes the shared frozen card-name embedding matrix (see dataset.build_embedding_
    matrix) and is meaningless (left at pad_idx) when is_player_entity is True -- the network
    substitutes its own learned SELF_TARGET_EMBED/OPPONENT_TARGET_EMBED parameter for those rows
    instead of gathering from the frozen matrix. feat_vector is card_feat_vector's [tapped,
    power/10, toughness/10, is_creature] (all zero for player entities and unresolved cards).
    """
    if is_player_entity or entity_id is None or entity_id < 0:
        return pad_idx, is_player_entity, owned_by_decider, [0.0] * CARD_FEAT_DIM
    card = _find_entity_in_board(board_summary, entity_id)
    name = (card or {}).get("name") or card_name or ""
    name_idx = name_to_idx.get(name.lower(), pad_idx) if name else pad_idx
    feat = card_feat_vector(card) if card is not None else [0.0] * CARD_FEAT_DIM
    return name_idx, False, owned_by_decider, feat


def resolve_candidate_slots(candidates: list[dict], board_summary: dict | None,
                           max_candidates: int = MAX_CANDIDATES) -> list[dict]:
    """ONE definition of what a candidate slot contains. Both array builders call this.

    *** WHY THIS EXISTS. *** build_candidate_arrays (training, indexes the catalog-wide embedding
    matrix) and build_candidate_arrays_live (serving, builds a small ad-hoc matrix per decision)
    were two independent implementations of the same extraction. They differ in exactly one thing:
    how a card NAME becomes an index. Everything else -- which entity is primary, which is
    secondary, how features are read, what the ownership and is-player flags mean, plan features --
    was duplicated, and duplicated definitions in this codebase drift. CANDIDATE_DECISION_TYPES and
    SEARCH_EXCLUDE both did, each time with training and serving quietly doing OPPOSITE things
    under the same name, and each time nothing raised because the shapes still matched.

    So the semantics live here and the two builders keep only their index policy. A change to what
    a candidate means now lands on both paths by construction rather than by discipline.

    Returns one record per real candidate (padding is the builders' business):
      move_id, primary_name/primary_card, secondary_name/secondary_card,
      secondary_is_player, secondary_owned, plan_feat.
    `*_card` is the resolved board entry (or None) so each builder can call card_feat_vector
    itself; `*_name` is what to look the embedding up by.
    """
    out: list[dict] = []
    for c in candidates[:max_candidates]:
        p_id = c.get("entity_id")
        p_card = None if p_id is None or p_id < 0 else _find_entity_in_board(board_summary, p_id)
        # card_name is the FALLBACK, not the primary source: the board entry is authoritative
        # because it reflects live state, but a candidate can name a card that is not on the board
        # (casting from hand resolves via the recorded name).
        p_name = (p_card or {}).get("name") or c.get("card_name") or ""

        s_is_player = bool(c.get("secondary_is_player_entity", False))
        s_owned = bool(c.get("secondary_owned_by_decider", True))
        s_id = c.get("secondary_entity_id")
        # A player entity has no card and no name: the net substitutes its learned
        # self/opponent target embedding, selected by secondary_owned.
        s_card = (None if s_is_player or s_id is None or s_id < 0
                  else _find_entity_in_board(board_summary, s_id))
        s_name = "" if s_is_player else ((s_card or {}).get("name") or "")

        out.append({
            "move_id": int(c.get("move_id", -1)),
            "primary_name": p_name, "primary_card": p_card,
            "secondary_name": s_name, "secondary_card": s_card,
            "secondary_is_player": s_is_player, "secondary_owned": s_owned,
            "plan_feat": plan_feat_vector(c),
        })
    return out


def build_candidate_arrays(
    candidates: list[dict],
    board_summary: dict | None,
    name_to_idx: dict[str, int],
    pad_idx: int,
    max_candidates: int = MAX_CANDIDATES,
) -> dict[str, np.ndarray]:
    """Padded per-candidate arrays for one decision's legal-option list (spell/combat_attack/
    combat_block), each entry built from the E2 recorded metadata (move_id, entity_id,
    secondary_entity_id, card_name, *_is_player_entity, *_owned_by_decider).

    Primary entity (the card being cast/the attacker/the blocker) is always the decider's own
    card by construction, so only its name-index/features are encoded -- ownership never varies
    there. Secondary entity (spell target/attack defender/blocked attacker) is the one that needs
    the full owner-aware, possibly-a-player representation.

    Returns a dict of (max_candidates,)-or-(max_candidates, CARD_FEAT_DIM) arrays: move_id,
    primary_idx, primary_feat, secondary_idx, secondary_is_player, secondary_owned,
    secondary_feat, mask (True for the first len(candidates) real slots).
    """
    n = min(len(candidates), max_candidates)
    move_id = np.full((max_candidates,), -1, dtype=np.int64)
    primary_idx = np.full((max_candidates,), pad_idx, dtype=np.int64)
    primary_feat = np.zeros((max_candidates, CARD_FEAT_DIM), dtype=np.float32)
    secondary_idx = np.full((max_candidates,), pad_idx, dtype=np.int64)
    secondary_is_player = np.zeros((max_candidates,), dtype=np.float32)
    secondary_owned = np.zeros((max_candidates,), dtype=np.float32)
    plan_feat = np.zeros((max_candidates, PLAN_FEAT_DIM), dtype=np.float32)
    secondary_feat = np.zeros((max_candidates, CARD_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((max_candidates,), dtype=bool)

    # Semantics from resolve_candidate_slots; this builder adds only its INDEX POLICY -- look the
    # name up in the catalog-wide table, pad when absent.
    for i, slot in enumerate(resolve_candidate_slots(candidates, board_summary, max_candidates)):
        mask[i] = True
        move_id[i] = slot["move_id"]
        plan_feat[i] = slot["plan_feat"]
        pn = slot["primary_name"]
        primary_idx[i] = name_to_idx.get(pn.lower(), pad_idx) if pn else pad_idx
        primary_feat[i] = card_feat_vector(slot["primary_card"]) if slot["primary_card"] else [0.0] * CARD_FEAT_DIM
        sn = slot["secondary_name"]
        secondary_idx[i] = name_to_idx.get(sn.lower(), pad_idx) if sn else pad_idx
        secondary_is_player[i] = 1.0 if slot["secondary_is_player"] else 0.0
        secondary_owned[i] = 1.0 if slot["secondary_owned"] else 0.0
        secondary_feat[i] = card_feat_vector(slot["secondary_card"]) if slot["secondary_card"] else [0.0] * CARD_FEAT_DIM

    return {
        "move_id": move_id,
        "primary_idx": primary_idx,
        "primary_feat": primary_feat,
        "secondary_idx": secondary_idx,
        "secondary_is_player": secondary_is_player,
        "secondary_owned": secondary_owned,
        "secondary_feat": secondary_feat,
        "plan_feat": plan_feat,
        "mask": mask,
    }


def build_candidate_arrays_live(
    candidates: list[dict],
    board_summary: dict | None,
    embedder,
    device: torch.device,
    max_candidates: int = MAX_CANDIDATES,
) -> dict[str, torch.Tensor]:
    """Inference-time counterpart to build_candidate_arrays: builds a small ad hoc embedding
    matrix (one row per distinct card name appearing among this decision's candidates, embedded
    on demand via `embedder.embed_name`) instead of indexing into the training-time catalog-wide
    matrix -- there are only ever a handful of distinct cards per decision, so self-play/search
    never needs the full catalog name_to_idx table. Returns batch-shaped (1, ...) tensors already
    moved to `device`, ready for PolicyValueNet.score_candidates, plus "move_id" (a plain list
    mapping candidate slot -> move_id, for reading back the resulting priors/logits).
    """
    n = min(len(candidates), max_candidates)
    names: list[str] = []
    name_idx: dict[str, int] = {}

    def idx_for(name: str | None) -> int:
        if not name:
            return -1
        key = name.lower()
        if key not in name_idx:
            name_idx[key] = len(names)
            names.append(name)
        return name_idx[key]

    move_id = [-1] * max_candidates
    primary_idx = np.full((max_candidates,), -1, dtype=np.int64)
    primary_feat = np.zeros((max_candidates, CARD_FEAT_DIM), dtype=np.float32)
    secondary_idx = np.full((max_candidates,), -1, dtype=np.int64)
    secondary_is_player = np.zeros((max_candidates,), dtype=np.float32)
    secondary_owned = np.zeros((max_candidates,), dtype=np.float32)
    secondary_feat = np.zeros((max_candidates, CARD_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((max_candidates,), dtype=bool)
    plan_feat = np.zeros((max_candidates, PLAN_FEAT_DIM), dtype=np.float32)

    # Semantics from resolve_candidate_slots -- the SAME call the training builder makes. This
    # builder adds only its INDEX POLICY: intern the name into a per-decision table, since there
    # are only a handful of distinct cards per decision and serving has no catalog-wide matrix.
    for i, slot in enumerate(resolve_candidate_slots(candidates, board_summary, max_candidates)):
        mask[i] = True
        move_id[i] = slot["move_id"]
        plan_feat[i] = slot["plan_feat"]
        primary_idx[i] = idx_for(slot["primary_name"])
        primary_feat[i] = card_feat_vector(slot["primary_card"]) if slot["primary_card"] else [0.0] * CARD_FEAT_DIM
        secondary_is_player[i] = 1.0 if slot["secondary_is_player"] else 0.0
        secondary_owned[i] = 1.0 if slot["secondary_owned"] else 0.0
        secondary_idx[i] = idx_for(slot["secondary_name"])
        secondary_feat[i] = card_feat_vector(slot["secondary_card"]) if slot["secondary_card"] else [0.0] * CARD_FEAT_DIM

    pad_local = len(names)  # extra all-zero row for unresolved/padding slots
    primary_idx[primary_idx < 0] = pad_local
    secondary_idx[secondary_idx < 0] = pad_local

    dim = embedder.dim
    mat = torch.zeros(len(names) + 1, dim, device=device)
    for i, nm in enumerate(names):
        mat[i] = embedder.embed_name(nm).to(device)

    return {
        "embedding_matrix": mat,
        "move_id": move_id,
        "primary_idx": torch.from_numpy(primary_idx).unsqueeze(0).to(device),
        "primary_feat": torch.from_numpy(primary_feat).unsqueeze(0).to(device),
        "secondary_idx": torch.from_numpy(secondary_idx).unsqueeze(0).to(device),
        "secondary_is_player": torch.from_numpy(secondary_is_player).unsqueeze(0).to(device),
        "secondary_owned": torch.from_numpy(secondary_owned).unsqueeze(0).to(device),
        "secondary_feat": torch.from_numpy(secondary_feat).unsqueeze(0).to(device),
        "plan_feat": torch.from_numpy(plan_feat).unsqueeze(0).to(device),
        "mask": torch.from_numpy(mask).unsqueeze(0).to(device),
    }


def build_legal_mask(legal_move_ids: list[int], device: torch.device) -> torch.Tensor:
    mask = torch.zeros(1, MAX_ACTIONS, dtype=torch.bool, device=device)
    for move_id in legal_move_ids:
        if 0 <= move_id < MAX_ACTIONS:
            mask[0, move_id] = True
    if not mask.any() and legal_move_ids:
        mask[0, legal_move_ids[0]] = True
    elif not mask.any():
        mask[0, 0] = True
    return mask


def policy_vector_to_action_target(
    legal_move_ids: list[int],
    policy_probs: list[float],
    device: torch.device,
) -> torch.Tensor:
    """Map per-legal-move policy distribution to fixed action-space target."""
    target = torch.zeros(MAX_ACTIONS, dtype=torch.float32, device=device)
    for move_id, prob in zip(legal_move_ids, policy_probs):
        if 0 <= move_id < MAX_ACTIONS:
            target[move_id] += float(prob)
    total = target.sum()
    if total > 0:
        target /= total
    elif legal_move_ids:
        target[legal_move_ids[0]] = 1.0
    else:
        target[0] = 1.0
    return target


def chosen_move_policy_target(
    legal_move_ids: list[int],
    move_id: int,
    device: torch.device,
) -> torch.Tensor:
    """One-hot policy label for behavioral cloning from a recorded move."""
    probs = [0.0] * len(legal_move_ids)
    for i, legal_id in enumerate(legal_move_ids):
        if legal_id == move_id:
            probs[i] = 1.0
            break
    else:
        if legal_move_ids:
            probs[0] = 1.0
        else:
            probs = [1.0]
    return policy_vector_to_action_target(legal_move_ids, probs, device)


def outcome_value(winner: int | None, player_index: int) -> float:
    if winner is None or winner < 0:
        return 0.0
    return 1.0 if winner == player_index else -1.0


def mc_return_value(
    winner: int | None,
    player_index: int,
    *,
    group_index: int,
    total_groups: int,
    gamma: float = 1.0,
) -> float:
    """Monte Carlo return: terminal outcome propagated backward with optional discount.

    *** THE EXPONENT COUNTS DECISION GROUPS, NOT RECORDED ROWS. ***
    Discounting per stored row asserts that value decays between a decision and a state produced by
    that same decision. That is not a passage of game time -- there is nothing there to discount --
    and it makes the target silently sensitive to how many rows a decision happens to emit.

    The cost of getting this wrong is measured, not hypothetical: gamma<1 over hundreds of raw steps
    shrank the early-game target toward 0, i.e. the value head was TRAINED to say nothing for most
    of every game (its early AUC vs the true winner far below its late AUC). Counting only the real
    decisions restores that target.

    That was fixed once already, but IMPLICITLY: dropping forced single-option steps left the row
    index equal to the decision index, so gamma became per-decision without a knob (see the comment
    in IndexedReplayDataset). The moment one decision emits more than one row -- a post-move state
    fed to the value head, say -- the implicit version re-inflates the exponent and reintroduces the
    whole failure, silently, because nothing about the shape of the data changes. Hence the explicit
    grouping: every row belonging to one decision passes the SAME group_index, so rows within a
    group are undiscounted relative to each other by construction, and adding rows per decision can
    never again require retuning gamma.

    group_index/total_groups are ordinals over DECISIONS. Where each decision emits exactly one row
    they equal the row index and row count, and this is bit-identical to the old per-row behaviour.
    """
    outcome = outcome_value(winner, player_index)
    if outcome == 0.0:
        return 0.0
    groups_to_end = max(0, total_groups - 1 - group_index)
    return outcome * (gamma**groups_to_end)


def td_lambda_targets(
    values_for_mover: "list[float] | np.ndarray",
    player_index: "list[int] | np.ndarray",
    winner: int | None,
    *,
    lam: float = 0.9,
    gamma: float = 1.0,
) -> "np.ndarray":
    """TD(λ) value targets for one full trajectory (a single game's ordered steps).

    Pure Monte-Carlo targets (`mc_return_value`) are the whole game's eventual outcome pinned onto
    every step -- high variance (one noisy trajectory decides every label) and, with a per-step
    discount, heavily compressed mid-game. TD(λ) instead blends the network's own value estimates
    of *future* states (bootstrapping) with that terminal outcome, weighting nearer bootstraps most.
    The 1-step bootstrap term (barely discounted) dominates, so targets stay low-variance AND
    uncompressed, while a genuine value drop after a blunder is preserved (it shows up in V(s')).

    Two-player zero-sum handling: `values_for_mover[i]` is the net's value of state i FROM STEP i's
    OWN deciding player's perspective (`player_index[i]`, the seat about to act). Consecutive steps
    can be the same or different seats (a turn holds many same-seat decisions, then hands over), so
    we convert everything into a single fixed seat-0 frame, run the standard backward TD(λ)
    recursion there (no intermediate rewards; only a terminal reward = the game outcome for seat 0),
    then convert each step's target back to its own mover's perspective to match the value head's
    output convention.

    Args:
        values_for_mover: V(s_i) for each step, in step i's mover perspective (len T).
        player_index: deciding seat (0/1) at each step (len T).
        winner: winning seat (0/1), or None / -1 for a draw.
        lam: TD(λ) trace decay in [0, 1]. λ=1 recovers Monte-Carlo; λ=0 is one-step TD.
        gamma: per-step discount (kept ~1.0; TD(λ)'s near-term bootstrap makes it largely moot).

    Returns:
        np.ndarray of length T: the value target for each step, in that step's mover perspective.
    """
    v = np.asarray(values_for_mover, dtype=np.float64)
    p = np.asarray(player_index, dtype=np.int64)
    t_total = len(v)
    if t_total == 0:
        return np.zeros(0, dtype=np.float32)

    # Everything in a fixed seat-0 frame: negate any value/outcome expressed from seat 1.
    sign = np.where(p == 0, 1.0, -1.0)            # per-step: mover-frame -> seat-0-frame multiplier
    v0 = v * sign                                  # V(s_i) in seat-0 perspective
    z0 = outcome_value(winner, 0)                  # terminal reward in seat-0 perspective (+1/-1/0)

    # Backward TD(λ): G_t = gamma * [ (1-lam) * V0(s_{t+1}) + lam * G_{t+1} ], with the terminal
    # bootstrap V0(s_T) := z0 and G_T := z0 (the true end-of-game value needs no estimate).
    g0 = np.zeros(t_total, dtype=np.float64)
    g_next = z0
    for t in range(t_total - 1, -1, -1):
        boot = z0 if (t + 1) >= t_total else v0[t + 1]
        g = gamma * ((1.0 - lam) * boot + lam * g_next)
        g0[t] = g
        g_next = g

    # Convert each step's seat-0-frame target back to that step's own mover perspective.
    return (g0 * sign).astype(np.float32)


# ---------------------------------------------------------------------------
# Format pool: every card that exists in this format
# ---------------------------------------------------------------------------
# The universe the opponent's decklist is drawn FROM. Every other zone says what has happened; this
# says what could. Estimating "how many Shocks do they have" is meaningless without knowing whether
# Shock is in the set at all, so the deck head needs it -- and it also tells value/policy which
# effects are even possible to play around.
#
# Constant within a format, so it is built once and reused for every decision of a game.
#
# A CAP, not a width. Limited formats are ~250-270 cards (M11 249, ORI 272), but a constructed
# format is far larger -- a Standard rotation is ~8 sets, and the cap has to leave room for that
# rather than silently truncating a format down to its first 400 cards, which would drop most of
# the universe the deck head predicts over and give no error at all.
#
# Raising the cap is free ONLY because the tensor is built at the width actually needed (see
# format_pool_to_tensor's `width`): padding every limited pool out to Standard size would put ~3800
# dead card slots through card_proj per pooled format. The cap bounds a truncation, nothing more.
MAX_FORMAT_CARDS = 4096


_FORMAT_POOL_CACHE: dict[tuple, "torch.Tensor"] = {}


def format_pool_to_tensor(
    names: list[str],
    embedder: "CardEmbeddingTable",
    device: "torch.device",
    format_key: str | None = None,
    width: int | None = None,
) -> "torch.Tensor":
    """(1, width, card_dim+CARD_FEAT_DIM) -- the format's whole card pool, padded.

    *** CONSTANT PER SET. *** The pool does not change between games, or between decisions within a
    game, so this is cached on `format_key` (a set code such as "M11") and built once per process.
    Downstream, the POOLED vector is likewise constant for fixed weights -- see
    PolicyValueNet.pool_format, which is where the expensive half of this lives and where the
    serve-time cache is.

    `width` is the padded card count, defaulting to len(names) (capped at MAX_FORMAT_CARDS). It is
    a parameter rather than the constant because MAX_FORMAT_CARDS has to be big enough for a
    constructed format while limited pools are ~250: padding every pool to the cap would push
    thousands of empty slots through card_proj for nothing. A caller batching several formats
    together passes the max over just those formats.

    Pass format_key=None to bypass the cache (tests, or an ad-hoc pool).

    Card features are all zero: these cards are not in play anywhere, they are possibilities. The
    pool is a SET, so the network pools it permutation-invariantly and the order here is irrelevant
    -- it is truncated rather than sorted for that reason (any sort would imply a priority the
    encoding does not actually use).
    """
    import torch as _t
    names = list(names)[:MAX_FORMAT_CARDS]
    w = int(width) if width is not None else max(1, len(names))
    key = None
    if format_key is not None:
        key = (str(format_key), id(embedder), str(device), w)
        hit = _FORMAT_POOL_CACHE.get(key)
        if hit is not None:
            return hit
    dim = embedder.dim + CARD_FEAT_DIM
    out = _t.zeros(1, w, dim, dtype=_t.float32)
    for i, name in enumerate(names[:w]):
        out[0, i, : embedder.dim] = embedder.embed_name(name)
        # RARITY is the one card feature that is meaningful for a card that is not in play. The
        # rest of the block (tapped, power, damage, attachment) describes board state and stays
        # zero, which is correct: these cards are possibilities, not objects. Rarity is a property
        # of the printing and is exactly the prior the deck head needs for counting copies.
        rar = rarity_one_hot(name)
        if any(rar):
            out[0, i, embedder.dim + RARITY_SLOT_START:
                       embedder.dim + RARITY_SLOT_START + len(rar)] = _t.tensor(rar)
    out = out.to(device)
    if key is not None:
        _FORMAT_POOL_CACHE[key] = out
    return out


# ---------------------------------------------------------------------------
# Serve-side conditioning: ONE definition of what inference must pass the net
# ---------------------------------------------------------------------------

_SERVE_WARNED: set[str] = set()


def encode_state_for_serve(net, state, zones, scalars, embedder, device, *,
                           lib_zones=None, set_code: str | None = None):
    """encode_state with EVERY conditioning input the net was trained with. -> (hidden, ctx, mask).

    *** THE FAILURE THIS PREVENTS IS SILENT. ***
    A net trained with card edges and a format pool, served without them, is a different function --
    and nothing raises: the edge residual is an exact identity with no edges, and the format block
    contributes its zero fallback. Shapes are fine, losses are never computed, the win rate just
    quietly reflects a model that never saw the inputs it was trained on. Three separate serve call
    sites (self_play.candidate_priors, az_search's two belief encodes) each grew their own encode
    call and none of them passed either input.

    So the rule is one function, keyed off what the NET declares -- `use_card_edges`,
    `use_format_pool`, `use_deck_card_ctx` -- rather than off what a caller remembers.

    A missing `set_code` when the net wants a format pool is warned ONCE per process rather than
    passed silently as zeros, because training had a set on every row: zeros at serve would be a
    value the net has literally never seen.
    """
    import torch as _t

    kw = {}
    if lib_zones is not None:
        kw["lib_zones"] = lib_zones
    if getattr(net, "use_card_edges", False):
        edges = build_card_edges(state.get("players"), int(state.get("player_index", 0)))
        kw["card_edges"] = _t.from_numpy(edges).long().unsqueeze(0).to(device)
    if getattr(net, "use_format_pool", False):
        if set_code:
            from mtg_deckbuild.deck_io import format_card_names
            pool = format_pool_to_tensor(format_card_names(set_code), embedder, device,
                                         format_key=str(set_code).upper())
            # Memoised per (format, weights) in eval() mode -- a whole game costs one pooling.
            kw["format_pooled"] = net.pool_format_cached(pool, str(set_code).upper())
        elif "format_pool" not in _SERVE_WARNED:
            _SERVE_WARNED.add("format_pool")
            print("WARNING: net declares a format pool but no set_code was supplied at serve; "
                  "it will be conditioned on zeros, which training never showed it.", flush=True)
    if getattr(net, "use_deck_card_ctx", False):
        hidden, ctx, ctx_mask = net.encode_state(zones, scalars, return_cards=True, **kw)
        return hidden, ctx, ctx_mask
    return net.encode_state(zones, scalars, **kw), None, None


def build_format_pools(set_codes, embedder, device, *, verbose: bool = False) -> dict:
    """{set index -> format pool tensor}, one entry per resolvable set code.

    Lives here rather than in train_large because SIX offline probes needed it and none had it.
    See format_pooled_for_batch for what going without actually does.
    """
    from mtg_deckbuild.deck_io import format_card_names
    pools = {}
    missing = []
    for idx, code in enumerate(list(set_codes or [])):
        names = format_card_names(code)
        if not names:
            missing.append(code)
            continue
        pools[idx] = format_pool_to_tensor(names, embedder, device, format_key=code)
    if verbose:
        print(f"format pool: {len(pools)}/{len(list(set_codes or []))} sets resolved"
              + (f" (missing: {missing})" if missing else ""), flush=True)
    return pools


def format_pooled_for_batch(net, batch, device, format_pools):
    """(batch, pool_dim) format vectors, pooling each DISTINCT format in the batch exactly once.

    *** OMITTING THIS DOES NOT RAISE -- IT ZEROES A BLOCK OF THE TRUNK INPUT. ***
    encode_state, asked for a format pool it was built with but handed nothing, appends a zero
    block of the right WIDTH so the shape stays valid. The net then runs on an input it never saw
    in training, and every number downstream is off a different function. Found in several
    offline probes at once (policy_sharpness, value_calibration, and all four deck tools), which is
    why it is defined once here instead of copied per caller.

    Pooling per ROW would cost more than the whole encode to produce a handful of distinct
    vectors; per distinct format it is nearly free. `.expand()` is NOT a
    substitute -- it is a view, so card_proj still runs over every row.

    Rows whose format is unknown (row_set < 0: any corpus predating the '<SET>:pod<N>' job id) get
    zeros, which is what encode_state contributes anyway -- so those rows are conditioned on
    nothing rather than on some other set's pool.
    """
    import torch as _torch
    if not format_pools or "row_set" not in batch:
        return None
    row_set = batch["row_set"].to(device)
    pool_dim = net.hidden_dim // 2
    out = _torch.zeros(row_set.size(0), pool_dim, device=device)
    present = [int(s) for s in _torch.unique(row_set).tolist() if s >= 0 and s in format_pools]
    if not present:
        return out
    width = max(format_pools[s].size(1) for s in present)
    stack = _torch.zeros(len(present), width, format_pools[present[0]].size(2), device=device)
    for i, s in enumerate(present):
        fp = format_pools[s]
        stack[i, : fp.size(1)] = fp[0]
    pooled = net.pool_format(stack)
    for i, s in enumerate(present):
        out[row_set == s] = pooled[i]
    return out
