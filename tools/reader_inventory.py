"""What do the card scripts of the pilot's formats use that the one reader (AbilityEffect) does not handle?

Builds on: tools/catalogue_audit (pool_names, card_texts: the pool and its scripts).
"""
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"C:\Users\nadav\Documents\MagicAI")
sys.path.insert(0, str(ROOT))
from tools import catalogue_audit as ca  # noqa: E402

EDITIONS = ["Magic 2010", "Magic 2011", "Magic 2012", "Magic 2013", "Magic 2014", "Magic 2015"]
names = ca.pool_names(EDITIONS)
texts = {n: t for n, t in ca.card_texts().items() if n in names}
reader = (ROOT / "forge-bridge/src/forge/azbridge/AbilityEffect.java").read_text(encoding="utf-8")
handled_api = set(re.findall(r"\bcase ([A-Z][A-Za-z]+)(?=[, ]|\s*->)", reader))
for m in re.finditer(r"case ((?:[A-Z][A-Za-z]+, )+[A-Z][A-Za-z]+) ->", reader):
    handled_api |= {x.strip() for x in m.group(1).split(",")}
no_state = set(re.findall(r'"([A-Za-z]+)"', reader[reader.index("NO_STATE = "):reader.index(";", reader.index("NO_STATE = "))]))
params_read = set(re.findall(r'(?:getParam|hasParam|getParamOrDefault)\("([A-Za-z]+)"', reader))
# parameters that only describe the script or the AI, never what resolution does
DESCRIPTIVE = {"SpellDescription", "StackDescription", "TgtPrompt", "AILogic", "AITgts", "AIPreference", "IsCurse",
               "PrecostDesc", "Cost", "PlayerTurn", "ActivationLimit", "ActivationPhases", "SorcerySpeed",
               "ActivationZone", "AnyPlayer", "PrecostDescription", "CostDesc", "Planeswalker", "Ultimate",
               "AITgtOwnCards", "AITarget", "XColor", "IsPresent", "PresentCompare", "PresentZone", "CheckSVar",
               "SVarCompare", "Condition", "ConditionCheckSVar", "ConditionSVarCompare", "ConditionDefined",
               "ConditionPresent", "ConditionCompare", "SubAbility", "Execute", "Defined", "ValidTgts", "TargetMin",
               "TargetMax", "TargetType", "TargetUnique", "TargetsWithSameController", "TargetsWithDifferentControllers",
               "Activator", "OpponentTurn", "GameActivationLimit", "Announce", "AnnounceType", "AdditionalDesc",
               "ShowCurrentCard", "References", "Hidden", "Origin", "Destination", "NumAtt", "NumDef", "KW",
               "NumDmg", "Amount", "NumCards", "LifeAmount", "CounterType", "CounterNum", "TokenScript",
               "TokenAmount", "TokenOwner", "ValidCards", "ValidPlayers", "Duration", "StaticAbilities",
               "Triggers", "ReplacementEffects", "RememberObjects", "Choices", "UnlessCost", "UnlessPayer",
               "DividedAsYouChoose", "DivideEvenly", "Mode", "Event", "ValidCard", "Description", "TriggerZones",
               "TriggerDescription", "ActiveZones", "Affected", "AddPower", "AddToughness", "AddKeyword"}
api_cards = defaultdict(set)
trig_cards = defaultdict(set)
stat_cards = defaultdict(set)
repl_cards = defaultdict(set)
param_cards = defaultdict(set)
kw_cards = defaultdict(set)
for n, t in texts.items():
    for line in t.splitlines():
        for api in re.findall(r"(?:AB|SP|DB)\$ ?([A-Za-z]+)", line):
            api_cards[api].add(n)
        if line.startswith(("A:", "SVar:")) and re.search(r"(?:AB|SP|DB)\$", line):
            for k in re.findall(r"\| ?([A-Za-z]+)\$", line):
                param_cards[k].add(n)
        m = re.match(r"T:Mode\$ ?([A-Za-z]+)", line)
        if m:
            trig_cards[m.group(1)].add(n)
        m = re.match(r"S:Mode\$ ?([A-Za-z]+)", line)
        if m:
            stat_cards[m.group(1)].add(n)
        m = re.match(r"R:Event\$ ?([A-Za-z]+)", line)
        if m:
            repl_cards[m.group(1)].add(n)
        m = re.match(r"K:([A-Za-z ]+?)(?::|$)", line)
        if m:
            kw_cards[m.group(1).strip()].add(n)


# *** WHY AN ENTRY IS NOT THE READER'S, ONE REASON EACH. *** The lists above are a lexical screen of the scripts: an entry
# here is excluded from the gaps only for a reason that holds of every card using it. Anything not here, and not read by
# the reader, is a gap to close (in AbilityEffect, or in the triggers and replacements a reading sets off).
DESCRIPTIVE_WHY = "describes the card or prompts a player; changes nothing on resolution"
REMEMBER_WHY = ("bookkeeping: AbilityEffect.remember remembers every card a link touches under any Remember param, and "
                "every addition is taken off after the reading (what Forget and Clear do)")
ORDER_WHY = "the order of a hidden library: the board and the encoder's library view are its composition"
CONDITION_WHY = "a link's condition: read by Forge's own SpellAbility.metConditions (AbilityEffect.readLink)"
HIDDEN_WHY = ("a choice among, or a move of, cards hidden from the reading (a hand, a library): card flow whose cards it "
              "cannot know (ZONE, hidden; a dig onto the battlefield and two piles are named, not read)")
PLAY_WHY = "the Play case reads the played card's own spell at its target; which card it is, is the link's Defined"
DELAYED_WHY = "a delayed trigger's details: the DelayedTrigger case names it as a rule for later"
NAMED_WHY = ("named unread: a choice its player makes as it resolves (a set of cards, a distribution, a random "
             "redistribution), which is the search's, not the reading's")
AI_WHY = "a hint to Forge's AI; changes nothing on resolution"
NOT_READER = {
    "param": {
        **{k: DESCRIPTIVE_WHY for k in ("ChangeTypeDesc", "ValidDescription", "ChoiceTitle", "RevealTitle",
                                        "SacMessage", "SelectPrompt", "ConditionDescription", "ShowChoice",
                                        "Separator", "NoLooking", "NoReveal", "Name", "Image")},
        **{k: AI_WHY for k in ("AIXMax", "AILifeThreshold", "UnlessAI", "AINoRecursiveCheck")},
        "Produced": "a mana ability's output: paid by the payment planner (ManaPlans), never read as an effect",
        **{k: REMEMBER_WHY for k in ("ClearRemembered", "RememberChanged", "ForgetOnMoved", "ClearImprinted",
                                     "ClearChosenCard", "ClearNamedCard", "RememberTapped", "RememberSacrificed",
                                     "RememberLKI", "RememberChosen", "ForgetChanged", "RememberTokens", "RememberPlayed",
                                     "ForgetDefined", "RememberDamaged", "RememberPeeked", "RememberDiscarded",
                                     "RememberMilled", "RememberRevealedPlayer", "ForgetOtherTargets", "ForgetOnCast")},
        **{k: ORDER_WHY for k in ("Shuffle", "ShuffleNonMandatory", "MayShuffle", "RestRandomOrder", "RevealRandomOrder",
                                  "ChooseOrder", "NoPeek")},
        **{k: CONDITION_WHY for k in ("ConditionLifeTotal", "ConditionLifeAmount", "ConditionActivationLimit")},
        "Reveal": "shows a card to the other player; changes no zone or board (what the encoder knows of revealed "
                  "cards is its own)",
        "DamageMap": "damage dealt as one event: the reading groups its damage per target for DamageDoneOnce "
                     "(AbilityEffect.triggered)",
        "WithoutManaCost": "a cast made without paying: the reading prices no mana",
        "Mandatory": "a search must find a card when one exists: its branches never decline (one per card it can find)",
        "MayChooseTarget": "a copy's new target: branches read it at every legal target and at its own (RETARGET)",
        "ScryNum": "read through a variable parameter name (AbilityEffect's Draw/Scry case)",
        "UntapUpTo": "read with UntapType (AbilityEffect's Untap case)",
        "WinSubAbility": "read: a coin flip's won side (AbilityEffect's FlipCoin branches)",
        "LoseSubAbility": "read: a coin flip's lost side (AbilityEffect's FlipCoin branches)",
        "RepeatSubAbility": "read by AbilityEffect.readRepeat",
        **{k: HIDDEN_WHY for k in ("ChangeValid", "RevealedDestination", "RevealedLibraryPosition", "PeekAmount",
                                   "ChosenPile", "UnchosenPile", "ImprintRevealed", "Imprint", "ChoiceZone", "Chooser",
                                   "DefinedPlayer", "DiscardValid", "TargetControls", "Random", "Guess",
                                   "QuasiLibrarySearch", "ImprintChosen", "Searched")},
        **{k: PLAY_WHY for k in ("ValidSA", "ValidZone", "CopyCard", "AllowRepeats")},
        **{k: DELAYED_WHY for k in ("DelayedTriggerDefinedPlayer", "Static", "ThisTurn", "ValidActivatingPlayer")},
        **{k: "a mana ability's rider: the payment planner's (ManaPlans), never read as an effect" for k in (
            "AddsKeywords", "AddsKeywordsValid", "AddsKeywordsUntil", "RestrictValid")},
        **{k: "an emblem's bookkeeping (whether it stacks, who owns it): the Effect case reads or names its rules"
           for k in ("Stackable", "EffectOwner")},
        **{k: "what a copy adds that acts from the battlefield (a trigger, an ability): the trigger and option readers "
              "find it on the card there" for k in ("AddAbilities", "AddTriggers", "AddSVars")},
        "ExileOnMoved": "an effect that ends when its card leaves the battlefield (the effect object's own cleanup): the "
                        "reading is of this turn's board, where it has not",
        "UseAllOriginZones": "card flow between hand, graveyard and library (ZONE); from the battlefield, valid() reads "
                             "every matching permanent",
        "DamageTarget": "read: Harm's Way as REDIRECT",
        "DivideShield": "read: Harm's Way as REDIRECT",
        "FallbackAbility": "in an upkeep trigger (Phase), which no reading sets off",
        "Attacking": "in an attack trigger (Attacks), which the combat search plays on a copy, never a reading",
        "NumTurns": "AddTurn is named as a rule: an extra turn, which no board shows",
        **{k: NAMED_WHY for k in ("MinChoiceAmount", "AnyNumber", "AllValid", "ChangeController")},
        "AtRandom": "in an upkeep trigger (Phase), which no reading sets off; its link is named unread",
        "TargetingPlayer": "who aims a triggered ability: a targeted trigger is named by the reading, its target the "
                           "search's (an outcome it fires in goes to the engine)",
        "TargetsWithDefinedController": "a targeting rule Forge's own SpellAbility.canTarget enforces (the legal "
                                        "targets every reader aims at)",
        "Phase": "a delayed trigger's moment: the DelayedTrigger case reads a return of what the ability exiled, and "
                 "names any other delayed effect as a rule for later",
    },
    "api": {
        "RepeatEach": "read by AbilityEffect.readRepeat",
        "Clone": "read: AbilityEffect.cloneOptions (a copy of a creature, or the card's own form), with its exceptions",
        "Charm": "a charm's chosen mode is given per option (AbilityEffect.read's mode)",
        "ReplaceEffect": "runs inside a replacement effect, never as an ability's own link: see replacement events",
        "ReplaceDamage": "runs inside a replacement effect, never as an ability's own link: see replacement events",
        "ReplaceSplitDamage": "runs inside a replacement effect (Harm's Way's redirect is read as REDIRECT)",
    },
    "trigger": {
        "Phase": "set off by a step or phase beginning, never by an ability resolving",
        "Attacks": "set off by declaring attackers (the combat search's), never by an ability resolving",
        "AttackersDeclared": "set off by declaring attackers (the combat search's), never by an ability resolving",
        "Blocks": "set off by declaring blockers (the combat search's), never by an ability resolving",
        "AttackerBlocked": "set off by declaring blockers (the combat search's), never by an ability resolving",
        "AttackerBlockedByCreature": "set off by declaring blockers (the combat search's), never by an ability "
                                     "resolving",
        "TapsForMana": "set off by a mana ability (the payment planner's), never by a reading",
        "Always": "a state trigger checked by the engine, not set off by an event a reading names",
        "ChangesZone": "read by AbilityEffect.triggered (DESTROY, MOVE, ENTER, TOKEN)",
        "DamageDone": "read by AbilityEffect.triggered (DAMAGE)",
        "LifeGained": "read by AbilityEffect.triggered (LIFE)",
        "Attached": "read by AbilityEffect.triggered (an attaching the reading makes)",
        **{k: "read by AbilityEffect.triggered" for k in ("Taps", "Drawn", "Discarded", "CounterRemoved",
                                                          "DamageDoneOnce", "SearchedLibrary")},
        **{k: "read by AbilityEffect.castTriggered (what casting the action sets off)" for k in (
            "SpellCast", "AbilityCast", "BecomesTarget")},
    },
    "static": {
        "RaiseCost": "changes what casting costs (the payment planner reads Forge's adjusted cost), not resolution",
        "ReduceCost": "changes what casting costs (the payment planner reads Forge's adjusted cost), not resolution",
        "AlternativeCost": "changes how a spell is cast, not what it does",
        "CastWithFlash": "changes when a spell may be cast (the legal options), not what it does",
        "CantBeCast": "changes which spells may be cast (the legal options), not what one does",
        "CantPlayLand": "changes which lands may be played (the legal options), not what an ability does",
        "MinMaxBlocker": "a blocking rule (the combat search's legality), not what an ability does",
        "CantAttackUnless": "an attack tax (the combat search's), not what an ability does",
        "CantBlockUnless": "a block tax (the combat search's), not what an ability does",
        "CantTarget": "changes which targets are legal (Forge's own canTarget gives the options), not what resolves",
        "DisableTriggers": "read: AbilityEffect.entryAbilities and fire check StaticAbilityDisableTriggers",
        "CantGainLife": "read: GainLife checks Player.canGainLife",
        "CantPreventDamage": "read: PreventDamage checks StaticAbilityCantPreventDamage; landed() is Forge's prevention",
    },
    "replacement": {
        "Moved": "read by AbilityEffect.replacedMoves (to a graveyard: where instead; onto the battlefield: tapped)",
        "DamageDone": "read by AbilityEffect.dealt/landed/increased (Forge's prevention, increases, Protean Hydra)",
        "Counter": "read: Counter checks SpellAbility.isCounterableBy",
        "Untap": "read: an attached Untap replacement is the rule \"doesn't untap\" (AbilityEffect.readAttached)",
        "LifeReduced": "read by AbilityEffect.dealt (Elderscale Wurm's floor at 7)",
        "GameLoss": "read: LosesGame and WinsGame check Player.cantLose (Platinum Angel)",
        "GameWin": "read: LosesGame and WinsGame check Player.cantLose (Platinum Angel)",
        "GainLife": "read by AbilityEffect.lifeGainFactor (Rhox Faithmender)",
    },
}


def show(title, d, ok, section=None):
    why = NOT_READER.get(section, {})
    rows = sorted(((k, v) for k, v in d.items() if not ok(k) and k not in why), key=lambda kv: -len(kv[1]))
    print(f"\n== {title}: {len(rows)} gaps ({sum(1 for k in d if k in why)} excluded, each with its reason below)")
    for k, v in rows:
        print(f"  {k:28s} {len(v):4d}  e.g. {', '.join(sorted(v)[:4])}")
    for k in sorted(k for k in d if k in why):
        print(f"    (excluded) {k}: {why[k]}")


print(f"{len(texts)} cards in the pilot's formats; reader types {len(handled_api)} apis")
show("ability APIs", api_cards, lambda k: k in handled_api or k in no_state, "api")
show("resolution params the reader never consults (descriptive ones excluded)", param_cards,
     lambda k: k in params_read or k in DESCRIPTIVE or len(param_cards[k]) < 1, "param")
show("trigger modes on cards (a reading can set these off)", trig_cards, lambda k: False, "trigger")
show("static modes", stat_cards, lambda k: k in {"Continuous", "CantBlockBy", "CantBlock", "CantAttack",
                                                     "MustAttack", "MustBlock", "CantRegenerate", "CantBeActivated",
                                                     "CantAttackOrBlock"}, "static")
show("replacement events", repl_cards, lambda k: False, "replacement")
