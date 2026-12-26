"""Turn Forge's cardsfolder scripts into a high-dimensional supervision target for the text encoder.

WHY THIS EXISTS
---------------
`tools/lsv_probe`-style leave-one-set-out probes show LightCardEncoder SATURATES: it is the best
representation at low rank but gains little from more capacity, where bag-of-words keeps gaining.
Its 256 dims carry far fewer dims of information.

That is a property of the OBJECTIVE, not the architecture. Co-play, pick-vs-pass rate and card
strength are each ~one scalar per card, so nothing ever asks the encoder to retain more than a
quality axis. The symptoms all follow: adding "and you lose 1 life" READS AS A BONUS, 1 life vs
3 life barely moves predictions, and LSV-graded "unplayable" cards score ABOVE "filler" on
pre-FIRE sets.

Forge's card scripts are the fix in target form. They are a human-authored semantic parse of oracle
text -- every card, hundreds of effect verbs and numeric parameters, explicit effect DIRECTION -- and you
cannot predict them from text without reading it. Phyrexian Arena's drawback, invisible to the
current encoder, is an explicit node:

    T:Mode$ Phase | Phase$ Upkeep | ValidPlayer$ You | Execute$ TrigDraw
    SVar:TrigDraw:DB$ Draw       | Defined$ You | NumCards$ 1 | SubAbility$ DBLoseLife
    SVar:DBLoseLife:DB$ LoseLife | Defined$ You | LifeAmount$ 1

Two properties matter beyond dimensionality: the target is INDEPENDENT OF OUTCOMES (so it cannot be
satisfied by memorising which words appear on winners), and it covers the many cards that have no
17lands data at all -- exactly the pre-FIRE population where the strength model's ranking inverts.

LEAKAGE
-------
The model's input is the card's oracle text. Forge scripts embed that same text in `Oracle:` and in
the `*Description$` fields, so those are stripped BEFORE parsing. Without this the task is partly a
copy task and the numbers would look excellent while teaching nothing.

Usage:
    .venv\\Scripts\\python.exe -m tools.build_card_script_targets \
        --cardsfolder "C:\\Users\\Nadav\\Documents\\Forge-2.0.14\\res\\cardsfolder" \
        --out data/card_scripts.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_embed.parse import oracle_text_only  # noqa: E402
from tools.script_structure import structured_fx  # noqa: E402

# Fields whose VALUE is prose restating the card -- the model's own input. Dropped before parsing.
_DESC_FIELDS = re.compile(
    r"\b(?:SpellDescription|TriggerDescription|StaticDescription|Description|AbilityDescription|"
    r"UnlessSwitched|Oracle)\$[^|\n]*", re.I)
_ORACLE_LINE = re.compile(r"^Oracle:.*$", re.M)

_NAME = re.compile(r"^Name:(.+)$", re.M)
_VERB = re.compile(r"\b(?:DB|SP|AB|ST)\$\s*(\w+)")
_TRIG = re.compile(r"^T:Mode\$\s*(\w+)", re.M)
_STATIC = re.compile(r"^S:Mode\$\s*(\w+)", re.M)
_REPL = re.compile(r"^R:Event\$\s*(\w+)", re.M)
_KW = re.compile(r"^K:([^|:\n]+)", re.M)
_DEFINED = re.compile(r"\bDefined\$\s*(\w+)")
_TGTS = re.compile(r"\bValidTgts\$\s*(\w+)")
# Signed either way: Giant Growth's `NumAtt$ +3` carries an explicit plus, and a pattern that accepted only a leading
# minus dropped every such pump's size from the card vector while keeping its negative counterparts.
_NUM = re.compile(r"\b(\w+)\$\s*([+-]?\d+)\b")
# *** A VARIABLE P/T AMOUNT STILL HAS A DIRECTION. *** `_NUM` matches literal integers only, so an amount given as an
# SVar -- Quag Sickness's `AddPower$ -X` (-1/-1 per Swamp), Armored Ascension's `AddPower$ X` (+1/+1 per Plains) --
# dropped out of the parse entirely, sign included, and a scaling curse became the same vector as a scaling buff aura.
# The policy then aimed Quag Sickness at its own creatures the way it aims a pump aura. The magnitude of X is not in
# the script, so it is recorded at a nominal size; the SIGN is what says whether the effect helps or hurts what it hits.
_VAR_PT = re.compile(r"\b(AddPower|AddToughness|NumAtt|NumDef)\$\s*([+-]?)([A-Za-z]\w*)\b")
VAR_PT_NOMINAL = 2
# *** BOOLEAN FLAG FIELDS -- hundreds distinct, on a large share of cards. ***
# `_NUM` only matches numeric values, so without this every `Key$ True` is dropped. That is not a
# niche gap: ETB, CombatDamage, Optional, SorcerySpeed are core semantics, and MayPlay +
# MayPlayWithoutManaCost ARE the "cast it for free" mechanic. Without them As Foretold and Fires of
# Invention -- both `MayPlay$ True` -- look unrelated to the model: As Foretold keeps a fragment via
# the numeric MayPlayAltManaCost$ 0, Fires keeps nothing at all.
# Values are overwhelmingly True, so presence is the signal; False is kept as its own label so
# an explicitly DISABLED property is never read as an enabled one.
_FLAG = re.compile(r"\b(\w+)\$\s*(True|False)\b")
# A bare ALTERNATE line separates the two complete card blocks of a multi-face script:
#   Name:Brazen Borrower / ManaCost / Types / K:Flash / K:Flying / AlternateMode:Adventure / Oracle
#   ALTERNATE
#   Name:Petty Theft / ManaCost / Types / A:SP$ ChangeZone ... / Oracle
# Its presence is what distinguishes a genuine multi-face script from a same-named standalone card.
_ALTERNATE = re.compile(r"^ALTERNATE\s*$", re.M)


# *** FORGE BOOKKEEPING, NOT MAGIC. ***
# These flags describe how a script tracks state between sub-abilities -- none is visible on the
# card, so predicting them from oracle text teaches Forge's scripting conventions. They carry a
# large share of the flag signal, with ClearRemembered the single most common flag in the entire
# target, and training on them regressed cross-set draft top-1.
#
# Prefix families cover most of it; the named extras are internals that do not share a prefix.
# Deliberately NOT dropped: MayPlay*, ETB, CombatDamage, SorcerySpeed, Tapped, IsCurse, Optional,
# Mandatory, Ultimate, Prevent, Delirium, Revolt, Exhaust, Populate, Transformed, Werewolf* -- all
# real card properties a reader can see.
# *** "Imprint" IS KEPT, and the reason is the Remembered/Imprinted distinction. ***
# Both are Forge object-reference lists, but they differ on the axis that matters: `Remembered` is
# transient plumbing cleared at end of resolution, whereas `Imprinted` PERSISTS on the permanent so
# later abilities can read it. So `Imprint$ True` marks "this effect creates a lasting linkage to
# specific cards it touched" -- a real card property, and one a player can see (the exiled card sits
# under the permanent). Cemetery Illuminator's exiled cards ARE its ongoing function; Isochron
# Scepter's imprinted instant is the whole card.
# It is NOT the Mirrodin keyword -- that word survives only inside `TriggerDescription$`, which is
# stripped as restated oracle prose -- but the semantics it marks are broader and genuinely useful.
# The derived plumbing forms are still dropped: ClearImprinted (via "Clear") and UseImprinted.
_BOOKKEEPING_PREFIX = ("Remember", "Clear", "Forget", "UseImprinted", "AI")
_BOOKKEEPING_EXACT = {
    "Secondary", "Hidden", "Static", "NoResolvingCheck", "DamageMap", "ChangeZoneTable",
    # NOT CharacteristicDefining: it marks a */* card whose P/T an ability sets (Nightmare, Dungrove Elder), which is
    # printed on the card, and without it such a creature reads as a vanilla 0/0.
    "Relative", "Stackable", "UseAllOriginZones", "NoRecursiveCheck",
}
# Identical card sets, so one is a deterministic function of the other -- keep the first of each.
_EXACT_DUPLICATE_DROP = {"Nightbound", "Starting intensity"}


def _is_bookkeeping(flag: str) -> bool:
    base = flag.split("=", 1)[0]
    return base.startswith(_BOOKKEEPING_PREFIX) or base in _BOOKKEEPING_EXACT


# *** REFINEMENTS: the head of a construct throws away what it actually does. ***
# Emitting only the verb name / trigger Mode merged things that are not remotely the same card:
#   verb ChangeZone    GY>Battlefield (reanimate) | Battlefield>Exile (exile removal)
#                      GY>Hand (regrowth)         | Battlefield>Hand (bounce)
#   trig ChangesZone   Any>Battlefield (ENTERS)   | Battlefield>Graveyard (DIES)
#   verb Pump          the SIGN is lost -- a +2/+2 trick and a -2/-2 removal spell are one label
#   verb PutCounter    the TYPE is lost -- +1/+1 and -1/-1 are one label
#   trig Phase         Upkeep | End of Turn | BeginCombat
#
# Emitted HIERARCHICALLY -- the coarse head AND the refinement -- so a rare combination still carries
# the head instead of falling under the >=20 threshold and leaving the card with no label at all.
_LINE_VERB = re.compile(r"(?:DB|SP|AB|ST)\$\s*(\w+)([^\n]*)")
_LINE_TRIG = re.compile(r"^T:Mode\$\s*(\w+)([^\n]*)", re.M)


def _param(rest: str, key: str) -> str | None:
    m = re.search(rf"\b{key}\$\s*([^|\n]+)", rest)
    return m.group(1).strip() if m else None


def _zone_pair(rest: str) -> str:
    o = (_param(rest, "Origin") or "-").split(",")[0][:14]
    d = (_param(rest, "Destination") or "-").split(",")[0][:14]
    return f"{o}>{d}"


# Destroy's ValidTgts has hundreds of distinct values, but only a handful of BASE types once
# ".qualifier" suffixes are stripped (Creature, Artifact, Artifact+Enchantment, Land, Permanent,
# Enchantment, ...). Emitted ONE LABEL PER TYPE rather than per combination, so
# Naturalize and Shatter share "kills artifacts" instead of landing in disjoint buckets.
_DESTROY_TYPES = {"Creature", "Artifact", "Enchantment", "Land", "Permanent", "Planeswalker",
                  "Battle", "Player"}
# S:Mode$ Continuous covers thousands of statics with over a thousand distinct parameter combinations -- open-ended,
# so it cannot be split on values. It CAN be split on which effect FAMILY it uses, which is closed.
_CONT_FAMILY = {
    "stats": ("AddPower", "AddToughness", "SetPower", "SetToughness"),
    "keyword": ("AddKeyword",),
    "ability": ("AddAbility", "AddTrigger", "AddStaticAbility", "AddReplacementEffects"),
    "type": ("AddType", "RemoveType", "SetColor", "AddColor"),
    "strip": ("RemoveAllAbilities", "RemoveCardTypes", "RemoveCreatureTypes"),
    "control": ("GainControl",),
    "cost": ("ReduceCost", "RaiseCost", "AdjustCost"),
    "mayplay": ("MayPlay",),
}


def _refinements(body: str) -> tuple[set[str], set[str]]:
    """-> (extra verb labels, extra trigger labels)."""
    v, t = set(), set()
    for rest in re.findall(r"^S:Mode\$\s*Continuous([^\n]*)", body, re.M):
        for fam, keys in _CONT_FAMILY.items():
            if any(re.search(rf"\|\s*{k}\$", rest) for k in keys):
                t.add(f"S:Continuous:{fam}")
        aff = _param(rest, "Affected")
        if aff:
            base = aff.split(",")[0].split(".")[0].strip()[:14]
            if base:
                t.add(f"S:Continuous:aff:{base}")
    for name, rest in _LINE_VERB.findall(body):
        if name in ("Destroy", "DestroyAll"):
            tgt = _param(rest, "ValidTgts") or _param(rest, "ValidCards") or ""
            for piece in tgt.split(","):
                base, _, qual = piece.strip().partition(".")
                if base not in _DESTROY_TYPES:
                    continue
                v.add(f"Destroy:{base}")
                if base == "Permanent":
                    # *** "Permanent" IS A SUPERSET, so expand it. *** Otherwise Vindicate shares no
                    # label with Doom Blade despite both killing creatures. Honour the negative
                    # qualifiers though -- Permanent.nonLand is the most common form and
                    # blind expansion would hand land-destruction to cards that cannot hit lands.
                    for sub in ("Creature", "Artifact", "Enchantment", "Land", "Planeswalker",
                                "Battle"):
                        if f"non{sub}" not in qual:
                            v.add(f"Destroy:{sub}")
        if name == "ChangeZone":
            v.add(f"ChangeZone:{_zone_pair(rest)}")
        elif name == "PutCounter":
            ct = _param(rest, "CounterType")
            if ct:
                v.add(f"PutCounter:{ct.split(',')[0][:12]}")
        elif name == "Pump":
            n = _param(rest, "NumAtt") or _param(rest, "NumDef")
            if n:
                v.add("Pump:down" if n.lstrip().startswith("-") else "Pump:up")
    for name, rest in _LINE_TRIG.findall(body):
        if name == "ChangesZone":
            t.add(f"ChangesZone:{_zone_pair(rest)}")
        elif name == "Phase":
            ph = _param(rest, "Phase")
            if ph:
                t.add(f"Phase:{ph.split(',')[0][:16]}")
    return v, t


# *** WHICH AMOUNTS DEPEND ON THE GAME, AND ON WHAT. *** A number the script gives as an SVar (X) is not a fixed
# property of the card: Nightmare's P/T is its controller's Swamp count, Corrupt deals damage equal to it, Fireball's
# X is the mana paid. Without a label the card vector reads Nightmare as a 0/0 (PT:*/*) and a variable amount as its
# nominal size, so a drafter, which never sees a board, cannot tell "scales with the board" from "is small". The
# label says which parameter is variable and what its X is defined by; the live value is the decision-time
# encoder's job, not the card's.
_AMOUNT_PARAMS = ("AddPower", "AddToughness", "SetPower", "SetToughness", "NumAtt", "NumDef", "NumDmg",
                  "NumCards", "LifeAmount", "CounterNum", "Amount", "ChangeNum")
_VAR_AMOUNT = re.compile(r"\b(" + "|".join(_AMOUNT_PARAMS) + r")\$\s*[+-]?([A-Za-z]\w*)\b")
_SVAR_DEF = re.compile(r"^SVar:(\w+):(.*)$", re.M)
_X_COST = re.compile(r"^ManaCost:[^\n]*\bX\b", re.M)


def variable_amounts(body: str) -> set[str]:
    defs = dict(_SVAR_DEF.findall(body))
    out = set()
    for param, ref in _VAR_AMOUNT.findall(body):
        d = defs.get(ref)
        if d is None:
            continue                         # a literal word, not an SVar reference
        kind = "xpaid" if "xPaid" in d else "board" if d.startswith("Count$") else "other"
        out.add(f"{param}:{kind}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# *** WHAT THE LABELS ABOVE STILL DROPPED. *** Each of these is a property printed on the card that the parse lost:
#   granted keywords       `KW$ Flying` on a Pump, `AddKeyword$ Trample` on an anthem: the verb said "pump" and never
#                          what it grants, so Jump and Giant Growth shared a vector
#   target qualifiers      `ValidTgts$ Creature.nonBlack`, `Creature.withFlying`, `Creature.attacking`: only the base
#                          type was kept, so Doom Blade, Plummet and Righteousness aimed at "a creature" alike
#   activated-ability costs `Cost$ 1 R Sac<1/Goblin>`, loyalty `SubCounter<4/LOYALTY>`: a costly ability read like a
#                          free one, and a walker's +1 like its ultimate
#   trigger subject        `ValidCard$ Card.Self` (this creature) against `Creature.Other+YouCtrl` (each of mine), and
#                          whether the trigger is optional or conditional
#   keyword parameters     `K:etbCounter:P1P1:2`, `K:Equip:2`, `K:Bloodthirst:1`: the regex stopped at the first colon
#   second values          a card with two different damage amounts kept only the first
#   durations              `Duration$ Permanent` against the default end of turn
#   tokens                 `TokenScript$ g_3_3_beast`: size, colour and keywords of what the card makes
#   multi-mode statics     `S:Mode$ CantAttack,CantBlock` kept only its first mode
#   statics held in SVars  a granted static or trigger lives in an `SVar:Name:Mode$ ...` line the parse never read
# ---------------------------------------------------------------------------------------------------------------------
_KW_LINE = re.compile(r"^K:([^|\n]+)", re.M)
_STATIC_MODES = re.compile(r"^S:Mode\$\s*([\w,]+)", re.M)
_SVAR_MODE = re.compile(r"^SVar:\w+:Mode\$\s*(\w+)", re.M)
_ACTIVATED = re.compile(r"^A:AB\$\s*(\w+)([^\n]*)", re.M)
_LOYALTY = re.compile(r"^Loyalty:(\d+)", re.M)
_TOKEN_SCRIPT = re.compile(r"\bTokenScript\$\s*([\w,]+)")
_TOKEN_KWS = {"flying", "haste", "vigilance", "trample", "deathtouch", "lifelink", "reach", "defender",
              "firststrike", "first_strike", "menace", "indestructible", "hexproof", "infect", "flash"}
_KW_VALUE = re.compile(r"\b(?:KW|AddKeyword|Keywords)\$\s*([^|\n]+)")
_MANA_TOKEN = re.compile(r"^(?:\d+|[WUBRGCX]|[WUBRG]/[WUBRGP2])$")


def _mana_value(cost: str) -> int | None:
    """Mana value of a script cost string ("1 R R"), or None when it is not a pure mana cost."""
    toks = cost.split()
    if not toks or not all(_MANA_TOKEN.match(t) for t in toks):
        return None
    return sum(int(t) if t.isdigit() else (0 if t == "X" else 1) for t in toks)


def _norm_kw(k: str) -> str:
    k = k.strip().replace("HIDDEN ", "").replace("CARDNAME", "~")
    return k.split(":")[0].strip()[:32]


def _qualifiers(value: str) -> set[str]:
    """`Creature.nonBlack+powerLE2,Player` -> {'nonBlack', 'powerLE'}: each restriction, its number dropped."""
    out = set()
    for piece in value.split(","):
        _, _, quals = piece.strip().partition(".")
        for q in re.split(r"[+.]", quals):
            q = re.sub(r"(LT|LE|GT|GE|EQ|NE)[-\dX]+$", r"\1", re.sub(r"[-\d]+$", "", q.strip()))[:20]
            if q:
                out.add(q)
    return out


def extra_labels(body: str) -> dict[str, set | dict]:
    """The labels the base parse drops (see the block comment above), keyed by the record field they extend."""
    verbs, trigs, kws, dirs, flags = set(), set(), set(), set(), set()
    nums: dict[str, int] = {}

    for name, rest in _LINE_VERB.findall(body):
        kw = _KW_VALUE.search(rest)
        if kw and name in ("Pump", "PumpAll", "Animate", "AnimateAll", "Debuff", "Effect"):
            sign = "remove" if name == "Debuff" else "grant"
            for k in kw.group(1).split("&"):
                if _norm_kw(k):
                    kws.add(f"{sign}:{_norm_kw(k)}")
        d = _param(rest, "Duration")
        if d:
            flags.add(f"Duration:{d.split()[0][:24]}")
    for rest in re.findall(r"^S:Mode\$[^\n]*", body, re.M):
        kw = re.search(r"\bAddKeyword\$\s*([^|\n]+)", rest)
        if kw:
            for k in kw.group(1).split("&"):
                if _norm_kw(k):
                    kws.add(f"grant:{_norm_kw(k)}")
    for key, tag in (("ValidTgts", "Tq"), ("ValidCards", "Vq")):
        for v in re.findall(rf"\b{key}\$\s*([^|\n]+)", body):
            dirs.update(f"{tag}:{q}" for q in _qualifiers(v))
            if tag == "Vq":
                dirs.add(f"Vc:{v.split(',')[0].split('.')[0].strip()[:16]}")

    # activated abilities: kind, costs, cheapest mana, loyalty steps
    mana_min, n_act = None, 0
    for name, rest in _ACTIVATED.findall(body):
        n_act += 1
        verbs.add(f"AB:{name}")
        cost = _param(rest, "Cost") or ""
        parts = cost.split()
        mana = " ".join(t for t in parts if _MANA_TOKEN.match(t))
        mv = _mana_value(mana) if mana else 0
        if name != "Mana":
            mana_min = mv if mana_min is None else min(mana_min, mv or 0)
        for t in parts:
            head = t.split("<")[0]
            if head == "T":
                verbs.add("AbCost:tap")
            elif head == "Q":
                verbs.add("AbCost:untap")
            elif head in ("Sac", "Discard", "PayLife", "Exile", "tapXType", "Return", "Mill", "SubCounter",
                          "AddCounter", "RemoveAnyCounter", "PayEnergy"):
                if "LOYALTY" in t:
                    n = int(re.search(r"<(\d+)", t).group(1)) if re.search(r"<(\d+)", t) else 0
                    key = "LoyaltyPlusMax" if head == "AddCounter" else "LoyaltyMinusMax"
                    nums[key] = max(nums.get(key, 0), n)
                else:
                    verbs.add(f"AbCost:{head}{':self' if 'CARDNAME' in t else ''}")
                    if head == "PayLife":
                        m = re.search(r"<(\d+)", t)
                        if m:
                            nums["AbCostLife"] = max(nums.get("AbCostLife", 0), int(m.group(1)))
    # a SPELL's additional costs: `A:SP$ DealDamage | Cost$ 1 R Sac<1/Artifact>` -- the sacrifice, discard, life or exile
    # it demands beyond its mana. Read on activated abilities only, Shrapnel Blast was "5 damage for 2" and Collateral
    # Damage a Lightning Bolt. The object matters as much as the act: what it must sacrifice is what the deck needs.
    for rest in re.findall(r"^A:SP\$[^\n]*", body, re.M):
        for t in (_param(rest, "Cost") or "").split():
            head = t.split("<")[0]
            if head not in ("Sac", "Discard", "PayLife", "Exile", "tapXType", "Return", "Mill", "SubCounter",
                            "RemoveAnyCounter", "PayEnergy"):
                continue
            verbs.add(f"SpCost:{head}")
            what = re.search(r"<\d+/([^>]+)>", t)
            if what:
                verbs.add(f"SpCost:{head}:{what.group(1).split('.')[0].split(';')[0][:16]}")
            n = re.search(r"<(\d+)", t)
            if n:
                nums[f"SpCost{head}"] = max(nums.get(f"SpCost{head}", 0), int(n.group(1)))
    if n_act:
        nums["NActivated"] = n_act
    if mana_min is not None:
        nums["AbManaMin"] = mana_min
    m = _LOYALTY.search(body)
    if m:
        nums["Loyalty"] = int(m.group(1))

    # triggers: WHOSE event, and whether it may or must happen
    for mode, rest in _LINE_TRIG.findall(body):
        subj = None
        for key in ("ValidCard", "ValidSource", "ValidPlayer", "ValidActivatingPlayer"):
            v = _param(rest, key)
            if v is None:
                continue
            if "Card.Self" in v or v.strip() in ("Self", "Card.AttachedBy", "Card.EquippedBy", "Card.EnchantedBy"):
                subj = "attached" if "By" in v else "self"
            elif "Opp" in v or v.strip() == "Opponent":
                subj = "theirs"
            elif "YouCtrl" in v or v.strip() == "You" or "YouOwn" in v:
                subj = "mine"
            else:
                subj = "any"
            break
        if subj:
            trigs.add(f"{mode}@{subj}")
        if _param(rest, "OptionalDecider"):
            trigs.add("T:optional")
        if re.search(r"\b(?:IsPresent|CheckSVar|Condition\w*)\$", rest):
            trigs.add("T:conditional")

    # keyword parameters
    for line in _KW_LINE.findall(body):
        head, *params = [p.strip() for p in line.split(":")]
        if not params or not head:
            continue
        p1 = params[0]
        if p1.lstrip("+-").isdigit():
            nums[f"K:{head}"] = int(p1)
        elif _mana_value(p1) is not None:
            nums[f"K:{head}:mv"] = _mana_value(p1)
        else:
            kws.add(f"{head}:{p1.split('.')[0][:20]}")
            if len(params) > 1 and params[1].lstrip("+-").isdigit():
                nums[f"K:{head}"] = int(params[1])

    # tokens: size, colour, keywords of what the card makes
    for scripts in _TOKEN_SCRIPT.findall(body):
        for sc in scripts.split(","):
            parts = sc.strip().split("_")
            if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                nums["TokenPower"] = max(nums.get("TokenPower", 0), int(parts[1]))
                nums["TokenToughness"] = max(nums.get("TokenToughness", 0), int(parts[2]))
                verbs.add(f"Token:c={parts[0][:5]}")
            for w in parts[3:]:
                if w in _TOKEN_KWS:
                    kws.add(f"token:{w}")

    for modes in _STATIC_MODES.findall(body):
        trigs.update(f"S:{m}" for m in modes.split(",") if m)
    trigs.update(f"SV:{m}" for m in _SVAR_MODE.findall(body))
    return {"verbs": verbs, "trigs": trigs, "kws": kws, "dirs": dirs, "flags": flags, "nums": nums}


_BASIC_TYPES = ("Plains", "Island", "Swamp", "Mountain", "Forest")
_YOUR_BASIC = re.compile(r"\b(" + "|".join(_BASIC_TYPES) + r")\.YouCtrl\b")
_DECK_COLOUR = re.compile(r"^(DeckNeeds|DeckHints):([^\n]*)", re.M)
_COLOUR_WORD = {"White": "W", "Blue": "U", "Black": "B", "Red": "R", "Green": "G"}


def colour_needs(body: str, text: str) -> tuple[set[str], set[str]]:
    """-> (verbs, flags): the colours and land types a card's OWN abilities ask of the deck, beyond its casting cost.

    *** THE CASTING COST IS NOT THE WHOLE COLOUR STORY. *** A white creature with "{G}: gains trample" and "+1/+1 as
    long as you control a Forest" is a green-white card in a deck, but its cost and the structured pips say only white:
    an activated ability's cost was read for its SIZE (AbManaMin) and never its colour, and a static's condition on
    your own land type was dropped. So:
      verbs  AbCostPip:<c>      a colour in a non-mana activated ability's cost (hybrid: each colour it allows)
      flags  WantsLand:<type>   any condition or count on a basic land type you control
      flags  DeckNeeds:<c> / DeckHints:<c>   Forge's own deck hints, read from the raw script
    """
    verbs: set[str] = set()
    for name, rest in _ACTIVATED.findall(body):
        if name == "Mana":
            continue
        for t in (_param(rest, "Cost") or "").split():
            if not _MANA_TOKEN.match(t):
                continue
            for ch in t.split("/"):
                if ch in "WUBRG" and len(ch) == 1:
                    verbs.add(f"AbCostPip:{ch}")
    flags = {f"WantsLand:{m}" for m in _YOUR_BASIC.findall(body)}
    for kind, rest in _DECK_COLOUR.findall(text):
        for word in re.findall(r"Color\$\s*([A-Za-z,|& ]+)", rest):
            for w in re.split(r"[,|& ]+", word):
                if w in _COLOUR_WORD:
                    flags.add(f"{kind}:{_COLOUR_WORD[w]}")
    return verbs, flags


def parse_script(text: str) -> dict:
    """-> the mechanical content of one card script, with all restated-oracle prose removed."""
    body = _ORACLE_LINE.sub("", text)
    body = _DESC_FIELDS.sub("", body)
    ref_v, ref_t = _refinements(body)
    nums: dict[str, int] = {}
    for k, v in _NUM.findall(body):
        # first occurrence wins for the value itself: averaging two amounts would invent one that appears on
        # neither ability. A DIFFERENT second amount is kept beside it rather than dropped.
        if k not in nums:
            nums[k] = int(v)
        elif int(v) != nums[k]:
            nums.setdefault(f"{k}#2", int(v))
    for k, sign, _ in _VAR_PT.findall(body):
        nums.setdefault(k, -VAR_PT_NOMINAL if sign == "-" else VAR_PT_NOMINAL)
    ex = extra_labels(body)
    for k, v in ex["nums"].items():
        nums.setdefault(k, v)
    cn_verbs, cn_flags = colour_needs(body, text)
    # each effect with its who / scope / context / condition / zone / amount / mode (tools/script_structure)
    fx, fx_nums = structured_fx(body)
    for k, v in fx_nums.items():
        nums.setdefault(f"fx:{k}", v)
    return {
        "vars": sorted(variable_amounts(body)),
        "verbs": sorted(set(_VERB.findall(body)) | ref_v | ex["verbs"] | cn_verbs),
        "trigs": sorted(set(_TRIG.findall(body)) | {f"S:{m}" for m in _STATIC.findall(body)}
                        | {f"R:{m}" for m in _REPL.findall(body)} | ref_t | ex["trigs"]),
        "kws": sorted(({k.strip() for k in _KW.findall(body) if k.strip()} | ex["kws"])
                      - _EXACT_DUPLICATE_DROP),
        "dirs": sorted(set(_DEFINED.findall(body)) | {f"T:{m}" for m in _TGTS.findall(body)} | ex["dirs"]),
        "flags": sorted({k if v == "True" else f"{k}=False"
                         for k, v in _FLAG.findall(body) if not _is_bookkeeping(k)}
                        # An X in the mana cost: a spell whose size is bought when cast (Fireball, Mind Spring).
                        # The cost line is otherwise never read here, and the structured block counts X as 0.
                        | ({"XCost"} if _X_COST.search(text) else set()) | ex["flags"] | cn_flags),
        "fx": sorted(fx),
        "nums": nums,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cardsfolder", type=Path,
                    default=Path(r"C:\Users\Nadav\Documents\Forge-2.0.14\res\cardsfolder"))
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/card_scripts.jsonl")
    args = ap.parse_args()

    if not args.cardsfolder.exists():
        raise SystemExit(f"cardsfolder not found: {args.cardsfolder}")

    scripts: dict[str, dict] = {}
    n_files = 0
    for p in args.cardsfolder.rglob("*.txt"):
        n_files += 1
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = _NAME.search(raw)
        if m:
            d = parse_script(raw)
            d["_multiface"] = bool(_ALTERNATE.search(raw))
            scripts[m.group(1).strip()] = d

    catalog = json.load(args.catalog.open(encoding="utf-8"))
    rows, missing, by_front = [], 0, 0
    for c in catalog:
        name = c.get("name")
        s = scripts.get(name)
        if s is None and " // " in (name or ""):
            # *** MULTI-FACE CARDS ARE KEYED BY FRONT FACE IN FORGE. ***
            # The catalog calls them "Brazen Borrower // Petty Theft"; Forge's script says
            # `Name:Brazen Borrower` and carries the back face in an ALTERNATE section. Joining on
            # the exact name silently dropped all 877 of them from the training target -- the
            # encoder never saw a single DFC, split card or adventure.
            cand = scripts.get(name.split(" // ", 1)[0])
            # ONLY accept the fallback if that script is itself multi-face. Forge has
            # standalone cards named `Bind` and `Smelt` whose single-face scripts would
            # otherwise be handed to the split cards `Bind // Liberate` and
            # `Smelt // Herd // Saw` -- wrong card's labels, silently.
            if cand is not None and cand.get("_multiface"):
                s = cand
                by_front += 1
        if s is None:
            missing += 1
            continue
        text = oracle_text_only(c.get("segment", ""))
        rows.append({"name": name, "text": text,
                     **{k: v for k, v in s.items() if not k.startswith("_")}})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Report label-space size at a few thresholds: the trainer keeps labels by min count, and the
    # point of this target is that it is HIGH-DIMENSIONAL, so it is worth seeing what survives.
    cnt = {k: collections.Counter() for k in ("verbs", "trigs", "kws", "dirs", "flags")}
    numc = collections.Counter()
    for r in rows:
        for k in cnt:
            cnt[k].update(r[k])
        numc.update(r["nums"].keys())
    print(f"parsed {n_files} script files -> {len(scripts)} named cards")
    print(f"catalog {len(catalog)} | joined {len(rows)} ({100*len(rows)/len(catalog):.1f}%) | "
          f"no script {missing} | matched via FRONT FACE {by_front}")
    print(f"\n{'field':<8}" + "".join(f"{'>=' + str(t):>10}" for t in (5, 20, 50)))
    for k, c in cnt.items():
        print(f"{k:<8}" + "".join(f"{sum(1 for v in c.values() if v >= t):>10}" for t in (5, 20, 50)))
    print(f"{'nums':<8}" + "".join(
        f"{sum(1 for v in numc.values() if v >= t):>10}" for t in (5, 20, 50)))
    tot = sum(sum(1 for v in c.values() if v >= 20) for c in cnt.values())
    tot += sum(1 for v in numc.values() if v >= 20)
    print(f"\ntotal label dimensions at >=20: {tot}   (vs ~1 scalar for the current objective)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
