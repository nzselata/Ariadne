"""What does each effect of a card do, TO WHOM, WHEN and UNDER WHAT CONDITION? The structured reading of a Forge script.

The flat label bag of tools/build_card_script_targets reads each verb but not its context: `Defined$ Player.Opponent`
became `Player`, a static's devotion condition and an effect's scope were never read, and nothing tied an effect to
the trigger, cost or mode that delivers it (tools/audit_script_parse found 871 of 1,538 script fields unread). Here
every ability is followed from its root line (A: spell or activated, T: trigger, S: static, R: replacement, granted
abilities) through Execute$ / SubAbility$ / ReplaceWith$ / Choices$ / branch links, and every effect it reaches gets:

    who    you | opp | each | target | self | attached | ref | trig   (the player or object it acts on, Defined$/ValidTgts$)
    scope  yours | theirs | all | self | attached                      (mass effects and statics: Affected$/ValidCards$)
    ctx    spell | act | trig:<event>@<whose> | static:<mode> | repl:<event> | granted
    cond   the condition kind gating it (devotion, kicked, threshold, present:<type> ...), its own or its root's
    zone   where its root works from, when not the battlefield
    amt    a dynamic amount's kind (Devotion, xPaid, CardsInYourHand ...)
    mode   an alternate mode it belongs to (bestow)

It is EXPOSED as pairwise crosses with the effect's verb (`Draw@who:opp`, `RemoveType:Creature@cond:Devotion`), a label
set the card vector appends after its existing columns, and the effect's literal numbers keyed the same way, so a
widened vector keeps every old column and every net starts as the same function (tools/remap_checkpoint zero-inits
the new ones). Pairwise, not the full product: a three-way fact splits into two labels that a net combines.
"""
from __future__ import annotations

import re

_SVAR_DEF = re.compile(r"^SVar:(\w+):(.*)$", re.M)
_ROOT = re.compile(r"^([ATSR]):(.*)$", re.M)
_KW_LINE = re.compile(r"^K:([^\n]*)$", re.M)
_PARAM = re.compile(r"(\w+)\$\s*([^|\n]*?)\s*(?=\||$)")
_VERB = re.compile(r"\b(?:DB|SP|AB|ST)\$\s*(\w+)")
_VAR = re.compile(r"^[+-]?[A-Za-z]\w*$")
_INT = re.compile(r"^[+-]?\d+$")

# links from one SVar-defined ability to the next; Choices$ names a charm's or a choice's options
_LINKS = ("SubAbility", "Execute", "ReplaceWith", "TrueSubAbility", "FalseSubAbility", "RepeatSubAbility",
          "Choices", "FallbackAbility", "UnlessSwitched")
# names of abilities a static or an effect GRANTS: parsed as their own roots, context "granted"
_GRANTS = ("AddAbility", "AddTrigger", "AddStaticAbility", "AddReplacementEffects", "Abilities", "Triggers",
           "StaticAbilities", "ReplacementEffects")
# player-directed verbs whose Defined$ defaults to the controller when absent (Thoughtseize's DBLoseLife)
_DEFAULT_YOU = {"Draw", "LoseLife", "GainLife", "Mill", "Scry", "Surveil", "Discard", "PayLife", "Investigate",
                "Explore", "Proliferate", "PutCounter", "Token", "Dig", "ChangeZone", "Search", "Learn"}
# amounts an effect can carry
_AMOUNTS = ("NumCards", "NumDmg", "LifeAmount", "NumAtt", "NumDef", "Amount", "TokenAmount", "CounterNum", "ChangeNum",
            "DigNum", "Power", "Toughness", "Num", "XCount")
# condition keys that gate an effect or its root
_COND_FLAGS = ("Threshold", "Metalcraft", "Delirium", "Hellbent", "Revolt", "Morbid", "Ferocious", "Raid", "Formidable",
               "Spectacle", "Bloodrush", "Kicked", "Domain", "Coven", "Ascend", "Landfall", "Delve")
# static Continuous effect families, one label per affected component (signs and words kept)
_ST_LIST = ("AddKeyword", "RemoveKeyword", "AddType", "RemoveType", "AddHiddenKeyword")


def _params(s: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in _PARAM.findall(s):
        out.setdefault(k, v.strip())
    return out


def _count_kind(name: str | None, svars: dict[str, str]) -> str | None:
    """What a variable amount or condition counts: SVar:X:Count$Devotion.Green -> 'Devotion'."""
    if not name:
        return None
    v = svars.get(name.lstrip("+-"))
    if v is None:
        return name if not _VAR.match(name) else None
    m = re.match(r"(\w+)\$\s*([^|.\s]+)", v)
    if not m:
        return None
    head, what = m.group(1), m.group(2)
    if head == "Count":
        if what.startswith("Valid"):
            q = v.split("Valid", 1)[1].strip().split()[0] if "Valid" in v else ""
            return "Valid:" + q.split(".")[0] + ("@yours" if "YouCtrl" in q else "@theirs" if "OppCtrl" in q else "")
        return what
    return head


def _who(val: str | None, whose: str | None) -> str | None:
    if not val:
        return None
    v = val.split(",")[0].strip()
    if v in ("You", "Player.You") or v.startswith("You"):
        return "you"
    if "Opponent" in v or v.startswith("Opp"):
        return "opp"
    if v.startswith("Triggered") and ("Player" in v or v.endswith("Controller") or v.endswith("Owner")):
        return {"mine": "you", "theirs": "opp"}.get(whose or "", "trig")
    if v in ("Player", "Player.Each", "Each") or v.startswith("Player"):
        return "each"
    if v.startswith("Targeted") or v == "Targeted":
        return "target"
    if v.startswith("Remembered") or v.startswith("Imprinted") or v.startswith("Chosen"):
        return "ref"
    if v in ("Self", "Card.Self") or v.startswith("Self"):
        return "self"
    if "Enchanted" in v or "Equipped" in v or "Attached" in v:
        return "attached"
    if v.startswith("Triggered"):
        return "trig"
    return "other"


def _scope(val: str | None) -> str | None:
    if not val:
        return None
    if ("Self" in val or val.startswith("Card.Self")) and "Other" not in val:
        return "self"
    if "EnchantedBy" in val or "EquippedBy" in val or "AttachedBy" in val:
        return "attached"
    yours, theirs = ("YouCtrl" in val or "YouOwn" in val), ("OppCtrl" in val or "OppOwn" in val)
    if yours and not theirs:
        return "yours"
    if theirs and not yours:
        return "theirs"
    return "all"


def _conds(p: dict[str, str], svars: dict[str, str]) -> set[str]:
    out = set()
    for k in ("CheckSVar", "ConditionCheckSVar"):
        if k in p:
            out.add(_count_kind(p[k], svars) or "svar")
    for k in ("IsPresent", "ConditionPresent"):
        if k in p:
            head = p[k].split(",")[0].split(".")[0].strip()[:16]
            out.add(f"present:{head}" + {"yours": "@yours", "theirs": "@theirs"}.get(_scope(p[k]) or "", ""))
    if "Condition" in p:
        out.add(p["Condition"].split()[0][:20])
    if "ConditionDefined" in p:
        out.add("defined:" + p["ConditionDefined"].split(".")[0][:16])
    for k in _COND_FLAGS:
        if p.get(k) == "True":
            out.add(k)
    if "SharedKeywordsZone" in p:      # Soulflayer: a keyword only if a card in that zone (its delved cards) had it
        out.add("shared:" + p["SharedKeywordsZone"].split(",")[0][:12])
    return out


_CMP = re.compile(r"^(LT|LE|GT|GE|EQ|NE)([+-]?\d+)$")
_OBJ_KEYS = ("SacValid", "ValidBlocker", "ValidAttacker", "Valid", "ValidCreature", "RestrictValid", "ChangeValid")


def _head(v: str) -> str:
    return v.split(",")[0].split(".")[0].split("+")[0].strip()[:16]


def _facets(p: dict[str, str], whose: str | None) -> tuple[set[str], dict[str, int]]:
    """The facets of one effect or static beyond who / scope / condition: (labels, numbers), keyed by facet."""
    out, num = set(), {}
    if "TokenOwner" in p:
        out.add("owner:" + (_who(p["TokenOwner"], whose) or "other"))
    if "ChangeType" in p:                         # what a search or a mass move finds
        out.add("find:" + _head(p["ChangeType"]) + {"yours": "@yours", "theirs": "@theirs"}.get(_scope(p["ChangeType"]) or "", ""))
    if "Produced" in p:
        out.add("produces:" + p["Produced"].replace(" ", "")[:12])
    for k in ("AffectedZone", "TgtZone", "DestinationZone", "DestinationZone2", "PresentZone"):
        if k in p:
            out.add(f"{k}:{p[k].split(',')[0][:12]}")
    for k in ("ConditionCompare", "SVarCompare", "ConditionSVarCompare", "PresentCompare"):
        m = _CMP.match(p.get(k, ""))
        if m:
            out.add(f"cmp:{m.group(1)}")
            num[f"cmp:{m.group(1)}"] = int(m.group(2))
    for k in ("TargetType", "ValidSA"):
        if k in p:
            out.add(f"{k}:{_head(p[k])}")
    for k in _OBJ_KEYS:
        if k in p:
            out.add(f"obj:{_head(p[k])}" + {"yours": "@yours", "theirs": "@theirs"}.get(_scope(p[k]) or "", ""))
    if "Keyword" in p:
        out.add("kw:" + p["Keyword"].split(":")[0].split("&")[0].strip()[:20])
    for k in ("Controller", "Chooser", "OptionalDecider", "Activator"):
        if k in p:
            out.add(f"{k}:" + (_who(p[k], whose) or "other"))
    if "ActivationPhases" in p:
        out.add("phases:" + p["ActivationPhases"].split("->")[0].split(",")[0][:14])
    if "ActivationLimit" in p and _INT.match(p["ActivationLimit"]):
        num["limit"] = int(p["ActivationLimit"])
    if "AtEOT" in p:
        out.add("eot:" + p["AtEOT"][:12])
    if "LoseControl" in p:
        out.add("losecontrol:" + p["LoseControl"].split(",")[0][:16])
    if "UnlessCost" in p and _INT.match(p["UnlessCost"]):
        num["unless"] = int(p["UnlessCost"])
    return out, num


_COST_PART = re.compile(r"(\w+)<([^>]*)>")


def cost_kinds(cost: str | None) -> set[str]:
    """Every non-mana part of a cost string: Sac<1/Creature> -> 'Sac:Creature', ExileFromGrave<1/Creature> ->
    'ExileFromGrave:Creature', PayLife<2> -> 'PayLife', CollectEvidence<6> -> 'CollectEvidence', T -> 'tap', Q ->
    'untap'. Read wherever a cost appears: a spell's or an ability's Cost$, an UnlessCost$, a static's optional or
    alternate cost, a keyword's cost parameters."""
    if not cost:
        return set()
    out = set()
    for name, arg in _COST_PART.findall(cost):
        typ = arg.split("/", 1)[1].split(".")[0].split(",")[0][:14] if "/" in arg else ""
        out.add(name + (f":{typ}" if typ else ""))
    rest = _COST_PART.sub(" ", cost)
    if re.search(r"(^|\s)T(\s|$)", rest):
        out.add("tap")
    if re.search(r"(^|\s)Q(\s|$)", rest):
        out.add("untap")
    return out


def _cost_ctx(cost: str | None) -> str:
    if not cost:
        return "act"
    parts = []
    if re.search(r"(^|\s)T(\s|$)", cost):
        parts.append("tap")
    if "Sac<" in cost:
        parts.append("sac")
    if "PayLife<" in cost:
        parts.append("life")
    if "Discard<" in cost:
        parts.append("discard")
    if "Exile" in cost:
        parts.append("exile")
    return "act" + (":" + "+".join(parts) if parts else "")


def structured_fx(body: str) -> tuple[set[str], dict[str, int]]:
    """(labels, numbers) of every effect of a script body (oracle and description text already stripped)."""
    svars = {k: v for k, v in _SVAR_DEF.findall(body)}
    kws = [k.split(":")[0].strip() for k in _KW_LINE.findall(body)]
    bestow = "Bestow" in kws
    labels: set[str] = set()
    nums: dict[str, int] = {}

    def emit(verb: str, *, ctx: str, who: str | None = None, scope: str | None = None, tgt: str | None = None,
             conds: set[str] = frozenset(), zone: str | None = None, amts: set[str] = frozenset(),
             mode: str | None = None, numbers: dict[str, int] | None = None,
             facets: tuple[set[str], dict[str, int]] | None = None) -> None:
        labels.add(f"{verb}@ctx:{ctx}")
        if facets:
            labels.update(f"{verb}@{f}" for f in facets[0])
            for k, v in facets[1].items():
                nums.setdefault(f"{verb}@{k}", v)
        if who:
            labels.add(f"{verb}@who:{who}")
        if scope:
            labels.add(f"{verb}@scope:{scope}")
        if tgt:
            labels.add(f"{verb}@tgt:{tgt}")
        for c in conds:
            labels.add(f"{verb}@cond:{c}")
        if zone and zone != "Battlefield":
            labels.add(f"{verb}@zone:{zone}")
        for a in amts:
            labels.add(f"{verb}@amt:{a}")
        if mode:
            labels.add(f"{verb}@mode:{mode}")
        for k, v in (numbers or {}).items():
            nums.setdefault(f"{verb}@{who or scope or '-'}:{k}", v)

    def effect(line: str, *, ctx: str, whose: str | None, conds: set[str], zone: str | None, seen: set[str],
               mode: str | None = None) -> None:
        """One SP$/AB$/DB$ effect line, then everything it links to."""
        p = _params(line)
        m = _VERB.search(line)
        if m:
            verb = m.group(1)
            if verb in ("ChangeZone", "ChangeZoneAll"):
                verb += ":" + (p.get("Origin", "-").split(",")[0][:12]) + ">" + (p.get("Destination", "-").split(",")[0][:12])
            here = conds | _conds(p, svars)
            who = _who(p.get("Defined") or p.get("DefinedPlayer"), whose)
            tg = p.get("ValidTgts")
            tgt = tg.split(",")[0].split(".")[0].strip()[:16] if tg else None
            if who is None and tg:
                who = "target"
            if who is None and m.group(1) in _DEFAULT_YOU and not p.get("ValidCards"):
                who = "you"
            # an object scope only for object selections: a player target has a who, not a scope
            obj_tg = tg if tg and tgt not in ("Player", "Opponent", "Any") else None
            scope = _scope(p.get("ValidCards") or p.get("Affected") or obj_tg)
            amts, numbers = set(), {}
            for k in _AMOUNTS:
                v = p.get(k)
                if v is None:
                    continue
                if _INT.match(v):
                    numbers[k] = int(v)
                elif _VAR.match(v):
                    kind = _count_kind(v, svars)
                    if kind:
                        amts.add(kind)
            emit(verb, ctx=ctx, who=who, scope=scope, tgt=tgt, conds=here, zone=zone, amts=amts, mode=mode,
                 numbers=numbers, facets=_facets(p, whose))
            if "UnlessCost" in p:
                labels.add(f"{verb}@unless:{_who(p.get('UnlessPayer'), whose) or 'you'}")
                labels.update(f"{verb}@unlesscost:{k}" for k in cost_kinds(p["UnlessCost"]))
            labels.update(f"{verb}@cost:{k}" for k in cost_kinds(p.get("Cost")))
            conds = here
        for k in _LINKS:
            for nm in re.split(r"[,&]", p.get(k, "")):
                nm = nm.strip()
                if nm and nm in svars and nm not in seen:
                    seen.add(nm)
                    effect(svars[nm], ctx=ctx, whose=whose, conds=conds, zone=zone, seen=seen, mode=mode)
        for k in _GRANTS:
            for nm in re.split(r"[,&]", p.get(k, "")):
                nm = nm.strip()
                if nm and nm in svars and nm not in seen:
                    seen.add(nm)
                    root(svars[nm], granted=True, seen=seen)

    def root(line: str, *, granted: bool = False, seen: set[str], kind: str | None = None) -> None:
        p = _params(line)
        if kind is None:
            kind = "T" if line.lstrip().startswith("Mode$") and "Execute$" in line else \
                   "S" if line.lstrip().startswith("Mode$") else "R" if line.lstrip().startswith("Event$") else "A"
        if kind == "A":
            sp = re.match(r"\s*(SP|AB|PW|ST)\$", line)
            ctx = "granted" if granted else ("spell" if sp and sp.group(1) == "SP" else _cost_ctx(p.get("Cost")))
            zone = p.get("ActivationZone")
            effect(line, ctx=ctx, whose="mine", conds=_conds(p, svars), zone=zone, seen=seen)
        elif kind == "T":
            mode_ = p.get("Mode", "?")
            refine = p.get("Phase") or (f"{p.get('Origin', 'Any')}>{p.get('Destination', 'Any')}"
                                        if mode_ == "ChangesZone" else "")
            whose = None
            for key in ("ValidCard", "ValidPlayer", "ValidActivatingPlayer", "ValidSource", "ValidTarget"):
                v = p.get(key)
                if v is None:
                    continue
                whose = ("self" if "Card.Self" in v or v == "Self" else "theirs" if ("Opp" in v or v == "Opponent")
                         else "mine" if ("You" in v) else "any")
                break
            ctx = ("granted:" if granted else "") + f"trig:{mode_}" + (f":{refine.split(',')[0][:24]}" if refine else "") \
                + (f"@{whose}" if whose else "")
            zone = (p.get("TriggerZones") or "Battlefield").split(",")[0]
            tf = _facets(p, whose)
            labels.update(f"T:{mode_}@{f}" for f in tf[0])
            for k, v in tf[1].items():
                nums.setdefault(f"T:{mode_}@{k}", v)
            nm = p.get("Execute", "").strip()
            if nm in svars and nm not in seen:
                seen.add(nm)
                effect(svars[nm], ctx=ctx, whose=whose, conds=_conds(p, svars), zone=zone, seen=seen)
        elif kind == "R":
            ctx = ("granted:" if granted else "") + f"repl:{p.get('Event', '?')}"
            zone = (p.get("ActiveZones") or "Battlefield").split(",")[0]
            nm = p.get("ReplaceWith", "").strip()
            conds = _conds(p, svars)
            if nm in svars and nm not in seen:
                seen.add(nm)
                effect(svars[nm], ctx=ctx, whose="mine", conds=conds, zone=zone, seen=seen)
            else:
                emit(f"Repl:{p.get('Event', '?')}", ctx=ctx, scope=_scope(p.get("ValidCard")), conds=conds, zone=zone)
        else:   # static
            mode_ = p.get("Mode", "?")
            ctx = ("granted:" if granted else "") + f"static:{mode_}"
            aff = p.get("Affected") or p.get("ValidCard") or p.get("ValidAttacker") or p.get("ValidSA")
            scope = _scope(aff)
            conds = _conds(p, svars)
            zone = (p.get("EffectZone") or "Battlefield").split(",")[0]
            md = "bestow" if bestow and aff and "EnchantedBy" in aff else None
            fac = _facets(p, None)
            who = _who(p.get("Activator") or p.get("ValidPlayer"), None)
            if mode_ == "Continuous":
                done = False
                for k in ("AddPower", "AddToughness", "SetPower", "SetToughness"):
                    if k in p:
                        sign = "-" if p[k].startswith("-") else "+"
                        num = {k: int(p[k])} if _INT.match(p[k]) else {}
                        amts = {_count_kind(p[k], svars)} - {None} if _VAR.match(p[k]) else set()
                        emit(f"St:{k}{sign}", ctx=ctx, scope=scope, conds=conds, zone=zone, mode=md, amts=amts,
                             numbers=num, facets=fac)
                        done = True
                for k in _ST_LIST:
                    for item in re.split(r"\s*&\s*", p.get(k, "")):
                        if item:
                            emit(f"St:{k}:{item.split(':')[0].strip()[:24]}", ctx=ctx, scope=scope, conds=conds,
                                 zone=zone, mode=md, facets=fac)
                            done = True
                for k in ("GainControl", "MayPlay", "MayPlayWithoutManaCost", "SetColor", "AddColor",
                          "RemoveAllAbilities", "CharacteristicDefining", "MayLookAt", "MustBeBlocked"):
                    if k in p:
                        emit(f"St:{k}", ctx=ctx, scope=scope, conds=conds, zone=zone, mode=md, facets=fac)
                        done = True
                for k in ("AddAbility", "AddTrigger", "AddStaticAbility", "AddReplacementEffects"):
                    if k in p:
                        emit(f"St:{k}", ctx=ctx, scope=scope, conds=conds, zone=zone, mode=md, facets=fac)
                        done = True
                if not done:
                    emit("St:Continuous", ctx=ctx, scope=scope, conds=conds, zone=zone, mode=md, facets=fac)
            else:
                emit(f"St:{mode_}", ctx=ctx, who=who, scope=scope, conds=conds, zone=zone, mode=md,
                     numbers={k: int(v) for k, v in p.items() if k in ("Amount", "Num") and _INT.match(v)}, facets=fac,
                     amts={_count_kind(v, svars) for k, v in p.items() if k in ("Amount", "Num") and _VAR.match(v)}
                     - {None})
                labels.update(f"St:{mode_}@cost:{k}" for k in cost_kinds(p.get("Cost")))
            for k in _GRANTS:
                for nm in re.split(r"[,&]", p.get(k, "")):
                    nm = nm.strip()
                    if nm and nm in svars and nm not in seen:
                        seen.add(nm)
                        root(svars[nm], granted=True, seen=seen)

    for kind, rest in _ROOT.findall(body):
        root(rest, seen=set(), kind=kind)
    for line in _KW_LINE.findall(body):
        head, _, params = line.partition(":")
        for k in cost_kinds(params):
            labels.add(f"K:{head.strip()[:24]}@cost:{k}")
    return labels, nums
