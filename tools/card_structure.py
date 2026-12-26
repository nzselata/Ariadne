"""What does each card DO, as a complete set of tokens over every parameter of every trait Forge builds for it? The
generic encoder over tools/card_dump's JSON (cards as Forge builds them, keywords expanded): no field is chosen, every
parameter in every context is read; only presentation and AI-hint keys (STOP) are skipped.

Tokens, each at three levels so a rare combination borrows from its common parts:
    K   the key alone                          ValidCard=Card  ValidCard~non:Creature
    C   the key in its context                 T:SpellCast|ValidCard=Card  T:SpellCast|ValidCard~non:Creature
    F   one filter alternative whole           T:SpellCast|ValidCard:=Card.nonCreature
A context is the trait's kind and mode (T:SpellCast, S:Continuous, R:Moved, SP:Pump, AB:Effect) and, down an effect
chain, each step's API appended (T:SpellCast>Pump). A filter value splits into ','-alternatives, each into its head and
'+'-joined qualifiers; a `nonX` or `!X` qualifier is the NEGATION atom non:X, never X and never dropped. A cost string
splits into its parts (Sac<1/Creature.Other> -> cost Sac with filter Creature.Other). A value naming one of the card's
SVars is followed (its body read in the same context), so a Count$ expression, a granted trigger or a charm's choice is
read where it is used. Integers are numeric tokens (#). A keyword is a token (kw:Prowess) AND its traits are read like
the card's own, so Prowess is the SpellCast trigger it is.

IS tokens (is:<type>, is-not:<type> for every type some card's filter negates, colour, devotion, base P/T and mana
value) describe what the card IS, so a reference to non:Creature meets every spell that is-not:Creature. A REFERENCE
(ref:<family>:<field>:<who>|<words>) is recorded for every filter alternative that names a type or colour word (or its
negation non:X), in any parameter: what the card wants, read off the same parse, for tools/card_refs. A TokenScript is
followed into Forge's token definition (tools/card_dump's _tokens file): the token's own tokens, under token/.

ABILITY SIGNATURES extend the shared IS/REFERENCE vocabulary from types to what a card DOES, so an effect about
abilities meets the cards that have them through one shared word: a card IS trig:<mode> for each of its own triggers
(a zone change refined by direction: trig:ChangesZone>Battlefield is an enters trigger), kw:<keyword>, ab:Activated
(a non-mana activated ability), ab:Mana, ab:Triggered; an effect that names trigger modes (ValidMode$: Hushwing Gryff,
Torpor Orb, Panharmonicon) REFERENCES those words with its cause's types, a filter's withX atom references kw:X, and a
TargetType/ValidSA of Activated/Triggered references ab:Activated/ab:Triggered.

RESOURCES link what a card consumes to what produces it. A card IS fills:Graveyard by the number of its controller's
own cards it puts into the graveyard per use (mill unless opponent-only, and surveil, their amount; a discard only
of your own cards, and sacrifice, theirs; a dig its
cards looked at less those kept, a Sac/Discard/Mill cost its N, and 1 more for an instant or sorcery, which goes there
as it resolves; an amount that is an X or a count is 1, and the card also IS fills:Graveyard:variable), and
makes:<type> by the number of tokens of that type it creates -- so a reference is matched in proportion, as devotion
counts pips. A cost keyword whose rule Forge implements in Java with no trait to read (Delve, Convoke, Improvise, Escape,
Retrace) references what it consumes by the table KW_USES -- the one place rules knowledge is written in by hand, per
KEYWORD, never per card; an exile-from-graveyard cost, a graveyard count and a return from your graveyard reference
fills:Graveyard generically. Sacrificing your permanents of a type is a battlefield-to-graveyard move, so it also
references {type, trig:ChangesZone<Battlefield>Graveyard}: a sacrifice outlet meets the creatures that die for value.

    .venv\\Scripts\\python.exe -m tools.card_structure --show "Monastery Mentor" "Jeskai Charm"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DUMP = ROOT / "data" / "card_dump.jsonl"

# presentation and AI hints only: what a card DOES never lives in these
STOP = re.compile(r"(Desc|Description|Prompt|Title)$|^(AI|Ai)|^AILogic$|^StackDescription$")
# keys whose value is an SVar NAME already resolved by the dump's exec/sub chain
RESOLVED = {"Execute", "SubAbility"}      # the dump holds what these name, resolved; so does a node's "lists" key
NUM = re.compile(r"^[+-]?\d+$")
COST_PART = re.compile(r"(\w+)<([^>]*)>|(\S+)")
COLOURS = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
COLOUR_WORDS = set(COLOURS.values())
# words that name a player in a filter, not a card
PLAYER_WORDS = {"You", "Opponent", "Player"}
WHO = {"You": "you", "Opponent": "opp"}
PLAYER_KEYS = ("ValidActivatingPlayer", "ValidController", "ValidPlayer", "ValidActivator")
# cost keywords Forge applies during payment, in Java, with no trait to read: what each consumes, as conjunction
# alternatives over IS words (a creature to tap, or a card that makes creature tokens)
KW_USES = {
    "Delve": [("fills:Graveyard",)],
    "Escape": [("fills:Graveyard",)],
    "Convoke": [("Creature",), ("makes:Creature",)],
    "Improvise": [("Artifact",), ("makes:Artifact",)],
    "Retrace": [("Land",)],
}
GRAVE = "Graveyard"
DIES = "trig:ChangesZone<Battlefield>Graveyard"
LTB = "trig:ChangesZone<Battlefield"
# an SVar holding one expression (Count$..., Sacrificed$Valid Human, TriggeredCard$...), not an ability line
EXPR = re.compile(r"^(\w+)\$([^|]*)$")
# trait modes whose ValidCard is a SPELL being cast (Forge's own mode names): their filters also reference Spell, so
# Monastery Mentor's "noncreature" means a noncreature SPELL, never a land
SPELL_MODES = {"SpellCast", "SpellCastOrCopy", "SpellCopy", "SpellAbilityCast", "ReduceCost", "RaiseCost",
               "CantBeCast", "CastWithFlash", "AlternativeCost", "SetCost"}
MAX_DEPTH = 6


def _alts(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _filter_atoms(alt: str) -> tuple[str, list[str], dict[str, float]]:
    """'Creature.nonBlack+YouCtrl+powerGE2' -> ('Creature', ['non:Black', 'YouCtrl', 'powerGE'], {'powerGE': 2})."""
    head, _, qual = alt.partition(".")
    atoms, nums = [], {}
    for q in (qual.split("+") if qual else []):
        if not q:
            continue
        m = re.match(r"^(?:non|!)([A-Za-z]\w*)$", q)
        if m:
            atoms.append("non:" + m.group(1))
            continue
        m = re.match(r"^(.*?(?:EQ|NE|GE|LE|GT|LT))([-+]?\d+)?(.*)$", q)
        if m and (m.group(2) or m.group(3)):
            # the comparison with its number lifted out; any tail (a counter type, an X) stays in the atom
            a = m.group(1) + m.group(3)
            atoms.append(a)
            if m.group(2):
                nums[a] = float(m.group(2))
            continue
        atoms.append(q)
    neg = re.match(r"^(?:non|!)([A-Z]\w*)$", head)
    if neg:
        return "*", ["non:" + neg.group(1)] + atoms, nums
    return head, atoms, nums


def _family(ctx: str) -> str:
    """The reference family of a context: a trait's own parameter (trigger/static/replace), a keyword argument, a cost,
    a count, or anything down an effect chain (ability)."""
    if ">count:" in ctx:
        return "count"
    if re.search(r">\w*Cost:", ctx):
        return "cost"
    root = ctx.split(">")[0].split(":")[0]
    if ">" not in ctx:
        return {"T": "trigger", "S": "static", "R": "replace", "K": "keyword"}.get(root, "ability")
    return "ability"


def _field(ctx: str, key: str) -> str:
    if ctx.startswith("K:") and ">" not in ctx:
        return ctx[2:].lower()             # a keyword argument: named by its keyword (enchant, equip, ...)
    if key.startswith("Affected"):
        return "affects"
    if key == "ValidTgts":
        return "targets"
    if key in ("ChangeType", "Type"):
        return "fetch"
    m = re.search(r">(\w*Cost):(\w+)$", ctx)
    if m:
        return f"cost-{m.group(2).lower()}"
    m = re.search(r">count:(\w+)$", ctx)
    if m:
        return f"count-{m.group(1).lower()}"
    return "valid"


def trig_word(mode: str, params: dict) -> str:
    """The signature word of a trigger mode with its zone direction: an enters trigger (ChangesZone or ChangesZoneAll
    to the battlefield) is trig:ChangesZone>Battlefield, a dies trigger trig:ChangesZone<Battlefield>Graveyard."""
    base = "ChangesZone" if mode in ("ChangesZone", "ChangesZoneAll") else mode
    if base == "ChangesZone":
        o, d = params.get("Origin", "Any"), params.get("Destination", "Any")
        return "trig:ChangesZone" + (f"<{o.split(',')[0]}" if o != "Any" else "") + (
            f">{d.split(',')[0]}" if d != "Any" else "")
    if base == "Phase" and params.get("Phase"):
        return f"trig:Phase:{params['Phase'].split(',')[0]}"
    return f"trig:{base}"


class Universe:
    """What encoding needs beyond one card: the negatable types, the type/colour vocabulary, the token definitions."""

    def __init__(self, cards: list[dict], tokens: list[dict]):
        self.neg = negatable_types(cards)
        words = set()
        for c in cards + tokens:
            for st in c.get("states", []):
                words.update(t for t in re.split(r"[\s—-]+", st.get("types", "")) if t)
        self.vocab = (words | COLOUR_WORDS) - PLAYER_WORDS
        self.tokens = {t["name"]: t for t in tokens}
        self.kws = {k["kw"].strip().split(":")[0] for c in cards for st in c.get("states", [])
                    for k in st.get("keywords", [])}
        # keywords some filter requires a card to LACK (withoutFlying): a card without one IS non:kw:<it>
        blob = re.compile(r"[.+]without([A-Z]\w*)")
        self.neg_kws = {m for c in cards for st in c.get("states", [])
                        for m in blob.findall(json.dumps(st)) if m in self.kws}


def load_tokens(path: Path = DUMP) -> list[dict]:
    p = path.with_name(path.stem + "_tokens.jsonl")
    return load(p) if p.exists() else []


class Encoder:
    def __init__(self, uni: "Universe", depth: int = 0):
        self.out: Counter = Counter()
        self.uni = uni
        self.who = "any"                   # the player a node's own player key names (ValidActivatingPlayer$ You)
        self.depth = depth
        self.variable = False              # the last amount read was an X or a count

    def ref(self, ctx: str, key: str, head: str, atoms: list[str]) -> None:
        words = set()
        if head in self.uni.vocab:
            words.add(head)
        elif head in ("Activated", "Triggered"):
            words.add(f"ab:{head}")
        elif head == "Spell":
            words.add("Spell")
        mode = ctx.split(">")[0].split(":", 1)[-1]
        if mode in SPELL_MODES and ">" not in ctx and key in ("ValidCard", "ValidSA", "Type"):
            words.add("Spell")
        if "Self" in atoms:
            return                           # a filter on the card itself references nothing else
        for a in atoms:
            if a.startswith("without") and a[7:] in self.uni.kws:
                words.add(f"non:kw:{a[7:]}")
            elif a.startswith("with") and a[4:] in self.uni.kws:
                words.add(f"kw:{a[4:]}")
            elif a in self.uni.vocab:
                words.add(a)
            elif a.startswith("non:") and a[4:] in self.uni.vocab:
                words.add(a)
        if not words:
            return
        at = set(atoms)
        # a cost is paid by the card's controller: what it sacrifices, discards or taps is yours
        who = "you" if _family(ctx) == "cost" else ("you" if at & {"YouCtrl", "YouOwn", "You"} or head == "You"
               else "opp" if at & {"OppCtrl", "OppOwn", "Opponent"} or head == "Opponent" else self.who)
        fam, fld = _family(ctx), _field(ctx, key)
        if fld == "cost-sac" or key == "SacValid":
            return                           # a sacrifice's references are dies_refs': dies triggers and token makers
        self.tok(f"ref:{fam}:{fld}:{who}|{'&'.join(sorted(words))}")
        # a static over your permanents of some types is also about the cards that MAKE tokens of those types
        if fam == "static" and fld in ("affects", "valid") and who == "you"                 and all(w in self.uni.vocab and w not in COLOUR_WORDS for w in words):
            self.tok(f"ref:{fam}:{fld}:{who}|{'&'.join(sorted('makes:' + w for w in words))}")

    def tok(self, t: str, v: float = 1.0) -> None:
        self.out[t] += v

    def value(self, ctx: str, key: str, val: str, svars: dict, depth: int) -> None:
        val = val.strip()
        if not val:
            return
        if NUM.match(val):
            self.tok(f"{key}#", float(val)); self.tok(f"{ctx}|{key}#", float(val))
            self.tok(f"{key}=n"); self.tok(f"{ctx}|{key}=n")
            return
        if key == "Cost" or key.endswith("Cost"):
            return self.cost(ctx, key, val, svars, depth)
        # a value naming SVars: follow each (a comma list of SVar names, or one name, or an X-style amount)
        names = [v for v in _alts(val) if v in svars]
        if names and len(names) == len(_alts(val)):
            self.tok(f"{key}=svar"); self.tok(f"{ctx}|{key}=svar")
            if depth < MAX_DEPTH:
                for n in names:
                    self.svar(f"{ctx}>{key}", svars[n], svars, depth + 1)
            return
        m = re.match(r"^[+-]?([A-Za-z]\w*)$", val)
        if m and m.group(1) in svars and depth < MAX_DEPTH:
            self.tok(f"{key}=svar"); self.tok(f"{ctx}|{key}=svar")
            self.svar(f"{ctx}>{key}", svars[m.group(1)], svars, depth + 1)
            return
        if val.startswith("Count$") or val.startswith("Number$"):
            return self.count(ctx, key, val, svars, depth)
        if key == "TokenScript":
            for alt in _alts(val):
                self.tok(f"{key}={alt}")
                tk = self.uni.tokens.get(alt)
                if tk is not None and self.depth < 2:
                    for t, v in encode(tk, self.uni, self.depth + 1).items():
                        if not t.startswith(("is-not:", "ref:")):
                            self.tok(f"token/{t}", v)
            return
        for alt in _alts(val):
            head, atoms, nums = _filter_atoms(alt)
            self.ref(ctx, key, head, atoms)
            self.tok(f"{key}={head}"); self.tok(f"{ctx}|{key}={head}")
            for a in atoms:
                self.tok(f"{key}~{a}"); self.tok(f"{ctx}|{key}~{a}")
            for a, n in nums.items():
                self.tok(f"{key}~{a}#", n); self.tok(f"{ctx}|{key}~{a}#", n)
            if atoms:
                self.tok(f"{ctx}|{key}:={head}.{'+'.join(sorted(atoms))}")

    def count(self, ctx: str, key: str, val: str, svars: dict, depth: int) -> None:
        head, body = val.split("$", 1)
        kind, _, rest = body.partition(" ")
        kind = re.sub(r"/.*$", "", kind)
        if head not in ("Count", "Number"):
            kind = head + kind               # Sacrificed$Valid -> SacrificedValid: what the expression ranges over
        self.tok(f"{key}=count:{kind}"); self.tok(f"{ctx}|{key}=count:{kind}")
        if "Graveyard" in kind and ("YouOwn" in rest or "YouCtrl" in rest or "Your" in kind):
            self.tok("ref:count:count-graveyard:you|fills:Graveyard")
        if kind.startswith("Devotion"):
            # devotion to colours: a reference to the deck's permanents' pips of those colours
            cols = [c for c, w in COLOURS.items() if w in kind or w in rest]
            if cols:
                self.tok(f"ref:count:devotion:you|{'&'.join(sorted(f'Devotion:{c}' for c in cols))}")
        if rest:
            self.value(f"{ctx}>count:{kind}", "Of", rest.split("/")[0], svars, depth + 1)
        # arithmetic on the count (/Times.2, /HalfUp, /Plus.Y, /Negative): the operation, and its number if literal
        for op, arg in re.findall(r"/([A-Za-z]+)(?:\.([-\w]+))?", body):
            self.tok(f"{key}=count:{kind}/{op}"); self.tok(f"{ctx}|{key}=count:/{op}")
            if arg and NUM.match(arg):
                self.tok(f"{ctx}|{key}=count:/{op}#", float(arg))
            elif arg and arg in svars and depth < MAX_DEPTH:
                self.svar(f"{ctx}>{key}/{op}", svars[arg], svars, depth + 1)

    def cost(self, ctx: str, key: str, val: str, svars: dict, depth: int) -> None:
        for m in COST_PART.finditer(val):
            name, inner, bare = m.group(1), m.group(2), m.group(3)
            if name:
                self.tok(f"{key}:{name}"); self.tok(f"{ctx}|{key}:{name}")
                if name in ("Sac", "Discard", "Mill"):
                    self.add_fill(self.amount(inner.split("/")[0]))
                if name == "Sac" and len(inner.split("/")) > 1:
                    self.dies_refs(f"cost:cost-sac:you", inner.split("/")[1])
                if name in ("ExileFromGrave", "ExileAnyGrave"):
                    self.tok(f"ref:cost:cost-{name.lower()}:you|fills:Graveyard")
                parts = inner.split("/")
                if parts and NUM.match(parts[0]):
                    self.tok(f"{ctx}|{key}:{name}#", float(parts[0]))
                # every further part (a counter type, a filter, an amount); the trailing English gloss is presentation
                for i, part in enumerate(parts[1:], 1):
                    if re.search(r"[a-z]{2,} [a-z]", part) and "." not in part:
                        continue
                    self.value(f"{ctx}>{key}:{name}", f"part{i}", part, svars, depth + 1)
            elif bare:
                if re.match(r"^\d+$", bare):
                    self.tok(f"{key}:mana"); self.tok(f"{ctx}|{key}:mana#", float(bare))
                elif re.match(r"^([WUBRGCSX]|[WUBRGC2]/[WUBRGP])$", bare):
                    # each coloured, hybrid or phyrexian symbol is its own token, counted: 1 U B is not 1 U U
                    self.tok(f"{key}:mana"); self.tok(f"{ctx}|{key}:pip:{bare}")
                else:
                    self.tok(f"{key}:{bare}"); self.tok(f"{ctx}|{key}:{bare}")

    def params(self, ctx: str, params: dict, svars: dict, depth: int, skip: frozenset = frozenset()) -> None:
        """skip: keys that are this node's context (a trait's Mode/Event) or that the dump already resolved."""
        outer = self.who
        for pk in PLAYER_KEYS:
            if pk in params:
                self.who = WHO.get(params[pk].split(".")[0].split(",")[0], self.who)
                break
        try:
            self._params(ctx, params, svars, depth, skip)
            if "ValidMode" in params:
                self.mode_refs(ctx, params)
        finally:
            self.who = outer

    def mode_refs(self, ctx: str, params: dict) -> None:
        """An effect about triggers (ValidMode$ ...) references each named mode's signature, with its zone direction
        and, when it names one, the types of the cause (ValidCause$ / ValidCard$): Hushwing Gryff is {Creature,
        trig:ChangesZone>Battlefield}."""
        cause = params.get("ValidCause") or params.get("ValidCard") or ""
        heads = set()
        for alt in _alts(cause):
            h, atoms, _ = _filter_atoms(alt)
            if h in self.uni.vocab:
                heads.add(h)
        for m in {trig_word(x, params) for x in _alts(params["ValidMode"])}:
            for h in (sorted(heads) or [None]):
                words = sorted({m} | ({h} if h else set()))
                self.tok(f"ref:{_family(ctx)}:trigger:{self.who}|{'&'.join(words)}")

    def _params(self, ctx: str, params: dict, svars: dict, depth: int, skip: frozenset) -> None:
        for k, v in params.items():
            if STOP.search(k) or k in RESOLVED or k in skip or k in ("AB", "SP", "DB"):
                continue
            self.tok(f"{ctx}|{k}")
            self.value(ctx, k, v, svars, depth)

    def svar(self, ctx: str, body: str, svars: dict, depth: int) -> None:
        """An SVar body: an ability/trigger/static line (Key$ value | ...) or an expression."""
        if "$" not in body:
            return
        m = EXPR.match(body.strip())
        if m and m.group(1) not in ("DB", "AB", "SP", "Mode", "Event"):
            return self.count(ctx, "Amount", body.strip(), svars, depth)
        ps = dict((m.group(1), m.group(2)) for m in re.finditer(r"(\w+)\$\s*([^|]*?)\s*(?=\||$)", body))
        ability = ps.get("DB") or ps.get("AB") or ps.get("SP")
        api = ability or ps.get("Mode") or ps.get("Event") or "?"
        sub = f"{ctx}>{api}"
        self.tok(sub)
        self.params(sub, ps, svars, depth, frozenset() if ability else frozenset({"Mode", "Event"}))
        for k in RESOLVED:
            if k in ps and ps[k] in svars and depth < MAX_DEPTH:
                self.svar(ctx, svars[ps[k]], svars, depth + 1)

    def dies_refs(self, kind: str, filt: str) -> None:
        """What a sacrifice of your permanents matching `filt` WANTS: those types with a death or leaves-the-
        battlefield trigger (they pay off as they go), and the cards that MAKE tokens of those types (free fodder).
        Never the bare type: every creature can be sacrificed, which says nothing about which ones a deck wants."""
        for alt in _alts(filt):
            h, atoms, _ = _filter_atoms(alt)
            words = {w for w in [h] + atoms if w in self.uni.vocab and w not in COLOUR_WORDS}
            if not words and h not in ("Permanent", "Card"):
                continue
            for trig in (DIES, LTB):
                self.tok(f"ref:{kind}|{'&'.join(sorted(words | {trig}))}")
            self.tok(f"ref:{kind}|{'&'.join(sorted('makes:' + w for w in (words or {'Creature'})))}")

    def amount(self, v, default: float = 1.0) -> float:
        """A literal amount, or `default` and a variable marker for an X or a count."""
        if v is None:
            return default
        v = str(v).strip()
        if NUM.match(v):
            return float(v)
        self.variable = True
        return default

    def fills(self, api: str, ps: dict) -> float:
        """How many of its controller's OWN cards this effect puts into the graveyard (0: none)."""
        dest = {ps.get("Destination"), ps.get("DestinationZone"), ps.get("DestinationZone2")}
        mine = lambda v: v is None or v.split(".")[0] in ("You", "Self", "Card") or "YouOwn" in v or "YouCtrl" in v
        if api == "Mill":
            # an opponent-only mill (Mind Sculpt) fills no graveyard of ours
            who = (ps.get("Defined") or ps.get("ValidTgts") or "You").split(".")[0]
            return 0.0 if who.startswith("Opponent") else self.amount(ps.get("NumCards"))
        if api == "Surveil":
            return self.amount(ps.get("Amount"))
        if api in ("Dig", "DigUntil") and GRAVE in dest:
            dig, keep = ps.get("DigNum"), ps.get("ChangeNum", "1")
            if keep == "All":
                return 0.0
            return max(self.amount(dig) - self.amount(keep), 1.0)
        if api == "Discard" and ps.get("Defined", "").split(".")[0] in ("You", "Self"):
            # only a discard of your OWN cards (a loot, a rummage): a targeted discard (Mind Rot) is aimed at the
            # opponent, and nobody casts it on themselves
            return self.amount(ps.get("NumCards"))
        if api == "Sacrifice" and mine(ps.get("Defined")):
            return self.amount(ps.get("Amount"))
        if api == "ChangeZone" and GRAVE in dest and ps.get("Origin") in ("Library", "Hand", "Battlefield") \
                and mine(ps.get("Defined") or ps.get("ChangeType")):
            return self.amount(ps.get("ChangeNum"))
        return 0.0

    def add_fill(self, n: float) -> None:
        if self.depth == 0 and n > 0:
            self.out["is:fills:Graveyard"] += n
            if self.variable:
                self.out["is:fills:Graveyard:variable"] = 1.0
        self.variable = False

    def ability(self, ctx: str, a: dict, svars: dict, depth: int) -> None:
        api = a.get("api") or a.get("mode") or "?"
        ps0 = a.get("params", {})
        self.add_fill(self.fills(api, ps0))
        if self.depth == 0 and api == "Sacrifice" and ps0.get("Defined", "You").split(".")[0] in ("You", "Self") \
                and ps0.get("SacValid") and ps0.get("SacValid") != "Self":
            self.dies_refs("ability:sacrifice:you", ps0["SacValid"])
        if self.depth == 0 and api in ("Token", "CopyPermanent") and ps0.get("TokenScript"):
            n = self.amount(ps0.get("TokenAmount") or ps0.get("NumCopies"))
            self.variable = False
            for script in _alts(ps0["TokenScript"]):
                tk = self.uni.tokens.get(script)
                for st in (tk or {}).get("states", [])[:1]:
                    for w in set(re.split(r"[\s—-]+", st.get("types", ""))):
                        if w in self.uni.vocab:
                            self.out[f"is:makes:{w}"] += n
        if self.depth == 0 and api == "ChangeZone" and ps0.get("Origin", "").startswith(GRAVE) \
                and (self.who == "you" or "YouOwn" in ps0.get("ValidTgts", "") + ps0.get("ChangeType", "")
                     + ps0.get("Defined", "")):
            # returning your own cards from the graveyard: a use of what fills it
            self.tok(f"ref:{_family(ctx) if ctx else 'ability'}:fetch-graveyard:you|fills:Graveyard")
        here = f"{ctx}>{api}" if ctx else f"{a.get('kind')}:{api}"
        self.tok(here)
        self.tok(f"api:{api}")
        self.params(here, a.get("params", {}), svars, depth, frozenset(a.get("lists", {})))
        if a.get("cost") and a.get("kind") in ("AB",):
            self.cost(here, "Cost", a["cost"], svars, depth)
        if "exec" in a:
            self.ability(here, a["exec"], svars, depth + 1)
        if "sub" in a:
            # a sub-ability is the next step of the same chain: its context is this step's path
            self.ability(here, a["sub"], svars, depth + 1)
        for lk, xs in a.get("lists", {}).items():
            for x in xs:
                self.ability(f"{here}>{lk}", x, svars, depth + 1)

    def trait(self, t: dict, svars: dict, origin: str | None) -> None:
        kind = t["kind"]
        if kind in ("T", "S", "R"):
            ctx = f"{kind}:{t.get('mode')}"
            self.tok(ctx)
            if origin:
                self.tok(f"{ctx}|from:{origin}")
            if kind == "T" and self.depth == 0:
                self.tok(f"is:{trig_word(t.get('mode') or '?', t.get('params', {}))}")
                self.tok("is:ab:Triggered")
            self.params(ctx, t.get("params", {}), svars, 0, frozenset({"Mode", "Event"}))
            if "exec" in t:
                self.ability(ctx, t["exec"], svars, 1)
        else:
            if t.get("kind") == "AB" and self.depth == 0:
                self.tok("is:ab:Mana" if t.get("api") == "Mana" else "is:ab:Activated")
            self.ability("", t, svars, 0)


def is_tokens(state: dict, negatable: set[str]) -> Counter:
    out = Counter()
    types = {t for t in re.split(r"[\s—-]+", state.get("types", "")) if t}
    for t in types:
        out[f"is:{t}"] = 1.0
    cols = {COLOURS[c] for c in re.findall(r"[WUBRG]", state.get("colors") or "")}
    for t in negatable - types - cols:
        out[f"is-not:{t}"] = 1.0
    if "Land" not in types:
        out["is:Spell"] = 1.0
    if types & {"Instant", "Sorcery"}:
        out["is:fills:Graveyard"] = 1.0    # itself, as it resolves
    cost = state.get("cost") or ""
    for c in cols:
        out[f"is:{c}"] = 1.0
    syms = re.findall(r"\{([^}]*)\}", cost) if "{" in cost else cost.split()
    pips = Counter()
    for sym in syms:
        for c in set(re.findall(r"[WUBRG]", sym)):
            pips[c] += 1
    if types & {"Creature", "Artifact", "Enchantment", "Planeswalker", "Land", "Battle"}:
        for c, n in pips.items():
            out[f"is:Devotion:{c}"] = float(n)
    if cost and cost != "no cost":
        out["is:mv#"] = float(sum(int(x) if x.isdigit() else 1 for x in syms if x.isdigit() or re.search(r"[WUBRGCS]", x)))
    for k in ("power", "toughness"):
        if NUM.match(state.get(k) or ""):
            out[f"is:{k}#"] = float(state[k])
    return out


def encode(card: dict, uni: "Universe", depth: int = 0) -> Counter:
    tot = Counter()
    for s in card.get("states", []):
        e = Encoder(uni, depth)
        svars = s.get("svars", {})
        for k in s.get("keywords", []):
            head, *args = k["kw"].strip().split(":")
            e.tok(f"kw:{head}")
            if depth == 0:
                e.tok(f"is:kw:{head}")
                for conj in KW_USES.get(head, []):
                    e.tok(f"ref:cost:{head.lower()}:you|{'&'.join(sorted(conj))}")
            for i, arg in enumerate(args):
                # a keyword's arguments are filters, costs or amounts; a trailing English gloss is presentation
                if re.search(r"[a-z]{3,} [a-z]", arg) and "<" not in arg and "$" not in arg:
                    continue
                key = "Cost" if re.match(r"^(\d+|[WUBRGCX]|[WUBRG2]/[WUBRGP])( |$)", arg) else f"arg{i}"
                e.value(f"K:{head}", key, arg, svars, 1)
            for t in k["traits"]:
                e.trait(t, svars, head)
        for t in s.get("traits", []):
            e.trait(t, svars, None)
        toks = Counter(e.out)
        toks.update(is_tokens(s, uni.neg))      # never '+': Counter addition drops zero and negative values
        have = {k["kw"].strip().split(":")[0] for k in s.get("keywords", [])}
        for k in uni.neg_kws - have:
            toks[f"is-not:kw:{k}"] = 1.0
        pre = "" if s["state"] == "Original" else f"{s['state']}/"
        if pre:
            tot[f"has:{s['state']}"] = 1.0
        for k, v in toks.items():
            tot[pre + k] += v
    return tot


def load(path: Path = DUMP) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def negatable_types(cards: list[dict]) -> set[str]:
    """Every type word some card's parameters negate (nonCreature, !Land): the is-not tokens worth having."""
    words = set()
    for c in cards:
        for s in c.get("states", []):
            words.update(t for t in re.split(r"[\s—-]+", s.get("types", "")) if t)
    neg = set()
    blob = re.compile(r"(?:\bnon|!)([A-Z]\w*)")
    for c in cards:
        for s in c.get("states", []):
            neg.update(m for m in blob.findall(json.dumps(s.get("traits", [])) + json.dumps(s.get("keywords", []))
                                                + json.dumps(s.get("svars", {})))
                       if m in words or m in COLOUR_WORDS)
    return neg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=DUMP)
    ap.add_argument("--show", nargs="+")
    a = ap.parse_args()
    cards = load(a.dump)
    uni = Universe(cards, load_tokens(a.dump))
    print(f"{len(cards)} cards, {len(uni.tokens)} tokens, {len(uni.neg)} negatable types", flush=True)
    for c in cards:
        if a.show and c["name"] in a.show:
            t = encode(c, uni)
            print(f"\n{c['name']}: {len(t)} tokens")
            for k, v in sorted(t.items()):
                if not k.startswith("is-not:"):
                    print(f"  {k}" + ("" if v == 1 else f"  {v:g}"))


if __name__ == "__main__":
    sys.exit(main())
