"""Which lands give a constructed deck's spells their best curve-out? A goldfish simulation of the deck's ACTUAL spells,
the teacher the builder's mana net learns from, and the per-land facts the mana net reads as inputs.

  facts     the land table of a format's legal pool, from Forge's own card scripts (never oracle text): the colours each
            land makes FREELY (a mana ability costing only {T}, optionally life, with no spending restriction), whether
            it makes colourless freely, whether it enters tapped, its pain (a painland's coloured mana, Mana Confluence's
            every tap), and for a fetch the basic types it finds and whether they enter tapped.
  sim       one deck: mana spent and life paid over the goldfish curve-out, and the solved mana base (the teacher).
  validate  real lists: their own mana base against the solved one, on the same draws.

*** THE LIMITED (40-card) GOLDFISH IS NOT HERE: it lives only in forge.azbridge.ManaSim (-Daz.goldfish), with no
Python twin; tools/pool_shape_goldfish scores its profiles. ***

*** THIS FILE IS THE REFERENCE. *** forge.azbridge.ManaSim computes the same numbers at build time; the two must agree
EXACTLY (tests/test_mana_sim_parity.py): the same sampled orders (xorshift64* below), the same turn policy, the same
enumeration order and tie-breaks, integer totals. Change one, change both.

THE GOLDFISH (each sampled 60-card order, on the play, turns 1..TURNS): draw (from turn 2); choose the land to play and
the spells to cast together -- among the distinct land types in hand, the one whose resulting untapped lands cast the most
mana value from the hand; ties: play a TAPPED land (it costs nothing this turn), then the least life, then the lowest land
type index -- and cast that set. A turn's casts: the multiset of hand spells with the most total mana value the untapped
lands can pay (each land one mana; a coloured pip needs a land making that colour), least life on a tie, the first in
enumeration order (spell types ascending, copies ascending) on a further tie. Life: a painland 1 when its mana pays a
coloured pip (its colourless is free), Mana Confluence 1 on every tap, a fetch the life its ability costs (a KTK fetch
1, Evolving Wilds 0) when played. A fetch is played as ONE basic of a type the deck plays that it can fetch, and makes
only that colour from then on: each fetchable type is its own candidate under the rule above, and among equal ones the
goldfish takes a colour a spell in hand needs that no land on the battlefield makes yet, then the lowest colour (no
library thinning).

THE TEACHER: the mana base (colour lands only, non-basics up to 4) maximising total mana spent over the samples, by best
single-copy swaps from a start of basics in proportion to pips. Each swap is judged on its base's own deals: the incoming land takes the
outgoing land's position (swap_slots), so a swap changes one card of every sampled hand, never the sample. THE FEATURES of a land: the change in mana spent and in
life paid (per game) when one copy of it replaces one copy of the teacher's most-played basic (its most-played land if it
has no basic), whether it enters tapped, whether its coloured mana is restricted.

Simplifications, the model's and not the game's: hybrid pips count as generic, X as 0, convoke at printed mana value,
delve paid from a graveyard of cracked fetches and cast instants and sorceries only; Nykthos and other non-mana utility give at most one colourless. A land granting a basic type (Urborg) is that
type and gives it to every land while on the battlefield, but a painland tapped for the granted colour still pays its
pain here (the basic type's own ability would not).
"""
from __future__ import annotations

import argparse
import collections
import itertools
import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import forge_paths  # noqa: E402

COLOURS = "WUBRG"
BASICS = {"plains": "W", "island": "U", "swamp": "B", "mountain": "R", "forest": "G"}
TYPE_COLOUR = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}
TURNS = 6
DECK = 60
PAIN_NONE, PAIN_COLOUR, PAIN_ALWAYS = 0, 1, 2
M64 = (1 << 64) - 1


# ---------------------------------------------------------------------------------------------------- land facts

def _script_index(names: set[str]) -> dict[str, list[str]]:
    out = {}
    for p in Path(forge_paths.require(forge_paths.cardsfolder_dir(), "the cardsfolder")).rglob("*.txt"):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = re.match(r"Name:(.+)", text)
        if m and m.group(1).strip().lower() in names:
            out[m.group(1).strip().lower()] = text.splitlines()
    return out


def land_fact(name: str, lines: list[str]) -> dict | None:
    types = next((l[6:] for l in lines if l.startswith("Types:")), "")
    if "Land" not in types.split():
        return None
    free, colourless, restricted, tapped, cond_tapped = set(), False, False, False, False
    fetch, fetch_tapped, fetch_life, pain = set(), False, 0, PAIN_NONE
    # an enters-the-battlefield scry: a self ChangesZone-to-Battlefield trigger whose Execute SVar is DB$ Scry
    svars = {m.group(1): m.group(2) for m in (re.match(r"SVar:([^:]+):(.*)", l) for l in lines) if m}
    scry = 0
    for l in lines:
        if l.startswith("T:") and "Mode$ ChangesZone" in l and "Destination$ Battlefield" in l and "Card.Self" in l:
            ex = re.search(r"Execute\$ (\w+)", l)
            body = svars.get(ex.group(1), "") if ex else ""
            if "DB$ Scry" in body:
                num = re.search(r"ScryNum\$ (\d+)", body)
                scry += int(num.group(1)) if num else 1
    # a DEVOTION mana ability (Nykthos): "{g}, {T}: add mana of a colour equal to your devotion" -- an activated
    # ability costing generic plus the tap whose sub-ability makes mana counted by Count$Devotion; the fact is g
    devotion = 0
    for l in lines:
        if not l.startswith("A:"):
            continue
        cost = re.search(r"Cost\$ ([^|]+)", l)
        g = re.fullmatch(r"(\d+) T", cost.group(1).strip()) if cost else None
        sub = re.search(r"SubAbility\$ (\w+)", l)
        body = svars.get(sub.group(1), "") if sub else ""
        amt = re.search(r"Amount\$ (\w+)", body)
        if g and "DB$ Mana" in body and amt and "Count$Devotion" in svars.get(amt.group(1), ""):
            devotion = int(g.group(1))
    for l in lines:
        if l.startswith("R:") and "ETBTapped" in l:
            if re.search(r"unless|if you control|CheckSVar|IsPresent", l, re.I):
                cond_tapped = True
            else:
                tapped = True
        if not l.startswith("A:"):
            continue
        cost = re.search(r"Cost\$ ([^|]+)", l)
        cost = cost.group(1).strip() if cost else ""
        free_cost = re.fullmatch(r"T( PayLife<\d+>)?", cost) is not None
        if "AB$ Mana" in l:
            prod = re.search(r"Produced\$ ([^|]+)", l)
            prod = prod.group(1).strip() if prod else ""
            cols = set(COLOURS) if "Any" in prod.split() else {c for c in prod.replace("Combo", "").split() if c in COLOURS}
            if "RestrictValid$" in l:
                restricted = restricted or bool(cols)
                continue
            if not free_cost:
                continue
            if cols:
                free |= cols
                if "PayLife" in cost:
                    pain = PAIN_ALWAYS
                elif "SubAbility$ DBPain" in l or "DealDamage" in l:
                    pain = max(pain, PAIN_COLOUR)
            elif prod.split() == ["C"]:
                colourless = True
        elif "AB$ ChangeZone" in l and "Origin$ Library" in l and "Destination$ Battlefield" in l:
            ct = re.search(r"ChangeType\$ ([^|]+)", l)
            ct = ct.group(1).strip() if ct else ""
            if "Land.Basic" in ct:
                fetch |= set(COLOURS)
            else:
                fetch |= {TYPE_COLOUR[t] for t in re.split(r"[,\s]+", ct) if t in TYPE_COLOUR}
            fetch_tapped = "Tapped$ True" in l
            life = re.search(r"PayLife<(\d+)>", cost)
            fetch_life = int(life.group(1)) if life else 0
    # a GRANTED basic land type (Urborg: "Each land is a Swamp"): a static that adds a basic type to every land. The land
    # is that type itself, so it taps for that colour, and while it is on the battlefield every land does too
    grant = set()
    for l in lines:
        if l.startswith("S:") and "Mode$ Continuous" in l and re.search(r"Affected\$ Land\b", l):
            at = re.search(r"AddType\$ ([^|]+)", l)
            if at:
                grant |= {TYPE_COLOUR[t] for t in re.split(r"[\s&,]+", at.group(1).strip()) if t in TYPE_COLOUR}
    if name in BASICS:
        free = {BASICS[name]}
    return {"free": "".join(c for c in COLOURS if c in free), "colourless": int(colourless), "tapped": int(tapped),
            "cond_tapped": int(cond_tapped), "pain": pain, "fetch": "".join(c for c in COLOURS if c in fetch),
            "fetch_tapped": int(fetch_tapped), "fetch_life": fetch_life, "restricted": int(restricted), "scry": scry,
            "devotion": devotion, "legendary": int("Legendary" in types.split()),
            "grant": "".join(c for c in COLOURS if c in grant)}


FACT_FIELDS = ["card", "name", "free", "colourless", "tapped", "cond_tapped", "pain", "fetch", "fetch_tapped", "fetch_life",
               "restricted", "scry", "devotion", "legendary", "grant"]
# A facts table written before fetch_life existed: every fetch paid this much life when played.
OLD_FETCH_LIFE = 1


def cmd_facts(a) -> None:
    pool = {}
    for l in a.pool.read_text(encoding="utf-8").splitlines():
        f = l.split("\t")
        if len(f) >= 3 and f[0] == "card":
            pool[f[1]] = f[2]
    names = set(pool) | set(BASICS)
    scripts = _script_index(names)
    rows = []
    for n in sorted(names):
        if n in scripts:
            f = land_fact(n, scripts[n])
            if f is not None:
                rows.append({"card": n, "name": pool.get(n, n.title()), **f})
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FACT_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(a.out)
    print(f"facts: {len(rows)} lands of {len(names)} pool names -> {a.out}", flush=True)


def read_facts(p: Path) -> dict:
    return {r["card"]: r for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")}


# ---------------------------------------------------------------------------------------------------------- model

def _mask(s: str) -> int:
    return sum(1 << COLOURS.index(c) for c in s)


class Land:
    """A land TYPE as the goldfish sees it in one deck. devotion > 0: its devotion ability's generic cost; legendary:
    a second copy is never played while one is on the battlefield (the legend rule would put one in the graveyard).
    A fetch (fetch True) never reaches the battlefield as itself: played, it becomes ONE basic of a type it can fetch
    (fetched_basic), and its mask is the colours it could become; fetch_life is the life its ability costs."""
    __slots__ = ("mask", "mana", "tapped", "pain", "fetch", "devotion", "legendary", "types", "fetch_life", "grant",
                 "scry")

    def __init__(self, mask: int, mana: int, tapped: bool, pain: int, fetch: bool, devotion: int = 0,
                 legendary: bool = False, types: int = 0, fetch_life: int = 0, grant: int = 0, scry: int = 0):
        self.mask, self.mana, self.tapped, self.pain, self.fetch = mask, mana, tapped, pain, fetch
        self.devotion, self.legendary = devotion, legendary
        # the basic land types it is (WUBRG bits, Plains .. Forest): what a spell's land-type need asks for
        self.types = types
        self.fetch_life = fetch_life
        # the basic land types (as colours) it gives every land while it is on the battlefield (Urborg: Swamp)
        self.grant = grant
        # the cards it scries as it enters (a temple: 1); a fetch's basic scries nothing
        self.scry = scry


def granted(field: list[Land]) -> list[Land]:
    """The battlefield as its lands actually are: while a land that grants a basic type is on it, every land is that type
    too and taps for that colour (a land with no mana ability gains one). Pain is left as the land's own: tapping a
    painland for a granted colour through the basic type costs no life, which this does not model."""
    g = 0
    for L in field:
        g |= L.grant
    if not g:
        return field
    return [Land(L.mask | g, max(L.mana, 1), L.tapped, L.pain, L.fetch, L.devotion, L.legendary, L.types | g,
                 L.fetch_life, L.grant) for L in field]


def fetched_basic(c: int, tapped: bool) -> Land:
    """The basic of colour c (WUBRG index) a fetch becomes when played: that colour only, that basic land type,
    entering tapped if the fetch puts it onto the battlefield tapped."""
    return Land(1 << c, 1, tapped, PAIN_NONE, False, types=1 << c)


def land_of_named(f: dict, basics_mask: int, name: str) -> Land:
    """land_of with the land's basic land types: a basic is its own type, a fetch what it can fetch, a land granting a
    type that type, others none."""
    L = land_of(f, basics_mask)
    L.types = _mask(BASICS[name]) if name in BASICS else (L.mask if L.fetch else L.grant)
    return L


_ENCHANT_BASIC = re.compile(r"Enchant (Plains|Island|Swamp|Mountain|Forest) you control")


def land_needs(segment: str) -> int:
    """The basic land types a spell needs on the battlefield to be cast (WUBRG bits): an Aura whose only legal object
    is a basic land type you control ("Enchant Mountain you control")."""
    m = _ENCHANT_BASIC.search(segment)
    return _mask(BASICS[m.group(1).lower()]) if m else 0


def land_of(f: dict, basics_mask: int) -> Land:
    L = _land_of(f, basics_mask)
    L.scry = int(f.get("scry", 0) or 0)
    return L


def _land_of(f: dict, basics_mask: int) -> Land:
    dev = int(f.get("devotion", 0) or 0)
    leg = bool(int(f.get("legendary", 0) or 0))
    g = _mask(f.get("grant") or "")
    if g:
        # it is the type it grants: it taps for that colour (plus whatever it makes of its own)
        return Land(_mask(f["free"]) | g, 1, bool(int(f["tapped"])), int(f["pain"]), False, dev, leg, grant=g)
    if f["free"]:
        return Land(_mask(f["free"]), 1, bool(int(f["tapped"])), int(f["pain"]), False, dev, leg)
    if f["fetch"]:
        m = _mask(f["fetch"]) & basics_mask
        fl = f.get("fetch_life")
        return Land(m, 1 if m else 0, bool(int(f["fetch_tapped"])), PAIN_NONE, True, dev, leg,
                    fetch_life=OLD_FETCH_LIFE if fl in (None, "") else int(fl))
    return Land(0, 1 if int(f["colourless"]) else 0, bool(int(f["tapped"])), PAIN_NONE, False, dev, leg)


def _mana_of(lands: dict[str, int], facts: dict) -> tuple[int, int]:
    """(colours made, basic land types present) of a mana base, as WUBRG masks: castable's reading of the lands."""
    basics_mask = 0
    for b, c in BASICS.items():
        if lands.get(b, 0):
            basics_mask |= _mask(c)
    colours = types = 0
    for nm, q in lands.items():
        if q <= 0:
            continue
        L = land_of_named(facts[nm], basics_mask, nm)
        if L.mana:
            colours |= L.mask
        types |= L.types
    return colours, types


def missing(deck: "Deck", lands: dict[str, int], facts: dict) -> int:
    """The WUBRG bits a mana base lacks for this deck's spells: a pip colour no land makes, or a needed basic land type
    no land is (castable, over every spell). 0: it casts every spell."""
    colours, types = _mana_of(lands, facts)
    out = 0
    for mv, pips, needs, *_ in deck.spell_costs:
        out |= (sum(1 << c for c in range(5) if pips[c]) & ~colours) | (needs & ~types)
    return out


def make_castable(deck: "Deck", base: dict[str, int], facts: dict) -> dict[str, int]:
    """The start base made to cast every spell: for each missing bit (WUBRG order) one copy of the most common basic
    holding two or more (ties: name order) becomes that basic. Left as is when no basic can give a copy."""
    base = dict(base)
    basic_of = {v: k for k, v in BASICS.items()}
    for c in range(5):
        if not missing(deck, base, facts) >> c & 1:
            continue
        donors = sorted((n for n in base if n in BASICS and base[n] >= 2), key=lambda n: (-base[n], n))
        if not donors:
            break
        base[donors[0]] -= 1
        base[basic_of[COLOURS[c]]] = base.get(basic_of[COLOURS[c]], 0) + 1
    return base


def castable(segment: str, lands: dict[str, int], facts: dict) -> bool:
    """Whether a spell can ever be cast from this mana base: each colour among its pips is made by some land of the deck
    (a fetch counts for the basics it can fetch in this deck), and each basic land type it needs on the battlefield
    (land_needs: "Enchant Mountain you control") is some land's type. lands: the deck's lands, name -> copies (names as
    in facts). Only lands make mana here, as in the goldfish: a colour that only a creature or artifact makes reads as
    missing."""
    colours, types = _mana_of(lands, facts)
    _, pips = spell_cost(segment.split("|")[0])
    need = sum(1 << c for c in range(5) if pips[c])
    return not (need & ~colours) and not (land_needs(segment) & ~types)


PERMANENT_TYPES = ("Creature", "Artifact", "Enchantment", "Planeswalker")


def is_permanent(segment: str) -> bool:
    """A catalog segment (cost | type | text | P/T) names a permanent spell: devotion counts its pips once cast."""
    f = segment.split("|")
    return len(f) > 1 and any(t in f[1] for t in PERMANENT_TYPES)


_DELVE = re.compile(r"(?:^|\n)\s*Delve\b")


def spell_yard(segment: str) -> tuple[int, int]:
    """(delve generic, goes to the graveyard when cast) of a catalog segment (cost | type | text | P/T): the generic part of
    the cost of a spell with Delve (0 without), and 1 for an instant or sorcery."""
    f = segment.split("|")
    mv, pips = spell_cost(f[0])
    delve = mv - sum(pips) if len(f) > 2 and _DELVE.search(f[2]) else 0
    return delve, int(len(f) > 1 and ("Instant" in f[1] or "Sorcery" in f[1]))


# unconditional only: "As long as an opponent controls more lands than you, you may play lands ..." is not matched
_TOP_LANDS = re.compile(r"(?:^|\n|, and )\s*you may play lands from the top of your library", re.I)
_LAND_LIFE = re.compile(r"Whenever a land (?:you control enters|enters the battlefield under your control), you gain "
                        r"(\d+|one|two) life")


def spell_top(segment: str) -> tuple[int, int]:
    """(plays lands from the top of the library, life gained whenever a land you control enters) of a catalog segment:
    what a permanent like Courser of Kruphix gives the goldfish once it is on the battlefield."""
    f = segment.split("|")
    text = f[2] if len(f) > 2 else ""
    m = _LAND_LIFE.search(text)
    gain = 0 if m is None else {"one": 1, "two": 2}.get(m.group(1), None) or int(m.group(1))
    return int(bool(_TOP_LANDS.search(text))), gain


def spell_cost(cost: str) -> tuple[int, tuple[int, ...]]:
    """(mana value, pips per colour WUBRG): single-colour pips count; generic digits, hybrid and the rest are generic;
    X is 0."""
    mv, pips = 0, [0] * 5
    for s in re.findall(r"\{([^}]+)\}", cost):
        if s.isdigit():
            mv += int(s)
        elif s in COLOURS:
            pips[COLOURS.index(s)] += 1
            mv += 1
        elif s not in ("X", "Y", "Z"):
            mv += 1
    return mv, tuple(pips)


class Rng:
    """xorshift64* -- the shared sample generator (ManaSim.Rng is its twin)."""

    def __init__(self, seed: int):
        self.x = (seed * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & M64 or 1

    def next(self) -> int:
        x = self.x
        x ^= x >> 12
        x ^= (x << 25) & M64
        x ^= x >> 27
        self.x = x
        return (x * 0x2545F4914F6CDD1D) & M64

    def below(self, n: int) -> int:
        return (self.next() >> 11) % n


def orders(samples: int, seed: int) -> list[list[int]]:
    """Each sample a permutation of 0..59 (Fisher-Yates, last index first)."""
    out = []
    for s in range(samples):
        r = Rng(seed * 1_000_003 + s)
        p = list(range(DECK))
        for i in range(DECK - 1, 0, -1):
            j = r.below(i + 1)
            p[i], p[j] = p[j], p[i]
        out.append(p)
    return out


def _pay(lands: list[Land], pips: tuple[int, ...], mv: int) -> int | None:
    """The least life to pay a cost of mana value mv with these untapped lands, or None if they cannot."""
    if mv > sum(l.mana for l in lands):
        return None
    need = [c for c in range(5) for _ in range(pips[c])]
    n = len(lands)
    best = [None]

    def rec(k: int, used: int, life: int):
        if best[0] is not None and life >= best[0]:
            return
        if k == len(need):
            # generic from the rest, cheapest first: free lands, then painlands' colourless (free), then Confluence
            rest = sorted(((1 if lands[i].pain == PAIN_ALWAYS else 0) for i in range(n)
                           if not used >> i & 1 and lands[i].mana), )
            g = mv - len(need)
            if g > len(rest):
                return
            total = life + sum(rest[:g])
            if best[0] is None or total < best[0]:
                best[0] = total
            return
        c = need[k]
        for i in range(n):
            if used >> i & 1 or not lands[i].mana or not lands[i].mask >> c & 1:
                continue
            rec(k + 1, used | 1 << i, life + (1 if lands[i].pain in (PAIN_COLOUR, PAIN_ALWAYS) else 0))

    rec(0, 0, 0)
    return best[0]


def best_cast(lands: list[Land], hand: dict[int, int], spells: list[tuple], field_types: int = 0, yard: int = 0):
    """(mana spent, life, {spell type: copies cast}) for the turn: the multiset of hand spells with the most total mana
    value these lands can pay, least life on a tie, the first in enumeration order on a further tie. A spell (mv, pips
    [, needs[, delve generic, to graveyard]]) whose land-type needs are not all in field_types (the battlefield's basic
    land types) is not cast. DELVE: the chosen copies pay their total mana value less min(yard, their delve generic),
    the graveyard's `yard` cards shared among them; the mana spent is the printed total."""
    types = sorted(t for t, q in hand.items() if q)
    cap = sum(l.mana for l in lands)
    best = (0, 0, {})

    def rec(i: int, mv: int, dg: int, pips: list[int], chosen: dict):
        nonlocal best
        if i == len(types):
            if mv == 0:
                return
            life = _pay(lands, tuple(pips), mv - min(yard, dg))
            if life is None:
                return
            if mv > best[0] or (mv == best[0] and life < best[1]):
                best = (mv, life, dict(chosen))
            return
        t = types[i]
        smv, spips = spells[t][0], spells[t][1]
        needs = spells[t][2] if len(spells[t]) > 2 else 0
        sd = spells[t][3] if len(spells[t]) > 3 else 0
        for q in range(0, (0 if needs & ~field_types else hand[t]) + 1):
            # what the copies so far pay never falls as a copy is added (a copy's delve is at most its own cost)
            if mv + q * smv - min(yard, dg + q * sd) > cap:
                break
            if q:
                chosen[t] = q
            rec(i + 1, mv + q * smv, dg + q * sd, [pips[c] + q * spips[c] for c in range(5)], chosen)
        chosen.pop(t, None)

    rec(0, 0, 0, [0] * 5, {})
    return best


def turn_cast(field: list[Land], hand: dict[int, int], spells: list, dev: list[int], yard: int = 0):
    """best_cast with the field's first devotion land also tried ACTIVATED: for each colour whose devotion D beats
    tapping it and the lands paying its cost (D >= cost + 2), and each set of `cost` other mana lands paying it (in
    index order), those lands are replaced by D single lands of that colour -- capped at the hand's total mana value,
    past which more mana pays nothing more. Strictly better casts only (more mana, or as much for less life; every-tap
    pain on a land paying the cost counts)."""
    field = granted(field)
    # the battlefield's basic land types, from the field itself (the activation's payers are still on the battlefield)
    ft = 0
    for L in field:
        ft |= L.types
    best = best_cast(field, hand, spells, ft, yard)
    idx = next((i for i, L in enumerate(field) if L.devotion and L.mana), None)
    if idx is None:
        return best
    g = field[idx].devotion
    others = [i for i in range(len(field)) if i != idx and field[i].mana]
    cap = sum(spells[t][0] * q for t, q in hand.items() if q)
    for c in range(5):
        d = min(dev[c], cap)
        if d < g + 2:
            continue
        for combo in itertools.combinations(others, g):
            keep = [field[i] for i in range(len(field)) if i != idx and i not in combo]
            extra = sum(1 for i in combo if field[i].pain == PAIN_ALWAYS)
            mv, lf, ch = best_cast(keep + [Land(1 << c, 1, False, PAIN_NONE, False)] * d, hand, spells, ft, yard)
            if mv > best[0] or (mv == best[0] and lf + extra < best[1]):
                best = (mv, lf + extra, ch)
    return best


def turn_cast_memo(field: list[Land], hand: dict[int, int], spells: list, dev: list[int], memo: dict | None,
                   yard: int = 0):
    """turn_cast, remembered per deck: a turn's best cast depends only on the battlefield's lands as they are (their
    colours, mana, pain, devotion cost and types, in order), the hand's spell counts, the devotion when a devotion
    land can read it, and the graveyard when a delve spell is in hand -- the key ManaSim.castKey uses."""
    if memo is None:
        return turn_cast(field, hand, spells, dev, yard)
    g = granted(field)
    lk = tuple((L.mask, L.mana, L.pain, L.devotion, L.types) for L in g)
    dv = tuple(dev) if any(L.devotion and L.mana for L in g) else None
    yd = yard if any(q and len(spells[t]) > 3 and spells[t][3] for t, q in hand.items()) else None
    key = (lk, tuple(sorted((t, q) for t, q in hand.items() if q)), dv, yd)
    hit = memo.get(key)
    if hit is None:
        mv, lf, ch = turn_cast(field, hand, spells, dev, yard)
        hit = memo[key] = (mv, lf, tuple(sorted(ch.items())))
    return hit[0], hit[1], dict(hit[2])


def scry_keep(is_land: bool, mv: int, turn: int, hand_lands: int, field_lands: int) -> bool:
    """Is a card seen by a scry kept on top? hand_lands: the lands in hand plus those already kept above it;
    field_lands: on the battlefield, the scry land included. A land is kept while the land drops left in the scored
    turns outnumber the lands in hand; a spell is kept when those drops are covered, or when the lands in play and in
    hand already reach its mana value (it is castable on time anyway)."""
    drops = TURNS - turn
    if is_land:
        return hand_lands < drops
    return hand_lands >= drops or mv <= field_lands + hand_lands


def scry(deck: list[int], order: list[int], nxt: int, n: int, n_land_types: int, spells: list, turn: int,
         hand_lands: int, field_lands: int) -> list[int]:
    """The order after scrying n from position nxt: the kept cards stay on top in their order, the rest go to the
    bottom in their order. Returns a new list (a sampled order is shared by every option)."""
    top, keep, bottom = order[nxt:nxt + n], [], []
    h = hand_lands
    for i in top:
        c = deck[i]
        land = c < n_land_types
        if scry_keep(land, 0 if land else spells[c - n_land_types][0], turn, h, field_lands):
            keep.append(i)
            h += 1 if land else 0
        else:
            bottom.append(i)
    return order[:nxt] + keep + order[nxt + n:] + bottom


def held_cast(field: list[Land], held: list[Land], hand: dict[int, int], spells: list, dev: list[int],
              memo: dict | None, yard: int, wanted: int = 0):
    """The turn's best cast (turn_cast_memo) with each held fetch kept or cracked into one basic it can fetch, every
    combination in itertools.product order (per fetch: kept, then its colours ascending; the last fetch fastest),
    strictly better only (more mana, or as much for less life, or as much of both fetching more of `wanted`, the colours
    the hand needs that the battlefield does not make): (mana spent, life, chosen, combo), combo[k] the colour held
    fetch k became, -1 kept. A cracked fetch's basic joins the field after `field`, its life is paid and it is in
    the graveyard for the casts."""
    best, best_w = None, 0
    for combo in itertools.product(*[[-1] + [c for c in range(5) if F.mask >> c & 1] for F in held]):
        f, lf0, k, cm = list(field), 0, 0, 0
        for F, c in zip(held, combo):
            if c >= 0:
                f.append(fetched_basic(c, False))
                lf0 += F.fetch_life
                k += 1
                cm |= 1 << c
        mv, lf, chosen = turn_cast_memo(f, hand, spells, dev, memo, yard + k)
        w = bin(cm & wanted).count("1")
        if (best is None or mv > best[0] or (mv == best[0] and lf + lf0 < best[1])
                or (mv == best[0] and lf + lf0 == best[1] and w > best_w)):
            best, best_w = (mv, lf + lf0, chosen, combo), w
    return best


def goldfish(deck: list[int], lands: list[Land], spells: list, order: list[int], n_land_types: int,
             perm: list[bool] | None = None, memo: dict | None = None):
    """One sampled game: (mana spent, life paid, seen). deck[i] < n_land_types is a land type, else a spell type + offset.
    seen: the deck positions the game looked at, as a bit mask (drawn, scried, revealed on top): what per_sample's reuse
    of a known game is judged by.
    DEVOTION: the single-colour pips of the permanents cast on earlier turns (perm[t]: spell type t is a permanent).
    memo: the deck's turn_cast memo (its spells are fixed).
    *** AN UNTAPPED FETCH IS HELD, NOT CRACKED ON PLAY (held_cast). *** It waits on the battlefield as a land that can
    still become any basic it can fetch; every turn's cast tries each held fetch kept or cracked into each of those basics,
    kept first and strictly better only, so it is cracked when a spell needs its mana or the graveyard needs its card.
    Cracking is when its life is paid, it goes to the graveyard, its basic enters (landfall life) and a revealed top card
    can be shuffled away. A fetch whose basic enters tapped (Evolving Wilds) is cracked on play: holding it gains nothing.
    *** THE GRAVEYARD FEEDS DELVE (spell_yard). *** A fetch played puts itself in the graveyard, and an instant or sorcery
    goes there once cast. A delve spell pays one generic mana less per card it exiles from there, the copies cast in a turn
    sharing the cards (best_cast), and the cards exiled leave it; what is scored is still the printed mana value, so a
    Tasigur cast on turn 4 is a 6 spent on turn 4. Without it a fetch's graveyard card is worth nothing and Dig Through
    Time is never cast. Creatures dying and discards are not seen: a goldfish has no opponent.
    *** A PERMANENT THAT PLAYS LANDS FROM THE TOP (spell_top: Courser of Kruphix) *** works from the turn after it is
    cast: a land on top of the library is a land-play candidate like one in hand (played, it leaves the library and the
    hand keeps its own); a fetch cracked under it shuffles away a top card the coming turns do not need (the scry_keep
    rule; a wanted card stays, as if the fetch were cracked later); and its landfall life is gained for every land that
    enters, twice for a fetch (the fetch, then its basic), as negative life paid.
    *** A SCRY LAND LOOKS AT THE LIBRARY AS IT ENTERS (scry_keep). *** Each card seen is kept on top when it is what
    the coming turns need and goes to the bottom otherwise, so a temple's better draws show up as mana spent and a hull
    can prefer it to a basic. Without that a temple is only a land that enters tapped."""
    perm = perm or [False] * len(spells)
    dev = [0] * 5
    hand_l, hand_s = collections.Counter(), collections.Counter()
    seen = 0
    for i in order[:7]:
        seen |= 1 << i
        c = deck[i]
        if c < n_land_types:
            hand_l[c] += 1
        else:
            hand_s[c - n_land_types] += 1
    nxt, field, spent, life, yard = 7, [], 0, 0, 0
    tops, gain = 0, 0              # permanents playing lands from the top; life they gain per land entering
    held = []                      # the fetches on the battlefield not yet cracked
    for turn in range(1, TURNS + 1):
        if turn > 1:
            seen |= 1 << order[nxt]
            c = deck[order[nxt]]
            nxt += 1
            if c < n_land_types:
                hand_l[c] += 1
            else:
                hand_s[c - n_land_types] += 1
        # a land on top is a candidate like one in hand while a top-lands permanent is out (the top card is seen)
        if tops and nxt < len(order):
            seen |= 1 << order[nxt]
        top_land = deck[order[nxt]] if tops and nxt < len(order) and deck[order[nxt]] < n_land_types else -1
        if top_land >= 0:
            hand_l[top_land] += 1
        best = None
        # the colours a spell in hand needs that no land on the battlefield makes yet: a fetch's tie-break
        made = 0
        for F in granted(field):
            if F.mana:
                made |= F.mask
        wanted = 0
        for t, q in hand_s.items():
            if q:
                for c in range(5):
                    if spells[t][1][c]:
                        wanted |= 1 << c
        wanted &= ~made
        for lt in sorted(t for t, q in hand_l.items() if q):
            L = lands[lt]
            if L.legendary and any(F is L for F in field):
                continue
            if L.fetch and L.mask and not L.tapped:
                # held: it may be cracked this very turn, into the basic the turn's casts want
                mv, lf, chosen, combo = held_cast(field, held + [L], hand_s, spells, dev, memo, yard, wanted)
                key = (mv, 0, -lf, -lt, 0, 1)
                if best is None or key > best[0]:
                    best = (key, lt, None, mv, lf, chosen, False, combo)
                continue
            # *** A FETCH IS PLAYED AS ONE BASIC, NOT AS A LAND OF EVERY COLOUR IT COULD FETCH. *** Each colour it can
            # fetch is its own candidate; the one placed makes only that colour for the rest of the game.
            places = ([(fetched_basic(c, L.tapped), c) for c in range(5) if L.mask >> c & 1]
                      if L.fetch and L.mask else [(L, -1)])
            for P, c in places:
                untapped = field + ([] if P.tapped else [P])
                # a fetch played is in the graveyard before this turn's casts
                mv, lf, chosen, combo = held_cast(untapped, held, hand_s, spells, dev, memo,
                                                  yard + (1 if c >= 0 else 0), wanted)
                lf += L.fetch_life if L.fetch else 0
                want = 1 if c >= 0 and wanted >> c & 1 else 0
                key = (mv, 1 if L.tapped else 0, -lf, -lt, want, -c)
                if best is None or key > best[0]:
                    best = (key, lt, P, mv, lf, chosen, c >= 0, combo)
        if top_land >= 0:
            hand_l[top_land] -= 1
        fetched = played = False
        hl = held                                # the held fetches the chosen cast's combo is over
        if best is None:                         # no land in hand
            mv, lf, chosen, combo = held_cast(field, held, hand_s, spells, dev, memo, yard, wanted)
        else:
            _, lt, P, mv, lf, chosen, fetched, combo = best
            played = True
            yard += 1 if fetched else 0
            if lt == top_land:
                nxt += 1                         # played from the top: the hand keeps its copy
            else:
                hand_l[lt] -= 1
            if P is None:
                hl = held + [lands[lt]]
            else:
                field = field + [P]
        # the fetches cracked this turn become their basics, after the land played, in the order they were held
        cracked, held = 0, []
        for F, c in zip(hl, combo):
            if c >= 0:
                field = field + [fetched_basic(c, False)]
                cracked += 1
            else:
                held.append(F)
        yard += cracked
        h, on = sum(hand_l.values()), len(field) + len(held)
        if played and lands[lt].scry and turn < TURNS:
            for i in order[nxt:nxt + lands[lt].scry]:
                seen |= 1 << i
            order = scry(deck, order, nxt, lands[lt].scry, n_land_types, spells, turn, h, on)
        if tops and turn < TURNS:
            # each fetch cracked under a revealed top shuffles away a card the coming turns do not need
            for _ in range((1 if fetched else 0) + cracked):
                for i in order[nxt:nxt + 1]:
                    seen |= 1 << i
                order = scry(deck, order, nxt, 1, n_land_types, spells, turn, h, on)
        for t, q in chosen.items():
            hand_s[t] -= q
            if perm[t]:
                for c in range(5):
                    dev[c] += q * spells[t][1][c]
        # the cards the delve spells exiled leave the graveyard; the instants and sorceries cast join it
        used = sum(q * spells[t][3] for t, q in chosen.items() if len(spells[t]) > 3)
        yard += sum(q * spells[t][4] for t, q in chosen.items() if len(spells[t]) > 4) - min(yard, used)
        spent += mv
        life += lf
        # landfall: the land played, a fetch's basic on play, each basic cracked from a held fetch
        life -= gain * ((1 if played else 0) + (1 if fetched else 0) + cracked)
        for t, q in chosen.items():
            if len(spells[t]) > 6:
                tops += q * spells[t][5]
                gain += q * spells[t][6]
    return spent, life, seen


class Deck:
    """A deck's spells as cost types and its land slots, for the goldfish."""

    def __init__(self, spells: dict[str, int], catalog: dict[str, str]):
        self.spell_names = sorted(spells)
        self.spell_costs = [(*spell_cost(catalog.get(n, "").split("|")[0]), land_needs(catalog.get(n, "")),
                             *spell_yard(catalog.get(n, "")), *spell_top(catalog.get(n, ""))) for n in self.spell_names]
        self.spell_counts = [spells[n] for n in self.spell_names]
        self.spell_perm = [is_permanent(catalog.get(n, "")) for n in self.spell_names]
        self.pips = collections.Counter()
        for (mv, p, *_), q in zip(self.spell_costs, self.spell_counts):
            for c in range(5):
                self.pips[c] += q * p[c]
        self.casts = {}

    @classmethod
    def from_costs(cls, costs: dict[str, tuple]) -> "Deck":
        """A deck from explicit costs, name -> (copies, mana value, pips WUBRG[, permanent[, land-type needs[, delve
        generic, to graveyard[, lands from the top, landfall life]]]]): the parity check's input, so both implementations
        see the same costs whatever parses them."""
        d = cls.__new__(cls)
        d.spell_names = sorted(costs)
        d.spell_costs = [(costs[n][1], tuple(costs[n][2]), int(costs[n][4]) if len(costs[n]) > 4 else 0,
                          int(costs[n][5]) if len(costs[n]) > 5 else 0, int(costs[n][6]) if len(costs[n]) > 6 else 0,
                          int(costs[n][7]) if len(costs[n]) > 7 else 0, int(costs[n][8]) if len(costs[n]) > 8 else 0)
                         for n in d.spell_names]
        d.spell_counts = [costs[n][0] for n in d.spell_names]
        d.spell_perm = [bool(costs[n][3]) if len(costs[n]) > 3 else False for n in d.spell_names]
        d.pips = collections.Counter()
        for (mv, p, *_), q in zip(d.spell_costs, d.spell_counts):
            for c in range(5):
                d.pips[c] += q * p[c]
        d.casts = {}
        return d

    def evaluate(self, land_counts: dict[str, int], facts: dict, ords: list[list[int]], slots: list[str] | None = None):
        """(total mana spent, total life paid) over the sampled orders for this mana base. `slots`: the land in each
        land position (default canonical_slots): a swap evaluated on its base's slots with the incoming land in the
        outgoing land's position (swap_slots) deals every sampled order exactly as the base does except that one card."""
        per = self.per_sample(canonical_slots(land_counts) if slots is None else slots, facts, ords)
        return sum(x[0] for x in per), sum(x[1] for x in per)

    def per_sample(self, slots: list[str], facts: dict, ords: list[list[int]],
                   known: tuple = ()) -> list[tuple[int, int, int]]:
        """(mana spent, life paid, seen) of each sampled game. `known`: layouts already played, each (per-sample results,
        land slots); a game takes its result from the first one it cannot tell apart from this one -- the same basic
        types, and none of the positions where the two differ among the cards THAT game saw -- and is played otherwise.

        *** A GAME THAT SEES NONE OF THE POSITIONS WHERE TWO LAYOUTS DIFFER IS THE SAME GAME. *** Every card it sees lies
        where it did, and the land types it holds keep their relative order (the goldfish breaks ties by that order), so
        its turns are identical; only the basics a fetch can find depend on cards it has not seen. What it saw is its
        own record (goldfish's seen), not the hand and one draw a turn: a scry looks past them and a revealed top shows one."""
        names = sorted(set(slots))
        basics_mask = 0
        for b, c in BASICS.items():
            if b in names:
                basics_mask |= _mask(c)
        lands = [land_of_named(facts[n], basics_mask, n) for n in names]
        at = {n: i for i, n in enumerate(names)}
        deck = [at[n] for n in slots]
        for j, q in enumerate(self.spell_counts):
            deck += [len(names) + j] * q
        if len(deck) != DECK:
            raise ValueError(f"deck has {len(deck)} cards, not {DECK}")
        usable = []
        for per, ks in known:
            kmask = 0
            for b, c in BASICS.items():
                if b in ks:
                    kmask |= _mask(c)
            if kmask == basics_mask and len(ks) == len(slots):
                usable.append((per, sum(1 << k for k in range(len(slots)) if ks[k] != slots[k])))
        out = []
        for i, o in enumerate(ords):
            src = next((per for per, diff in usable if not per[i][2] & diff), None)
            out.append(src[i] if src is not None
                       else goldfish(deck, lands, self.spell_costs, o, len(names), self.spell_perm, self.casts))
        return out


def canonical_slots(land_counts: dict[str, int]) -> list[str]:
    """The lands in their land positions: by name, copies consecutive."""
    return [n for n in sorted(n for n, q in land_counts.items() if q) for _ in range(land_counts[n])]


def swap_slots(slots: list[str], out: str, inn: str) -> list[str]:
    """`slots` with its LAST copy of `out` replaced by `inn`, in that position.

    *** A SWAP MUST BE JUDGED ON THE SAME DEALS AS ITS BASE. *** Rebuilt from counts, a deck with one copy changed lays
    its lands out anew (by name), every later land shifts a position, and each sampled order deals different hands: the
    comparison then measures a different sample, not the swap, and the greedy search chases that noise."""
    k = len(slots) - 1 - slots[::-1].index(out)
    out_slots = list(slots)
    out_slots[k] = inn
    return out_slots


def teacher_candidates(deck: Deck, facts: dict, legal: set[str], no_always: bool = False) -> list[str]:
    """Basics of the deck's colours and of every basic land type a spell needs (a deck with Chained to the Rocks may play
    Mountains whatever its colours: the goldfish casts it only with one), every legal colour land making or fetching one
    of the deck's colours, and every devotion land (its value is the deck's own devotion, which the goldfish counts),
    sorted by name; with no_always, never a land whose every tap costs life (Mana Confluence)."""
    cols = {COLOURS[c] for c in range(5) if deck.pips[c]}
    needs = 0
    for c in deck.spell_costs:
        needs |= c[2]
    basic_cols = cols | {COLOURS[c] for c in range(5) if needs >> c & 1}
    out = []
    for n, f in facts.items():
        if n not in legal or int(f["restricted"]) and not f["free"]:
            continue
        if no_always and int(f["pain"]) == PAIN_ALWAYS:
            continue
        if n in BASICS:
            if BASICS[n] in basic_cols:
                out.append(n)
        elif (set(f["free"] or f["fetch"]) | set(f.get("grant") or "")) & cols or int(f.get("devotion", 0) or 0):
            out.append(n)
    return sorted(out)


def start_base(deck: Deck, n_lands: int) -> dict[str, int]:
    """Basics in proportion to the deck's pips (largest remainder; colourless decks: Plains)."""
    tot = sum(deck.pips.values())
    basic_of = {v: k for k, v in BASICS.items()}
    if not tot:
        return {"plains": n_lands}
    share = [(deck.pips[c] * n_lands / tot, c) for c in range(5) if deck.pips[c]]
    counts = {basic_of[COLOURS[c]]: int(v) for v, c in share}
    rem = n_lands - sum(counts.values())
    for v, c in sorted(share, key=lambda x: (-(x[0] - int(x[0])), x[1]))[:rem]:
        counts[basic_of[COLOURS[c]]] += 1
    return counts


LAM_CURVE = (0, 1)        # the most mana spent, life ignored
LAM_NO_LIFE = (1, 0)      # the least life paid, then the most mana spent


def better(ts: int, tl: int, rs: int, rl: int, lam: tuple[int, int] | None) -> bool:
    """Is (spent ts, life tl) strictly better than (rs, rl)? lam None: more mana spent. lam (num, den), den > 0: more of
    spent - (num / den) * life, in exact integer arithmetic so both implementations decide every tie alike. den 0: less
    life, then more mana."""
    if lam is None:
        return ts > rs
    num, den = lam
    if den == 0:
        return tl < rl or (tl == rl and ts > rs)
    return (ts - rs) * den > num * (tl - rl)


def solve(deck: Deck, n_lands: int, facts: dict, legal: set[str], ords, max_iters: int = 50, no_always: bool = False,
          life_cap: float | None = None, lam: tuple[int, int] | None = None):
    """A teacher: best single-copy swaps (out in name order, in in candidate order, strictly better only) until none
    helps; with life_cap, only bases paying at most that much life per game (the start, basics, pays none); with lam,
    better is judged by better(). Returns (land counts, total spent, total life)."""
    cand = teacher_candidates(deck, facts, legal, no_always)
    # *** EVERY OPTION CASTS EVERY SPELL. *** The goldfish scores mana spent, and a one-mana card that needs a Mountain
    # (Chained to the Rocks) is worth less to it than a Nykthos: left free, it would build the deck that cannot cast the
    # card. The start casts everything (make_castable) and no swap may break that, unless no start could.
    cur = make_castable(deck, start_base(deck, n_lands), facts)
    cur_slots = canonical_slots(cur)
    keep_castable = missing(deck, cur, facts) == 0
    cur_per = deck.per_sample(cur_slots, facts, ords)
    s, l = sum(x[0] for x in cur_per), sum(x[1] for x in cur_per)
    cap = None if life_cap is None else life_cap * len(ords)
    # the previous iteration's trials, by swap: a trial differs from its namesake there only where the chosen swap did
    prev = {}
    for _ in range(max_iters):
        top = None
        played = {}
        for out in sorted(n for n, q in cur.items() if q):
            for inn in cand:
                if inn == out or (inn not in BASICS and cur.get(inn, 0) >= 4):
                    continue
                trial = dict(cur)
                trial[out] -= 1
                trial[inn] = trial.get(inn, 0) + 1
                if keep_castable and missing(deck, trial, facts):
                    continue
                trial_slots = swap_slots(cur_slots, out, inn)
                known = ((cur_per, cur_slots),) + ((prev[out, inn],) if (out, inn) in prev else ())
                per = deck.per_sample(trial_slots, facts, ords, known)
                played[out, inn] = (per, trial_slots)
                ts, tl = sum(x[0] for x in per), sum(x[1] for x in per)
                if cap is not None and tl > cap:
                    continue
                if better(ts, tl, *((top[1], top[2]) if top else (s, l)), lam):
                    top = (trial, ts, tl, trial_slots, per)
        if top is None:
            break
        cur, s, l, cur_slots, cur_per = top
        prev = played
    return {n: q for n, q in cur.items() if q}, s, l


def hull(deck: Deck, n_lands: int, facts: dict, legal: set[str], ords, max_iters: int = 50) -> list:
    """The teacher's HULL: the mana bases on the upper edge of the convex hull of (life paid, mana spent), most mana
    first, each (land counts, total spent, total life).

    A goldfish has no opponent, so it cannot say what a point of life is worth; what it can say is which bases are best
    for SOME exchange rate between mana and life. Those are the hull's vertices: the best of spent - lambda * life for
    some lambda >= 0, and no base inside the hull is best for any. The games choose among them. Traced exactly: the two
    ends (life ignored; least life), then, between two vertices found, the solve at the lambda where they tie; a base
    strictly above the line joining them is a new vertex and both sides are searched again. The greedy search can stop
    at a local best, so the result is filtered to the upper hull of what was found."""
    a = solve(deck, n_lands, facts, legal, ords, max_iters, lam=LAM_CURVE)
    b = solve(deck, n_lands, facts, legal, ords, max_iters, lam=LAM_NO_LIFE)
    pts = [a] + ([b] if (b[1], b[2]) != (a[1], a[2]) else [])
    stack = [(a, b)] if a[1] > b[1] and a[2] > b[2] else []
    while stack:
        p_, q_ = stack.pop()
        num, den = p_[1] - q_[1], p_[2] - q_[2]
        r = solve(deck, n_lands, facts, legal, ords, max_iters, lam=(num, den))
        if (r[1] - p_[1]) * den > num * (r[2] - p_[2]) and all((r[1], r[2]) != (x[1], x[2]) for x in pts):
            pts.append(r)
            if p_[1] > r[1] and p_[2] > r[2]:
                stack.append((p_, r))
            if r[1] > q_[1] and r[2] > q_[2]:
                stack.append((r, q_))
    return upper_hull(pts)


def upper_hull(pts: list) -> list:
    """The points (counts, spent, life) on the upper edge of the convex hull in (life, spent), most mana first: a point
    some other point beats on both counts, or that lies on or below the segment joining its neighbours, is dropped."""
    pts = sorted(pts, key=lambda x: (x[2], -x[1]))
    pareto = []
    for x in pts:
        if not pareto or x[1] > pareto[-1][1]:
            pareto.append(x)
    up = []
    for x in pareto:
        while len(up) >= 2:
            o, m = up[-2], up[-1]
            if (m[2] - o[2]) * (x[1] - o[1]) - (m[1] - o[1]) * (x[2] - o[2]) >= 0:
                up.pop()
            else:
                break
        up.append(x)
    return up[::-1]


TEACHERS = ("curve", "no_confluence", "life_cap")
LIFE_CAP = 2.0          # the life_cap teacher's life per game over the goldfish turns (ManaSim.LIFE_CAP)


def teachers(deck: Deck, n_lands: int, facts: dict, legal: set[str], ords):
    """The teacher's OPTIONS, each (land counts, total spent, total life): the best curve-out; the best without a land
    whose every tap costs life; the best paying at most LIFE_CAP life per game. An option the first already satisfies is
    the first (no second solve)."""
    a = solve(deck, n_lands, facts, legal, ords)
    always = any(int(facts[n]["pain"]) == PAIN_ALWAYS for n in a[0])
    b = solve(deck, n_lands, facts, legal, ords, no_always=True) if always else a
    c = solve(deck, n_lands, facts, legal, ords, life_cap=LIFE_CAP) if a[2] > LIFE_CAP * len(ords) else a
    return [a, b, c]


FEATS = 8


def static_feats(f: dict) -> tuple[int, ...]:
    """The land's own facts the mana net reads beside the deltas: enters tapped, restricted mana, scry on entering,
    life kind (a painland's coloured mana, every tap, a fetch once)."""
    tapped = int(f["tapped"]) or (bool(f["fetch"]) and not f["free"] and int(f["fetch_tapped"]))
    pain = int(f["pain"])
    return (int(bool(tapped)), int(f["restricted"]), int(f.get("scry", 0) or 0), int(pain == PAIN_COLOUR),
            int(pain == PAIN_ALWAYS), int(bool(f["fetch"]) and not f["free"]))


def features(deck: Deck, base: dict[str, int], facts: dict, land_names: list[str], ords):
    """Per land: (delta spent, delta life) totals against the curve teacher's base -- one copy of the base's most-played
    basic (else its most-played land; ties by name) swapped for one copy of the land -- then static_feats."""
    base_slots = canonical_slots(base)
    base_per = deck.per_sample(base_slots, facts, ords)
    s0, l0 = sum(x[0] for x in base_per), sum(x[1] for x in base_per)
    basics = [n for n in base if n in BASICS and base[n]]
    pool = basics or [n for n in base if base[n]]
    out_land = sorted(pool, key=lambda n: (-base[n], n))[0]
    out = {}
    for n in land_names:
        f = facts[n]
        if n == out_land:
            ds = dl = 0
        else:
            trial = dict(base)
            trial[out_land] -= 1
            trial[n] = trial.get(n, 0) + 1
            per = deck.per_sample(swap_slots(base_slots, out_land, n), facts, ords, ((base_per, base_slots),))
            s, l = sum(x[0] for x in per), sum(x[1] for x in per)
            ds, dl = s - s0, l - l0
        out[n] = (ds, dl) + static_feats(f)
    return out


# --------------------------------------------------------------------------------------------------------- tools

def read_dck(p: Path) -> collections.Counter:
    m, part = collections.Counter(), None
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.startswith("["):
            part = l.strip("[]")
            continue
        mm = re.match(r"\s*(\d+)\s+(.+?)\s*$", l)
        if mm and part == "Main":
            m[mm.group(2).split("|")[0].lower()] += int(mm.group(1))
    return m


def load_catalog() -> dict[str, str]:
    return {str(c["name"]).lower(): c.get("segment", "") for c in json.load(open(ROOT / "data/catalog.json",
                                                                                   encoding="utf-8"))}


def split_deck(d, facts):
    lands = {n: q for n, q in d.items() if n in facts}
    return lands, {n: q for n, q in d.items() if n not in lands}


def cmd_sim(a) -> None:
    facts = read_facts(a.facts)
    cat = load_catalog()
    lands, spells = split_deck(read_dck(a.deck), facts)
    deck = Deck(spells, cat)
    ords = orders(a.samples, a.seed)
    L = sum(lands.values())
    s, l = deck.evaluate(lands, facts, ords)
    base, ts, tl = solve(deck, L, facts, set(facts), ords)
    print(f"{a.deck.name}: {sum(deck.spell_counts)} spells, {L} lands; own: spent {s / a.samples:.3f} life "
          f"{l / a.samples:.3f}; teacher: spent {ts / a.samples:.3f} life {tl / a.samples:.3f}", flush=True)
    print("  teacher: " + ", ".join(f"{q} {facts[n]['name']}" for n, q in sorted(base.items(), key=lambda x: (-x[1], x[0]))),
          flush=True)


def cmd_validate(a) -> None:
    facts = read_facts(a.facts)
    cat = load_catalog()
    paths = sorted(glob.glob(a.decks))
    if a.card:
        paths = [p for p in paths if read_dck(Path(p)).get(a.card.lower(), 0) >= a.min_copies]
    ords = orders(a.samples, a.seed)
    own_s, sol_s = [], []
    for p in paths[:a.limit]:
        lands, spells = split_deck(read_dck(Path(p)), facts)
        deck = Deck(spells, cat)
        L = sum(lands.values())
        s, l = deck.evaluate(lands, facts, ords)
        base, ts, tl = solve(deck, L, facts, set(facts), ords)
        own_s.append(s / a.samples)
        sol_s.append(ts / a.samples)
        print(f"  {Path(p).stem}: own spent {s / a.samples:.3f} life {l / a.samples:.3f} | teacher spent "
              f"{ts / a.samples:.3f} life {tl / a.samples:.3f}: "
              + ", ".join(f"{q} {facts[n]['name']}" for n, q in sorted(base.items(), key=lambda x: (-x[1], x[0]))),
              flush=True)
    if own_s:
        print(f"mean mana spent turns 1-{TURNS}: own {sum(own_s) / len(own_s):.3f}, teacher {sum(sol_s) / len(sol_s):.3f}",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("facts")
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for name in ("sim", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--facts", type=Path, required=True)
        p.add_argument("--samples", type=int, default=200)
        p.add_argument("--seed", type=int, default=1)
        if name == "sim":
            p.add_argument("--deck", type=Path, required=True)
        else:
            p.add_argument("--decks", required=True)
            p.add_argument("--card", default="")
            p.add_argument("--min-copies", type=int, default=4)
            p.add_argument("--limit", type=int, default=4)
    a = ap.parse_args()
    {"facts": cmd_facts, "sim": cmd_sim, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
