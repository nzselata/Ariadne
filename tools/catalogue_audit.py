"""Which instant-speed plays of a card pool does the combat search misread, against what Forge does with them?

Builds on: tools/state_probe.py (forge.azbridge.StateProbe), which it runs, and the bridge's -Daz.catalogueaudit
diagnostic, which prints per non-pass option of each after-blocks decision one CATAUDIT line (the card, its ability's
api, its target, whether that target is in this combat, the catalogue kinds of that ability for us, or UNMODELLED) and
one CATCHECK line (EffectOracle: AbilityEffect's reading of the option applied to the live state, against the same option
resolved on an exact copy -- MATCH, DIFF, MATCH_UNREAD or COPYFAIL, with both lists of changes). (Searched:
combat_relevance.py, card_dump.py, script_structure.py and audit_script_parse.py answer what a card is or does, not what
the search reads.)

Candidates: with --pool, every card of those Forge editions with an instant or flash spell, a bloodrush ability, or a
non-mana activated ability not restricted to sorcery speed, read from Forge's own card scripts; else (--formats) the main
decks' cards of those constructed formats, filtered on data/catalog.json as before. Each gets two states in the
declare-blockers step: their attacking big creature (with a +1/+1 counter) and small creature against our untapped
bear, and our attacking bear against the two untapped. The card is in our hand, or on our battlefield with three
charge counters; twenty untapped basics pay for anything.

Writes <out>/audit.tsv (one row per option: card, side, api, target, in combat, kinds) and <out>/check.tsv (one row per
option: card, side, api, target, verdict, predicted, actual, unread), each appended as a batch of states finishes; a card
already in audit.tsv is skipped on a rerun, so a killed audit resumes. Then prints every card the reading gets wrong.

    .venv\\Scripts\\python.exe -m tools.catalogue_audit --pool "Magic 2010" "Magic 2011" "Magic 2012" "Magic 2013" \\
        "Magic 2014" "Magic 2015" --bundle scratchpad/playtest_bundle_0aebe13 --out data/state_probes/oracle_m10m15
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import forge_paths  # noqa: E402

FORMATS = ("std_som_2010", "std_isd_2011", "std_dgm_2013", "std_frf_2015")
LANDS = ";".join(["Plains", "Island", "Swamp", "Mountain", "Forest"] * 4)
# double-faced cards are missing from data/catalog.json; the relevant ones are added by name
EXTRA = [("Daybreak Ranger", "battlefield", "Creature")]


def candidates(formats):
    names = set()
    for f in formats:
        for d in glob.glob(str(ROOT / "data" / "constructed" / f / "dck" / "*.dck")):
            main = True
            for line in open(d, encoding="utf-8", errors="replace"):
                line = line.strip()
                if line.startswith("["):
                    main = line.lower() == "[main]"
                    continue
                m = re.match(r"(\d+)\s+(.+?)(\|.*)?$", line)
                if m and main:
                    names.add(m.group(2).strip())
    cat = {c["name"]: c["segment"] for c in json.load(open(ROOT / "data" / "catalog.json", encoding="utf-8"))}
    out = []
    for n in sorted(names):
        seg = cat.get(n) or cat.get(n.split(" // ")[0])
        if seg is None:
            continue
        parts = [p.strip() for p in seg.split(" | ")]
        typ = parts[1] if len(parts) > 1 else ""
        text = parts[2] if len(parts) > 2 else ""
        if "Land" in typ and "Creature" not in typ and not re.search(r":.*target", text):
            continue
        instant = "Instant" in typ or re.search(r"\bFlash\b", text) or " // " in n
        activated = re.search(r"[^.]*:[^.]*target", text) is not None
        keyword = re.search(r"Bloodrush|Flashback|Bestow", text) is not None
        touches = re.search(r"creature|permanent|any target|attacking|blocking", text, re.I) is not None
        if (instant or activated or keyword) and touches:
            out.append((n, "hand" if (instant or "Bloodrush" in text) else "battlefield", typ))
    have = {n for n, _, _ in out}
    out += [e for e in EXTRA if e[0] not in have]
    return out


def pool_names(editions):
    """Every card name of these Forge editions (res/editions/<name>.txt, [cards] section)."""
    names = set()
    for ed in editions:
        in_cards = False
        for line in open(forge_paths.editions_dir() / f"{ed}.txt", encoding="utf-8"):
            line = line.strip()
            if line.startswith("["):
                in_cards = line == "[cards]"
                continue
            m = re.match(r"^\S+\s+\S+\s+(.*?)(\s+@.*)?$", line) if in_cards and line else None
            if m:
                names.add(m.group(1).strip())
    return names


def pool_candidates(editions):
    """Each card of the pool with something it can do at instant speed, by its Forge script: (name, where, types)."""
    names = pool_names(editions)
    out = []
    for dp, _, fs in os.walk(forge_paths.cardsfolder_dir()):
        for f in fs:
            if not f.endswith(".txt"):
                continue
            t = open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()
            m = re.search(r"^Name:(.*)$", t, re.M)
            if not m or m.group(1).strip() not in names:
                continue
            name = m.group(1).strip()
            types = (re.search(r"^Types:(.*)$", t, re.M) or [None, ""])[1].strip()
            if "Planeswalker" in types:
                continue                                   # loyalty abilities are sorcery speed
            flash = re.search(r"^K:Flash", t, re.M) is not None
            instant = "Instant" in types or (flash and "Sorcery" not in types)
            bloodrush = re.search(r"ActivationZone\$ Hand", t) is not None
            activated = False
            for a in re.finditer(r"^A:AB\$ (\w+)(.*)$", t, re.M):
                if a.group(1) != "Mana" and "SorcerySpeed" not in a.group(2) and "ActivationPhases" not in a.group(2) \
                        and "ActivationZone$ Hand" not in a.group(2) and "ActivationZone$ Graveyard" not in a.group(2):
                    activated = True
            if instant or bloodrush:
                out.append((name, "hand", types))
            elif activated and "Instant" not in types and "Sorcery" not in types:
                out.append((name, "battlefield", types))
    return sorted(out)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def write_states(cards, sdir, big, small, bear, their_lands, flyer=None, white=None, grave=None):
    sdir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, where, _ in cards:
        ours = (name + "|Counters:CHARGE=3;") if where == "battlefield" else ""
        hand = name if where == "hand" else ""
        for side in ("def", "att"):
            att = side == "att"
            s = [f"activeplayer={'p0' if att else 'p1'}", "activephase=COMBAT_DECLARE_BLOCKERS", "turn=9", "p0life=20",
                 f"p0hand={hand}",
                 "p0battlefield=" + ours + (f"{bear}|Attacking;" if att else f"{bear};")
                 + (f"{white};" if white else "") + LANDS,
                 "p1life=20",
                 "p1battlefield=" + (f"{big}|Counters:P1P1=1;{small};" if att
                                     else f"{big}|Attacking|Counters:P1P1=1;{small}|Attacking;")
                 + (f"{flyer};" if flyer else "") + f"{their_lands};" * 3 + their_lands]
            if grave:
                s += [f"p0graveyard={grave}", f"p1graveyard={grave}"]
            p = sdir / f"{slug(name)}_{side}.txt"
            p.write_text("\n".join(s) + "\n", encoding="utf-8")
            files[(name, side)] = p
    return files


def write_rich_states(cards, sdir, big, small, bear, flyer, white):
    """One state per card for what the combat states lack: a tapped attacker, an artifact creature and an enchantment of theirs, our card attached
    to our creature when it is an Aura or Equipment, a red creature of ours, and graveyards of creatures, an instant and
    a sorcery on both sides."""
    sdir.mkdir(parents=True, exist_ok=True)
    files = {}
    grave = "Grizzly Bears;Elite Vanguard;Shock;Divination;Craw Wurm"
    for name, where, types in cards:
        attach = "Aura" in types or "Equipment" in types
        ours = ""
        if where == "battlefield":
            ours = name + ("|AttachedTo:205" if attach else "") + "|Counters:CHARGE=3;"
        hand = name if where == "hand" else ""
        s = ["activeplayer=p1", "activephase=COMBAT_DECLARE_BLOCKERS", "turn=9", "p0life=20", f"p0hand={hand}",
             f"p0battlefield={ours}{bear}|Id:205;{white}|Id:206;Goblin Piker|Id:207;" + LANDS,
             f"p0graveyard={grave}", "p1life=20",
             f"p1battlefield={big}|Attacking|Id:301;{small}|Attacking|Tapped|Id:302;{flyer}|Id:303;Ornithopter|Id:304;"
             "Pacifism|AttachedTo:207|Id:305;" + "Forest;" * 3 + "Forest",
             f"p1graveyard={grave}"]
        p = sdir / f"{slug(name)}_rich.txt"
        p.write_text(chr(10).join(s) + chr(10), encoding="utf-8")
        files[(name, "rich")] = p
    return files


def creature_types():
    """Forge's creature types (res/lists/TypeLists.txt, [CreatureTypes])."""
    out, on = set(), False
    for line in (forge_paths.res() / "lists" / "TypeLists.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            on = line.strip() == "[CreatureTypes]"
        elif on and line.strip():
            out.add(line.split(":")[0].strip())
    return out


def card_texts():
    """{card name: script text} for every card script."""
    out = {}
    for dp, _, fs in os.walk(forge_paths.cardsfolder_dir()):
        for f in fs:
            if f.endswith(".txt"):
                t = open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()
                m = re.search(r"^Name:(.*)$", t, re.M)
                if m:
                    out[m.group(1).strip()] = t
    return out


def needs(text, ctypes):
    """What a card's script asks of the board to be exercised: the creature types its abilities name (Master of the Wild
    Hunt's Wolves, a lord's subtype) and whether it targets a spell (a counterspell)."""
    body = "\n".join(l for l in text.splitlines() if l.startswith(("A:", "SVar:", "S:", "T:", "R:")))
    named = sorted({w for w in re.findall(r"(?<![A-Za-z])([A-Z][a-z]+)(?![a-z])", body) if w in ctypes})
    spell = "TargetType$ Spell" in body or "Select target spell" in body
    return named, spell


# cost types every state already holds enough of (our two creatures, twenty lands, a graveyard)
GENERIC_COST_TYPES = {"Card", "Creature", "Permanent", "Land", "Creature.Other", "Permanent.Other", "Land.Other",
                      "Creature.YouCtrl", "Card.Other"}


def cost_needs(text):
    """What a card's costs and conditions ask of the board: {type spec: count} of our permanents to tap or sacrifice
    (Captivating Vampire's five Vampires, Shadowborn Apostle's six), the cards a discard takes from hand, {counter type:
    count} its host must hold to remove, and whether an ability asks that we control no creature (Haunted Plate Mail)."""
    body = "\n".join(l for l in text.splitlines() if l.startswith(("A:", "SVar:")))
    perms, hand, counters = {}, [], {}
    for n, t in re.findall(r"tapXType<(\d+)/([^>/]+)", body) + re.findall(r"Sac<(\d+)/([^>/]+)", body):
        if t not in GENERIC_COST_TYPES and not t.startswith("CARDNAME"):
            perms[t] = max(perms.get(t, 0), int(n))
    for n, t in re.findall(r"Discard<(\d+)/([^>/]+)", body):
        hand += [t] * int(n)
    for n, t in re.findall(r"SubCounter<(\d+)/(\w+)", body):
        counters[t] = max(counters.get(t, 0), int(n))
    alone = bool(re.search(r"IsPresent\$ Creature\.YouCtrl[^|]*\| PresentCompare\$ EQ0", body))
    return perms, hand, counters, alone


COLOUR_PIP = {"White": "W", "Blue": "U", "Black": "B", "Red": "R", "Green": "G"}


def cond_needs(text):
    """What a card's conditions ask for to HOLD (the rich and combat states are where they fail): the colour its
    equipped creature must have (Ring of Evos Isle's blue), creatures of a colour we must control (Statute of Denial),
    permanents it counts by name (Crown of Empires' Scepter and Throne), the creature type a discarded card must have
    (Necromancer's Stockpile's Zombie), and whether it acts only while attacking (Ancient Hellkite). A condition no state
    can set (Dragon Whelp's activation count this turn) is not asked for."""
    body = "\n".join(l for l in text.splitlines() if l.startswith(("A:", "SVar:")))
    equip = None
    m = re.search(r"ConditionDefined\$ Equipped \| ConditionPresent\$ Creature\.(White|Blue|Black|Red|Green)", body)
    if m:
        equip = m.group(1)
    colours = sorted(set(re.findall(r"(?:ConditionPresent|IsPresent)\$ Creature\.(White|Blue|Black|Red|Green)\+YouCtrl",
                                    body)))
    named = sorted(set(re.findall(r"named([A-Z][^+.|,\n]+?)\+YouCtrl", body)))
    discard_type = None
    m = re.search(r"Discarded\$Valid Card\.([A-Z][a-z]+)", body)
    if m:
        discard_type = m.group(1)
    attacking = bool(re.search(r"IsPresent\$ Card\.Self\+attacking", body))
    return equip, colours, named, discard_type, attacking


def target_needs(text, texts):
    """What a card's abilities aim at, for a board where they are offered (an option that changes nothing is not):
    {"ours": [...], "theirs": [...], "grave": [...]}. A colour of creature or permanent (Celestial Purge's black or
    red, a Paragon's other blue creature of ours), a nonbasic land of theirs (Encroaching Wastes), an artifact card in
    our graveyard (Buried Ruin), a tapped Forest or artifact to untap (Arbor Elf, Voltaic Key). A regeneration needs no
    state (the regeneration rule plays it), and a target an after-blocks stop never has (a creature that died this
    turn, a triggered ability of ours on the stack) is the never-offered reason's, not a state's."""
    out = {"ours": [], "theirs": [], "grave": []}
    for line in text.splitlines():
        if not line.startswith("A:") or re.match(r"A:AB\$ Mana\b", line):
            continue
        untap = re.match(r"A:(AB|SP)\$ Untap\b", line) is not None
        from_grave = "Origin$ Graveyard" in line
        m = re.search(r"ValidTgts\$ ([^|]+)", line)
        for spec in (m.group(1).strip().split(",") if m else []):
            base, _, props = spec.partition(".")
            colour = next((c for c in COLOUR_PIP if c in props.split("+")), None)
            if colour and base in ("Creature", "Permanent"):
                c = creature_of_colour(colour, texts)
                if c:
                    out["ours" if "YouCtrl" in props else "theirs"].append(c)
            elif base == "Land" and "nonBasic" in props:
                out["theirs"].append("Dragonskull Summit")
            elif base == "Artifact" and from_grave:
                out["grave"].append(PLAIN_OF_TYPE["Artifact"])
            elif untap and base == "Forest":
                out["ours"].append("Forest|Tapped")
            elif untap and base == "Artifact":
                out["ours"].append(PLAIN_OF_TYPE["Artifact"] + "|Tapped")
    return out


def creature_of_colour(colour, texts):
    """The plainest mono-{colour} creature card: a creature of that colour for a condition to hold."""
    pip = COLOUR_PIP[colour]
    best = None
    for name, text in texts.items():
        types = (re.search(r"^Types:(.*)$", text, re.M) or [None, ""])[1]
        cost = (re.search(r"^ManaCost:(.*)$", text, re.M) or [None, ""])[1]
        pips = set(re.findall(r"[WUBRG]", cost))
        if "Creature" in types and pips == {pip} and "/" not in cost:
            n = len(re.findall(r"^(A|T|S|K|R):", text, re.M))
            if best is None or n < best[0] or (n == best[0] and name < best[1]):
                best = (n, name)
    return best[1] if best else None


# a plain permanent of each card type a cost can name (a token script's name only hints at its type)
PLAIN_OF_TYPE = {"Artifact": "Darksteel Relic", "Enchantment": "Glorious Anthem"}


def permanent_of(spec, texts):
    """A permanent a cost's type spec names: "Creature.namedX" is X, a card type a plain card of it (Darksteel Relic for
    an artifact), a creature type its creature."""
    m = re.search(r"named([^+.,]+)", spec)
    if m:
        return m.group(1)
    base = spec.split(".")[0]
    if base in PLAIN_OF_TYPE:
        return PLAIN_OF_TYPE[base]
    return creature_of(base, texts)


def card_of(spec, texts):
    """A card for our hand that a discard of {spec} can take: any card, a creature card, or one of that type."""
    t = spec.split(".")[0]
    if t == "Card":
        return "Shock"
    if t == "Creature":
        return "Grizzly Bears"
    c = creature_of(t, texts, cards_only=True)
    return c or "Shock"


def creature_of(t, texts, cards_only=False):
    """A creature of type {t} for a state: a token script of that type, else the plainest creature card of it."""
    tokens = sorted((forge_paths.res() / "tokenscripts").glob(f"*_{t.lower()}.txt")) + sorted(
        (forge_paths.res() / "tokenscripts").glob(f"*_{t.lower()}_*.txt"))
    for f in ([] if cards_only else tokens):
        if "_x_" not in f.stem:                        # an X/X token enters as 0/0 and dies
            return "T:" + f.stem
    best = None
    for name, text in texts.items():
        types = (re.search(r"^Types:(.*)$", text, re.M) or [None, ""])[1]
        if "Creature" in types and re.search(rf"\b{t}\b", types.split("Creature", 1)[1]):
            n = len(re.findall(r"^(A|T|S|K):", text, re.M))
            if best is None or n < best[0]:
                best = (n, name)
    return best[1] if best else None


def write_need_states(cards, sdir, big, small, bear, flyer, white):
    """One state per card that asks something of the board (needs): the rich state with two creatures of each type it
    names on our side and one on theirs, what its conditions need to hold (cond_needs: the rich and combat states are
    where they fail), and, for a card that targets a spell, their Grizzly Bears and their Giant
    Growth at their big creature on the stack when we first get priority (StateProbe's p1stack: put there by the probe,
    not by Forge's AI choosing to cast them), so a counterspell of any kind has a target. Their Forests stay open for an
    unless-cost. Cards that ask nothing get no state here: the combat states exercise them."""
    sdir.mkdir(parents=True, exist_ok=True)
    texts = card_texts()
    ctypes = creature_types()
    files = {}
    grave = "Grizzly Bears;Elite Vanguard;Shock;Divination;Craw Wurm"
    for name, where, types in cards:
        named, spell = needs(texts.get(name, ""), ctypes)
        perms, discards, counters, alone = cost_needs(texts.get(name, ""))
        equip, colours, named_perms, discard_type, attacking = cond_needs(texts.get(name, ""))
        tn = target_needs(texts.get(name, ""), texts)
        if not named and not spell and not perms and not discards and not counters and not alone and not equip \
                and not colours and not named_perms and not discard_type and not attacking and not tn["ours"] \
                and not tn["theirs"] and not tn["grave"]:
            continue
        extra_ours, extra_theirs = "", ""
        for t in [] if alone else named[:2]:
            c = creature_of(t, texts)
            if c:
                extra_ours += f"{c};{c};"
                extra_theirs += f"{c};"
        # what its costs take: as many of that permanent as the cost names, the cards a discard takes
        for spec, n in perms.items():
            c = permanent_of(spec, texts)
            if c:
                extra_ours += f"{c};" * n
        # what its conditions need to hold: creatures of a colour, permanents it counts by name
        for col in colours:
            c = creature_of_colour(col, texts)
            if c:
                extra_ours += f"{c};"
        for p in named_perms:
            extra_ours += f"{p};"
        extra_ours += "".join(f"{c};" for c in tn["ours"])
        extra_theirs += "".join(f"{c};" for c in tn["theirs"])
        attach = "Aura" in types or "Equipment" in types
        ours = ""
        if where == "battlefield":
            cnt = ",".join(["CHARGE=3"] + [f"{t}={n + 2}" for t, n in counters.items()])
            ours = name + ("|AttachedTo:205" if attach and not alone else "") \
                + ("|Attacking" if attacking else "") + f"|Counters:{cnt};"
        # a discard whose condition reads the discarded card's type discards a card of that type
        discs = [creature_of(discard_type, texts, cards_only=True) or card_of(d, texts) if discard_type
                 else card_of(d, texts) for d in discards]
        hand = ";".join(([name] if where == "hand" else []) + discs)
        # a card that asks we control no creature is read on a board where we control none (the combat and rich
        # states hold the other way); an equipment whose condition reads its creature's colour equips one of it
        carrier = (creature_of_colour(equip, texts) if equip else None) or bear
        mine = "" if alone else f"{carrier}|Id:205;{white}|Id:206;"
        # their spells on the stack when we first get priority: a creature spell and a trick for a counterspell
        stack = ["Grizzly Bears", "Giant Growth->" + big] if spell else []
        our_grave = grave + "".join(f";{c}" for c in tn["grave"])
        if attacking:
            # it acts only while attacking: our turn, it attacking their untapped creatures
            s = ["activeplayer=p0", "activephase=COMBAT_DECLARE_BLOCKERS", "turn=9", "p0life=20", f"p0hand={hand}",
                 f"p0battlefield={ours}{mine}{extra_ours}" + LANDS,
                 f"p0graveyard={grave}", "p1life=20", "p1hand=",
                 f"p1battlefield={big}|Id:301;{small}|Id:302;{flyer}|Id:303;{extra_theirs}"
                 + "Forest;" * 3 + "Forest",
                 f"p1graveyard={grave}"]
        else:
            s = ["activeplayer=p1", "activephase=COMBAT_DECLARE_BLOCKERS", "turn=9", "p0life=20", f"p0hand={hand}",
                 f"p0battlefield={ours}{mine}{extra_ours}" + LANDS,
                 f"p0graveyard={our_grave}", "p1life=20", "p1hand=",
                 f"p1stack={';'.join(stack)}",
                 f"p1battlefield={big}|Attacking|Id:301;{small}|Attacking|Id:302;{flyer}|Id:303;{extra_theirs}"
                 + "Forest;" * 3 + "Forest",
                 f"p1graveyard={grave}"]
        p = sdir / f"{slug(name)}_need.txt"
        p.write_text(chr(10).join(s) + chr(10), encoding="utf-8")
        files[(name, "need")] = p
    return files


UNEXPLAINED = "UNEXPLAINED (no restriction in its script keeps it out of this pass's states)"


def never_reason(text, sides):
    """Why a candidate card is never offered at an after-blocks stop of this pass, read from its script: what each of its
    instant-speed plays asks that the pass's states do not hold. The first reason every such play shares is given; a
    card none applies to is UNEXPLAINED, a state to add."""
    if not text:
        return "no script found"
    needs_pass = "need" in sides
    plays = [l for l in text.splitlines() if l.startswith("A:")]
    if not plays:
        return "no activated ability or spell line in its script"
    why = []
    for l in plays:
        if re.match(r"A:AB\$ Mana\b", l):
            why.append("a mana ability (never an option)")
        elif "ThisTurnEnteredFrom_Battlefield" in l:
            why.append("its target is a creature put into a graveyard this turn: none at an after-blocks stop (it "
                       "matters after combat)")
        elif "TargetType$ Triggered" in l:
            why.append("its target is a triggered ability of ours on the stack: none at an after-blocks stop")
        elif re.match(r"A:(AB|SP)\$ Regenerate\b", l):
            why.append("a regeneration: the regeneration rule plays it when its creature would die (ExternalController,"
                       " RegenSearch), so it is never an option")
        elif "SorcerySpeed$ True" in l or ("PlayerTurn$ True" in l):
            why.append("only on its controller's own turn (every state is their turn)")
        elif re.search(r"ActivationPhases\$ (?![^|]*Declare Blockers)", l):
            why.append("only in other phases (ActivationPhases)")
        elif "ActivationZone$ Graveyard" in l or "ActivationZone$ Exile" in l:
            why.append("activated from a zone the card is not in, in any state")
        elif re.search(r"Cost\$[^|]*\bQ\b", l):
            why.append("its {Q} cost needs it tapped (untapped in every state)")
        elif re.search(r"Cost\$[^|]*(tapXType|Sac<\d+/(?!CARDNAME)|Discard<|SubCounter<|Exile<\d+/)", l) and not needs_pass:
            why.append("a cost this pass's board cannot pay (the needs pass builds it)")
        elif re.search(r"TargetType\$ Spell|ValidTgts\$ Card(\.|\s)", l) and not needs_pass:
            why.append("targets a spell (the needs pass puts one on the stack)")
        elif re.search(r"IsPresent\$|CheckSVar\$|Condition\$|ActivationLimit\$", l):
            why.append("a condition the states do not meet")
        else:
            why.append(UNEXPLAINED)
    if UNEXPLAINED in why:
        return UNEXPLAINED
    return "; ".join(sorted(set(why)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "state_probes" / "catalogue_audit")
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--pool", nargs="+", default=None,
                    help="Forge edition names (res/editions/<name>.txt): audit every card of them, read from scripts")
    ap.add_argument("--bundle", type=Path, default=None, help="an agent bundle to run (state_probe --bundle)")
    ap.add_argument("--big", default=None, help="their big creature (default: Polukranos, World Eater; with --pool, "
                                                 "Craw Wurm)")
    ap.add_argument("--small", default="Elite Vanguard", help="their small creature")
    ap.add_argument("--bear", default="Grizzly Bears", help="our creature")
    ap.add_argument("--flyer", default=None, help="their untapped flier (default with --pool: Snapping Drake)")
    ap.add_argument("--white", default=None, help="our untapped white creature (default with --pool: Elite Vanguard)")
    ap.add_argument("--grave", default=None, help="a creature card in each graveyard (default with --pool: Grizzly "
                                                  "Bears)")
    ap.add_argument("--batch", type=int, default=40, help="states per probe JVM")
    ap.add_argument("--rich", action="store_true", help="one rich state per card (write_rich_states) instead of the two "
                                                        "combat states")
    ap.add_argument("--needs", action="store_true", help="one state per card built from what its script asks of the "
                                                         "board (write_need_states): the types it names, a spell to target")
    ap.add_argument("--only", nargs="*", default=None, help="audit just these card names")
    ap.add_argument("--pilot-config", default="checkpoints/multi4/pilot_config.json")
    ap.add_argument("--weights", default="checkpoints/multi4/gen050_full.f70.bin")
    ap.add_argument("--solver-value", default=str(ROOT / "checkpoints/multi4/judge_v9_full.f70.bin"))
    ap.add_argument("--matrix", default=str(ROOT / "data/az/card_matrix.bin"))
    ap.add_argument("--card-index", default=str(ROOT / "data/card_index.txt"))
    # one estimator, not a field per format: a probe's game starts from a state, not from deck paths, so it has no
    # format to pick a field by; the catalogue does not read the estimate
    ap.add_argument("--oppnet", default=f"{ROOT.as_posix()}/checkpoints/opp_pool/m4pool40/std_frf_2015")
    ap.add_argument("--jvm-flags", default="", help="extra -D flags for the probe (e.g. the switches under test)")
    ap.add_argument("--classes", default=None, help="the compiled bridge to probe (state_probe --classes; default "
                                                     "forge-bridge/out): an older build, to compare what it searches")
    ap.add_argument("--decks", nargs=2, default=None, help="the probe's two decks (default: two FRF decks; with "
                                                           "--bundle, two basic-land decks)")
    ap.add_argument("--labels-vs", type=Path, default=None,
                    help="an earlier audit of the same states (its --out): after the run, every context (card, side, "
                         "api, target, in combat) where the earlier build's search played a template of a kind this "
                         "one does not (a label LOST), and the cards that gain one; exits 1 on any loss")
    a = ap.parse_args()
    cards = pool_candidates(a.pool) if a.pool else candidates(a.formats)
    if a.only:
        cards = [c for c in cards if c[0] in set(a.only)]
    big = a.big or ("Craw Wurm" if a.pool else "Polukranos, World Eater")
    flyer = a.flyer or ("Snapping Drake" if a.pool else None)
    white = a.white or ("Elite Vanguard" if a.pool else None)
    grave = a.grave or ("Grizzly Bears" if a.pool else None)
    sides = ("rich",) if a.rich else ("need",) if a.needs else ("def", "att")
    if a.needs:
        files = write_need_states(cards, a.out / "states", big, a.small, a.bear, flyer or "Snapping Drake",
                                  white or "Elite Vanguard")
        cards = [c for c in cards if (c[0], "need") in files]
    elif a.rich:
        files = write_rich_states(cards, a.out / "states", big, a.small, a.bear, flyer or "Snapping Drake",
                                  white or "Elite Vanguard")
    else:
        files = write_states(cards, a.out / "states", big, a.small, a.bear, "Forest", flyer, white, grave)
    decks = a.decks
    if decks is None and a.bundle is None:
        decks = [str(ROOT / "data/constructed/std_frf_2015/dck/d2319.dck"),
                 str(ROOT / "data/constructed/std_frf_2015/dck/d1368.dck")]
    elif decks is None:
        a.out.mkdir(parents=True, exist_ok=True)
        decks = []
        for i, land in enumerate(("Plains", "Forest")):
            d = a.out / f"basics{i}.dck"
            d.write_text(f"[metadata]\nName=basics{i}\n[Main]\n40 {land}\n", encoding="utf-8")
            decks.append(str(d))
    tsv = a.out / "audit.tsv"
    chk = a.out / "check.tsv"
    done = set()
    if tsv.exists():
        done = {r["card"] for r in csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t")}
    else:
        tsv.write_text("card\tside\tapi\ttarget\tin_combat\tkinds\n", encoding="utf-8")
    if not chk.exists():
        chk.write_text("card\tside\tapi\ttarget\tverdict\tpredicted\tactual\tunread\n", encoding="utf-8")
    todo = [(n, s) for n, _, _ in cards for s in sides if n not in done]
    print(f"{len(cards)} candidate cards, {len(done)} already audited, {len(todo)} states to run; their creatures "
          f"{big} and {a.small}, ours {a.bear}; flags: {a.jvm_flags or '(none)'}; classes: "
          f"{a.classes or 'forge-bridge/out'}", flush=True)
    if a.bundle is not None:
        flags = f"-Daz.catalogueaudit=1 {a.jvm_flags}".strip()
    else:
        flags = f"-Daz.catalogueaudit=1 -Daz.handzone=1 -Daz.topzones=1 -Daz.oppnet={a.oppnet} {a.jvm_flags}".strip()
    for b in range(0, len(todo), a.batch):
        chunk = todo[b:b + a.batch]
        log = a.out / f"probe_{b // a.batch:03d}.log"
        cmd = [sys.executable, "-m", "tools.state_probe", "--state", *[str(files[k]) for k in chunk],
               "--decks", *decks, "--decisions", "2", "--forge-seat1", f"--jvm-flags={flags}", "--log", str(log)]
        if a.classes:
            cmd += ["--classes", a.classes]
        if a.bundle is not None:
            cmd += ["--bundle", str(a.bundle)]
        else:
            cmd += ["--pilot-config", a.pilot_config, "--weights", a.weights, "--solver-value", a.solver_value,
                    "--matrix", a.matrix, "--card-index", a.card_index]
        subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # the lines of each state follow its "=== STATE <file> applied" header
        rows, checks, cur = [], [], None
        by_file = {f"{slug(n)}_{s}.txt": (n, s) for n, s in chunk}
        for line in open(log, encoding="utf-8", errors="replace"):
            m = re.match(r"=== STATE (\S+) applied", line)
            if m:
                cur = by_file.get(m.group(1))
                continue
            if line.startswith("CATAUDIT\t") and cur is not None:
                _, card, api, target, where, kinds = line.rstrip("\n").split("\t")
                rows.append((cur[0], cur[1], card, api, target, where, kinds))
            elif line.startswith("CATCHECK\t") and cur is not None:
                parts = line.rstrip("\n").split("\t")[1:]
                if parts[0] == cur[0]:                     # the audited card's options only
                    checks.append((cur[0], cur[1], *parts))
        seen = {r[0] for r in rows if r[2] == r[0]}
        with open(tsv, "a", encoding="utf-8") as out:
            for n, side, card, api, target, where, kinds in rows:
                if card == n:                              # options of the audited card only, not the lands' or bears'
                    out.write(f"{n}\t{side}\t{api}\t{target}\t{where}\t{kinds}\n")
            for n, s in chunk:
                if n not in seen and s == sides[-1]:
                    out.write(f"{n}\t-\t-\t-\t-\tNO_OPTION\n")   # never offered at an after-blocks stop
            out.flush()
        with open(chk, "a", encoding="utf-8") as out:
            for r in checks:
                n, side, card, api, target, verdict = r[:6]
                rest = [x.split("=", 1)[1] if "=" in x else x for x in r[6:]]
                rest += ["-"] * (3 - len(rest))
                out.write(f"{n}\t{side}\t{api}\t{target}\t{verdict}\t{rest[0]}\t{rest[1]}\t{rest[2]}\n")
            out.flush()
        print(f"batch {b // a.batch + 1}: {len(chunk)} states, {len(rows)} option lines, {len(checks)} checks "
              f"({log.name})", flush=True)
    # summary: every card the reading gets wrong, and every card never offered an option
    per = {}
    for r in csv.DictReader(open(chk, encoding="utf-8"), delimiter="\t"):
        per.setdefault(r["card"], set()).add(r["verdict"].split(" (")[0])   # "MATCH (colour white)": a MATCH
    offered = {r["card"] for r in csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t") if r["kinds"] != "NO_OPTION"}
    wrong = sorted(n for n, v in per.items() if v - {"MATCH"})
    never = sorted({n for n, _, _ in cards} - offered)
    print(f"cards: {len(cards)}; checked: {len(per)}; read exactly on every option: "
          f"{sum(1 for v in per.values() if v == {'MATCH'})}; misread somewhere: {len(wrong)}; never offered at an "
          f"after-blocks stop: {len(never)}", flush=True)
    for n in wrong:
        print(f"  MISREAD {n}: {sorted(per[n])}", flush=True)
    texts = card_texts()
    unexplained = 0
    for n in never:
        why = never_reason(texts.get(n, ""), sides)
        unexplained += why == UNEXPLAINED
        print(f"  NEVER OFFERED {n}: {why}", flush=True)
    print(f"never offered without a reason: {unexplained}", flush=True)
    if a.labels_vs is not None:
        lost = compare_labels(a.labels_vs / "audit.tsv", tsv)
        if lost:
            raise SystemExit(1)


KIND_NAMES = {0: "PUMP", 1: "DESTROY", 2: "DAMAGE", 3: "FOG", 4: "COUNTER", 5: "REGEN", 6: "CAST", 7: "BLINK",
              8: "EXILE", 9: "EDICT", 10: "MASS/TAP", 11: "BOUNCE", 12: "PIN", 13: "FACE", 14: "REDIRECT",
              15: "TOKEN", 16: "SACVALUE", 17: "SHED", 18: "FIGHT", 19: "SWITCH", 20: "GRANT_BOUNCE", 21: "ARC",
              22: "GENERIC"}


def template_kinds(tsv):
    """(card, side, api, target, in combat) -> the kinds of the templates the search played there, and card -> all of
    them. A catalogue entry's own label printed where no template matched (NOTPL[...]) is no template: it never counts."""
    ctx, per_card = {}, {}
    for r in csv.DictReader(open(tsv, encoding="utf-8"), delimiter="	"):
        k = r["kinds"]
        if k in ("NO_OPTION", "UNMODELLED") or k.startswith("NOTPL"):
            continue
        ks = {KIND_NAMES.get(int(n), n) for n in re.findall(r"\d+", k)}
        ctx.setdefault((r["card"], r["side"], r["api"], r["target"], r["in_combat"]), set()).update(ks)
        per_card.setdefault(r["card"], set()).update(ks)
    return ctx, per_card


def compare_labels(old_tsv, new_tsv):
    """*** A READER CHANGE MAY ONLY ADD LABELS. *** Per context, a specific kind (not GENERIC) the old build's search
    played and the new one does not is LOST; a card with templates now and none before, or a kind it lacked, GAINS.
    Per context, never merged per card: a card can keep a kind on one side and lose it on the other. Returns the lost
    contexts."""
    old, old_card = template_kinds(old_tsv)
    new, new_card = template_kinds(new_tsv)
    lost = []
    for key, ks in sorted(old.items()):
        miss = (ks - {"GENERIC"}) - new.get(key, set())
        if miss:
            lost.append((key, sorted(miss), sorted(new.get(key, set()))))
    print(f"LABELS vs {old_tsv}: {len(lost)} contexts lost a kind "
          f"({len({k[0][0] for k in lost})} cards)", flush=True)
    for key, miss, now in lost:
        print(f"  LOST {key[0]} [{key[1]} {key[3]} {key[4]}]: {miss} -> {now or 'none'}", flush=True)
    gained = sorted(c for c in new_card if not old_card.get(c))
    more = sorted(c for c in new_card if old_card.get(c) and (new_card[c] - {"GENERIC"}) - old_card[c])
    print(f"  searched now, no template before: {len(gained)}: {', '.join(gained)}", flush=True)
    print(f"  gained a kind: {len(more)}: " + ", ".join(
        f"{c} +{'/'.join(sorted((new_card[c] - {'GENERIC'}) - old_card[c]))}" for c in more), flush=True)
    return lost


if __name__ == "__main__":
    main()
