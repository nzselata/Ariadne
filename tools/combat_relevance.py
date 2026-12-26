"""Which creatures in a deck pool carry combat-relevant abilities beyond P/T + keywords?

Reads each creature's Forge script and buckets it: vanilla (stats + keywords), non-combat abilities
only, or COMBAT-RELEVANT (combat triggers, dies triggers, combat statics, instant-speed pumps), with
the reason. Feeds the combat solver's equivalence rules. The
buckets are a first pass: statics captured by a creature's EFFECTIVE state (e.g. conditional flying)
still land in COMBAT-RELEVANT here and are re-sorted by hand in the design doc.

    .venv\\Scripts\\python.exe tools\\combat_relevance.py [data\\az\\decklist_m19_rnad_big.txt]
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.forge_paths import res   # noqa: E402

FORGE = res()
DECKLIST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "az" / "decklist_m19_rnad_big.txt"
COMBAT_KW = {"Flying", "Reach", "First Strike", "Double Strike", "Deathtouch", "Trample", "Lifelink",
             "Menace", "Vigilance", "Indestructible", "Defender", "Haste", "Hexproof", "Flash"}
COMBAT_TRIGGERS = {"Attacks", "Blocks", "AttackerBlocked", "AttackerBlockedByCreature", "AttackerUnblocked",
                   "DamageDone", "DamageDoneOnce", "Blocked", "AttackersDeclared", "BecomesBlocked"}


def script_path(name):
    stem = re.sub(r"[^a-z0-9 _-]", "", name.lower().replace("'", "")).replace(" ", "_").replace("-", "_")
    p = FORGE / "cardsfolder" / stem[0] / (stem + ".txt")
    return p if p.exists() else None


def classify(lines):
    kws, reasons, noncombat = [], [], []
    for l in lines:
        if l.startswith("K:"):
            k = l[2:].strip()
            base = k.split(":")[0]
            (kws if base in COMBAT_KW else reasons).append(k if base in COMBAT_KW else "keyword " + k)
        elif l.startswith("T:"):
            mode = re.search(r"Mode\$ ?(\w+)", l)
            mode = mode.group(1) if mode else "?"
            if mode in COMBAT_TRIGGERS:
                reasons.append("trigger " + mode)
            elif mode == "ChangesZone" and "Destination$ Graveyard" in l and "Origin$ Battlefield" in l:
                reasons.append("dies trigger")
            else:
                noncombat.append("trigger " + mode)
        elif l.startswith("S:"):
            mode = re.search(r"Mode\$ ?(\w+)", l)
            mode = mode.group(1) if mode else "?"
            if mode == "Continuous" and re.search(r"AddPower|AddToughness|AddKeyword", l):
                reasons.append("static " + ("self-pump" if "Affected$ Card.Self" in l else "anthem/pump"))
            elif "CanBlockAmount$" in l:
                reasons.append("static blocks extra creatures")
            elif mode in ("CantBlock", "CantAttack", "CantBlockBy", "MinMaxBlocker", "MustBlock", "MustAttack"):
                reasons.append("static " + mode)
            else:
                noncombat.append("static " + mode)
        elif l.startswith("A:"):
            if "AB$ Mana" in l or "Produced$" in l:
                noncombat.append("mana ability")
            elif "SorcerySpeed$ True" in l:
                noncombat.append("sorcery-speed ability")
            elif "AB$ Effect" in l and re.search(r"Unblockable|CantBlock", l):
                reasons.append("activated evasion")
            elif re.search(r"AB\$ (Pump|PumpAll|DealDamage|Tap|Destroy|Regenerate|PutCounter|Fight)", l):
                reasons.append("instant-speed " + re.search(r"AB\$ (\w+)", l).group(1))
            else:
                noncombat.append("ability " + (re.search(r"AB\$ (\w+)", l).group(1) if "AB$" in l else "?"))
        elif l.startswith("SVar:") and re.match(r"SVar:(HasAttackEffect|HasBlockEffect|HasCombatEffect|MustBeBlocked|SacMe)", l):
            reasons.append(l.split(":")[1])
    return kws, reasons, noncombat


cards = Counter()
for deck in DECKLIST.read_text().split("\n"):
    deck = deck.strip()
    if not deck:
        continue
    main = False
    for l in Path(deck).read_text(errors="replace").splitlines():
        if l.strip() == "[Main]":
            main = True
            continue
        if main and l and l[0].isdigit():
            n, rest = l.split(" ", 1)
            cards[rest.split("|")[0]] += int(n)

rows = defaultdict(list)
for name, n in sorted(cards.items()):
    p = script_path(name)
    if p is None:
        continue
    lines = p.read_text(errors="replace").splitlines()
    types = next((l for l in lines if l.startswith("Types:")), "")
    if "Creature" not in types:
        continue
    pt = next((l[3:] for l in lines if l.startswith("PT:")), "?")
    kws, reasons, noncombat = classify(lines)
    cls = "COMBAT-RELEVANT" if reasons else ("non-combat abilities only" if noncombat else "vanilla (stats+keywords)")
    rows[cls].append((name, n, pt, kws, reasons, noncombat))

tot_c = sum(len(v) for v in rows.values()); tot_n = sum(r[1] for v in rows.values() for r in v)
for cls in ("vanilla (stats+keywords)", "non-combat abilities only", "COMBAT-RELEVANT"):
    v = rows[cls]
    print("\n== %s: %d of %d distinct creatures, %d of %d copies ==" % (
        cls, len(v), tot_c, sum(r[1] for r in v), tot_n))
    for name, n, pt, kws, reasons, noncombat in v:
        print("  %-28s x%d %-5s kw=%s %s%s" % (name, n, pt, ",".join(kws) or "-",
              ("combat: " + "; ".join(reasons)) if reasons else "",
              ("  other: " + "; ".join(noncombat)) if noncombat else ""))
