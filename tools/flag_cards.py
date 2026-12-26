"""Which cards of a format does each policy flag read? Per flag that tests a card's own ability, keyword or cost, every
card of the pool it applies to, read from the card's Forge script, with the shape that matched.

Builds on: tools/trick_sweep (pool_names, card_texts: the pool's names and their scripts) and tools/script_structure
(cost_kinds: a cost string's non-mana parts). Searched: card_structure (per-card labels, not flag rules), reader_inventory
(the reverted reader's coverage), trick_sweep's Java sweep (removed with the reader).

*** A SCRIPT READING, NOT THE ENGINE'S TEST. *** Each rule below restates the Java predicate its flag runs (named in the
rule's docstring) on the script's text; where the Java reads the board (a legal target, a flyer attacking) the rule
lists the card whenever the script's shape qualifies. Flags that act on every combat or every pick (damagesplit,
gangblocks, stackwise, trickcharge, trickdelegate, harmveto, zonecollapse) have no card list and are not here.

    .venv/Scripts/python.exe -m tools.flag_cards --out data/az/flag_cards/m10_m15.tsv [--values data/az/wwdswaprank/value_filter.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.trick_sweep import EDITIONS, card_texts, pool_names   # noqa: E402
from tools.script_structure import cost_kinds                     # noqa: E402

_HEAD = re.compile(r"^(AB|SP|DB)\$\s*(\w+)")


def params(body: str) -> dict[str, str]:
    """`AB$ Pump | Cost$ T | NumAtt$ +1` -> {"kind": "AB", "api": "Pump", "Cost": "T", "NumAtt": "+1"}."""
    out: dict[str, str] = {}
    for i, part in enumerate(body.split("|")):
        part = part.strip()
        if i == 0:
            m = _HEAD.match(part)
            if m:
                out["kind"], out["api"] = m.group(1), m.group(2)
            continue
        if "$" in part:
            k, v = part.split("$", 1)
            out[k.strip()] = v.strip()
    return out


class Script:
    """One card's script: its types, keywords, abilities (A: lines, each with its SubAbility chain) and replacements."""

    def __init__(self, name: str, text: str):
        self.name = name
        main = text.split("\nALTERNATE")[0]
        self.split = "AlternateMode:Split" in text
        self.types = (re.search(r"^Types:(.*)$", main, re.M) or [None, ""])[1]
        self.cost = (re.search(r"^ManaCost:(.*)$", main, re.M) or [None, ""])[1]
        self.kws = [k.strip() for k in re.findall(r"^K:(.*)$", text, re.M)]
        self.svars = {m.group(1): m.group(2) for m in re.finditer(r"^SVar:([^:]+):(.*)$", text, re.M)}
        self.repls = re.findall(r"^R:(.*)$", text, re.M)
        self.abilities = []                       # [(root params, [link params after it])]
        for m in re.finditer(r"^A:(.*)$", text, re.M):
            root = params(m.group(1))
            self.abilities.append((root, self.chain(root)))

    # the links Forge follows from one ability to the next: sub-abilities, a repeat's body, a coin's or a condition's
    # branches, a choice's or a charm's options
    LINKS = ("SubAbility", "Execute", "RepeatSubAbility", "WinSubAbility", "LoseSubAbility", "TrueSubAbility",
             "FalseSubAbility")

    def chain(self, p: dict[str, str]) -> list[dict[str, str]]:
        """Every link reachable from `p` (not `p` itself), sub-abilities first in order."""
        out, seen, todo = [], set(), [p]
        while todo:
            q = todo.pop(0)
            names = [q.get(k) for k in self.LINKS] + [c.strip() for c in q.get("Choices", "").split(",")]
            for nm in names:
                if nm and nm in self.svars and nm not in seen:
                    seen.add(nm)
                    r = params(self.svars[nm])
                    out.append(r)
                    todo.append(r)
        return out

    def subs(self, p: dict[str, str]) -> list[dict[str, str]]:
        """The SubAbility$ chain after `p`, in order: what getSubAbility() walks."""
        out, seen = [], set()
        while p.get("SubAbility") in self.svars and p["SubAbility"] not in seen:
            seen.add(p["SubAbility"])
            p = params(self.svars[p["SubAbility"]])
            out.append(p)
        return out

    def options(self, p: dict[str, str]) -> list[dict[str, str]]:
        """A charm's or a choice's option links (Choices$ names SVars)."""
        return [params(self.svars[c.strip()]) for c in p.get("Choices", "").split(",") if c.strip() in self.svars]

    @property
    def creature(self) -> bool:
        return "Creature" in self.types

    @property
    def instant_speed(self) -> bool:
        return "Instant" in self.types or "Flash" in self.kws

    @property
    def planeswalker(self) -> bool:
        return "Planeswalker" in self.types


def fixed(v: str | None) -> int | None:
    try:
        return int(str(v).replace("+", ""))
    except (TypeError, ValueError):
        return None


def activated(p: dict[str, str]) -> bool:
    """A non-mana activated ability, working from the battlefield."""
    return p.get("kind") == "AB" and p.get("api") != "Mana" and p.get("ActivationZone", "Battlefield") == "Battlefield"


def instant_ability(p: dict[str, str]) -> bool:
    """Usable at instant speed on any turn: no sorcery speed, own-turn-only or phase limit, not a loyalty ability."""
    return activated(p) and "SorcerySpeed" not in p and "PlayerTurn" not in p and "ActivationPhases" not in p \
        and p.get("Planeswalker") != "True"


def taps(p: dict[str, str]) -> bool:
    return "tap" in cost_kinds(p.get("Cost"))


def at_opponent(p: dict[str, str]) -> bool:
    return p.get("Defined") in ("Opponent", "Player.Opponent")


# ---- one rule per card-specific flag: (card) -> [shape, ...] (empty: the flag does not read it) ----------------------

def r_tapengine(s: Script) -> list[str]:
    """TapEngine.gate on a creature's non-mana {T} abilities: costs the tap, mana, a discard of any card, life; links
    after it a loot's discard or damage to ourselves; effects tokens, damage, destroy, draw, +1/+1 counters, life."""
    if not s.creature:
        return []
    out = []
    for p, _ in s.abilities:
        links = s.subs(p)
        if not activated(p) or not taps(p):
            continue
        if cost_kinds(p.get("Cost")) - {"tap", "Discard:Card", "PayLife"}:
            continue
        if any(not (q.get("api") == "DamageResolve"
                    or q.get("api") == "Discard" and q.get("Defined", "You") == "You" and q.get("Mode", "TgtChoose") == "TgtChoose"
                    or q.get("api") == "DealDamage" and q.get("Defined") == "You") for q in links):
            continue
        api, tg = p.get("api"), "ValidTgts" in p
        ok = {"Token": "," not in p.get("TokenScript", ","),
              "DealDamage": tg or at_opponent(p),
              "Destroy": tg,
              "Draw": not tg and p.get("Defined", "You") == "You",
              "PutCounter": p.get("CounterType") == "P1P1" and (tg or p.get("Defined", "Self") == "Self"),
              "PutCounterAll": p.get("CounterType") == "P1P1" and "ValidCards" in p,
              "GainLife": not tg and p.get("Defined", "You") == "You",
              "LoseLife": tg or at_opponent(p)}.get(api, False)
        if ok:
            out.append(f"{{T}} {api}" + (" (loot)" if any(q.get("api") == "Discard" for q in links) else ""))
    return out


END_STEP_NOOP = {"Pump", "PumpAll", "Regenerate", "Untap", "Effect", "Animate", "Debuff", "ChooseColor", "Charm",
                 "Protection", "ProtectionAll"}


def r_eotrule(s: Script) -> list[str]:
    """NetAgent.endStepAbility: a non-land permanent's activated ability usable in their end step whose effect lasts
    (not a pump, regeneration, untap, effect, animation, protection...) and whose cost sacrifices nothing."""
    if "Land" in s.types or "Instant" in s.types or "Sorcery" in s.types:
        return []
    return [p["api"] for p, _ in s.abilities
            if instant_ability(p) and p.get("api") not in END_STEP_NOOP
            and not any(k.startswith("Sac") for k in cost_kinds(p.get("Cost")))]


def r_toughpump(s: Script) -> list[str]:
    """CombatTricks TOUGH_PUMP: a board pump of its own creature, untargeted, no keyword, +power for -toughness."""
    out = []
    for p, _ in s.abilities:
        a, t = fixed(p.get("NumAtt")), fixed(p.get("NumDef"))
        if instant_ability(p) and p.get("api") == "Pump" and "ValidTgts" not in p \
                and p.get("Defined", "Self") == "Self" and "KW" not in p and a is not None and t is not None \
                and a > 0 and t < 0:
            out.append(f"{a:+d}/{t:+d}")
    return out


def r_massboard(s: Script) -> list[str]:
    """CombatTricks MASS_BOARD: a board ability pumping a group -- a PumpAll, or +1/+1 counters on a group."""
    return [p["api"] for p, _ in s.abilities if instant_ability(p)
            and (p.get("api") == "PumpAll" or p.get("api") == "PutCounterAll" and p.get("CounterType") == "P1P1")]


def r_exiletargeted(s: Script) -> list[str]:
    """CombatTricks.exilesTargeted: a targeting Pump with no stat or keyword (a mark) whose next link exiles what it
    marked from the battlefield."""
    out = []
    for p, _ in s.abilities:
        links = s.subs(p)
        if p.get("api") != "Pump" or "ValidTgts" not in p or any(k in p for k in ("NumAtt", "NumDef", "KW")) \
                or not all(v.strip().startswith("Creature") for v in p["ValidTgts"].split(",")) or not links:
            continue
        q = links[0]
        ct = q.get("ChangeType", "")
        if q.get("api") == "ChangeZoneAll" and q.get("Destination") == "Exile" and "Battlefield" in q.get("Origin", "") \
                and ("Targeted" in ct or "IsRemembered" in ct and "RememberTargets" in p):
            out.append("mark then exile")
    return out


def hand_read(p: dict[str, str]) -> bool:
    """Does the hand catalogue read this spell's root without widetricks (CombatTricks.handEntriesInto's dispatch)?"""
    api, tg = p.get("api"), "ValidTgts" in p
    return (api in ("Pump", "Protection", "Destroy", "DealDamage", "Counter") and tg
            or api == "Regenerate" and tg and "SubAbility" not in p
            or api in ("PumpAll", "Charm", "Fog", "ChooseSource", "Sacrifice") or api == "Effect" and not tg
            or api == "ChangeZone" and tg and p.get("Destination") in ("Exile", "Library"))


def r_widetricks(s: Script) -> list[str]:
    """CombatTricks WIDE, shape by shape: on the board, exile/bounce/blink of a target, a fight, a charm's targeted
    modes, +1/+1 counter removal at a target, -1/-1 counters at a target, costs of exile/counter removal from the host
    or life; in hand (an instant or flash card), split halves, kicked versions, a sacrifice as a cost, Phyrexian or
    hybrid mana, a charm's targeted modes, our bounce of a creature, a spell whose root does not target but a later
    link does (the targeting link read)."""
    out = []
    for p, links in s.abilities:
        api, tg = p.get("api"), "ValidTgts" in p
        kinds = cost_kinds(p.get("Cost"))
        if instant_ability(p):
            if api == "ChangeZone" and tg and p.get("Defined") != "Self":
                out.append("board exile/bounce/blink")
            if api == "Fight":
                out.append("board fight")
            if api == "Charm" and any("ValidTgts" in o for o in s.options(p)):
                out.append("board charm")
            if api == "RemoveCounter" and tg and p.get("CounterType") in ("All", "P1P1", "Any"):
                out.append("board counter removal")
            if api == "PutCounter" and tg and p.get("CounterType") == "M1M1":
                out.append("board -1/-1 counters")
            if any(k.startswith(("ExileFromPlay", "Exile:", "SubCounter")) for k in kinds) or "PayLife" in kinds:
                out.append("board cost: " + ",".join(sorted(k for k in kinds if k != "tap")))
        if p.get("kind") == "SP" and (s.instant_speed or s.split and "Instant" in s.types):
            if s.split:
                out.append("split half")
            if any(k.startswith("Kicker") or k.startswith("Multikicker") for k in s.kws):
                out.append("kicked")
            if any(k.startswith("Sac") for k in kinds):
                out.append("sacrifice cost")
            if "/P" in s.cost or re.search(r"\b[WUBRG]/[WUBRG]\b", s.cost):
                out.append("phyrexian/hybrid mana")
            if api == "Charm" and any("ValidTgts" in o for o in s.options(p)):
                out.append("charm modes")
            if api == "ChangeZone" and tg and p.get("Destination") == "Hand" and "Battlefield" in p.get("Origin", ""):
                out.append("bounce after blocks")
            if not tg and any("ValidTgts" in q for q in links):
                out.append("targeting second link")
            if not hand_read(p) and api != "Charm" and (tg or any("ValidTgts" in q for q in s.subs(p))):
                out.append("unread root: its targeting link read")
    return sorted(set(out))


def r_defblockers(s: Script) -> list[str]:
    """DefenderTokens.addActs (their side): an instant-speed Token ability, no later link, one token script, paid
    with mana and its host's tap only."""
    return ["token at instant speed" for p, _ in s.abilities if instant_ability(p) and p.get("api") == "Token"
            and not s.subs(p) and "," not in p.get("TokenScript", ",") and not cost_kinds(p.get("Cost")) - {"tap"}]


def creature_token(script: str | None) -> bool:
    """A token script that makes a creature: Forge names creature tokens <colours>_<power>_<toughness>_<name>."""
    return bool(script) and bool(re.search(r"_\d+_\d+_", script + "_"))


def r_ambushwide(s: Script) -> list[str]:
    """Ambush.wideKind, castable after their attackers are declared (an instant or flash card, an instant-speed
    ability): creature tokens for us, a creature put onto the battlefield untapped, a non-creature permanent animated,
    flying or reach granted, their creature taken (with widetricks), attacking creatures taken off the battlefield."""
    out = []
    for p, links in s.abilities:
        if not (p.get("kind") == "SP" and s.instant_speed or instant_ability(p)):
            continue
        chain = [p] + links + [o for q in [p] + links for o in s.options(q)]
        names_attacking = any("attacking" in q.get(k, "") for q in chain
                              for k in ("ValidCards", "RepeatCards", "ImprintCards", "Defined", "ChangeType"))
        for q in chain:
            api = q.get("api")
            if api == "Token" and q.get("TokenOwner", "You") == "You" and creature_token(q.get("TokenScript")):
                out.append("token")
            if api == "GainControl" and "ValidTgts" in q:
                out.append("steal")
            if api in ("ChangeZone", "ChangeZoneAll") and q.get("Destination") == "Battlefield" \
                    and q.get("Tapped") != "True" and ("Creature" in q.get("ChangeType", "") + q.get("ValidTgts", "")):
                out.append("battlefield")
            if api == "Animate" and "Creature" in q.get("Types", "") and not s.creature and "Land" not in s.types:
                out.append("animate")
            if api in ("Pump", "PumpAll") and re.search(r"\b(Flying|Reach)\b", q.get("KW", "")):
                out.append("evasion")
            if api in ("ChangeZone", "ChangeZoneAll") and "Battlefield" in q.get("Origin", "") and names_attacking:
                out.append("attackers")
    return sorted(set(out))


def r_bloodthirst(s: Script) -> list[str]:
    """Bloodthirst: the bloodthirst keyword."""
    return [k for k in s.kws if k.startswith("Bloodthirst")]


def r_cursenotours(s: Script) -> list[str]:
    """ExternalController rule 20: an ability marked a curse (AILogic$ Curse / IsCurse$ True) other than an Aura or a
    pump (which rule 4 already kept off ours), never aimed at ours."""
    return [p.get("api", "?") for p, _ in s.abilities
            if (p.get("AILogic") == "Curse" or p.get("IsCurse") == "True") and p.get("api") not in ("Attach", "Pump")]


def r_pwaim(s: Script) -> list[str]:
    """TargetSearch.pwPick: a planeswalker's loyalty ability with a target."""
    return [p.get("api", "?") for p, _ in s.abilities if s.planeswalker and p.get("Planeswalker") == "True"
            and "ValidTgts" in p]


def r_walkerkill(s: Script) -> list[str]:
    """CombatSolver.WALKER_KILL: an opposing planeswalker an attack can kill."""
    return ["planeswalker"] if s.planeswalker else []


def r_sacveto(s: Script) -> list[str]:
    """NetAgent.SAC_VETO: a spell or ability whose cost sacrifices a permanent."""
    return sorted({k for p, _ in s.abilities for k in cost_kinds(p.get("Cost")) if k.startswith("Sac")})


def r_fsnode(s: Script) -> list[str]:
    """CombatSolver.fsNode: a creature that strikes first in a combat -- first strike or double strike of its own, or
    granted by a pump, an animation or a group pump."""
    out = [k for k in s.kws if k in ("First Strike", "Double Strike")] if s.creature else []
    for p, links in s.abilities:
        for q in [p] + links:
            if q.get("api") in ("Pump", "PumpAll", "Animate") and re.search(r"(First|Double) Strike",
                                                                            q.get("KW", "") + q.get("Keywords", "")):
                out.append("grants " + q["api"])
    return sorted(set(out))


def r_spentattack(s: Script) -> list[str]:
    """CombatOverlay.SPENT_OWNER (ZoneEncode.neverUntaps): an untap replacement that cannot happen, on the card itself or
    on what it is attached to."""
    return ["never untaps" for r in s.repls if "Event$ Untap" in r and "CantHappen" in r] \
        + ["never untaps (keyword)" for k in s.kws if "doesn't untap during" in k and "next" not in k]


RULES = {"tapengine": r_tapengine, "eotrule": r_eotrule, "toughpump": r_toughpump, "massboard": r_massboard,
         "exiletargeted": r_exiletargeted, "widetricks": r_widetricks, "defblockers": r_defblockers,
         "ambushwide": r_ambushwide, "bloodthirstsearch": r_bloodthirst, "cursenotours": r_cursenotours,
         "pwaim": r_pwaim, "walkerkill": r_walkerkill, "sacveto": r_sacveto, "fsnode": r_fsnode,
         "spentattack": r_spentattack}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="flag<TAB>card<TAB>shapes<TAB>draws in --values")
    ap.add_argument("--values", type=Path, default=None, help="a value_filter.json: each card's draws beside it")
    ap.add_argument("--editions", default=",".join(EDITIONS))
    a = ap.parse_args()
    names = sorted(pool_names([e.strip() for e in a.editions.split(",")]))
    texts = card_texts()
    vals = json.loads(a.values.read_text(encoding="utf-8"))["cards"] if a.values else {}
    hits: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    missing = [n for n in names if n not in texts]
    for n in names:
        if n in texts:
            s = Script(n, texts[n])
            for flag, rule in RULES.items():
                shapes = rule(s)
                if shapes:
                    hits[flag].append((n, shapes))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        f.write("flag\tcard\tshapes\tdraws\n")
        for flag in RULES:
            for n, shapes in hits[flag]:
                f.write(f"{flag}\t{n}\t{'; '.join(shapes)}\t{vals.get(n, {}).get('n', '')}\n")
                f.flush()
    print(f"{len(names)} cards of {a.editions}; {len(missing)} without a script {missing[:5]} -> {a.out}", flush=True)
    for flag in RULES:
        print(f"{flag}: {len(hits[flag])} cards", flush=True)


if __name__ == "__main__":
    main()
