"""Which cards of a universe does each card's own effect select from its deck (its partners: what it searches for, counts,
triggers on, pumps or cheapens)?

The reading decides only WHICH filters name deck partners; membership is Forge's own matcher. Two steps:

1. Filters, from the card dump (tools/card_dump: cards as Forge builds them, keywords expanded). Every trait of every face
   is walked with its resolved chain (trigger executes, sub-abilities, a charm's choices), and every Count SVar is read.
   A parameter is a partner filter when its key is one an effect selects cards by (FILTER_KEYS) and it selects cards on
   the owner's side: it says YouCtrl / YouOwn, or it is what a search of the owner's library or graveyard may take, or it
   is a cast trigger's spell when the caster is its controller. A filter that names only the card itself is not a
   partner; neither is one that names only the opponent's cards.
   A property only the game can answer (attacking, untapped, an X bound, on the battlefield) is struck from the filter
   before it is evaluated, so the class is the cards the property would be asked of; the row keeps the original.
2. Members: forge.azbridge.PartnerClasses evaluates each filter with its card as the source against every other universe
   card (LoopFinder's game host), and writes one row per filter.
3. Events: a card that cares about an EVENT rather than a card (you gained life; seven cards in your graveyard; a +1/+1
   counter on your creature) has no filter naming its partners. Its partners are the cards that make the event happen,
   read from the same dump (EVENTS: what produces each), the card's tokens included. A filter that asks for +1/+1
   counters is read as that event.

Writes <out>/partner_filters.tsv, <out>/universe.txt, <out>/partner_members.tsv (resumes: rows already there are kept)
and <out>/partner_events.tsv (same columns), then prints the audit: per card, every class with its source and members.

    .venv\\Scripts\\python.exe -m tools.partner_classes --universe-dir data/az/fdnloop_universe --out data/az/fdnloop/partners
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import jvm  # noqa: E402
from tools.constructed_build import FORGE  # noqa: E402

DUMP = ROOT / "data" / "card_dump.jsonl"
# the keys an effect selects cards by; descriptions and AI hints carry card words too and are never filters
FILTER_KEYS = ("ChangeType", "ChangeValid", "Valid", "ValidCard", "ValidCards", "Affected", "ValidTgts", "IsPresent",
               "ConditionPresent", "ValidAttackers")
SEARCH_APIS = ("ChangeZone", "ChangeZoneAll", "Dig", "DigUntil")
OWN = re.compile(r"YouCtrl|YouOwn")
COUNT = re.compile(r"Count\$Valid(\w*) ([^$|]+)")
# a cost part that takes cards: Sac<1/Creature.Other/another creature>, tapXType<10/Elf>; the second field is the filter.
# A counter part (SubCounter<1/LOYALTY>, AddCounter<1/P1P1>) names a counter type, not cards.
COST_PART = re.compile(r"(\w+)<[^<>/]+/([^<>/]+)(?:/[^<>]*)?>")
# properties of a card in play that a deck card cannot have yet; struck so the filter's type and owner remain
GAME_STATE = {"attacking", "blocking", "untapped", "tapped", "cmcLEX", "cmcLTX", "cmcGEX", "ThisTurnEntered",
              "inZoneBattlefield"}
COUNTERS = re.compile(r"counters_\w+_P1P1")


def strip_state(v: str) -> str:
    alts = []
    for alt in v.split(","):
        head, dot, props = alt.partition(".")
        keep_ = [q for q in props.split("+") if q and q not in GAME_STATE] if dot else []
        alts.append(head + ("." + "+".join(keep_) if keep_ else ""))
    return ",".join(alts)


# ---- events: what a card that cares about an event wants is the cards that make it happen
def produces(node: dict) -> set:
    """The events one trait makes happen for its controller."""
    p = node.get("params") or {}
    api = node.get("api")
    out = set()
    if api == "GainLife" and p.get("Defined", "You") == "You":
        out.add("lifegain")
    if api in ("Mill", "Surveil", "Connive") and p.get("Defined", "You") == "You":
        out.add("graveyard")
    if api == "Discard" and p.get("Defined") == "You":
        out.add("graveyard")
    if api == "Dig" and "Graveyard" in p.get("DestinationZone", "") + p.get("DestinationZone2", ""):
        out.add("graveyard")
    if api in ("PutCounter", "PutCounterAll") and p.get("CounterType") == "P1P1" \
            and not opp_only(p.get("ValidTgts", "") or p.get("ValidCards", "") or "x"):
        out.add("p1p1")
    return out


def payoff(node: dict) -> set:
    """The events one trait cares about."""
    p = node.get("params") or {}
    out = set()
    if node.get("mode") == "LifeGained" and p.get("ValidPlayer") == "You":
        out.add("lifegain")
    if p.get("Threshold") == "True" or p.get("Condition") == "Threshold":
        out.add("graveyard")
    if node.get("mode") in ("CounterAdded", "CounterAddedOnce"):
        out.add("p1p1")
    return out


def self_only(v: str) -> bool:
    """Every alternative names the card itself (Card.Self, Creature.Self+...): not a partner."""
    return all(re.search(r"(^|\.|\+)Self(\+|$)", p) for p in v.split(","))


def opp_only(v: str) -> bool:
    return all(re.search(r"OppCtrl|OppOwn|YouDontCtrl|YouDontOwn", p) for p in v.split(","))


def keep(node: dict, key: str, v: str) -> bool:
    if self_only(v) or opp_only(v):
        return False
    if OWN.search(v):
        return True
    p = node.get("params") or {}
    api = node.get("api")
    if key in ("ChangeType", "ChangeValid", "Valid") and api in SEARCH_APIS:
        # a search of the owner's own library or graveyard (Forge's default player for these is the controller)
        # a targeted player's zone (exile target player's graveyard) is not the owner's
        origin = p.get("Origin", "")
        return (any(z in origin for z in ("Library", "Graveyard")) and "Defined" not in p and "DefinedPlayer" not in p
                and "Player" not in p.get("ValidTgts", ""))
    if key == "ValidCard" and node.get("mode") == "SpellCast":
        return p.get("ValidActivatingPlayer", "") == "You"
    if key == "ValidCard" and node.get("mode") in ("ReduceCost", "RaiseCost"):
        # a cost change for spells its controller casts
        return p.get("Activator", "") == "You"
    return False


def walk(node, path: str, out: list) -> None:
    if isinstance(node, list):
        for x in node:
            walk(x, path, out)
        return
    if not isinstance(node, dict):
        return
    here = f"{path}>{node.get('kind')}:{node.get('mode') or node.get('api')}".lstrip(">")
    for k in FILTER_KEYS:
        v = (node.get("params") or {}).get(k)
        if isinstance(v, str) and v and keep(node, k, v):
            out.append((here, k, v))
    for part, flt in COST_PART.findall((node.get("params") or {}).get("Cost", "")):
        # a cost is paid with the owner's own cards
        if "Counter" not in part and flt not in ("CARDNAME", "NICKNAME") and not self_only(flt):
            out.append((here, "Cost", flt))
    for ev in payoff(node):
        out.append((here, "Event", ev))
    for k in ("exec", "sub"):
        if k in node:
            walk(node[k], here, out)
    for lst in (node.get("lists") or {}).values():
        walk(lst, here, out)


def card_filters(card: dict) -> list:
    """(source, param, filter as evaluated, filter as written); param "Event" rows name an event, not a filter."""
    out = []
    for st in card["states"]:
        walk(st["traits"], st["state"], out)
        for kw in st["keywords"]:
            walk(kw["traits"], f"{st['state']}>kw:{kw['kw']}", out)
        for name, sv in st["svars"].items():
            for zone, flt in COUNT.findall(sv):
                flt = flt.strip()
                if OWN.search(flt) and not self_only(flt):
                    out.append((f"{st['state']}>svar:{name}", f"Count$Valid{zone}", flt))
            if re.search(r"LifeYouGained|YouGainedLife", sv):
                out.append((f"{st['state']}>svar:{name}", "Event", "lifegain"))
    seen, uniq = set(), []
    for src, k, v in out:
        if k != "Event" and COUNTERS.search(v):
            # a creature with +1/+1 counters on it: the partners are what puts them there
            src, k, v, orig = src, "Event", "p1p1", f"{k}={v}"
        else:
            orig = v
            v = v if k == "Event" else strip_state(v)
        r = (src, k, v, orig)
        if (src, k, v) not in seen:
            seen.add((src, k, v))
            uniq.append(r)
    return uniq


def card_events(card: dict, tokens: dict, depth: int = 0) -> set:
    """Every event the card makes happen: its traits, its keywords (lifelink; a +1/+1 enters-with-counters keyword),
    and the tokens it makes (a Food gains life when sacrificed)."""
    ev = set()

    def go(n):
        if isinstance(n, list):
            for x in n:
                go(x)
            return
        if not isinstance(n, dict):
            return
        ev.update(produces(n))
        tok = (n.get("params") or {}).get("TokenScript")
        if tok and depth < 2:
            for t in tok.split(","):
                if t.strip() in tokens:
                    ev.update(card_events(tokens[t.strip()], tokens, depth + 1))
        for k in ("exec", "sub"):
            if k in n:
                go(n[k])
        for lst in (n.get("lists") or {}).values():
            go(lst)

    for st in card["states"]:
        go(st["traits"])
        for kw in st["keywords"]:
            if kw["kw"].split(":")[0] == "Lifelink":
                ev.add("lifegain")
            if kw["kw"].startswith("etbCounter:P1P1"):
                ev.add("p1p1")
            go(kw["traits"])
    return ev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe-dir", type=Path, required=True, help="holds draft_universe.bin and card_matrix.bin")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump", type=Path, default=DUMP)
    ap.add_argument("--no-java", action="store_true", help="write the filters and stop (the reading's audit alone)")
    a = ap.parse_args()
    print(f"partner_classes: universe-dir {a.universe_dir}, out {a.out}, dump {a.dump}, java {not a.no_java}", flush=True)
    from tools.draft_state import load_universe
    uni = load_universe(Path(a.universe_dir) / "draft_universe.bin", Path(a.universe_dir) / "card_matrix.bin")
    names = sorted({n for u in uni.values() for n in u.names})
    a.out.mkdir(parents=True, exist_ok=True)
    want = {n.lower(): n for n in names}
    dumped = {}
    with open(a.dump, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["name"].lower() in want:
                dumped[want[d["name"].lower()]] = d
    missing = [n for n in names if n not in dumped]
    if missing:
        raise SystemExit(f"{len(missing)} universe cards are not in the card dump {a.dump}: {missing[:10]}")
    (a.out / "universe.txt").write_text("".join(n + "\n" for n in names), encoding="utf-8")
    with open(a.out / "partner_filters.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["card", "source", "param", "filter", "written"])
        nf = 0
        events = []
        for n in names:
            for src, k, v, orig in card_filters(dumped[n]):
                if k == "Event":
                    events.append((dumped[n]["name"], src, k, v, orig))
                else:
                    w.writerow([dumped[n]["name"], src, k, v, orig])
                    nf += 1
    tokens = {}
    tok_path = a.dump.with_name(a.dump.stem + "_tokens.jsonl")
    with open(tok_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            tokens[d["name"]] = d
    makes = {dumped[n]["name"]: card_events(dumped[n], tokens) for n in names}
    with open(a.out / "partner_events.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["card", "source", "param", "filter", "self_match", "n", "members", "error"])
        for c, src, k, ev, orig in events:
            mem = [b for b, e in makes.items() if ev in e and b != c]
            w.writerow([c, src, k, ev, int(ev in makes[c]), len(mem), ";".join(mem), ""])
    print(f"{len(names)} universe cards; {nf} partner filters -> {a.out / 'partner_filters.tsv'}; {len(events)} event "
          f"classes -> {a.out / 'partner_events.tsv'}; producers: "
          + ", ".join(f"{e} {sum(e in v for v in makes.values())}" for e in ("lifegain", "graveyard", "p1p1")), flush=True)
    if a.no_java:
        return
    fwd = lambda p: str(p.resolve()).replace("\\", "/")
    cmd = jvm.java_cmd("forge.azbridge.LoopFinder", xmx="4g", home=FORGE,
                       args=[f"--partners={fwd(a.out / 'partner_filters.tsv')}",
                             f"--partnersuniverse={fwd(a.out / 'universe.txt')}",
                             f"--partnersout={fwd(a.out / 'partner_members.tsv')}"])
    r = subprocess.run(cmd, cwd=FORGE)
    if r.returncode != 0:
        raise SystemExit(f"PartnerClasses exited {r.returncode}")
    audit(a.out)


def audit(out: Path) -> None:
    written = {(r["card"], r["source"], r["param"], r["filter"]): r["written"]
               for r in csv.DictReader(open(out / "partner_filters.tsv", encoding="utf-8"), delimiter="\t")}
    rows = []
    for name in ("partner_members.tsv", "partner_events.tsv"):
        rows += list(csv.DictReader(open(out / name, encoding="utf-8"), delimiter="\t"))
    for r in rows:
        w = written.get((r["card"], r["source"], r["param"], r["filter"]))
        r["shown"] = r["filter"] if w in (None, r["filter"]) else f"{r['filter']} (written {w})"
    by = {}
    for r in rows:
        by.setdefault(r["card"], []).append(r)
    print(f"\nAUDIT: {len(by)} cards with partner filters, {len(rows)} filters, "
          f"{sum(r['error'] != '' for r in rows)} refused by Forge, {sum(r['n'] == '0' and not r['error'] for r in rows)} empty")
    for c in sorted(by):
        print(c)
        for r in by[c]:
            mem = r["members"].split(";") if r["members"] else []
            tail = f"ERROR {r['error']}" if r["error"] else (", ".join(mem[:12]) + (f" (+{len(mem) - 12})" if len(mem) > 12 else ""))
            print(f"   {r['source']} {r['param']}={r['shown']}  [{r['n']}]  {tail}")


if __name__ == "__main__":
    main()
