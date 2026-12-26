"""What does a card-script parser DROP? A perturbation audit over every card script, at the grain of the CONTEXT a field
appears in: (line family, mode, field) -- a trigger's `ValidCard` on a SpellCast trigger is audited apart from the same key
on a ChangesZone trigger, because a field read in most contexts and dropped in one still loses that one.

Per sampled occurrence (one line of one card), each test edits that line only and re-parses:
    value      the value replaced by another value seen in the same context
    qualifier  a dotted value's part after the first '.' replaced (Permanent.YouCtrl -> Permanent.OppCtrl)
    negation   a `nonX` term removed (Card.nonCreature -> Card): a parse that drops the negation reads both alike
    restrict   one '+' restriction removed (Creature.YouCtrl+nonToken -> Creature.YouCtrl)
    alternative one ','-separated alternative removed (Instant.YouCtrl,Sorcery.YouCtrl -> Instant.YouCtrl)
A test that never changes the parse in its context is DROPPED there; one that changes it on only some occurrences is
PARTLY read. Keywords carry no parameters to perturb: a keyword whose rules Forge defines in Java (Prowess is a
SpellCast trigger there, not in the script) reaches a parser as its name only, and is listed as such with its users.

--parser targets    the card-script parse every net reads (tools/build_card_script_targets.parse_script)
--parser structure  the generic encoder (tools/card_structure) over the built-card dump (tools/card_dump): the same
                    tests on every parameter of every trait, keyword-made ones included, edited in the dump

Writes one row per context, flushed as it goes, most-used first; then the keywords.

    .venv\\Scripts\\python.exe -m tools.audit_script_parse --parser targets --out logs/script_parse_audit_ctx.tsv
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PARAM = re.compile(r"(?<![\w$])(\w+)\$\s*([^|\n]*?)\s*(?=\||$)")
STRIPPED = {"Description", "SpellDescription", "TriggerDescription", "StackDescription", "PrecostDesc",
            "CostDesc", "AILogic", "AITgts", "AIPreference", "AiLogic"}
TESTS = ("value", "qualifier", "negation", "restrict", "alternative")


def scripts(cardsfolder: Path):
    if cardsfolder.is_dir():
        for p in sorted(cardsfolder.rglob("*.txt")):
            yield p.stem, p.read_text(encoding="utf-8", errors="replace")
    for z in (cardsfolder / "cardsfolder.zip", cardsfolder.parent / "cardsfolder.zip"):
        if z.exists():
            zf = zipfile.ZipFile(z)
            for n in sorted(zf.namelist()):
                if n.endswith(".txt"):
                    yield Path(n).stem, zf.read(n).decode("utf-8", "replace")
            break


def make_parser(kind: str):
    if kind == "targets":
        from tools.build_card_script_targets import parse_script
        return lambda t: json.dumps(parse_script(t), sort_keys=True, default=sorted)
    raise SystemExit("--parser refs is gone: tools/card_refs reads tools/card_structure's ref: tokens, audited by "
                     "--parser structure")


def line_context(line: str) -> tuple[str, str] | None:
    """(family, mode) of one script line: A:<api>, T:<mode>, S:<mode>, R:<event>, DB:<api> for a sub-ability SVar,
    SVar-Mode:<mode> for a granted trigger/static SVar, None for lines without parameters."""
    def p(key, body):
        m = re.search(rf"(?<![\w$]){key}\$\s*([^|\n]*?)\s*(?=\||$)", body)
        return m.group(1) if m else "?"
    if line.startswith("A:"):
        b = line[2:]
        return ("A", p("AB", b) if "AB$" in b else p("SP", b) if "SP$" in b else "?")
    if line.startswith("T:"):
        return ("T", p("Mode", line[2:]))
    if line.startswith("S:"):
        return ("S", p("Mode", line[2:]))
    if line.startswith("R:"):
        return ("R", p("Event", line[2:]))
    m = re.match(r"SVar:[^:]+:(.*)$", line)
    if m and "$" in m.group(1):
        b = m.group(1)
        for k in ("DB", "AB", "SP"):
            if b.lstrip().startswith(k + "$"):
                return ("DB", p(k, b))
        if "Mode$" in b:
            return ("SVar-Mode", p("Mode", b))
        if "Event$" in b:
            return ("SVar-Event", p("Event", b))
        return ("SVar", b.split("$")[0].strip())
    return None


def variants(old: str, pool: list[str], rng: random.Random) -> dict[str, str]:
    """test -> the edited value (absent: the test does not apply to this value)."""
    out = {}
    alts = [v for v in pool if v != old]
    out["value"] = rng.choice(alts) if alts else old + "0"
    first = old.split(",")[0]
    if "." in first:
        head, _, qual = first.partition(".")
        quals = [v.split(",")[0].partition(".")[2] for v in pool if "." in v.split(",")[0]]
        quals = [q for q in quals if q != qual]
        out["qualifier"] = old.replace(first, head + "." + (rng.choice(quals) if quals else qual + "X"), 1)
        rs = qual.split("+")
        if len(rs) > 1:
            i = rng.randrange(len(rs))
            out["restrict"] = old.replace(first, head + "." + "+".join(rs[:i] + rs[i + 1:]), 1)
    m = re.search(r"[.+]non[A-Z]\w*", old)
    if m:
        # the negated term removed outright: a positive form being read says nothing about the negation
        sep, rest = m.group(0)[0], old[m.end():]
        out["negation"] = old[:m.start()] + (("." + rest[1:]) if sep == "." and rest.startswith("+") else rest)
    if "," in old:
        parts = old.split(",")
        i = rng.randrange(len(parts))
        out["alternative"] = ",".join(parts[:i] + parts[i + 1:])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cardsfolder", type=Path, default=Path(r"C:\Users\nadav\Documents\Forge-2.0.14\res\cardsfolder"))
    ap.add_argument("--parser", choices=("targets", "structure"), required=True)
    ap.add_argument("--per-key", type=int, default=20, help="occurrences perturbed per context")
    ap.add_argument("--min-cards", type=int, default=1, help="skip contexts used by fewer cards")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    print(f"parser {a.parser}, per-key {a.per_key}, min-cards {a.min_cards}, seed {a.seed}", flush=True)
    if a.parser == "structure":
        return audit_structure(a, rng)
    parse = make_parser(a.parser)

    cards = dict(scripts(a.cardsfolder))
    print(f"{len(cards)} card scripts", flush=True)
    # every context: (family, mode, key) -> occurrences (card, line index, value span) and its values
    occ, values = collections.defaultdict(list), collections.defaultdict(list)
    kw_users = collections.defaultdict(set)
    for name, t in cards.items():
        lines = t.split("\n")
        for li, line in enumerate(lines):
            if line.startswith("K:"):
                kw_users[re.split(r"[:\s]", line[2:].strip(), 1)[0]].add(name)
                continue
            ctx = line_context(line)
            if ctx is None:
                continue
            for m in PARAM.finditer(line):
                k = m.group(1)
                if k in STRIPPED or k in ("AB", "SP", "DB", "Mode", "Event"):
                    continue
                c = (ctx[0], ctx[1], k)
                occ[c].append((name, li, m.start(2), m.end(2)))
                values[c].append(m.group(2))
    print(f"{len(occ)} contexts", flush=True)

    base = {}
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("family\tmode\tfield\tcards\toccurrences\tstatus\t" + "\t".join(TESTS) +
                 "\tdropped_example_card\tdropped_example_value\n")
        fh.flush()
        done = 0
        for c in sorted(occ, key=lambda c: -len({o[0] for o in occ[c]})):
            us = {o[0] for o in occ[c]}
            if len(us) < a.min_cards:
                continue
            pool = sorted(set(values[c]))
            sample = rng.sample(occ[c], min(a.per_key, len(occ[c])))
            hit, tri = collections.Counter(), collections.Counter()
            miss_ex = None
            for name, li, s0, s1 in sample:
                t = cards[name]
                if name not in base:
                    base[name] = parse(t)
                lines = t.split("\n")
                old = lines[li][s0:s1]
                for test, new in variants(old, pool, rng).items():
                    if new == old:
                        continue
                    l2 = lines[:]
                    l2[li] = lines[li][:s0] + new + lines[li][s1:]
                    changed = parse("\n".join(l2)) != base[name]
                    tri[test] += 1
                    hit[test] += changed
                    if not changed and miss_ex is None and test != "value":
                        miss_ex = (name, f"{test}: {old[:60]} -> {new[:60]}")
                    elif not changed and miss_ex is None:
                        miss_ex = (name, f"value: {old[:60]} -> {new[:60]}")
            worst = "read"
            for test in TESTS:
                if tri[test]:
                    if hit[test] == 0:
                        worst = "DROPPED"
                        break
                    if hit[test] < tri[test] and worst == "read":
                        worst = "partly"
            cols = [f"{hit[x]}/{tri[x]}" if tri[x] else "" for x in TESTS]
            ex = miss_ex or ("", "")
            fh.write(f"{c[0]}\t{c[1]}\t{c[2]}\t{len(us)}\t{len(occ[c])}\t{worst}\t" + "\t".join(cols) +
                     f"\t{ex[0]}\t{ex[1]}\n")
            fh.flush()
            done += 1
            if done % 200 == 0:
                print(f"{done} contexts audited", flush=True)
        fh.write("\n# keywords: rules defined in Forge's Java reach a parser as the keyword's name only\n")
        fh.write("keyword\tcards\n")
        for k, us in sorted(kw_users.items(), key=lambda kv: -len(kv[1])):
            fh.write(f"{k}\t{len(us)}\n")
        fh.flush()
    print(f"wrote {a.out}", flush=True)


def audit_structure(a, rng: random.Random) -> None:
    """The context-grain audit on the built-card dump: every parameter map of every trait (its exec chain, sub-abilities
    and ability lists included) is an occurrence in its context (kind:mode-or-api, key); an edit changes that one map's
    value in a copy of the card and re-encodes it. Keyword arguments are occurrences of (K:<keyword>, argN)."""
    import copy
    from tools import card_structure as CS
    cards = CS.load()
    neg = CS.Universe(cards, CS.load_tokens())
    print(f"{len(cards)} cards in the dump", flush=True)

    def maps(node, ctx, path):
        """Yield (context, path to the params dict) for this node and everything below it."""
        if not isinstance(node, dict):
            return
        if "params" in node:
            kind = node.get("kind")
            mode = node.get("mode") or node.get("api") or "?"
            yield (f"{kind}:{mode}", path + ["params"])
        for x in ("exec", "sub"):
            if x in node:
                yield from maps(node[x], ctx, path + [x])
        for lk, xs in node.get("lists", {}).items():
            for i, y in enumerate(xs):
                yield from maps(y, ctx, path + ["lists", lk, i])

    def get(obj, path):
        for p in path:
            obj = obj[p]
        return obj

    occ, values = collections.defaultdict(list), collections.defaultdict(list)
    for ci, c in enumerate(cards):
        for si, s in enumerate(c.get("states", [])):
            roots = [(["states", si, "traits", ti], t) for ti, t in enumerate(s.get("traits", []))]
            for ki, k in enumerate(s.get("keywords", [])):
                head, *args = k["kw"].strip().split(":")
                for ai, arg in enumerate(args):
                    cx = ("K", head, f"arg{ai}")
                    occ[cx].append((ci, ["states", si, "keywords", ki, "kw"], ("kwarg", ai)))
                    values[cx].append(arg)
                roots += [(["states", si, "keywords", ki, "traits", ti], t) for ti, t in enumerate(k["traits"])]
            # an SVar is read from its TEXT only when a key the dump does not resolve names it (Triggers$, ReplaceWith$,
            # an amount X); one reached by Execute/SubAbility/Choices is in the dump's resolved chain, audited there
            svs = s.get("svars", {})
            named = set()
            blob = json.dumps(s.get("traits", [])) + json.dumps(s.get("keywords", []))
            for m in re.finditer(r'"(\w+)": "([^"]*)"', blob):
                if m.group(1) not in CS.RESOLVED:
                    named.update(w for w in re.split(r"[,+\-\s]", m.group(2)) if w in svs)
            grow = True
            while grow:
                grow = False
                for n in list(named):
                    for m in PARAM.finditer(svs[n]):
                        for w in re.split(r"[,+\-\s]", m.group(2)):
                            if w in svs and w not in named:
                                named.add(w); grow = True
            # an SVar whose every parameter already sits in one node of the dump's resolved chains is that node
            nodes = []
            for _, t0 in [(None, t) for t in s.get("traits", [])] + [(None, t) for k in s.get("keywords", []) for t in k["traits"]]:
                stack = [t0]
                while stack:
                    nd = stack.pop()
                    if isinstance(nd, dict):
                        if "params" in nd:
                            nodes.append(set(nd["params"].items()))
                        stack += [nd[x] for x in ("exec", "sub") if x in nd]
                        stack += [y for xs in nd.get("lists", {}).values() for y in xs]
            for sv, body in svs.items():
                if sv not in named:
                    continue
                own = {(m.group(1), m.group(2)) for m in PARAM.finditer(body) if m.group(1) not in STRIPPED}
                if any(own <= nd for nd in nodes):
                    continue
                for m in PARAM.finditer(body):
                    k = m.group(1)
                    if k in STRIPPED:
                        continue
                    form = (re.match(r"\s*(\w+)\$\s*([^|]*?)\s*(?=\||$)", body) or [None, "SVar", "?"])
                    cx = ("SVar", f"{form[1]}:{form[2]}", k)
                    occ[cx].append((ci, ["states", si, "svars", sv], ("span", m.start(2), m.end(2))))
                    values[cx].append(m.group(2))
            for base_path, t in roots:
                for ctx, ppath in maps(t, None, base_path):
                    for k, v in get(c, ppath).items():
                        if (k in STRIPPED or k in ("Mode", "AB", "SP", "DB", "Event") or k in CS.RESOLVED
                                or k in get(c, ppath[:-1]).get("lists", {})):
                            continue                  # RESOLVED: the dump holds what it names, audited where it lands
                        cx = (ctx.split(":")[0], ctx.split(":", 1)[1], k)
                        occ[cx].append((ci, ppath, ("key", k)))
                        values[cx].append(v)
    print(f"{len(occ)} contexts", flush=True)

    base = {}
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("family\tmode\tfield\tcards\toccurrences\tstatus\t" + "\t".join(TESTS) +
                 "\tdropped_example_card\tdropped_example_value\n")
        fh.flush()
        done = 0
        for c in sorted(occ, key=lambda c: -len({o[0] for o in occ[c]})):
            us = {o[0] for o in occ[c]}
            if len(us) < a.min_cards:
                continue
            pool = sorted(set(values[c]))
            hit, tri = collections.Counter(), collections.Counter()
            miss_ex = None
            for ci, path, how in rng.sample(occ[c], min(a.per_key, len(occ[c]))):
                card = cards[ci]
                if ci not in base:
                    base[ci] = CS.encode(card, neg)
                holder = get(card, path[:-1])
                cur = holder[path[-1]]
                if how[0] == "key":
                    old = cur[how[1]]
                elif how[0] == "kwarg":
                    old = cur.split(":")[1 + how[1]]
                else:
                    old = cur[how[1]:how[2]]
                for test, new in variants(old, pool, rng).items():
                    if new == old or (re.fullmatch(r"[+-]?\d+", old) and re.fullmatch(r"[+-]?\d+", new)
                                      and int(old) == int(new)):
                        continue                  # an edit that leaves the same number is no edit
                    c2 = copy.deepcopy(card)
                    h2 = get(c2, path[:-1])
                    if how[0] == "key":
                        h2[path[-1]] = {**cur, how[1]: new}
                    elif how[0] == "kwarg":
                        parts = cur.split(":")
                        parts[1 + how[1]] = new
                        h2[path[-1]] = ":".join(parts)
                    else:
                        h2[path[-1]] = cur[:how[1]] + new + cur[how[2]:]
                    changed = CS.encode(c2, neg) != base[ci]
                    tri[test] += 1
                    hit[test] += changed
                    if not changed and miss_ex is None:
                        miss_ex = (card["name"], f"{test}: {old[:60]} -> {new[:60]}")
            worst = "read"
            for test in TESTS:
                if tri[test]:
                    if hit[test] == 0:
                        worst = "DROPPED"
                        break
                    if hit[test] < tri[test] and worst == "read":
                        worst = "partly"
            cols = [f"{hit[x]}/{tri[x]}" if tri[x] else "" for x in TESTS]
            ex = miss_ex or ("", "")
            fh.write(f"{c[0]}\t{c[1]}\t{c[2]}\t{len(us)}\t{len(occ[c])}\t{worst}\t" + "\t".join(cols) +
                     f"\t{ex[0]}\t{ex[1]}\n")
            fh.flush()
            done += 1
            if done % 500 == 0:
                print(f"{done} contexts audited", flush=True)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
