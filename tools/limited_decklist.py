"""Which LIMITED decks should the gameplay agent play, and against whom? DraftPlay deck dumps -> .dck files + a within-pod decklist.

Converts the `-Daz.dumpdir` output of a draft run (`pod<P>_seat<S>.deck.txt`) into Forge `.dck` files
and writes one decklist that SelfPlay / eval_vs_forge / rnad_loop take as
`--decks`. The decklist carries explicit `pair <i> <j>` lines: only decks drafted in the SAME pod
meet, both orders (who is on the play), because a draft never produces a cross-pod matchup and thousands
of decks would otherwise give millions of ordered pairings. The pairing order is shuffled with a fixed seed so
the first N deals of an eval span many pods rather than exhausting pod 0.

Seats are chosen by who BUILT the deck, read from the dump header (`# name forge...` = Forge's
drafter + LimitedDeckBuilder, `# name net-seat-N` = our drafter + builder): `--seats forge` is the
neutral pilot test.

Also the Phase 0b coverage check: every card must resolve in the gameplay net's card index
(`data/card_index.txt`, lower-cased names) -- an unresolved card would be encoded as padding.

    python tools/limited_decklist.py "C:/Users/Nadav/Documents/Magic AI/data/az/cardvalue/1v7/dump" \
        --name m10_forge --seats forge

FOCUS MODE (--focus-card, repeatable): what is a card's win-when-drawn against a broad field? The FOCUS decks are those
whose main deck holds a focus card, and with --swap-in also each deck whose POOL holds one in the deck's main colours
(a colour of at least 3 of its basic lands), with one copy put in for its nonland spell of lowest published wwd
(--wwd): the shape builder's own last pick in. Each focus deck meets --field-games decks drawn at random from every
dumped deck, both orders; the within-pod pairings are not written. focus.tsv lists the focus decks and their swaps.
With --field-dump the field comes from separate dumps (tools/rebuild_pools: the same pools built by the current builder
without the card forced in), and with --sets N (multi-set dumps, pod i plays set i % N) a focus deck meets only decks of
its own set, as a draft only ever pairs decks of one format.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_dump_deck(p: Path) -> dict:
    """One `pod<P>_seat<S>.deck.txt`: builder kind, declared size and lands, and the main deck."""
    m = re.match(r"pod(\d+)_seat(\d+)\.deck\.txt$", p.name)
    if not m:
        raise ValueError("not a dump deck: %s" % p)
    kind, size, lands, cards, pool, in_pool = "unknown", None, None, [], [], False
    for line in p.read_text(encoding="utf-8").splitlines():     # Java writes the dumps in UTF-8 (Juzám Djinn)
        s = line.strip()
        if in_pool:
            if s.startswith("# "):
                pool.append(s[2:].strip())
            continue
        if s.startswith("# POOL"):
            in_pool = True
            continue
        if s.startswith("# name "):
            name = s[len("# name "):]
            kind = "forge" if name.startswith("forge.") else "agent" if name.startswith("net-seat") else "saved"
        elif re.match(r"# \d+ cards, \d+ lands", s):
            size, lands = (int(x) for x in re.findall(r"\d+", s)[:2])
        elif s and not s.startswith("#"):
            n, card = s.split(" ", 1)
            cards.append((int(n), card.strip()))
    total = sum(n for n, _ in cards)
    if size is not None and total != size:
        raise ValueError("%s: header says %d cards, main deck holds %d" % (p, size, total))
    return {"pod": int(m.group(1)), "seat": int(m.group(2)), "kind": kind, "lands": lands,
            "cards": cards, "size": total, "pool": pool}


BASIC_COLOUR = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}


def catalog_facts(names: set[str]) -> dict[str, tuple[set[str], bool]]:
    """name -> (colours of its mana cost, is a land), from data/catalog.json's segment (cost | type | ...)."""
    import json
    out = {}
    for e in json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8")):
        if e.get("name") in names and e["name"] not in out:
            # a card without a mana cost (a land) has no cost field: its segment opens with the type
            parts = [x.strip() for x in e.get("segment", "").split("|")]
            has_cost = bool(parts) and parts[0].startswith("{")
            cost = parts[0] if has_cost else ""
            typ = (parts[1] if len(parts) > 1 else "") if has_cost else parts[0]
            out[e["name"]] = ({c for c in "WUBRG" if c in "".join(re.findall(r"\{([^}]*)\}", cost))}, "Land" in typ)
    missing = names - set(out)
    if missing:
        raise SystemExit("cards not in data/catalog.json: %s" % sorted(missing)[:20])
    return out


def swap_in(deck: dict, card: str, wwd: dict[str, float], facts: dict) -> tuple[list, str] | None:
    """The deck with one copy of `card` in for its nonland spell of lowest wwd, and the card taken out; None when the
    card is off the deck's main colours (each a colour of at least 3 of its basic lands). A land (Evolving Wilds) goes
    in for a basic of the colour the deck has most of, so the deck keeps its land count."""
    main = {BASIC_COLOUR[c] for n, c in deck["cards"] if c in BASIC_COLOUR and n >= 3}
    if not facts[card][0] <= main:
        return None
    if facts[card][1]:
        basics = [(n, c) for n, c in deck["cards"] if c in BASIC_COLOUR]
        if not basics:
            return None
        out = max(basics, key=lambda nc: (nc[0], nc[1]))[1]
    else:
        spells = [c for _, c in deck["cards"] if not facts[c][1]]
        if not spells:
            return None
        out = min(spells, key=lambda c: (wwd.get(c, 0.0), c))
    cards = [(n - 1, c) if c == out else (n, c) for n, c in deck["cards"]]
    return [(n, c) for n, c in cards if n > 0] + [(1, card)], out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path, nargs="+", help="one or more DraftPlay dump directories")
    ap.add_argument("--name", required=True, help="output: data/az/limited/<name>/")
    ap.add_argument("--seats", choices=["forge", "agent", "all"], default="forge")
    ap.add_argument("--set", default="", help="append |SET to every card (exact printing); default: any")
    ap.add_argument("--seed", type=int, default=0, help="pairing-order shuffle")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    ap.add_argument("--with-seat", type=int, default=None,
                    help="only the pairings that include this seat, both orders: one deck against the rest of its pod "
                         "(a playtester's deck against the bots it drafted with) instead of every within-pod pairing")
    ap.add_argument("--focus-card", action="append", default=[],
                    help="focus mode (repeatable): the decks holding this card meet a random field (module docstring)")
    ap.add_argument("--swap-in", action="store_true",
                    help="focus mode: also every deck whose pool holds a focus card in its main colours, the card in "
                         "for its lowest-wwd nonland spell")
    ap.add_argument("--wwd", type=Path, default=None, help="--swap-in: the published wwd table (name<TAB>wwd)")
    ap.add_argument("--max-focus-decks", type=int, default=0,
                    help="focus mode: each focus card keeps at most this many of its decks (natural first, seeded); 0: all")
    ap.add_argument("--field-games", type=int, default=200,
                    help="focus mode: field decks each focus deck meets, each in both orders")
    ap.add_argument("--field-dump", type=Path, action="append", default=[],
                    help="focus mode (repeatable): the field's decks come from these dumps, one per positional dump in "
                         "the same order (tools/rebuild_pools: the same pools built without the focus card forced in); the "
                         "positional dumps then give focus decks only, and a focus deck never meets its own pool's field deck")
    ap.add_argument("--sets", type=int, default=0,
                    help="focus mode: the dumps are multi-set (pod i plays set i %% N): each focus deck meets only field "
                         "decks of its own set, as a draft only ever pairs decks of one format")
    a = ap.parse_args()
    if a.swap_in and a.wwd is None:
        raise SystemExit("--swap-in needs --wwd")

    known = set()
    for line in a.card_index.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            known.add(line.split("\t", 1)[1].strip().strip('"').lower())

    out = ROOT / "data" / "az" / "limited" / a.name
    (out / "decks").mkdir(parents=True, exist_ok=True)
    paths, by_pod, lands, unknown, seat_of = [], defaultdict(list), [], defaultdict(int), []
    dumped = []                                   # (index in paths, stem, deck) of every dumped deck written
    where = {}                                    # index in paths -> (dump index, pod, seat, from a field dump)
    if a.field_dump and len(a.field_dump) != len(a.dump):
        raise SystemExit("--field-dump: one per positional dump, in the same order")
    sources = [(di, d, False) for di, d in enumerate(a.dump)] + [(di, d, True) for di, d in enumerate(a.field_dump)]
    for di, d, is_field in sources:
        for p in sorted(d.glob("pod*_seat*.deck.txt"), key=lambda q: tuple(map(int, re.findall(r"\d+", q.name)))):
            deck = read_dump_deck(p)
            if a.seats != "all" and deck["kind"] != a.seats:
                continue
            # with a separate field, a positional deck is written only as a focus deck
            if a.field_dump and not is_field and not set(a.focus_card) & {c for _, c in deck["cards"]}:
                continue
            for _, card in deck["cards"]:
                if card.lower() not in known:
                    unknown[card] += 1
            stem = "%s%d_pod%d_seat%d" % ("f" if is_field else "d", di, deck["pod"], deck["seat"])
            dck = out / "decks" / (stem + ".dck")
            body = "\n".join("%d %s%s" % (n, c, "|" + a.set if a.set else "") for n, c in deck["cards"])
            # Forge reads deck files as UTF-8; the platform default would write Juzám Djinn as a byte it cannot decode
            dck.write_text("[metadata]\nName=%s %s\n[Main]\n%s\n" % (a.name, stem, body), encoding="utf-8")
            by_pod[(di, deck["pod"])].append(len(paths))
            where[len(paths)] = (di, deck["pod"], deck["seat"], is_field)
            if not is_field:
                dumped.append((len(paths), stem, deck))
            seat_of.append(deck["seat"])
            paths.append(str(dck.resolve()))
            lands.append(deck["lands"] if deck["lands"] is not None else 0)

    focus_rows = []
    if a.focus_card:
        focus = set(a.focus_card)
        wwd = {}
        if a.wwd is not None:
            for line in a.wwd.read_text(encoding="utf-8").splitlines():
                f = line.split("\t")
                if len(f) >= 2:
                    try:
                        wwd[f[0]] = float(f[1])
                    except ValueError:
                        pass
        facts = catalog_facts(focus | {c for _, _, dk in dumped for _, c in dk["cards"]})
        focus_idx = []                            # (index in paths, the dumped deck's index it came from)
        for i, stem, deck in dumped:
            held = focus & {c for _, c in deck["cards"]}
            for card in sorted(held):
                focus_rows.append((stem, card, "natural", ""))
            if held:
                focus_idx.append((i, i))
            if not a.swap_in:
                continue
            for card in sorted((focus & set(deck["pool"])) - held):
                sw = swap_in(deck, card, wwd, facts)
                if sw is None:
                    continue
                cards, out_card = sw
                s2 = "%s_in_%s" % (stem, re.sub(r"[^A-Za-z0-9]+", "", card))
                dck = out / "decks" / (s2 + ".dck")
                body = "\n".join("%d %s%s" % (n, c, "|" + a.set if a.set else "") for n, c in cards)
                dck.write_text("[metadata]\nName=%s %s\n[Main]\n%s\n" % (a.name, s2, body), encoding="utf-8")
                focus_idx.append((len(paths), i))
                focus_rows.append((s2, card, "swap", out_card))
                paths.append(str(dck.resolve()))
                lands.append(deck["lands"] if deck["lands"] is not None else 0)
        rng = random.Random(a.seed)
        if a.max_focus_decks:
            # each card keeps at most this many of its decks, natural ones first, so a card many decks hold does not take
            # the games a rare one needs; a kept deck counts for every focus card it holds
            stem_of = {}
            for i, stem, _ in dumped:
                stem_of[i] = stem
            row_entry = []
            for r in focus_rows:
                if r[2] == "natural":
                    row_entry.append(next(k for k, (f, o) in enumerate(focus_idx) if f == o and stem_of[f] == r[0]))
                else:
                    row_entry.append(next(k for k, (f, o) in enumerate(focus_idx)
                                          if f != o and Path(paths[f]).stem == r[0]))
            keep = set()
            for card in sorted(focus):
                mine = [j for j, r in enumerate(focus_rows) if r[1] == card]
                nat = [j for j in mine if focus_rows[j][2] == "natural"]
                sw = [j for j in mine if focus_rows[j][2] == "swap"]
                rng.shuffle(nat)
                rng.shuffle(sw)
                keep.update(row_entry[j] for j in (nat + sw)[:a.max_focus_decks])
            focus_rows = [r for j, r in enumerate(focus_rows) if row_entry[j] in keep]
            focus_idx = [e for k, e in enumerate(focus_idx) if k in keep]
        field = [i for i, (_, _, _, fd) in where.items() if fd] if a.field_dump else [i for i, _, _ in dumped]
        set_of = lambda i: where[i][1] % a.sets if a.sets else 0
        pairs = []
        for f, origin in focus_idx:
            own = where[origin][:3]
            cands = [x for x in field if x not in (f, origin) and where[x][:3] != own and set_of(x) == set_of(origin)]
            if len(cands) < a.field_games:
                raise SystemExit("focus deck %s: only %d field decks of its set for --field-games %d"
                                 % (Path(paths[f]).stem, len(cands), a.field_games))
            opp = rng.sample(cands, a.field_games)
            pairs += [(f, x) for x in opp] + [(x, f) for x in opp]
        stem_set = {Path(paths[f]).stem: set_of(origin) for f, origin in focus_idx}
        with (out / "focus.tsv").open("w", encoding="utf-8") as fo:
            fo.write("deck\tcard\tkind\tout\tset\n")
            for r in focus_rows:
                fo.write("\t".join(r) + "\t%s\n" % (stem_set.get(r[0], "") if a.sets else ""))
        for card in sorted(focus):
            k = [r[2] for r in focus_rows if r[1] == card]
            print("focus %s: %d natural, %d swapped in" % (card, k.count("natural"), k.count("swap")))
    else:
        pairs = [(i, j) for idx in by_pod.values() for i in idx for j in idx if i != j
                 and (a.with_seat is None or a.with_seat in (seat_of[i], seat_of[j]))]
    random.Random(a.seed).shuffle(pairs)
    lst = out / "decklist.txt"
    lst.write_text("# %s: %d decks (%s seats) from %s\n%s\n%s\n" % (
        a.name, len(paths), a.seats, ", ".join(str(d) for d in a.dump), "\n".join(paths),
        "\n".join("pair %d %d" % pr for pr in pairs)), encoding="utf-8")
    print("%d decks from %d pods (%s seats), %d %s ordered pairings -> %s"
          % (len(paths), len(by_pod), a.seats, len(pairs), "focus-vs-field" if a.focus_card else "within-pod", lst))
    print("lands per deck: mean %.2f, min %d, max %d" % (sum(lands) / max(1, len(lands)), min(lands), max(lands)))
    if unknown:
        print("*** %d card names NOT in %s (encoded as padding!): %s"
              % (len(unknown), a.card_index, sorted(unknown.items(), key=lambda kv: -kv[1])[:20]))
        sys.exit(1)
    print("card coverage: every card resolves in %s" % a.card_index.name)


if __name__ == "__main__":
    main()
