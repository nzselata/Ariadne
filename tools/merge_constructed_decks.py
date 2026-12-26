"""Which distinct, legal decks did a past constructed format's events produce? Merge fetched decklists into one set.

Reads the MTGTop8 and MTGGoldfish fetches (tools/fetch_mtgtop8_decks.py, tools/fetch_mtggoldfish_decks.py), parses
each list into main deck and sideboard, checks every card against the format as FORGE defines it (its archived format
file names the sets; the sets' edition files name the cards), and drops the copies one deck has across the two sites.

*** A DUPLICATE IS THE SAME PLAYER WITH THE SAME 75 WITHIN A FEW DAYS. *** The two sites name and date events
differently (an SCG Open can be filed on its Saturday on one and its Sunday on the other), so the key cannot be the
event. A player who ran the identical 75 at two events weeks apart is two observations, and stays two.

Writes decks.tsv (one row per distinct deck, with every source it came from) and dck/<id>.dck in Forge's deck format,
and prints the cards that matched nothing, which a name map must fix before any of those decks is used.

    .venv\\Scripts\\python.exe -m tools.merge_constructed_decks --root data/constructed/std_frf_2015 \\
        --format-file "C:/Users/Nadav/Documents/Forge-2.0.14/res/formats/Archived/Standard/2015-01-23.txt"
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.forge_paths import editions_dir  # noqa: E402

BASICS = {"plains", "island", "swamp", "mountain", "forest"}
SAME_DECK_DAYS = 3


def norm(name: str) -> str:
    """A card name as a comparison key: accents folded (Æther / Aether), case and spacing ignored, and a split card's
    halves joined one way (sites write "Turn/Burn", Forge "Turn // Burn")."""
    s = unicodedata.normalize("NFKD", name.replace("Æ", "Ae").replace("æ", "ae"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s*/+\s*", " // ", s)
    return " ".join(s.lower().replace("’", "'").split())


RARITY = {"C": "common", "U": "uncommon", "R": "rare", "M": "mythic"}


def format_rules(format_file: Path) -> tuple[set[str], set[str], bool]:
    """A Forge format file's copy rules: (restricted card names, banned card names, whether every legendary card is
    restricted). A format without those lines has none."""
    restricted, banned, legendary = set(), set(), False
    for line in format_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("Restricted:"):
            restricted = {x.strip() for x in line[11:].split(";") if x.strip()}
        elif line.startswith("Banned:"):
            banned = {x.strip() for x in line[7:].split(";") if x.strip()}
        elif line.startswith("RestrictedLegendary:"):
            legendary = line.split(":", 1)[1].strip().lower() == "true"
    return restricted, banned, legendary


def legal_cards(format_file: Path, rarity: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """norm(name) -> Forge's card name, over every set the format file lists; and the sets. A dict passed as `rarity`
    is filled with Forge's card name -> common / uncommon / rare / mythic (a reprint keeps the last printing read)."""
    sets = []
    for line in format_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("Sets:"):
            sets = [s.strip() for s in line[5:].split(",") if s.strip()]
    if not sets:
        raise SystemExit(f"{format_file}: no Sets: line")
    out, found = {}, set()
    for ed in editions_dir().glob("*.txt"):
        txt = ed.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^Code=(\w+)", txt, re.M)
        if not m or m.group(1) not in sets:
            continue
        found.add(m.group(1))
        body = txt.split("[cards]", 1)[-1].split("\n[", 1)[0]
        for line in body.splitlines():
            m = re.match(r"\s*\S+\s+([CURMSLT])\s+(.+?)(?:\s+@.*)?$", line)
            if m:
                out[norm(m.group(2))] = m.group(2).strip()
                if rarity is not None and m.group(1) in RARITY:
                    rarity[m.group(2).strip()] = RARITY[m.group(1)]
    missing = set(sets) - found
    if missing:
        raise SystemExit(f"no edition file for {sorted(missing)}")
    for b in BASICS:
        out.setdefault(b, b.title())
    return out, sets


def first_printed(include_loose: bool = False) -> dict[str, dt.date]:
    """norm(name) -> the date of the earliest Forge edition that prints the card (editions with a Date= line).
    *** PROMO AND ONLINE COLLECTIONS ARE A FALLBACK ONLY. *** Their one Date is the collection's start, years before
    most cards in it (Magic Online Promos is dated 2002 and holds 2019 cards), so a card's date comes from the other
    editions when any prints it. With include_loose every edition counts alike: the earliest date any printing claims
    (for a check that a card existed by a date, where a promo-only early printing such as Mana Crypt's must count)."""
    loose = set() if include_loose else {"Promo", "Online", "Funny", "Collector_Edition"}
    out: dict[str, dt.date] = {}
    fallback: dict[str, dt.date] = {}
    for ed in editions_dir().glob("*.txt"):
        txt = ed.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^Date=(\d{4}-\d{2}-\d{2})", txt, re.M)
        if not m:
            continue
        d = dt.date.fromisoformat(m.group(1))
        t = re.search(r"^Type=(\w+)", txt, re.M)
        into = fallback if t and t.group(1) in loose else out
        body = txt.split("[cards]", 1)[-1].split("\n[", 1)[0]
        for line in body.splitlines():
            mm = re.match(r"\s*\S+\s+([CURMSLT])\s+(.+?)(?:\s+@.*)?$", line)
            if mm:
                k = norm(mm.group(2))
                if k not in into or d < into[k]:
                    into[k] = d
    for k, d in fallback.items():
        out.setdefault(k, d)
    return out


def parse_list(txt: str, side_marker: str) -> tuple[Counter, Counter]:
    """(main, sideboard) card counts from a plain-text list. MTGTop8 separates them with a `Sideboard` line,
    MTGGoldfish with a blank line."""
    main, side, cur = Counter(), Counter(), None
    cur = main
    for raw in txt.splitlines():
        line = raw.strip()
        if side_marker == "blank" and not line and sum(main.values()):
            cur = side
            continue
        if side_marker == "word" and line.lower().startswith("sideboard"):
            cur = side
            continue
        m = re.match(r"(\d+)\s+(.+)$", line)
        if m:
            cur[m.group(2).strip()] += int(m.group(1))
    return main, side


def to_date(s: str) -> dt.date:
    if re.match(r"\d{4}-\d\d-\d\d$", s):
        return dt.date.fromisoformat(s)
    d, m, y = s.split("/")
    return dt.date(2000 + int(y) if len(y) == 2 else int(y), int(m), int(d))


def load_source(root: Path, name: str, kind: str | None = None) -> list[dict]:
    """The decks of one fetch directory root/name; `kind` (mtgtop8 / mtggoldfish) says which fetcher wrote it when
    the directory is not named after it."""
    src = root / name
    if not (src / "index.tsv").exists():
        return []
    name = kind or name
    out = []
    for r in csv.DictReader((src / "index.tsv").open(encoding="utf-8"), delimiter="\t"):
        p = src / "decks" / f"{r['deck_id']}.txt"
        if not p.exists():
            continue
        # Line endings as the file holds them, normalised here: a CRLF download once saved in text mode reads back
        # with a blank line after every card, and the blank line is MTGGoldfish's sideboard separator.
        raw = re.sub(r"\r+\n|\r", "\n", p.read_bytes().decode("utf-8", errors="replace"))
        main, side = parse_list(raw,
                                "word" if name == "mtgtop8" else "blank")
        if name == "mtgtop8":
            ev, place, level = r["event"], r["rank"], r["level"]
        else:
            ev, place, level = r["tournament"], r["place"], ""
        out.append(dict(source=name, sid=r["deck_id"], date=to_date(r["date"]), event=ev, place=place, level=level,
                        archetype=r["deck_name"], player=r["player"], main=main, side=side))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="holds mtgtop8/ and mtggoldfish/ fetches")
    ap.add_argument("--format-file", type=Path, required=True, help="Forge's format file for the format")
    a = ap.parse_args()
    legal, sets = legal_cards(a.format_file)
    print(f"format {a.format_file.stem}: sets {', '.join(sets)}; {len(legal)} legal card names", flush=True)

    decks = load_source(a.root, "mtggoldfish") + load_source(a.root, "mtgtop8")   # Goldfish first: deeper events
    unknown = Counter()
    merged: list[dict] = []
    by_key: dict[tuple, list[int]] = {}
    for d in decks:
        cards = {}
        bad = []
        for part in ("main", "side"):
            c = Counter()
            for n, q in d[part].items():
                k = norm(n)
                if k not in legal:
                    bad.append(n)
                    unknown[n] += q
                c[legal.get(k, n)] += q
            cards[part] = c
        d["main"], d["side"] = cards["main"], cards["side"]
        d["illegal"] = sorted(set(bad))
        key = (norm(d["player"]), tuple(sorted(d["main"].items())), tuple(sorted(d["side"].items())))
        hit = next((i for i in by_key.get(key, []) if abs((merged[i]["date"] - d["date"]).days) <= SAME_DECK_DAYS), None)
        if hit is not None:
            merged[hit]["sources"].append(f"{d['source']}:{d['sid']}")
            merged[hit].setdefault("alt_archetypes", set()).add(d["archetype"])
            continue
        d["sources"] = [f"{d['source']}:{d['sid']}"]
        by_key.setdefault(key, []).append(len(merged))
        merged.append(d)

    out_dir = a.root / "dck"
    out_dir.mkdir(exist_ok=True)
    with (a.root / "decks.tsv").open("w", encoding="utf-8") as f:
        f.write("id\tdate\tevent\tplace\tlevel\tarchetype\tother_names\tplayer\tmain\tside\tillegal\tsources\n")
        for i, d in enumerate(sorted(merged, key=lambda x: (x["date"], x["event"], x["place"])), 1):
            did = f"d{i:04d}"
            f.write(f"{did}\t{d['date']}\t{d['event']}\t{d['place']}\t{d['level']}\t{d['archetype']}\t"
                    f"{'|'.join(sorted(d.get('alt_archetypes', set()) - {d['archetype']}))}\t{d['player']}\t"
                    f"{sum(d['main'].values())}\t{sum(d['side'].values())}\t{'|'.join(d['illegal'])}\t"
                    f"{' '.join(d['sources'])}\n")
            lines = [f"[metadata]", f"Name={did} {d['archetype']} ({d['player']}, {d['event']}, {d['date']})",
                     "[Main]"] + [f"{q} {n}" for n, q in sorted(d["main"].items())] + \
                    ["[Sideboard]"] + [f"{q} {n}" for n, q in sorted(d["side"].items())]
            (out_dir / f"{did}.dck").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad = sum(1 for d in merged if d["illegal"])
    print(f"{len(decks)} fetched lists -> {len(merged)} distinct decks ({len(decks) - len(merged)} cross-site copies); "
          f"{n_bad} hold a card outside the format", flush=True)
    for n, q in unknown.most_common(40):
        print(f"  unmatched: {q:4d}  {n}", flush=True)
    short = [d for d in merged if sum(d["main"].values()) < 60 or sum(d["side"].values()) > 15]
    print(f"{len(short)} decks with fewer than 60 main or more than 15 sideboard cards", flush=True)


if __name__ == "__main__":
    sys.exit(main())
