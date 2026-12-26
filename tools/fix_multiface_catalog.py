"""Repair multi-face cards in data/catalog.json -- they currently have NO oracle text at all.

THE BUG
-------
878 catalog cards are multi-face (DFC / split / adventure / flip / MDFC). **875 of them carry no
oracle text whatsoever** -- their `segment` is just the joined type lines, e.g.

    Aberrant Researcher // Perfected Form
        'Creature - Human Insect // Creature - Insect Horror'
    Accident-Prone Apprentice // Amphibian Accident
        '{1}{R} // {1}{U} | Creature - Otter Wizard // Instant - Adventure | 1/1'

so `oracle_text_only` returns "" and every one of them embeds as the VANILLA token. The text encoder
has never seen what a single DFC, split card, or adventure does. That silently made Brazen Borrower
and a French vanilla bear the same card.

THE SOURCE
----------
`data/oracle-cards.json` (Scryfall) covers every one with per-face `mana_cost` / `type_line` /
`oracle_text` / `power` / `toughness`, plus a `layout` that classifies the card.

DETECTION: use Scryfall's `layout` + `card_faces`, NOT "name contains //". `SP//dr, Piloted by Peni`
has // in its name and is an ordinary single-faced card; keying on the name would corrupt it.

OUTPUT: the segment is rewritten in the EXISTING pipe format with the text field filled in --
    '{cost1} // {cost2} | Type1 // Type2 | Text1 // Text2 | P/T'
which `oracle_text_only` already parses correctly (`_MANA_ONLY` accepts `//`, so the cost field is
skipped and the P/T tail is stripped as usual). No parser change needed. A `layout` key and the
per-face breakdown are also stored so card_features can build second-face columns.

    .venv\\Scripts\\python.exe -m tools.fix_multiface_catalog --write
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_embed.parse import oracle_text_only  # noqa: E402

# Both faces are available from HAND, so the card is effectively two spells / a flexible slot.
# Aftermath is carved out of `split` below: its second half is castable only from the graveyard.
FROM_HAND = {"adventure", "split", "modal_dfc"}
# Back face is reached some other way -- one spell from hand, not two.
#   transform/flip: the back face is never cast, it is turned up in play
#   meld:           assembled on the battlefield
#   prepare:        *** NOT like adventure. *** "This creature enters prepared. (While it's
#                   prepared, you may cast a copy of its spell.)" -- you cast the CREATURE from
#                   hand and the spell half only becomes available once the permanent is in play
#                   and prepared. Adventure is the reverse: the spell half is cast from hand FIRST.
NOT_FROM_HAND = {"transform", "flip", "meld", "prepare"}


def face_fields(f: dict) -> dict:
    pt = ""
    if f.get("power") is not None and f.get("toughness") is not None:
        pt = f"{f['power']}/{f['toughness']}"
    return {"cost": (f.get("mana_cost") or "").strip(),
            "type": (f.get("type_line") or "").strip(),
            "text": (f.get("oracle_text") or "").replace("\n", " ").strip(),
            "pt": pt}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--scryfall", type=Path, default=ROOT / "data/oracle-cards.json")
    ap.add_argument("--write", action="store_true", help="apply (otherwise dry-run)")
    args = ap.parse_args()

    catalog = json.load(args.catalog.open(encoding="utf-8"))
    scry = {c["name"]: c for c in json.load(args.scryfall.open(encoding="utf-8"))}

    lay = collections.Counter()
    fixed, already, unmatched = 0, 0, []
    for c in catalog:
        name = c.get("name", "")
        s = scry.get(name)
        # multi-face is decided by Scryfall, never by "//" in the name
        faces = (s or {}).get("card_faces") or []
        if not s or len(faces) < 2:
            if "//" in name and (not s or len(faces) < 2):
                unmatched.append(name)
            continue
        layout = s.get("layout", "")
        lay[layout] += 1
        ff = [face_fields(f) for f in faces[:2]]
        aftermath = any("Aftermath" in f["text"] for f in ff)

        costs = " // ".join(f["cost"] for f in ff if f["cost"])
        types = " // ".join(f["type"] for f in ff if f["type"])
        texts = " // ".join(f["text"] for f in ff if f["text"])
        pt = next((f["pt"] for f in ff if f["pt"]), "")
        seg = " | ".join(p for p in (costs, types, texts, pt) if p)

        if oracle_text_only(c.get("segment", "")).strip():
            already += 1
        c["segment"] = seg
        c["layout"] = layout
        c["faces"] = ff
        c["from_hand_both"] = bool(layout in FROM_HAND and not aftermath)
        c["back_not_from_hand"] = bool(layout in NOT_FROM_HAND or aftermath)
        fixed += 1

    print(f"catalog {len(catalog)} | multi-face rewritten {fixed} | already had text {already}")
    print(f"  unmatched '//' names (left alone): {len(unmatched)} {unmatched[:4]}")
    print("  layouts: " + ", ".join(f"{k} {v}" for k, v in lay.most_common()))
    a = sum(1 for c in catalog if c.get("from_hand_both"))
    b = sum(1 for c in catalog if c.get("back_not_from_hand"))
    print(f"  flag A (both faces from hand): {a}   flag B (back face not from hand): {b}")

    def safe(s: str) -> str:
        # the Windows console is cp1252; card text contains pi, em-dashes, accented names
        return s.encode("ascii", "replace").decode("ascii")

    print("\n  examples after rewrite (one per layout):")
    shown: set[str] = set()
    for c in catalog:
        L = c.get("layout")
        if L and L not in shown and c.get("faces"):
            shown.add(L)
            print(f"    [{L:<10}] {safe(c['name'])[:46]}")
            print(f"       {safe(oracle_text_only(c['segment'])[:108])!r}")

    if args.write:
        bak = args.catalog.with_suffix(".json.bak")
        if not bak.exists():
            shutil.copy2(args.catalog, bak)
            print(f"\nbacked up -> {bak}")
        with args.catalog.open("w", encoding="utf-8") as f:
            json.dump(catalog, f, ensure_ascii=False)
        print(f"wrote {args.catalog}")
    else:
        print("\n(dry run -- pass --write to apply)")


if __name__ == "__main__":
    main()
