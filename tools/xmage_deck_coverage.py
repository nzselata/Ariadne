"""Which decks of a Forge deck list can XMage play card for card, and which cards does XMage lack?

Builds on: tools/focus_wwd.dck_names (a .dck's main-deck names) over a deck list as tools/limited_decklist writes it;
nothing in tools/ reads XMage (searched the docstring index for xmage, coverage, card support).

Step 1 of the calibration design (docs/design_calibration_2026-12-09.md): a deck with any card XMage does not implement is
dropped from BOTH engines' runs, so both play the identical deck set. XMage's card list is read from its source, every
`SetCardInfo("Name", ...)` in Mage.Sets/src/mage/sets/*.java: a card any set prints is a card XMage can play (the class it
names is the implementation). A split/double-faced name is also matched on its front face ("A // B" -> "A"), as XMage
names cards by the face it shows.

Writes <out>/coverage.tsv (deck, missing count, missing names) one line per deck as it is checked, and <out>/keep.txt (the
deck files every card of which XMage has). Prints the missing cards with how many decks each drops.

    .venv/Scripts/python.exe -m tools.xmage_deck_coverage --decklist data/az/limited/p4_g053/decklist.txt \
        --xmage C:/Users/nadav/Documents/xmage_spike/mage --out data/az/calibration/coverage
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.focus_wwd import dck_names   # noqa: E402

CARD_INFO = re.compile(r'SetCardInfo\("((?:[^"\\]|\\.)*)"')


def xmage_names(xmage: Path) -> set[str]:
    out: set[str] = set()
    sets = sorted((xmage / "Mage.Sets" / "src" / "mage" / "sets").glob("*.java"))
    if not sets:
        raise SystemExit(f"no XMage set classes under {xmage}/Mage.Sets/src/mage/sets")
    for p in sets:
        for m in CARD_INFO.finditer(p.read_text(encoding="utf-8", errors="replace")):
            out.add(m.group(1).replace('\\"', '"'))
    return out


def deck_paths(decklist: Path) -> list[Path]:
    """The .dck lines of a deck list, resolved under the repo when written with the junction's old spelling."""
    out = []
    for line in decklist.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("pair"):
            continue
        # the space-free spelling first: "Magic AI" is a junction to the same folder, and a path with a space splits
        # JVM argument lists
        p = Path(s.replace("Magic AI", "MagicAI"))
        if not p.exists():
            p = Path(s)
        if not p.exists():
            raise SystemExit(f"{decklist}: deck file not found: {s}")
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decklist", type=Path, required=True)
    ap.add_argument("--xmage", type=Path, required=True, help="the XMage source checkout (holds Mage.Sets)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(f"resolved: decklist={a.decklist.resolve()} xmage={a.xmage.resolve()} out={a.out.resolve()}", flush=True)

    have = xmage_names(a.xmage)
    print(f"XMage implements {len(have)} card names", flush=True)
    decks = deck_paths(a.decklist)
    a.out.mkdir(parents=True, exist_ok=True)
    missing_decks: Counter = Counter()
    keep = []
    with (a.out / "coverage.tsv").open("w", encoding="utf-8") as f:
        f.write("deck\tmissing\tmissing_names\n")
        for d in decks:
            miss = sorted(n for n in dck_names(d) if n not in have and n.split(" // ")[0] not in have)
            f.write(f"{d.name}\t{len(miss)}\t{'|'.join(miss)}\n")
            f.flush()
            for n in miss:
                missing_decks[n] += 1
            if not miss:
                keep.append(d)
    (a.out / "keep.txt").write_text("".join(f"{p}\n" for p in keep), encoding="utf-8")
    print(f"{len(decks)} decks: {len(keep)} fully supported, {len(decks) - len(keep)} dropped", flush=True)
    for n, k in missing_decks.most_common():
        print(f"  missing in XMage: {n}  (in {k} decks)", flush=True)


if __name__ == "__main__":
    main()
