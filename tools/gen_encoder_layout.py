"""What exactly does the encoder produce, slot by slot, and what is its layout hash?

The layout itself lives in `mtg_az/layout.py` (the library needs it too, to stamp and refuse
checkpoints); this is the human-facing view and the on-disk spec the Java port is written against.

The input to three things that cannot start without it: the Java encoder port, the `layout_hash`
that is refused at load, and any review of either.

*** GENERATED FROM `mtg_az.encoding`, NEVER HAND-WRITTEN. ***
A hand-maintained spec is a THIRD implementation of the layout, free to drift from the Python it
describes and the Java it specifies -- which is precisely the failure this exists to prevent. Every
name and width here is read out of the module at run time, so the spec cannot disagree with the
code; `encoding.py`'s own asserts (SCALAR_SLOT_NAMES vs SCALAR_DIM, CARD_FEAT_SLOT_NAMES vs
CARD_FEAT_DIM, keywords starting at KEYWORD_SLOT_START) make the code unable to disagree with itself.

THE HASH COVERS MEANING, NOT FORMATTING. It is taken over the ordered slot names and the structural
widths, so renaming a slot or inserting one changes it, while reordering this file's JSON keys or
reflowing a comment does not. That is the property that makes it safe to refuse a load on: a hash
that changes for cosmetic reasons gets disabled the first time it cries wolf.

    .venv\\Scripts\\python.exe -m tools.gen_encoder_layout            # print the table
    .venv\\Scripts\\python.exe -m tools.gen_encoder_layout --write    # write data/encoder_layout.json
    .venv\\Scripts\\python.exe -m tools.gen_encoder_layout --check    # fail if the file is stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az import encoding as E  # noqa: E402
from mtg_az.layout import build, layout_hash, spec_text  # noqa: E402

OUT = ROOT / "data" / "encoder_layout.json"


def table(layout: dict) -> str:
    rows = ["scalars (%d):" % layout["scalars"]["dim"]]
    for i, n in enumerate(layout["scalars"]["slots"]):
        mark = "  <- base prefix ends" if i == layout["scalars"]["base_prefix"] - 1 else ""
        rows.append(f"  {i:3d}  {n}{mark}")
    rows.append("")
    rows.append("card features (%d):" % layout["card_features"]["dim"])
    flags = set(layout["card_features"]["packed"]["flag_slots"])
    for i, n in enumerate(layout["card_features"]["slots"]):
        kind = "flag " if i in flags else "quant"
        rows.append(f"  {i:3d}  {kind}  {n}")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write data/encoder_layout.json")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the written file is missing or stale (for CI / the guard suite)")
    args = ap.parse_args()

    layout = build()
    h = layout_hash(layout)
    layout["layout_hash"] = h

    if args.check:
        if not OUT.exists():
            print(f"MISSING: {OUT} -- run with --write", file=sys.stderr)
            sys.exit(1)
        txt = OUT.with_suffix(".txt")
        if not txt.exists() or txt.read_text(encoding="utf-8") != spec_text(layout):
            print(f"STALE: {txt} does not match the running encoder -- regenerate with --write",
                  file=sys.stderr)
            sys.exit(1)
        on_disk = json.loads(OUT.read_text(encoding="utf-8"))
        if on_disk.get("layout_hash") != h:
            print(f"STALE: {OUT} has layout_hash {on_disk.get('layout_hash')}, encoding.py now "
                  f"produces {h}. The encoder layout moved; regenerate with --write and treat every "
                  f"checkpoint and corpus built against the old hash as unreadable.", file=sys.stderr)
            sys.exit(1)
        print(f"up to date: layout_hash {h}")
        return

    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(layout, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # The Java contract, as TEXT rather than JSON -- see mtg_az.layout.spec_text. Written with
        # an explicit "\n" so the file is byte-identical on Windows and Linux; Java compares it line
        # for line, and a stray \r would fail every comparison for no reason.
        txt = OUT.with_suffix(".txt")
        with open(txt, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(spec_text(layout))
        print(f"wrote {OUT}\n      {txt}  layout_hash {h}")
        return

    print(table(layout))
    print(f"\nlayout_hash {h}")


if __name__ == "__main__":
    main()
