"""A batch died before it closed -- can its corpus still be read? Repairs .npy headers from rows.json.

CorpusWriter streams each finished game's bytes straight into the column files, but NpyColumn only patches
the .npy shape into the reserved header in `finish()`. So a run that is killed, times out, or crashes
leaves every column holding all of its data and declaring `shape: (0,)` -- unloadable, and indistinguishable
from empty. An 83-minute pair farm was thrown away that way on 2026-09-16.

CorpusWriter now writes `rows.json` beside the columns every 16 games, so the
true row count survives the run. This rewrites each column's header from it and truncates the file to
exactly that many rows, discarding a torn tail from the moment of the kill.

The result is a corpus one generation short of complete, not a corpus that is wrong: rows are appended per
GAME under a lock, so truncating at a game boundary leaves whole games only.

    .venv\\Scripts\\python.exe tools\\repair_corpus.py data\\az\\c_combatfarm_g000
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

HEADER = 128


def itemsize(descr: str) -> int:
    return int(descr.lstrip("<>|=").lstrip("iufb") or 1) if descr[-1].isdigit() else 1


def repair(d: Path, dry: bool) -> int:
    rows = json.loads((d / "rows.json").read_text())
    fixed = 0
    for name, n in sorted(rows.items()):
        p = d / f"{name}.npy"
        if not p.exists():
            print(f"  {name}: MISSING")
            continue
        head = p.open("rb").read(HEADER)
        dict_start = head.index(b"{")
        meta = ast.literal_eval(head[dict_start:].decode("latin1").strip().rstrip("\x20\n"))
        descr, shape = meta["descr"], meta["shape"]
        cols = shape[1] if len(shape) > 1 else 1
        want = HEADER + int(n) * cols * itemsize(descr)
        have = p.stat().st_size
        if shape[0] == n and have == want:
            continue
        s = f"(({n},))" if cols == 1 else f"(({n}, {cols}))"
        hdr = ("{'descr': '%s', 'fortran_order': False, 'shape': %s, }"
               % (descr, f"({n},)" if cols == 1 else f"({n}, {cols})"))
        pad = HEADER - 10 - len(hdr) - 1
        blob = (b"\x93NUMPY\x01\x00" + bytes([(HEADER - 10) & 0xFF, ((HEADER - 10) >> 8) & 0xFF])
                + hdr.encode("latin1") + b" " * pad + b"\n")
        assert len(blob) == HEADER, len(blob)
        print(f"  {name}: shape {shape[0]} -> {n}, {have:,} -> {want:,} bytes"
              + ("  (dry run)" if dry else ""))
        if not dry:
            with p.open("r+b") as f:
                f.write(blob)
                f.truncate(want)
        fixed += 1
    return fixed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path, nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for d in a.corpus:
        print(d)
        if not (d / "rows.json").exists():
            print("  no rows.json -- this corpus predates the sidecar, nothing to repair from")
            continue
        n = repair(d, a.dry_run)
        print(f"  {n} column(s) {'would be ' if a.dry_run else ''}repaired")


if __name__ == "__main__":
    main()
