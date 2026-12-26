"""Which pilot is this, and which came first? One global pilot number, in the order pilots were made.

Generation numbers restart in every run (`rnad_loop --run X` counts from gen000), so they cannot be compared across
runs: a run's gen006 can be newer than another's gen085. Every exported gameplay net instead gets a PILOT NUMBER, one
counter for the whole repo, assigned when the net is first registered and never reused: a higher number is always a
later pilot, across runs and across branches started from the same parent.

The registry is `checkpoints/pilots.tsv`, appended one complete row at a time (header first, flushed per row), keyed by
the sha256 of the exported `.bin`: copies of one net (an archive bundle, a re-installed gen000_init) are the same pilot,
and registering a known net returns its number. `parent` is the pilot it was trained from (the previous generation, or
for generation 0 the net it was initialised from), blank when no registered net matches.

    .venv/Scripts/python.exe -m tools.pilot_registry show
    .venv/Scripts/python.exe -m tools.pilot_registry id checkpoints/p6edge/gen006.bin
    .venv/Scripts/python.exe -m tools.pilot_registry backfill        # register every pilot already on disk
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "checkpoints" / "pilots.tsv"
HEADER = ["pilot", "run", "gen", "file", "parent", "sha256", "created"]

# *** A NEW PILOT STARTS FROM THE CLOSEST SERVED PILOT. *** Limited runs from the served limited pilot, constructed runs
# from the 4-format constructed pilot; a loop's --init default reads this table, so serving a new pilot is one edit
# here. Both must be on the current encoder layout (rnad_loop refuses an init that is not).
SERVED = {
    "limited": ROOT / "checkpoints" / "an46d_pilot_f70" / "gen027_cf74.pt",
    "constructed": ROOT / "checkpoints" / "multi4" / "gen050_full.f70.pt",
}


def served_pilot(decks: str | Path) -> Path:
    """The served pilot a run on these decks starts from: limited for a deck list under data/az/limited, else
    constructed."""
    return SERVED["limited" if "limited" in Path(decks).parts else "constructed"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(registry: Path = REGISTRY) -> list[dict]:
    if not registry.exists():
        return []
    lines = registry.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].split("\t") != HEADER:
        raise SystemExit("%s: not a pilot registry (header %r)" % (registry, lines[:1]))
    # a partial last line (a writer killed mid-row) is skipped, not fatal
    return [dict(zip(HEADER, ln.split("\t"))) for ln in lines[1:] if len(ln.split("\t")) == len(HEADER)]


def lookup(path: Path, registry: Path = REGISTRY) -> int | None:
    """The pilot number of the net in `path` (any copy of it), or None if it was never registered."""
    s = sha256(Path(path))
    for r in rows(registry):
        if r["sha256"] == s:
            return int(r["pilot"])
    return None


def register(path: Path, run: str, gen: str, parent: Path | int | None = None, created: float | None = None,
             registry: Path = REGISTRY) -> int:
    """The pilot number of `path`, registering it with the next number if this net is new.

    `parent`: the parent's number, or a path to the parent's .bin (looked up by content). `created`: the time to record,
    default now (backfill passes the file's own time)."""
    path = Path(path)
    s = sha256(path)
    known = rows(registry)
    for r in known:
        if r["sha256"] == s:
            return int(r["pilot"])
    # the command line hands the parent over as text: a bare number is the parent's pilot number, anything else a path
    if isinstance(parent, str) and parent.isdigit():
        parent = int(parent)
    if isinstance(parent, Path) or isinstance(parent, str):
        parent = lookup(Path(parent), registry) if Path(parent).exists() else None
    num = max((int(r["pilot"]) for r in known), default=0) + 1
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        rel = path.resolve()
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(created if created is not None else time.time()))
    registry.parent.mkdir(parents=True, exist_ok=True)
    new = not registry.exists()
    with open(registry, "a", encoding="utf-8", newline="\n") as f:
        if new:
            f.write("\t".join(HEADER) + "\n")
        f.write("\t".join([str(num), run, str(gen), str(rel).replace("\\", "/"), "" if parent is None else str(parent),
                           s, stamp]) + "\n")
        f.flush()
    return num


def label(path: Path, registry: Path = REGISTRY) -> str:
    """'pilot N (run gGEN, date)' for reports, or the file name if unregistered."""
    s = sha256(Path(path))
    for r in rows(registry):
        if r["sha256"] == s:
            return "pilot %s (%s g%s, %s)" % (r["pilot"], r["run"], r["gen"], r["created"][5:10])
    return "%s (unregistered)" % Path(path).name


def backfill(registry: Path = REGISTRY) -> None:
    """Register every exported pilot on disk, oldest first: checkpoints/<run>/genNNN.bin and gen000_init.bin, and the
    archive bundles' pilot/*.bin. A run's gen000_init is placed just before its gen000 (a resumed run re-installs it,
    which rewrites its mtime); copies of a registered net keep its number."""
    found = []
    for b in sorted((ROOT / "checkpoints").glob("*/gen[0-9][0-9][0-9].bin")):
        found.append((b.stat().st_mtime, b, b.parent.name, str(int(b.stem[3:]))))
    for b in sorted((ROOT / "checkpoints").glob("*/gen000_init.bin")):
        g0 = b.parent / "gen000.bin"
        t = g0.stat().st_mtime - 1 if g0.exists() else b.stat().st_mtime
        found.append((t, b, b.parent.name, "init"))
    for b in sorted((ROOT / "data" / "az").glob("*/archive/*/pilot/gen[0-9][0-9][0-9].bin")):
        # a bundle's pilot is a copy: name it by the run that trained it, from the bundle's recorded config
        run = b.parents[3].name + "-pilot"
        cfg = b.parent / "pilot_config.json"
        if cfg.exists():
            w = json.loads(cfg.read_text(encoding="utf-8")).get("paths", {}).get("weights")
            if w:
                run = Path(w.replace("\\", "/")).parent.name
        found.append((b.stat().st_mtime, b, run, str(int(b.stem[3:]))))
    found.sort(key=lambda x: x[0])
    for t, b, run, gen in found:
        parent = None
        if gen == "init":
            pass
        elif gen == "0":
            parent = b.parent / "gen000_init.bin"
        else:
            parent = b.parent / ("gen%03d.bin" % (int(gen) - 1))
        n = register(b, run, gen, parent=parent if parent is not None and parent.exists() else None,
                     created=t, registry=registry)
        print("%4d  %s" % (n, b.relative_to(ROOT).as_posix()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show", help="the registry, oldest pilot first")
    p = sub.add_parser("id", help="a net's pilot number and label")
    p.add_argument("path", type=Path)
    p = sub.add_parser("register", help="register one exported net")
    p.add_argument("path", type=Path)
    p.add_argument("--run", required=True)
    p.add_argument("--gen", required=True)
    p.add_argument("--parent", type=Path, default=None)
    sub.add_parser("backfill", help="register every exported pilot already on disk, oldest first")
    a = ap.parse_args()
    if a.cmd == "show":
        for r in rows():
            print("%4s  %-22s g%-5s %s  parent %-4s  %s" % (r["pilot"], r["run"], r["gen"], r["created"],
                                                             r["parent"] or "-", r["file"]))
    elif a.cmd == "id":
        print(label(a.path))
    elif a.cmd == "register":
        print(register(a.path, a.run, a.gen, parent=a.parent))
    else:
        backfill()


if __name__ == "__main__":
    sys.exit(main())
