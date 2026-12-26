"""What did every draft/build deviation the loop ever replayed actually do -- across generations, by card?

Each generation's `<gNNN>/<set>/deviations.tsv` is deleted with its generation dir (phase4_loop --keep-gens), so a
question like "does swapping in this card win?" could only ever see the last two generations. This appends every
generation's rows to ONE append-only file in the work dir, with the generation, the set and the cards' NAMES (the
slot indices mean nothing without the universe that numbered them):

    <work>/deviations_history.tsv
    gen  set  kind  pod  seat  pick  alt  greedy  alt_name  greedy_name  pairs  adv  adv_outcome

alt/greedy are what the deviations file holds: builder slots (spell, mana, splash), draft-universe cards (pick) or
land counts (land). adv_outcome is the replayed games' outcome difference, the label the builder trains on.
A (gen, set) already in the file is never appended twice, so it is safe to call on every generation and on every
restart. Rows are flushed as they are written.

    .venv\\Scripts\\python.exe -m tools.deviation_history --work data/az/p5r            (every generation dir present)
    .venv\\Scripts\\python.exe -m tools.deviation_history --work data/az/p5r --gen-dir data/az/p5r/g046
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HEADER = ["gen", "set", "kind", "pod", "seat", "pick", "alt", "greedy", "alt_name", "greedy_name", "pairs", "adv",
          "adv_outcome"]
NAMED_KINDS = {"spell", "mana", "splash", "twocolour", "pick", "pickwwd"}


def _names() -> dict:
    from tools.draft_state import load_universe
    uni = load_universe(ROOT / "data/az/draft_universe.bin", ROOT / "data/az/card_matrix.bin")
    return {st: list(u.names) for st, u in uni.items()}


def append_gen(work: Path, gen_dir: Path, names: dict | None = None) -> int:
    """Append one generation's deviations; returns the rows written (0 if already recorded or none exist)."""
    hist = Path(work) / "deviations_history.tsv"
    gen = Path(gen_dir).name
    done = set()
    if hist.exists():
        with hist.open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                done.add((r["gen"], r["set"]))
    # Per-SET files only: the draft step's shard dirs (s0, s1, ...) hold the combined file the per-set ones are split
    # from, so reading both would count every deviation twice, and a shard's slots belong to no single universe.
    files = sorted(p for p in Path(gen_dir).glob("*/deviations.tsv")
                   if not re.fullmatch(r"s\d+", p.parent.name) and (gen, p.parent.name) not in done)
    if not files:
        return 0
    names = names or _names()
    new = not hist.exists()
    n = 0
    with hist.open("a", encoding="utf-8", newline="") as out:
        if new:
            out.write("\t".join(HEADER) + "\n")
            out.flush()
        for p in files:
            st = p.parent.name
            nm = names.get(st, [])
            with p.open(encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    def name(i: str) -> str:
                        if r["kind"] not in NAMED_KINDS:
                            return ""
                        k = int(i)
                        return nm[k] if 0 <= k < len(nm) else f"?{k}"
                    row = [gen, st, r["kind"], r["pod"], r["seat"], r["pick"], r["alt"], r["greedy"],
                           name(r["alt"]), name(r["greedy"]), r["pairs"], r["adv"], r.get("adv_outcome", "")]
                    out.write("\t".join(row) + "\n")
                    out.flush()
                    n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--gen-dir", type=Path, action="append", default=None,
                    help="a generation dir to record (repeatable); default every gNNN dir in --work")
    a = ap.parse_args()
    dirs = a.gen_dir or sorted(p for p in a.work.glob("g[0-9][0-9][0-9]") if p.is_dir())
    names = _names()
    for d in dirs:
        print(f"{d.name}: {append_gen(a.work, d, names)} rows appended", flush=True)


if __name__ == "__main__":
    main()
