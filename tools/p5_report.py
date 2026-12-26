"""How is the six-set draft loop doing, per set, 1v7 and 7v1 broken out?

The morning readout for the M10-M15 run. Reads the per-set eval logs
(logs/p4_eval_g<NNN>_<SET>.log) that phase4_loop writes, plus the journal for
timing and per-set draft stats.

*** NEVER POOLS THE SETS. *** A pooled number across six formats hides the set
that is failing, which is the entire reason the loop evaluates them separately
(standing order, the user, 2026-09-17). 1v7 and 7v1 are likewise kept apart:
they answer different questions -- 1v7 is "our pilot against a table of Forge",
7v1 is "one Forge seat against a table of us" -- and averaging them is
meaningless.

The eval block in phase4_loop runs AFTER the journal line is written, so
rec["eval"] never reaches the journal. These logs are the record.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
# "1v7 @T0   agent 0.4944 +- 0.0227   forge 0.5056   diff -0.0112   [0 of 896 games ...]"
LINE = re.compile(
    r"^(?P<arm>1v7|7v1)\s+@T(?P<temp>\S+)\s+agent\s+(?P<agent>[-\d.]+)\s*\+-\s*(?P<se>[-\d.]+)"
    r"\s+forge\s+(?P<forge>[-\d.]+)\s+diff\s+(?P<diff>[-+\d.]+)"
)
CAP = re.compile(r"\[(\d+) of (\d+) games")


def read_evals(logdir: Path) -> dict:
    """gen -> set -> arm -> row. Only the per-set logs; the retired M10-only run
    wrote logs/p4_eval_g###.log with no set suffix and is deliberately skipped."""
    out: dict[int, dict[str, dict[str, dict]]] = {}
    for f in sorted(logdir.glob("p4_eval_g*_*.log")):
        m = re.match(r"p4_eval_g(\d+)_([A-Za-z0-9]+)\.log$", f.name)
        if not m:
            continue
        gen, st = int(m.group(1)), m.group(2).upper()
        for ln in f.read_text(errors="replace").splitlines():
            g = LINE.match(ln.strip())
            if not g:
                continue
            row = {k: float(g.group(k)) for k in ("agent", "se", "forge", "diff")}
            row["temp"] = g.group("temp")
            c = CAP.search(ln)
            if c:
                row["capped"], row["games"] = int(c.group(1)), int(c.group(2))
            out.setdefault(gen, {}).setdefault(st, {})[g.group("arm")] = row
    return out


def read_journal(work: Path) -> dict:
    j = work / "journal.jsonl"
    recs = {}
    if j.exists():
        for ln in j.read_text(errors="replace").splitlines():
            try:
                r = json.loads(ln)
            except Exception:
                continue
            r = r.get("p4", r)
            if "gen" in r:
                recs[int(r["gen"])] = r
    return recs


def fmt_arm(row: dict | None, gate: str) -> str:
    """One cell. Marks the gate: 1v7 wants agent > 0.5, 7v1 wants forge < 0.5."""
    if not row:
        return "      --      "
    a, se = row["agent"], row["se"]
    z = (a - 0.5) / se if se > 0 else 0.0
    if gate == "1v7":
        ok = "+" if z > 2 else ("-" if z < -2 else " ")
    else:  # 7v1: the agent share is the table's; a LONE forge seat under 0.5 is the pass
        ok = "+" if z > 2 else ("-" if z < -2 else " ")
    return f"{a:.4f}+-{se:.4f}{ok}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "az" / "p5")
    ap.add_argument("--logs", type=Path, default=ROOT / "logs")
    ap.add_argument("--sets", default=",".join(SETS))
    args = ap.parse_args()
    sets = [s.strip().upper() for s in args.sets.split(",") if s.strip()]

    ev = read_evals(args.logs)
    recs = read_journal(args.work)

    print(f"=== {args.work} : {len(recs)} generations journalled, "
          f"{len(ev)} evaluated ===")
    if not ev:
        print("no per-set eval logs yet (first eval lands at the end of gen "
              "eval_every-1)")
    for arm in ("1v7", "7v1"):
        print()
        print(f"--- {arm} "
              + ("(our pilot vs a table of Forge; agent share > 0.5 is the gate)"
                 if arm == "1v7" else
                 "(one Forge seat vs a table of us; agent share > 0.5 is the gate)"))
        print("gen  " + "".join(f"{s:>18}" for s in sets))
        for gen in sorted(ev):
            cells = "".join(f"{fmt_arm(ev[gen].get(s, {}).get(arm), arm):>18}"
                            for s in sets)
            print(f"{gen:<5}" + cells)

    # Per-set draft stats from the journal -- what the drafter/builder did, not who won.
    if recs:
        print()
        print("--- draft/build per set (last journalled generation)")
        g = max(recs)
        r = recs[g]
        dp = r.get("draftplay", {})
        if isinstance(dp, dict) and dp:
            print(f"gen {g}:")
            for s in sets:
                d = dp.get(s)
                if isinstance(d, dict):
                    print(f"  {s}  {d.get('seconds', 0):7.1f} s  "
                          f"deviations {d.get('deviations', 0):>3}  "
                          f"informative {d.get('informative', 0):>4}  "
                          f"replays {d.get('replays', 0):>4}")
        secs = r.get("seconds")
        if secs:
            print(f"  generation wall {secs/60:.1f} min")


if __name__ == "__main__":
    main()
