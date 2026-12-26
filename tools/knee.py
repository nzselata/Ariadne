"""Where does adding a worker stop paying? Marginal throughput from a bench_parallel sweep.

The sweep's own table gives aggregate and per-worker rates; this adds the derivative, because a
knee is a statement about the MARGINAL worker and neither column shows it directly. Aggregate can
still be climbing while the last four workers together bought less than the first one did.

Reads the per-arm logs rather than the sweep's stdout, so it can be re-run after the fact.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

LOGS = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\Nadav\Documents\Magic AI\logs")

rate_re = re.compile(r"([\d.]+) games/s single-threaded")
done_re = re.compile(r"^(\d+)/(\d+) games completed", re.M)

arms: dict[int, list[float]] = defaultdict(list)
short: dict[int, list[str]] = defaultdict(list)
for f in sorted(LOGS.glob("par*_*.log")):
    m = re.match(r"par(\d+)_(\d+)", f.stem)
    if not m:
        continue
    n = int(m.group(1))
    txt = f.read_text(encoding="utf-8", errors="replace")
    r = rate_re.search(txt)
    d = done_re.search(txt)
    if not r:
        short[n].append(f"{f.stem}: no rate line (crashed or still running)")
        continue
    if d and d.group(1) != d.group(2):
        # A worker that quietly played fewer games inflates nothing but invalidates the arm's
        # count -- an OOM kills a shard silently, so this is checked rather than assumed.
        short[n].append(f"{f.stem}: {d.group(1)}/{d.group(2)} games")
    arms[n].append(float(r.group(1)))

if not arms:
    print(f"no par*_*.log under {LOGS}")
    raise SystemExit(1)

print(f"{'N':>3}  {'workers':>7}  {'aggregate':>9}  {'per-wkr':>7}  {'eff':>5}  "
      f"{'marginal':>8}  {'marg/1st':>8}")
prev_n = prev_agg = None
base = None
for n in sorted(arms):
    rates = arms[n]
    agg = sum(rates)
    per = agg / len(rates)
    if base is None:
        base = per
    marg = "" if prev_agg is None else f"{(agg - prev_agg) / (n - prev_n):8.3f}"
    mfrac = "" if prev_agg is None else f"{(agg - prev_agg) / (n - prev_n) / base:8.2f}"
    print(f"{n:>3}  {len(rates):>7}  {agg:>9.2f}  {per:>7.3f}  {per / base:>5.2f}  {marg}  {mfrac}")
    prev_n, prev_agg = n, agg

for n in sorted(short):
    for s in short[n]:
        print(f"  SHORT ARM N={n}: {s}")

print("\nmarg/1st is the marginal worker's throughput as a fraction of a solo worker's.")
print("The knee is where it falls through ~0.5: past that a worker costs a core and returns half.")
