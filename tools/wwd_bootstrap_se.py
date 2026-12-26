"""How much does resampling games actually move a card's win-when-drawn? The SE, measured not assumed.

*** WHY THIS EXISTS. *** `build_card_residual` shrinks with
`keep = n/(n+half)`, which is the Bayes posterior mean under SE = 1/sqrt(n) -- a rule of thumb, not
a measurement. Tested against the data it can be too big: regressing resid^2 on 1/n can imply a
noise scale c below 1, i.e. SE = c/sqrt(n). If assuming c = 1 makes the noise EXCEED the observed
spread of residuals, the implied between-card tau is imaginary, which
collapses any marginal-likelihood fit to "it is all noise". That is an inference from the residual
table. This measures the thing directly instead: resample games, recompute wwd exactly as
`card_play_rates.scan_wwd` does, and look at how far the estimate moves.

The unit of resampling is the GAME, not the row: a draw log has one row per (game, seat) and the
seats of one game share an outcome, so resampling rows would break the pairing and understate the
noise.

Reports SE against sample size, and the implied c in SE = c/sqrt(n) -- which is the number
`build_card_residual --half` should be derived from (half = c^2/tau^2).

    .venv\\Scripts\\python.exe -m tools.wwd_bootstrap_se --work data/az/p5r --boots 200
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_rows(work: Path) -> list[tuple[str, str, int, tuple[str, ...]]]:
    """(game, deck, won, drawn cards) for every draw-log row under `work`."""
    out = []
    for p in sorted(work.glob("g*/M1*/s0/draw_log.tsv")):
        with p.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                try:
                    won = int(row["won"])
                except (KeyError, ValueError):
                    continue
                tag = f"{p.parent.parent.name}:{row.get('game','?')}"
                drawn = tuple({c for c in row.get("drawn", "").split(",") if c})
                out.append((tag, f"{p.parent.parent.name}:{row.get('deck','?')}", won, drawn))
    return out


def wwd_of(rows) -> tuple[dict[str, float], dict[str, int]]:
    """card -> mean(won - leave-one-out deck baseline), and its drawn count. VERBATIM scan_wwd."""
    deck_n, deck_w = defaultdict(int), defaultdict(float)
    for _g, deck, won, _d in rows:
        deck_n[deck] += 1
        deck_w[deck] += won
    tot, cnt = defaultdict(float), defaultdict(int)
    for _g, deck, won, drawn in rows:
        n = deck_n[deck]
        if n < 2:
            continue                       # a deck with one game IS its own baseline
        base = (deck_w[deck] - won) / (n - 1)
        delta = won - base
        for nm in drawn:
            tot[nm] += delta
            cnt[nm] += 1
    return {k: tot[k] / cnt[k] for k in cnt if cnt[k]}, dict(cnt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--min-drawn", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = load_rows(a.work)
    if not rows:
        raise SystemExit(f"no draw logs under {a.work}")
    by_game = defaultdict(list)
    for r in rows:
        by_game[r[0]].append(r)
    games = list(by_game)
    print(f"{len(rows):,} draw-log rows over {len(games):,} games", flush=True)

    point, cnt = wwd_of(rows)
    keep = [k for k, v in cnt.items() if v >= a.min_drawn]
    print(f"{len(keep):,} cards drawn >= {a.min_drawn} times", flush=True)

    rng = np.random.default_rng(a.seed)
    acc = defaultdict(list)
    for b in range(a.boots):
        pick = rng.integers(0, len(games), len(games))
        rs = []
        for i in pick:
            rs.extend(by_game[games[i]])
        w, _ = wwd_of(rs)
        for k in keep:
            if k in w:
                acc[k].append(w[k])
        if (b + 1) % 25 == 0:
            print(f"  bootstrap {b+1}/{a.boots}", flush=True)

    n = np.array([cnt[k] for k in keep], dtype=float)
    se = np.array([np.std(acc[k]) if len(acc[k]) > 5 else np.nan for k in keep])
    ok = np.isfinite(se) & (se > 0)
    n, se = n[ok], se[ok]
    # SE = c / sqrt(n)  ->  c = se * sqrt(n); report the spread, not just a point estimate
    c = se * np.sqrt(n)
    print(f"\n{'drawn-count bin':>18s} {'cards':>6s} {'median SE':>10s} {'1/sqrt(n)':>10s} {'implied c':>10s}")
    edges = [25, 50, 100, 200, 400, 800, 1600, 10 ** 9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (n >= lo) & (n < hi)
        if m.sum() < 5:
            continue
        label = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        print(f"{label:>18s} {m.sum():6d} {np.median(se[m]):10.4f} "
              f"{np.median(1/np.sqrt(n[m])):10.4f} {np.median(c[m]):10.3f}")
    print(f"\n  overall implied c (median): {np.median(c):.3f}"
          f"   -- the code assumes c = 1.000")
    print(f"  assumed SE / measured SE: {1/np.median(c):.2f}  (>1 = the code overstates the noise)")
    print(f"\n  half = c^2 / tau^2, so every --tau-* half scales by c^2 = {np.median(c)**2:.3f}"
          f"  (<1 = less shrinkage for every card)")


if __name__ == "__main__":
    main()
