"""How many Elo points is one log-odds of Magic skill worth, if human skill on 17lands is to spread 200 points per SD?

Builds on: tools/lands17_schema (column lookup by suffix: the tar-in-gz dumps' mangled header and the older
`user_win_rate_bucket` name) and tools/aggregate_17lands' per-file cache (a finished file is never read twice).

The calibration's Elo scale (docs/design_calibration_2026-12-09.md, user 2026-12-09). A player's skill is a log-odds; the
scale makes the SD of TRUE skill among 17lands Premier drafters 200 Elo points.

*** THE FIELD DIFFERS BY RANK (user 2026-12-09). *** Arena pairs players by rank, so a Mythic's 55% is against a stronger
field than a Silver's 55%. The model, per game:

    logit P(win) = skill(user's lifetime win-rate bucket) - field(user's own rank)
    field(r)     = sum_t M[r, t] * strength(t)      (the mix of opponent tiers a rank-r player meets)

M is MEASURED on the sets that record the opponent's rank (opp_rank): a Mythic meets mostly Diamonds, so own rank alone
would overstate the Mythic field. M is pooled over those sets and assumed to hold for the others (stated, and printed per
set for the sets that have it). strength(platinum) = 0. The check the user asked for is printed first: within one skill
bucket, the win rate should fall as own rank climbs; if it does not, nothing after it is reported.

True-skill SD: the game-weighted SD of the fitted bucket skills, over players with at least --min-games lifetime games,
less the binomial noise of each lifetime win rate (the bucket is chosen on the noisy rate), its games read at the
geometric middle of its games bucket; the noise at each bucket's floor is the bound, printed beside it. The scale uses
the middle reading. The 17lands population is above average; that
is stated, not corrected.

Per set, counts are cached (one JSON per file) and printed as each file finishes; the fit runs on whatever is cached.

    .venv/Scripts/python.exe -m tools.elo_scale_17lands --out data/az/calibration/elo_scale.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.lands17_schema import bucket_column, find_column   # noqa: E402

TIERS = ["bronze", "silver", "gold", "platinum", "diamond", "mythic"]
DATA = ROOT / "data" / "17lands" / "game_data"
CACHE = ROOT / "data" / "17lands" / "_agg_cache" / "elo_scale"


def tier(s: str) -> str | None:
    t = (s or "").split("-")[0].strip().lower()
    return t if t in TIERS else None


def count_file(f: Path) -> dict:
    """Games and wins per (own tier, lifetime win-rate bucket, lifetime games bucket); opponent-tier counts per own tier
    where the file records opp_rank."""
    cells: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pair: dict[str, int] = defaultdict(int)
    bad = 0
    with gzip.open(f, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        header = next(csv.reader(fh))
        ir, iw = find_column(header, "rank"), find_column(header, "won")
        io = find_column(header, "opp_rank")
        ib, ing = bucket_column(header), find_column(header, "user_n_games_bucket")
        if None in (ir, iw, ib, ing):
            return {"cells": {}, "pair": {}, "bad": 0, "error": "missing column"}
        width = len(header)
        for line in fh:
            p = line.rstrip("\r\n").split(",")
            if len(p) != width:
                bad += 1
                continue
            t = tier(p[ir])
            if t is None or p[ib] in ("", "None") or p[ing] in ("", "None"):
                continue
            c = cells[f"{t}|{p[ib]}|{p[ing]}"]
            c[0] += 1
            c[1] += p[iw].strip().lower() in ("true", "1")
            if io is not None:
                o = tier(p[io])
                if o is not None:
                    pair[f"{t}|{o}"] += 1
    return {"cells": dict(cells), "pair": dict(pair), "bad": bad}


def one(f: Path):
    cf = CACHE / (f.name + ".json")
    if cf.exists():
        return f.name, json.loads(cf.read_text(encoding="utf-8")), True
    d = count_file(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cf.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(cf)
    return f.name, d, False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-games", type=int, default=100, help="lifetime games bucket at or above which a player counts")
    ap.add_argument("--target-sd", type=float, default=200.0, help="Elo points per SD of true skill")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(DATA.glob("game_data_public.*.PremierDraft.csv.gz"))
    print(f"resolved: out={a.out} min_games={a.min_games} target_sd={a.target_sd} files={len(files)} cache={CACHE}",
          flush=True)

    per = {}
    with Pool(a.workers) as pool:
        for name, d, cached in pool.imap_unordered(one, files):
            n = sum(v[0] for v in d["cells"].values())
            print(f"  {name}: {n} games{' (cached)' if cached else ''}, {sum(d['pair'].values())} with opp rank, "
                  f"{d['bad']} malformed lines{', ' + d['error'] if d.get('error') else ''}", flush=True)
            per[name] = d

    # the pairing matrix M[own, opp], pooled over the files that record opp_rank
    P = np.zeros((6, 6))
    for d in per.values():
        for k, v in d["pair"].items():
            o, t = k.split("|")
            P[TIERS.index(o), TIERS.index(t)] += v
    if P.sum() == 0:
        raise SystemExit("no file records opp_rank: the field mix cannot be measured")
    M = P / np.maximum(P.sum(1, keepdims=True), 1)
    print("\nOPPONENT TIER MIX by own rank (pooled over the sets that record it):", flush=True)
    for i, o in enumerate(TIERS):
        print(f"  {o:9s} " + "  ".join(f"{t[:3]} {M[i, j]:.0%}" for j, t in enumerate(TIERS) if M[i, j] >= 0.005), flush=True)

    # cells: (own tier, win-rate bucket) over players with enough lifetime games
    G = defaultdict(lambda: [0, 0])
    for d in per.values():
        for k, (n, w) in d["cells"].items():
            t, b, ng = k.split("|")
            if float(ng) >= a.min_games:
                G[(t, round(float(b), 2))] += np.array([n, w])
    buckets = sorted({b for _, b in G})
    print(f"\nCHECK: win rate by own rank within each lifetime win-rate bucket (players with >= {a.min_games} games):",
          flush=True)
    print("  bucket " + "".join(f"{t[:4]:>8s}" for t in TIERS), flush=True)
    falls = []
    for b in buckets:
        row = []
        for t in TIERS:
            n, w = G.get((t, b), (0, 0))
            row.append(w / n if n >= 2000 else float("nan"))
        print(f"  {b:6.2f} " + "".join(f"{x:8.3f}" if x == x else f"{'-':>8s}" for x in row), flush=True)
        r = [x for x in row if x == x]
        if len(r) >= 3:
            falls.append(r[0] - r[-1])
    if not falls or np.median(falls) <= 0:
        raise SystemExit("win rate does not fall with rank within buckets: the field model does not hold, nothing fitted")
    print(f"  median drop from lowest to highest rank within a bucket: {np.median(falls):+.3f}", flush=True)

    # fit logit P = s_b - sum_t M[r,t] f_t, f_platinum = 0
    keys = [k for k, v in G.items() if v[0] > 0]
    ri = np.array([TIERS.index(t) for t, _ in keys])
    bi = np.array([buckets.index(b) for _, b in keys])
    n = np.array([G[k][0] for k in keys], float)
    w = np.array([G[k][1] for k in keys], float)
    free = [j for j in range(6) if j != 3]
    from scipy.optimize import minimize

    def nll(x):
        s = x[:len(buckets)]
        f = np.zeros(6)
        f[free] = x[len(buckets):]
        eta = s[bi] - (M @ f)[ri]
        ll = w * eta - n * np.logaddexp(0, eta)
        p = 1 / (1 + np.exp(-eta))
        gs = np.bincount(bi, weights=w - n * p, minlength=len(buckets))
        gf = -(M[ri].T @ (w - n * p))
        return -ll.sum(), -np.concatenate([gs, gf[free]])
    r = minimize(nll, np.zeros(len(buckets) + 5), jac=True, method="L-BFGS-B")
    s = r.x[:len(buckets)]
    f = np.zeros(6)
    f[free] = r.x[len(buckets):]
    print(f"\nFIT ({'converged' if r.success else 'NOT converged'}): tier strength (log-odds, platinum = 0): "
          + "  ".join(f"{t} {f[j]:+.3f}" for j, t in enumerate(TIERS)), flush=True)

    # true-skill SD over players, game-weighted, less the binomial noise of each lifetime rate. A games bucket is a range
    # (100 = 100..499, 500 = 500..999, 1000 = 1000+), read at its geometric middle (user 2026-12-09: "224 is fine");
    # the floor of each range is the most luck a player in it can carry, printed as the bound.
    MID = {100: 224.0, 500: 707.0, 1000: 1500.0}
    NG = defaultdict(float)
    for d in per.values():
        for k, (nn, _) in d["cells"].items():
            t, b, ng = k.split("|")
            if float(ng) >= a.min_games:
                NG[(round(float(b), 2), float(ng))] += nn
    nk = [k for k in NG if k[0] in buckets]
    wk = np.array([NG[k] for k in nk])
    sk = np.array([s[buckets.index(k[0])] for k in nk])
    pk = np.array([k[0] for k in nk])
    m = np.average(sk, weights=wk)
    raw_var = np.average((sk - m) ** 2, weights=wk)
    nb = np.array([sum(G.get((t, b), (0, 0))[0] for t in TIERS) for b in buckets], float)

    def noise(nmap):
        return np.average(1.0 / (np.array([nmap.get(int(k[1]), k[1]) for k in nk]) * pk * (1 - pk)), weights=wk)
    noise_var = noise(MID)
    floor_var = noise({int(g): float(g) for _, g in nk})
    true_sd = math.sqrt(max(raw_var - noise_var, 1e-12))
    floor_sd = math.sqrt(max(raw_var - floor_var, 1e-12))
    scale = a.target_sd / true_sd                           # Elo points per unit of natural log-odds
    print(f"skill SD (log-odds): raw {math.sqrt(raw_var):.3f}, binomial noise {math.sqrt(noise_var):.3f} "
          f"(games buckets at {MID}), true {true_sd:.3f}; bound with each bucket's floor: noise "
          f"{math.sqrt(floor_var):.3f}, true {floor_sd:.3f}, scale {a.target_sd / floor_sd:.0f}", flush=True)
    print(f"SCALE: {scale:.1f} Elo per log-odds = {scale * math.log(10):.1f} per log10-odds (chess: 400). On it, "
          f"55% = {scale * math.log(55 / 45):+.0f}, 60% = {scale * math.log(60 / 40):+.0f}, "
          f"65% = {scale * math.log(65 / 35):+.0f}", flush=True)
    out = {"tiers": TIERS, "pair_mix": M.tolist(), "tier_strength": f.tolist(), "buckets": buckets,
           "bucket_skill": s.tolist(), "bucket_games": nb.tolist(), "raw_sd": math.sqrt(raw_var),
           "noise_sd": math.sqrt(noise_var), "true_sd": true_sd, "games_bucket_reading": MID,
           "floor_true_sd": floor_sd, "floor_elo_per_logodds": a.target_sd / floor_sd, "elo_per_logodds": scale,
           "elo_per_log10odds": scale * math.log(10), "min_games": a.min_games, "target_sd": a.target_sd,
           "files": sorted(per)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
