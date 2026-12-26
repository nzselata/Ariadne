"""Joint estimate of what every rules CLAUSE is worth, over the whole rated corpus at once.

    y(card) = alpha(type) + sum_j v_j [clause j on card] + beta . cast + gamma(n_clauses)

Pairwise rider differencing (tools/estimate_rider_value.py) only ever used the ~900 cards that
happen to have an exact-subset partner, out of 11220 rated. Here every card contributes: a card with
three clauses constrains all three values simultaneously, so clauses that never appear alone still
get priced.

*** THE CONSOLIDATION PREMIUM IS NOT IDENTIFIED. THIS IS ALGEBRA, NOT A DATA PROBLEM. ***
A linear premium c*(n-1) is EXACTLY the column (clausesum - intercept), verified by rank: adding it
to [intercept, clause indicators] raises the column count by one and the rank by zero. So
    "having k clauses earns (k-1)*c extra"   and   "every clause is worth c more"
are the same model, and no amount of data separates them. That is why a pairwise estimate of c
swings wildly with the threshold -- it was never estimable.
What IS identified is the CURVATURE: with one dummy per clause count the design is rank deficient by
exactly 1, so the linear component of gamma is absorbed into the clause values while any bend
survives. A negative bend means the third clause adds less than the second -- diminishing returns to
stapling things together -- which is the answerable version of the question.

BETA IS RE-ESTIMATED, NOT SUBTRACTED. The rider tool subtracted a fixed beta . cast, so any error in
the measured castability slopes landed in the residual and propagated into every clause value. Here
beta is a free block shrunk toward rate_axis.json by its own precision, so the two sets of
parameters are fitted against each other.

    python -m tools.estimate_clause_values
    python -m tools.estimate_clause_values --min-count 6 --lambda-v 10
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_light_strength import CAST_AXES, castability_vector
from tools.estimate_rider_value import COST_MOD, norm, sentences

ROOT = Path(__file__).resolve().parent.parent
MAXN = 6


def build(catalog: Path, strength: Path, target: str):
    feats = CardFeatureTable(catalog)
    tgt = {}
    for line in strength.open(encoding="utf-8"):
        r = json.loads(line)
        tgt[r["card"].lower()] = r
    rows = []
    for c in json.loads(catalog.read_text(encoding="utf-8")):
        nm = c.get("name", "")
        if "//" in nm:
            continue
        v = feats.vector(nm)
        if v[0] <= 0 or v[15] > 0:
            continue
        r = tgt.get(nm.lower())
        if not r or r.get(target) is None:
            continue
        seg = c.get("segment", "")
        p = [x.strip() for x in seg.split(" | ")]
        coarse = p[1].split("—")[0].strip().lower() if len(p) > 1 else ""
        t = norm(oracle_text_only(seg), nm)
        # A cost-modifying clause makes printed mana value the wrong regressor for that card, and
        # the error is not confined to that clause -- it biases the whole card's residual. Drop the
        # card, not just the clause.
        if COST_MOD.search(t):
            continue
        rows.append({"name": nm, "type": coarse.split()[0] if coarse else "?",
                     "sent": sentences(t), "cast": castability_vector(seg, v),
                     "y": float(r[target]),
                     "w": 1.0 / max(float(r.get(f"{target}_se", 1.0)), 0.05) ** 2})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--rate-axis", type=Path, default=ROOT / "data/17lands/rate_axis.json")
    ap.add_argument("--target", default="gih", choices=["gih", "iwd", "ata"])
    ap.add_argument("--min-count", type=int, default=4, help="clauses on fewer cards are pooled "
                                                             "into an 'unmodelled' counter")
    ap.add_argument("--lambda-v", type=float, default=8.0, help="ridge on clause values")
    ap.add_argument("--lambda-beta", type=float, default=1e9,
                    help="pull toward the measured beta. DEFAULTS TO A HARD PIN, and that is not a "
                         "convenience: fitted freely alongside a few thousand clause dummies, "
                         "castability collapses to the POPULATION partial exactly as it does in a "
                         "free strength head (the pip_density and mass slopes shrink toward zero), "
                         "because the clause values happily absorb 'expensive cards carry better "
                         "text'. The clause dummies ARE g(text) here, so the same confound applies "
                         "and the same fix is needed. Pass a small value to watch it happen.")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/clause_values.json")
    args = ap.parse_args()

    rows = build(args.catalog, args.strength, args.target)
    cnt = collections.Counter(s for r in rows for s in set(r["sent"]))
    vocab = [s for s, n in cnt.most_common() if n >= args.min_count]
    vi = {s: i for i, s in enumerate(vocab)}
    types = sorted({r["type"] for r in rows})
    nc, nt = len(vocab), len(types)
    print(f"{len(rows)} rated cards (cost-modifying cards excluded)")
    print(f"{len(cnt)} distinct clauses; {nc} appear on >= {args.min_count} cards and are modelled")

    prior = json.loads(args.rate_axis.read_text(encoding="utf-8"))["beta"]
    b0 = np.array([prior[a]["slope"] for a in CAST_AXES])
    bprec = np.array([1.0 / max(prior[a]["se"], 1e-3) ** 2 for a in CAST_AXES])

    # dense block: type dummies | cast(9) | count dummies 0..MAXN | n_unmodelled
    nd = nt + len(CAST_AXES) + (MAXN + 1) + 1
    D = np.zeros((len(rows), nd))
    ys = np.zeros(len(rows))
    ws = np.zeros(len(rows))
    clauses = []
    for i, r in enumerate(rows):
        idx = sorted({vi[s] for s in r["sent"] if s in vi})
        clauses.append(idx)
        D[i, types.index(r["type"])] = 1.0
        D[i, nt:nt + len(CAST_AXES)] = r["cast"]
        D[i, nt + len(CAST_AXES) + min(len(idx), MAXN)] = 1.0
        D[i, -1] = len([s for s in r["sent"] if s not in vi])
        ys[i], ws[i] = r["y"], r["w"]
    ws = ws / ws.mean()

    # ---- normal equations, assembled blockwise so the sparse clause block never materialises
    p = nc + nd
    A = np.zeros((p, p))
    bvec = np.zeros(p)
    CD = np.zeros((nc, nd))
    for i, idx in enumerate(clauses):
        w = ws[i]
        for j in idx:
            for k in idx:
                A[j, k] += w
            CD[j] += w * D[i]
            bvec[j] += w * ys[i]
    A[:nc, nc:] = CD
    A[nc:, :nc] = CD.T
    A[nc:, nc:] = (D * ws[:, None]).T @ D
    bvec[nc:] = (D * ws[:, None]).T @ ys

    # generalised ridge: clause values toward 0, cast toward the MEASURED slopes, rest barely held
    lam = np.zeros(p)
    lam[:nc] = args.lambda_v
    cast0 = nc + nt
    lam[cast0:cast0 + len(CAST_AXES)] = args.lambda_beta * bprec
    lam[nc:cast0] = 1e-6
    lam[cast0 + len(CAST_AXES):] = 1e-3
    theta0 = np.zeros(p)
    theta0[cast0:cast0 + len(CAST_AXES)] = b0
    theta = np.linalg.solve(A + np.diag(lam), bvec + lam * theta0)

    v = theta[:nc]
    beta = theta[cast0:cast0 + len(CAST_AXES)]
    gam = theta[cast0 + len(CAST_AXES):cast0 + len(CAST_AXES) + MAXN + 1]
    pred = D @ theta[nc:] + np.array([v[idx].sum() if idx else 0.0 for idx in clauses])
    res = ys - pred
    r2 = 1 - (ws * res ** 2).sum() / (ws * (ys - np.average(ys, weights=ws)) ** 2).sum()
    print(f"weighted R2 = {r2:+.4f}  (residual sd {np.sqrt(np.average(res**2, weights=ws)):.3f})")

    print("\n  castability re-estimated jointly (prior in brackets):")
    for a, bb, p0 in zip(CAST_AXES, beta, b0):
        print(f"    {a:12s} {bb:+.3f}   [{p0:+.3f}]")

    print("\n" + "=" * 100)
    print("[CLAUSE COUNT] only the CURVATURE is identified -- the linear part is absorbed into v")
    print("=" * 100)
    ncell = np.array([sum(1 for idx in clauses if min(len(idx), MAXN) == k) for k in range(MAXN + 1)])
    keep = ncell >= 30            # a cell with a handful of cards is just the ridge talking
    ks = np.arange(MAXN + 1)[keep]
    gk = gam[keep]
    fit = np.polyfit(ks, gk, 1)
    bend = gk - np.polyval(fit, ks)
    print("    clauses " + " ".join(f"{k:>7d}" for k in ks))
    print("    cards   " + " ".join(f"{n:>7d}" for n in ncell[keep]))
    print("    gamma   " + " ".join(f"{g:+7.3f}" for g in gk))
    print("    bend    " + " ".join(f"{d:+7.3f}" for d in bend) + "   <- the identified part")
    if (~keep).any():
        print(f"    (dropped clause counts {list(np.arange(MAXN+1)[~keep])} -- "
              f"fewer than 30 cards each, so their gamma is the prior, not a measurement)")
    print("    A bend that falls with k is diminishing returns to stapling clauses together;")
    print("    the LEVEL of any consolidation premium is not recoverable (see module docstring).")

    print("\n" + "=" * 100)
    print("[CLAUSE VALUES] highest and lowest, among clauses on >= 8 cards")
    print("=" * 100)
    big = [(s, v[vi[s]], cnt[s]) for s in vocab if cnt[s] >= 8]
    big.sort(key=lambda t: -t[1])
    for s, val, n in big[:16]:
        print(f"    {val:+7.3f}  n={n:4d}  {s[:74]}")
    print("    ...")
    for s, val, n in big[-8:]:
        print(f"    {val:+7.3f}  n={n:4d}  {s[:74]}")

    # quantity families read straight off the fitted values
    print("\n" + "=" * 100)
    print("[QUANTITY SLOPES] same clause at different N, read off the joint fit")
    print("=" * 100)
    fams = [("you gain N life", r"^you gain (\d+) life\.$"),
            ("scry N", r"^scry (\d+)\.$"),
            ("surveil N", r"^surveil (\d+)\.$"),
            ("draw N cards", r"^draw (\d+) cards?\.$"),
            ("~ deals N damage to any target", r"^~ deals (\d+) damage to any target\.$"),
            ("target creature gets -N/-N eot",
             r"^target creature gets -(\d+)/-\d+ until end of turn\.$"),
            ("each opponent loses N life", r"^each opponent loses (\d+) life\.$")]
    for label, pat in fams:
        rx = re.compile(pat)
        hits = sorted((int(m.group(1)), v[vi[s]], cnt[s])
                      for s in vocab for m in [rx.match(s)] if m)
        if len(hits) < 2:
            continue
        print(f"    {label:34s} " + "  ".join(f"N={n}:{val:+.2f}(n={c})" for n, val, c in hits))
        if len(hits) >= 3:
            sl = np.polyfit([h[0] for h in hits], [h[1] for h in hits], 1)[0]
            print(f"    {'':34s}   -> slope {sl:+.3f} per unit")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"target": args.target, "r2": r2, "beta": dict(zip(CAST_AXES, beta.tolist())),
         "gamma": gam.tolist(), "gamma_bend": bend.tolist(),
         "clauses": {s: [float(v[vi[s]]), int(cnt[s])] for s in vocab}}, indent=2),
        encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
