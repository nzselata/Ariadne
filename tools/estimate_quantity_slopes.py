"""Per-effect-family QUANTITY slopes, from digit-blanked matched groups -- and whether each is
linear or logarithmic in N.

*** THE DESIGN, AND WHY IT IS NOT A REGRESSION ON TEXT ***
Blank every rules number to '#' and group on the result. Cards that then match character-for-
character differ ONLY in their quantities and their cost: Shock / Lightning Bolt, Divination /
Tidings, Disfigure / Grasp of Darkness. Absorb one fixed effect per group and the remaining
variation is quantity. This is the same matched-comparison logic that made the exact-text castability
anchor work, and it is deliberately NOT the clause regression (tools/estimate_clause_values.py):
that fits a free parameter per distinct sentence, shares nothing between "deals 2 damage" and
"deals 3 damage", and is beaten outright by the encoder as a predictor.
A contrast estimator and a predictor are different jobs.

COST IS PRICED OUT WITH THE MEASURED BETA. Few groups hold mana value fixed, so the rest
would confound quantity with cost. Subtracting beta . cast (rate_axis.json) makes them usable, at the
cost of inheriting beta's uncertainty -- so a family carried entirely by cost-varying groups is only
as trustworthy as the mv slope.

LINEAR OR LOG is tested the same way as the castability axes: sweep c in log(N + c), a family that
NESTS both endpoints (c -> 0 fully logarithmic, c -> inf linear), and read the fitted c. A verdict of
LOG requires both a real R2 gain and a SMALL c -- log(N+30) over N in 0..7 is affine to within a
rounding error, so a hair of fit at large c is a distinction without a difference.

    python -m tools.estimate_quantity_slopes
    python -m tools.estimate_quantity_slopes --min-cards 8 --target ata
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_embed.light_encoder import _NUM_WORDS
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_light_strength import CAST_AXES, castability_vector
from tools.estimate_rate_axis import absorb_wls
from tools.estimate_rider_value import COST_MOD, norm

ROOT = Path(__file__).resolve().parent.parent
MANA = re.compile(r"\{[^}]*\}")
OFFS = [0.25, 0.5, 1, 2, 3, 5, 8, 15, 30, 100]

# family -> pattern matched against the BLANKED text. Scope is part of the key on purpose: "deals #
# damage to any target" and "deals # damage to target creature" are different effects, and pooling
# them blends the quantity slope with the scope premium in unknown proportion.
FAMILIES = [
    ("damage: any target",      r"deals? # damage to any target"),
    ("damage: creature",        r"deals? # damage to target creature\b(?! or)"),
    ("damage: creature/pw",     r"deals? # damage to target creature or planeswalker"),
    ("damage: attack/block",    r"deals? # damage to target (?:attacking|blocking)"),
    ("pump: +N/+N eot",         r"gets \+#/\+# until end of turn"),
    ("pump: equipped",          r"equipped creature gets \+#/\+#"),
    ("shrink: -N/-N",           r"gets -#/-#"),
    ("draw N",                  r"draws? # cards?"),
    ("scry N",                  r"scry #"),
    ("surveil N",               r"surveil #"),
    ("life: gain N",            r"gains? # life"),
    ("life: lose N",            r"loses? # life"),
    ("mill N",                  r"mills? # cards?"),
    ("token: N/N body",         r"creates? a #/# "),
]


def to_digits(t):
    return re.sub(r"\b[a-z]+\b", lambda m: _NUM_WORDS.get(m.group(0), m.group(0)), t)


def blank(t):
    """Mana symbols protected (an activation cost is not a rules quantity), every other number -> #."""
    return re.sub(r"\d+", "#", MANA.sub("§", to_digits(t)))


def first_num(t):
    """Leading rules quantity. For '+#/+#' the two numbers are usually equal; where they are not
    (+2/+1) this takes the power side, which is the convention throughout."""
    n = [int(x) for x in re.findall(r"\d+", to_digits(MANA.sub("§", t)))]
    return float(n[0]) if n and n[0] <= 30 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--rate-axis", type=Path, default=ROOT / "data/17lands/rate_axis.json")
    ap.add_argument("--target", default="gih", choices=["gih", "iwd", "ata"])
    ap.add_argument("--min-cards", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/quantity_slopes.json")
    args = ap.parse_args()

    prior = json.loads(args.rate_axis.read_text(encoding="utf-8"))["beta"]
    b = np.array([prior[a]["slope"] for a in CAST_AXES], np.float32)
    feats = CardFeatureTable(args.catalog)
    tgt = {}
    for line in args.strength.open(encoding="utf-8"):
        r = json.loads(line)
        tgt[r["card"].lower()] = r

    cards = []
    for c in json.loads(args.catalog.read_text(encoding="utf-8")):
        nm = c.get("name", "")
        if "//" in nm:
            continue
        v = feats.vector(nm)
        if v[0] <= 0 or v[15] > 0:
            continue
        r = tgt.get(nm.lower())
        if not r or r.get(args.target) is None:
            continue
        seg = c.get("segment", "")
        t = norm(oracle_text_only(seg), nm)
        if COST_MOD.search(t):          # printed mv is the wrong regressor for these
            continue
        n = first_num(t)
        if n is None:
            continue
        p = [x.strip() for x in seg.split(" | ")]
        coarse = p[1].split("—")[0].strip().lower() if len(p) > 1 else ""
        cast = castability_vector(seg, v)
        cards.append({"name": nm, "grp": f"{coarse}||{blank(t)}", "n": n, "mv": float(v[0] * 10),
                      "resid": float(r[args.target]) - float(cast @ b),
                      "w": 1.0 / max(float(r.get(f"{args.target}_se", 1.0)), 0.05) ** 2})

    g = collections.defaultdict(list)
    for c in cards:
        g[c["grp"]].append(c)
    usable = {k: v for k, v in g.items() if len(v) >= 2 and len({c["n"] for c in v}) >= 2}
    print(f"{len(cards)} rated cards carrying a rules number (cost-modifying excluded)")
    print(f"{len(usable)} digit-blanked groups vary in quantity "
          f"({sum(len(v) for v in usable.values())} cards); castability priced out with "
          f"{args.rate_axis.name} (mv={b[0]:+.3f})\n")

    def fit(rows, f):
        y = np.array([c["resid"] for c in rows])
        w = np.array([c["w"] for c in rows])
        Z = np.array([[f(c["n"])] for c in rows], float)
        grp = np.array([c["grp"] for c in rows])
        bb, ss = absorb_wls(y, Z, grp, w, cluster=grp)     # groups are the unit of identification
        uniq, gi = np.unique(grp, return_inverse=True)
        ww = w / w.mean()
        sw = np.bincount(gi, weights=ww, minlength=len(uniq))

        def dm(A):
            A = np.asarray(A, float).reshape(len(rows), -1)
            M = np.stack([np.bincount(gi, weights=ww * A[:, j], minlength=len(uniq))
                          / np.maximum(sw, 1e-9) for j in range(A.shape[1])], axis=1)
            return A - M[gi]
        yd = dm(y).ravel()
        res = yd - dm(Z) @ bb
        r2 = 1 - (ww * res ** 2).sum() / max((ww * yd ** 2).sum(), 1e-12)
        return float(bb[0]), float(ss[0]), float(r2)

    rng = np.random.default_rng(0)

    def boot(rows, f, n=400):
        """Resample GROUPS with replacement. CR0 standard errors are badly biased with a handful of
        clusters -- these families have only a handful of groups each, where CR0 happily reports
        absurd significance. A group bootstrap
        makes no asymptotic-in-clusters claim, so a wide interval shows up as a wide interval."""
        by = collections.defaultdict(list)
        for c in rows:
            by[c["grp"]].append(c)
        keys = list(by)
        est = []
        for _ in range(n):
            pick = rng.integers(0, len(keys), len(keys))
            sub = []
            for j, k in enumerate(pick):
                for c in by[keys[k]]:
                    sub.append({**c, "grp": f"{j}"})     # relabel: a group drawn twice is two groups
            if len({c["n"] for c in sub}) < 2:
                continue
            try:
                est.append(fit(sub, f)[0])
            except np.linalg.LinAlgError:
                continue
        return np.array(est)

    print("=" * 104)
    print(f"[QUANTITY SLOPES]  target {args.target}, group fixed effects, GROUP BOOTSTRAP intervals")
    print("=" * 104)
    print(f"  {'family':22s}{'grps':>5s}{'cards':>6s}{'N range':>10s}{'linear slope':>14s}"
          f"{'95% CI (bootstrap over groups)':>34s}{'best c':>8s}{'verdict':>9s}")
    out = {}
    for label, pat in FAMILIES:
        rx = re.compile(pat)
        rows = [c for k, v in usable.items() if rx.search(k) for c in v]
        ngrp = len({c["grp"] for c in rows})
        if len(rows) < args.min_cards or ngrp < 3:
            print(f"  {label:22s}{ngrp:5d}{len(rows):6d}{'':>10s}   too thin to fit")
            continue
        ns = sorted({int(c["n"]) for c in rows})
        sl, se, r2lin = fit(rows, lambda x: x)
        curve = [(c0, fit(rows, lambda x, c=c0: np.log(x + c))[2]) for c0 in OFFS]
        bestc, bestr2 = max(curve, key=lambda t: t[1])
        verdict = "LOG" if (bestr2 > r2lin + 0.01 and bestc <= 8) else "LINEAR"
        bs = boot(rows, lambda x: x)
        lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) > 50 else (np.nan,) * 2
        sig = "" if (lo <= 0 <= hi or lo != lo) else "  *"
        ci = f"[{lo:+.3f}, {hi:+.3f}]{sig}"
        print(f"  {label:22s}{ngrp:5d}{len(rows):6d}{str(ns[0])+'-'+str(ns[-1]):>10s}"
              f"{sl:+14.3f}{ci:>34s}{bestc:8g}{verdict:>9s}")
        out[label] = {"groups": ngrp, "cards": len(rows), "slope": sl, "cr0_se": se,
                      "boot_lo": float(lo), "boot_hi": float(hi),
                      "r2_linear": r2lin, "best_c": bestc, "r2_log": bestr2, "verdict": verdict}
    print("\n  * = bootstrap interval excludes zero. CR0 clustered SEs are not shown: with this few")
    print("  groups they claim absurd significance, and cluster-robust inference needs far more")
    print("  clusters than any of these families has.")

    # ---- the curvature detail for families that have enough levels to show a shape
    print("\n" + "=" * 104)
    print("[SHAPE DETAIL] R2 across log(N+c); c->0 is fully LOG, c->inf is LINEAR")
    print("=" * 104)
    for label, pat in FAMILIES:
        rx = re.compile(pat)
        rows = [c for k, v in usable.items() if rx.search(k) for c in v]
        if len(rows) < args.min_cards or len({c["grp"] for c in rows}) < 3:
            continue
        if len({int(c["n"]) for c in rows}) < 3:
            continue
        r2lin = fit(rows, lambda x: x)[2]
        row = [fit(rows, lambda x, c=c0: np.log(x + c))[2] for c0 in OFFS]
        print(f"  {label:22s} c=" + " ".join(f"{c0:>6g}" for c0 in OFFS) + "  | linear")
        print(f"  {'':22s} R2=" + " ".join(f"{r:+6.3f}" for r in row) + f"  | {r2lin:+.3f}")

        # per-level means, model free -- the shape without imposing one
        lev = collections.defaultdict(list)
        for c in rows:
            lev[int(c["n"])].append(c)
        y = np.array([c["resid"] for c in rows])
        w = np.array([c["w"] for c in rows])
        grp = np.array([c["grp"] for c in rows])
        uniq, gi = np.unique(grp, return_inverse=True)
        ww = w / w.mean()
        sw = np.bincount(gi, weights=ww, minlength=len(uniq))
        m = np.bincount(gi, weights=ww * y, minlength=len(uniq)) / np.maximum(sw, 1e-9)
        dev = y - m[gi]
        ks = sorted(lev)
        print(f"  {'':22s} N =" + " ".join(f"{k:>6d}" for k in ks)
              + "     (within-group deviation)")
        print(f"  {'':22s}   " + " ".join(
            f"{np.average([dev[i] for i, c in enumerate(rows) if int(c['n']) == k]):+6.2f}"
            for k in ks))
        print(f"  {'':22s} n =" + " ".join(f"{len(lev[k]):>6d}" for k in ks))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"target": args.target, "families": out}, indent=2),
                        encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
