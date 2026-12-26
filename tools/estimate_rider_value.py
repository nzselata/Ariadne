"""Price individual rules CLAUSES, and separate a clause's own value from the premium for having
it stapled onto another card.

*** THE DECOMPOSITION ***
Write a card's strength as an additive baseline + its effects + its castability:

    y  =  alpha(type)  +  sum_e v(e)  +  beta . cast

`beta` is already measured (tools/estimate_rate_axis.py), so everything below works on the
CASTABILITY RESIDUAL  r = y - beta . cast, which strips cost and body and leaves "what the rules
text is worth". Three populations then pin three different quantities:

    rider pairs   B = A + clause X      r(B) - r(A)   =  v(X) + c
    standalone    S whose whole text IS X   r(S)      =  alpha + v(X)
    vanillas      V with no text at all     r(V)      =  alpha

so v(X) = r(S) - r(vanilla mean), and the CONSOLIDATION PREMIUM c -- the extra worth of getting
both halves on one card rather than two -- is the gap between the two estimates. Neither population
identifies c alone; the pair of them does, and only because vanillas supply the zero point.

*** WHY COST-MODIFYING CLAUSES ARE EXCLUDED ***
The residual subtracts beta_mv * PRINTED mana value. For "costs {1} less for each creature in your
graveyard", or emerge/foretell/awaken, printed mana value is not what the card actually costs, so
the correction is wrong by however much the discount is worth -- and always in the same direction.
Left in, they dominate the table with impossible numbers, far above any ordinary rider. They are
excluded rather than modelled: pricing an alternative-cost mechanic needs its own
treatment, not a linear mana term.

    python -m tools.estimate_rider_value
    python -m tools.estimate_rider_value --min-pairs 3 --target ata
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

ROOT = Path(__file__).resolve().parent.parent

# Every way a card can refer to itself. Oracle text uses the literal name on older cards and
# "this creature"/"this permanent" on newer ones, so without unifying them the SAME ability written
# in two templating eras never matches and every count here silently deflates (16928 cards affected).
SELF = re.compile(r"\bthis (?:creature|permanent|artifact|enchantment|land|spell|card|token)\b")

# Clauses whose presence means printed mana value != effective cost. See module docstring.
COST_MOD = re.compile(
    r"costs? \{|less to cast|more to cast|as an additional cost|without paying its mana cost|"
    r"\bemerge\b|\bforetell\b|\bawaken\b|\bevoke\b|\bdelve\b|\bconvoke\b|\baffinity\b|"
    r"\bimprovise\b|\bescape\b|\bflashback\b|\bbuyback\b|\boverload\b|\bentwine\b|\bmadness\b|"
    r"\bprowl\b|\bsurge\b|\bspectacle\b|\bbestow\b|\bmorph\b|\bmegamorph\b|\bdisturb\b|"
    r"\bkicker\b|\bmultikicker\b|\breplicate\b|\bcasualty\b|\bjump-start\b|\bretrace\b|"
    r"\bunearth\b|\beternalize\b|\bembalm\b|\baftermath\b|you may cast|rather than pay")


def norm(text: str, name: str) -> str:
    """Lowercased oracle text with reminder text removed and every self-reference collapsed to ~."""
    t = text.lower()
    for n in (name.lower(), name.lower().split(",")[0]):
        if len(n) > 3:
            t = t.replace(n + "'s", "~'s").replace(n, "~")
    t = SELF.sub("~", t)
    t = re.sub(r"\([^)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip()


def sentences(t: str):
    return [s.strip() for s in re.split(r"(?<=\.)\s+|\n", t) if s.strip()]


def load(catalog: Path, strength: Path, target: str, rate_axis: Path):
    beta = json.loads(rate_axis.read_text(encoding="utf-8"))["beta"]
    b = np.array([beta[a]["slope"] for a in CAST_AXES], np.float32)
    feats = CardFeatureTable(catalog)
    tgt = {}
    for line in strength.open(encoding="utf-8"):
        r = json.loads(line)
        tgt[r["card"].lower()] = r
    out = []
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
        cast = castability_vector(seg, v)
        out.append({"name": nm, "coarse": coarse, "creature": "creature" in coarse,
                    "text": t, "sent": sentences(t),
                    # THE residual: strength with cost and body already priced out
                    "resid": float(r[target]) - float(cast @ b),
                    "se": float(r.get(f"{target}_se", 1.0))})
    return out, b


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--rate-axis", type=Path, default=ROOT / "data/17lands/rate_axis.json")
    ap.add_argument("--target", default="gih", choices=["gih", "iwd", "ata"])
    ap.add_argument("--min-pairs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/rider_value.json")
    args = ap.parse_args()

    cards, b = load(args.catalog, args.strength, args.target, args.rate_axis)
    print(f"{len(cards)} rated costed nonland cards; castability priced out with "
          f"{args.rate_axis.name}\n  beta = " +
          "  ".join(f"{a}={v:+.3f}" for a, v in zip(CAST_AXES, b)))

    idx = collections.defaultdict(list)
    for c in cards:
        idx[(c["coarse"], c["text"])].append(c)

    # ---------------------------------------------------------------- rider pairs: v(X) + c
    pairs = collections.defaultdict(list)
    dropped = 0
    for c in cards:
        if not (2 <= len(c["sent"]) <= 6):
            continue
        for i, s in enumerate(c["sent"]):
            if COST_MOD.search(s):
                dropped += 1
                continue
            rest = " ".join(c["sent"][:i] + c["sent"][i + 1:]).strip()
            if not rest or COST_MOD.search(c["text"]):
                continue
            for a in idx.get((c["coarse"], rest), []):
                if a["name"] != c["name"]:
                    pairs[s].append((a, c))
    print(f"\n{sum(len(v) for v in pairs.values())} rider pairs over {len(pairs)} clauses "
          f"(cost-modifying clauses excluded: {dropped} candidate clauses skipped)")

    # ---------------------------------------------------------------- standalone: alpha + v(X)
    solo = collections.defaultdict(list)
    for c in cards:
        if len(c["sent"]) == 1 and not COST_MOD.search(c["text"]):
            solo[c["sent"][0]].append(c)
    vanilla = [c for c in cards if c["creature"] and not c["text"]]
    alpha = float(np.mean([c["resid"] for c in vanilla])) if vanilla else 0.0
    print(f"{len(solo)} clauses exist as a whole standalone card; "
          f"{len(vanilla)} vanillas pin the zero point at alpha = {alpha:+.3f}")

    # ---------------------------------------------------------------- the two estimates side by side
    rows = []
    for s, v in pairs.items():
        if len(v) < args.min_pairs:
            continue
        d = np.array([bb["resid"] - aa["resid"] for aa, bb in v])
        row = {"clause": s, "n_pairs": len(v), "pair_est": float(d.mean()),
               "pair_se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")}
        if s in solo:
            r = np.array([c["resid"] for c in solo[s]])
            row["n_solo"] = len(r)
            row["solo_est"] = float(r.mean() - alpha)
        rows.append(row)
    rows.sort(key=lambda r: -r["n_pairs"])

    print("\n" + "=" * 104)
    print(f"[RIDER VALUES]  pair_est = v(X) + c   |   solo_est = v(X)   |   difference = c")
    print("=" * 104)
    print(f"  {'clause':54s}{'pairs':>6s}{'v(X)+c':>9s}{'+-':>7s}{'solo':>6s}{'v(X)':>8s}{'c':>8s}")
    both = []
    for r in rows[:30]:
        se = f"{r['pair_se']:.2f}" if r["pair_se"] == r["pair_se"] else "  -"
        if "solo_est" in r:
            c = r["pair_est"] - r["solo_est"]
            both.append((r, c))
            print(f"  {r['clause'][:52]:54s}{r['n_pairs']:6d}{r['pair_est']:+9.3f}{se:>7s}"
                  f"{r['n_solo']:6d}{r['solo_est']:+8.3f}{c:+8.3f}")
        else:
            print(f"  {r['clause'][:52]:54s}{r['n_pairs']:6d}{r['pair_est']:+9.3f}{se:>7s}"
                  f"{'-':>6s}{'-':>8s}{'-':>8s}")

    # ---------------------------------------------------------------- the pooled premium
    print("\n" + "=" * 104)
    print("[CONSOLIDATION PREMIUM] one shared constant, pooled over every clause seen BOTH ways")
    print("=" * 104)
    allboth = []
    for r in rows:
        if "solo_est" in r:
            allboth.append((r, r["pair_est"] - r["solo_est"]))
    if len(allboth) >= 3:
        cs = np.array([c for _, c in allboth])
        w = np.array([r["n_pairs"] for r, _ in allboth], float)
        cw = float((cs * w).sum() / w.sum())
        print(f"  clauses observed both ways: {len(allboth)}")
        print(f"  c = {cs.mean():+.3f} unweighted / {cw:+.3f} weighted by pair count   "
              f"(sd {cs.std(ddof=1):.3f}, se {cs.std(ddof=1)/np.sqrt(len(cs)):.3f})")
        # validation: pair_est should track solo_est with SLOPE 1 and INTERCEPT c
        x = np.array([r["solo_est"] for r, _ in allboth])
        y = np.array([r["pair_est"] for r, _ in allboth])
        A = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
        print(f"  regression pair_est ~ solo_est:  intercept {coef[0]:+.3f} (= c)   "
              f"slope {coef[1]:+.3f} (should be ~1)   R2 {r2:+.3f}")
        print("  A slope near 1 is the real check: it says the two populations agree about WHICH")
        print("  clauses are good, and differ only by a constant -- which is what makes c a premium")
        print("  rather than an artifact of comparing two unrelated things.")
    else:
        print(f"  only {len(allboth)} clauses seen both ways -- not enough to pool")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"target": args.target, "alpha": alpha, "rows": rows},
                                   indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
