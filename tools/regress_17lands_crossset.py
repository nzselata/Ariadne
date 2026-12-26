"""Place every 17lands card on ONE common strength scale via cross-format fixed effects.

THE PROBLEM THIS SOLVES (the user's framing): "MH3 is a much more powerful set than KHM. That means
the features that make a card fine in MH3 will make it look outstanding in KHM." Every 17lands win
rate is renormalised inside its own format -- each set's mean GIH WR is pinned near 55-60% by
construction, because every game has exactly one winner drafting from the same card pool. So a raw
GIH WR of 58% means "good for KHM" or "mediocre for MH3" and the two are NOT comparable. Feeding
both to an embedding pulls the same features in opposite directions.

THE FIX -- a card x format two-way model, fitted only where a card appears in MULTIPLE formats:

    additive:  y[c,f] = strength[c] + offset[f]
    scale:     y[c,f] = scale[f] * strength[c] + offset[f]

The scale term matters because formats differ in how much SPREAD they allow, not just where they sit:
a format of uniformly strong cards compresses win rates toward the mean, so an identical `strength`
shows up as a smaller win-rate swing. Additive-only would then mistake "low-variance format" for
"weak format" (this is the same additive-vs-scale question `tools/diagnose_cube_scale.py` asked of
the Forge cube data; here it is asked with far more games and human play on both sides).

WHY IT IS IDENTIFIABLE AT ALL -- the CUBE formats. Normal-set reprint overlap is far too thin (the
typical connected set-pair shares about one non-land card, and most share none). A cube draws from all of
Magic's history into one format, so every cube card is measured on a single common scale and
transitively ties the sets together: every set reaches the cube scale through dozens of shared
cards.

CAVEAT worth remembering when reading the output: the bridge cards are Arena-legal cube staples, a
BIASED sample (mostly strong, mostly old). Offsets are identified through that sample, so a format's
offset is really "how this format scores cards like cube staples". Bias in the bridge sample maps
straight into the set offsets; treat small offset differences as noise.

    python -m tools.regress_17lands_crossset                    # gih_wr, scale model
    python -m tools.regress_17lands_crossset --target ata       # human pick order instead
    python -m tools.regress_17lands_crossset --model additive
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CUBE_LIKE = ("Cube", "Chaos", "Remix")

# (value field, count field, higher_is_better) -- ATA is a pick number, so LOWER is better.
TARGETS = {
    "gih_wr": ("gih_wr", "n_gih", True),
    "gnd_wr": ("gnd_wr", "n_gnd", True),
    "gp_wr": ("gp_wr", "n_gp", True),
    "iwd": ("iwd", "n_gih", True),
    "ata": ("ata", "n_picked", False),
    "alsa": ("alsa", "n_seen", False),
}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load_cells(path, target, min_n, events, drop_basics=True):
    """-> (rows, cards, formats) where rows = (card_idx, fmt_idx, value, count)."""
    vf, nf, higher = TARGETS[target]
    basics = {"plains", "island", "swamp", "mountain", "forest", "wastes"}
    cards, formats = {}, {}
    ci, fi, val, cnt = [], [], [], []
    for line in Path(path).open(encoding="utf-8"):
        r = json.loads(line)
        if events and r["event_type"] not in events:
            continue
        v, n = r.get(vf), r.get(nf)
        if v is None or not n or n < min_n:
            continue
        nm = r["card"]
        if drop_basics and nm.lower() in basics:
            continue
        f = f'{r["expansion"]}|{r["event_type"]}'
        ci.append(cards.setdefault(nm, len(cards)))
        fi.append(formats.setdefault(f, len(formats)))
        val.append(float(v) if higher else -float(v))
        cnt.append(float(n))
    return (np.array(ci), np.array(fi), np.array(val), np.array(cnt)), cards, formats


def largest_component(ci, fi, n_cards, n_fmts):
    """Union-find over the bipartite card--format graph; keep the biggest connected piece.

    Cards seen in only one format ride along inside the component (they get a strength estimate from
    that format's fitted offset) -- what must be connected is the FORMATS, and that is what the cube
    bridge buys.
    """
    parent = list(range(n_cards + n_fmts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c, f in zip(ci, fi):
        a, b = find(c), find(n_cards + f)
        if a != b:
            parent[a] = b
    roots = defaultdict(int)
    for c, f in zip(ci, fi):
        roots[find(c)] += 1
    best = max(roots, key=roots.get)
    keep = np.array([find(c) == best for c in ci])
    return keep


def fit(ci, fi, y, w, n_cards, n_fmts, model="scale", iters=60, tol=1e-9, verbose=True):
    """Weighted alternating least squares for y ~ scale[f]*strength[c] + offset[f].

    ALS rather than one big sparse solve: the design has ~12k card dummies x ~130 format dummies and
    the scale model is bilinear (not solvable in one pass anyway). Each half-step is a closed-form
    weighted least squares, so this is monotone in the weighted SSE.
    """
    # init: within-format z-score, averaged per card (a scale-free starting guess)
    a = np.zeros(n_cards)
    fm = np.zeros(n_fmts)
    fs = np.ones(n_fmts)
    for f in range(n_fmts):
        m = fi == f
        if m.sum() > 1:
            ww = w[m]
            mu = (ww * y[m]).sum() / ww.sum()
            sd = math.sqrt(max(((ww * (y[m] - mu) ** 2).sum() / ww.sum()), 1e-12))
            fm[f], fs[f] = mu, sd
    z = (y - fm[fi]) / np.maximum(fs[fi], 1e-9)
    num = np.bincount(ci, weights=w * z, minlength=n_cards)
    den = np.bincount(ci, weights=w, minlength=n_cards)
    a = num / np.maximum(den, 1e-12)

    s = np.ones(n_fmts)
    b = np.zeros(n_fmts)
    prev = np.inf
    for it in range(iters):
        # --- format step: per-format weighted OLS of y on a (slope+intercept, or intercept only)
        for f in range(n_fmts):
            m = fi == f
            ww, yy, aa = w[m], y[m], a[ci[m]]
            sw = ww.sum()
            if model == "additive" or m.sum() < 3:
                s[f] = 1.0
                b[f] = (ww * (yy - aa)).sum() / max(sw, 1e-12)
                continue
            ma = (ww * aa).sum() / sw
            my = (ww * yy).sum() / sw
            cov = (ww * (aa - ma) * (yy - my)).sum()
            var = (ww * (aa - ma) ** 2).sum()
            s[f] = cov / var if var > 1e-12 else 1.0
            b[f] = my - s[f] * ma
        # --- card step
        sc = s[fi]
        num = np.bincount(ci, weights=w * sc * (y - b[fi]), minlength=n_cards)
        den = np.bincount(ci, weights=w * sc * sc, minlength=n_cards)
        a = num / np.maximum(den, 1e-12)
        # gauge fix: strength has mean 0 / sd 1 (scale+offset are free to absorb it)
        aw = np.bincount(ci, weights=w, minlength=n_cards)
        mu = (aw * a).sum() / aw.sum()
        sd = math.sqrt(max((aw * (a - mu) ** 2).sum() / aw.sum(), 1e-12))
        if model == "scale":
            a = (a - mu) / sd
        resid = y - (s[fi] * a[ci] + b[fi])
        sse = float((w * resid ** 2).sum())
        if verbose and (it < 3 or it % 10 == 0):
            print(f"    iter {it:3d}  weighted SSE {sse:.6f}", flush=True)
        if abs(prev - sse) < tol * max(abs(prev), 1.0):
            break
        prev = sse
    # sign gauge: strength should correlate positively with raw within-format z
    if np.corrcoef(a[ci], z)[0, 1] < 0:
        a, s = -a, -s
    return a, s, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", type=Path, default=ROOT / "data/17lands/card_stats_all.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/card_strength.jsonl")
    ap.add_argument("--target", default="gih_wr", choices=list(TARGETS))
    ap.add_argument("--model", default="scale", choices=["scale", "additive"])
    ap.add_argument("--events", nargs="+", default=["PremierDraft", "TradDraft"])
    ap.add_argument("--min-n", type=int, default=200, help="min games/picks behind a (card,format) cell")
    ap.add_argument("--logit", action="store_true", help="model logit(y) instead of y (win-rate targets)")
    ap.add_argument("--holdout", type=float, default=0.10, help="fraction of MULTI-format cells held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-n", type=int, default=25)
    args = ap.parse_args()

    (ci, fi, y, n), cards, formats = load_cells(args.stats, args.target, args.min_n, set(args.events))
    inv_card = {v: k for k, v in cards.items()}
    inv_fmt = {v: k for k, v in formats.items()}
    print(f"{len(y)} (card,format) cells | {len(cards)} cards | {len(formats)} formats "
          f"| target={args.target} model={args.model}", flush=True)

    keep = largest_component(ci, fi, len(cards), len(formats))
    if keep.sum() < len(keep):
        print(f"  largest connected component keeps {keep.sum()}/{len(keep)} cells", flush=True)
    ci, fi, y, n = ci[keep], fi[keep], y[keep], n[keep]

    if args.logit and args.target in ("gih_wr", "gnd_wr", "gp_wr"):
        y = logit(y)
    # precision weight: a win rate from n games has variance ~ p(1-p)/n, so weight ~ n
    w = n.astype(float)

    n_per_card = np.bincount(ci, minlength=len(cards))
    multi = n_per_card[ci] >= 2
    print(f"  {int((n_per_card >= 2).sum())} cards appear in 2+ formats "
          f"({multi.sum()} cells) -- these are what identify the offsets", flush=True)

    # ---------------- held-out evaluation on BRIDGE cells only ----------------
    # Holding out a single-format card's only cell is untestable (its strength is then unidentified),
    # so the honest test is: hide one measurement of a multi-format card and predict it from the
    # OTHER formats' measurements + this format's fitted offset. That is exactly the cross-set
    # transfer the embedding will rely on.
    rng = np.random.default_rng(args.seed)
    test = np.zeros(len(y), bool)
    if args.holdout > 0:
        cand = np.where(multi)[0]
        rng.shuffle(cand)
        sel = cand[:int(len(cand) * args.holdout)]
        # never orphan a card: keep at least 2 cells per card in train
        left = n_per_card[ci].astype(float).copy()
        for i in sel:
            if left[i] > 2:
                test[i] = True
                left[ci == ci[i]] -= 1
    tr = ~test
    print(f"  holdout: {test.sum()} cells / train {tr.sum()}", flush=True)

    if test.sum():
        a_tr, s_tr, b_tr = fit(ci[tr], fi[tr], y[tr], w[tr], len(cards), len(formats),
                               args.model, verbose=False)
        pred = s_tr[fi[test]] * a_tr[ci[test]] + b_tr[fi[test]]
        obs = y[test]
        # baselines: (1) format mean only -- i.e. "no card information at all";
        #            (2) card's raw mean across its other formats -- i.e. "ignore the renormalisation"
        fmean = np.array([(w[tr][fi[tr] == f] * y[tr][fi[tr] == f]).sum()
                          / max(w[tr][fi[tr] == f].sum(), 1e-12) for f in range(len(formats))])
        cmean = np.bincount(ci[tr], weights=w[tr] * y[tr], minlength=len(cards)) / \
            np.maximum(np.bincount(ci[tr], weights=w[tr], minlength=len(cards)), 1e-12)

        def rmse(p):
            return float(np.sqrt(np.mean((p - obs) ** 2)))
        r_fmt, r_raw, r_mdl = rmse(fmean[fi[test]]), rmse(cmean[ci[test]]), rmse(pred)
        print(f"\n=== held-out prediction of a card's value in an UNSEEN format ===")
        print(f"  format mean only (no card info) RMSE {r_fmt:.4f}")
        print(f"  card's raw mean elsewhere        RMSE {r_raw:.4f}   ({100*(1-r_raw/r_fmt):+.1f}% vs fmt mean)")
        print(f"  {args.model+' fixed effects':32s} RMSE {r_mdl:.4f}   ({100*(1-r_mdl/r_fmt):+.1f}% vs fmt mean)")
        print(f"  corr(pred, obs) = {np.corrcoef(pred, obs)[0,1]:+.3f}")
        if r_mdl >= r_raw:
            print("  WARNING: the fitted model does not beat naive cross-format averaging -- the")
            print("           set offsets are not buying anything; do not trust the scale below.")

    # ---------------- full fit ----------------
    print(f"\nfitting on all {len(y)} cells...", flush=True)
    a, s, b = fit(ci, fi, y, w, len(cards), len(formats), args.model)
    resid = y - (s[fi] * a[ci] + b[fi])
    ss_tot = float((w * (y - (w * y).sum() / w.sum()) ** 2).sum())
    r2 = 1 - float((w * resid ** 2).sum()) / ss_tot
    print(f"  weighted R^2 = {r2:.4f}")

    # per-card standard error, then empirical-Bayes shrinkage.
    # WHY SHRINK: ranking by a noisy estimate is a winner's curse -- the top of the list fills with
    # low-n cards that got lucky. Shrinking by tau^2/(tau^2+se^2) is what makes the ordering honest.
    phi = float((w * resid ** 2).sum()) / max(len(y) - len(cards) - 2 * len(formats), 1)
    info = np.bincount(ci, weights=w * s[fi] ** 2, minlength=len(cards))
    se = np.sqrt(phi / np.maximum(info, 1e-12))
    var_a = float(np.var(a[n_per_card > 0]))
    tau2 = max(var_a - float(np.mean(se[n_per_card > 0] ** 2)), 1e-6)
    shrunk = a * (tau2 / (tau2 + se ** 2))
    print(f"  strength sd {math.sqrt(var_a):.3f} | median se {np.median(se[n_per_card>0]):.3f} "
          f"| signal share tau^2/(tau^2+se^2) median "
          f"{np.median((tau2/(tau2+se**2))[n_per_card>0]):.3f}")

    # ---------------- format offsets: the thing the user asked about ----------------
    print(f"\n=== format offsets (what gets SUBTRACTED; higher = the format inflates {args.target}) ===")
    order = np.argsort(-b)
    rows = [(inv_fmt[f], b[f], s[f], int((fi == f).sum())) for f in order]
    print(f"  {'offset':>8s} {'scale':>7s} {'cells':>6s}  format")
    for nm, off, sc, k in rows[:8]:
        print(f"  {off:8.4f} {sc:7.3f} {k:6d}  {nm}")
    print("   ...")
    for nm, off, sc, k in rows[-8:]:
        print(f"  {off:8.4f} {sc:7.3f} {k:6d}  {nm}")

    # the specific comparison that motivated this: a strong set vs a weak one
    def fmt_row(tag):
        hits = [(nm, off, sc) for nm, off, sc, _ in rows if nm.startswith(tag + "|")]
        return hits[0] if hits else None
    print("\n  sanity -- mean fitted STRENGTH of each set's cards (post-offset, comparable across sets):")
    by_set = defaultdict(list)
    for c, f in zip(ci, fi):
        by_set[inv_fmt[f].split("|")[0]].append(a[c])
    ms = sorted(((k, float(np.mean(v)), len(v)) for k, v in by_set.items()), key=lambda x: -x[1])
    for k, v, cnt in ms[:6]:
        print(f"    {k:6s} {v:+.3f}  ({cnt} cells)")
    print("     ...")
    for k, v, cnt in ms[-6:]:
        print(f"    {k:6s} {v:+.3f}  ({cnt} cells)")

    # ---------------- card ranking ----------------
    ranked = sorted(range(len(cards)), key=lambda c: -shrunk[c])
    ranked = [c for c in ranked if n_per_card[c] > 0]

    def show(title, idxs):
        print(f"\n=== {title} ===")
        print(f"  {'strength':>9s} {'shrunk':>8s} {'se':>6s} {'fmts':>5s}  card")
        for c in idxs:
            print(f"  {a[c]:+9.3f} {shrunk[c]:+8.3f} {se[c]:6.3f} {n_per_card[c]:5d}  {inv_card[c]}")

    show(f"TOP {args.top_n} cards on the common scale", ranked[:args.top_n])
    show(f"BOTTOM {args.top_n}", ranked[-args.top_n:])

    # where do the actual known-broken cards land? the ground truth this whole exercise must respect
    probes = ["Black Lotus", "Ancestral Recall", "Time Walk", "Mox Sapphire", "Mox Jet", "Sol Ring",
              "Force of Will", "Wrenn and Six", "Tinker", "Demonic Tutor", "Swords to Plowshares",
              "Brainstorm", "Lightning Bolt", "Counterspell", "Shock", "Divination", "Giant Growth"]
    rank_of = {inv_card[c]: i + 1 for i, c in enumerate(ranked)}
    print(f"\n=== probes (rank out of {len(ranked)}) ===")
    for p in probes:
        if p in cards and n_per_card[cards[p]] > 0:
            c = cards[p]
            print(f"  #{rank_of[p]:5d}  {a[c]:+7.3f} (shrunk {shrunk[c]:+.3f}, {n_per_card[c]} fmts)  {p}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for c in ranked:
            fh.write(json.dumps({
                "card": inv_card[c], "target": args.target, "model": args.model,
                "strength": float(a[c]), "strength_shrunk": float(shrunk[c]), "se": float(se[c]),
                "n_formats": int(n_per_card[c]),
                "n_obs": float(np.bincount(ci, weights=n, minlength=len(cards))[c]),
            }) + "\n")
    print(f"\nwrote {len(ranked)} cards -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
