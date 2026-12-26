"""What does a card's measured value say that its FEATURES cannot? One residual per card.

*** WHY A RESIDUAL AND NOT wwd ITSELF. *** The card vector generalises: shared labels (creature,
flying, stats) are learned from hundreds of cards and transfer. What it cannot do is price a card
whose value lives in a label almost nothing else carries. Many of the labels active among the cards
with enough games to fit on **fire on only one or two cards**. `S:Continuous:control` -- the whole
of what makes Mind Control a bomb -- fires on exactly ONE.
A weight on a singleton is memorisation, and cross-validation correctly refuses to fit it, so a
ridge prices Mind Control near neutral when it is a bomb, and Unholy Strength as mildly positive
when it is a liability. The net behaves the same way, for the same reason.

Feeding wwd in as an input would work but would also let the net ignore the features and read the
table for every card. The residual splits the job: features explain what generalises, this explains
the rest, and a card the features already price correctly gets a residual near zero.

    residual(c) = wwd(c) - ridge_oof(c)          shrunk toward 0 by support

*** OUT-OF-FOLD, OR THE RESIDUAL IS A LIE. *** An in-sample residual is shrunk by the fit itself --
the ridge has already bent toward the card -- so it understates exactly the cards this exists for.
Predictions here come from the fold that did not see the card.

*** SHRINKAGE, BECAUSE A RESIDUAL IS A MEASUREMENT. *** wwd on a few hundred games is noise next to
wwd on tens of thousands. Each residual is multiplied by n/(n+HALF), the standard empirical-Bayes weight, so a
thinly-supported card contributes a fraction of its apparent residual rather than its full noise.

*** THE CIRCULARITY IS REAL AND MUST BE WATCHED. *** wwd is measured from OUR games, so a card the
pilot plays badly gets a negative residual, the drafter stops taking it, and the estimate never
recovers -- a card the pilot cannot play well looks bad and so is never played. This
table is therefore emitted with its support and refreshed from the running loop's own wwd, never
frozen: a card whose residual is large and negative on thin support is a candidate for forcing,
not a settled verdict.

    .venv\\Scripts\\python.exe -m tools.build_card_residual \\
        --wwd data/az/p5/wwd.tsv --support data/az/p5/wwd_support.tsv \\
        --matrix data/az/card_embeddings_script_pruned.bin \\
        --cards data/az/m10m15_cards.txt --out data/az/p5/card_residual.tsv
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_matrix(path: Path) -> tuple[dict[str, int], np.ndarray]:
    blob = path.read_bytes()
    off = 0
    n, dim = struct.unpack_from(">ii", blob, off)
    off += 8
    idx: dict[str, int] = {}
    mat = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        (nl,) = struct.unpack_from(">i", blob, off)
        off += 4
        idx[blob[off:off + nl].decode("utf-8", "replace").lower()] = i
        off += nl
        mat[i] = np.frombuffer(blob, dtype=">f4", count=dim, offset=off)
        off += 4 * dim
    return idx, mat


def read_tsv(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        name, _, val = line.partition("\t")
        if val:
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wwd", type=Path, required=True)
    ap.add_argument("--support", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--cards", type=Path, default=None, help="restrict to these names")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-games", type=int, default=1000, help="fit the ridge on cards above this")
    ap.add_argument("--support-cum", type=Path, default=None,
                    help="CUMULATIVE (never-decayed) sightings, default <support>_cum.tsv. "
                         "Shrinkage is a statement about ESTIMATE PRECISION, which is a coverage "
                         "fact and must not decay -- using the decayed count made bad cards "
                         "OSCILLATE: negative residual -> avoided -> support decays -> shrinkage "
                         "rises -> residual -> 0 -> the features rehabilitate it -> picked again.")
    ap.add_argument("--no-ratchet", action="store_true",
                    help="disable the high-water floor on support (see below)")
    ap.add_argument("--rarity", type=Path, default=ROOT / "data" / "card_rarity.tsv",
                    help="card<TAB>rarity. Shrinkage is PER RARITY: rarer cards vary more, so the "
                         "same sample size carries more signal for them.")
    ap.add_argument("--tau-common", type=float, default=0.019)
    ap.add_argument("--tau-uncommon", type=float, default=0.027)
    ap.add_argument("--tau-rare", type=float, default=0.031)
    ap.add_argument("--tau-mythic", type=float, default=0.040)
    ap.add_argument("--ease-gens", type=float, default=5.0,
                    help="ramp the NEWLY-priced (previously zeroed) cards in over this many "
                         "invocations. Moving hundreds of cards' representation at once is a "
                         "step change that can destabilise a running loop.")
    ap.add_argument("--se-scale", type=float, default=0.5,
                    help="c in SE = c/sqrt(n) for a card's win-when-drawn. Below 1 because the "
                         "averaged quantity is `won - leave-one-out deck baseline`, not a +-1 "
                         "outcome; assuming c=1 over-shrinks every card, since half = c^2/tau^2.")
    ap.add_argument("--se-ramp-gens", type=float, default=5.0,
                    help="interpolate c from 1.0 (the old assumption) down to --se-scale over this "
                         "many invocations, on its own counter. Quadrupling every card's residual "
                         "in one step is a step change that can destabilise a running loop.")
    ap.add_argument("--half", type=float, default=2000.0,
                    help="shrinkage half-weight: a card with this many games keeps half its residual")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format-file", type=Path, default=None,
                    help="a constructed format (Forge's format file): its legal non-basic cards are --cards and their "
                         "rarities come from Forge's edition files, not --rarity")
    ap.add_argument("--value-out", type=Path, default=None,
                    help="also write every card's VALUE, the feature prediction plus its shrunk residual, for every "
                         "card in --cards with a matrix row: a card with no wwd at all is priced by its features alone")
    a = ap.parse_args()

    idx, mat = read_matrix(a.matrix)
    fmt_cards, fmt_rarity = None, {}
    if a.format_file:
        from tools.merge_constructed_decks import BASICS, legal_cards
        legal, _ = legal_cards(a.format_file, fmt_rarity)
        fmt_cards = sorted({v for v in legal.values() if v.lower() not in BASICS})
        print(f"format {a.format_file.stem}: {len(fmt_cards)} legal non-basic cards, "
              f"{sum(1 for n in fmt_cards if n.lower() in idx)} with a matrix row", flush=True)
    # *** THE RAW MEANS, NOT THE SHRUNK TABLE. *** card_play_rates writes wwd.tsv shrunk toward each
    # rarity's mean for the consumers that use it directly, and the raw means beside it. This builder
    # shrinks the RESIDUAL toward the feature prediction; given the shrunk table, a thin card's residual
    # would be (rarity mean - prediction), a statement about the rarity rather than the card.
    raw_path = a.wwd.with_name("wwd_raw.tsv")
    wwd_src = raw_path if raw_path.exists() else a.wwd
    wwd, sup = read_tsv(wwd_src), read_tsv(a.support)
    print(f"win-when-drawn from {wwd_src.name}: {len(wwd)} cards", flush=True)
    cards = (fmt_cards if fmt_cards is not None else
             [l.strip() for l in a.cards.read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")] if a.cards else list(wwd))
    names = [n for n in cards if n in wwd and n.lower() in idx]
    fit = [n for n in names if sup.get(n, 0.0) >= a.min_games]
    print(f"{len(names)} cards with wwd and a matrix row; {len(fit)} above --min-games "
          f"{a.min_games} to fit on", flush=True)

    X = np.column_stack([np.stack([mat[idx[n.lower()]] for n in fit]).astype(np.float64),
                         np.ones(len(fit))])
    y = np.array([wwd[n] for n in fit])
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(fit))
    folds = np.array_split(order, a.folds)

    best = None
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        oof = np.zeros(len(fit))
        for f in folds:
            tr = np.setdiff1d(order, f)
            w = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ y[tr])
            oof[f] = X[f] @ w
        r2 = 1.0 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if best is None or r2 > best[0]:
            best = (r2, lam, oof)
    r2, lam, oof = best
    print(f"ridge lambda={lam}  OUT-OF-FOLD R2={r2:+.3f} "
          f"-- the features explain this much of wwd; the residual is the rest", flush=True)

    # The full-data fit is what prices cards OUTSIDE the fit set (too few games to trust their own
    # wwd): they get the model's prediction and a residual of 0, not a guess.
    w_full = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    resid = {n: float(y[i] - oof[i]) for i, n in enumerate(fit)}

    # *** PRICE EVERY CARD. A RESIDUAL OF 0 IS NOT NEUTRAL -- IT ASSERTS THE FEATURES ARE RIGHT. ***
    # Leaving cards below --min-games at exactly 0.0 zeroes a large share of the pool --
    # overwhelmingly RARES, which are exactly the cards whose features MISLEAD (expensive, lots of
    # text): a bad rare is then picked highly with nothing to contradict "big rare = good", and a
    # genuinely strong one is left underpriced. And decayed support SATURATES at
    # per_gen/(1-decay), so a rarely-seen card may NEVER cross --min-games, at any number of
    # generations. --min-games stays as the FIT-SET gate (do not regress on noise); every
    # other card now gets the full-data prediction and a SHRUNK residual.
    fitset = set(fit)
    for n in names:
        if n not in fitset:
            x = np.append(mat[idx[n.lower()]].astype(np.float64), 1.0)
            resid[n] = float(wwd[n] - x @ w_full)

    # *** SHRINKAGE IS BAYES, AND --half IS c^2/tau^2 -- NOT 1/tau^2. ***
    # The optimal weight on a noisy estimate is tau^2/(tau^2+SE^2) = n/(n + SE^2 n), and with
    # SE = c/sqrt(n) that is exactly the existing form with half = c^2/tau^2.
    #
    # *** c IS BELOW 1, AND ASSUMING 1.0 OVER-SHRINKS EVERY CARD. ***
    # c = 1 (half = 1/tau^2) is the SE you would get if each sighting contributed a +-1
    # observation. What is actually averaged is `won - leave-one-out deck baseline`, whose sd is
    # well below 1 (tools/wwd_bootstrap_se.py measures it) -- the baseline absorbs deck quality. Since
    # half = c^2/tau^2, the wrong c inflates half quadratically.
    #
    # The error is invisible from tau alone, because tau is calibrated from the OBSERVED residual
    # spread, which is right either way; only the noise scale is wrong. It shows up when the assumed
    # noise variance EXCEEDS the observed spread at every rarity, making the implied tau imaginary
    # and collapsing a marginal-likelihood fit to "it is all noise" (tools/residual_prior_ab.py).
    # A resampling bootstrap over whole GAMES gives a lower c (the two seats of a game are
    # anti-correlated); the default is the conservative choice and does not assume generations are
    # exchangeable.
    #
    # A single --half corresponds to one GLOBAL tau -- which over-shrinks rares and under-shrinks
    # commons, hence the per-rarity taus.
    tau_of = {"common": a.tau_common, "uncommon": a.tau_uncommon,
              "rare": a.tau_rare, "mythic": a.tau_mythic}
    rarity = dict(fmt_rarity)
    if not rarity and a.rarity and a.rarity.exists():
        for line in a.rarity.read_text(encoding="utf-8").splitlines()[1:]:
            f = line.split("	")
            if len(f) >= 2:
                rarity[f[0].strip()] = f[1].strip()
    # ease-in counter: ramp the newly-priced cards so their representations do not move in one step
    cpath = a.out.with_suffix(".rampcount")
    k = 1
    if cpath.exists():
        try:
            k = int(cpath.read_text().strip()) + 1
        except ValueError:
            k = 1
    cpath.write_text(str(k), encoding="utf-8")
    ramp = 1.0 if a.ease_gens <= 0 else min(1.0, k / a.ease_gens)

    # *** THE NOISE-SCALE CORRECTION GETS ITS OWN RAMP. ***
    # Dropping c from 1.0 to 0.5 quadruples every card's kept residual in ONE step -- a step change
    # of the shape that destabilises a running loop, and it moves EVERY card, not just the
    # previously-zeroed ones. So c is interpolated from 1.0 down to
    # --se-scale over --se-ramp-gens invocations, on its OWN counter: the ease-in above is a ramp on
    # the VALUE for newly-priced cards with its own schedule, and sharing a counter would
    # silently couple the two schedules.
    spath = a.out.with_suffix(".seramp")
    ks = 1
    if spath.exists():
        try:
            ks = int(spath.read_text().strip()) + 1
        except ValueError:
            ks = 1
    spath.write_text(str(ks), encoding="utf-8")
    se_frac = 1.0 if a.se_ramp_gens <= 0 else min(1.0, ks / a.se_ramp_gens)
    c_eff = 1.0 + (a.se_scale - 1.0) * se_frac

    # *** EFFECTIVE SUPPORT = the most precise this estimate has EVER been. ***
    # Three sources, strongest wins:
    #   decayed      -- what wwd_support.tsv holds; falls when a card stops being played
    #   cumulative   -- wwd_support_cum.tsv, never decayed (the correct precision measure)
    #   high-water   -- a ratchet on whatever we have seen, kept in a sidecar. Covers the
    #                   generations right after this change, when `cumulative` is still filling in.
    cum = {}
    cum_path = a.support_cum or a.support.with_name(a.support.stem + "_cum.tsv")
    if cum_path.exists():
        cum = read_tsv(cum_path)
    hw_path = a.out.with_suffix(".support_hw.tsv")
    hw = read_tsv(hw_path) if hw_path.exists() else {}
    eff_sup = {}
    for n in names:
        g = float(sup.get(n, 0.0))
        e = max(g, float(cum.get(n, 0.0)))
        if not a.no_ratchet:
            e = max(e, float(hw.get(n, 0.0)))
        eff_sup[n] = e
        hw[n] = e
    with hw_path.open("w", encoding="utf-8") as fh:
        for n in sorted(hw):
            fh.write(f"{n}\t{hw[n]:.0f}\n")
    _rat = sum(1 for n in names if eff_sup[n] > float(sup.get(n, 0.0)) + 0.5)
    print(f"effective support: cumulative file {'FOUND' if cum else 'absent'}, "
          f"{_rat} cards held above their decayed count by cumulative/high-water", flush=True)

    rows = []
    n_new = 0
    for n in names:
        g = float(sup.get(n, 0.0))
        raw = resid.get(n)
        if raw is None:                                # no wwd at all: genuinely nothing to say
            rows.append((n, 0.0, 0.0, g, 0))
            continue
        tau = tau_of.get(rarity.get(n, ""), 1.0 / (a.half ** 0.5))
        half = (c_eff * c_eff) / (tau * tau)
        shrunk = raw * (eff_sup[n] / (eff_sup[n] + half))
        if n not in fitset:                            # newly priced: ease it in
            shrunk *= ramp
            n_new += 1
        rows.append((n, shrunk, raw, g, 1))
    print(f"per-rarity shrinkage (SE = {c_eff:.3f}/sqrt(n), ramp {ks} of "
          f"{a.se_ramp_gens:.0f} -> c {a.se_scale:.2f}): "
          + "  ".join(f"{r} tau={t:.3f} half={(c_eff*c_eff)/(t*t):.0f}"
                      for r, t in tau_of.items()), flush=True)
    print(f"priced {n_new} cards BELOW --min-games that used to be zeroed; ease-in {ramp:.2f} "
          f"(invocation {k} of {a.ease_gens:.0f})", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as fh:
        fh.write("card\tresidual\traw_residual\tgames\thas_support\n")
        for n, s, raw, g, h in sorted(rows):
            fh.write(f"{n}\t{s:.6f}\t{raw:.6f}\t{g:.0f}\t{h}\n")

    vals = np.array([r[1] for r in rows if r[4]])
    print(f"wrote {a.out}: {len(rows)} cards, {int((vals != 0).sum())} with a residual, "
          f"sd {vals.std():.4f}, range {vals.min():+.4f}..{vals.max():+.4f}", flush=True)
    if a.value_out:
        shrunk_of = {r[0]: r[1] for r in rows}
        with a.value_out.open("w", encoding="utf-8") as fh:
            fh.write("card\tvalue\tprediction\tresidual\tgames\tmeasured\n")
            for n in cards:
                if n.lower() not in idx:
                    continue
                pred = float(np.append(mat[idx[n.lower()]].astype(np.float64), 1.0) @ w_full)
                s = shrunk_of.get(n, 0.0)
                fh.write(f"{n}\t{pred + s:.6f}\t{pred:.6f}\t{s:.6f}\t{sup.get(n, 0.0):.0f}\t{int(n in wwd)}\n")
        print(f"wrote {a.value_out}: every card's value, measured or predicted from its features", flush=True)

    big = sorted((r for r in rows if r[4]), key=lambda r: -abs(r[1]))[:10]
    print("largest residuals -- what the features get most wrong:")
    for n, s, raw, g, _ in big:
        print(f"   {n:<28}{s:+.4f}  (raw {raw:+.4f}, {g:.0f} games)")


if __name__ == "__main__":
    main()
