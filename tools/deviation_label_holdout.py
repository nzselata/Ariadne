"""Does a bootstrapped (TD-lambda) value head make a BETTER deviation label than the playing net's?

The loop labels every deviation `A = V(replay @ dev_turn+H) - V(base @ dev_turn+H)`, reading V from
`value.npy` -- the playing net's own head. This asks whether refitting that head first, with a
bootstrapped target, makes the same label agree better with what actually happened.

    .venv\\Scripts\\python.exe -m tools.deviation_label_holdout --corpus data/az/c_p5pilot_g052 \\
        --init checkpoints/p5pilot/gen051.pt --modes none,mc,lam:0.9

Split DEALS into fit / held. Fit the value head on rows from fit-side games ONLY (every game a held
deal touches -- its base AND its replays -- is excluded), then build the label on held deals and
score it against the realised outcome difference.

*** THE LABEL SCORED HERE IS A PURE V-DIFFERENCE AT A FIXED H, SO THE SCORE IS NOT CIRCULAR. ***
A lambda-RETURN label contains `outcome_adv` by construction and drives sign agreement to 1.0.
Here lambda is the FIT target only; the label never sees
an outcome. Mode "none" is the control: no fit at all, value.npy as the loop reads it today.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.layout import LAYOUT_HASH                              # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus                          # noqa: E402
from mtg_az.rnad_feed import NetFeed                               # noqa: E402
from tools import train_rnad as T                                  # noqa: E402
from tools import train_rollout as R                               # noqa: E402


def deal_games(tsv: Path) -> dict:
    """deal -> every game id that deal touches (base game plus every replay)."""
    out = {}
    with tsv.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.setdefault(int(r["deal"]), set()).add(int(r["game"]))
    return out


def agree_vec(D, keep: np.ndarray) -> np.ndarray:
    """Per-DECISIVE-deviation: did the label's sign match the realised outcome? (for the paired test)"""
    a, o = D["adv"][keep], D["adv_outcome"][keep]
    dec = o != 0
    return (np.sign(a[dec]) == np.sign(o[dec])).astype(np.int8)


def score(D, keep: np.ndarray) -> dict | None:
    if not keep.any():
        return None                 # disjoint fit corpus: there is no "fit side" of the graded one
    """Agreement of the graded label with the realised outcome, on the kept deviations."""
    a, o = D["adv"][keep].astype(np.float64), D["adv_outcome"][keep].astype(np.float64)
    dec = o != 0
    n_dec = int(dec.sum())
    agree = float(np.mean(np.sign(a[dec]) == np.sign(o[dec]))) if n_dec else float("nan")
    return {"n": int(len(a)), "n_decisive": n_dec,
            "corr": round(float(np.corrcoef(a, o)[0, 1]), 4) if len(a) > 1 else None,
            "sign_agree": round(agree, 4),
            # se of a binomial rate -- the number that says whether two arms are distinguishable
            "se": round(float(np.sqrt(0.25 / n_dec)), 4) if n_dec else None,
            "label_sd": round(float(a.std()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True, help="the corpus whose deviations are GRADED")
    ap.add_argument("--fit-corpus", type=Path, default=None,
                    help="fit V on THIS corpus instead of --corpus. A pure self-play corpus with "
                         "DISJOINT deals (tools/collect_value_corpus.py) shares nothing with what it "
                         "grades, so no holdout is needed and ALL deviations become the test set")
    ap.add_argument("--init", type=Path, required=True, help="the net that PLAYED the corpus")
    ap.add_argument("--modes", default="none,mc,lam:0.9",
                    help="'none' = no refit (value.npy, what the loop does today)")
    ap.add_argument("--horizons", default="2,4", help="the H of the V-difference label")
    ap.add_argument("--epochs", type=int, default=2000, help="a CAP -- the fit early-stops")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--tail-v", action="store_true",
                    help="also score the seat's last V when the game ended inside H")
    ap.add_argument("--fit-rows", default="all", choices=["all", "base"],
                    help="'all' fits on every fit-side row -- but most of a rollout corpus is REPLAY "
                         "games, near-duplicates of the base games differing at one decision, so "
                         "each base prefix is seen several times with mostly-identical labels. 'base' "
                         "fits on base games only. Both legs of the SCORED label stay out-of-sample "
                         "either way (held deals), so this varies the fit set and nothing else")
    ap.add_argument("--max-rows", type=int, default=700_000,
                    help="rows cached for the fit. OUR value head is 1024->512->1 = ~525k params, "
                         "not Root's ~4.8k, so its 300k default would leave the fit UNDERdetermined; "
                         "the cached trunk features grow linearly with this, so it is bounded by memory")
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    mine = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = RnadCorpus(mine.corpus, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, dev, corpus, ROOT / "data/az/card_matrix.bin")
    tsv = mine.corpus / "rollouts.tsv"

    # The fit corpus is a SEPARATE one when --fit-corpus is given. Both must carry the same layout
    # and card matrix or the net means different things on each, and every number below would be
    # comparing two functions rather than two fits.
    fit_corpus, fit_feed = corpus, feed
    if mine.fit_corpus is not None:
        fit_corpus = RnadCorpus(mine.fit_corpus, expect_layout_hash=LAYOUT_HASH)
        if fit_corpus.fmt.get("card_matrix") != corpus.fmt.get("card_matrix"):
            raise SystemExit("card_matrix differs: fit %s vs graded %s -- the same weights would "
                             "mean different cards on each corpus"
                             % (fit_corpus.fmt.get("card_matrix"), corpus.fmt.get("card_matrix")))
        fit_feed = NetFeed(torch, dev, fit_corpus, ROOT / "data/az/card_matrix.bin")

    dg = deal_games(tsv)
    deals = np.array(sorted(dg))
    rng = np.random.default_rng(mine.seed)
    if mine.fit_corpus is not None:
        # Disjoint corpora: nothing to hold out, so EVERY deviation is scored. That is the whole
        # point -- several times the decisive pairs a deal holdout leaves.
        held_deals = set(deals.tolist())
    else:
        held_deals = set(rng.choice(deals, size=int(round(len(deals) * mine.holdout_frac)),
                                    replace=False).tolist())
    held_games = set().union(*[dg[d] for d in held_deals])
    # Fit rows: every corpus row whose game no held deal touches. A held deal's REPLAY games have to
    # go too -- the label reads V on replay rows, so fitting on them would leak the held side.
    base_games = set()
    with tsv.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] == "0":
                base_games.add(int(r["game"]))
    if mine.fit_corpus is not None:
        fit_rows = np.arange(len(fit_corpus.game))       # a disjoint corpus: use all of it
    else:
        ok = ~np.isin(corpus.game, list(held_games))
        if mine.fit_rows == "base":
            ok &= np.isin(corpus.game, list(base_games))
        fit_rows = np.flatnonzero(ok)
    n_games = len(np.unique(corpus.game))
    print("deals %d -> held %d (%d of %d games held); corpus is %d base + %d replay games (%.0f%% replay)"
          % (len(deals), len(held_deals), len(held_games), n_games, len(base_games),
             n_games - len(base_games), 100.0 * (n_games - len(base_games)) / max(1, n_games)), flush=True)
    print("FIT on %s: %d rows over %d games%s"
          % (mine.fit_corpus.name if mine.fit_corpus else ("%s (fit-rows=%s)" % (mine.corpus.name, mine.fit_rows)),
             len(fit_rows), len(np.unique(fit_corpus.game[fit_rows])),
             "  [DISJOINT -- every deviation is scored]" if mine.fit_corpus else ""), flush=True)

    _ck = torch.load(mine.init, map_location=dev, weights_only=False)
    init_sd = _ck["model_state_dict"]
    horizons = [int(h) for h in mine.horizons.split(",") if h]
    out = []
    agree = {}                    # (mode, H) -> per-decisive-pair agreement, for the paired test
    purev = {}                    # (mode, H) -> per-decisive-pair "both legs read a real V"
    for mode in [m for m in mine.modes.split(",") if m]:
        vals = None
        fit = None
        if mode != "none":
            net = T.build_net(corpus, feed, dev, int(_ck.get("trunk_depth", 3)),
                              int(_ck.get("hidden_dim", 1024)))
            net.load_state_dict(copy.deepcopy(init_sd))      # a fresh head for every mode
            net.train()
            # Fit on the FIT corpus/feed; score V on the GRADED one. With --fit-corpus those are
            # different objects, and mixing them up would silently score the head on its own
            # training data -- the exact failure this whole tool exists to avoid.
            fit = R.fit_value_head(net, fit_corpus, fit_feed, fit_rows, mine.epochs, mine.lr, dev,
                                   np.random.default_rng(mine.seed), mode=mode,
                                   patience=mine.patience, max_rows=mine.max_rows)
            net.eval()
            vals = R._succ_values(net, corpus, feed, np.arange(len(corpus.game)), dev)
            print("  [%s] fit: %d epochs, held-out outcome MSE %.4f -> %.4f, V sd %s"
                  % (mode, fit["epochs"], fit["held_outcome_mse_before"],
                     fit["held_outcome_mse_best"], fit.get("v_sd")), flush=True)
        # ---- WHY diagnostic 1: MEMORISATION. V's own outcome MSE on games it was fit on vs games
        # it never saw. value.npy saw no fit/held split at all, so its gap is the control: any gap
        # the refit head has ON TOP of that one is recall of the outcomes it trained on.
        _v = vals if vals is not None else np.asarray(np.load(mine.corpus / "value.npy"))
        _res = corpus.result.astype(np.float64)
        _hmask = np.isin(corpus.game, list(held_games))
        if mine.fit_corpus is not None:
            # Disjoint: the "fit side" is the OTHER corpus entirely. Score V there with the same
            # head to get the in-sample number the gap is measured against.
            _vf = (R._succ_values(net, fit_corpus, fit_feed, fit_rows, dev).astype(np.float64)
                   if vals is not None else None)
            mse_fit = float(((_vf - fit_corpus.result.astype(np.float64)[fit_rows]) ** 2).mean()) \
                if _vf is not None else float("nan")
        else:
            mse_fit = float(((_v[~_hmask] - _res[~_hmask]) ** 2).mean())
        mse_held = float(((_v[_hmask] - _res[_hmask]) ** 2).mean())
        print("  [%s] V outcome MSE: fit-corpus %.4f  GRADED corpus %.4f  GAP %+.4f  (V sd %.3f)"
              % (mode, mse_fit, mse_held, mse_held - mse_fit, float(_v.std())), flush=True)
        for H in horizons:
            D = R.load_deviations(corpus, tsv, horizon=H, values=vals, tail_v=mine.tail_v)
            hm = np.array([d in held_deals for d in D["deal"]])
            row = {"mode": mode, "H": H, "held": score(D, hm), "fit_arm": score(D, ~hm)}
            agree[(mode, H)] = agree_vec(D, hm)
            purev[(mode, H)] = D["pure_v"][hm][D["adv_outcome"][hm] != 0]
            # ---- WHY diagnostic 2: SNR. A deviation that did NOT change the winner should get a
            # SMALL label; one that did should get a large one. |label| on decisive / |label| on
            # non-decisive is therefore a signal-to-noise ratio that needs no outcome in the label.
            for side, msk in (("held", hm), ("fit", ~hm)):
                if not msk.any():
                    row["snr_" + side] = row["noise_" + side] = float("nan")
                    continue
                a, o = np.abs(D["adv"][msk]), D["adv_outcome"][msk]
                sig, noi = a[o != 0].mean(), a[o == 0].mean()
                row["snr_" + side] = round(float(sig / max(noi, 1e-9)), 3)
                row["noise_" + side] = round(float(noi), 4)
            # *** THE CIRCULARITY CHECK. *** Sign agreement on decisive deviations whose label came
            # from V on BOTH legs, versus on all of them. A larger H ends more games inside the
            # window, and an outcome fallback on a decisive deviation is right by construction, so a
            # rising headline number with a FALLING pure-V share is an artifact, not a better label.
            pv, o = D["pure_v"][hm], D["adv_outcome"][hm]
            a = D["adv"][hm]
            dec = o != 0
            npv = int((dec & pv).sum())
            pure_sign = (float(np.mean(np.sign(a[dec & pv]) == np.sign(o[dec & pv])))
                         if npv else float("nan"))
            row["pure_v_share_decisive"] = round(float((dec & pv).sum() / max(1, dec.sum())), 4)
            row["pure_sign"], row["n_pure"] = round(pure_sign, 4), npv
            print("       H=%d PURE-V ONLY: sign %.4f on %d of %d decisive (%.0f%% pure)  "
                  "[headline %.4f]"
                  % (H, pure_sign, npv, int(dec.sum()), 100 * row["pure_v_share_decisive"],
                     row["held"]["sign_agree"]), flush=True)
            print("       H=%d SNR |label| decisive/non-decisive:  scored %.3f (noise %.4f)   "
                  "fit %.3f (noise %.4f)"
                  % (H, row["snr_held"], row["noise_held"], row["snr_fit"], row["noise_fit"]),
                  flush=True)
            out.append(row)
            h, t = row["held"], row["fit_arm"]
            print("  %-8s H=%d  SCORED corr %+.4f sign %.4f +-%.4f (n_dec %d)   | in-fit sign %s"
                  % (mode, H, h["corr"], h["sign_agree"], h["se"], h["n_decisive"],
                     "n/a (disjoint)" if t is None else "%.4f" % t["sign_agree"]),
                  flush=True)
    # ---- McNemar, paired on the SAME held decisive deviations.
    # The arms are scored on one fixed set of pairs, so only the deviations where the two labels
    # DISAGREE carry information; the rest cancel. The unpaired se printed above is the wrong
    # yardstick here and is far too wide.
    base = [m for m in [r["mode"] for r in out] if m == "none"]
    if base:
        print("\nMcNemar vs 'none' (paired on the same held decisive deviations):")
        for (m, H), v in agree.items():
            if m == "none":
                continue
            b = agree[("none", H)]
            only_base = int(((b == 1) & (v == 0)).sum())     # none right, refit wrong
            only_new = int(((b == 0) & (v == 1)).sum())      # refit right, none wrong
            n = only_base + only_new
            # exact two-sided binomial p under H0: discordant pairs split 50/50
            from math import comb
            k = min(only_base, only_new)
            p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)) if n else 1.0
            print("  %-8s H=%d  none-only-right %3d   refit-only-right %3d   p=%.4f  %s"
                  % (m, H, only_base, only_new, p,
                     "REFIT WORSE" if only_base > only_new and p < 0.05 else
                     ("REFIT BETTER" if only_new > only_base and p < 0.05 else "n.s.")), flush=True)
    # ---- The HORIZON comparison, paired the same way. If a different horizon is better on
    # identical pairs that is a shippable change with no refit involved at all.
    hs = sorted({H for (_, H) in agree})
    if len(hs) > 1:
        # *** ONE FIXED SAMPLE ACROSS ALL HORIZONS. *** Scoring each H on its own pure-V subset
        # compares different populations -- the deviations dropped at large H are the SHORT games.
        # Intersecting the masks holds the sample fixed so only the label changes.
        print("\nMcNemar across HORIZONS (same deviations, same V):")
        from math import comb
        for m in dict.fromkeys(m for (m, _) in agree):
            common = np.logical_and.reduce([purev[(m, H)] for H in hs])
            print("  [%s] fixed pure-V sample across H %s: %d of %d decisive" %
                  (m, hs, int(common.sum()), len(common)))
            for H in hs:
                v = agree[(m, H)][common]
                print("      H=%d  sign %.4f on the FIXED sample" % (H, float(v.mean())), flush=True)
            b = agree[(m, hs[0])][common]
            for H in hs[1:]:
                v = agree[(m, H)][common]
                lo_only = int(((b == 1) & (v == 0)).sum())
                hi_only = int(((b == 0) & (v == 1)).sum())
                n = lo_only + hi_only
                k = min(lo_only, hi_only)
                p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)) if n else 1.0
                print("      H=%d vs H=%d on FIXED sample: %d vs %d  p=%.4f  %s"
                      % (hs[0], H, lo_only, hi_only, p,
                         "H=%d BETTER" % H if hi_only > lo_only and p < 0.05 else
                         ("H=%d BETTER" % hs[0] if lo_only > hi_only and p < 0.05 else "n.s.")),
                      flush=True)
            b = agree[(m, hs[0])]
            for H in hs[1:]:
                v = agree[(m, H)]
                lo_only = int(((b == 1) & (v == 0)).sum())
                hi_only = int(((b == 0) & (v == 1)).sum())
                n = lo_only + hi_only
                k = min(lo_only, hi_only)
                p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)) if n else 1.0
                print("  %-8s H=%d vs H=%d:  H%d-only-right %3d   H%d-only-right %3d   p=%.4f  %s"
                      % (m, hs[0], H, hs[0], lo_only, H, hi_only, p,
                         "H=%d BETTER" % H if hi_only > lo_only and p < 0.05 else
                         ("H=%d BETTER" % hs[0] if lo_only > hi_only and p < 0.05 else "n.s.")),
                      flush=True)
    print()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
