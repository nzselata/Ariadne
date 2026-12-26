"""Is a mulligan-v2 checkpoint fit to decide mulligans in OUR format? The offline gates, on held-out Forge games.

Scores a checkpoint with the v2 decision rule itself (mtg_az.mulligan_policy.MulliganPolicy: keep iff
keep(h, k) >= V(k), V(k) from Monte-Carlo fresh sevens per deck and play/draw) on a corpus written by
tools/extract_forge_mulligan.log_openers -- games never trained on. Gates:

  calibration   mean P(win) on KEPT sevens vs their actual win rate, and per land count
  price         model logit(kept 7) - logit(kept 6) vs the same difference in the outcomes
  rate          the rule's mulligan rate on every DEALT seven vs Forge's
  hump          the rule's keep rate by land count (and Forge's beside it)
  agreement     how often the rule and Forge make the same call; and, for hands the rule would
                mulligan but Forge KEPT, their actual win rate vs a mulligan's (the one observable
                counterfactual: if they win less than a mulligan does, the rule is right to throw them)

is_bo3 = 1: Forge shuffles hypergeometrically (the serving code's hard-coded 0.0 is Arena Bo1).

    python tools/gate_mulligan_forge.py --ckpt data/az/mulligan_v2_forge.pt --data data/az/forge_mulligan_holdout
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.mulligan_features import LAND_SLOT   # noqa: E402
from mtg_az.mulligan_v2_serving import build_policy   # noqa: E402

MAIN_AZ = Path(r"C:\Users\Nadav\Documents\Magic AI\data\az")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def deck_key(names) -> str:
    """The deck's identity as MulliganHead.java keys it: sorted names joined by '|'."""
    return "|".join(sorted(names))


def empirical_targets(corpus_dir: Path, tag: str = "M19W") -> dict:
    """(deck key, on_play) -> logit of the win rate of games where that seat MULLIGANED at k=0.

    P(win | mulligan) as it actually played out -- every later mulligan and the bottoming included --
    from games the head is not scored on.
    """
    z = np.load(corpus_dir / f"{tag}.Forge.npz")
    pool = json.loads((corpus_dir / f"{tag}.Forge.pool.json").read_text(encoding="utf-8"))["cards"]
    decks = [deck_key([pool[x] for x in row[row >= 0]]) for row in z["deck_cards"]]
    acc = {}
    for dr, k, kp, op, w in zip(z["deck_ref"], z["num_mulligans"], z["forge_keep"], z["on_play"], z["won"]):
        if k == 0 and kp == 0:
            acc.setdefault((decks[dr], int(op)), []).append(int(w))
    return {key: float(logit(np.mean(v))) for key, v in acc.items() if len(v) >= 30}


def fit_vshift(corpus_dir: Path, tag: str, pol, table, skill: float, sample: int, samples: int) -> dict:
    """ONE logit shift per play/draw for decks WITHOUT their own vtarget -- the Limited calibration.

    *** A FORMAT HAS TOO MANY DECKS FOR PER-DECK TARGETS; THE ERROR IS WHAT GENERALISES. *** A constructed-style
    format with few decks has hundreds of mulligans per (deck, seat) group to set its own V(0). A Limited
    corpus has thousands of decks at a handful of games each, so a per-deck target is noise -- but a SHIFT of V(k) that makes the model's predicted post-mulligan win rate match the actual one,
    pooled over decks, carries the same correction. Fitted on TRAINING games (never the gate's), on up to
    `sample` k=0 mulligans: s solves mean(sigmoid(V0_deck + s)) = their win rate, by bisection.
    """
    z = np.load(corpus_dir / f"{tag}.Forge.npz")
    pool = json.loads((corpus_dir / f"{tag}.Forge.pool.json").read_text(encoding="utf-8"))["cards"]
    lut = np.array([table.name_to_id[n] for n in pool], dtype=np.int64)
    rows = np.flatnonzero((z["num_mulligans"] == 0) & (z["forge_keep"] == 0))
    if len(rows) == 0:
        # A kept-hands corpus (extract_forge_mulligan.kept_openers) records no thrown seven, but every hand kept after
        # a mulligan is a game where that seat threw one, and its result is the result of mulliganing that seven.
        rows = np.flatnonzero(z["num_mulligans"] >= 1)
    rng = np.random.default_rng(0)
    if len(rows) > sample:
        rows = rng.choice(rows, sample, replace=False)
    cache, out = {}, {}
    v0 = np.zeros(len(rows))
    for j, r in enumerate(rows):
        d = z["deck_cards"][z["deck_ref"][r]]
        d = lut[d[d >= 0]]
        key = (int(z["deck_ref"][r]), int(z["on_play"][r]))
        if key not in cache:
            cache[key] = float(pol.mulligan_values(d, float(z["on_play"][r]), skill, 1.0, samples=samples)[0])
        v0[j] = cache[key]
    ops, won = z["on_play"][rows].astype(int), z["won"][rows].astype(float)
    for op in (0, 1):
        m = ops == op
        if m.sum() < 50:
            continue
        target = won[m].mean()
        lo, hi = -5.0, 5.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (1 / (1 + np.exp(-(v0[m] + mid)))).mean() < target:
                lo = mid
            else:
                hi = mid
        out[op] = {"shift": 0.5 * (lo + hi), "n": int(m.sum()), "win_after_mull": round(float(target), 4),
                   "model_before": round(float((1 / (1 + np.exp(-v0[m]))).mean()), 4)}
    return out


def fresh_sevens(pol, table, skill: float, z, lut, vshift: dict, n_decks: int, n_hands: int, samples: int,
                 margin: float) -> dict:
    """The rule's mulligan rate on FRESH sevens: what the served seat would do with a hand dealt from its deck.

    *** A KEPT-HANDS CORPUS CANNOT MEASURE THE RATE. *** Its sevens are the ones somebody kept, so the land tails and
    every hand the previous head threw are missing and the rate reads low. Here each sampled (deck, play/draw) is dealt
    random sevens: 0-1 or 6-7 lands mulligan by the land rule (ExternalController.azMulliganKeepHand), every other hand
    is the head's keep(h) against V(1 mulligan) with the shift applied, mulliganed only when worse by `margin` in
    probability (MulliganHead.worseByMargin). Reported overall, by play/draw and by land count,
    with what the head alone would do (head_alone: the land tails included).
    """
    is_land = table.struct[:, LAND_SLOT] > 0.5
    rng = np.random.default_rng(1)
    pairs = sorted({(int(r), int(op)) for r, op in zip(z["deck_ref"], z["on_play"])})
    pick = rng.choice(len(pairs), size=min(n_decks, len(pairs)), replace=False)
    rows = []         # (on_play, lands, mulligan, the head alone would mulligan, P(win | keep), P(win | mulligan))
    t_last = time.time()
    for j, pi in enumerate(pick):
        if time.time() - t_last > 30.0:
            print(f"    fresh sevens: deck {j}/{len(pick)}", flush=True)
            t_last = time.time()
        dr, op = pairs[pi]
        d = z["deck_cards"][dr]
        d = lut[d[d >= 0]]
        v = pol.mulligan_values(d, float(op), skill, 1.0, samples=samples)
        if op in vshift:
            v = v + vshift[op]["shift"]
        hands = np.stack([rng.choice(d, size=7, replace=False) for _ in range(n_hands)])
        lands = is_land[hands].sum(axis=1)
        keep = pol.score(hands, d, 0, 0, float(op), skill, 1.0)
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))                     # noqa: E731
        worse = (keep < v[0]) if margin <= 0 else (sig(keep) < sig(v[0]) - margin)
        mull = (lands < 2) | (lands > 5) | worse
        rows += [(op, int(L), bool(m), bool(w), float(sig(kp)), float(sig(v[0])))
                 for L, m, w, kp in zip(lands, mull, worse, keep)]
    arr = np.array(rows)
    out = {"n_hands": len(rows), "mulligan_rate": round(float(arr[:, 2].mean()), 4),
           "on_play": round(float(arr[arr[:, 0] == 1, 2].mean()), 4) if (arr[:, 0] == 1).any() else None,
           "on_draw": round(float(arr[arr[:, 0] == 0, 2].mean()), 4) if (arr[:, 0] == 0).any() else None,
           "land_rule_share": round(float(((arr[:, 1] < 2) | (arr[:, 1] > 5)).mean()), 4)}
    out["by_lands"] = {int(L): {"share": round(float((arr[:, 1] == L).mean()), 4),
                                "mulligan": round(float(arr[arr[:, 1] == L, 2].mean()), 4),
                                "head_alone": round(float(arr[arr[:, 1] == L, 3].mean()), 4),
                                "p_keep": round(float(arr[arr[:, 1] == L, 4].mean()), 4),
                                "p_mulligan": round(float(arr[arr[:, 1] == L, 5].mean()), 4)}
                       for L in range(8) if (arr[:, 1] == L).any()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "az" / "forge_mulligan_holdout")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--embed", type=Path, default=MAIN_AZ / "card_embeddings_script365.bin")
    ap.add_argument("--samples", type=int, default=1000, help="fresh sevens per V(k) table")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--empirical-mull", type=Path, default=None,
                    help="corpus dir (e.g. data/az/forge_mulligan, the TRAINING games) whose post-mulligan "
                         "win rate per (deck, play/draw) REPLACES the head's V(0): V(k) is shifted so V(0) "
                         "= logit(that rate), correcting a head whose mulligan side is miscalibrated")
    ap.add_argument("--tag", default="M19W", help="the corpora's set tag (tools/extract_forge_mulligan.log_openers tag)")
    ap.add_argument("--fit-shift", type=Path, default=None,
                    help="training corpus dir: FIT the format-level V shift there (fit_vshift) and apply it to every "
                         "deck without a vtarget; written to <--json>.vshift.json when --json is given")
    ap.add_argument("--shift-sample", type=int, default=3000)
    ap.add_argument("--shift-tag", default=None, help="the --fit-shift corpus's tag (default: --tag)")
    ap.add_argument("--vshift-json", type=Path, default=None,
                    help="apply this head's own fitted shift (<gate>.vshift.json) instead of fitting one")
    ap.add_argument("--fresh-decks", type=int, default=0,
                    help="the rule on FRESH sevens: this many (deck, play/draw) pairs of --data, each dealt "
                         "--fresh-hands random sevens, decided by the land rule then the head (fresh_sevens)")
    ap.add_argument("--fresh-hands", type=int, default=50)
    ap.add_argument("--margin", type=float, default=0.04,
                    help="the serving margin in probability (the pilot's mullmargin, MulliganHead.worseByMargin)")
    ap.add_argument("--fresh-only", action="store_true", help="only the fresh-sevens readout, not the corpus rows")
    # *** DEFAULTS TO CPU ON PURPOSE. *** build_policy's own default is
    # `cuda if available`, so calling it without a device silently puts this gate on the GPU. On
    # 2026-09-18 that starved a running rnad_loop trainer for 45 minutes: the pilot generation
    # finished 11 s after the gate was killed. This gate is a small numpy-bound scorer -- the GPU
    # buys it almost nothing and costs a concurrent trainer everything. Pass --device cuda only on
    # an idle box.
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="where to score (default cpu; the GPU belongs to whatever is training)")
    a = ap.parse_args()

    z = np.load(a.data / f"{a.tag}.Forge.npz")
    pool = json.loads((a.data / f"{a.tag}.Forge.pool.json").read_text(encoding="utf-8"))["cards"]
    stag = a.shift_tag or a.tag
    pools = [a.data / f"{a.tag}.Forge.pool.json"] + ([a.fit_shift / f"{stag}.Forge.pool.json"] if a.fit_shift else [])
    extra = sorted({c for pp in pools[1:] for c in json.loads(pp.read_text(encoding="utf-8"))["cards"]})
    pol, table = build_policy(a.ckpt, a.catalog, a.embed, pools[0], extra_names=extra,
                              device=torch.device(a.device))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    skill = float(ck.get("skill_mean", 0.5461))
    lut = np.array([table.name_to_id[n] for n in pool], dtype=np.int64)

    def ids(row):
        row = row[row >= 0]
        return lut[row]

    hand, deck = z["hand"], z["deck_cards"][z["deck_ref"]]
    k, on_play, won, keep = z["num_mulligans"], z["on_play"], z["won"], z["forge_keep"]
    is_land = table.struct[:, LAND_SLOT] > 0.5
    targets = empirical_targets(a.empirical_mull, a.tag) if a.empirical_mull else {}
    vshift = {}
    if a.vshift_json is not None:
        vshift = {int(op): v for op, v in json.loads(a.vshift_json.read_text()).items()}
        print("vshift (given) " + json.dumps(vshift), flush=True)
    if a.fit_shift is not None:
        vshift = fit_vshift(a.fit_shift, stag, pol, table, skill, a.shift_sample, a.samples)
        print("vshift " + json.dumps(vshift), flush=True)
        if a.json:
            a.json.with_suffix(".vshift.json").write_text(json.dumps(vshift, indent=1))
    if a.fresh_decks > 0:
        fr = fresh_sevens(pol, table, skill, z, lut, vshift, a.fresh_decks, a.fresh_hands, a.samples, a.margin)
        print("fresh sevens " + json.dumps(fr, indent=1), flush=True)
        if a.json:
            a.json.with_suffix(".fresh.json").write_text(json.dumps(fr, indent=1))
        if a.fresh_only:
            return
    n = len(k)
    keep_logit = np.zeros(n)
    rule_mull = np.zeros(n, dtype=bool)
    vk = np.zeros(n)
    lands = np.zeros(n, dtype=int)
    # EVERYTHING DUMPS RESULTS AS THEY ARRIVE. A loop that scores every row in silence leaves an
    # empty log when it has to be killed -- no partial result, and no way to tell a working run
    # from a hung one. Progress on a clock fixes both.
    t_last = time.time()
    for i in range(n):
        if time.time() - t_last > 30.0:
            print(f"    scoring {i}/{n} ({100.0 * i / max(1, n):.0f}%)", flush=True)
            t_last = time.time()
        h, d = ids(hand[i]), ids(deck[i])
        lands[i] = int(is_land[h].sum())
        if targets or vshift:
            v = pol.mulligan_values(d, float(on_play[i]), skill, 1.0, samples=a.samples)
            key = (deck_key([table.names[x] for x in d]), int(on_play[i]))
            if key in targets:
                v = v + (targets[key] - v[0])
            elif int(on_play[i]) in vshift:
                v = v + vshift[int(on_play[i])]["shift"]
            kl = float(pol.score(h[None, :], d, int(k[i]), int(k[i]), float(on_play[i]), skill, 1.0)[0])
            m, mv = (kl < v[int(k[i])]) if k[i] < 4 else False, v[min(int(k[i]), 4)]
        else:
            m, kl, mv = pol.should_mulligan(h, d, int(k[i]), float(on_play[i]), skill, 1.0, samples=a.samples)
        rule_mull[i], keep_logit[i], vk[i] = bool(m), kl, mv
    p = 1 / (1 + np.exp(-keep_logit))
    out = {}

    kept0 = (k == 0) & (keep == 1)
    kept1 = (k == 1) & (keep == 1)
    kept2 = (k == 2) & (keep == 1)
    out["calibration_kept7"] = {"pred": round(float(p[kept0].mean()), 4), "actual": round(float(won[kept0].mean()), 4),
                                "n": int(kept0.sum())}
    out["calibration_kept6"] = {"pred": round(float(p[kept1].mean()), 4), "actual": round(float(won[kept1].mean()), 4),
                                "n": int(kept1.sum())}
    out["price_7to6"] = {"model": round(float(keep_logit[kept0].mean() - keep_logit[kept1].mean()), 3),
                         "outcomes": round(float(logit(won[kept0].mean()) - logit(won[kept1].mean())), 3)}
    if kept2.sum() > 30:
        out["price_6to5"] = {"model": round(float(keep_logit[kept1].mean() - keep_logit[kept2].mean()), 3),
                             "outcomes": round(float(logit(won[kept1].mean()) - logit(won[kept2].mean())), 3)}
    dealt = k == 0
    out["mulligan_rate"] = {"rule": round(float(rule_mull[dealt].mean()), 4),
                            "forge": round(float(1 - keep[dealt].mean()), 4), "n_dealt": int(dealt.sum())}
    hump = {}
    for L in range(8):
        m = dealt & (lands == L)
        if m.sum() >= 20:
            hump[L] = {"rule_keep": round(float(1 - rule_mull[m].mean()), 3),
                       "forge_keep": round(float(keep[m].mean()), 3), "n": int(m.sum()),
                       "pred_win_if_kept": round(float(p[m].mean()), 3)}
    out["keep_by_lands"] = hump
    agree = dealt & ((rule_mull == 0) == (keep == 1))
    out["agreement_dealt7"] = round(float(agree.sum() / dealt.sum()), 4)
    rm_fk = dealt & rule_mull & (keep == 1)      # rule would mulligan, Forge kept -> keeping is observed
    rk_fm = dealt & ~rule_mull & (keep == 0)     # rule would keep, Forge mulliganed
    out["rule_mull_forge_kept"] = {"n": int(rm_fk.sum()),
                                   "their_win_rate": round(float(won[rm_fk].mean()), 4) if rm_fk.any() else None,
                                   "model_pred": round(float(p[rm_fk].mean()), 4) if rm_fk.any() else None,
                                   "win_rate_after_one_mulligan": round(float(won[kept1].mean()), 4)}
    out["rule_keep_forge_mulled"] = {"n": int(rk_fm.sum()),
                                     "model_pred_if_kept": round(float(p[rk_fm].mean()), 4) if rk_fm.any() else None}
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
        np.savez(a.json.with_suffix(".rows.npz"), k=k, on_play=on_play, won=won, keep=keep,
                 deck_ref=z["deck_ref"], lands=lands, rule_mull=rule_mull, keep_logit=keep_logit, vk=vk)


if __name__ == "__main__":
    main()
