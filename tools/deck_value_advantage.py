"""PACK-RELATIVE deck-value advantage: score every card the drafter COULD have taken, not just the
one they did. Part (c) of the deck-value propagator; supersedes the sequential difference in
tools/deck_value_propagate.py.

    V(pool)      = D(best_deck(pool), skill)
    A(c)         = V(pool + c)  -  aggregate_{c' in pack} V(pool + c')
    A(chosen)    = the advantage of the pick actually made

WHY THIS AND NOT V(pool_k) - V(pool_{k-1})
    The sequential difference credits what you TOOK with no reference to what you PASSED. Taking the
    best card in a weak pack and the worst card in a strong pack score the same. Pack-relative
    advantage asks the only question a drafter can act on: of the cards in FRONT of me, was this the
    right one?

    It also kills the pick-index drift for free. V rises with pool size regardless of pick quality,
    which made rewards non-comparable across k and forced the per-index centering that
    deck_value_propagate applies after the fact. Here every candidate at pick k shares the same base
    pool and the same pool size, so any component of V that depends on k alone -- or on the base
    pool alone -- is common to all candidates and cancels EXACTLY inside the aggregate, for both
    `mean` and `max`. Nothing is estimated from the corpus to make that happen.
    *** THE PART THAT DOES NOT CANCEL IS SCALE. *** Only additively-separable drift cancels. If V is
    more sensitive to one card early (a thin pool, every card makes the deck) than late (a deep
    pool, the 24th playable changes nothing), then |A| shrinks with k even though its SIGN and
    ORDERING stay clean. Measured: the within-pack spread of V falls several-fold from P1P1 to the
    last picks, strongly correlated with pick index. AWR standardises advantages across a batch, so
    that heteroscedasticity is a real remaining problem -- normalise A WITHIN pick index before
    weighting, or late picks are silently down-weighted. This tool emits
    `pick_index` so that is possible; it deliberately does not do it, because the right normaliser
    depends on the consumer.

COST
    Scoring a 14-card pack is 14 deck builds that differ by ONE CARD. `mtg_deckbuild.build.
    build_decks_batched` puts them on a shared candidate axis and builds all 14 in `target_size`
    forwards instead of 14 x `target_size`. That is what makes the ~14x-more-expensive signal
    affordable.

RUNNING IT WITH NO TRAINED MODELS -- `--baseline`
    D is not trained yet, and neither pathway can be tested without SOME scorer, so `--baseline`
    replaces BOTH learned pieces:
      best_deck -> top-23 non-lands by cross-format card strength + basics apportioned to pips
      D         -> `heuristic_deck_value` below (castability-weighted strength, land-ratio penalty)
    *** THE BASELINE GATE IS A PIPELINE TEST, NOT THE REAL GATE. *** With `--baseline` the only
    per-card input anywhere in the chain is `card_strength.jsonl`, which is also the control the
    gate measures against. So a baseline run can tell you the plumbing is right and can tell you
    whether POOL-CONDITIONING (castability, the top-23 threshold) adds anything on top of raw card
    strength -- but it cannot tell you what a trained D would add, because a trained D is the only
    part that could contribute information card strength does not already have. Read a baseline
    result as a lower bound on the machinery, never as a verdict on D.
    Holding the pools fixed and swapping only the scorer, raw card strength agrees with humans best,
    a top-23 builder with an ADDITIVE mean-strength D a little less, and this castability D (what
    --baseline is) clearly less -- i.e. most of the baseline's deficit is MY STAND-IN D, not the
    pool machinery. Swapping the heuristic builder for the learned one (db_ar.pt), same
    castability D, reverses the sign.

THE GATE (--gate, on by default)
    Validation is against REVEALED HUMAN PREFERENCE, not draft outcomes -- outcomes are the noisy
    scalar this whole exercise exists to replace, so scoring against them would be circular and
    underpowered. Three numbers, all as effect sizes with n, none as R^2:
      1. percentile of the HUMAN's pick within the pack's advantage distribution (random = 50)
      2. the same, split by player skill. A signal tracking QUALITY should agree more with strong
         players; one tracking POPULARITY agrees equally with everyone. That test is what
         downgraded the AWR drafter's gain to "more data, not better labels" -- it is the house
         standard here.
      3. head-to-head against ranking the pack by raw card strength, PAIRED per pick.
    Standard errors are CLUSTERED BY DRAFT: 45 picks from one draft share a pool, a player and a
    skill, so treating them as 45 independent observations overstates n by ~45x. Skill is constant
    within a draft, so the skill gradient is measured at DRAFT level, where its real n lives.

    *** A MONOTONE RESCALING OF V CHANGES NONE OF THESE NUMBERS. *** A(c) = V(c) - agg, and agg is
    one number per pick, so the RANKING of candidates by advantage is the ranking by V. The gate is
    therefore insensitive to the arbitrary sigmoid in heuristic_deck_value, and equally to whether
    --aggregate is mean or max. The aggregate choice matters for the reward's magnitude and sign
    (what AWR consumes), not for whether the signal knows a good pick from a bad one.

    python -m tools.deck_value_advantage --sets DSK --baseline --max-drafts 40 \
        --out data/deckbuild/dv_adv_dsk.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.build import BatchedPoolEncoder, build_decks_batched
from mtg_deckbuild.card_features import COLORS, CardFeatureTable
from mtg_deckbuild.draft_stream import DraftPickStore
from mtg_deckbuild.net import DeckBuilderNet, load_compatible_state_dict
from tools.deck_value_propagate import heuristic_deck
from tools.train_deck_value import CardRowCache, load_card_strength, load_deck_value_net, score_decks

BASIC_FOR_COLOR = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
# Sources (out of a 17-land base) needed to cast a spell "on time" at 1 and 2+ strict pips. The
# usual limited rules of thumb; they are not tuned and nothing here is sensitive to +/-1.
SOURCES_FOR_PIPS = {1: 8.0, 2: 13.0}


# --------------------------------------------------------------------------- heuristic D
def heuristic_deck_value(deck: dict[str, int], features: CardFeatureTable,
                         strength: dict[str, float], n_spells: int = 23) -> float:
    """A stand-in for D(deck, skill) that needs no training. -> pseudo win rate in (0, 1).

    Deliberately NOT "mean card strength": that is additive in the cards, so differencing it along a
    pool reproduces card strength exactly and the whole pool/deck apparatus would be measuring its
    own control. The two non-additive terms here are the cheapest honest ones:

      CASTABILITY -- a spell is discounted by how well the deck's own mana base supports its STRICT
        coloured pips (the "cannot cast this without a W" channel, not colour identity). This is the
        term that makes V depend on the POOL and not just on the card: a bomb in a third colour
        raises mean strength and lowers this. It is also the specific thing human drafters do that
        raw card strength cannot express.
      LAND RATIO -- a penalty on deviation from ~42.5% lands, so a deck that solves castability by
        playing 24 lands does not come out ahead.

    Missing spells score ZERO rather than being excluded from the mean, so a pool with 12 playables
    is worth less than one with 23 -- otherwise an undersized deck of nothing but bombs wins.
    The final sigmoid puts the number on a win-rate-ish scale for readability; it is monotone, so it
    affects no ranking anywhere in this tool.
    """
    sources = {c: 0.0 for c in COLORS}
    n_lands = n_total = 0.0
    spells: list[tuple[str, int]] = []
    for nm, c in deck.items():
        f = features.features(nm)
        n_total += c
        if f is not None and "land" in f.types:
            n_lands += c
            for col in (f.produces & set(COLORS)) if f.produces else set():
                sources[col] += c
            if f.produces_any:
                for col in COLORS:
                    sources[col] += c
        else:
            spells.append((nm, c))

    total = 0.0
    for nm, c in spells:
        f = features.features(nm)
        cast = 1.0
        if f is not None:
            for col in COLORS:
                p = int(f.pips.get(col, 0))
                if p <= 0:
                    continue
                need = SOURCES_FOR_PIPS.get(min(p, 2), 13.0)
                cast *= min(1.0, sources[col] / need)
        total += c * strength.get(nm, 0.0) * cast
    score = total / float(max(n_spells, 1))
    if n_total > 0:
        score -= 2.0 * abs(n_lands / n_total - 0.425)
    return 1.0 / (1.0 + math.exp(-(0.35 * score)))


# --------------------------------------------------------------------------- scorers
class Scorer:
    """pools -> V(pools). Holds whichever (best_deck, D) pair was selected.

    Deliberately batch-in / batch-out: the caller always has a whole pack's worth of pools that
    differ by one card, and feeding them one at a time is the 14x cost this module exists to avoid.
    No V cache -- unlike the sequential propagator, no pool is ever scored twice within a pick.
    """

    def __init__(self, args, features, embedder, device):
        self.a, self.features, self.embedder, self.device = args, features, embedder, device
        self.strength = load_card_strength(args.card_strength) if Path(args.card_strength).exists() else {}
        self.cache = CardRowCache(embedder, features)
        self.bnet = None
        self.vnet = None
        self.format_ctx: dict[str, torch.Tensor] = {}
        self.n_builds = 0
        if args.builder_mode == "net":
            payload = torch.load(args.builder, map_location=device, weights_only=False)
            if int(payload["static_dim"]) != self.cache.static_dim:
                raise SystemExit(
                    f"REFUSING TO RUN: {args.builder} has static_dim={payload['static_dim']} but "
                    f"the current representation is {self.cache.static_dim}. deckbuild_v3/v2/e are "
                    f"stale (296); only db_ar.pt / deckbuilder.pt are current.")
            self.bnet = DeckBuilderNet(static_dim=payload["static_dim"],
                                       d_model=payload.get("d_model", 256)).to(device)
            skipped = load_compatible_state_dict(self.bnet, payload["model_state_dict"])
            if skipped:
                raise SystemExit(f"REFUSING TO RUN: {args.builder} is a stale architecture; "
                                 f"{len(skipped)} tensor(s) would stay at random init: {skipped}")
            self.bnet.eval()
        if args.value_mode == "model":
            if not Path(args.value_model).exists():
                raise SystemExit(
                    f"--value-mode model needs a trained D at {args.value_model}, which does not "
                    f"exist. Train it (python -m tools.train_deck_value ...) or run --baseline "
                    f"(heuristic builder + heuristic D, no training required).")
            self.vnet, meta = load_deck_value_net(args.value_model, device)
            if self.vnet.static_dim != self.cache.static_dim:
                raise SystemExit(f"{args.value_model} was trained with "
                                 f"static_dim={self.vnet.static_dim} but --embed-matrix gives "
                                 f"{self.cache.static_dim} (it wants {meta.get('embed_matrix')})")
        elif not self.strength:
            raise SystemExit(f"--value-mode heuristic needs {args.card_strength}, which is missing")

    def prepare_format(self, sc: str, store: DraftPickStore) -> None:
        """Precompute the whole-set format context once per shard. It depends on nothing but the
        set, yet the builder recomputes it at every one of its 40 steps."""
        if self.bnet is None or sc in self.format_ctx:
            return
        rows = [self.cache.row(n) for n in store.universe_names(sc)]
        rows = [r for r in rows if r is not None]
        fs = torch.from_numpy(np.stack(rows)).to(self.device).unsqueeze(0)
        with torch.no_grad():
            self.format_ctx[sc] = self.bnet.encode_format(fs)

    def build(self, pools: list[dict[str, int]], sc: str, skill: float,
              is_trad: float) -> list[dict[str, int]]:
        self.n_builds += len(pools)
        if self.bnet is None:
            return [heuristic_deck(p, self.strength, self.features, self.a.target_size,
                                   self.a.n_spells) for p in pools]
        benc = BatchedPoolEncoder(self.embedder, self.features, pools, self.device, quiet=True)
        if benc.P == 0:
            return [{} for _ in pools]
        decks, _ = build_decks_batched(
            self.bnet, benc, target_size=self.a.target_size, decode=self.a.decode,
            format_ctx=self.format_ctx.get(sc), skill=skill, is_traditional=is_trad)
        return decks

    def value(self, decks: list[dict[str, int]], skill: float, is_trad: float) -> np.ndarray:
        if self.vnet is None:
            return np.array([heuristic_deck_value(d, self.features, self.strength, self.a.n_spells)
                             if d else np.nan for d in decks], dtype=np.float64)
        return score_decks(self.vnet, self.cache, decks, skill, is_trad, self.device)


# --------------------------------------------------------------------------- driver
def collect(args) -> list[dict]:
    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)
    scorer = Scorer(args, features, embedder, device)
    b_tag = (f"LEARNED {Path(args.builder).name} (decode={args.decode})" if scorer.bnet
             else f"heuristic top-{args.n_spells}-by-strength")
    v_tag = f"MODEL {Path(args.value_model).name}" if scorer.vnet else "heuristic (castability)"
    print(f"best_deck = {b_tag};  D = {v_tag};  aggregate = {args.aggregate}")

    store = DraftPickStore(args.pick_store, sets=args.sets)
    print(f"pick store: {store.sets}")
    rows: list[dict] = []
    t0 = time.time()
    for sc in store.sets:
        scorer.prepare_format(sc, store)
        # Boolean mask, not a set of indices: a full shard holds millions of eligible picks and a
        # Python set of that many ints is huge for a membership test that costs one byte per pick here.
        n_rows = len(store.data[sc]["pack_len"])
        eligible = np.zeros(n_rows, dtype=bool)
        eligible[np.asarray(store.data[sc]["sample_idx"], dtype=np.int64)] = True
        n_drafts = 0
        for lo, hi in store.draft_bounds(sc):
            if args.max_drafts and n_drafts >= args.max_drafts:
                break
            emitted = 0
            for k in range(int(lo), int(hi)):
                if not eligible[k]:
                    continue
                ex = store.example(sc, k)
                kk = ex["pick_index"]
                if kk < args.start_pick or (args.stride > 1 and (kk - args.start_pick) % args.stride):
                    continue
                pack = list(dict.fromkeys(ex["pack"]))
                if args.require_strength:
                    # Restrict the candidate set to cards BOTH scorers can rank, so the paired
                    # head-to-head in the gate compares like with like instead of scoring the
                    # control's missing entries as 0.0 (which would hand it a fake ordering).
                    pack = [c for c in pack if c in scorer.strength]
                if len(pack) < 2 or ex["chosen"] not in pack:
                    continue
                base = dict(ex["pool_before"])
                skill = ex["skill"] if args.skill == "draft" else float(args.skill)
                if skill is None:
                    skill = 0.5
                is_trad = ex["is_traditional"]
                pools = []
                for c in pack:
                    p = dict(base)
                    p[c] = p.get(c, 0) + 1
                    pools.append(p)
                v = scorer.value(scorer.build(pools, sc, skill, is_trad), skill, is_trad)
                if not np.all(np.isfinite(v)):
                    continue
                agg = float(v.mean()) if args.aggregate == "mean" else float(v.max())
                rows.append({
                    "set_code": sc, "draft_start": int(lo), "pick_row": int(k),
                    "pick_index": int(kk), "pack_size": len(pack), "pool_size": sum(base.values()),
                    "skill": (None if ex["skill"] is None else float(ex["skill"])),
                    "skill_used": float(skill), "is_traditional": float(is_trad),
                    "chosen": ex["chosen"], "chosen_idx": pack.index(ex["chosen"]),
                    "candidates": pack, "v": [float(x) for x in v],
                    "adv": [float(x - agg) for x in v],
                    "aggregate": args.aggregate, "agg_value": agg,
                    "agg_mean": float(v.mean()), "agg_max": float(v.max()),
                    "a_chosen": float(v[pack.index(ex["chosen"])] - agg),
                    "strength": [scorer.strength.get(c) for c in pack],
                })
                emitted += 1
                if args.max_picks_per_draft and emitted >= args.max_picks_per_draft:
                    break
            if emitted:
                n_drafts += 1
                if n_drafts % 10 == 0:
                    print(f"  {sc}: {n_drafts} drafts, {len(rows)} picks, "
                          f"{scorer.n_builds} deck builds, {time.time()-t0:.0f}s", flush=True)
    print(f"{len(rows)} picks scored, {scorer.n_builds} deck builds, {time.time()-t0:.0f}s")
    return rows


# --------------------------------------------------------------------------- the gate
def _percentile(scores: list[float | None], chosen_idx: int) -> float | None:
    """Where the chosen card lands among the OTHER candidates, in [0, 100]. Ties count half, which
    is what makes 50 the exact random-pick expectation even when many candidates score the same
    (they do: a card that cannot crack the top 23 leaves the deck unchanged)."""
    s = [x for x in scores if x is not None]
    if len(s) != len(scores) or len(scores) < 2:
        return None
    me = scores[chosen_idx]
    below = sum(1 for i, x in enumerate(scores) if i != chosen_idx and x < me)
    tied = sum(1 for i, x in enumerate(scores) if i != chosen_idx and x == me)
    return 100.0 * (below + 0.5 * tied) / (len(scores) - 1)


def _cluster_stats(vals: np.ndarray, cluster: np.ndarray) -> tuple[float, float, int, int]:
    """(mean, cluster-robust SE of the mean, n_obs, n_clusters).

    Picks inside one draft share a pool, a player and a skill bucket, so the independent unit is the
    DRAFT. Averaging within cluster first and taking the SE across cluster means is the simplest
    correct thing; at ~45 picks/draft it is several times wider than the naive SE.
    """
    keys = np.unique(cluster)
    means = np.array([vals[cluster == k].mean() for k in keys])
    n_c = len(keys)
    se = float(means.std(ddof=1) / math.sqrt(n_c)) if n_c > 1 else float("nan")
    return float(vals.mean()), se, len(vals), n_c


def report_gate(rows: list[dict], strata: int = 3) -> None:
    keep = []
    for r in rows:
        p_adv = _percentile(r["adv"], r["chosen_idx"])
        p_str = _percentile(r["strength"], r["chosen_idx"])
        if p_adv is None:
            continue
        keep.append((r, p_adv, p_str))
    if not keep:
        print("\nGATE: no scorable picks")
        return
    adv = np.array([p for _, p, _ in keep])
    cl = np.array([f"{r['set_code']}:{r['draft_start']}" for r, _, _ in keep])
    # Tie-fair top-1: a pick tied with k others at the maximum scores 1/(k+1), so a scorer that
    # rates the whole pack equally gets exactly the chance rate instead of a perfect 100%.
    top1 = np.array([(1.0 / r["adv"].count(max(r["adv"])))
                     if r["adv"][r["chosen_idx"]] == max(r["adv"]) else 0.0 for r, _, _ in keep])
    chance = np.array([100.0 / r["pack_size"] for r, _, _ in keep])

    print("\n" + "=" * 78)
    print("GATE 1 -- do humans pick high-advantage cards?  (random picking = 50.0)")
    m, se, n, nc = _cluster_stats(adv, cl)
    print(f"  advantage percentile of the human's pick: {m:6.2f}  +/- {se:.2f} (draft-clustered)")
    print(f"    effect vs random = {m-50:+.2f} pp   z = {(m-50)/se:+.2f}   "
          f"n = {n} picks in {nc} drafts")
    m1, se1, _, _ = _cluster_stats(100.0 * top1, cl)
    mc = chance.mean()
    print(f"  human took the TOP-advantage card {m1:.1f}% +/- {se1:.1f} of the time "
          f"(chance {mc:.1f}%)")
    # RESOLUTION. Adding a card that never makes the deck leaves V untouched, so those candidates
    # tie exactly and the signal cannot rank them. A high tie rate is the failure mode to look for
    # before blaming D: it means best_deck, not the value function, threw the information away.
    ties = np.array([sum(1 for x in r["adv"] if x == r["adv"][r["chosen_idx"]]) - 1
                     for r, _, _ in keep], float)
    sizes = np.array([r["pack_size"] for r, _, _ in keep], float)
    flat = np.array([float(len(set(r["adv"])) == 1) for r, _, _ in keep])
    print(f"  resolution: {100*float((ties/(sizes-1)).mean()):.1f}% of the other candidates tie "
          f"exactly with the chosen card; {100*float(flat.mean()):.1f}% of packs are FLAT "
          f"(every candidate identical -- no signal at all)")

    print("\nGATE 2 -- does the gap grow with player skill?")
    # Skill is a DRAFT-level attribute, so the honest n is drafts, not picks. Correlating per-pick
    # percentile against a per-draft covariate would report ~45x too many observations.
    #
    # *** THE CONTROL NEEDS THE SAME TEST. *** A positive gradient only supports "the signal tracks
    # quality" if raw card strength does NOT show the same one. Strong players take stronger cards,
    # so ANY reasonable score will look better on them; what distinguishes the arms is the gradient
    # of the PAIRED DIFFERENCE -- does deck-value advantage close on the control as skill rises?
    per_draft: dict[str, list[float]] = {}
    per_draft_s: dict[str, list[float]] = {}
    dskill: dict[str, float] = {}
    for (r, p, p_s), c in zip(keep, cl):
        if r["skill"] is None:
            continue
        per_draft.setdefault(c, []).append(p)
        if p_s is not None:
            per_draft_s.setdefault(c, []).append(p_s)
        dskill[c] = r["skill"]
    if len(per_draft) < 8:
        print(f"  only {len(per_draft)} drafts carry a skill bucket -- not enough to stratify")
    else:
        ks = sorted(per_draft)
        y = np.array([np.mean(per_draft[k]) for k in ks])
        x = np.array([dskill[k] for k in ks])
        ys = np.array([np.mean(per_draft_s[k]) if k in per_draft_s else np.nan for k in ks])
        qs = np.quantile(x, np.linspace(0, 1, strata + 1))
        print(f"  {'skill band':<20} {'drafts':>7} {'advantage':>12} {'strength':>12} "
              f"{'paired diff':>13}")
        for s in range(strata):
            m_ = (x >= qs[s]) & ((x <= qs[s + 1]) if s == strata - 1 else (x < qs[s + 1]))
            if m_.sum() == 0:
                continue
            d_ = y[m_] - ys[m_]
            print(f"  [{qs[s]:.3f}, {qs[s+1]:.3f}]{'':<5} {int(m_.sum()):>7} "
                  f"{y[m_].mean():>7.2f} +/-{y[m_].std(ddof=1)/math.sqrt(max(m_.sum(),2)):.2f} "
                  f"{np.nanmean(ys[m_]):>7.2f} +/-"
                  f"{np.nanstd(ys[m_], ddof=1)/math.sqrt(max(m_.sum(),2)):.2f} "
                  f"{np.nanmean(d_):>+8.2f} +/-{np.nanstd(d_, ddof=1)/math.sqrt(max(m_.sum(),2)):.2f}")
        for label, vec in (("advantage", y), ("strength control", ys), ("paired diff", y - ys)):
            ok = np.isfinite(vec)
            if ok.sum() < 8 or x[ok].std() == 0 or vec[ok].std() == 0:
                continue
            r_ = float(np.corrcoef(x[ok], vec[ok])[0, 1])
            z = r_ * math.sqrt(max(ok.sum() - 2, 1)) / math.sqrt(max(1 - r_ * r_, 1e-9))
            print(f"  corr(skill, {label:<17}) = {r_:+.4f}   z = {z:+.2f}   "
                  f"n = {int(ok.sum())} drafts")
        print("    A gradient on `advantage` alone proves nothing -- strong players take stronger "
              "cards, so the control moves too. The number that matters is `paired diff`: only a "
              "POSITIVE gradient there says the deck machinery is tracking quality rather than "
              "popularity.")

    print("\nGATE 3 -- does it beat ranking the pack by raw card strength?")
    paired = [(p_a, p_s, c) for (r, p_a, p_s), c in zip(keep, cl) if p_s is not None]
    if len(paired) < 20:
        print(f"  only {len(paired)} picks have a card-strength score for every candidate "
              f"(use --require-strength)")
    else:
        pa = np.array([a for a, _, _ in paired])
        ps = np.array([s for _, s, _ in paired])
        pc = np.array([c for _, _, c in paired])
        ma, sa, n, nc = _cluster_stats(pa, pc)
        ms, ss, _, _ = _cluster_stats(ps, pc)
        md, sd, _, _ = _cluster_stats(pa - ps, pc)
        print(f"  deck-value advantage : {ma:6.2f} +/- {sa:.2f}")
        print(f"  raw card strength    : {ms:6.2f} +/- {ss:.2f}")
        print(f"  PAIRED difference    : {md:+6.2f} +/- {sd:.2f}   z = {md/sd:+.2f}   "
              f"n = {n} picks in {nc} drafts")
        cors = []
        for r, _, p_s in keep:
            if p_s is None:
                continue
            a_, s_ = np.array(r["adv"], float), np.array(r["strength"], float)
            if a_.std() > 0 and s_.std() > 0:
                cors.append(float(np.corrcoef(a_, s_)[0, 1]))
        if cors:
            print(f"  mean within-pack corr(advantage, strength) = {np.mean(cors):+.3f} "
                  f"(n={len(cors)} packs with variation in both) -- how much room there was to "
                  f"differ at all. Near +1.00 means the two arms are the same ranking and gate 3 "
                  f"cannot separate them.")
    print("=" * 78)


# --------------------------------------------------------------------------- cli
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pick-store", type=Path, default=ROOT / "data/deckbuild/pickstore_full")
    p.add_argument("--sets", nargs="*", default=None, help="restrict to these pick-store shards")
    p.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data/az/card_embeddings.bin")
    p.add_argument("--card-strength", type=Path, default=ROOT / "data/17lands/card_strength.jsonl")
    p.add_argument("--value-model", type=Path, default=ROOT / "data/deckbuild/deck_value.pt",
                   help="D(deck, skill) from tools/train_deck_value.py (--value-mode model)")
    p.add_argument("--builder", type=Path, default=ROOT / "data/deckbuild/db_ar.pt",
                   help="DeckBuilderNet for best_deck. deckbuild_v3/v2/e are STALE (static_dim "
                        "296 vs 305) and will be refused; db_ar.pt and deckbuilder.pt are current.")
    p.add_argument("--builder-mode", default="net", choices=["net", "heuristic"])
    p.add_argument("--value-mode", default="model", choices=["model", "heuristic"])
    p.add_argument("--baseline", action="store_true",
                   help="shorthand for --builder-mode heuristic --value-mode heuristic: runs with "
                        "NO trained model at all. See the module docstring for what a baseline "
                        "gate result can and cannot establish.")
    p.add_argument("--aggregate", default="mean", choices=["mean", "max"],
                   help="what to subtract from V(pool+c). 'mean' is the natural AWR baseline "
                        "(advantage over an average pick); 'max' answers 'how much did we leave on "
                        "the table' and makes every advantage <= 0. Neither changes any gate "
                        "number -- the aggregate is one constant per pick, so candidate ORDER is "
                        "identical. It changes the reward AWR consumes.")
    p.add_argument("--decode", default="proportional",
                   choices=["proportional", "argmax", "sample", "hybrid", "apportion"],
                   help="build_deck decode rule; proportional is the measured best (land counts "
                        "close to human decks), argmax builds far too many lands")
    p.add_argument("--target-size", type=int, default=40)
    p.add_argument("--n-spells", type=int, default=23,
                   help="heuristic builder: non-lands to keep; also the divisor in heuristic D")
    p.add_argument("--start-pick", type=int, default=23,
                   help="first 0-indexed pick to score. 23 is the first pool that can fill a "
                        "40-card deck at 23 spells / 17 lands; below it V is dominated by 'how "
                        "many playables exist at all'. That drift cancels inside the aggregate, so "
                        "0 is defensible here in a way it is not for deck_value_propagate -- but D "
                        "is still extrapolating on 35-land decks, which does not cancel.")
    p.add_argument("--stride", type=int, default=1, help="score every Nth eligible pick")
    p.add_argument("--max-drafts", type=int, default=40, help="drafts per set (0 = all)")
    p.add_argument("--max-picks-per-draft", type=int, default=0, help="0 = every eligible pick")
    p.add_argument("--require-strength", action="store_true", default=True,
                   help="keep only candidates that have a card_strength entry, so gate 3 is a fair "
                        "paired comparison rather than one scored against missing values")
    p.add_argument("--no-require-strength", dest="require_strength", action="store_false")
    p.add_argument("--skill", default="0.55",
                   help="skill passed to BOTH the builder and D. A float fixes the reference "
                        "player so V compares POOLS not players; 'draft' uses each draft's bucket. "
                        "The GATE always stratifies on the draft's OWN recorded skill either way.")
    # CPU default: this is not training. A GPU buys little at batch size 1, and a parallel worker
    # fleet each opening a CUDA context contends hard with whatever IS training. Pass --device cuda
    # deliberately if you have measured a reason.
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/deck_value_advantage.jsonl")
    p.add_argument("--gate", action="store_true", default=True)
    p.add_argument("--no-gate", dest="gate", action="store_false")
    p.add_argument("--report-only", type=Path, default=None,
                   help="skip collection and re-run the gate on an existing output file")
    p.add_argument("--strata", type=int, default=3, help="skill strata in gate 2")
    a = p.parse_args()
    if a.baseline:
        a.builder_mode, a.value_mode = "heuristic", "heuristic"
    return a


def main():
    args = parse_args()
    if args.report_only:
        rows = [json.loads(l) for l in args.report_only.open(encoding="utf-8")]
        print(f"{len(rows)} picks from {args.report_only}")
        report_gate(rows, args.strata)
        return
    rows = collect(args)
    if not rows:
        raise SystemExit("no picks scored -- check --start-pick / --sets / --max-drafts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    a_ch = np.array([r["a_chosen"] for r in rows])
    print(f"-> {args.out}")
    print(f"A_chosen ({args.aggregate}): mean {a_ch.mean():+.5f}  sd {a_ch.std():.5f}  "
          f"min {a_ch.min():+.5f}  max {a_ch.max():+.5f}  frac>0 {float((a_ch>0).mean()):.3f}")
    if args.gate:
        report_gate(rows, args.strata)


if __name__ == "__main__":
    main()
