"""MULTI-LANE pool valuation: value a pool as a soft mixture over the colour pairs it could still
become, instead of as one MAX over "the best deck if the draft ended now".

    V_k(pool) = sum_lane  w_k(lane) * D(best_deck_restricted_to_lane(pool))
    w_k       = softmax over the per-lane values at temperature tau_k

WHY
    tools/deck_value_advantage.py scores V(pool) = D(best_deck(pool)) -- a MAX over builds, which is
    structurally blind to OPTIONALITY: with the learned builder, a real share of packs are completely
    FLAT (every candidate gives the identical deck) and many other candidates tie EXACTLY with the
    chosen one. A strong OFF-colour card at pick 8 preserves a
    pivot and is worth real equity, but it never enters the current best deck, so dV = 0 -- the same
    score a weak on-colour card gets for being cut. Eleven lanes (ten colour pairs + colourless)
    priced separately and combined SOFTLY can in principle tell those apart, because the off-colour
    card improves a non-leading lane while the weak on-colour card is cut from its own.

    *** tau -> 0 RECOVERS THE MAX OVER LANES, NOT THE UNRESTRICTED V. ***
    softmax(v/tau) -> one-hot at argmax, so V_0 = max_lane v_lane exactly (asserted numerically by
    --check-tau0). That is NOT identical to deck_value_advantage's V, which builds from the whole
    unrestricted pool and may take a three-colour deck no lane allows. The unrestricted value is
    collected alongside as `v_full`, so the gap is measured rather than assumed.

    *** REPLACEMENT-LEVEL PADDING IS THE OTHER HALF OF THE IDEA -- see class Filler. ***
    Without it the cut dynamic ("a weak card is left out of the deck") and the optionality dynamic
    ("an off-colour card keeps a door open") are ANTI-ALIGNED IN TIME: cuts only bite once the pool
    can fill a deck, optionality only matters before that. --pad-mode capped values pool+filler,
    where filler is replacement-level real cards limited to (draft_len - k) -- what you can still
    acquire -- so a card is worth what it displaces at every pick index, and a lane you cannot
    reach stays short and prices low.

    *** MEASURED: tau BARELY MATTERS, AND A DECAYING SCHEDULE IS NOT NEEDED. ***
    Over the padded DSK+BLB picks, gate 1 barely moves across a wide range of tau (in per-pick sd
    units) and only degrades above that; the hard max over lanes (tau = 0) scores about the same.
    The tie-rate collapse happens at the SMALLEST non-zero tau and buys no accuracy. Fitting tau to
    the human off-colour rate is ill-posed on top of that: the model's off-colour rate at tau -> 0
    already EXCEEDS the human rate in almost every pick-index bucket, so the fit pins to the tau = 0
    boundary and the recovered curve is not monotone. --tau-schedule const is therefore the default
    and geom/linear/fit are kept only to reproduce those negatives.

TWO-STAGE BY DESIGN
    Collection is the expensive half (11 lanes x 15 pools = 180 deck builds per pick, all in ONE
    build_decks_batched call on a shared union axis). It stores the whole (candidate x lane) value
    MATRIX, so every tau schedule, every gate and the tau fit are recomputed offline for free:

      python -m tools.deck_value_multilane --sets DSK --max-drafts 300 --pad-mode capped \
          --out data/deckbuild/ml_dsk.jsonl
      python -m tools.deck_value_multilane --report-only data/deckbuild/ml_dsk.jsonl --tau-sweep

WHAT IS MEASURED (--report-only) -- five arms, one file, identical picks
      max_full   deck_value_advantage's V (unrestricted pool)      -- the baseline being replaced
      max_lane   the tau -> 0 limit, hard max over lanes
      ml_soft    the specified sum_l w_l v_l
      ml_lse     the monotone smooth max
      oncolor    *** THE CONTROL THAT DECIDES THIS ***: on-colour first, then raw card strength.
                 No pools, no decks, no model. Lane restriction imports colour discipline whether
                 or not it imports optionality, so an arm that cannot beat `oncolor` has only
                 rediscovered "stay in your colours" -- popularity, not quality.
    and, beyond the three gates: tie/flat rate, pick-index drift, lane-value-vs-lane-size
    correlation, the strong-off-colour vs weak-on-colour discriminating case, and gate 1 split by
    whether the human PIVOTED (took an off-colour card), which is the only place optionality can
    show up and the only place `oncolor` is guaranteed to fail.

FITTING tau (--tau-schedule fit)
    The target is NOT the gate metric -- fitting tau to maximise human agreement and then reporting
    human agreement is circular. Instead tau_k is chosen so the model's own off-colour pick rate at
    pick index k matches the HUMAN off-colour rate at k. Drafts are split into a FIT half and an
    EVAL half by hash of the draft id; every reported gate number is on the eval half only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.card_features import COLORS, CardFeatureTable
from mtg_deckbuild.draft_stream import DraftPickStore
from mtg_deckbuild.encoding import color_restricted_pool
from tools.deck_value_advantage import Scorer, _cluster_stats, _percentile, report_gate

BASIC_FOR_COLOR = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
ALL_BASICS = tuple(BASIC_FOR_COLOR[c] for c in COLORS)

# Ten two-colour pairs + colourless. Mono-colour decks need no lane of their own: a mono-W build is
# already legal inside the WU lane (colour_restricted_pool keeps a SUBSET of the identity, not an
# exact match), so adding five mono lanes would only duplicate maxima.
LANES: list[tuple[str, frozenset]] = [
    ("".join(p), frozenset(p)) for p in itertools.combinations(COLORS, 2)
] + [("C", frozenset())]
LANE_NAMES = [n for n, _ in LANES]
N_LANES = len(LANES)


# --------------------------------------------------------------------------- pool construction
def lane_pool(pool: dict[str, int], features: CardFeatureTable, cols: frozenset) -> dict[str, int]:
    """`pool` restricted to what a deck of colour identity `cols` can cast, plus its free basics.

    The COLOURLESS lane gets ALL five basics: a colourless deck imposes no requirement on its mana
    base, so any 17 basics serve. Every other lane gets only its own two, which is what makes the
    lane a real constraint rather than a relabelling.
    """
    keep = set(color_restricted_pool(list(pool.keys()), features, set(cols)))
    lp = {nm: c for nm, c in pool.items() if nm in keep}
    for b in (ALL_BASICS if not cols else tuple(BASIC_FOR_COLOR[c] for c in cols)):
        lp[b] = 30
    return lp


def full_pool(pool: dict[str, int]) -> dict[str, int]:
    """The unrestricted pool with all basics free -- the max-based V's build, for the control arm."""
    fp = dict(pool)
    for b in ALL_BASICS:
        fp[b] = max(fp.get(b, 0), 30)
    return fp


# --------------------------------------------------------------------------- replacement padding
class Filler:
    """REPLACEMENT-LEVEL PADDING. Top a pool up to a full end-of-draft field before valuing it.

    *** THE PROBLEM IT FIXES. ***
    V(pool) = D(best_deck(pool)) only penalises a weak card once there are 23 BETTER cards competing
    for the 23 spell slots. At pick 8 you hold eight cards, nothing is cut, and a weak on-colour card
    raises V exactly as much as a good one. So the CUT dynamic (which needs a full pool) and the
    OPTIONALITY dynamic (which only matters early) are anti-aligned in time, and the same effect is
    the drift already measured elsewhere: within-pack V spread collapses across the draft and is
    strongly anti-correlated with pick index, because early V is dominated by HOW MANY playables exist
    rather than how good they are.

    *** THE FIX. *** Value `pool + filler`, where filler supplies the cards you have yet to draft at
    REPLACEMENT quality. Then a card is worth what it beats -- the marginal playable it displaces --
    at every pick index, which is the VORP idea. A card below replacement is cut at pick 8 exactly as
    at pick 38, and V stops growing merely because the pool grew.

    *** PADDING IS PER LANE, AND CAPPED BY THE PICKS YOU HAVE LEFT. ***
    Each lane is padded toward `lane_target` playables in ITS OWN two colours, and the unrestricted
    pool toward `full_target` -- but never by more than (draft_len - k) cards, because that is how
    many cards you can still acquire. This is the difference between "you could still be in any
    lane" and the truth: at pick 8, 37 picks remain and every lane is reachable; at pick 40, five
    remain and a lane you are not already deep in CANNOT get to 23 playables however you pick.
      - mode "capped"  (recommended) applies that cap. A short lane then yields a short spell count,
        the builder covers the gap with basics, and D sees a 28-basic deck and prices it low. That
        low value is the point -- do not "fix" it, it is what makes a late pivot expensive.
      - mode "uniform" pads every lane to the target regardless of picks remaining. Kept as the
        ablation that shows what the cap buys.
    Under "capped", lane size stops distinguishing lanes EARLY (all reachable) and starts
    distinguishing them LATE (only the committed one is reachable) with no scheduled temperature --
    the pick-index behaviour a decaying tau was invented to impose.

    *** FILLER IS REAL CARDS, NOT SYNTHETIC ROWS. ***
    D and the builder both consume [text embedding ++ structured features]; a notional card has
    neither. So filler is drawn from REAL mono-coloured non-land cards of the set whose cross-format
    card_strength sits closest to the measured replacement level for that colour, cycled across
    several distinct names because copy limits cap any one card at 4. Cards appearing in the current
    pool or pack are excluded from the filler list, so filler never collides with a candidate, and
    the list is fixed per pick, so every candidate in a pack sees the IDENTICAL filler.
    """

    def __init__(self, stats: dict, features: CardFeatureTable, strength: dict[str, float],
                 universes: dict[str, list[str]], n_per_color: int = 12):
        self.features = features
        self.repl: dict[str, float] = {c: float(v) for c, v in stats["replacement"].items()}
        self.lane_target = int(stats["lane_target"])
        self.full_target = int(stats["full_target"])
        # Per (set, colour): real mono-colour non-land cards ranked by |strength - replacement|.
        self.pool_by_set: dict[str, dict[str, list[str]]] = {}
        for sc, names in universes.items():
            per: dict[str, list[str]] = {}
            for c in list(COLORS) + [""]:
                target = self.repl.get(c, self.repl.get("W", 0.0))
                cands = []
                for nm in names:
                    f = features.features(nm)
                    if f is None or "land" in f.types or nm not in strength:
                        continue
                    ci = "".join(sorted(f.color_identity))
                    if ci != c:
                        continue
                    cands.append((abs(strength[nm] - target), nm))
                cands.sort()
                per[c] = [nm for _, nm in cands[:n_per_color]]
            self.pool_by_set[sc] = per

    def pad(self, pool: dict[str, int], sc: str, colors: tuple[str, ...], target: int,
            exclude: set[str], remaining: int | None = None) -> dict[str, int]:
        """Add filler in `colors` (round-robin) toward `target` non-land cards, at most `remaining`.

        `remaining` is (draft_len - pick_index): the number of cards still acquirable. Returning a
        pool that is STILL short of the target is the intended outcome, not a failure -- see the
        class docstring.
        """
        have = sum(c for nm, c in pool.items()
                   if (self.features.features(nm) is not None
                       and "land" not in self.features.features(nm).types))
        need = target - have
        if remaining is not None:
            need = min(need, max(0, remaining))
        if need <= 0:
            return pool
        per = self.pool_by_set.get(sc, {})
        # Colourless filler is available to every lane; it is what a real pool's artifacts are.
        queues = [[nm for nm in per.get(c, []) if nm not in exclude] for c in colors]
        out = dict(pool)
        cursor = [0] * len(queues)
        added = 0
        guard = 0
        while added < need and guard < 4 * need + 64:
            guard += 1
            progressed = False
            for qi, q in enumerate(queues):
                if added >= need:
                    break
                while cursor[qi] < len(q):
                    nm = q[cursor[qi]]
                    lim = self.features.copy_limit(nm)
                    if out.get(nm, 0) >= lim:
                        cursor[qi] += 1
                        continue
                    out[nm] = out.get(nm, 0) + 1
                    added += 1
                    progressed = True
                    break
            if not progressed:
                break                       # ran out of distinct filler names; pad as far as we can
        return out


def measure_replacement(store: DraftPickStore, features: CardFeatureTable,
                        strength: dict[str, float], n_drafts: int = 400) -> dict:
    """Measure the replacement level EMPIRICALLY from completed drafts, per colour.

    For each finished draft: take the pool's leading two colours, restrict to that lane, keep the
    top 23 spells by card strength (the deck the drafter could build), and record the WORST kept
    card of each colour. That worst kept card IS the marginal playable -- the thing a new card has
    to beat to matter. Averaged over drafts and pooled across sets, since card_strength is already
    on one cross-format scale.

    Also returns the end-of-draft field sizes used as padding targets: how many playables a finished
    pool holds in total, and how many its leading colour pair holds.
    """
    per_color: dict[str, list[float]] = {c: [] for c in COLORS}
    lane_n, full_n = [], []
    # SECOND-ORDER: does filler quality decay WITHIN a pack? The cards left at pick 12 of a pack are
    # dregs next to pick 2, so a late pivot should be doubly punished (fewer filler AND worse). The
    # direct read is the mean strength of the card actually TAKEN by within-pack position.
    by_pos: dict[int, list[float]] = {}
    seen = 0
    for sc in store.sets:
        for lo, hi in store.draft_bounds(sc):
            if seen >= n_drafts:
                break
            for kk in range(int(lo), int(hi)):
                e = store.example(sc, kk)
                s = strength.get(e["chosen"])
                if s is not None:
                    by_pos.setdefault(min(e["pick_index"] % 15, 14), []).append(s)
            ex = store.example(sc, int(hi) - 1)
            pool = dict(ex["pool_before"])
            pool[ex["chosen"]] = pool.get(ex["chosen"], 0) + 1
            spells = [(nm, c) for nm, c in pool.items()
                      if features.features(nm) is not None
                      and "land" not in features.features(nm).types]
            if sum(c for _, c in spells) < 30:
                continue
            top = set(pool_top_colors(pool, features))
            full_n.append(sum(c for _, c in spells))
            lane = [(nm, c) for nm, c in spells
                    if features.features(nm).color_identity.issubset(top)]
            lane_n.append(sum(c for _, c in lane))
            flat = [nm for nm, c in lane for _ in range(c) if nm in strength]
            flat.sort(key=lambda n: -strength[n])
            kept = flat[:23]
            for col in top:
                s = [strength[n] for n in kept
                     if col in features.features(n).color_identity]
                if s:
                    per_color[col].append(min(s))
            seen += 1
        if seen >= n_drafts:
            break
    repl = {c: (float(np.mean(v)) if v else 0.0) for c, v in per_color.items()}
    # Colourless filler is priced at the mean of the five colours: a colourless card is playable in
    # every lane, so no single colour's depth is the right reference.
    repl[""] = float(np.mean(list(repl.values())))
    return {"replacement": repl, "n_drafts": seen,
            "pack_position_strength": [
                (float(np.mean(by_pos[i])) if by_pos.get(i) else None) for i in range(15)],
            "lane_target": int(round(float(np.mean(lane_n)))) if lane_n else 26,
            "full_target": int(round(float(np.mean(full_n)))) if full_n else 42,
            "lane_n_sd": float(np.std(lane_n)) if lane_n else 0.0,
            "per_color_n": {c: len(v) for c, v in per_color.items()}}


def pool_top_colors(pool: dict[str, int], features: CardFeatureTable, n: int = 2) -> str:
    """The pool's leading `n` colours, by how many pool CARDS each colour appears in the identity of.

    Counts cards, not pips: a drafter is "in white" because of how many white cards they hold, and
    weighting by pip count would let one WWW card outvote three W cards.
    """
    cnt = {c: 0.0 for c in COLORS}
    for nm, k in pool.items():
        f = features.features(nm)
        if f is None or f.is_basic:
            continue
        for c in f.color_identity:
            cnt[c] += k
    return "".join(sorted(sorted(COLORS, key=lambda c: -cnt[c])[:n]))


def card_ci(nm: str, features: CardFeatureTable) -> str:
    f = features.features(nm)
    return "" if f is None else "".join(sorted(f.color_identity))


# --------------------------------------------------------------------------- collection
def collect(args) -> list[dict]:
    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)
    scorer = Scorer(args, features, embedder, device)
    b_tag = (f"LEARNED {Path(args.builder).name} (decode={args.decode})" if scorer.bnet
             else f"heuristic top-{args.n_spells}-by-strength")
    v_tag = f"MODEL {Path(args.value_model).name}" if scorer.vnet else "heuristic (castability)"
    print(f"best_deck = {b_tag};  D = {v_tag};  {N_LANES} lanes {LANE_NAMES}")

    store = DraftPickStore(args.pick_store, sets=args.sets)
    print(f"pick store: {store.sets}")

    filler = None
    if args.pad_mode != "none":
        if args.pad_stats.exists() and not args.remeasure_replacement:
            stats = json.loads(args.pad_stats.read_text(encoding="utf-8"))
        else:
            stats = measure_replacement(store, features, scorer.strength, args.pad_measure_drafts)
            args.pad_stats.parent.mkdir(parents=True, exist_ok=True)
            args.pad_stats.write_text(json.dumps(stats, indent=1), encoding="utf-8")
        if args.lane_target:
            stats["lane_target"] = args.lane_target
        if args.full_target:
            stats["full_target"] = args.full_target
        filler = Filler(stats, features, scorer.strength,
                        {sc: store.universe_names(sc) for sc in store.sets})
        print(f"PADDING = {args.pad_mode.upper()}. replacement strength per colour: "
              f"{ {k: round(v, 3) for k, v in stats['replacement'].items()} }")
        print(f"  measured on {stats['n_drafts']} finished drafts; padding each lane toward "
              f"{stats['lane_target']} playables and the full pool toward {stats['full_target']} "
              f"(end-of-draft field sizes, lane sd {stats.get('lane_n_sd', 0):.1f})")
        if args.pad_mode == "capped":
            print(f"  filler CAPPED at draft_len({args.draft_len}) - pick_index cards")
        if "pack_position_strength" in stats:
            q = stats["pack_position_strength"]
            print("  filler-quality check -- mean card_strength of the card TAKEN, by within-pack "
                  "position:")
            print("    " + "  ".join(f"p{i}:{v:+.2f}" for i, v in enumerate(q) if v is not None))
        for sc in store.sets:
            ex = {c: filler.pool_by_set[sc].get(c, [])[:2] for c in list(COLORS) + [""]}
            print(f"  {sc} filler examples: { {k: v for k, v in ex.items()} }")

    rows: list[dict] = []
    t0 = time.time()
    for sc in store.sets:
        scorer.prepare_format(sc, store)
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
                    pack = [c for c in pack if c in scorer.strength]
                if len(pack) < 2 or ex["chosen"] not in pack:
                    continue
                base = dict(ex["pool_before"])
                skill = ex["skill"] if args.skill == "draft" else float(args.skill)
                if skill is None:
                    skill = 0.5
                is_trad = ex["is_traditional"]

                # ---- ONE batch: (1 base + n candidates) x (1 unrestricted + N_LANES lanes) ----
                # The base row is not decoration: it supplies dV per candidate AND the per-pick
                # scale used to make tau dimensionless (see --tau-scale sd).
                variants = [None] + pack
                # Filler names are fixed ONCE per pick (excluding everything in the pool or the
                # pack), so every candidate is compared against the identical replacement field.
                excl = set(base) | set(pack)
                rem = (max(0, args.draft_len - kk) if args.pad_mode == "capped" else None)
                pools: list[dict[str, int]] = []
                pad_n: list[int] = []            # padded playables, base variant only
                for c in variants:
                    p = dict(base)
                    if c is not None:
                        p[c] = p.get(c, 0) + 1
                    fp = full_pool(p)
                    if filler is not None:
                        fp = filler.pad(fp, sc, tuple(COLORS) + ("",), filler.full_target, excl,
                                        rem)
                    pools.append(fp)
                    for _nm, cols in LANES:
                        lp = lane_pool(p, features, cols)
                        if filler is not None:
                            cc = (tuple(sorted(cols)) + ("",)) if cols else ("",)
                            lp = filler.pad(lp, sc, cc, filler.lane_target, excl, rem)
                        pools.append(lp)
                        if c is None:
                            pad_n.append(int(sum(
                                n for nm, n in lp.items()
                                if features.features(nm) is not None
                                and "land" not in features.features(nm).types)))
                v = scorer.value(scorer.build(pools, sc, skill, is_trad), skill, is_trad)
                if not np.all(np.isfinite(v)):
                    continue
                v = v.reshape(len(variants), 1 + N_LANES)
                v_full = v[:, 0]
                v_lane = v[:, 1:]

                pc = pool_top_colors(base, features)
                # How many PLAYABLES each lane actually has in the base pool. A lane holding 11
                # spells cannot fill a 23-spell deck, so its D is dominated by "how empty is this
                # deck" rather than by card quality -- the single most important thing to know
                # when reading any lane result.
                n_full = sum(c for nm, c in base.items()
                             if (features.features(nm) is not None
                                 and "land" not in features.features(nm).types))
                lane_n = []
                for _nm, cols in LANES:
                    keep = set(color_restricted_pool(list(base.keys()), features, set(cols)))
                    lane_n.append(int(sum(
                        c for nm, c in base.items()
                        if nm in keep and features.features(nm) is not None
                        and "land" not in features.features(nm).types)))
                rows.append({
                    "set_code": sc, "draft_start": int(lo), "pick_row": int(k),
                    "pick_index": int(kk), "pack_size": len(pack),
                    "pool_size": int(sum(base.values())),
                    "skill": (None if ex["skill"] is None else float(ex["skill"])),
                    "skill_used": float(skill), "is_traditional": float(is_trad),
                    "chosen": ex["chosen"], "chosen_idx": pack.index(ex["chosen"]),
                    "candidates": pack,
                    "lanes": LANE_NAMES,
                    "pool_colors": pc,
                    "cand_ci": [card_ci(c, features) for c in pack],
                    "lane_n": lane_n, "full_n": int(n_full),
                    "pad_mode": args.pad_mode, "remaining": (rem if rem is not None else -1),
                    "lane_n_pad": (pad_n or lane_n),
                    # index 0 of both arrays is the BASE pool (no candidate added).
                    "v_full": [float(x) for x in v_full],
                    "v_lane": [[float(x) for x in r] for r in v_lane],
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


# --------------------------------------------------------------------------- multi-lane V
def softmax_value(vl: np.ndarray, tau: float, combine: str = "soft") -> np.ndarray:
    """(C, L) lane values, one temperature -> (C,) combined value. Both rules -> max as tau -> 0.

    combine="soft"  the SPECIFIED rule: sum_l w_l v_l with w = softmax(v/tau). A Boltzmann
                    EXPECTATION over lanes.
                    *** IT IS NOT MONOTONE IN v_l, AND THAT BREAKS THE WHOLE POINT. ***
                    d/dv_l [sum_j w_j v_j] = w_l * (1 + (v_l - V)/tau), which is NEGATIVE whenever
                    lane l sits more than tau BELOW the current combined value. Improving a weak
                    lane then pulls probability mass onto a bad outcome faster than it improves it,
                    and V goes DOWN. Since the off-colour card's lane is by construction a
                    non-leading one, the rule can punish exactly the card it was introduced to
                    reward -- measured below, and it does.
    combine="lse"   tau * logsumexp(v/tau) - tau*log(L): the smooth maximum. Strictly increasing in
                    every v_l (its gradient is the softmax weight itself, always positive), so
                    "a better lane can never lower the pool's value" holds by construction. Same
                    tau -> 0 limit. This is the rule the optionality argument actually implies.
    combine="max"   the hard max over lanes; tau ignored.
    """
    if combine == "max" or tau <= 0:
        return vl.max(axis=1)
    m = vl.max(axis=1, keepdims=True)
    z = (vl - m) / tau
    e = np.exp(z)
    if combine == "lse":
        return (m[:, 0] + tau * np.log(e.sum(axis=1)) - tau * math.log(vl.shape[1]))
    w = e / e.sum(axis=1, keepdims=True)
    return (w * vl).sum(axis=1)


def tau_of_k(k: int, args) -> float:
    if args.tau_schedule == "const":
        return args.tau0
    if args.tau_schedule == "geom":
        return args.tau0 * (args.tau_decay ** max(0, k - args.tau_k0))
    if args.tau_schedule == "linear":
        return args.tau0 * max(0.0, 1.0 - max(0, k - args.tau_k0) / float(args.tau_kmax))
    raise ValueError(args.tau_schedule)


def pick_scale(r: dict) -> float:
    """Per-pick unit for tau: the spread of the BASE pool's value across lanes.

    V is a sigmoid of an arbitrary score, so an absolute tau is meaningless across builders and
    across D's. The base row is candidate-independent, so dividing by it rescales every candidate
    in a pick identically and cannot reorder them by itself. Floored so a degenerate pick (all
    lanes equal) falls back to the hard max instead of dividing by ~0.
    """
    s = float(np.std(np.asarray(r["v_lane"][0], dtype=np.float64)))
    return s if s > 1e-9 else 0.0


def multilane_values(r: dict, tau: float, scale: str, combine: str = "soft") -> np.ndarray:
    """-> (n_candidates,) V_multi, base row dropped."""
    vl = np.asarray(r["v_lane"], dtype=np.float64)
    t = tau * pick_scale(r) if scale == "sd" else tau
    return softmax_value(vl, t, combine)[1:]


def oncolor_strength_scores(r: dict) -> np.ndarray:
    """*** THE CONTROL THAT MATTERS FOR THIS EXPERIMENT. ***
    Rank the pack by (is the card inside the pool's top-2 colours, then card strength). No pools,
    no decks, no model -- just "stay in your colours and take the best card". Any lane machinery
    that does not beat THIS has only rediscovered colour discipline, which is the most predictable
    thing a human drafter does and is popularity, not quality.
    """
    top = set(r["pool_colors"])
    out = []
    for ci, s in zip(r["cand_ci"], r["strength"]):
        on = (not ci) or set(ci).issubset(top)
        out.append((1000.0 if on else 0.0) + (s if s is not None else -5.0))
    return np.asarray(out, dtype=np.float64)


def make_adv_rows(rows: list[dict], tau_fn, scale: str, aggregate: str = "mean",
                  arm: str = "multi", combine: str = "soft") -> list[dict]:
    """Project the (candidate x lane) matrices onto the row format tools.deck_value_advantage's
    report_gate consumes, so every arm goes through the IDENTICAL gate code."""
    out = []
    for r in rows:
        base = float("nan")
        if arm == "multi":
            vl = np.asarray(r["v_lane"], dtype=np.float64)
            t = tau_fn(r["pick_index"]) * (pick_scale(r) if scale == "sd" else 1.0)
            allv = softmax_value(vl, t, combine)
            v, base = allv[1:], float(allv[0])
        elif arm == "max_lane":
            vl = np.asarray(r["v_lane"], dtype=np.float64).max(axis=1)
            v, base = vl[1:], float(vl[0])
        elif arm == "oncolor":
            v = oncolor_strength_scores(r)
        else:                                    # "full": the unrestricted max-based V
            vf = np.asarray(r["v_full"], dtype=np.float64)
            v, base = vf[1:], float(vf[0])
        agg = float(v.mean()) if aggregate == "mean" else float(v.max())
        o = {k: r[k] for k in ("set_code", "draft_start", "pick_row", "pick_index", "pack_size",
                               "pool_size", "skill", "is_traditional", "chosen", "chosen_idx",
                               "candidates", "strength")}
        o["v"] = [float(x) for x in v]
        o["adv"] = [float(x - agg) for x in v]
        o["a_chosen"] = float(v[r["chosen_idx"]] - agg)
        # The SEQUENTIAL reward V(pool+chosen) - V(pool). Not used by the gates (they are
        # pack-relative) but it is the quantity whose pick-index drift is under test.
        o["dv_chosen"] = float(v[r["chosen_idx"]] - base)
        out.append(o)
    return out


# --------------------------------------------------------------------------- extra measurements
def resolution(adv_rows: list[dict]) -> tuple[float, float]:
    """(mean fraction of other candidates tying with the chosen card, fraction of FLAT packs)."""
    ties, flat = [], []
    for r in adv_rows:
        a = r["adv"]
        me = a[r["chosen_idx"]]
        ties.append((sum(1 for x in a if x == me) - 1) / max(len(a) - 1, 1))
        flat.append(float(len(set(a)) == 1))
    return 100.0 * float(np.mean(ties)), 100.0 * float(np.mean(flat))


def pivot_picks(rows: list[dict], adv_by_arm: dict[str, list[dict]], min_pool: int) -> None:
    """Gate 1 split by whether the human PIVOTED -- took a card outside their own top-2 colours.

    *** THIS IS WHERE OPTIONALITY HAS TO SHOW UP OR IT DOES NOT EXIST. ***
    The `oncolor` control ranks every off-colour card last by construction, so on pivot picks it
    must score far BELOW random. Any arm that understands "this off-colour card is worth keeping the
    door open for" should beat it there. If multi-lane cannot beat a control that is guaranteed to
    fail on exactly these picks, it has no optionality signal at all -- only colour discipline.
    """
    idx_p, idx_o = [], []
    for i, r in enumerate(rows):
        if r["pool_size"] < min_pool:
            continue
        ci = r["cand_ci"][r["chosen_idx"]]
        if not ci:
            continue                          # colourless pick is neither
        (idx_p if not set(ci).issubset(set(r["pool_colors"])) else idx_o).append(i)
    print(f"\n{'='*78}\nPIVOT vs STAY -- gate 1 split by whether the human took an OFF-colour card")
    print(f"  pivot picks {len(idx_p)}  ({100*len(idx_p)/max(len(idx_p)+len(idx_o),1):.1f}% of "
          f"colour-bearing picks with a pool >= {min_pool})")
    print(f"  {'arm':<12} {'PIVOT picks':>18} {'STAY picks':>18}")
    for arm, ar in adv_by_arm.items():
        cells = []
        for idxs in (idx_p, idx_o):
            pv, cl = [], []
            for i in idxs:
                p = _percentile(ar[i]["adv"], ar[i]["chosen_idx"])
                if p is not None:
                    pv.append(p)
                    cl.append(f"{rows[i]['set_code']}:{rows[i]['draft_start']}")
            if len(pv) < 20:
                cells.append(f"{'-':>18}")
                continue
            m, se, _, _ = _cluster_stats(np.array(pv), np.array(cl))
            cells.append(f"{m:>11.2f}+/-{se:<4.2f}")
        print(f"  {arm:<12} {cells[0]} {cells[1]}")


def discriminating_case(rows: list[dict], adv_by_arm: dict[str, list[dict]], margin: float,
                        min_pool: int) -> None:
    """The case the whole idea exists for: a pack holding BOTH a high-strength OFF-colour card and a
    low-strength ON-colour card. On/off is judged against the POOL's leading two colours.

    Every qualifying (off, on) PAIR inside a pack is one observation; SEs are clustered by draft,
    since one draft contributes many pairs from a shared pool.
    """
    pairs: list[tuple[int, int, int, float]] = []      # (row idx, off idx, on idx, strength gap)
    for i, r in enumerate(rows):
        if r["pool_size"] < min_pool:
            continue
        top = set(r["pool_colors"])
        offs, ons = [], []
        for j, (ci, s) in enumerate(zip(r["cand_ci"], r["strength"])):
            if s is None:
                continue
            if ci and not set(ci).issubset(top):
                offs.append((j, s))
            elif ci:
                ons.append((j, s))
        for jo, so in offs:
            for jn, sn in ons:
                if so - sn >= margin:
                    pairs.append((i, jo, jn, so - sn))
    print(f"\n{'='*78}\nDISCRIMINATING CASE -- strong OFF-colour vs weak ON-colour in the same pack")
    print(f"  (pool >= {min_pool} cards, strength gap >= {margin:.2f}; on/off vs the pool's top-2 "
          f"colours)")
    if len(pairs) < 20:
        print(f"  only {len(pairs)} qualifying pairs -- not enough")
        return
    cl = np.array([f"{rows[i]['set_code']}:{rows[i]['draft_start']}" for i, _, _, _ in pairs])
    gap = np.array([g for _, _, _, g in pairs])
    print(f"  {len(pairs)} pairs from {len(set(cl))} drafts, mean strength gap {gap.mean():+.2f}")
    print(f"  {'arm':<12} {'off>on':>12} {'tied':>12} {'off<on':>12}")
    for arm, ar in adv_by_arm.items():
        hi = np.array([float(ar[i]["v"][jo] > ar[i]["v"][jn]) for i, jo, jn, _ in pairs])
        eq = np.array([float(ar[i]["v"][jo] == ar[i]["v"][jn]) for i, jo, jn, _ in pairs])
        m, se, _, _ = _cluster_stats(100.0 * hi, cl)
        me, see, _, _ = _cluster_stats(100.0 * eq, cl)
        print(f"  {arm:<12} {m:>7.1f}+/-{se:<4.1f} {me:>7.1f}+/-{see:<4.1f} "
              f"{100-m-me:>11.1f}")
    print("  A max-based V rates the two ~equal (the off-colour card enters no deck); the claim "
          "under test\n  is that multi-lane V puts the stronger off-colour card ahead.")


def lane_diagnostics(rows: list[dict]) -> None:
    """Is a lane's value about CARD QUALITY, or just about how full the lane is?

    A colour-restricted pool is roughly half the size of the full one, so at pick 30 the leading
    lane may hold 12 playables against a 23-spell target. D then spends most of its range on the
    resulting 28-basic deck, and V_lane collapses onto lane SIZE. If that correlation is near 1 the
    whole multi-lane signal is a colour-matching counter wearing a deck-builder's clothes.
    """
    if "lane_n" not in rows[0]:
        return
    ln = np.array([r["lane_n"] for r in rows], dtype=np.float64)          # (R, L) REAL cards only
    lp = np.array([r.get("lane_n_pad", r["lane_n"]) for r in rows], dtype=np.float64)
    fn = np.array([r["full_n"] for r in rows], dtype=np.float64)
    vb = np.array([r["v_lane"][0] for r in rows], dtype=np.float64)       # base pool, (R, L)
    vf = np.array([r["v_full"][0] for r in rows], dtype=np.float64)
    best = ln.max(axis=1)
    print(f"\n{'='*78}\nLANE DIAGNOSTICS -- is a lane deck even fillable?  "
          f"(pad_mode={rows[0].get('pad_mode','none')})")
    print(f"  REAL playables in the FULL pool:   mean {fn.mean():5.1f}   "
          f"(a 40-card deck wants ~23)")
    print(f"  REAL playables in the BEST lane:   mean {best.mean():5.1f}   "
          f"fillable (>=23) on {100*float((best>=23).mean()):.1f}% of picks")
    print(f"  REAL playables in the MEAN lane:   mean {ln.mean():5.1f}")
    print(f"  AFTER PADDING, mean lane:          mean {lp.mean():5.1f}   "
          f"lane reaches 23 on {100*float((lp>=23).mean()):.1f}% of lane-pools")
    fl = ln.ravel(); fv = vb.ravel()
    print(f"  corr(REAL lane playables, V_lane)   = {np.corrcoef(fl, fv)[0,1]:+.4f} "
          f"(n={len(fl)} lane-pools)")
    print(f"  corr(PADDED lane playables, V_lane) = {np.corrcoef(lp.ravel(), fv)[0,1]:+.4f}")
    print(f"  corr(best-lane playables, V_full)   = {np.corrcoef(best, vf)[0,1]:+.4f}")
    print("  A correlation near +1 means V_lane is measuring LANE SIZE, not deck quality, and "
          "every\n  downstream number is a colour-matching statistic.")


def lane_entropy_by_pick(rows: list[dict], tau: float, scale: str) -> None:
    """Effective number of LIVE lanes by pick index, at a CONSTANT tau.

    The decaying-tau schedule existed to encode "many lanes live early, committed late". With
    filler capped by remaining picks, an unreachable lane is structurally short and its value is
    low, so the softmax should concentrate ON ITS OWN. exp(entropy of w) is the effective lane
    count: if it falls across the draft at fixed tau, the constraint is doing the work and the
    schedule is redundant.
    """
    per: dict[int, list[float]] = {}
    short: dict[int, list[float]] = {}
    for r in rows:
        vl = np.asarray(r["v_lane"][0], dtype=np.float64)
        t = tau * (pick_scale(r) if scale == "sd" else 1.0)
        if t <= 0:
            continue
        z = (vl - vl.max()) / t
        w = np.exp(z); w /= w.sum()
        h = float(-(w * np.log(np.clip(w, 1e-300, None))).sum())
        per.setdefault(r["pick_index"] // 5, []).append(math.exp(h))
        short.setdefault(r["pick_index"] // 5, []).append(
            float(np.mean(np.asarray(r.get("lane_n_pad", r["lane_n"])) < 23)))
    print(f"\n{'='*78}\nLANE CONCENTRATION at CONSTANT tau={tau} ({scale} units)")
    print(f"  {'picks':<10} {'n':>7} {'eff. live lanes (exp H)':>26} {'lanes short of 23':>19}")
    for b in sorted(per):
        s = f"{100*float(np.mean(short[b])):.0f}%" if b in short else "-"
        print(f"  {b*5:>3}-{b*5+4:<6} {len(per[b]):>7} {float(np.mean(per[b])):>26.2f} {s:>19}")
    print("  A falling column at FIXED tau means the pick-index behaviour is emergent and the "
          "decaying\n  tau schedule can be deleted.")


def drift_diagnostics(rows: list[dict], arms: dict[str, list[dict]]) -> None:
    """Is V comparable ACROSS pick index, or does it drift with pool size?

    Two symptoms, both previously measured on the max-based signal: mean reward positive at pick 0
    against ~0 later, and the within-pack spread of V collapsing across the draft, strongly
    anti-correlated with pick index. Padding is supposed to remove both, because the field the deck is
    chosen from stops growing with the pool.
    """
    print(f"\n{'='*78}\nPICK-INDEX DRIFT -- is V comparable across k?")
    print(f"  {'arm':<12} {'corr(k, within-pack sd)':>25} {'sd @ first k':>14} {'sd @ last k':>13} "
          f"{'corr(k, mean dV)':>18}")
    for name, ar in arms.items():
        k = np.array([r["pick_index"] for r in ar], dtype=np.float64)
        sd = np.array([float(np.std(r["v"])) for r in ar])
        ok = np.isfinite(sd) & (sd >= 0)
        c = float(np.corrcoef(k[ok], sd[ok])[0, 1]) if sd[ok].std() > 0 else float("nan")
        ks = sorted(set(k))
        lo_sd = float(np.mean(sd[k == ks[0]]))
        hi_sd = float(np.mean(sd[k == ks[-1]]))
        # dV of the chosen pick against the BASE pool -- the sequential reward, which is where the
        # pick-0 drift lived. Only available for arms carrying a base value.
        dv = np.array([r.get("dv_chosen", np.nan) for r in ar], dtype=np.float64)
        m = np.isfinite(dv)
        cd = (float(np.corrcoef(k[m], dv[m])[0, 1]) if m.sum() > 10 and dv[m].std() > 0
              else float("nan"))
        print(f"  {name:<12} {c:>25.4f} {lo_sd:>14.5f} {hi_sd:>13.5f} {cd:>18.4f}")
    # the reward level itself, by pick index, for the two arms that have a base pool
    print(f"\n  mean dV(chosen pick) by pick index -- the level that used to be +0.040 at pick 0:")
    print(f"  {'picks':<10} " + "".join(f"{n:>14}" for n in arms))
    ks = sorted({r["pick_index"] // 5 for r in next(iter(arms.values()))})
    for b in ks:
        cells = []
        for _n, ar in arms.items():
            d = [r["dv_chosen"] for r in ar
                 if r["pick_index"] // 5 == b and np.isfinite(r.get("dv_chosen", np.nan))]
            cells.append(f"{np.mean(d):>+14.5f}" if d else f"{'-':>14}")
        print(f"  {b*5:>3}-{b*5+4:<6} " + "".join(cells))


def property_tests(rows: list[dict], tau_fn, scale: str, margin: float, min_pool: int,
                   combine: str) -> None:
    """The three required properties, as measurements rather than assertions.

    (i)  a strong OFF-colour card RAISES V;
    (ii) a weak ON-colour card does not;
    (iii) tau -> 0 recovers the max over lanes EXACTLY.
    dV is measured against the BASE pool row, which is why it is collected.
    """
    print(f"\n{'='*78}\nPROPERTY TESTS")
    strong = np.percentile([s for r in rows for s in r["strength"] if s is not None], 70)
    weak = np.percentile([s for r in rows for s in r["strength"] if s is not None], 30)
    d_off, d_on, f_off, f_on = [], [], [], []
    for r in rows:
        if r["pool_size"] < min_pool:
            continue
        top = set(r["pool_colors"])
        vl = np.asarray(r["v_lane"], dtype=np.float64)
        t = tau_fn(r["pick_index"]) * (pick_scale(r) if scale == "sd" else 1.0)
        vm = softmax_value(vl, t, combine)
        vf = np.asarray(r["v_full"], dtype=np.float64)
        for j, (ci, s) in enumerate(zip(r["cand_ci"], r["strength"])):
            if s is None or not ci:
                continue
            off = not set(ci).issubset(top)
            if off and s >= strong:
                d_off.append(vm[j + 1] - vm[0]); f_off.append(vf[j + 1] - vf[0])
            elif (not off) and s <= weak:
                d_on.append(vm[j + 1] - vm[0]); f_on.append(vf[j + 1] - vf[0])
    for label, dm, df in (("strong OFF-colour", d_off, f_off), ("weak ON-colour", d_on, f_on)):
        if not dm:
            continue
        dm, df = np.array(dm), np.array(df)
        print(f"  {label:<20} n={len(dm):>6}   multi-lane dV mean {dm.mean():+.5f}  "
              f"frac>0 {float((dm>0).mean()):.3f}   |   max-based dV mean {df.mean():+.5f}  "
              f"frac>0 {float((df>0).mean()):.3f}")
    if d_off and d_on:
        print(f"  separation (strong-off minus weak-on): multi-lane "
              f"{np.mean(d_off)-np.mean(d_on):+.5f}   max-based "
              f"{np.mean(f_off)-np.mean(f_on):+.5f}")
    # (iii) tau -> 0, for BOTH combine rules
    # lse's residual at temperature t is bounded by t*log(L) analytically (the -t*log(L) shift plus
    # the log-sum over L-1 exponentially small terms), so the tolerance must scale with t, not be a
    # fixed epsilon -- otherwise the exact limit reads as a failure.
    t0 = 1e-9
    tol = {"soft": 1e-12, "lse": 2.0 * t0 * math.log(N_LANES)}
    for cmb in ("soft", "lse"):
        err = 0.0
        for r in rows[:2000]:
            vl = np.asarray(r["v_lane"], dtype=np.float64)
            err = max(err, float(np.abs(softmax_value(vl, t0, cmb) - vl.max(axis=1)).max()))
        print(f"  tau->0 ({cmb}) vs hard max over lanes: max abs diff {err:.3e} over "
              f"{min(len(rows),2000)} picks, tol {tol[cmb]:.1e}  "
              f"({'OK' if err <= tol[cmb] else 'MISMATCH'})")
    # MONOTONICITY. *** READ THIS DIFFERENTLY DEPENDING ON PADDING. ***
    # UNPADDED, adding a card can only ADD options, so no lane value may fall and V must not either
    # -- any drop is the non-monotone softmax pulling weight onto a bad lane, i.e. a broken
    # combiner. PADDED, a drop is CORRECT and is the whole point: the new card displaces a
    # replacement-level filler card, so taking something below replacement really does leave you
    # worse off than the pick you could have made. Only the gap between the two rules is diagnostic.
    for cmb in ("soft", "lse"):
        viol = tot = 0
        lane_drop = 0
        for r in rows:
            vl = np.asarray(r["v_lane"], dtype=np.float64)
            t = tau_fn(r["pick_index"]) * (pick_scale(r) if scale == "sd" else 1.0)
            v = softmax_value(vl, t, cmb)
            viol += int((v[1:] < v[0] - 1e-12).sum())
            lane_drop += int((vl[1:] < vl[0] - 1e-12).any(axis=1).sum())
            tot += len(v) - 1
        print(f"  monotonicity ({cmb}): V went DOWN after adding a card on {100*viol/max(tot,1):.1f}% "
              f"of {tot} candidates (per-lane values fell on {100*lane_drop/max(tot,1):.1f}%)")
    # and how far the max over lanes is from the unrestricted build
    ml = np.array([max(row) for r in rows for row in r["v_lane"][1:]])
    fu = np.array([x for r in rows for x in r["v_full"][1:]])
    print(f"  max-over-lanes vs UNRESTRICTED V(pool): mean diff {np.mean(ml-fu):+.5f}, "
          f"corr {np.corrcoef(ml, fu)[0,1]:+.4f}, n={len(ml)} candidate builds")
    print("    (they are different functions -- a lane forbids the 3-colour builds the "
          "unrestricted\n     builder may pick -- so tau->0 recovers the max over LANES, not "
          "deck_value_advantage's V.)")


# --------------------------------------------------------------------------- tau fitting
def offcolor_rate_human(rows: list[dict], bucket: int) -> dict[int, tuple[float, int]]:
    out: dict[int, list[float]] = {}
    for r in rows:
        top = set(r["pool_colors"])
        ci = r["cand_ci"][r["chosen_idx"]]
        if not ci:
            continue                          # colourless card is on-colour in every lane
        out.setdefault(r["pick_index"] // bucket, []).append(
            float(not set(ci).issubset(top)))
    return {k: (float(np.mean(v)), len(v)) for k, v in out.items()}


def offcolor_rate_model(rows: list[dict], tau: float, scale: str, bucket: int,
                        combine: str = "soft") -> dict[int, tuple[float, int]]:
    """The rate at which argmax_c V_multi(c) is an off-colour card, at one temperature."""
    out: dict[int, list[float]] = {}
    for r in rows:
        v = multilane_values(r, tau, scale, combine)
        j = int(np.argmax(v))
        ci = r["cand_ci"][j]
        if not ci:
            continue
        out.setdefault(r["pick_index"] // bucket, []).append(float(not set(ci).issubset(
            set(r["pool_colors"]))))
    return {k: (float(np.mean(v)), len(v)) for k, v in out.items()}


def fit_tau(fit_rows: list[dict], grid: np.ndarray, scale: str, bucket: int,
            combine: str = "soft") -> dict[int, float]:
    """tau_b per pick-index bucket, chosen so the model's off-colour pick rate matches the human's.

    Deliberately NOT fitted to the gate metric: tau tuned to maximise human agreement and then
    scored on human agreement would be reporting its own objective. The off-colour rate is a
    different statistic of the same data, and it is the one the schedule is supposed to reproduce.
    """
    human = offcolor_rate_human(fit_rows, bucket)
    model = {t: offcolor_rate_model(fit_rows, t, scale, bucket, combine) for t in grid}
    out: dict[int, float] = {}
    print(f"\n{'='*78}\nTAU FIT -- match the model's off-colour pick rate to the human's")
    print(f"  {'picks':<10} {'n':>6} {'human':>8} {'tau':>9} {'model':>8}   "
          f"{'rate range over the grid':>26}")
    for b in sorted(human):
        h, n = human[b]
        cand = [(abs(model[t].get(b, (np.nan, 0))[0] - h), t) for t in grid
                if model[t].get(b, (np.nan, 0))[1] > 0]
        if not cand:
            continue
        best = min(cand)[1]
        rates = [model[t][b][0] for t in grid if b in model[t]]
        out[b] = float(best)
        print(f"  {b*bucket:>3}-{b*bucket+bucket-1:<6} {n:>6} {h:>8.3f} {best:>9.3f} "
              f"{model[best][b][0]:>8.3f}   [{min(rates):.3f}, {max(rates):.3f}]")
    span = [max(model[t][b][0] for t in grid if b in model[t]) -
            min(model[t][b][0] for t in grid if b in model[t]) for b in sorted(human)]
    print(f"  identifiability: the off-colour rate moves by {np.mean(span):.3f} on average across "
          f"the\n  whole tau grid. A span near 0 means tau is NOT identified and the fit is noise.")
    return out


# --------------------------------------------------------------------------- report driver
def run_report(rows: list[dict], args) -> None:
    ks = sorted({r["pick_index"] for r in rows})
    sc = np.array([pick_scale(r) for r in rows])
    print(f"{len(rows)} picks, pick_index {min(ks)}-{max(ks)}, "
          f"{len({(r['set_code'], r['draft_start']) for r in rows})} drafts")
    print(f"per-pick across-lane sd of V (the tau unit): mean {sc.mean():.5f}, "
          f"median {np.median(sc):.5f}, zero on {100*float((sc==0).mean()):.1f}% of picks")

    tau_fn = lambda k: tau_of_k(k, args)
    eval_rows = rows
    if args.tau_schedule == "fit":
        # Split by draft so the fit half and the eval half share no pool, no player, no skill.
        def half(r):
            return hash((r["set_code"], int(r["draft_start"]))) % 2
        fit_rows = [r for r in rows if half(r) == 0]
        eval_rows = [r for r in rows if half(r) == 1]
        print(f"\nfit half {len(fit_rows)} picks / eval half {len(eval_rows)} picks (split by draft)")
        grid = np.concatenate([[0.0], np.geomspace(args.fit_tau_lo, args.fit_tau_hi, args.fit_n)])
        table = fit_tau(fit_rows, grid, args.tau_scale, args.fit_bucket, args.combine)
        fitted_hi = max(table) if table else 0
        tau_fn = lambda k: table.get(min(k // args.fit_bucket, fitted_hi), 0.0)
        print("  *** every gate below is on the EVAL half only ***")
    else:
        print(f"\ntau schedule = {args.tau_schedule} (tau0={args.tau0}, decay={args.tau_decay}, "
              f"k0={args.tau_k0}, kmax={args.tau_kmax}, scale={args.tau_scale})")
        print("  " + "  ".join(f"k={k}:{tau_of_k(k, args):.3f}"
                               for k in ks[::max(1, len(ks) // 8)]))

    mk = lambda arm, cmb="soft": make_adv_rows(eval_rows, tau_fn, args.tau_scale, args.aggregate,
                                               arm, cmb)
    arms = {
        "max_full": mk("full"),          # deck_value_advantage's V, the baseline being replaced
        "max_lane": mk("max_lane"),      # tau -> 0 limit of the multi-lane rule
        "ml_soft": mk("multi", "soft"),  # the SPECIFIED sum_l w_l v_l
        "ml_lse": mk("multi", "lse"),    # the monotone smooth max
        "oncolor": mk("oncolor"),        # control: on-colour first, then raw card strength
    }
    headline = "ml_soft" if args.combine == "soft" else "ml_lse"

    lane_diagnostics(eval_rows)
    lane_entropy_by_pick(eval_rows, args.tau_fixed, args.tau_scale)
    drift_diagnostics(eval_rows, {k: arms[k] for k in ("max_full", "max_lane", headline)})

    print(f"\n{'='*78}\nRESOLUTION -- ties and flat packs (the first thing to check)")
    print(f"  {'arm':<12} {'ties with chosen':>18} {'FLAT packs':>13}")
    for name, ar in arms.items():
        t, f = resolution(ar)
        print(f"  {name:<12} {t:>17.1f}% {f:>12.1f}%")
    print("  Baseline to beat (max-based, learned builder, DSK+BLB, start-pick 23): "
          "26.0% ties / 17.5% flat.")

    property_tests(eval_rows, tau_fn, args.tau_scale, args.margin, args.min_pool, args.combine)
    discriminating_case(eval_rows, arms, args.margin, args.min_pool)
    pivot_picks(eval_rows, arms, args.min_pool)

    if args.tau_sweep:
        print(f"\n{'='*78}\nTAU SWEEP (constant tau, {args.tau_scale} units) -- gate 1 percentile "
              f"and the discriminating case")
        cl = np.array([f"{r['set_code']}:{r['draft_start']}" for r in eval_rows])
        print(f"  {'tau':>8} {'rule':>6} {'gate1':>14} {'ties':>7} {'flat':>7}")
        for t in [0.0] + list(np.geomspace(0.05, 20.0, 9)):
            for cmb in ("soft", "lse"):
                ar = make_adv_rows(eval_rows, lambda _k, t=t: t, args.tau_scale, args.aggregate,
                                   "multi", cmb)
                # NB explicit None test: a percentile of 0.0 is a real value and `or 50.0` would
                # silently promote every worst-in-pack pick to the chance rate.
                pv = [_percentile(x["adv"], x["chosen_idx"]) for x in ar]
                keep = [i for i, x in enumerate(pv) if x is not None]
                p = np.array([pv[i] for i in keep])
                m, se, _, _ = _cluster_stats(p, cl[keep])
                ti, fl = resolution(ar)
                print(f"  {t:>8.3f} {cmb:>6} {m:>8.2f}+/-{se:<4.2f} {ti:>6.1f}% {fl:>6.1f}%")
                if t == 0.0:
                    break                      # tau=0 is the same hard max under either rule

    for name in ("max_full", "max_lane", "oncolor", "ml_soft", "ml_lse"):
        print(f"\n\n{'#'*78}\n### ARM: {name}\n{'#'*78}")
        report_gate(arms[name], args.strata)

    # Paired head-to-head on the SAME picks -- the cleanest statement of whether multi-lane moved
    # anything, free of any difference in which picks were scorable.
    print(f"\n{'='*78}\nPAIRED gate-1 differences (same picks, draft-clustered SE)")
    for a_name, b_name in (("ml_soft", "max_full"), ("ml_lse", "max_full"),
                           ("max_lane", "max_full"), ("ml_lse", "oncolor"),
                           ("ml_soft", "oncolor"), ("oncolor", "max_full")):
        pa, pb, cl = [], [], []
        for ra, rb in zip(arms[b_name], arms[a_name]):
            a = _percentile(ra["adv"], ra["chosen_idx"])
            b = _percentile(rb["adv"], rb["chosen_idx"])
            if a is None or b is None:
                continue
            pa.append(a); pb.append(b); cl.append(f"{ra['set_code']}:{ra['draft_start']}")
        if len(pa) > 20:
            d, se, n, nc = _cluster_stats(np.array(pb) - np.array(pa), np.array(cl))
            print(f"  {a_name:>10} - {b_name:<10} {d:+7.2f} +/- {se:.2f}   z = {d/se:+6.2f}   "
                  f"n = {n} picks in {nc} drafts")
    # *** GATE 2, PAIRED BETWEEN ARMS. ***
    # report_gate measures corr(skill, arm - strength_control) separately per arm, so comparing two
    # arms' gate-2 numbers compares two noisy estimates that share the same control. The question
    # actually being asked is "did switching arms change the skill gradient", and the paired
    # difference answers it directly at the same n with the shared noise removed.
    print(f"\n{'='*78}\nGATE 2, PAIRED BETWEEN ARMS -- corr(skill, arm_A percentile - arm_B "
          f"percentile)\n  positive = arm A agrees relatively MORE with stronger players")
    per: dict[str, dict[str, list[float]]] = {}
    dskill: dict[str, float] = {}
    for name, ar in arms.items():
        d: dict[str, list[float]] = {}
        for r in ar:
            if r["skill"] is None:
                continue
            p = _percentile(r["adv"], r["chosen_idx"])
            if p is None:
                continue
            c = f"{r['set_code']}:{r['draft_start']}"
            d.setdefault(c, []).append(p)
            dskill[c] = r["skill"]
        per[name] = d
    keys = sorted(set.intersection(*[set(v) for v in per.values()])) if per else []
    if len(keys) >= 8:
        x = np.array([dskill[k] for k in keys])
        mean_of = {n: np.array([np.mean(per[n][k]) for k in keys]) for n in per}
        for a_name, b_name in (("ml_soft", "max_full"), ("ml_lse", "max_full"),
                               ("max_lane", "max_full"), ("oncolor", "max_full"),
                               ("ml_soft", "oncolor")):
            v = mean_of[a_name] - mean_of[b_name]
            if v.std() == 0:
                continue
            r_ = float(np.corrcoef(x, v)[0, 1])
            z = r_ * math.sqrt(len(x) - 2) / math.sqrt(max(1 - r_ * r_, 1e-9))
            print(f"  {a_name:>10} - {b_name:<10} corr = {r_:+.4f}   z = {z:+.2f}   "
                  f"n = {len(x)} drafts")
    print("=" * 78)


# --------------------------------------------------------------------------- cli
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pick-store", type=Path, default=ROOT / "data/deckbuild/pickstore_full")
    p.add_argument("--sets", nargs="*", default=None)
    p.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data/az/card_embeddings.bin")
    p.add_argument("--card-strength", type=Path, default=ROOT / "data/17lands/card_strength.jsonl")
    p.add_argument("--value-model", type=Path, default=ROOT / "data/deckbuild/deck_value.pt")
    p.add_argument("--builder", type=Path, default=ROOT / "data/deckbuild/db_ar.pt")
    p.add_argument("--builder-mode", default="net", choices=["net", "heuristic"])
    p.add_argument("--value-mode", default="heuristic", choices=["model", "heuristic"],
                   help="D is NOT trained in-tree, so 'heuristic' is the only runnable default")
    p.add_argument("--baseline", action="store_true",
                   help="heuristic builder + heuristic D: no trained model anywhere")
    p.add_argument("--aggregate", default="mean", choices=["mean", "max"])
    p.add_argument("--decode", default="proportional",
                   choices=["proportional", "argmax", "sample", "hybrid", "apportion"])
    p.add_argument("--target-size", type=int, default=40)
    p.add_argument("--n-spells", type=int, default=23)
    p.add_argument("--start-pick", type=int, default=23,
                   help="23 matches tools/deck_value_advantage's default so the gates are "
                        "comparable; 0 is where OPTIONALITY actually lives and is worth a "
                        "separate run")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-drafts", type=int, default=40)
    p.add_argument("--max-picks-per-draft", type=int, default=0)
    p.add_argument("--require-strength", action="store_true", default=True)
    p.add_argument("--no-require-strength", dest="require_strength", action="store_false")
    p.add_argument("--skill", default="0.55")
    # ---- replacement-level padding ----
    p.add_argument("--pad-mode", default="none", choices=["none", "uniform", "capped"],
                   help="top every pool up toward an end-of-draft field with REPLACEMENT-LEVEL real "
                        "cards before valuing it, so a card is worth what it displaces (VORP) at "
                        "every pick index instead of only once the pool can fill a deck. 'capped' "
                        "additionally limits the filler to (draft-len - pick_index) cards -- the "
                        "cards you can still actually acquire -- which is what makes a late pivot "
                        "expensive without any scheduled temperature.")
    p.add_argument("--draft-len", type=int, default=45,
                   help="picks in a whole draft; sets the 'capped' filler budget")
    p.add_argument("--pad-stats", type=Path, default=ROOT / "data/deckbuild/ml_replacement.json",
                   help="cached measured replacement levels / field sizes")
    p.add_argument("--remeasure-replacement", action="store_true")
    p.add_argument("--pad-measure-drafts", type=int, default=400)
    p.add_argument("--lane-target", type=int, default=0, help="override the measured lane field size")
    p.add_argument("--full-target", type=int, default=0, help="override the measured pool field size")
    # CPU default: this is not training. A GPU buys little at batch size 1, and a parallel worker
    # fleet each opening a CUDA context contends hard
    # with whatever IS training. Pass --device cuda deliberately if you have measured a reason.
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/deck_value_multilane.jsonl")
    p.add_argument("--report-only", type=Path, default=None)
    p.add_argument("--strata", type=int, default=3)
    # ---- tau ----
    p.add_argument("--tau-schedule", default="const", choices=["geom", "linear", "const", "fit"],
                   help="'const' is the default because with CAPPED padding the pick-index "
                        "behaviour a decaying tau was meant to impose should emerge from the "
                        "filler budget instead -- see the LANE CONCENTRATION table")
    p.add_argument("--tau-fixed", type=float, default=1.0,
                   help="tau used for the LANE CONCENTRATION diagnostic")
    p.add_argument("--combine", default="lse", choices=["soft", "lse"],
                   help="which rule is the HEADLINE arm. 'soft' is the specified sum_l w_l v_l and "
                        "is non-monotone in the lane values; 'lse' is the monotone smooth max. "
                        "Both are always reported.")
    p.add_argument("--tau-sweep", action="store_true",
                   help="sweep a CONSTANT tau over a grid and print gate 1 / tie rate for each, "
                        "under both combine rules")
    p.add_argument("--tau0", type=float, default=1.0,
                   help="temperature at pick --tau-k0. In --tau-scale sd units this is a multiple "
                        "of the pick's own across-lane sd of V, so 1.0 means 'lanes within one sd "
                        "of the best get appreciable weight'.")
    p.add_argument("--tau-decay", type=float, default=0.92, help="geom: tau *= decay per pick")
    p.add_argument("--tau-k0", type=int, default=0, help="pick index at which tau == tau0")
    p.add_argument("--tau-kmax", type=int, default=42, help="linear: tau hits 0 at this pick")
    p.add_argument("--tau-scale", default="sd", choices=["sd", "abs"],
                   help="'sd' divides by the base pool's across-lane sd of V, making tau "
                        "dimensionless and portable across builders/D's; 'abs' is raw win-rate units")
    p.add_argument("--fit-bucket", type=int, default=5, help="pick indices per fitted tau")
    p.add_argument("--fit-tau-lo", type=float, default=0.02)
    p.add_argument("--fit-tau-hi", type=float, default=20.0)
    p.add_argument("--fit-n", type=int, default=20)
    # ---- discriminating case ----
    p.add_argument("--margin", type=float, default=0.5,
                   help="minimum card_strength gap for the off/on pair, in strength units")
    p.add_argument("--min-pool", type=int, default=10,
                   help="pools smaller than this have no meaningful 'top-2 colours'")
    a = p.parse_args()
    if a.baseline:
        a.builder_mode, a.value_mode = "heuristic", "heuristic"
    return a


def main():
    args = parse_args()
    if args.report_only:
        rows = [json.loads(l) for l in args.report_only.open(encoding="utf-8")]
        print(f"{len(rows)} picks from {args.report_only}")
        run_report(rows, args)
        return
    rows = collect(args)
    if not rows:
        raise SystemExit("no picks scored -- check --start-pick / --sets / --max-drafts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"-> {args.out}")
    run_report(rows, args)


if __name__ == "__main__":
    main()
