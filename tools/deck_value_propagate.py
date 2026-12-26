"""Turn a draft pick sequence into a DENSE per-pick reward, using D(deck, skill) from
tools/train_deck_value.py. Part (b) of the deck-value propagator.

    V(pool_k)  = D(best_deck(pool_k), skill)
    reward_k   = V(pool_k) - V(pool_{k-1})

WHAT IT DOES
    Reads whole drafts from a DraftPickStore (mtg_deckbuild/draft_stream.py), and for each pick
    builds the best 40-card deck the pool supports BEFORE and AFTER the pick, scores both with D,
    and emits the difference. Output is one JSON line per draft, with per-pick rewards, so an
    offline RL fine-tune (train_draft_rl.py's AWR) can hang credit on individual picks instead of
    one scalar spread over 45 of them.

    Pool -> deck comes from an existing DeckBuilderNet checkpoint with decode="proportional" (the
    measured-best rule: 17.2 mean lands vs 16.8 human; argmax over that head builds 25-27 land
    decks). ``--baseline`` swaps it for a trivial heuristic -- top-23 non-lands by cross-format
    card strength plus 17 basics apportioned to the chosen spells' coloured pips -- so the learned
    builder's CONTRIBUTION to the reward is separable from D's. If the two reward streams agree,
    the builder is not doing any work here and the cheap path is the honest one to ship.

UNDERSIZED EARLY POOLS -- THE CHOICE MADE HERE
    A 40-card limited deck is ~23 spells + ~17 basics, so a pool cannot fill one until pick 23
    (0-indexed). Basics are free, so a build from a 5-card pool is always legal -- it is just
    5 spells and 35 basics, a deck no human ever registered and one D has never seen.
    DEFAULT: ``--undersized skip`` with ``--start-pick 23``. Picks 0-22 get no reward. Rationale:
    below that threshold V is dominated by "how many playables exist at all", which is a function
    of the pick INDEX and not of the pick's quality, and D is extrapolating hard outside its
    training distribution (every training deck is a real 40-card human build).
    ``--undersized allow`` scores from pick 0 anyway. It is defensible ONLY together with the
    per-pick-index centering that this tool always emits (``reward_centered``): the pool-size drift
    is common to every pick at index k, so subtracting the corpus mean at index k removes most of
    it. What it cannot remove is D's extrapolation error on 30-land decks, which is not constant
    across pools. Treat `allow` as exploratory.
    Either way ``reward`` is a WITHIN-STEP comparison: at a fixed k every candidate pick shares the
    same V(pool_{k-1}), so the ordering of rewards across the pack is unaffected by the drift. It
    is comparisons ACROSS k that the drift corrupts.

KNOWN WEAKNESSES (documented, not solved)
  - CIRCULARITY. V(pool) is defined through best_deck(pool) from OUR builder, so builder errors
    propagate into the drafter's reward. There is a real argument that this is correct -- you
    should draft for the builder you actually have -- but it also means a builder bug teaches the
    drafter to draft badly, and the two failures are indistinguishable from the reward stream
    alone. --baseline exists to bound that: it is the same pipeline with the builder removed.
  - RANGE RESTRICTION. D's deck-quality effect was measured across decks humans actually
    built. Rewards derived from it describe differences among reasonable pools, not the value of
    avoiding nonsense.
  - D IMPOSES STRUCTURE. It creates no information beyond "deck quality is a function of the
    deck's cards"; where that is wrong, the dense reward is confidently wrong in a correlated way,
    which is worse for RL than the noisy scalar it replaces.
  - COST. One build_deck call is `target_size` net forwards over the pool, so a full draft is
    ~46 builds ~= 1800 forwards. Use --max-drafts / --stride; this is not a whole-corpus tool
    without a lot of patience.

    python -m tools.deck_value_propagate --pick-store data/deckbuild/pickstore_train_v5 \
        --sets DSK --value-model data/deckbuild/deck_value.pt \
        --builder data/deckbuild/deckbuild_v3.pt --max-drafts 50 --out data/deckbuild/dv_dsk.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.build import build_deck
from mtg_deckbuild.card_features import COLORS, CardFeatureTable
from mtg_deckbuild.draft_stream import DraftPickStore
from mtg_deckbuild.encoding import limited_pool_encoder
from mtg_deckbuild.net import DeckBuilderNet, load_compatible_state_dict
from tools.train_deck_value import (CardRowCache, load_card_strength, load_deck_value_net,
                                    score_decks)

BASIC_FOR_COLOR = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}


# --------------------------------------------------------------------------- deck builders
def heuristic_deck(pool: dict[str, int], strength: dict[str, float], features: CardFeatureTable,
                   target_size: int = 40, n_spells: int = 23) -> dict[str, int]:
    """--baseline's best_deck: top-`n_spells` non-lands by card strength + basics to fill.

    Deliberately dumb. Its whole job is to be a version of V(pool) that contains NO learned
    builder, so any difference between the two reward streams is attributable to the builder.
    Lands are apportioned by largest remainder over the chosen spells' STRICT coloured pips (the
    "I cannot cast this without a W" channel, not colour identity), which is the standard manabase
    rule of thumb and is not tuned.
    """
    inst: list[tuple[float, str]] = []
    for nm, c in pool.items():
        f = features.features(nm)
        if f is None or "land" in f.types:
            continue
        s = strength.get(nm, 0.0)
        inst.extend([(s, nm)] * int(c))
    inst.sort(key=lambda t: (-t[0], t[1]))
    chosen = inst[:n_spells]
    deck: dict[str, int] = {}
    pips = {c: 0.0 for c in COLORS}
    for _s, nm in chosen:
        deck[nm] = deck.get(nm, 0) + 1
        f = features.features(nm)
        if f is not None:
            for c in COLORS:
                pips[c] += f.pips.get(c, 0)
    n_lands = max(0, target_size - len(chosen))
    tot = sum(pips.values())
    if tot <= 0:
        deck["Plains"] = deck.get("Plains", 0) + n_lands
        return deck
    exact = {c: n_lands * pips[c] / tot for c in COLORS if pips[c] > 0}
    alloc = {c: int(v) for c, v in exact.items()}
    for c in sorted(exact, key=lambda c: exact[c] - alloc[c], reverse=True):
        if sum(alloc.values()) >= n_lands:
            break
        alloc[c] += 1
    for c, n in alloc.items():
        if n:
            deck[BASIC_FOR_COLOR[c]] = deck.get(BASIC_FOR_COLOR[c], 0) + n
    return deck


def learned_deck(pool: dict[str, int], bnet, embedder, features, device, format_static,
                 target_size: int, skill: float | None, is_traditional: float | None,
                 decode: str) -> dict[str, int]:
    """best_deck(pool) from the DeckBuilderNet. Basics get an unlimited (30) copy limit via
    limited_pool_encoder -- capping them at what was drafted produces a near-landless deck.

    Every conditioning input the builder was trained with is passed: skill and the event flag are additive
    modules that are NOT identity once trained, so dropping one silently builds a different deck.
    """
    enc = limited_pool_encoder(embedder, features, pool, device)
    if enc.P == 0:
        return {}
    deck, _counts = build_deck(bnet, enc, target_size=target_size, decode=decode,
                               skill=skill, is_traditional=is_traditional,
                               format_static=format_static)
    return deck


# --------------------------------------------------------------------------- driver
def propagate(args):
    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)
    cache = CardRowCache(embedder, features)

    vnet, vmeta = load_deck_value_net(args.value_model, device)
    if vnet.static_dim != cache.static_dim:
        raise SystemExit(f"{args.value_model} was trained with static_dim={vnet.static_dim} but "
                         f"--embed-matrix {args.embed_matrix} gives {cache.static_dim}. Pass the "
                         f"matrix it was trained on ({vmeta.get('embed_matrix')}).")
    print(f"D: {args.value_model} (trained on {vmeta.get('trained_sets')}, "
          f"held out {vmeta.get('val_sets')})")

    strength: dict[str, float] = {}
    bnet = None
    if args.baseline:
        strength = load_card_strength(args.card_strength)
        print(f"best_deck = HEURISTIC baseline (top-{args.n_spells} by strength + lands), "
              f"{len(strength)} card strengths loaded")
    else:
        payload = torch.load(args.builder, map_location=device, weights_only=False)
        # *** ONE EMBEDDING MATRIX FOR BOTH NETS, AND IT MUST BE THE RIGHT ONE. ***
        # D and the builder are fed rows from the same CardRowCache, so they must agree on
        # static_dim. A mismatch means either a different embedding matrix or a card_features
        # change (STRUCTURED_DIM has moved), and both silently mean "this checkpoint's card
        # representation is not the one we are handing it". Older builders here are static_dim=296
        # against today's 305.
        if int(payload["static_dim"]) != cache.static_dim:
            raise SystemExit(
                f"REFUSING TO RUN: {args.builder} has static_dim={payload['static_dim']} but the "
                f"current representation is {cache.static_dim} (embed {embedder.dim} + features "
                f"{features.dim}). That checkpoint was trained against "
                f"{payload.get('embed_matrix')} and/or an older card_features layout; retrain or "
                f"pass a current builder.")
        bnet = DeckBuilderNet(static_dim=payload["static_dim"],
                              d_model=payload.get("d_model", 256)).to(device)
        # A silently stale builder leaves query_head/value_head at RANDOM init and produces
        # 29-38 land decks -- it has invalidated a whole eval before. Refuse instead.
        skipped = load_compatible_state_dict(bnet, payload["model_state_dict"])
        if skipped:
            raise SystemExit(f"REFUSING TO RUN: {args.builder} is a stale architecture for the "
                             f"current DeckBuilderNet; {len(skipped)} tensor(s) would stay at "
                             f"random init: {skipped}")
        bnet.eval()
        print(f"best_deck = LEARNED builder {args.builder} (decode={args.decode})")

    store = DraftPickStore(args.pick_store, sets=args.sets)
    print(f"pick store: {store.sets}")

    results = []
    land_counts, deck_sizes = [], []
    for sc in store.sets:
        # format_static: the whole set's card pool, the same context the builder trained with.
        fs = None
        if bnet is not None:
            rows = [cache.row(n) for n in store.universe_names(sc)]
            rows = [r for r in rows if r is not None]
            fs = torch.from_numpy(np.stack(rows)).to(device).unsqueeze(0)
        n_done = 0
        for traj in store.iter_trajectories(sc):
            if args.max_drafts and n_done >= args.max_drafts:
                break
            picks = traj["picks"]
            if not picks:
                continue
            draft_skill = picks[0].get("skill")
            is_trad = picks[0].get("is_traditional", 0.0)
            skill = draft_skill if args.skill == "draft" else float(args.skill)
            if skill is None:
                skill = 0.5

            vcache: dict[tuple, float] = {}

            def value_of(pool: dict[str, int]) -> float:
                key = tuple(sorted(pool.items()))
                if key in vcache:
                    return vcache[key]
                if bnet is None:
                    deck = heuristic_deck(pool, strength, features, args.target_size, args.n_spells)
                else:
                    deck = learned_deck(pool, bnet, embedder, features, device, fs,
                                        args.target_size, skill, is_trad, args.decode)
                if not deck:
                    vcache[key] = float("nan")
                    return vcache[key]
                v = float(score_decks(vnet, cache, [deck], skill, is_trad, device)[0])
                land_counts.append(sum(c for n, c in deck.items()
                                       if (features.features(n) is not None
                                           and "land" in features.features(n).types)))
                deck_sizes.append(sum(deck.values()))
                vcache[key] = v
                return v

            rows = []
            for p in picks:
                k = p["pick_index"]
                if k < args.start_pick and args.undersized == "skip":
                    continue
                if args.stride > 1 and (k - args.start_pick) % args.stride:
                    continue
                before = dict(p["pool_before"])
                after = dict(before)
                after[p["chosen"]] = after.get(p["chosen"], 0) + 1
                v0, v1 = value_of(before), value_of(after)
                if not (np.isfinite(v0) and np.isfinite(v1)):
                    continue
                rows.append({"pick_index": int(k), "chosen": p["chosen"],
                             "v_before": v0, "v_after": v1, "reward": v1 - v0})
            if not rows:
                continue
            results.append({"set_code": sc, "skill": skill, "is_traditional": is_trad,
                            "winrate": traj.get("winrate"), "wins": traj.get("wins"),
                            "n_picks": len(picks), "picks": rows})
            n_done += 1
            if n_done % 10 == 0:
                print(f"  {sc}: {n_done} drafts", flush=True)

    if not results:
        raise SystemExit("no drafts produced any scored picks -- check --start-pick / --sets")

    # *** PER-PICK-INDEX CENTERING. ***
    # V rises with pool size no matter what was picked, so reward_k carries a drift that is a
    # property of k alone. It cancels within a step (all candidates at k share V(pool_{k-1})) but
    # not across steps, and an RL objective sums across steps. Subtracting the corpus mean at each
    # index is the cheapest honest baseline; it is NOT a fix for D extrapolating on undersized
    # pools, which varies by pool.
    by_k: dict[int, list[float]] = {}
    for r in results:
        for p in r["picks"]:
            by_k.setdefault(p["pick_index"], []).append(p["reward"])
    mean_k = {k: float(np.mean(v)) for k, v in by_k.items()}
    for r in results:
        for p in r["picks"]:
            p["reward_centered"] = p["reward"] - mean_k[p["pick_index"]]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    all_r = np.array([p["reward"] for r in results for p in r["picks"]])
    print(f"\n{len(results)} drafts, {len(all_r)} scored picks -> {args.out}")
    print(f"reward: mean {all_r.mean():+.5f}  sd {all_r.std():.5f}  "
          f"|r| mean {np.abs(all_r).mean():.5f}  min {all_r.min():+.5f}  max {all_r.max():+.5f}")
    print(f"built decks: mean size {np.mean(deck_sizes):.1f}, mean lands {np.mean(land_counts):.1f} "
          f"(human limited ~16.8 -- a number far above that means the builder, not D, is driving V)")
    print("  pick_index   n     mean reward")
    for k in sorted(mean_k)[:60]:
        print(f"  {k:>10}  {len(by_k[k]):>4}   {mean_k[k]:+.5f}")

    # Sanity: does the propagated value track the draft's ACTUAL outcome? V_final is D's opinion of
    # the finished pool; `wins` is the raw match-win count and `winrate` the percentile of wins
    # within the (set, rank) cell that DraftPickStore stores. Neither is a target here -- this is
    # only a check that the reward stream points the same way as the sparse signal it replaces.
    vfin = np.array([r["picks"][-1]["v_after"] for r in results])
    for label, key in (("wins (0-7)", "wins"), ("outcome percentile", "winrate")):
        y = np.array([r.get(key) if r.get(key) is not None else np.nan for r in results],
                     dtype=np.float64)
        m = np.isfinite(y) & np.isfinite(vfin)
        if m.sum() > 3 and y[m].std() > 0 and vfin[m].std() > 0:
            print(f"corr(V_final, {label}) = {np.corrcoef(vfin[m], y[m])[0, 1]:+.4f}  (n={m.sum()})")
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pick-store", type=Path, default=ROOT / "data" / "deckbuild" / "pickstore_train_v5")
    p.add_argument("--sets", nargs="*", default=None, help="restrict to these pick-store shards")
    p.add_argument("--value-model", type=Path, default=ROOT / "data" / "deckbuild" / "deck_value.pt",
                   help="D(deck, skill) checkpoint from tools/train_deck_value.py")
    p.add_argument("--builder", type=Path, default=ROOT / "data" / "deckbuild" / "deckbuild_v3.pt",
                   help="DeckBuilderNet checkpoint used for best_deck(pool)")
    p.add_argument("--baseline", action="store_true",
                   help="replace the learned builder with the top-N-by-strength heuristic, so the "
                        "builder's contribution to the reward is separable")
    p.add_argument("--card-strength", type=Path,
                   default=ROOT / "data" / "17lands" / "card_strength.jsonl")
    p.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin",
                   help="MUST be the matrix D was trained against; a mismatch is refused")
    p.add_argument("--decode", default="proportional",
                   choices=["proportional", "argmax", "sample", "hybrid", "apportion"],
                   help="build_deck decode rule; proportional is the measured best (17.2 lands vs "
                        "16.8 human), argmax builds 25-27 land decks")
    p.add_argument("--target-size", type=int, default=40)
    p.add_argument("--n-spells", type=int, default=23, help="--baseline only: non-lands to keep")
    p.add_argument("--start-pick", type=int, default=23,
                   help="first 0-indexed pick to score. 23 is the first pool that can fill a "
                        "40-card deck at the standard 23 spells / 17 lands.")
    p.add_argument("--undersized", default="skip", choices=["skip", "allow"],
                   help="what to do before --start-pick. 'skip' emits no reward there (default; "
                        "V is dominated by pool SIZE and D extrapolates on 30-land decks). "
                        "'allow' scores anyway -- read reward_centered, not reward.")
    p.add_argument("--stride", type=int, default=1,
                   help="score every Nth pick from --start-pick; a strided reward covers N picks")
    p.add_argument("--max-drafts", type=int, default=50,
                   help="drafts per set. ~46 deck builds per draft at 40 forwards each, so this "
                        "is deliberately small by default.")
    p.add_argument("--skill", default="0.55",
                   help="skill passed to BOTH D and the builder. A float fixes the reference "
                        "player so V compares POOLS rather than players (the design calls for a "
                        "fixed skill); 'draft' uses each draft's own bucket instead.")
    # CPU default: this is not training. A GPU buys little or nothing at batch size 1, and a
    # parallel worker fleet each opening a CUDA context contends hard
    # with whatever IS training. Pass --device cuda deliberately if you have measured a reason.
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "deckbuild" / "deck_value_rewards.jsonl")
    return p.parse_args()


if __name__ == "__main__":
    propagate(parse_args())
