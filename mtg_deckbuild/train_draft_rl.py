"""Offline policy improvement for DraftNet via Advantage-Weighted Regression (AWR),
with TD(lambda) credit assignment.

The training data is a FIXED set of draft trajectories collected by the imitation
policy (tools/collect_deckbuild_selfplay.py), each tagged with its game outcome.
That makes this an OFFLINE RL problem, and vanilla REINFORCE is the wrong tool for it:
REINFORCE is on-policy, so on static data it drives negative-advantage picks toward
probability zero, sends their log-probs to -inf, and the policy collapses away from
the data distribution (observed directly: KL-to-reference exploded and the loss ran away).
A soft KL penalty is not a trust region and cannot restrain it.

AWR fixes this by construction. Instead of pushing probabilities up OR down, it does
advantage-WEIGHTED behavior cloning: imitate every pick the data actually made, but
weight each by exp(advantage / beta) so picks that led to better-than-expected
outcomes are imitated more strongly. Because it only ever pulls the policy TOWARD
observed actions (never away), it cannot collapse; worst case (all weights ~1) it
degenerates to plain imitation. It is also implicitly KL-constrained to the behavior
policy -- AWR is the closed-form solution to a KL-regularized policy-improvement step,
i.e. exactly the "KL-anchored policy gradient" this replaces, but stable on offline data.

TD(lambda) still supplies the advantages: with lambda<1, early picks get a blend of
value-bootstrapped and Monte Carlo returns instead of pure end-of-game noise (~42
decisions removed from the result); lambda=1 is pure MC (every pick sees the raw final
win rate). The value head is trained toward the same TD(lambda) targets (MSE).

Stability + honesty measures:
  - Advantages are standardized per-batch (sets beta's scale), then weights are
    exp(A_std / beta) CLAMPED to [0, --weight-clip] so a few outliers can't dominate.
  - KL-to-reference is tracked as a DIAGNOSTIC and enforced as a hard GUARD: a
    checkpoint is only promoted to --out when validation improves AND mean KL from the
    reference stays under --kl-max. This is the honest fix for the earlier run, where a
    value-head metric (vmse) looked healthy while the policy had already detonated.
  - --out is seeded with the imitation init up front, so it always holds at least the
    warm-start policy even if no step ever qualifies.

Usage:
    python -m mtg_deckbuild.train_draft_rl \
        --data data/deckbuild/loop_iter1_draft_traj.jsonl \
              data/deckbuild/loop_iter2_draft_traj.jsonl \
        --init data/deckbuild/draft_net_m11_imitation.pt \
        --out  data/deckbuild/draft_net_m11.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft import DraftUniverse
from mtg_deckbuild.draft_net import DraftNet, positional_leverage, filter_lands
from mtg_deckbuild.net import load_compatible_state_dict
from mtg_deckbuild.train_draft import build_set_universes, universe_card_names
from tools.build_17lands_picks import RANK_TO_CODE

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_trajectories(paths: list[Path], default_set: str = "M11") -> list[dict]:
    """Full draft trajectories (forced land-only picks removed), each tagged with its set_code
    (from the record, or ``default_set`` for older untagged M11 files). Only keeps trajectories
    that carry a winrate label and at least one real pick."""
    trajs: list[dict] = []
    for p in paths:
        if not p.exists():
            print(f"  WARNING: {p} not found, skipping")
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                traj = json.loads(line)
                if traj.get("winrate") is None:
                    continue
                traj_set = traj.get("set_code", default_set)
                filtered: list[dict] = []
                for pos, pick in enumerate(traj["picks"]):
                    fp = filter_lands(pick["pack"])
                    if fp and pick["chosen"] in fp:
                        filtered.append({
                            "pool_before": pick["pool_before"],
                            "pack": fp,
                            "chosen": pick["chosen"],
                            "set_code": traj_set,
                            # Position in the ORIGINAL pick order, not in the filtered list. The
                            # land filter removes picks, so the filtered index would silently
                            # compress the draft and tell the net a pack-3 pick was a pack-2 one.
                            "pick_index": pos,
                            # Pack size FOR THIS DRAFT, from the unfiltered length (3 packs).
                            # Derived rather than assumed 15: the 17lands stores hold 13/14/15-card
                            # packs, and a wrong value puts the pack boundary in the wrong place.
                            "picks_per_pack": max(1, round(len(traj["picks"]) / 3.0)),
                            # Pass conditioning through if the jsonl carries it. Dropping a field
                            # here is invisible: encode_picks guards on `any(... is not None)`, so
                            # a missing key just quietly disables that input for the whole run.
                            "skill": pick.get("skill"),
                            "rank": pick.get("rank"),
                            "is_traditional": pick.get("is_traditional"),
                        })
                if filtered:
                    trajs.append({"picks": filtered, "winrate": traj["winrate"],
                                  "set_code": traj_set})
    return trajs


# ---------------------------------------------------------------------------
# Batched encoding
# ---------------------------------------------------------------------------

class StoreTrajView:
    """Lazy list of whole drafts backed by DraftPickStore.

    AWR only ever does `trajs[rng.randrange(len(trajs))]`, so __len__ + __getitem__ is enough --
    and materialising eagerly would defeat the point of the streaming store (5.6M picks becomes
    millions of dicts). Bounds are pre-filtered to drafts that HAVE a recorded outcome, so
    __getitem__ never returns None.
    """

    __slots__ = ("store", "sc", "bounds", "resolvable")

    def __init__(self, store, sc: str, bounds, resolvable=None):
        self.store, self.sc, self.bounds = store, sc, bounds
        self.resolvable = resolvable

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self, i):
        # Scan forward rather than return None: callers treat this as a plain list and would crash.
        # A draft with NO scoreable pick is essentially impossible (only ~2 unresolvable names in
        # the whole corpus), so this is a guard, not a hot path.
        for off in range(len(self.bounds)):
            t = self._one((i + off) % len(self.bounds))
            if t is not None:
                return t
        raise IndexError(f"{self.sc}: no trajectory with a scoreable pick")

    def _one(self, i):
        lo, hi = self.bounds[i]
        t = self.store.trajectory(self.sc, int(lo), int(hi))
        if t is not None and self.resolvable is not None:
            # *** DROP PICKS THE UNIVERSE CANNOT SCORE. ***
            # A DFC/adventure named by its front face resolves to no embedding, so its logit is
            # masked to -inf and the AWR loss returns +inf. That poisons validation, and because a
            # checkpoint is only promoted when validation IMPROVES, nothing ever beats inf -- the
            # run completes having written only the seeded warm start. Same defect that hit the
            # imitation trainer (see eligible_with there).
            t["picks"] = [p for p in t["picks"] if p["chosen"] in self.resolvable]
            if not t["picks"]:
                return None
        return t


def encode_picks(picks: list[dict], universe: DraftUniverse,
                 device: torch.device) -> tuple[dict, torch.Tensor]:
    """Batch-encode a flat list of pick dicts into DraftNet inputs.
    Returns (state_dict ready for net(**state), chosen_indices [B])."""
    B = len(picks)

    deck_counts = torch.zeros(B, universe.U, device=device)
    # Signal reading and pool order have to reach THIS path too. The imitation arm trains with
    # them, so an AWR fine-tune without them is the same input-regime mismatch that dropping
    # `is_traditional` caused (inflated AWR loss, KL near the guard within a short run).
    seen_counts = torch.zeros(B, universe.U, device=device)
    deck_recency = torch.zeros(B, universe.U, 2, device=device)
    any_seen = any_rec = False
    for b, pick in enumerate(picks):
        for nm, c in pick["pool_before"].items():
            j = universe.name_to_idx.get(nm)
            if j is not None:
                deck_counts[b, j] += c
        for nm, c in (pick.get("seen_before") or {}).items():
            j = universe.name_to_idx.get(nm)
            if j is not None:
                seen_counts[b, j] += c
                any_seen = True
        for nm, r in (pick.get("pool_recency") or {}).items():
            j = universe.name_to_idx.get(nm)
            if j is not None:
                deck_recency[b, j, 0] = r
                deck_recency[b, j, 1] = 1.0
                any_rec = True
    deck_static = universe.static.unsqueeze(0).expand(B, -1, -1)
    deck_limits = universe.limits.unsqueeze(0).expand(B, -1)
    deck_valid = deck_counts > 0

    max_p = max(len(p["pack"]) for p in picks)
    pack_static = torch.zeros(B, max_p, universe.static_dim, device=device)
    pack_valid = torch.zeros(B, max_p, device=device, dtype=torch.bool)
    chosen_idx = torch.zeros(B, dtype=torch.long, device=device)
    for b, pick in enumerate(picks):
        for p_i, nm in enumerate(pick["pack"]):
            j = universe.name_to_idx.get(nm)
            if j is not None:
                pack_static[b, p_i] = universe.static[j]
                pack_valid[b, p_i] = True
        chosen_idx[b] = pick["pack"].index(pick["chosen"])

    ev = None
    if any(p.get("is_traditional") is not None for p in picks):
        # *** MUST MATCH HOW THE MODEL WAS TRAINED. ***
        # The imitation arm learns WITH event conditioning; fine-tuning it with the flag absent is a
        # different input regime, and this model class leans hard on conditioning. Omitting it
        # inflated the AWR loss and drove KL toward the guard within a short run -- the policy
        # lurching to compensate.
        ev = torch.tensor([float(p.get("is_traditional") or 0.0) for p in picks],
                          dtype=torch.float32, device=device)
    sk = None
    if any(p.get("skill") is not None for p in picks):
        # Clone each pick conditioned on the skill of the player who MADE it; at inference the
        # caller conditions on a target skill instead. Missing -> 0.5 (average player).
        sk = torch.tensor([p.get("skill") if p.get("skill") is not None else 0.5 for p in picks],
                          dtype=torch.float32, device=device)
    rk = None
    if any(p.get("rank") is not None for p in picks):
        # Same argument as `is_traditional` above, and the same failure if omitted: the imitation
        # arm now learns WITH rank (the corpus is no longer gated at platinum), so fine-tuning
        # without it hands the policy a different input regime and the KL term absorbs the lurch.
        # Unknown -> slot 0, which is "no rank recorded", not bronze.
        rk = torch.tensor([RANK_TO_CODE.get(p.get("rank") or "", 0) for p in picks],
                          dtype=torch.long, device=device)
    state = dict(
        deck_static=deck_static, deck_counts=deck_counts, deck_limits=deck_limits,
        deck_valid=deck_valid,
        pack_static=pack_static,
        pack_counts=torch.zeros(B, max_p, device=device),
        pack_limits=torch.ones(B, max_p, device=device),
        pack_valid=pack_valid,
        cand_legal=pack_valid.clone(),
        format_static=deck_static,
    )
    if sk is not None:
        state["skill"] = sk
    if ev is not None:
        state["is_traditional"] = ev
    if rk is not None:
        state["rank"] = rk
    seqs = [[universe.name_to_idx.get(n) for n in (pk.get("pool_sequence") or [])] for pk in picks]
    seqs = [[j for j in q if j is not None] for q in seqs]
    T = max((len(q) for q in seqs), default=0)
    if T > 0:
        si = torch.zeros(B, T, dtype=torch.long, device=device)
        sv = torch.zeros(B, T, dtype=torch.bool, device=device)
        for b, q in enumerate(seqs):
            if q:
                si[b, :len(q)] = torch.tensor(q, device=device)
                sv[b, :len(q)] = True
        state["seq_static"] = universe.static[si] * sv.unsqueeze(-1)
        state["seq_valid"] = sv
    if any_seen:
        state["seen_counts"] = seen_counts
        state["seen_valid"] = seen_counts > 0
    if any_rec:
        state["deck_recency"] = deck_recency
    if any(pk.get("pick_index") is not None for pk in picks):
        state["position"] = torch.tensor([float(pk.get("pick_index") or 0) for pk in picks],
                                         dtype=torch.float32, device=device)
        # *** picks_per_pack TRAVELS WITH position OR THE PACK BOUNDARY MOVES. ***
        # position_features falls back to 15 when this is absent, and the 17lands stores hold 13-,
        # 14- and 15-card packs -- so on most sets `within` never reaches 1 and pack-2 picks get
        # labelled as pack-1. The imitation arm passes it; this arm did not, which made the two
        # regimes disagree on every set that is not 15 cards to a pack.
        state["picks_per_pack"] = torch.tensor(
            [float(pk.get("picks_per_pack") or 15) for pk in picks],
            dtype=torch.float32, device=device)
    return state, chosen_idx


# ---------------------------------------------------------------------------
# TD(lambda) / GAE
# ---------------------------------------------------------------------------

def compute_gae(values: torch.Tensor, final_return: float,
                lam: float = 0.8) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE advantages and TD(lambda) value targets via backward recursion.

    With gamma=1 and zero intermediate rewards (only terminal R):
        delta_t   = V(s_{t+1}) - V(s_t)         (t < T-1)
        delta_{T-1} = R - V(s_{T-1})
        A_t       = delta_t + lam * A_{t+1}      (backward)
        target_t  = A_t + V(s_t)

    Returns (advantages [T], targets [T]) on the same device as *values*.
    """
    T = len(values)
    adv = torch.zeros(T, device=values.device)
    last = 0.0
    for t in reversed(range(T)):
        nv = final_return if t == T - 1 else values[t + 1].item()
        delta = nv - values[t].item()
        last = delta + lam * last
        adv[t] = last
    return adv, adv + values


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def build_val_set(trajs: list[dict], universe: DraftUniverse, device: torch.device,
                  rng: random.Random, max_trajs: int = 64) -> dict:
    """Encode a FIXED held-out sample once, so validation metrics are comparable across
    steps (comparing the same picks every time, not a fresh random subset)."""
    sample = [trajs[rng.randrange(len(trajs))] for _ in range(min(max_trajs, len(trajs)))]
    picks: list[dict] = []
    bounds: list[int] = [0]
    rets: list[float] = []
    for t in sample:
        picks.extend(t["picks"])
        bounds.append(len(picks))
        rets.append(t["winrate"])
    state, chosen_idx = encode_picks(picks, universe, device)
    return {"state": state, "chosen_idx": chosen_idx, "bounds": bounds,
            "rets": rets, "n": len(picks)}


def _validate(net: DraftNet, ref_net: DraftNet, val: dict, device: torch.device,
              lam: float, beta: float, weight_clip: float) -> tuple[float, float, float]:
    """Held-out metrics on the FIXED val set (build_val_set), returned as
    (awr_loss, value_mse, kl_from_ref):

      - awr_loss:  the AWR objective itself (advantage-weighted CE) -- the quantity
                   the policy is actually being improved on, evaluated off the training
                   split. This is the checkpoint-selection metric (lower = better).
      - value_mse: MC value-prediction error, MSE(sigmoid(V), winrate) -- a value-head
                   health check only, NOT used for selection (it stayed calibrated even
                   while the old REINFORCE policy collapsed).
      - kl_from_ref: mean KL(reference || policy), the drift GUARD.
    """
    if val["n"] == 0:
        return float("nan"), float("nan"), float("nan")
    state, chosen_idx = val["state"], val["chosen_idx"]
    bounds, rets = val["bounds"], val["rets"]
    logits, raw_v = net(**state)
    values = torch.sigmoid(raw_v)
    log_probs = F.log_softmax(logits, dim=-1)
    chosen_lp = log_probs.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)

    adv_parts = []
    for i in range(len(rets)):
        lo, hi = bounds[i], bounds[i + 1]
        a, _ = compute_gae(values[lo:hi], rets[i], lam=lam)
        adv_parts.append(a)
    advantages = torch.cat(adv_parts)

    weights = awr_weights(advantages, beta, weight_clip)
    awr_loss = -(weights * chosen_lp).mean().item()

    mc = torch.zeros(val["n"], device=device)
    for i in range(len(rets)):
        mc[bounds[i]:bounds[i + 1]] = rets[i]
    value_mse = F.mse_loss(values, mc).item()

    ref_logits, _ = ref_net(**state)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
    ref_probs = ref_log_probs.exp()
    # Illegal/padding slots are -inf in both logits, so their KL term is 0*(-inf - -inf)
    # = 0*nan = nan and would poison the sum -- zero them explicitly (ref_probs there is
    # already 0, so they contribute nothing to a true KL anyway).
    legal = state["cand_legal"]
    kl_terms = torch.where(legal, ref_probs * (ref_log_probs - log_probs),
                           torch.zeros_like(ref_probs))
    kl = kl_terms.sum(dim=-1).mean().item()
    return awr_loss, value_mse, kl


def awr_weights(advantages: torch.Tensor, beta: float, weight_clip: float) -> torch.Tensor:
    """Advantage-weighted-regression sample weights: standardize advantages (so beta is
    a scale-free temperature), then exp(A_std / beta) clamped to [0, weight_clip] so
    outliers can't dominate the batch. Detached -- weights modulate the CE loss but carry
    no gradient themselves."""
    a = advantages.detach()
    a = (a - a.mean()) / a.std().clamp(min=1e-8)
    return torch.exp(a / beta).clamp(max=weight_clip)


def apply_leverage(weights: torch.Tensor, spread: torch.Tensor | None,
                   leverage_weight: float) -> torch.Tensor:
    """Scale AWR weights by how much the pick could have MATTERED.

    *** WHY ADVANTAGE ALONE DOES NOT CAPTURE THIS. *** A_t is how much better the outcome was than
    expected; leverage is how much the DECISION could have changed it. They come apart constantly
    in a draft: 44 of a winning draft's 45 picks inherit that draft's return without having caused
    it, and a pack of four interchangeable commons carries a confident policy and no leverage at
    all. Weighting by advantage alone imitates the passengers as hard as the driver.

    `spread` is max-min of the value of each candidate's RESULTING pool (DraftNet.candidate_values),
    over legal candidates only. Multiplicative in the ratio to the batch mean, raised to
    `leverage_weight`, so 0.0 is an EXACT identity (x**0 == 1) rather than an approximate one --
    the on/off A/B is then a true control, not an init difference.
    """
    if spread is None or leverage_weight == 0.0:
        return weights
    r = (spread.detach() / spread.detach().mean().clamp(min=1e-8)).clamp(min=1e-3, max=1e3)
    return weights * r.pow(leverage_weight)


# ---------------------------------------------------------------------------
# Checkpoint saving
# ---------------------------------------------------------------------------

def _save(net: DraftNet, path: Path, static_dim: int, d_model: int,
          trained_sets: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": net.state_dict(),
        "static_dim": static_dim,
        "d_model": d_model,
        "trained_sets": trained_sets,
        "rl_trained": True,
    }, path)


def _validate_multiset(net, ref_net, val_by_set, device, lam, beta, weight_clip):
    """Average the three validation metrics across every set's fixed val batch, so checkpoint
    selection + the KL guard reflect the whole multi-set corpus, not one sampled set."""
    awrs, mses, kls = [], [], []
    for val in val_by_set.values():
        a, m, k = _validate(net, ref_net, val, device, lam, beta, weight_clip)
        if a == a:  # skip NaN (empty val)
            awrs.append(a); mses.append(m); kls.append(k)
    if not awrs:
        return float("nan"), float("nan"), float("nan")
    return sum(awrs) / len(awrs), sum(mses) / len(mses), sum(kls) / len(kls)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)

    store = None
    trajs = []
    names_by_set = None
    if args.pick_store:
        from mtg_deckbuild.draft_stream import DraftPickStore
        store = DraftPickStore(Path(args.pick_store))
        names_by_set = {sc: store.universe_names(sc) for sc in store.sets}
        n_out = sum(int(np.isfinite(store.data[sc]["ret"]).any()) if store.data[sc]["ret"] is not None
                    else 0 for sc in store.sets)
        if n_out == 0:
            raise SystemExit(
                f"{args.pick_store} carries no match outcomes -- rebuild it with --outcomes "
                f"(tools/build_draft_outcomes.py). AWR without a return is just imitation.")
        print(f"streaming pick store: {len(store.sets)} sets, {n_out} with outcomes")
    else:
        if not args.data:
            raise SystemExit("pass --pick-store or --data")
        trajs = load_trajectories([Path(p) for p in args.data], default_set=args.default_set)
        total_picks = sum(len(t["picks"]) for t in trajs)
        print(f"{len(trajs)} trajectories ({total_picks} picks)")

    strength_of: dict[str, float] = {}
    if args.leverage_source == "strength":
        import json as _json
        with Path(args.card_strength).open(encoding="utf-8") as fh:
            for line in fh:
                r = _json.loads(line)
                v = r.get("strength_shrunk")
                if v is not None:
                    strength_of[str(r["card"]).lower()] = float(v)
        print(f"card strength: {len(strength_of)} cards loaded for leverage", flush=True)

    # ---- per-set universes (format_static varies by set -> format head trainable) ----
    # *** build_set_universes TAKES FLAT PICKS, NOT TRAJECTORIES. ***
    # It iterates ex["pack"]/ex["pool_before"]; a trajectory has "picks". Passing `trajs` raises
    # KeyError: 'pack' before a single step runs -- only --pick-store passes [] and sidesteps it.
    # The M11-M15 corpus has to arrive as trajectories because its outcomes come from a replay join.
    universes = build_set_universes(
        [] if store else [pk for t in trajs for pk in t["picks"]],
        embedder, features, device, names_by_set=names_by_set)
    static_dim = next(iter(universes.values())).static_dim
    print(f"sets: {', '.join(f'{sc}({u.U})' for sc, u in universes.items())}  static_dim={static_dim}")

    # ---- per-set train / val split ----
    split_rng = random.Random(42)
    train_by_set: dict[str, list[dict]] = {}
    val_by_set_trajs: dict[str, list[dict]] = {}
    for sc in universes:
        if store is not None:
            # Split DRAFTS, not picks: a trajectory must stay intact for TD(lambda), and a draft
            # straddling the train/val line would leak.
            ret = store.data[sc]["ret"]
            bnds = [(int(a), int(b)) for a, b in store.draft_bounds(sc)
                    if ret is not None and np.isfinite(ret[int(a)])]
            idx = list(range(len(bnds)))
            split_rng.shuffle(idx)
            n_val = max(1, int(len(idx) * args.val_fraction))
            res = set(universes[sc].name_to_idx)
            val_by_set_trajs[sc] = StoreTrajView(store, sc, [bnds[i] for i in idx[:n_val]], res)
            train_by_set[sc] = StoreTrajView(store, sc, [bnds[i] for i in idx[n_val:]], res)
            continue
        set_trajs = [t for t in trajs if t["set_code"] == sc]
        idx = list(range(len(set_trajs)))
        split_rng.shuffle(idx)
        n_val = max(1, int(len(idx) * args.val_fraction))
        val_by_set_trajs[sc] = [set_trajs[i] for i in idx[:n_val]]
        train_by_set[sc] = [set_trajs[i] for i in idx[n_val:]]
    set_codes = [sc for sc in universes if train_by_set.get(sc)]
    # *** UNIFORM ACROSS SETS, NOT PROPORTIONAL TO DATA VOLUME. ***
    # Set sizes differ widely, and that ratio reflects Arena's release calendar and
    # 17lands' user base -- not anything about Magic. Weighting by volume would give the biggest set
    # several times the gradient steps of the smallest for no principled reason, and the whole point of multi-set training is
    # cross-set generalisation, which wants no format dominating. (The flat per-set draft cap used
    # to enforce this implicitly; removing the cap made it an explicit choice.)
    set_weights = ([1.0] * len(set_codes) if args.set_sampling == "uniform"
                   else [len(train_by_set[sc]) for sc in set_codes])
    print(f"set sampling: {args.set_sampling}")
    print("split per set: " + "  ".join(
        f"{sc}={len(train_by_set[sc])}/{len(val_by_set_trajs[sc])}" for sc in set_codes))

    # ---- load policy ----
    if not args.init or not Path(args.init).exists():
        raise SystemExit("--init checkpoint required (imitation warm start)")
    payload = torch.load(args.init, map_location=device, weights_only=False)
    d_model = payload.get("d_model", 256)
    net = DraftNet(static_dim=static_dim, d_model=d_model,
                   pip_cols=next(iter(universes.values())).pip_cols).to(device)
    skipped = load_compatible_state_dict(net, payload["model_state_dict"])
    if skipped:
        print(f"  skipped {len(skipped)} incompatible tensors: {skipped}")
    print(f"loaded from {args.init}")

    # ---- KL anchor (frozen reference) ----
    ref_path = args.kl_ref or args.init
    if ref_path != args.init:
        rp = torch.load(ref_path, map_location=device, weights_only=False)
        ref_net = DraftNet(static_dim=static_dim, d_model=d_model).to(device)
        # RAISE, do not warn. load_compatible_state_dict leaves shape-mismatched tensors at RANDOM
        # INIT and returns their names for the caller to report -- and this caller discarded the
        # return entirely. Every other loader in this file checks it. A partly-random KL anchor is
        # worse than no anchor: the loss pulls the policy toward noise while looking like
        # regularisation, and nothing in the training curve says so.
        skipped_ref = load_compatible_state_dict(ref_net, rp["model_state_dict"])
        if skipped_ref:
            raise SystemExit(
                f"KL anchor {ref_path} is incompatible: {len(skipped_ref)} tensor(s) left at random "
                f"init ({skipped_ref}). Anchoring to a partly-random reference would regularise the "
                f"policy toward noise. Use a checkpoint of the same architecture."
            )
        print(f"KL anchor from {ref_path}")
    else:
        ref_net = copy.deepcopy(net)
    ref_net.eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = random.Random(0)
    val_rng = random.Random(1)
    log_interval = max(1, args.steps // 40)

    # ---- one fixed val batch per set (metrics comparable across steps + cover every set) ----
    # *** SCALE THE VAL SET TO THE SET COUNT. ***
    # build_val_set defaults to 64 trajectories PER SET. That was fine for a handful of sets; with
    # 52 it is 64*52*~38 = ~127k picks, and the step log only prints AFTER a full validation pass
    # through both the net and the frozen KL reference -- every log_interval. Validation then costs
    # far more than the training it is measuring.
    val_by_set = {sc: build_val_set(val_by_set_trajs[sc], universes[sc], device, val_rng,
                                     max_trajs=args.val_trajs)
                  for sc in set_codes}
    print(f"fixed val: {sum(v['n'] for v in val_by_set.values())} picks across {len(val_by_set)} sets")

    # *** trained_sets is the UNION, not this run's sets. ***
    # AWR fine-tunes a warm start, so the result has been trained on the init's sets AND these.
    # Writing only `set_codes` silently narrowed a 52-set drafter to the 5 M-sets one pass saw,
    # which is metadata loss with teeth: anything that gates on trained_sets (universe
    # construction, "was this set trained?") would then refuse the other 47.
    _init_sets = []
    if args.init:
        try:
            _init_sets = list(torch.load(args.init, map_location="cpu",
                                         weights_only=False).get("trained_sets") or [])
        except Exception:
            _init_sets = []
    all_sets = sorted(set(_init_sets) | set(set_codes))
    if len(all_sets) > len(set_codes):
        print(f"trained_sets: {len(set_codes)} this run + {len(_init_sets)} from init "
              f"-> {len(all_sets)} total", flush=True)

    # Seed --out with the imitation init, so it always holds at least the warm-start policy.
    _save(net, args.out, static_dim, d_model, all_sets)
    best_val = float("inf")
    stale = 0            # evals since v_awr last improved; drives --patience

    net.train()
    for step in range(args.steps):
        # ---- sample ONE set per step, then trajectories from it (shared universe per batch) ----
        sc = rng.choices(set_codes, weights=set_weights, k=1)[0]
        set_trajs = train_by_set[sc]
        universe = universes[sc]
        batch = [set_trajs[rng.randrange(len(set_trajs))] for _ in range(args.traj_batch)]

        all_picks: list[dict] = []
        bounds: list[int] = [0]
        rets: list[float] = []
        for t in batch:
            all_picks.extend(t["picks"])
            bounds.append(len(all_picks))
            rets.append(t["winrate"])
        if not all_picks:
            continue

        # ---- forward ----
        state, chosen_idx = encode_picks(all_picks, universe, device)
        logits, raw_v = net(**state)
        values = torch.sigmoid(raw_v)
        if args.no_value:
            # *** A CONSTANT BASELINE, WHICH AT lam=1 IS EXACTLY WHAT THE HEAD WAS APPROXIMATING. ***
            # GAE telescopes to A_t = R - V_t, and awr_weights STANDARDISES, so any constant
            # baseline gives identical weights -- zeros included. The head barely explains `ret`
            # (it predicts the mean), so it was contributing a near-constant anyway;
            # what it also contributed was that constant's jitter, which does NOT standardise away.
            # Zeroing it makes the advantage exactly the draft's return, uniform across its picks,
            # and leaves positional leverage as the sole per-pick assignment -- the intended design.
            values = torch.zeros_like(values)
        log_probs = F.log_softmax(logits, dim=-1)
        chosen_lp = log_probs.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)

        # ---- TD(lambda) advantages + value targets, per trajectory ----
        adv_parts: list[torch.Tensor] = []
        tgt_parts: list[torch.Tensor] = []
        for i in range(len(batch)):
            lo, hi = bounds[i], bounds[i + 1]
            if lo == hi:
                continue
            a, tg = compute_gae(values[lo:hi].detach(), rets[i], lam=args.lam)
            adv_parts.append(a)
            tgt_parts.append(tg)
        advantages = torch.cat(adv_parts)
        targets = torch.cat(tgt_parts)
        raw_adv_mag = advantages.abs().mean().item()

        # ---- AWR loss: advantage-weighted behavior cloning (only pulls toward data
        #      actions -> cannot collapse) + value regression toward TD(lambda) targets.
        weights = awr_weights(advantages, args.beta, args.weight_clip)
        # *** CREDIT THE PICKS THAT COULD HAVE MATTERED. ***
        # The label is one win rate per DRAFT, shared by all ~45 picks, so advantage alone credits
        # the pick that won the deck and the 44 passengers identically -- a ~45x dilution of an
        # already-noisy signal (much of the per-deck spread is binomial noise on the games played).
        # Leverage concentrates it on the picks with something to decide.
        # position: a power law in (1-w) on the within-pack fraction, fitted across 17lands sets,
        #   where the pack's card-strength spread falls several-fold from first pick to last and
        #   the fit is stable across sets. Needs no model -- which matters, because the value head
        #   it would otherwise come from barely explains `ret`, i.e. it predicts the mean.
        # value: spread of DraftNet.candidate_values over the pack. Strictly more informative in
        #   principle (separates "a bomb and 12 duds" from "12 equivalent commons") and useless in
        #   practice until that value head can tell draft states apart.
        if args.leverage_source == "strength" and args.leverage_weight != 0.0:
            # Per-pick spread, with a PER-PICK fallback to the fitted curve when the pack has
            # fewer than two cards with known strength. Falling back per pick rather than per run
            # matters: a mixed corpus would otherwise have some picks scored on real spread and
            # others on ~0, which is not a leverage signal but a coverage map.
            pos_t = torch.tensor([float(pk.get("pick_index") or 0) for pk in all_picks],
                                 dtype=torch.float32, device=device)
            ppp_t = torch.tensor([float(pk.get("picks_per_pack") or 15) for pk in all_picks],
                                 dtype=torch.float32, device=device)
            curve = positional_leverage(pos_t, ppp_t)
            sp = []
            for pk in all_picks:
                v = [strength_of[c.lower()] for c in pk["pack"] if c.lower() in strength_of]
                sp.append(max(v) - min(v) if len(v) >= 2 else float("nan"))
            sp_t = torch.tensor(sp, dtype=torch.float32, device=device)
            known = torch.isfinite(sp_t)
            if bool(known.any()):
                # Put the two on ONE scale before mixing: spread is in strength units, the curve
                # is in (0,1]. Normalising each by its own mean over the KNOWN entries makes the
                # fallback continuous instead of a step change in magnitude.
                sp_t = sp_t / sp_t[known].mean().clamp(min=1e-6)
                lev = torch.where(known, sp_t, curve / curve.mean().clamp(min=1e-6))
            else:
                lev = curve
            weights = apply_leverage(weights, lev, args.leverage_weight)
        elif args.leverage_source == "position" and args.leverage_weight != 0.0:
            pos_t = torch.tensor([float(pk.get("pick_index") or 0) for pk in all_picks],
                                 dtype=torch.float32, device=device)
            ppp_t = torch.tensor([float(pk.get("picks_per_pack") or 15) for pk in all_picks],
                                 dtype=torch.float32, device=device)
            weights = apply_leverage(weights, positional_leverage(pos_t, ppp_t),
                                     args.leverage_weight)
        awr_loss = -(weights * chosen_lp).mean()
        # With --no-value, `values` is the zero baseline, so an MSE against it would train the head
        # toward 0 rather than leaving it alone. Drop the term entirely instead.
        value_loss = (torch.zeros((), device=device) if args.no_value
                      else F.mse_loss(values, targets.detach()))
        loss = awr_loss + (0.0 if args.no_value else args.value_weight) * value_loss

        opt.zero_grad()
        loss.backward()
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip_grad)
        opt.step()

        # ---- logging + validation + guarded checkpointing ----
        if step % log_interval == 0 or step == args.steps - 1:
            net.eval()
            with torch.no_grad():
                v_awr, v_mse, v_kl = _validate_multiset(net, ref_net, val_by_set, device,
                                                        args.lam, args.beta, args.weight_clip)
            net.train()

            marker = ""
            # Promote only when the AWR objective improves on held-out data AND the
            # policy hasn't drifted past the trust radius from the reference (averaged over sets).
            if v_awr < best_val and v_kl < args.kl_max:
                best_val = v_awr
                stale = 0
                _save(net, args.out, static_dim, d_model, all_sets)
                marker = " *best*"
            else:
                # A full-budget run was once still improving at its last evaluation -- so the
                # budget was too SHORT, not too long. Patience lets the budget be raised without
                # paying for the tail if it does plateau.
                stale += 1
                if v_kl >= args.kl_max:
                    marker = " (kl-guard: not saved)"

            # flush=True or a redirected run shows NOTHING until the buffer fills. There are only
            # a few dozen of these lines in a whole run, well under one buffer block, so
            # without it the log stays empty to the end -- including the kl-guard line, which is
            # the one thing worth watching live.
            print(f"step {step:5d}  awr={awr_loss.item():.4f}  value={value_loss.item():.4f}  "
                  f"adv_mag={raw_adv_mag:.4f}  |  v_awr={v_awr:.4f}  v_mse={v_mse:.4f}  "
                  f"kl={v_kl:.4f}{marker}", flush=True)
            if args.patience and stale >= args.patience:
                print(f"early stop: {stale} evals without improving on v_awr={best_val:.4f}",
                      flush=True)
                break

    # ---- save final ----
    final = args.out.with_name(args.out.stem + "_final" + args.out.suffix)
    _save(net, final, static_dim, d_model, set_codes)
    print(f"best  -> {args.out}  (v_awr={best_val:.4f})  trained on {set_codes}")
    print(f"final -> {final}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    p.add_argument("--embed-matrix", type=Path,
                   default=ROOT / "data" / "az" / "card_embeddings.bin")
    p.add_argument("--pick-store", type=Path, default=None,
                   help="streaming DraftPickStore built WITH --outcomes; replaces --data")
    p.add_argument("--data", type=str, nargs="+", default=[],
                   help="Self-play draft trajectory files with win-rate labels (may span sets; "
                        "each record's set_code tag selects its universe)")
    p.add_argument("--init", type=str, required=True,
                   help="Checkpoint to fine-tune from (imitation warm start)")
    p.add_argument("--kl-ref", type=str, default=None,
                   help="Reference policy for the KL drift guard (defaults to --init)")
    p.add_argument("--default-set", default="M11",
                   help="set_code for records lacking a set_code tag (older single-set M11 files)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--traj-batch", type=int, default=16,
                   help="Trajectories sampled per gradient step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=0.8,
                   help="TD(lambda): 0=one-step bootstrap, 1=Monte Carlo")
    p.add_argument("--beta", type=float, default=1.0,
                   help="AWR temperature on standardized advantages (lower = sharper "
                        "up-weighting of winning picks; higher = closer to plain imitation)")
    p.add_argument("--leverage-source", choices=("none", "position", "value", "strength"), default="position",
                   help="Where per-pick leverage comes from. 'position' is the fitted within-pack "
                        "curve (no model needed); 'value' is the candidate-value spread, which is "
                        "only meaningful once the value head beats predicting the mean. "
                        "'strength' is the per-pick spread of card strength across the pack -- "
                        "strictly better than the curve WHERE IT IS AVAILABLE, because it "
                        "separates 'a bomb and 12 duds' from '12 equivalent commons' at the same "
                        # `%%`, not `%` -- argparse %-formats help strings, and a bare % makes
                        # --help itself raise.
                        "position. 17lands covers only a small fraction of M11-M15 cards on the "
                        "FORGE corpus, so it falls back to the positional curve per pick rather than "
                        "silently scoring those 0. On the 17lands pick store coverage is near "
                        "complete, but the two orderings essentially never cross (first picks "
                        "almost never fall below the median late pick), so switching sources is "
                        "close to a no-op.")
    p.add_argument("--card-strength", type=Path,
                   default=ROOT / "data/17lands/card_strength.jsonl",
                   help="strength table for --leverage-source strength")
    p.add_argument("--leverage-weight", type=float, default=1.0,
                   help="Scale AWR weights by the value SPREAD across the pack's candidates "
                        "(DraftNet.candidate_values), as (spread/mean)**w. 0 = off and is an exact "
                        "identity. Costs ~P extra deck encodes per step (P~15), so it is opt-in. "
                        "Meaningless until the value head is trained -- a spread read off an "
                        "untrained head is noise, and older drafters may carry one.")
    p.add_argument("--weight-clip", type=float, default=20.0,
                   help="Max AWR sample weight (clamps exp() outliers)")
    p.add_argument("--kl-max", type=float, default=0.5,
                   help="Drift guard: don't promote a checkpoint whose mean KL from the "
                        "reference exceeds this (trust radius)")
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--no-value", action="store_true",
                   help="drop the value head from the advantage and the loss. At --lam 1.0 GAE "
                        "telescopes to A_t = R - V_t and awr_weights standardises, so a constant "
                        "baseline is EXACT, not an approximation -- and the head predicts the mean "
                        "anyway. Leverage then does all per-pick credit.")
    p.add_argument("--patience", type=int, default=20,
                   help="stop after N evals with no improvement in v_awr (0 = never)")
    p.add_argument("--clip-grad", type=float, default=1.0,
                   help="Max gradient norm (0 to disable)")
    p.add_argument("--set-sampling", default="uniform", choices=["uniform", "weighted"],
                   help="uniform = every set gets equal gradient steps; weighted = "
                        "proportional to draft count (reflects release calendar, not Magic)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--val-trajs", type=int, default=8,
                   help="validation trajectories PER SET; total val cost scales with set count")
    p.add_argument("--out", type=Path,
                   default=ROOT / "data" / "deckbuild" / "draft_net_m11.pt")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
