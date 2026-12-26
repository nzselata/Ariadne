"""Autoregressive deck construction: add cards one at a time until the target size, sampling from
(or argmax over) the builder's next-card policy. Used both to emit finished decks and to generate
on-policy trajectories for the league RL loop.

Two entry points:

``build_deck``          ONE pool, ``target_size`` sequential forwards. The historical path; every
                        eval/collector tool calls it and its behaviour is frozen.
``build_decks_batched`` N pools that SHARE a candidate universe, still ``target_size`` forwards
                        TOTAL (batch dim N). Exists because pack-relative draft rewards need
                        V(pool + c) for every candidate c in a pack -- builds that differ by one
                        card, which single-pool costs once per candidate and batched costs once.
                        It is a strict refactor: ``tools/test_build_batched.py`` asserts the decks
                        are IDENTICAL to looping ``build_deck``, not merely close.
"""
from __future__ import annotations

import numpy as np
import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.encoding import PoolEncoder
from mtg_deckbuild.net import DeckBuilderNet


@torch.no_grad()
def build_deck(
    net: DeckBuilderNet,
    encoder: PoolEncoder,
    target_size: int = 60,
    temperature: float = 1.0,
    meta_ctx: torch.Tensor | None = None,
    format_static: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    record_trajectory: bool = False,
    skill: float | None = None,
    is_traditional: float | None = None,
    # DEFAULT FLIPPED argmax -> proportional on 2026-08-06. argmax is documented BELOW as
    # over-landing (19-24 basics vs 15.5 human) off a CALIBRATED model, and it stayed the
    # default while the docstring called proportional "recommended" -- so every caller that
    # did not pass decode= explicitly got the known-bad rule, including the m10_draft_eval
    # harness. The callers that got it right each carry a comment explaining why they pass
    # it, which is the tell that the default was working against people.
    decode: str = "proportional",
    hybrid_k: int = 4,
):
    """Return (deck dict, counts tensor[, trajectory]).

    trajectory (if requested) is a list of (counts_before (P,), chosen_idx) for policy-gradient
    updates in the league loop. ``format_static`` (1, U, static_dim), the whole set's card pool,
    is optional -- omit for constructed (no natural "format"; net.py zeros it internally).

    ``decode`` -- how to turn the per-step distribution into a card:

      "argmax"        take the mode (what `temperature=0.0` did, and the historical default).
                      *** THIS OVER-LANDS. *** The head is a distribution over the REMAINING
                      multiset, where one basic land name carries a large share of the mass and
                      any single spell a small one, so the mode is almost always a basic. Taking the
                      mode 40 times yields 40 copies of the modal outcome, not a deck drawn from
                      the distribution. In principle greedy self-corrects as p(land) decays with
                      the prefix; in practice a builder calibrated closely to the human land
                      fraction still emits far too many basics, which says the per-step
                      conditional under-reacts to how many lands are already down.
      "sample"        draw from the distribution (``temperature`` controls sharpness). Unbiased,
                      and robust to that decay problem -- forty draws give the expected Mountains
                      however badly the conditional decays. Costs variance: i.i.d. that is
                      sd ~ 3.1 lands on a 40-card deck, damped by conditioning but by an unknown
                      amount. Use when you want N candidate decks to rerank.
      "proportional"  per-step deficit against p^(t)_j * target_size. *** BEST MEASURED, and the
                      recommended default *** -- mean lands close to the human count, with a small
                      per-deck error (real BLB pools). Note this rule is dimensionally INCONSISTENT: p^(t) is over the REMAINING
                      multiset, so the honest scale is (target_size - t), and using target_size
                      inflates targets by 40/(40-t). Best guess for why it still wins: that
                      inflation acts as a rolling correction that partly offsets the under-decaying
                      conditional -- two errors cancelling. Fixing the scale "properly" degenerates
                      to argmax, since (target_size - t) is constant within a step.
      "hybrid"        autoregress the first `hybrid_k` cards (default 4, a small slice of a limited deck),
                      then freeze the share from p^(k) and apportion the remainder. Spends the
                      sequential rule only on the colour commitment, which is the one genuinely
                      multimodal decision, and the cheap rule on what follows from it.
      "apportion"     target share fixed ONCE from p^(0), then largest remainder. *** MEASURED BAD:
                      badly under-landed, large error. *** The rationale was that p^(0) inherits the
                      builder's calibrated land fraction; it does not -- land mass at the EMPTY prefix
                      is far lower, so that calibration figure was evidently measured averaged over
                      random prefixes, not at step 0. Does deliver the predicted low variance,
                      just tightly wrong. Kept so the result is not re-derived.
    """
    device = encoder.device
    counts = torch.zeros(encoder.P, device=device)
    target_share = None          # set once on the first step by decode="apportion"
    traj = []
    for step in range(target_size):
        state = encoder.state_batch(counts.unsqueeze(0))
        logits, _ = net(**state, meta_ctx=meta_ctx, format_static=format_static,
                        skill=(None if skill is None
                               else torch.full((1,), float(skill), device=device)),
                        is_traditional=(None if is_traditional is None else
                                        torch.full((1,), float(is_traditional), device=device)))
        logits = logits.squeeze(0)                                   # (P,)
        if not torch.isfinite(logits).any():
            break                                                    # no legal candidate left
        if decode == "hybrid":
            # *** COMMIT, THEN FILL. *** Autoregress the first `hybrid_k` cards, then freeze the
            # share from p^(k) and apportion the rest. The motivation is that pool -> deck is
            # multimodal in essentially ONE decision -- which colour pair -- and near-determined
            # after it (the same pool built twice gives nearly the same spells and colour pair).
            # So the expensive sequential rule is spent only where the ambiguity is, and the cheap
            # apportionment covers the part that follows from the commitment. It also fixes
            # one-shot's predicted failure: an independent head faced with three playable colours
            # hedges across all of them and builds incoherent decks.
            #
            # Weaker in limited than the constructed intuition suggests, though -- there the legal
            # pool is enormous and mana genuinely picks what is playable, whereas a 45-card limited
            # pool already encodes the colour choice made during the draft.
            if step < hybrid_k:
                idx = int(torch.argmax(logits))
            else:
                if target_share is None:
                    remaining = target_size - step
                    target_share = counts + torch.softmax(logits, dim=-1) * remaining
                legal = torch.isfinite(logits)
                score = torch.where(legal, target_share - counts,
                                    torch.full_like(counts, -float("inf")))
                idx = int(torch.argmax(score))
        elif decode == "apportion":
            # *** TARGET SHARE COMPUTED ONCE, FROM THE EMPTY PREFIX. ***
            # p^(0) is the model's marginal composition for the whole deck, and it is the quantity
            # measured as CALIBRATED against the human land fraction, so apportioning against it
            # inherits that calibration by construction -- with no dependence on how the per-step
            # conditional behaves at step 20.
            #
            # Contrast "proportional", which recomputes p each step and multiplies by the FULL deck
            # size: p^(t) is a distribution over the REMAINING multiset, so the correct scale is
            # (target_size - t). Using target_size inflates every target by 40/(40-t), and since the
            # inflation is multiplicative on the target but not on counts, the highest-p cards
            # (lands) keep winning late -- worth +2.1 lands. Note the CONSISTENT per-step deficit
            # degenerates to argmax, because (target_size - t) is constant within a step; that is
            # why a fixed step-0 share is a genuinely different rule and not a rescaling.
            #
            # The cost: this discards the autoregressive conditioning. The model can no longer react
            # to the prefix it has built, so it is being used as a one-shot bag-of-counts predictor.
            if target_share is None:
                target_share = torch.softmax(logits, dim=-1) * target_size
            legal = torch.isfinite(logits)
            score = torch.where(legal, target_share - counts,
                                torch.full_like(counts, -float("inf")))
            idx = int(torch.argmax(score))
        elif decode == "hurdle":
            # *** deck_decode.decode_decklist_hurdle, NOT A REIMPLEMENTATION. ***
            # The first version here allocated proportionally to the MARGINAL p*q, which is the
            # first thing that function's docstring tells you not to do: p*q is expected copies
            # AVERAGED OVER WORLDS, and a deck built from it exists in none of them: there, a
            # basic's quantity and presence were each individually fine, and the decoded deck still
            # came out with a fraction of the true basics. Reproduced here exactly on both the
            # one-shot and AR arms, from heads whose presence and quantity were both sound.
            # The fix is to resolve the hurdle FIRST -- decide WHICH cards are in, then how many --
            # which is what that function does. One forward at the empty prefix, since the split
            # head is trained at prefix_dist=zero.
            from mtg_deckbuild.build import _hurdle_once
            deck = _hurdle_once(net, encoder, state, target_size, meta_ctx, format_static,
                                skill, is_traditional, generator)
            counts = encoder.deck_to_counts(deck) if hasattr(encoder, "deck_to_counts") else counts
            return (deck, counts, traj) if record_trajectory else (deck, counts)
        elif decode == "proportional":
            # *** ARGMAX OVER THIS HEAD OVER-LANDS; see the `decode` docstring. ***
            # Cap each card at its own marginal share: the head's p_j implies an expected TOTAL
            # count p_j * target_size, so place whichever card is furthest below its share. Same
            # expected composition as sampling, near-zero variance, and -- unlike greedy -- it does
            # not depend on p(land) decaying correctly as lands accumulate.
            probs = torch.softmax(logits, dim=-1)                    # illegal are -inf -> 0
            idx = int(torch.argmax(probs * target_size - counts))
        elif decode == "argmax" or temperature <= 1e-6:
            idx = int(torch.argmax(logits))
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            idx = int(torch.multinomial(probs, 1, generator=generator))
        if record_trajectory:
            traj.append((counts.clone(), idx))
        counts[idx] += 1
    deck = encoder.counts_to_deck(counts)
    return (deck, counts, traj) if record_trajectory else (deck, counts)


# =========================================================================== batched
class BatchedPoolEncoder:
    """N pools over ONE shared candidate universe, differing only in their per-row COPY LIMITS.

    ``PoolEncoder`` bakes one pool into the candidate axis: a card outside the pool simply has no
    slot. That makes N pools N different tensors and forces N separate builds. Here the axis is the
    UNION of the pools (plus basics), every row sees every slot, and "card j is not in pool i" is
    expressed as ``limits[i, j] == 0`` -- which is already how ``PoolEncoder`` expresses "no copies
    left", via ``pool_valid = limits > 0`` and ``cand_legal``.

    *** WHY THAT IS THE SAME MODEL INPUT, NOT AN APPROXIMATION. ***
    A zero-limit slot is masked out of `pool_valid`, so the pool SetPool never attends to it (its
    key-padding entry is True), and out of `cand_legal`, so its logit is -inf and it can never be
    picked. It is also count 0, so it is outside `deck_valid`. The only residual difference against
    a narrower per-pool axis is float reduction ORDER inside the attention softmax over a longer
    (but zero-weighted) key axis, which moves nothing above the last ulp. The equivalence test
    asserts the DECKS match exactly; it does not assume bit-identical logits.

    ``basic_limit`` mirrors ``encoding.limited_pool_encoder``: basics are free in limited, so they
    are always in the universe at an effectively unlimited cap regardless of what was drafted.
    Pass ``basic_limit=0`` for a constructed-style universe with no free basics, and
    ``format_copy_limit=True`` alongside it to get the four-of rule that constructed actually has.
    """

    def __init__(self, embedder, features: CardFeatureTable, pools: list[dict[str, int]],
                 device: torch.device, basic_limit: int = 30, quiet: bool = False,
                 format_copy_limit: bool = False) -> None:
        from mtg_deckbuild.draft_sim import BASIC_LAND_NAMES
        self.device = device
        self.features = features
        self.static_dim = embedder.dim + features.dim

        names: list[str] = []
        seen: set[str] = set()
        dropped: set[str] = set()
        for pool in pools:
            for nm in pool:
                if nm in seen or nm in dropped:
                    continue
                if features.resolve_name(nm) is None:
                    dropped.add(nm)          # ghost card: no embedding, no features -- drop it
                else:
                    seen.add(nm)
                    names.append(nm)
        if basic_limit > 0:
            for nm in BASIC_LAND_NAMES:
                if nm not in seen and features.resolve_name(nm) is not None:
                    seen.add(nm)
                    names.append(nm)
        if dropped and not quiet:
            print(f"BatchedPoolEncoder: dropping {len(dropped)} unresolvable card name(s): "
                  f"{sorted(dropped)}")
        self.pool_cards = names
        self.name_to_idx = {n: i for i, n in enumerate(names)}
        self.P = len(names)

        rows, caps, is_basic = [], [], []
        for nm in names:
            canonical = features.resolve_name(nm)
            emb = embedder.embed_name(canonical).detach().to(device).float()
            struct = torch.tensor(features.vector(canonical), device=device)
            rows.append(torch.cat([emb, struct]))
            caps.append(float(features.copy_limit(canonical)))
            is_basic.append(nm in BASIC_LAND_NAMES)
        self.static = torch.stack(rows) if rows else torch.zeros(0, self.static_dim, device=device)

        # *** BUILD THE LIMIT MATRIX IN NUMPY, TRANSFER ONCE. ***
        # The obvious double loop assigns limits[i, j] element by element, which on CUDA is one
        # kernel launch per cell: tens of thousands of launches and most of a pack-scoring tool's
        # entire runtime, far more than the net forwards it exists to feed. Same arithmetic,
        # host-side, then one copy.
        # Iterating each POOL's entries (tens) rather than the whole universe per row also drops the
        # inner loop from N*P to sum of pool sizes.
        n = len(pools)
        caps_a = np.asarray(caps, dtype=np.float32)
        lim = np.zeros((n, self.P), dtype=np.float32)
        for i, pool in enumerate(pools):
            for nm, c in pool.items():
                j = self.name_to_idx.get(nm)
                if j is not None:
                    lim[i, j] = float(c)
        if basic_limit > 0:
            bmask = np.asarray(is_basic, dtype=bool)
            if bmask.any():
                lim[:, bmask] = np.maximum(lim[:, bmask], float(basic_limit))
        # The constructed four-of rule, OFF by default: this encoder exists for limited pools, and
        # limited has no per-card cap -- seven drafted Disentombs are seven legal slots. Applying it
        # also broke the equivalence with encoding.limited_pool_encoder that test_build_batched
        # asserts, and disagreed with the trainer's raw pool-count limits.
        if format_copy_limit:
            np.minimum(lim, caps_a[None, :], out=lim)
        self.limits = torch.from_numpy(lim).to(device)                         # (N, P)
        self.N = n

    def state_batch(self, counts: torch.Tensor) -> dict[str, torch.Tensor]:
        """counts: (N, P). -> kwargs for DeckBuilderNet.forward. Mirrors PoolEncoder.state_batch,
        except limits are already per-row rather than one row broadcast."""
        static = self.static.unsqueeze(0).expand(counts.shape[0], -1, -1)      # (N,P,static_dim)
        limits = self.limits
        deck_valid = counts > 0
        pool_valid = limits > 0
        cand_legal = (limits - counts > 0) & pool_valid
        return dict(
            deck_static=static, deck_counts=counts, deck_limits=limits, deck_valid=deck_valid,
            pool_static=static, pool_counts=counts, pool_limits=limits, pool_valid=pool_valid,
            cand_legal=cand_legal,
        )

    def counts_to_decks(self, counts: torch.Tensor) -> list[dict[str, int]]:
        out = []
        for row in counts.tolist():
            out.append({self.pool_cards[j]: int(round(c)) for j, c in enumerate(row) if c > 0})
        return out


def _row_tensor(v, n: int, device) -> torch.Tensor | None:
    """scalar | sequence | None -> (n,) float tensor | None."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        return v.to(device).float().expand(n) if v.numel() == 1 else v.to(device).float()
    if isinstance(v, (int, float)):
        return torch.full((n,), float(v), device=device)
    return torch.tensor([float(x) for x in v], dtype=torch.float32, device=device)


@torch.no_grad()
def build_decks_batched(
    net: DeckBuilderNet,
    encoder: BatchedPoolEncoder,
    target_size: int = 60,
    temperature: float = 1.0,
    meta_ctx: torch.Tensor | None = None,
    format_static: torch.Tensor | None = None,
    format_ctx: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    skill=None,
    is_traditional=None,
    # DEFAULT FLIPPED argmax -> proportional on 2026-08-06. argmax is documented BELOW as
    # over-landing (19-24 basics vs 15.5 human) off a CALIBRATED model, and it stayed the
    # default while the docstring called proportional "recommended" -- so every caller that
    # did not pass decode= explicitly got the known-bad rule, including the m10_draft_eval
    # harness. The callers that got it right each carry a comment explaining why they pass
    # it, which is the tell that the default was working against people.
    decode: str = "proportional",
    hybrid_k: int = 4,
):
    """Build N decks in parallel. -> (list of N deck dicts, counts (N, P)).

    Every decode rule is the per-row VECTORISATION of the corresponding branch in ``build_deck``,
    including its quirks, because the point of this function is to be indistinguishable from the
    loop it replaces:

      - ``decode="argmax"`` used to NOT take the argmax unless ``temperature <= 1e-6``: neither path
        tested the name, so it fell through to the temperature check and SAMPLED at the default
        ``temperature=1.0``. Every in-tree caller passed ``temperature=0.0`` alongside it, so no
        in-tree result was affected, but an ad-hoc caller that omitted the temperature silently got
        sampling. Now fixed in BOTH paths together (the reason it was not fixed in one).
      - a row with no legal candidate left FREEZES at its current size (``build_deck`` breaks out of
        the loop); limits never grow, so once frozen a row stays frozen and the two agree.
      - ``decode="sample"`` is equivalent only IN DISTRIBUTION. One batched ``multinomial`` over
        (N,P) consumes the generator differently from N sequential draws, so the sampled decks will
        not match the loop's draw-for-draw. The equivalence test therefore covers the deterministic
        rules; do not read a sample-mode mismatch as a bug.

    ``format_ctx`` is computed ONCE here (from ``format_static``) and reused across all
    ``target_size`` steps -- see the note in ``DeckBuilderNet.forward``. That is where the bulk of
    the speedup beyond batching comes from: the whole-set attention pool is otherwise recomputed
    40 times per deck for a value it cannot change.
    """
    device = encoder.device
    n = encoder.N
    counts = torch.zeros(n, encoder.P, device=device)
    if format_ctx is None and format_static is not None:
        fs = format_static if format_static.shape[0] == 1 else format_static[:1]
        format_ctx = net.encode_format(fs)                                     # (1, d_model)
    skill_t = _row_tensor(skill, n, device)
    trad_t = _row_tensor(is_traditional, n, device)
    rows = torch.arange(n, device=device)
    target_share = None
    for step in range(target_size):
        state = encoder.state_batch(counts)
        logits, _ = net(**state, meta_ctx=meta_ctx, format_static=None, format_ctx=format_ctx,
                        skill=skill_t, is_traditional=trad_t)                  # (N,P)
        legal = torch.isfinite(logits)
        active = legal.any(dim=1)                                              # (N,)
        if not bool(active.any()):
            break
        if decode == "hybrid":
            if step < hybrid_k:
                idx = torch.argmax(logits, dim=1)
            else:
                if target_share is None:
                    remaining = target_size - step
                    p = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0)
                    target_share = counts + p * remaining
                score = torch.where(legal, target_share - counts,
                                    torch.full_like(counts, -float("inf")))
                idx = torch.argmax(score, dim=1)
        elif decode == "apportion":
            if target_share is None:
                p = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0)
                target_share = p * target_size
            score = torch.where(legal, target_share - counts,
                                torch.full_like(counts, -float("inf")))
            idx = torch.argmax(score, dim=1)
        elif decode == "proportional":
            # *** THE ILLEGAL-SLOT MASK IS LOAD-BEARING HERE AND ONLY HERE. ***
            # build_deck scores `p*target_size - counts` UNMASKED, which is safe for it because
            # every slot on a PoolEncoder axis has limit > 0, so an illegal slot is an EXHAUSTED one
            # and scores -counts < 0. On the union axis a slot outside this row's pool has
            # limit 0 AND count 0, so it would score exactly 0 and could out-rank a legal card whose
            # deficit has gone negative. (It cannot actually happen -- for an active row
            # sum(counts) == step, so the best legal deficit is at least (target_size-step)/P > 0 --
            # but that invariant is not something the next reader should have to rediscover.)
            # Masking is a no-op on the single-pool path, so the two stay identical either way.
            probs = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0)
            score = torch.where(legal, probs * target_size - counts,
                                torch.full_like(counts, -float("inf")))
            idx = torch.argmax(score, dim=1)
        elif decode == "argmax" or temperature <= 1e-6:
            idx = torch.argmax(logits, dim=1)
        else:
            probs = torch.nan_to_num(torch.softmax(logits / temperature, dim=-1), nan=0.0)
            probs = torch.where(active.unsqueeze(1), probs, torch.ones_like(probs) / probs.shape[1])
            idx = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        # *** ONLY ACTIVE ROWS GROW. *** An exhausted row's argmax is meaningless (all -inf), so
        # incrementing it would invent a card the pool does not contain.
        counts[rows[active], idx[active]] += 1
    return encoder.counts_to_decks(counts), counts


@torch.no_grad()
def _hurdle_once(net, encoder, state, target_size, meta_ctx, format_static,
                 skill, is_traditional, generator):
    """One-shot (presence, quantity) decode through deck_decode.decode_decklist_hurdle.

    Kept separate so the decode rule lives in ONE place: mtg_az.deck_decode owns it, this only supplies
    the two heads' outputs and the candidate names. `rng=None` gives the MAP-ish deck, which is what
    a builder wants; determinization passes a Generator to sample instead.
    """
    from mtg_az.deck_decode import decode_decklist_hurdle
    device = encoder.device
    _l, _v, _q, _p = net(**state, meta_ctx=meta_ctx, format_static=format_static,
                         skill=(None if skill is None
                                else torch.full((1,), float(skill), device=device)),
                         is_traditional=(None if is_traditional is None else
                                         torch.full((1,), float(is_traditional), device=device)),
                         return_quantity=True)
    legal = torch.isfinite(_l.squeeze(0))
    pres = torch.sigmoid(_p.squeeze(0)) * legal.float()
    qty = _q.squeeze(0).clamp(max=4.0).exp()
    return decode_decklist_hurdle(pres.cpu().numpy(), qty.cpu().numpy(),
                                  list(encoder.pool_cards), deck_size=target_size,
                                  rng=None)
