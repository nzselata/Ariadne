"""Live per-pick draft driver: score the CURRENT PACK against the DRAFTED-SO-FAR pool and pick one
card, repeated once per pack across a real draft.

Uses DraftNet (mtg_deckbuild.draft_net), NOT DeckBuilderNet -- drafting and deckbuilding are
separate nets (see draft_net.py's module docstring for why). Basic lands are filtered out of the
universe and out of every incoming pack before they ever reach the net: a drafter never
meaningfully "picks" a land, so DraftPicker.pick() returns a land directly (no forward pass) only
when it's the sole remaining pack entry, mirroring DraftOracle.pick() in draft_sim.py.

Both token sets (drafted-so-far pool, current pack) are gathered from ONE precomputed universe
table (every non-land card in the set being drafted), so embeddings/features are computed once
per card, not once per pick.
"""
from __future__ import annotations

from pathlib import Path

import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft_net import DraftNet, filter_lands
from tools.build_17lands_picks import RANK_TO_CODE


class DraftUniverse:
    """Precomputed [text-embedding ++ structured-feature] rows for every non-land card in a set
    (e.g. all 248 non-land M10 cards), so a pick only needs to gather rows by index."""

    def __init__(self, embedder, features: CardFeatureTable, card_names: list[str],
                device: torch.device, append_structured: bool = True) -> None:
        """`append_structured=False` takes the embedder's row AS THE WHOLE card vector.

        *** THE CARD TABLE THE JAVA ACTOR READS, NOT THE ONE THIS TRAINER DEFAULTS TO. ***
        Two tables of the same width exist, identical on the script block and differing by exactly
        STRUCT_FEATURE_SCALE on the structured block. card_matrix.bin SCALES the structured
        block so it cannot dominate a normalised script block; the default path here appends
        features.vector() RAW. Everything shapes-checks either way and a checkpoint trained on
        one and served on the other sees card vectors 1/STRUCT_FEATURE_SCALE off on those dims -- it trains, it
        serves, and it is a different function. Use this whenever the checkpoint is destined
        for the Java drafter/builder.
        """
        self.device = device
        self.append_structured = bool(append_structured)
        self.features = features
        resolved: list[str] = []
        dropped: list[str] = []
        for nm in filter_lands(card_names):
            if features.resolve_name(nm) is not None:
                resolved.append(nm)
            else:
                dropped.append(nm)
        if dropped:
            print(f"DraftUniverse: dropping {len(dropped)} unresolvable card name(s): {dropped}")
        self.names = resolved
        self.name_to_idx = {n: i for i, n in enumerate(self.names)}

        rows = []
        limits = []
        # the pips sit after the embedder's block and the structured block's cmc/10, generic/10 (card_features)
        self.pip_cols = None
        for nm in self.names:
            canonical = features.resolve_name(nm)
            emb = embedder.embed_name(canonical).detach().to(device).float()
            if self.append_structured and self.pip_cols is None:
                self.pip_cols = [int(emb.shape[-1]) + 2 + c for c in range(5)]
            if self.append_structured:
                struct = torch.tensor(features.vector(canonical), device=device)
                rows.append(torch.cat([emb, struct]))
            else:
                rows.append(emb)
            limits.append(float(features.copy_limit(canonical)))
        self.static = torch.stack(rows)               # (U, static_dim)
        self.limits = torch.tensor(limits, device=device)  # (U,)
        self.static_dim = self.static.shape[1]
        self.U = len(self.names)


class DraftPicker:
    """Stateful per-draft session: tracks the accumulated drafted pool (as counts over the
    universe) and scores each incoming pack against it."""

    def __init__(self, net: DraftNet, universe: DraftUniverse, skill: float | None = None,
                 is_traditional: float | None = None, temperature: float = 0.0,
                 rng: torch.Generator | None = None, rank: int | str | None = "mythic",
                 use_position: bool = True, use_seen: bool = True,
                 use_recency: bool = True, use_sequence: bool = True) -> None:
        """`skill` conditions the policy on a player-quality bucket. LEAVING IT NONE DRAFTS AT THE
        POPULATION AVERAGE, not at top skill -- the conditioning path is additive and zero when
        unset, so an unconditioned model reproduces the average of everyone it trained on. Sensible
        target ~0.62-0.65, around the 90th-95th percentile of the corpus, which still has real
        training data at or above it. Pushing much higher extrapolates past the data's support.

        *** `rank` DEFAULTS TO THE TOP SLOT, AND THAT IS DELIBERATE. ***
        The corpus is no longer gated at min_rank=platinum -- all 7 rank slots train the policy,
        including the many picks with no rank at all. Serving the AVERAGE rank would hand back
        exactly the bias the gate used to remove by deletion. Same argument as `skill`, and the
        same shape of mistake: the conditioning path is additive, so getting it wrong is silent.
        Pass None to serve the unconditioned average, or a RANK_CODES name / integer slot.

        `use_position` feeds the pick number and the set's pack size, which the net has conditioned
        on since 2026-08-06. Serving without them evaluates a different function than the one that
        was trained; both projections are zero-init, so on an older checkpoint this is a no-op.
        """
        self.net = net
        self.universe = universe
        self.skill = skill
        self.is_traditional = is_traditional
        self.rank = (None if rank is None
                     else int(rank) if not isinstance(rank, str) else RANK_TO_CODE.get(rank, 0))
        self.use_position = bool(use_position)
        self.use_seen = bool(use_seen)
        self.use_recency = bool(use_recency)
        self.use_sequence = bool(use_sequence)
        # Picks made so far in this draft, and the largest pack seen. Pack 1 pick 1 is the biggest
        # pack, so the running max IS the set's pack size -- 13, 14 or 15 across the 17lands
        # stores, and assuming 15 puts the pack boundary in the wrong place on most sets.
        self.n_picks = 0
        self.max_pack = 0
        # Signal reading and pool order, mirroring DraftPickStore._example exactly. `seen_counts`
        # is every card in every earlier pack minus the one we took from it; `recency` is when each
        # pooled card was taken, normalised by picks so far. Both are zero-init paths in the net,
        # so failing to track them here would be silent -- the same shape as rank and position
        # earlier today.
        self.seen_counts = torch.zeros(universe.U, device=universe.device)
        self.pick_order: dict[int, int] = {}
        self.sequence: list[int] = []      # universe indices, in pick order
        # *** temperature > 0 MAKES THIS AN EXPLORATORY PICKER, WHICH IS THE POINT FOR SELF-PLAY. ***
        # argmax gives one trajectory per (net, packs): every seat of a self-play pod would draft
        # identically given the same cards, so a pod produces no variation in DECISIONS -- only in
        # the packs each seat happened to see. AWR is advantage-weighted cloning and needs the
        # former: it can only learn "this pick beat that alternative" if alternatives appear in the
        # data. Sampling at T>0 supplies them. Keep T=0 for evaluation, where a deterministic
        # policy is what you want to measure.
        self.temperature = float(temperature)
        self.rng = rng
        self.drafted_counts = torch.zeros(universe.U, device=universe.device)

    @torch.no_grad()
    def pick(self, pack_names: list[str]) -> str:
        """Score the current pack (lands filtered out first), return the name of the
        highest-scoring legal candidate (argmax -- this is a baseline/deterministic eval, not
        exploratory self-play). Returns a land directly, with no forward pass, when it's the only
        thing left in the pack. Falls back to the first non-land pack card if none resolve against
        the universe (shouldn't happen for an in-set pack, but keeps the draft loop alive)."""
        u = self.universe
        # Count the pick before any early return: a forced land pick still advances the draft, and
        # a position counter that skips them drifts out of step with the pack boundary.
        pick_index = self.n_picks
        self.n_picks += 1
        self.max_pack = max(self.max_pack, len(pack_names))
        candidates = filter_lands(pack_names)
        if not candidates:
            return pack_names[0]  # nothing but land(s) left -- forced pick

        pack_idx = [u.name_to_idx.get(nm) for nm in candidates]
        valid_slots = [i for i, idx in enumerate(pack_idx) if idx is not None]
        if not valid_slots:
            return candidates[0]

        idx_t = torch.tensor([pack_idx[i] for i in valid_slots], device=u.device, dtype=torch.long)
        pack_static = u.static[idx_t].unsqueeze(0)                     # (1, P, static_dim)
        P = pack_static.shape[1]
        pack_counts = torch.zeros(1, P, device=u.device)               # none "in deck" from this pack yet
        pack_limits = torch.ones(1, P, device=u.device)                # one physical copy offered now
        pack_valid = torch.ones(1, P, device=u.device, dtype=torch.bool)
        cand_legal = pack_valid.clone()

        deck_static = u.static.unsqueeze(0)                            # (1, U, static_dim) -- full universe
        deck_counts = self.drafted_counts.unsqueeze(0)
        deck_limits = u.limits.unsqueeze(0)
        deck_valid = deck_counts > 0

        # Recency over the whole universe: channel 0 is when the card was taken (normalised by
        # picks so far, matching DraftPickStore._example), channel 1 flags that the slot has a
        # recency at all -- 0.0 is a legitimate value for the first pick.
        recency = None
        if self.use_recency and self.pick_order:
            recency = torch.zeros(1, u.U, 2, device=u.device)
            n = max(len(self.pick_order), 1)
            for j, off in self.pick_order.items():
                recency[0, j, 0] = (off + 1) / n
                recency[0, j, 1] = 1.0
        seen = None
        if self.use_seen and bool(self.seen_counts.any()):
            seen = self.seen_counts.unsqueeze(0)
        seq_static = seq_valid = None
        if self.use_sequence and self.sequence:
            idx = torch.tensor(self.sequence, device=u.device, dtype=torch.long)
            seq_static = u.static[idx].unsqueeze(0)
            seq_valid = torch.ones(1, len(self.sequence), dtype=torch.bool, device=u.device)

        logits, _ = self.net(
            deck_static=deck_static, deck_counts=deck_counts, deck_limits=deck_limits, deck_valid=deck_valid,
            pack_static=pack_static, pack_counts=pack_counts, pack_limits=pack_limits, pack_valid=pack_valid,
            cand_legal=cand_legal,
            format_static=deck_static,  # deck_static already IS the whole universe's static table
            skill=(None if self.skill is None
                   else torch.full((1,), float(self.skill), device=u.device)),
            is_traditional=(None if self.is_traditional is None
                            else torch.full((1,), float(self.is_traditional), device=u.device)),
            rank=(None if self.rank is None
                  else torch.full((1,), int(self.rank), device=u.device, dtype=torch.long)),
            position=(None if not self.use_position
                      else torch.full((1,), float(pick_index), device=u.device)),
            picks_per_pack=(None if not self.use_position
                            else torch.full((1,), float(self.max_pack or 15), device=u.device)),
            seen_counts=seen,
            seen_valid=(None if seen is None else seen > 0),
            deck_recency=recency,
            seq_static=seq_static,
            seq_valid=seq_valid,
        )
        lg = logits.squeeze(0)
        if self.temperature > 1e-6:
            probs = torch.softmax(lg / self.temperature, dim=-1)
            best_slot = int(torch.multinomial(probs, 1, generator=self.rng))
        else:
            best_slot = int(torch.argmax(lg))
        chosen_universe_idx = pack_idx[valid_slots[best_slot]]
        self.drafted_counts[chosen_universe_idx] += 1
        # Everything this pack offered and we did NOT take is passed -- that is the signal. Count
        # the WHOLE pack, not just the land-filtered candidates, so a passed basic-less pack reads
        # the same here as it does in the store.
        for nm in pack_names:
            j = u.name_to_idx.get(nm)
            if j is not None and j != chosen_universe_idx:
                self.seen_counts[j] += 1
        self.pick_order[chosen_universe_idx] = pick_index
        self.sequence.append(chosen_universe_idx)
        return u.names[chosen_universe_idx]

    def drafted_pool(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i, c in enumerate(self.drafted_counts.tolist()):
            if c > 0:
                out[self.universe.names[i]] = int(round(c))
        return out
