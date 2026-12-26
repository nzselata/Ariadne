"""Autoregressive deck-building network.

Given (partial deck, available pool, expected metagame), score each pool card by how much adding
it raises expected win% vs. the field, and add cards one at a time. One architecture spans
draft (small variable pool -- pool *shape* is load-bearing) and constructed (huge fixed pool),
because candidates are scored individually by a pointer head rather than a fixed-vocab softmax, so
the pool can be any size without changing the weights.

Four context vectors, all produced by the SAME multiset encoder (weights shared where noted):
  - deck_ctx   : the cards committed so far (what I'm building).
  - pool_ctx   : the available cards AND their shape -- colors deep/shallow, curve (essential in
                 draft, ~constant in constructed; the net learns to weight it by regime).
  - meta_ctx   : the expected opponent decks -- each gauntlet deck encoded by the deck encoder,
                 then pooled. Enables "build to beat the field" (AlphaStar-League style metagame).
  - format_ctx : the WHOLE set's card pool (every card, not just what's in ``pool``), attention-
                 pooled so a format's distinctive traits ("green is weak here," "removal is
                 scarce") survive rather than averaging out against filler commons -- a signal
                 pool_ctx can't carry on its own since it only sees whatever we actually drafted.
                 Optional (zeros if omitted) for constructed callers with no natural "format."

Quantity is first-class: multisets are encoded as (distinct card, count) rather than repeating a
token per copy -- so 30 basic lands cost one token, not 30 -- and each candidate carries its
remaining-allowed count so the copy limit (basics 30, others 4, draft-pool-capped) is enforced by
masking. See ``mtg_deckbuild.card_features`` for the per-card static features.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Per-card dynamic count features appended at forward time (not part of the static card vector):
#   in_deck/limit, remaining/limit, in_deck_flag
COUNT_DIM = 3


class SetPool(nn.Module):
    """Attention pooling: a learned seed query attends over a (padded) token set -> one vector.

    Used for every set->vector reduction (deck, pool, one meta deck, and the set of meta decks),
    which is what lets the deck encoder be shared between the deck you're building and each
    opponent deck in the gauntlet.
    """

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # tokens: (B, N, d_model); valid_mask: (B, N) bool, True = real token.
        b = tokens.shape[0]
        q = self.query.expand(b, -1, -1)
        key_padding = None if valid_mask is None else ~valid_mask  # MHA wants True = ignore
        # An all-padding row (e.g. an empty deck) would make attention produce NaN; guard by
        # treating a fully-empty set as a zero context.
        if key_padding is not None:
            empty = key_padding.all(dim=1)  # (B,)
            if empty.any():
                key_padding = key_padding.clone()
                key_padding[empty, 0] = False  # let it attend to a (masked-value) slot; zeroed below
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=key_padding)  # (B,1,d)
        out = out.squeeze(1)
        if valid_mask is not None:
            fully_empty = (~valid_mask).all(dim=1, keepdim=True)
            out = out.masked_fill(fully_empty, 0.0)
        return self.norm(out)


SKILL_FEATS = 4
SB_CTX = 8      # 5 colour flags + prev_won + is_pre_game3 + skill
# The REBUILD context between games of a match (DeckBuilderNet.board_proj): the opponent's colours as known, whether we
# won the previous game, whether game 3 is next, and the skill bucket the decision is made at.
BOARD_CTX = 8


# The LAND COUNT a constructed spell fill is built for (DeckBuilderNet.land_proj): the land count is decided after the
# anchor, and the spells follow it (fewer lands, a cheaper curve). Read per land, centred: one land must move the input
# by a usable amount. A pooled context cannot resolve a count it sees as L/60 -- a stop head fed the spell count that
# way learned only the format's average and spread every deck's land count across the whole range.
LAND_INPUT_CENTRE = 24.0
# The CATEGORICAL land count a constructed land net decides after the anchor (DeckBuilderNet.land_count_head): one
# logit per count in [LAND_HEAD_MIN, LAND_HEAD_MAX], wider than any real list, so a format with no lists is not fenced
# in. Categorical, not a Gaussian around a land share: one global width cannot be tight for one archetype and wide for
# another, and a share of a pooled composition does not carry the deck's size.
LAND_HEAD_MIN = 12
LAND_HEAD_MAX = 32
LAND_INPUT_UNIT = 2.0
SB_WWD = 2      # per card on the sideboard path: [within-set wwd z, missing flag]
# The MANA net's per-land input (DeckBuilderNet.mana_feat_proj): the mana teacher's facts for the deck being built
# (tools/mana_solver.py, forge.azbridge.ManaSim) -- delta mana spent and delta life per game when one copy of the land
# replaces one of the curve teacher's most-played basic, then enters tapped, restricted mana, scry on entering, and
# the life kind (painland coloured, every tap, fetch once). Zero for a slot without facts.
MANA_FEATS = 8
FIT_FEATS = 2      # per pool card: its colour fit in the pool, and a colourless flag (enable_fit_feat)


# *** A RESIDUAL PICK SCORER BESIDE THE POINTER: g([t; P(ctx); t * P(ctx)]). ***
# The pointer logit <Q(ctx), t>/sqrt(d) is bilinear: a card's score can only move along the one
# direction the query picks, so "this card is worth more WITH this pool" must be expressed as a
# single dot product. The MLP sees the candidate, the context and their product and can bend that
# (DraftFM's scorer shape). It is ADDED to the pointer, never replaces it, so everything the pointer
# has learned stays the starting point. The drafter and every builder net carry the same head under
# the same names (pick_proj, pick_mlp, pick_on), so one Java implementation serves both.
#
# Registered LAST so every older module draws the same init it always did, and built under a forked
# RNG with its own seed: constructing a net consumes no more of the global stream than before (a cold
# start from a seed is unchanged downstream), and an older checkpoint loaded here always gets the
# same head.
#
# Its LAST layer is zero-init, so the residual is exactly 0.0 until trained and an older checkpoint
# scores bit-identically. `pick_on` (carried by the checkpoint and the Java blob) says whether the
# residual is part of the net's function at all; off, it is skipped, takes no gradient and stays at
# its init. A net is switched on deliberately (tools/enable_pick_head.py), never by loading new code:
# a run resumed on this code keeps computing exactly what it trained.
PICK_HEAD_SEED = 20261005
PICK_HEAD_PREFIXES = ("pick_proj.", "pick_mlp.")
# Every module registered AFTER the older ones, the pick head first (the drafter's synergy input, draft_net.add_syn_proj,
# comes after it): an optimiser state saved before any of them covers exactly the leading parameters.
LATE_PREFIXES = PICK_HEAD_PREFIXES + ("syn_proj.", "cast_proj.", "play_proj.", "lateness_proj.", "seen_timing_proj.")


def add_pick_head(m: nn.Module, ctx_dim: int, d_model: int) -> None:
    """Register the residual pick scorer on `m`. Call it LAST in `m.__init__` (see above)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(PICK_HEAD_SEED)
        m.pick_proj = nn.Linear(ctx_dim, d_model)
        m.pick_mlp = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
    nn.init.zeros_(m.pick_mlp[-1].weight)
    nn.init.zeros_(m.pick_mlp[-1].bias)
    m.register_buffer("pick_on", torch.zeros(1, dtype=torch.long))
    # with_module: torch hands the hook the module it is loading into, so a deepcopied net fills ITS head,
    # not the original's (a closure over `m` would keep pointing at the original).
    m._register_load_state_dict_pre_hook(_fill_absent_pick_head, with_module=True)


def _fill_absent_pick_head(m: nn.Module, state_dict, prefix, *args, **kwargs) -> None:
    """A checkpoint written before the pick head carries none of its tensors. Fill them from the module's
    own init (zero last layer, `pick_on` = 0), so a strict load succeeds and computes exactly the function
    that checkpoint was trained as. A checkpoint carrying SOME of them is not an older one: that is left
    for the strict load to refuse."""
    own = {n: p for n, p in m.named_parameters() if n.startswith(PICK_HEAD_PREFIXES)}
    own["pick_on"] = m.pick_on
    if any(prefix + n in state_dict for n in own):
        return
    for n, t in own.items():
        state_dict[prefix + n] = t.detach().clone()


def pick_residual(m: nn.Module, ctx: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """(B, ctx) x (B, P, d) -> (B, P): the residual scorer's term, before masking.
    The concatenation order [t; p; t*p] is part of the function: the Java twin builds the same."""
    p = m.pick_proj(ctx).unsqueeze(1).expand_as(tokens)
    return m.pick_mlp(torch.cat([tokens, p, tokens * p], dim=-1)).squeeze(-1)


def pick_params(m: nn.Module) -> list:
    return [p for n, p in m.named_parameters() if n.startswith(PICK_HEAD_PREFIXES)]


def pad_optim_state(net: nn.Module, saved: dict) -> dict:
    """An optimiser state saved before the late modules existed (the pick head, then the drafter's synergy input),
    fitted to a ONE-group optimiser over all of the net's parameters now.

    torch's Adam refuses a state dict whose group sizes differ from its own, and the drafter's Adam
    moments are carried from generation to generation (restarting them turns the next step into a bare
    sign step). The late modules' parameters are registered last, in the order they were added, so an older
    state covers exactly the leading ones: the missing indices are appended with no state, and Adam starts their
    moments when they first take a gradient. Any other mismatch is refused, not patched."""
    names = [n for n, _ in net.named_parameters()]
    n_late = sum(n.startswith(LATE_PREFIXES) for n in names)
    if not all(n.startswith(LATE_PREFIXES) for n in names[len(names) - n_late:]):
        raise ValueError("the late modules' parameters are not the trailing ones; an older optimiser state "
                         "cannot be fitted by appending")
    groups = saved["param_groups"]
    have = sum(len(g["params"]) for g in groups)
    if have == len(names):
        return saved
    if have < len(names) - n_late or have > len(names) or len(groups) != 1:
        raise ValueError(f"optimiser state covers {have} parameters in {len(groups)} group(s); the net has "
                         f"{len(names)} ({n_late} in its late modules)")
    out = dict(saved)
    g = dict(groups[0])
    g["params"] = list(g["params"]) + list(range(have, len(names)))
    out["param_groups"] = [g]
    return out


def has_mana_feat(state_dict: dict) -> bool:
    """Whether a builder checkpoint reads the mana teacher's per-land facts (mana_feat_proj)."""
    return any(k.startswith("mana_feat_proj.") for k in state_dict)


def has_fit_feat(state_dict: dict) -> bool:
    """Does this checkpoint carry the spell net's colour-fit input (fit_proj)?"""
    return any(k.startswith("fit_proj.") for k in state_dict)


def has_sb_wwd(state_dict: dict) -> bool:
    """Whether a builder checkpoint's sideboard head reads a per-card win-when-drawn input (sb_wwd_proj)."""
    return any(k.startswith("sb_wwd_proj.") for k in state_dict)


def has_field(state_dict: dict) -> bool:
    """Whether a builder checkpoint's sideboard query reads the expected field (field_pool, field_proj)."""
    return any(k.startswith("field_pool.") for k in state_dict)


def has_land_input(state_dict: dict) -> bool:
    """Whether a builder checkpoint reads the land count its spells are built for (land_proj)."""
    return any(k.startswith("land_proj.") for k in state_dict)


def has_land_head(state_dict: dict) -> bool:
    """Whether a builder checkpoint carries the categorical land-count head (land_count_head)."""
    return any(k.startswith("land_count_head.") for k in state_dict)


def has_board(state_dict: dict) -> bool:
    """Whether a builder checkpoint carries the between-games rebuild input (board_proj)."""
    return any(k.startswith("board_proj.") for k in state_dict)


class CapsGpu:
    """Mixin for the drafter and builder nets: moving one onto a CUDA device caps that device's allocator
    (mtg_az.train_speed.cap_gpu), so a spill into system RAM raises at the step that caused it instead of crawling. It
    sits where every such net comes into existence on the GPU, so no trainer has to remember it; cap_gpu is once per
    device and leaves a CPU net alone."""

    def _apply(self, fn, *a, **k):
        out = super()._apply(fn, *a, **k)
        p = next(self.parameters(), None)
        if p is not None and p.is_cuda:
            from mtg_az import train_speed
            train_speed.cap_gpu(p.device)
        return out


def card_tokens(card_proj: nn.Sequential, static: torch.Tensor, cf: torch.Tensor, table: bool) -> torch.Tensor:
    """card_proj([static | cf]) for every (row, slot): the card projection every drafter and builder token goes through.

    With `table`, when every row carries the SAME static table (one (1, N, S) table, or an expand of one: a seat's
    re-query rows, a stacked chunk of seats of one set), the first layer is split into its static part, computed once
    per card for the whole batch, plus its count part per row: the Python twin of the Java actor's per-card static
    cache (SetPolicyNet.cardInCached, GpuBuilderJ's k_tok). The dense form multiplies the full static width once per row
    per slot. The split sum rounds differently from the dense one (float rounding, not a different function), so the
    net's `static_table` switch keeps the dense arm for an exactness comparison. Rows with their own static rows take
    the dense path."""
    if table and (static.shape[0] == 1 or static.stride(0) == 0):
        lin = card_proj[0]
        sd = static.shape[-1]
        h = F.linear(static[:1], lin.weight[:, :sd], lin.bias) + F.linear(cf, lin.weight[:, sd:])
        for layer in card_proj[1:]:
            h = layer(h)
        return h
    return card_proj(torch.cat([static.expand(*cf.shape[:-1], static.shape[-1]), cf], dim=-1))


def skill_features(skill: torch.Tensor) -> torch.Tensor:
    """(B,) player skill in [0,1] -> (B, SKILL_FEATS). Mirrors draft_net.skill_features."""
    c = skill - 0.5
    return torch.stack([c, 4.0 * c * c, torch.sin(6.2832 * skill), torch.cos(6.2832 * skill)], dim=-1)


class DeckBuilderNet(CapsGpu, nn.Module):
    # card_tokens' per-card static table; a trainer's --no-static-table sets it off (the dense first layer)
    static_table = True
    # the value head reads the trunk's context DETACHED: its loss trains the head alone and cannot pull the trunk (and
    # so the policy). Set by the trainer (train_draft_rnad --value-head-weight); the forward's values are unchanged.
    value_detach = False

    def __init__(self, static_dim: int, d_model: int = 256, n_heads: int = 4,
                 use_meta: bool = True, board: bool = False, sb_wwd: bool = False,
                 land_input: bool = False, land_head: bool = False, field: bool = False,
                 mana_feat: bool = False, fit_feat: bool = False) -> None:
        """static_dim = card text-embedding dim + structured-feature dim (concatenated upstream).

        *** use_meta=False DROPS THE METAGAME CONTEXT, ctx_dim 4d -> 3d. ***
        `meta_ctx` is the expected FIELD of opponent decks -- each gauntlet deck through the shared
        deck encoder, then meta-pooled -- so a builder can play to beat the metagame. It has never
        been populated anywhere in this repo: `encode_meta` has zero call sites and every path
        threads meta_ctx=None into the zeros branch, so `meta_pool` is untrained in every shipped
        checkpoint.

        It is genuinely unavailable in an 8-seat draft pod: all eight seats build SIMULTANEOUSLY
        from pools drafted moments earlier, so no opponent deck exists at build time. Carrying a
        permanently-zero context costs a quarter of ctx_dim in the query and value heads and adds a
        pool whose weights receive no gradient.

        Dropped by flag rather than deleted because it is real for CONSTRUCTED, where a gauntlet
        does exist. The flag changes ctx_dim, so a checkpoint cannot cross it -- which is fine for
        a cold start and is why the default stays True for the existing 305-d checkpoints.
        """
        super().__init__()
        self.d_model = d_model
        self.use_meta = bool(use_meta)
        self.card_proj = nn.Sequential(
            nn.Linear(static_dim + COUNT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Shared deck/multiset encoder: used for the partial deck AND each meta deck.
        self.set_pool = SetPool(d_model, n_heads)
        # Pool-shape encoder (separate weights -- "what's available" is a different question).
        self.pool_encoder = SetPool(d_model, n_heads)
        # Pool over the set of meta-deck vectors -> metagame context. Absent under use_meta=False.
        if self.use_meta:
            self.meta_pool = SetPool(d_model, n_heads)
        # Whole-set card pool -> format context (see module docstring).
        self.format_pool = SetPool(d_model, n_heads)

        ctx_dim = (4 if self.use_meta else 3) * d_model
        # *** SKILL CONDITIONING -- ADDED TO ctx, NOT CONCATENATED. ***
        # Same reasoning as DraftNet.skill_proj: concatenating changes ctx_dim and invalidates
        # every checkpoint; an additive (B, 4d) offset with a ZERO-INITIALISED output layer is an
        # exact no-op until trained, so old checkpoints load unchanged.
        # Motivation: in human builds, card strength correlates strongly with the high-minus-low
        # skill maindeck rate. Weak and strong builders disagree hugely and SYSTEMATICALLY -- e.g. a
        # weak card like Doubling Season is maindecked far more often by weak players than by
        # strong ones. That is a learnable axis, not noise to filter away.
        # *** SIDEBOARD HEAD -- PREDICTS THE DIFF, NOT THE POST-BOARD DECK. ***
        # Most matches do not change the deck at all, and when they do it is only a card or two in
        # and out. A head trained to emit the whole game-2 deck would score near-perfectly by
        # copying game 1 and learn nothing. So this scores each
        # pool card for IN and OUT separately (2 logits/card), and the no-change case is a real
        # target rather than a dropped row.
        #
        # Conditioned on opponent COLOURS only, because that is all 17lands records -- decklists
        # are never present. What is learnable is therefore the colour-conditional average plan,
        # not a read of the opponent's actual deck.
        # Sideboard context: [W,U,B,R,G, prev_won, is_pre_game3, skill].
        # Opponent colours alone are the WEAKEST of these. P(board) is much higher after losing the
        # previous game than after winning, and the skill effect FLIPS sign across it (strong
        # players board even after a WIN, weak players mostly only after a loss). The two
        # decisions also differ: pre-game-3 boards less, with a narrower loss/win gap, because one
        # adjustment already happened. All of this is known at inference, so none of it is leakage.
        self.opp_proj = nn.Sequential(
            nn.Linear(SB_CTX, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.opp_proj[-1].weight)
        nn.init.zeros_(self.opp_proj[-1].bias)
        self.sb_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model)
        )
        self.skill_proj = nn.Sequential(
            nn.Linear(SKILL_FEATS, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.skill_proj[-1].weight)
        nn.init.zeros_(self.skill_proj[-1].bias)
        # *** EVENT (Premier vs Traditional) AS A CONDITIONING INPUT, NOT A FILTER. ***
        # Traditional is best-of-three with sideboarding, so its drafters/builders may value cards
        # differently. Pooling the two blind makes the model learn their average; a flag lets it
        # learn both and be asked for the one we want. SEPARATE zero-init module rather than
        # widening skill_proj -- a changed input dim is a size mismatch, which strict=False does
        # NOT tolerate, so old checkpoints would stop loading.
        self.event_proj = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.event_proj[-1].weight)
        nn.init.zeros_(self.event_proj[-1].bias)
        # *** THE BETWEEN-GAMES REBUILD: THE SAME BUILDER, TOLD WHAT GAME 1 SHOWED. ***
        # Sideboarding is rebuilding the deck from the same pool with the opponent now partly known, so it is this
        # net's own decision under one more conditioning input, not a separate swap head. Added to ctx only when a
        # context is passed: game 1 passes none and computes exactly the net without the module (Java's ABSENT), so
        # the game-1 build can never move when this trains. Zero-init last layer: until trained, a game-2 rebuild
        # is the game-1 deck, so "no change" is where it starts rather than a rule it must learn around. Optional
        # (board=False) because a changed module list is a key mismatch every older checkpoint would fail on.
        # *** THE SIDEBOARD HEAD'S PER-CARD VALUE INPUT. *** The card vector's value column is a per-universe residual,
        # zero for every card outside our own sets, so a head trained on 17lands data can never learn to read it and
        # cuts what humans cut rather than what loses for us. This gives the head a card's standing within its own set
        # -- 17lands GIH WR z in training, our win-when-drawn z when served -- added to the tokens the SIDEBOARD
        # queries score and nowhere else, so no build decision moves. Zero-init: the head starts as it was without it.
        self.sb_wwd = bool(sb_wwd)
        if self.sb_wwd:
            self.sb_wwd_proj = nn.Sequential(nn.Linear(SB_WWD, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            nn.init.zeros_(self.sb_wwd_proj[-1].weight)
            nn.init.zeros_(self.sb_wwd_proj[-1].bias)
        self.land_input = False
        if land_input:
            self.enable_land_input(ctx_dim)
        self.field = False
        if field:
            self.enable_field(ctx_dim)
        self.land_head = False
        if land_head:
            self.enable_land_head(ctx_dim)
        self.mana_feat = False
        if mana_feat:
            self.enable_mana_feat()
        self.fit_feat = False
        if fit_feat:
            self.enable_fit_feat()
        self.board = bool(board)
        if self.board:
            self.board_proj = nn.Sequential(
                nn.Linear(BOARD_CTX, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
            )
            nn.init.zeros_(self.board_proj[-1].weight)
            nn.init.zeros_(self.board_proj[-1].bias)
        self.query_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        # Query for the quantity head (see forward). Same shape as query_head; a separate module
        # so a checkpoint trained without it still loads -- an added tensor is a MISSING key under
        # strict=False, which is forgiven, whereas widening query_head would be a size mismatch,
        # which is not.
        self.qty_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        # *** PRESENCE NEEDS ITS OWN QUERY TOO. ***
        # The first version reused `logits` as the presence logit. `logits` is trained by a SOFTMAX
        # cross-entropy, where only differences between candidates matter; a presence logit is
        # trained by BCE, where the absolute level is the whole point. Sharing one tensor makes
        # those two gradients fight over the same parameter -- which is the exact collision the
        # hurdle exists to remove, reintroduced one level up. Getting this wrong makes the hurdle
        # decode build decks with roughly half the lands a human plays.
        self.pres_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.value_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        # The residual pick scorer on the MAIN logits (the build decision), see add_pick_head. The
        # quantity, presence and sideboard queries keep the pointer alone. Registered last.
        add_pick_head(self, ctx_dim, d_model)

    # -- token construction -------------------------------------------------
    @staticmethod
    def _count_features(counts: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
        # counts,(B,N) copies present; limits,(B,N) copy cap. -> (B,N,COUNT_DIM)
        lim = limits.clamp(min=1.0)
        remaining = (limits - counts).clamp(min=0.0)
        return torch.stack([counts / lim, remaining / lim, (counts > 0).float()], dim=-1)

    def _tokens(self, static: torch.Tensor, counts: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
        # static:(B,N,static_dim). Append dynamic count features, project to d_model.
        return card_tokens(self.card_proj, static, self._count_features(counts, limits), self.static_table)

    def encode_deck(self, static: torch.Tensor, counts: torch.Tensor, limits: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
        return self.set_pool(self._tokens(static, counts, limits), valid)

    def enable_land_input(self, ctx_dim: int | None = None) -> None:
        """Add the land-count input (land_proj), zero-initialised: the net computes exactly what it did until the
        input is trained."""
        if self.land_input:
            return
        if ctx_dim is None:
            ctx_dim = self.query_head[0].in_features
        dev = next(self.parameters()).device if any(True for _ in self.parameters()) else None
        self.land_proj = nn.Sequential(nn.Linear(1, self.d_model), nn.GELU(), nn.Linear(self.d_model, ctx_dim))
        nn.init.zeros_(self.land_proj[-1].weight)
        nn.init.zeros_(self.land_proj[-1].bias)
        if dev is not None:
            self.land_proj.to(dev)
        self.land_input = True

    def enable_mana_feat(self) -> None:
        """Add the mana teacher's per-land input (mana_feat_proj), zero-initialised: the net computes exactly what it
        did until the input is trained. It is added to the CANDIDATE tokens only (the main logits and the pick
        residual), after the pool context is taken -- Java adds it to each slot's token after copying the views out."""
        if self.mana_feat:
            return
        dev = next(self.parameters()).device if any(True for _ in self.parameters()) else None
        self.mana_feat_proj = nn.Sequential(nn.Linear(MANA_FEATS, self.d_model), nn.GELU(),
                                            nn.Linear(self.d_model, self.d_model))
        nn.init.zeros_(self.mana_feat_proj[-1].weight)
        nn.init.zeros_(self.mana_feat_proj[-1].bias)
        if dev is not None:
            self.mana_feat_proj.to(dev)
        self.mana_feat = True

    def enable_fit_feat(self) -> None:
        """Add the spell net's per-card COLOUR FIT input (fit_proj), zero-initialised: the net computes exactly what it
        did until the input is trained. Per pool card: its colour's share of the pool's coloured cards (a gold card: the
        min over its colours, the colour-fit grid's own definition) and a colourless flag. Added to the CANDIDATE tokens
        only, as mana_feat is: whether a card is a deep colour or a splash in THIS pool is a per-card fact the scoring
        reads directly, where otherwise the net would have to rebuild it from its attention over the pool."""
        if self.fit_feat:
            return
        dev = next(self.parameters()).device if any(True for _ in self.parameters()) else None
        self.fit_proj = nn.Sequential(nn.Linear(FIT_FEATS, self.d_model), nn.GELU(), nn.Linear(self.d_model, self.d_model))
        nn.init.zeros_(self.fit_proj[-1].weight)
        nn.init.zeros_(self.fit_proj[-1].bias)
        if dev is not None:
            self.fit_proj.to(dev)
        self.fit_feat = True

    def enable_land_head(self, ctx_dim: int | None = None) -> None:
        """Add the categorical land-count head (land_count_head), read from the same context as the other heads.
        Its last layer starts at zero: every count equally likely until it is trained."""
        if self.land_head:
            return
        if ctx_dim is None:
            ctx_dim = self.query_head[0].in_features
        dev = next(self.parameters()).device
        self.land_count_head = nn.Sequential(nn.Linear(ctx_dim, self.d_model), nn.GELU(),
                                             nn.Linear(self.d_model, LAND_HEAD_MAX - LAND_HEAD_MIN + 1))
        nn.init.zeros_(self.land_count_head[-1].weight)
        nn.init.zeros_(self.land_count_head[-1].bias)
        self.land_count_head.to(dev)
        self.land_head = True

    def enable_field(self, ctx_dim: int | None = None) -> None:
        """Add the expected-FIELD input to the SIDEBOARD query (field_pool, field_proj), zero-initialised: the
        sideboard scores what they did until it is trained. A 15 is built for the decks one expects to face, so the
        sideboard query reads them: each field deck through the shared deck encoder (encode_deck), pooled into one
        vector (encode_field), projected and added to the sideboard context. The main head never reads it -- the
        main fill's behaviour cannot move as a side effect of training the 15."""
        if self.field:
            return
        if ctx_dim is None:
            ctx_dim = self.query_head[0].in_features
        dev = next(self.parameters()).device
        self.field_pool = SetPool(self.d_model, self.set_pool.attn.num_heads)
        self.field_proj = nn.Sequential(nn.Linear(self.d_model, self.d_model), nn.GELU(),
                                        nn.Linear(self.d_model, ctx_dim))
        nn.init.zeros_(self.field_proj[-1].weight)
        nn.init.zeros_(self.field_proj[-1].bias)
        self.field_pool.to(dev)
        self.field_proj.to(dev)
        self.field = True

    def encode_field(self, deck_vecs: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """The field: (B, K, d) deck vectors (encode_deck of each field deck), (B, K) bool present -> (B, d)."""
        return self.field_pool(deck_vecs, present)

    def encode_format(self, format_static: torch.Tensor) -> torch.Tensor:
        """format_static: (B, U, static_dim), every card in the set (unmasked). Count features are
        a fixed neutral placeholder (owned=0, remaining=full, in_deck=0) since format character
        doesn't depend on any particular deck/pool state -- see module docstring."""
        b, u, _ = format_static.shape
        zeros = torch.zeros(b, u, device=format_static.device)
        ones = torch.ones(b, u, device=format_static.device)
        tokens = self.card_proj(torch.cat([format_static, torch.stack([zeros, ones, zeros], dim=-1)], dim=-1))
        valid = torch.ones(b, u, device=format_static.device, dtype=torch.bool)
        return self.format_pool(tokens, valid)

    # -- full forward -------------------------------------------------------
    def forward(
        self,
        deck_static: torch.Tensor, deck_counts: torch.Tensor, deck_limits: torch.Tensor, deck_valid: torch.Tensor,
        pool_static: torch.Tensor, pool_counts: torch.Tensor, pool_limits: torch.Tensor, pool_valid: torch.Tensor,
        cand_legal: torch.Tensor,
        meta_ctx: torch.Tensor | None = None,
        format_static: torch.Tensor | None = None,
        format_ctx: torch.Tensor | None = None,
        skill: torch.Tensor | None = None,
        is_traditional: torch.Tensor | None = None,
        opp_colors: torch.Tensor | None = None,
        return_sideboard: bool = False,
        return_quantity: bool = False,
        board_ctx: torch.Tensor | None = None,
        sb_wwd: torch.Tensor | None = None,
        return_ctx: bool = False,
        land_count: torch.Tensor | None = None,
        field_ctx: torch.Tensor | None = None,
        mana_feats: torch.Tensor | None = None,
        fit_feats: torch.Tensor | None = None,
    ):
        """Returns (policy_logits (B, P), value (B,)); with return_ctx, also the context the heads read (B, ctx_dim).

        Pool tokens double as the candidate set: pool_ctx pools them (shape), and each is scored.
        ``cand_legal`` (B,P) bool masks candidates with remaining-allowed<=0 / not in pool.
        ``meta_ctx`` (B, d_model) precomputed via ``encode_meta`` (zeros if no gauntlet yet).
        ``format_static`` (B, U, static_dim) is the whole set's card pool (zeros format_ctx if
        omitted, for constructed callers with no natural "format").
        ``format_ctx`` (B, d_model) short-circuits ``encode_format``: the format context depends on
        nothing but ``format_static``, so an autoregressive builder recomputes the SAME attention
        pool over the whole set (~250-400 tokens) at every one of its 40 steps. Precomputing it once
        and passing it here is numerically identical and is the single largest saving in the batched
        build path (``mtg_deckbuild.build.build_decks_batched``). Takes precedence over
        ``format_static`` when both are given.
        """
        b = deck_static.shape[0]
        deck_ctx = self.encode_deck(deck_static, deck_counts, deck_limits, deck_valid)  # (B,d)

        pool_tokens = self._tokens(pool_static, pool_counts, pool_limits)               # (B,P,d)
        pool_ctx = self.pool_encoder(pool_tokens, pool_valid)                            # (B,d)

        if not self.use_meta:
            if meta_ctx is not None:
                raise ValueError("this net was built with use_meta=False and has no metagame "
                                 "context; passing one would be silently ignored")
        elif meta_ctx is None:
            meta_ctx = torch.zeros(b, self.d_model, device=deck_static.device)
        if format_ctx is None:
            if format_static is None:
                format_ctx = torch.zeros(b, self.d_model, device=deck_static.device)
            else:
                format_ctx = self.encode_format(format_static)                           # (B,d)
        elif format_ctx.shape[0] == 1 and b > 1:
            format_ctx = format_ctx.expand(b, -1)

        ctx = (torch.cat([deck_ctx, pool_ctx, format_ctx], dim=-1) if not self.use_meta
               else torch.cat([deck_ctx, pool_ctx, meta_ctx, format_ctx], dim=-1))       # (B,3d/4d)
        if skill is not None:
            ctx = ctx + self.skill_proj(skill_features(skill))
        if is_traditional is not None:
            ctx = ctx + self.event_proj(is_traditional.unsqueeze(-1))
        if board_ctx is not None:
            if not self.board:
                raise ValueError("board_ctx passed to a builder without board_proj; it would be silently ignored")
            ctx = ctx + self.board_proj(board_ctx)
        if (land_count is not None) != self.land_input:
            raise ValueError("land_count must be passed exactly when the net has land_proj: a spell net trained with "
                             "the land count and served without it builds for a land count nobody chose")
        if land_count is not None:
            ctx = ctx + self.land_proj(((land_count - LAND_INPUT_CENTRE) / LAND_INPUT_UNIT).unsqueeze(-1))

        query = self.query_head(ctx)                                                    # (B,d)

        # the BUILD query only: the sideboard path never reads the land facts (Java's sideboard() takes none)
        if mana_feats is not None and not self.mana_feat:
            raise ValueError("mana_feats passed to a builder without mana_feat_proj; they would be silently ignored")
        if mana_feats is None and self.mana_feat and not return_sideboard:
            raise ValueError("mana_feats must be passed when the net has mana_feat_proj: a mana net trained with the "
                             "teacher's land facts and served without them scores every land blind")
        cand_tokens = pool_tokens if mana_feats is None else pool_tokens + self.mana_feat_proj(mana_feats)
        if (fit_feats is not None) != self.fit_feat and not return_sideboard:
            raise ValueError("fit_feats must be passed exactly when the net has fit_proj: a spell net trained with the "
                             "colour fit and served without it scores every card as if its colour fit were unknown")
        if fit_feats is not None:
            cand_tokens = cand_tokens + self.fit_proj(fit_feats)
        # pointer scoring: scaled dot of query against each candidate token key. O(pool).
        logits = torch.einsum("bd,bpd->bp", query, cand_tokens) / (self.d_model ** 0.5)  # (B,P)
        if bool(self.pick_on):
            logits = logits + pick_residual(self, ctx, cand_tokens)
        logits = logits.masked_fill(~cand_legal, float("-inf"))

        # *** SPLIT HEAD: (presence, quantity) -- FOR ONE-SHOT (--prefix-dist zero) TRAINING. ***
        # In one-shot the target is the WHOLE deck's counts, so a single per-card score has to
        # answer two different questions at once: "is this card in the deck at all" (colour and
        # quality -- read off the pool) and "how many copies" (nearly pure card identity: basics
        # ~8, a drafted 2-of ~2, everything else 1). The play net's deck head had exactly this
        # collision and splitting it paid off substantially there.
        # It matters for SELECTION, not just counts: humans play each copy of a card they drafted
        # twice more often than a singleton, and more often still at four copies. A head that cannot represent "play my second Shock rather
        # than a marginal singleton" cannot express that preference at all.
        # A SEPARATE query against the same pool tokens, not a widened output: the AR path
        # (prefix_dist != zero) already carries quantity in its target and must stay bit-identical,
        # so this is only consulted when the caller asks for it.
        qty = pres = None
        if return_quantity:
            q_qty = self.qty_head(ctx)                                                  # (B,d)
            qty = torch.einsum("bd,bpd->bp", q_qty, pool_tokens) / (self.d_model ** 0.5)
            q_pres = self.pres_head(ctx)                                                # (B,d)
            pres = torch.einsum("bd,bpd->bp", q_pres, pool_tokens) / (self.d_model ** 0.5)

        value = self.value_head(ctx.detach() if self.value_detach else ctx).squeeze(-1)  # (B,)
        if return_ctx:
            if return_quantity or return_sideboard:
                raise ValueError("return_ctx is only defined for the plain (logits, value) call")
            return logits, value, ctx
        if return_quantity and not return_sideboard:
            return logits, value, qty, pres
        if return_sideboard:
            # Two queries against the SAME pool tokens as the main head, so "bring in" and "take
            # out" are scored in the card representation the builder already understands.
            # Opponent colours condition the SIDEBOARD path ONLY. The main head builds the
            # GAME-1 deck, where no opponent is known -- letting opp_colors leak into it would
            # train the builder to use information it will not have at build time.
            sb_ctx = ctx if opp_colors is None else ctx + self.opp_proj(opp_colors)
            if self.field != (field_ctx is not None):
                raise ValueError("field_ctx must be passed exactly when the net reads the field: a sideboard query "
                                 "trained on a field and served without one scores for no field at all")
            if field_ctx is not None:
                sb_ctx = sb_ctx + self.field_proj(field_ctx)
            q = self.sb_head(sb_ctx)                                                    # (B,2d)
            q_in, q_out = q[:, :self.d_model], q[:, self.d_model:]
            if self.sb_wwd != (sb_wwd is not None):
                raise ValueError("sb_wwd must be passed exactly when the net has sb_wwd_proj: a head trained with it "
                                 "and served without it scores every card as if its value were unknown")
            sb_tok = pool_tokens if sb_wwd is None else pool_tokens + self.sb_wwd_proj(sb_wwd)
            sb_in = torch.einsum("bd,bpd->bp", q_in, sb_tok) / (self.d_model ** 0.5)
            sb_out = torch.einsum("bd,bpd->bp", q_out, sb_tok) / (self.d_model ** 0.5)
            return (logits, value, sb_in, sb_out, qty, pres) if return_quantity else (logits, value, sb_in, sb_out)
        return logits, value

    def encode_meta(self, decks_static, decks_counts, decks_limits, decks_valid, decks_present):
        """Encode a gauntlet: (B, K, N, ...) -> (B, d_model). Each of the K decks is run through the
        shared deck encoder, then meta-pooled. ``decks_present`` (B,K) bool masks empty deck slots."""
        b, k, n, sd = decks_static.shape
        flat = lambda x: x.reshape(b * k, *x.shape[2:])
        deck_vecs = self.encode_deck(flat(decks_static), flat(decks_counts),
                                     flat(decks_limits), flat(decks_valid)).reshape(b, k, self.d_model)
        return self.meta_pool(deck_vecs, decks_present)


def load_compatible_state_dict(net: nn.Module, state_dict: dict) -> list[str]:
    """Copy over only the checkpoint tensors whose shape still matches (in place); leaves
    anything missing or shape-mismatched at its current (random) init instead of raising. Needed
    because architecture growth (e.g. adding format_pool / widening query_head and value_head's
    ctx_dim for the format context) makes a plain strict load_state_dict fail entirely on an
    older checkpoint, discarding weights that are still perfectly valid (card_proj, set_pool,
    pool_encoder, deck_pool, pack_pool, meta_pool are all unchanged shape across that change).
    Returns the list of skipped keys, for the caller to report."""
    own = net.state_dict()
    skipped = []
    for k, v in state_dict.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v
        else:
            skipped.append(k)
    net.load_state_dict(own)
    return skipped
