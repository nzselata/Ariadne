"""Dedicated draft-pick network -- separate from DeckBuilderNet (constructed / post-draft
deckbuilding), because the two tasks differ in ways that matter more than their surface
similarity suggests:

  - Drafting has access to effectively UNLIMITED basic lands (you add however many you need at
    deckbuilding time, for free) -- a draft-time net has no reason to reason about mana-base
    bookkeeping at all, whereas a deckbuilding net must (a fixed land count is part of what makes
    a 40-card deck legal/functional). Basic lands are excluded from the candidate pool
    STRUCTURALLY here (see filter_lands), not learned-to-avoid via a penalty -- a guaranteed
    property of the pipeline rather than something contingent on training-data coverage.
  - Drafting picks ONE card per step from a small, SHRINKING pack with no fixed "will this be in
    my deck" requirement (speculative, signal-reading, keep options open early) -- a fundamentally
    sequential, incomplete-information task. Deckbuilding (constructed OR post-draft) instead
    starts from a KNOWN, FIXED pool and must select a coherent subset (~half the drafted pool's
    spells, plus free lands) against a hard size constraint -- much closer to constructed
    deckbuilding than to drafting itself.
  - Drafting has no metagame-awareness signal (you don't know the field yet) -- so unlike
    DeckBuilderNet's three-context design (deck/pool/meta), this net only needs two: the
    drafted-so-far pool, and the current pack.

A third context, ``format``, is attention-pooled over the WHOLE set's card pool (every card in
the format, not just what's been drafted or is in the current pack) -- "what does this format look
like overall" (e.g. "green is weak here," "removal is scarce"), which mean-pooling would wash out
by construction (a handful of strong red cards would just average against a sea of filler) but
attention pooling can preserve, since the pooling query can learn to weight distinctive tokens over
typical ones. It's the same fixed card set for every example within one set (M11 always has the
same 229 cards) and only varies ACROSS sets, unlike deck/pack which vary every pick.

Architecture otherwise reuses the same proven building block (SetPool attention pooling +
pointer-scoring over variable-size candidates from net.py), since that mechanism -- not the
meta-context branch -- is what makes one set of weights work at any pack/pool size.
"""
from __future__ import annotations

import functools

import torch
import torch.nn as nn

from mtg_deckbuild.net import (COUNT_DIM, PICK_HEAD_PREFIXES, SetPool, add_pick_head, card_tokens, CapsGpu,  # noqa: F401
                               pad_optim_state, pick_residual)

BASIC_LAND_NAMES = frozenset({"plains", "island", "swamp", "mountain", "forest"})


def filter_lands(card_names: list[str]) -> list[str]:
    """Non-land entries only. Basic lands are never real draft decisions -- a drafter always
    gets as many as needed later, for free -- so they're excluded from scoring entirely rather
    than left as a candidate the net has to learn to deprioritize."""
    return [n for n in card_names if n.lower() not in BASIC_LAND_NAMES]


SKILL_FEATS = 4
# Ladder rank as its own conditioning input: 7 one-hot slots for RANK_CODES
# ('', bronze, silver, gold, platinum, diamond, mythic). BLANK IS ITS OWN CATEGORY, not an
# imputed zero -- a large share of the pick corpus has no rank because Traditional Draft does not record
# one, so folding it into "worst" would mislabel a quarter of the data as bronze.
RANK_FEATS = 7
# Longest pick sequence the positional table covers. A draft is 3 packs of 13-15, so 45 is the
# real maximum and 48 leaves headroom; anything beyond is clamped rather than dropped, because
# silently truncating a pool would be a worse failure than reusing the last position.
MAX_SEQ = 48


def rank_features(rank: torch.Tensor) -> torch.Tensor:
    """(B,) integer rank code -> (B, RANK_FEATS) one-hot.

    One-hot rather than a scalar because rank is ORDINAL BUT NOT LINEAR in skill, and because the
    blank slot has to be expressible as "unknown" rather than as a point on the scale. Note rank is
    a WEAK skill proxy here -- measured ~orthogonal to outcome, unlike the win-rate bucket -- so this
    is an ADDITIONAL channel beside skill_proj (which carries
    the bucket), not a replacement for it. Its value, if any, is whatever ladder position encodes
    that win rate does not.
    """
    idx = rank.long().clamp_(0, RANK_FEATS - 1)
    return torch.nn.functional.one_hot(idx, RANK_FEATS).to(torch.float32)


def skill_features(skill: torch.Tensor) -> torch.Tensor:
    """(B,) player skill in [0,1] -> (B, SKILL_FEATS).

    A bare scalar through one Linear can only express a monotone shift. These basis functions let
    the effect bend (strong and weak players differ in KIND, not just degree -- e.g. weak players
    over-take rares while strong players cut on-colour late). Centred at 0.5 so the population mean
    (just above 0.5) sits near zero and the conditioning starts close to its no-op point.
    """
    c = skill - 0.5
    return torch.stack([c, 4.0 * c * c, torch.sin(6.2832 * skill), torch.cos(6.2832 * skill)], dim=-1)


POS_FEATS = 6

# *** SYNERGY WITH THE POOL, AS ONE NUMBER PER CANDIDATE. ***
# The drafter prices a card by itself: its pool reaches the pointer only through the pooled context, and the pair values
# measured in our own games (tools/pair_values) say a common is worth more beside particular cards already taken --
# which the per-card wwd it was taught cannot express. The number is computed by the actor (NetDrafter's synergy
# table) and recorded in the draft corpus (cand_syn), so the trainer reads what the actor saw instead of rebuilding it.
# Added to the candidate's token through its own module, zero-init and registered after the pick head (add_syn_proj),
# so a net without it loads, trains and scores exactly as before, and the weight is learned from zero.
SYN_FEATS = 1
SYN_SEED = 20261207
# The curve inputs (NetDrafter's DraftCastability, recorded as cand_cast): per candidate, in pp, (1) how much more or less
# of its value it casts in time in the pool's projected curve than in our usual decks, (2) how much it changes the
# deck's empty-turn cost. Their own module, zero-init and registered after syn_proj (add_cast_proj), as the synergy input.
CAST_FEATS = 2
CAST_SEED = 20261208
# The play input (NetDrafter's DraftPlayRate): per candidate, the chance it makes this seat's deck -- its on-colour play
# rate times the colour-fit and pick-phase lift for a card outside the pool's two protected colours. Its own module,
# zero-init and registered last (add_play_proj), as the synergy and curve inputs.
PLAY_FEATS = 1
PLAY_SEED = 20261209
# The timing inputs (NetDrafter's DraftLateness, from each card's ATA and ALSA in our own pods): per candidate, the pick
# within the pack minus its ATA and minus its ALSA (cand_late_ata/alsa); per passed card, the latest pick within a pack
# at which this seat saw it, minus the same two (seen_late_ata/alsa). 0 is on time, positive is later than usual: the
# open-colour signal. The candidate form joins its token after the play input (add_lateness_proj); the passed form joins
# each seen token before the seen pool (add_seen_timing_proj). Each zero-init and registered last, in that order.
LATENESS_FEATS = 2
LATENESS_SEED = 20261210
SEEN_TIMING_FEATS = 2
SEEN_TIMING_SEED = 20261211

# *** POOL COLOUR CONCENTRATION, AS EXPLICIT FEATURES. ***
# The pool reaches the net only through `deck_pool` attention -- a learned weighted average. A MEAN
# is recoverable from that; "top-2 colour share" is a sort-and-ratio, and asking the net to
# reconstruct it from a permutation-invariant pooled vector is the same ask pos_proj's note already
# refuses to make for two free integers. Pool top-2 share fell monotonically over many generations
# of self-play from the warm start while the policy
# COULD express colour fit the whole time (logits = query(ctx) . card_token is bilinear). So this is
# not about representability -- it is about not making it reconstruct what we can hand it exactly.
#
# Read straight off the card matrix's pip columns, so basics contribute nothing (they have no mana
# cost, hence no pips) -- which also sidesteps card_colours()' basics-are-black parse bug.
#
# *** THE PIP COLUMNS ARE THE NET'S OWN, NOT A CONSTANT. *** Their index depends on the width of the
# script block in front of them, which changes whenever the card representation does. A hard-coded
# offset went on reading five unrelated script columns after the block grew, with no error: Python and
# Java shared the same wrong constant. So the net carries them (DraftNet.pip_cols, exported to Java),
# they are stamped from the matrix's column labels and checked against real cards' colours
# (tools/stamp_pip_columns.py), and a column port carries them with every other column
# (tools/remap_checkpoint.py). A net without them refuses to run.
POOL_FEATS = 8                        # 5 colour shares + top-2 share + n_colours/5 + size/45


def pool_features(deck_static, deck_counts, deck_valid=None, pip_cols=None):
    """(B,N,static) x (B,N) -> (B, POOL_FEATS). Colour mass of the POOL, by pip presence.

    ``pip_cols`` (5,) long: the static columns holding the W, U, B, R, G pips."""
    import torch as _t
    if pip_cols is None or bool((pip_cols < 0).any()):
        raise ValueError("this drafter carries no pip columns: stamp them with tools/stamp_pip_columns.py")
    has = (deck_static.index_select(-1, pip_cols.to(deck_static.device)) > 0).to(deck_counts.dtype)  # (B,N,5)
    cnt = deck_counts.clamp(min=0)
    if deck_valid is not None:
        cnt = cnt * deck_valid.to(cnt.dtype)
    mass = _t.einsum("bn,bnc->bc", cnt, has)                                  # (B,5)
    tot = mass.sum(dim=-1, keepdim=True)
    share = mass / tot.clamp(min=1.0)
    top2 = share.topk(2, dim=-1).values.sum(dim=-1, keepdim=True)
    ncol = (share >= 0.15).to(share.dtype).sum(dim=-1, keepdim=True) / 5.0
    size = (tot / 45.0).clamp(max=2.0)
    return _t.cat([share, top2, ncol, size], dim=-1)


def position_features(pick_index: torch.Tensor, cand_legal: torch.Tensor,
                      picks_per_pack: torch.Tensor | None = None) -> torch.Tensor:
    """(B,) pick_index (0 = P1P1) + the legality mask -> (B, POS_FEATS).

    Two DIFFERENT clocks, and conflating them is the trap. `pick_index` counts picks made across
    the whole draft (0..44) -- how committed the pool is. Pack size counts cards left in THIS pack
    -- how constrained this decision is. They move together within a pack and reset against each
    other at each pack boundary, so a model given only one cannot tell "pack 2, pick 1" (open, but
    already committed) from "pack 1, pick 1" (open and uncommitted).

    Pack size is read from cand_legal rather than passed separately: it is exactly the number of
    legal candidates, so deriving it here keeps the two from ever disagreeing. NOTE this counts
    LAND-FILTERED options -- filter_lands has already removed basics -- so it is "real choices
    left", which is the quantity that matters, not the raw pack size.

    Normalised to ~[0,1] and centred, so the conditioning starts near its no-op point (matching
    skill_features' rationale). The trailing sin/cos are a smooth NON-LINEAR basis over the
    within-pack position, so the effect can bend rather than only shift -- the same reason
    skill_features carries more than a bare scalar.

    HALF a cycle (pi*within), not a full one. At 2*pi the basis is periodic over exactly the span
    `within` covers, so within=0 and within=1 map to the identical (0, 1) -- collapsing P1P1 and
    the last pick of the pack, which are the two most different decisions in it. The reset at a
    pack boundary is already carried by `within` itself dropping 1 -> 0; it needs no periodic term.
    """
    # *** PACK SIZE IS PER-SET AND MUST BE PASSED. ***
    # A hard-coded 15 is wrong on most sets: the 17lands stores hold 13-, 14-
    # and 15-card packs (39/42/45 picks per draft), so a fixed 15 puts the pack BOUNDARY in the
    # wrong place for most sets -- `within` never reaches 1, and pack_no rolls over late,
    # mislabelling pack-2 picks as pack-1. On a 13-card set the strength spread in a pack resets
    # at pick 13 and 26, not 15 and 30.
    # Falls back to 15 only when the caller supplies nothing, which keeps old call sites working
    # rather than silently dividing by zero.
    ppp = (torch.full_like(pick_index, 15.0) if picks_per_pack is None
           else picks_per_pack.to(pick_index.dtype)).clamp(min=1.0)
    n_legal = cand_legal.sum(dim=-1).to(pick_index.dtype).clamp(min=1.0)
    p_draft = pick_index / (3.0 * ppp - 1.0).clamp(min=1.0)   # 0..1 across the whole draft
    within = (pick_index % ppp) / (ppp - 1.0).clamp(min=1.0)  # 0..1 within the pack
    pack_no = torch.floor(pick_index / ppp) / 2.0             # 0, 0.5, 1 for packs 1-3
    return torch.stack([
        p_draft - 0.5,
        within - 0.5,
        pack_no - 0.5,
        n_legal / 15.0 - 0.5,                         # real choices left, land-filtered
        torch.sin(3.1416 * within),                   # half cycle: monotone across the pack
        torch.cos(3.1416 * within),
    ], dim=-1)


LEVERAGE_EXPONENT = 0.52


def positional_leverage(pick_index: torch.Tensor,
                        picks_per_pack: torch.Tensor | None = None) -> torch.Tensor:
    """(B,) how much this pick could MATTER, from position alone. In (0, 1].

    *** WHY POSITION AND NOT THE VALUE HEAD. *** Leverage was first built as the spread of the
    value head over each candidate's resulting pool. That needs a value head that can tell draft
    states apart, and this one cannot: R^2 ~0 against `ret`, i.e. it predicts the mean. A draft's
    win rate is a handful of games of a mostly-skill-driven outcome shared across 45 picks, and the
    recorded ceiling for deck-level signal is a few percent of variance -- so that is close to the limit,
    not a training failure.

    Position needs no model. On six 17lands sets (BLB/KTK/DMU/LTR/NEO/WOE, packs of 13-15), the
    mean spread of card strength across a pack falls several-fold from first pick to last and
    resets each pack. Normalised by each set's own first-pick value the six curves nearly coincide,
    so ONE curve fits all of them:

        leverage(w) = (1 - w) ** 0.52        w = within-pack fraction, 0 = first pick

    fitted by least squares on those six.

    This is the version that TRANSFERS. Per-pick strength spread is strictly more informative
    (it separates "a bomb and 12 duds" from "12 interchangeable commons") but needs card-strength
    values, and 17lands covers only a small share of M11-M15 cards -- so it cannot be used on the corpus
    the agent actually drafts.
    """
    ppp = (torch.full_like(pick_index, 15.0) if picks_per_pack is None
           else picks_per_pack.to(pick_index.dtype)).clamp(min=2.0)
    w = (pick_index % ppp) / (ppp - 1.0)
    return (1.0 - w).clamp(min=1e-3) ** LEVERAGE_EXPONENT


def add_syn_proj(m: nn.Module, d_model: int) -> None:
    """Register the synergy input on `m`, AFTER the pick head (net.LATE_PREFIXES). Built under its own seed so constructing
    a net draws nothing more from the global stream; its last layer is zero-init, so the term is exactly 0 until trained."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SYN_SEED)
        m.syn_proj = nn.Sequential(nn.Linear(SYN_FEATS, d_model), nn.GELU(), nn.Linear(d_model, d_model))
    nn.init.zeros_(m.syn_proj[-1].weight)
    nn.init.zeros_(m.syn_proj[-1].bias)
    m._register_load_state_dict_pre_hook(_fill_absent_syn_proj, with_module=True)


def add_cast_proj(m: nn.Module, d_model: int) -> None:
    """Register the curve inputs on `m`, after syn_proj (net.LATE_PREFIXES), as add_syn_proj does: its own seed, last layer
    zero-init, and a checkpoint without it filled from the module's init."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CAST_SEED)
        m.cast_proj = nn.Sequential(nn.Linear(CAST_FEATS, d_model), nn.GELU(), nn.Linear(d_model, d_model))
    nn.init.zeros_(m.cast_proj[-1].weight)
    nn.init.zeros_(m.cast_proj[-1].bias)
    m._register_load_state_dict_pre_hook(_fill_absent_cast_proj, with_module=True)


def add_play_proj(m: nn.Module, d_model: int) -> None:
    """Register the play input on `m`, after cast_proj (net.LATE_PREFIXES), as add_syn_proj does."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(PLAY_SEED)
        m.play_proj = nn.Sequential(nn.Linear(PLAY_FEATS, d_model), nn.GELU(), nn.Linear(d_model, d_model))
    nn.init.zeros_(m.play_proj[-1].weight)
    nn.init.zeros_(m.play_proj[-1].bias)
    m._register_load_state_dict_pre_hook(_fill_absent_play_proj, with_module=True)


def _add_late_input(m: nn.Module, name: str, feats: int, seed: int, d_model: int) -> None:
    """Register a zero-init input MLP `name` (feats -> d -> d) on `m` as add_syn_proj does: its own seed, its last layer at
    zero, and a checkpoint without it filled from the module's init."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        setattr(m, name, nn.Sequential(nn.Linear(feats, d_model), nn.GELU(), nn.Linear(d_model, d_model)))
    nn.init.zeros_(getattr(m, name)[-1].weight)
    nn.init.zeros_(getattr(m, name)[-1].bias)
    # a partial of a module-level function, so a pickled or deep-copied net carries the hook
    m._register_load_state_dict_pre_hook(functools.partial(_fill_absent_named, name), with_module=True)


def _fill_absent_named(name: str, m: nn.Module, state_dict, prefix, *args, **kwargs) -> None:
    """_fill_absent_syn_proj for the module `name`."""
    own = {n: p for n, p in m.named_parameters() if n.startswith(name + ".")}
    if any(prefix + n in state_dict for n in own):
        return
    for n, p in own.items():
        state_dict[prefix + n] = p.detach().clone()


def add_lateness_proj(m: nn.Module, d_model: int) -> None:
    """Register the candidate lateness input on `m`, after play_proj (net.LATE_PREFIXES)."""
    _add_late_input(m, "lateness_proj", LATENESS_FEATS, LATENESS_SEED, d_model)


def add_seen_timing_proj(m: nn.Module, d_model: int) -> None:
    """Register the passed cards' timing input on `m`, after lateness_proj (net.LATE_PREFIXES)."""
    _add_late_input(m, "seen_timing_proj", SEEN_TIMING_FEATS, SEEN_TIMING_SEED, d_model)


def _fill_absent_play_proj(m: nn.Module, state_dict, prefix, *args, **kwargs) -> None:
    """_fill_absent_syn_proj for play_proj."""
    own = {n: p for n, p in m.named_parameters() if n.startswith("play_proj.")}
    if any(prefix + n in state_dict for n in own):
        return
    for n, p in own.items():
        state_dict[prefix + n] = p.detach().clone()


def _fill_absent_cast_proj(m: nn.Module, state_dict, prefix, *args, **kwargs) -> None:
    """_fill_absent_syn_proj for cast_proj."""
    own = {n: p for n, p in m.named_parameters() if n.startswith("cast_proj.")}
    if any(prefix + n in state_dict for n in own):
        return
    for n, p in own.items():
        state_dict[prefix + n] = p.detach().clone()


def _fill_absent_syn_proj(m: nn.Module, state_dict, prefix, *args, **kwargs) -> None:
    """A checkpoint written before the synergy input carries none of its tensors: fill them from the module's own init, so
    a strict load succeeds and computes the function that checkpoint was trained as. One carrying SOME of them is not an
    older checkpoint, and is left for the strict load to refuse."""
    own = {n: p for n, p in m.named_parameters() if n.startswith("syn_proj.")}
    if any(prefix + n in state_dict for n in own):
        return
    for n, p in own.items():
        state_dict[prefix + n] = p.detach().clone()


class DraftNet(CapsGpu, nn.Module):
    # card_tokens' per-card static table; a trainer's --no-static-table sets it off (the dense first layer)
    static_table = True
    # the value head reads the trunk's context DETACHED: its loss trains the head alone and cannot pull the trunk (and
    # so the policy). Set by the trainer (train_draft_rnad --value-head-weight); the forward's values are unchanged.
    value_detach = False

    def __init__(self, static_dim: int, d_model: int = 256, n_heads: int = 4, pip_cols=None) -> None:
        super().__init__()
        self.d_model = d_model
        # the static columns holding the W, U, B, R, G pips (see pool_features); -1 = not stamped. A buffer, so it is
        # saved, loaded and exported with the weights.
        self.register_buffer("pip_cols", torch.as_tensor(
            list(pip_cols) if pip_cols is not None else [-1] * 5, dtype=torch.long))
        self.card_proj = nn.Sequential(
            nn.Linear(static_dim + COUNT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.deck_pool = SetPool(d_model, n_heads)   # drafted-so-far -> one context vector
        self.pack_pool = SetPool(d_model, n_heads)   # current pack's shape -> one context vector
        self.format_pool = SetPool(d_model, n_heads) # whole-set card pool -> one context vector

        ctx_dim = 3 * d_model
        # *** SKILL CONDITIONING, ADDED TO ctx RATHER THAN CONCATENATED. ***
        # Concatenating would change ctx_dim and invalidate every existing checkpoint. Adding a
        # (B, 3d) offset keeps all shapes, and the final layer is ZERO-INITIALISED so an untrained
        # or absent skill path is an exact no-op -- old checkpoints load via
        # load_compatible_state_dict, skip this module, and behave identically.
        #
        # Why condition instead of filtering the data: weak players' picks are not noise, they are
        # a systematically different policy. Filtering discards most of the corpus to remove a
        # small bias; conditioning keeps it and models the bias, then samples at the top skill.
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
        # *** POSITION IN THE DRAFT, AS ITS OWN ZERO-INIT MODULE. ***
        # The store has carried `pick_index` all along (for the chance-baseline readout) and the
        # net never saw it. Both signals are technically RECOVERABLE from what it already gets --
        # pack size from cand_legal.sum(), picks-so-far from the pool count -- but only by learning
        # to count out of permutation-invariant pooled representations, which is a lot to ask for
        # two integers that are free. They matter because the decision CHANGES with position: P1P1
        # is a raw-power pick with no commitments, while a late pack-3 pick is nearly forced and
        # heavily colour-constrained.
        # Separate module, zero-init, for the reason event_proj is separate: widening an existing
        # Linear is a size mismatch that strict=False does NOT forgive, so old checkpoints would
        # stop loading. Zero-init makes a fresh net bit-identical to one without this, so an on/off
        # A/B is a real control rather than an init difference.
        self.pos_proj = nn.Sequential(
            nn.Linear(POS_FEATS, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.pos_proj[-1].weight)
        nn.init.zeros_(self.pos_proj[-1].bias)
        # Separate zero-init module for the reason every other conditioning input is separate:
        # widening an existing Linear is a size mismatch strict=False does NOT forgive. Zero-init
        # makes a fresh net bit-identical to one without it, so on/off is a real control.
        self.pool_proj = nn.Sequential(
            nn.Linear(POOL_FEATS, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.pool_proj[-1].weight)
        nn.init.zeros_(self.pool_proj[-1].bias)
        # *** LADDER RANK, SEPARATE ZERO-INIT MODULE (same reasoning as event_proj/pos_proj). ***
        # The corpus was gated at min_rank=platinum, which discarded about half of all picks -- half of
        # that being blank-rank Traditional data the gate cannot even see. This module is what makes
        # keeping them coherent: condition on rank and model the bias, rather than filter it out,
        # which is the argument skill_proj's own note already makes.
        self.rank_proj = nn.Sequential(
            nn.Linear(RANK_FEATS, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.rank_proj[-1].weight)
        nn.init.zeros_(self.rank_proj[-1].bias)
        # *** SIGNAL READING: WHAT WE PASSED, NOT JUST WHAT WE TOOK. ***
        # The single largest structural gap against the public 17lands models. Puder runs a
        # dedicated pack-contents transformer for exactly this and DraftEncoder tracks pack cards
        # separately from draft state; we fed only the CURRENT pack plus an order-less bag of our
        # own picks, so nothing in the net could represent "red keeps wheeling, red is open".
        # Reading an open lane is also what turns individually-strong picks into a coherent
        # two-colour pool -- the failure a decode check surfaced as a drop in top-2 pip share.
        # Pooled like the deck and ADDED zero-init, so it is a real on/off control.
        self.seen_pool = SetPool(d_model, n_heads)
        self.seen_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.seen_proj[-1].weight)
        nn.init.zeros_(self.seen_proj[-1].bias)
        # *** POOL ORDER, AS A PER-CARD BIAS RATHER THAN A SEQUENCE MODEL. ***
        # Both comparators run a transformer over the pick SEQUENCE (DraftEncoder: 5 layers,
        # rotary); `deck_counts` is a bag and throws order away. A full rewrite would change
        # card_proj's input width, which strict=False does NOT forgive -- every existing checkpoint
        # would silently load with a random card projection. A separate zero-init bias on the deck
        # tokens carries recency at no compatibility cost. Weaker than attention over the sequence;
        # the point is to find out whether order is worth the rewrite.
        self.recency_proj = nn.Sequential(
            nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        nn.init.zeros_(self.recency_proj[-1].weight)
        nn.init.zeros_(self.recency_proj[-1].bias)
        # *** RANK AS FiLM ON THE CARD TOKENS, NOT ONLY AS A CONTEXT OFFSET. ***
        # rank_proj above shifts the pooled context, which cannot change how an INDIVIDUAL card is
        # valued -- and "a strong player rates this card differently" is precisely the effect.
        # DraftEncoder conditions every card embedding on rank via FiLM. gamma/beta are zero-init,
        # so the modulation starts at (1+0)*x + 0 = x, an exact identity.
        self.rank_film = nn.Sequential(
            nn.Linear(RANK_FEATS, d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model)
        )
        nn.init.zeros_(self.rank_film[-1].weight)
        nn.init.zeros_(self.rank_film[-1].bias)
        # *** THE POOL AS A SEQUENCE, WHICH IS THE ARCHITECTURAL GAP ITSELF. ***
        # `deck_pool` is a SetPool over an order-less count vector: permutation-invariant by
        # construction, so "I took a bomb P1P1 then moved into its colours" and "I splashed it
        # late" are the same input. Puder runs causal multi-head attention over the pick sequence;
        # DraftEncoder a 5-layer encoder with rotary positions. `recency_proj` above was a per-card
        # scalar standing in for this -- enough to price the rewrite, not to be it.
        #
        # Bidirectional, not causal: we encode a COMPLETED prefix to condition ONE next pick, so
        # there is no next-token objective to leak and every earlier pick may legitimately attend
        # to every other. Causal masking would only withhold information we already hold.
        # Contributes through a zero-init projection like every other input here, so a fresh net is
        # bit-identical without it and --no-sequence is a real control.
        self.seq_pos = nn.Embedding(MAX_SEQ, d_model)
        nn.init.zeros_(self.seq_pos.weight)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=0.0, batch_first=True, norm_first=True, activation="gelu",
        )
        self.seq_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.seq_pool = SetPool(d_model, n_heads)
        self.seq_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, ctx_dim)
        )
        nn.init.zeros_(self.seq_proj[-1].weight)
        nn.init.zeros_(self.seq_proj[-1].bias)
        self.query_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.value_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        # The residual pick scorer g([t_a; P(ctx); t_a * P(ctx)]) beside the pointer, shared with the builders:
        # see mtg_deckbuild.net.add_pick_head for why it is zero-init, switched by `pick_on`, and registered last.
        add_pick_head(self, ctx_dim, d_model)
        add_syn_proj(self, d_model)
        add_cast_proj(self, d_model)
        add_play_proj(self, d_model)
        add_lateness_proj(self, d_model)
        add_seen_timing_proj(self, d_model)

    @staticmethod
    def _count_features(counts: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
        lim = limits.clamp(min=1.0)
        remaining = (limits - counts).clamp(min=0.0)
        return torch.stack([counts / lim, remaining / lim, (counts > 0).float()], dim=-1)

    def _tokens(self, static: torch.Tensor, counts: torch.Tensor, limits: torch.Tensor,
                rank: torch.Tensor | None = None,
                recency: torch.Tensor | None = None) -> torch.Tensor:
        t = card_tokens(self.card_proj, static, self._count_features(counts, limits), self.static_table)
        if recency is not None:
            # (B, N, 2): when the card was taken, and whether it was taken at all. The second
            # channel matters because 0 is a legitimate recency (pick 1) and also the fill value
            # for every universe slot the pool does not contain.
            t = t + self.recency_proj(recency)
        if rank is not None:
            g, b = self.rank_film(rank_features(rank)).chunk(2, dim=-1)
            t = t * (1.0 + g).unsqueeze(-2) + b.unsqueeze(-2)
        return t

    def encode_deck(self, static: torch.Tensor, counts: torch.Tensor, limits: torch.Tensor,
                    valid: torch.Tensor, rank: torch.Tensor | None = None,
                    recency: torch.Tensor | None = None) -> torch.Tensor:
        return self.deck_pool(self._tokens(static, counts, limits, rank, recency), valid)

    def encode_sequence(self, seq_static: torch.Tensor, seq_valid: torch.Tensor | None = None,
                        rank: torch.Tensor | None = None) -> torch.Tensor:
        """(B, T, static_dim) picks IN ORDER -> one context vector.

        Count features are neutral here (owned=1 of a 1-copy limit): a sequence entry is one
        physical card that was taken, so the copy arithmetic the deck encoder does is already
        expressed by the same card appearing twice in the sequence.
        """
        b, t, _ = seq_static.shape
        ones = torch.ones(b, t, device=seq_static.device)
        tok = self._tokens(seq_static, ones, ones, rank=rank)
        pos = self.seq_pos(torch.arange(t, device=seq_static.device).clamp(max=MAX_SEQ - 1))
        tok = tok + pos.unsqueeze(0)
        if seq_valid is None:
            seq_valid = torch.ones(b, t, dtype=torch.bool, device=seq_static.device)
        # A row with NO valid entry (pick 1, empty pool) would make the attention softmax all-mask
        # and return NaN. Encode it and let seq_pool's mask zero it instead.
        pad = ~seq_valid
        pad = torch.where(pad.all(dim=1, keepdim=True), torch.zeros_like(pad), pad)
        tok = self.seq_encoder(tok, src_key_padding_mask=pad)
        return self.seq_pool(tok, seq_valid)

    def encode_seen(self, static: torch.Tensor, counts: torch.Tensor, limits: torch.Tensor,
                    valid: torch.Tensor, timing: torch.Tensor | None = None) -> torch.Tensor:
        """Cards SEEN in earlier packs and not taken -- the passed-cards signal.

        Same token construction as the deck, its own pooling: "what I own" and "what I let go"
        are different questions about the same card, and sharing a pool would force one set of
        attention weights to answer both.
        """
        t = self._tokens(static, counts, limits)
        if timing is not None:
            # (B, U, SEEN_TIMING_FEATS): when this seat last saw each card against its usual pick; absent skips the module
            t = t + self.seen_timing_proj(timing.to(t.dtype))
        return self.seen_pool(t, valid)

    def encode_format(self, format_static: torch.Tensor) -> torch.Tensor:
        """format_static: (B, U, static_dim), every card in the set (unmasked -- every slot is a
        real card, unlike deck/pack which mask absent/padding slots). Count features are a fixed
        neutral placeholder (owned=0, remaining=full, in_deck=0): format character doesn't depend
        on any particular deck/pool state, only on which cards exist and their static features."""
        b, u, _ = format_static.shape
        zeros = torch.zeros(b, u, device=format_static.device)
        ones = torch.ones(b, u, device=format_static.device)
        tokens = self.card_proj(torch.cat([format_static, torch.stack([zeros, ones, zeros], dim=-1)], dim=-1))
        valid = torch.ones(b, u, device=format_static.device, dtype=torch.bool)
        return self.format_pool(tokens, valid)

    @torch.no_grad()
    def candidate_values(self, deck_static, deck_counts, deck_limits, deck_valid,
                         pack_static, pack_counts, pack_limits, pack_valid, cand_legal,
                         format_static=None, skill=None, is_traditional=None, position=None,
                         pack_to_universe=None):
        """(B, P) value of the pool that RESULTS from taking each candidate. The LEVERAGE probe.

        A pick's leverage is how much the choice can move the outcome, and that is not the same as
        how confident the policy is: a pack of four equivalent commons has a sharp policy and no
        leverage, while a bomb-vs-fixing decision has real leverage whichever way the policy leans.
        The spread max-min over this tensor is the quantity worth weighting an AWR update by.

        Cost is why this is opt-in: it re-encodes the deck context ONCE PER CANDIDATE, so it is
        ~P times the deck branch (P~15). Only the POOL is advanced -- the pack also loses the taken
        card, but that is second-order for "what does my deck become" and doubling the cost to
        model it is not worth it.

        `pack_to_universe` maps pack slot -> universe index; without it the resulting pool cannot
        be formed and this returns None rather than a silently wrong tensor.
        """
        if pack_to_universe is None:
            return None
        B, P = cand_legal.shape
        vals = deck_counts.new_zeros(B, P)
        for pslot in range(P):
            j = pack_to_universe[:, pslot]                       # (B,) universe idx per row
            ok = (j >= 0) & cand_legal[:, pslot]
            if not bool(ok.any()):
                continue
            nxt = deck_counts.clone()
            rows = torch.nonzero(ok, as_tuple=True)[0]
            nxt[rows, j[rows]] += 1.0
            _, v = self.forward(deck_static, nxt, deck_limits, (nxt > 0),
                                pack_static, pack_counts, pack_limits, pack_valid, cand_legal,
                                format_static=format_static, skill=skill,
                                is_traditional=is_traditional, position=position)
            vals[:, pslot] = torch.sigmoid(v)
        return vals

    def forward(
        self,
        deck_static: torch.Tensor, deck_counts: torch.Tensor, deck_limits: torch.Tensor, deck_valid: torch.Tensor,
        pack_static: torch.Tensor, pack_counts: torch.Tensor, pack_limits: torch.Tensor, pack_valid: torch.Tensor,
        cand_legal: torch.Tensor,
        format_static: torch.Tensor | None = None,
        skill: torch.Tensor | None = None,
        is_traditional: torch.Tensor | None = None,
        position: torch.Tensor | None = None,
        picks_per_pack: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        seen_counts: torch.Tensor | None = None,
        seen_valid: torch.Tensor | None = None,
        deck_recency: torch.Tensor | None = None,
        seq_static: torch.Tensor | None = None,
        seq_valid: torch.Tensor | None = None,
        pack_synergy: torch.Tensor | None = None,
        pack_castability: torch.Tensor | None = None,
        pack_play: torch.Tensor | None = None,
        pack_lateness: torch.Tensor | None = None,
        seen_timing: torch.Tensor | None = None,
    ):
        """Returns (policy_logits (B, P), value (B,)). ``cand_legal`` masks padding slots when
        packs in a batch have different real sizes (rounds end with shrinking packs).
        ``format_static`` (B, U, static_dim) is the whole set's card pool -- zeros (no format
        signal) if omitted, for callers that haven't wired it up yet."""
        # FiLM the CARD tokens by rank wherever cards are embedded -- pool, pack and seen alike.
        # Conditioning only the pack would make the same card read differently as a candidate than
        # as a card already owned, which is not a distinction rank is about.
        deck_ctx = self.encode_deck(deck_static, deck_counts, deck_limits, deck_valid,
                                    rank=rank, recency=deck_recency)                      # (B,d)

        pack_tokens = self._tokens(pack_static, pack_counts, pack_limits, rank=rank)      # (B,P,d)
        if pack_synergy is not None:
            # (B, P): each candidate's synergy with the pool. ABSENT (None) skips the module: only its last layer is
            # zero-init, so feeding zeros to a trained one is a different function from not having the feature.
            pack_tokens = pack_tokens + self.syn_proj(pack_synergy.unsqueeze(-1).to(pack_tokens.dtype))
        if pack_castability is not None:
            # (B, P, CAST_FEATS): each candidate's curve inputs; absent skips the module, as above
            pack_tokens = pack_tokens + self.cast_proj(pack_castability.to(pack_tokens.dtype))
        if pack_play is not None:
            # (B, P): each candidate's chance of making this seat's deck; absent skips the module, as above
            pack_tokens = pack_tokens + self.play_proj(pack_play.unsqueeze(-1).to(pack_tokens.dtype))
        if pack_lateness is not None:
            # (B, P, LATENESS_FEATS): how late this pick is against each candidate's usual pick; absent skips the module
            pack_tokens = pack_tokens + self.lateness_proj(pack_lateness.to(pack_tokens.dtype))
        pack_ctx = self.pack_pool(pack_tokens, pack_valid)                                # (B,d)

        if format_static is None:
            format_ctx = torch.zeros(deck_static.shape[0], self.d_model, device=deck_static.device)
        else:
            format_ctx = self.encode_format(format_static)                                # (B,d)

        ctx = torch.cat([deck_ctx, pack_ctx, format_ctx], dim=-1)                         # (B,3d)
        ctx = ctx + self.pool_proj(pool_features(deck_static, deck_counts, deck_valid, self.pip_cols))
        if skill is not None:
            ctx = ctx + self.skill_proj(skill_features(skill))
        if is_traditional is not None:
            ctx = ctx + self.event_proj(is_traditional.unsqueeze(-1))
        if position is not None:
            ctx = ctx + self.pos_proj(position_features(position, cand_legal, picks_per_pack))
        if rank is not None:
            ctx = ctx + self.rank_proj(rank_features(rank))
        if seq_static is not None and seq_static.shape[1] > 0:
            ctx = ctx + self.seq_proj(self.encode_sequence(seq_static, seq_valid, rank))
        if seen_counts is not None:
            # Same universe table and copy limits as the deck -- only the counts differ, being
            # cards seen and passed rather than cards taken.
            seen_ctx = self.encode_seen(deck_static, seen_counts, deck_limits,
                                        seen_valid if seen_valid is not None else seen_counts > 0, seen_timing)
            ctx = ctx + self.seen_proj(seen_ctx)
        query = self.query_head(ctx)                                                     # (B,d)

        logits = torch.einsum("bd,bpd->bp", query, pack_tokens) / (self.d_model ** 0.5)   # (B,P)
        if bool(self.pick_on):
            logits = logits + pick_residual(self, ctx, pack_tokens)
        logits = logits.masked_fill(~cand_legal, float("-inf"))

        value = self.value_head(ctx.detach() if self.value_detach else ctx).squeeze(-1)
        return logits, value
