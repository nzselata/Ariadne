"""AlphaZero-style policy-value network over card embeddings."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Imported rather than mirrored. NUM_ZONES/SCALAR_DIM are kept in sync with this module BY COMMENT,
# which is the pattern that let scalar width drift unnoticed; there is no import cycle (encoding
# imports nothing from here), so the relation count has no excuse to be a second literal.
from mtg_az.encoding import NUM_EDGE_RELATIONS

# Width of the deck head's cross-attention over individual card vectors. Small on
# purpose: it runs over (candidates x board slots) per row, so the cost is
# quadratic in a way the rest of the net is not.
DECK_CTX_DIM = 128
# Force encode_state's fixed-shape edge form outside the compiler too: only for checking it against the eager form.
STATIC_EDGES = False


class CardSlots(NamedTuple):
    """A zone block as card ids instead of dense card vectors (rnad_feed.zone_slots / lib_slots).

    encode_state computes from it exactly what it computes from the dense block, without building it: a card's
    embedding enters card_proj's first layer linearly, so its contribution is looked up per card, and a library slot
    (no features by definition) is the whole card_proj of its card, computed once per card of the corpus. A tail slot
    (a probability-weighted mix of cards) is projected from its own vector.
    """
    idx: torch.Tensor                       # (B, Z, C) local card ids
    table: torch.Tensor                     # (n_local, card_dim) the embedding row of every local id
    feat: torch.Tensor | None = None        # (B, Z, C, card_feat_dim); None for a library block
    weight: torch.Tensor | None = None      # (B, Z, C) slot weights (1 + lib_h / 1 + zone_h): w copies of the card
    tail_vec: torch.Tensor | None = None    # (B, K, card_dim) the mixed vector of each tail slot
    tail_pos: torch.Tensor | None = None    # (K,) flat slot (z * C + c) of each tail
    tail_has: torch.Tensor | None = None    # (B, K) whether that row has the tail


class PolicyValueNet(nn.Module):
    """
    Encodes a board state from card embedding tensors and predicts:
    - policy logits over a fixed max action space (masked to legal moves)
    - scalar value in [-1, 1] from current player's perspective
    """

    def __init__(
        self,
        card_dim: int = 256,
        max_cards_per_zone: int = 20,
        # *** 1024 / DEPTH 3, MATCHING THE TRAINER THAT BEAT FORGE. ***
        # These were smaller, and tools/train_rnad.py's build_net constructed the net without
        # passing either -- so the R-NaD runs trained a small net while the AlphaZero trainer that
        # beat Forge used the wider, deeper one and said so in its own help text: "Bigger net for
        # the bigger dataset". A plateau measured at a fraction of that capacity was read as the
        # ALGORITHM converging. The size was never chosen; it was inherited from here.
        hidden_dim: int = 1024,
        max_actions: int = 512,
        num_zones: int = 6,
        scalar_dim: int = 21,
        trunk_depth: int = 3,
        card_feat_dim: int = 0,
        pool_mode: str = "mean",
        sum_pool: bool = True,
        context_query: bool = True,
        num_lib_zones: int = 0,
        plan_feat_dim: int = 0,
        cand_feat_dim: int = 0,
        format_pool: bool = False,
        card_edges: bool = False,
        deck_card_context: bool = False,
        # *** BOTH DEFAULT TO OFF, AND THAT IS LOAD-BEARING. *** trunk_norm changes the parameter
        # SET, and every probe tool in this repo loads with strict=False -- so a net built without
        # it that is handed a normed checkpoint drops the norm weights SILENTLY and scores
        # confidently on a different function. Defaulting off means the only way to get a normed
        # net is to ask for one, and run_config carries the answer so build_agent asks correctly.
        trunk_norm: str = "none",
        deck_dropout: float = 0.0,
        target_slot: bool = False,
        lib_context: bool = False,
    ) -> None:
        super().__init__()
        self.card_dim = card_dim
        # Per-card state features (tapped/P-T/is-creature) concatenated onto each card's name
        # embedding before the zone encoder (see mtg_az.encoding.CARD_FEAT_DIM). 0 = name-only
        # (legacy checkpoints trained before per-card features existed).
        self.card_feat_dim = card_feat_dim
        self.max_cards_per_zone = max_cards_per_zone
        self.max_actions = max_actions
        # Must match mtg_az.encoding.NUM_ZONES / SCALAR_DIM.
        self.num_zones = num_zones
        self.scalar_dim = scalar_dim
        self.hidden_dim = hidden_dim
        self.trunk_depth = trunk_depth
        self.num_lib_zones = num_lib_zones

        # Per-card projection for DeepSets-style permutation-invariant zone pooling (replaces the
        # old dense-over-flattened-zone `zone_encoder`, which ran one Linear over all
        # max_cards_per_zone card slots CONCATENATED -- position-dependent, so the exact same
        # board encoded to a different tensor depending on incidental card-list order, and the net
        # had to separately relearn "what does card X mean" at each of the 20 slot positions
        # instead of once. Shared across every card slot and every zone -- see encode_state for the
        # masked mean-pool that aggregates it back into one vector per zone.
        card_in = card_dim + card_feat_dim
        pool_dim = hidden_dim // 2
        self.card_proj = nn.Sequential(
            nn.Linear(card_in, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, pool_dim),
            nn.GELU(),
        )
        # How the per-card projections are aggregated into one vector per zone (see encode_state):
        #   "mean" -- masked DeepSets mean (permutation-invariant but LOSSY: a distinctive card,
        #             e.g. a mana-dork among vanilla creatures, is averaged into indistinguishability;
        #             empirically this made the value head unable to tell midgame positions apart and
        #             misled search -- see the search-worse-than-policy finding).
        #   "attn" -- per-zone learned-query attention pool: still permutation-invariant, but the
        #             salient card can DOMINATE the pooled vector instead of dissolving into the mean.
        self.pool_mode = pool_mode
        if pool_mode == "attn":
            # One learned query per zone (hand/board/etc. attend to different things). Small init so
            # attention starts near-uniform (~= mean pool) and sharpens as it learns what matters.
            self.zone_query = nn.Parameter(torch.randn(num_zones, pool_dim) * 0.02)
            # Separate queries for the library zones: "what in my remaining deck matters" is a
            # different question from "what on the board matters", and my_library vs opp_unseen are
            # different questions again (my outs vs their threats).
            if num_lib_zones > 0:
                self.lib_query = nn.Parameter(torch.randn(num_lib_zones, pool_dim) * 0.02)
        # FORMAT POOL: one pooled vector for "every card that exists in this format".
        #
        # Estimating an opponent's decklist without knowing the card universe is guesswork -- the
        # answer to "how many copies of Shock" depends entirely on whether Shock is even in the set.
        # Every other zone tells the net what HAS happened; this one tells it what COULD. The
        # deckbuilder already works this way (DeckBuilderNet takes `format_static`, the whole set's
        # pool); the play net did not.
        #
        # Its own input rather than a third library zone because a format pool is ~250 cards against
        # MAX_LIB_CARDS=60, and widening every library zone to fit would multiply the cost of the
        # two that do not need it. Attention-pooled like the rest, so it stays permutation-invariant
        # -- the pool is a SET, and any order sensitivity here would be reading the catalog's
        # arbitrary sort order as signal.
        self.use_format_pool = bool(format_pool)
        if self.use_format_pool and pool_mode == "attn":
            self.format_query = nn.Parameter(torch.randn(1, pool_dim) * 0.02)
        # Serve-time memo of the POOLED vector, keyed by format. Plain dict, not a buffer: it is
        # derived state, must never be checkpointed, and must not survive a weight change. See
        # pool_format_cached, which only populates it in eval() mode.
        self._format_pool_cache: dict[str, torch.Tensor] = {}

        # CARD-TO-CARD MESSAGE PASSING over attachment and exile edges (encoding.build_card_edges).
        #
        # Those are RELATIONS between two specific cards, and a relation cannot live in a per-card
        # feature vector. A slot index cannot carry it either: zones are pooled to one vector each
        # before the trunk, so a slot reference points into a structure that no longer exists. And
        # what matters about an aura is its IDENTITY -- Pacifism and Armored Ascension have
        # near-identical features and opposite meanings -- which exists only in the name embedding.
        # So each card pools its neighbours' PROJECTED vectors, where the embedding is present.
        #
        # *** ZERO-INITIALISED RESIDUAL, so this is invisible until it earns its way in. ***
        #   h = h + edge_proj(mean of neighbours' h)
        # A card with no edges pools an empty set -> exactly 0 -> the update is exact identity, so
        # the great majority of cards, carrying no aura and no exile link, encode bit-identically to a net
        # without this. And edge_proj starts at zero, so at init EVERY card does, which means a
        # first training run cannot be worse than the no-message-passing control for architectural
        # reasons -- any difference has to be something the net actually learned.
        #
        # NO BIAS, and that is load-bearing rather than tidiness: Linear(0) == bias, so a bias term
        # would add a learned constant to EVERY card the moment it moved off zero. The "identity on
        # unattached cards" property would then hold at init and quietly die after one optimiser
        # step -- the control would still match, and the drift would look like learning. Without a
        # bias the update is exactly zero whenever the neighbour set is empty, permanently.
        #
        # Built inside fork_rng so it draws NO numbers from the global stream. Without that, the
        # on/off pair this feature is supposed to be measured by is not a control at all: Linear's
        # default init consumes RNG before it gets zeroed, so every parameter constructed after it
        # would differ between the two nets, and a paired A/B would be reading an init difference
        # across the whole trunk instead of the feature. Verified by running one identical epoch
        # both ways and requiring bit-identical losses.
        self.use_card_edges = bool(card_edges)
        if self.use_card_edges:
            with torch.random.fork_rng(devices=[]):
                self.edge_proj = nn.Linear(pool_dim, pool_dim, bias=False)
                # Per-relation offset added to a neighbour's vector before edge_proj, so an aura
                # attached to a creature and a removal spell targeting it deliver different
                # messages. Zero-init, like edge_proj: a warm-started checkpoint that predates
                # typed edges loads with strict=False and behaves EXACTLY as before until this
                # learns something, instead of being perturbed the moment the column appears.
                self.edge_rel_embed = nn.Embedding(NUM_EDGE_RELATIONS, pool_dim)
            nn.init.zeros_(self.edge_proj.weight)
            nn.init.zeros_(self.edge_rel_embed.weight)

        # zones: my hand, my board, opp board, stack, my graveyard, opp graveyard (6 zones)
        # + optional library context (my_library, opp_unseen) + optional format pool
        # *** SUM-POOL ALONGSIDE ATTENTION, so cardinality survives. ***
        # Attention is a softmax-weighted sum -- a convex combination, and therefore SCALE-FREE.
        # One 5/5 and five 5/5s pool to the same vector, and so do a mean pool and a max pool: all
        # three are cardinality-blind. Deep Sets gives that any permutation-invariant function is
        # expressible as rho(sum phi(x)), so SUM is the universal aggregator and the others are
        # lossy specialisations. Recovering a total from a mean needs a product with a count, which
        # is the discrete arithmetic this repo has documented nets failing at, so give it directly.
        self.sum_pool = bool(sum_pool)
        zone_mult = 2 if self.sum_pool else 1
        global_in = (pool_dim * num_zones * zone_mult + pool_dim * num_lib_zones * zone_mult
                     + (pool_dim if self.use_format_pool else 0) + scalar_dim)
        # *** THE ATTENTION QUERY IS OTHERWISE A FIXED PARAMETER PER ZONE. ***
        # zone_query is context-free: a card's weight depends on its own projection and a static
        # direction, never on life totals, the phase, or what the opponent has. It can learn "big
        # creatures matter" but not "blockers matter right now because I am facing lethal". This
        # derives an ADDITIVE offset from the scalars, zero-init so a warm-started net computes
        # exactly what it computed before and the term can only be learned into -- the same
        # discipline as edge_proj. Scalars rather than a first pass over the zones, because a query
        # built from the pooled output would depend on the pooling it parameterises.
        self.context_query = bool(context_query) and pool_mode == "attn"
        if self.context_query:
            self.query_ctx = nn.Linear(scalar_dim, pool_dim, bias=False)
            nn.init.zeros_(self.query_ctx.weight)
        # POST-ACTIVATION LayerNorm, one per hidden layer. The trunk had no normalisation of any
        # kind -- Linears and GELUs and nothing else -- which is why the LR has never been able
        # to move off 2e-4. Normalising the ACTIVATION (not the pre-activation) keeps the identity
        # that a zeroed input still yields a defined output, and leaves the input projection itself
        # unnormalised so the raw feature scale still reaches the first weight matrix.
        self.trunk_norm = str(trunk_norm or "none")
        if self.trunk_norm not in ("none", "layer"):
            raise ValueError(f"trunk_norm must be 'none' or 'layer', got {trunk_norm!r}")
        _norm = ((lambda: [nn.LayerNorm(hidden_dim)]) if self.trunk_norm == "layer"
                 else (lambda: []))
        trunk_layers: list[nn.Module] = [nn.Linear(global_in, hidden_dim), nn.GELU()] + _norm()
        for _ in range(max(1, trunk_depth) - 1):
            trunk_layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()] + _norm()
        self.trunk = nn.Sequential(*trunk_layers)
        self.policy_head = nn.Linear(hidden_dim, max_actions)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),
        )
        # Belief head: given the state encoding + a candidate card embedding, predict the logit
        # that the card is in the opponent's hand (vs their library). Scores each hidden-pool card
        # so determinization can sample plausible opponent hands instead of uniform re-dealing.
        # MARGINAL only -- P(card in hand) is scored independently per card, conditioned on the
        # board state but never on which OTHER cards are believed to be in hand. This is the ONLY
        # belief model now: determinization samples hands from these marginals (see
        # mtg_az.belief.sample_diverse_hands).
        #
        # A joint autoregressive (NADE-style) successor lived here -- a GRU decoder picking one card
        # at a time, conditioned on the cards already picked, feeding a diverse beam search. Removed
        # because it was most of the training objective while the heads that actually drive play --
        # policy, value -- made up a small share of
        # it. That imbalance also meant early stopping and _best.pt selection were keyed mostly on
        # the AR head's convergence rather than on play-relevant loss. It never paid for that share.
        # +2 for the within-game step prior: [P(in hand) predicted at the previous decision, 1 if
        # there was one]. Deliberately weaker than the deck head's equivalent -- a decklist is
        # fixed for the game, a HAND changes with every draw and every card played, so last
        # decision's belief is evidence about a state that has since moved. The flag lets the head
        # learn that discount instead of having it asserted.
        self.belief_head = nn.Sequential(
            nn.Linear(hidden_dim + card_dim + 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Deck head: given the state encoding + a card embedding, predict HOW MANY COPIES of that
        # card are in the opponent's decklist. Belief answers "is this card in their hand"; this
        # answers "is it in their 40 at all, and how many" -- the two together are what lets
        # IS-MCTS re-determinize the LIBRARY as well as the hand, instead of re-dealing a library
        # we assumed we already knew.
        #
        # ONE PARAMETER, BOTH ANSWERS. The count is modelled as Poisson(lambda), so
        #     E[copies] = lambda        and        P(card is in the deck) = 1 - exp(-lambda)
        # and the multi-hot and the counts can never disagree. Two independent outputs (a presence
        # logit and a count) can and do contradict each other -- confidently present alongside ~0 copies
        # is representable and meaningless -- and nothing downstream would notice.
        #
        # Poisson also fits the shape of the target: copies are a small non-negative integer that
        # is 0 for most of the pool, 1-2 for spells, and ~9 for a basic land. A 5-way classifier
        # over {0..4} cannot express the basics at all, and a plain regression is free to predict
        # negative copies.
        #
        # Emits log-lambda rather than lambda: exp() keeps lambda strictly positive without a
        # softplus saturating near zero, where almost all of the mass lives (most cards are in no
        # deck), and it makes the Poisson NLL numerically well behaved.
        # +2 inputs carry the CROSS-GAME PRIOR (see belief.DeckPrior): copies of this card already
        # observed in an earlier game of the match, and whether any earlier game exists at all.
        # A limited match is Bo3 against largely the same 40 cards, so game 1's sightings are strong
        # evidence for game 2 -- and evidence no in-game inference can recover, since those cards
        # may never appear again.
        #
        # EVIDENCE, NOT PROOF: the opponent sideboards between games, so a card seen in game 1 can
        # be gone in game 2. That is exactly why the prior enters HERE, as a feature, rather than
        # only as a hard floor at decode time. The head can learn what a previous-game sighting is
        # worth -- including that a card which just got cut is less likely, not more -- which a
        # clamp cannot express. It also lets the prior inform the REST of the list: two Shocks seen
        # says something about the deck's colours and curve, not just about Shock.
        # The pair is needed, not just the count: 0 copies observed means "not seen yet" in game 2
        # and "no information at all" in game 1, and those are different states.
        # FOUR prior channels, in two independent PAIRS -- and they must stay distinguishable:
        #   0,1  previous GAME: [copies observed / 4, 1 if an earlier game exists]
        #   2,3  previous STEP: [lambda estimated last decision / 4, 1 if there was one]
        # A previous-game sighting is an OBSERVATION the opponent may have since sideboarded away.
        # A previous-step value is this net's own ESTIMATE, carrying its own error and no new
        # information of its own. Averaging them into one channel would ask the head to trust a
        # guess exactly as much as a sighting, so they get separate weights. Each pair carries its
        # own has-prior flag for the same reason the cross-game pair does: 0 copies means "not seen"
        # when a prior exists and "nothing known at all" when none does.
        #
        # *** TWO OUTPUTS: (log quantity-if-present, presence logit). NOT one Poisson rate. ***
        # A single lambda has to carry two quantities that behave nothing alike. The truth for a
        # basic land is BIMODAL -- 0 copies if the opponent is not that colour, 8-9 if they are --
        # and the maximum-likelihood single lambda against {0, 0, 9, 8, 0} is the MEAN, ~3.4, a
        # number that is never the right answer: the first trained head predicted a lambda for basics
        # far below their true mean, and barely separated them from spells.
        #
        # It also breaks the thing the head exists FOR. Determinization samples a decklist, and
        # sampling Poisson(3.4) gives 2, 3, 4, 5 Mountains -- never the 0-or-9 that real decks have.
        # A hurdle model samples correctly: draw presence, then quantity.
        #
        # And the factorisation matches where the signal actually lives. PRESENCE is almost pure
        # board evidence (a Forest in play says they are green); QUANTITY is almost pure card
        # identity (basics are ~9, spells are ~1, nearly regardless of the game). One parameter
        # forced those two gradients to fight over the same weight.
        # +6, not +4: two channels each for the cross-game prior, the within-game step prior,
        # and VISIBLE COPIES -- how many of this candidate are already in the opponent's
        # battlefield/graveyard/exile. The last is a hard floor on the answer (those copies are
        # in their deck by definition) that the head previously had to infer from a pooled
        # whole-board vector, and demonstrably could not: after watching TWO copies of a spell
        # resolve it still predicted fewer than two.
        self.deck_in = nn.Linear(hidden_dim + card_dim + 6, hidden_dim // 2)
        self.deck_out = nn.Sequential(nn.GELU(), nn.Linear(hidden_dim // 2, 2))
        # Dropout on the deck head ALONE, because the overfitting is head-specific: held-out deck
        # loss turns up from epoch 1 while policy keeps improving to epoch 4. A global dropout
        # would slow policy learning to treat a deck problem. Carries NO parameters, so it cannot
        # create the strict=False silent-drop hazard that trunk_norm can.
        self.deck_dropout = float(deck_dropout or 0.0)
        self.deck_drop = nn.Dropout(self.deck_dropout) if self.deck_dropout > 0 else nn.Identity()

        # CARD-LEVEL CONTEXT FOR THE DECK HEAD.
        #
        # The trunk pools each zone to ONE vector before anything downstream sees it -- necessary
        # for play, lossy for this. The deck head asks a PER-CARD question ("is Grizzly Bears in
        # their deck?") and was answering it from a summary in which per-card identity had already
        # been dissolved. But `per_card` exists inside encode_state, BEFORE the pool: the
        # information is not destroyed, merely not offered. So let each candidate cross-attend over
        # the individual card vectors.
        #
        # Measured on tools/deck_from_visible_probe.py, same data and loss, only the bottleneck
        # differing -- per-card attention vs one pooled vector: per-card attention wins on decoded
        # overlap, on spells and on unseen-card AUC. So pooling costs several points overall and more
        # on spells. Real, concentrated exactly where
        # predicted, and NOT the collapse an architecture story would suggest -- a pooled encoder
        # still doubles the board-blind baseline. Worth fixing in place; not, on this evidence,
        # worth a separate model.
        #
        # Zero-init output, added rather than concatenated, so the feature starts as an exact
        # identity and an A/B measures what it LEARNED. Same discipline as edge_proj, and bias-free
        # for the same reason: Linear(0) == bias would put a constant on every candidate.
        self.use_deck_card_ctx = bool(deck_card_context)
        if self.use_deck_card_ctx:
            with torch.random.fork_rng(devices=[]):
                self.deck_q = nn.Linear(card_dim, DECK_CTX_DIM, bias=False)
                self.deck_k = nn.Linear(pool_dim, DECK_CTX_DIM, bias=False)
                self.deck_v = nn.Linear(pool_dim, DECK_CTX_DIM, bias=False)
                self.deck_ctx = nn.Linear(DECK_CTX_DIM, hidden_dim // 2, bias=False)
            nn.init.zeros_(self.deck_ctx.weight)

        # Candidate-entity scoring for spell/combat_attack/combat_block: rather than reading a
        # fixed move_id slot out of a MAX_ACTIONS-wide vector (which forces the net to learn "what
        # usually occupies slot k", purely positional and enumeration-order-dependent), score each
        # legal (primary, secondary) entity pair directly from its embedding -- mirrors belief_head's
        # existing per-candidate pattern. Primary = the card being cast/attacking/blocking with
        # (always the decider's own card). Secondary = the target/defender/blocked-attacker, which
        # may be a real card (either player's) or an abstract player target.
        entity_dim = card_dim + card_feat_dim
        self.self_target_embed = nn.Parameter(torch.randn(card_dim) * 0.02)
        self.opponent_target_embed = nn.Parameter(torch.randn(card_dim) * 0.02)
        # PER-CANDIDATE ACTION FEATURES, appended LAST so every existing offset is unmoved.
        #
        # Without them a candidate was only (primary card, secondary target, 2 ownership flags), so
        # two different activated abilities of the same permanent aimed at the same target were
        # BYTE-IDENTICAL -- the policy could not prefer one over the other except by accident, and
        # nothing reported it. The block is Forge's ApiType, the source zone, the decomposed mana
        # cost and the option class; see forge.azbridge.CandidateFeatures, which OWNS the layout.
        #
        # Appended rather than inserted because the hidden block must stay at offset 0: the Java
        # actor folds its contribution in once per decision and pays only for the remaining columns
        # per candidate (Linalg.matvecStrided). An insertion would break that split silently.
        self.cand_feat_dim = int(cand_feat_dim)
        self.candidate_scorer = nn.Sequential(
            nn.Linear(hidden_dim + entity_dim * 2 + 2 + self.cand_feat_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # *** THE TARGET AS IT SITS ON THE BOARD, NOT JUST WHICH CARD IT IS. *** The scorer reads a target through its
        # static card vector and its own live features; what is ATTACHED to it (an Ice Cage that breaks when targeted,
        # a Pacifism that does not) reaches the scorer only through the pooled board vector. With target_slot the
        # target's per-card vector AFTER message passing -- the slot the trunk pools, carrying its attachments -- is
        # added to the scorer's first layer. Bias-free and zero-initialised, so a warm start scores byte-identically
        # until it learns; a checkpoint without it loads with it at zero (load_state_dict below).
        self.target_slot_proj = None
        if target_slot:
            with torch.random.fork_rng(devices=[]):
                self.target_slot_proj = nn.Linear(pool_dim, hidden_dim // 2, bias=False)
            nn.init.zeros_(self.target_slot_proj.weight)

        # *** THE LIBRARY QUERY READS THE STATE AND THE BOARD. *** lib_query alone is a fixed direction: "what in my
        # remaining deck matters" could never depend on the race, the phase or what the opponent has in play, so the
        # net could learn "bombs matter" but not "my removal matters because they have a flyer". lib_ctx adds, per
        # library zone, an offset to that zone's query from the scalars AND the board zones' ATTENTION-pooled vectors.
        # The board can be read here, unlike in the board zones' own query (query_ctx), because the library is pooled
        # after the board: its query depends on a pooling that is already done, not on itself. Input order is
        # [scalars, board attention blocks], the same order the Java actor (Net, GpuNetJ) builds it in. Bias-free and
        # zero-initialised: a warm start computes exactly what it did, and a checkpoint without it loads at zero
        # (load_state_dict below).
        self.lib_ctx = None
        if lib_context and pool_mode == "attn" and num_lib_zones > 0:
            with torch.random.fork_rng(devices=[]):
                self.lib_ctx = nn.Linear(scalar_dim + num_zones * pool_dim, num_lib_zones * pool_dim, bias=False)
            nn.init.zeros_(self.lib_ctx.weight)

        # Mana-plan scoring, added to the candidate logit rather than concatenated into
        # candidate_scorer's input. Two reasons. (1) Backward compatibility: widening that Linear
        # changes its shape, so no existing checkpoint would load it; a separate head is simply
        # absent from an old state_dict and gets its fresh init. (2) EXACT identity at init -- the
        # final layer is ZEROED, so a warm start scores byte-identically to before until training
        # moves the weights. That is not automatic: an additive module with default init is NOT
        # identity at zero, because its bias is not zero (this bit us before), so it has to be
        # done deliberately.
        #
        # Conditioned on `hidden`, not on the plan alone: whether leaving {G} up beats leaving {W}
        # up is a fact about the board and the hand, not about the residual in isolation.
        self.plan_feat_dim = plan_feat_dim
        if plan_feat_dim > 0:
            self.plan_scorer = nn.Sequential(
                nn.Linear(hidden_dim + plan_feat_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1),
            )
            nn.init.zeros_(self.plan_scorer[-1].weight)
            nn.init.zeros_(self.plan_scorer[-1].bias)
        else:
            self.plan_scorer = None

    # The scalar layout has only been APPENDED to since it reached 21 (floating mana, 21 -> 28), so
    # the first 21 slots of today's vector are exactly what a 21-scalar net was trained on. The
    # earlier 10 -> 21 change was a REWRITE, not an append -- slots 3/4/5 went from raw seat numbers
    # to is_my_turn/phase_id/hand-size -- so the first 10 of today's vector are NOT the old 10.
    # Trimming below this floor would feed a pre-rewrite net a plausible, wrong input and it would
    # score confidently on it, which is worse than refusing.
    _SCALAR_PREFIX_FLOOR = 21

    def _fit_scalars(self, scalars: torch.Tensor) -> torch.Tensor:
        """Match the encoder's scalar vector to the width THIS checkpoint was trained on.

        Trimming hands an older net exactly the layout it saw in training instead of a shape error.
        Zero-padding covers the reverse -- a newer net replaying older cached tensors -- where the
        missing trailing features read as "nothing there", which is what an absent floating-mana
        block means anyway.
        """
        have = scalars.size(-1)
        if have == self.scalar_dim:
            return scalars
        if have > self.scalar_dim:
            if self.scalar_dim < self._SCALAR_PREFIX_FLOOR:
                raise ValueError(
                    f"checkpoint has scalar_dim={self.scalar_dim}, which predates the "
                    f"{self._SCALAR_PREFIX_FLOOR}-scalar layout; the encoder's first "
                    f"{self.scalar_dim} slots mean something different, so this net cannot be fed "
                    f"today's states. Retrain or use a newer checkpoint."
                )
            return scalars[..., : self.scalar_dim]
        pad = list(scalars.shape[:-1]) + [self.scalar_dim - have]
        return torch.cat([scalars, scalars.new_zeros(pad)], dim=-1)

    def pool_format(self, format_pool: torch.Tensor) -> torch.Tensor:
        """(n, max_format_cards, card_dim+card_feat_dim) -> (n, pool_dim).

        *** CALL THIS ONCE PER DISTINCT FORMAT, NOT ONCE PER ROW. ***

        The pool is every card in the set, so for fixed weights it is a CONSTANT -- the same 400
        slots produce the same vector for every decision in that format. Pooling it per row is pure
        recomputation, and not a cheap one: card_proj would see the whole format's slots on top of the
        ones a decision actually has, so the naive wiring more than doubles the per-card work -- more
        than a whole extra forward pass per decision to recompute an identical vector. And
        `.expand()` does NOT save it: expand is a view, so card_proj still runs
        over all batch*format slots.

        Instead pool the DISTINCT formats and index the result back out to the batch. A batch drawn
        from six sets needs six pooled vectors, not 256. At inference it caches on (set, weights)
        outright, which matters most in IS-MCTS, where the same root is re-encoded once per
        simulation.
        """
        mask = (format_pool.abs().sum(dim=-1) > 1e-6).float()                  # (n, cards)
        per_card = self.card_proj(format_pool)                                 # (n, cards, pool)
        if self.pool_mode == "attn":
            scale = per_card.size(-1) ** 0.5
            scores = (per_card @ self.format_query.squeeze(0)) / scale
            scores = scores.masked_fill(mask < 0.5, float("-inf"))
            attn = torch.nan_to_num(torch.softmax(scores, dim=1), nan=0.0)
            return torch.einsum("nc,ncp->np", attn, per_card)
        total = (per_card * mask.unsqueeze(-1)).sum(dim=1)
        return total / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def pool_format_cached(self, format_pool: torch.Tensor, format_key: str) -> torch.Tensor:
        """pool_format, memoised on `format_key` -- so serving computes it ONCE, ever.

        The pooled vector is a function of (format, weights) alone. At serve time the weights are
        frozen, so there is nothing to recompute: a whole game, and every IS-MCTS simulation inside
        every decision of it, reuses one vector.

        *** ONLY CACHES IN eval() MODE. *** In train() the weights move under every optimiser step,
        so a cached vector would be stale immediately -- and stale in the silent way, since it stays
        the right shape and a plausible magnitude. Gating on self.training makes that impossible to
        get wrong by accident: a training loop physically cannot receive a stale pool from here, and
        should use pool_format() on the distinct formats in the batch instead (small overhead, versus
        more than doubling the encode by pooling per row).

        Call clear_format_cache() after loading weights into an eval-mode net.
        """
        if self.training:
            return self.pool_format(format_pool)
        hit = self._format_pool_cache.get(format_key)
        if hit is None:
            with torch.no_grad():
                hit = self.pool_format(format_pool)
            self._format_pool_cache[format_key] = hit
        return hit

    def clear_format_cache(self) -> None:
        """Drop memoised format vectors. Required after ANY weight change on an eval-mode net --
        load_state_dict, a checkpoint swap mid-evaluation."""
        self._format_pool_cache.clear()

    def _slot_proj(self, s: "CardSlots"):
        """(per_card, mask) of a CardSlots block: the dense block's card_proj and "card present" mask, exactly."""
        w1 = self.card_proj[0]
        n, dim = s.table.shape
        idx = s.idx.clamp(0, n - 1)
        enorm = s.table.abs().sum(-1)                                        # (n,) a card's embedding mass
        if s.feat is None:
            # a library slot is a pure function of its card: card_proj once per card, then a gather
            full = self.card_proj(torch.cat([s.table, s.table.new_zeros(n, w1.in_features - dim)], dim=-1))
            # F.embedding, not full[idx]: its backward sorts the ids, where an indexing backward scatter-adds hundreds of
            # thousands of slots onto a few hundred rows with colliding atomics
            per = F.embedding(idx, full)                                     # (B, Z, C, pool)
            norm = F.embedding(idx, enorm.unsqueeze(-1)).squeeze(-1)
            if s.tail_vec is not None:
                b, z, c = idx.shape
                tv = self.card_proj(torch.cat([s.tail_vec, s.tail_vec.new_zeros(s.tail_vec.shape[:-1]
                                                                                  + (w1.in_features - dim,))], dim=-1))
                pf = per.reshape(b, z * c, -1)
                nf = norm.reshape(b, z * c)
                has = s.tail_has
                pf = pf.index_copy(1, s.tail_pos, torch.where(has.unsqueeze(-1), tv.to(pf.dtype), pf[:, s.tail_pos]))
                nf = nf.index_copy(1, s.tail_pos, torch.where(has, s.tail_vec.abs().sum(-1).to(nf.dtype),
                                                              nf[:, s.tail_pos]))
                per, norm = pf.reshape(b, z, c, -1), nf.reshape(b, z, c)
        else:
            # first layer = W_e . embedding (looked up per card) + W_f . features + bias, then the rest of card_proj
            ae = s.table @ w1.weight[:, :dim].t()                            # (n, H)
            pre = F.embedding(idx, ae) + s.feat.to(ae.dtype) @ w1.weight[:, dim:].t().to(ae.dtype) + w1.bias.to(ae.dtype)
            per = self.card_proj[1:](pre)
            norm = F.embedding(idx, enorm.unsqueeze(-1)).squeeze(-1) + s.feat.abs().sum(-1)
        return per, (norm > 1e-6).float()

    def encode_state(
        self,
        zones: torch.Tensor,
        scalars: torch.Tensor,
        *,
        lib_zones: torch.Tensor | None = None,
        format_pool: torch.Tensor | None = None,
        format_pooled: torch.Tensor | None = None,
        card_edges: torch.Tensor | None = None,
        return_cards: bool = False,
    ):
        """
        zones: (batch, num_zones, max_cards, card_dim+card_feat_dim)
        scalars: (batch, scalar_dim)
        lib_zones: (batch, num_lib_zones, max_lib_cards, card_dim+card_feat_dim) or None
        format_pool: (batch or 1, max_format_cards, card_dim+card_feat_dim) or None -- every card
            in the format. Constant within a format, so it costs one pooled vector and tells the
            deck head what the card universe even is.
        format_pooled: (batch or 1, pool_dim) -- the OUTPUT of pool_format, supplied directly.
            PREFER THIS: it is how a caller avoids re-pooling a constant once per row. Takes
            precedence over format_pool when both are given.
        """
        batch = zones.idx.size(0) if isinstance(zones, CardSlots) else zones.size(0)
        # *** A NET BUILT WITH CARD EDGES MUST BE GIVEN THEM. *** Every trainer once called this without card_edges,
        # so the zero-init edge residual never received a gradient and stayed exactly zero in every checkpoint, while
        # the Java actor built edges and applied them times zero -- attachment information the net never had. The
        # residual is an identity when no edges are passed, so nothing raised. An edgeless board passes an empty
        # (B, 0, cols) tensor, never None.
        if self.use_card_edges and card_edges is None:
            raise ValueError("this net was built with card_edges=True and encode_state got none; pass "
                             "NetFeed.card_edges(d) (or build_card_edges at serve) -- an empty tensor for no edges")
        scalars = self._fit_scalars(scalars)
        # Padding card slots are exact-zero (embed_zone / zone_feature_matrix both zero-pad), so a
        # slot's L1 norm being ~0 reliably means "no card here" -- mask those out of the pool
        # rather than letting them contribute (a per-card Linear has a bias term, so even an
        # all-zero input produces a non-zero output; naively pooling over all max_cards_per_zone
        # slots would dilute every zone's signal by however many empty slots it has).
        # A zone slot's weight w (a collapsed zone's slot of w identical cards, ZoneEncode.COLLAPSE) pools as w copies:
        # + log w on its attention score, x w in the sum -- the library's rule. None: every slot one card.
        zone_w = None
        if isinstance(zones, CardSlots):
            per_card, mask = self._slot_proj(zones)
            zone_w = zones.weight
        else:
            if zones.size(-1) == self.card_proj[0].in_features + 1:
                zone_w = zones[..., -1]                                # rnad_feed.zones' trailing weight channel
                zones = zones[..., :-1]
            mask = (zones.abs().sum(dim=-1) > 1e-6).float()            # (batch, num_zones, max_cards)
            per_card = self.card_proj(zones)                           # (batch, num_zones, max_cards, pool_dim)

        # The edge axis, not numel(): numel() is the product batch x edges x columns, and branching on it makes the
        # compiler pin that exact product -- every other batch size or edge width then recompiles until the cache limit,
        # after which the step runs eager. A non-empty edge axis is the same test, kept symbolic.
        if self.use_card_edges and card_edges is not None and card_edges.shape[-2] > 0:
            # One round of message passing, BEFORE the zones are pooled -- afterwards individual
            # cards are no longer addressable. See __init__ for why this is a zero-init residual.
            b, z, c, pdim = per_card.shape
            flat = per_card.reshape(b, z * c, pdim)
            e = card_edges.to(per_card.device).long()
            # A row is live only if BOTH endpoints land inside this net's grid. The zone/slot caps
            # are two independent constants (encoding.MAX_CARDS and this net's max_cards_per_zone,
            # both 20 today) and nothing forces them to agree -- the same uncoupled-constants shape
            # as the scalar-width trimming that silently hid two features. If they ever diverge, a
            # slot >= c would multiply straight through into the NEXT zone's slot 0 and deliver a
            # real message from the wrong card, which no shape check would catch. Dropping the row
            # loses an edge; aliasing it teaches the net a fiction.
            valid = ((e[..., 0] >= 0) & (e[..., 0] < z) & (e[..., 2] >= 0) & (e[..., 2] < z)
                     & (e[..., 1] >= 0) & (e[..., 1] < c)
                     & (e[..., 3] >= 0) & (e[..., 3] < c)).float()       # (b, E)
            # Clamp so gather/scatter stay in bounds regardless; `valid` is what actually zeroes
            # those rows, so a clamped destination never receives anything.
            dst = (e[..., 0].clamp(0, z - 1) * c + e[..., 1].clamp(0, c - 1))
            src = (e[..., 2].clamp(0, z - 1) * c + e[..., 3].clamp(0, c - 1))

            # *** PROJECT ONLY THE SLOTS THAT ACTUALLY RECEIVE A MESSAGE. ***
            # Written the obvious way -- agg over the full (b, z*c, pool) grid, then
            # `flat + edge_proj(agg)` -- this ran edge_proj over every card slot in the batch:
            # one projection per slot when only a handful of edges per row can deliver anything.
            # It cost a large share of the ENTIRE encode, and flat across densities: an empty board
            # with no aura in play paid exactly what a saturated one did. That is the opposite of
            # the design intent, which was for this to be
            # invisible on cards with no attachment.
            #
            # Gathering the live destinations first is EXACT, not an approximation, and it is
            # bias=False that makes it so: edge_proj(0) == 0, so every slot we skip is provably
            # unchanged. (With a bias the skipped slots would each need `+bias` and the whole
            # optimisation would collapse -- another reason that flag is load-bearing.)
            offs = torch.arange(b, device=flat.device).unsqueeze(1) * (z * c)   # (b, 1)
            flat2 = flat.reshape(b * z * c, pdim)
            if torch.compiler.is_compiling() or STATIC_EDGES:
                # *** THE FIXED-SHAPE FORM, FOR THE COMPILER. *** nonzero/unique below have data-dependent sizes, so a
                # compiled forward breaks its graph there and runs the rest eager. This form has fixed sizes and is the
                # same function: edge_proj has no bias, so projecting each message and averaging the projections
                # equals projecting the average, and a slot no valid edge reaches gets edge_proj(0) == 0 exactly
                # (invalid rows are multiplied by zero, the count is clamped to 1 only where it is 0). The eager path
                # below stays as it is, so eager scores and the Java parity it is checked against do not move.
                dst_a = (dst + offs).reshape(-1)
                msg = flat2[(src + offs).reshape(-1)]                                  # (b*E, pool)
                if e.shape[-1] > 4:
                    msg = msg + self.edge_rel_embed(e[..., 4].clamp(min=0).reshape(-1))
                w = valid.reshape(-1, 1)
                proj = self.edge_proj(msg) * w.to(msg.dtype)
                agg = torch.zeros(b * z * c, proj.shape[-1], device=flat.device, dtype=proj.dtype).index_add(0, dst_a, proj)
                cnt = torch.zeros(b * z * c, 1, device=flat.device, dtype=proj.dtype).index_add(0, dst_a, w.to(proj.dtype))
                flat2 = flat2 + (agg / cnt.clamp(min=1.0)).to(flat2.dtype)
                per_card = flat2.reshape(b, z, c, pdim)
                sel = None
            else:
                sel = valid.reshape(-1).nonzero(as_tuple=True)[0]
            if sel is not None and sel.numel():
                dst_s = (dst + offs).reshape(-1)[sel]
                src_s = (src + offs).reshape(-1)[sel]
                msg = flat2[src_s]                                              # (M, pool)
                # *** TYPED EDGES: THE RELATION IS PART OF THE MESSAGE. ***
                # attached_to and targets connect the same two slots and mean opposite things (an
                # aura buffing a creature vs a removal spell aimed at it). Without this the message
                # is identical for both. Added to the source vector rather than given its own
                # projection so the "project only receiving slots" optimisation above survives
                # untouched -- edge_proj still runs once, over U receivers.
                # Zero-init for the same reason edge_proj is: at init the relation contributes
                # nothing, so adding it cannot move a warm-started net until it has learned to.
                # Older 4-column edge arrays carry no relation; treat them as ATTACHED, which is
                # what every edge in them actually was.
                if e.shape[-1] > 4:
                    rel_s = e[..., 4].clamp(min=0).reshape(-1)[sel]
                    msg = msg + self.edge_rel_embed(rel_s)
                uniq, inv = torch.unique(dst_s, return_inverse=True)            # M -> U receivers
                # the accumulators take the MESSAGES' dtype: under bf16 autocast the projected cards are bf16 but
                # the relation embedding promotes msg back to fp32, and index_add refuses a mixed pair (in fp32
                # training the two dtypes are the same and nothing changes)
                agg = torch.zeros(uniq.numel(), pdim, device=flat.device, dtype=msg.dtype)
                agg = agg.index_add(0, inv, msg)
                cnt = torch.zeros(uniq.numel(), 1, device=flat.device, dtype=msg.dtype)
                cnt = cnt.index_add(0, inv, torch.ones_like(msg[:, :1]))
                # Mean over neighbours, exactly as before -- only the slots with cnt>0 exist here
                # at all, so there is no clamp-to-1 case to handle.
                flat2 = flat2.index_add(0, uniq, self.edge_proj(agg / cnt))
            per_card = flat2.reshape(b, z, c, pdim)
        if self.pool_mode == "attn":
            # Masked per-zone attention pool: score each card by its learned zone query, softmax over
            # real (non-padding) cards, weighted sum. Lets a distinctive card carry the zone vector
            # instead of being averaged away. Empty zones (all cards masked) -> all-(-inf) -> softmax
            # is nan -> nan_to_num zeroes the weights -> pooled is 0, matching the mean path's empty-
            # zone behaviour and leaving the trunk to read "empty" from the resulting zero vector.
            scale = per_card.size(-1) ** 0.5
            q = self.zone_query                                                       # (zones, pool)
            if self.context_query:
                # (batch, pool) broadcast over zones: one offset, every zone's query shifted by it.
                ctx = self.query_ctx(scalars)                                          # (batch, pool)
                scores = (torch.einsum("bzcp,zp->bzc", per_card, q)
                          + torch.einsum("bzcp,bp->bzc", per_card, ctx)) / scale
            else:
                scores = torch.einsum("bzcp,zp->bzc", per_card, q) / scale             # (b, z, c)
            if zone_w is not None:
                scores = scores + torch.log(zone_w.to(scores.dtype).clamp(min=1e-30))
            scores = scores.masked_fill(mask < 0.5, float("-inf"))
            attn = torch.nan_to_num(torch.softmax(scores, dim=2), nan=0.0)            # (batch, zones, cards)
            pooled = torch.einsum("bzc,bzcp->bzp", attn, per_card)                    # (batch, zones, pool_dim)
        else:
            zm = mask if zone_w is None else mask * zone_w.to(mask.dtype)
            pooled_sum = (per_card * zm.unsqueeze(-1)).sum(dim=2)      # (batch, num_zones, pool_dim)
            counts = zm.sum(dim=2, keepdim=True).clamp(min=1.0)        # (batch, num_zones, 1) -- avoid /0 on an empty zone
            pooled = pooled_sum / counts

        parts = [pooled.reshape(batch, -1)]
        if self.sum_pool:
            # The un-normalised sum: what attention throws away. Scaled by the same 1/pool_dim**0.5
            # the scores use so a 20-card zone does not arrive an order of magnitude larger than a
            # 1-card one at the first trunk weight.
            zm = mask if zone_w is None else mask * zone_w.to(mask.dtype)
            parts.append(((per_card * zm.unsqueeze(-1)).sum(dim=2)
                          / (per_card.size(-1) ** 0.5)).reshape(batch, -1))

        if self.num_lib_zones > 0 and lib_zones is not None:
            # A trailing channel beyond the card input is each slot's WEIGHT (rnad_feed.lib_zones): a slot of weight w
            # counts as w copies of its card -- + log w on its attention score, x w in the sum pool -- exactly as the
            # Java actor pools (Net.pool). Weight 1 everywhere is the unweighted encoding, bit for bit.
            lib_w = None
            if isinstance(lib_zones, CardSlots):
                lib_w = lib_zones.weight
                lib_per_card, lib_mask = self._slot_proj(lib_zones)
            else:
                if lib_zones.size(-1) == self.card_proj[0].in_features + 1:
                    lib_w = lib_zones[..., -1]
                    lib_zones = lib_zones[..., :-1]
                lib_mask = (lib_zones.abs().sum(dim=-1) > 1e-6).float()
                lib_per_card = self.card_proj(lib_zones)
            lib_sw = lib_mask if lib_w is None else lib_mask * lib_w
            if self.pool_mode == "attn":
                # *** THE LIBRARY IS THE ZONE THAT LEAST TOLERATES A MEAN. ***
                # This used to mean-pool unconditionally, even under --pool-mode attn. A library is
                # ~33 cards where one bomb decides the game, so averaging is far more destructive
                # here than on a 3-card board -- the same lossiness that left the value head unable
                # to tell midgame positions apart, applied to the largest zone in the encoding.
                scale = lib_per_card.size(-1) ** 0.5
                if self.lib_ctx is not None:
                    # per library zone, from the scalars and the board's attention blocks (see __init__)
                    lctx = self.lib_ctx(torch.cat([scalars, pooled.reshape(batch, -1)], dim=1).to(self.lib_ctx.weight.dtype))
                    lctx = lctx.view(batch, self.num_lib_zones, -1).to(lib_per_card.dtype)
                    lib_scores = (torch.einsum("bzcp,zp->bzc", lib_per_card, self.lib_query)
                                  + torch.einsum("bzcp,bzp->bzc", lib_per_card, lctx)) / scale
                else:
                    lib_scores = torch.einsum("bzcp,zp->bzc", lib_per_card, self.lib_query) / scale
                if lib_w is not None:
                    lib_scores = lib_scores + torch.log(lib_w.clamp(min=1e-30))
                lib_scores = lib_scores.masked_fill(lib_mask < 0.5, float("-inf"))
                lib_attn = torch.nan_to_num(torch.softmax(lib_scores, dim=2), nan=0.0)
                lib_pooled = torch.einsum("bzc,bzcp->bzp", lib_attn, lib_per_card)
            else:
                lib_sum = (lib_per_card * lib_sw.unsqueeze(-1)).sum(dim=2)
                lib_counts = lib_sw.sum(dim=2, keepdim=True).clamp(min=1.0)
                lib_pooled = lib_sum / lib_counts
            parts.append(lib_pooled.reshape(batch, -1))
            if self.sum_pool:
                # The library is the zone that least tolerates a mean, and equally the one where a
                # COUNT matters most: "how many cards do I have left" is decking, which no
                # normalised pool can express.
                parts.append(((lib_per_card * lib_sw.unsqueeze(-1)).sum(dim=2)
                              / (lib_per_card.size(-1) ** 0.5)).reshape(batch, -1))
        elif self.num_lib_zones > 0:
            width = self.num_lib_zones * (self.hidden_dim // 2) * (2 if self.sum_pool else 1)
            parts.append(torch.zeros(batch, width, device=per_card.device))

        if self.use_format_pool and format_pooled is not None:
            # Already pooled by the caller (see pool_format). This is the path that should normally
            # run -- see that method for why passing raw cards per row is the expensive mistake.
            parts.append(format_pooled if format_pooled.size(0) == batch
                         else format_pooled.expand(batch, -1))
        elif self.use_format_pool and format_pool is not None:
            parts.append(self.pool_format(format_pool).expand(batch, -1)
                         if format_pool.size(0) == 1 else self.pool_format(format_pool))
        elif self.use_format_pool:
            # Declared but not supplied for this call: contribute the same width as zeros so the
            # trunk input stays fixed. Each optional block owns its OWN fallback -- an earlier
            # version let this `elif` chain back to the library block, which then appended
            # library-width zeros on top of an already-appended library vector and blew up the
            # trunk input. Two independent options need two independent branches.
            parts.append(torch.zeros(batch, self.hidden_dim // 2, device=per_card.device))

        parts.append(scalars)
        x = torch.cat(parts, dim=-1)
        h = self.trunk(x)
        if return_cards:
            # (batch, zones*cards, pool_dim) and its validity mask, taken BEFORE the pool -- this is
            # the per-card detail the deck head needs and the trunk vector no longer carries.
            b, z, c, pdim = per_card.shape
            return h, per_card.reshape(b, z * c, pdim), mask.reshape(b, z * c).bool()
        return h

    def forward(
        self,
        zones: torch.Tensor,
        scalars: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        *,
        lib_zones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode_state(zones, scalars, lib_zones=lib_zones)
        logits = self.policy_head(hidden)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask.bool(), -1e9)
        policy = F.softmax(logits, dim=-1)
        value = self.value_head(hidden).squeeze(-1)
        return policy, value

    def belief_logits(self, hidden: torch.Tensor, card_embs: torch.Tensor,
                      step_prior: torch.Tensor | None = None) -> torch.Tensor:
        """Score candidate opponent-hand cards.

        step_prior: (B, K, 2) -- [P(in hand) this net gave at the previous decision, 1.0 if there
        was one]. A hand changes every turn, unlike a decklist, so this is a weaker prior than the
        deck head's -- it says what was believed before the draw/play that just happened, and the
        head has to learn to discount it accordingly. All-zero at the first decision.

        hidden: (B, hidden_dim) trunk encoding of the deciding player's state (excludes opp hand).
        card_embs: (B, K, card_dim) embeddings of the K candidate hidden-pool cards.
        Returns (B, K) logits for P(card is in opponent's hand).
        """
        k = card_embs.size(1)
        h = hidden.unsqueeze(1).expand(-1, k, -1)          # (B, K, hidden_dim)
        if step_prior is None:
            step_prior = card_embs.new_zeros(card_embs.size(0), k, 2)
        x = torch.cat([h, card_embs, step_prior], dim=-1)  # (B, K, hidden_dim + card_dim + 2)
        return self.belief_head(x).squeeze(-1)             # (B, K)

    def deck_params(self, hidden: torch.Tensor, card_embs: torch.Tensor,
                    prior: torch.Tensor | None = None,
                    step_prior: torch.Tensor | None = None,
                    card_ctx: torch.Tensor | None = None,
                    card_ctx_mask: torch.Tensor | None = None,
                    visible: torch.Tensor | None = None
                    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(log_quantity_if_present, presence_logit), both (B, K). A HURDLE model, not one Poisson.

        Read it as: "if this card is in their deck at all, how many copies" and, separately, "is it
        in their deck". E[copies] = P(present) * exp(log_q), which is what deck_predictions returns
        and what decode_decklist consumes.

        hidden: (B, hidden_dim) trunk encoding of the deciding player's state.
        card_embs: (B, K, card_dim) embeddings of the K candidate cards (the set's pool at serve
        time; whatever the sampler chose at train time).
        prior: (B, K, 2) cross-game prior -- [copies observed in an earlier game of this match / 4,
        1.0 if any earlier game exists]. None means game 1 of a match, encoded as all-zero, which
        is the truth rather than a padding value: nothing has been observed yet.
        step_prior: (B, K, 2) within-game prior -- [lambda from THIS net at the previous decision
        / 4, 1.0 if there was a previous decision]. Makes the estimate recursive: each decision
        refines the last rather than re-deriving the decklist from the board alone. All-zero at a
        game's first decision, which is the truth.

        Slot k must mean the SAME CARD in the prior as in card_embs. The dataset guarantees this
        by fixing the candidate order per game (see _deck_row); a per-row shuffle would silently
        feed each card its neighbour's estimate.
        """
        k = card_embs.size(1)
        h = hidden.unsqueeze(1).expand(-1, k, -1)
        if prior is None:
            prior = card_embs.new_zeros(card_embs.size(0), k, 2)
        if step_prior is None:
            step_prior = card_embs.new_zeros(card_embs.size(0), k, 2)
        # visible: (B, K) COUNTS. Encoded as [count/4, seen-at-all] -- the magnitude sets the
        # floor, the flag makes 'seen once' distinct from 'never seen' without relying on the
        # head to resolve 0.25 from 0. All-zero when not supplied, which is the truth for a
        # caller that has no board (and what every pre-2026-08-06 checkpoint was trained on).
        if visible is None:
            vis = card_embs.new_zeros(card_embs.size(0), k, 2)
        else:
            v = visible.to(card_embs.dtype)
            vis = torch.stack([v / 4.0, (v > 0).to(card_embs.dtype)], dim=-1)
        x = self.deck_in(torch.cat([h, card_embs, prior, step_prior, vis], dim=-1))
        if self.use_deck_card_ctx and card_ctx is not None:
            q = self.deck_q(card_embs)                            # (B, K, ctx)
            k = self.deck_k(card_ctx)                             # (B, S, ctx)
            v = self.deck_v(card_ctx)
            att = q @ k.transpose(1, 2) / (q.size(-1) ** 0.5)     # (B, K, S)
            if card_ctx_mask is not None:
                att = att.masked_fill(~card_ctx_mask.unsqueeze(1), float("-inf"))
            att = torch.nan_to_num(torch.softmax(att, dim=-1), nan=0.0)
            x = x + self.deck_ctx(att @ v)
        # After the card-context residual, so it regularises the head's full representation rather
        # than only the part deck_in built. A no-op under .eval(), i.e. at serve and at val.
        out = self.deck_out(self.deck_drop(x))                    # (B, K, 2)
        # log quantity GIVEN PRESENT, and the presence logit. Clamped so exp() cannot run away on
        # a card the head is confident about; 4.0 -> 54 copies, far above any real decklist.
        return out[..., 0].clamp(max=4.0), out[..., 1]

    def deck_predictions(self, hidden: torch.Tensor, card_embs: torch.Tensor,
                         prior: torch.Tensor | None = None,
                         step_prior: torch.Tensor | None = None,
                         card_ctx: torch.Tensor | None = None,
                         card_ctx_mask: torch.Tensor | None = None,
                         visible: torch.Tensor | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        """(expected_copies, p_in_deck), both (B, K), from the hurdle pair.

        expected_copies = P(present) * E[copies | present]. The two views still cannot contradict
        each other -- they share the presence parameter -- but they are no longer forced to be the
        same number, which is what a single Poisson rate imposed.
        """
        log_q, pres = self.deck_params(hidden, card_embs, prior, step_prior,
                                       card_ctx, card_ctx_mask, visible)
        p = torch.sigmoid(pres)
        # Expected copies marginalises over presence. p_in_deck is now the head's OWN estimate
        # rather than 1 - exp(-lambda) forced out of the count -- which was the tie that made
        # "9 copies when present" imply "present with probability ~1".
        return p * log_q.exp(), p

    def score_candidates(
        self,
        hidden: torch.Tensor,
        embedding_matrix: torch.Tensor,
        primary_idx: torch.Tensor,
        primary_feat: torch.Tensor,
        secondary_idx: torch.Tensor,
        secondary_is_player: torch.Tensor,
        secondary_owned: torch.Tensor,
        secondary_feat: torch.Tensor,
        candidate_mask: torch.Tensor,
        plan_feat: torch.Tensor | None = None,
        cand_feat: torch.Tensor | None = None,
        target_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score each candidate action for a spell/combat_attack/combat_block decision.

        hidden: (B, hidden_dim) shared board-state encoding.
        embedding_matrix: (M+1, card_dim) frozen card-name embeddings (see
            dataset.build_embedding_matrix), gathered by primary_idx/secondary_idx.
        primary_idx/primary_feat: (B, C)/(B, C, card_feat_dim) -- the card being cast/attacking/
            blocking with (always the decider's own card, so no ownership flag needed).
        secondary_idx/secondary_feat: (B, C)/(B, C, card_feat_dim) -- the target/defender/
            blocked-attacker. secondary_idx is ignored (embedding_matrix row unused) wherever
            secondary_is_player is 1; self_target_embed/opponent_target_embed is substituted
            instead, selected by secondary_owned.
        secondary_is_player/secondary_owned: (B, C) float {0,1}.
        candidate_mask: (B, C) bool, True for real (non-padding) candidate slots.
        plan_feat: (B, C, plan_feat_dim) mana-plan features (encoding.plan_feat_vector), or None.
            All-zero for candidates carrying no bundled payment. Ignored when the net was built
            without plan_feat_dim, so an older checkpoint is unaffected.
        target_vec: (B, C, pool_dim) each candidate's target slot vector after message passing (target_slot_vectors),
            zero where the target is a player or occupies no slot. REQUIRED when the net was built with target_slot.
        Returns (B, C) logits, masked to -1e9 on padding slots.
        """
        b, c = primary_idx.shape
        primary_emb = embedding_matrix[primary_idx]                    # (B, C, card_dim)
        secondary_card_emb = embedding_matrix[secondary_idx]           # (B, C, card_dim)
        self_emb = self.self_target_embed.view(1, 1, -1).expand(b, c, -1)
        opp_emb = self.opponent_target_embed.view(1, 1, -1).expand(b, c, -1)
        is_player = secondary_is_player.unsqueeze(-1)                  # (B, C, 1)
        owned = secondary_owned.unsqueeze(-1)                          # (B, C, 1)
        player_emb = owned * self_emb + (1.0 - owned) * opp_emb
        secondary_emb = is_player * player_emb + (1.0 - is_player) * secondary_card_emb

        primary_entity = torch.cat([primary_emb, primary_feat], dim=-1)
        secondary_entity = torch.cat([secondary_emb, secondary_feat], dim=-1)
        h = hidden.unsqueeze(1).expand(-1, c, -1)
        parts = [h, primary_entity, secondary_entity,
                 secondary_owned.unsqueeze(-1), secondary_is_player.unsqueeze(-1)]
        if self.cand_feat_dim:
            # REQUIRED once the net was built with it. Feeding zeros for an input the net was
            # TRAINED with is this repo's most expensive bug class -- it produces a plausible wrong
            # score and raises nothing -- so a caller that forgets fails here instead.
            if cand_feat is None:
                raise ValueError(
                    f"this net was built with cand_feat_dim={self.cand_feat_dim} but "
                    f"score_candidates got no cand_feat. Pass the per-candidate action features "
                    f"(forge.azbridge.CandidateFeatures); do NOT substitute zeros.")
            if cand_feat.shape[-1] != self.cand_feat_dim:
                raise ValueError(
                    f"cand_feat is {cand_feat.shape[-1]} wide, net expects {self.cand_feat_dim}. "
                    f"Regenerate data/candidate_layout.txt from the CURRENT forge-bridge build.")
            parts.append(cand_feat)
        x = torch.cat(parts, dim=-1)
        if self.target_slot_proj is not None:
            if target_vec is None:
                raise ValueError("this net was built with target_slot and score_candidates got no target_vec; pass "
                                 "target_slot_vectors(per_card, cand_tslot) -- do NOT substitute zeros")
            z1 = self.candidate_scorer[0](x) + self.target_slot_proj(target_vec)
            logits = self.candidate_scorer[2](self.candidate_scorer[1](z1)).squeeze(-1)
        else:
            logits = self.candidate_scorer(x).squeeze(-1)              # (B, C)
        if self.plan_scorer is not None and plan_feat is not None:
            logits = logits + self.plan_scorer(
                torch.cat([h, plan_feat], dim=-1)
            ).squeeze(-1)                                              # (B, C), 0 at init
        return logits.masked_fill(~candidate_mask.bool(), -1e9)

    @staticmethod
    def target_slot_vectors(per_card: torch.Tensor, cand_tslot: torch.Tensor) -> torch.Tensor:
        """(B, zones*cards, pool) per-card vectors (encode_state(return_cards=True)) and (B, C) flat target slots, -1
        for none -> (B, C, pool), zero where there is no slot."""
        idx = cand_tslot.clamp(min=0).long()
        g = torch.gather(per_card, 1, idx.unsqueeze(-1).expand(-1, -1, per_card.size(-1)))
        return g * (cand_tslot >= 0).unsqueeze(-1).to(g.dtype)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # A checkpoint from before target_slot has no target_slot_proj: load it at ZERO, which is exactly the net it
        # was. Only that key is filled -- any other missing key still fails a strict load.
        if self.target_slot_proj is not None and "target_slot_proj.weight" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["target_slot_proj.weight"] = torch.zeros_like(self.target_slot_proj.weight)
        # The same for lib_ctx: a checkpoint from before it is exactly the net with it at zero.
        if self.lib_ctx is not None and "lib_ctx.weight" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["lib_ctx.weight"] = torch.zeros_like(self.lib_ctx.weight)
        # *** AND NEVER THE REVERSE. *** A net built without lib_ctx handed a checkpoint whose lib_ctx has learned
        # would drop it under strict=False and compute a different function that still scores plausibly.
        if self.lib_ctx is None and "lib_ctx.weight" in state_dict and bool(state_dict["lib_ctx.weight"].any()):
            raise ValueError("this checkpoint has a trained lib_ctx (the library query's context); build the net with "
                             "lib_context=True")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def target_embedding_margin_loss(
        self,
        embedding_matrix: torch.Tensor,
        planeswalker_indices: list[int],
        margin: float = 1.0,
    ) -> torch.Tensor:
        """Hinge penalty keeping the two abstract player-target embeddings well-separated: from
        each other (so "target myself" and "target my opponent" stay distinct) and, for
        opponent_target_embed specifically, from every planeswalker's embedding (so "attack/
        target the opponent directly" doesn't collapse toward "attack/target their planeswalker",
        a distinct, individually-identified board object competing as an alternative target in
        the same decisions)."""
        device = embedding_matrix.device
        self_opp_dist = torch.norm(self.self_target_embed - self.opponent_target_embed, p=2)
        losses = [F.relu(margin - self_opp_dist)]
        if planeswalker_indices:
            idx = torch.tensor(planeswalker_indices, dtype=torch.long, device=device)
            pw_embs = embedding_matrix[idx]
            dists = torch.norm(pw_embs - self.opponent_target_embed.unsqueeze(0), p=2, dim=-1)
            losses.append(F.relu(margin - dists).mean())
        return torch.stack(losses).mean()
