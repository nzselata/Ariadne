"""How does a deck head's output become an exact decklist? Hurdle (presence, quantity) or Poisson rates -> a
`deck_size` multiset of card names (mtg_deckbuild.build's hurdle decode).
"""

from __future__ import annotations

from collections import Counter


BASIC_LANDS = ("plains", "island", "swamp", "mountain", "forest", "wastes")



def decode_decklist_hurdle(
    presence,
    quantity,
    names: list[str],
    deck_size: int = 40,
    max_copies: int = 4,
    rng=None,
    floor: list[int] | None = None,
    greedy: bool = True,
    slack: float = 2.0,
    fixed_size: bool = False,
) -> Counter:
    """Hurdle (presence, quantity) -> an exact `deck_size` multiset.

    *** DO NOT DECODE FROM THE MARGINAL p*q. *** That is the expected number of copies AVERAGED
    OVER WORLDS, and averaging over worlds produces a deck that exists in none of them. On the
    first trained hurdle head, quantity under-counted a basic and presence
    said ~0.4, so the marginal was ~3 -- and the decoded deck came out with 3 Islands and 1 Forest
    against a true 10 and 7, while both halves of the prediction were individually fine. The
    decoded-deck score did not move at all from the single-lambda head it replaced, purely because
    of this step.

    It is the same lesson as `decode`'s argmax warning one level up: a point estimate of a
    distribution is not a draw from it. Here the fix is to resolve the hurdle FIRST -- decide which
    cards are in the deck, then how many of each -- rather than blending the two.

    rng=None gives the MAP-ish deck (take the likeliest cards) for inspection and metrics.
    Pass a Generator to SAMPLE presence, which is what determinization wants: a fresh plausible
    decklist per world, where a basic is 0 or 9 and never 3.
    """
    import numpy as np

    p = np.clip(np.asarray(presence, dtype=np.float64).reshape(-1), 0.0, 1.0)
    q = np.clip(np.asarray(quantity, dtype=np.float64).reshape(-1), 0.0, None)
    if p.size == 0 or deck_size <= 0:
        return Counter()

    if rng is not None:
        # *** SAMPLING IS THE PATH DETERMINIZATION ACTUALLY USES, AND IT IGNORED `slack`. ***
        # This branch used independent Bernoulli(p) per card, so it was a DIFFERENT FUNCTION from
        # the deterministic decode every measurement was taken on -- the slack tuning, worth a lot,
        # never touched it. Bernoulli also leaves the kept-set SIZE uncontrolled: it averages sum(p),
        # and the presence head is under-confident on basics, so a
        # draw can keep far too few cards and decode_decklist then inflates copies to reach 40 --
        # a "world" no real deck resembles.
        #
        # Instead: keep the SAME NUMBER the deterministic rule would (so size stays calibrated),
        # but choose WHICH cards by weighted sampling without replacement. The exponential race
        # below is Efraimidis-Spirakis -- P(item in sample) rises monotonically with p -- which is
        # the same device decode_decklist_split already uses for its ordering jitter. Successive
        # worlds then differ in the marginal cards, which is exactly the variation IS-MCTS wants,
        # without inventing a deck of the wrong shape.
        if fixed_size:
            # Kept for comparison: high recall but badly MIS-CALIBRATED, because a fixed size makes
            # inclusion depend on a card's RANK among its peers rather than its own probability --
            # low-probability cards turned up in many worlds.
            need = max(1, int(np.ceil(deck_size / max(q.mean(), 1.0))))
            n_keep = min(max(1, int(round(need * slack))), p.size)
            keys = rng.random(p.shape) ** (1.0 / np.clip(p, 1e-6, None))
            keep = np.zeros(p.shape, dtype=bool)
            keep[np.argsort(-keys)[:n_keep]] = True
        else:
            # Draw each card independently, which IS a Poisson-binomial draw of the size and leaves
            # every marginal exactly p -- the calibration a fixed size destroys. Then repair ONLY if
            # the draw cannot fill the deck: decode_decklist always emits exactly `deck_size`, so a
            # too-small keep set does not yield a small deck, it yields an INFLATED one (four copies
            # of a card the opponent runs once) -- a world no real decklist resembles. Topping up by
            # the same weighted race keeps the repair in proportion to presence, and because it
            # fires only on infeasible draws the common case keeps its honest marginals.
            keep = rng.random(p.shape) < p
            capacity = float(np.maximum(q[keep], 1.0).sum())
            if capacity < deck_size:
                keys = rng.random(p.shape) ** (1.0 / np.clip(p, 1e-6, None))
                for i in np.argsort(-keys):
                    if capacity >= deck_size:
                        break
                    if not keep[i]:
                        keep[i] = True
                        capacity += max(float(q[i]), 1.0)
    else:
        # Deterministic path: keep the cards whose presence is most credible, taking enough of them
        # to plausibly fill the deck. A fixed 0.5 threshold empties the deck whenever the head is
        # under-confident, which it is on basics -- so select by RANK, not by level.
        #
        # The 2x is deliberate slack, and it was MEASURED, not guessed. Tightening the rule to stop
        # once the kept quantities sum to deck_size gives better basics and a WORSE deck overall,
        # because every real card dropped below the cut is a guaranteed miss while an extra kept
        # card only dilutes. Recall is worth more than sharpness here. Do not re-tighten this
        # without re-running tools/deck_prediction_readout.py.
        need = max(1, int(np.ceil(deck_size / max(q.mean(), 1.0))))
        keep = np.zeros(p.shape, dtype=bool)
        # `slack` is the 2x above. Exposed so the readout can score slack=1.0 as its OWN column:
        # the result that fixed it at 2x confounded two effects, since narrowing the
        # pool both drops real cards AND is what allows a second copy through (see
        # decode_decklist_distinct). Separating them needs the arms side by side on the same rows.
        keep[np.argsort(-p)[: min(max(1, int(round(need * slack))), p.size)]] = True
    if not keep.any():
        keep[np.argmax(p)] = True

    # Inside the kept set the allocation is proportional to QUANTITY ALONE -- presence has already
    # been spent deciding membership, and multiplying it in again would re-deflate exactly the
    # basics this function exists to get right.
    lam = np.where(keep, q, 0.0)
    return decode_decklist(lam, names, deck_size=deck_size, max_copies=max_copies,
                           rng=None, floor=floor, greedy=greedy)



def decode_decklist(
    lam,
    names: list[str],
    deck_size: int = 40,
    max_copies: int = 4,
    rng=None,
    floor: list[int] | None = None,
    greedy: bool = True,
) -> Counter:
    """Poisson rates -> an exact `deck_size` multiset. Counter of name -> copies.

    `greedy` (default True) allocates by largest deficit against the UNSCALED targets rather than
    rescaling them to sum to deck_size. See the block below: rescaling is the deckbuilder's
    measured-worst rule and it is what crushed basic-land counts here.

    `lam` is (K,) expected copies for each of `names`, from PolicyValueNet.deck_predictions.
    `rng` None decodes PROPORTIONALLY (the deterministic point estimate); pass a numpy Generator
    to SAMPLE, which is what IS-MCTS wants -- a fresh plausible decklist per determinization
    rather than the same modal one every simulation.

    `floor` is an OPT-IN per-candidate hard minimum -- DeckPrior.floor_for(names). Those copies are
    placed first and only the remainder is predicted.

    *** LEAVE IT NONE WHENEVER SIDEBOARDING IS POSSIBLE. *** Cards seen in game 1 can be boarded
    out for game 2, so a floor derived from a previous game asserts something that may be false,
    and false in a targeted way: it pins belief to exactly the cards a good opponent just decided
    to cut. Pass it only when the list provably cannot change between games (single-game match, or
    a no-sideboard format). Otherwise let the prior enter through the deck head, which can learn
    how much a previous-game sighting is worth.

    *** DO NOT DECODE BY ARGMAX / TOP-K. ***
    The deckbuilder learned this the expensive way (see build_deck's `decode` docstring): taking
    the mode repeatedly yields copies of the modal outcome rather than a deck drawn from the
    distribution, and a builder calibrated closely to the human land fraction still emitted far too
    many basics. Allocating proportionally to the predicted mass, with a largest-remainder
    correction, is what measured best there and is what this mirrors.

    Basics are exempt from `max_copies` -- a limited deck runs ~9 of one, which is exactly the
    quantity a 4-copy cap would destroy, and it is also the quantity that matters most when
    sampling a library.
    """
    import numpy as np

    lam = np.asarray(lam, dtype=np.float64).reshape(-1)
    if lam.size == 0 or deck_size <= 0:
        return Counter()
    lam = np.clip(lam, 0.0, None)
    cap = np.array([np.inf if n.lower() in BASIC_LANDS else float(max_copies) for n in names])

    # Known copies come off the top; the model only distributes what is left. Clipped to the cap
    # and to deck_size so a corrupt prior cannot demand an impossible deck.
    known = np.zeros(lam.shape) if floor is None else np.minimum(
        np.asarray(floor, dtype=np.float64).reshape(-1), cap)
    if known.sum() > deck_size:
        known = np.floor(known * (deck_size / known.sum()))
    remaining = int(deck_size - known.sum())
    if remaining <= 0:
        return Counter({names[i]: int(c) for i, c in enumerate(known) if c > 0})
    cap = cap - known
    deck_size = remaining

    if rng is not None:
        # Sample counts, then correct to exactly deck_size. Poisson draws are independent, so the
        # total is only deck_size in expectation; the repair below is what makes it exact.
        counts = rng.poisson(lam).astype(np.float64)
    else:
        counts = lam.copy()
    counts = np.minimum(counts, cap)

    total = counts.sum()
    if total <= 0:
        counts = np.full(lam.shape, deck_size / lam.size)
        counts = np.minimum(counts, cap)
    elif greedy:
        # *** GREEDY LARGEST-DEFICIT AGAINST THE UNSCALED TARGETS. ***
        # Rescaling by deck_size/total shrinks every card by the SAME factor. When ~40 kept
        # candidates carry quantities summing to ~80, that halves everything: a basic's predicted
        # copies land far lower before rounding and lower still once presence is
        # folded in. That is the measured symptom -- basic-land error far above that for spells,
        # the only card class losing to a board-blind baseline. Greedy deficit pays the high targets
        # FIRST and lets the tail of one-ofs absorb the remainder, restoring the basics on the
        # measured distribution with the same predictions and the same 40 cards.
        #
        # *** WHY NOT JUST MAKE THE PREDICTION SUM TO THE DECK. ***
        # That is what the deckbuilder does and why it needs no rule like this: its head is a
        # softmax over the pool, so p * target_size IS a composition summing to 40 and allocation is
        # only rounding. This head cannot do that, because a softmax normalises over the CANDIDATE
        # SET and that set is not the same object at train and serve -- 64 sampled candidates while
        # training (the decklist plus negatives drawn from the other seat's deck), the whole ~250
        # card format pool at serve. Per-card independent predictions are invariant to which
        # candidates you score; a softmax is not, so the constraint would mean a different thing in
        # the two places. Same train/serve-mismatch shape this project keeps paying for.
        #
        # The sum constraint is still real information the head is not using -- see the note in
        # losses.deck_count_loss about a sum-consistency term, which CAN be written because the
        # positives in a training row are the complete decklist and therefore do sum to exactly 40.
        #
        # NOTE on the deckbuilder's numbers: its 9.4-vs-17.2 lands result is NOT evidence about
        # allocation. train_deckbuild_limited's `--prefix-dist` docstring records the actual cause --
        # under the default uniform prefix cut, k=0 (the whole-deck composition, the hardest and
        # most load-bearing prediction) received a sliver of the training signal, so p^(0) put far
        # less mass on basics than humans do. The rule was fine; the prediction it consumed was
        # undertrained. The evidence for greedy here is the direct measurement above, not that.
        # Scale UP when the targets under-fill the deck, never down. If the predicted quantities
        # sum to less than deck_size, greedy still has to place the surplus, and picking by largest
        # deficit hands it to whatever is left -- including cards the model put at ~0, which is how
        # a boarded-out card came back as a 1-of. Scaling up keeps every card's SHARE while giving
        # the deck something legitimate to fill with. Scaling DOWN is the apportion bug and is
        # exactly what this branch exists to avoid, so it is one-directional on purpose.
        if total < deck_size:
            counts = counts * (deck_size / total)
        counts = np.minimum(counts, cap)
        alloc = np.zeros(lam.shape)
        for _ in range(int(deck_size)):
            deficit = np.where(alloc < cap, counts - alloc, -np.inf)
            i = int(np.argmax(deficit))
            if not np.isfinite(deficit[i]):
                break
            alloc[i] += 1.0
        counts = alloc
    else:
        counts = counts * (deck_size / total)
        counts = np.minimum(counts, cap)

    # Largest remainder: floor everything, then hand the shortfall to the biggest fractions. Keeps
    # the integer deck as close to the predicted shares as rounding allows.
    base = np.floor(counts).astype(np.int64)
    short = deck_size - int(base.sum())
    if short > 0:
        room = base < cap
        order = np.argsort(-(counts - base) * room)
        for i in order:
            if short <= 0:
                break
            if room[i]:
                base[i] += 1
                short -= 1
                room[i] = base[i] < cap[i]
    elif short < 0:
        order = np.argsort(counts - base)
        for i in order:
            if short >= 0:
                break
            if base[i] > 0:
                base[i] -= 1
                short += 1
    base = base + known.astype(np.int64)
    return Counter({names[i]: int(c) for i, c in enumerate(base) if c > 0})
