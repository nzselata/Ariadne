"""Loss functions and checkpoint writing for the policy-value net.

Imported by mtg_deckbuild.train_deckbuild_limited (deck_count_loss). This file was mtg_az/train.py until
2026-08-02, when its own train_epoch/eval_epoch/parse_args/main were deleted: nothing had
invoked them in a long time (train_large has its own run_epoch), yet the module kept a
__main__ block, an argparse parser and a "Train policy-value network from self-play replays"
docstring, so it read as a working entry point. Running it would have failed on a
--embed-checkpoint path that cannot load any encoder this project still trains -- the same
footgun removed from train_large in 0054e4b. Renamed so the filename stops advertising a
trainer that is not here.
"""

from __future__ import annotations

from pathlib import Path

import torch

from mtg_az.layout import LAYOUT_HASH
import torch.nn.functional as F

from mtg_az.network import PolicyValueNet

# Imported, not redefined. This file carried its own `MAX_ACTIONS = 512` that nothing read (only a
# docstring mentioned it), which is one edit away from becoming a real second source of truth.
from mtg_az.encoding import MAX_ACTIONS  # noqa: F401 (re-exported for this module's docstring)


def shape_policy_target(
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mode: str = "visits",
    tie_margin: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reshape a recorded visit-count target, and say which rows still carry information.

    *** WHY THIS EXISTS: AT LOW SIM COUNTS THE TARGET IS MOSTLY SAMPLING NOISE. ***
    The recorded `policy_target` is the root visit distribution, NORMALISED. The self-play loop
    collects at 3 simulations, so a target is `(2/3, 1/3)` or `(1/3, 1/3, 1/3)` -- most 3-sim
    decisions have a visit total of exactly 3. Cross-entropy is
    minimised by MATCHING that distribution, so the trainer correctly learns to be nearly
    indecisive, and the argmax of a fitted near-uniform distribution is close to a coin flip.
    On iteration 1, held-out top-1 agreement fell while entropy nearly doubled, and the retrained
    net lost most paired games to the net it resumed from (mirrored with the roles swapped).

    Worse, at 3 sims PUCT spends its visits where the PRIOR points, so the visit distribution is
    approximately the net's own prior plus noise -- training on it is close to self-distillation
    through a noisy channel, which is why each iteration flattens further.

    `mode`:
      visits -- the recorded distribution, unchanged. The historical behaviour.
      argmax -- one-hot on the move search actually chose. Keeps search's DECISION (which is good:
                search beats the raw policy clearly in paired games at 3 sims) and discards its visit
                SPREAD (which at this budget is noise).

    `tie_margin` drops rows where the top two entries are within the margin -- a `(1/3, 1/3, 1/3)`
    row states only that search could not separate the options in three visits, so it contributes
    gradient without information. Rows are returned as a weight, not deleted, so batch shapes and
    the loss denominator stay honest.

    *** THIS IS NOT THE REAL FIX, AND SHOULD NOT BE MISTAKEN FOR IT. ***
    Genuine smoothing -- "these two moves evaluate nearly the same" -- lives in the
    per-child Q values, not in three visit counts. Q is NOT recorded (replays store only the
    normalised visit vector), so completed-Q / Gumbel-style targets need a recorder change and
    fresh collection; AZSearch.last_root_stats now exposes them so the next corpus can carry them.
    `argmax` is the best that can be done with the corpus already on disk.

    Returns (shaped_target, row_weight) both detached from the caller's tensor.
    """
    if mode not in ("visits", "argmax"):
        raise ValueError(f"unknown policy target mode {mode!r}")
    valid = valid_mask.bool()
    tgt = target.masked_fill(~valid, 0.0)
    row_weight = torch.ones(tgt.shape[0], device=tgt.device, dtype=tgt.dtype)

    if tie_margin > 0.0:
        # Top two among VALID entries. A row with fewer than two valid options cannot be a tie.
        filled = tgt.masked_fill(~valid, float("-inf"))
        top2 = filled.topk(min(2, filled.shape[-1]), dim=-1).values
        if top2.shape[-1] < 2:
            gap = torch.full((tgt.shape[0],), float("inf"), device=tgt.device, dtype=tgt.dtype)
        else:
            gap = top2[:, 0] - top2[:, 1]
            gap = torch.where(torch.isfinite(gap), gap,
                              torch.full_like(gap, float("inf")))
        row_weight = torch.where(gap < tie_margin, torch.zeros_like(row_weight), row_weight)

    if mode == "argmax":
        idx = tgt.masked_fill(~valid, float("-inf")).argmax(dim=-1, keepdim=True)
        tgt = torch.zeros_like(tgt).scatter_(1, idx, 1.0)
        # A row with no valid entry at all would otherwise get a one-hot on slot 0.
        tgt = tgt * valid.to(tgt.dtype)

    return tgt.detach(), row_weight.detach()


def policy_entropy(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    row_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean entropy of the masked policy distribution -- add it to the loss with a NEGATIVE weight
    to keep the policy from collapsing.

    This is the knob that replaces the smoothing `--policy-target argmax` throws away, and keeping
    the two separate is the point: the TARGET should say which move search chose, and a separate
    term should say how confident the net is allowed to be. Learning confidence from three visit
    counts conflates them, which is how iteration 1 ended up flat AND wrong at the same time.

    Note the serving side already has its own knob (`az_prior_temperature`, plumbed into AZSearch),
    so PUCT exploration can be widened WITHOUT baking flatness into the weights. Prefer that for
    exploration; use this only if the net itself saturates.
    """
    valid = valid_mask.bool()
    masked = logits.masked_fill(~valid, -1e9)
    logp = F.log_softmax(masked, dim=-1)
    p = logp.exp()
    ent = -(p * logp.clamp(min=-1e9)).masked_fill(~valid, 0.0).sum(dim=-1)   # (B,)
    real = valid.sum(dim=-1) > 1
    w = torch.ones_like(ent) if row_weight is None else row_weight
    w = w * real.to(ent.dtype)
    denom = w.sum()
    if float(denom) <= 0:
        return ent.sum() * 0.0
    return (ent * w).sum() / denom


def policy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    legal_mask: torch.Tensor,
    exclude: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy against recorded move targets over legal actions, EXCLUDING forced steps.

    Most recorded steps have a single legal move; under masked softmax those carry a hard 1.0
    target and contribute exactly zero gradient, but they dominate the batch and flatten/dilute the
    policy-loss signal. We restrict the loss to genuine (>1 legal move) decisions so it reflects
    learning on the choices that matter.

    `exclude` (optional, (B,) bool): rows to drop regardless of legal-move count -- used to keep
    spell/combat_attack/combat_block samples out of the flat MAX_ACTIONS head's loss once they're
    covered by network.score_candidates instead (see candidate_policy_loss)."""
    masked_logits = logits.masked_fill(~legal_mask.bool(), -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    per_sample = -(target * log_probs).sum(dim=-1)          # (B,)
    real = legal_mask.bool().sum(dim=-1) > 1                # (B,) genuine multi-option decisions
    if exclude is not None:
        real = real & ~exclude.bool()
    denom = real.sum()
    if denom == 0:
        return per_sample.sum() * 0.0                       # no real decisions in batch -> no signal
    return per_sample[real].sum() / denom


def candidate_policy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    cand_mask: torch.Tensor,
    is_candidate: torch.Tensor,
    row_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy over network.score_candidates' output for spell/combat_attack/combat_block
    decisions, mirroring policy_loss's "genuine decisions only" restriction: a row only counts if
    it actually is one of those decision types AND has more than one legal candidate.

    `row_weight` (B,) scales individual rows before averaging, and the denominator is the WEIGHT
    SUM rather than the row count -- so a weight of 1.0 everywhere is exactly the unweighted loss
    and the scale of the term does not move when weights are introduced. Without that, raising a
    weight would silently raise the policy term's share against value/belief and confound the
    experiment with a learning-rate change.

    Added for the blocking investigation: information, wiring, net-sensitivity and teacher-noise
    were all eliminated as causes, leaving loss geometry -- blocks are a minority action inside a
    minority decision type, the ranking is intact (MRR flat) while the net passed far more often
    than the teacher."""
    masked_logits = logits.masked_fill(~cand_mask.bool(), -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    per_sample = -(target * log_probs).sum(dim=-1)
    n_real = cand_mask.bool().sum(dim=-1)
    real = is_candidate.bool() & (n_real > 1)
    if not bool(real.any()):
        return per_sample.sum() * 0.0
    if row_weight is None:
        return per_sample[real].sum() / real.sum()
    w = row_weight[real]
    denom = w.sum()
    if float(denom) <= 0:
        return per_sample.sum() * 0.0
    return (per_sample[real] * w).sum() / denom


def value_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def save_model(
    path: Path,
    net: PolicyValueNet,
    optimizer,
    epoch: int,
    metrics: dict,
    *,
    candidate_scoring_trained: bool = False,
    lib_context_trained: bool = False,
    run_config: dict | None = None,
) -> None:
    """`run_config` records HOW the run was configured, which is what makes two checkpoints'
    metrics comparable at all.

    *** WITHOUT IT THE STORED `metrics` CANNOT BE COMPARED ACROSS RUNS. ***
    `value_loss` is plain MSE against the discounted MC return, so its scale is fixed by `gamma`
    and by whether TD(lambda) targets were used; `policy` only means the same thing if two runs
    share a replay corpus and a val split. A comparison against older attn runs died exactly here
    -- the checkpoints kept architecture and metrics but not gamma, td_lambda or the replay dirs, so
    a large apparent value-loss gap could not be attributed to the model rather than
    to the targets. Keyword-only and optional, so existing callers keep working and simply store
    None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            # The encoder layout this net was TRAINED at. net_io refuses a checkpoint whose layout
            # disagrees with the encoder about to run: the weights address feature slots by
            # position, so a moved slot silently repoints every one of them. See mtg_az/layout.py.
            "layout_hash": LAYOUT_HASH,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "card_dim": net.card_dim,
            "max_actions": net.max_actions,
            "num_zones": net.num_zones,
            "scalar_dim": net.scalar_dim,
            "hidden_dim": net.hidden_dim,
            "trunk_depth": net.trunk_depth,
            "card_feat_dim": net.card_feat_dim,
            "pool_mode": getattr(net, "pool_mode", "mean"),
            "num_lib_zones": getattr(net, "num_lib_zones", 0),
            "plan_feat_dim": getattr(net, "plan_feat_dim", 0),
            "candidate_scoring_trained": candidate_scoring_trained,
            "lib_context_trained": lib_context_trained,
            "run_config": run_config,
        },
        path,
    )



def deck_count_loss(
    log_quantity: torch.Tensor,
    presence_logit: torch.Tensor,
    true_counts: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """HURDLE NLL of the opponent's decklist: is each card in it, and if so how many copies.

    log_quantity:   (B, K) log E[copies | present], from PolicyValueNet.deck_params.
    presence_logit: (B, K) logit of P(card is in their deck), same call.
    true_counts: (B, K) actual copies in the opponent's 40 -- 0 for most of the pool.
    mask:        (B, K) 1 where the slot is a real candidate, 0 for padding.

    WHY BOTH TERMS, AND NOT ONE POISSON RATE. Presence alone throws away the difference between one
    copy of a bomb and nine Mountains, which is most of what a decklist is -- sampling a library for
    determinization needs the count, not the membership. But a single Poisson rate, which this used
    to be, cannot carry the count either: the truth for a basic land is 0 when the opponent is off
    that colour and many when they are on it, and one lambda fitted to both converges to the MEAN
    -- a number that is never the right answer, and one that samples a few Mountains during
    determinization when real decks have none or many. The head this replaced predicted a lambda for
    basics far below their true mean, and barely separated them from spells.

    The hurdle split also matches where the two signals live. PRESENCE is nearly all board evidence
    (a Forest in play says they are green). QUANTITY is nearly all card identity (basics are ~9,
    spells are ~1, almost regardless of the game). One parameter made those gradients compete.

    Each term is normalised by its OWN denominator, so neither the padding nor the roughly 2:1
    absent-to-present ratio changes the scale of the other -- the same trap candidate_policy_loss's
    row_weight normalisation exists to avoid.
    """
    log_q = log_quantity.clamp(max=4.0)
    q = log_q.exp()
    present = (true_counts > 0).to(q.dtype)
    m = torch.ones_like(q) if mask is None else mask.to(q.dtype)

    # --- HURDLE TERM 1: is this card in their deck at all? Every masked candidate votes.
    pres_nll = F.binary_cross_entropy_with_logits(presence_logit, present, reduction="none")

    # --- HURDLE TERM 2: given that it IS, how many copies? ZERO-TRUNCATED Poisson, over the
    # PRESENT cards only. The truncation is not a detail: a plain Poisson fitted to the positives
    # would still have to explain the mass it puts at k=0, which drags q down -- reintroducing in
    # miniature the exact averaging that made the single-lambda head predict far too few copies of
    # a basic.
    #   -log ZTP(k; q) = q - k*log q + lgamma(k+1) + log(1 - e^-q)
    qc = q.clamp(min=1e-4)                       # log(1-e^-q) -> -inf as q -> 0
    count_nll = (qc - true_counts * log_q + torch.lgamma(true_counts + 1.0)
                 - torch.log(-torch.expm1(-qc)))

    # *** NORMALISED SEPARATELY, AND THAT IS THE POINT. ***
    # A row carries ~20 present cards against ~44 absent ones. Under one shared denominator the
    # absent majority dominated every gradient, and because a single lambda served both questions
    # their downward pull landed on the COUNT as well. Splitting the denominators means the absent
    # cards now speak only to presence, where they belong, and can no longer suppress "a basic land
    # is nine copies".
    # NOT YET USED, but the constraint is real and worth recording where it belongs: a decklist is
    # EXACTLY deck_size cards, and nothing in this loss knows that. The head makes K independent
    # per-card judgements that are free to sum to anything. A sum-consistency term
    #     (sum_i sigmoid(pres_i) * exp(log_q_i) - deck_size)^2
    # is well defined at training time SPECIFICALLY because _deck_row puts the opponent's entire
    # decklist in the positives (a 40-card limited deck has ~18-23 distinct cards, well under
    # DECK_MAX_CAND=64), so the positives already sum to exactly deck_size and the negatives should
    # contribute ~0. It is NOT free at serve: the candidate set there is the whole format pool, so
    # hundreds of negatives each leaking a little expected mass would fabricate phantom cards.
    # Adding the term would therefore also be a calibration test of presence on negatives. Left out
    # until the head beats its baseline on the metrics that exist, so the change is attributable.
    pres_term = (pres_nll * m).sum() / m.sum().clamp(min=1.0)
    pm = present * m
    count_term = (count_nll * pm).sum() / pm.sum().clamp(min=1.0)
    return pres_term + count_term
