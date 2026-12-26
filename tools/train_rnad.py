"""Train the gameplay policy with R-NaD on a Java-generated self-play corpus.

Ported from the sibling Root trainer (`TabletopGames/tools/train_root.py`); the math lives in
`mtg_az/rnad.py` and is guarded by `tests/test_rnad.py`, where every identity is checked against
the SHIPPED function and verified to FAIL on the corresponding known-bad implementation.

WHAT THIS IS, IN ONE PASS PER GENERATION:

  1. TARGETS (no grad). Forward the online net for the policy and the TARGET net for the value.
     Build the regularised reward, run v-trace per (game, seat) over that seat's own decisions,
     and keep the per-row `correction`.
  2. GRADIENT. All-actions NeuRD on
         q_vr(a) = -eta * log(pi(a)/pi_reg(a))  +  1{a == taken} * correction
     plus a value loss on the v-trace target.

V(o) is deliberately absent from q_vr: `neurd_advantage` subtracts sum_b pi(b) q_vr(b), so a term
identical across actions cancels there exactly.

THE ANCHOR LOG-PROBS ARE PRECOMPUTED ONCE PER GENERATION, ragged, one float per candidate. That is
the sibling's main throughput decision and it applies here for the same reason: re-forwarding two
frozen networks on every training batch is what an ONLINE implementation has to do, and we have the
corpus sitting on disk.

BELIEF AND DECK HEADS ARE NOT TRAINED (decided 2026-09-06). Policy-only R-NaD gives them no loss.
Policy and value gradients regularize them, so this is
a real loss of that regularisation and not a free simplification -- they are excluded from the
optimiser rather than left to receive zero gradient, so the choice is visible in the parameter
count rather than silent.

THE POLICY LOSS VALUE IS NOT A DIAGNOSTIC. NeuRD's loss is `logit * stop_grad(force)`: a surrogate
whose VALUE is arbitrary and whose GRADIENT is the update. Read the reported advantage and entropy,
never the loss.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az import rnad                                            # noqa: E402
from mtg_az.candidate_layout import cand_feat_dim                  # noqa: E402
from mtg_az.layout import LAYOUT_HASH                              # noqa: E402
from mtg_az.network import PolicyValueNet                          # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus, GRAD_BATCH_CELLS        # noqa: E402
from mtg_az.rnad_feed import NetFeed                               # noqa: E402
from mtg_az import train_speed                                     # noqa: E402

# *** DECISION TYPES WHOSE CANDIDATES ARE TIED, so their logits are ONE shared function. ***
# Every gameplay decision is one categorical from
# the one candidate scorer -- no split heads, no mulligan head, no Gaussian or ordinal numbers. But
# in these types every non-pass candidate reaches the scorer with byte-identical inputs (modes,
# optional costs, types, colours carry only the host card or nothing; a number carries no number),
# so the candidates share one logit and the decision is a structured function of ~2 values. NeuRD's
# per-logit forces are defined for free logits; the exact policy gradient is the unbiased estimator
# for the parametric case (tools/factored_build.land_exact_loss, tests/test_land_update.py). Rare
# rows; the fix that matters is giving those candidates distinguishing inputs.
EXACT_TYPES_DEFAULT = ("mode", "optional_cost", "type", "colors", "color", "number", "replacement")


# --------------------------------------------------------------------------- net

def build_net(corpus, feed, device, trunk_depth: int = 3,
              hidden_dim: int = 1024) -> PolicyValueNet:
    """*** THE NET SIZE IS A CHOICE, AND IT WAS PREVIOUSLY AN INHERITED DEFAULT. ***

    This built PolicyValueNet at the CLASS defaults -- the small hidden width and trunk depth --
    because nothing passed anything. The AlphaZero trainer this project ran before the port used a
    wider, deeper net, with the comment "Bigger net for the bigger dataset", and that pipeline beat
    Forge. Running R-NaD at a fraction of that capacity and
    concluding from a plateau that the algorithm had converged confused the net with the method.
    So the defaults here now match the trainer whose result we are trying to reach.

    Java reads the trunk depth from the weight file, so a deeper net loads without a code change --
    but that was only true after Net.java stopped hardcoding trunk.0 and trunk.2, which would have
    silently dropped the third layer and made the actor a different function from the trainer.
    """
    return PolicyValueNet(
        hidden_dim=hidden_dim,
        card_dim=feed.card_dim,
        max_cards_per_zone=int(corpus.fmt["max_cards"]),
        num_zones=int(corpus.fmt["num_zones"]),
        scalar_dim=corpus.n_scalars,
        card_feat_dim=corpus.card_feat_dim,
        num_lib_zones=int(corpus.fmt["num_lib_zones"]),
        cand_feat_dim=cand_feat_dim(),
        card_edges=True,
        trunk_depth=trunk_depth,
        # ATTENTION POOLING, not the mean default. The Java actor requires zone_query/lib_query
        # (Net.<init> dereferences their shapes unconditionally), so a mean-pooled net exports a
        # file the actor cannot load -- and it fails at load with a NullPointerException on a
        # shape lookup rather than anywhere informative.
        pool_mode="attn",
        # The candidate scorer reads each target's slot after message passing (PolicyValueNet.target_slot). A
        # checkpoint from before it loads with the projection at zero, so every older net is unchanged.
        target_slot=True,
        # The library query's context (PolicyValueNet.lib_ctx): zero-initialised, loaded at zero from a checkpoint
        # without it, so every older net is unchanged until training moves it.
        lib_context=True,
    ).to(device)


def trained_parameters(net: PolicyValueNet):
    """Everything except the belief and deck heads. See the module docstring."""
    skip = tuple(n for n, _ in net.named_parameters()
                 if n.startswith("belief") or n.startswith("deck"))
    return [p for n, p in net.named_parameters() if n not in skip], skip


def load_critic(args, corpus, feed) -> None:
    """--critic PATH: a value net (same architecture) that supplies V to v-trace, set on
    args.critic_net. Its policy head is never read. Frozen, unless --critic-train: then main() gives it
    its own optimiser and train_generation fits its value head and trunk to the value targets."""
    args.critic_net = None
    if getattr(args, "critic", None) is None:
        return
    c = build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
    c.load_state_dict(torch.load(args.critic, map_location=args.device,
                                 weights_only=False)["model_state_dict"])
    c.eval()
    if not getattr(args, "critic_train", False):
        for p in c.parameters():
            p.requires_grad_(False)
    args.critic_net = train_speed.compile_heads(c, getattr(args, "compile", True))


def heads(net, feed, d):
    """(candidate logits, value) for one device batch. Compiled when the trainer attached it (train_speed.compile_heads)."""
    fast = getattr(net, "_az_heads", None)
    if fast is not None:
        # the card-id form of the zones (network.CardSlots): the same function, without the dense card blocks
        return fast(feed.zone_slots(d), d["scalars"], feed.lib_slots(d), feed.card_edges(d), d["cand_tslot"],
                    feed.candidate_args(d))
    hidden, per_card, _ = net.encode_state(feed.zones(d), d["scalars"], lib_zones=feed.lib_zones(d),
                                           card_edges=feed.card_edges(d), return_cards=True)
    tv = net.target_slot_vectors(per_card, d["cand_tslot"]) if net.target_slot_proj is not None else None
    logits = net.score_candidates(hidden, target_vec=tv, **feed.candidate_args(d))
    value = net.value_head(hidden).squeeze(-1)
    return logits, value


# --------------------------------------------------------------------------- checkpoint

def round_trunk0_bf16_(net) -> float:
    """Round the trunk's FIRST layer to bf16, in place, and return the largest change.

    *** THIS IS WHAT MAKES THE JAVA ACTOR'S bf16 LAYER EXACT RATHER THAN APPROXIMATE. ***
    That layer is trunkIn x hidden -- the majority of the net's parameters -- and it
    is bandwidth-bound in the actor, so Java holds it in 16 bits. If only Java rounded, the actor
    and the trainer would be DIFFERENT NETS: mu is recorded by Java and pi recomputed here, and the
    whole loop rests on pi/mu = 1 (onpolicy_dev 4.5e-05 today). bf16 carries ~3 decimal digits, so
    a one-sided rounding would push that toward 1e-3 and make v-trace's ratios real instead of 1 --
    the exact condition assert_on_policy exists to catch.

    Rounding HERE, before the checkpoint is written, means the exported .bin and the checkpoint the
    next generation loads hold identical bf16-representable values, both sides do fp32 arithmetic
    over them, and the invariant is untouched. Round-to-nearest-even via torch.bfloat16; Java's
    Linalg.floatToBf16 implements the same rule, and Net reports its max reconstruction error at
    load, which must be 0.0.
    """
    w = None
    for name, p_ in net.named_parameters():
        if name.endswith("trunk.0.weight") or name == "trunk.0.weight":
            w = p_
            break
    if w is None:
        return 0.0
    with torch.no_grad():
        before = w.detach().clone()
        w.copy_(w.to(torch.bfloat16).to(w.dtype))
        return float((w - before).abs().max())


# The weight matrices the Java actor holds in bf16 when they are exactly representable (Net: cpW0b ... candW2b, and
# every trunk layer). Keep this list and Net's twins in step: a layer rounded here but not twinned there only wastes the
# rounding; one twinned there but not rounded here stays fp32 in Java, because Net twins exact layers only.
BF16_LAYERS = ("card_proj.0.weight", "card_proj.2.weight", "edge_proj.weight", "policy_head.weight",
               "value_head.0.weight", "value_head.2.weight", "candidate_scorer.0.weight", "candidate_scorer.2.weight")


def round_big_bf16_(net) -> dict:
    """Round every layer the Java actor holds in bf16 (every trunk layer plus BF16_LAYERS), in place; returns the
    largest change per layer.

    *** WHY EVERY BIG LAYER, NOT ONLY TRUNK LAYER 0. *** Many game threads share one net's weights, and once the
    working set spills out of L3 the fp32 kernels wait on memory; bf16 halves the bytes. Java only switches a layer to
    bf16 when it is EXACTLY representable, so it is this rounding -- done before the checkpoint is written, like
    round_trunk0_bf16_ -- that lets it switch while the actor and the trainer stay the same net (pi/mu = 1).
    """
    out = {}
    with torch.no_grad():
        for name, p_ in net.named_parameters():
            base = name.split("module.")[-1]
            if (base.startswith("trunk.") and base.endswith(".weight")) or base in BF16_LAYERS:
                before = p_.detach().clone()
                p_.copy_(p_.to(torch.bfloat16).to(p_.dtype))
                out[base] = float((p_ - before).abs().max())
    return out


def save_checkpoint(net, corpus, args, out: Path, stats: dict | None = None,
                    opt=None) -> None:
    """*** THE CHECKPOINT MUST SATISFY net_io's CONTRACT, not a private one. ***

    tools/export_weights.py rebuilds the net from these fields before loading the tensors, so a
    checkpoint that omits them constructs a DIFFERENTLY SHAPED net and then loads into it with
    strict=False -- which silently drops every mismatched tensor and exports a partly random actor.
    The key is `model_state_dict` for the same reason. It lives in a function because
    tools/mint_rnad_net.py writes the generation-0 net and a second copy of this payload is exactly
    the drift this project has paid for before.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    round_big_bf16_(net)
    torch.save({
        "model_state_dict": net.state_dict(),
        # *** ADAM'S MOMENTS ARE RUN STATE, NOT GENERATION STATE. ***
        # A generation is ~700 steps and Adam's second moment has a time constant of
        # 1/(1-beta2) = 1000, so an optimiser rebuilt each generation NEVER reaches steady state:
        # every generation re-pays the bias-correction transient and the run behaves like a series
        # of restarts rather than one descent. R-NaD upstream is a single continuous process; the
        # only reason this one is chopped into subprocesses is the JVM, which is not a reason to
        # reset the optimiser.
        "optimizer_state_dict": opt.state_dict() if opt is not None else None,
        "layout_hash": LAYOUT_HASH,
        "card_matrix": corpus.fmt.get("card_matrix"),
        "hidden_dim": net.hidden_dim if hasattr(net, "hidden_dim") else args.hidden_dim,
        "trunk_depth": args.trunk_depth,
        "card_feat_dim": corpus.card_feat_dim,
        "scalar_dim": corpus.n_scalars,
        "num_zones": int(corpus.fmt["num_zones"]),
        "num_lib_zones": int(corpus.fmt["num_lib_zones"]),
        "cand_feat_dim": cand_feat_dim(),
        "max_cards_per_zone": int(corpus.fmt["max_cards"]),
        "pool_mode": "attn",
        # card_edges lives in run_config because that is where build_net_from_payload reads it
        # the settings only: a loaded net hung on args (the critic) is not a setting, and its compiled heads do not pickle
        "run_config": dict({k: (str(v) if isinstance(v, Path) else v)
                            for k, v in vars(args).items()
                            if not isinstance(v, (torch.nn.Module, torch.optim.Optimizer))}, card_edges=True),
        "stats": stats or {},
    }, out)


# --------------------------------------------------------------------------- anchor

@torch.no_grad()
def anchor_log_probs(anchor, corpus, feed, rows, batch_size, device):
    """log pi_reg(a) for EVERY candidate of every row, from one frozen net, stored ragged.

    `anchor=None` means a UNIFORM reference, log(1/n_legal). Leaving it uniform forever is what
    collapsed the sibling's first policy to exactly uniform, so the loop always passes one: at
    generation 0 the reference is the MINTED initial net, which makes log(pi/pi_reg) exactly zero
    at the first step. Uniform remains available for a corpus whose actor is not a checkpoint we
    hold, and it is a near-miss rather than a right answer -- a freshly initialised net is close to
    uniform but is not uniform.
    """
    out = np.zeros(corpus.n_cand_total, dtype=np.float32)
    for b in corpus.iter_batches(np.sort(rows), batch_size, shuffle=False):
        d = b.to_torch(torch, device)
        mask = d["cand_mask"]
        if anchor is None:
            n_legal = mask.sum(-1, keepdim=True).clamp(min=1.0)
            lp = torch.log(1.0 / n_legal).expand_as(mask)
        else:
            logits, _ = heads(anchor, feed, d)
            lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
        lp = torch.nan_to_num(lp, neginf=0.0).float().cpu().numpy()
        for i, row in enumerate(b.row):
            lo, n = corpus.cand_off[row], corpus.n_cand[row]
            out[lo:lo + n] = lp[i, :n]
    return out


def ragged_gather(table, corpus, rows, k) -> np.ndarray:
    """Ragged per-candidate table -> the (B, K) padded shape a batch uses."""
    out = np.zeros((len(rows), k), dtype=np.float32)
    for i, row in enumerate(rows):
        lo, n = corpus.cand_off[row], corpus.n_cand[row]
        out[i, :n] = table[lo:lo + n]
    return out


# --------------------------------------------------------------------------- policy loss

def gate_floor_of(args):
    """The floor gate's budget, or None for the reference's centred-logit band.

    The fallback for a Namespace built without `gate` is the REFERENCE gate, so an old caller keeps
    its old behaviour bit for bit; the CLI default is the floor (see --gate).
    """
    return args.gate_floor if getattr(args, "gate", "centred") == "floor" else None


def rule_rows(corpus, rows):
    """Which of `rows` a rule, not the policy, picked (RnadCorpus.by_rule); none for a corpus without it."""
    br = getattr(corpus, "by_rule", None)
    return np.zeros(len(rows), dtype=bool) if br is None else br[rows]


def policy_loss(logits, d, rows, corpus, corr, lp_reg, args, stats=None, exact_rows=None):
    """The policy half of one batch's loss, EXACTLY as the trainer runs it.

    A function, not inline code in train_generation, because tools/grad_snr.py must compute the
    same gradient: a signal measurement taken on a re-derived copy of the update agrees with itself
    whatever the trainer does.

    Rows NOT in `exact_rows` take all-actions NeuRD on

        q_vr(a) = -eta * log(pi(a)/pi_reg(a))  +  1{a == taken} * correction

    Rows in `exact_rows` (a (B,) bool tensor, or None) take the EXACT policy gradient of the
    regularised objective instead,

        -is_c * A * log pi(taken)  +  eta * KL(pi || pi_reg),     A = correction * mu

    where `correction` already carries 1/mu, so A is the v-trace advantage of the sampled action.
    That is tools/factored_build.land_exact_loss, per row. NeuRD is unbiased only when every action
    has its own free logit; where a decision's logits are a STRUCTURED function of shared
    parameters, its per-logit forces squeezed through the chain rule are biased (a constant
    advantage moves them -- tests/test_land_update.py) and the exact form is the right estimator.
    Which decision types those are is EXACT_TYPES_DEFAULT (see the comment above it).

    Both halves are means over the batch's rows, so a batch mixing the two is the row-weighted sum.
    `stats` receives neurd_loss's gate counters plus this call's `q_vr`.
    """
    mask = d["cand_mask"]
    if lp_reg is None:
        # Reference IS the net (grad_snr's anchor == init): the core binds pi_reg to the net's own log-probs.
        ref_lp = None
    else:
        ref_lp = torch.as_tensor(ragged_gather(lp_reg, corpus, rows, mask.shape[1]),
                                 device=logits.device)
    c = torch.as_tensor(corr[rows], device=logits.device)
    rule = torch.as_tensor(rule_rows(corpus, rows), device=logits.device)
    ex = exact_rows.to(torch.bool) if exact_rows is not None else torch.zeros_like(rule, dtype=torch.bool)
    # Eager on purpose: compiled through train_speed it was exact and several times SLOWER per row.
    loss, q_vr, rows_forced, rows_blocked, blocked, adv = _policy_core(
        logits, mask, d["chosen"], d["mu"], ref_lp, c, rule, ex,
        float(args.eta), float(args.neurd_clip), float(args.neurd_threshold), gate_floor_of(args),
        bool(getattr(args, "no_is_c", False)))
    if stats is not None:
        stats["q_vr"] = q_vr                     # this call's, for the |adv| readout
        # The gate counters cover the NeuRD rows only, as they always have: the trainer bins them by the
        # decision types of b.row[~exact].
        nm = ~ex
        stats["rows_forced"] = rows_forced[nm]
        stats["rows_blocked"] = rows_blocked[nm]
        stats["blocked_mask"] = blocked[nm]
        stats["adv"] = adv[nm]
        stats["gate_forced"] = stats.get("gate_forced", 0) + int(stats["rows_forced"].sum())
        stats["gate_blocked"] = stats.get("gate_blocked", 0) + int(stats["rows_blocked"].sum())
    return loss


def _policy_core(logits, mask, chosen, mu, ref_lp, c, rule, ex, eta: float, clip: float, threshold: float,
                 floor, no_is_c: bool):
    """policy_loss's arithmetic over tensors only: no numpy, no boolean-mask indexing (a data-dependent shape), no
    dict writes. Every quantity is per row, and a row's term is SELECTED by
    torch.where, never multiplied by a 0/1 weight: a row outside its branch can hold an inf or NaN (an
    exact row's NeuRD term, a NeuRD row's exact term), and 0 * inf is NaN.

    The loss is (sum over NeuRD rows of -sum_a legal*forced + sum over exact rows of the exact-PG term) / B,
    which is what the old split computed as mean-over-subset * subset-share for each branch.
    Returns (loss, q_vr, rows_forced, rows_blocked, blocked (B,K), adv (B,K)); the counters are for every row and
    the caller keeps the NeuRD rows'."""
    cur_lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
    if ref_lp is None:
        # NOT zeros: a zero REFERENCE leaves -eta*cur_lp, which is not the same thing. See policy_loss.
        ref_lp = cur_lp.detach()
    # *** THE PER-ACTION TERM IS -eta * log(pi(a)/pi_reg(a)). PORTED FROM TM. ***
    #
    # tm_net.q_from_vtrace, which is the path TM actually runs (--vtrace, default):
    #     eta_log_policy = -eta * (logp - ref_logp)
    #     q = v + eta_log_policy + onehot * inv_mu * (disc_rew + IS*next_vt - v)
    #
    # This was briefly -eta*log pi(a), ported from the sibling ROOT project on the argument that
    # pi_reg "enters through the reward transform, and carrying it here too counts the reference
    # twice". TM CARRIES IT IN BOTH PLACES -- v_trace takes a per-row KL(pi||pi_reg) for the
    # transform AND q_from_vtrace applies the per-action log ratio -- and TM learns where Root does
    # not. The double-counting argument is not supported by the implementation that works.
    #
    # `v` from TM's line is deliberately absent: it is identical across actions and
    # neurd_advantage subtracts sum_b pi(b) q_vr(b), so it cancels exactly. TM's own docstring
    # says the same ("v cancels in adv_pi").
    q_vr = -eta * (cur_lp - ref_lp).detach() * mask
    q_vr = q_vr.scatter_add(1, chosen.unsqueeze(1), c.unsqueeze(1))
    q_vr = torch.nan_to_num(q_vr, nan=0.0, posinf=0.0, neginf=0.0) * mask

    # TM's nerd_loss weights the advantage by `is_c`, the CLIPPED importance weight min(1, pi/mu)
    # per row. On-policy this is 1.0 to float precision, so it is fidelity rather than a behaviour
    # change -- and it stops being a no-op the moment a corpus is reused or an actor lags.
    pi_taken = cur_lp.detach().gather(1, chosen.unsqueeze(1)).squeeze(1).exp()
    ratio = pi_taken / mu.clamp(min=1e-9)
    if no_is_c:
        # Under DELIBERATE exploration (--actor-temp) mu != pi by design and `correction` already
        # carries 1/mu, which is the unbiased importance correction. is_c on top weights explored
        # rows by pi/mu < 1 and greedy rows by 1, so a mean-nonzero TD error no longer cancels:
        # E[update on b] = delta * (is_c(b) - sum_a is_c(a) pi(a)), zero only when is_c == 1.
        is_c = torch.ones_like(ratio)
        # The exact PG drops the 1/mu (A = correction * mu), so ITS unbiased weight is the full
        # ratio pi/mu -- bounded under tempering (the tempered mu is never far below pi on the
        # actions pi likes). Truncating it at 1 is the same mean-nonzero-TD bias as above.
        is_pg = ratio
    else:
        is_c = ratio.clamp(max=1.0)
        is_pg = is_c
    # a rule's pick (compute_targets): no policy update at all, the KL pull included
    is_c = is_c.masked_fill(rule, 0.0)
    is_pg = is_pg.masked_fill(rule, 0.0)

    # NeuRD, per row (rnad.neurd_loss without its mean and stats).
    legal = mask
    n_legal = legal.sum(-1, keepdim=True).clamp(min=1.0)
    pi, adv = rnad.neurd_advantage(logits, q_vr, legal, is_c, clip)
    centre = (logits * legal).sum(-1, keepdim=True) / n_legal
    centred = (logits - centre) * legal
    if floor is not None:
        forced = rnad.apply_force_with_floor(centred, adv, pi, legal, floor)
        blocked = (adv < 0) & (pi.detach() <= floor / n_legal)
    else:
        forced = rnad.apply_force_with_threshold(centred, adv, threshold, torch.zeros_like(centred))
        blocked = ((adv < 0) & (centred <= -threshold)) | ((adv > 0) & (centred >= threshold))
    live = (legal > 0) & (adv != 0)
    neurd_row = -(legal * forced).sum(-1)

    # The exact policy gradient, per row (exact_pg_loss without its mean).
    lp_taken = cur_lp.gather(1, chosen.unsqueeze(1)).squeeze(1)
    lp = torch.where(mask > 0, cur_lp, torch.zeros_like(cur_lp))
    rl = torch.where(mask > 0, ref_lp, torch.zeros_like(ref_lp))
    kl = (lp.exp() * (lp - rl) * mask).sum(-1)
    a_ex = torch.nan_to_num((c * mu).detach(), nan=0.0, posinf=0.0, neginf=0.0)
    # A rule's or solver's pick gets no policy update at all, the KL pull included: the policy did not make it.
    exact_row = -(is_pg.detach() * a_ex) * lp_taken + eta * kl.masked_fill(rule, 0.0)

    per_row = torch.where(ex, exact_row, neurd_row)
    loss = per_row.sum() / logits.shape[0]
    return (loss, q_vr, live.sum(-1).detach(), (live & blocked).sum(-1).detach(), (live & blocked).detach(),
            adv.detach())


def exact_pg_loss(cur_lp, ref_lp, mask, chosen, adv, is_c, eta: float):
    """Mean over rows of -is_c * A * log pi(taken) + eta * KL(pi || pi_reg), KL exact over legal slots.

    The batched form of tools.factored_build.land_exact_loss. `adv` is the sampled action's v-trace
    advantage WITHOUT the 1/mu that NeuRD's q_vr carries: the score function log pi(taken) already
    does the importance weighting when the action was drawn from mu = pi.
    """
    lp_taken = cur_lp.gather(1, chosen.unsqueeze(1)).squeeze(1)
    lp = torch.where(mask > 0, cur_lp, torch.zeros_like(cur_lp))
    rl = torch.where(mask > 0, ref_lp, torch.zeros_like(ref_lp))
    kl = (lp.exp() * (lp - rl) * mask).sum(-1)
    adv = torch.nan_to_num(adv.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    return (-(is_c.detach() * adv) * lp_taken + eta * kl).mean()


def ppo_policy_loss(logits, d, rows, corpus, corr, args, stats=None):
    """--ppo-clip: the clipped surrogate of Schulman et al. (2017), per batch.

        L = -mean_live[ min(r * A, clip(r, 1 - eps, 1 + eps) * A) ] - ent * mean_live[ H(pi) / log n ]

    r = pi(taken) / mu(taken), with mu the probability the ACTOR recorded when it played, so r is 1 at the
    first step on each row and moves only as this generation's epochs move the net. A = correction * mu
    (compute_targets stores GAE there under --ppo-clip), normalised to mean 0 and sd 1 over the batch's live
    rows, as the reference implementations do.

    LIVE ROWS are the policy's own choices among two or more options. A rule's or the solver's pick is
    environment: its mu is the policy's probability of a move it did not sample, so r is not a ratio and the
    row takes no update. A forced move has no gradient and would only dilute the normalisation.
    Every row's term is SELECTED by torch.where, never multiplied by a 0/1 weight: a dead row can hold an
    inf, and 0 * inf is NaN.
    """
    eps = float(args.ppo_clip)
    mask = d["cand_mask"]
    cur_lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
    lp_taken = cur_lp.gather(1, d["chosen"].unsqueeze(1)).squeeze(1)
    mu = d["mu"].to(lp_taken.dtype).clamp(min=1e-9)
    c = torch.as_tensor(corr[rows], device=logits.device, dtype=lp_taken.dtype)
    rule = torch.as_tensor(rule_rows(corpus, rows), device=logits.device)
    live = (~rule) & (mask.sum(-1) > 1.5)
    n_live = live.sum().clamp(min=1)
    adv = torch.where(live, torch.nan_to_num(c * mu, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(c))
    a_mean = adv.sum() / n_live
    a_sd = torch.sqrt((torch.where(live, (adv - a_mean) ** 2, torch.zeros_like(adv))).sum() / n_live)
    a_n = torch.where(live, (adv - a_mean) / (a_sd + 1e-8), torch.zeros_like(adv)).detach()
    log_r = torch.where(live, lp_taken - torch.log(mu), torch.zeros_like(lp_taken))
    r = torch.exp(log_r)
    surr = torch.minimum(r * a_n, torch.clamp(r, 1.0 - eps, 1.0 + eps) * a_n)
    loss = -torch.where(live, surr, torch.zeros_like(surr)).sum() / n_live
    p = cur_lp.exp()
    n_legal = mask.sum(-1).clamp(min=2.0)
    ent = -(p * cur_lp.clamp(min=-30.0) * mask).sum(-1) / torch.log(n_legal)
    ent_live = torch.where(live, ent, torch.zeros_like(ent)).sum() / n_live
    if float(getattr(args, "ppo_ent", 0.0)) != 0.0:
        loss = loss - float(args.ppo_ent) * ent_live
    if stats is not None:
        with torch.no_grad():
            lr_d = log_r.detach()
            stats["ppo_live"] = stats.get("ppo_live", 0) + live.sum()
            # the share of live rows whose ratio has left the trust region: the clip is what stops them
            stats["ppo_clipped"] = stats.get("ppo_clipped", 0) + (live & ((r.detach() - 1.0).abs() > eps)).sum()
            # the standard estimator of KL(mu || pi): E[(r - 1) - log r], non-negative per row
            stats["ppo_kl"] = stats.get("ppo_kl", 0) + torch.where(live, (r.detach() - 1.0) - lr_d,
                                                                   torch.zeros_like(lr_d)).sum()
            stats["ppo_abs_adv"] = stats.get("ppo_abs_adv", 0) + adv.abs().sum()
    return loss


# --------------------------------------------------------------------------- targets

def assert_on_policy(ratios, args) -> float:
    """*** THIS LOOP IS ON-POLICY BY CONSTRUCTION, SO pi/mu != 1 MEANS A BUG. ***

    Self-play is synchronous, each corpus is trained exactly once, and the target pass runs BEFORE
    any gradient step -- so `net` is still bit-for-bit the net the Java actor played. v-trace would
    absorb a real deviation as legitimate importance weighting and train on; here it can only mean
    the actor and the trainer are different nets, a weight reload silently no-opped, or `mu` landed
    on the wrong row, and every one of those is silent everywhere else.

    *** THE TEST IS "HOW MANY ROWS", NOT "THE WORST ROW". *** The first version asserted on the max
    and would have halted this run at generation 5 or 6 -- on arithmetic, not on a bug. Java's SIMD
    forward pass and cuBLAS are both correct float32 and round differently, and that difference is
    AMPLIFIED BY LOGIT MAGNITUDE, so it is invisible while the policy is near-uniform and grows as
    the policy sharpens: over the first generations of a run, mean and max |r-1| rose by orders of
    magnitude as logit_rms grew.
    A max threshold therefore has to be re-tuned every few generations, which makes it a guard that
    fires on the wrong thing. The failures it exists to catch are DISTRIBUTIONAL -- a different net
    or a stale reload moves essentially every row, and by 1e-1 or more, not 1e-3 -- so the assert
    counts rows past a per-row bound instead. At generation 4, ZERO rows exceed 5e-2; a wrong net
    puts nearly all of them there.

    --allow-off-policy downgrades it to a warning for a design that legitimately reuses a corpus.
    Note that rho_bar is infinity to match the reference, so nothing would CAP a ratio then.

    A function so the guard's TEST can call the shipped code: a test that re-derives the same
    comparison agrees with itself whatever the code does.
    """
    if not len(ratios):
        return 0.0
    dev = np.abs(ratios - 1.0)
    n_bad = int((dev > args.onpolicy_row_tol).sum())
    frac = n_bad / len(dev)
    if frac > args.onpolicy_max_frac:
        msg = ("%d of %d rows (%.3f%%) have |pi/mu - 1| > %.3g; mean %.3g, p99 %.3g, max %.3g. "
               "This loop is on-policy BY CONSTRUCTION -- the target pass runs before any update, "
               "so the trainer's net is the one the actor played. A deviation on this many rows "
               "means the actor and the trainer are different nets, a weight reload no-opped, or "
               "mu is on the wrong row. Float32 divergence between the Java and Python forward "
               "passes shows up in the TAIL, not across the distribution."
               % (n_bad, len(dev), 100.0 * frac, args.onpolicy_row_tol,
                  dev.mean(), np.percentile(dev, 99), dev.max()))
        if not args.allow_off_policy:
            raise SystemExit("ON-POLICY INVARIANT VIOLATED: " + msg)
        print("WARNING: " + msg, file=sys.stderr)
    return float(dev.mean())


# Candidate slots per row of a full batch: rows wider than this go in proportionally smaller batches. Sized for the
# gradient pass, which keeps activations for backward; at 64 a full batch of the rare wide rows overflowed a 12 GB card.
TARGET_CELL_BUDGET = 16


def _width_budget_batches(corpus, rows, batch_size: int):
    """The target pass's batches: rows ordered by candidate width, wide rows in proportionally smaller batches
    (rows x width <= batch_size x TARGET_CELL_BUDGET), each yielded with its rows' positions in `rows`.

    *** WHY NOT CORPUS ORDER. *** A batch pads every candidate tensor to its widest row, and n_cand has a long tail
    (a creature-type prompt offers every type), so in corpus order a few wide rows set the width of whole batches.
    On Windows a batch past the card's memory does not fail, it spills into shared system memory and every later
    batch crawls; with the allocator capped, it fails outright. Bucketing by width alone cannot help, since the
    worst batch is batch_size x the widest row either way; the budget shrinks that batch instead. The outputs are
    per row and are written back through `pos`, so the order is invisible to the caller (float rounding aside)."""
    order = np.argsort(corpus.n_cand[rows], kind="stable")
    widths = corpus.n_cand[rows][order]
    budget = batch_size * TARGET_CELL_BUDGET
    start = 0
    while start < len(order):
        w = int(widths[start])
        per = max(1, min(batch_size, budget // max(w, 1)))
        # One group per distinct batch size: every row in it is at most as wide as `budget // per` allows.
        end = start
        while end < len(order) and max(1, min(batch_size, budget // max(int(widths[end]), 1))) == per:
            end += 1
        seg = order[start:end]
        at = 0
        # its own budget: every batch here already fits it, so the loader's default split (relative to `per`) never
        # re-cuts these batches
        for b in corpus.iter_batches(rows[seg], per, shuffle=False, cell_budget=budget):
            k = len(b.row)
            yield b, seg[at:at + k]
            at += k
        start = end


@torch.no_grad()
def compute_targets(net, target_net, corpus, feed, rows, log_pi_reg, args, fwd_cache=None):
    """One sequential pass producing `correction` and `v_target`, indexed by corpus row.

    *** fwd_cache: THE FORWARD HALF DOES NOT DEPEND ON THE OUTCOMES. ***
    Everything the batched pass below produces -- logits, values, KL, entropies, log mu, the
    importance ratios -- is a function of the STATES. `result` enters only at the terminal row of
    the per-game v-trace scan. tools/grad_snr.py runs this repeatedly over the same corpus with the
    outcomes PERMUTED (the shuffled-reward null), and was therefore repeating two full forward
    passes over every row per shuffle for nothing. Pass a dict to compute the forward half once and
    reuse it; pass None (the trainer's own use) and nothing changes.

    THE REWARD TRANSFORM, seat by seat:

        r~^i_t = r^i_t + ( 1{i != psi_t} - 1{i == psi_t} ) * eta * KL_t          (two seats)
        KL_t   = sum_a pi(a|o_t) * ( log pi(a|o_t) - log pi_reg(a|o_t) )

    The acting seat pays the regularisation, the opponent is paid it, so the game stays zero-sum.
    KL is the EXPECTED log-ratio, not the sampled action's realisation of it: same expectation,
    strictly less variance, and it matters here because the per-decision signal is noise-dominated.

    POLICY FROM THE ONLINE NET, VALUES FROM THE TARGET NET. Bootstrapping a value target through
    the same weights the gradient is moving is the instability a target network exists to prevent.
    """
    net.eval()
    target_net.eval()
    rows = np.sort(np.asarray(rows))
    n = len(rows)

    value = np.zeros(n, dtype=np.float64)      # V(o) for the ACTING seat, from the target net
    kl = np.zeros(n, dtype=np.float64)
    log_pi = np.zeros(n, dtype=np.float64)
    log_mu = np.zeros(n, dtype=np.float64)
    # --actor-temp T: the actor SAMPLED from softmax(logits / T) (exploration), so mu is that, not pi.
    # The guard then checks mu against the tempered policy -- still catching a wrong net or a stale
    # reload -- while v-trace uses the real importance ratios pi / mu.
    actor_temp = float(getattr(args, "actor_temp", 1.0) or 1.0)
    log_mu_expect = np.zeros(n, dtype=np.float64) if actor_temp != 1.0 else None
    ent = np.zeros(n, dtype=np.float64)        # H(pi(.|o)) in nats, the ACTOR's policy
    p_top = np.zeros(n, dtype=np.float64)      # max_a pi(a|o)
    p_pass = np.zeros(n, dtype=np.float64)     # pi(pass|o), NaN where the row offers no pass
    amax = np.zeros(n, dtype=np.int64)         # the actor's greedy pick
    at = 0
    # AZ_TARGET_PROF=1 splits this function's cost. It has two very different halves -- a batched
    # GPU pass and a per-game PYTHON scan -- and a single wall figure cannot say which to optimise.
    # The baseline MUST be taken before the forward loop: set after it, the first mark reads 0.00
    # and hides the very stage it names.
    _prof = bool(os.environ.get("AZ_TARGET_PROF"))
    _t = time.perf_counter()

    def _mark(what):
        nonlocal _t
        if _prof:
            now = time.perf_counter()
            print("    [targets] %-28s %7.2f s" % (what, now - _t), flush=True)
            _t = now

    _reuse = fwd_cache is not None and fwd_cache.get("filled")
    _FWD_KEYS = ("value", "kl", "log_pi", "log_mu", "ent", "p_top", "p_pass", "amax",
                 "log_mu_expect")
    _ref_buf = None          # persistent device buffer for ref_full; see the loop
    for b, pos in (() if _reuse else _width_budget_batches(corpus, rows, args.batch_size)):
        d = b.to_torch(torch, args.device)
        mask = d["cand_mask"]
        logits, _ = heads(net, feed, d)
        # --critic: V from a SEPARATE, frozen value net (e.g. one regressed on Forge games) instead
        # of the target net's own head, which may be reading a trunk it was never trained with.
        critic = getattr(args, "critic_net", None)
        _, v = heads(critic if critic is not None else target_net, feed, d)

        lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
        taken = lp.gather(1, d["chosen"].unsqueeze(1)).squeeze(1)
        # *** REUSE ONE DEVICE BUFFER; DO NOT ALLOCATE PER BATCH. ***
        # This was `torch.as_tensor(..., device=...)`, which allocates a fresh device tensor every
        # batch. py-spy pinned every sample here, and the loop degraded several-fold while the
        # allocation-light anchor pass over the same rows degraded much less under the same GPU
        # contention -- the signature of caching-allocator pressure (the card was nearly full from
        # another job), which is non-linear once a free block cannot be found.
        # copy_ into a persistent buffer keeps the H2D and drops the allocation.
        p = lp.exp()
        if log_pi_reg is None:
            # *** THE REFERENCE IS THE NET ITSELF: KL == 0 EXACTLY, WITH NO SECOND PASS. ***
            # tools/grad_snr.py runs with anchor == init so the regularisation cannot masquerade as
            # signal. Then log pi_reg IS log pi and sum_a pi*(log pi - log pi_reg) is identically
            # 0 -- so a full forward pass over every row was being spent to build an array that
            # cancels. NOT the same as passing zeros: a zero REFERENCE would give sum_a pi*log pi,
            # i.e. -entropy, silently wrong.
            kl_row = torch.zeros(len(b.row), device=args.device, dtype=lp.dtype)
        else:
            _rg = ragged_gather(log_pi_reg, corpus, b.row, mask.shape[1])
            if (_ref_buf is None or _ref_buf.shape[0] < _rg.shape[0]
                    or _ref_buf.shape[1] < _rg.shape[1]):
                # Grow to the MAX seen on each axis: K is ragged per batch, so sizing to the
                # current shape alone reallocates whenever a wider batch follows a narrower one.
                _ref_buf = torch.empty(
                    (max(_rg.shape[0], 0 if _ref_buf is None else _ref_buf.shape[0]),
                     max(_rg.shape[1], 0 if _ref_buf is None else _ref_buf.shape[1])),
                    device=args.device, dtype=torch.float32)
            ref_full = _ref_buf[:_rg.shape[0], :_rg.shape[1]]
            ref_full.copy_(torch.from_numpy(_rg), non_blocking=False)
            kl_row = ((p * (lp.clamp(min=-30.0) - ref_full)) * mask).sum(-1)

        if getattr(args, "zero_value", False):
            v = torch.zeros_like(v)          # --forge-baseline zero: V plays no part (see there)
        k = len(b.row)
        sl = pos                 # this batch's positions in `rows`: outputs land where row order puts them
        log_mu[sl] = np.log(np.maximum(b.mu.astype(np.float64), 1e-9))
        # The PASS option's probability (cand_feat slot 0 is is_pass): "done blocking" at a block
        # decision. The net almost never declined blocks where Forge often does (greedy), and
        # whether that gap matters is still unmeasured -- so it is journalled every generation.
        is_pass = (d["cand_feat"][..., 0] > 0.5) & (mask > 0)
        pp = (p * is_pass).sum(-1)
        # *** ONE DEVICE->HOST TRANSFER PER BATCH, NOT EIGHT. ***
        # Every `.cpu()` is a hard synchronisation: the CPU stops until the GPU drains, so eight of
        # them per batch means the forward passes can never overlap with the copies. py-spy parked
        # on the FIRST sync of the loop in every sample -- the classic signature, and it reads as
        # "the matmul is slow" when it is really the stalls, thousands of them per pass over the
        # corpus.
        # Stacked as float64: amax holds argmax indices, which are small integers and exactly
        # representable, so the round trip through float is lossless.
        _rows = [taken.double(), kl_row.double(), v.double().reshape(-1),
                 -(p * lp.clamp(min=-30.0) * mask).sum(-1).double(),
                 (p * mask).max(-1).values.double(),
                 torch.where(is_pass.any(-1), pp, torch.full_like(pp, float("nan"))).double(),
                 lp.argmax(-1).double()]
        if log_mu_expect is not None:
            lp_t = torch.log_softmax((logits / actor_temp).masked_fill(mask <= 0, float("-inf")),
                                     dim=-1)
            _rows.append(lp_t.gather(1, d["chosen"].unsqueeze(1)).squeeze(1).double())
        _host = torch.stack(_rows).cpu().numpy()
        log_pi[sl], kl[sl], value[sl], ent[sl], p_top[sl], p_pass[sl] = _host[:6]
        amax[sl] = _host[6].astype(np.int64)
        if log_mu_expect is not None:
            log_mu_expect[sl] = _host[7]
        at += k
    if _reuse:
        value, kl, log_pi, log_mu, ent, p_top, p_pass, amax, log_mu_expect = (
            fwd_cache[k] for k in _FWD_KEYS)
        at = n
    elif fwd_cache is not None:
        fwd_cache.update(dict(zip(_FWD_KEYS, (value, kl, log_pi, log_mu, ent, p_top, p_pass,
                                              amax, log_mu_expect))))
        fwd_cache["filled"] = True
    assert at == n, "the target pass covered %d of %d rows" % (at, n)
    _mark("forward passes (net+target)" if not _reuse else "forward half REUSED from cache")
    actor = actor_policy_stats(ent, p_top, corpus.n_cand[rows], corpus.decision_type[rows],
                               corpus.fmt.get("decision_types"), p_pass=p_pass)
    _mark("actor_policy_stats")

    game = corpus.game[rows]
    seat = corpus.seat[rows]
    # `result` is already SEAT-RELATIVE to the acting seat: +1 if the deciding player won.
    result = corpus.result[rows].astype(np.float64)

    correction = np.zeros(n, dtype=np.float64)
    v_target = np.zeros(n, dtype=np.float64)
    # *** A RULE'S PICK IS ENVIRONMENT, NOT A POLICY ACTION. ***
    # Where a rule chose (combat solver, a committed plan, lethal...), the recorded mu is the policy's
    # probability of a move it did not sample, often far below any float floor. Its pi/mu is not an
    # importance ratio: the row gets ratio 1 (v-trace passes through it as through an opponent's move),
    # stays out of the on-policy guard, and gets no policy update (policy_loss zeroes its weight).
    if getattr(args, "rule_not_argmax", False):
        # a GREEDY corpus written before the by_rule column: the policy's own pick is always its argmax, so a recorded
        # pick that is not the actor's argmax was a rule's. Marked on the corpus, so policy_loss reads it too.
        if getattr(corpus, "by_rule", None) is None:
            corpus.by_rule = np.zeros(len(corpus), dtype=bool)
        corpus.by_rule[rows] |= (corpus.chosen[rows].astype(np.int64) != amax) & (corpus.n_cand[rows] > 1)
    rule = rule_rows(corpus, rows)
    if rule.any():
        log_mu[rule] = log_pi[rule]
        if log_mu_expect is not None:
            log_mu_expect[rule] = log_mu[rule]
    if getattr(args, "assume_on_policy", False):
        # *** ONLY FOR LEARNING THE VALUE OF THE POLICY THAT GENERATED THE CORPUS. ***
        # A Forge-piloted corpus has no behaviour distribution: `mu` on those rows is the NET's
        # probability for an action the net did not take (see NetAgent.observeForgeChoice), so
        # pi/mu is not an importance ratio and the guard below would fire on noise. Setting the
        # ratios to 1 makes v-trace reduce to plain TD(lambda), which estimates the value of
        # whatever policy produced the data -- exactly what is wanted when the question is "what is
        # V^Forge" and the yardstick is Forge-vs-Forge rollouts.
        #
        # It is NOT valid for a policy update: NeuRD's correction would then be computed as though
        # Forge's choices were the net's own, which is the undefined-not-merely-off-policy case
        # CLAUDE.md warns about. Refused unless --value-only.
        if not getattr(args, "value_only", False):
            raise SystemExit("--assume-on-policy requires --value-only: forcing the ratios to 1 on "
                             "a corpus the net did not generate makes the POLICY update train on "
                             "another agent's choices as if they were its own.")
        ratios = np.ones_like(log_pi)
        onpolicy_dev = 0.0
    else:
        ratios = np.exp(np.clip(log_pi - log_mu, -20.0, 20.0))
        if log_mu_expect is None:
            onpolicy_dev = assert_on_policy(ratios, args)
        else:
            # Parity of the ACTOR, not on-policyness: recorded mu vs softmax(logits / T).
            onpolicy_dev = assert_on_policy(np.exp(np.clip(log_mu_expect - log_mu, -20.0, 20.0)), args)

    # *** ONE SCAN PER GAME OVER THE FULL INTERLEAVED TIMELINE, PER PLAYER. ***
    # Ported from tm_net.v_trace. See mtg_az.rnad.vtrace_game for the three ways the previous
    # per-seat scan differed: the importance ratio has to span the opponent's moves, the
    # correction must NOT carry the regularisation the per-action term already applies, and the
    # perspective is a sign array over the whole timeline rather than a subset of rows.
    dec = corpus.decision_index[rows]
    # The transform's eta is separate: it is zeroed on a corpus whose opponent is not recorded
    # (a Forge seat), where the net would pay eta*KL on every decision and never be paid back.
    et = getattr(args, "eta_transform", None)
    et = args.eta if et is None else et
    twin_b, r0 = deal_twin_baseline(corpus) if getattr(args, "deal_baseline", False) else ({}, {})
    # *** GROUP THE ROWS BY GAME ONCE, NOT ONCE PER GAME. ***
    # This loop used to be `for g in np.unique(game): in_game = np.flatnonzero(game == g)`, which
    # rescans EVERY row for EVERY game -- O(games x rows): billions of comparisons and minutes on a
    # full corpus, against seconds for all four part gradients that follow it. Every training
    # generation pays it too, not just an analysis run.
    # One stable argsort gives the identical groups: stable keeps each game's rows in increasing
    # position order, exactly as flatnonzero did, and iterating the groups in sorted-game order
    # matches np.unique's ascending order. The dec argsort below is unchanged.
    _mark("ratios / on-policy guard")
    _order = np.argsort(game, kind="stable")
    _gs = game[_order]
    _blocks = np.split(_order, np.flatnonzero(np.diff(_gs) != 0) + 1) if len(_gs) else []
    _mark("group rows by game")
    for _blk in _blocks:
        g = game[_blk[0]]
        in_game = _blk[np.argsort(dec[_blk], kind="stable")]
        vals, acts = value[in_game], seat[in_game]
        res, klg, rat = result[in_game], kl[in_game], ratios[in_game]
        for pl in np.unique(acts):
            vt, dr, nvt, isc = rnad.vtrace_game(vals, acts, res, klg, rat, pl, eta=et,
                                                gamma=args.gamma, lam=args.lam,
                                                c_bar=args.c_vtrace, rho_bar=args.rho_vtrace)
            own = acts == pl
            idx = in_game[own]
            v_target[idx] = vt[own]
            # tm_net.q_from_vtrace's sampled-action term, exactly:
            #     td = (disc_rew + is_carry * next_vt - v) * inv_mu
            correction[idx] = ((dr[own] + isc[own] * nvt[own] - vals[own])
                               * np.exp(np.clip(-log_mu[idx], -20.0, 20.0)))
            if getattr(args, "policy_baseline", "value") == "zero" and int(g) not in twin_b:
                # *** ZERO BASELINE in the POLICY correction only: v-trace run with V == 0. ***
                # tools/grad_snr.py --baseline zero, in the trainer. The VALUE target above keeps V.
                zeros = np.zeros_like(vals)
                _, dr0, nvt0, isc0 = rnad.vtrace_game(zeros, acts, res, klg, rat, pl, eta=et,
                                                      gamma=args.gamma, lam=args.lam,
                                                      c_bar=args.c_vtrace, rho_bar=args.rho_vtrace)
                correction[idx] = ((dr0[own] + isc0[own] * nvt0[own])
                                   * np.exp(np.clip(-log_mu[idx], -20.0, 20.0)))
            if int(g) in twin_b:
                # *** DEAL BASELINE: the twins' outcome replaces V in the POLICY correction. ***
                # A twin is an independent rollout of the same deal by the same policy, so its
                # outcome is a baseline that does not depend on this game's actions -- unbiased --
                # and it carries the deal's luck, which V (no hidden information) cannot. The
                # correction becomes the Monte-Carlo return minus that baseline: v-trace run with
                # zero values and the terminal outcome shifted by the twin mean. The VALUE target
                # above is untouched.
                b0 = twin_b[int(g)]                      # seat 0's twin-mean outcome
                shift = np.where(acts == 0, b0, -b0)     # seat-relative, as `result` is
                zeros = np.zeros_like(vals)
                _, dr2, nvt2, isc2 = rnad.vtrace_game(zeros, acts, res - shift, klg, rat, pl, eta=et,
                                                      gamma=args.gamma, lam=args.lam,
                                                      c_bar=args.c_vtrace, rho_bar=args.rho_vtrace)
                correction[idx] = ((dr2[own] + isc2[own] * nvt2[own])
                                   * np.exp(np.clip(-log_mu[idx], -20.0, 20.0)))
            if getattr(args, "ppo_clip", 0.0) > 0:
                # *** PPO's ADVANTAGE IS GAE(lambda): v_target - V, over this player's own decisions. ***
                # On-policy with eta 0, the v-trace target at a player's row is V + sum_k lambda^k delta_k
                # along that player's own decision sequence (the opponent's moves pass through as
                # environment), so target minus V is exactly GAE. The scan's other output, dr + nvt - V,
                # is IMPALA's advantage, which weights the next step's error by 1 instead of lambda --
                # not what PPO uses. Stored divided by mu so that correction * mu is the advantage,
                # the convention every policy loss here reads.
                correction[idx] = ((vt[own] - vals[own])
                                   * np.exp(np.clip(-log_mu[idx], -20.0, 20.0)))

    _mark("per-game v-trace scan")
    net.train()
    deal = {}
    if r0:
        tg = [g for g in twin_b]
        deal = {"deal_twin_frac": round(len(tg) / max(1, len(r0)), 4),
                # corr(own outcome, twins' mean): the share of outcome variance the deal explains,
                # i.e. what the baseline removes. ~0 would mean the twins buy nothing.
                "deal_outcome_corr": (round(float(np.corrcoef([r0[g] for g in tg],
                                                              [twin_b[g] for g in tg])[0, 1]), 4)
                                      if len(tg) > 2 else None)}
    correction[rule] = 0.0
    full_corr = np.zeros(len(corpus), dtype=np.float32)
    full_vt = np.zeros(len(corpus), dtype=np.float32)
    full_corr[rows] = correction
    full_vt[rows] = v_target
    return full_corr, full_vt, dict(kl=float(kl.mean()),
                                    onpolicy_dev=onpolicy_dev,
                                    ratio_mean=float(ratios.mean()),
                                    ratio_p99=float(np.percentile(ratios, 99)),
                                    ratio_max=float(ratios.max()),
                                    by_rule_frac=float(rule.mean()) if n else 0.0,
                                    actor=actor, deal=deal)


def deal_ids(corpus) -> dict:
    """game id -> deal id, deals matched as in deal_twin_baseline. Every game gets one; a deal
    played once is its own singleton."""
    lib = np.asarray(corpus._raw["lib_card"]).reshape(len(corpus), corpus.lib_slots)
    half = corpus.lib_slots // 2
    keys, out = {}, {}
    for b in corpus.game_blocks:
        k = []
        for s in (0, 1):
            rr = b[corpus.seat[b] == s]
            k.append(lib[rr[0], :half].tobytes() if len(rr) else b"")
        out[int(corpus.game[b[0]])] = keys.setdefault(tuple(k), len(keys))
    return out


def deal_twin_baseline(corpus) -> dict:
    """game id -> mean seat-0 outcome of the OTHER games played on the same deal (its twins).

    Deals are matched by what both seats saw at their FIRST recorded decision (the mulligan):
    the exact library contents -- the deck minus the dealt hand -- for each seat. Games replayed
    from the same deal (rnad_loop --deal-repeat) start from identical states there, and two
    different deals dealing identical hands to BOTH seats does not happen in practice. A game
    with no twin is simply not in the dict and keeps the ordinary V baseline.
    """
    lib = np.asarray(corpus._raw["lib_card"]).reshape(len(corpus), corpus.lib_slots)
    half = corpus.lib_slots // 2
    keys, r0 = {}, {}
    for b in corpus.game_blocks:
        g = int(corpus.game[b[0]])
        k = []
        for s in (0, 1):
            rr = b[corpus.seat[b] == s]
            k.append(lib[rr[0], :half].tobytes() if len(rr) else b"")
        r = corpus.result[b[0]]
        r0[g] = float(r if corpus.seat[b[0]] == 0 else -r)
        keys.setdefault(tuple(k), []).append(g)
    out = {}
    for games in keys.values():
        if len(games) < 2:
            continue
        for g in games:
            others = [r0[h] for h in games if h != g]
            out[g] = float(np.mean(others))
    return out, r0


def actor_policy_stats(ent, p_top, n_cand, dtype, type_names=None, p_pass=None) -> dict:
    """How sharp the policy that PLAYED this corpus is, before any update touches it.

    `entropy_norm` in the journal is averaged over the training steps, so it mixes the actor with
    every intermediate net of the generation and cannot say what the corpus was sampled from. This
    is the actor alone, computed in the target pass while the online net is still bit-for-bit the
    exported one. Rows with a single candidate are never recorded, but the `n_cand >= 2` filter is
    kept so a writer change cannot fold certain rows into the means.

    The drafter's gate diagnosis was read off exactly these two numbers (p_top fell under the
    centred gate and rose once it was replaced); gameplay never journalled them.
    """
    m = n_cand >= 2
    if not m.any():
        return {"rows": 0}
    ent_norm = ent[m] / np.log(n_cand[m])
    out = {"rows": int(m.sum()), "entropy_nats": round(float(ent[m].mean()), 4),
           "entropy_norm": round(float(ent_norm.mean()), 4),
           "p_top": round(float(p_top[m].mean()), 4),
           "p_top_p90": round(float(np.percentile(p_top[m], 90)), 4)}
    # Per decision type, only the ones carrying at least 1% of rows: the journal is read by eye.
    by = {}
    for t in np.unique(dtype[m]):
        mt = m & (dtype == t)
        if mt.sum() < 0.01 * m.sum():
            continue
        name = (type_names[int(t)] if type_names and 0 <= int(t) < len(type_names) else str(int(t)))
        pp = p_pass[mt] if p_pass is not None else np.array([np.nan])
        pp = pp[~np.isnan(pp)]
        by[name] = [int(mt.sum()), round(float(p_top[mt].mean()), 4),
                    round(float((ent[mt] / np.log(n_cand[mt])).mean()), 4),
                    round(float(pp.mean()), 4) if len(pp) else None]
    out["by_type"] = by        # name -> [rows, p_top, entropy_norm, p(pass) or None]
    return out


# --------------------------------------------------------------------------- one generation


PROGRESS_S = 30.0


def gpu_snapshot() -> str:
    """Utilisation, SM clock and power of the GPU right now, from nvidia-smi: what tells another process on the GPU
    (utilisation shared), throttling (clock down) and a data stall (utilisation low, clock up) apart. '' if unreadable."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, clk, pw, tmp = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return ", gpu %s%% %s MHz %s W %s C" % (u, clk, pw, tmp)
    except Exception:
        return ""


def train_generation(net, target_net, corpus, feed, args, lp_reg,
                     value_only: bool, opt, precomputed=None):
    rows = np.arange(len(corpus))
    if getattr(args, "holdout_games", 0) > 0:
        # *** HOLD OUT THE LOW GAME IDS. *** Used when the yardstick is measured on the
        # SAME deals: forge.azbridge.Branch replays deal d with the pairing and seed of
        # game d, so the branch ground-truth states ARE the first N games of an ordinary
        # corpus. Training on them and then scoring against their measured 2p-1 would let a
        # memorised single outcome stand in for the average of fifty.
        rows = rows[corpus.game[rows] >= args.holdout_games]
        print("holding out games < %d: %d of %d rows train"
              % (args.holdout_games, len(rows), len(corpus)), file=sys.stderr)
    if getattr(args, "below_games", 0) > 0:
        # the complement of --holdout-games: two runs on disjoint halves of one corpus, to compare their updates
        rows = rows[corpus.game[rows] < args.below_games]
        print("training on games < %d only: %d of %d rows" % (args.below_games, len(rows), len(corpus)), file=sys.stderr)
    # *** THE TARGET PASS MAY BE HANDED IN, ALREADY COMPUTED. ***
    # With more than one corpus per generation the passes cannot simply run back to back: the
    # first one's gradient steps MOVE the net, so the second corpus's ratios are computed against
    # a net that is no longer the actor and the on-policy invariant is genuinely violated (caught
    # in a smoke run: rows past tolerance on the second pass). Every corpus's targets are
    # therefore computed BEFORE any update, and the updates come afterwards.
    if precomputed is not None:
        corr, vt, stats = precomputed
    else:
        corr, vt, stats = compute_targets(net, target_net, corpus, feed, rows, lp_reg, args)
    # Still needed here for gradient clipping; the OPTIMISER over these same parameters is
    # built once per run in main() and restored from the checkpoint, not rebuilt per
    # generation.
    params, skipped = trained_parameters(net)
    rng = np.random.default_rng(args.seed)
    exact_ids = exact_type_ids(corpus, getattr(args, "exact_types", None))
    type_names = corpus.fmt.get("decision_types") or []

    n_steps = 0
    ppo = float(getattr(args, "ppo_clip", 0.0)) > 0
    pstats: dict = {}
    # --critic-train: the critic net and its optimiser, built in main(); None trains no critic
    critic = getattr(args, "critic_net", None) if getattr(args, "critic_train", False) else None
    critic_opt = getattr(args, "critic_opt", None)
    critic_params = [p for p in critic.parameters() if p.requires_grad] if critic is not None else []
    cgnorms = []
    closs_sum = torch.zeros((), dtype=torch.float64, device=args.device)
    # *** JOURNAL ACCUMULATORS LIVE ON THE DEVICE, AND SYNC ONCE AT THE END. ***
    # Every `float(<cuda tensor>)` is a hard synchronisation: the CPU stops until the GPU drains.
    # These are DIAGNOSTICS -- the gradient norm, entropy, value loss, |advantage| -- and they were
    # each pulled to the host per batch, so a generation's training loop paid 4-6 stalls per step
    # for numbers nobody reads until the end. Accumulating in device scalars and converting once is
    # arithmetically identical (the same float64 sum of the same per-batch values, in the same
    # order) and removes the stall. Same finding as compute_targets' eight transfers per batch.
    _dev = args.device
    ent_sum = torch.zeros((), dtype=torch.float64, device=_dev)
    adv_sum = torch.zeros((), dtype=torch.float64, device=_dev)
    vloss_sum = torch.zeros((), dtype=torch.float64, device=_dev)
    gstats: dict = {}
    # Per decision type: [legal logits forced, of which the gate blocked]. Binned per row from
    # neurd_loss's rows_forced / rows_blocked, so "does the gate bind on BLOCK decisions" is a
    # journal field rather than a probe run.
    gate_by_type = np.zeros((max(1, len(type_names)), 2), dtype=np.int64)
    gnorms = []
    n_exact_rows = 0
    # *** PROGRESS ON A CLOCK. *** A slow generation must say WHERE it is slow while it runs: the epoch and step reached
    # and the rate, flushed, every PROGRESS_S seconds and at each epoch's end. Wall clock only -- no GPU sync is added.
    # The time between one step's end and the next batch's arrival is the DATA WAIT: high means the step waits on
    # batch assembly or the disk, not on the GPU.
    t_tr0 = t_tr_last = time.perf_counter()
    wait_s, t_step_end = 0.0, None
    for ep in range(args.epochs):
        ep_steps0 = n_steps
        for b in corpus.iter_batches(rows, args.batch_size, shuffle=True, rng=rng,
                                     cell_budget=args.batch_size * GRAD_BATCH_CELLS):
            if t_step_end is not None:
                wait_s += time.perf_counter() - t_step_end
            d = b.to_torch(torch, args.device)
            mask = d["cand_mask"]
            logits, value = heads(net, feed, d)

            target_v = torch.as_tensor(vt[b.row], device=args.device)
            # TM fits v_reg with a HUBER, not an MSE: `smooth_l1_loss(v_reg, vt.detach())`.
            # The v-trace target has a tail -- 1/mu enters it -- and a squared loss lets one row
            # set the batch's value gradient.
            value_loss = torch.nn.functional.smooth_l1_loss(value, target_v)

            if value_only:
                # WARM-UP ITERATIONS: value head only. R-NaD's policy update is driven by a
                # v-trace target that is meaningless while V is arbitrary, so the first
                # iterations fit the critic before the actor is allowed to move -- TM does the
                # same and for the same reason.
                loss = value_loss
            else:
                ex = None
                if exact_ids:
                    ex_np = np.isin(corpus.decision_type[b.row], exact_ids)
                    n_exact_rows += int(ex_np.sum())
                    ex = torch.as_tensor(ex_np, device=args.device)
                gstats.pop("rows_forced", None)
                if ppo:
                    loss = (ppo_policy_loss(logits, d, b.row, corpus, corr, args, stats=pstats)
                            + args.value_weight * value_loss)
                else:
                    loss = policy_loss(logits, d, b.row, corpus, corr, lp_reg, args, stats=gstats,
                                       exact_rows=ex) + args.value_weight * value_loss
                if "rows_forced" in gstats:
                    nrows = b.row if ex is None else b.row[~ex_np]
                    t_ids = corpus.decision_type[nrows].astype(np.int64)
                    # One transfer for both counters rather than two separate syncs.
                    _fb = torch.stack((gstats["rows_forced"], gstats["rows_blocked"])).cpu().numpy()
                    _ti = np.clip(t_ids, 0, len(gate_by_type) - 1)
                    np.add.at(gate_by_type[:, 0], _ti, _fb[0])
                    np.add.at(gate_by_type[:, 1], _ti, _fb[1])

                if not ppo:
                    with torch.no_grad():
                        _, adv = rnad.neurd_advantage(logits, gstats["q_vr"], mask,
                                                      clip=args.neurd_clip)
                        adv_sum += (adv.abs().sum() / mask.sum()).double()

            if critic is not None:
                # *** THE CRITIC FITS THE SAME TARGETS, IN THE SAME BATCHES, WITH ITS OWN OPTIMISER. ***
                # The targets were computed from the critic's values before any step this generation, so
                # every epoch regresses onto one fixed target set -- what PPO's value step does. Squared
                # error: on-policy, the GAE target carries no 1/mu tail for a Huber to guard against.
                _, cv = heads(critic, feed, d)
                c_loss = torch.nn.functional.mse_loss(cv, target_v.to(cv.dtype))
                critic_opt.zero_grad(set_to_none=True)
                c_loss.backward()
                cgnorms.append(torch.nn.utils.clip_grad_norm_(critic_params, args.grad_clip).detach())
                critic_opt.step()
                closs_sum += c_loss.detach().double()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            # *** THE PRE-CLIP NORM IS JOURNALLED, BECAUSE A CLIP THAT ALWAYS FIRES IS SILENT. ***
            # clip_grad_norm_ returns the norm BEFORE clipping. The draft land net ran two orders of
            # magnitude over its clip on every generation (its exact policy gradient was far
            # smaller), so the update direction was set by rare 1/mu terms and nothing in its log
            # said so.
            gnorms.append(torch.nn.utils.clip_grad_norm_(params, args.grad_clip).detach())
            opt.step()

            with torch.no_grad():
                lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
                p = lp.exp()
                ent = -(p * lp.clamp(min=-30.0) * mask).sum(-1)
                n_legal = mask.sum(-1).clamp(min=2.0)
                ent_sum += (ent / torch.log(n_legal)).mean().double()   # normalised
                vloss_sum += value_loss.detach().double()
            n_steps += 1
            now = time.perf_counter()
            if now - t_tr_last >= PROGRESS_S:
                t_tr_last = now
                print("train: epoch %d/%d step %d (this epoch %d), %.1f steps/s overall, %.0f s, data wait %.0f%%%s"
                      % (ep + 1, args.epochs, n_steps, n_steps - ep_steps0, n_steps / (now - t_tr0), now - t_tr0,
                         100.0 * wait_s / max(now - t_tr0, 1e-9), gpu_snapshot()),
                      file=sys.stderr, flush=True)
            t_step_end = time.perf_counter()
        now = time.perf_counter()
        print("train: epoch %d/%d done, %d steps, %.0f s" % (ep + 1, args.epochs, n_steps - ep_steps0, now - t_tr0),
              file=sys.stderr, flush=True)

    # THE ONE SYNC: every per-step diagnostic crosses to the host here, together, instead of
    # 4-6 times per batch. torch.stack keeps the norms in step order, as the list always did.
    g = torch.stack(gnorms).double().cpu().numpy() if gnorms else np.zeros(1)
    ent_sum = float(ent_sum)
    adv_sum = float(adv_sum)
    vloss_sum = float(vloss_sum)
    by_type_gate = {}
    for t in range(len(type_names)):
        f, bl = gate_by_type[t]
        if f >= 0.01 * max(1, gstats.get("gate_forced", 0)):
            by_type_gate[type_names[t]] = round(float(bl / f), 4)
    ppo_out = None
    if ppo and pstats:
        nl = max(1, int(pstats["ppo_live"]))
        ppo_out = {"live_row_steps": nl,
                   "clipped_frac": round(float(pstats["ppo_clipped"]) / nl, 5),
                   "approx_kl": float("%.4g" % (float(pstats["ppo_kl"]) / nl)),
                   "abs_adv": round(float(pstats["ppo_abs_adv"]) / nl, 5)}
        adv_sum = float(pstats["ppo_abs_adv"]) / nl * max(1, n_steps)   # mean |A| on the live rows
    critic_out = None
    if critic is not None:
        cg = torch.stack(cgnorms).double().cpu().numpy() if cgnorms else np.zeros(1)
        critic_out = {"mse": round(float(closs_sum) / max(1, n_steps), 5),
                      "grad_norm_mean": round(float(cg.mean()), 4),
                      "clipped_frac": round(float((cg > args.grad_clip).mean()), 4)}
    return dict(steps=n_steps, entropy=ent_sum / max(1, n_steps),
                adv=adv_sum / max(1, n_steps), value_loss=vloss_sum / max(1, n_steps),
                ppo=ppo_out, critic_fit=critic_out,
                skipped_heads=len(skipped),
                gate=("value-only" if value_only else getattr(args, "gate", "centred")),
                gate_blocked=(gstats.get("gate_blocked", 0) / max(1, gstats.get("gate_forced", 0))),
                gate_blocked_by_type=by_type_gate,
                exact_rows=n_exact_rows,
                grad_norm=dict(mean=float(g.mean()), p50=float(np.median(g)),
                               p90=float(np.percentile(g, 90)), max=float(g.max()),
                               clipped_frac=float((g > args.grad_clip).mean()),
                               clip=args.grad_clip),
                **stats)


def exact_type_ids(corpus, names) -> list[int]:
    """Decision-type NAMES -> the corpus's integer codes, refusing a name the corpus does not know.

    A typo here would otherwise silently route nothing to the exact update and read as "measured,
    no effect".
    """
    if not names:
        return []
    vocab = corpus.fmt.get("decision_types") or []
    if list(names) == ["all"]:
        # Every row on the exact PG: no 1/mu anywhere in the policy update (see --exact-types).
        return list(range(len(vocab)))
    missing = [n for n in names if n not in vocab]
    if missing:
        raise SystemExit("--exact-types %s not in the corpus vocabulary %s" % (missing, vocab))
    return [vocab.index(n) for n in names]


# *** weights_only=False ON EVERY CHECKPOINT LOAD HERE, DELIBERATELY. ***
# PyTorch 2.6 flipped the default to True, which refuses any payload containing a numpy
# scalar, and checkpoints here store histories of them (round(np.float64, 4) is still a
# np.float64). These are files this repo wrote; the flag is not a risk here, and refusing our
# own checkpoints is not a safety win.


def build_parser() -> argparse.ArgumentParser:
    """The trainer's CLI. A function so tools/grad_snr.py measures the gradient at the trainer's
    own defaults instead of a transcribed copy of them."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path, help="one generation's packed corpus")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--init", type=Path, help="checkpoint to warm-start from")
    ap.add_argument("--out", type=Path, required=True, help="checkpoint to write")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256,
                    help="rows per step. Each row encodes every zone's cards through the trunk and keeps those "
                         "activations for backward, so 1024 overflowed a 12 GB card into shared system memory")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--trunk-depth", type=int, default=3,
                    help="matches the AlphaZero trainer that beat Forge on <50k games")
    ap.add_argument("--hidden-dim", type=int, default=1024,
                    help="matches the AlphaZero trainer; the class default of 512 was inherited "
                         "here by accident, not chosen")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    # R-NaD constants. gamma=1 is NOT a tuning knob: it is what makes dropping the
    # forced windows exact (plan M4/M5).
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.2, help="regularisation strength")
    ap.add_argument("--c-vtrace", type=float, default=1.0)
    ap.add_argument("--rho-vtrace", type=float, default=float("inf"))
    ap.add_argument("--neurd-clip", type=float, default=10000.0,
                    help="clip on the per-action advantage. 10,000 is the reference's value and "
                         "TM's --adv-clip default, and is effectively NO clip: Adam normalises "
                         "per parameter, so a large advantage does not produce a large step, and "
                         "clipping low systematically under-weights exactly the high-advantage "
                         "actions that carry the signal. The directional gate (--gate) is what bounds the update; "
                         "this is not.")
    ap.add_argument("--gate", choices=("floor", "centred"), default="floor",
                    help="NeuRD's gate. 'floor' (default): stop pushing an action "
                         "DOWN once pi < --gate-floor / n_legal, never block an upward push. "
                         "'centred': the reference's +-2 band on centred logits, which is a one-way "
                         "ratchet under noisy advantages -- above +2 a logit can only be pushed "
                         "down, so it flattens the policy. See rnad.apply_force_with_floor")
    ap.add_argument("--gate-floor", type=float, default=1e-3,
                    help="the floor gate's TOTAL probability budget (per action: / n_legal)")
    ap.add_argument("--forge-baseline", choices=("value", "zero"), default="value",
                    help="baseline for the --forge-corpus pass. 'zero': no value loss on those rows "
                         "and V == 0 in their targets, because the value head has no input saying "
                         "the opponent is Forge (see the note in main)")
    ap.add_argument("--deal-baseline", action="store_true",
                    help="baseline each game's POLICY correction by the outcome of its twins -- other "
                         "games on the same deal (rnad_loop --deal-repeat) -- instead of V. Unbiased "
                         "(a twin is independent of this game's actions) and it cancels deal luck, "
                         "which V cannot see. Games without a twin keep V")
    ap.add_argument("--eta-transform", type=float, default=None,
                    help="eta of the REWARD TRANSFORM on --corpus (default: --eta). 0 on a corpus whose "
                         "opponent is Forge (rnad_loop --forge-only): its seat records nothing, so the "
                         "net would pay eta*KL on every decision and never be paid back")
    ap.add_argument("--critic", type=Path, default=None,
                    help="a frozen value net (.pt, same architecture) whose V drives v-trace in place of "
                         "the target net's own head -- e.g. checkpoints/value/forgevf_v2.pt. With --lam < 1 "
                         "it also shortens credit assignment to the value change a decision caused")
    ap.add_argument("--policy-baseline", choices=("value", "zero"), default="value",
                    help="what the POLICY correction subtracts: the value head ('value') or nothing "
                         "('zero', grad_snr --baseline zero). The value head is still trained either way")
    ap.add_argument("--neurd-threshold", type=float, default=2.0,
                    help="the centred band, used only with --gate centred")
    ap.add_argument("--exact-types", nargs="*", default=list(EXACT_TYPES_DEFAULT),
                    help="decision types trained by the EXACT policy gradient -A log pi(a) + "
                         "eta KL(pi||pi_reg) instead of NeuRD: the ones whose candidates are "
                         "TIED (byte-identical scorer inputs), so their logits are one shared "
                         "function and NeuRD's per-logit forces do not apply. Pass nothing to disable. "
                         "'all' routes EVERY row there: the score function's pi cancels NeuRD's 1/mu, "
                         "so a sharp policy's rare sampled actions (huge 1/mu) no longer carry "
                         "the whole update")
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--rule-not-argmax", action="store_true",
                    help="the corpus was played GREEDY and has no by_rule column: treat every row whose pick is not "
                         "the actor's argmax as a rule's pick (environment, no policy update)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--adam-beta1", type=float, default=0.0,
                    help="Adam momentum. R-NaD uses 0.0 -- NO MOMENTUM -- deliberately, against a "
                         "non-stationary target: the reference policy moves under the optimiser, "
                         "and momentum carries gradient from before the move into after it. TM "
                         "runs this at 0.0; this loop ran torch's 0.9 default for every run to "
                         "date, which is a silent departure from the algorithm rather than a "
                         "tuning choice.")
    ap.add_argument("--phase-index", type=int, default=0,
                    help="position of THIS generation within the reference phase, 0-based. The "
                         "alpha ramp is defined over a PHASE -- the interval between anchor "
                         "updates -- not over the run, and this trainer only ever sees one "
                         "generation, so the loop tells it where in the phase it is.")
    ap.add_argument("--phase-len", type=int, default=1,
                    help="length of the reference phase in GENERATIONS; the loop's "
                         "--anchor-every. 1 re-anchors every generation, which makes the "
                         "reference teleport and is not what the loop runs.")
    ap.add_argument("--below-games", type=int, default=0,
                    help="train only on game ids below this (the complement of --holdout-games)")
    ap.add_argument("--holdout-games", type=int, default=0,
                    help="exclude game ids below this from training; see the note at the "
                         "row selection")
    ap.add_argument("--assume-on-policy", action="store_true",
                    help="force pi/mu = 1, making v-trace plain TD(lambda). For learning "
                         "the value of the policy that GENERATED the corpus, e.g. V^Forge "
                         "from a Forge-piloted corpus whose mu is meaningless. Requires "
                         "--value-only.")
    ap.add_argument("--value-only", action="store_true",
                    help="warm-up iteration: fit the critic, do not move the policy")
    ap.add_argument("--anchor", type=Path, help="previous anchor checkpoint (pi_prev)")
    ap.add_argument("--anchor-prev", type=Path, help="the one before it (pi_prev_prev)")
    ap.add_argument("--onpolicy-row-tol", type=float, default=5e-2,
                    help="a row counts as off-policy past this |pi/mu - 1|. Well above float32 "
                         "divergence between the two forward passes (6.4e-4 at generation 4, and "
                         "growing with logit magnitude) and well below a real bug (1e-1 or more)")
    ap.add_argument("--onpolicy-max-frac", type=float, default=1e-3,
                    help="fraction of such rows tolerated; a wrong net moves essentially all of "
                         "them, so this is the shape that separates a bug from rounding")
    ap.add_argument("--actor-temp", type=float, default=1.0,
                    help="the temperature the actor SAMPLED at (exploration). mu is then softmax(logits/T): "
                         "the parity guard checks that, and v-trace uses the real ratios pi/mu")
    ap.add_argument("--no-is-c", action="store_true",
                    help="drop the per-row min(1, pi/mu) weight on the policy update. It is 1.0 on-policy; "
                         "under --actor-temp it re-weights explored rows on top of the 1/mu already in "
                         "the correction, which biases the update whenever TD errors are not mean-zero")
    ap.add_argument("--allow-off-policy", action="store_true",
                    help="downgrade the on-policy invariant to a warning, for a corpus that is "
                         "DELIBERATELY off-policy (a replay window, or a lagging actor)")
    ap.add_argument("--forge-corpus", type=Path, nargs="+", default=None,
                    help="a SECOND corpus whose games were played against an opponent "
                         "that is not the net (a Forge seat). Trained in its own pass with "
                         "the reward transform disabled, because that term is an exchange "
                         "with an opponent who has no policy. Self-play supplies the "
                         "exchange; this corpus supplies states self-play cannot "
                         "reach. Takes SEVERAL paths: the net must play both seats "
                         "against Forge or it never learns from the other chair, "
                         "and each batch pins one seat.")
    ap.add_argument("--ppo-clip", type=float, default=0.0,
                    help="PPO instead of NeuRD: the clipped surrogate -min(r*A, clip(r, 1-eps, 1+eps)*A) with "
                         "r = pi/mu against the actor's own recorded mu, on every decision the policy made, "
                         "A = GAE(--lam) from the critic, normalised per batch. 0 = off. Requires --eta 0: "
                         "PPO here has no reference policy")
    ap.add_argument("--ppo-ent", type=float, default=0.0,
                    help="--ppo-clip: entropy bonus coefficient (normalised entropy of the policy's legal options)")
    ap.add_argument("--critic-train", action="store_true",
                    help="train the --critic net alongside the policy, on this corpus's GAE value targets, with "
                         "its own optimiser, and write it to --critic-out. Valid only on a corpus of independent "
                         "games: a rollout corpus's replays are near-duplicates of their base games")
    ap.add_argument("--critic-out", type=Path, default=None, help="--critic-train: where the trained critic goes")
    ap.add_argument("--critic-lr", type=float, default=None, help="--critic-train: its learning rate (default --lr)")
    train_speed.add_args(ap)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        # A spill must raise, not crawl: on Windows an allocation past the card overflows into shared system memory
        # and every later step runs over PCIe while utilisation still reads 100%.
        torch.cuda.set_per_process_memory_fraction(0.95, torch.device(args.device).index or 0)

    t0 = time.perf_counter()
    corpus = RnadCorpus(args.corpus, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, args.device, corpus, args.matrix)
    net = build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
    if args.init and args.init.exists():
        net.load_state_dict(torch.load(args.init, map_location=args.device, weights_only=False)["model_state_dict"])

    target_net = build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
    target_net.load_state_dict(net.state_dict())
    train_speed.compile_heads(net, args.compile)
    train_speed.compile_heads(target_net, args.compile)
    if args.ppo_clip > 0:
        # *** PPO HERE IS THE PLAIN ALGORITHM: no reference policy, no tempered actor, no Forge pass. ***
        # Each of these would change what the comparison measures, so a run that asks for one is refused
        # rather than run as a hybrid.
        bad = [n for n, on in (("--eta must be 0", args.eta != 0.0),
                               ("--actor-temp must be 1", args.actor_temp != 1.0),
                               ("--forge-corpus is not part of it", bool(args.forge_corpus)),
                               ("--deal-baseline is not part of it", args.deal_baseline),
                               ("--policy-baseline must be value", args.policy_baseline != "value"))
               if on]
        if bad:
            raise SystemExit("--ppo-clip: " + "; ".join(bad))
    if args.critic_train and (args.critic is None or args.critic_out is None):
        raise SystemExit("--critic-train needs --critic (its starting weights) and --critic-out")
    load_critic(args, corpus, feed)
    args.critic_opt = None
    critic_opt_state = None
    if args.critic_train:
        cparams = [p for p in args.critic_net.parameters() if p.requires_grad]
        args.critic_opt = torch.optim.Adam(cparams, lr=args.critic_lr or args.lr, betas=(args.adam_beta1, 0.999))
        # the critic's moments are run state, as the policy's are: restored from the checkpoint it starts from
        cst = torch.load(args.critic, map_location=args.device, weights_only=False).get("optimizer_state_dict")
        if cst:
            args.critic_opt.load_state_dict(cst)
            for g in args.critic_opt.param_groups:
                g["lr"] = args.critic_lr or args.lr
                g["betas"] = (args.adam_beta1, 0.999)
            critic_opt_state = "restored"
        else:
            critic_opt_state = "fresh"

    def load_anchor(p):
        if p is None or not Path(p).exists():
            return None
        a = build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
        a.load_state_dict(torch.load(p, map_location=args.device, weights_only=False)["model_state_dict"])
        a.eval()
        return train_speed.compile_heads(a, args.compile)

    rows = np.arange(len(corpus))
    lp_prev = anchor_log_probs(load_anchor(args.anchor), corpus, feed, rows,
                               args.batch_size, args.device)
    lp_prev_prev = (lp_prev if args.anchor_prev is None
                    else anchor_log_probs(load_anchor(args.anchor_prev), corpus, feed, rows,
                                          args.batch_size, args.device))

    # *** pi_reg REACHES THE UPDATE TWICE, AS IN TM. *** Through the reward transform (compute_targets' KL) and
    # through q_vr's per-action term -eta*log(pi/pi_reg) (see policy_loss for why that form is kept).
    #
    # ONE ALPHA FOR THE GENERATION, taken at its MIDPOINT. The reference refreshes its v-trace
    # table per epoch and so can move alpha with the step; ours computes every corpus's targets up
    # front, before any gradient step, because with two corpora a pass that trains first would
    # invalidate the second's on-policy ratios. The midpoint is the representative value of a ramp
    # that is linear over the generation.
    alpha = rnad.anchor_alpha(args.phase_index + 0.5, 0, args.phase_len)
    lp_reg = (lp_prev if lp_prev_prev is lp_prev
              else alpha * lp_prev + (1.0 - alpha) * lp_prev_prev)
    t_anchor = time.perf_counter() - t0

    # ONE OPTIMISER FOR THE WHOLE RUN, restored from the checkpoint the loop hands back as
    # --init. Reported in the stats line, because an optimiser that silently failed to restore
    # looks exactly like one that restored -- the losses stay plausible either way.
    params, _ = trained_parameters(net)
    opt = torch.optim.Adam(params, lr=args.lr, betas=(args.adam_beta1, 0.999))
    opt_state = "fresh"
    if args.init and args.init.exists():
        ck = torch.load(args.init, map_location=args.device, weights_only=False)
        if ck.get("optimizer_state_dict"):
            opt.load_state_dict(ck["optimizer_state_dict"])
            # load_state_dict restores the SAVED hyperparameters with the moments: the run's --lr would be
            # silently replaced by whatever lr wrote the checkpoint
            for g in opt.param_groups:
                g["lr"] = args.lr
                g["betas"] = (args.adam_beta1, 0.999)
            opt_state = "restored (%d params with moments)" % len(opt.state_dict()["state"])
        else:
            opt_state = "fresh (--init checkpoint carries none)"

    # Target passes for EVERY corpus first, while the net is still the one that acted.
    forge_specs = []
    for fpath in (args.forge_corpus or []):
        if not Path(fpath).exists():
            continue
        fc = RnadCorpus(fpath, expect_layout_hash=LAYOUT_HASH)
        ffeed = NetFeed(torch, args.device, fc, args.matrix)
        frows = np.arange(len(fc))
        f_prev = anchor_log_probs(load_anchor(args.anchor), fc, ffeed, frows,
                                  args.batch_size, args.device)
        f_prev_prev = (f_prev if args.anchor_prev is None
                       else anchor_log_probs(load_anchor(args.anchor_prev), fc, ffeed, frows,
                                             args.batch_size, args.device))
        fargs = copy.copy(args)
        fargs.eta_transform = 0.0
        if args.forge_baseline == "zero":
            # *** THE VALUE HEAD CANNOT TELL A FORGE GAME FROM A SELF-PLAY GAME. *** Nothing in the
            # state says who the opponent is, so fitting V on Forge outcomes (the net loses most)
            # drags its prediction down for self-play states too, and baselines the Forge rows with a
            # self-play value: one generation with half its games vs Forge measurably cost play vs
            # Forge. Here the Forge pass takes NO value loss
            # and a ZERO baseline -- unbiased for NeuRD, whose within-state centring removes any
            # constant, only noisier -- so V is trained on self-play alone.
            fargs.zero_value = True
            fargs.value_weight = 0.0
        f_reg = (f_prev if f_prev_prev is f_prev
                 else alpha * f_prev + (1.0 - alpha) * f_prev_prev)
        forge_specs.append((fc, ffeed, fargs, f_reg,
                            compute_targets(net, target_net, fc, ffeed, frows, f_reg, fargs)))

    print("PHASE generation %d of %d, alpha %.3f" % (args.phase_index + 1, args.phase_len, alpha),
          file=sys.stderr, flush=True)

    stats = train_generation(net, target_net, corpus, feed, args, lp_reg,
                             value_only=args.value_only, opt=opt)

    # *** THE SECOND PASS: games against an opponent that is not the net. ***
    # A separate corpus rather than a merged one, deliberately. Each corpus carries its OWN card
    # table (local indices), so merging would need a remap; and the two need different reward
    # handling anyway, which a per-game flag in one corpus would have to carry through the format.
    # Two passes need neither.
    stats_forge = None
    forge_rows = 0
    gstep = stats["steps"]
    for fc, ffeed, fargs, f_reg, pre in forge_specs:
        stats_forge = train_generation(net, target_net, fc, ffeed, fargs, f_reg,
                                       value_only=args.value_only, opt=opt, precomputed=pre)
        gstep += stats_forge["steps"]
        forge_rows += len(fc)

    save_checkpoint(net, corpus, args, args.out, stats, opt=opt)
    if args.critic_train:
        save_checkpoint(args.critic_net, corpus, args, args.critic_out, stats.get("critic_fit"),
                        opt=args.critic_opt)

    dt = time.perf_counter() - t0
    print(json.dumps({
        "rows": len(corpus), "games": len(corpus.game_blocks),
        "mode": "value-only" if args.value_only else "policy+value",
        "steps": stats["steps"],
        "entropy_norm": round(stats["entropy"], 4),
        "mean_abs_adv": round(stats["adv"], 4),
        "value_loss": round(stats["value_loss"], 4),
        "mean_KL_paid": round(stats["kl"], 4),
        "forge_rows": forge_rows,
        "forge_steps": gstep - stats["steps"],
        # The ramp's resolved value, so a reference that has gone inert is visible in the
        # journal rather than only in a checkpoint's args. alpha == 1.0 on EVERY generation of
        # a run means the two-timescale reference is a hard swap; that shipped once.
        "phase": [args.phase_index, args.phase_len],
        "alpha": round(alpha, 4),
        "forge_entropy": (round(stats_forge["entropy"], 4) if stats_forge else None),
        "forge_abs_adv": (round(stats_forge["adv"], 4) if stats_forge else None),
        "is_ratio": [round(stats["ratio_mean"], 3), round(stats["ratio_p99"], 3),
                     round(stats["ratio_max"], 3)],
        # THE JAVA/PYTHON FORWARD-PASS DIVERGENCE, tracked as a first-class number. is_ratio is
        # rounded to 3 decimals and so cannot resolve a trend spanning several orders of magnitude
        # below that -- by the time it shows 1.001 the quantity has long moved. This is mean |pi/mu - 1|
        # in full precision, and it is the drift that putting the actor in Java risks.
        "onpolicy_dev": float("%.3g" % stats["onpolicy_dev"]),
        # *** WHETHER THE GATE BINDS, AND HOW SHARP THE ACTOR IS. *** gate_blocked is the share of
        # forced legal logits the gate zeroed; actor_* are the policy that PLAYED this corpus,
        # before any update. The drafter's flattening was read off exactly these.
        "gate": stats["gate"],
        "gate_blocked": round(stats["gate_blocked"], 5),
        "gate_blocked_by_type": stats["gate_blocked_by_type"],
        "exact_rows": stats["exact_rows"],
        **stats.get("deal", {}),
        "actor_entropy_norm": stats["actor"].get("entropy_norm"),
        "actor_entropy_nats": stats["actor"].get("entropy_nats"),
        "actor_p_top": stats["actor"].get("p_top"),
        "actor_p_top_p90": stats["actor"].get("p_top_p90"),
        "actor_by_type": stats["actor"].get("by_type"),
        # The norm BEFORE clip_grad_norm_ touched it, per optimiser step. clipped_frac near 1 means
        # every step was rescaled and the clip, not the gradient, set the step size.
        "grad_norm_preclip": {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in stats["grad_norm"].items()},
        "heads_not_trained": stats["skipped_heads"],
        "optimizer": opt_state,
        # --ppo-clip: the clip, the entropy bonus, lambda as resolved, and what the trust region did
        "ppo": (dict(stats["ppo"], clip=args.ppo_clip, ent=args.ppo_ent, lam=args.lam)
                if stats.get("ppo") else None),
        "critic_fit": (dict(stats["critic_fit"], start=str(args.critic), out=str(args.critic_out),
                            lr=args.critic_lr or args.lr, optimizer=critic_opt_state)
                       if stats.get("critic_fit") else None),
        "anchor_s": round(t_anchor, 1), "total_s": round(dt, 1),
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
