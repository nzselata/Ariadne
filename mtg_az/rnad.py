"""
R-NaD for MtG: the reward transform, v-trace, and the all-actions NeuRD update.

PORTED, not derived, from the sibling Root implementation (`TabletopGames/tools/root_rnad.py`),
which is itself a port of Perolat et al. (arXiv:2206.15378) and DeepMind's reference
`open_spiel/python/algorithms/rnad/rnad.py`. Root rather than Terraforming Mars, because TM's own
`RNAD_AUDIT.md` opens by stating it is NOT running R-NaD -- three of the four load-bearing pieces (the v-trace
state-action estimate, the all-actions NeuRD update, and the two-timescale reference) are absent
there. Root's trainer was written later and carries every fix.

The docstrings below keep the sibling's hard-won reasoning. Two failures it records are worth
restating because they are what this file exists to avoid:

  * A trainer whose docstring said NeuRD while the code was plain REINFORCE, `-(adv * log_prob)`.
    It diverged to an ever more negative policy loss, because log pi is unbounded below and a negative
    advantage is rewarded without limit for driving it down.
  * The replacement bounded the loss but moved only the SAMPLED action's logit, and converged to
    exactly uniform. Moving one logit by -(pi * adv) while sampling
    that action with probability pi makes the expected update quadratic in pi, so any systematically
    signed advantage drags the whole policy toward or away from uniform for reasons having nothing
    to do with which action was good.

WHAT DIFFERS HERE FROM ROOT, and it is a simplification in our favour. Root is four-player
constant-sum and has to spread the acting seat's penalty across three others, buying no theory.
MtG as we play it is TWO-PLAYER ZERO-SUM, which is exactly what R-NaD is proved for,
so `reward_transform_weights` collapses to the paper's `(1 - 2*1{i == psi})` and nothing here needs
a four-player caveat.

GAMMA IS 1 AND THAT IS LOAD-BEARING. Forced decisions -- most windows -- are not
recorded at all. Dropping them is EXACT only when no discounting happens across the gap; with
gamma < 1 the skipped steps would silently shorten every horizon. The default here is 1.0 and
callers should not change it without accounting for the unrecorded steps.
"""
from __future__ import annotations

import numpy as np
import torch


# --------------------------------------------------------------------------- reward transform

def reward_transform_weights(n_seats: int, acting_seat: np.ndarray) -> np.ndarray:
    """
    The seat-vs-field coefficient on eta * log(pi/pi_reg), per seat, per decision.

        r~^i = r^i + ( 1{i != psi}/(n-1) - 1{i == psi} ) * eta * log( pi(a|o) / pi_reg(a|o) )

    The acting seat pays the regularisation; the field is paid it, split equally. The weights sum
    to zero across seats by construction, so the transform leaves `sum_i r^i` unchanged and the
    game stays zero-sum. With n_seats == 2 this is exactly the paper's `(1 - 2*1{i == psi})`:
    -1 for the actor, +1 for the opponent.

    Returns (T, n_seats).
    """
    if n_seats < 2:
        raise ValueError("R-NaD needs at least two seats; got %d" % n_seats)
    t = len(acting_seat)
    w = np.full((t, n_seats), 1.0 / (n_seats - 1), dtype=np.float64)
    w[np.arange(t), acting_seat] = -1.0
    return w


# --------------------------------------------------------------------------- v-trace

def vtrace_sequence(values, next_values, rewards, ratios, gamma: float = 1.0,
                    lam: float = 1.0, c_bar: float = 1.0, rho_bar: float = float("inf")):
    """
    v-trace over ONE seat's own decision subsequence, in order.

        delta_k    = R_k + gamma * V_{k+1} - V_k
        v_target_k = V_k + rho_k * delta_k + lam * gamma * c_k * (v_target_{k+1} - V_{k+1})

    with `rho_k = min(rho_bar, ratio_k)` and `c_k = min(c_bar, ratio_k)`.

    `values[k]`      is V(o) at this seat's k-th decision.
    `next_values[k]` is V(o) at its NEXT decision (0 past the end of the game).
    `rewards[k]`     is everything accrued to this seat BETWEEN decision k and decision k+1,
                     including the regularisation the opponent's actions paid it and, on the last
                     element, the terminal outcome.
    `ratios[k]`      is pi(a_k|o_k) / mu(a_k|o_k), the target-over-behaviour ratio.

    WHAT IS APPROXIMATED HERE, STATED PLAINLY. The importance ratio corrects only this seat's OWN
    action choices. Between its decisions the opponent acts under a behaviour policy that also
    differs from the target, and that drift is not corrected -- those actions are treated as part
    of the environment. OpenSpiel corrects both sides because it holds whole trajectories in the
    batch; this corpus stores one row per decision, so the same correction would need the
    opponent's mu per intervening step. It is a real approximation, not an oversight, and it biases
    toward the behaviour policy in proportion to how far the opponent has moved since the corpus
    was generated. In self-play both seats are the SAME net, which is why that bias stays small
    here and why a corpus must not be reused across many anchor updates.

    Returns (v_target, correction), where `correction` is the term NeuRD needs for the sampled
    action's action-value:

        correction_k = R_k + gamma * v_target_{k+1} - V_k
    """
    n = len(values)
    v_target = np.zeros(n, dtype=np.float64)
    correction = np.zeros(n, dtype=np.float64)

    next_v_target = 0.0
    next_value = 0.0
    for k in range(n - 1, -1, -1):
        rho = min(rho_bar, ratios[k])
        c = min(c_bar, ratios[k])
        delta = rewards[k] + gamma * next_values[k] - values[k]
        v_target[k] = (values[k] + rho * delta
                       + lam * gamma * c * (next_v_target - next_value))
        correction[k] = rewards[k] + gamma * next_v_target - values[k]
        next_v_target = v_target[k]
        next_value = values[k]
    return v_target, correction


# --------------------------------------------------------------------------- NeuRD

def apply_force_with_threshold(logits, force, threshold: float, threshold_center):
    """
    NeuRD's directional gate. NOT a clamp, and the difference is the whole point.

    A logit that has drifted past the threshold may still be pushed back toward the centre; only
    pushing it FURTHER OUT is blocked:

        can_decrease = logit - centre > -threshold      (may receive negative force)
        can_increase = logit - centre <  threshold      (may receive positive force)

    The sibling's earlier implementation used `logit.clamp(-6, 6)`, which has zero gradient outside
    the range IN BOTH DIRECTIONS. A logit that once left the band was frozen there permanently,
    with no force able to bring it back -- a fix for an unbounded objective that created an
    absorbing one instead.

    The centre is the legal-action MEAN logit, not an absolute constant. `log_softmax` is
    shift-invariant, so the absolute level of a state's logit vector is a free gauge that nothing
    in the objective pins; thresholding against zero would threshold the gauge rather than any
    quantity that affects play.

    The returned quantity is `logit * stop_grad(force)`, whose gradient with respect to the logit
    is exactly the gated force -- a surrogate whose VALUE is meaningless and whose GRADIENT is the
    NeuRD update.
    """
    can_decrease = (logits - threshold_center) > -threshold
    can_increase = (logits - threshold_center) < threshold
    gated = can_decrease * force.clamp(max=0.0) + can_increase * force.clamp(min=0.0)
    return logits * gated.detach()


def apply_force_with_floor(logits, force, pi, legal, floor: float):
    """
    NeuRD's gate in PROBABILITY space: stop pushing an action DOWN once pi(a) < floor / n_legal;
    never block an upward push.

    *** WHY NOT THE CENTRED-LOGIT GATE (apply_force_with_threshold). *** The gate exists because
    NeuRD's force does not vanish as a policy saturates: a dominated action's advantage stays
    negative forever, so its logit runs to -inf. That is the ONLY runaway. An upward push needs no
    gate, because the leader's advantage is measured against a value its own probability dominates
    and so decays to zero as pi(leader) -> 1. The +-2 centred-logit band therefore did two things,
    and only one of them was needed:
      * the floor at -2 bounded the dominated actions -- the intended job -- but in LOGIT units, so
        its probability depends on the action count: the bad move keeps 1.8% on a 2-way decision;
      * the ceiling at +2 was a ONE-WAY RATCHET under noise: above +2 a logit can only be pushed
        down, and with advantages that are mostly noise it is pushed down half the time.
    On a drafter under the band, the top centred logit fell generation over generation while T=1
    play stayed well behind greedy play. In tabular simulation with a weak best-action signal
    against noise, the band rarely finds the best action on a wide decision where this floor
    nearly always does; with clean signal the floor also leaves far less mass on the bad action,
    and logits stay bounded (with no gate they run away).

    `floor` is a TOTAL budget: floor / n_legal per action, so at most `floor` of the mass sits on
    floored actions whatever the branching. Same surrogate form as the threshold gate: the VALUE is
    meaningless and the GRADIENT is the gated force.
    """
    n_legal = legal.sum(-1, keepdim=True).clamp(min=1.0)
    can_decrease = (pi.detach() > floor / n_legal).to(force.dtype)
    gated = can_decrease * force.clamp(max=0.0) + force.clamp(min=0.0)
    return logits * gated.detach()


def neurd_advantage(logits, q_vr, legal, is_correction=None, clip: float = 100.0):
    """
    The per-action advantage NeuRD pushes on, and the policy it is weighted by.

        adv(a) = q_vr(a) - sum_b pi(b) * q_vr(b)

    The baseline is WITHIN THE STATE, over actions, so `sum_a pi(a) * adv(a) = 0` exactly. That
    identity is what makes the update free of the flattening drift described at the top of this
    file. Subtracting V(s), or a batch mean, is not a substitute: a global offset cannot correct a
    per-state one.

    Factored out of `neurd_loss` so a guard can assert that identity against the code that actually
    runs. A guard that recomputes the formula from the same paper cannot fail -- it agrees with
    itself no matter what the shipped function does. See `tools/rnad_check.py`.

    `is_correction` IS DELIBERATELY UNUSED BY THE CALLER. The reference threads an
    `importance_sampling_correction` into `get_loss_nerd` and then passes ones for every player --
    a no-op. The hook is kept because the reference has it and someone will look for it; supplying
    anything other than ones would be a departure from R-NaD, not a fix to it.

    Returns (pi, adv), both (B, K), with adv detached and illegal slots zeroed.
    """
    masked_logits = logits.masked_fill(legal <= 0, float("-inf"))
    pi = torch.softmax(masked_logits, dim=-1) * legal

    adv = q_vr - (pi * q_vr).sum(-1, keepdim=True)
    if is_correction is not None:
        adv = is_correction.unsqueeze(-1) * adv
    adv = (adv * legal).clamp(-clip, clip).detach()
    return pi, adv


def neurd_loss(logits, q_vr, legal, is_correction=None, clip: float = 100.0,
               threshold: float = 2.0, floor: float | None = None, stats: dict | None = None):
    """
    The all-actions NeuRD update. Every legal logit moves, each by its own advantage.

    `logits` and `q_vr` are (B, K); `legal` is (B, K) in {0,1}. Padded slots contribute nothing.

    `floor` set: the probability-floor gate (apply_force_with_floor) and `threshold` is ignored.
    `floor` None: the reference's centred-logit gate at +-`threshold`.

    `stats`, if given, ACCUMULATES `gate_forced` (legal logits that received a nonzero force) and
    `gate_blocked` (those the gate zeroed). Their ratio is the one direct readout of whether a gate
    binds -- without it the only symptom is a policy that quietly stops sharpening. It also holds
    `rows_forced` / `rows_blocked`, the same two counts PER ROW for THIS call only (overwritten,
    not accumulated), so a caller can bin them by decision type, and `blocked_mask` / `adv`, the
    (B, K) per-candidate versions, so a probe can ask about ONE option (e.g. the pass).
    """
    n_legal = legal.sum(-1, keepdim=True).clamp(min=1.0)
    pi, adv = neurd_advantage(logits, q_vr, legal, is_correction, clip)

    # Centre on the LEGAL-action mean. OpenSpiel divides by the slot count rather than the legal
    # count here; issue #1156 reports that as a bug, acknowledged upstream. Our rows are ragged and
    # padded to the batch maximum -- n_cand varies widely and is usually small -- so on a batch whose widest row
    # is large the wrong denominator would be badly wrong.
    centre = (logits * legal).sum(-1, keepdim=True) / n_legal
    centred = (logits - centre) * legal

    if floor is not None:
        forced = apply_force_with_floor(centred, adv, pi, legal, floor)
        blocked = (adv < 0) & (pi.detach() <= floor / n_legal)
    else:
        forced = apply_force_with_threshold(centred, adv, threshold, torch.zeros_like(centred))
        blocked = ((adv < 0) & (centred <= -threshold)) | ((adv > 0) & (centred >= threshold))
    if stats is not None:
        live = (legal > 0) & (adv != 0)
        stats["rows_forced"] = live.sum(-1).detach()
        stats["rows_blocked"] = (live & blocked).sum(-1).detach()
        stats["blocked_mask"] = (live & blocked).detach()          # (B, K), this call's
        stats["adv"] = adv.detach()                                 # (B, K), this call's
        stats["gate_forced"] = stats.get("gate_forced", 0) + int(stats["rows_forced"].sum())
        stats["gate_blocked"] = stats.get("gate_blocked", 0) + int(stats["rows_blocked"].sum())

    # SUM over legal actions, then mean over states -- the reference's normalisation.
    #
    # NOT a per-state mean over actions. NeuRD's update is per-logit: each legal logit is its own
    # update, which is why the reference sums. Dividing by the action count shrinks the per-logit
    # gradient on exactly the states with the most choice, and high-branching decisions are where
    # policy shape matters most.
    per_state = (legal * forced).sum(-1)
    return -per_state.mean()


def vtrace_game(values, actors, result, kl, ratios, player, eta: float,
                gamma: float = 1.0, lam: float = 1.0,
                c_bar: float = 1.0, rho_bar: float = float("inf"),
                n_players: int = 2, _defect=None):
    """V-trace over ONE GAME'S FULL TIMELINE, both seats interleaved, for one player.

    Ported from tm_net.v_trace, which is the version that learns. The previous implementation here
    scanned each seat's OWN decision subsequence and is wrong in three ways that only coincide
    with this one when every importance ratio is exactly 1:

      1. THE IMPORTANCE RATIO SPANS THE OPPONENT'S MOVES. Between two of a player's decisions the
         opponent acts several times, and `is_eff` accumulates their ratios too -- it resets to 1
         only at the player's own rows. A per-seat scan multiplies in only the seat's own ratio and
         silently treats the opponent as part of a stationary environment.
      2. THE CORRECTION CARRIES NO REGULARISATION. `dr` accumulates the game reward alone; only
         `ru` -- which feeds the value target -- carries `-eta*kl`. The old code put the
         regularisation into a single `rew` used for BOTH, which double-counts the current row: the
         per-action term in q_vr is already the regularisation for that row.
      3. PERSPECTIVE IS A SIGN ARRAY, NOT A SUBSET. `sgn` is +1 at this player's rows and -1 at the
         opponent's, and it multiplies the value, the outcome AND the KL. The sign flip on the KL
         is R-NaD's two-sided transform: the acting seat pays eta*KL and the other receives it.
         Without it the transformed game is not zero-sum and the convergence result does not hold.

    `values`, `actors`, `result`, `kl`, `ratios` are the game's rows IN DECISION ORDER. `result` is
    seat-relative (+1 if the row's own actor won), as the corpus stores it.

    Returns (v_target, disc_rew, next_vt, is_carry), each defined at this player's own rows and
    zero elsewhere. `q_vr`'s sampled-action term is then
    `(disc_rew + is_carry * next_vt - value) / mu`, exactly tm_net.q_from_vtrace.
    """
    n = len(values)
    o_vt = np.zeros(n, dtype=np.float64)
    o_dr = np.zeros(n, dtype=np.float64)
    o_nvt = np.zeros(n, dtype=np.float64)
    o_is = np.zeros(n, dtype=np.float64)

    c_rew = c_ru = c_nextv = c_nextvt = 0.0
    c_is = 1.0                      # *** ONE, NOT ZERO. *** At zero the terminal row's target
                                    # collapses to V(s) and the outcome never enters it at all.
    # `_defect` exists ONLY so the tests can prove they bite, as tm_vtrace_check does. Each value
    # is a real mistake that trains happily and means something else.
    if _defect == "is_init_zero":
        c_is = 0.0
    for i in range(n - 1, -1, -1):
        own = actors[i] == player
        # *** THE SEAT-VS-FIELD COEFFICIENT, FOR ANY NUMBER OF PLAYERS. ***
        # The acting seat PAYS the regularisation and the field is paid it, SPLIT EQUALLY, so the
        # weights sum to zero and the transformed game stays zero-sum:
        #     r~^i = r^i + ( 1{i != psi}/(n-1) - 1{i == psi} ) * eta * KL
        # Two seats is the n=2 special case where 1/(n-1) is exactly 1, which is why this looked
        # like a plain sign flip. An 8-seat draft pod is n=8 and the field's share is 1/7; using
        # -1 there would pay out seven times what the actor paid and the game would not be
        # zero-sum, which voids R-NaD's convergence result. Ported from
        # root_rnad.reward_transform_weights, which is the 4-player version of the same line.
        sgn = 1.0 if own else -1.0 / (n_players - 1)
        # PERSPECTIVE (value, outcome) is NOT the same coefficient as the regularisation EXCHANGE.
        # From player k's view an opponent's value and an opponent-relative outcome flip sign
        # outright; only the eta*KL payment is SPLIT across the field.
        psgn = 1.0 if own else -1.0
        v_i = values[i] * psgn
        # The outcome is collected ONCE, at the GAME's last decision, not on every row.
        r_i = (result[i] * psgn) if i == n - 1 else 0.0
        ent_i = -eta * kl[i] * sgn
        if _defect == "no_opp_flip":       # A4 undone: the opponent's term left unsigned
            ent_i = -eta * kl[i]
        elif _defect == "own_reg_only":    # the per-seat scan's behaviour: own half only
            ent_i = -eta * kl[i] if own else 0.0
        elif _defect == "reg_in_correction":   # regularisation double-counted into dr
            pass
        cs_i = ratios[i]

        ru = r_i + c_ru + ent_i
        dr = r_i + c_rew + (ent_i if _defect == "reg_in_correction" else 0.0)
        is_eff = cs_i * c_is

        our_vt = (v_i
                  + min(is_eff, rho_bar) * (ru + gamma * c_nextv - v_i)
                  + lam * gamma * min(is_eff, c_bar) * (c_nextvt - c_nextv))

        if own:
            # Emitted BEFORE the carry moves: q_vr bootstraps off the state entering this row.
            o_vt[i], o_dr[i], o_nvt[i], o_is[i] = our_vt, dr, c_nextvt, c_is
            c_rew = c_ru = 0.0
            c_nextv, c_nextvt = v_i, our_vt
            c_is = 1.0
        else:
            c_rew, c_ru = dr, ru
            c_is = is_eff
    return o_vt, o_dr, o_nvt, o_is


# --------------------------------------------------------------------------- anchor schedule

def anchor_alpha(step: int, iteration_start: int, iteration_size: int) -> float:
    """
    R-NaD's two-timescale reference ramp:  alpha = min(1, 2*(n - n_start)/delta_m).

        log pi_reg = log pi_prev * alpha + log pi_prev_prev * (1 - alpha)

    The reference is a geometric interpolation between the TWO previous anchors, ramped over the
    first half of each iteration. A hard swap instead makes `log(pi/pi_reg)` snap to zero at every
    boundary and grow until the next one, so the regularised return sawtooths and a value head
    fitted on earlier batches systematically over-predicts.
    """
    if iteration_size <= 0:
        return 1.0
    return float(min(1.0, 2.0 * (step - iteration_start) / iteration_size))
