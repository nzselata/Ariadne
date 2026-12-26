"""The rollout policy update -- ONE definition for every learner: the gameplay pilot, the drafter, the builder roles.

A rollout pairs a GREEDY base with a replay that deviates at ONE decision (a play, a pick, a card swapped into a
deck), on the same deal and seed. Its advantage A is replay minus base for the deviating seat -- the outcome
difference, or GRADED: the pilot's value head some turns after the paths diverge -- so the base game is the
baseline and no importance ratio, temperature or value baseline enters. Per deviation row s:

    loss = - A/2 * (log pi(alt|s) - log pi(greedy|s))              pairwise_pg
           + eta * KL(pi(.|s) || pi_anchor(.|s))                    masked_kl, the trust region
           + keep_kl * KL(pi(.|s') || pi_clone(.|s'))  on ORDINARY states s' (masked_kl again)

d/dlogits of the log-ratio is e_alt - e_greedy (the softmax terms cancel), so each row moves exactly two logits
by a bounded amount -- which is why this cuts through noise where the all-actions outcome gradient did not
(the drafter's outcome policy gradient is mostly noise, and gameplay outcome-PG falls where rollouts
rise). Nothing here knows what a decision IS: the caller supplies log-probs over whatever the policy
chooses among -- pilot candidates, a pack, a spell/land group's share, the offered land counts.

*** THE EXPRESSIONS ARE tools/train_rollout.py's, MOVED HERE UNCHANGED. *** Two hand-kept copies of one
function is the configuration this project has paid for before (the drifted encoders); the draft and build
trainers import these rather than re-deriving them. tests/test_rollout_loss.py pins the gameplay numbers.
"""
from __future__ import annotations

import numpy as np
import torch

LP_FLOOR = -30.0      # log pi clamped here inside the KL: an illegal slot is -inf, and -inf * 0 is NaN


def pairwise_pg(lp: torch.Tensor, alt: torch.Tensor, greedy: torch.Tensor, adv: torch.Tensor,
                neg_floor: float = 0.0, adv_cap: float = 0.0, weight: torch.Tensor | None = None) -> torch.Tensor:
    """-(A/2) * (log pi(alt) - log pi(greedy)), mean over rows. lp (B, K); alt, greedy (B,) indices; adv (B,).

    *** A LOG-PROBABILITY GRADIENT DOES NOT SATURATE. *** Pushing log pi(alt) down is as strong for an alternative the
    policy already gives 1e-9 as for a close call, so a "the policy was right" label at a confident decision cannot
    change that decision and spends its whole gradient on the shared weights -- moving decisions it says nothing about.
    neg_floor > 0 scales a negative label by min(1, pi(alt) / neg_floor) (current policy, no gradient through the
    weight): nothing is pushed below the floor. adv_cap > 0 clips each label to +-adv_cap, so a single large label
    cannot dominate an update. weight (B,) scales each pair's term after the cap: a share of the step, not a label.
    """
    a = lp.gather(1, alt.long().view(-1, 1)).squeeze(1)
    g = lp.gather(1, greedy.long().view(-1, 1)).squeeze(1)
    if adv_cap > 0:
        adv = adv.clamp(-adv_cap, adv_cap)
    if neg_floor > 0:
        w = (a.detach().exp() / neg_floor).clamp(max=1.0)
        adv = torch.where(adv < 0, adv * w, adv)
    term = 0.5 * adv * (a - g)
    if weight is not None:
        term = term * weight
    return -term.mean()


def masked_kl(lp: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(pi || ref) over the legal entries (mask > 0), mean over rows. ref must be FINITE where mask is 0."""
    return ((lp.exp() * (lp.clamp(min=LP_FLOOR) - ref)) * mask).sum(-1).mean()


def finite_ref(ref_lp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """A reference log-prob tensor with its masked (-inf) slots zeroed, as masked_kl requires."""
    return torch.where(mask > 0, ref_lp, torch.zeros_like(ref_lp))


def gap_readout(before, after, adv) -> dict:
    """On DECISIVE rows: does the update move each pair the way its rollout said?

    `gain` = mean of sign(A) * (gap_after - gap_before): > 0 means pairs moved toward the rollout's verdict.
    `right_after` = share whose gap now has the rollout's sign. On HELD-OUT deals (or pods) these say whether
    the rollout signal GENERALISES or the net memorised a few hundred lucky flips.
    """
    before, after, adv = np.asarray(before), np.asarray(after), np.asarray(adv)
    m = np.isfinite(adv) & (adv != 0)          # NaN: a replay truncated at its horizon has no outcome
    if not m.any():
        return {"decisive": 0}
    s = np.sign(adv[m])
    return {"decisive": int(m.sum()),
            "gain": round(float(np.mean(s * (after[m] - before[m]))), 5),
            "right_before": round(float(np.mean((before[m] > 0) == (s > 0))), 4),
            "right_after": round(float(np.mean((after[m] > 0) == (s > 0))), 4),
            "move_all": round(float(np.mean(np.abs(after - before))), 5)}
