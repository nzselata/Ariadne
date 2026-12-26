"""The land-count role's update (tools.factored_build.land_exact_loss) must be UNBIASED on its Gaussian.

2026-09-12: under NeuRD a CONSTANT advantage (R-NaD's KL penalty is one, the same sign on every deck) pushed the
land target L_hat -- the net's share fell a full land on identical pools while the reward asked for more. The
exact loss must give zero expected force for a constant advantage; NeuRD's squeezed force, on the same samples, is
the reference for how large the artifact is.
"""
import pytest

torch = pytest.importorskip("torch")

from mtg_az import rnad
from tools.factored_build import land_exact_loss


def _land_policy(lhat, sigma=0.76, lo=8, hi=24):
    cand = torch.arange(lo, hi + 1, dtype=torch.float64)
    sc = -0.5 * ((cand - lhat) / sigma) ** 2
    return sc, torch.log_softmax(sc, -1)


def _force(update, n=20000, lhat0=16.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    lhat = torch.tensor(lhat0, dtype=torch.float64, requires_grad=True)
    sc, lp = _land_policy(lhat)
    idx = torch.multinomial(lp.detach().exp(), n, replacement=True, generator=g)
    counts = torch.bincount(idx, minlength=len(lp)).double()
    if update == "exact":
        loss = sum(c * land_exact_loss(lp, j, 1.0, lp.detach(), eta=0.0) for j, c in enumerate(counts) if c > 0) / n
    else:
        mu = lp.detach().exp()
        loss = 0.0
        for j, c in enumerate(counts):
            if c == 0:
                continue
            q = torch.zeros(1, len(lp), dtype=torch.float64)
            q[0, j] = 1.0 / mu[j]
            loss = loss + c * rnad.neurd_loss(sc.unsqueeze(0), q, torch.ones(1, len(lp), dtype=torch.float64),
                                              clip=1e9, threshold=float("inf"))
        loss = loss / n
    (gr,) = torch.autograd.grad(loss, lhat)
    return -float(gr)          # descent direction on L_hat


def test_constant_advantage_does_not_move_lhat_under_the_exact_update():
    assert abs(_force("exact")) < 0.02, _force("exact")


def test_neurd_moves_lhat_on_a_constant_advantage():
    """The artifact the exact update removes: NeuRD's centring over 17 offered counts (mostly never sampled)."""
    assert abs(_force("neurd")) > 10 * abs(_force("exact")) + 0.05


def test_kl_term_pulls_toward_the_anchor():
    lhat = torch.tensor(16.8, dtype=torch.float64, requires_grad=True)
    _, lp = _land_policy(lhat)
    _, lp_reg = _land_policy(torch.tensor(16.0, dtype=torch.float64))
    (gr,) = torch.autograd.grad(land_exact_loss(lp, 8, 0.0, lp_reg, eta=0.05), lhat)
    assert gr > 0, "descent must move L_hat DOWN toward the anchor's 16.0"
