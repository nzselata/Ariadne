"""Does the rollout step's deck-wise credit (train_draft_rollout --build-credit deck) read a multi-card deviation as one deck,
and order a forced deck as Java's forced re-query decode does?"""
import numpy as np
import torch

from tools import train_draft_rollout as R


def _dev(kind, pod, seat, alt, greedy, adv, adv_o=0.0, pairs=5):
    return {"kind": kind, "pod": pod, "seat": seat, "pick": -1, "alt": alt, "greedy": greedy, "pairs": pairs,
            "adv": adv, "adv_outcome": adv_o, "A": adv_o}


def test_a_detached_value_head_cannot_move_the_trunk():
    """value_detach: the value loss trains the value head and nothing else, so it cannot move the policy."""
    from mtg_deckbuild.net import DeckBuilderNet
    torch.manual_seed(0)
    net = DeckBuilderNet(static_dim=8, d_model=16, use_meta=False)
    net.value_detach = True
    B, N = 2, 5
    st = torch.randn(B, N, 8); c = torch.zeros(B, N); lim = torch.ones(B, N)
    _, v = net(st, c, lim, c > 0, st, c, lim, lim > 0, lim > 0)
    v.sum().backward()
    moved = {n for n, p in net.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert moved and all(n.startswith("value_head.") for n in moved), moved


def test_ppo_surrogate_is_the_plain_gradient_at_the_start_and_stops_symmetrically():
    """At r = 1 the surrogate's gradient is A * grad log pi; once r has moved eps the way A points, the push stops --
    for a winner pushed up AND for a loser pushed down (a truncation at 1 would keep pushing the winner only)."""
    from tools.factored_build import ppo_surrogate, ppo_clipped
    eps = 0.2
    for adv, shift, pushed in ((1.0, 0.0, True), (-1.0, 0.0, True), (1.0, 0.3, False), (-1.0, -0.3, False),
                               (1.0, -0.3, True), (-1.0, 0.3, True)):
        lp = torch.tensor([shift], requires_grad=True)
        s_ = ppo_surrogate(lp, torch.zeros(1), torch.tensor([adv]), eps)
        g, = torch.autograd.grad(s_.sum(), lp)
        clipped = bool(ppo_clipped(lp.detach(), torch.zeros(1), torch.tensor([adv]), eps))
        assert clipped == (not pushed)
        if pushed:
            assert torch.allclose(g, torch.tensor([adv]) * torch.exp(torch.tensor([shift])))
        else:
            assert float(g.abs()) == 0.0


def test_dual_clip_stops_a_loser_whose_ratio_ran_away():
    """With A < 0 the plain clip leaves r A in force however large r grows; the dual clip stops the push past r = dual
    and leaves every other case exactly as the plain surrogate has it."""
    from tools.factored_build import ppo_surrogate, ppo_clipped
    eps, dual = 0.2, 3.0
    for adv, r in ((-1.0, 5.0), (-1.0, 400.0)):
        lp = torch.tensor([float(np.log(r))], requires_grad=True)
        g, = torch.autograd.grad(ppo_surrogate(lp, torch.zeros(1), torch.tensor([adv]), eps, dual).sum(), lp)
        assert float(g.abs()) == 0.0
        assert bool(ppo_clipped(lp.detach(), torch.zeros(1), torch.tensor([adv]), eps, dual))
        g0, = torch.autograd.grad(ppo_surrogate(lp, torch.zeros(1), torch.tensor([adv]), eps).sum(), lp)
        assert abs(float(g0) - adv * r) < 1e-3 * r
    for adv, r in ((-1.0, 2.0), (1.0, 0.9), (-1.0, 1.0), (1.0, 5.0)):
        lp = torch.tensor([float(np.log(r))], requires_grad=True)
        g, = torch.autograd.grad(ppo_surrogate(lp, torch.zeros(1), torch.tensor([adv]), eps, dual).sum(), lp)
        g0, = torch.autograd.grad(ppo_surrogate(lp, torch.zeros(1), torch.tensor([adv]), eps).sum(), lp)
        assert torch.allclose(g, g0)
