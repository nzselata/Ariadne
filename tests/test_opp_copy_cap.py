"""The opponent estimator's copy cap (opp_pool_estimator.cap_copies; Java twin OppNetEstimate.capCopies): no card
above the copies the rules leave unseen, the unseen mass kept, and the uncapped cards in their original proportions."""
import torch

from tools.opp_pool_estimator import cap_copies


def test_cap_copies_respects_the_limit_keeps_mass_and_proportions():
    g = torch.Generator().manual_seed(0)
    B, V = 500, 200
    p = torch.softmax(torch.randn(B, V, generator=g, dtype=torch.float64) * 3, 1)
    U = torch.randint(5, 61, (B,), generator=g).double()
    ex = p * U[:, None]
    seen = torch.randint(0, 3, (B, V), generator=g).double() * (torch.rand(B, V, generator=g) < 0.05)
    unl = torch.zeros(V, dtype=torch.bool)
    unl[:5] = True
    out = cap_copies(ex.clone(), seen, unl)
    cap = torch.where(unl[None], torch.full_like(seen, float("inf")), (4 - seen).clamp(min=0))
    assert bool((out <= cap + 1e-12).all())
    assert torch.allclose(out.sum(1), ex.sum(1), atol=1e-9)
    free = (out < cap - 1e-12) & (ex > 0)
    for i in range(B):
        r = (out[i] / ex[i])[free[i]]
        if len(r) > 1:
            assert float(r.max() - r.min()) < 1e-9


def test_cap_copies_subtracts_known_hand_copies():
    ex = torch.tensor([[3.0, 1.0, 0.0]], dtype=torch.float64)
    out = cap_copies(ex, torch.zeros(1, 3), torch.zeros(3, dtype=torch.bool), torch.tensor([[2.0, 0.0, 0.0]]))
    assert torch.allclose(out, torch.tensor([[2.0, 2.0, 0.0]], dtype=torch.float64))
