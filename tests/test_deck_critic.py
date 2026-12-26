import numpy as np
import torch

from tools.deck_critic import DeckCritic, Packed


def test_the_critic_is_a_set_function_of_pool_and_deck():
    """Reordering the pool's cards (with their pool and deck copies) leaves the value unchanged: the critic reads the
    deck so far as the spell decode does, in no order. Padding (q = 0) contributes nothing."""
    torch.manual_seed(0)
    net = DeckCritic(d_in=6, h=16, layers=2, dropout=0.0).eval()
    F_ = torch.randn(2, 7, 6)
    q = torch.tensor([[1, 2, 1, 1, 3, 0, 0], [1, 1, 1, 1, 1, 1, 2]], dtype=torch.float32)
    d = torch.tensor([[1, 1, 0, 1, 2, 0, 0], [0, 1, 0, 1, 1, 0, 2]], dtype=torch.float32)
    c = (torch.rand(2, 7, 5) > 0.6).float()
    perm = torch.tensor([4, 2, 0, 3, 1, 6, 5])
    with torch.no_grad():
        a = net(F_, q, d, c)
        b = net(F_[:, perm], q[:, perm], d[:, perm], c[:, perm])
    assert torch.allclose(a, b, atol=1e-5)


def test_split_credit_gives_each_pick_its_change_plus_the_decks_remainder_and_centring_removes_position_drift():
    from tools.deck_critic import CriticAdvantage, centre_by_position

    ca = CriticAdvantage.__new__(CriticAdvantage)
    ca.dev = torch.device("cpu")
    ca.values = lambda u, slots, Q, D: 0.1 * D.sum(1) - 0.5 * (D[:, 2] > 0).float()
    seat = {"cnt_s": torch.tensor([[0., 0, 0], [1, 0, 0], [1, 0, 1]]), "ch_s": torch.tensor([0, 2, 1]),
            "lim": torch.tensor([1., 1, 1])}
    (dv, resid), = ca.split_parts(None, 3, [seat], [-0.3])
    assert torch.allclose(dv, torch.tensor([0.1, -0.4, 0.1]), atol=1e-6)      # the final deck's value: -0.2
    assert abs(resid - (-0.3 - (-0.2))) < 1e-6
    out, mean = centre_by_position([torch.tensor([0.3, 0.1]), torch.tensor([0.1, -0.1, 0.5])])
    assert torch.allclose(out[0], torch.tensor([0.1, 0.1])) and torch.allclose(out[1], torch.tensor([-0.1, -0.1, 0.0]))
