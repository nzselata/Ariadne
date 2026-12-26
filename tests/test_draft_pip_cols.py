"""The drafter's pool-colour features read the pip columns the net carries, and an unstamped net refuses to run."""
import pytest
import torch

from mtg_deckbuild.draft_net import pool_features


def test_pool_features_read_the_given_columns():
    # two cards, 12-wide static rows; pips placed at 5..9, a decoy colour signal at 0..4
    static = torch.zeros(1, 2, 12)
    static[0, 0, 5 + 3] = 1.0       # card 0: red pip
    static[0, 1, 5 + 1] = 1.0       # card 1: blue pip
    static[0, :, 0] = 1.0           # decoy: both 'white' at the wrong columns
    counts = torch.tensor([[3.0, 1.0]])
    f = pool_features(static, counts, None, torch.tensor([5, 6, 7, 8, 9]))
    assert torch.allclose(f[0, :5], torch.tensor([0.0, 0.25, 0.0, 0.75, 0.0]))


def test_unstamped_columns_refuse():
    static = torch.zeros(1, 1, 12)
    counts = torch.ones(1, 1)
    with pytest.raises(ValueError):
        pool_features(static, counts, None, torch.full((5,), -1, dtype=torch.long))
    with pytest.raises(ValueError):
        pool_features(static, counts, None, None)
