"""Does the drafter's top-two colour discount protect the pool's best two colours and pass everything before that?

Built on train_draft_rnad.draft_protected_colours / _unprotected_only and card_play_rates.pool_before_pick, on toy rows.
"""
import numpy as np
import torch

from tools.card_play_rates import pool_before_pick
from tools.train_draft_rnad import _unprotected_only, draft_protected_colours


def test_pool_before_pick_excludes_the_card_being_picked():
    # one seat, three picks of cards 0, 1, 2; per-card value = its id + 1
    cols = {"pod": np.zeros(3), "seat": np.zeros(3), "pick_index": np.arange(3), "n_cand": np.ones(3, dtype=int),
            "cand_card": np.array([0, 1, 2]), "chosen": np.zeros(3, dtype=int)}
    s = pool_before_pick(cols, np.array([[1.0], [2.0], [3.0]]))
    assert s.ravel().tolist() == [0.0, 1.0, 3.0]

