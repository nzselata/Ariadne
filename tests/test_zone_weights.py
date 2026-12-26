"""A zone slot of weight w is w copies of its card (ZoneEncode.COLLAPSE: a zone with more cards than slots shares them
among identical cards), and weight 1 everywhere is the unweighted encoding, bit for bit -- in PolicyValueNet (the
trainers', dense and card-id paths) and in the reference GPU net (mtg_az.gpu_net), as in the Java actor's Net.pool."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.encoding import CARD_FEAT_DIM, NUM_ZONES, SCALAR_DIM  # noqa: E402
from mtg_az.network import CardSlots, PolicyValueNet  # noqa: E402

C = 6
DIM = 8


def _net(pool_mode):
    torch.manual_seed(0)
    return PolicyValueNet(card_dim=DIM, hidden_dim=32, card_feat_dim=CARD_FEAT_DIM, scalar_dim=SCALAR_DIM,
                          num_zones=NUM_ZONES, pool_mode=pool_mode, max_cards_per_zone=C).eval()


def _card(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(DIM + CARD_FEAT_DIM, generator=g)


def _boards():
    """(copies, weighted): zone 1 holds A, A, A, B as four slots, and as A (weight 3) and B (weight 1)."""
    a, b = _card(1), _card(2)
    copies = torch.zeros(1, NUM_ZONES, C, DIM + CARD_FEAT_DIM)
    weighted = torch.zeros(1, NUM_ZONES, C, DIM + CARD_FEAT_DIM + 1)
    weighted[..., -1] = 1.0
    for s, v in enumerate((a, a, a, b)):
        copies[0, 1, s] = v
    weighted[0, 1, 0, :-1] = a
    weighted[0, 1, 0, -1] = 3.0
    weighted[0, 1, 1, :-1] = b
    for z in (2, 4):                                  # other zones: one card each, same in both
        copies[0, z, 0] = _card(10 + z)
        weighted[0, z, 0, :-1] = _card(10 + z)
    return copies, weighted


@pytest.mark.parametrize("pool_mode", ["attn", "mean"])
def test_a_weighted_slot_is_its_copies(pool_mode):
    net = _net(pool_mode)
    copies, weighted = _boards()
    sc = torch.randn(1, SCALAR_DIM, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        h_copies = net.encode_state(copies, sc)
        h_weighted = net.encode_state(weighted, sc)
    assert torch.allclose(h_copies, h_weighted, atol=1e-5), (h_copies - h_weighted).abs().max()


@pytest.mark.parametrize("pool_mode", ["attn", "mean"])
def test_weight_one_everywhere_is_the_unweighted_encoding_bit_for_bit(pool_mode):
    net = _net(pool_mode)
    copies, _ = _boards()
    ones = torch.cat([copies, torch.ones(copies.shape[:-1] + (1,))], dim=-1)
    sc = torch.randn(1, SCALAR_DIM, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        assert torch.equal(net.encode_state(copies, sc), net.encode_state(ones, sc))


def test_card_id_path_reads_the_weight_as_the_dense_path_does():
    net = _net("attn")
    a, b = _card(1), _card(2)
    table = torch.stack([torch.zeros(DIM), a[:DIM], b[:DIM]])
    idx = torch.zeros(1, NUM_ZONES, C, dtype=torch.long)
    feat = torch.zeros(1, NUM_ZONES, C, CARD_FEAT_DIM)
    w = torch.ones(1, NUM_ZONES, C)
    idx[0, 1, 0], feat[0, 1, 0], w[0, 1, 0] = 1, a[DIM:], 3.0
    idx[0, 1, 1], feat[0, 1, 1] = 2, b[DIM:]
    dense = torch.cat([table[idx], feat, w.unsqueeze(-1)], dim=-1)
    sc = torch.randn(1, SCALAR_DIM, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        h_slots = net.encode_state(CardSlots(idx=idx, table=table, feat=feat, weight=w), sc)
        h_dense = net.encode_state(dense, sc)
    assert torch.allclose(h_slots, h_dense, atol=1e-5)

