"""The library query's context (PolicyValueNet.lib_ctx): an offset to each library zone's attention query from the
scalars and the board zones' attention blocks.

What must hold:

1. IT STARTS AS A NO-OP. Zero-initialised, so a net built with it computes exactly what the same weights compute
   without it: a warm start from a checkpoint that predates it is the same function until training moves it.
2. OLD CHECKPOINTS LOAD AT ZERO, strictly, and a TRAINED one is never dropped: a net built without lib_ctx refuses a
   state dict whose lib_ctx is non-zero, because strict=False would otherwise discard it and serve a different net.
3. IT READS THE BOARD. Once non-zero, the library pool must change when only the board changes (the libraries and
   scalars held fixed) -- the whole point of putting the board into the query.
4. A REBUILD FROM A CHECKPOINT carries it (net_io reads it from the weights, as for target_slot).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.encoding import CARD_FEAT_DIM, NUM_ZONES, SCALAR_DIM  # noqa: E402
from mtg_az.network import PolicyValueNet  # noqa: E402

D = 8 + CARD_FEAT_DIM
LIB_ZONES, LIB_CARDS, CARDS = 2, 10, 6
NET_KW = dict(card_dim=8, hidden_dim=32, card_feat_dim=CARD_FEAT_DIM, scalar_dim=SCALAR_DIM, num_zones=NUM_ZONES,
              pool_mode="attn", max_cards_per_zone=CARDS, num_lib_zones=LIB_ZONES)


def _inputs(seed=1, batch=3):
    g = torch.Generator().manual_seed(seed)
    zones = torch.randn(batch, NUM_ZONES, CARDS, D, generator=g)
    zones[:, :, CARDS - 2:] = 0                                  # padding slots
    libs = torch.randn(batch, LIB_ZONES, LIB_CARDS, D, generator=g)
    libs[:, :, LIB_CARDS - 3:] = 0
    scalars = torch.randn(batch, SCALAR_DIM, generator=g)
    return zones, scalars, libs


def _pair():
    torch.manual_seed(0)
    plain = PolicyValueNet(**NET_KW).eval()
    torch.manual_seed(0)
    ctx = PolicyValueNet(**NET_KW, lib_context=True).eval()
    return plain, ctx


def test_zero_init_is_exactly_a_no_op():
    plain, ctx = _pair()
    res = ctx.load_state_dict(plain.state_dict())                # strict: the missing key is filled at zero
    assert not res.missing_keys and not res.unexpected_keys
    assert not ctx.lib_ctx.weight.any()
    z, s, lib = _inputs()
    with torch.no_grad():
        assert torch.equal(plain.encode_state(z, s, lib_zones=lib), ctx.encode_state(z, s, lib_zones=lib))


def test_construction_does_not_move_the_other_initial_weights():
    """Built under a forked RNG, so adding the module leaves every other parameter's random init as it was."""
    plain, ctx = _pair()
    sd = ctx.state_dict()
    for k, v in plain.state_dict().items():
        assert torch.equal(v, sd[k]), k


def test_a_trained_lib_ctx_is_never_dropped():
    plain, ctx = _pair()
    with torch.no_grad():
        ctx.lib_ctx.weight.normal_(0.0, 0.1)
    with pytest.raises(ValueError, match="lib_ctx"):
        plain.load_state_dict(ctx.state_dict(), strict=False)
    with torch.no_grad():
        ctx.lib_ctx.weight.zero_()
    plain.load_state_dict(ctx.state_dict(), strict=False)        # an untrained (zero) one is the plain net


def test_it_reads_the_board():
    """With lib_ctx non-zero, changing ONLY the board changes the library attention block; at zero it does not."""
    _, ctx = _pair()
    z, s, lib = _inputs()
    z2 = z.clone()
    z2[:, 2, 0] += 1.0                                           # one opponent-board card moves
    P = NET_KW["hidden_dim"] // 2
    lib_att = slice(NUM_ZONES * 2 * P, NUM_ZONES * 2 * P + LIB_ZONES * P)   # attention blocks of the library zones

    def lib_block(net, zz):
        parts = {}
        h = net.trunk[0].register_forward_hook(lambda m, i, o: parts.__setitem__("x", i[0]))
        with torch.no_grad():
            net.encode_state(zz, s, lib_zones=lib)
        h.remove()
        return parts["x"][:, lib_att]

    assert torch.equal(lib_block(ctx, z), lib_block(ctx, z2)), "at zero the library pool must ignore the board"
    with torch.no_grad():
        ctx.lib_ctx.weight.normal_(0.0, 0.5)
    assert not torch.allclose(lib_block(ctx, z), lib_block(ctx, z2)), "the library pool must read the board"


def test_rebuild_from_payload_carries_it():
    from mtg_az.net_io import build_net_from_payload
    _, ctx = _pair()
    with torch.no_grad():
        ctx.lib_ctx.weight.normal_(0.0, 0.1)
    payload = {"model_state_dict": ctx.state_dict(), "hidden_dim": NET_KW["hidden_dim"], "trunk_depth": 3,
               "card_feat_dim": CARD_FEAT_DIM, "pool_mode": "attn", "scalar_dim": SCALAR_DIM, "num_zones": NUM_ZONES,
               "num_lib_zones": LIB_ZONES, "max_cards_per_zone": CARDS, "cand_feat_dim": 0}
    net = build_net_from_payload(payload, card_dim=8, device="cpu")
    assert net.lib_ctx is not None
    net.load_state_dict(ctx.state_dict(), strict=False)
    assert torch.equal(net.lib_ctx.weight, ctx.lib_ctx.weight)
