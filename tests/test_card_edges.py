"""Attachment and exile are RELATIONS, and one round of message passing is how the net sees them.

Three things must hold, and each was a real design constraint:

1. IT STARTS AS A NO-OP. The residual is zero-initialised, so a fresh message-passing net is
   bit-identical to one without the feature. That is what makes a first training run interpretable:
   any difference against the control is something the net LEARNED, never an architectural head
   start. It also means the many cards with no aura and no exile link cost nothing.

2. SLOTS COME FROM THE CANONICAL ORDER. Zones are sorted by (name, tapped, power, toughness) before
   encoding, so an edge built against raw list order points at a different card than the features
   sitting at that slot -- the positional-move-id failure in a new place, and equally silent.

3. FACE-DOWN IDENTITY MUST NOT LEAK THROUGH A MESSAGE. The encoder masks the names of the
   opponent's face-down cards; if the adjacency were built before masking, a neighbour's pooled
   message would carry the identity that masking exists to hide.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.encoding import (CARD_EDGE_COLS, CARD_FEAT_DIM, EDGE_REL_ATTACHED,  # noqa: E402
                             EDGE_REL_EXILED_WITH, EDGE_REL_TARGETS, FACE_DOWN_NAME,
                             MAX_CARD_EDGES, NUM_ZONES, SCALAR_DIM, build_card_edges,
                             _named_cards, hide_face_down)
from mtg_az.network import PolicyValueNet  # noqa: E402

D = 8 + CARD_FEAT_DIM
NET_KW = dict(card_dim=8, hidden_dim=32, card_feat_dim=CARD_FEAT_DIM, scalar_dim=SCALAR_DIM,
              num_zones=NUM_ZONES, pool_mode="attn", max_cards_per_zone=6)


def _board():
    """My Oblivion Ring exiles their Serra Angel; their Pacifism sits on my Grizzly Bears.
    'Grizzly Bears' sorts before 'Oblivion Ring', so canonical slots differ from list order."""
    return [
        {"battlefield": [{"id": 1, "name": "Oblivion Ring", "tapped": False},
                         {"id": 3, "name": "Grizzly Bears", "power": 2, "toughness": 2,
                          "tapped": False}],
         "graveyard": [], "exile": []},
        {"battlefield": [{"id": 4, "name": "Pacifism", "attached_to": 3, "tapped": False}],
         "graveyard": [], "exile": [{"id": 5, "name": "Serra Angel", "exiled_with": 1}]},
    ]


def test_zero_init_residual_is_exactly_a_no_op():
    """A fresh message-passing net must equal one without the feature, to the bit."""
    torch.manual_seed(0)
    plain = PolicyValueNet(**NET_KW).eval()
    torch.manual_seed(0)
    mp = PolicyValueNet(**NET_KW, card_edges=True).eval()
    missing = mp.load_state_dict(plain.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"edge_proj.weight", "edge_rel_embed.weight"}, \
        "message passing must add exactly the residual projection -- and no bias (see below)"

    z, s = torch.randn(1, NUM_ZONES, 6, D), torch.randn(1, SCALAR_DIM)
    e = torch.full((1, MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=torch.long)
    e[0, 0] = torch.tensor([1, 0, 2, 0, EDGE_REL_ATTACHED])
    e[0, 1] = torch.tensor([2, 0, 1, 0, EDGE_REL_ATTACHED])
    with torch.no_grad():
        assert torch.equal(plain.encode_state(z, s), mp.encode_state(z, s, card_edges=e))


def test_cards_without_edges_are_untouched_even_once_trained():
    """The pool over an empty neighbour set is exactly zero, so the residual is an identity for
    unattached cards regardless of what edge_proj has learned.

    This is the test that matters, and it FAILED on the first build: edge_proj had a bias, and
    Linear(0) == bias, so every card in the game picked up a learned constant. The zero-init control
    still passed, because bias starts at zero too -- the property would have held at init and died
    at the first optimiser step, with nothing to show for it but a control that no longer matched.
    Hence bias=False. Train edge_proj hard here to prove the identity survives it."""
    torch.manual_seed(0)
    mp = PolicyValueNet(**NET_KW, card_edges=True).eval()
    assert mp.edge_proj.bias is None, "a bias would break the identity as soon as it trained"
    torch.nn.init.normal_(mp.edge_proj.weight, std=0.5)      # pretend it trained
    z, s = torch.randn(1, NUM_ZONES, 6, D), torch.randn(1, SCALAR_DIM)
    empty = torch.full((1, MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=torch.long)
    with torch.no_grad():
        a = mp.encode_state(z, s, card_edges=empty)
        b = mp.encode_state(z, s, card_edges=torch.zeros((1, 0, CARD_EDGE_COLS), dtype=torch.long))  # no edge rows
    assert torch.allclose(a, b, atol=1e-7), "a board with no edges must be unaffected"


def test_a_card_edges_net_refuses_to_run_without_edges():
    """Every trainer once omitted card_edges, so the residual never trained. The net now refuses the omission."""
    mp = PolicyValueNet(**NET_KW, card_edges=True).eval()
    z, s = torch.randn(1, NUM_ZONES, 6, D), torch.randn(1, SCALAR_DIM)
    try:
        mp.encode_state(z, s)
    except ValueError:
        return
    raise AssertionError("encode_state ran a card_edges net with no edges")


def test_a_trained_residual_actually_uses_the_edges():
    """The other direction: once edge_proj is non-zero, an edge must change the encoding, or the
    whole mechanism is decorative."""
    torch.manual_seed(0)
    mp = PolicyValueNet(**NET_KW, card_edges=True).eval()
    torch.nn.init.normal_(mp.edge_proj.weight, std=0.5)
    z, s = torch.randn(1, NUM_ZONES, 6, D), torch.randn(1, SCALAR_DIM)
    empty = torch.full((1, MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=torch.long)
    e = empty.clone()
    e[0, 0] = torch.tensor([1, 0, 2, 0, EDGE_REL_ATTACHED])
    with torch.no_grad():
        assert not torch.allclose(mp.encode_state(z, s, card_edges=empty),
                                  mp.encode_state(z, s, card_edges=e), atol=1e-5)


def test_gradients_reach_the_residual_despite_zero_init():
    """Zero-initialised weights still receive gradient -- otherwise the feature could never turn on
    and the whole design would be a silent no-op forever."""
    torch.manual_seed(0)
    mp = PolicyValueNet(**NET_KW, card_edges=True)
    z, s = torch.randn(1, NUM_ZONES, 6, D), torch.randn(1, SCALAR_DIM)
    e = torch.full((1, MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=torch.long)
    e[0, 0] = torch.tensor([1, 0, 2, 0, EDGE_REL_ATTACHED])
    mp.encode_state(z, s, card_edges=e).sum().backward()
    assert mp.edge_proj.weight.grad is not None
    assert float(mp.edge_proj.weight.grad.abs().sum()) > 0


def test_an_out_of_range_slot_is_dropped_not_aliased_into_the_next_zone():
    """The encoder's MAX_CARDS and the net's max_cards_per_zone are separate constants. Should they
    ever disagree, slot >= c would arithmetically become the next zone's slot 0 and deliver a real
    message from an unrelated card. Assert the net refuses such a row instead."""
    torch.manual_seed(0)
    mp = PolicyValueNet(**NET_KW, card_edges=True).eval()      # max_cards_per_zone=6
    torch.nn.init.normal_(mp.edge_proj.weight, std=0.5)
    z, s = torch.randn(1, NUM_ZONES, 6, D), torch.randn(1, SCALAR_DIM)
    empty = torch.full((1, MAX_CARD_EDGES, CARD_EDGE_COLS), -1, dtype=torch.long)
    bad = empty.clone()
    bad[0, 0] = torch.tensor([1, 0, 2, 6, EDGE_REL_ATTACHED])                     # src slot 6 == zone 3's slot 0
    with torch.no_grad():
        assert torch.allclose(mp.encode_state(z, s, card_edges=empty),
                              mp.encode_state(z, s, card_edges=bad), atol=1e-7), \
            "an out-of-range slot must be dropped, not silently read from the neighbouring zone"

