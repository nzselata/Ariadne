"""Does rebuilding a net from a checkpoint payload actually READ every shape field?

net_io.build_net_from_payload is how a saved net is reconstructed, and the failure it exists to
prevent is silent: a shape field that stops being consumed builds a net that loads, runs, and
computes a different function than the one trained. So the test asserts the fields are actually
READ, not merely accepted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mtg_az.encoding import CARD_FEAT_DIM  # noqa: E402
from mtg_az.net_io import build_net_from_payload, run_config  # noqa: E402


def test_run_config_tolerates_missing_and_non_dict():
    assert run_config({}) == {}
    assert run_config({"run_config": None}) == {}
    assert run_config(None) == {}
    assert run_config({"run_config": {"a": 1}}) == {"a": 1}


@pytest.mark.parametrize("field,value,attr", [
    ("scalar_dim", 73, None),
    ("num_zones", 8, None),
    ("hidden_dim", 128, None),
])
def test_shape_fields_are_consumed(field, value, attr):
    """A payload field must change the built net. If a field stops being read this fails rather
    than silently producing a differently-shaped net that still loads."""
    base = {"hidden_dim": 64, "trunk_depth": 1, "scalar_dim": 21, "num_zones": 6,
            "card_feat_dim": CARD_FEAT_DIM}
    dev = torch.device("cpu")
    a = build_net_from_payload(dict(base), card_dim=16, device=dev)
    b = build_net_from_payload({**base, field: value}, card_dim=16, device=dev)
    sa = {k: tuple(v.shape) for k, v in a.state_dict().items()}
    sb = {k: tuple(v.shape) for k, v in b.state_dict().items()}
    assert sa != sb, f"payload field {field!r} did not change the net's shape -- it is not consumed"


def test_trunk_norm_from_run_config_is_consumed():
    """trunk_norm is the field whose omission is SILENT (LayerNorm adds tensors instead of resizing
    one), so it gets its own test: a net built without it swallows those tensors as 'unexpected'."""
    base = {"hidden_dim": 64, "trunk_depth": 1, "scalar_dim": 21, "num_zones": 6,
            "card_feat_dim": CARD_FEAT_DIM}
    dev = torch.device("cpu")
    plain = build_net_from_payload(dict(base), card_dim=16, device=dev)
    normed = build_net_from_payload({**base, "run_config": {"trunk_norm": "layer"}},
                                    card_dim=16, device=dev)
    assert set(normed.state_dict()) != set(plain.state_dict()), (
        "trunk_norm='layer' added no tensors -- run_config is not reaching the constructor")
