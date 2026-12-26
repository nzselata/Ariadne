"""The drafter's curve inputs (draft_net.add_cast_proj, NetDrafter's DraftCastability, the corpus's cand_cast/cand_gap):
what must hold to switch them on from zero without changing any existing drafter, and for the trainer to read what the
actor gave. Each guards a silent failure: an input that is not a no-op at its init moves every existing drafter; a
checkpoint from before it that no longer loads stops a resumed loop; a corpus half with and half without the inputs, or
a batch that feeds zeros where the actor fed nothing, trains a different function from the one that drafted."""
import numpy as np
import pytest
import torch

from mtg_deckbuild.draft_net import CAST_FEATS, DraftNet
from tools.draft_state import DraftBatcher, Universe

SD, D = 16, 32


def _net():
    torch.manual_seed(0)
    return DraftNet(SD, d_model=D, pip_cols=[0, 1, 2, 3, 4]).eval()


def _inputs(B=2, U=10, P=5):
    g = torch.Generator().manual_seed(1)
    deck_counts = torch.randint(0, 3, (B, U), generator=g).float()
    return dict(deck_static=torch.randn(B, U, SD, generator=g), deck_counts=deck_counts,
                deck_limits=torch.full((B, U), 4.0), deck_valid=deck_counts > 0,
                pack_static=torch.randn(B, P, SD, generator=g), pack_counts=torch.zeros(B, P),
                pack_limits=torch.ones(B, P), pack_valid=torch.ones(B, P, dtype=torch.bool),
                cand_legal=torch.ones(B, P, dtype=torch.bool))


def test_curve_input_is_a_no_op_at_its_init_and_live_once_trained():
    net, x = _net(), _inputs()
    cast = torch.randn(2, 5, CAST_FEATS)
    with torch.no_grad():
        a, _ = net(**x)
        b, _ = net(**x, pack_castability=cast)
    assert torch.equal(a, b), "the zero-init curve input moved the logits"
    with torch.no_grad():
        net.cast_proj[-1].weight.normal_()
        c, _ = net(**x, pack_castability=cast)
    assert not torch.allclose(a, c), "a trained curve input does not reach the logits"


def test_a_checkpoint_without_the_curve_input_loads_strictly_and_computes_the_same():
    net, x = _net(), _inputs()
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith("cast_proj.")}
    fresh = _net()
    with torch.no_grad():
        for p in fresh.parameters():
            p.add_(0.01)
    fresh.load_state_dict(sd, strict=True)
    with torch.no_grad():
        assert torch.equal(net(**x)[0], fresh(**x)[0])


def _corpus(cast, gap):
    cols = dict(pod=np.array([0, 0]), seat=np.array([0, 0]), n_cand=np.array([3, 3]),
                cand_card=np.array([0, 1, 2, 3, 4, 5]), chosen=np.array([1, 0]),
                seen_nnz=np.array([0, 0]), seen_card=np.zeros(0, int), seen_count=np.zeros(0),
                pick_index=np.array([0, 1]), picks_per_pack=np.array([15, 15]))
    if cast is not None:
        cols["cand_cast"] = np.asarray(cast, dtype=np.float32)
        cols["cand_gap"] = np.asarray(gap, dtype=np.float32)
    fmt = dict(skill=0.7, rank=6.0, is_traditional=0.0)
    uni = Universe("X", [f"c{i}" for i in range(6)], np.random.default_rng(0).normal(size=(6, SD)).astype(np.float32),
                   np.full(6, 4.0, np.float32), 6, 0)
    return DraftBatcher(cols, fmt, uni, "cpu")


def test_the_batch_carries_the_recorded_curve_inputs_and_none_when_absent():
    b = _corpus([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [1, 2, 3, 4, 5, 6])
    state, _, _ = b.batch(np.array([0, 1]), "cpu")
    pc = state["pack_castability"].numpy()
    assert pc.shape[-1] == CAST_FEATS
    assert np.allclose(pc[1, :3, 0], [0.4, 0.5, 0.6]) and np.allclose(pc[1, :3, 1], [4, 5, 6])
    assert "pack_castability" not in _corpus(None, None).batch(np.array([0, 1]), "cpu")[0]
    nan = [np.nan] * 6
    assert "pack_castability" not in _corpus(nan, nan).batch(np.array([0, 1]), "cpu")[0]


def test_a_corpus_half_with_the_curve_inputs_is_refused():
    with pytest.raises(ValueError):
        _corpus([0.1, np.nan, 0.3, 0.4, 0.5, 0.6], [1, 2, 3, 4, 5, 6])
