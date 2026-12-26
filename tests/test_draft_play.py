"""The drafter's play input (draft_net.add_play_proj, NetDrafter's DraftPlayRate, the corpus's cand_play): it switches on
from zero without changing any existing drafter, an older checkpoint still loads, and the trainer reads exactly what the
actor recorded -- none of it where the actor gave none. Each is a silent failure otherwise."""
import numpy as np
import torch

from mtg_deckbuild.draft_net import DraftNet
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


def test_play_input_is_a_no_op_at_its_init_and_live_once_trained():
    net, x = _net(), _inputs()
    play = torch.rand(2, 5)
    with torch.no_grad():
        a, _ = net(**x)
        b, _ = net(**x, pack_play=play)
    assert torch.equal(a, b), "the zero-init play input moved the logits"
    with torch.no_grad():
        net.play_proj[-1].weight.normal_()
        c, _ = net(**x, pack_play=play)
    assert not torch.allclose(a, c), "a trained play input does not reach the logits"


def test_a_checkpoint_without_the_play_input_loads_strictly_and_computes_the_same():
    net, x = _net(), _inputs()
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith("play_proj.")}
    fresh = _net()
    with torch.no_grad():
        for p in fresh.parameters():
            p.add_(0.01)
    fresh.load_state_dict(sd, strict=True)
    with torch.no_grad():
        assert torch.equal(net(**x)[0], fresh(**x)[0])


def _corpus(play):
    cols = dict(pod=np.array([0, 0]), seat=np.array([0, 0]), n_cand=np.array([3, 3]),
                cand_card=np.array([0, 1, 2, 3, 4, 5]), chosen=np.array([1, 0]),
                seen_nnz=np.array([0, 0]), seen_card=np.zeros(0, int), seen_count=np.zeros(0),
                pick_index=np.array([0, 1]), picks_per_pack=np.array([15, 15]))
    if play is not None:
        cols["cand_play"] = np.asarray(play, dtype=np.float32)
    fmt = dict(skill=0.7, rank=6.0, is_traditional=0.0)
    uni = Universe("X", [f"c{i}" for i in range(6)], np.random.default_rng(0).normal(size=(6, SD)).astype(np.float32),
                   np.full(6, 4.0, np.float32), 6, 0)
    return DraftBatcher(cols, fmt, uni, "cpu")


def test_the_batch_carries_the_recorded_play_input_and_none_when_absent():
    state, _, _ = _corpus([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).batch(np.array([0, 1]), "cpu")
    assert np.allclose(state["pack_play"].numpy()[1, :3], [0.4, 0.5, 0.6])
    assert "pack_play" not in _corpus(None).batch(np.array([0, 1]), "cpu")[0]
    assert "pack_play" not in _corpus([np.nan] * 6).batch(np.array([0, 1]), "cpu")[0]
