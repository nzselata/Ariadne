"""The drafter's timing inputs (draft_net.add_lateness_proj / add_seen_timing_proj, NetDrafter's DraftLateness, the
corpus's cand_late_* and seen_late_* columns): each switches on from zero without changing any existing drafter, an older
checkpoint still loads, and the trainer reads exactly what the actor recorded, each passed card's timing on that card's
universe slot -- none of it where the actor gave none. Each is a silent failure otherwise."""
import numpy as np
import pytest
import torch

from mtg_deckbuild.draft_net import DraftNet
from tools.draft_state import DraftBatcher, Universe

SD, D = 16, 32


def _net():
    torch.manual_seed(0)
    net = DraftNet(SD, d_model=D, pip_cols=[0, 1, 2, 3, 4]).eval()
    with torch.no_grad():
        net.seen_proj[-1].weight.normal_()      # a trained seen branch, so what reaches the seen pool reaches the logits
    return net


def _inputs(B=2, U=10, P=5):
    g = torch.Generator().manual_seed(1)
    deck_counts = torch.randint(0, 3, (B, U), generator=g).float()
    seen = torch.randint(0, 3, (B, U), generator=g).float()
    return dict(deck_static=torch.randn(B, U, SD, generator=g), deck_counts=deck_counts,
                deck_limits=torch.full((B, U), 4.0), deck_valid=deck_counts > 0,
                pack_static=torch.randn(B, P, SD, generator=g), pack_counts=torch.zeros(B, P),
                pack_limits=torch.ones(B, P), pack_valid=torch.ones(B, P, dtype=torch.bool),
                cand_legal=torch.ones(B, P, dtype=torch.bool), seen_counts=seen, seen_valid=seen > 0)


@pytest.mark.parametrize("module,key,shape", [("lateness_proj", "pack_lateness", (2, 5, 2)),
                                              ("seen_timing_proj", "seen_timing", (2, 10, 2))])
def test_a_timing_input_is_a_no_op_at_its_init_and_live_once_trained(module, key, shape):
    net, x = _net(), _inputs()
    v = torch.randn(*shape)
    with torch.no_grad():
        a, _ = net(**x)
        b, _ = net(**x, **{key: v})
    assert torch.equal(a, b), f"the zero-init {module} moved the logits"
    with torch.no_grad():
        getattr(net, module)[-1].weight.normal_()
        c, _ = net(**x, **{key: v})
    assert not torch.allclose(a, c), f"a trained {module} does not reach the logits"


def test_seen_timing_reads_only_seen_slots():
    net, x = _net(), _inputs()
    with torch.no_grad():
        net.seen_timing_proj[-1].weight.normal_()
        v = torch.randn(2, 10, 2)
        a, _ = net(**x, seen_timing=v)
        w = v.clone()
        w[~x["seen_valid"]] = 99.0          # a slot nothing was seen in is masked, whatever its timing says
        b, _ = net(**x, seen_timing=w)
    assert torch.allclose(a, b, atol=1e-6)


def test_a_checkpoint_without_the_timing_inputs_loads_strictly_and_computes_the_same():
    net, x = _net(), _inputs()
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith(("lateness_proj.", "seen_timing_proj."))}
    fresh = _net()
    with torch.no_grad():
        for p in fresh.parameters():
            p.add_(0.01)
    fresh.load_state_dict(sd, strict=True)
    with torch.no_grad():
        assert torch.equal(net(**x)[0], fresh(**x)[0])


def _corpus(late, seen_late):
    # row 0: nothing seen; row 1: cards 4 and 2 seen (recorded in universe order: 2, 4)
    cols = dict(pod=np.array([0, 0]), seat=np.array([0, 0]), n_cand=np.array([3, 3]),
                cand_card=np.array([0, 1, 2, 3, 5, 0]), chosen=np.array([1, 0]),
                seen_nnz=np.array([0, 2]), seen_card=np.array([2, 4]), seen_count=np.array([1.0, 2.0]),
                pick_index=np.array([0, 1]), picks_per_pack=np.array([15, 15]))
    if late is not None:
        late = np.asarray(late, dtype=np.float32)
        cols["cand_late_ata"], cols["cand_late_alsa"] = late[:, 0], late[:, 1]
    if seen_late is not None:
        seen_late = np.asarray(seen_late, dtype=np.float32)
        cols["seen_late_ata"], cols["seen_late_alsa"] = seen_late[:, 0], seen_late[:, 1]
    fmt = dict(skill=0.7, rank=6.0, is_traditional=0.0)
    uni = Universe("X", [f"c{i}" for i in range(6)], np.random.default_rng(0).normal(size=(6, SD)).astype(np.float32),
                   np.full(6, 4.0, np.float32), 6, 0)
    return DraftBatcher(cols, fmt, uni, "cpu")


def test_the_batch_carries_the_recorded_timing_and_none_when_absent():
    late = [[i, -i] for i in range(6)]
    c = _corpus(late, [[0.5, 0.25], [-1.0, -2.0]])
    state, _, _ = c.batch(np.array([1]), "cpu")
    assert np.allclose(state["pack_lateness"].numpy()[0, :3], [[3, -3], [4, -4], [5, -5]])
    st = state["seen_timing"].numpy()[0]
    assert np.allclose(st[2], [0.5, 0.25]) and np.allclose(st[4], [-1.0, -2.0]), "a seen card's timing left its slot"
    # a batch with nothing seen skips the seen branch, timing included
    assert "seen_timing" not in c.batch(np.array([0]), "cpu")[0]
    none = _corpus(None, None).batch(np.array([1]), "cpu")[0]
    assert "pack_lateness" not in none and "seen_timing" not in none
    nan = _corpus([[np.nan, np.nan]] * 6, [[np.nan, np.nan]] * 2).batch(np.array([1]), "cpu")[0]
    assert "pack_lateness" not in nan and "seen_timing" not in nan


def test_a_corpus_mixing_rows_with_and_without_timing_is_refused():
    with pytest.raises(ValueError):
        _corpus([[0, 0]] * 5 + [[np.nan, np.nan]], None)
