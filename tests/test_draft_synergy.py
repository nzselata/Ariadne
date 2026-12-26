"""The drafter's synergy input (draft_net.add_syn_proj, NetDrafter's DraftSynergy, the corpus's cand_syn): what must hold
for it to be switched on from zero without changing any existing net, and for the trainer to read what the actor gave.

Each guards a failure that would otherwise be silent: an input that is not a no-op at its init moves every existing
drafter; an older checkpoint or optimiser state that no longer loads (or loads into the wrong slots) stops a resumed
loop or quietly retrains from different moments; a batch that passes zeros where the actor passed nothing computes a
different function once the module has trained.
"""
import copy

import numpy as np
import torch

from mtg_deckbuild.draft_net import DraftNet
from mtg_deckbuild.net import LATE_PREFIXES, pad_optim_state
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


def test_synergy_input_is_a_no_op_at_its_init_and_live_once_trained():
    net, x = _net(), _inputs()
    syn = torch.randn(2, 5)
    with torch.no_grad():
        a, _ = net(**x)
        b, _ = net(**x, pack_synergy=syn)
        assert torch.equal(a, b), "the synergy input changes an untrained net's logits"
        net.syn_proj[-1].weight.normal_()
        c, _ = net(**x, pack_synergy=syn)
        d, _ = net(**x)
        e, _ = net(**x, pack_synergy=torch.zeros_like(syn))
    assert not torch.allclose(a, c), "a trained synergy input has no effect"
    assert torch.equal(a, d), "an ABSENT input must skip the module"
    assert not torch.allclose(d, e), "zeros through a trained module are not the absent input; they must differ"


def test_a_checkpoint_without_the_synergy_input_loads_strictly_and_computes_the_same():
    net, x = _net(), _inputs()
    old = {k: v for k, v in net.state_dict().items() if not k.startswith("syn_proj.")}
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.01 * torch.randn_like(p))
    fresh = _net()
    fresh.load_state_dict(old, strict=True)
    with torch.no_grad():
        assert torch.equal(fresh(**x)[0], fresh(**x, pack_synergy=torch.randn(2, 5))[0])


def test_the_late_modules_are_the_trailing_parameters_and_an_older_optimiser_state_is_appended():
    net = _net()
    names = [n for n, _ in net.named_parameters()]
    n_late = sum(n.startswith(LATE_PREFIXES) for n in names)
    assert all(n.startswith(LATE_PREFIXES) for n in names[-n_late:]), "a module was registered after the late ones"
    assert names[-1].startswith("seen_timing_proj."), "the seen-timing input must come last, after the lateness input"
    order = [min(i for i, n in enumerate(names) if n.startswith(p)) for p in
             ("syn_proj.", "cast_proj.", "play_proj.", "lateness_proj.", "seen_timing_proj.")]
    assert order == sorted(order), "the late inputs must be registered in the order they were added"
    syn_at = [i for i, n in enumerate(names) if n.startswith("syn_proj.")]
    pick_at = [i for i, n in enumerate(names) if n.startswith(LATE_PREFIXES)
               and not n.startswith(("syn_proj.", "cast_proj.", "play_proj.", "lateness_proj.", "seen_timing_proj."))]
    assert syn_at and min(syn_at) > max(pick_at), "the synergy input must come after the pick head"
    n_syn = sum(n.startswith(("syn_proj.", "cast_proj.", "play_proj.", "lateness_proj.", "seen_timing_proj."))
                for n in names)
    params = list(net.parameters())
    older = torch.optim.Adam(params[:len(params) - n_syn])      # a state saved before the synergy input existed
    loss = sum(p.sum() for p in params[:len(params) - n_syn])
    loss.backward()
    older.step()
    fitted = pad_optim_state(net, older.state_dict())
    opt = torch.optim.Adam(params)
    opt.load_state_dict(fitted)
    assert len(opt.state_dict()["param_groups"][0]["params"]) == len(params)


def _corpus(syn):
    """Two picks of one seat, three candidates each."""
    cols = dict(pod=np.array([0, 0]), seat=np.array([0, 0]), n_cand=np.array([3, 3]),
                cand_card=np.array([0, 1, 2, 3, 4, 5]), chosen=np.array([1, 0]),
                seen_nnz=np.array([0, 0]), seen_card=np.zeros(0, int), seen_count=np.zeros(0),
                pick_index=np.array([0, 1]), picks_per_pack=np.array([15, 15]))
    if syn is not None:
        cols["cand_syn"] = np.asarray(syn, dtype=np.float32)
    fmt = dict(skill=0.7, rank=6.0, is_traditional=0.0)
    uni = Universe("X", [f"c{i}" for i in range(6)], np.random.default_rng(0).normal(size=(6, SD)).astype(np.float32),
                   np.full(6, 4.0, np.float32), 6, 0)
    return DraftBatcher(cols, fmt, uni, "cpu")


def test_the_batcher_passes_the_synergy_the_actor_recorded_and_nothing_when_it_recorded_none():
    syn = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    state, _, _ = _corpus(syn).batch(np.array([0, 1]), "cpu")
    assert torch.allclose(state["pack_synergy"], torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]]))
    for none in (None, [np.nan] * 6):
        state, _, _ = _corpus(none).batch(np.array([0, 1]), "cpu")
        assert "pack_synergy" not in state


def test_a_corpus_mixing_synergy_and_none_is_refused():
    try:
        _corpus([0.1, np.nan, 0.3, 0.4, 0.5, 0.6])
    except ValueError:
        return
    raise AssertionError("a corpus with some candidates given synergy and others none was accepted")
