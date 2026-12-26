"""The drafter's residual pick scorer: an older checkpoint loads and drafts bit-identically, the head is part of
the function only when switched on, and an older optimiser state is fitted rather than refused."""
import pytest
import torch

from mtg_deckbuild.draft_net import PICK_HEAD_PREFIXES, DraftNet, pad_optim_state
from mtg_deckbuild.net import LATE_PREFIXES

SD, D = 12, 16
PIPS = [5, 6, 7, 8, 9]


def _inputs(seed=0, B=2, P=6, U=10, S=4):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    counts = torch.randint(0, 3, (B, U), generator=g).float()
    seen = torch.randint(0, 2, (B, U), generator=g).float()
    legal = torch.ones(B, P, dtype=torch.bool)
    legal[1, -1] = False                                   # a padding slot: must stay -inf
    return dict(deck_static=r(B, U, SD), deck_counts=counts, deck_limits=torch.full((B, U), 4.0),
                deck_valid=counts > 0, pack_static=r(B, P, SD), pack_counts=torch.zeros(B, P),
                pack_limits=torch.full((B, P), 4.0), pack_valid=legal.clone(), cand_legal=legal,
                format_static=r(B, U, SD), skill=torch.tensor([0.7, 0.4]), is_traditional=torch.tensor([1.0, 0.0]),
                position=torch.tensor([3.0, 17.0]), picks_per_pack=torch.tensor([15.0, 14.0]),
                rank=torch.tensor([4.0, 0.0]), seen_counts=seen, seen_valid=seen > 0,
                deck_recency=torch.rand(B, U, 2, generator=g), seq_static=r(B, S, SD),
                seq_valid=torch.ones(B, S, dtype=torch.bool))


def _trained(seed=3):
    """A net with every pre-head parameter moved off its init, as a trained checkpoint's would be."""
    torch.manual_seed(seed)
    net = DraftNet(static_dim=SD, d_model=D, pip_cols=PIPS)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if not n.startswith(PICK_HEAD_PREFIXES):
                p.copy_(torch.randn_like(p) * 0.2)
    return net.eval()


def _old_state(net):
    """The state dict a checkpoint written before the pick head carries."""
    return {k: v.clone() for k, v in net.state_dict().items()
            if not (k.startswith(PICK_HEAD_PREFIXES) or k == "pick_on")}


def _pointer_logits(net, x):
    """The pointer alone, <Q(ctx), t>/sqrt(d), rebuilt from the query head's output and the pack tokens the net
    actually pooled: the function every checkpoint before the head computed."""
    got = {}
    h1 = net.query_head.register_forward_hook(lambda m, i, o: got.__setitem__("q", o))
    h2 = net.pack_pool.register_forward_hook(lambda m, i, o: got.__setitem__("t", i[0]))
    try:
        with torch.no_grad():
            net(**x)
    finally:
        h1.remove()
        h2.remove()
    lg = torch.einsum("bd,bpd->bp", got["q"], got["t"]) / (net.d_model ** 0.5)
    return lg.masked_fill(~x["cand_legal"], float("-inf"))


def test_old_checkpoint_loads_strict_and_drafts_bit_identically():
    src = _trained()
    new = DraftNet(static_dim=SD, d_model=D)
    new.load_state_dict(_old_state(src))                   # strict: the pre-hook fills the absent head
    new.eval()
    assert int(new.pick_on) == 0
    x = _inputs()
    with torch.no_grad():
        lg, v = new(**x)
    assert torch.equal(lg, _pointer_logits(new, x))


def test_head_takes_no_gradient_while_off():
    net = _trained().train()
    lg, v = net(**_inputs(3))
    (lg.masked_fill(torch.isinf(lg), 0).sum() + v.sum()).backward()
    for n, p in net.named_parameters():
        if n.startswith(PICK_HEAD_PREFIXES):
            assert p.grad is None, n


def test_partial_head_is_refused():
    sd = _trained().state_dict()
    sd.pop("pick_mlp.2.weight")
    with pytest.raises(RuntimeError):
        DraftNet(static_dim=SD, d_model=D).load_state_dict(sd)


def test_old_optimiser_state_is_fitted_not_refused():
    net = _trained().train()
    # an older state predates every late module (the pick head, then the synergy input)
    old = [p for n, p in net.named_parameters() if not n.startswith(LATE_PREFIXES)]
    opt_old = torch.optim.Adam(old, lr=1e-3)
    net.pick_on.fill_(1)
    lg, v = net(**_inputs(4))
    (lg.masked_fill(torch.isinf(lg), 0).sum() + v.sum()).backward()
    opt_old.step()
    saved = opt_old.state_dict()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    with pytest.raises(ValueError):
        opt.load_state_dict(saved)                         # what torch does unaided
    opt.load_state_dict(pad_optim_state(net, saved))
    names = [n for n, _ in net.named_parameters()]
    for i, n in enumerate(names):
        st = opt.state_dict()["state"].get(i)
        if n.startswith(LATE_PREFIXES):
            assert st is None, n
        else:
            assert torch.equal(st["exp_avg"], saved["state"][i]["exp_avg"]), n
    opt.step()                                             # the head's moments start on its first gradient
    assert pad_optim_state(net, opt.state_dict()) is not None

