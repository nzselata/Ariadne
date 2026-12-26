"""The builder's spell re-query: the trainer rebuilds each spell step's own state, so pi/mu = 1 on a corpus written
by the re-query decode (NetBuilder.apportionRequery, mirrored here step for step); the builder's pick head loads
older checkpoints bit-identically; and a spell swap is asked at the deck it completes."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mtg_deckbuild.net import PICK_HEAD_PREFIXES, DeckBuilderNet
from tools import factored_build as FB
from tools.draft_state import FactoredBuildBatcher, Universe

SD, D = 10, 16
N_SPELL, N_LAND = 14, 4           # universe: spell slots then land slots
DECK, L = 12, 5                   # deck size and land count: 7 spells
TOPK, T = 2, 1.0


def _universe():
    g = torch.Generator().manual_seed(0)
    n = N_SPELL + N_LAND
    stat = torch.randn(n, SD, generator=g).numpy().astype(np.float32)
    return Universe(code="TST", names=[f"c{i}" for i in range(n)], statics=stat,
                    limits=np.full(n, 4.0, np.float32), n_cards=n, n_basics=0)


def _net(seed=1):
    torch.manual_seed(seed)
    net = DeckBuilderNet(static_dim=SD, d_model=D, use_meta=False)
    with torch.no_grad():
        for n, p in net.named_parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    net.pick_on.fill_(1)
    return net.eval()


def _state(u, counts, limits):
    """BuilderNet.forward's state: one token per slot from counts, read by both views; the full pool's limits."""
    st = torch.from_numpy(u.statics).unsqueeze(0)
    c = torch.as_tensor(counts).unsqueeze(0)
    lm = torch.as_tensor(limits).unsqueeze(0)
    return dict(deck_static=st, deck_counts=c, deck_limits=lm, deck_valid=c > 0, pool_static=st, pool_counts=c,
                pool_limits=lm, pool_valid=lm > 0, cand_legal=((lm - c) > 0) & (lm > 0),
                format_static=st, skill=torch.tensor([0.9]), is_traditional=torch.tensor([0.0]))


def _requery_decode(net, u, limits, rng):
    """NetBuilder.apportionRequery in numpy: per step, share = softmax over (spell group & legal), the top
    (remaining + K) legal by share (desc, slot asc), share^(1/T) among them. Returns the recorded rows."""
    n = len(limits)
    spell_g = (np.arange(n) < N_SPELL) & (limits > 0)
    counts = np.zeros(n, np.float32)
    rows = []
    for step in range(DECK - L):
        with torch.no_grad():
            lg, v = net(**_state(u, counts, limits))
        lg = lg[0].double().numpy()
        legal = (limits - counts > 0) & (limits > 0)
        grp = spell_g & legal
        mx = lg[grp].max()
        share = np.where(grp, np.exp(np.where(grp, lg, mx) - mx), 0.0)
        share /= share.sum()
        cand = [j for j in range(n) if grp[j] and limits[j] - counts[j] > 0]
        keep = min(len(cand), max(1, DECK - L - step + TOPK))
        cand = sorted(sorted(cand, key=lambda j: (-share[j], j))[:keep])
        w = np.array([math.exp(math.log(max(share[j], 1e-30)) / T) for j in cand])
        pr = w / w.sum()
        i = int(rng.choice(len(cand), p=pr))
        rows.append(dict(kind=1, counts=counts.copy(), cand=cand, chosen=i, mu=float(pr[i])))
        counts[cand[i]] += 1
    return rows, counts


def _corpus(u, limits, spell_rows):
    """The BuildCorpus columns of one seat: the land-count row, then the spell rows (the lands are the limited mana
    solve's, which records no rows)."""
    n = len(limits)
    land_slots = np.arange(N_SPELL, n)
    rows = [dict(kind=0, counts=np.zeros(n, np.float32), cand=[L], chosen=0, mu=1.0)] + spell_rows
    pool = np.flatnonzero(limits > 0)
    cols = {k: [] for k in ("pod", "seat", "kind", "deck_nnz", "deck_card", "deck_count", "pool_nnz", "pool_card",
                            "pool_limit", "n_cand", "cand_card", "chosen", "mu")}
    for r in rows:
        nz = np.flatnonzero(r["counts"])
        cols["pod"].append(0)
        cols["seat"].append(0)
        cols["kind"].append(r["kind"])
        cols["deck_nnz"].append(len(nz))
        cols["deck_card"] += nz.tolist()
        cols["deck_count"] += r["counts"][nz].tolist()
        cols["pool_nnz"].append(len(pool))
        cols["pool_card"] += pool.tolist()
        cols["pool_limit"] += limits[pool].tolist()
        cols["n_cand"].append(len(r["cand"]))
        cols["cand_card"] += list(r["cand"])
        cols["chosen"].append(r["chosen"])
        cols["mu"].append(r["mu"])
    cols = {k: np.asarray(v) for k, v in cols.items()}
    fmt = dict(decode="factored", skill=0.9, is_traditional=0.0, universe_size=n, deck_size=DECK, temperature=T,
               land_slots=land_slots.tolist(), score="logdeficit", target="capfill", spell_decode="rank",
               spell_topk=TOPK, spell_query="each", lands_by="limited_mana_solve")
    return cols, fmt


def _pool_limits():
    lim = np.zeros(N_SPELL + N_LAND, np.float32)
    lim[[0, 1, 2, 3, 4, 5, 7, 9, 10, 12]] = [1, 2, 1, 1, 1, 2, 1, 1, 1, 1]
    lim[N_SPELL:] = 30
    return lim


def test_requery_corpus_is_on_policy():
    u, net, lim = _universe(), _net(), _pool_limits()
    spell_rows, _ = _requery_decode(net, u, lim, np.random.default_rng(3))
    cols, fmt = _corpus(u, lim, spell_rows)
    bb = FactoredBuildBatcher(cols, fmt, u, torch.device("cpu"))
    seat = bb.seat(0, torch.device("cpu"))
    assert seat["state_s"]["deck_counts"].shape[0] == DECK - L
    with torch.no_grad():
        _, logp, legal, chosen, value = FB.scores(SimpleNamespace(role="spell", net=net), bb, seat)
    pi = torch.gather(logp, 1, chosen.unsqueeze(1)).squeeze(1).double().exp().numpy()
    mu = np.array([r["mu"] for r in spell_rows])
    assert np.allclose(pi, mu, rtol=1e-5, atol=1e-7), np.c_[pi, mu]
    assert value.shape == (DECK - L,)


def test_empty_prefix_corpus_keeps_one_state():
    u, net, lim = _universe(), _net(), _pool_limits()
    spell_rows, _ = _requery_decode(net, u, lim, np.random.default_rng(4))
    cols, fmt = _corpus(u, lim, spell_rows)
    fmt.pop("spell_query")
    seat = FactoredBuildBatcher(cols, fmt, u, torch.device("cpu")).seat(0, torch.device("cpu"))
    assert "state_s" not in seat


def test_builder_old_checkpoint_scores_bit_identically():
    net = _net()
    old = {k: v for k, v in net.state_dict().items() if not (k.startswith(PICK_HEAD_PREFIXES) or k == "pick_on")}
    new = DeckBuilderNet(static_dim=SD, d_model=D, use_meta=False)
    new.load_state_dict(old)
    new.eval()
    assert int(new.pick_on) == 0
    u, lim = _universe(), _pool_limits()
    c = np.zeros(len(lim), np.float32)
    c[[0, 5]] = 1
    x = _state(u, c, lim)
    got = {}
    h = new.query_head.register_forward_hook(lambda m, i, o: got.__setitem__("q", o))
    with torch.no_grad():
        lg, _ = new(**x)
        tok = new._tokens(x["pool_static"], x["pool_counts"], x["pool_limits"])
    h.remove()
    ref = (torch.einsum("bd,bpd->bp", got["q"], tok) / D ** 0.5).masked_fill(~x["cand_legal"], float("-inf"))
    assert torch.equal(lg, ref)
    with torch.no_grad():
        new.pick_on.fill_(1)                              # switched on with its zero last layer: still identical
        assert torch.equal(new(**x)[0], lg)


def test_builder_role_gives_the_head_its_own_group(tmp_path):
    net = _net()
    net.pick_on.fill_(0)
    sd = net.state_dict()
    opt = torch.optim.Adam([p for n, p in net.named_parameters()
                            if not n.startswith(("sb_wwd_proj.",) + PICK_HEAD_PREFIXES)], lr=1e-3)
    for p in opt.param_groups[0]["params"]:
        p.grad = torch.ones_like(p)
    opt.step()
    path = tmp_path / "builder_spell.pt"
    torch.save({"model_state_dict": sd, "d_model": D, "static_dim": SD, "optim_state_dict": opt.state_dict()}, path)
    off = FB.Role("spell", path, SD, torch.device("cpu"))
    assert len(off.optimizer(1e-4, 0.9).param_groups) == 1 and off.pick() == []
    sd_on = dict(sd)
    sd_on["pick_on"] = torch.ones(1, dtype=torch.long)
    torch.save({"model_state_dict": sd_on, "d_model": D, "static_dim": SD, "optim_state_dict": opt.state_dict()},
               path)
    on = FB.Role("spell", path, SD, torch.device("cpu"))
    o = on.optimizer(1e-4, 0.9)
    assert len(o.param_groups) == 2 and o.param_groups[1]["lr"] == 1e-4
    assert len(o.param_groups[1]["params"]) == len(on.pick())
    first = o.state_dict()["state"]
    assert all(i in first for i in range(len(o.param_groups[0]["params"])))     # the net's moments survived


def copy_net(net):
    import copy
    return copy.deepcopy(net).train()


def _multi_seat_corpus(u, net, n_seats=5):
    """Several seats of one set, each decoded by the re-query decode on its own pool."""
    cols_all, fmt = None, None
    rng = np.random.default_rng(11)
    for k in range(n_seats):
        lim = _pool_limits()
        lim[:N_SPELL] = np.roll(lim[:N_SPELL], k)
        rows, _ = _requery_decode(net, u, lim, rng)
        cols, fmt = _corpus(u, lim, rows)
        cols["pod"][:] = k
        if cols_all is None:
            cols_all = {c: list(v) for c, v in cols.items()}
        else:
            for c, v in cols.items():
                cols_all[c] += list(v)
    return {c: np.asarray(v) for c, v in cols_all.items()}, fmt


def test_stacked_build_update_equals_the_per_seat_update(tmp_path):
    from tools.train_draft_rnad import vtrace_targets
    u, net = _universe(), _net()
    cols, fmt = _multi_seat_corpus(u, net)
    bb = FactoredBuildBatcher(cols, fmt, u, torch.device("cpu"))
    seats = [bb.seat(t, torch.device("cpu")) for t in range(len(bb))]
    rewards = np.linspace(-0.5, 0.5, len(seats))
    path = tmp_path / "builder_spell.pt"
    torch.save({"model_state_dict": net.state_dict(), "d_model": D, "static_dim": SD}, path)
    after = {}
    for stacked in (False, True):
        role = FB.Role("spell", path, SD, torch.device("cpu"))
        anchor = FB.Role("spell", path, SD, torch.device("cpu"), trainable=False)
        # plain SGD at lr 1: the parameter change IS the gradient (Adam's first step is ~lr*sign(g), which turns
        # float noise on an exactly-zero gradient into a full-size step)
        opt = torch.optim.SGD(role.params(), lr=1.0)
        args = SimpleNamespace(alpha=1.0, eta=0.05, gamma=1.0, lam=1.0, c_bar=1.0, rho_bar=1.0, n_players=2,
                               neurd_clip=10000.0, value_weight=1.0, grad_clip=1e9, wwd_weight=0.0,
                               baseline="zero", seat_batch=stacked)
        old_rows = FB.SEAT_ROWS
        FB.SEAT_ROWS = 2 * (DECK - L)            # several chunks, so chunking itself is exercised
        try:
            log = {}
            FB.train_role_parts(role, (anchor, anchor), [(bb, seats, rewards, cols)], opt, args, log, vtrace_targets)
        finally:
            FB.SEAT_ROWS = old_rows
        after[stacked] = ({n: p.detach().clone() for n, p in role.net.named_parameters()}, log)
    (p0, l0), (p1, l1) = after[False], after[True]
    assert l0["is_ratio"] == pytest.approx(l1["is_ratio"], rel=1e-5)
    assert l0["policy_loss"] == pytest.approx(l1["policy_loss"], rel=1e-5, abs=1e-7)
    init = net.state_dict()
    g0 = torch.cat([(p0[n] - init[n]).reshape(-1) for n in p0])
    g1 = torch.cat([(p1[n] - init[n]).reshape(-1) for n in p0])
    assert float(g0.abs().max()) > 0
    assert float((g0 - g1).abs().max()) <= 1e-4 * float(g0.abs().max())
