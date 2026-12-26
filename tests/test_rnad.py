"""Does the R-NaD update satisfy the identities it is built on?

These assert against the SHIPPED functions in `mtg_az/rnad.py`, never against a re-derivation of
the same formula -- a guard that recomputes the paper agrees with itself no matter what the code
does. Each test names the failure it exists to catch; the sibling project hit all of them.
"""
import functools
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mtg_az import rnad


MATRIX = "data/az/card_matrix.bin"


@functools.lru_cache(maxsize=None)
def _matrix_sig(path):
    """The matrix's own signature, read from the AZM1 header without loading the rows."""
    import struct
    b = open(path, "rb").read(4096)
    if b[:4] != b"AZM1":
        return None
    (n,) = struct.unpack_from("<i", b, 4)
    return b[8:8 + n].decode()


@functools.lru_cache(maxsize=None)
def _current_corpus(need_matrix=False):
    """The smallest on-disk corpus written by the CURRENT encoder (and, if asked, the current card
    matrix), or a skip. Tests used to pin one named corpus, which went stale -- and so failed -- the
    moment the card matrix was regenerated; a guard that fails on a data refresh gets ignored.
    Eval corpora are excluded: the loop deletes them while a run is live."""
    import json
    from pathlib import Path
    from mtg_az.candidate_layout import cand_feat_dim
    from mtg_az.layout import LAYOUT_HASH
    want_m = _matrix_sig(MATRIX) if need_matrix and Path(MATRIX).exists() else None
    if need_matrix and want_m is None:
        pytest.skip("no card matrix at %s" % MATRIX)
    best = None
    for f in Path("data/az").glob("c_*/format.json"):
        # a batch still being written (or killed mid-write) has a format.json but truncated columns; only a stamped,
        # finished one is a corpus to test against
        if "eval" in f.parent.name or not (f.parent / "collected.json").exists():
            continue
        try:
            fmt = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # the candidate block is outside the layout hash, so its width is checked on its own
        if (fmt.get("layout_hash") != LAYOUT_HASH or fmt.get("cand_feat_dim") != cand_feat_dim()
                or (want_m and fmt.get("card_matrix") != want_m)):
            continue
        # a finished batch can still hold no rows (its only game died unrecorded); the reader refuses an empty corpus
        try:
            import numpy as np
            if np.load(f.parent / "mu.npy", mmap_mode="r").shape[0] == 0:
                continue
        except (OSError, ValueError):
            continue
        size = sum(x.stat().st_size for x in f.parent.iterdir() if x.is_file())
        if best is None or size < best[0]:
            best = (size, f.parent)
    if best is None:
        pytest.skip("no corpus on disk matches the current layout%s" % (" and card matrix" if need_matrix else ""))
    return best[1]


def _batch(seed=0, b=64, k=8):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, k, generator=g)
    q_vr = torch.randn(b, k, generator=g) * 3.0
    n = torch.randint(2, k + 1, (b,), generator=g)
    legal = (torch.arange(k)[None, :] < n[:, None]).float()
    return logits, q_vr, legal


def test_pi_weighted_advantage_is_zero_per_state():
    """The identity the whole update rests on: sum_a pi(a) * adv(a) == 0 IN EVERY STATE.

    This is what makes NeuRD free of the drift that collapsed the sibling's policy to exactly
    uniform. A baseline of V(s), or of a batch mean, would NOT satisfy it: a global offset cannot
    correct a per-state one, so this must be checked per row, not on the mean.
    """
    logits, q_vr, legal = _batch()
    pi, adv = rnad.neurd_advantage(logits, q_vr, legal, clip=1e9)
    per_state = (pi * adv).sum(-1)
    assert torch.allclose(per_state, torch.zeros_like(per_state), atol=1e-5), \
        "max |sum pi*adv| = %.3e" % per_state.abs().max()


def test_policy_is_zero_on_illegal_slots():
    """Padded slots must contribute no probability. n_cand varies widely in a real corpus, so most
    rows are padded and a leak here would put mass on actions that do not exist."""
    logits, q_vr, legal = _batch()
    pi, adv = rnad.neurd_advantage(logits, q_vr, legal)
    assert torch.all(pi[legal <= 0] == 0)
    assert torch.all(adv[legal <= 0] == 0)
    assert torch.allclose(pi.sum(-1), torch.ones(pi.shape[0]), atol=1e-5)


def test_floor_gate_never_blocks_up_and_blocks_down_only_below_the_floor():
    """The probability-floor gate. An upward push is NEVER blocked (the ratchet the centred band
    created); a downward push is blocked exactly when pi(a) <= floor / n_legal, and not before."""
    legal = torch.ones(1, 4)
    logits = torch.tensor([[4.0, 0.5, -1.0, -9.0]])   # pi ~ [0.964, 0.029, 0.0065, 2e-6]
    pi = torch.softmax(logits, -1)
    floor = 1e-2                                   # per action: 2.5e-3
    up = rnad.apply_force_with_floor(logits, torch.ones(1, 4), pi, legal, floor)
    down = rnad.apply_force_with_floor(logits, -torch.ones(1, 4), pi, legal, floor)
    assert torch.all(up != 0), "an upward push was blocked"
    want_blocked = pi[0] <= floor / 4
    assert want_blocked.tolist() == [False, False, False, True]
    assert ((down[0] == 0) == want_blocked).all(), "downward push gated at the wrong probability"


def test_gate_stats_count_what_the_floor_gate_blocked():
    """The floor gate's readout (the gate the drafter runs): a sharp policy pushing its unlikely actions down has some
    of those pushes blocked, never all of them; a floor of zero blocks nothing."""
    logits, q_vr, legal = _batch(seed=9)
    st = {}
    rnad.neurd_loss(logits * 5.0, q_vr, legal, floor=0.5, stats=st)
    assert 0 < st["gate_blocked"] < st["gate_forced"]
    st = {}
    rnad.neurd_loss(logits, q_vr, legal, floor=0.0, stats=st)
    assert st["gate_forced"] > 0 and st["gate_blocked"] == 0


def test_neurd_moves_each_logit_by_ITS_OWN_advantage():
    """All-actions, not sampled-action -- and "more than one logit moved" does NOT test that.

    A plain REINFORCE loss `-(log pi(chosen) * adv_chosen)` also puts gradient on EVERY logit,
    because log-softmax couples them: d/d logit_j of log pi_i is (1{i==j} - pi_j). The first
    version of this guard asserted "moves >1 legal logit" and PASSED on the broken update -- the
    exact failure the sibling shipped twice.

    What separates them is WHICH advantage each logit moves by. NeuRD gives logit j a force from
    adv_j; REINFORCE gives every logit a force from adv_chosen, scaled by (1{j==chosen} - pi_j),
    which is rank-1.

    The comparison is up to a PER-STATE CONSTANT. `neurd_loss` centres the logits, so its gradient
    is -(adv_j - mean_legal(adv)) rather than -adv_j. That difference is a uniform shift across a
    state's legal logits, and softmax is shift-invariant, so it cannot change the policy -- the
    absolute level of a logit vector is a free gauge. Asserting equality with -adv_j would be
    testing the gauge, so the guard asserts that `grad + adv` is CONSTANT within each state, which
    a rank-1 update cannot satisfy.
    """
    logits, q_vr, legal = _batch(seed=3)
    b = logits.shape[0]
    lg = logits.clone().requires_grad_(True)
    rnad.neurd_loss(lg, q_vr, legal, clip=1e9, threshold=1e9).backward()
    _, adv = rnad.neurd_advantage(logits, q_vr, legal, clip=1e9)

    resid = (-lg.grad * b) - adv           # should be a per-state constant on legal slots
    n_legal = legal.sum(-1)
    mean = (resid * legal).sum(-1) / n_legal
    spread = (((resid - mean.unsqueeze(-1)) * legal) ** 2).sum(-1) / n_legal
    assert spread.max() < 1e-8,         "gradient is not each action's own advantage up to a per-state shift (%.3e)" % spread.max()
    assert torch.all(lg.grad[legal <= 0] == 0), "an illegal slot received gradient"


def test_corpus_decode_matches_a_cpu_reference():
    """The GPU decode must equal a straightforward scatter, and `chosen` must land inside the mask.

    The blocks are very sparse, which is why the
    loader ships coordinates and expands on the device rather than sending a dense block. A decode
    bug there would be silent -- every feature would simply read zero, and a net trained on zeros
    still trains.
    """
    import numpy as np
    from pathlib import Path
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus

    d = _current_corpus()
    c = RnadCorpus(d, expect_layout_hash=LAYOUT_HASH)
    b = next(c.iter_batches(np.arange(min(256, len(c))), 256))
    t = b.to_torch(torch, "cpu")
    for name, coo in (("zone_feat", b.zone_feat), ("cand_feat", b.cand_feat),
                      ("scalars", b.scalars)):
        ref = np.zeros(coo.shape, np.float32)
        ref[coo.dst] = coo.val
        assert np.allclose(t[name].numpy(), ref), "%s decode mismatch" % name
    picked = t["cand_mask"][torch.arange(len(b.row)), t["chosen"]]
    assert bool((picked == 1).all()), "chosen index falls outside the candidate mask"


def test_corpus_rejects_a_layout_mismatch():
    """A corpus written by a different encoder must be refused at LOAD, not warned about.

    Two hand-maintained encoders drifting silently already cost this project once: a stale
    4-zone/10-scalar snapshot made every in-JVM evaluation a different function from the trained
    net.
    """
    from pathlib import Path
    from mtg_az.rnad_corpus import RnadCorpus

    d = _current_corpus()
    with pytest.raises(ValueError, match="layout_hash"):
        RnadCorpus(d, expect_layout_hash="deadbeefdeadbeef")


def test_feed_refuses_a_foreign_card_matrix():
    """Training against a different embedding matrix silently changes what every card MEANS.

    The net would fit embeddings the actor never saw and nothing downstream would raise -- the same
    class of failure as a layout drift, so it is refused at load the same way. format.json records
    the matrix signature and card_table.txt repeats it.
    """
    from pathlib import Path
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed

    d = _current_corpus(need_matrix=True)
    c = RnadCorpus(d, expect_layout_hash=LAYOUT_HASH)
    real = c.fmt["card_matrix"]
    c.fmt["card_matrix"] = "0000000000000000"          # pretend the corpus wants another matrix
    try:
        with pytest.raises(ValueError, match="card matrix"):
            NetFeed(torch, "cpu", c, "data/az/card_matrix.bin")
    finally:
        c.fmt["card_matrix"] = real


def test_feed_assembles_the_shapes_the_net_takes():
    """zones must be card_dim + card_feat_dim wide, or the trunk silently reads garbage."""
    import numpy as np
    from pathlib import Path
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed

    d = _current_corpus(need_matrix=True)
    c = RnadCorpus(d, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, "cpu", c, "data/az/card_matrix.bin")
    b = next(c.iter_batches(np.arange(min(32, len(c))), 32))
    t = b.to_torch(torch, "cpu")
    z = feed.zones(t)
    # + 1: each zone slot's weight rides as a trailing channel the net strips (rnad_feed.zones), as the library's does
    assert z.shape[1:] == (int(c.fmt["num_zones"]), int(c.fmt["max_cards"]),
                           feed.card_dim + c.card_feat_dim + 1)
    if not c.has_zone_w:
        assert torch.equal(z[..., -1], torch.ones_like(z[..., -1]))
    lz = feed.lib_zones(t)
    # + 1: each slot's weight rides as a trailing channel the net strips (rnad_feed.lib_zones)
    assert lz.shape[1:] == (int(c.fmt["num_lib_zones"]), int(c.fmt["max_lib_cards"]),
                            feed.card_dim + c.card_feat_dim + 1)
    if not c.has_lib_w:
        # a corpus written without weights must read as unweighted, weight exactly 1
        assert torch.equal(lz[..., -1], torch.ones_like(lz[..., -1]))
    ca = feed.candidate_args(t)
    assert ca["primary_feat"].shape[-1] == c.card_feat_dim
    assert ca["cand_feat"].shape[-1] == c.cand_dim()


def test_budget_spans_cover_every_row_in_order_within_the_budget():
    """The split of an over-wide unshuffled batch: every row once, in order, each span within the budget unless a single
    row alone exceeds it, and greedy (no span could take its next row without breaking the budget)."""
    import numpy as np
    from mtg_az.rnad_corpus import _budget_spans

    rng = np.random.default_rng(0)
    for _ in range(200):
        w = rng.integers(0, 12, size=int(rng.integers(1, 80)))
        w[rng.random(len(w)) < 0.05] = 200                      # the rare wide rows
        budget = int(rng.integers(1, 400))
        spans = _budget_spans(w, budget)
        assert spans[0][0] == 0 and spans[-1][1] == len(w)
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])), "a span skipped or repeated rows"
        for lo, hi in spans:
            assert hi > lo
            assert (hi - lo) * int(w[lo:hi].max()) <= budget or hi - lo == 1
            if hi < len(w):
                assert (hi - lo + 1) * int(w[lo:hi + 1].max()) > budget, "a span stopped short of its budget"


def test_unshuffled_batches_split_wide_rows_without_moving_or_changing_any():
    """iter_batches(shuffle=False) under a cell budget: the rows come out exactly as given, in order, with the same
    contents as the unsplit batches, and no batch passes the budget unless one row alone does. shuffle=True is split only
    under a budget its trainer passes: the same rows in the same seeded order, a batch under the budget unchanged. The
    default budget leaves an ordinary batch whole."""
    import numpy as np
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus, WIDE_BATCH_CELLS

    c = RnadCorpus(_current_corpus(), expect_layout_hash=LAYOUT_HASH)
    wide = int(np.argmax(c.n_cand))
    lo = max(0, min(wide - 256, len(c) - 512))
    rows = np.arange(lo, min(len(c), lo + 512))                  # holds the corpus's widest row
    bs = 128
    budget = bs * max(1, int(np.median(c.n_cand[rows])))         # tight enough that the wide batches split
    ref = list(c.iter_batches(rows, bs, shuffle=False, cell_budget=0, prefetch=0))
    got = list(c.iter_batches(rows, bs, shuffle=False, cell_budget=budget, prefetch=0))
    assert len(got) > len(ref), "nothing was split: the test proves nothing"
    assert np.array_equal(np.concatenate([b.row for b in got]), rows)
    for b in got:
        assert len(b.row) * int(c.n_cand[b.row].max()) <= budget or len(b.row) == 1

    def per_row(batches):
        out = {}
        for b in batches:
            t = b.to_torch(torch, "cpu")
            for i, r in enumerate(b.row):
                n = int(c.n_cand[r])
                out[int(r)] = [t[k][i].numpy() for k in ("scalars", "zone_feat", "zone_slot", "lib_card", "lib_h",
                                                         "edges", "n_edges", "chosen", "mu")] + \
                              [t[k][i, :n].numpy() for k in ("cand_feat", "cand_pfeat", "cand_sfeat", "cand_mask",
                                                             "cand_primary", "cand_secondary", "cand_tslot")]
        return out
    a, b_ = per_row(ref), per_row(got)
    assert a.keys() == b_.keys()
    for r in a:
        assert all(np.array_equal(x, y) for x, y in zip(a[r], b_[r])), "row %d changed when its batch was split" % r

    # shuffle=True: no budget unless passed; under one, the seeded sequence's rows in the same order, only the batches
    # over the budget cut, every other batch exactly as it was
    s0 = [b.row for b in c.iter_batches(rows, bs, shuffle=True, rng=np.random.default_rng(3), prefetch=0)]
    s1 = [b.row for b in c.iter_batches(rows, bs, shuffle=True, rng=np.random.default_rng(3), prefetch=0,
                                        cell_budget=budget)]
    assert np.array_equal(np.concatenate(s0), np.concatenate(s1))
    assert len(s1) > len(s0), "no shuffled batch was split: the test proves nothing"
    for x in s1:
        assert len(x) * int(c.n_cand[x].max()) <= budget or len(x) == 1
    whole = [x for x in s0 if len(x) * int(c.n_cand[x].max()) <= budget]
    assert all(any(np.array_equal(x, y) for y in s1) for x in whole), "a batch under the budget changed"
    # the default budget: a batch no wider than WIDE_BATCH_CELLS per row is yielded whole
    narrow = rows[c.n_cand[rows] <= WIDE_BATCH_CELLS]
    dflt = [b.row for b in c.iter_batches(narrow, bs, shuffle=False, prefetch=0)]
    assert [len(x) for x in dflt] == [len(narrow[i:i + bs]) for i in range(0, len(narrow), bs)]


def test_the_value_only_forward_equals_the_policy_paths_value():
    """Dropping the candidate blocks from a value-only pass changes no value: NetFeed.values (train_rollout's label and
    value-fit passes, train_value) equals the value train_rnad.heads computes from the full batch, bit for bit, on rows
    that include the corpus's widest decision. A random net on the CPU: the identity is structural, not learned."""
    import numpy as np
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools import train_rnad as T
    from tools import train_rollout as R
    from tools import train_value as V

    c = RnadCorpus(_current_corpus(need_matrix=True), expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, "cpu", c, MATRIX)
    torch.manual_seed(0)
    net = T.build_net(c, feed, "cpu", trunk_depth=1, hidden_dim=64)
    net.eval()
    rows = np.union1d(np.arange(min(48, len(c))), [int(np.argmax(c.n_cand))])
    ref = {}
    with torch.no_grad():
        for b in c.iter_batches(rows, 1024, shuffle=False, prefetch=0):
            full = b.to_torch(torch, "cpu")
            lean = feed.value_batch(b)
            assert "cand_feat" in full and not any(k in lean for k in ("cand_feat", "cand_pfeat", "cand_sfeat"))
            _, v_ref = T.heads(net, feed, full)
            assert torch.equal(feed.values(net, b), v_ref)
            assert torch.equal(V.value_of(net, feed, lean), v_ref)
            assert torch.equal(V.value_of(net, feed, lean, head_only=True), v_ref)
            assert torch.equal(feed.trunk(net, lean), feed.trunk(net, full))
            ref.update(zip(b.row.tolist(), v_ref.numpy().tolist()))
    sv = R._succ_values(net, c, feed, rows, "cpu")
    assert np.array_equal(sv, np.asarray([ref[int(r)] for r in rows], dtype=np.float32))
