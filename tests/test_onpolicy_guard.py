"""Does the on-policy invariant actually fire, and does it hold on a real corpus?

A guard that has never fired is indistinguishable from one that CANNOT fire -- this project has
shipped a scan that examined nothing and a flag that was never read, and both reported clean. So
the planted violation is part of the suite, not a one-off check. These call the SHIPPED
`assert_on_policy`, never a re-derivation of the same comparison.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, ".")

from tools.train_rnad import assert_on_policy      # noqa: E402

def _matrix_matches(fmt: dict) -> bool:
    """The corpus was played with the card matrix it would be scored through (its pilot's, else the default):
    the feed refuses any other, so a corpus from before a matrix change is not a candidate. Compared by the AZM1
    header's signature, the one the corpus records."""
    import struct
    from tools.agent_bundle import recorded_pilot_file
    m = Path(recorded_pilot_file(fmt.get("run_conditions", []), "card_matrix", "data/az/card_matrix.bin"))
    if not m.exists():
        return False
    with open(m, "rb") as fh:
        head = fh.read(4 + 4 + 256)
    n = struct.unpack("<i", head[4:8])[0]
    if head[8:8 + n].decode("utf-8") != fmt.get("card_matrix"):
        return False
    # *** THE SIGNATURE IS THE EMBEDDING'S, NOT THE RESIDUAL COLUMN'S. *** A loop rewrites its matrix in place every
    # generation, and a pilot directory hard-links it, so a recorded pilot's matrix can hold a later generation's
    # residuals under the same signature; scored through it, the corpus reads off-policy though it was not. Its
    # pilot.json records the digest it was made with: a file that no longer matches it is not the matrix the corpus
    # was played with.
    man = m.parent / "pilot.json"
    if man.exists():
        import hashlib
        import json
        want = json.loads(man.read_text(encoding="utf-8")).get("files", {}).get(m.name)
        if want and hashlib.sha256(m.read_bytes()).hexdigest() != want:
            return False
    return True


def _gen0_corpus():
    """A loop's generation-0 corpus on the current layout and candidate width whose run still has the init it was played
    with, chosen by property, never by name. (None, None) if there is none. The candidate block is outside the layout
    hash, so its width is a separate property: a corpus from before an append cannot be read by this build."""
    import json
    from mtg_az.candidate_layout import cand_feat_dim
    from mtg_az.layout import LAYOUT_HASH
    for fmt in sorted(Path("data/az").glob("c_*_g000/format.json")):
        ck = Path("checkpoints") / fmt.parent.name[2:-5] / "gen000_init.pt"
        f = json.loads(fmt.read_text(encoding="utf8"))
        if ck.exists() and f.get("layout_hash") == LAYOUT_HASH and f.get("cand_feat_dim") == cand_feat_dim()                 and _matrix_matches(f):
            return fmt.parent, ck
    return None, None


CORPUS, GEN0 = _gen0_corpus()


def _played_matrix(corpus_dir):
    """*** THE CARD MATRIX THE CORPUS WAS PLAYED WITH. *** A run may pin its own (its pilot's); scored through another,
    Python's pi is of different card vectors and the test reports an actor/trainer split that is not there."""
    import json
    from tools.agent_bundle import recorded_pilot_file
    rc = json.loads((Path(corpus_dir) / "format.json").read_text(encoding="utf8")).get("run_conditions", [])
    matrix = recorded_pilot_file(rc, "card_matrix", "data/az/card_matrix.bin")
    if not Path(matrix).exists():
        pytest.skip("the corpus's card matrix is not on disk")
    return matrix


def _args(**kw):
    d = dict(onpolicy_row_tol=5e-2, onpolicy_max_frac=1e-3, allow_off_policy=False)
    d.update(kw)
    return argparse.Namespace(**d)


def _noise(n=100_000, seed=0):
    """Ratios as they really are: 1 plus float32 round-trip noise between Java and Python."""
    return 1.0 + np.random.default_rng(seed).normal(scale=1e-6, size=n)


def test_guard_accepts_float32_divergence_that_GROWS_with_logit_magnitude():
    """The guard must not halt a healthy run as the policy sharpens.

    Java's SIMD forward pass and cuBLAS are both correct float32 and round differently, and the
    difference is amplified by logit magnitude, so it grows by orders of magnitude as the policy
    sharpens over the first generations. A guard that asserts on the max at a fixed small threshold
    kills a healthy run within a few generations -- on arithmetic, not a bug.
    """
    r = _noise()
    r[:200] = 1.0 + 3e-3          # a rounding tail well past a healthy run's
    assert assert_on_policy(r, _args()) < 1e-3


def test_guard_fires_on_a_planted_stale_actor():
    """One decision scored by a different net must be caught.

    The planted value sits at the SMALL end of what a real bug produces -- a stale actor or a `mu`
    on the wrong row moves the ratio by 1e-1 or more. Catching 1e6 would prove nothing.
    """
    r = _noise()
    r[:200] = 1.05                # 0.2% of rows, twice the tolerated fraction
    with pytest.raises(SystemExit, match="ON-POLICY INVARIANT VIOLATED"):
        assert_on_policy(r, _args())


def test_allow_off_policy_downgrades_it_to_a_warning():
    """The escape hatch must not be silent, and must not be the default."""
    r = np.full(1000, 2.0)
    with pytest.raises(SystemExit):
        assert_on_policy(r, _args())
    assert assert_on_policy(r, _args(allow_off_policy=True)) == pytest.approx(1.0)


def test_the_message_names_the_row_count_not_just_the_worst_case():
    """One bad row and a corpus of bad rows are different bugs; the denominator separates them."""
    r = _noise()
    r[:2000] = 1.5
    with pytest.raises(SystemExit, match=r"2000 of 100000 rows"):
        assert_on_policy(r, _args())


@pytest.mark.skipif(CORPUS is None, reason="no generation-0 corpus with its init on disk")
def test_a_real_corpus_is_on_policy():
    """The end-to-end claim: pi computed in PYTHON equals mu recorded by JAVA, on real decisions.

    This is the broadest parity test available between the two forward passes -- every decision of
    a generation, against a hand-built fixture's few hundred.
    """
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools.train_rnad import build_net, heads

    ck = GEN0
    matrix = _played_matrix(CORPUS)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c = RnadCorpus(CORPUS, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, dev, c, matrix)
    # *** THE ARCHITECTURE COMES FROM THE CHECKPOINT, NOT FROM build_net's DEFAULTS. ***
    # Building the net at whatever the defaults happen to be breaks the moment they change -- on a
    # shape mismatch, which is the loud version. The quiet
    # version is what net_io warns about: rebuild at the wrong shape, load with strict=False, and
    # evaluate a partly random net. A checkpoint records its own shape; use it.
    payload = torch.load(ck, map_location=dev, weights_only=False)
    net = build_net(c, feed, dev, payload["trunk_depth"], payload["hidden_dim"])
    net.load_state_dict(payload["model_state_dict"])
    net.eval()

    ratios = []
    with torch.no_grad():
        for b in c.iter_batches(np.arange(min(4096, len(c))), 1024, shuffle=False):
            d = b.to_torch(torch, dev)
            mask = d["cand_mask"]
            logits, _ = heads(net, feed, d)
            lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
            taken = lp.gather(1, d["chosen"].unsqueeze(1)).squeeze(1).double().cpu().numpy()
            # *** A FORCED NEAR-ZERO DEVIATION HAS NO MEASURABLE RATIO. *** A curriculum replay (holds, the end-step
            # curriculum) plays an option whatever its probability, so its row records a mu far below what single
            # precision resolves; pi/mu there is rounding, not an actor/trainer split. Those rows are left out.
            ok = b.mu.astype(np.float64) >= 1e-6
            ratios.append(np.exp(taken[ok] - np.log(b.mu.astype(np.float64)[ok])))
    mean_dev = assert_on_policy(np.concatenate(ratios), _args())
    assert mean_dev < 1e-3, "Java and Python disagree on pi(chosen) by %.3g on average" % mean_dev


# ---- the loop's trainer: train_rollout runs the same guard on its base games before its first step.

def _played(n_rows=4000, temp=1.0, seed=0, tmp=None):
    """A corpus-shaped record of decisions an actor played: ragged log-probs of the net that played, and the mu it
    recorded (float32, as Java writes it) for a pick sampled at `temp`. Base games are the even game ids; game 1 and
    combat rows exist to be excluded."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 12, size=n_rows)
    off = np.concatenate([[0], np.cumsum(n)[:-1]])
    logits = rng.normal(scale=2.0, size=int(n.sum()))
    lp = np.empty_like(logits)
    chosen = np.empty(n_rows, np.int64)
    mu = np.empty(n_rows, np.float32)
    for i in range(n_rows):
        x = logits[off[i]:off[i] + n[i]]
        lp[off[i]:off[i] + n[i]] = x - np.logaddexp.reduce(x)
        p = np.exp(x / temp - np.logaddexp.reduce(x / temp))
        chosen[i] = rng.choice(n[i], p=p / p.sum())
        mu[i] = p[chosen[i]]
    c = SimpleNamespace(cand_off=off, n_cand=n, chosen=chosen, mu=mu, game=np.arange(n_rows) % 7,
                        decision_type=(np.arange(n_rows) % 5 == 0).astype(np.int64),
                        by_rule=np.zeros(n_rows, bool), fmt={"decision_types": ["spell", "combat_block"]},
                        dir=tmp if tmp is not None else Path("no-such-corpus"))
    return c, lp.astype(np.float32)


def test_train_rollout_calls_the_shipped_guard_before_its_first_step():
    """The rollout trainer must run THE guard (not a copy), and before the update can move the net."""
    import inspect
    from tools import train_rollout as R
    assert "T.assert_on_policy(" in inspect.getsource(R.onpolicy_guard)
    src = inspect.getsource(R.main)
    assert 0 <= src.index("onpolicy_guard(") < src.index("opt.step()"), "the guard runs after a policy step"
    assert '"is_ratio": [1.0, 1.0, 1.0]' not in src, "the journal's is_ratio is a constant again"


def test_train_rollout_guard_passes_its_own_actor_and_fires_on_a_stale_one():
    from tools import train_rollout as R
    c, lp = _played()
    rows = np.flatnonzero(R.onpolicy_mask(c, np.arange(0, 7, 2)))
    assert len(rows) and not np.isin(c.game[rows], [1, 3, 5]).any() and not (c.decision_type[rows] == 1).any()
    st = R.onpolicy_guard(c, rows, lp, _args())
    assert st["onpolicy_rows"] == len(rows) and st["onpolicy_dev"] < 1e-5
    # a rule's pick, and a forced one below single precision, are out of the guard whatever their mu
    c.by_rule[rows[:50]] = True
    c.mu[rows[50:100]] = 1e-8
    kept = np.flatnonzero(R.onpolicy_mask(c, np.arange(0, 7, 2)))
    assert not np.isin(rows[:100], kept).any() and np.array_equal(kept, rows[100:])
    assert R.onpolicy_guard(c, kept, lp, _args())["onpolicy_dev"] < 1e-5
    # the stale actor: a different net's probabilities on a few percent of the rows the guard reads
    bad = kept[:len(kept) // 20]
    c.mu[bad] = np.minimum(1.0, c.mu[bad] * 1.5)
    with pytest.raises(SystemExit, match="ON-POLICY INVARIANT VIOLATED"):
        R.onpolicy_guard(c, kept, lp, _args())


def test_train_rollout_guard_reads_the_collections_temperature(tmp_path):
    """A sampled collection records mu at softmax(logits / T). The guard takes T from the collection's request.json
    (the loop never passes --actor-temp to train_rollout): read, it passes; ignored, the same rows look off-policy."""
    import json
    from tools import train_rollout as R
    c, lp = _played(temp=0.5, tmp=tmp_path)
    rows = np.flatnonzero(R.onpolicy_mask(c, np.arange(0, 7, 2)))
    with pytest.raises(SystemExit, match="ON-POLICY INVARIANT VIOLATED"):
        R.onpolicy_guard(c, rows, lp, _args())                      # no record: --actor-temp's default, 1
    (tmp_path / "request.json").write_text(json.dumps({"temp": "0.5"}))
    assert R.onpolicy_guard(c, rows, lp, _args())["onpolicy_dev"] < 1e-5
    (tmp_path / "request.json").write_text(json.dumps({"temp": "0.0"}))  # greedy: mu is the untempered softmax
    assert R.actor_temperature(c, _args()) == 1.0


def _rollout_corpus():
    """A rollout corpus on the current layout and candidate width whose PLAYING net is still on disk, chosen by
    property: the checkpoint under its run whose .bin has the sha256 the collection recorded (request.json). (None,
    None) if there is none."""
    import hashlib
    import json
    from mtg_az.candidate_layout import cand_feat_dim
    from mtg_az.layout import LAYOUT_HASH
    for fmt in sorted(Path("data/az").glob("c_*_g[0-9][0-9][0-9]/format.json")):
        d = fmt.parent
        if not (d / "rollouts.tsv").exists() or not (d / "request.json").exists():
            continue
        f = json.loads(fmt.read_text(encoding="utf8"))
        if f.get("layout_hash") != LAYOUT_HASH or f.get("cand_feat_dim") != cand_feat_dim() or not _matrix_matches(f):
            continue
        want = json.loads((d / "request.json").read_text(encoding="utf8")).get("weights_sha256")
        run, gen = d.name[2:-5], int(d.name[-3:])
        for stem in (["gen%03d" % (gen - 1)] if gen > 0 else []) + ["gen000_init"]:
            b = Path("checkpoints") / run / (stem + ".bin")
            if want and b.exists() and b.with_suffix(".pt").exists() \
                    and hashlib.sha256(b.read_bytes()).hexdigest() == want:
                return d, b.with_suffix(".pt")
    return None, None


ROLL_CORPUS, ROLL_INIT = _rollout_corpus()


@pytest.mark.skipif(ROLL_CORPUS is None, reason="no rollout corpus on the current layout with its playing net on disk")
def test_a_real_rollout_corpus_passes_train_rollouts_guard():
    """End to end on real decisions, through train_rollout's own selection and guard: the playing net's pi over a
    bounded sample of the base games' policy picks equals the mu the Java actor recorded."""
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools import train_rnad as T
    from tools import train_rollout as R

    c = RnadCorpus(ROLL_CORPUS, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, "cpu", c, _played_matrix(ROLL_CORPUS))
    payload = torch.load(ROLL_INIT, map_location="cpu", weights_only=False)
    net = T.build_net(c, feed, "cpu", payload["trunk_depth"], payload["hidden_dim"])
    net.load_state_dict(payload["model_state_dict"])
    net.eval()
    # a corpus whose replays stop at their label horizon is only readable at that horizon (no outcome past it)
    import json
    trunc = int(json.loads((ROLL_CORPUS / "request.json").read_text(encoding="utf8")).get("rolltrunc", 0) or 0)
    base = R.load_deviations(c, ROLL_CORPUS / "rollouts.tsv", horizon=trunc, tail_v=True)["base_games"]
    ok = np.flatnonzero(R.onpolicy_mask(c, base))
    rows = np.sort(np.random.default_rng(0).choice(ok, min(2000, len(ok)), replace=False))
    lp = T.anchor_log_probs(net, c, feed, rows, 256, "cpu")
    st = R.onpolicy_guard(c, rows, lp, _args(), source="test")
    assert st["onpolicy_rows"] == len(rows) and st["onpolicy_dev"] < 1e-3
