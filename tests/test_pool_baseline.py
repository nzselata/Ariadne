"""Does the builder's pool baseline keep its rewards centred within the pod, and do the pool score files round-trip?"""
import numpy as np

from tools.pool_strength import load_scores, write_scores
from tools.train_draft_rnad import pool_baselined


def test_baselined_rewards_sum_to_zero_per_pod_and_subtract_the_centred_prediction():
    rng = np.random.default_rng(0)
    pods = np.repeat(np.arange(4), 8)
    r = rng.normal(size=32)
    for q in range(4):
        r[pods == q] -= r[pods == q].mean()
    pred = rng.normal(size=32) + 5.0                       # an uncentred prediction: its pod constant must not matter
    out = pool_baselined(r, pods, pred)
    for q in range(4):
        m = pods == q
        assert abs(out[m].sum()) < 1e-12
        np.testing.assert_allclose(out[m], r[m] - (pred[m] - pred[m].mean()), atol=1e-12)


def test_a_pool_that_predicts_its_result_exactly_is_credited_zero():
    pods = np.zeros(8, dtype=int)
    r = np.linspace(-0.2, 0.2, 8)
    np.testing.assert_allclose(pool_baselined(r, pods, r + 0.3), 0.0, atol=1e-12)


class _Cards:
    """A two-set universe: slots 0..2 are cards, slot 3 a basic land."""
    names = {"M10": ["Alpha", "Beta", "Gamma", "Forest"], "M11": ["Delta", "Epsilon", "Zeta", "Forest"]}

    def universe(self, work, st):
        return (0 if st == "M10" else 3), 3

    def index(self, work, st):
        return {n: i for i, n in enumerate(self.names[st])}


def test_score_file_round_trip(tmp_path):
    rows = [("M10", 0, 0, 0.75, 14, {"Alpha": 2, "Beta": 1, "Forest": 1}),
            ("M10", 0, 1, 0.25, 14, {"Gamma": 3, "Unknown Card": 1}),
            ("M11", 5, 0, 0.60, "", {"Delta": 1, "Zeta": 2}),
            ("M11", 5, 1, 0.40, "", {"Epsilon": 4})]
    p = tmp_path / "g007.tsv"
    assert write_scores(rows, p) == 4
    assert not p.with_suffix(".tsv.tmp").exists()
    seats = load_scores([p], _Cards(), tmp_path, "run", lambda f: 0.5)
    np.testing.assert_allclose([s["y"] for s in seats], [0.25, -0.25, 0.1, -0.1], atol=1e-9)
    assert all(s["w"] == 0.5 and s["gen"] == "g007" for s in seats)
    # the basic is not a pool card; an unknown name is dropped; M11's rows sit after M10's in the shared table
    assert seats[0]["rows"].tolist() == [0, 1] and seats[0]["cnt"].tolist() == [2.0, 1.0]
    assert seats[1]["rows"].tolist() == [2]
    assert seats[2]["rows"].tolist() == [3, 5] and seats[2]["cnt"].tolist() == [1.0, 2.0]
