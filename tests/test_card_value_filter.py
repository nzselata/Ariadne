"""The per-card value filter: estimates move in proportion to evidence, publication catches up without a
dead band, and the residual column's scale can be pinned."""
import math
import random

import numpy as np

from tools.card_value_filter import kalman_step, publish_step, q_for_half_life, split_half_c


def test_no_drift_is_the_precision_weighted_mean():
    # With q = 0 the filter is the prior plus every measurement, each weighted by 1/variance.
    m, v = 0.0, 0.03 ** 2
    xs = [(0.05, 1e-3), (0.02, 4e-4), (-0.01, 2e-3)]
    for x, r in xs:
        m, v = kalman_step(m, v, 0.0, x, r)
    w = [1 / 0.03 ** 2] + [1 / r for _, r in xs]
    want = (0.0 * w[0] + sum(x / r for x, r in xs)) / sum(w)
    assert math.isclose(m, want, rel_tol=1e-9)
    assert math.isclose(v, 1 / sum(w), rel_tol=1e-9)


def test_an_undrawn_card_only_drifts():
    m, v = kalman_step(0.02, 1e-4, 3e-6, None, None)
    assert m == 0.02 and math.isclose(v, 1e-4 + 3e-6)


def test_half_life_is_what_q_promises():
    # A card drawn n_typ times a generation, its true value stepping from 0 to 0.1, should close half the gap
    # in about `half_life` generations once the filter is in steady state.
    c, n, h = 0.35, 300.0, 9.0
    q = q_for_half_life(c, n, h)
    r = c * c / n
    m, v = 0.0, 1e-2
    for _ in range(400):                       # reach steady-state variance on the old level
        m, v = kalman_step(m, v, q, 0.0, r)
    gens = 0
    while m < 0.05:
        m, v = kalman_step(m, v, q, 0.1, r)     # noiseless measurements of the new level
        gens += 1
    assert abs(gens - h) <= 1


def test_rare_cards_are_slower_per_generation_but_still_move():
    c, h = 0.35, 9.0
    q = q_for_half_life(c, 300.0, h)
    def gens_to_half(n):
        r = c * c / n
        m, v = 0.0, 1e-2
        for _ in range(400):
            m, v = kalman_step(m, v, q, 0.0, r)
        k = 0
        while m < 0.05 and k < 500:
            m, v = kalman_step(m, v, q, 0.1, r)
            k += 1
        return k
    assert gens_to_half(40) > gens_to_half(300)
    assert gens_to_half(40) < 500


def test_publish_catches_up_without_a_dead_band():
    assert publish_step(0.0, 0.004, 0.005, 0.25, 0.0005) == 0.004       # within one SE: exactly the estimate
    p = publish_step(0.0, 0.10, 0.01, 0.25, 0.0005)
    assert math.isclose(p, 0.025)                                          # a quarter of the gap
    assert publish_step(0.0, 0.0105, 0.01, 0.25, 0.005) == 0.005           # the minimum step
    assert publish_step(0.0, -0.0102, 0.01, 0.25, 0.05) == -0.0102         # never past the estimate
    p = 0.0
    for _ in range(40):                                                    # and it arrives
        p = publish_step(p, 0.10, 0.01, 0.25, 0.0005)
    assert p == 0.10


def test_split_half_recovers_the_noise_scale():
    rng = random.Random(0)
    c = 0.35
    a, b = {}, {}
    for i in range(800):
        truth = rng.gauss(0.0, 0.02)
        n = rng.randint(80, 600)
        a[f"c{i}"] = (n, n * (truth + rng.gauss(0.0, c / math.sqrt(n))))
        b[f"c{i}"] = (n, n * (truth + rng.gauss(0.0, c / math.sqrt(n))))
    est = split_half_c(a, b)
    assert est is not None and abs(est - c) < 0.04


def test_pinned_residual_scale_is_used(tmp_path):
    from tools.export_card_matrix import append_residual
    res = tmp_path / "card_residual.tsv"
    res.write_text("card\tresidual\traw_residual\tgames\thas_support\nA\t0.02\t0.02\t1\t1\nB\t-0.04\t-0.04\t1\t1\n")
    arr = np.zeros((3, 2), dtype=np.float32)
    n2i = {"a": 0, "b": 1, "c": 2}
    _, _, _, free_scale = append_residual(arr, n2i, res)
    (tmp_path / "card_residual.tsv.scale").write_text("0.01")
    out, _, _, scale = append_residual(arr, n2i, res)
    assert scale == 0.01 and free_scale != 0.01
    assert np.allclose(out[:, -1], [2.0, -4.0, 0.0])
