"""tools/card_values: the paired-swap and draw evidence recover known card values, with honest uncertainty."""
import math
from collections import Counter

import numpy as np

from tools import card_values as CV


def _pairs(true: dict, deck: list, pool: list, n: int, rng, identity="i0", seen_p=0.7, swaps=1):
    """Paired deals of a base deck against variants with `swaps` random playset swaps each; a seen swap moves the
    variant's win probability by v(in) - v(out); an unseen one changes nothing (the games are identical)."""
    rows = []
    for _ in range(n):
        outs = rng.choice(deck, swaps, replace=False)
        ins = rng.choice([c for c in pool if c not in deck], swaps, replace=False)
        seen = rng.random(swaps) < seen_p
        d = sum(true[i] - true[o] for o, i, s in zip(outs, ins, seen) if s)
        u = rng.random()
        rows.append({"identity": identity, "base_won": int(u < 0.5), "variant_won": int(u < 0.5 + d), "age": 0,
                     "swaps": [(o, i, bool(s)) for o, i, s in zip(outs, ins, seen)]})
    return rows


def test_pairs_recover_differences_with_honest_sd():
    rng = np.random.default_rng(1)
    pool = [f"c{k}" for k in range(30)]
    true = {c: rng.normal(0, 0.06) for c in pool}
    deck = pool[:15]
    rows = _pairs(true, deck, pool, 6000, rng, swaps=2)
    t = CV.fit(CV.pair_observations(rows), {"i0": "WU"})
    cen = t.centred(samples=300)
    keys = [k for k in cen if cen[k][1] < 0.03 ** 2]
    assert len(keys) >= 20
    tv = np.array([true[c] for _, c in keys])
    tv = tv - tv.mean()
    est = np.array([cen[k][0] for k in keys])
    est = est - est.mean()
    z = (est - tv) / np.sqrt([cen[k][1] for k in keys])
    assert np.corrcoef(est, tv)[0, 1] > 0.9
    assert np.abs(z).max() < 4.5
    # the uncertainty is honest: z-scores spread about 1 (not inflated by counting evidence twice, not overconfident)
    assert 0.6 < z.std() < 1.5


def test_draw_is_joint_differences_tighter_than_marginals():
    rng = np.random.default_rng(2)
    pool = [f"c{k}" for k in range(20)]
    true = {c: rng.normal(0, 0.05) for c in pool}
    rows = _pairs(true, pool[:10], pool, 3000, rng)
    t = CV.fit(CV.pair_observations(rows), {"i0": "B"})
    r2 = np.random.default_rng(3)
    a, b = ("i0", pool[0]), ("i0", pool[12])
    ds = [t.draw(r2, [a, b]) for _ in range(400)]
    va, vb = np.var([d[a] for d in ds]), np.var([d[b] for d in ds])
    vd = np.var([d[a] - d[b] for d in ds])
    assert vd < va + vb            # positively correlated draws: their difference is better known than either


def test_pooling_carries_a_card_to_an_identity_that_never_saw_it():
    rng = np.random.default_rng(4)
    pool = [f"c{k}" for k in range(24)]
    true = {c: rng.normal(0, 0.06) for c in pool}
    rows = _pairs(true, pool[:12], pool, 5000, rng, identity="a")
    t = CV.fit(CV.pair_observations(rows), {"a": "WB", "b": "WB"})
    rng2 = np.random.default_rng(5)
    keys = [("b", c) for c in pool]
    draws = [t.draw(rng2, keys) for _ in range(300)]
    est = np.array([np.mean([d[k] for d in draws]) for k in keys])
    tv = np.array([true[c] for c in pool])
    assert np.corrcoef(est, tv)[0, 1] > 0.7


def test_draw_contrasts_cancel_a_bias_shared_by_equal_copy_cards():
    """A whole-game draw contrast carries a bias every card with the same copies shares (game length); centring within
    copy count removes it, so the fit recovers the cards' relative values."""
    rng = np.random.default_rng(6)
    cards = [f"c{k}" for k in range(15)]
    true = {c: rng.normal(0, 0.05) for c in cards}
    decks = {}
    games = []
    for d in range(60):
        deck = list(rng.choice(cards, 10, replace=False))
        decks[f"d{d}"] = Counter({c: 4 for c in deck})
        for _ in range(300):
            long_game = rng.random() < 0.5
            drawn = {c for c in deck if rng.random() < (0.8 if long_game else 0.5)}
            p = 0.3 + (0.15 if long_game else 0.0) + sum(true[c] for c in drawn) / 2
            games.append({"deck": f"d{d}", "won": int(rng.random() < p), "drawn": drawn, "age": 0})
    obs = CV.draw_observations(games, decks, {d: "i0" for d in decks}, set())
    t = CV.fit(obs, {"i0": "R"})
    cen = t.centred(samples=300)
    keys = sorted(cen)
    est = np.array([cen[k][0] for k in keys])
    tv = np.array([true[c] for _, c in keys])
    assert np.corrcoef(est, tv)[0, 1] > 0.8


def test_drift_is_measured_between_disjoint_tables():
    """Values that moved by sd 0.05 between two independently measured tables read as q ~ 0.0025; tables that share
    their evidence must not be passed (their noise is not independent), and identical truths read as ~0."""
    rng = np.random.default_rng(5)
    keys = [("i", f"c{j}") for j in range(400)]
    truth0 = {k: rng.normal(0, 0.05) for k in keys}
    truth1 = {k: truth0[k] + rng.normal(0, 0.05) for k in keys}
    noisy = lambda t, s: {k: (v + rng.normal(0, s), s * s) for k, v in t.items()}
    q = CV.measure_drift(noisy(truth0, 0.02), noisy(truth1, 0.03), gap=1.0)
    assert 0.0015 < q < 0.0035, q
    assert CV.measure_drift(noisy(truth0, 0.02), noisy(truth0, 0.03), gap=1.0) < 0.0006
    assert abs(CV.measure_drift(noisy(truth0, 0.02), noisy(truth1, 0.03), gap=2.0) - q / 2) < 0.0008


def test_block_solver_and_batched_draws_match_the_plain_sparse_solve():
    """The block-arrowhead solve and the batched draws give what a general sparse solve and successive single draws give:
    same solution, same draws for the same seed (the draws' random numbers are taken in the same order)."""
    from scipy.sparse.linalg import splu
    rng = np.random.default_rng(11)
    pool = [f"c{j}" for j in range(40)]
    obs = []
    for ident, s in (("WB.0", "WB"), ("WB.1", "WB"), ("R.0", "R"), ("UG.0", "UG")):
        for _ in range(300):
            a, b = rng.choice(pool, 2, replace=False)
            obs.append(CV.Obs(ident, {a: 1.0, b: -1.0}, float(rng.normal(0, 0.5)), 0.25, int(rng.integers(0, 3)), "pair"))
    colour_of = {"WB.0": "WB", "WB.1": "WB", "R.0": "R", "UG.0": "UG"}
    w = np.array([1.0 / (o.var + 0.001 * o.age) for o in obs])
    T = CV.Table(obs, colour_of, (0.04, 0.03, 0.02), w)
    from scipy import sparse
    A = (T.XtW @ T.X + sparse.diags(1.0 / T.prior_var)).tocsc()
    ref = splu(A)
    b = rng.normal(size=(len(T.prior_var), 3))
    assert np.allclose(T.lu.solve(b), ref.solve(b), atol=1e-10)
    assert np.allclose(T.mean_x, ref.solve(T.XtW @ T.y), atol=1e-10)
    keys = [(i, c) for i in colour_of for c in pool] + [("WB.0", "unseen")]
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    batched = T.draw_many(r1, 4, keys)
    for d in batched:                                    # the reference: one draw at a time, as before
        ys = T.y + r2.standard_normal(len(T.y)) / np.sqrt(T.w)
        m0 = r2.standard_normal(len(T.prior_var)) * np.sqrt(T.prior_var)
        x = ref.solve(T.XtW @ ys + m0 / T.prior_var)
        single = {(i, c): T._value(x, i, c, r2) for i, c in keys}
        assert max(abs(d[k] - single[k]) for k in keys) < 1e-9
    assert r1.standard_normal() == r2.standard_normal()     # both left the stream at the same place


def test_offsets_carry_the_net_and_the_levels_fit_what_it_leaves():
    """With offsets equal to the true values, the residual levels find nothing left (values = offsets within noise);
    every value, an unmeasured card's included, carries its offset; draws too."""
    rng = np.random.default_rng(21)
    pool = [f"c{j}" for j in range(80)]
    true = {c: float(rng.normal(0, 0.05)) for c in pool}
    deck = pool[:20]
    obs = CV.pair_observations(_pairs(true, deck, pool[:60], 6000, rng))
    off = {("i0", c): true[c] for c in pool}
    t = CV.fit(obs, {"i0": "s"}, 0.0, offset=off)
    m = t.means([("i0", c) for c in pool])
    resid = np.array([m[("i0", c)] - true[c] for c in pool])
    assert np.abs(resid - resid.mean()).max() < 0.03
    assert abs(m[("i0", "c79")] - true["c79"]) < 1e-9          # never measured: exactly its offset
    d = t.draw(np.random.default_rng(0), [("i0", "c79")])
    assert abs(d[("i0", "c79")] - true["c79"]) < 4 * math.sqrt(sum(x * x for x in t.taus))
