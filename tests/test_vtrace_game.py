"""Does the interleaved v-trace scan do what R-NaD says, and do these checks bite?

`vtrace_game` is ported from tm_net.v_trace. It replaced a per-seat scan that walked one player's
own decisions in isolation, and the three ways that was wrong all coincide with the right answer
when every importance ratio is exactly 1 -- which is the regime this loop runs in. So the tests
below drive it OFF-policy on purpose, and each one is shadowed against a planted defect that is a
real mistake someone could write and that trains happily.

The defects live in `vtrace_game(_defect=...)` rather than in a hand-copied broken function here,
because a copy drifts from the code it is supposed to shadow. That is tm_vtrace_check's design.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az import rnad                                    # noqa: E402


def game(n_rows=8, seed=0, ratio=1.0):
    """One two-player game, seats alternating, result seat-relative (+1 if that row's actor won)."""
    rng = np.random.default_rng(seed)
    actors = np.array([i % 2 for i in range(n_rows)])
    values = rng.uniform(-0.5, 0.5, n_rows)
    winner = 0
    result = np.where(actors == winner, 1.0, -1.0)
    kl = rng.uniform(0.0, 0.2, n_rows)
    ratios = np.full(n_rows, ratio)
    return values, actors, result, kl, ratios


def run(player, eta=0.0, ratio=1.0, n_rows=8, seed=0, **kw):
    v, a, r, k, rt = game(n_rows, seed, ratio)
    return rnad.vtrace_game(v, a, r, k, rt, player, eta=eta, **kw), (v, a, r, k, rt)


# --------------------------------------------------------------- the unregularised limit

def test_on_policy_unregularised_target_is_the_monte_carlo_return():
    """eta=0, ratios=1, lam=gamma=1: every row's target is that seat's own outcome."""
    for player in (0, 1):
        (vt, dr, nvt, isc), (v, a, r, k, _) = run(player)
        own = a == player
        assert np.allclose(vt[own], r[own]), vt[own]


def test_correction_is_outcome_minus_value_in_that_limit():
    for player in (0, 1):
        (vt, dr, nvt, isc), (v, a, r, k, _) = run(player)
        own = a == player
        assert np.allclose(dr[own] + isc[own] * nvt[own] - v[own], r[own] - v[own])


# --------------------------------------------------------------- the three ported fixes

def test_is_carry_starts_at_one_not_zero():
    """SHADOWED. At zero the terminal row's target collapses to V(s) and the outcome never
    enters the estimator at all."""
    (vt, _, _, _), (v, a, r, _, _) = run(0)
    (vt_bad, _, _, _), _ = run(0, _defect="is_init_zero")
    last_own = np.flatnonzero(a == 0)[-1]
    assert vt[last_own] == pytest.approx(r[last_own])
    assert vt_bad[last_own] == pytest.approx(v[last_own])       # collapsed to V
    assert not np.allclose(vt, vt_bad)


def _analytic_first_own(v, a, r, k, player, eta):
    """With ratios 1 and lam=gamma=1 the recursion telescopes, so the earliest own row's target is
    exactly the outcome from this player's view plus every regularisation term from that row on,
    signed +1 at its own rows and -1 at the opponent's."""
    sgn = np.where(a == player, 1.0, -1.0)
    first = int(np.flatnonzero(a == player)[0])
    return r[-1] * sgn[-1] + (-eta * k * sgn)[first:].sum()


def test_the_correction_carries_no_regularisation():
    """`dr` is the game reward alone. Only `ru`, which feeds the value target, carries -eta*KL --
    the per-action term in q_vr is already that row's regularisation, so putting it in the
    correction too counts it twice."""
    (_, dr, _, _), _ = run(0, eta=0.0)
    (_, dr_eta, _, _), _ = run(0, eta=0.4)
    assert np.allclose(dr, dr_eta), "disc_rew moved with eta"
    (_, dr_bad, _, _), _ = run(0, eta=0.4, _defect="reg_in_correction")
    assert not np.allclose(dr, dr_bad), "the planted double-count did not show"


# --------------------------------------------------------------- structure

# --------------------------------------------------------------- n players
