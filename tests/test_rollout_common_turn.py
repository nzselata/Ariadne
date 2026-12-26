"""Does the rollout label compare both legs at the SAME turn when a game ends inside the window?

Reading each leg at its own last decision scored "died next turn" and "died three turns later" alike (both readings sit
about a turn before each leg's end), so a deviation that only bought survival trained nothing. The pair must instead be
read at the first turn after the earlier game ended, where the finished leg is worth its outcome.
"""
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, ".")
from tools.train_rollout import _ValueAt      # noqa: E402

SEAT = 0


def _corpus(games):
    """games: {game id: [(turn, seat, V), ...]} -> the corpus fields _ValueAt reads, plus the value column."""
    g, s, t, v = [], [], [], []
    for gid, rows in games.items():
        for turn, seat, val in rows:
            g.append(gid); s.append(seat); t.append(turn); v.append(val)
    g, s, t = np.array(g), np.array(s), np.array(t)
    blocks = [np.flatnonzero(g == gid) for gid in games]
    return SimpleNamespace(game=g, seat=s, turn=t, game_blocks=blocks), np.array(v, dtype=np.float64)


def _label(games, ga, gb, wa, wb, horizon_turn, tail_v=True):
    c, v = _corpus(games)
    vat = _ValueAt(c, values=v, tail_v=tail_v)
    tail = (1.0 if wa == SEAT else -1.0) == (1.0 if wb == SEAT else -1.0)
    va, vb, _ = vat.pair(ga, gb, SEAT, horizon_turn, wa, wb, tail=tail)
    return va - vb


def test_losing_later_beats_losing_sooner():
    # base (game 2) dies on turn 3; the replay (game 1) lives to turn 6 and loses too. The window ends at turn 10.
    games = {1: [(1, 0, -0.5), (3, 0, -0.6), (4, 0, -0.7), (6, 0, -0.9)],
             2: [(1, 0, -0.5), (3, 0, -0.9)]}
    # read at turn 4: the base is over (-1), the replay's V there is -0.7
    assert np.isclose(_label(games, 1, 2, wa=1, wb=1, horizon_turn=10), -0.7 - -1.0)


def test_winning_sooner_beats_winning_later():
    games = {1: [(1, 0, 0.5), (2, 0, 0.9)],
             2: [(1, 0, 0.5), (3, 0, 0.6), (5, 0, 0.95)]}
    assert _label(games, 1, 2, wa=0, wb=0, horizon_turn=10) > 0


def test_same_turn_endings_compare_nothing():
    games = {1: [(1, 0, -0.4), (3, 0, -0.8)], 2: [(1, 0, -0.6), (3, 0, -0.95)]}
    assert _label(games, 1, 2, wa=1, wb=1, horizon_turn=10) == 0.0


def test_a_flipped_game_keeps_its_outcome():
    # the replay won on turn 3, the base lost on turn 4: no common turn, the true +2 stands
    games = {1: [(1, 0, 0.1), (3, 0, 0.9)], 2: [(1, 0, 0.1), (4, 0, -0.9)]}
    assert _label(games, 1, 2, wa=0, wb=1, horizon_turn=10) == 2.0


def test_both_alive_at_the_horizon_read_the_horizon():
    games = {1: [(1, 0, 0.0), (10, 0, 0.3), (12, 0, 0.5)], 2: [(1, 0, 0.0), (11, 0, -0.2), (14, 0, -0.4)]}
    assert np.isclose(_label(games, 1, 2, wa=1, wb=1, horizon_turn=10), 0.3 - -0.2)
