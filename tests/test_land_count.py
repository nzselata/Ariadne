"""tools/land_count: reweighting an identity's games by how likely their shuffles are with a land more or fewer moves
the build toward the count that wins, never on noise and never without games."""
import math

import numpy as np

from tools import land_count as LC


_W = np.array([1 << p for p in range(LC.DECK)], dtype=np.uint64)


def _shuffles(L: int, n: int, rng, masks: bool = True):
    """n games' real shuffles of a 60-card deck with L lands, all at once: a pilot that sends back 7s with 0-1 or 6-7
    lands (twice at most). Per game the mask of each shuffle (bit p: a land at position p), the mulligans, and the kept
    shuffle's land positions."""
    out = [[] for _ in range(n)] if masks else None
    m = np.zeros(n, dtype=int)
    kept = np.zeros((n, LC.DECK), dtype=bool)
    idx = np.arange(n)
    for attempt in range(3):
        isl = rng.permuted(np.tile(np.arange(LC.DECK), (idx.size, 1)), axis=1) < L
        if masks:
            for g, mk in zip(idx.tolist(), (isl.astype(np.uint64) * _W).sum(1).tolist()):
                out[g].append(int(mk))
        k7 = isl[:, :7].sum(1)
        redo = (attempt < 2) & ((k7 <= 1) | (k7 >= 6))
        kept[idx[~redo]] = isl[~redo]
        m[idx[redo]] += 1
        idx = idx[redo]
        if idx.size == 0:
            break
    return out, m, kept


def _outcomes(m, kept, rng, best: int):
    """The result depends only on what the game saw: it peaks when the drawn part of the kept library holds what a
    `best`-land deck averages, less a cost per mulligan."""
    n = len(m)
    reach = rng.integers(11, 20, n)
    lands = np.cumsum(kept, axis=1)[np.arange(n), reach - 1]
    p = 0.55 - 0.03 * (lands - reach * best / 60) ** 2 - 0.04 * m
    return reach, rng.random(n) < p


def _games(L: int, n: int, rng, best: int = 24, deck: str = "d") -> list:
    masks, m, kept = _shuffles(L, n, rng)
    reach, won = _outcomes(m, kept, rng, best)
    return [LC.Game(deck, float(won[i]), int(m[i]), masks[i], int(reach[i]), lands=L) for i in range(n)]


def _truth(L: int, rng, n: int = 40000) -> float:
    _, m, kept = _shuffles(L, n, rng, masks=False)
    return float(np.mean(_outcomes(m, kept, rng, 24)[1]))


def test_reweighting_predicts_the_win_rate_one_land_away():
    """The games dealt at 20 lands, reweighted to 21, predict what 21-land games actually win, within the estimate's se."""
    rng = np.random.default_rng(1)
    games = _games(20, 6000, rng)
    d, se = LC.gain(games, 20, +1)
    true_d = _truth(21, rng) - _truth(20, rng)
    assert abs(d - true_d) < 3 * se + 0.004, (d, se, true_d)


def test_moves_toward_the_count_that_wins():
    rng = np.random.default_rng(2)
    assert LC.decide(_games(18, 4000, rng), 18, 0, rng)[0] == 19
    assert LC.decide(_games(30, 4000, rng), 30, 0, rng)[0] == 29


def test_never_moves_without_games_or_on_noise():
    rng = np.random.default_rng(3)
    nb, vs, info = LC.decide([], 23, 4, rng)
    assert nb == 23 and vs == [23] * 4 and info["games"] == 0
    # at the best count, with few games, the build stays: neither side's gain beats its se
    stays = [LC.decide(_games(24, 150, rng), 24, 0, rng)[0] == 24 for _ in range(10)]
    assert sum(stays) >= 7


def test_games_of_different_land_counts_pool():
    """Games of the build (20 lands) and of a variant (21) are each reweighted from their own deck."""
    rng = np.random.default_rng(4)
    games = _games(20, 3000, rng) + _games(21, 3000, rng)
    d, se = LC.gain(games, 20, +1)
    assert d > 0 and d > se


def test_variants_draw_their_step():
    rng = np.random.default_rng(5)
    nb, vs, _ = LC.decide(_games(18, 3000, rng), 18, 20, rng)
    assert len(vs) == 20 and all(abs(v - 18) <= 1 for v in vs)
    assert np.mean([v == 19 for v in vs]) > 0.5


def test_parse_reads_the_shuffle_record():
    row = {"deck": "x", "won": "1", "mulligans": "1", "shuffles": "60:ff,60:1f", "drawn_t": "a@0|b@0|c@0|d@0|e@0|f@0|g@1"}
    g = LC.parse(row)
    assert g.masks == [0xFF, 0x1F] and g.mulligans == 1 and g.reach == 8 and g.won == 1.0
    assert LC.seen(g) == [(7, 7), (8, 5)]
    assert LC.parse({"deck": "x", "won": "1", "drawn_t": "a@0"}) is None


def test_pattern_probability_is_the_closed_form():
    # 2 lands in 3 given positions of a 60-card, 24-land deck: C(57, 22) / C(60, 24)
    assert math.isclose(math.exp(LC.log_p(24, 3, 2)), math.comb(57, 22) / math.comb(60, 24))
    assert LC.log_p(1, 3, 2) == -math.inf
