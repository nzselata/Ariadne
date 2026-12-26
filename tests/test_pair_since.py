"""The pair fit's per-card generation cut (pair_drawn_value since): a pair holding a cut card is fitted on exactly the
games from its cut on, and every other pair is fitted as without the cut. A silent failure here keeps a re-modelled
card's old games in its pairs, or moves pairs the cut never named."""
import numpy as np
import pytest

from tools.pair_drawn_value import fit_pairs, read_since, row_gens

VOCAB = ["zz alpha", "zz beta", "zz gamma", "zz delta"]


def synth(seed=0):
    rng = np.random.default_rng(seed)
    decks, games = 60, 40
    g = np.repeat(np.arange(decks), games)
    gen = np.where(g < decks // 2, 10, 20)[np.arange(len(g))]
    chunk = np.array([f"g{x:03d}_s{d % 2}" for x, d in zip(gen, g)])
    D = rng.random((len(g), len(VOCAB))) < 0.4
    bonus = np.where(gen >= 20, 30.0, -30.0)                # alpha x beta flips sign at the cut
    p = 0.5 + 0.05 * D[:, 2] + (bonus / 100) * (D[:, 0] & D[:, 1])
    y = (rng.random(len(g)) < np.clip(p, 0, 1)).astype(float) * 100
    play = (rng.random(len(g)) < 0.5).astype(float)
    G = np.ones((decks, len(VOCAB)), bool)
    return D, y, play, g, chunk, G, gen


def fit(D, y, play, g, chunk, G, since=None):
    res = fit_pairs(VOCAB, D, y, play, g, chunk, G, 0, 0, lambda *a: None, since=since)
    return {(r[0], r[1]): r for r in res}


def test_cut_pair_is_fitted_on_its_new_games_only_and_others_unchanged():
    D, y, play, g, chunk, G, gen = synth()
    base = fit(D, y, play, g, chunk, G)
    cut = fit(D, y, play, g, chunk, G, since=(gen, {0: 20}))
    m = gen >= 20
    _, gi = np.unique(g[m], return_inverse=True)
    sub = fit(D[m], y[m], play[m], gi, chunk[m], G[:len(np.unique(g[m]))])
    for ij in [(0, 1), (0, 2), (0, 3)]:                    # every pair holding the cut card
        assert cut[ij][2] == sub[ij][2] == 30                  # decks counted from the cut on
        assert cut[ij][3] == sub[ij][3]                        # games
        assert cut[ij][4] == pytest.approx(sub[ij][4], abs=1e-9)
        assert cut[ij][5] == pytest.approx(sub[ij][5], abs=1e-9)
    for ij in [(1, 2), (1, 3), (2, 3)]:                    # pairs without it: the uncut fit, bit for bit
        assert cut[ij] == base[ij]
    # the planted flip is what the cut recovers: positive after the cut, while all games pool it toward zero
    assert cut[(0, 1)][4] > base[(0, 1)][4] + 10


def test_later_cut_wins_for_a_pair_of_two_cut_cards():
    D, y, play, g, chunk, G, gen = synth(1)
    a = fit(D, y, play, g, chunk, G, since=(gen, {0: 20, 1: 5}))
    b = fit(D, y, play, g, chunk, G, since=(gen, {0: 20}))
    assert a[(0, 1)][2:6] == b[(0, 1)][2:6]


def test_since_file_and_row_generations(tmp_path):
    f = tmp_path / "since.tsv"
    f.write_text("card\tgen\twhy\nSkyship Buccaneer\t34\traid\n", encoding="utf-8")
    assert read_since(f) == {"skyship buccaneer": 34}
    assert read_since(tmp_path / "absent.tsv") == {}
    for name, turns in (("g034_s0.npz", [3, 9, 12]), ("drawn_k00.npz", [12, 1])):
        np.savez(tmp_path / name, turns=np.array(turns))
    rg = row_gens([str(tmp_path / "g034_s0.npz"), str(tmp_path / "drawn_k00.npz")], 6)
    assert rg.tolist() == [34, 34, -1]
