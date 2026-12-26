"""The play input's depth model (tools/card_play_rates: PoolDepth, fit_depth_theta, write_play_depth; read by
DraftPlayRate): the fit recovers the weight that generated the pairs, a pool's depth counts its open slots and its weak
spells as the filler, a colourless spell in every pair and a land in none, and the file holds plain numbers. Each one
wrong gives the drafter a plausible, wrong play input and no error."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import DECK_SPELLS, PAIRS, PoolDepth, fit_depth_theta, write_play_depth  # noqa: E402


def test_the_fit_recovers_the_weight_that_chose_the_pairs():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(6000, len(PAIRS))) * 0.2
    for true in (3.0, 12.0):
        u = true * S
        p = np.exp(u - u.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        y = np.array([rng.choice(len(PAIRS), p=row) for row in p])
        assert abs(fit_depth_theta(S, y) - true) < 0.1 * true


def _depth():
    names = ["Bake into a Pie", "Quick-Draw Katana", "Evolving Wilds", "Luminous Rebuke", "Fleeting Flight"]
    table = {"bake into a pie": 0.10, "quick-draw katana": 0.05, "luminous rebuke": 0.08, "fleeting flight": -0.30}
    return names, PoolDepth(names, table)


def test_depth_counts_open_slots_and_weak_spells_as_the_filler():
    names, dp = _depth()
    assert dp.spell.tolist() == [True, True, False, True, True], "a land counts as a spell, or a spell as a land"
    pair = {pr: j for j, pr in enumerate(PAIRS)}
    W, B = 0, 2
    S = dp.strength(np.array([[0, 1, 2, 3, 4]]))[0]
    f = dp.filler
    # WB holds Bake (B), Katana (colourless), Rebuke (W) and Flight (W, below the filler: counts as the filler)
    assert np.isclose(S[pair[(W, B)]], 0.10 + 0.05 + 0.08 + f + f * (DECK_SPELLS - 4))
    # a pair with none of the colours still holds the colourless Katana; the land is in no pair
    assert np.isclose(S[pair[(3, 4)]], 0.05 + f * (DECK_SPELLS - 1))
    # a short pool (fewer columns than a deck) fills the rest with the filler too
    assert np.isclose(dp.strength(np.array([[1]]))[0][pair[(3, 4)]], 0.05 + f * (DECK_SPELLS - 1))


def test_the_file_holds_plain_numbers_the_java_side_parses(tmp_path):
    _, dp = _depth()
    write_play_depth(tmp_path / "play_depth.tsv", dp, np.array([np.float64(13.5), np.float64(11.0)]))
    rows = [ln.split("\t") for ln in (tmp_path / "play_depth.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    for r in rows:
        assert r[0] in ("filler", "theta", "card")
        float(r[2])
        if r[0] == "theta":
            int(r[1])
        if r[0] == "card":
            assert 0 <= int(r[3]) < 32
    assert [r[1] for r in rows if r[0] == "theta"] == ["0", "1"]
    assert {r[1] for r in rows if r[0] == "card"} == {"Bake into a Pie", "Quick-Draw Katana", "Luminous Rebuke",
                                                      "Fleeting Flight"}
    src = (ROOT / "forge-bridge/src/forge/azbridge/DraftPlayRate.java").read_text(encoding="utf-8")
    for kind in ("filler", "theta", "card", "kind"):
        assert f'case "{kind}"' in src, f"DraftPlayRate reads no {kind} rows"
