"""Is the paired score computed the way the design demands, and identically in both places that compute it?

The loop's in-run eval (`tools.rnad_loop.evaluate`) and the offline arm comparison
(`tools.eval_paired_diff.deal_scores`) each turn two legs of winners into per-deal scores. They are
two implementations of one statistic, so they are pinned to each other as well as to the rules:

  * leg a has the net on seat 0, leg b on seat 1 -- the same deal, pilots swapped;
  * +1 the net wins BOTH legs, -1 Forge wins both, 0 a split;
  * a drawn leg ("winner=-1") scores 0, so a deal scores the mean of its legs: a draw and a loss is -0.5;
  * a split is an observation and stays in the mean -- dropping splits turns the score into a sign
    test on the decisive pairs, which is the wrong statistic;
  * a deal decided on only one leg has no mirror and is not a pair at all.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import eval_paired_diff  # noqa: E402
from tools import rnad_loop  # noqa: E402

# deal -> (leg-a winner, leg-b winner). Winner is a SEAT (0/1), -1 for a draw (an unfinished game prints no winner).
LEGS = {
    0: (0, 1),      # net won both                -> +1
    1: (1, 0),      # Forge won both              -> -1
    2: (0, 0),      # seat 0 won both: a split    ->  0
    3: (1, 1),      # seat 1 won both: a split    ->  0
    4: (-1, -1),    # drawn both legs             ->  0
    5: (0, 1),      # +1
    7: (-1, 0),     # a draw, then Forge won      -> -0.5
    8: (0, -1),     # the net won, then a draw    -> +0.5
}
ONE_LEG_ONLY = {6: 0}          # decided on leg a only: not a pair
EXPECT = {0: 1, 1: -1, 2: 0, 3: 0, 4: 0, 5: 1, 7: -0.5, 8: 0.5}


def _write_logs(d: Path, tag: str):
    a = ["game %d: winner=%d" % (g, w[0]) for g, w in LEGS.items()]
    a += ["game %d: winner=%d" % (g, w) for g, w in ONE_LEG_ONLY.items()]
    b = ["game %d: winner=%d" % (g, w[1]) for g, w in LEGS.items()]
    (d / (tag + "_a.log")).write_text("\n".join(a) + "\n")
    (d / (tag + "_b.log")).write_text("\n".join(b) + "\n")


def test_deal_scores_follow_the_paired_rules(tmp_path):
    _write_logs(tmp_path, "x")
    assert eval_paired_diff.deal_scores(tmp_path, "x") == EXPECT


def test_the_loop_eval_scores_the_same_deals_the_same_way(monkeypatch):
    """rnad_loop.evaluate must report exactly the mean of eval_paired_diff's per-deal scores."""
    wa = {g: w[0] for g, w in LEGS.items()} | ONE_LEG_ONLY
    wb = {g: w[1] for g, w in LEGS.items()}
    monkeypatch.setattr(rnad_loop, "selfplay", lambda *a, **k: None)
    monkeypatch.setattr(rnad_loop, "winners", lambda tag: wa if tag.endswith("_a") else wb)
    monkeypatch.setattr(rnad_loop, "game_turns", lambda tag: [10] * len(LEGS))
    args = SimpleNamespace(run="t_eval_scoring", eval_games=len(LEGS), eval_temp=0.0)
    res = rnad_loop.evaluate(None, 0, args, seed=0, weights=Path("unused.bin"))
    assert res["pairs"] == len(LEGS)
    assert res["unpaired"] == len(ONE_LEG_ONLY)
    assert (res["net_wins_both"], res["split"], res["forge_wins_both"]) == (2, 5, 1)
    assert res["drawn_pairs"] == 3
    assert res["paired_score"] == round(sum(EXPECT.values()) / len(EXPECT), 4)


def test_a_resumed_leg_is_scored_from_its_games_tsv_where_its_log_lacks_games(tmp_path):
    """A leg killed and resumed logs only the games played after the resume; its games.tsv holds them all. The scorer
    must fill the missing games from it (a seat only: -1 there is a draw or an unfinished game, which only the log tells
    apart), and refuse a games.tsv that disagrees with the log on a game both hold."""
    from mtg_az import pair_score

    log = tmp_path / "x_a.log"
    log.write_text("game 2: winner=1\ngame 3: winner=-1\n")
    hdr = "phase\tlabel\tthread\tstart_s\tend_s\tturns\tdecisions\twinner\tseed\tdecks\tcorpus_game\n"
    rows = [(0, 0), (1, -1), (2, 1), (3, -1)]                 # game 1's -1 is unknowable without its log line
    (tmp_path / "x_a.games.tsv").write_text(hdr + "".join(
        "selfplay\tselfplay-%d\tt\t0\t1\t9\t9\t%d\t7\td\t%d\n" % (g, w, g) for g, w in rows))
    assert pair_score.winners(log) == {0: 0, 2: 1, 3: -1}
    (tmp_path / "x_a.games.tsv").write_text(hdr + "selfplay\tselfplay-2\tt\t0\t1\t9\t9\t0\t7\td\t2\n")
    import pytest
    with pytest.raises(ValueError):
        pair_score.winners(log)
