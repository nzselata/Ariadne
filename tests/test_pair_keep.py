"""The loop's pair step keeps a draft chunk's BASE games with the decks each seat really played (tools/pair_values.keep_chunk).

A game's seats are named by pod seat in DraftPlay's games log ("pod0 seats 2,0": game seat 0 is pod seat 2); swapping
them would credit every draw to the wrong deck, and the pair fit would read plausible, wrong numbers. A rollout replay
plays a changed deck the dump does not hold, so it must not be kept.
"""
import csv
from pathlib import Path

import tools.drawn_sets as drawn_sets
from tools.pair_values import keep_chunk


def _deck(p: Path, pod: int, seat: int, cards):
    body = "\n".join(f"{n} {c}" for n, c in cards)
    total = sum(n for n, _ in cards)
    p.write_text(f"# pod {pod} seat {seat}\n# name net-seat-{seat}\n# {total} cards, 17 lands\n{body}\n\n# POOL (3 cards)\n"
                 + "".join(f"# {c}\n" for _, c in cards), encoding="utf-8")


def test_keep_maps_game_seats_to_pod_seats_and_drops_replays(tmp_path, monkeypatch):
    chunk = tmp_path / "s0"
    (chunk / "dump").mkdir(parents=True)
    _deck(chunk / "dump" / "pod0_seat0.deck.txt", 0, 0, [(17, "Plains"), (23, "Healer's Hawk")])
    _deck(chunk / "dump" / "pod0_seat2.deck.txt", 0, 2, [(17, "Swamp"), (23, "Burglar Rat")])
    (chunk / "deviations.tsv.games.tsv").write_text(
        "phase\tlabel\tthread\tstart_s\tend_s\tturns\tdecisions\twinner\tseed\tdecks\tcorpus_game\n"
        "base\tro-0-0v2-7\tT\t0\t1\t15\t10\t0\t1\tpod0 seats 2,0\t\n"
        "replay\tro-0-0v2-7-r1\tT\t0\t1\t15\t10\t0\t1\tpod0 seats 2,0\t\n", encoding="utf-8")
    (chunk / "draw_log.tsv").write_text("game\tseat\twon\tdeck\tdrawn\tdrawn_t\tcast\tactivated\tmulligans\tshuffles\n",
                                        encoding="utf-8")
    seen = {}
    monkeypatch.setattr(drawn_sets, "from_draw_logs", lambda dirs, out, *a: seen.update(dirs=dirs, out=out))
    keep_chunk(chunk, tmp_path / "pairs" / "g000_s0", tmp_path / "facts.tsv")
    out = tmp_path / "pairs" / "g000_s0"
    rows = list(csv.DictReader(open(out / "games.tsv", encoding="utf-8"), delimiter="\t"))
    assert [r["label"] for r in rows] == ["ro-0-0v2-7"], "a replay was kept, or the base game was lost"
    decks = [Path(x).stem for x in rows[0]["decks"].split(";")]
    assert decks == ["pod0s2", "pod0s0"], "game seat 0 must be pod seat 2 ('pod0 seats 2,0')"
    assert "Burglar Rat" in (out / "decks" / "pod0s2.dck").read_text(encoding="utf-8")
    assert (out / "dump" / "pod0_seat2.deck.txt").exists(), "the pools the rates read were not kept"
    assert seen["dirs"] == [out] and seen["out"] == out.with_suffix(".npz")
