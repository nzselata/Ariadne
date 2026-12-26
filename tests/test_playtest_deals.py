"""tools/playtest_deals reads a playtest log's deal lines back into one complete deal per game."""
import json

from tools.playtest_deals import logged_games


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n{\"torn", encoding="utf-8")


def test_complete_deals_only_with_results(tmp_path):
    log = tmp_path / "log.jsonl"
    lib_t, lib_b = ["Forest"] * 3 + ["Grizzly Bears"], ["Island"] * 4
    _write(log, [
        {"type": "header"},
        # game 1: complete, the tester mulligans once, the tester wins
        {"type": "deal", "round": 0, "game": 1, "what": "first", "role": "bot"},
        {"type": "deal", "round": 0, "game": 1, "what": "library", "role": "tester", "mulligan": 0, "cards": lib_t},
        {"type": "deal", "round": 0, "game": 1, "what": "library", "role": "bot", "mulligan": 0, "cards": lib_b},
        {"type": "deal", "round": 0, "game": 1, "what": "library", "role": "tester", "mulligan": 1,
         "cards": list(reversed(lib_t))},
        {"type": "game_end", "round": 0, "game": 1, "winner": "You"},
        # game 2: the bot's opening library is missing -> not a complete deal
        {"type": "deal", "round": 0, "game": 2, "what": "first", "role": "tester"},
        {"type": "deal", "round": 0, "game": 2, "what": "library", "role": "tester", "mulligan": 0, "cards": lib_t},
        {"type": "game_end", "round": 0, "game": 2, "winner": "Ariadne"},
        # round 1 game 1: complete, never finished
        {"type": "deal", "round": 1, "game": 1, "what": "first", "role": "tester"},
        {"type": "deal", "round": 1, "game": 1, "what": "library", "role": "tester", "mulligan": 0, "cards": lib_t},
        {"type": "deal", "round": 1, "game": 1, "what": "library", "role": "bot", "mulligan": 0, "cards": lib_b},
    ])
    got = list(logged_games(log))
    assert [(g[0], g[1]) for g in got] == [(0, 1), (1, 1)]
    rnd, game, first, libs, result = got[0]
    assert first == "bot" and result == 1.0
    assert libs["tester"][0] == lib_t and libs["tester"][1] == list(reversed(lib_t)) and libs["bot"][0] == lib_b
    assert got[1][4] is None
