"""An eval arm started --like an earlier one plays the earlier arm's eval: its deals, pilot files and flags, with only
what the command line names changed. A wrong inherited value is silent (a believable score on another eval), so the
resolution is pinned here."""
import json
from pathlib import Path

import pytest

from tools import eval_vs_forge as ev

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "checkpoints" / "fdnloop_pilot_sweep" / "pilot_config.json"


def _spec(tmp_path, **over):
    if not PILOT.exists():
        pytest.skip("no pilot config to resolve against")
    args = dict(weights=str(tmp_path / "w.bin"), pilot_config=str(PILOT), temp=0.0, gen=1, seed=1, pairs=1080,
                threads=12, decks=str(tmp_path / "held_out_decklist.txt"), xmx="12g", graft_combat=False,
                graft_spells=False, solver_combat=True, graft_p=1.0, solver_value=str(tmp_path / "judge.bin"),
                solver_mull=False, mull_head=None, solver_discard=True, deal_indices="", window_deals="",
                verbose=False, keep_corpus=False, jvm_flags="-Daz.matrix=M -Daz.xexpand=1", same_pilot=None,
                classes=str(ROOT / "forge-bridge" / "out"))
    args.update(over)
    f = tmp_path / "base.spec.json"
    f.write_text(json.dumps({"name": "base", "args": args}))
    return f, args


def test_like_inherits_everything_the_command_line_does_not_name(tmp_path):
    f, base = _spec(tmp_path)
    if not (Path(base["classes"]) / "forge" / "azbridge").is_dir():
        pytest.skip("no compiled bridge")
    a = ev.parse(["--like", str(f), "--name", "new", "--pairs", "30"])
    assert a.pairs == 30                                   # named: changed
    assert (a.gen, a.seed, a.threads) == (1, 1, 12)        # the deals and the box: inherited
    # the arm's own resolved files, never the pilot config's defaults (whose deck list is the loop's, not the eval's)
    assert a.decks == Path(base["decks"]) and a.solver_value == Path(base["solver_value"])
    assert a.mull_head is None
    assert "-Daz.matrix=M" in a.jvm_flags and a.jvm_flags.count("-Daz.xexpand") == 1
    assert Path(a.classes) == Path(base["classes"]).resolve()


def test_like_refuses_a_missing_spec(tmp_path):
    with pytest.raises(SystemExit):
        ev.parse(["--like", str(tmp_path / "nothing.spec.json"), "--name", "new"])


def test_recorded_x_expansion_reaches_the_jvm():
    from tools import pilot_config
    assert "-Daz.xexpand=1" in pilot_config.with_recorded_paths({"x_expand": "1"}, "")
    assert pilot_config.with_recorded_paths({"x_expand": "1"}, "-Daz.xexpand=0") == "-Daz.xexpand=0"
