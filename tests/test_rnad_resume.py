"""Does resume reconstruct a run's state, and does it REFUSE a chain it cannot verify?

Resume is silent when wrong: continuing against the wrong reference policy leaves every downstream
number plausible. So the anchor chain is cross-checked against what each generation recorded, and
that refusal is tested with a planted disagreement -- a guard that has never fired is
indistinguishable from one that cannot.
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, ".")
from tools.rnad_loop import resume_state      # noqa: E402

def _real_run():
    """A complete run on disk, chosen by property, never by name: a journal, its init, and every journalled
    generation's checkpoint -- what resume needs. None if no run has all of them."""
    for d in sorted(Path("checkpoints").glob("*")):
        j = d / "journal.jsonl"
        if not (j.exists() and (d / "gen000_init.pt").exists()):
            continue
        gens = [json.loads(line)["gen"] for line in j.read_text(encoding="utf8").splitlines() if line.strip()]
        if gens and all((d / ("gen%03d.pt" % g)).exists() for g in gens):
            return d
    return None


REAL = _real_run()


def _args(**kw):
    d = dict(fresh=False, generations=100, run="t")
    d.update(kw)
    return argparse.Namespace(**d)


def _fake_run(tmp_path, anchor_every=2, warmup=2, n=6):
    """A journal plus empty checkpoints, following the loop's own anchor rule."""
    out = tmp_path / "ck"
    out.mkdir()
    (out / "gen000_init.pt").write_text("")
    anchor = "gen000_init.pt"
    lines = []
    for g in range(n):
        (out / ("gen%03d.pt" % g)).write_text("")
        is_anchor = g >= warmup and (g - warmup) % anchor_every == 0
        if is_anchor:
            anchor = "gen%03d.pt" % g
        lines.append(json.dumps({"gen": g, "anchor": anchor, "anchor_update": is_anchor}))
    (out / "journal.jsonl").write_text("\n".join(lines) + "\n")
    return out


def test_resume_starts_after_the_last_recorded_generation(tmp_path):
    out = _fake_run(tmp_path)
    start, prev, anchor, anchor_prev, hist = resume_state(
        out, out / "journal.jsonl", out / "gen000_init.pt", _args())
    assert start == 6
    assert prev.name == "gen005.pt"
    assert len(hist) == 6


def test_resume_replays_the_anchor_chain(tmp_path):
    """anchor_every=2, warmup=2 -> anchors at generations 2 and 4."""
    out = _fake_run(tmp_path, anchor_every=2, warmup=2, n=6)
    _, _, anchor, anchor_prev, _ = resume_state(
        out, out / "journal.jsonl", out / "gen000_init.pt", _args())
    assert anchor.name == "gen004.pt"
    assert anchor_prev.name == "gen002.pt"


def test_resume_refuses_an_anchor_chain_that_disagrees_with_the_record(tmp_path):
    """The failure that would otherwise be silent: continuing against the wrong regulariser."""
    out = _fake_run(tmp_path)
    j = out / "journal.jsonl"
    rows = [json.loads(l) for l in j.read_text().splitlines()]
    rows[4]["anchor"] = "gen003.pt"          # a chain the loop's rule could not have produced
    j.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="different regulariser"):
        resume_state(out, j, out / "gen000_init.pt", _args())


def test_resume_refuses_a_missing_checkpoint(tmp_path):
    out = _fake_run(tmp_path)
    (out / "gen003.pt").unlink()
    with pytest.raises(SystemExit, match="refusing to resume"):
        resume_state(out, out / "journal.jsonl", out / "gen000_init.pt", _args())


def test_fresh_ignores_an_existing_journal(tmp_path):
    out = _fake_run(tmp_path)
    start, prev, anchor, _, hist = resume_state(
        out, out / "journal.jsonl", out / "gen000_init.pt", _args(fresh=True))
    assert (start, hist) == (0, [])
    assert anchor.name == "gen000_init.pt"


def test_resume_of_a_finished_run_is_a_clean_no_op(tmp_path, capsys):
    """A run that already has --generations is DONE: exit 0 and say so, never retrain or restart.

    Exit 0 rather than an error because the phase-4 loop resumes by simply re-invoking the step; a
    finished step must read as success, and it must not have touched the run."""
    out = _fake_run(tmp_path)
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(SystemExit) as e:
        resume_state(out, out / "journal.jsonl", out / "gen000_init.pt", _args(generations=6))
    assert e.value.code in (0, None)
    cap = capsys.readouterr()
    assert "nothing to do" in cap.err + cap.out
    assert sorted(p.name for p in out.iterdir()) == before


@pytest.mark.skipif(REAL is None, reason="no complete run on disk")
def test_the_real_anchor_5_run_replays_cleanly():
    """The end-to-end check: a REAL journal, whose anchors the replay must reproduce exactly."""
    start, prev, anchor, anchor_prev, hist = resume_state(
        REAL, REAL / "journal.jsonl", REAL / "gen000_init.pt", _args(generations=1000))
    assert start == hist[-1]["gen"] + 1
    assert anchor.name == hist[-1]["anchor"], "replayed anchor disagrees with the record"


def test_resume_past_gen0_keeps_the_minted_init_and_never_reads_init_from(tmp_path):
    """--init-from belongs to another run and can go stale (a layout port updates this run, not its source);
    a resume that will never play generation 0 must not re-install it -- a refused install deletes the init."""
    from tools.rnad_loop import mint_gen0
    out = _fake_run(tmp_path)
    ck = mint_gen0(None, _args(init_from=str(tmp_path / "missing.pt")), out)
    assert ck == out / "gen000_init.pt" and ck.exists()


def test_a_fresh_start_still_installs_init_from(tmp_path):
    from tools.rnad_loop import mint_gen0
    out = _fake_run(tmp_path)
    with pytest.raises(SystemExit, match="does not exist"):
        mint_gen0(None, _args(fresh=True, init_from=str(tmp_path / "missing.pt")), out)
