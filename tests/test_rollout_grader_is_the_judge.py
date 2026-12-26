"""Are the pilot's rollout labels graded by the judge the run plays with, and only by it?

rnad_loop's --label-net once defaulted to a fixed older value net: a run whose judge was refit for a new set would
have graded every rollout with the old one, and nothing compared the two. The grader is now derived from
--solver-value (its checkpoint beside it), and any other net is refused."""
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rnad_loop import label_net_for  # noqa: E402


def _judge(tmp_path: Path) -> Path:
    b = tmp_path / "judge_x.bin"
    b.write_bytes(b"bin")
    (tmp_path / "judge_x.pt").write_bytes(b"pt")
    return b


def test_the_grader_is_the_solvers_judge(tmp_path):
    b = _judge(tmp_path)
    assert label_net_for(Namespace(solver_value=b, label_net=None)) == tmp_path / "judge_x.pt"
    # naming the same checkpoint again is allowed
    assert label_net_for(Namespace(solver_value=b, label_net=tmp_path / "judge_x.pt")) == tmp_path / "judge_x.pt"


def test_another_grader_is_refused(tmp_path):
    b = _judge(tmp_path)
    other = tmp_path / "old_judge.pt"
    other.write_bytes(b"old")
    with pytest.raises(SystemExit):
        label_net_for(Namespace(solver_value=b, label_net=other))


def test_a_judge_without_its_checkpoint_or_no_judge_is_refused(tmp_path):
    b = tmp_path / "lonely.bin"
    b.write_bytes(b"bin")
    with pytest.raises(SystemExit):
        label_net_for(Namespace(solver_value=b, label_net=None))
    with pytest.raises(SystemExit):
        label_net_for(Namespace(solver_value=None, label_net=None))
