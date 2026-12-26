"""Is a self-play corpus ever deleted automatically? Never. A finished batch is reused and an unfinished one resumes
across a Java rebuild; a different request or weights stops the call with the corpus kept (purging is the user's)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tools.rnad_loop as rl  # noqa: E402


class NoPlay:
    """A server that must not be asked to play."""

    def batch(self, *a, **k):
        raise AssertionError("played a batch whose finished corpus should have been reused")


class Plays:
    def __init__(self, corpus_root):
        self.calls = 0

    def batch(self, games, seed, corpus, **k):
        self.calls += 1
        Path(corpus).mkdir(parents=True, exist_ok=True)
        (Path(corpus) / "games.tsv").write_text("x\n")
        return {"games_completed": str(games), "games_requested": str(games)}, "log"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "ROOT", tmp_path)
    (tmp_path / "data" / "az").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "A.class").write_bytes(b"one")
    monkeypatch.setenv("AZ_BRIDGE_OUT", str(out))
    w = tmp_path / "w.bin"
    w.write_bytes(b"weights-1")
    return tmp_path, w, out


def test_finished_batch_is_reused(sandbox):
    root, w, _ = sandbox
    srv = Plays(root)
    c1, d1 = rl.selfplay(srv, "run_g001", 4, 7, None, w, rollout=5)
    assert srv.calls == 1 and (c1 / "collected.json").exists()
    c2, d2 = rl.selfplay(NoPlay(), "run_g001", 4, 7, None, w, rollout=5)
    assert c2 == c1 and d2 == json.loads(json.dumps(d1))


def test_a_finished_batch_is_reused_across_a_rebuild(sandbox):
    root, w, out = sandbox
    c1, _ = rl.selfplay(Plays(root), "run_g001", 4, 7, None, w, rollout=5)
    (out / "A.class").write_bytes(b"two")
    rl.selfplay(NoPlay(), "run_g001", 4, 7, None, w, rollout=5)
    assert (c1 / "games.tsv").exists() and (c1 / "collected.json").exists()


@pytest.mark.parametrize("change", ["weights", "request"])
def test_a_finished_batch_for_another_request_is_refused_and_kept(sandbox, change):
    root, w, out = sandbox
    c1, _ = rl.selfplay(Plays(root), "run_g001", 4, 7, None, w, rollout=5)
    games = 4
    if change == "weights":
        w.write_bytes(b"weights-2")
    else:
        games = 6
    with pytest.raises(SystemExit):
        rl.selfplay(NoPlay(), "run_g001", games, 7, None, w, rollout=5)
    assert (c1 / "games.tsv").exists() and (c1 / "collected.json").exists()


def test_no_stamp_means_unfinished(sandbox):
    root, w, _ = sandbox
    corpus = root / "data" / "az" / "c_run_g001"
    corpus.mkdir()
    (corpus / "format.json").write_text("{}")          # a corpus with no stamp may be partial
    srv = Plays(root)
    rl.selfplay(srv, "run_g001", 4, 7, None, w, rollout=5)
    assert srv.calls == 1


class Records:
    """Records how each batch was asked for."""

    def __init__(self):
        self.resumes = []

    def batch(self, games, seed, corpus, resume=False, **k):
        self.resumes.append(resume)
        Path(corpus).mkdir(parents=True, exist_ok=True)
        return {"games_completed": str(games), "games_requested": str(games)}, "log"


def test_unfinished_rollout_batch_always_resumes(sandbox):
    root, w, _ = sandbox
    corpus = root / "data" / "az" / "c_run_g001"
    srv = Records()
    rl.selfplay(srv, "run_g001", 4, 7, None, w, rollout=5)
    assert srv.resumes == [True] and (corpus / "request.json").exists()
    (corpus / "collected.json").unlink()               # as if killed before the batch finished
    (corpus / "games.tsv").write_text("kept\n")
    rl.selfplay(srv, "run_g001", 4, 7, None, w, rollout=5)
    assert (corpus / "games.tsv").read_text() == "kept\n"     # not deleted: resumed in place
    (corpus / "collected.json").unlink()
    w.write_bytes(b"other weights")
    with pytest.raises(SystemExit):                              # a different request is refused, not resumed
        rl.selfplay(srv, "run_g001", 4, 7, None, w, rollout=5)
    assert (corpus / "games.tsv").read_text() == "kept\n"     # and nothing is deleted


def test_an_unfinished_batch_without_rollouts_resumes_by_match(sandbox):
    # every batch resumes: a rollout batch from its queue, any other by match (MatchResume)
    root, w, _ = sandbox
    corpus = root / "data" / "az" / "c_run_g001"
    corpus.mkdir()
    (corpus / "games.tsv").write_text("kept\n")
    srv = Records()
    rl.selfplay(srv, "run_g001", 4, 7, None, w, rollout=0)
    assert srv.resumes == [True]
    assert (corpus / "games.tsv").read_text() == "kept\n"     # resumed in place, nothing deleted
