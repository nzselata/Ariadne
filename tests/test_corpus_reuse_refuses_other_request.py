"""A finished or unfinished corpus is reused across a Java rebuild, and refused (not deleted) for a different request."""
import json

import pytest

from tools import rnad_loop

NOW = {"name": "x", "games": "80", "seed": "1", "weights_sha256": "w", "java_build": "build-now"}


class _Server:
    def batch(self, *a, **k):
        raise AssertionError("must not play")


def _corpus(tmp_path, monkeypatch, stamp, finished):
    monkeypatch.setattr(rnad_loop, "ROOT", tmp_path)
    monkeypatch.setattr(rnad_loop, "collect_key", lambda *a, **k: dict(NOW))
    corpus = tmp_path / "data" / "az" / "c_x"
    corpus.mkdir(parents=True)
    (corpus / "rows.json").write_text("{}")
    if finished:
        (corpus / "collected.json").write_text(json.dumps({"key": stamp, "done": {"games_completed": 80}}))
    else:
        (corpus / "request.json").write_text(json.dumps(stamp))
    return corpus


@pytest.mark.parametrize("finished", [True, False])
def test_other_request_refused_and_kept(tmp_path, monkeypatch, finished):
    corpus = _corpus(tmp_path, monkeypatch, dict(NOW, games="16"), finished)
    with pytest.raises(SystemExit) as e:
        rnad_loop.selfplay(_Server(), "x", 80, 1, None, "w.bin")
    assert "games" in str(e.value) and corpus.exists() and any(corpus.iterdir())


def test_finished_reused_across_rebuild(tmp_path, monkeypatch):
    _corpus(tmp_path, monkeypatch, dict(NOW, java_build="build-old"), True)
    got = rnad_loop.selfplay(_Server(), "x", 80, 1, None, "w.bin")
    assert got[1] == {"games_completed": 80}
