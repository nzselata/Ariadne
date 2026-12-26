"""A draw log carried through a resumed draft step: repeated headers dropped, a replayed game's last row kept."""
from tools.phase4_loop import clean_draw_log

HEAD = "game\tseat\twon\tdeck\tdrawn"


def test_resumed_draw_log_is_made_whole(tmp_path):
    p = tmp_path / "draw_log.tsv"
    p.write_text("\n".join([
        HEAD,
        "ro-1-0v1-0\t0\t1\tpod1s0\tForest,Giant Growth",
        "ro-1-0v1-0\t1\t0\tpod1s1\tSwamp",
        "ro-1-0v2-1\t0\t0\tpod1s0\tForest",          # logged before the kill, missing from the resume log: replayed
        HEAD,                                          # the resumed JVM's header
        "ro-1-0v2-1\t0\t1\tpod1s0\tForest,Forest",
        "ro-1-0v2-1\t1\t0\tpod1s2\tIsland",
    ]) + "\n", encoding="utf-8")
    msg = clean_draw_log(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[0] == HEAD and lines.count(HEAD) == 1
    assert "ro-1-0v2-1\t0\t0\tpod1s0\tForest" not in lines        # the replay's row wins
    assert "ro-1-0v2-1\t0\t1\tpod1s0\tForest,Forest" in lines
    assert len(lines) == 1 + 4
    assert "1 duplicate rows and 1 repeated headers" in msg
