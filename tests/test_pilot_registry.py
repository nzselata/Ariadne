"""The pilot registry: numbers only go up, a copy of a net keeps its number, parents resolve by content."""
from tools import pilot_registry as pr


def test_numbers_increase_and_copies_keep_theirs(tmp_path):
    reg = tmp_path / "pilots.tsv"
    a, b, a_copy = tmp_path / "a.bin", tmp_path / "b.bin", tmp_path / "copy.bin"
    a.write_bytes(b"net-a")
    b.write_bytes(b"net-b")
    a_copy.write_bytes(b"net-a")
    assert pr.register(a, "r1", 0, registry=reg) == 1
    assert pr.register(b, "r2", 0, parent=a_copy, registry=reg) == 2
    assert pr.register(a_copy, "r3", "init", registry=reg) == 1
    rows = pr.rows(reg)
    assert [r["pilot"] for r in rows] == ["1", "2"]
    assert rows[1]["parent"] == "1"
    assert pr.lookup(a_copy, reg) == 1


def test_partial_last_row_is_skipped(tmp_path):
    reg = tmp_path / "pilots.tsv"
    a = tmp_path / "a.bin"
    a.write_bytes(b"net-a")
    pr.register(a, "r1", 0, registry=reg)
    with open(reg, "a", encoding="utf-8") as f:
        f.write("2\tr2\t0")                               # a writer killed mid-row
    assert [r["pilot"] for r in pr.rows(reg)] == ["1"]
