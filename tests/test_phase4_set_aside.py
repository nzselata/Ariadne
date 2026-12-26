"""Does phase4_loop ever delete a killed step's data? No: set_aside moves it under <work>/_stopped/, never overwriting."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.phase4_loop import set_aside  # noqa: E402


def test_set_aside_moves_and_never_overwrites(tmp_path):
    work = tmp_path / "work"
    for k in range(2):
        d = work / "g007" / "s0"
        d.mkdir(parents=True)
        (d / "corpus.npy").write_text(f"run {k}")
        moved = set_aside(d, work, "g007_s0")
        assert not d.exists() and (moved / "corpus.npy").read_text() == f"run {k}"
    kept = sorted(p.name for p in (work / "_stopped").iterdir())
    assert kept == ["g007_s0", "g007_s0.1"]


def test_a_finished_chunk_and_unfinished_draw_logs_survive_the_wipe(tmp_path):
    """The generation wipe on restart (phase4_loop main): a FINISHED chunk comes back whole, draw log included, and an
    unfinished chunk with only a resume.bin carries its draw log -- a cube's g005 lost 23k of 26k draw rows to both."""
    from tools.phase4_loop import park_finished_chunks, restore_parked, resume_blobs
    for layout in ("", "VC15/"):
        work = tmp_path / ("work" + layout.strip("/"))
        gdir = work / "g005"
        done = gdir / f"{layout}s0"
        (done / "d").mkdir(parents=True)
        (done / "chunk_done.json").write_text("{}")
        (done / "deviations.tsv").write_text("kind\n")
        (done / "deviations.tsv.resume.bin").write_bytes(b"bin")
        (done / "draw_log.tsv").write_text("game\tseat\twon\tdeck\tdrawn\n" + "g\t0\t1\tp\tc\n" * 3)
        (done / "d" / "x.npy").write_bytes(b"corpus")
        live = gdir / f"{layout}s1"
        live.mkdir(parents=True)
        (live / "deviations.tsv.resume.bin").write_bytes(b"bin1")
        (live / "draw_log.tsv").write_text("game\tseat\twon\tdeck\tdrawn\nh\t0\t0\tq\tc\n")
        parked = park_finished_chunks(gdir, work)
        blobs = resume_blobs(gdir)
        for child in list(gdir.iterdir()):           # the wipe
            set_aside(child, work, "g005_" + child.name)
        gdir.mkdir(parents=True, exist_ok=True)
        for rel, blob in blobs.items():
            (gdir / rel).parent.mkdir(parents=True, exist_ok=True)
            (gdir / rel).write_bytes(blob)
        restore_parked(gdir, parked)
        assert (gdir / f"{layout}s0" / "chunk_done.json").exists()
        assert (gdir / f"{layout}s0" / "draw_log.tsv").read_text().count("\n") == 4
        assert (gdir / f"{layout}s0" / "d" / "x.npy").read_bytes() == b"corpus"
        assert (gdir / f"{layout}s1" / "draw_log.tsv").exists()
        assert not (work / "_parked_g005").exists()


def _resume_record(pod: int, gi: int, decks: int) -> bytes:
    """One ResumeLog.baseFull record: pod, gi, winner, turns, fingerprint, ragged trace and mask, then the tagged
    match and deck blocks and the end sentinel -- the layout ResumeLog.loadFulls reads."""
    import struct
    from tools.phase4_loop import _RESUME_DECKS, _RESUME_END, _RESUME_MATCH
    b = struct.pack(">iiii", pod, gi, 1, 9) + struct.pack(">i", 2) + struct.pack(">qq", 7, 8)
    b += struct.pack(">i", 2) + struct.pack(">i", 1) + struct.pack(">f", 0.5) + struct.pack(">i", -1)
    b += struct.pack(">i", 1) + struct.pack(">i", 2) + bytes([1, 0])
    ev = "x y".encode()
    b += struct.pack(">iii", _RESUME_MATCH, 3, 4) + struct.pack(">H", len(ev)) + ev
    b += struct.pack(">iq", _RESUME_DECKS, decks) + struct.pack(">i", _RESUME_END)
    return b


def test_a_crashed_game_drops_only_its_own_records(tmp_path):
    from tools.phase4_loop import drop_resume_games
    recs = [_resume_record(6, 13, 5), _resume_record(6, 14, 5), _resume_record(7, 14, 5)]
    (tmp_path / "deviations.tsv.resume.bin").write_bytes(b"".join(recs) + b"\x00\x00\x00\x06")   # a torn tail
    (tmp_path / "deviations.tsv.resume.tsv").write_bytes(
        b"b\t6\t13\t1\t5\nb\t6\t14\t0\t5\np\t6\t14\t0\t2\ts\t0.1\t0.1\t1\t0\t0\t5\nb\t7\t14\t1\t5\n")
    (tmp_path / "draw_log.tsv").write_bytes(
        b"game\tseat\twon\tdeck\tdrawn\r\nro-6-0v4-14\t0\t1\tpod6s0\tA\r\nro-6-0v4-13\t0\t1\tpod6s0\tB\r\n"
        b"ro-7-0v4-14\t1\t0\tpod7s4\tC\r\n")
    out = drop_resume_games(tmp_path, {(6, 14)})
    assert out == {"tsv_lines": 2, "bin_records": 1, "draw_rows": 1}
    assert (tmp_path / "deviations.tsv.resume.bin").read_bytes() == recs[0] + recs[2]
    assert (tmp_path / "deviations.tsv.resume.tsv").read_bytes() == b"b\t6\t13\t1\t5\nb\t7\t14\t1\t5\n"
    assert (tmp_path / "draw_log.tsv").read_bytes() == (
        b"game\tseat\twon\tdeck\tdrawn\r\nro-6-0v4-13\t0\t1\tpod6s0\tB\r\nro-7-0v4-14\t1\t0\tpod7s4\tC\r\n")
