"""Does a launch line's per-file pilot keys and settings become the pilot directory the JVM is meant to read?

Every Python launcher reaches the JVM through tools/agent_bundle.pilot_from_flags (tools/jvm.java_cmd and the SelfPlay
argfile call it), so a wrong role or a dropped sidecar would silently run another agent. These cases cover what the
exactness diff does not reach: the DraftPilot key pair against SelfPlay's, a per-format estimator, the sideboarder's
sidecars, settings, and the corpus readers' view of a recorded pilot."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import agent_bundle as ab  # noqa: E402


def _f(p: Path, data: bytes) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _pilot(flags):
    assert len(flags) >= 1 and flags[-1].startswith("-Daz.pilot=")
    return Path(flags[-1].split("=", 1)[1])


def test_each_entry_point_keeps_the_key_it_read(tmp_path):
    sp, dp = _f(tmp_path / "sp.bin", b"selfplay net"), _f(tmp_path / "dp.bin", b"draftpilot net")
    flags = [f"-Daz.weights={sp}", f"-Daz.pilotweights={dp}", "-Daz.bo3=1"]
    a = ab.pilot_from_flags(flags, "forge.azbridge.SelfPlay", root=tmp_path)
    b = ab.pilot_from_flags(flags, "forge.azbridge.DraftPlay", root=tmp_path)
    assert a[0] == "-Daz.bo3=1"
    assert (_pilot(a) / "pilot.bin").read_bytes() == b"selfplay net"
    assert (_pilot(b) / "pilot.bin").read_bytes() == b"draftpilot net"


def test_same_inputs_same_directory_and_a_setting_makes_another(tmp_path):
    m = _f(tmp_path / "m.bin", b"matrix")
    one = _pilot(ab.pilot_from_flags([f"-Daz.matrix={m}", "-Daz.xexpand=1"], root=tmp_path))
    two = _pilot(ab.pilot_from_flags([f'-Daz.matrix="{m}"', "-Daz.xexpand=1"], root=tmp_path))
    three = _pilot(ab.pilot_from_flags([f"-Daz.matrix={m}", "-Daz.xexpand=0"], root=tmp_path))
    assert one == two and one != three
    man = json.loads((one / ab.PILOT_MANIFEST).read_text(encoding="utf-8"))
    assert man["files"] == {"card_matrix.bin": ab.sha256(m)} and man["settings"] == {"xexpand": "1"}


def test_settings_alone_make_a_pilot(tmp_path):
    out = ab.pilot_from_flags(["-Daz.handzone=1", "-Daz.topzones=1", "-Daz.threads=4"], root=tmp_path)
    assert out[0] == "-Daz.threads=4"
    man = json.loads((_pilot(out) / ab.PILOT_MANIFEST).read_text(encoding="utf-8"))
    assert man["files"] == {} and man["settings"] == {"handzone": "1", "topzones": "1"}


def test_a_field_per_format_becomes_one_subdirectory_each(tmp_path):
    for fmt in ("std_som_2010", "std_frf_2015"):
        _f(tmp_path / "est" / fmt / "pool.bin", fmt.encode())
        _f(tmp_path / "est" / fmt / "hand.bin", b"h" + fmt.encode())
    spec = ";".join(f"{f}={tmp_path / 'est' / f}" for f in ("std_som_2010", "std_frf_2015"))
    d = _pilot(ab.pilot_from_flags([f"-Daz.oppnet={spec}"], root=tmp_path))
    assert (d / "oppnet" / "std_som_2010" / "pool.bin").read_bytes() == b"std_som_2010"
    assert (d / "oppnet" / "std_frf_2015" / "hand.bin").read_bytes() == b"hstd_frf_2015"
    assert not (d / "oppnet" / "pool.bin").exists()      # Pilot.oppNetSpec reads subdirectories as the per-format form


def test_the_sideboarder_travels_with_its_sidecars(tmp_path):
    net = _f(tmp_path / "sb" / "x.sbnet", b"net")
    _f(tmp_path / "sb" / "x.sbnet.prior", b"prior")
    _f(tmp_path / "sb" / "x.sbnet.temp", b"temp")
    d = _pilot(ab.pilot_from_flags([f"-Daz.sideboarder={net}"], root=tmp_path))
    assert sorted(p.name for p in (d / "sideboarder").iterdir()) == ["board.sbnet", "board.sbnet.prior",
                                                                       "board.sbnet.temp"]


def test_a_pilot_and_its_keys_together_are_refused(tmp_path):
    m = _f(tmp_path / "m.bin", b"m")
    with pytest.raises(SystemExit):
        ab.pilot_from_flags([f"-Daz.pilot={tmp_path}", f"-Daz.matrix={m}"], root=tmp_path)


def test_a_line_without_pilot_keys_is_unchanged(tmp_path):
    flags = ["-Daz.bo3=1", "-Daz.threads=2"]
    assert ab.pilot_from_flags(flags, root=tmp_path) == flags


def test_corpus_readers_find_a_recorded_pilots_files(tmp_path):
    m = _f(tmp_path / "m.bin", b"m")
    d = _pilot(ab.pilot_from_flags([f"-Daz.matrix={m}"], root=tmp_path))
    assert ab.recorded_pilot_file([f"az.pilot={d}"], "card_matrix") == str(d / "card_matrix.bin")
    assert ab.recorded_pilot_file([f"az.pilot={d}"], "card_index", "dflt") == "dflt"
    # a corpus recorded before the pilot directory named its files one key each
    assert ab.recorded_pilot_file(["az.matrix=/old/m.bin", "az.cardindex=/old/i.txt"], "card_matrix") == "/old/m.bin"
    assert ab.recorded_pilot_file({"az.pilotmatrix": "/dp/m.bin"}, "card_matrix") == "/dp/m.bin"


def test_build_settings_fold_into_the_stack(tmp_path):
    d = _f(tmp_path / "drafter.bin", b"drafter")
    base = ab.make_stack(tmp_path / "s", {"buildfixedlands": "17"}, drafter=d)
    out = ab.stack_from_flags([f"-Daz.stack={base}", "-Daz.buildshape=2", "-Daz.bo3=1"], root=tmp_path)
    assert out[1] == "-Daz.bo3=1"
    s = Path(out[0].split("=", 1)[1])
    man = json.loads((s / ab.STACK_MANIFEST).read_text(encoding="utf-8"))
    assert man["settings"] == {"buildfixedlands": "17", "buildshape": "2"}
    assert man["files"] == {"drafter.bin": ab.sha256(d)} and (s / "drafter.bin").read_bytes() == b"drafter"
    assert ab.stack_from_flags([f"-Daz.stack={base}", "-Daz.buildshape=2"], root=tmp_path)[0] == out[0]


def test_build_settings_without_a_stack_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        ab.stack_from_flags(["-Daz.buildshape=2"], root=tmp_path)
    assert ab.stack_from_flags(["-Daz.bo3=1"], root=tmp_path) == ["-Daz.bo3=1"]


def test_job_settings_become_one_run_file(tmp_path):
    out = ab.run_from_flags(["-Daz.trace=x", "-Daz.rollout=5", "-Daz.bo3=1", "-Daz.rollout=6",
                             '-Daz.corpus="C:\data\c_x"'], root=tmp_path)
    assert out[0] == "-Daz.trace=x" and out[1].startswith("-Daz.run=")
    f = Path(out[1].split("=", 1)[1])
    assert f.read_text(encoding="utf-8").splitlines() == ["bo3=1", "corpus=C:/data/c_x", "rollout=6"]
    again = ab.run_from_flags(["-Daz.bo3=1", "-Daz.corpus=C:/data/c_x", "-Daz.rollout=6"], root=tmp_path)
    assert again[0] == out[1]                     # the same settings, the same file


def test_job_names_are_the_javas(tmp_path):
    names = ab.job_names()
    assert {"rollout", "bo3", "pods", "drafttemp", "pilot", "stack", "repo", "port"} <= names and "deck0" not in names
    assert not {"trace", "tracedir", "audit", "run"} & names
    with pytest.raises(SystemExit):
        ab.run_from_flags([f"-Daz.run={tmp_path / 'x.properties'}", "-Daz.bo3=1"], root=tmp_path)


def test_a_bundle_named_by_propsfile_becomes_run_settings(tmp_path):
    b = tmp_path / "bundle"
    _f(b / "pilot.bin", b"net")
    (b / "azagent.properties").write_text("# a bundle\naz.agent=1\naz.pilotweights=${bundle}/pilot.bin\n"
                                          "az.nozoneview=0\n", encoding="utf-8")
    out = ab.expand_props([f"-Daz.propsfile={b / 'azagent.properties'}", "-Daz.agentseat=1"])
    assert out == ["-Daz.agent=1", f"-Daz.pilotweights={b.as_posix()}/pilot.bin", "-Daz.agentseat=1"]


def test_the_mulligan_heads_all_cards_sidecar_travels_with_it(tmp_path):
    # MulliganHead reads <export>.allcards.bin beside the export for every catalog card; a pilot directory that held
    # mull_head.txt alone left a new set's cards (FDN) unreadable, so the seat fell back to the policy's mulligan
    net = _f(tmp_path / "net.bin", b"net")
    head = _f(tmp_path / "h.mull.txt", b"head text")
    side = _f(tmp_path / "h.mull.txt.allcards.bin", b"every card")
    flags = [f"-Daz.pilotweights={net}", f"-Daz.pilotmullhead={head}"]
    d = _pilot(ab.pilot_from_flags(flags, "forge.azbridge.DraftPlay", root=tmp_path))
    assert (d / "mull_head.txt.allcards.bin").read_bytes() == b"every card"
    man = json.loads((d / "pilot.json").read_text(encoding="utf-8"))["files"]
    assert "mull_head.txt.allcards.bin" in man
    # the sidecar is part of the head's identity: the same text with another sidecar is another pilot
    side.write_bytes(b"other cards")
    d2 = _pilot(ab.pilot_from_flags(flags, "forge.azbridge.DraftPlay", root=tmp_path))
    assert d2 != d and (d2 / "mull_head.txt.allcards.bin").read_bytes() == b"other cards"
    # a head with no sidecar still makes a pilot, with no sidecar in it
    side.unlink()
    d3 = _pilot(ab.pilot_from_flags(flags, "forge.azbridge.DraftPlay", root=tmp_path))
    assert not (d3 / "mull_head.txt.allcards.bin").exists()
