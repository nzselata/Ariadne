"""Does every JVM the loop builds decks in get one stack holding the run's own nets and this generation's value table, the
served bundle's mana-solver tables and pair colour terms, and the bundle's build settings? A JVM that misses them builds
unlike the served bots and nothing says so: the eval would score decks unlike the ones the run trains on."""
import json
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import phase4_loop  # noqa: E402

PROPS = """az.appmode=draft
az.draftnet=${bundle}/drafter.bin
az.buildernet=${bundle}/builder_spell.bin
az.buildlandnet=${bundle}/builder_land.bin
az.buildfixedlands=17
az.buildshape=2
az.buildspellrequery=true
az.buildwwdtable=${bundle}/build_values_bundle.tsv
az.limitedmanasolve=${bundle}/worth.tsv
az.goldfishfacts=${bundle}/facts.tsv
az.buildpairtable=${bundle}/colour_terms.tsv
az.draftcolourterms=${bundle}/colour_terms.tsv
az.draftresidual=${bundle}/card_residual.tsv
"""


def _setup(tmp_path, monkeypatch, wwd):
    # repo_path maps a repo file through the junction; a pytest tmp dir lies outside the repo
    monkeypatch.setattr(phase4_loop, "repo_path", lambda q: Path(q).as_posix())
    work = tmp_path / "work"
    work.mkdir()
    (work / "wwd.tsv").write_text("".join(f"{n}\t{v}\n" for n, v in wwd.items()), encoding="utf-8")
    for f in ("drafter_cur.bin", "builder_spell_cur.bin", "builder_land_cur.bin"):
        (work / f).write_bytes(f.encode())
    uni = tmp_path / "uni"
    uni.mkdir()
    (uni / "card_matrix.bin").write_bytes(b"matrix")
    (uni / "draft_universe.bin").write_bytes(b"universe")
    b = tmp_path / "bundle"
    b.mkdir()
    (b / "azagent.properties").write_text(PROPS, encoding="utf-8")
    for f in ("drafter.bin", "builder_spell.bin", "builder_land.bin", "build_values_bundle.tsv", "worth.tsv",
              "facts.tsv", "colour_terms.tsv", "card_residual.tsv"):
        (b / f).write_bytes(b"bundle " + f.encode())
    monkeypatch.setattr(phase4_loop, "matrix_path", lambda a: uni / "card_matrix.bin")
    monkeypatch.setattr(phase4_loop, "universe_path", lambda a: uni / "draft_universe.bin")
    return types.SimpleNamespace(work=work, build_bundle=b, build_swap_min_neff=1000.0)


def _stack(flags):
    return Path(next(f for f in flags if f.startswith("-Daz.stack=")).split("=", 1)[1])


def test_one_stack_with_the_run_s_nets_and_table(tmp_path, monkeypatch):
    a = _setup(tmp_path, monkeypatch, {"Giant Growth": 0.02, "Incite": 0.0})
    flags = phase4_loop.build_decode_flags(a, tmp_path / "g003" / "s0")
    for f in ("-Daz.buildshape=2", "-Daz.buildspellrequery=true", "-Daz.buildfixedlands=17"):
        assert f in flags, f
    # nothing names a file but the stack
    assert [f for f in flags if re.search(r"=.*[\\/]", f)] == [f for f in flags if f.startswith("-Daz.stack=")]
    st = _stack(flags)
    files = json.loads((st / "stack.json").read_text(encoding="utf-8"))["files"]
    assert (st / "drafter.bin").read_bytes() == b"drafter_cur.bin"                    # the run's nets, not the bundle's
    assert (st / "draft_matrix.bin").read_bytes() == b"matrix"
    assert (st / "mana_worth.tsv").read_bytes() == b"bundle worth.tsv"                 # the bundle's solver tables
    assert (st / "build_colour_terms.tsv").read_bytes() == b"bundle colour_terms.tsv"
    # the run's drafter is trained without colour terms: they are not in its stack
    assert "draft_colour_terms.tsv" not in files and "residual.tsv" not in files
    rows = (st / "build_values.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "name\twwd\tmeasured\tcolour" and "Giant Growth\t0.020000\t0\t0.020000" in rows
    # the next generation reads the values as they stand then
    (a.work / "wwd.tsv").write_text("Giant Growth\t0.05\n", encoding="utf-8")
    st2 = _stack(phase4_loop.build_decode_flags(a, tmp_path / "g004" / "s0"))
    assert "Giant Growth\t0.050000\t0\t0.050000" in (st2 / "build_values.tsv").read_text(encoding="utf-8")


def test_gih_chooses_colours_and_wwd_ranks_cards(tmp_path, monkeypatch):
    """With GIH, the table's wwd column is the within-deck wwd (what ranks cards inside the deck's colours) and its
    colour column is wwd + beta x GIH (what chooses the colours). Swapped, every build would rank a pair's cards by
    which decks they land in, and nothing would say so."""
    a = _setup(tmp_path, monkeypatch, {"Giant Growth": 0.02, "Incite": 0.0})
    (a.work / "wwd_build.tsv").write_text("Giant Growth\t-0.03\nIncite\t0.01\n", encoding="utf-8")
    st = _stack(phase4_loop.build_decode_flags(a, tmp_path / "g003" / "s0"))
    rows = (st / "build_values.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "name\twwd\tmeasured\tcolour"
    assert "Giant Growth\t0.020000\t0\t-0.030000" in rows and "Incite\t0.000000\t0\t0.010000" in rows


def test_refuses_without_a_dir(tmp_path, monkeypatch):
    a = _setup(tmp_path, monkeypatch, {})
    try:
        phase4_loop.build_decode_flags(a)
    except ValueError:
        return
    raise AssertionError("a build with no table directory must refuse")


def test_every_building_jvm_is_given_a_table_dir():
    """Each call in the loop passes the directory its table goes in: one without would refuse at the run's first
    eval, hours in, rather than at launch."""
    src = (ROOT / "tools" / "phase4_loop.py").read_text(encoding="utf-8")
    calls = re.findall(r"build_decode_flags\(\s*a\s*(,|\))", src)
    assert calls and all(c == "," for c in calls), "a build_decode_flags(a) call without a table directory"


def test_every_draftplay_the_loop_launches_builds_by_a_stack():
    """A DraftPlay command assembled without a stack would draft at random and build with Forge's builder: every
    DraftPlay command in the loop carries build_decode_flags or the frozen bundle's stack."""
    src = (ROOT / "tools" / "phase4_loop.py").read_text(encoding="utf-8")
    for m in re.finditer(r'jvm\.java_cmd\("forge\.azbridge\.DraftPlay", \[', src):
        body = src[m.end():src.index("]", src.index("-Daz.dumpdir", m.end()))]
        assert "build_decode_flags(" in body or "frozen_bundle_flags(" in body, src[m.start():m.start() + 200]
