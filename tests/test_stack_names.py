"""Do tools/agent_bundle.py (STACK_NAMES) and forge.azbridge.Stack agree on every stack file name? A name only one side knows is a file one
side writes and the other never reads: the JVM would run with that part silently off."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import agent_bundle as ab  # noqa: E402


def test_python_and_java_name_the_same_files():
    src = (ROOT / "forge-bridge/src/forge/azbridge/Stack.java").read_text(encoding="utf-8")
    consts = dict(re.findall(r'static final String (\w+) = "([^"]+)";', src))
    files_body = re.search(r"static final String\[\] FILES = \{(.*?)\};", src, re.S).group(1)
    java_files = {consts[n] for n in re.findall(r"\b([A-Z_]+)\b", files_body)}
    assert java_files == set(ab.STACK_NAMES.values())
    assert consts["MANIFEST"] == ab.STACK_MANIFEST


def test_make_links_records_and_keeps(tmp_path):
    a = tmp_path / "a.bin"
    a.write_bytes(b"drafter")
    u = tmp_path / "u.bin"
    u.write_bytes(b"universe")
    dst = ab.make_stack(tmp_path / "s", drafter=a, draft_universe=u)
    man = (dst / ab.STACK_MANIFEST).read_text(encoding="utf-8")
    assert (dst / "drafter.bin").read_bytes() == b"drafter" and ab.sha256(a) in man
    mtime = (dst / ab.STACK_MANIFEST).stat().st_mtime_ns
    ab.make_stack(tmp_path / "s", drafter=a, draft_universe=u)            # unchanged sources: kept as it is
    assert (dst / ab.STACK_MANIFEST).stat().st_mtime_ns == mtime
    b = tmp_path / "b.bin"
    b.write_bytes(b"another drafter")
    ab.make_stack(tmp_path / "s", drafter=b, draft_universe=u)            # a changed source: rebuilt
    assert (dst / "drafter.bin").read_bytes() == b"another drafter"


def test_python_and_java_name_the_same_pilot_files():
    src = (ROOT / "forge-bridge/src/forge/azbridge/Pilot.java").read_text(encoding="utf-8")
    consts = dict(re.findall(r'static final String (\w+) = "([^"]+)";', src))
    files_body = re.search(r"static final String\[\] FILES = \{(.*?)\};", src, re.S).group(1)
    dirs_body = re.search(r"static final String\[\] DIRS = \{(.*?)\};", src, re.S).group(1)
    assert {consts[n] for n in re.findall(r"\b([A-Z_]+)\b", files_body)} == set(ab.PILOT_NAMES.values())
    assert {consts[n] for n in re.findall(r"\b([A-Z_]+)\b", dirs_body)} == set(ab.PILOT_DIRS.values())
    assert consts["MANIFEST"] == ab.PILOT_MANIFEST


def test_make_pilot_links_records_and_keeps(tmp_path):
    net = tmp_path / "n.bin"
    net.write_bytes(b"net")
    est = tmp_path / "est"
    est.mkdir()
    (est / "pool.bin").write_bytes(b"pool")
    dst = ab.make_pilot(tmp_path / "p", settings={"handzone": True}, net=net, oppnet=est)
    man = __import__("json").loads((dst / ab.PILOT_MANIFEST).read_text(encoding="utf-8"))
    assert man["files"] == {"pilot.bin": ab.sha256(net), "oppnet/pool.bin": ab.sha256(est / "pool.bin")}
    assert man["settings"] == {"handzone": "True"}
    mtime = (dst / ab.PILOT_MANIFEST).stat().st_mtime_ns
    ab.make_pilot(tmp_path / "p", settings={"handzone": True}, net=net, oppnet=est)    # unchanged: kept
    assert (dst / ab.PILOT_MANIFEST).stat().st_mtime_ns == mtime
    ab.make_pilot(tmp_path / "p", settings={"handzone": False}, net=net, oppnet=est)   # a changed setting: rebuilt
    assert __import__("json").loads((dst / ab.PILOT_MANIFEST).read_text(encoding="utf-8"))["settings"] == {"handzone": "False"}
