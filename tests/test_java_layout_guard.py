"""Does the JAVA side agree with Python about the encoder layout, and does the check bite?

A Java encoder that drifts from Python's layout -- fewer zones, a narrower scalar block, missing
per-card features -- makes every in-JVM evaluation compute a different function than the trained
net. An earlier one did exactly that. Nothing raised -- shapes
matched, numbers were plausible -- and the encoder was deleted rather than fixed.

`forge.azbridge.EncoderLayout` compares Java's compiled-in slot names against
`data/encoder_layout.txt`, which is generated from `mtg_az/encoding.py`. These tests run it three
ways: agreeing, with a slot RENAMED, and with a slot INSERTED (which shifts every slot after it --
that failure in miniature).

*** THE FAILING CASES ARE THE POINT. *** A guard that has only ever been seen passing is evidence of
nothing, and this one protects against a failure whose entire signature is that nothing happens.

Skips when the JDK or the built classes are absent, like the other bridge-dependent tests.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "forge-bridge" / "out"
SPEC = ROOT / "data" / "encoder_layout.txt"
sys.path.insert(0, str(ROOT))
from tools.jvm import JAVA_BIN as JDK  # noqa: E402
FORGE_JAR = Path(os.environ.get("FORGE_HOME", r"C:\Users\Nadav\Documents\Forge-2.0.14")) / \
    "forge-gui-desktop-2.0.14-SNAPSHOT-jar-with-dependencies.jar"


def _java() -> str | None:
    cand = JDK / "java.exe"
    if cand.exists():
        return str(cand)
    return shutil.which("java")


pytestmark = pytest.mark.skipif(
    not (_java() and (OUT / "forge" / "azbridge" / "EncoderLayout.class").exists()
         and SPEC.exists() and FORGE_JAR.exists()),
    reason="needs a JDK, a built forge-bridge, the Forge jar and a generated layout spec")


def _run(spec: Path) -> subprocess.CompletedProcess:
    cp = f"{OUT};{FORGE_JAR}"
    return subprocess.run([_java(), "-cp", cp, "forge.azbridge.EncoderLayout", str(spec)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=120)


def test_java_agrees_with_python():
    r = _run(SPEC)
    assert r.returncode == 0, (
        f"Java's encoder layout disagrees with Python's:\n{r.stdout}\n{r.stderr}")
    assert "layout OK" in r.stdout


def test_a_renamed_slot_is_caught(tmp_path):
    lines = SPEC.read_text(encoding="utf-8").split("\n")
    bad = tmp_path / "renamed.txt"
    bad.write_text("\n".join("scalar\t3\tRENAMED" if l.startswith("scalar\t3\t") else l
                             for l in lines), encoding="utf-8", newline="\n")
    r = _run(bad)
    assert r.returncode != 0, "a renamed slot was accepted"
    assert "MISMATCH" in r.stderr and "slot 3" in r.stderr


def test_an_inserted_slot_is_caught(tmp_path):
    """The August failure in miniature: one slot inserted, everything after it shifted by one.
    No shape changes, so nothing downstream would notice."""
    out = []
    for line in SPEC.read_text(encoding="utf-8").split("\n"):
        if line.startswith("scalar\t"):
            _, i, name = line.split("\t")
            i = int(i)
            if i == 5:
                out.append("scalar\t5\tINSERTED")
            out.append(f"scalar\t{i + (1 if i >= 5 else 0)}\t{name}")
        else:
            out.append(line)
    bad = tmp_path / "inserted.txt"
    bad.write_text("\n".join(out), encoding="utf-8", newline="\n")
    r = _run(bad)
    assert r.returncode != 0, "an inserted slot was accepted; every slot after it now means "
    assert "MISMATCH" in r.stderr


def test_a_missing_spec_fails_loudly(tmp_path):
    """Absent is not 'fine'. The Java encoder cannot verify itself without the spec, and silently
    proceeding is how the last one drifted."""
    r = _run(tmp_path / "does_not_exist.txt")
    assert r.returncode != 0
    assert "cannot read encoder layout spec" in r.stderr
