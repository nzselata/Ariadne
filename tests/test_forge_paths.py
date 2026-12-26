"""``tools.forge_paths`` -- the one definition of where Forge's resource tree is.

Many modules each hardcoded the **2.0.02** install's ``res/`` while the JVMs run **2.0.14**, so
the Python side fed decks and editions from one Forge version into a JVM running another. It went
unnoticed for the worst possible reason: both installs exist on this machine, so nothing threw.

The check that matters is ``cardsfolder_source()``. 2.0.02 ships one ``cardsfolder.zip``; 2.0.14
ships 30 unzipped directories and NO zip. ``card_features.load_multiface_costs`` opened the zip
inside ``except (OSError, BadZipFile): multiface = {}``, so pointing it at 2.0.14 without teaching
it about directories silently zeroes 17 of the 49 structured slots (has_alt_cost, cmc2, generic2,
pips2, types2) for every split/adventure/modal card -- while STRUCTURED_DIM stays 49 and every shape
check and checkpoint load still passes. A None return here is that degradation, one call site away.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import forge_paths  # noqa: E402

# Forge is not a pip dependency; a checkout on a machine without it should skip, not fail.
pytestmark = pytest.mark.skipif(not forge_paths.res().is_dir(),
                                reason=f"no Forge install at {forge_paths.forge_home()}")


def test_resolved_resource_dirs_exist():
    for name in ("EDITIONS_DIR", "RANKINGS_DIR", "PRECONS_DIR"):
        path = getattr(forge_paths, name)
        assert path.is_dir(), f"forge_paths.{name} -> {path} does not exist"


def test_cardsfolder_source_is_never_none():
    src = forge_paths.cardsfolder_source()
    assert src is not None, (
        f"cardsfolder_source() found neither {forge_paths.cardsfolder_dir()}/cardsfolder.zip nor "
        f"the unzipped directory -- multiface cost parsing would silently return {{}} and zero 17 "
        f"of the 49 structured card-feature slots")
    assert src.is_dir() or src.suffix == ".zip", f"cardsfolder_source() -> {src}, neither zip nor dir"
    assert src.exists()


def test_require_raises_with_context_for_a_missing_path():
    """`require` is the loud-failure path; it must not degrade into a bare FileNotFoundError."""
    missing = forge_paths.res() / "definitely-not-a-real-forge-resource"
    with pytest.raises(FileNotFoundError) as exc:
        forge_paths.require(missing, "a made-up resource")
    assert "a made-up resource" in str(exc.value)


def test_forge_home_honours_the_environment(monkeypatch: pytest.MonkeyPatch):
    """Every JVM launch exports FORGE_HOME; the Python side must resolve the same tree."""
    monkeypatch.setenv("FORGE_HOME", r"C:\somewhere\else")
    assert forge_paths.forge_home() == Path(r"C:\somewhere\else")
    monkeypatch.delenv("FORGE_HOME")
    assert forge_paths.forge_home() == forge_paths.DEFAULT_FORGE_HOME
