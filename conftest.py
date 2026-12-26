"""pytest bootstrap for the whole repo -- import path, markers, shared fixtures.

Two jobs:

1. ROOT ON ``sys.path``. Every module in this repo resolves its siblings with
   ``sys.path.insert(0, ROOT)`` and is run as ``python -m pkg.mod`` from the repo root. A conftest at
   the root does the same thing for pytest, so ``import mtg_az...`` works no matter which directory
   pytest was invoked from.

2. The ``data_root`` fixture: finds the gitignored ``data/`` tree, which lives only in the main
   checkout when tests are run from a git worktree.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def find_data_root() -> Path | None:
    """The ``data/`` tree, or None. It is gitignored, so a git WORKTREE does not have its own copy.

    Tests that use recorded fixtures (eval jsonl, catalog.json, embedding matrices) must run from
    either checkout, so fall back to the main working tree's ``data/`` when this one has none.
    """
    local = ROOT / "data"
    if local.is_dir():
        return local
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                cwd=ROOT, capture_output=True, text=True, timeout=10)
        if common.returncode == 0:
            main_tree = Path(common.stdout.strip()).parent
            if (main_tree / "data").is_dir():
                return main_tree / "data"
    except Exception:
        pass
    return None


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: plays real games or trains; minutes, not seconds")


@pytest.fixture(scope="session")
def data_root() -> Path:
    root = find_data_root()
    if root is None:
        pytest.skip("no data/ tree on this machine")
    return root
