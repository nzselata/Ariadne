"""Where Forge's resource tree is. ONE definition, derived from FORGE_HOME.

Twelve modules each hardcoded ``C:\\Users\\Nadav\\Documents\\Forge\\res\\...`` -- the **2.0.02**
install. The JVMs run 2.0.14 (``FORGE_HOME`` points at it, and ``build.cmd`` stamps the jar the
classes were built against), so the Python side was feeding decks and editions from one Forge
version into a JVM running another. Nothing broke,
because both installs happen to exist on this machine -- which is exactly why it went unnoticed, and
exactly what makes it dangerous: the day 2.0.02 is deleted, twelve tools break at once.

Do not re-derive these paths at a call site.

**The two trees are not interchangeable.** Verified 2026-08-03:

* ``res/cardsfolder`` -- 2.0.02 ships a single ``cardsfolder.zip``; 2.0.14 ships **30 unzipped
  directories and no zip**. ``card_features.load_multiface_costs`` opened the zip inside
  ``except (OSError, BadZipFile): multiface = {}``, so pointing it at 2.0.14 without teaching it
  about directories would silently zero 17 of the 49 structured slots (``has_alt_cost``, ``cmc2``,
  ``generic2``, ``pips2``, ``types2``) for every split/adventure/modal card, while ``STRUCTURED_DIM``
  stayed 49 and every shape check and checkpoint load still passed. Use `cardsfolder_source()`,
  which returns whichever form exists.
* 2.0.14 has *more* content (more editions, more precons). For the decks we actually
  evaluate on this is safe: all 10 ``Core Set 2019 Welcome Deck*.dck`` are byte-identical across the
  installs once line endings are normalised (CRLF vs LF), so switching does not invalidate any past
  eval. Re-check this if the eval deck set ever changes.
"""
from __future__ import annotations

import os
from pathlib import Path

# The install the JVMs run. Kept in sync with tools/run_selfplay_java.ps1's FORGE_HOME default by
# hand -- if that changes, change this. Overridable by the FORGE_HOME environment variable, which is
# what every JVM launch already sets, so a shell that can start one resolves the same tree here.
DEFAULT_FORGE_HOME = Path(r"C:\Users\Nadav\Documents\Forge-2.0.14")

# The superseded 2.0.02 install. Named ONLY so the error message below can point at it: if someone's
# environment still has FORGE_HOME unset and 2.0.14 missing, saying "you may be thinking of this
# other directory" beats a bare FileNotFoundError.
LEGACY_FORGE_HOME = Path(r"C:\Users\Nadav\Documents\Forge")


def forge_home() -> Path:
    """FORGE_HOME if set, else the 2.0.14 install. Not validated -- see `require`."""
    env = os.environ.get("FORGE_HOME")
    return Path(env) if env else DEFAULT_FORGE_HOME


def res() -> Path:
    return forge_home() / "res"


def editions_dir() -> Path:
    return res() / "editions"


def rankings_dir() -> Path:
    return res() / "draft" / "rankings"


def precons_dir() -> Path:
    return res() / "quest" / "precons"


def cardsfolder_dir() -> Path:
    return res() / "cardsfolder"


def cardsfolder_source() -> Path | None:
    """The card-script source: ``cardsfolder.zip`` if this install ships one, else the directory.

    Returns None when neither exists, so a caller can fail LOUDLY rather than degrade into empty
    multiface data. See the module docstring for what that degradation costs.
    """
    zipped = cardsfolder_dir() / "cardsfolder.zip"
    if zipped.exists():
        return zipped
    if cardsfolder_dir().is_dir():
        return cardsfolder_dir()
    return None


def require(path: Path, what: str = "") -> Path:
    """Return `path`, or raise with enough context to fix it. Use at the point of USE, not import.

    Import-time validation would make every tool that merely imports a module touching Forge fail on
    a machine without Forge -- including tools that never read a Forge file.
    """
    if path.exists():
        return path
    hint = ""
    if not forge_home().exists():
        hint = (f"\n  FORGE_HOME resolves to {forge_home()}, which does not exist."
                f"\n  Set FORGE_HOME, or install Forge there."
                + (f"\n  (A superseded 2.0.02 install exists at {LEGACY_FORGE_HOME}; do NOT point at "
                   f"it -- the JVMs run 2.0.14.)" if LEGACY_FORGE_HOME.exists() else ""))
    raise FileNotFoundError(f"Forge resource not found{': ' + what if what else ''}: {path}{hint}")


# Module-level aliases for the common call sites. Evaluated at import, which is fine because they are
# pure path arithmetic -- nothing here touches the filesystem until `require` or an actual read.
EDITIONS_DIR = editions_dir()
RANKINGS_DIR = rankings_dir()
PRECONS_DIR = precons_dir()
