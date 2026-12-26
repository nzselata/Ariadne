"""What does every card look like as Forge BUILDS it (keywords expanded into the triggers, statics, replacements and
abilities Forge makes for them in Java)? Runs the Java CardDump inside LoopFinder's game host and writes one JSON line per
card name; resumes a killed dump (cards already in the file are skipped).

    .venv\\Scripts\\python.exe -m tools.card_dump --out data/card_dump.jsonl
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import jvm  # noqa: E402
from tools.constructed_build import FORGE  # noqa: E402

JUNCTION = Path(r"C:\Users\nadav\Documents\MagicAI")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/card_dump.jsonl"))
    a = ap.parse_args()
    # every path a JVM receives is absolute and space-free (Forge runs with its home as cwd)
    out = (JUNCTION / a.out).resolve() if not a.out.is_absolute() else a.out
    print(f"out {out}", flush=True)
    r = subprocess.run(jvm.java_cmd("forge.azbridge.LoopFinder", xmx="4g", home=FORGE,
                                args=[f"--carddump={str(out).replace(chr(92), '/')}"]), cwd=FORGE)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
