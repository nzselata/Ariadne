"""AzKnown.java (every -Daz.* name the bridge reads, which AzFlags refuses launches against) must match the sources."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_az_registry_is_current():
    r = subprocess.run([sys.executable, "-m", "tools.gen_az_registry", "--check"], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr
