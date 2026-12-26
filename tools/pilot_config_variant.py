"""What does a recorded pilot config look like with a different solver value net and opponent-estimate net? Writes a copy
of a pilot_config.json with exactly those two swapped, so the guard still checks every other setting of a run that uses
them.

The solver value net is identified in the settings by its sha256 (the guard compares the hash SelfPlay prints), and the
opponent-estimate net by the oppnet path inside the opp_view setting. Nothing else is touched.

    python -m tools.pilot_config_variant --from checkpoints/frf2eot8g/pilot_config.json \
        --out checkpoints/frf2eot8g_v4/pilot_config.json --solver-value <judge .bin> --oppnet <estimator java dir>
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--solver-value", type=Path, required=True)
    ap.add_argument("--oppnet", required=True, help="the estimator's java directory, as passed to -Daz.oppnet")
    a = ap.parse_args()
    cfg = json.loads(a.src.read_text(encoding="utf-8"))
    sha = hashlib.sha256(a.solver_value.read_bytes()).hexdigest()
    s = cfg["settings"]
    old_view = s["opp_view"]
    new_view, n = re.subn(r"oppnet=\S+", "oppnet=" + a.oppnet, old_view)
    assert n == 1, "opp_view has no single oppnet= entry: %r" % old_view
    s["solver_value_sha256"] = sha
    s["opp_view"] = new_view
    cfg["paths"]["solver_value"] = str(a.solver_value)
    cfg["variant_of"] = str(a.src)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print("wrote %s: solver value sha256 %s..., opp_view %s" % (a.out, sha[:16], new_view), flush=True)


if __name__ == "__main__":
    main()
