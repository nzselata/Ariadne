"""Which lands would the builder give these decks' spells? Launch forge.azbridge.ConstructedBuild: each listed deck keeps
its spells and its sideboard, and its lands are re-picked among the mana teacher's options for exactly those spells by
the option net, the land count fixed at the deck size less the spells. Also the shared launcher of forge.azbridge entry
points on the project runtime (java_cmd, run_jvm, FORGE). Every resolved setting is written to <out>/run_config.json
before the launch.

    .venv\\Scripts\\python.exe -m tools.constructed_build --mana-only decks.txt --nets <dir> --mana-option-net <bin> \\
        --land-facts data/constructed/std_frf_2015/land_facts.tsv --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import jvm  # noqa: E402  the launcher: runtime, classpath, Forge home
from tools.agent_bundle import make_stack  # noqa: E402  the stack: one directory of nets and tables

FORGE = jvm.forge_home()
FMT = ROOT / "data" / "constructed" / "std_frf_2015"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mana-only", type=Path, required=True, help="a file of .dck paths, one per line")
    ap.add_argument("--nets", type=Path, required=True, help="holds builder_spell_cur.bin and builder_land_cur.bin")
    ap.add_argument("--mana-option-net", type=Path, required=True,
                    help="the option net that picks among the teacher's options (tools/mana_option_net.py export; "
                         "the stack's mana_option.bin)")
    ap.add_argument("--land-facts", type=Path, required=True,
                    help="tools/mana_solver.py facts: the mana teacher (the stack's land_facts.tsv)")
    ap.add_argument("--temp", type=float, default=1.0, help="the builder's temperature (0 = greedy)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--set", default="STD_FRF")
    ap.add_argument("--matrix", type=Path, default=FMT / "builder" / "card_matrix.bin")
    ap.add_argument("--universe", type=Path, default=FMT / "builder" / "draft_universe.bin")
    ap.add_argument("--xmx", default="4g")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")         # Forge's log carries characters the Windows console cannot encode
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    nets = {k: (a.nets / f"builder_{k}_cur.bin").resolve() for k in ("spell", "land")}
    for k, p in nets.items():
        if not p.exists():
            raise SystemExit(f"no {k} net at {p}")
    # what builds is one stack (-Daz.stack): the format's builders, matrix and universe, the option net and land facts
    st = make_stack(out / "stack", builder_spell=nets["spell"], builder_land=nets["land"], draft_matrix=a.matrix,
                    draft_universe=a.universe, mana_option=a.mana_option_net, land_facts=a.land_facts)
    props = {"az.repo": str(ROOT), "az.stack": str(st)}
    # ConstructedBuild's own parameters are program arguments (ToolArgs), not run-wide properties
    targs = [f"--manaonly={a.mana_only.resolve()}", f"--set={a.set}", f"--temp={a.temp}", f"--seed={a.seed}",
             f"--out={out}"]
    cmd = java_cmd("forge.azbridge.ConstructedBuild", props, a.xmx, targs)
    (out / "run_config.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                      "props": props, "cmd": cmd}, indent=1), encoding="utf-8")
    run_jvm(cmd, out / "build.log")


def java_cmd(main_class: str, props: dict, xmx: str = "4g", args=()) -> list[str]:
    """A forge.azbridge entry point on the project runtime, its run-wide settings as -D properties and a standalone
    tool's own parameters as program arguments after the main class (absolute paths: the JVM runs with the Forge
    install as its working directory)."""
    return jvm.java_cmd(main_class, [f"-D{k}={v}" for k, v in props.items()], xmx=xmx, home=FORGE, args=args)


def run_jvm(cmd: list[str], log_path: Path) -> None:
    """Run it in the Forge install, its output appended to log_path line by line (flushed) and echoed."""
    print("launch: " + " ".join(cmd), flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=FORGE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"{cmd[-1]} exited {rc}; see {log_path}")


if __name__ == "__main__":
    sys.exit(main())
