"""Does a board of these cards hold an infinite loop for its controller within one main phase?

Runs forge.azbridge.LoopFinder over a case file, one case per line, ``name<TAB>card;card;...``. Each case's
permanents start untapped on seat 0's battlefield (a 0-toughness creature, an aura or a planeswalker in its hand, with
the rest of the non-permanents), with a floating pool of every colour and a basic-land library for both seats. The
finder searches seat 0's own actions on exact game copies and reports a LOOP when a state covers an earlier state on
its path and the segment repeats, each time covering the time before (see LoopFinder's javadoc).

Results are one TSV row per case, appended and flushed as each case finishes; a case already in --out is skipped, so a
killed run resumes. The JVM's output streams line by line to stdout and to <out>.log.

    .venv/Scripts/python.exe -m tools.loop_finder --cases data/loops/classic.tsv --out logs/loops/classic.tsv
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.jvm import JAVA_BIN as JDK, launch_flags   # noqa: E402  the project runtime: its JVM options are baked in


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, required=True, help="name<TAB>card;card;... per line")
    ap.add_argument("--out", type=Path, required=True, help="results TSV (appended; finished cases are skipped)")
    ap.add_argument("--depth", type=int, default=6, help="actions per run")
    ap.add_argument("--runs", type=int, default=4000, help="runs per case before giving up")
    ap.add_argument("--repeats", type=int, default=0,
                    help="extra repetitions a covering must survive (0: none; the stamp carries per-turn use limits)")
    ap.add_argument("--pool", type=int, default=0, help="floating mana of each colour (and colourless); 0 sizes the "
                                                         "pool from the case's own costs")
    ap.add_argument("--budget-ms", type=int, default=1000, help="a case's whole search, all setups together; past it "
                                                                "the case is UNKNOWN unless something was found")
    ap.add_argument("--res-cap", type=int, default=400,
                    help="stack resolutions after one action before it counts as a mandatory loop")
    ap.add_argument("--case-seconds", type=int, default=120, help="a case's search is abandoned after this")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8, help="cases searched at once, each on its own game thread")
    ap.add_argument("--trace", action="store_true", help="print every run and choice")
    ap.add_argument("--jvm-flags", default="", help="extra -D flags, whitespace-separated")
    ap.add_argument("--classes", type=Path, default=ROOT / "forge-bridge" / "out")
    ap.add_argument("--forge-home", type=Path, default=Path(r"C:\Users\Nadav\Documents\Forge-2.0.14"))
    a = ap.parse_args()
    jar = next(a.forge_home.glob("forge-gui-desktop-*-jar-with-dependencies.jar"))
    absp = lambda p: str(Path(p).resolve())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(JDK / "java"), "-Xmx8g",
           "-cp", f"{a.classes.resolve()};{a.forge_home / 'lib'}/*;{jar}",
           # the job's settings become one -Daz.run file (jvm.launch_flags), as for every launch
           *launch_flags([f"-Daz.repo={ROOT}", *(["-Daz.trace=looptrace"] if a.trace else []), "-Daz.threads=1",
                          *a.jvm_flags.split()], "forge.azbridge.LoopFinder"),
           "forge.azbridge.LoopFinder",
           # the finder's own parameters are program arguments (forge.azbridge.ToolArgs), not -D properties
           f"--cases={absp(a.cases)}", f"--out={absp(a.out)}", f"--depth={a.depth}", f"--runs={a.runs}",
           f"--repeats={a.repeats}", f"--pool={a.pool}", f"--res={a.res_cap}", f"--seed={a.seed}",
           f"--casems={a.case_seconds * 1000}", f"--threads={a.threads}", f"--budgetms={a.budget_ms}"]
    print("LAUNCH " + " ".join(cmd[1:]), flush=True)
    log_path = a.out.with_suffix(".log")
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write("LAUNCH " + " ".join(cmd) + "\n")
        log.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace", bufsize=1, cwd=str(a.forge_home))
        for ln in p.stdout:
            log.write(ln)
            log.flush()
            if (ln.startswith("[") or ln.startswith("LOOPFINDER") or a.trace or "Exception" in ln
                    or "ERROR" in ln):
                print(ln.rstrip("\n"), flush=True)
        rc = p.wait()
    print(f"exit {rc}; results {a.out}, full output {log_path}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
