"""Which Java runtime runs every JVM in this repo, and which options does it start with?

The answer is the project runtime: a jlink image of the JDK with its JVM options baked in
(`jlink --add-options`), so ANY `java` launched from it -- a launcher, a probe, a hand-typed
command -- gets them without naming them. Launchers name only this runtime, never the options.
A JVM option that lives in a launcher is one somebody forgets to copy into the next launcher.

`JvmCheck` (Java) refuses to start a current entry point on a JVM without these options, so a
launch from the wrong JDK fails at once instead of running silently slower. An explicit option
on a command line still overrides a baked one; a collector comparison switches the baked one off
first (`-XX:-UseParallelGC -XX:+UseG1GC`, or HotSpot sees two collectors), which JvmCheck reads as deliberate.

    python -m tools.jvm build      # (re)build the image from SOURCE_JDK
    python -m tools.jvm show       # print the options the image resolves
    python -m tools.jvm selfplay --name X ...   # one SelfPlay JVM (tools/run_selfplay_java.ps1 forwards here)

Changing OPTIONS means rebuilding the image; `show` compares the image against OPTIONS.

*** EVERY JVM COMMAND LINE IS BUILT HERE. *** The runtime (`java_bin`), the bridge's classes (`bridge_classes`, which
honours AZ_BRIDGE_OUT), the Forge home that is also the JVM's working directory (`forge_home`; FModel resolves res/
against the process cwd, so every path a JVM receives must be absolute), the classpath (`classpath`), the command
(`java_cmd`) and the SelfPlay launch with its argfile (`selfplay_argfile`, `launch_selfplay`). A launcher that restates
one of these is the next one somebody forgets to update.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# The JDK the image is linked from (its jmods/), and the image every launcher runs.
SOURCE_JDK = Path(r"C:\Users\nadav\Documents\jdk-25")
RUNTIME = Path(r"C:\Users\nadav\Documents\jdk-25-az")
JAVA_BIN = RUNTIME / "bin"
JAVA = JAVA_BIN / "java.exe"

# Baked into the image. Why each one:
#   ParallelGC            -- a throughput collector; games allocate fast and short-lived, and pause
#                            latency does not matter to a batch job.
#   UseCompactObjectHeaders -- smaller objects: the game threads are bound by memory bandwidth.
#   --enable-native-access -- GpuNetJ calls cudart/cuBLAS/NVRTC through java.lang.foreign.
#   --add-modules vector  -- Net's SIMD kernels use jdk.incubator.vector.
OPTIONS = [
    "-XX:+UseParallelGC",
    "-XX:+UseCompactObjectHeaders",
    "--enable-native-access=ALL-UNNAMED",
    "--add-modules=jdk.incubator.vector",
]
# The -XX flags among OPTIONS, as HotSpot names them: `show` and the build check read these back.
XX_FLAGS = {"UseParallelGC": "true", "UseCompactObjectHeaders": "true"}

# *** EVERY PATH A JVM RECEIVES GOES THROUGH THE SPACE-FREE JUNCTION. *** The repo lives at ".../Magic AI"; a path with a
# space breaks every whitespace-split flag string (--jvm-flags) and jcmd/jfr arguments. The junction is the same tree.
REPO = Path(__file__).resolve().parents[1]
REPO_JUNCTION = Path(r"C:\Users\nadav\Documents\MagicAI")


def repo_path(p, *, split_safe: bool = True) -> str:
    """`p` (a path inside the repo) as a JVM receives it: through the junction, forward slashes. `split_safe` refuses
    a result that still holds a space (a file name with one), which a whitespace-split flag string would cut in two;
    False for a path that is not split on whitespace (a decklist line).

    *** THE SAME FILE, NOT THE SAME RELATIVE PATH. *** The junction points at the main tree, so the result is taken
    relative to the junction's target: a worktree's file (under .claude/worktrees/) keeps its worktree path, and a
    main-tree file named from a worktree stays the main tree's. Relative to this tree's own root, a worktree run would
    hand the JVM the main tree's copy of its own outputs."""
    rel = Path(p).resolve().relative_to(REPO_JUNCTION.resolve())
    out = (REPO_JUNCTION / rel).as_posix()
    if split_safe and " " in out:
        raise SystemExit(f"{p}: no space-free form for a JVM argument")
    return out


def java_bin() -> Path:
    """The bin dir every launch runs `java` from: the project runtime, or $AZ_JDK (another JDK's bin dir, for a
    deliberate comparison arm paired with an AZ_BRIDGE_OUT built by that JDK; JvmCheck lets a JVM from $AZ_JDK
    through)."""
    env = os.environ.get("AZ_JDK")
    return Path(env) if env else JAVA_BIN


def bridge_classes() -> Path:
    """The compiled bridge a launch runs: $AZ_BRIDGE_OUT (a different class directory, so new code can be compiled and
    smoke-tested while a long run's JVM still executes from forge-bridge/out; rebuilding out under a live JVM is the one
    thing never to do), else this tree's forge-bridge/out."""
    env = os.environ.get("AZ_BRIDGE_OUT")
    return Path(env) if env else REPO / "forge-bridge" / "out"


def forge_home() -> Path:
    """The Forge install every JVM runs in, and its working directory (tools/forge_paths owns the default)."""
    from tools.forge_paths import forge_home as _home
    return _home()


def forge_jar(home=None) -> Path:
    home = Path(home) if home is not None else forge_home()
    jars = sorted(home.glob("forge-gui-desktop-*-jar-with-dependencies.jar"))
    if not jars:
        raise SystemExit(f"no forge-gui-desktop-*-jar-with-dependencies.jar in {home}")
    return jars[0]


def classpath(classes=None, home=None) -> str:
    """The bridge's classes, then Forge's lib/*, then the Forge jar: the bridge's patched copies of Forge classes must
    shadow the jar's, so the jar comes last."""
    home = Path(home) if home is not None else forge_home()
    classes = bridge_classes() if classes is None else classes
    return f"{classes};{home / 'lib'}/*;{forge_jar(home)}"


def add_trace(flags: str, name: str, tracedir=None) -> str:
    """A whitespace-separated -D flag string with `name` (a trace, with its argument if it takes one: tracenet:attack)
    added to its -Daz.trace list (one list: a second -Daz.trace
    property would replace the first in the JVM, silently dropping its traces) and, if given, -Daz.tracedir set; a
    different -Daz.tracedir already there is refused rather than overridden."""
    toks = flags.split()
    tr = [i for i, t in enumerate(toks) if t.startswith("-Daz.trace=")]
    if tr:
        names = [n for n in toks[tr[0]].split("=", 1)[1].split(",") if n]
        # an entry is a name with its argument (tracenet:attack, spellprobe@6+8); one entry per name
        base = lambda e: e.split(":", 1)[0].split("@", 1)[0]
        if any(base(n) == base(name) and n != name for n in names):
            raise ValueError(f"-Daz.trace already names {base(name)} with another argument; {name} would be a second")
        toks[tr[0]] = "-Daz.trace=" + ",".join(names + ([] if name in names else [name]))
    else:
        toks.append(f"-Daz.trace={name}")
    if tracedir is not None:
        d = repo_path(tracedir)
        td = [t for t in toks if t.startswith("-Daz.tracedir=")]
        if td and td[0] != f"-Daz.tracedir={d}":
            raise ValueError(f"{td[0]} already set; {name} wants {d}")
        if not td:
            toks.append(f"-Daz.tracedir={d}")
    return " ".join(toks)


def launch_flags(flags: list, main: str) -> list:
    """The flags a JVM is launched with: a bundle named by -Daz.propsfile expanded into its settings, the pilot's files
    and settings as one pilot directory, the builder's settings folded into the stack, and every run setting -- the
    pilot and stack directories included -- in one -Daz.run file (tools/agent_bundle). Every launch in this repo goes
    through here, so a launch line -- a recorded resume line included -- may still name the per-setting keys; the JVM
    sees -Daz.run and the diagnostics (-Daz.trace, -Daz.tracedir, -Daz.audit)."""
    from tools.agent_bundle import expand_props, pilot_from_flags, run_from_flags, stack_from_flags
    return run_from_flags(stack_from_flags(pilot_from_flags(expand_props(list(flags)), main)))


def java_cmd(main: str, flags=(), *, xmx: str | None = None, classes=None, home=None, args=()) -> list[str]:
    """[java, -Xmx, -cp, <classpath>, *flags, main, *args]. Run it with cwd=`forge_home()` (or `home`)."""
    cmd = [str(java_bin() / "java")]
    if xmx:
        cmd.append(f"-Xmx{xmx}")
    flags = launch_flags([str(f) for f in flags], main)
    return cmd + ["-cp", classpath(classes, home), *flags, main, *[str(x) for x in args]]


# ---------------------------------------------------------------- the SelfPlay launch
# *** WHY THE SELFPLAY LAUNCH IS FIXED HERE. *** A measurement run launched from an inline argfile retyped per run could
# not be reproduced from its own artifacts (the decks were not recorded). The conditions below are the measurement:
#   cwd = Forge home     -- FModel resolves res/ against the process cwd (raw java otherwise dies with
#                           MissingResourceException on en-US)
#   absolute az.* paths  -- the cwd is Forge home, not the repo
#   fresh JVM per run    -- a reused JVM makes a run depend on its history (the serve mode trades that away)
#   fixed seed           -- with one thread the schedule is then fixed, which is what makes a clean run EXACTLY
#                           deterministic and lets a corpus diff replace an A/B

def resolve_deck(d: str, home=None) -> str:
    """A bare colour code is the M19 welcome deck (every recorded measurement names decks that way); a .dck path is
    taken as it is if it exists, else under res/quest/precons; anything else is a precon deck NAME."""
    precons = f"{Path(home) if home is not None else forge_home()}\\res\\quest\\precons"
    if re.fullmatch(r"[WUBRGC]{1,3}", d, re.IGNORECASE):
        return f"{precons}\\Core Set 2019 Welcome Deck {d}.dck"
    if d.lower().endswith(".dck"):
        return d if Path(d).exists() else f"{precons}\\{d}"
    return f"{precons}\\{d}.dck"


def selfplay_argfile(name: str, *, repo=None, games: int = 120, seed: int = 1, extra_flags: str = "",
                     deck0: str = "GW", deck1: str = "RG", deck_list: str = "", weights: str = "", serve: str = "",
                     xmx: str = "2g", main: str = "forge.azbridge.SelfPlay", home=None) -> list[str]:
    """The lines of a SelfPlay launch's argfile, in order (`java @argfile`)."""
    repo = str(repo if repo is not None else REPO)
    forge = str(Path(home)) if home is not None else os.environ.get("FORGE_HOME") or str(forge_home())
    d0, d1 = resolve_deck(deck0, forge), resolve_deck(deck1, forge)
    for d in (d0, d1):
        if not Path(d).exists():
            raise SystemExit(f"no deck at {d}")
    classes = os.environ.get("AZ_BRIDGE_OUT") or f"{repo}\\forge-bridge\\out"
    lines = [
        f"-Xmx{xmx}",
        f'-cp "{classes};{forge}\\lib\\*;{forge_jar(forge)}"',
        f'-Daz.repo="{repo}"',
        f'-Daz.cardindex="{repo}\\data\\card_index.txt"',
        f'-Daz.layoutspec="{repo}\\data\\encoder_layout.txt"',
        f'-Daz.weights="{weights}"' if weights else f'-Daz.weights="{repo}\\data\\az\\weights.bin"',
        f'-Daz.matrix="{repo}\\data\\az\\card_matrix.bin"',
        f'-Daz.corpus="{repo}\\data\\az\\c_{name}"',
    ]
    if deck_list:
        lines.append(f'-Daz.decklist="{deck_list}"')
    if serve:
        lines.append(f'-Daz.serve="{serve}"')
    lines += [x for x in re.split(r"\s+", extra_flags) if x]
    # the pilot's files and settings, the stack's settings and the job's settings (the defaults above and any the extra
    # flags name) become -Daz.pilot, -Daz.stack and -Daz.run (launch_flags)
    lines = lines[:2] + [f'-D{x[2:].split("=", 1)[0]}="{x.split("=", 1)[1]}"'
                         if x.startswith(("-Daz.pilot=", "-Daz.stack=", "-Daz.run=")) else x
                         for x in launch_flags(lines[2:], main)]
    lines.append(main)
    if main == "forge.azbridge.SelfPlay":
        lines += [f'"{d0}"', f'"{d1}"', str(games), str(seed)]
    # *** FORWARD SLASHES, BECAUSE A JAVA ARGFILE TREATS BACKSLASH AS AN ESCAPE. *** "-cp C:\...\out" reaches the JVM
    # with the separators eaten, so every class silently fails to resolve and the only symptom is ClassNotFoundException
    # on the main class, which reads as a stale build rather than a quoting bug. Java accepts / on Windows.
    return [ln.replace("\\", "/") for ln in lines]


def launch_selfplay(name: str, *, repo=None, serve: str = "", detach: bool = False, dry: bool = False,
                    **argfile_kw) -> int:
    """Start one SelfPlay JVM (or another entry point on the same classpath and flags, `main=`). One-shot: clears
    data/az/c_<name>, waits, raises on a non-zero exit, prints the throughput lines. `serve` + `detach`: returns once the
    JVM is started, its pid written to <serve>/server.pid (the caller drives it through cmd.properties). Writes
    logs/<name>.log and .err. `dry`: write the argfile, print its path and lines, start nothing. Returns the pid
    (detached) or the exit code."""
    repo = Path(repo if repo is not None else REPO)
    if detach and not serve:
        raise SystemExit("detach needs serve: a detached JVM is driven through its serve directory")
    lines = selfplay_argfile(name, repo=repo, serve=serve, **argfile_kw)
    corpus = repo / "data" / "az" / f"c_{name}"
    # In serve mode the corpus is named per BATCH in cmd.properties, so there is nothing to create or clear here, and
    # clearing one would delete a previous generation's data. A one-shot run starts clean: a stale corpus makes a
    # diff meaningless.
    if not serve and not dry:
        if corpus.exists():
            shutil.rmtree(corpus)
        corpus.mkdir(parents=True, exist_ok=True)
    (repo / "logs").mkdir(parents=True, exist_ok=True)
    argfile = Path(os.environ["TEMP"]) / f"selfplay_{name}.args"
    # ASCII: a BOM is read by java's argfile parser as part of the first option.
    argfile.write_bytes("".join(ln + "\r\n" for ln in lines).encode("ascii", errors="replace"))
    if dry:
        print(argfile, flush=True)
        for ln in lines:
            print(ln, flush=True)
        return 0
    jbin = java_bin()
    if not (jbin / "java.exe").exists():
        raise SystemExit(f"no java.exe at {jbin}")
    # $AZ_PROFILER: a profiler that starts the JVM, as "<its exe>|<its arguments before the program>" (Nsight Systems:
    # "<dir>/nsys.exe|profile --trace=cuda -o <report>"). A JVM started detached by Python is out of reach of a profiler
    # wrapped around Python, so it is wrapped here. Unset, java starts as always.
    cmd: list[str] | str = [str(jbin / "java.exe"), f"@{argfile}"]
    if os.environ.get("AZ_PROFILER"):
        exe, pargs = (os.environ["AZ_PROFILER"].split("|", 1) + [""])[:2]
        cmd = f'"{exe}" {pargs} "{jbin}\\java.exe" @{argfile}'
        print(f"PROFILER: {exe} {pargs}", file=sys.stderr, flush=True)
    env = dict(os.environ, PATH=f"{jbin};{os.environ.get('PATH', '')}")
    forge = os.environ.get("FORGE_HOME") or str(forge_home())
    log = repo / "logs" / f"{name}.log"
    # Both streams go to files at the process level, never through a pipe: a detached JVM would hold a pipe's handles,
    # and a reader waiting for EOF would wait for the server it asked to stay up.
    with open(log, "wb") as out, open(log.with_suffix(".err"), "wb") as err:
        p = subprocess.Popen(cmd, cwd=forge, env=env, stdout=out, stderr=err)
    if detach:
        (Path(serve) / "server.pid").write_bytes(f"{p.pid}\r\n".encode("ascii"))
        return p.pid
    rc = p.wait()
    if rc != 0:
        raise SystemExit(f"SelfPlay exited {rc} -- see {log.with_suffix('.err')}")
    print(f"--- {name} ---", flush=True)
    pat = re.compile(r"games/s|decisions/s|enum cache|enumscope/rollup|TOTAL", re.IGNORECASE)
    for ln in log.read_text(errors="replace").splitlines():
        if pat.search(ln):
            print(ln, flush=True)
    return rc


def resolved_flags(java: Path = JAVA) -> dict[str, tuple[str, str]]:
    """{flag: (value, origin)} for XX_FLAGS as `java` resolves them; origin 'jimage' = baked in."""
    r = subprocess.run([str(java), "-XX:+PrintFlagsFinal", "-version"], capture_output=True, text=True, timeout=60)
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1] in XX_FLAGS:
            out[parts[1]] = (parts[3], line.rsplit("{", 1)[-1].rstrip("}"))
    return out


def check(java: Path = JAVA) -> list[str]:
    """Problems with the runtime at `java`; empty when every baked option resolves as intended."""
    if not java.exists():
        return [f"no runtime at {java} -- run: python -m tools.jvm build"]
    got = resolved_flags(java)
    bad = []
    for flag, want in XX_FLAGS.items():
        val, origin = got.get(flag, ("missing", ""))
        if val != want or origin != "jimage":
            bad.append(f"{flag}={val} ({origin or 'no origin'}), want {want} from the image")
    return bad


def build() -> None:
    jmods = SOURCE_JDK / "jmods"
    if not jmods.is_dir():
        sys.exit(f"no jmods at {jmods}: the image is linked from a full JDK")
    modules = ",".join(sorted(p.stem for p in jmods.glob("*.jmod")))
    tmp = RUNTIME.with_name(RUNTIME.name + ".building")
    if tmp.exists():
        sys.exit(f"{tmp} exists (an interrupted build?); move it aside first")
    cmd = [str(SOURCE_JDK / "bin" / "jlink.exe"), "--module-path", str(jmods), "--add-modules", modules,
           "--add-options=" + " ".join(OPTIONS),
           # the class-data-sharing archive the full JDK ships (and one per header layout): without it every
           # JVM parses the JDK classes afresh at startup
           "--generate-cds-archive", "--output", str(tmp)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    bad = check(tmp / "bin" / "java.exe")
    if bad:
        sys.exit("built image does not resolve its options:\n  " + "\n  ".join(bad) + f"\nleft at {tmp}")
    if RUNTIME.exists():
        # Never delete a runtime a live JVM may be executing from: set it aside instead.
        old = RUNTIME.with_name(f"{RUNTIME.name}.old-{time.strftime('%Y%m%d_%H%M%S')}")
        RUNTIME.rename(old)
        print(f"previous image moved to {old}", flush=True)
    tmp.rename(RUNTIME)
    print(f"runtime ready: {JAVA}", flush=True)


def show() -> None:
    print(f"runtime {JAVA}")
    print("options baked in:", " ".join(OPTIONS))
    if JAVA.exists():
        for flag, (val, origin) in resolved_flags().items():
            print(f"  {flag} = {val}  ({origin})")
    bad = check()
    print("OK" if not bad else "PROBLEMS:\n  " + "\n  ".join(bad))
    if bad:
        sys.exit(1)


def main() -> None:
    sys.path.insert(0, str(REPO))       # tools.forge_paths, when run as a file
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="(re)build the image from SOURCE_JDK")
    sub.add_parser("show", help="print the options the image resolves")
    sp = sub.add_parser("selfplay", help="launch one SelfPlay JVM (tools/run_selfplay_java.ps1 forwards here)")
    sp.add_argument("--name", required=True, help="writes logs/<name>.log and, one-shot, data/az/c_<name>/")
    sp.add_argument("--games", type=int, default=120)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--extra-flags", default="", help="-D flags, whitespace-separated (no paths with spaces)")
    sp.add_argument("--deck0", default="GW")
    sp.add_argument("--deck1", default="RG")
    sp.add_argument("--deck-list", default="", help="a file of deck paths, one per line, for a round robin")
    sp.add_argument("--weights", default="", help="instead of data/az/weights.bin")
    sp.add_argument("--serve", default="", help="a serve directory: one JVM that plays batch after batch")
    sp.add_argument("--detach", action="store_true", help="return once the serving JVM is started")
    sp.add_argument("--xmx", default="2g")
    sp.add_argument("--main", default="forge.azbridge.SelfPlay",
                    help="another entry point on the same classpath and flags (e.g. forge.azbridge.StateProbe)")
    sp.add_argument("--dry", action="store_true", help="write and print the argfile, start nothing")
    sp.add_argument("--repo", default=str(REPO), help="the tree whose data/, logs/ and bridge the run uses")
    pp = sub.add_parser("flags", help="print, one per line, the flags a launch's -D flags become (launch_flags): for "
                                      "launchers outside Python (tools/play_vs_agent.ps1, tools/bench_parallel.ps1)")
    pp.add_argument("--main", default="forge.azbridge.SelfPlay", help="the entry point the flags are for")
    pp.add_argument("flags", nargs="+", help="-Daz.<name>=<value> flags")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "show":
        show()
    elif a.cmd == "flags":
        for f in launch_flags(a.flags, a.main):
            print(f, flush=True)
    else:
        r = launch_selfplay(a.name, games=a.games, seed=a.seed, extra_flags=a.extra_flags, deck0=a.deck0,
                            deck1=a.deck1, deck_list=a.deck_list, weights=a.weights, serve=a.serve, detach=a.detach,
                            xmx=a.xmx, main=a.main, dry=a.dry, repo=a.repo)
        if a.detach and not a.dry:
            print(f"SERVER_PID={r}", flush=True)


if __name__ == "__main__":
    main()
