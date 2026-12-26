"""What does the pilot ACTUALLY run with -- and does this run match it?

One file per pilot run, `checkpoints/<pilot_run>/pilot_config.json`, written by the loop after each
generation FROM THAT GENERATION'S OWN LOG: the settings lines the JVM printed (mulligan head and seat,
combat/hand solver seats, the solver value net's sha256, greedy, X modes) plus the resolved paths the
loop passed. Every tool that must reproduce the pilot reads it instead of carrying its own defaults,
and `guard()` compares a new run's printed settings against it and refuses on a mismatch.

*** WHY THIS EXISTS. *** The production configuration is assembled by the loop at launch and was
written down nowhere else. So a tool launched outside the loop could run something different and
nothing said so: the mulligan head is chosen at runtime as "the newest refresh", so several places
can each name a different head, and a flag the loop passes but Java defaults off (az.xexpand) is
invisible in a diff of launch commands. Hand-matching missed both on a whole corpus. The source of
truth here is what the JVM PRINTED it ran with -- not what anyone intended to pass.

    .venv\\Scripts\\python.exe -m tools.pilot_config show  checkpoints\\p5pilot\\pilot_config.json
    .venv\\Scripts\\python.exe -m tools.pilot_config check checkpoints\\p5pilot\\pilot_config.json logs\\p5vfit_b5.log
    .venv\\Scripts\\python.exe -m tools.pilot_config seed  checkpoints\\p5pilot logs\\p5pilot_g052.log --mull-head ... --solver-value ... --decklist ...
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (key, pattern) over the per-batch settings lines SelfPlay prints. Every key is POLICY-relevant: a
# different value means different games. Performance flags are deliberately absent -- they are verified
# behaviour-neutral, and a faster kernel must not fail the guard.
SETTINGS = [
    ("mulligan_head", r"^MULLIGAN HEAD (\S+?):"),
    ("mulligan_head_seat", r"^MULLIGAN HEAD: decides mulligans for net seat (-?\d+)"),
    ("combat_solver", r"^COMBAT SOLVER: declares combat for (.+?), budget (\d+) valuations"),
    ("hand_solver", r"^HAND SOLVER: mulligans for seat (-?\d+), discards for seat (-?\d+)"),
    ("solver_value_sha256", r"^SOLVER VALUE NET .*sha256 ([0-9a-f]{16,})"),
    ("greedy", r"^GREEDY: temperature (\S+?),"),
    ("x_modes", r"^X MODES: (.+)$"),
    ("opp_view", r"^OPP VIEW: (.+)$"),
    ("combat_roll", r"^COMBAT ROLL-FORWARD: (.+)$"),
    ("rollout_replays", r"^ROLLOUT: (\d+) deviation replays"),
]
# *** RETIRED SWITCHES: A FRAGMENT IS DROPPED ONLY IN THE STATE THE CODE NOW ALWAYS RUNS. *** When a switch is removed,
# its behaviour is either always on (its ON fragment is what every recorded pilot shows) or gone. A recorded line
# still carries the fragment; the build no longer prints it. Each entry is the exact text of the fragment in the state
# the code now runs; it is removed from both sides before comparing, so a pilot recorded in that state matches, and a
# pilot recorded in the OTHER state keeps its fragment and fails the guard loudly, as it must: it played differently.
RETIRED = {
    "opp_view": (" redeal=false", " meandraw=true", " meanlib=true"),   # redeal removed: it was off
    "x_modes": (" solverx=shadow",),   # XSolver (DamageAll X) removed: shadow mode played Forge's X
    "combat_roll": ("^ON, ", ", pruning ON", ", watcher gate per event"),   # ^ = only at the start of the line
}


def normalised(key: str, value):
    """`value` with the fragments of retired switches (in the state the code now always runs) removed."""
    if value is None:
        return None
    for frag in RETIRED.get(key, ()):
        if frag.startswith("^"):
            if value.startswith(frag[1:]):
                value = value[len(frag) - 1:]
        else:
            value = value.replace(frag, "", 1)
    return value


# Keys a run may LEGITIMATELY differ on from the pilot, per consumer. A value corpus has no rollouts.
VALUE_CORPUS_MAY_DIFFER = ("rollout_replays",)


def settings_from_log(log: Path, rc_source: Path | None = None) -> dict:
    """The settings a run printed. Absent lines are recorded as None, never guessed -- 'no mulligan head'
    and 'the line was not printed' must not look alike, so the guard treats None as a value."""
    text = Path(log).read_text(errors="replace").splitlines()
    out = {}
    for key, pat in SETTINGS:
        rx = re.compile(pat)
        val = None
        for line in text:
            m = rx.search(line)
            if m:
                val = " | ".join(m.groups())
                break
        out[key] = val
    if out["combat_roll"] is None:
        # Builds before the roll-forward existed printed no such line and had no roll-forward.
        out["combat_roll"] = "OFF"
    if out["x_modes"] is None:
        # Builds before 2026-09-23 did not print X MODES. Resolve them from the run-conditions line with
        # THAT era's defaults (xexpand 0, solverx shadow) -- which is exactly the default that hides the
        # difference: a run that passes nothing runs 0, while the loop passes az.xexpand=1.
        # The run-conditions line is printed ONCE at JVM start, into the shared serve log -- not into a
        # batch's own log. So look there, or in a corpus format.json, which records them permanently.
        rc = next((l for l in text if l.startswith("run conditions [")), None)
        if rc is None and rc_source is not None and Path(rc_source).exists():
            if str(rc_source).endswith(".json"):
                rc = "run conditions [" + ", ".join(json.loads(Path(rc_source).read_text()).get("run_conditions", [])) + "]"
            else:
                rc = next((l for l in Path(rc_source).read_text(errors="replace").splitlines()
                           if l.startswith("run conditions [")), None)
        if rc is not None:
            xe = re.search(r"az\.xexpand=([^,\]\s]+)", rc)
            sx = re.search(r"az\.solverx=([^,\]\s]+)", rc)
            out["x_modes"] = "xexpand=%s solverx=%s" % (xe.group(1) if xe else "0",
                                                       sx.group(1) if sx else "shadow")
    return out


def write(run_dir: Path, gen_log: Path, extra: dict, rc_source: Path | None = None) -> Path:
    cfg = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "from_log": str(gen_log),
           "settings": settings_from_log(gen_log, rc_source), "paths": {k: str(v) for k, v in extra.items()}}
    p = Path(run_dir) / "pilot_config.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=1))
    tmp.replace(p)
    return p


# *** THE PRODUCTION PILOT: what a tool runs when no --pilot-config is given, so a bare launch plays like production. ***
# Moved, in the same commit, when a new pilot is frozen.
PRODUCTION = Path(__file__).resolve().parents[1] / "checkpoints" / "an46d_pilot" / "pilot_config.json"


def resolve(path, root: Path = Path(__file__).resolve().parents[1]) -> Path:
    """A path recorded in a pilot config, absolute (recorded paths may be repo-relative)."""
    return Path(path) if Path(path).is_absolute() else root / path


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


# What the pilot's record holds that reaches the JVM as -D properties: the card matrix and index its policy net reads,
# the opponent prior its estimate starts from, and its X expansion. The judge's matrix is bound to the judge itself (its
# .bin.matrix sidecar), so it is not applied here.
JVM_PATHS = (("matrix", "az.matrix"), ("card_index", "az.cardindex"), ("opp_prior", "az.oppprior"),
             ("x_expand", "az.xexpand"))


def with_recorded_paths(paths: dict, jvm_flags: str) -> str:
    """`jvm_flags` plus -D<prop>=<the pilot's recorded path> for each of JVM_PATHS the flags do not set. A flag that sets
    one wins (an A/B arm on another matrix), and the override is printed beside the recorded value."""
    out = jvm_flags.strip()
    for key, prop in JVM_PATHS:
        v = paths.get(key)
        if not v:
            continue
        m = re.search(r"-D%s=(\S+)" % re.escape(prop), jvm_flags)
        if m:
            if m.group(1).strip('"') != v:
                print("pilot config: -D%s=%s from --jvm-flags overrides the pilot's %s" % (prop, m.group(1), v), flush=True)
            continue
        out = (out + " " if out else "") + "-D%s=%s" % (prop, v)
    return out


def compare(ref: dict, got: dict, may_differ=()) -> list[str]:
    """Settings that differ. A key the pilot's config does not record is skipped -- the config predates the setting,
    and the loop records it from the next generation on; a key it DOES record must match, absent included."""
    return ["%s: pilot=%r  this run=%r" % (k, ref.get(k), got.get(k))
            for k, _ in SETTINGS if k not in may_differ and ref.get(k) is not None
            and normalised(k, ref.get(k)) != normalised(k, got.get(k))]


def guard(ref_settings: dict, log: Path, may_differ=(), wait_s: float = 180.0, stop=None) -> list[str]:
    """Wait for a live run's settings lines to appear in its log, then compare. Returns the mismatches
    ([] = matches). `stop()` is called on a mismatch or if the lines never appear -- a run that cannot
    show what it is running must not be allowed to finish as if it matched."""
    deadline = time.time() + wait_s
    need = [k for k, _ in SETTINGS if k not in may_differ and ref_settings.get(k) is not None]
    got = {}
    while time.time() < deadline:
        if Path(log).exists():
            got = settings_from_log(log)
            if all(got.get(k) is not None for k in need):
                break
        time.sleep(3)
    bad = compare(ref_settings, got, may_differ)
    if bad and stop is not None:
        stop()
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show"); s.add_argument("config", type=Path)
    c = sub.add_parser("check"); c.add_argument("config", type=Path); c.add_argument("log", type=Path)
    c.add_argument("--value-corpus", action="store_true", help="allow the differences a value corpus has")
    c.add_argument("--rc", type=Path, default=None, help="serve log or corpus format.json holding run conditions")
    d = sub.add_parser("seed", help="write a pilot config from an existing generation's log")
    d.add_argument("run_dir", type=Path); d.add_argument("log", type=Path)
    d.add_argument("--mull-head", required=True); d.add_argument("--solver-value", required=True)
    d.add_argument("--decklist", required=True); d.add_argument("--weights", default="")
    d.add_argument("--rc", type=Path, default=None, help="serve log or corpus format.json holding run conditions")
    a = ap.parse_args()
    if a.cmd == "show":
        print(json.dumps(read(a.config), indent=1))
    elif a.cmd == "check":
        bad = compare(read(a.config)["settings"], settings_from_log(a.log, a.rc),
                      VALUE_CORPUS_MAY_DIFFER if a.value_corpus else ())
        print("MATCH" if not bad else "MISMATCH:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    else:
        p = write(a.run_dir, a.log, {"mull_head": a.mull_head, "solver_value": a.solver_value,
                                      "decklist": a.decklist, "weights": a.weights}, a.rc)
        print("wrote", p)
        print(json.dumps(read(p)["settings"], indent=1))


if __name__ == "__main__":
    main()
