"""Agent against Forge's draft bots, in both directions.

Two asymmetric questions, and neither is answered by the other:

Run at BOTH temperatures. T=1 is the policy that GENERATES the corpus -- it is what mu is, so it
is the strength R-NaD is actually learning from -- and T=0 is the policy the net represents. The
GAP between them is a result in its own right: a large one means the net knows more than its own
collection distribution shows.

  1 v 7   one agent seat, seven stock Forge bots. "Can it out-draft the field?" The agent sees a
          normal pod: seven opponents drafting coherently and passing it real signal.
  7 v 1   seven agent seats, one Forge bot. "Can the field be exploited by a known-good drafter?"
          The Forge bot now sits in a pod whose signals are the agent's, and if the agent's policy
          is exploitable this is where it shows -- the bot's share goes UP, not down.

*** THE IDEAL RESULT IS NOT "THE AGENT WINS BOTH". ***
It is `agent share > forge share` in the 1v7 AND `forge share <= 1/8` in the 7v1. A policy can win
1v7 by being merely different -- seven bots that all want the same cards leave a lane open -- and
that shows up as the 7v1 collapsing, because a lane cannot be open when seven seats are looking
for it.

A non-agent seat falls through to Forge's own CardRanker for picks and LimitedDeckBuilder for its
deck, so it is the stock bot unchanged. The agent seats use both nets.

    .venv\\Scripts\\python.exe -m tools.draft_eval_vs_forge --set M10 --block "Magic 2010" --pods 12
"""
from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import jvm   # noqa: E402  the launcher: runtime, classpath, Forge home
from mtg_az.pair_score import draft_shares   # noqa: E402  the eval-log reader


def _bundle_stack_flags(bundle: Path, stack_dir: Path) -> list[str]:
    """A served bundle as this eval's stack (agent_bundle.stack_from_bundle, at `stack_dir`) and its build settings
    (phase4_loop.bundle_settings; imported here only when asked for: the loop module is heavy)."""
    from tools.agent_bundle import stack_from_bundle
    from tools.phase4_loop import bundle_settings, repo_path
    return [f"-Daz.stack={repo_path(stack_from_bundle(bundle, stack_dir))}", *bundle_settings(bundle)]


def arm(args, seats: str, temp: float, label: str) -> dict:
    forge = Path(args.forge_home)
    cmd = jvm.java_cmd("forge.azbridge.DraftPlay", [
        f"-Daz.repo={ROOT}",
        f"-Daz.pods={args.pods}", f"-Daz.gpp={args.gpp}",
        f"-Daz.block={args.block}", f"-Daz.set={args.set}",
        f"-Daz.seed={args.seed}",
        f"-Daz.drafttemp={temp}",
        f"-Daz.gamecapsec={args.game_timeout // 1000}", f"-Daz.threads={args.rrthreads}",
        f"-Daz.agentseats={seats}",
        # FULL STACK vs FULL STACK (gameplay plan, Phase 3c): our pilot plays the agent seats' games, Forge's AI
        # plays Forge's. Without --pilot-weights both sides are Forge-piloted (the draft-only eval, as before).
        # the pilot's card matrix; the drafter and builders read the stack's own
        *([f"-Daz.oppprior={args.opp_prior}"] if args.opp_prior else []),
        *([f"-Daz.pilotweights={args.pilot_weights}", f"-Daz.cardindex={args.card_index}",
           f"-Daz.pilotmatrix={args.matrix}"] if args.pilot_weights else []),
        *([f"-Daz.pilotsolvervalue={args.pilot_solver_value}"] if args.pilot_weights and args.pilot_solver_value else []),
        *([f"-Daz.pilotmullhead={args.pilot_mull_head}"] if args.pilot_weights and args.pilot_mull_head else []),
        # one directory per arm: both arms write the same file names (podN_seatK.deck.txt, games.tsv), and the
        # JVM's cwd is the Forge home, so the path must be absolute
        *([f"-Daz.dumpdir={(args.dump_dir / f'{args.set}_{label}'.replace(' ', '_').replace('@', '')).resolve().as_posix()}"]
          if args.dump_dir else []),
        # the served bundle's build settings (shape pass, re-query, colour terms, the limited mana solver), before
        # --jvm-flags so a flag given there is the one the JVM keeps
        *(_bundle_stack_flags(args.build_bundle.resolve(), args.stack_dir) if args.build_bundle else []),
        *args.jvm_flags.split(),
    ], xmx=args.xmx, classes=args.classes, home=forge)
    # *** STREAMED, LINE BY LINE, AS THE JVM PRODUCES IT. *** An arm is minutes to hours of games, and
    # capturing its output until exit meant a killed or hung arm left NOTHING: no log, no way to tell a
    # slow arm from a stuck one. Every line goes to the arm's own file as it arrives (flushed), the
    # result lines are parsed as they arrive, and a progress line is printed on a clock -- including
    # when the JVM has gone silent, which is exactly the case a stall has to be told apart from.
    tag = f"{args.set}_{label}".replace(" ", "_").replace("@", "")
    # The loop copies every line containing "@T" out of this log as the eval's RESULT; progress lines
    # must not look like one.
    who = label.replace(" @", " ")
    log = ROOT / "logs" / f"eval_arm_{tag}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    out = {"label": label, "temp": temp}
    started = pods = 0
    t0 = last = time.time()
    last_line_at = t0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1, cwd=str(forge))
    lines: queue.Queue = queue.Queue()

    def pump():
        for ln in p.stdout:
            lines.put(ln)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        while True:
            try:
                ln = lines.get(timeout=5.0)
            except queue.Empty:
                ln = ""
            if ln is None:
                break
            now = time.time()
            if ln:
                last_line_at = now
                f.write(ln)
                f.flush()
                line = ln.rstrip("\n")
                if "deck capabilities registered" in line:
                    started += 1                      # printed once per game as it starts
                if re.match(r"pod \d+: shares", line):
                    pods += 1
                # the shares (best-of-3: also over MATCHES, which take precedence over games) and UNFINISHED
                out.update(draft_shares(line))
                # PODRESULTS: whether the arm resumed a stopped run's matches (-Daz.dumpdir's pod_results.tsv)
                if line.startswith(("AGENT seats", "FORGE seats", "UNFINISHED:", "draft+build:", "PODRESULTS")):
                    print(f"  [{who}] {line}", flush=True)
            if now - last >= 60.0:
                last = now
                quiet = now - last_line_at
                print(f"  [{who}] {now - t0:.0f} s: ~{started} games started, {pods} pods reported"
                      + (f"; NO OUTPUT for {quiet:.0f} s" if quiet >= 60.0 else ""), flush=True)
    rc = p.wait()
    print(f"  [{who}] finished in {time.time() - t0:.0f} s: ~{started} games started, exit {rc}; "
          f"full output {log}", flush=True)
    if rc != 0:
        # The FULL output is already on disk: Forge prints thousands of "Basics[...]" lines, so a tail
        # shows only noise and the error that killed the JVM is lost.
        keep = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()
                if re.search(r"Exception|Error|error|FATAL|Caused by", ln)]
        sys.stderr.write("\n".join(keep[-40:]) + f"\nexit {rc}; full output in {log}\n")
        sys.stderr.flush()
        raise SystemExit(f"{label} failed")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="M10")
    ap.add_argument("--block", default="Magic 2010")
    ap.add_argument("--pods", type=int, default=12)
    ap.add_argument("--gpp", type=int, default=2)
    ap.add_argument("--seed", type=int, default=999331)
    ap.add_argument("--rrthreads", type=int, default=8)
    ap.add_argument("--game-timeout", type=int, default=180000)
    ap.add_argument("--xmx", default="10g")
    ap.add_argument("--work", type=Path, default=None, help="where the bundle's stack is made (--build-bundle)")
    ap.add_argument("--arms", nargs="+", choices=("1v7", "7v1"), default=["1v7", "7v1"],
                    help="which arms to run; both by default (the loop's eval always runs both)")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 1.0],
                    help="T=1 is the COLLECTION policy (what mu is, so what R-NaD learns from); "
                         "T=0 is the policy the net represents. Both, because the gap is a result.")
    ap.add_argument("--forge-home", default=str(jvm.forge_home()))
    ap.add_argument("--pilot-weights", type=Path, default=None,
                    help="gameplay net (.bin) that pilots the AGENT seats' games (Phase 3c full-stack eval); "
                         "default: Forge's AI pilots every seat")
    ap.add_argument("--pilot-solver-value", type=Path, default=None, help="the pilot's combat-solver value net (.bin)")
    ap.add_argument("--pilot-mull-head", type=Path, default=None, help="the pilot's MulliganHead export")
    ap.add_argument("--pilot-config", default=str(ROOT / "checkpoints" / "p5pilot" / "pilot_config.json"),
                    help="tools/pilot_config.py record of the production pilot. With --pilot-weights, every pilot path "
                         "not given is taken from it, and one given that differs is refused; 'none' = no check")
    ap.add_argument("--dump-dir", type=Path, default=None,
                    help="write every seat's deck and the per-game rows (games.tsv: on-the-play and winning seat) "
                         "under this directory, one subdirectory per arm. Each arm's pod_results.tsv there holds every "
                         "finished match as it ends, so a relaunch with the same arguments resumes the arm; without "
                         "it a killed arm starts over")
    ap.add_argument("--jvm-flags", default="", help="extra -D flags for the arms' JVMs, e.g. -Daz.buildshape=2")
    ap.add_argument("--build-bundle", type=Path, default=None,
                    help="build every deck with this served agent bundle's build settings (its own value table); the "
                         "loop passes its own in --jvm-flags instead. A limited build needs the mana solver from one or "
                         "the other: the JVM refuses without it")
    # the run's card representation (phase4_loop --universe-dir); the defaults are the shared limited files
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    ap.add_argument("--opp-prior", type=Path, default=None,
                    help="the opponent estimate's prior (-Daz.oppprior); default: every prior the repo holds")
    ap.add_argument("--classes", type=Path, default=jvm.bridge_classes(),
                    help="compiled bridge classes; point at a frozen copy to rebuild out/ while an eval runs")
    ap.add_argument("--forge-piloted", action="store_true",
                    help="the DRAFT-ONLY eval: Forge pilots every seat, ours included. Without it, --pilot-weights "
                         "is required")
    args = ap.parse_args()
    # *** NO PILOT, NO FULL-STACK EVAL. *** Without --pilot-weights every seat is Forge-piloted: our decks, Forge's
    # play. That is a legitimate measurement (the draft-only half of a decomposition) but it prints the same lines as
    # the full-stack eval, so it must be asked for by name.
    if args.pilot_weights is None and not args.forge_piloted:
        raise SystemExit("no --pilot-weights: this would be Forge piloting our decks. Name the pilot, or pass "
                         "--forge-piloted for the draft-only eval")
    if args.pilot_weights and args.forge_piloted:
        raise SystemExit("--pilot-weights and --forge-piloted contradict each other")
    if args.pilot_weights and args.pilot_config != "none":
        # *** THE PILOT COMES FROM ITS RECORD, NOT FROM WHAT A LAUNCHER HAPPENED TO PASS. *** Hand-matched pilot
        # paths are how a whole corpus once ran without the production mulligan head.
        from tools import pilot_config
        rec = pilot_config.read(Path(args.pilot_config))["paths"]
        norm = lambda v: os.path.normcase(os.path.realpath(v))       # the MagicAI junction resolves to the repo
        for attr, key in (("pilot_weights", "weights"), ("pilot_solver_value", "solver_value"),
                          ("pilot_mull_head", "mull_head")):
            want = rec.get(key)
            if not want:
                continue
            got = getattr(args, attr)
            if got is None:
                setattr(args, attr, Path(want) if Path(want).is_absolute() else ROOT / want)
            elif norm(got) != norm(want if Path(want).is_absolute() else ROOT / want):
                raise SystemExit(f"--{attr.replace('_', '-')} {got} is not the recorded pilot's {want} "
                                 f"({args.pilot_config}); pass --pilot-config none to run a different pilot")
        print(f"  pilot per {args.pilot_config}: weights {args.pilot_weights}, solver value "
              f"{args.pilot_solver_value}, mulligan head {args.pilot_mull_head}", flush=True)
    # The loop redirects stdout to a file, where Python block-buffers: without this the whole log
    # appears only at exit, and an eval killed at 90% leaves an empty file.
    sys.stdout.reconfigure(line_buffering=True)
    # *** ABSOLUTE, BECAUSE JAVA RUNS WITH cwd = THE FORGE INSTALL. *** A relative --work or --classes
    # resolves against Forge's directory there, and the JVM cannot find the bridge classes or the nets.
    work = (args.work.resolve() if args.work else ROOT / "data" / "az" / args.set.lower())
    args.classes = args.classes.resolve()
    for k in ("pilot_weights", "pilot_solver_value", "pilot_mull_head"):
        if getattr(args, k) is not None:
            setattr(args, k, getattr(args, k).resolve())
    # *** WHAT DRAFTS AND BUILDS IS ONE STACK (-Daz.stack). *** The loop names its run's stack in --jvm-flags
    # (phase4_loop.build_decode_flags); a hand-run eval names a served bundle (--build-bundle), whose stack is made under
    # --work. With neither, nothing would draft: refused.
    if args.build_bundle is None and "-Daz.stack=" not in args.jvm_flags:
        raise SystemExit("name what drafts and builds: --build-bundle, or -Daz.stack in --jvm-flags")
    args.stack_dir = work / "eval_stack"

    print(f"draft eval vs Forge: set {args.set}, {args.pods} pods x {args.gpp} gpp, "
          f"temperatures {args.temps}")
    print(f"  stack: {'the bundle ' + str(args.build_bundle) if args.build_bundle else 'from --jvm-flags'}\n")
    res = {}
    for temp in args.temps:
        for seats, name in (("0", "1v7"), ("0,1,2,3,4,5,6", "7v1")):
            if name not in args.arms:
                continue
            r = arm(args, seats, temp, f"{name} @T{temp:g}")
            res[(temp, name)] = r
            print(f"{r['label']:14s}  agent {r.get('agent', float('nan')):.4f} "
                  f"+- {r.get('se', float('nan')):.4f}   forge {r.get('forge', float('nan')):.4f}"
                  f"   diff {r.get('agent', 0) - r.get('forge', 0):+.4f}"
                  f"   [{r.get('unfinished', '?')}]")
            if "agent_match" in r:
                print(f"{r['label']} MATCH  agent {r['agent_match']:.4f} +- {r.get('se_match', float('nan')):.4f}"
                      f"   forge {r.get('forge_match', float('nan')):.4f}"
                      f"   diff {r['agent_match'] - r.get('forge_match', 0):+.4f}")

    # A seat's share is wins over ITS OWN decided games, and every game has one winner, so a pod of
    # equals sits at 0.500. That is the reference for both arms -- NOT 1/8.
    print("\nreference: a pod of equals sits at 0.500 (a share is wins over that seat's own games)")
    for temp in args.temps:
        a = res.get((temp, "1v7"), {})
        b = res.get((temp, "7v1"), {})
        if "agent" not in a or "forge" not in b:
            continue
        print(f"\nT={temp:g}")
        print(f"  out-drafts the field    : agent {a['agent']:.4f} vs forge {a['forge']:.4f} "
              f"({'yes' if a['agent'] > a['forge'] else 'NO'})")
        print(f"  not exploitable in a pod: forge held to {b['forge']:.4f} "
              f"({'yes' if b['forge'] < 0.5 else 'NO'})")

    # *** THE TWO TEMPERATURES ANSWER DIFFERENT QUESTIONS AND THE GAP IS ITSELF A RESULT. ***
    # T=1 is the policy that GENERATES the corpus -- it is what mu is, so it is the strength R-NaD
    # actually learns from. T=0 is the policy the net represents. If T=0 is much stronger, the net
    # knows more than its own collection distribution shows and every importance weight is computed
    # against the weaker one; if they are close, sampling costs nothing and the corpus is as good
    # as the net. Neither number alone says which.
    if len(args.temps) > 1:
        lo, hi = min(args.temps), max(args.temps)
        for name in ("1v7", "7v1"):
            a = res.get((lo, name), {}).get("agent")
            b = res.get((hi, name), {}).get("agent")
            if a is None or b is None:
                continue
            print(f"\n{name}: T{lo:g} minus T{hi:g} = {a - b:+.4f}  "
                  f"(what SAMPLING costs the policy the net represents)")


if __name__ == "__main__":
    main()
