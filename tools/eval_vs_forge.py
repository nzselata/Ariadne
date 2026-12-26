"""How does one exported net score against Forge, paired and mirrored, on a chosen set of deals?

The loop's own `rnad_loop.evaluate` (same scoring, same seat mirroring, same deal seeds), run
standalone on any weights file. Deals are fixed by (--seed, --gen): the loop evaluates generation g
of a run launched with --seed s on seed s + 7919*g, so passing the same pair here scores a base
checkpoint on EXACTLY the deals an experiment arm is scored on -- common random numbers, which is
what lets two arms be compared at a fraction of the noise of two independent evaluations.

    .venv\\Scripts\\python.exe tools\\eval_vs_forge.py --weights checkpoints\\m19_floor\\gen045.bin \\
        --name base45 --gen 5 --pairs 540

Every arm records what it ran as logs/<name>.spec.json when it starts: every argument as resolved (the pilot config's
files applied), the class directory and the commit it was built from. A new arm on the same eval names only what
differs:

    .venv\\Scripts\\python.exe tools\\eval_vs_forge.py --like arev_on --name f3ea_on --classes <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.selfplay_server import SelfPlayServer      # noqa: E402
from tools import rnad_loop                             # noqa: E402
from tools import pilot_config                          # noqa: E402
from tools import jvm                                   # noqa: E402


# What an arm's spec holds: every argument that decides its games, as resolved. Not --name (each arm has its own) and
# not --like (provenance, recorded separately).
SPEC_KEYS = ("weights", "pilot_config", "temp", "gen", "seed", "pairs", "threads", "decks", "xmx", "graft_combat",
             "graft_spells", "solver_combat", "graft_p", "solver_value", "solver_mull", "mull_head", "solver_discard",
             "deal_indices", "window_deals", "verbose", "keep_corpus", "jvm_flags", "same_pilot", "classes")


def spec_file(like: str) -> Path:
    """--like's argument: a spec file, or an arm's name (logs/<name>.spec.json)."""
    p = Path(like)
    return p if p.suffix == ".json" else ROOT / "logs" / ("%s.spec.json" % like)


def _built_from(classes: Path) -> dict:
    """The commit of the tree a class directory sits in, and whether that tree had uncommitted changes."""
    try:
        run = lambda *c: subprocess.run(["git", "-C", str(classes), *c], capture_output=True, text=True,
                                        check=True).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def parse(argv=None) -> argparse.Namespace:
    """The arm's arguments, resolved: --like's spec under the command line, then the pilot config's files."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--like", default=None)
    like = pre.parse_known_args(argv)[0].like
    spec = None
    if like:
        f = spec_file(like)
        if not f.exists():
            raise SystemExit("--like %s: no spec at %s" % (like, f))
        spec = json.loads(f.read_text())
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--like", default=None,
                    help="an earlier arm (its name, or a .spec.json): every argument it ran with is this arm's unless "
                         "given here. The command line then says only what differs (--name, --classes, a flag)")
    ap.add_argument("--classes", default=None,
                    help="the compiled bridge to run ($AZ_BRIDGE_OUT for the serve JVM); default this tree's "
                         "forge-bridge/out, or the --like arm's")
    ap.add_argument("--weights", type=Path, required=spec is None)
    ap.add_argument("--pilot-config", type=Path, default=pilot_config.PRODUCTION,
                    help="tools/pilot_config.py file (checkpoints/<pilot_run>/pilot_config.json; default the "
                         "production pilot): its deck list, solver value net, mulligan head and the JVM paths it "
                         "records (matrix, card index, opponent prior) apply unless passed explicitly. Pass the "
                         "config of the pilot whose --weights you score")
    ap.add_argument("--name", required=True, help="tag for logs and the serve dir")
    ap.add_argument("--temp", type=float, default=0.0,
                    help="sampling temperature of the net seat; 0 = argmax, as the loop evaluates")
    ap.add_argument("--gen", type=int, default=5, help="deal set: the loop's generation index")
    ap.add_argument("--seed", type=int, default=1, help="the arms' --seed")
    ap.add_argument("--pairs", type=int, default=540)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--decks", type=Path, default=ROOT / "data" / "az" / "decklist_m19_rnad_big.txt")
    ap.add_argument("--xmx", default="12g",
                    help="serve JVM heap. Matches rnad_loop/phase4_loop: the eval reuses one JVM for both "
                         "legs and its memos grow across them, so a heap sized for one leg GC-thrashes "
                         "in the second -- every game slows, the long ones time out and are DROPPED, "
                         "and the surviving pairs are biased toward short games")
    ap.add_argument("--graft-combat", action="store_true",
                    help="Forge declares attacks and blocks for the NET's seat too: scores 'net "
                         "spells + Forge combat' vs Forge, the combat share of the gap")
    ap.add_argument("--graft-spells", action="store_true",
                    help="Forge's AI answers the NET seat's spell (priority) decisions too: scores "
                         "'Forge spells + net combat' vs Forge. With --graft-combat alone this "
                         "decomposes the gap")
    # *** DEFAULTS = THE PILOT AS RUN (solver + forgevf_v2 + mulligan head), as rnad_loop's: the current net
    # has never played without the solver, so a default eval would score a system nobody uses. ***
    ap.add_argument("--solver-combat", action=argparse.BooleanOptionalAction, default=True,
                    help="the COMBAT SOLVER declares the NET seat's attacks and blocks (value-net "
                         "ranked; the default). --no-solver-combat for the old per-step combat policy")
    ap.add_argument("--graft-p", type=float, default=1.0,
                    help="each grafted decision goes to Forge with this probability, else the net: "
                         "how graft value scales with the share Forge makes")
    ap.add_argument("--solver-value", type=rnad_loop._opt_path, default=rnad_loop.SOLVER_VALUE,
                    help="with --solver-combat: rank post-combat states with THIS value net's head "
                         "(tools/train_value.py; default forgevf_v2); 'none' = the seat's own net")
    ap.add_argument("--solver-mull", action="store_true",
                    help="HandSolver decides the NET seat's mulligans by the value net (needs "
                         "--solver-value): keep iff K_t(hand) >= M_t, M_t precomputed per deck pairing")
    ap.add_argument("--mull-head", type=rnad_loop._opt_path, default=rnad_loop.MULL_HEAD,
                    help="MulliganHead export (tools/export_mulligan_v2.py) that decides the NET seat's "
                         "mulligans and every bottoming; default the calibrated "
                         "mulligan_v2_forge_emp; 'none' leaves both to the policy")
    ap.add_argument("--solver-discard", action=argparse.BooleanOptionalAction, default=True,
                    help="HandSolver decides the NET seat's discards by the value net (--solver-value); default "
                         "on, as in training (rnad_loop --solver-discard)")
    ap.add_argument("--deal-indices", default="",
                    help="comma-separated deal indices of the (--gen, --seed) deal set: replay just those deals, "
                         "each with the pairing and library seed it had in the full eval. A replay always writes "
                         "each game's full Forge game log, every card by name, to logs/<name>_trace/dumpgamelog/. Overrides "
                         "--pairs")
    ap.add_argument("--window-deals", default="",
                    help="BASE:window[,window...] -- replay only the deals whose games in the base eval BASE (a log tag, "
                         "e.g. g27now_eval101, played on the same --gen/--seed deals) opened one of these search windows "
                         "(the 'windows=' of each game's line: respond, ambush, precombat, oppprecombat). A deal that "
                         "opened none plays identically with the search on, so eval_paired_diff takes it from BASE")
    ap.add_argument("--verbose", action="store_true",
                    help="write what the games were, for reading: every game's log (logs/<name>_trace/dumpgamelog/, "
                         "every card by name). Off, an eval leaves its per-leg logs and score only (the per-veto and "
                         "per-block lines stay in those logs). A --deal-indices replay always writes its game logs")
    ap.add_argument("--keep-corpus", action="store_true",
                    help="keep each leg's corpus (data/az/c_<name>_eval<gen>_<leg>): per decision the game, turn, "
                         "decision type and the net's value estimate -- to read where a lost game was lost")
    ap.add_argument("--jvm-flags", default="",
                    help="extra -D flags for the serve JVM, e.g. -Daz.solverrank=heuristic")
    ap.add_argument("--same-pilot", choices=("forge", "net"), default=None,
                    help="play ONE leg of the same deals with this pilot on BOTH seats (forge: Forge vs Forge; net: "
                         "the net vs itself, with the pilot's solver, value net and mulligan head on both seats): the "
                         "deck-alone baseline per deal (each game's turns and winner in its games.tsv) beside a "
                         "mirrored eval on these deals. One leg, because with one pilot on both seats the mirror "
                         "leg is the same game. The corpus is kept: c_<name>_eval<gen>_<forge|net>")
    if spec is not None:
        # a string default goes through its option's type, as a command-line value does; "none" stays "none"
        ap.set_defaults(**{k: ("none" if v is None and k in ("solver_value", "mull_head") else v)
                           for k, v in spec["args"].items() if k in SPEC_KEYS})
    a = ap.parse_args(argv)
    if a.pilot_config is not None:
        paths = pilot_config.read(a.pilot_config)["paths"]
        # a --like arm's files are already the resolved ones: the pilot config fills only a fresh arm's defaults
        for attr, key in (("decks", "decklist"), ("solver_value", "solver_value"), ("mull_head", "mull_head")):
            v = paths.get(key)
            if v and spec is None and getattr(a, attr) == ap.get_default(attr):
                setattr(a, attr, None if v == "none" else (Path(v) if Path(v).is_absolute() else ROOT / v))
        a.jvm_flags = pilot_config.with_recorded_paths(paths, a.jvm_flags)
        print("pilot config %s: decks %s, solver value %s, mulligan head %s; jvm flags %s"
              % (a.pilot_config, a.decks, a.solver_value, a.mull_head, a.jvm_flags), flush=True)
    if a.classes:
        a.classes = str(Path(a.classes).resolve())
        if not (Path(a.classes) / "forge" / "azbridge").is_dir():
            raise SystemExit("--classes %s: no compiled bridge there (forge/azbridge)" % a.classes)
    else:
        a.classes = str(jvm.bridge_classes().resolve())
    return a


def write_spec(a: argparse.Namespace) -> Path:
    """logs/<name>.spec.json, written before the first game: a killed arm still says what it was running."""
    f = ROOT / "logs" / ("%s.spec.json" % a.name)
    rec = {"name": a.name, "like": a.like, "built_from": _built_from(Path(a.classes)),
           "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k in SPEC_KEYS}}
    f.write_text(json.dumps(rec, indent=1) + "\n")
    print("spec %s: %s" % (f, json.dumps(rec)), flush=True)
    return f


def main() -> None:
    a = parse()
    os.environ["AZ_BRIDGE_OUT"] = a.classes
    write_spec(a)
    window_base = None
    if a.window_deals:
        window_base, wins = a.window_deals.split(":", 1)
        wins = {w for w in wins.split(",") if w}
        if (ROOT / "logs" / (window_base + ".deals")).exists():
            raise SystemExit("--window-deals: the base %s is itself a subset of deals; give a full eval" % window_base)
        picked = set()
        for leg in ("a", "b"):
            for line in (ROOT / "logs" / ("%s_%s.log" % (window_base, leg))).read_text(errors="replace").splitlines():
                m = re.match(r"game (\d+): .* windows=(\S+)", line)
                if m and wins & set(m.group(2).split(",")):
                    picked.add(int(m.group(1)))
        print("window deals: %d of the base's deals opened %s; only those are replayed" % (len(picked), sorted(wins)),
              flush=True)
        if not picked:
            print("nothing to replay: with these windows never opened, the arm plays exactly as the base")
            return
        a.deal_indices = ",".join(str(g) for g in sorted(picked))
    # *** VERBOSITY IS ONE SWITCH. *** A score-only eval leaves its per-leg logs and nothing else: a game log per game
    # adds up to thousands of files a run kept for its number never reads. --verbose writes them, so what was cast, when
    # and at what, are read from the run instead of replaying it. A replay exists to be read: it always writes them
    if a.verbose or a.deal_indices:
        tracedir = ROOT / "logs" / ("%s_trace" % a.name)
        a.jvm_flags = jvm.add_trace(a.jvm_flags, "dumpgamelog", tracedir)
        print("game logs (every card by name): %s" % (tracedir / "dumpgamelog"), flush=True)
    print("verbose: %s" % ("on" if a.verbose else "off (score and per-leg logs only)"), flush=True)
    n_deals = len([x for x in a.deal_indices.split(",") if x.strip()]) if a.deal_indices else a.pairs
    args = argparse.Namespace(eval_games=n_deals, eval_temp=a.temp, run=a.name, deal_indices=a.deal_indices,
                              graft_combat=a.graft_combat, graft_spells=a.graft_spells,
                              graft_p=a.graft_p, graft_solver=a.solver_combat,
                              solver_value=a.solver_value, solver_mull=a.solver_mull,
                              solver_discard=a.solver_discard, mull_head=a.mull_head,
                              keep_eval_corpus=a.keep_corpus)
    server = SelfPlayServer(ROOT, "%s_serve" % a.name, ROOT / "data" / "az" / ("serve_%s" % a.name),
                            a.decks, a.threads, a.xmx, a.jvm_flags)
    server.start()
    try:
        if a.same_pilot:
            # The deals and every net-seat setting are leg a's (rnad_loop.evaluate); only the Forge seat changes:
            # "0,1" puts Forge's AI on both seats, None puts the net on both. Net-seat settings are "both seats" (2)
            # there too, and a Forge seat returns to Forge's AI before reading any of them.
            tag = "%s_eval%d_%s" % (a.name, a.gen, a.same_pilot)
            corpus, done = rnad_loop.selfplay(
                server, tag, n_deals, a.seed + 7919 * a.gen, "0,1" if a.same_pilot == "forge" else None,
                a.weights.resolve(), temp=a.temp, solvercombat=2 if a.solver_combat else None,
                solvervalue=a.solver_value, solvermull=2 if a.solver_mull else None,
                solverdiscard=2 if a.solver_discard else None, mullhead=a.mull_head,
                mullheadseat=2 if a.mull_head else None, dealindices=a.deal_indices)
            print(json.dumps({"same_pilot": a.same_pilot, "corpus": str(corpus), "done": done,
                              "weights": str(a.weights), "gen": a.gen, "seed": a.seed}), flush=True)
            return
        res = rnad_loop.evaluate(server, a.gen, args, seed=a.seed + 7919 * a.gen,
                                 weights=a.weights.resolve())
    finally:
        server.stop()
    res.update(weights=str(a.weights), gen=a.gen, seed=a.seed)
    if a.deal_indices:
        # the legs' logs number games by position in the list: the deals they stand for, for eval_paired_diff
        (ROOT / "logs" / ("%s_eval%d.deals" % (a.name, a.gen))).write_text(
            a.deal_indices + "\n" + ("base=%s\n" % window_base if window_base else ""))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
