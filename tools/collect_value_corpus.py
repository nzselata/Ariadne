"""Collect a pure self-play corpus (NO rollout replays) for fitting the value head.

The loop's corpus is mostly REPLAY games -- each base game replayed several times from the same
seed, diverging at one decision. That is several games of compute per distinct one, and it breaks
every holdout split by GAME, because a game's near-identical siblings sit in the training half.

This plays the SAME distribution with `rollout=0`, so every game is distinct:
  * temperature 0 argmax -- which is ALREADY what the loop's base games use (`rnad_loop` hardcodes
    `temp=0.0` whenever `--rollouts > 0`, whatever `--selfplay-temp` says), so this is not a
    different policy, just more of the same one;
  * the same combat/discard solvers -- a solver-less corpus is a different game.

*** THE DEALS ARE DISJOINT FROM THE LOOP'S BY DEFAULT (--pair-offset). *** A value head fit here and
used to grade deviations in c_<run>_gNNN then shares NOTHING with what it grades, so no holdout is
needed and ALL deviations become the test set, instead of the fraction a deal holdout leaves.

    .venv\\Scripts\\python.exe -m tools.collect_value_corpus --name p5vfit \\
        --init checkpoints/p5pilot/gen051.pt --games 7200 \\
        --solver-value checkpoints/value/forgevf_m10m15.bin

*** THE PILOT'S SETTINGS COME FROM ITS RECORDED CONFIG, NOT FROM DEFAULTS. *** --pilot-config
(tools/pilot_config.py) supplies the mulligan head, solver value net and deck list, and a guard
stops the server if a batch's printed settings differ from the pilot's. Matching the wrong ones
silently collects a different distribution.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.selfplay_server import SelfPlayServer                 # noqa: E402
from tools.rnad_loop import run, selfplay, _sha256, java_build_digest  # noqa: E402
from tools import pilot_config                                    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="corpus lands at data/az/c_<name>")
    ap.add_argument("--init", type=Path, required=True, help="the net to play with")
    # *** THE PILOT'S CONFIG IS READ, NOT RE-TYPED. *** Hand-matched settings once missed the mulligan
    # head and X-expand for a whole corpus. Mulligan head, solver value net and deck list default to what the
    # pilot run recorded, and the GUARD refuses a batch whose printed settings differ from the pilot's.
    ap.add_argument("--pilot-config", type=Path, default=pilot_config.PRODUCTION,
                    help="tools/pilot_config.py file (default the production pilot); its paths become the defaults "
                         "below and its settings the guard")
    ap.add_argument("--no-guard", action="store_true", help="collect even if settings differ from the pilot's")
    ap.add_argument("--games", type=int, default=7200)
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--decklist", type=Path,
                    default=ROOT / "data/az/limited/p4_g020/decklist.txt",
                    help="from the matched run's format.json run_conditions (az.decklist)")
    ap.add_argument("--solver-value", type=Path,
                    default=ROOT / "checkpoints/value/forgevf_m10m15.bin")
    ap.add_argument("--mull-head", type=Path, default=ROOT / "data/az/mulligan_p5pilot_g019.mull.txt",
                    help="the pilot's mulligan head (normally taken from --pilot-config). Without it the net "
                         "decides its own mulligans and the openings differ from the pilot's. 'none' to disable")
    ap.add_argument("--mull-head-seat", type=int, default=2, help="2 = both seats, as the pilot runs")
    ap.add_argument("--solver-combat", type=int, default=2, help="2 = both net seats; 0 = off")
    ap.add_argument("--solver-discard", type=int, default=2)
    ap.add_argument("--pair-offset", type=int, default=100_000,
                    help="start of the pairing list. Keep it past everything the loop has consumed "
                         "(gen * deals_per_gen) so these deals are DISJOINT from the corpus this "
                         "head will grade")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--xmx", default="12g")
    ap.add_argument("--rollouts", type=int, default=0,
                    help="replays per base game. 0 (a value corpus): every game distinct. A branch-pairs source "
                         "(tools/branch_pairs.py) needs > 0, with -Daz.rollcombat=N in --jvm-flags for combat pairs")
    ap.add_argument("--temp", type=float, default=0.0,
                    help="sampling temperature for both seats. 0 (the loop's base games) for a value corpus; 1 collects "
                         "the sampled self-play an R-NaD/v-trace gradient is computed on, whose corpus records each pick's mu")
    ap.add_argument("--deal-indices", default="",
                    help="comma-separated deal indices: replay only these deals of the full batch, each exactly as it was "
                         "dealt (with --games and --seed as the batch had them) -- to reproduce one game")
    ap.add_argument("--from-request", type=Path, default=None,
                    help="a loop batch's <corpus>/request.json: replay --deal-indices of THAT batch with its own seed, pair "
                         "offset, temperature and rollout settings (each base game and its replays), refusing weights, "
                         "solver or mulligan head other than the batch's (by the hashes it recorded) -- to trace a failure "
                         "a rollout game named (rollout-<deal>-<role>)")
    ap.add_argument("--roll-skip", default="mulligan",
                    help="decision types never replayed (-Daz.rollskip), comma-separated; the token 'solver' also keeps "
                         "every pick a solver or rule made (lethal, the trick plan, the pre-combat search) out, as the "
                         "loop's --roll-skip does: a replay there trains a choice the policy did not make")
    ap.add_argument("--jvm-flags", default="", help="extra -D flags for the server JVM (an A/B arm); the guard still "
                                                     "checks the pilot settings the JVM prints")
    mine = ap.parse_args()
    cfg = pilot_config.read(mine.pilot_config) if mine.pilot_config.exists() else None
    if cfg is None:
        if not mine.no_guard:
            raise SystemExit("no pilot config at %s -- pass --no-guard to collect unverified" % mine.pilot_config)
    else:
        # Explicit flags win; anything left at its parser default takes the pilot's recorded value.
        paths = cfg["paths"]
        for attr, key in (("mull_head", "mull_head"), ("solver_value", "solver_value"), ("decklist", "decklist")):
            if getattr(mine, attr) == ap.get_default(attr) and paths.get(key):
                setattr(mine, attr, (ROOT / paths[key]) if not Path(paths[key]).is_absolute() else Path(paths[key]))
        mine.jvm_flags = pilot_config.with_recorded_paths(paths, mine.jvm_flags)
        print("pilot config %s: mull head %s, solver %s, decks %s; jvm flags %s"
              % (mine.pilot_config, mine.mull_head, mine.solver_value, mine.decklist, mine.jvm_flags), flush=True)

    mull = None if str(mine.mull_head).lower() == "none" else mine.mull_head
    for p in [mine.init, mine.decklist, mine.solver_value] + ([mull] if mull else []):
        if not p.exists():
            raise SystemExit("%s does not exist" % p)

    # Per-RUN weights, never the shared data/az/weights.bin -- a paused loop resumes from that file
    # and must not find this net in it.
    weights = ROOT / "data" / "az" / ("weights_%s.bin" % mine.name)
    run([sys.executable, str(ROOT / "tools" / "export_weights.py"),
         "--model", str(mine.init), "--out", str(weights)], "export the playing net")
    print("playing net %s -> %s" % (mine.init, weights.name), flush=True)

    server = SelfPlayServer(ROOT, "%s_serve" % mine.name,
                            ROOT / "data" / "az" / ("serve_%s" % mine.name),
                            mine.decklist, mine.threads, mine.xmx, mine.jvm_flags)
    server.start()
    verdict = {}
    if cfg is not None and not mine.no_guard:
        import threading

        def watch():
            bad = pilot_config.guard(cfg["settings"], ROOT / "logs" / ("%s_serve.log" % mine.name),
                                     may_differ=pilot_config.VALUE_CORPUS_MAY_DIFFER
                                     # A sampled corpus differs from the pilot in its temperature by design, and the
                                     # JVM prints its GREEDY line only at temperature 0; every other setting still holds.
                                     + (("greedy",) if mine.temp > 0 else ()), stop=server.stop)
            verdict["bad"] = bad
            print(("GUARD: settings MATCH the pilot's" if not bad else
                   "GUARD: settings DIFFER from the pilot's -- server STOPPED: " + "; ".join(bad)),
                  flush=True)
        threading.Thread(target=watch, daemon=True).start()
    if mine.from_request is not None:
        req = from_request(mine, weights, mull)
    try:
        if mine.from_request is not None:
            corpus, done = selfplay(server, mine.name, weights=weights, forge_ai_seat=None, **req)
        else:
          corpus, done = selfplay(
            server, mine.name, mine.games, mine.seed, None, weights,
            temp=mine.temp,                 # 0 matches the loop's base games exactly
            rollout=mine.rollouts,          # 0 for a value corpus, THE POINT: no replays, every game distinct
            dealrepeat=1,
            solvercombat=mine.solver_combat or None,
            solvervalue=mine.solver_value if mine.solver_combat else None,
            solverdiscard=mine.solver_discard or None,
            mullhead=mull, mullheadseat=mine.mull_head_seat if mull else None,
            pairoffset=mine.pair_offset, dealindices=mine.deal_indices,
            rollskip=mine.roll_skip)
    except BaseException:
        if verdict.get("bad"):
            raise SystemExit("REFUSED by the guard: " + "; ".join(verdict["bad"]))
        raise
    finally:
        server.stop()
    if verdict.get("bad"):
        raise SystemExit("REFUSED by the guard: " + "; ".join(verdict["bad"]))
    print("corpus %s: %s games completed" % (corpus, done.get("games_completed")), flush=True)
    # The corpus is the artifact; the weights file was scaffolding.
    shutil.rmtree(ROOT / "data" / "az" / ("serve_%s" % mine.name), ignore_errors=True)


def from_request(mine, weights: Path, mull) -> dict:
    """selfplay's arguments for --deal-indices of the batch whose request.json is --from-request: its seed, pair offset,
    temperature and rollout settings, one base game and its replays per deal. Refuses a playing net, solver net or
    mulligan head other than the batch's: the replay would not be that batch's game."""
    import ast
    import json
    req = json.loads(mine.from_request.read_text(encoding="utf-8"))
    deals = [d for d in mine.deal_indices.split(",") if d.strip()]
    if not deals:
        raise SystemExit("--from-request needs --deal-indices: the deals of the batch to replay")
    if req.get("weights_sha256") and _sha256(weights) != req["weights_sha256"]:
        raise SystemExit("--init is not the batch's playing net: %s vs the request's %s"
                         % (_sha256(weights)[:16], req["weights_sha256"][:16]))
    for key, path in (("solvervalue", mine.solver_value), ("mullhead", mull)):
        want = req.get(key, "None")
        if want.startswith("sha256:") and (path is None or "sha256:" + _sha256(Path(path)) != want):
            raise SystemExit("%s is not the batch's %s (%s)" % (path, key, want[:23]))
    if req.get("java_build") and req["java_build"] != java_build_digest():
        print("NOTE: the Java build differs from the batch's (the replay runs this build's code)", flush=True)
    rollout = int(req.get("rollout", 0))
    none = lambda v: None if v in (None, "None", "") else v
    out = dict(games=len(deals) * (rollout + 1), seed=int(req["seed"]), temp=float(req.get("temp", 0.0)),
               dealrepeat=int(req.get("dealrepeat", 1)), rollout=rollout, rolltopk=int(req.get("rolltopk", 3)),
               rollminp=float(req.get("rollminp", 0.02)), rollskip=req.get("rollskip", "mulligan"),
               rolltrunc=int(req.get("rolltrunc", 0)), rollforce=req.get("rollforce", ""),
               rolldecided=ast.literal_eval(req["rolldecided"]) if none(req.get("rolldecided")) else None,
               solvercombat=int(req["solvercombat"]) if none(req.get("solvercombat")) else None,
               solvervalue=mine.solver_value if none(req.get("solvervalue")) else None,
               solverdiscard=int(req["solverdiscard"]) if none(req.get("solverdiscard")) else None,
               mullhead=mull if none(req.get("mullhead")) else None,
               mullheadseat=int(req["mullheadseat"]) if none(req.get("mullheadseat")) else None,
               pairoffset=int(req.get("pairoffset", 0)), dealindices=",".join(deals))
    print("FROM REQUEST %s: %s" % (mine.from_request, {k: v for k, v in out.items() if k != "dealindices"}), flush=True)
    return out


if __name__ == "__main__":
    main()
