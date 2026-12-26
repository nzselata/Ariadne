"""What do the pilot's value heads (and its next decisions) make of a hand-written game state?

Runs forge.azbridge.StateProbe: each state file, in Forge's own game-state format (the one its puzzles and dev mode
use), is applied to a game between the two decks after the mulligans, and the pilot's policy-net value head and the
solver's value net read it for both seats -- through the encoder the pilot plays with -- then the game plays on for a
few decisions as the pilot would (combat by the solver), each read again, and stops. A library the file leaves out is
filled from that seat's deck. See StateProbe's javadoc for the format; a minimal state:

    activeplayer=p1
    activephase=COMBAT_DECLARE_BLOCKERS
    turn=9
    p0life=13
    p0battlefield=Drudge Skeletons;Swamp;Swamp|Tapped;Plains|Tapped
    p0hand=Lightning Bolt
    p1life=16
    p1battlefield=Elite Vanguard|Attacking;Plains;Plains

Seat 0 is p0 and is the pilot; seat 1 is the pilot too unless --forge-seat1. Output is streamed, line by line, to
stdout and to <log>.

    .venv/Scripts/python.exe -m tools.state_probe --state a.txt b.txt --decks d0.dck d1.dck

*** --edits-out: what is a land, a 2/2, a card or a life point worth to the judge? *** StateProbe's EDITS mode (its
javadoc): real deals (--deals, tools/calibration_deals' deals.tsv) played by the pilot on both seats; at sampled main-phase
decisions a hidden copy of the position is valued by the judge as it is and after each edit made with Forge's own actions.
The summary (printed after the run, or alone with --edits-summary) gives each edit's mean change in the judge's log-odds,
each in life points of the side it touches (my edits in my life, the opponent's in theirs), and a 2/2 and a life point
by life band: does a creature gain value as the opponent gets low? Written to <edits-out>.summary.tsv.

    .venv/Scripts/python.exe -m tools.state_probe --edits-out logs/edits_fdn.tsv \\
        --deals data/az/calibration/deals_fdn/deals.tsv --pilot-config checkpoints/fdnloop_pilot_sweep/pilot_config.json
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import jvm   # noqa: E402  the launcher: runtime, classpath, Forge home
from tools.jvm import repo_path   # noqa: E402
from tools import pilot_config   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", type=Path, nargs="+", default=None, help="game-state files, read in order")
    ap.add_argument("--sweep-cards", type=Path, default=None,
                    help="instead of --state: the card sweep (StateProbe.sweep; driven by tools/trick_sweep.py), one card "
                         "name per line; every trick template the combat search builds from each card, read, not played")
    ap.add_argument("--sweep-out", type=Path, default=None, help="the sweep's TSV, appended to")
    ap.add_argument("--decks", type=Path, nargs=2, default=None, help="seat 0's and seat 1's .dck")
    ap.add_argument("--edits-out", type=Path, default=None, help="EDITS mode: the rows file, appended to (module docstring)")
    ap.add_argument("--deals", type=Path, default=None, help="EDITS mode: tools/calibration_deals' deals.tsv")
    ap.add_argument("--every", type=int, default=3, help="EDITS mode: sample every Nth eligible decision")
    ap.add_argument("--games", type=int, default=1000000, help="EDITS mode: deals played this run at most")
    ap.add_argument("--edits-summary", action="store_true", help="only summarise an existing --edits-out")
    ap.add_argument("--bundle", type=Path, default=None,
                    help="an agent bundle folder (tools/agent_bundle.py): the pilot exactly as shipped, every az.* flag "
                         "from its azagent.properties; the pilot-config and net options below are then ignored")
    ap.add_argument("--pilot-config", type=Path, default=pilot_config.PRODUCTION,
                    help="the pilot to probe (tools/pilot_config.py file; default the production pilot): its weights, "
                         "judge, mulligan head, card matrix and index and opponent prior, unless passed below")
    ap.add_argument("--weights", type=Path, default=None, help="the pilot's exported gameplay net")
    ap.add_argument("--solver-value", type=Path, default=None)
    ap.add_argument("--mull-head", type=Path, default=None)
    ap.add_argument("--matrix", type=Path, default=None, help="the card matrix the pilot was trained on")
    ap.add_argument("--card-index", type=Path, default=None)
    ap.add_argument("--opp-prior", type=Path, default=None)
    ap.add_argument("--decisions", type=int, default=3, help="decisions read after the state is applied")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--type", default="spell", help="decision type the applied state is encoded as for its readout")
    ap.add_argument("--force", default="", help="StateProbe --force: at the first decision after the state, play the "
                                                "first non-hold option whose text contains this (case-insensitive)")
    ap.add_argument("--forge-seat1", action="store_true", help="Forge's AI plays seat 1, as in an eval")
    ap.add_argument("--trace", default="", help="-Daz.trace=tracenet: print the policy's option probabilities at every net "
                                                "decision whose prompt or options mention this text")
    ap.add_argument("--jvm-flags", default="", help="extra -D flags, whitespace-separated")
    ap.add_argument("--classes", type=Path, default=jvm.bridge_classes())
    ap.add_argument("--forge-home", type=Path, default=jvm.forge_home())
    ap.add_argument("--log", type=Path, default=ROOT / "logs" / "state_probe.log")
    a = ap.parse_args()
    if a.edits_out is not None:
        if a.edits_summary:
            edits_summary(a.edits_out)
            return
        if a.deals is None:
            ap.error("--edits-out needs --deals")
    elif (a.state is None) == (a.sweep_cards is None) or (a.sweep_cards is None) != (a.sweep_out is None):
        ap.error("pass --state, or --sweep-cards with --sweep-out, or --edits-out with --deals")
    elif a.decks is None:
        ap.error("--state and --sweep-cards need --decks")
    absp = repo_path
    if a.bundle:
        # the bundle's own settings, its pilot as a pilot directory (agent_bundle.bundle_flags; the bundle is not edited)
        from tools.agent_bundle import bundle_flags
        pilot = bundle_flags(a.bundle, "forge.azbridge.StateProbe")
        print(f"bundle {a.bundle}: every pilot flag from its azagent.properties", flush=True)
    else:
        paths = pilot_config.read(a.pilot_config)["paths"]
        for attr, key in (("weights", "weights"), ("solver_value", "solver_value"), ("mull_head", "mull_head"),
                          ("matrix", "matrix"), ("card_index", "card_index"), ("opp_prior", "opp_prior")):
            if getattr(a, attr) is None and paths.get(key) and paths[key] != "none":
                setattr(a, attr, pilot_config.resolve(paths[key]))
        missing = [k for k in ("weights", "solver_value", "matrix", "card_index") if getattr(a, k) is None]
        if missing:
            raise SystemExit(f"{a.pilot_config} records no {missing}: pass them")
        print(f"pilot config {a.pilot_config}: weights {a.weights}, judge {a.solver_value}, mulligan head "
              f"{a.mull_head}, matrix {a.matrix}, card index {a.card_index}, opponent prior {a.opp_prior}", flush=True)
        pilot = [f"-Daz.repo={repo_path(ROOT)}",
                 f"-Daz.pilotweights={absp(a.weights)}", f"-Daz.pilotsolvervalue={absp(a.solver_value)}",
                 f"-Daz.pilotmatrix={absp(a.matrix)}", f"-Daz.cardindex={absp(a.card_index)}",
                 *([f"-Daz.pilotmullhead={absp(a.mull_head)}"] if a.mull_head else []),
                 *([f"-Daz.oppprior={absp(a.opp_prior)}"] if a.opp_prior else [])]
    cmd = jvm.java_cmd("forge.azbridge.StateProbe", [
           *pilot,
           # autopilot is what makes a Forge seat Forge for its spells too (as SelfPlayServer runs evals); without it
           # only its combat is Forge's and its other choices are the net's
           *(["-Daz.autopilot=1"] if a.forge_seat1 else []),
           "-Daz.threads=1", *([] if a.bundle else ["-Daz.xexpand=1"]),
           *(jvm.add_trace(a.jvm_flags, "tracenet:" + a.trace.replace(" ", "_")).split() if a.trace
             else a.jvm_flags.split())], xmx="4g", classes=a.classes.resolve(), home=a.forge_home,
           # the probe's own parameters are program arguments (forge.azbridge.ToolArgs), not -D properties
           args=[*([f"--edits={absp(a.edits_out)}", f"--deals={absp(a.deals)}", f"--every={a.every}",
                    f"--games={a.games}"] if a.edits_out is not None else
                   [f"--state={';'.join(absp(s) for s in a.state)}"] if a.state else
                   [f"--sweep={absp(a.sweep_cards)}", f"--sweepout={absp(a.sweep_out)}"]),
                 *([f"--decks={absp(a.decks[0])};{absp(a.decks[1])}"] if a.decks else []),
                 f"--seed={a.seed}", f"--decisions={a.decisions}", f"--type={a.type}",
                 *([f"--force={a.force}"] if a.force else []),
                 *(["--forge"] if a.forge_seat1 else [])])
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with open(a.log, "w", encoding="utf-8", errors="replace") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace", bufsize=1, cwd=str(a.forge_home))
        for ln in p.stdout:
            log.write(ln)
            log.flush()
            if ("STATE" in ln or "SWEEP" in ln or "EDITS" in ln or "VALUE" in ln or "decision" in ln or "option:" in ln or "NETTRACE" in ln
                    or "p=" in ln or "Exception" in ln or "error" in ln.lower()):
                print(ln.rstrip("\n"), flush=True)
        rc = p.wait()
    print(f"exit {rc}; full output {a.log}", flush=True)
    if a.edits_out is not None and a.edits_out.exists():
        edits_summary(a.edits_out)
    sys.exit(rc)


EDITS = ("land", "bears_me", "bears_opp", "life_me", "life_opp", "discard_me", "draw_me")
LIFE_BANDS = (("1-5", 1, 5), ("6-10", 6, 10), ("11-15", 11, 15), ("16+", 16, 10 ** 6))


def edits_summary(path: Path) -> None:
    """The EDITS readout (module docstring) from the rows file: rows of unfinished deals included, each row whole."""
    import csv
    import numpy as np
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t") if not r["deal"].startswith("#")]
    if not rows:
        raise SystemExit(f"{path}: no rows")

    def col(k, dtype=float):
        return np.array([dtype(r[k]) for r in rows])

    def logit(v):
        v = np.clip(v, -0.999, 0.999)
        return np.log((1 + v) / (1 - v))
    base = logit(col("v_base"))
    live = col("v_live")
    d = {e: logit(col("v_" + e)) - base for e in EDITS}
    life, olife = col("life"), col("opp_life")
    out = open(str(path) + ".summary.tsv", "w", encoding="utf-8")
    out.write("band\tedit\trows\tmean_dlogodds\tlife_points\n")
    gap = np.abs(col("v_base") - live)
    print(f"\nEDITS: {len(rows)} positions from {len(set(r['deal'] for r in rows))} deals; copy vs live value: median "
          f"|diff| {np.median(gap):.4f}, max {gap.max():.4f} (a copy fault shows here)", flush=True)

    def unit(m, side):
        """one life point of that side in log-odds, over the rows m (positive: a point of life is worth having)"""
        x = d["life_me" if side == "me" else "life_opp"][m]
        x = x[np.isfinite(x)]
        return (-x.mean() if side == "me" else x.mean()) if len(x) else float("nan")
    print(f"{'edit':<12} {'rows':>6} {'mean dlog-odds':>15} {'= life points':>14}", flush=True)
    all_m = np.ones(len(rows), dtype=bool)
    for e in EDITS:
        x = d[e][np.isfinite(d[e])]
        side = "opp" if e.endswith("_opp") else "me"
        u = unit(all_m, side)
        lp = (x.mean() / u if side == "me" else -x.mean() / u) if len(x) and u else float("nan")
        print(f"{e:<12} {len(x):>6} {x.mean() if len(x) else float('nan'):>+15.4f} {lp:>+14.2f}", flush=True)
        out.write(f"all\t{e}\t{len(x)}\t{x.mean() if len(x) else float('nan'):.5f}\t{lp:.4f}\n")
    print("\nby the opponent's life: a 2/2 of mine, a point of their life, the 2/2 in their life points", flush=True)
    print(f"{'opp life':<9} {'rows':>6} {'bears_me':>9} {'their pt':>9} {'2/2 =':>8}", flush=True)
    for b, lo, hi in LIFE_BANDS:
        m = (olife >= lo) & (olife <= hi)
        x = d["bears_me"][m]
        x = x[np.isfinite(x)]
        u = unit(m, "opp")
        if len(x) < 30:
            continue
        print(f"{b:<9} {len(x):>6} {x.mean():>+9.4f} {u:>+9.4f} {x.mean() / u if u else float('nan'):>8.2f}", flush=True)
        out.write(f"opp_life_{b}\tbears_me\t{len(x)}\t{x.mean():.5f}\t{x.mean() / u if u else float('nan'):.4f}\n")
    print("\nby my life: a point of my life, a 2/2 of theirs in my life points", flush=True)
    print(f"{'my life':<9} {'rows':>6} {'my pt':>9} {'bears_opp':>10} {'2/2 =':>8}", flush=True)
    for b, lo, hi in LIFE_BANDS:
        m = (life >= lo) & (life <= hi)
        x = d["bears_opp"][m]
        x = x[np.isfinite(x)]
        u = unit(m, "me")
        if len(x) < 30:
            continue
        print(f"{b:<9} {len(x):>6} {u:>+9.4f} {x.mean():>+10.4f} {-x.mean() / u if u else float('nan'):>8.2f}",
              flush=True)
        out.write(f"my_life_{b}\tbears_opp\t{len(x)}\t{x.mean():.5f}\t{-x.mean() / u if u else float('nan'):.4f}\n")
    out.close()


if __name__ == "__main__":
    main()
