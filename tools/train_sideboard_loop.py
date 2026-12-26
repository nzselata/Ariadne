"""Does the builder's sideboard head stop hurting when it trains alone, on a stack that holds still?

Trains ONLY the spell net's sideboard path (sb_head, opp_proj, sb_wwd_proj), generation after generation, on a frozen
stack: the drafter, the three builder nets' build heads, the pilot, the mulligan head, the card matrix and universe all
come from one archived bundle (default: the lock-in stack, data/az/p5r/archive/g053_lockin). The head starts from a
given spell checkpoint's sideboard modules (default: the live p5r spell net's).

Each generation, in its own dir under --work:
  1. export the spell net (and its within-set win-when-drawn sidecar, from the bundle's value filter);
  2. the loop's own draft-step command (phase4_loop.draftplay_cmd) on --pods fresh pods across all six sets, every pod a
     rollout pod, NO draft/build deviations (-Daz.rolloutkinds=none), best-of-3 sideboarding on with a forced pair on
     every postboard game (-Daz.rolloutboardpairs=1), the bundle's matrix, universe and pilot;
  3. tools/train_sideboard_from_devs.py on that generation's pairs, KL to <work>/anchor/builder_spell.pt: the head as
     it started, re-snapshotted after every --anchor-every generations' updates (the anchor moves with the head);
  4. one progress row (flushed): the worth of the swaps the head MADE (vs keeping) and of the ones it DECLINED, with
     their standard errors, and the share of seats that boarded. The head is no longer net-harmful when the first is at
     least 0 with confidence and the second at most 0.
A generation with a `done` marker is skipped, so a killed run resumes at the next generation. The draft/build corpora
this mode does not use are deleted after each generation; the board files and pod dumps are kept.

    .venv\\Scripts\\python.exe -m tools.train_sideboard_loop --generations 20
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = sys.executable
SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
HEAD = ("sb_head.", "opp_proj.", "sb_wwd_proj.")


def loop_args(work: Path):
    """The production loop's parsed arguments, from its recorded launch line, with this run's work dir."""
    import tools.phase4_loop as L
    line = (ROOT / "data/az/p5r/launch_args.txt").read_text(encoding="utf-8").strip().splitlines()[-1]
    argv = line.split("tools/phase4_loop.py", 1)[1].split()
    saved = sys.argv
    sys.argv = ["phase4_loop.py"] + argv
    orig = argparse.ArgumentParser.parse_args
    cap = {}

    def pa(self, *x, **k):
        ns = orig(self, *x, **k)
        if hasattr(ns, "rollout_board"):
            cap["a"] = ns
            raise SystemExit(0)
        return ns

    argparse.ArgumentParser.parse_args = pa
    try:
        L.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = saved
    a = cap["a"]
    a.work = work.resolve()
    a.rollout_board = True
    return L, a


def setup(work: Path, bundle: Path, head_from: Path) -> None:
    """The frozen stack's files in --work, and the spell net = the bundle's trunk + head_from's sideboard modules."""
    work.mkdir(parents=True, exist_ok=True)
    for f in ("drafter_cur.bin", "builder_land_cur.bin", "value_filter.json"):
        if not (work / f).exists():
            shutil.copy2(bundle / "work" / f, work / f)
    spell = work / "builder_spell.pt"
    if not spell.exists():
        base = torch.load(bundle / "work" / "builder_spell.pt", map_location="cpu", weights_only=False)
        head = torch.load(head_from, map_location="cpu", weights_only=False)["model_state_dict"]
        sd = dict(base["model_state_dict"])
        n = 0
        for k, v in head.items():
            if k.startswith(HEAD):
                sd[k] = v.clone()
                n += 1
        if not any(k.startswith("sb_wwd_proj.") for k in sd):
            raise SystemExit(f"{head_from} carries no sb_wwd_proj: not a value-input sideboard head")
        base["model_state_dict"] = sd
        base.pop("optim_state_dict", None)
        base["sideboard_loop"] = {"trunk": str(bundle / "work" / "builder_spell.pt"), "head_from": str(head_from),
                                  "tensors": n}
        torch.save(base, spell)
        print(f"spell net: trunk from {bundle.name}, {n} sideboard tensors from {head_from}", flush=True)


def pilot_mismatch(log: Path, weights: Path, solver_value: Path, mull_head: Path, proc, wait_s: float = 300.0) -> str:
    """What the JVM says its pilot is (DraftPilot's PILOT line), against what the bundle recorded; "" when they
    agree. The JVM's own line is the source, not the command: a path that never reached it cannot match."""
    import os
    import re
    same = lambda x, y: os.path.normcase(os.path.realpath(x)) == os.path.normcase(os.path.realpath(y))
    deadline = time.time() + wait_s
    while time.time() < deadline and proc.poll() is None:
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        m = re.search(r"^PILOT: (.+?) \(greedy\), solver \S+ discard \S+ value (.+?), mulligan head (.+)$", text, re.M)
        if m:
            got = dict(zip(("weights", "solver value", "mulligan head"), (x.strip() for x in m.groups())))
            want = {"weights": weights, "solver value": solver_value, "mulligan head": mull_head}
            return "; ".join(f"{k} {got[k]} (bundle: {want[k]})" for k in want if not same(got[k], want[k]))
        time.sleep(2)
    return "" if proc.poll() not in (None, 0) else "no PILOT line"   # a JVM that died is reported by its exit code


def match_count(gdir: Path) -> tuple[int, int]:
    """(decided base games, game 2s played): every decided base game of a rollout pod owes its match."""
    owed = played = 0
    for f in gdir.rglob("*.resume.tsv"):
        for ln in open(f, encoding="utf-8"):
            t = ln.rstrip("\n").split("\t")
            owed += t[0] == "b" and len(t) > 3 and t[3] in ("0", "1")
    for f in gdir.rglob("*.board_games.tsv"):
        played += sum(1 for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t") if r["game"] == "2")
    return owed, played


def worth_row(gdir: Path) -> dict:
    """The generation's scored pairs: worth of the swaps the head made and of those it declined, and how often it boarded."""
    devs, games = [], []
    for f in gdir.rglob("*.board_devs.tsv"):
        devs += list(csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"))
    for f in gdir.rglob("*.board_games.tsv"):
        games += list(csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"))
    sc = [r for r in devs if r["outcome"] == "scored"]
    # the result difference, the label the head trains on (train_sideboard_from_devs --outcome-adv)
    made = [-float(r["adv_outcome"]) for r in sc if r["kind"] == "keep"]      # alt dropped the head's swaps
    declined = [float(r["adv_outcome"]) for r in sc if r["kind"] == "swap"]   # alt made the head's top swap
    se = lambda x: statistics.pstdev(x) / len(x) ** 0.5 if len(x) > 1 else float("nan")
    boarded = sum(1 for r in games for c in ("swaps_a", "swaps_b") if r[c] != "-")
    return {"postboard_games": len(games), "scored": len(sc),
            "seats_boarded": boarded / max(1, 2 * len(games)),
            "made_n": len(made), "made_worth": statistics.fmean(made) if made else float("nan"), "made_se": se(made),
            "declined_n": len(declined), "declined_worth": statistics.fmean(declined) if declined else float("nan"),
            "declined_se": se(declined)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/sbtrain")
    ap.add_argument("--bundle", type=Path, default=ROOT / "data/az/p5r/archive/g053_lockin",
                    help="the archived generation whose nets, pilot and representation stay frozen")
    ap.add_argument("--build-bundle", type=Path, required=True,
                    help="the served agent bundle whose build settings every deck is built with (phase4_loop "
                         "build_decode_flags: its shape pass, re-query, colour terms and the limited mana solver)")
    ap.add_argument("--head-from", type=Path, default=ROOT / "data/az/p5r/builder_spell.pt",
                    help="spell checkpoint whose sideboard modules the head starts from")
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--pods", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=424_000)
    ap.add_argument("--pairs-every", type=int, default=1, help="-Daz.rolloutboardpairs: a forced pair every N games")
    ap.add_argument("--pool-gens", type=int, default=1,
                    help="each update trains on this many generations' pairs, the newest and the ones before it")
    ap.add_argument("--anchor-every", type=int, default=5, help="re-snapshot the anchor after this many updates, as "
                                                                   "phase4_loop --anchor-every")
    a0 = ap.parse_args()
    work = a0.work.resolve()
    bundle = a0.bundle.resolve()
    setup(work, bundle, a0.head_from.resolve())
    L, a = loop_args(work)
    a.build_bundle = a0.build_bundle.resolve()
    repr_dir = bundle / "repr"
    # *** THE PILOT IS THE BUNDLE'S, WHOLE. *** loop_args carries the LIVE loop's launch line, whose mulligan head and
    # solver value move on after the bundle was archived; the bundle's manifest names the ones its stack played with.
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    pilot = bundle / "pilot" / Path(manifest["pilot_bin"]).name
    a.solver_refit = False
    a.solver_value = bundle / "solver" / Path(manifest["solver_value"]).name
    a.mull_head = bundle / "mull" / Path(manifest["mull_head"]).name
    for f in (pilot, a.solver_value, a.mull_head):
        if not f.exists():
            raise SystemExit(f"{bundle.name} does not hold {f.name}: not a complete stack to freeze")
    extra = ["-Daz.rolloutkinds=none", f"-Daz.rolloutboardpairs={a0.pairs_every}",
             f"-Daz.matrix={repr_dir / 'card_matrix.bin'}",
             f"-Daz.pilotmatrix={repr_dir / 'card_matrix.bin'}", f"-Daz.cardindex={repr_dir / 'card_index.txt'}"]
    progress = work / "progress.tsv"
    if not progress.exists():
        progress.write_text("gen\tpostboard_games\tscored\tseats_boarded\tmade_n\tmade_worth\tmade_se\tdeclined_n\t"
                            "declined_worth\tdeclined_se\tupdated\tseconds\n", encoding="utf-8")
    print(f"sideboard-only training: {a0.pods} pods/gen, frozen stack {bundle.name}, pilot {pilot.name}, "
          f"pairs every {a0.pairs_every}", flush=True)
    anchor = work / "anchor" / "builder_spell.pt"
    if not anchor.exists():
        anchor.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "builder_spell.pt", anchor)
    for g in range(a0.generations):
        gdir = work / f"g{g:03d}"
        if (gdir / "done").exists():
            continue
        t0 = time.time()
        gdir.mkdir(parents=True, exist_ok=True)
        subprocess.run([PY, "-m", "tools.export_builder_weights", "--model", work / "builder_spell.pt",
                        "--out", work / "builder_spell_cur.bin"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        subprocess.run([PY, "-m", "tools.export_sideboard_wwd", "--blob", work / "builder_spell_cur.bin",
                        "--value-filter", work / "value_filter.json", "--universe", repr_dir / "draft_universe.bin",
                        "--matrix", repr_dir / "card_matrix.bin"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        cmd = [str(x) for x in L.draftplay_cmd(a, g, pilot, gdir, a0.pods, a0.seed + g * 7_919, a0.threads, a.xmx,
                                                rollout_pods=a0.pods, sets=SETS)]
        k = cmd.index("forge.azbridge.DraftPlay")
        cmd[k:k] = extra
        with open(gdir / "draftplay.log", "w", encoding="utf-8") as lg:
            proc = subprocess.Popen(cmd, cwd=str(L.FORGE), stdout=lg, stderr=subprocess.STDOUT)
            bad = pilot_mismatch(gdir / "draftplay.log", pilot, a.solver_value, a.mull_head, proc)
            if bad:
                proc.kill()
                raise SystemExit(f"gen {g}: the draft step is not running the bundle's pilot: {bad}")
            rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"gen {g}: draft step exited {rc}; see {gdir / 'draftplay.log'}")
        owed, played = match_count(gdir)
        if played < owed:
            # a generation missing matches is a biased remnant of one, not a smaller sample: never train on it
            raise SystemExit(f"gen {g}: {played} of {owed} decided base games have a game 2; not training on it")
        older = [work / f"g{h:03d}" for h in range(g - 1, g - a0.pool_gens, -1) if (work / f"g{h:03d}" / "done").exists()]
        r = subprocess.run([PY, "-m", "tools.train_sideboard_from_devs", "--work", work, "--gdir", gdir,
                            *(["--also", *older] if older else []),
                            "--matrix", repr_dir / "card_matrix.bin", "--universe", repr_dir / "draft_universe.bin",
                            "--index", repr_dir / "card_index.txt", "--journal", work / "journal.jsonl"],
                           cwd=ROOT, capture_output=True, text=True)
        (gdir / "train_sideboard.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"gen {g}: head update failed; see {gdir / 'train_sideboard.log'}")
        row = worth_row(gdir)
        updated = "wrote the sideboard path" in r.stdout
        with open(progress, "a", encoding="utf-8") as f:
            f.write("\t".join(str(x) for x in [g, row["postboard_games"], row["scored"], f"{row['seats_boarded']:.3f}",
                                               row["made_n"], f"{row['made_worth']:+.4f}", f"{row['made_se']:.4f}",
                                               row["declined_n"], f"{row['declined_worth']:+.4f}",
                                               f"{row['declined_se']:.4f}", int(updated),
                                               f"{time.time() - t0:.0f}"]) + "\n")
        print(f"gen {g}: {row['postboard_games']} postboard games, {100 * row['seats_boarded']:.1f}% of seats boarded; "
              f"swaps MADE {row['made_worth']:+.4f} +- {row['made_se']:.4f} (n {row['made_n']}), DECLINED "
              f"{row['declined_worth']:+.4f} +- {row['declined_se']:.4f} (n {row['declined_n']}); head "
              f"{'updated' if updated else 'NOT updated'}; {time.time() - t0:.0f} s", flush=True)
        if updated:
            shutil.copyfile(work / "builder_spell.pt", gdir / "builder_spell.after.pt")   # every head stays evaluable
        if updated and a0.anchor_every > 0 and (g + 1) % a0.anchor_every == 0:
            shutil.copyfile(work / "builder_spell.pt", anchor)
            print(f"gen {g}: anchor re-snapshotted", flush=True)
        for sub in ("d", "b"):
            shutil.rmtree(gdir / sub, ignore_errors=True)
        (gdir / "done").write_text(json.dumps(row), encoding="utf-8")


if __name__ == "__main__":
    main()
