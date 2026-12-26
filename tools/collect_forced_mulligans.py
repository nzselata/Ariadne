"""Play games with FORCED mulligans and a FROZEN pilot, and log the kept hands. Nothing else.

This is a data-collection run, not a training loop. `rnad_loop` was the wrong vehicle: it trains on
each generation and writes a checkpoint, so the policy moves WHILE we are estimating
P(win | hand) for it -- the quantity would be a moving target -- and the rollout machinery it
carries is pure waste here (its unseeded-bottom interaction also made every replay diverge).

So: one JVM, frozen weights, `rollout=0`, play N games, stop. The JVM writes the rows itself (see
ForcedMulligan), so this script's only job is to hold the server open while the games run.

The corpus that comes out of tools/build_forced_mulligan_corpus.py is an unbiased sample of
P(win | exact kept hand, on the play, opponent's depth): the depth is forced 7 down to 4, the keep
is forced at that depth, and the London bottoming is a seeded uniform subset rather than a choice.

    .venv\\Scripts\\python.exe tools/collect_forced_mulligans.py \\
        --decks data/az/limited/p4_g005/decklist.txt \\
        --weights checkpoints/an46d_pilot_f70/gen027.bin \\
        --games 3000 --out data/az/forcedmull/fm.tsv
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.selfplay_server import SelfPlayServer   # noqa: E402

# rnad_loop splits --jvm-flags on whitespace and this repo lives under "Magic AI", so any path in a
# flag must not contain a space. The junction is the documented workaround (see pilot_step).
NOSPACE = ("\\Magic AI\\", "\\MagicAI\\")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decks", type=Path, required=True, help="a decklist.txt of pairings")
    ap.add_argument("--weights", type=Path, required=True, help="the FROZEN pilot (.bin)")
    ap.add_argument("--out", type=Path, required=True, help="the forced-mulligan tsv")
    ap.add_argument("--games", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-k", type=int, default=3, help="deepest forced mulligan (3 = down to 4)")
    ap.add_argument("--salt", type=int, default=0, help="changes which depth each game is assigned")
    ap.add_argument("--depth-weights", dest="depth_weights", default="4,4,1,1",
                    help="relative frequency of forced depths 0..max-k. Biased to sevens and "
                         "sixes: fours and fives are rare in play and easy to rank (almost any "
                         "four is a keep), so a uniform split spends half the budget where no "
                         "decision is close.")
    ap.add_argument("--seat", type=int, default=2, choices=[0, 1, 2], help="2 = both seats")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--xmx", default="12g")
    ap.add_argument("--solver-value", type=Path, default=None)
    ap.add_argument("--name", default="fmcollect")
    a = ap.parse_args()

    out = Path(str(a.out.resolve()).replace(*NOSPACE))
    if " " in str(out):
        raise SystemExit(f"--out resolves to a path with a space ({out}); the JVM flag would split")
    out.parent.mkdir(parents=True, exist_ok=True)

    flags = (f"-Daz.forcedmull={a.seat} -Daz.forcedmulllog={out} "
             f"-Daz.forcedmullmax={a.max_k} -Daz.forcedmullsalt={a.salt} "
             f"-Daz.forcedmullweights={a.depth_weights}")
    print(f"forced-mulligan collection: {a.games} games, k in 0..{a.max_k} "
          f"(weights {a.depth_weights}), seat {a.seat}")
    print(f"  weights (frozen): {a.weights}")
    print(f"  log:              {out}")

    serve = ROOT / "data" / "az" / f"serve_{a.name}"
    # The server refuses to append to an existing corpus (rightly -- mixing two generations' rows
    # is how a corpus silently stops being on-policy). We never READ this one: the rows we want are
    # the ones ForcedMulligan writes. So take a fresh directory per run and drop it afterwards.
    corpus = serve / f"corpus_{int(time.time())}"
    # *** THE DECKLIST MUST BE ABSOLUTE. *** The JVM runs with its cwd at the Forge home, not
    # the repo, so a relative path dies with NoSuchFileException in SelfPlay.main -- which is
    # exactly how a first attempt failed.
    server = SelfPlayServer(ROOT, f"{a.name}_serve", serve, a.decks.resolve(),
                            a.threads, a.xmx, flags)
    server.start()
    t0 = time.time()
    try:
        done, _log = server.batch(
            games=a.games, seed=a.seed,
            # The corpus is a required argument and the JVM writes one; we do not read it. The
            # decisions in it are ordinary policy decisions -- the FORCED mulligans are deliberately
            # not among them (ForcedMulligan answers without going through waitForChoiceSafe), so
            # nothing off-policy is being recorded as if the policy had chosen it.
            corpus=corpus,
            weights=a.weights.resolve(),
            rollout=0,
            solvervalue=a.solver_value.resolve() if a.solver_value else None,
            timeout=max(600.0, a.games * 2.0),
        )
    finally:
        server.stop()
        shutil.rmtree(corpus, ignore_errors=True)
    print(f"  done in {time.time() - t0:.0f} s: {done}")
    if a.out.exists():
        n = sum(1 for _ in a.out.open(encoding='utf-8')) - 1
        print(f"  {n} rows -> {a.out}")
    else:
        print(f"  *** NO LOG WRITTEN at {a.out} -- check -Daz.forcedmull reached the JVM ***")


if __name__ == "__main__":
    main()
