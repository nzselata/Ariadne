"""What win rate did OUR OWN drafted decks earn, and which picks earned it?

Converts a tools/draft_play_eval run into the trajectory format train_draft_rl consumes:
{"set_code", "picks": [{pool_before, pack, chosen}], "winrate", "games"}.

*** WHY THIS EXISTS, AND WHY forgerr CANNOT SUBSTITUTE FOR IT. ***
AWR is advantage-weighted behaviour CLONING: it upweights the actions in its data that preceded
wins. That only climbs if the data is OUR policy's own actions measured against an external field.

`forgerr_draft_awr.jsonl` is neither. It is Forge's bots drafting in a closed 8-seat round robin, so
every pod's win rates sum to 0.5 by construction -- the between-pod component that would carry
absolute quality is identically zero, and the only signal left is which Forge bot beat which other
Forge bot. AWR on it clones the better Forge bot, and its fixed point is Forge parity: drafters
trained that way land at parity with the bots on every axis.

What AWR needs is trajectories of this shape: our own drafts, played against the bot field, with a
mean win rate away from 0.5 -- i.e. an absolute "better than the field" direction to climb. This tool reproduces that corpus from a normal eval run.

    python -m tools.build_selfplay_draft_trajectories \\
        --run-dir data/deckbuild/podeval/drafter_msetonly \\
        --arm forge_awr --out data/deckbuild/selfplay_draft_traj.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, nargs="+", required=True,
                    help="one or more draft_play_eval --out-dir directories")
    ap.add_argument("--arm", nargs="*", default=None,
                    help="only these arm labels (default: all). A '#forge' contender is never a "
                         "trajectory -- those decks are Forge's build, not our picks.")
    ap.add_argument("--min-games", type=int, default=20,
                    help="drop pods with fewer games than this; a win rate off a handful of games "
                         "is noise and AWR would weight it as signal")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # (arm, pod) -> [wins, games], summed over opponents
    rec: dict[tuple, list[int]] = collections.defaultdict(lambda: [0, 0])
    for d in args.run_dir:
        for f in sorted(Path(d).glob("results.shard*.jsonl")):
            for line in f.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                arm = str(r.get("arm", ""))
                if arm.endswith("#forge"):
                    continue          # Forge's build of our pool: not our picks
                rec[(arm, r.get("pod"))][0] += int(r.get("wins") or 0)
                rec[(arm, r.get("pod"))][1] += int(r.get("games") or 0)

    n_out = n_thin = n_nopicks = 0
    per_arm: dict[str, int] = collections.Counter()
    wr_sum = 0.0
    with args.out.open("w", encoding="utf-8") as out:
        for d in args.run_dir:
            for pj in sorted(Path(d).glob("*_pod*/pool.json")):
                pool = json.loads(pj.read_text(encoding="utf-8"))
                arm, pod = pool.get("arm"), pool.get("pod")
                if args.arm and arm not in args.arm:
                    continue
                picks = pool.get("picks") or []
                if not picks:
                    n_nopicks += 1
                    continue
                wins, games = rec.get((arm, pod), [0, 0])
                if games < args.min_games:
                    n_thin += 1
                    continue
                out.write(json.dumps({
                    "set_code": pool.get("set_code"),
                    "picks": picks,
                    "winrate": wins / games,
                    "games": games,
                    "pod": pod,
                    "arm": arm,
                }) + "\n")
                n_out += 1
                per_arm[arm] += 1
                wr_sum += wins / games

    print(f"wrote {n_out} trajectories -> {args.out}")
    if n_out:
        print(f"  by arm: {dict(per_arm)}")
        # *** THE DIAGNOSTIC THAT MATTERS. *** A mean at 0.500 means the corpus is a closed round
        # robin and carries no absolute-quality signal for AWR to climb; see the module docstring.
        print(f"  mean win rate {wr_sum / n_out:.3f}  "
              f"(0.500 = closed round robin, NO absolute signal -- do not train AWR on it)")
    if n_thin:
        print(f"  {n_thin} pod(s) dropped for <{args.min_games} games")
    if n_nopicks:
        print(f"  {n_nopicks} pod(s) had no recorded pick trajectory")
    return 0 if n_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
