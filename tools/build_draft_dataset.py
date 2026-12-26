"""Build a draft warm-start dataset for any single-set core-set-style block: simulate many
8-player draft pods using Forge's own pick-order ranking for that set (res/draft/rankings/*.rnk)
plus a simple color-discipline rule as the "good drafter" oracle, and save every seat's full pick
trajectory.

This directly targets the two failures found by testing the current (constructed-only-trained)
warmstart net in a real M10 draft: it takes basic lands over real playables, and shows no color
discipline across a 45-pick draft. The oracle is built to avoid both by construction (basic lands
are absent from the ranking file and score far below anything ranked; once ~5 picks have committed
to 2 colors, off-color cards are penalized) -- see mtg_deckbuild/draft_sim.py for the exact logic.

Set-agnostic by design: pass --edition/--rankings for whichever set you want data from (e.g. train
on M11 to test generalization to M10, rather than training and testing on the same set).

Output: one JSONL file, one line per (pod, seat) trajectory -- 45 pick-events each --
{"pool_before": {name: count}, "pack": [name, ...], "chosen": name}.

Usage:
    python -m tools.build_draft_dataset --set-code M11 \
        --edition "C:\\...\\Forge\\res\\editions\\Magic 2011.txt" \
        --rankings "C:\\...\\Forge\\res\\draft\\rankings\\m11.rnk" \
        --pods 300 --out data/deckbuild/m11_draft_trajectories.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft_sim import DraftOracle, parse_edition_by_rarity, parse_rankings, simulate_pod
from tools import forge_paths  # Forge's resource tree, derived from FORGE_HOME (single source; see that module)

FORGE_EDITIONS_DIR = forge_paths.EDITIONS_DIR
FORGE_RANKINGS_DIR = forge_paths.RANKINGS_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--set-code", default="M10",
                    help="Used to guess --edition/--rankings paths if not given explicitly "
                         "(assumes Forge's own naming convention: 'Magic 20XX.txt' + 'mXX.rnk')")
    ap.add_argument("--edition-name", default=None,
                    help="Full edition file name e.g. 'Magic 2010', if it doesn't follow the "
                         "--set-code-derived guess (e.g. non-core sets)")
    ap.add_argument("--edition", type=Path, default=None, help="Explicit edition file path")
    ap.add_argument("--rankings", type=Path, default=None, help="Explicit rankings file path")
    ap.add_argument("--pods", type=int, default=300, help="Number of 8-player pods to simulate")
    ap.add_argument("--players-per-pod", type=int, default=8)
    ap.add_argument("--open-picks", type=int, default=5,
                    help="Picks before the oracle commits to 2 colors (stays open before this)")
    ap.add_argument("--off-color-penalty", type=float, default=400.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None,
                    help="Default: data/deckbuild/<set-code lowercased>_draft_trajectories.jsonl")
    args = ap.parse_args()

    edition_path = args.edition
    if edition_path is None:
        edition_name = args.edition_name or f"Magic 20{args.set_code[1:]}"
        edition_path = FORGE_EDITIONS_DIR / f"{edition_name}.txt"
    rankings_path = args.rankings or (FORGE_RANKINGS_DIR / f"{args.set_code.lower()}.rnk")
    out_path = args.out or (ROOT / "data" / "deckbuild" / f"{args.set_code.lower()}_draft_trajectories.jsonl")

    print("Loading card features...")
    features = CardFeatureTable(args.catalog)

    print(f"Parsing rankings from {rankings_path}...")
    ranks = parse_rankings(rankings_path)
    print(f"  {len(ranks)} ranked cards")

    print(f"Parsing {args.set_code} rarity pools from {edition_path}...")
    by_rarity = parse_edition_by_rarity(edition_path)
    for r, names in by_rarity.items():
        print(f"  {r}: {len(names)} cards")

    oracle = DraftOracle(features, ranks, open_picks=args.open_picks,
                        off_color_penalty=args.off_color_penalty)
    rng = random.Random(args.seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_trajectories = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for pod_idx in range(args.pods):
            trajectories = simulate_pod(oracle, by_rarity, rng, n_players=args.players_per_pod)
            for seat, traj in enumerate(trajectories):
                fh.write(json.dumps({"pod": pod_idx, "seat": seat,
                                     "set_code": args.set_code, "picks": traj}) + "\n")
                total_trajectories += 1
            if (pod_idx + 1) % 50 == 0:
                print(f"  {pod_idx + 1}/{args.pods} pods simulated ({total_trajectories} trajectories so far)")

    total_picks = total_trajectories * 45
    print(f"\nDone: {total_trajectories} trajectories ({args.pods} pods x {args.players_per_pod} seats), "
          f"~{total_picks} individual pick examples")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
