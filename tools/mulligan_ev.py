"""Compute E[V(N-card hand)] for each deck at each hand size (7, 6, 5, 4, 3, 2).

For each deck, draws `--samples` (default 1000) random hands of each size from the full
decklist, constructs a synthetic mulligan-time state (hand + empty board, turn 0, life 20/20,
opponent has 7 cards in hand but contents hidden), evaluates with the value head, and reports
the mean V per deck per hand size.

This gives us:
  - The threshold for "should I keep this 7?" (compare V(actual hand) vs E[V(6)])
  - Diagnostics on whether the value head even distinguishes hand quality from hand size
  - The full London-mulligan expected-value curve (7 -> 6 -> 5 -> ... -> 2)

No bridge needed — pure offline value-head evaluation.

Usage:
    python -m tools.mulligan_ev --model data/az/policy_value_selfplay_v1_best.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_az.embeddings import MatrixEmbeddingTable
from mtg_az.encoding import MAX_ACTIONS, state_to_tensors, build_legal_mask
from mtg_az.network import PolicyValueNet
from mtg_az.encoding import CARD_FEAT_DIM
from tools import forge_paths  # Forge's resource tree, derived from FORGE_HOME (single source; see that module)

DECK_DIR = forge_paths.PRECONS_DIR
DECK_PREFIX = "Core Set 2019 Welcome Deck"


def parse_deck(path: Path) -> list[str]:
    """Parse a .dck file into a flat list of card names (expanded by count)."""
    cards: list[str] = []
    in_main = False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "[Main]":
            in_main = True
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            in_main = False
            continue
        if not in_main or not stripped:
            continue
        parts = stripped.split(" ", 1)
        if len(parts) < 2:
            continue
        try:
            count = int(parts[0])
        except ValueError:
            continue
        card_and_set = parts[1]
        card_name = card_and_set.split("|")[0].strip()
        cards.extend([card_name] * count)
    return cards


def make_mulligan_state(hand_cards: list[str], opp_hand_size: int = 7) -> dict:
    """Construct a synthetic state representing the mulligan decision point.

    - Player 0 (us): hand = hand_cards, empty battlefield/graveyard
    - Player 1 (opp): hand size = opp_hand_size (contents hidden/empty for encoding), empty board
    - Turn 0, phase "" (pre-game), life 20/20, active_player = 0, player_index = 0
    """
    return {
        "players": [
            {"hand": hand_cards, "battlefield": [], "graveyard": []},
            {"hand": ["unknown"] * opp_hand_size, "battlefield": [], "graveyard": []},
        ],
        "stack": [],
        "life": [20, 20],
        "turn": 0,
        "active_player": 0,
        "phase": "",
        "player_index": 0,
    }


@torch.no_grad()
def evaluate_hand(net: PolicyValueNet, embedder, device: torch.device,
                  hand_cards: list[str], opp_hand_size: int = 7) -> float:
    """Value-head evaluation of a single opening hand."""
    state = make_mulligan_state(hand_cards, opp_hand_size)
    zones, scalars = state_to_tensors(state, embedder, device)
    mask = build_legal_mask([1], device)  # dummy mask (mulligan: keep=1, mull=0)
    _, value = net(zones.to(device), scalars, mask)
    return float(value[0].cpu())


@torch.no_grad()
def evaluate_hands_batched(net: PolicyValueNet, embedder, device: torch.device,
                           hands: list[list[str]], opp_hand_size: int = 7,
                           batch_size: int = 64) -> list[float]:
    """Batched value-head evaluation of many hands."""
    values = []
    for i in range(0, len(hands), batch_size):
        batch_hands = hands[i:i + batch_size]
        zones_list = []
        scalars_list = []
        for hand in batch_hands:
            state = make_mulligan_state(hand, opp_hand_size)
            z, s = state_to_tensors(state, embedder, device)
            zones_list.append(z)
            scalars_list.append(s)
        zones_batch = torch.cat(zones_list, dim=0)
        scalars_batch = torch.cat(scalars_list, dim=0)
        mask = build_legal_mask([1], device)
        mask_batch = mask.expand(len(batch_hands), -1)
        _, val = net(zones_batch, scalars_batch, mask_batch)
        values.extend(val.cpu().tolist())
    return values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--embed-matrix", type=Path,
                    default=ROOT / "data" / "az" / "card_embeddings.bin")
    ap.add_argument("--deck-dir", type=Path, default=DECK_DIR)
    ap.add_argument("--deck-prefix", default=DECK_PREFIX)
    ap.add_argument("--samples", type=int, default=1000,
                    help="Random hands per deck per hand size")
    ap.add_argument("--hand-sizes", type=int, nargs="+", default=[7, 6, 5, 4, 3, 2])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional output CSV path")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)

    payload = torch.load(args.model, map_location=device, weights_only=False)
    net = PolicyValueNet(
        card_dim=embedder.dim, max_actions=MAX_ACTIONS,
        hidden_dim=int(payload.get("hidden_dim", 512)),
        trunk_depth=int(payload.get("trunk_depth", 2)),
        card_feat_dim=int(payload.get("card_feat_dim", CARD_FEAT_DIM)),
        pool_mode=str(payload.get("pool_mode", "mean")),
        # Must match the width the checkpoint was TRAINED at, or trunk.0 shape-mismatches on load.
        scalar_dim=int(payload.get("scalar_dim", 21)),
        num_lib_zones=int(payload.get("num_lib_zones", 0)),
        # Was the one field not copied from self_play.build_agent. load_state_dict runs strict=False
        # below, so a plan-feat-trained checkpoint drops those weights SILENTLY rather than
        # shape-mismatching -- same class as the pool_mode/scalar_dim omissions elsewhere.
        plan_feat_dim=int(payload.get("plan_feat_dim", 0)),
    ).to(device)
    net.load_state_dict(payload.get("model_state_dict", payload), strict=False)
    net.eval()

    decks = sorted(args.deck_dir.glob(f"{args.deck_prefix}*.dck"))
    if not decks:
        raise SystemExit(f"No decks matching {args.deck_prefix!r} in {args.deck_dir}")

    rng = random.Random(args.seed)
    results: list[dict] = []

    print(f"Decks: {len(decks)}  Samples/hand-size: {args.samples}  "
          f"Hand sizes: {args.hand_sizes}  Device: {device}")
    print(f"{'Deck':<6} | " + " | ".join(f"  H={h}  " for h in args.hand_sizes))
    print("-" * (9 + 10 * len(args.hand_sizes)))

    for deck_path in decks:
        deck_cards = parse_deck(deck_path)
        label = deck_path.stem
        if label.startswith(args.deck_prefix):
            label = label[len(args.deck_prefix):].strip()

        row = {"deck": label}
        row_strs = []

        for hand_size in args.hand_sizes:
            if hand_size > len(deck_cards):
                row[f"ev_{hand_size}"] = float("nan")
                row_strs.append("   N/A  ")
                continue

            hands = []
            for _ in range(args.samples):
                hand = rng.sample(deck_cards, hand_size)
                hands.append(hand)

            values = evaluate_hands_batched(net, embedder, device, hands,
                                           opp_hand_size=7, batch_size=args.batch_size)
            ev = np.mean(values)
            std = np.std(values)
            row[f"ev_{hand_size}"] = ev
            row[f"std_{hand_size}"] = std
            row_strs.append(f"{ev:+.4f}")

        results.append(row)
        print(f"{label:<6} | " + " | ".join(f"{s:>8}" for s in row_strs))

    # Summary row (average across decks)
    print("-" * (9 + 10 * len(args.hand_sizes)))
    avg_strs = []
    for h in args.hand_sizes:
        vals = [r[f"ev_{h}"] for r in results if not np.isnan(r.get(f"ev_{h}", float("nan")))]
        if vals:
            avg_strs.append(f"{np.mean(vals):+.4f}")
        else:
            avg_strs.append("   N/A  ")
    print(f"{'AVG':<6} | " + " | ".join(f"{s:>8}" for s in avg_strs))

    # Detailed stats
    print(f"\n{'='*60}")
    print("Detailed per-deck stats (mean +/- std of value head output):\n")
    for row in results:
        print(f"  {row['deck']}:")
        for h in args.hand_sizes:
            ev = row.get(f"ev_{h}", float("nan"))
            std = row.get(f"std_{h}", float("nan"))
            if not np.isnan(ev):
                print(f"    {h} cards: {ev:+.4f} +/- {std:.4f}")
        print()

    # Optional CSV output
    if args.out:
        import csv
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = ["deck"] + [f"ev_{h}" for h in args.hand_sizes] + [f"std_{h}" for h in args.hand_sizes]
            writer.writerow(header)
            for row in results:
                writer.writerow([row["deck"]] + [row.get(f"ev_{h}", "") for h in args.hand_sizes]
                                + [row.get(f"std_{h}", "") for h in args.hand_sizes])
        print(f"\nCSV written to {args.out}")


if __name__ == "__main__":
    main()
