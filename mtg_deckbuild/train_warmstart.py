"""Warm-start the deck builder by imitating the precon decklists (order-agnostic set imitation),
so generation 1 of the league already emits *playable* decks instead of noise.

A deck is a set, not a sequence, so we train order-agnostically: for a random prefix (a random
sub-multiset of a precon), the policy target is the uniform distribution over the *remaining* cards
of that precon (soft target, lower variance than one-hot on a random order). The value head at every
prefix regresses to that precon's observed win% (AZ "final outcome labels all prefixes"). All precons
are competent, so policy imitation is unweighted by default; the value head carries the win% spread.

Fully supervised on the 10 decklists -- no Forge needed -- so this runs before self-play is stable.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.encoding import PoolEncoder, build_universe, load_deck_dck
from mtg_deckbuild.net import DeckBuilderNet
from tools import forge_paths  # Forge's resource tree, derived from FORGE_HOME (single source; see that module)

ROOT = Path(__file__).resolve().parent.parent
DECK_DIR = forge_paths.PRECONS_DIR
DECK_GLOB = "Core Set 2019 Welcome Deck *.dck"


def deck_winrates(replay_dirs: list[Path]) -> dict[str, float]:
    """Absolute win% per deck name from self-play replays (default 0.5 for unobserved)."""
    wins: dict[str, int] = {}
    games: dict[str, int] = {}
    for d in replay_dirs:
        for fp in glob.glob(str(d / "*.json")):
            try:
                data = json.loads(Path(fp).read_text(encoding="utf-8"))
            except Exception:
                continue
            w = data.get("winner")
            names = data.get("deck_names") or []
            if w is None or len(names) < 2:
                continue
            for i, nm in enumerate(names[:2]):
                games[nm] = games.get(nm, 0) + 1
                if w == i:
                    wins[nm] = wins.get(nm, 0) + 1
    return {nm: wins.get(nm, 0) / g for nm, g in games.items() if g}


def deck_instances(deck: dict[str, int]) -> list[str]:
    out: list[str] = []
    for nm, c in deck.items():
        out.extend([nm] * c)
    return out


def make_batch(decks, winrates, encoder: PoolEncoder, batch_size: int, rng: random.Random, device):
    """Sample (partial-deck prefix -> remaining-card distribution) examples across the precons."""
    counts_b = torch.zeros(batch_size, encoder.P, device=device)
    target_b = torch.zeros(batch_size, encoder.P, device=device)
    value_b = torch.zeros(batch_size, device=device)
    for b in range(batch_size):
        di = rng.randrange(len(decks))
        deck, name = decks[di]
        insts = deck_instances(deck)
        rng.shuffle(insts)
        k = rng.randrange(0, len(insts))            # prefix length 0..size-1
        prefix, remaining = insts[:k], insts[k:]
        for nm in prefix:
            j = encoder.name_to_idx.get(nm)
            if j is not None:
                counts_b[b, j] += 1
        rem_counts: dict[int, int] = {}
        for nm in remaining:
            j = encoder.name_to_idx.get(nm)
            if j is not None:
                rem_counts[j] = rem_counts.get(j, 0) + 1
        total = sum(rem_counts.values())
        for j, c in rem_counts.items():
            target_b[b, j] = c / total              # uniform over remaining multiset
        value_b[b] = winrates.get(name, 0.5)
    return counts_b, target_b, value_b


def train(args):
    device = torch.device(args.device)
    deck_paths = sorted(DECK_DIR.glob(DECK_GLOB))
    universe = build_universe(deck_paths)
    features = CardFeatureTable(args.catalog)

    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)
    encoder = PoolEncoder(embedder, features, universe, device)

    decks = [(load_deck_dck(p), p.stem) for p in deck_paths]
    winrates = deck_winrates([ROOT / "data" / "replays" / d for d in args.replay_dirs])
    # map full deck-file stem -> winrate via deck_names recorded in replays (names match .dck stem)
    wr = {name: winrates.get(name, 0.5) for _, name in decks}
    print(f"universe={len(universe)} cards, {len(decks)} precons, static_dim={encoder.static_dim}")
    print("win% used:", {n.replace('Core Set 2019 Welcome Deck ', ''): round(v, 2) for n, v in wr.items()})

    net = DeckBuilderNet(static_dim=encoder.static_dim, d_model=args.d_model).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = random.Random(0)

    net.train()
    for step in range(args.steps):
        counts_b, target_b, value_b = make_batch(decks, wr, encoder, args.batch, rng, device)
        state = encoder.state_batch(counts_b)
        logits, value = net(**state)
        logp = torch.log_softmax(logits.masked_fill(~state["cand_legal"], float("-inf")), dim=-1)
        policy_loss = -(target_b * logp.nan_to_num(neginf=0.0)).sum(dim=-1).mean()
        value_loss = F.mse_loss(torch.sigmoid(value), value_b)
        loss = policy_loss + args.value_weight * value_loss
        opt.zero_grad(); loss.backward(); opt.step()
        if step % max(1, args.steps // 20) == 0 or step == args.steps - 1:
            print(f"step {step:5d}  loss={loss.item():.4f}  policy={policy_loss.item():.4f}  value={value_loss.item():.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": net.state_dict(), "static_dim": encoder.static_dim,
                "d_model": args.d_model, "universe": universe}, out)
    print(f"saved -> {out}")
    return net, encoder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin")
    p.add_argument("--replay-dirs", nargs="*", default=["core2019-az-selfplay-v2", "core2019-az-selfplay-v3"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "deckbuild" / "warmstart.pt")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
