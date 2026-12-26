"""Turn decklists / pools into the tensors ``DeckBuilderNet`` consumes.

A deck is always a sub-multiset of its pool, so we represent both over ONE fixed pool axis: the pool
is the candidate universe (P cards), and a *state* is a count vector over it (how many copies of each
pool card are in the deck so far). The deck view is just "pool cards with count>0". This avoids
variable-length deck padding entirely -- every state is a length-P count vector -- and makes batching
trivial.

Static per-card vector = text embedding (MatrixEmbeddingTable) ++ structured features
(CardFeatureTable). Dynamic count features are added inside the net at forward time.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import COLORS, CardFeatureTable

_DCK_LINE = re.compile(r"^(\d+)\s+([^|]+?)(?:\|.*)?$")


def load_deck_dck(path: Path) -> dict[str, int]:
    """Parse a Forge .dck [Main] section -> {card name: count}. Basic-land variants merge by name."""
    counts: dict[str, int] = {}
    section = None
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("["):
            section = line.lower()
            continue
        if section != "[main]" or not line:
            continue
        m = _DCK_LINE.match(line)
        if m:
            counts[m.group(2).strip()] = counts.get(m.group(2).strip(), 0) + int(m.group(1))
    return counts


def build_universe(deck_paths: list[Path]) -> list[str]:
    """Sorted distinct card names appearing across the given decks (the v1 candidate universe)."""
    names: set[str] = set()
    for p in deck_paths:
        names.update(load_deck_dck(p))
    return sorted(names)


class PoolEncoder:
    """Fixed candidate pool -> static feature matrix, copy limits, and state tensor builders.

    ``draft_counts`` (optional) caps each card's copy limit by how many are actually in a drafted
    pool (limited); omitted for constructed (limits come from the format rule: basics 30, else 4).

    ``format_copy_limit`` applies the CONSTRUCTED four-of rule on top of that. *** IT IS WRONG IN
    LIMITED, WHERE THERE IS NO PER-CARD CAP AT ALL: seven drafted Disentombs are seven legal deck
    slots. *** Leaving it on made the serve-time encoder disagree with the trainer, which builds
    its limits as the raw pool count (train_deckbuild_limited._example, `raw_limits`) -- so a
    6-copy slot trained as limit 6 and served as limit 4, differing in both the `deck_limits`
    FEATURE and the legality MASK. The masked-off copies' probability mass has to land somewhere,
    and basics are the only uncapped sink, so the error pushed in the over-landing direction.
    Few drafted pools contain a >4-copy nonbasic, so the effect is real but far too small to be
    the over-landing itself.
    """

    def __init__(
        self,
        embedder,                      # MatrixEmbeddingTable-like: .embed_name(name)->(E,), .dim
        features: CardFeatureTable,
        pool_cards: list[str],
        device: torch.device,
        draft_counts: dict[str, int] | None = None,
        format_copy_limit: bool = True,
        append_structured: bool = True,
    ) -> None:
        self.device = device
        self.features = features
        E = embedder.dim
        S = features.dim
        self.static_dim = E + (S if append_structured else 0)

        # Cards that don't resolve against the catalog (typo, wrong set, etc.) are dropped rather
        # than silently kept as an all-zero embedding+features row -- a "ghost" card with no real
        # signal that the net could still pick. Front-face names of double-faced/split/adventure
        # cards (catalog key "Front // Back") DO resolve, via CardFeatureTable.resolve_name.
        resolved_pool: list[str] = []
        dropped: list[str] = []
        for nm in pool_cards:
            if features.resolve_name(nm) is not None:
                resolved_pool.append(nm)
            else:
                dropped.append(nm)
        if dropped:
            print(f"PoolEncoder: dropping {len(dropped)} unresolvable card name(s): {dropped}")

        self.pool_cards = resolved_pool
        self.name_to_idx = {n: i for i, n in enumerate(self.pool_cards)}
        rows = []
        limits = []
        for nm in self.pool_cards:
            canonical = features.resolve_name(nm)
            emb = embedder.embed_name(canonical).detach().to(device).float()   # (E,)
            if append_structured:
                struct = torch.tensor(features.vector(canonical), device=device)   # (S,)
                rows.append(torch.cat([emb, struct]))
            else:
                # The embedder already carries the SCALED structured block (card_matrix.bin's
                # 414 = 365 script ++ 49 scaled). Appending again gives 463, which does not fail
                # until the first matmul.
                rows.append(emb)
            lim = features.copy_limit(canonical)
            if draft_counts is not None:
                have = draft_counts.get(nm, 0)
                lim = min(lim, have) if format_copy_limit else have
            limits.append(float(lim))
        self.static = torch.stack(rows)                                        # (P, static_dim)
        self.limits = torch.tensor(limits, device=device)                      # (P,)
        self.P = len(self.pool_cards)

    def counts_vector(self, deck: dict[str, int]) -> torch.Tensor:
        v = torch.zeros(self.P, device=self.device)
        for nm, c in deck.items():
            idx = self.name_to_idx.get(nm)
            if idx is not None:
                v[idx] = c
        return v

    def state_batch(self, counts: torch.Tensor) -> dict[str, torch.Tensor]:
        """counts: (B, P) copies-in-deck. -> kwargs for DeckBuilderNet.forward (deck view == pool view)."""
        B = counts.shape[0]
        static = self.static.unsqueeze(0).expand(B, -1, -1)                    # (B,P,static_dim)
        limits = self.limits.unsqueeze(0).expand(B, -1)                        # (B,P)
        deck_valid = counts > 0                                                # (B,P)
        pool_valid = (limits > 0).expand(B, -1)                               # available at all
        cand_legal = (limits - counts > 0) & pool_valid                       # remaining copies left
        return dict(
            deck_static=static, deck_counts=counts, deck_limits=limits, deck_valid=deck_valid,
            pool_static=static, pool_counts=counts, pool_limits=limits, pool_valid=pool_valid,
            cand_legal=cand_legal,
        )

    def deck_to_counts(self, deck: dict[str, int]) -> torch.Tensor:
        return self.counts_vector(deck)

    def counts_to_deck(self, counts: torch.Tensor) -> dict[str, int]:
        out: dict[str, int] = {}
        for i, c in enumerate(counts.tolist()):
            if c > 0:
                out[self.pool_cards[i]] = int(round(c))
        return out


def limited_pool_encoder(embedder, features: CardFeatureTable, drafted_counts: dict[str, int],
                         device: torch.device, append_structured: bool = True) -> PoolEncoder:
    """PoolEncoder for a POST-DRAFT limited deckbuild step: ``drafted_counts`` caps every card's
    copy limit to how many were physically drafted, EXCEPT basic lands, which get an unlimited
    (30) limit regardless of the draft -- a real limited deckbuilder gets as many as needed for
    free. Plain ``PoolEncoder(..., draft_counts=drafted_counts)`` would cap basics too, starving
    the builder down to whatever few basics were drafted and producing a near-landless deck
    (confirmed in tools/m10_draft_eval.py: 0 lands, then a correct-count fix requires this).

    ``format_copy_limit=False`` because limited has NO four-of rule -- the pool is the only limit.
    See PoolEncoder's docstring for what the constructed cap cost here."""
    from mtg_deckbuild.draft_sim import BASIC_LAND_NAMES
    pool_names = list(dict.fromkeys(list(drafted_counts.keys()) + list(BASIC_LAND_NAMES)))
    counts = dict(drafted_counts)
    for land in BASIC_LAND_NAMES:
        counts[land] = max(counts.get(land, 0), 30)
    return PoolEncoder(embedder, features, pool_names, device, draft_counts=counts,
                       format_copy_limit=False, append_structured=append_structured)


def color_restricted_pool(universe: list[str], features: CardFeatureTable, colors: set[str]) -> list[str]:
    """Subset of the universe castable in the given color identity (+ colorless), for color-conditioned
    warm-start. Basics of the chosen colors are kept; off-color basics dropped."""
    keep = []
    for nm in universe:
        f = features.features(nm)
        if f is None:
            continue
        ci = f.color_identity
        if ci and not ci.issubset(colors):
            continue  # off-color card
        if f.is_basic and ci and not ci.issubset(colors):
            continue
        keep.append(nm)
    return keep
