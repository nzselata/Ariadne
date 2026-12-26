"""Per-card featurizer for the v2 mulligan head.

Turns a card NAME into the two channels the model reads:
  - the flags2 text embedding (``data/az/card_embeddings.bin``, dim 256)
  - the structured feature vector (``mtg_deckbuild.card_features``, STRUCTURED_DIM)

Names only. Hand + deck + on-play is genuinely all the information available at mulligan time, so
there is no game-state tensor here -- which is what makes the train/serve feature skew that disabled
the v1 head impossible by construction rather than merely fixed.

NO predicted-strength channel, on purpose. ``light_strength_anchored`` is supervised on
``data/17lands/strength_targets.jsonl`` and every held-out set's cards are in those targets, so
feeding it would make the held-out FDN number
measure recall instead of generalisation. Both channels here are clean: the flags2 matrix is the
card-SCRIPT encoder and is not outcome-trained.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from mtg_deckbuild.card_features import CARD_TYPES, COLORS_C, STRUCTURED_DIM, CardFeatureTable

# A name resolving to nothing yields SILENT ZEROS from CardFeatureTable.vector(), so coverage is
# asserted rather than trusted. Nearly all 17lands names resolve; the misses are DFC back faces,
# which _FaceAliases recovers.
MAX_UNRESOLVED_FRAC = 0.005

# Slot indices into the STRUCTURED vector, DERIVED from the layout rather than written down.
#
# They live here, in one place, because a hardcoded copy already went wrong: the serving path
# (mulligan_v2_serving, compare_mulligan_forge_vs_v2) used LAND_SLOT, CMC_SLOT = 0, 1 while training
# used 15, 0. Slot 0 is cmc/10, so serving's `is_land` selected every card with cmc > 5 -- Colossal
# Dreadmaw was a land and Mountain was not, and the model's hand_lands / deck_lands / deck_cmc
# scalars were garbage at inference while correct in training. Nothing raised: the shapes match and
# the values stay in range. That is the train/serve skew that killed the v1 head, reintroduced
# one layer up.
#
# card_features layout: cmc/10, generic/10, pips[WUBRGC], produces[WUBRGC], produces_any, types[7].
# Deriving from the same constants means appending a feature can never silently move them again.
CMC_SLOT = 0
GENERIC_SLOT = 1
_TYPE_BASE = 2 + len(COLORS_C) + len(COLORS_C) + 1
LAND_SLOT = _TYPE_BASE + CARD_TYPES.index("land")

# How many deck cards MulliganPolicy looks at. It TRUNCATES (`d[:max_deck]`) rather than shaping a
# tensor, so this is a data-coverage choice, not an architecture one -- the same checkpoint runs at
# any value.
#
# 60, sized for the largest deck served, not the corpus. The 17lands training corpus is 40-44 card
# limited lists (the extractor pads to 64), so training saw only padding above ~44 and a smaller
# bound looked harmless -- and train_mulligan_v2 carried 48 while serving carried 60. At 48 a
# 60-card constructed Welcome Deck loses 12 real cards off the end, which distorts the land ratio
# the policy reasons over, in exactly the way that deduplicating the deck once drove the
# mulligan rate to near zero. Defined HERE beside the slot indices for the same reason they live here:
# two copies of a constant that must agree is how the LAND_SLOT skew happened.
MAX_DECK = 60


def build_land_lookup(catalog_path: Path) -> dict[str, bool]:
    """lowercase card name -> is_land, from the catalog's Scryfall-derived type line
    (catalog "segment" is "{mana cost} | Type line | text" for spells, or just
    "Basic Land - X" / "Land ..." for lands, which carry no mana-cost prefix).

    Moved here from the deleted mtg_az/mulligan_net.py, which held the retired v1 head. The two
    surviving callers (tools/compare_mulligan_forge_vs_v2, tools/mulligan_skill_decomposition) are
    v2 tools that only ever wanted the land map.

    PREFER MulliganCardTable's struct[:, LAND_SLOT] WHEREVER A TABLE ALREADY EXISTS. This lookup is
    catalog-only, so a name absent from the catalog silently reads as NON-LAND -- hundreds of such
    names across the 17lands pools, enough to distort a land-count census badly: it overstates
    0-land opening hands by orders of magnitude against the struct-based count.
    CardFeatureTable recovers those through its face aliases; this does not.
    """
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    lookup: dict[str, bool] = {}
    for entry in catalog:
        name = entry.get("name")
        segment = entry.get("segment", "")
        if not name:
            continue
        parts = segment.split("|")
        type_line = parts[1] if len(parts) > 1 else parts[0]
        lookup[str(name).lower()] = "Land" in type_line
    return lookup


# REMOVED 2026-08-03: land_count_for_hand -- zero callers. Its own docstring recorded that the
# surviving users of the deleted v1 head only ever wanted build_land_lookup's map, and it
# undercounted anyway (uncatalogued names read as non-land). Use MulliganCardTable.struct[:, LAND_SLOT].


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _FaceAliases:
    """Maps either face of a double-faced/split/adventure card to its full catalog name.

    CardFeatureTable.resolve_name only aliases the FRONT face, but 17lands names some cards by their
    back face -- KHM lists "Toralf's Hammer" (back of Toralf, God of Fury) and "Searstep Pathway"
    (back of a Pathway land) as their own columns. Those are the only reason coverage is not 100%.
    """

    def __init__(self, catalog_path: Path):
        catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        self._by_face: dict[str, str] = {}
        for entry in catalog:
            name = entry.get("name")
            if not name or " // " not in name:
                continue
            for face in name.split(" // "):
                # First writer wins: a face name shared by two cards is ambiguous, and preferring
                # the earlier catalog entry at least makes it deterministic.
                self._by_face.setdefault(face.strip(), name)

    def get(self, name: str) -> str | None:
        return self._by_face.get(name)


class MulliganCardTable:
    """Name -> (embedding row, structured vector), for a fixed vocabulary of card names.

    Build it once over the union of every card name in the corpus, then index by integer id.
    ``embed_md5`` is recorded so a checkpoint can refuse a matrix it did not train on -- swapping
    ``card_embeddings.bin`` under a trained model raises nothing on its own, since the dimension
    matches, and it can silently invalidate a whole finding.
    """

    def __init__(self, names: list[str], catalog_path: Path, embed_bin: Path):
        from mtg_az.embeddings import MatrixEmbeddingTable

        self.names = list(names)
        self.name_to_id = {n: i for i, n in enumerate(self.names)}
        self.embed_md5 = file_md5(Path(embed_bin))

        feat_table = CardFeatureTable(Path(catalog_path))
        aliases = _FaceAliases(catalog_path)
        embedder = MatrixEmbeddingTable(Path(embed_bin), device=None)
        emb_index = embedder._name_to_idx
        emb_matrix = embedder._matrix.cpu().numpy()
        self.embed_dim = int(embedder.dim)

        n = len(self.names)
        self.struct = np.zeros((n, STRUCTURED_DIM), dtype=np.float32)
        self.embed = np.zeros((n, self.embed_dim), dtype=np.float32)
        self.resolved: list[str | None] = []

        unresolved: list[str] = []
        no_embed: list[str] = []
        for i, raw in enumerate(self.names):
            canon = feat_table.resolve_name(raw) or aliases.get(raw)
            self.resolved.append(canon)
            if canon is None:
                unresolved.append(raw)
                continue
            self.struct[i] = feat_table.vector(canon)
            # card_embeddings.bin keys are LOWERCASED ('lightning bolt', not 'Lightning Bolt').
            # Looking up the cased catalog name silently returns zeros for every card.
            row = emb_index.get(canon.lower())
            if row is None:
                no_embed.append(raw)
                continue
            self.embed[i] = emb_matrix[row]

        self.unresolved = unresolved
        self.no_embed = no_embed
        frac = len(unresolved) / max(n, 1)
        if frac > MAX_UNRESOLVED_FRAC:
            raise ValueError(
                f"{len(unresolved)}/{n} card names ({frac:.2%}) resolve to nothing in "
                f"{catalog_path}; CardFeatureTable.vector() would return silent zeros for them. "
                f"Examples: {unresolved[:10]}"
            )
        # Gated just as hard as the structured channel. Both fail the same silent way -- a zero row
        # is a legal input, so nothing downstream raises; a case-mismatched lookup zeroed every
        # card here and only this check caught it.
        emb_frac = len(no_embed) / max(n, 1)
        if emb_frac > MAX_UNRESOLVED_FRAC:
            raise ValueError(
                f"{len(no_embed)}/{n} card names ({emb_frac:.2%}) have no row in {embed_bin} "
                f"(keys there are lowercased). Examples: {no_embed[:10]}"
            )

    def summary(self) -> str:
        return (
            f"MulliganCardTable: {len(self.names)} cards, embed_dim={self.embed_dim} "
            f"(md5 {self.embed_md5[:8]}), struct_dim={STRUCTURED_DIM}, "
            f"unresolved={len(self.unresolved)}, missing_embedding={len(self.no_embed)}"
        )
