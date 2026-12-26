"""Card embedding lookup for game state encoding."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch

from mtg_embed.embed import embed_texts, load_encoder

# Relative weight of the structured block against the text block when the two are concatenated.
# RECOVERED from the pre-baked card_embeddings_struct.bin, whose structured tail was exactly
# card_features.vector(name) * 0.246096 (the same ratio on every non-zero element, i.e. a single
# constant). Kept so the structured/text balance the play net trains against is unchanged
# from every prior run -- raw card_features values run ~4x larger and would silently re-weight the
# first Linear's input. It is a knob now rather than a number frozen inside a binary.
STRUCT_FEATURE_SCALE = 0.246096

# *** THE CARD REPRESENTATION THE JAVA ACTOR IS BUILT ON. Decided 2026-09-04. ***
# Forge's card SCRIPTS (mtg_embed/script_features.py -- multi-hot over 460 effect verbs, 398
# trigger modes, 249 keywords, 380 flags, plus numeric params) rather than the learned
# LightCardEncoder text embedding. 365-d here; MatrixEmbeddingTable(structured=True) appends
# card_features' 49-d block at load, so nets are built at card_dim 414.
#
# WHY: the raw scripts beat the learned encoder on LSV LOSO at matched rank, and the learned
# encoder also loses to bag-of-words and to untrained DistilBERT. The scripts are ground truth on
# disk for exactly the cards Forge can play -- which is exactly the set the agent plays -- so a
# learned text->script approximation pays a fidelity cost for a generalisation we never spend.
# The wider input makes card_proj, the dominant op of the forward pass, dearer, and that was
# accepted.
#
# ONE DEFINITION so the index and the matrix cannot drift: tools/gen_card_index.py,
# tools/export_card_matrix.py and tools/export_weights.py all default to this. They are three
# artifacts describing one matrix, and a pair built from two different matrices resolves names to
# the wrong rows with no error anywhere -- just a different card, embedded confidently.
# The FULL script vocabulary at a low label floor (min_cards=5), with NO prune list. A high global
# floor drops rare-but-present labels (`S:Continuous:control`, leaving Mind Control a generic aura);
# a prune list keeps only labels present on one card pool, and it silently blinds every net to the
# mechanics of any other pool: pruned to M10-M15, Delve, Prowess, Morph, Bestow and "whenever you
# cast a spell" had no column, so Treasure Cruise read as an eight-mana draw spell. The matrix keeps
# the pruned one's row order and scale (gen_script_matrix --like --scale-like), so a net remapped by
# column name (tools/remap_checkpoint.py) is the identical function on every old column.
# Numeric magnitudes are signed (Unholy Strength +2/+1 and Weakness -2/-1 are byte-identical under
# abs()). Rebuild card_index.txt, card_matrix.bin and draft_universe.bin together whenever this
# moves -- they are three artifacts describing ONE matrix.
ACTIVE_EMBED_MATRIX = Path(__file__).resolve().parents[1] / "data" / "az" / "card_embeddings_script_full.bin"


def _default_catalog() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "catalog.json"


class CardEmbeddingTable:
    """Maps card names to fixed-size embedding vectors."""

    def __init__(
        self,
        checkpoint_path: Path,
        catalog_path: Path,
        device: torch.device | None = None,
    ) -> None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = load_encoder(checkpoint_path, device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.dim = int(checkpoint.get("embedding_dim", checkpoint.get("args", {}).get("embedding_dim", 256)))
        with catalog_path.open("r", encoding="utf-8") as handle:
            catalog = json.load(handle)
        self.name_to_input = {entry["name"].lower(): entry["model_input"] for entry in catalog}
        self._cache: dict[str, torch.Tensor] = {}
        self.unknown = torch.zeros(self.dim, device=device)

    def embed_name(self, name: str) -> torch.Tensor:
        key = name.lower()
        if key in self._cache:
            return self._cache[key]
        model_input = self.name_to_input.get(key)
        if model_input is None:
            vec = self.unknown
        else:
            vec = embed_texts(self.model, [model_input], self.device)[0]
        self._cache[key] = vec
        return vec

    def embed_zone(self, card_names: list[str], max_cards: int = 20) -> torch.Tensor:
        """Return (max_cards, dim) tensor padded with zeros."""
        rows: list[torch.Tensor] = []
        for name in card_names[:max_cards]:
            rows.append(self.embed_name(name))
        while len(rows) < max_cards:
            rows.append(torch.zeros(self.dim, device=self.device))
        return torch.stack(rows)


class MatrixEmbeddingTable:
    """Drop-in for CardEmbeddingTable backed by the precomputed ``card_embeddings.bin``.

    Loads the name->vector table written by ``mtg_embed/gen_embedding_matrix.py`` into a single
    (M, dim) matrix, so a worker never imports/loads DistilBert: embedding a
    card is a dict lookup + row view instead of a transformer forward. Cuts the transformer's
    startup and RAM from every process, and makes per-decision encoding much cheaper.

    Binary format (big-endian, matches the Java DataInputStream reader):
        int32 count, int32 dim, repeated: int32 nameLen, name UTF-8 bytes, dim*float32

    With ``structured=True`` (the default) the printed-card structured vector from
    ``mtg_deckbuild.card_features`` is appended to every row, so ``dim`` becomes
    ``text_dim + STRUCTURED_DIM``. Callers that build a net from ``embedder.dim`` therefore stay
    correct without knowing this happened. Text alone is poor at the discrete arithmetic -- pip
    counts, land-vs-spell, curve -- that mana reasoning needs (see CLAUDE.md).

    This used to be PRE-BAKED into a second artifact (``emb_script_flags2_struct.bin``, renamed
    ``card_embeddings_struct.bin``), which froze both the feature layout and the scale into a
    binary. That file's structured block was an older, narrower generation of card_features, so the
    baked copy and the live definition had silently drifted apart. Building it here means one
    embedding artifact and one definition of the structured vector.
    """

    def __init__(self, embed_bin_path: Path, device: torch.device | None = None, *,
                 structured: bool = True, catalog_path: Path | None = None,
                 struct_scale: float = STRUCT_FEATURE_SCALE) -> None:
        import numpy as np

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        # The file this table was read from, so a cache of anything derived from it can key on the file itself.
        self.source_path = Path(embed_bin_path)
        blob = Path(embed_bin_path).read_bytes()
        count, dim = struct.unpack_from(">ii", blob, 0)
        self.dim = int(dim)
        off = 8
        names: list[str] = []
        vecs = bytearray()  # accumulate raw big-endian float bytes, parse once at the end
        row_bytes = dim * 4
        for _ in range(count):
            (nlen,) = struct.unpack_from(">i", blob, off)
            off += 4
            names.append(blob[off:off + nlen].decode("utf-8"))
            off += nlen
            vecs += blob[off:off + row_bytes]
            off += row_bytes
        # ">f4" reads big-endian float32 correctly on any host; astype -> native float32.
        arr = np.frombuffer(bytes(vecs), dtype=">f4").astype(np.float32).reshape(count, self.dim)
        if structured:
            arr = self._append_structured(arr, names, catalog_path, struct_scale, np)
            self.dim = arr.shape[1]
        self._matrix = torch.from_numpy(arr).to(device)
        self._name_to_idx = {n: i for i, n in enumerate(names)}
        self.unknown = torch.zeros(self.dim, device=device)

    @staticmethod
    def _append_structured(arr, names, catalog_path, scale, np):
        """Concatenate `scale * card_features.vector(name)` onto every text row.

        The matrix is keyed by LOWERCASED card name but CardFeatureTable.resolve_name is
        case-sensitive, so look the features up by the catalog's own casing -- passing the
        lowercase key straight through silently returns an all-zero vector for every card, which
        looks exactly like "this card has no structured features" rather than like a bug.
        """
        from mtg_deckbuild.card_features import CardFeatureTable, STRUCTURED_DIM

        catalog_path = Path(catalog_path) if catalog_path else _default_catalog()
        catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        by_lower = {}
        for e in catalog:
            n = str(e.get("name") or "")
            if n:
                by_lower.setdefault(n.lower(), n)
        table = CardFeatureTable(Path(catalog_path))
        block = np.zeros((arr.shape[0], STRUCTURED_DIM), dtype=np.float32)
        missing = 0
        for i, n in enumerate(names):
            original = by_lower.get(n.lower())
            v = table.vector(original) if original else None
            if v is None or not len(v):
                missing += 1
                continue
            block[i] = np.asarray(v, dtype=np.float32) * scale
        if missing:
            print(f"[embeddings] structured features missing for {missing}/{len(names)} cards",
                  flush=True)
        return np.concatenate([arr, block], axis=1)

    def embed_name(self, name: str) -> torch.Tensor:
        idx = self._name_to_idx.get(name.lower())
        return self.unknown if idx is None else self._matrix[idx]

    def embed_zone(self, card_names: list[str], max_cards: int = 20) -> torch.Tensor:
        rows: list[torch.Tensor] = []
        for name in card_names[:max_cards]:
            rows.append(self.embed_name(name))
        while len(rows) < max_cards:
            rows.append(torch.zeros(self.dim, device=self.device))
        return torch.stack(rows)
