"""Which embedding-matrix row is each card, and what is in the row? The card-matrix pipeline's builder.

`build_embedding_matrix` lays one row per distinct catalog card name (plus multi-face aliases onto existing rows and a
trailing zero pad row); `build_or_load_embedding_matrix` caches it on disk keyed on the catalog's and the embedding
source's identity. tools/export_card_matrix.py and tools/gen_card_index.py build the card matrix and card index with it,
so a row's index here is a card's index everywhere downstream: never reorder the rows.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from mtg_az.embeddings import CardEmbeddingTable


def _path_sig(path: Path | str) -> tuple:
    """Cheap identity for a (possibly large) file: (size, mtime_ns). Avoids hashing
    gigabyte checkpoints; mtime changes on any real write."""
    st = os.stat(path)
    return (st.st_size, st.st_mtime_ns)


def _cache_key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build_or_load_embedding_matrix(
    embedder: CardEmbeddingTable,
    catalog_path: Path,
    *,
    cache_dir: Path | None = None,
    embed_checkpoint: Path | None = None,
):
    """Cached wrapper for build_embedding_matrix (keyed on catalog + embed checkpoint identity)."""
    if cache_dir is None:
        return build_embedding_matrix(embedder, catalog_path)
    # *** THE KEY MUST NAME THE MATRIX FILE. *** A caller that passed no embed_checkpoint got a key of catalog and
    # width alone, so a rewritten card matrix of the same width was answered from the OLD matrix's cache: the card
    # index then addressed a different matrix than the export beside it. Fall back to the table's own source file.
    if embed_checkpoint is None:
        embed_checkpoint = getattr(embedder, "source_path", None)
    ckpt_sig = _path_sig(embed_checkpoint) if embed_checkpoint and Path(embed_checkpoint).exists() else None
    key = _cache_key("embed_matrix", int(embedder.dim), _path_sig(catalog_path), ckpt_sig)
    cdir = Path(cache_dir) / f"embed_{key}"
    mat_f, meta_f = cdir / "matrix.npy", cdir / "meta.json"
    if mat_f.exists() and meta_f.exists():
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        mat = torch.from_numpy(np.load(mat_f))
        return mat, {k: int(v) for k, v in meta["name_to_idx"].items()}, int(meta["pad_idx"])
    mat, name_to_idx, pad_idx = build_embedding_matrix(embedder, catalog_path)
    cdir.mkdir(parents=True, exist_ok=True)
    np.save(mat_f, mat.numpy())
    meta_f.write_text(json.dumps({"name_to_idx": name_to_idx, "pad_idx": pad_idx}), encoding="utf-8")
    return mat, name_to_idx, pad_idx


def build_embedding_matrix(
    embedder: CardEmbeddingTable, catalog_path: Path
) -> tuple[torch.Tensor, dict[str, int], int]:
    """Return (matrix[(M+1, dim)] with a trailing zero pad row, name->index, pad_idx=M)."""
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    names: list[str] = []
    seen: set[str] = set()
    for e in catalog:
        n = str(e["name"]).lower()
        if n not in seen:
            seen.add(n)
            names.append(n)
    dim = embedder.dim
    mat = torch.zeros(len(names) + 1, dim, dtype=torch.float32)  # last row = zero (pad/unknown)
    name_to_idx: dict[str, int] = {}
    for i, n in enumerate(names):
        mat[i] = embedder.embed_name(n).detach().cpu().float()
        name_to_idx[n] = i
    # *** FACE ALIASES FOR MULTI-FACE CARDS. ***
    # The catalog keys a DFC/split/adventure as "Front // Back", but Forge's Card.getName() returns
    # the CURRENT FACE, so the bridge reports "Jace, Vryn's Prodigy" and the lookup missed -- the
    # card resolved to pad, i.e. a ZERO embedding, despite having perfectly good oracle text (all
    # 878 multi-face cards got real text from tools/fix_multiface_catalog). Silent: no error, the
    # net simply saw an identity-less card. 878 cards affected, including all five ORI flip
    # planeswalkers, which are among that format's strongest.
    #
    # ADDED AFTER the matrix loop, on purpose. These are extra KEYS pointing at rows that already
    # exist -- `names`, `mat`, and pad_idx are untouched, so every existing embedding matrix,
    # cache and checkpoint stays byte-identical. Building the matrix from name_to_idx instead would
    # have added rows and shifted every index.
    #
    # Never shadow a real card: "Fire // Ice" must not steal the key from a standalone card called
    # "Fire". Only absent keys are filled.
    aliased = 0
    for e in catalog:
        full = str(e["name"])
        if "//" not in full:
            continue
        idx = name_to_idx.get(full.lower())
        if idx is None:
            continue
        for face in full.split("//"):
            f = face.strip().lower()
            if f and f not in name_to_idx:
                name_to_idx[f] = idx
                aliased += 1
    if aliased:
        print(f"card names: {len(names)} catalog + {aliased} multi-face aliases", flush=True)
    return mat, name_to_idx, len(names)
