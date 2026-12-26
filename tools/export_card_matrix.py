"""Export the card-embedding matrix as a flat binary the Java actor can gather from.

`tools/gen_card_index.py` exports NAME -> ROW; this exports
the rows themselves. Java needs both, because a Java-native actor does its own embedding lookup --
under the bridge that gather happened in Python and never crossed the boundary.

*** THE INDEX AND THE MATRIX MUST BE THE SAME PAIR. ***
Row 21822 is "plains" for one matrix and an unrelated card for the next build. So both files carry
`matrix_sig`, computed the same way in the same place, and the Java loader refuses a mismatch --
the same contract as `layout_hash`. A mismatched pair is not an error anywhere downstream; it is a
different card, embedded confidently.

FORMAT (little-endian, like AZW1):

    magic   "AZM1"          4 bytes
    matrix_sig              len-prefixed UTF-8   (opaque identity, compared as a STRING)
    digest                  len-prefixed UTF-8   (recomputed by Java -- catches a truncated read)
    rows, dim               int32, int32
    data                    rows * dim * float32

`matrix_sig` goes through Python's repr of a shape tuple and so can only ever be compared, never
recomputed elsewhere -- that is exactly why `digest` exists alongside it, built from int32 dims and
raw bytes. The manifest in tools/export_weights.py learned this the hard way: a Java transcription
rendered a 1-D shape as "(512, )" against Python's "(512,)" and reported a pure formatting
difference as a data mismatch.

    .venv\Scripts\python.exe -m tools.export_card_matrix
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.embedding_matrix import build_or_load_embedding_matrix  # noqa: E402
from mtg_az.embeddings import ACTIVE_EMBED_MATRIX, MatrixEmbeddingTable  # noqa: E402

MAGIC = b"AZM1"


def residual_scale(path, nonzero):
    """The divisor of the residual column: the pinned scale beside the residual file if there is one, else the
    spread of the nonzero residuals. ONE definition: tools/export_draft_universe re-embeds every exported row by
    name and must divide by exactly this, or its parity guard refuses a healthy export and stops the loop.

    *** A PINNED SCALE WINS. *** Re-normalising by the column's own spread rescales EVERY card whenever any
    card's residual moves, which is a change to the whole input column that no card's evidence asked for.
    tools/card_value_filter writes the scale the served nets were trained with beside the residual file.
    """
    import numpy as np
    pinned = Path(str(path) + ".scale")
    if pinned.exists():
        return float(pinned.read_text(encoding="utf-8").strip())
    nz = np.asarray(nonzero, dtype=np.float64)
    return float(nz.std()) if nz.size and float(nz.std()) > 1e-9 else 1.0


def append_residual(arr, n2i, path):
    """Append the per-card residual as the LAST column. ONE definition, imported by
    tools/gen_card_index so the index's signature is computed over the SAME array this exports --
    two copies of an append is how card_embeddings_struct.bin drifted from card_features.

    Returns (array, n_matched, n_nonzero). A card with no measurement gets 0, which reads as "the
    features already price this correctly" rather than as a penalty.
    """
    import numpy as np
    res = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 2:
            try:
                res[f[0].strip().lower()] = float(f[1])
            except ValueError:
                pass
    col = np.zeros((arr.shape[0], 1), dtype=np.float32)
    hit = 0
    for nm, row in n2i.items():
        v = res.get(str(nm).strip().lower())
        if v is not None and 0 <= int(row) < arr.shape[0]:
            col[int(row), 0] = v
            hit += 1
    # *** NORMALISE BY ITS OWN SPREAD, OR THE WEIGHT IS NOT A WEIGHT. ***
    # In RAW wwd units (a few hundredths) this column is tiny next to every other column of the card
    # vector, which is a 0/1 multi-hot script label or a log-scaled structured value. A card's
    # contribution from a feature is weight x VALUE, so a raw residual contributes a small fraction
    # of what one ACTIVE script label does, and far less against the block. With the weight right and
    # the residuals correctly signed, the builder still ignores them: the units alone make the signal
    # inert -- the same failure train_draft_rnad fixes for the wwd TABLE.
    #
    # Unit variance over the cards that HAVE a residual, so the scale does not drift as coverage
    # grows. *** ANY NET TRAINED AGAINST THE OLD COLUMN MUST HAVE ITS RESIDUAL WEIGHT DIVIDED BY
    # `scale` AT THE SAME TIME, or it sees an input many times larger overnight. ***
    scale = residual_scale(path, col[col != 0])
    col = col / scale
    out = np.ascontiguousarray(np.concatenate([np.asarray(arr, dtype=np.float32), col], axis=1))
    return out, hit, int((col != 0).sum()), scale


GIH_COLUMNS = 2


def read_gih(path) -> tuple[dict, tuple[float, float]]:
    """tools/card_value_filter's card_gih.tsv: lower-case name -> (published GIH, published GIH residual), and the two
    PINNED scales beside it (<path>.scale: "gih TAB gih_residual"). *** NO SCALE FILE, NO COLUMNS. *** The scales are
    what the nets' weights on these columns were learned against; a scale recomputed from this generation's values would
    rescale the input under those weights."""
    vals = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 3:
            try:
                vals[f[0].strip().lower()] = (float(f[1]), float(f[2]))
            except ValueError:
                pass
    sc = Path(str(path) + ".scale")
    if not sc.exists():
        raise SystemExit(f"{sc}: the GIH columns' pinned scales are missing (tools/card_value_filter gih-init writes them)")
    a, b = (float(x) for x in sc.read_text(encoding="utf-8").split())
    return vals, (a, b)


def append_gih(arr, n2i, path):
    """Append the per-card GIH and GIH residual (read_gih), each divided by its pinned scale, as two columns. ONE
    definition, imported by tools/gen_card_index and tools/export_draft_universe. *** THEY GO BEFORE THE wwd RESIDUAL, WHICH
    STAYS LAST *** (append_residual is called after this): every reader that finds the residual as the last column keeps
    working. A card with no measurement gets 0 in both. Returns (array, matched)."""
    import numpy as np
    vals, (sg, sr) = read_gih(path)
    cols = np.zeros((arr.shape[0], GIH_COLUMNS), dtype=np.float32)
    hit = 0
    for nm, row in n2i.items():
        v = vals.get(str(nm).strip().lower())
        if v is not None and 0 <= int(row) < arr.shape[0]:
            cols[int(row)] = (v[0] / sg, v[1] / sr)
            hit += 1
    return np.ascontiguousarray(np.concatenate([np.asarray(arr, dtype=np.float32), cols], axis=1)), hit


POSITION_COLUMNS = 2


def read_position(path) -> tuple[dict, tuple[float, float, float, float]]:
    """tools/card_play_rates' card_draft_position.tsv: lower-case name -> (ATA, ALSA), and the PINNED centring and scale
    beside it (<path>.scale: "ata_mean ata_sd alsa_mean alsa_sd"); no scale file, no columns, as read_gih."""
    vals = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 3:
            try:
                vals[f[0].strip().lower()] = (float(f[1]), float(f[2]))
            except ValueError:
                pass
    sc = Path(str(path) + ".scale")
    if not sc.exists():
        raise SystemExit(f"{sc}: the draft-position columns' pinned centring and scale are missing (card_play_rates)")
    m = tuple(float(x) for x in sc.read_text(encoding="utf-8").split())
    return vals, m


def append_position(arr, n2i, path):
    """Append each card's ATA and ALSA in our pods (read_position), centred and scaled by their pinned values, as two
    columns. ONE definition, as append_gih; called after it and before append_residual, so the residual stays last. A
    card our pods never drafted gets 0 in both (the average card). Returns (array, matched)."""
    import numpy as np
    vals, (ma, sa, ml, sl) = read_position(path)
    cols = np.zeros((arr.shape[0], POSITION_COLUMNS), dtype=np.float32)
    hit = 0
    for nm, row in n2i.items():
        v = vals.get(str(nm).strip().lower())
        if v is not None and 0 <= int(row) < arr.shape[0]:
            cols[int(row)] = ((v[0] - ma) / sa, (v[1] - ml) / sl)
            hit += 1
    return np.ascontiguousarray(np.concatenate([np.asarray(arr, dtype=np.float32), cols], axis=1)), hit


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def matrix_sig(arr: np.ndarray) -> str:
    """The identity string ALSO written into data/card_index.txt. Kept byte-for-byte identical to
    tools/gen_card_index.py's computation -- if these two ever drift, the pair check passes on
    files that do not belong together."""
    return hashlib.sha256(f"{arr.shape}".encode() + arr[:64].tobytes()).hexdigest()[:16]


def matrix_digest(arr: np.ndarray) -> str:
    """A LANGUAGE-NEUTRAL digest Java recomputes after loading. Dims as int32, then every byte."""
    h = hashlib.sha256()
    h.update(np.asarray(arr.shape, dtype="<i4").tobytes())
    h.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--embed-matrix", type=Path, default=ACTIVE_EMBED_MATRIX,
                    help="defaults to the ACTIVE representation (see mtg_az.embeddings); do not "
                         "point the index and the matrix at different files")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    ap.add_argument("--residual", type=Path, default=None,
                    help="tools/build_card_residual output; appended as the LAST card column. The "
                         "features generalise, this carries what they cannot -- many active "
                         "script labels fire on only a card or two, so the per-card part is not learnable "
                         "from the features at all. Refresh it on a cadence (it is computed from "
                         "many generations of wwd and is stable); each refresh is an append-only "
                         "remap, not a retrain.")
    ap.add_argument("--gih", type=Path, default=None,
                    help="tools/card_value_filter's card_gih.tsv: two columns (GIH, GIH residual) before the residual")
    ap.add_argument("--position", type=Path, default=None,
                    help="tools/card_play_rates' card_draft_position.tsv: two columns (ATA, ALSA) after GIH, before the "
                         "residual")
    args = ap.parse_args()

    emb = MatrixEmbeddingTable(args.embed_matrix, device=None, catalog_path=args.catalog)
    # *** KEY THE CACHE ON THE SOURCE MATRIX, OR IT SERVES A STALE ONE IN SILENCE. ***
    # build_or_load_embedding_matrix keys on (dim, catalog, embed_checkpoint) and NOT on the
    # embedding matrix file, so rebuilding that file with the same width and catalog is a cache
    # HIT: a changed source matrix re-exports byte-identical to the stale build, and nothing flags
    # it, because the digest is computed over whatever was exported and so is
    # self-consistent either way. Passing the matrix path as the checkpoint identity puts its
    # mtime+size in the key.
    matrix, _n2i, pad = build_or_load_embedding_matrix(
        emb, args.catalog, cache_dir=args.cache_dir, embed_checkpoint=args.embed_matrix)
    arr = np.ascontiguousarray(np.asarray(matrix, dtype=np.float32))

    # The residual is appended by the shared helper above so the card index computes its
    # signature over the IDENTICAL array (tools/gen_card_index imports it).
    if args.gih:
        arr, ghit = append_gih(arr, _n2i, args.gih)
        print(f"GIH columns appended from {args.gih}: {ghit:,} names matched")
    if args.position:
        arr, phit = append_position(arr, _n2i, args.position)
        print(f"draft-position columns appended from {args.position}: {phit:,} names matched")
    if args.residual:
        arr, hit, nz, scale = append_residual(arr, _n2i, args.residual)
        print(f"residual column appended from {args.residual}: {hit:,} names matched, "
              f"{nz:,} nonzero, NORMALISED by sd {scale:.6f} (x{1.0 / scale:.1f})")

    sig, dig = matrix_sig(arr), matrix_digest(arr)
    head = bytearray(MAGIC)
    head += _pstr(sig)
    head += _pstr(dig)
    head += struct.pack("<ii", arr.shape[0], arr.shape[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bytes(head) + arr.astype("<f4").tobytes())

    print(f"wrote {args.out}  {arr.shape[0]:,} x {arr.shape[1]} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)  pad_idx {pad}")
    print(f"matrix {sig}   digest {dig}")

    # The index file is the other half of the pair. Checking here means the mismatch surfaces at
    # export, where it is one command to fix, rather than inside a Java run.
    if args.card_index.exists():
        for line in args.card_index.read_text(encoding="utf-8").split("\n"):
            if line.startswith("# matrix ") and line.split(" ", 2)[2].strip() != sig:
                raise SystemExit(
                    f"card_index.txt was generated from matrix {line.split(' ', 2)[2].strip()}, "
                    f"this matrix is {sig}. Names would resolve to the wrong rows -- regenerate "
                    f"both: -m tools.gen_card_index && -m tools.export_card_matrix")


if __name__ == "__main__":
    main()
