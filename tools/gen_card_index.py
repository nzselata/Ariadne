"""Which embedding row does each card name occupy?

The Java encoder must produce `zone_idx` -- one embedding-matrix row per card in each zone -- and
that mapping is a PYTHON artifact: it comes from the catalog and the embedding-matrix build, not
from anything Forge knows. This exports it so the Java side can resolve names identically.

*** THE INDEX IS ONLY MEANINGFUL AGAINST ONE MATRIX. ***
Row 21822 is "plains" for the matrix this was generated from and nothing at all for another. So the
file carries the matrix's own identity, and the Java loader refuses a mismatch, for the same reason
`layout_hash` is refused at load: a silently wrong index is not an error anywhere downstream -- it
is a different card, embedded confidently.

Generated, never hand-maintained, like `data/encoder_layout.txt`. TEXT rather than JSON because
Java has no parser available here (`JsonUtil` is a regex extractor; the only gson on the Forge jar
is Sentry's vendored copy).

Format: `<index>\\t<lowercased name>`, one per line, sorted by index, with a header line
`# pad_idx <n>` and `# matrix <md5>` first. Names are ALREADY LOWERCASED -- Python looks them up
with `name.lower()`, so shipping them any other way invites the two sides to differ on a card whose
name has capitals in an unusual place.

    .venv\\Scripts\\python.exe -m tools.gen_card_index
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.embedding_matrix import build_or_load_embedding_matrix  # noqa: E402
from mtg_az.embeddings import ACTIVE_EMBED_MATRIX, MatrixEmbeddingTable  # noqa: E402

OUT = ROOT / "data" / "card_index.txt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--embed-matrix", type=Path, default=ACTIVE_EMBED_MATRIX,
                    help="defaults to the ACTIVE representation (see mtg_az.embeddings); do not "
                         "point the index and the matrix at different files")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--residual", type=Path, default=None,
                    help="must match tools/export_card_matrix --residual exactly: the index's "
                         "signature is computed over the matrix INCLUDING this column")
    ap.add_argument("--gih", type=Path, default=None, help="must match tools/export_card_matrix --gih exactly")
    ap.add_argument("--position", type=Path, default=None,
                    help="must match tools/export_card_matrix --position exactly")
    args = ap.parse_args()

    emb = MatrixEmbeddingTable(args.embed_matrix, device=None, catalog_path=args.catalog)
    matrix, n2i, pad = build_or_load_embedding_matrix(emb, args.catalog, cache_dir=args.cache_dir)

    # Identity of the matrix these indices address. Cheap and sufficient: shape plus a digest of
    # the first rows, which moves whenever the matrix is regenerated.
    import numpy as np
    arr = np.asarray(matrix, dtype=np.float32)
    # The residual column is part of the matrix this index addresses, so the signature must be
    # computed over it too -- imported from export_card_matrix so there is ONE append.
    if args.gih:
        from tools.export_card_matrix import append_gih
        arr, _ghit = append_gih(arr, n2i, args.gih)
    if args.position:
        from tools.export_card_matrix import append_position
        arr, _phit = append_position(arr, n2i, args.position)
    if args.residual:
        from tools.export_card_matrix import append_residual
        arr, hit, nz, _scale = append_residual(arr, n2i, args.residual)
        print(f'residual column included in the signature: {hit:,} matched, {nz:,} nonzero')
    sig = hashlib.sha256(
        f"{arr.shape}".encode() + arr[:64].tobytes()).hexdigest()[:16]

    rows = sorted(((int(i), str(n)) for n, i in n2i.items()), key=lambda r: (r[0], r[1]))
    lines = [f"# pad_idx {int(pad)}", f"# matrix {sig}", f"# count {len(rows)}"]
    lines += [f"{i}\t{n}" for i, n in rows]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    upper = [n for _, n in rows[:5000] if n != n.lower()]
    print(f"wrote {args.out}  {len(rows):,} names, pad_idx {pad}, matrix {sig} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")
    if upper:
        print(f"WARNING: {len(upper)} name(s) are not lowercased, e.g. {upper[:3]}. Python looks "
              f"up with name.lower(), so those rows are unreachable from either side.")


if __name__ == "__main__":
    main()
