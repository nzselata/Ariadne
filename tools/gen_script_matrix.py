"""Write Forge's card scripts as a card_embeddings.bin the nets consume, instead of a learned embedding.

Emits the same binary every consumer already reads --
``int32 count, int32 dim, repeated: int32 nameLen, name UTF-8, dim*float32`` -- so the representation
swap needs NO code change anywhere in mtg_az or mtg_deckbuild. `MatrixEmbeddingTable` reports the new
`dim`, every net is built from `embedder.dim`, and checkpoints of the old width fail LOUDLY on the
shape mismatch, which is the documented and desired behaviour (see data/az/EMBEDDINGS.md).

*** THE NAME ORDER IS LOAD-BEARING. ***
The packed dataset stores card INDICES into this matrix, not vectors, so a matrix with the same names
in the same ORDER lets an already-built dataset cache be reused across representations -- a ~1 hour
build saved per arm, and, more importantly, an A/B where the two arms are guaranteed to be reading
the same rows. `--like` copies the name list verbatim from an existing matrix and is the default way
to run this. Without it the order comes from the catalog (first occurrence, lowercased), which is
what mtg_embed/gen_embedding_matrix.py does -- fine for a fresh start, wrong for a paired comparison.

The vector itself is defined once, in mtg_embed/script_features.py; this tool only writes it out.
`card_features`' 49-d structured block is NOT written here -- `MatrixEmbeddingTable(structured=True)`
appends it at load time for every matrix alike, so writing it here would double it.

Usage:
    .venv\\Scripts\\python.exe -m tools.gen_script_matrix \\
        --like data/az/card_embeddings.bin --out data/az/card_embeddings_script.bin
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_embed.parse import oracle_text_only                 # noqa: E402
from mtg_embed.script_features import ScriptFeatureTable, load_scripts     # noqa: E402


def read_names(path: Path) -> list[str]:
    """Name list of an existing matrix, in file order. Vectors are skipped, not parsed."""
    blob = path.read_bytes()
    count, dim = struct.unpack_from(">ii", blob, 0)
    off, names = 8, []
    for _ in range(count):
        (nlen,) = struct.unpack_from(">i", blob, off)
        off += 4
        names.append(blob[off:off + nlen].decode("utf-8"))
        off += nlen + dim * 4
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--like", type=Path, default=ROOT / "data/az/card_embeddings.bin",
                    help="copy the name list and order from this matrix, so a packed dataset "
                         "built against it stays valid. Pass an empty string to derive the order "
                         "from the catalog instead.")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/az/card_embeddings_script.bin")
    ap.add_argument("--min-cards", type=int, default=5,
                    help="label frequency floor (see mtg_embed/script_features.py)")
    ap.add_argument("--prune-to", type=Path, default=None,
                    help="a file of card names (one per line, '#' comments ignored) -- keep only "
                         "labels that OCCUR on those cards. *** THIS IS THE RIGHT WAY TO SPEND "
                         "WIDTH, AND RAISING --min-cards IS THE WRONG ONE. *** The floor cuts a "
                         "label for being globally rare, which discards rare-but-PRESENT labels "
                         "with the absent ones: a high floor can cut `S:Continuous:control`, leaving "
                         "Mind Control a strict subset of generic aura features. Pruning at a low "
                         "floor keeps every discriminating label at nearly the same width. "
                         "Emits <out>.labels.json so a checkpoint can be remapped BY NAME.")
    ap.add_argument("--scale-like", type=Path, default=None,
                    help="an existing matrix (with its .labels.json) whose scale to KEEP: the divisor is recovered "
                         "from the columns both share, so widening leaves every old column's values unchanged "
                         "(replaces --norm)")
    ap.add_argument("--norm", choices=("mean1", "none"), default="mean1",
                    help="*** SCALE, AND WHY IT IS NOT COSMETIC. *** The learned text block this "
                         "replaces is L2-normalised to exactly 1.0 for every card; the raw script "
                         "block's mean L2 is several times that. Shipping it raw would make a representation swap "
                         "ALSO an input-scale change, and STRUCT_FEATURE_SCALE (0.246096) was "
                         "calibrated to balance the structured tail against a UNIT-norm block -- "
                         "so the structured features would silently arrive several times weaker. mean1 "
                         "divides by the mean L2 over scripted rows, matching the old block's "
                         "scale. It does NOT L2-normalise per card: the per-card norm varies with "
                         "how much the card does, which is real signal (and is what makes the "
                         "word-count column nearly redundant), and per-row normalisation would "
                         "delete it.")
    args = ap.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    # Text is only used for the WORD COUNT feature, and it must be the same oracle_text_only string
    # the encoder arm is scored on -- otherwise the two representations are measured on different
    # text and the comparison quietly stops being about the representation.
    text_by_name: dict[str, str] = {}
    for entry in catalog:
        text_by_name.setdefault(str(entry["name"]).lower(), oracle_text_only(entry.get("segment", "")))

    if args.like and str(args.like):
        names = read_names(Path(args.like))
        print(f"name order copied from {args.like} ({len(names):,} rows)")
    else:
        names = list(text_by_name)
        print(f"name order derived from catalog ({len(names):,} rows)")

    prune = None
    if args.prune_to:
        prune = [ln.strip() for ln in args.prune_to.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
        print(f"pruning the vocabulary to labels present on {len(prune):,} cards "
              f"from {args.prune_to}")
    # --scripts must reach the table: it loads the default path when given nothing, which silently ignored the flag.
    sft = ScriptFeatureTable(load_scripts(args.scripts), min_cards=args.min_cards, prune_to=prune)
    print(f"script features: {sft.layout()}")

    mat = np.stack([sft.vector(n, text_by_name.get(n, "")) for n in names]).astype(np.float32)
    covered = int((mat[:, sft.i_no_script] == 0).sum())
    print(f"scripted {covered:,}/{len(names):,} rows "
          f"({100.0 * covered / len(names):.1f}%); the rest carry no_script=1 and an all-zero "
          f"label block, so a consumer can tell 'does nothing' from 'we know nothing'")
    nz = float((mat != 0).mean())
    print(f"density {100.0 * nz:.2f}% nonzero, mean {mat.sum(1).mean():.1f} active dims per card")

    if args.scale_like is not None:
        # *** WIDENING MUST NOT RESCALE WHAT WAS ALREADY THERE. *** mean1 divides by the mean row L2, which moves
        # when columns are added, and every existing entry would shift by that ratio -- a checkpoint remapped by name
        # would then no longer be the same function on the columns it was trained on. So the divisor is recovered
        # from the old matrix (raw / stored on the columns both share) and asserted to be one constant.
        from tools.build_card_residual import read_matrix
        old_idx, old_mat = read_matrix(args.scale_like)
        old_cols = json.loads(Path(str(args.scale_like) + ".labels.json").read_text(encoding="utf-8"))["columns"]
        new_cols = list(sft.column_labels())
        assert len(new_cols) == mat.shape[1], (len(new_cols), mat.shape)
        row_of = {n.lower(): i for i, n in enumerate(names)}
        shared = [(new_cols.index(c), j) for j, c in enumerate(old_cols) if c in new_cols]
        rows = [(row_of[n], i) for n, i in old_idx.items() if n in row_of]
        raw = mat[np.ix_([r for r, _ in rows], [a for a, _ in shared])]
        old = old_mat[np.ix_([i for _, i in rows], [b for _, b in shared])]
        nz = old != 0
        ratio = raw[nz] / old[nz]
        div = float(np.median(ratio))
        # The parse fix CHANGES some entries on purpose (a +N pump's size now registers, a CDA flag returns), so the
        # divisor is the one nearly every entry shares, and the entries that move are listed rather than refused.
        share = float(np.mean(np.isclose(ratio, div, rtol=1e-4)))
        assert share > 0.95, f"no single rescale explains the old columns ({share:.1%} agree with {div})"
        mat = mat / div
        moved = ~np.isclose(mat[np.ix_([r for r, _ in rows], [a for a, _ in shared])], old, rtol=1e-4, atol=1e-7)
        changed = sorted({names[rows[i][0]] for i in np.flatnonzero(moved.any(1))})
        print(f"{share:.2%} of old nonzero entries share the divisor; {len(changed)} cards change on OLD columns "
              f"(the parse fix), e.g. {changed[:12]}")
        print(f"scale PINNED to {args.scale_like}: divided by {div:.6f}, so the {len(shared)} shared columns are "
              f"unchanged and the {len(new_cols) - len(shared)} new ones use the same scale")
    elif args.norm == "mean1":
        scripted = mat[:, sft.i_no_script] == 0
        mean_l2 = float(np.linalg.norm(mat[scripted], axis=1).mean())
        mat = mat / max(mean_l2, 1e-8)
        print(f"scaled by 1/{mean_l2:.4f} so the mean scripted-row L2 is 1.0, matching the "
              f"L2-normalised text block this replaces (per-card variation preserved)")
    n = np.linalg.norm(mat, axis=1)
    print(f"row L2: mean {n.mean():.3f}  p05 {np.percentile(n, 5):.3f}  "
          f"p95 {np.percentile(n, 95):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack(">ii", len(names), int(mat.shape[1])))
        for name, vec in zip(names, mat):
            nb = name.encode("utf-8")
            fh.write(struct.pack(">i", len(nb)))
            fh.write(nb)
            fh.write(struct.pack(f">{mat.shape[1]}f", *vec.tolist()))
    tmp.replace(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, dim={mat.shape[1]})")

    # *** THE COLUMN NAMES SHIP WITH THE MATRIX, OR THE NEXT REBUILD IS A RETRAIN. *** A matrix is
    # only comparable to another by INDEX if both were built from the same vocabulary, which is
    # exactly what a vocabulary change breaks. With names on disk, a checkpoint's input projection
    # is remapped row-by-row (copy where the label survives, zero where it is new) and the net
    # stays the same function on everything it already knew. The shipped 365-dim matrix has no
    # such file and no record of the --min-cards it was built with, which is why recovering its
    # floor took a dimension-count sweep.
    labels = sft.column_labels()
    side = args.out.with_suffix(args.out.suffix + ".labels.json")
    side.write_text(json.dumps({
        "dim": int(mat.shape[1]), "min_cards": int(args.min_cards),
        "pruned_to": (str(args.prune_to) if args.prune_to else None),
        "pruned_cards": (len(prune) if prune else 0),
        "norm": args.norm, "columns": labels,
    }, indent=1), encoding="utf-8")
    print(f"wrote {side} ({len(labels)} column names, for warm-starting a checkpoint by name)")


if __name__ == "__main__":
    main()
