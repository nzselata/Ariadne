"""Export each set's draft universe -- names, card-matrix rows, copy limits -- for the Java drafter.

A CONSTRUCTED format is one universe (--format-file, named --code): every legal non-basic card of the format, lands
included, at its copy limit, then the basics. It is the constructed builder's pool, so it is written beside that
format's own card matrix and index (--matrix / --card-index / --out), never over the limited loop's.

A CUBE is one universe too (--cube, Forge's res/cube/<name>.dck, named --code): every non-basic card the cube lists, at
its ordinary copy limit like a set's (the draft is what limits a pool), then the basics. It is drafted by the limited
loop, so it is written into that run's own universe directory, never over the shared one.

*** WHY THIS IS EXPORTED AND NOT PARSED AGAIN IN JAVA. ***
The universe is `filter_lands(Forge edition [cards])`, resolved through CardFeatureTable, with each
card's 414-d static vector and its copy limit. Every one of those steps is a Python parser with its
own quirks -- name resolution across split/adventure faces, the land filter, ANY_NUMBER copy limits
-- and reimplementing them in Java is the exact configuration that already cost this project an
encoder: two hand-maintained parsers that agree until they do not, with no error when they stop.
So Python resolves the universe ONCE and Java reads an index. Java then owns the tensors; Python
owns the card vocabulary. One parser, one definition.

*** THE STATIC ROW IS THE CARD-MATRIX ROW, AND THIS ASSERTS IT. ***
DraftUniverse builds each row as `cat([embedder.embed_name(n), features.vector(n)])` = 365-d Forge
script parse ++ 49-d structured = 414, which is exactly what `tools/export_card_matrix.py` already
wrote for the play net. Rather than take that on faith this rebuilds a real DraftUniverse and
compares every row against the matrix, because if they ever diverge the Java drafter embeds the
wrong card confidently and nothing downstream reports it.

    .venv\\Scripts\\python.exe -m tools.export_draft_universe --sets M11,M12,M13,M14,M15

*** THE BASICS ARE APPENDED, AND THE TWO NETS READ DIFFERENT PREFIXES. ***
The drafter never sees a basic land -- they are free later, so they are not a decision, and its
format pool is over the set's NON-LAND cards. The builder must place ~17 of them. Rather than give
the two nets different universes (two card tables, the exact thing this file exists to prevent),
the basics are appended AFTER the set's cards and each net reads the prefix it needs:

    [0, nCards)            the drafter's universe, and BOTH nets' format pool
    [0, nCards + nBasics)  the builder's candidate axis

so a universe index means the same card to both, and the builder's corpus can record one shared
action space across all eight seats.

FORMAT (little-endian):
    magic "AZDV"
    len-prefixed matrix_sig  (must match card_matrix.bin, refused on mismatch)
    int32 staticDim, nSets
    per set: len-prefixed code, int32 nCards, int32 nBasics, then per card:
             len-prefixed name, int32 matrix_row, float32 copy_limit
             (the last nBasics entries are the basic lands, at BASIC_LIMIT)
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAGIC = b"AZDV"      # AZDU had no basics block; see BASICS

# The five basics, in WUBRG order. A limited builder gets as many as it needs for free, which is
# why they are excluded from the DRAFT universe and given an effectively unlimited cap here --
# mirroring `limited_pool_encoder`, whose own note is that capping basics by what was drafted
# starves the mana base.
BASICS = ["Plains", "Island", "Swamp", "Mountain", "Forest"]
BASIC_LIMIT = 30.0


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def read_card_index(path: Path) -> tuple[dict[str, int], str]:
    """name -> global matrix row, plus the matrix signature the index was resolved against.

    The file is `row <TAB> name` with names LOWERCASED, and it holds more names than the matrix has
    rows: alternate faces and printings share a row. Keying on the name as written finds NOTHING --
    which is how this first ran, reporting all 229 M11 cards unmapped. That loud failure was the
    point of refusing an unmapped card: the alternative is a zero vector, which is a real embedding
    the net scores happily.
    """
    idx: dict[str, int] = {}
    sig = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            if line.startswith("# matrix "):
                sig = line.split()[-1]
            continue
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            idx[parts[-1].strip().lower()] = int(parts[0])
    return idx, sig


def _row_for(name_to_row: dict[str, int], *names) -> int | None:
    for nm in names:
        if nm:
            r = name_to_row.get(nm.strip().lower())
            if r is not None:
                return r
    return None


def matrix_header(path: Path) -> tuple[str, int, int]:
    with path.open("rb") as f:
        blob = f.read(4096)
    assert blob[:4] == b"AZM1", f"not an AZM1 matrix: {path}"
    off = 4

    def p(o):
        n = struct.unpack_from("<i", blob, o)[0]
        return blob[o + 4:o + 4 + n].decode(), o + 4 + n

    sig, off = p(off)
    _digest, off = p(off)
    rows, dim = struct.unpack_from("<ii", blob, off)
    return sig, rows, dim


def cube_card_names(path: Path) -> list[str]:
    """The non-basic cards a Forge cube file lists (its [Main] lines, "N Name|SET"), once each, in file order."""
    names, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(" ", 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        nm = parts[1].split("|", 1)[0].strip()
        if nm.lower() not in seen and nm.lower() not in {b.lower() for b in BASICS}:
            seen.add(nm.lower())
            names.append(nm)
    if not names:
        raise SystemExit(f"{path}: no card lines")
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="M11,M12,M13,M14,M15")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "draft_universe.bin")
    ap.add_argument("--verify-rows", action="store_true", default=True,
                    help="rebuild a real DraftUniverse and compare every row against the matrix")
    ap.add_argument("--no-verify-rows", dest="verify_rows", action="store_false")
    ap.add_argument("--residual", type=Path, default=None,
                    help="must match tools/export_card_matrix --residual: the exported rows carry "
                         "that column, so the parity check has to reproduce it")
    ap.add_argument("--gih", type=Path, default=None,
                    help="must match tools/export_card_matrix --gih: the parity check reproduces those columns too")
    ap.add_argument("--position", type=Path, default=None,
                    help="must match tools/export_card_matrix --position, as --gih")
    ap.add_argument("--format-file", type=Path, default=None,
                    help="a constructed format (Forge's format file): ONE universe of its legal non-basic cards, "
                         "instead of --sets")
    ap.add_argument("--code", default="STD_FRF", help="the universe's code with --format-file or --cube")
    ap.add_argument("--cube", type=Path, default=None,
                    help="a cube (Forge's res/cube/<name>.dck): ONE universe of its non-basic cards, instead of --sets")
    args = ap.parse_args()

    from mtg_deckbuild.card_features import CardFeatureTable            # noqa: E402
    from mtg_deckbuild.draft_net import filter_lands                    # noqa: E402
    from mtg_deckbuild.train_draft import (edition_path_for,            # noqa: E402
                                           universe_card_names)

    name_to_row, index_sig = read_card_index(args.card_index)
    matrix_sig, rows, dim = matrix_header(args.matrix)
    if index_sig != matrix_sig:
        raise SystemExit(f"card_index.txt was resolved against matrix {index_sig} but "
                         f"{args.matrix.name} is {matrix_sig}. A row is a DIFFERENT CARD across "
                         f"builds, so this pairing would embed the wrong cards silently.")
    features = CardFeatureTable(args.catalog)

    sets = [s.strip().upper() for s in args.sets.split(",") if s.strip()]
    fmt_names = None
    restricted, banned, legendary_restricted = set(), set(), False
    if args.format_file:
        from tools.merge_constructed_decks import format_rules, legal_cards  # noqa: E402
        legal, _ = legal_cards(args.format_file)
        # the format's copy rules: a banned card leaves the pool, a restricted one (and, where the format says so,
        # every legendary card) is limited to one copy
        restricted, banned, legendary_restricted = format_rules(args.format_file)
        fmt_names = sorted({v for v in legal.values() if v.lower() not in {b.lower() for b in BASICS}
                            and v not in banned})
        sets = [args.code]
        seg = {c["name"].strip('"'): c.get("segment", "") for c in json.loads(args.catalog.read_text(encoding="utf-8"))
               if isinstance(c, dict) and c.get("name")}
    elif args.cube:
        fmt_names = cube_card_names(args.cube)
        sets = [args.code]
    blob = b""
    total = 0
    for sc in sets:
        names = fmt_names if fmt_names is not None else filter_lands(universe_card_names(edition_path_for(sc)))
        kept, dropped, unmapped = [], [], []
        for nm in names:
            canonical = features.resolve_name(nm)
            if canonical is None:
                dropped.append(nm)          # DraftUniverse drops these too -- same rule, one place
                continue
            row = _row_for(name_to_row, canonical, nm)
            if row is None:
                unmapped.append(nm)
                continue
            lim = float(features.copy_limit(canonical))
            if nm in restricted or (legendary_restricted and "Legendary" in seg.get(nm, "")):
                lim = min(lim, 1.0)
            kept.append((nm, row, lim))
        if unmapped:
            # A card with no matrix row would be embedded as ZEROS, which is a real vector the net
            # will happily score. Refuse rather than draft with holes in the universe.
            raise SystemExit(f"{sc}: {len(unmapped)} card(s) have no card-matrix row: "
                             f"{unmapped[:8]}{'...' if len(unmapped) > 8 else ''}")
        basics = []
        for nm in BASICS:
            row = _row_for(name_to_row, features.resolve_name(nm), nm)
            if row is None:
                raise SystemExit(f"basic land {nm!r} has no card-matrix row")
            basics.append((nm, row, BASIC_LIMIT))
        blob += _pstr(sc) + struct.pack("<ii", len(kept), len(basics))
        for nm, row, lim in kept + basics:
            blob += _pstr(nm) + struct.pack("<if", row, lim)
        total += len(kept)
        limits = sorted({lim for _, _, lim in kept})
        print(f"  {sc}: U={len(kept)}+{len(basics)} basics"
              + (f"  ({len(dropped)} unresolvable dropped)" if dropped else "")
              + f"  copy limits {limits}")

    body = MAGIC + _pstr(matrix_sig) + struct.pack("<ii", dim, len(sets)) + blob
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)
    print(f"wrote {args.out}  {len(sets)} sets, {total} cards, static_dim={dim}")

    if args.verify_rows:
        verify(args, sets, features, dim)


def verify(args, sets, features, dim) -> None:
    """Compare every exported row against the ONE static-table definition both sides use.

    *** THE COMPARATOR IS NOT mtg_deckbuild.draft.DraftUniverse, AND THAT COST A DETOUR. ***
    Comparing against it first gave a mismatch confined to the structured tail, at an exact
    constant ratio -- STRUCT_FEATURE_SCALE. The card matrix scales the
    structured block so it cannot dominate a normalised script block; DraftUniverse
    concatenates `features.vector()` RAW. Same 49 numbers, different units, and every arithmetic
    check downstream passes either way.

    The scaled table is the one to keep, for three reasons: it is what the play net was tuned with,
    it keeps ONE static card table in the repo serving both nets, and the draft net is cold-started
    so there is no trained convention to preserve. The consequence to remember is the one that would
    otherwise be discovered by a bad win rate:

      *** A PYTHON-SIDE UNIVERSE FOR THIS NET MUST USE THE MATRIX ROWS, NOT DraftUniverse. ***
      DraftUniverse's `cat([embed_name(n), features.vector(n)])` is a DIFFERENT static table.
      It stays correct for the 17lands imitation drafter, which trained on it; it is not the table
      the Java drafter reads, so a checkpoint cannot be moved between the two.
    """
    import numpy as np
    import struct as _struct
    import torch

    from mtg_az.embeddings import ACTIVE_EMBED_MATRIX, MatrixEmbeddingTable    # noqa: E402

    sig, rows, mdim = matrix_header(args.matrix)
    raw = args.matrix.read_bytes()
    off = 4
    for _ in range(2):
        n = _struct.unpack_from("<i", raw, off)[0]
        off += 4 + n
    off += 8
    mat = np.frombuffer(raw, dtype="<f4", count=rows * mdim, offset=off).reshape(rows, mdim)

    # structured=True: this embedder IS the 414-d row -- 365 script ++ 49 SCALED structured. The
    # double-append that produced 365+49+49=463 came from pairing this with a caller that appends
    # the structured block again.
    embedder = MatrixEmbeddingTable(ACTIVE_EMBED_MATRIX, torch.device("cpu"), structured=True)
    # The exported matrix carries one more column than the embedder builds: the per-card residual
    # (tools/export_card_matrix --residual). Re-embedding by name must reproduce it too, or this
    # check reports a representation mismatch that is really just the appended column.
    _res = {}
    if args.residual:
        for _ln in Path(args.residual).read_text(encoding="utf-8").splitlines()[1:]:
            _f = _ln.split("	")
            if len(_f) >= 2:
                try: _res[_f[0].strip().lower()] = float(_f[1])
                except ValueError: pass
        # *** NORMALISE EXACTLY AS export_card_matrix.append_residual DOES. ***
        # That column ships at unit variance over the cards that have a residual (it used to ship in
        # raw wwd units, which made it far too weak against 0/1 script labels). This check rebuilds
        # the expected row by hand, so it must apply the SAME scale or it reports a representation
        # mismatch on a healthy build, which is precisely a guard that has stopped guarding.
        from tools.export_card_matrix import residual_scale
        _sd = residual_scale(args.residual, [v for v in _res.values() if v != 0.0])
        _res = {k: v / _sd for k, v in _res.items()}

    _gih, _gsc = ({}, (1.0, 1.0))
    if args.gih:
        from tools.export_card_matrix import read_gih
        _gih, _gsc = read_gih(args.gih)
    _pos, _psc = ({}, (0.0, 1.0, 0.0, 1.0))
    if args.position:
        from tools.export_card_matrix import read_position
        _pos, _psc = read_position(args.position)

    blob = args.out.read_bytes()
    o = 4
    n = _struct.unpack_from("<i", blob, o)[0]
    o += 4 + n
    static_dim, n_sets = _struct.unpack_from("<ii", blob, o)
    o += 8
    worst = 0.0
    checked = 0
    for _ in range(n_sets):
        n = _struct.unpack_from("<i", blob, o)[0]
        o += 4 + n
        u, nb = _struct.unpack_from("<ii", blob, o)
        o += 8
        for _ in range(u + nb):
            n = _struct.unpack_from("<i", blob, o)[0]
            nm = blob[o + 4:o + 4 + n].decode()
            o += 4 + n
            row, _lim = _struct.unpack_from("<if", blob, o)
            o += 8
            want = embedder.embed_name(features.resolve_name(nm) or nm).detach().numpy()
            if args.gih:
                _g = _gih.get(str(nm).strip().lower(), (0.0, 0.0))
                want = np.concatenate([want, np.array([_g[0] / _gsc[0], _g[1] / _gsc[1]], dtype=want.dtype)])
            if args.position:
                _p = _pos.get(str(nm).strip().lower())
                want = np.concatenate([want, np.array([(_p[0] - _psc[0]) / _psc[1], (_p[1] - _psc[2]) / _psc[3]]
                                                      if _p else [0.0, 0.0], dtype=want.dtype)])
            if args.residual:
                want = np.concatenate([want, np.array([_res.get(str(nm).strip().lower(), 0.0)],
                                                      dtype=want.dtype)])
            if want.shape[0] != static_dim:
                raise SystemExit(f"{nm}: embedder gives {want.shape[0]} dims, blob says "
                                 f"{static_dim}. The two card representations differ.")
            worst = max(worst, float(np.abs(want - mat[row]).max()))
            checked += 1
    if o != len(blob):
        raise SystemExit(f"{len(blob) - o} unread bytes: the writer and this reader disagree.")
    print(f"  row parity: {checked} rows re-embedded by name, max|diff| vs the exported row = "
          f"{worst:.3e}")
    if worst > 1e-6:
        raise SystemExit("An exported row is not the row that name embeds to. Java would embed a "
                         "DIFFERENT CARD than the trainer, and nothing downstream would say so.")


if __name__ == "__main__":
    main()
