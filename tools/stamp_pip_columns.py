"""Which card-vector columns hold the W/U/B/R/G pips, and does a drafter checkpoint carry them?

The drafter's pool-colour features read five card-vector columns (DraftNet.pip_cols). Their index depends on the
width of the script block in front of the structured block, so it is stamped into the checkpoint from the matrix's
own column labels, and checked against the cards: across the M10-M15 pool, each column must be nonzero exactly for
the cards whose mana cost carries that colour. Also prints that check for any --compare columns (e.g. an old offset).

    .venv/Scripts/python.exe -m tools.stamp_pip_columns --ckpt data/az/p7d/drafter.pt --zero-pool-proj

Writes the checkpoint in place after copying it to <ckpt>.pre_pip.pt. --cols stamps explicit columns instead (to
reproduce a net exactly as it ran); --dry-run only checks.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# the structured block opens with cmc/10, generic/10, then pips[WUBRGC] (mtg_deckbuild/card_features.py)
PIP_IN_STRUCT = 2


def read_matrix(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert b[:4] == b"AZM1", f"{path} is not an AZM1 card matrix"
    o = 4
    for _ in range(2):                       # sig, digest
        n = struct.unpack("<i", b[o:o + 4])[0]
        o += 4 + n
    rows, dim = struct.unpack("<ii", b[o:o + 8])
    return np.frombuffer(b, dtype="<f4", count=rows * dim, offset=o + 8).reshape(rows, dim)


def check(mat: np.ndarray, cols: list[int], index: dict[str, int], pool: list[str], cost: dict[str, str]) -> list[float]:
    """Per colour: the share of pool cards on which 'column > 0' agrees with 'the cost has that colour'."""
    out = []
    for c, ch in zip(cols, "WUBRG"):
        n = agree = 0
        for name in pool:
            r = index.get(name.lower())
            if r is None or name.lower() not in cost:
                continue
            has = ("{" + ch) in cost[name.lower()] or ("/" + ch) in cost[name.lower()]
            n += 1
            agree += int((mat[r, c] > 0) == has)
        out.append(agree / max(1, n))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, nargs="*", default=[])
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/az/card_embeddings_script_pruned.bin.labels.json",
                    help="the script block's labels file of the matrix's build: its width places the structured block")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data/card_index.txt")
    ap.add_argument("--pool", type=Path, default=ROOT / "data/az/m10m15_cards.txt")
    ap.add_argument("--cols", default=None, help="stamp these W,U,B,R,G columns instead of the labelled ones")
    ap.add_argument("--compare", default=None, help="also report the colour check for these five columns")
    ap.add_argument("--min-agree", type=float, default=0.99)
    ap.add_argument("--zero-pool-proj", action="store_true",
                    help="zero the pool projection's output layer, so pool features stamped onto a net trained on "
                         "other columns start with no influence (and drop the optimizer moments, which describe "
                         "that layer's old function)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    script_dim = int(json.loads(a.labels.read_text(encoding="utf-8"))["dim"])
    labelled = [script_dim + PIP_IN_STRUCT + c for c in range(5)]
    mat = read_matrix(a.matrix)
    index = {}
    for ln in a.card_index.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or "\t" not in ln:
            continue
        i, nm = ln.split("\t", 1)
        index[nm.strip().strip('"').lower()] = int(i)
    cost = {}
    for c in json.load(open(ROOT / "data/catalog.json", encoding="utf8")):
        cost.setdefault(c["name"].lower(), c["segment"].split(" | ")[0])
    pool = [ln.strip() for ln in a.pool.read_text(encoding="utf-8").splitlines() if ln.strip()]

    print(f"matrix {a.matrix} {mat.shape[0]}x{mat.shape[1]}; script block {script_dim} wide -> labelled pips {labelled}",
          flush=True)
    agree = check(mat, labelled, index, pool, cost)
    print("   labelled columns, agreement with the cards' costs W U B R G: "
          + " ".join(f"{x:.3f}" for x in agree), flush=True)
    if a.compare:
        cmp_cols = [int(x) for x in a.compare.split(",")]
        print(f"   columns {cmp_cols}: " + " ".join(f"{x:.3f}" for x in check(mat, cmp_cols, index, pool, cost)),
              flush=True)
    cols = [int(x) for x in a.cols.split(",")] if a.cols else labelled
    if not a.cols and min(agree) < a.min_agree:
        raise SystemExit(f"the labelled columns do not track the cards' colours (min {min(agree):.3f} < "
                         f"{a.min_agree}): the labels file does not describe this matrix")
    if a.dry_run:
        return
    for p in a.ckpt:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if int(ck.get("static_dim", mat.shape[1])) != mat.shape[1]:
            raise SystemExit(f"{p} is {ck.get('static_dim')} wide, the matrix {mat.shape[1]}")
        sd = ck["model_state_dict"]
        before = sd["pip_cols"].tolist() if "pip_cols" in sd else None
        bak = p.with_name(p.stem + ".pre_pip" + p.suffix)
        if not bak.exists():
            shutil.copy2(p, bak)
        sd["pip_cols"] = torch.tensor(cols, dtype=torch.long)
        if a.zero_pool_proj:
            for k in ("pool_proj.2.weight", "pool_proj.2.bias"):
                sd[k] = torch.zeros_like(sd[k])
            for k in ("optimizer_state_dict", "optim_state_dict"):
                if ck.pop(k, None) is not None:
                    print(f"   {p}: dropped {k}", flush=True)
        torch.save(ck, p)
        print(f"{p}: pip_cols {before} -> {cols}{' , pool projection zeroed' if a.zero_pool_proj else ''} "
              f"(backup {bak.name})", flush=True)


if __name__ == "__main__":
    main()
