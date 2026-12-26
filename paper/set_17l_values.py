r"""What does the stack draft like on a set it never trained on when its per-card residual column holds 17lands values?

Builds <out>/card_matrix_stack.bin and card_matrix_pilot.bin from a cold set's matrices (residual column zeroed) by
writing each card's 17lands Premier Draft GIH win rate into the last column, on the stack's own scale:
  1. GIH win rate (cards with n_gih >= 200) is standardised and mapped onto the mean and spread of the draft loop's
     own per-card win-when-drawn values (value_filter.json "cards"[*]["mw"]);
  2. the feature-based prediction the loop subtracts (a least-squares fit of value_filter "pred" on the card
     embeddings) is subtracted, leaving a residual;
  3. the residual is divided by the loop's published residual scale (value_filter "res_scale");
  4. that column is renormalised onto the mean, spread and range of the residual column the stack trained with.
Reproduces the paper's FDN 17lands matrices byte for byte. The card index, universe and nets are the cold set's
own; the opponent prior is rebuilt from prior pods drafted with the new matrices. Only the residual column differs. The
matrix signature must not move (only values change), and the digest is recomputed.

Must run against the paper's code (the worktree at ca30cc7), whose matrix format and digest Java checks:
    .venv\Scripts\python.exe paper\set_17l_values.py --code .claude/worktrees/paper-v1 --set EOE \
        --cold data/az/eoe_cold --out data/az/eoe_17l
"""
import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--code", type=Path, required=True, help="checkout whose tools/ write the matrix format")
ap.add_argument("--set", required=True)
ap.add_argument("--cold", type=Path, required=True, help="the set's cold dir (zeroed matrices, index, universe, prior, work)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--value-filter", type=Path, default=Path("data/az/p7d/value_filter.json"))
ap.add_argument("--embed", type=Path, default=Path("data/az/p7d/archive/g074/repr/card_embeddings_script_pruned.bin"),
                help="the card embeddings the loop's feature prediction was fitted on")
ap.add_argument("--stats", type=Path, default=Path("data/17lands/card_stats_all.jsonl"))
ap.add_argument("--min-gih", type=int, default=200)
ap.add_argument("--copy-rest", action=argparse.BooleanOptionalAction, default=True,
                help="copy the cold dir's index, universe, opponent prior and work/ nets beside the new matrices")
a = ap.parse_args()
print(" ".join(f"{k}={v}" for k, v in vars(a).items()), flush=True)

sys.path.insert(0, str(a.code.resolve()))
from tools.build_card_residual import read_matrix  # noqa: E402
from tools.export_card_matrix import MAGIC, _pstr, matrix_digest, matrix_sig  # noqa: E402

v = json.load(open(a.value_filter, encoding="utf-8"))
idx, emb = read_matrix(a.embed)
names = [n for n in v["pred"] if n.lower() in idx]
X = np.column_stack([np.stack([emb[idx[n.lower()]] for n in names]).astype(np.float64), np.ones(len(names))])
w, *_ = np.linalg.lstsq(X, np.array([v["pred"][n] for n in names]), rcond=None)
mw = np.array([c["mw"] for c in v["cards"].values()])
MU, SD = mw.mean(), mw.std()

rows = [json.loads(line) for line in open(a.stats, encoding="utf-8")]
stats = {r["card"]: r for r in rows if r.get("expansion") == a.set and r.get("event_type") == "PremierDraft"
         and r.get("gih_wr") is not None and r.get("n_gih", 0) >= a.min_gih}
nm = [n for n in stats if n.lower() in idx]
assert nm, f"no {a.set} PremierDraft cards with n_gih >= {a.min_gih}"
g = np.array([stats[n]["gih_wr"] for n in nm])
wts = np.array([stats[n]["n_gih"] for n in nm], float)
gm = np.average(g, weights=wts)
gs = np.sqrt(np.average((g - gm) ** 2, weights=wts))
wwd17 = (g - gm) / gs * SD + MU
pred = np.array([np.append(emb[idx[n.lower()]].astype(np.float64), 1.0) @ w for n in nm])
res = wwd17 - pred
raw = res / v["res_scale"]
# The raw column is renormalised onto the distribution of the residual column the stack was trained with (its
# mean, spread and range over the training sets' published values), so the nets see inputs on the scale they
# learned on; card order is kept. Recorded with the paper's FDN 17lands matrices, which this reproduces.
OUR_MEAN, OUR_SD, LO, HI = -0.182, 0.910, -3.96, 3.71
raw4 = np.round(raw, 3)  # the paper's FDN run normalised the 3-decimal values its residual file recorded
col = np.clip((raw4 - raw4.mean()) / raw4.std() * OUR_SD + OUR_MEAN, LO, HI)
print(f"{a.set} cards with 17lands GIH (n>={a.min_gih}): {len(nm)}  gih mean {gm:.4f} sd {gs:.4f}", flush=True)
print(f"raw column: mean {raw.mean():+.2f} sd {raw.std():.2f}; normalised: mean {col.mean():+.3f} sd {col.std():.3f} "
      f"min {col.min():+.2f} max {col.max():+.2f}, clipped {int(((col == LO) | (col == HI)).sum())}", flush=True)

ci = {}
for line in open(a.cold / "card_index.txt", encoding="utf-8"):
    if line.startswith("#"):
        continue
    r, n = line.rstrip("\n").split("\t")
    ci[n] = int(r)
a.out.mkdir(parents=True, exist_ok=True)
for name in ("card_matrix_stack.bin", "card_matrix_pilot.bin"):
    b = open(a.cold / name, "rb").read()
    o = 4

    def ps(o):
        k = struct.unpack_from("<i", b, o)[0]
        return b[o + 4:o + 4 + k].decode(), o + 4 + k
    sig, o = ps(o)
    _, o = ps(o)
    R, D = struct.unpack_from("<ii", b, o)
    o += 8
    arr = np.frombuffer(b, dtype="<f4", count=R * D, offset=o).reshape(R, D).copy()
    hit = 0
    for n, c in zip(nm, col):
        r = ci.get(n.lower())
        if r is not None:
            arr[r, -1] = c
            hit += 1
    assert matrix_sig(arr) == sig, "signature moved"
    open(a.out / name, "wb").write(bytes(bytearray(MAGIC) + _pstr(sig) + _pstr(matrix_digest(arr))
                                         + struct.pack("<ii", R, D)) + arr.astype("<f4").tobytes())
    print(f"wrote {a.out / name}: {hit} cards set", flush=True)
with open(a.out / "residual_17l.tsv", "w", encoding="utf-8") as f:
    f.write("card\tgih_wr\tn_gih\twwd_mapped\tfeature_pred\tresidual\traw_column\tcolumn\n")
    for n, gg, ww, p_, pr_, r_, rc, c in zip(nm, g, wts, wwd17, pred, res, raw, col):
        f.write(f"{n}\t{gg:.4f}\t{int(ww)}\t{p_:.4f}\t{pr_:.4f}\t{r_:.4f}\t{rc:.3f}\t{c:.3f}\n")
if a.copy_rest:
    # Not the opponent prior: it is rebuilt from prior pods drafted with these matrices, as the paper's FDN run did.
    for f in ("card_index.txt", "draft_universe.bin"):
        shutil.copy2(a.cold / f, a.out / f)
    if not (a.out / "work").exists():
        shutil.copytree(a.cold / "work", a.out / "work")
    print(f"copied the cold dir's index, universe and work/ into {a.out}", flush=True)
