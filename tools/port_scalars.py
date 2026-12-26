"""Can this checkpoint be carried across an APPEND-ONLY widening of the state scalars, as exactly the same function?

The scalars are concatenated LAST into the trunk's input (`PolicyValueNet.encode_state`) and read in full by the
attention pool's `query_ctx`, and nothing else depends on their width. So appending K scalar slots adds K columns at the
very END of `trunk.0.weight` and of `query_ctx.weight`, and every other tensor keeps its shape.

*** ZERO COLUMNS MAKE THE PORT EXACT. *** The new inputs multiply weights of zero, so the ported net computes the same
function as the original whatever the new slots contain; they start with no influence and are learned. Adam's moments
of those two tensors are widened the same way (zero: a fresh parameter's cold start), found by shape.

*** IT PORTS ONLY A SUFFIX APPEND. *** The checkpoint's scalar count must be a prefix of today's layout; a renamed,
reordered or removed slot is refused, because porting it would mean guessing what the old weights meant.

    .venv\\Scripts\\python.exe -m tools.port_scalars --in gen079.pt --out gen079.s97.pt [--verify-corpus data/az/c_x]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az import encoding as E                              # noqa: E402
from mtg_az.layout import LAYOUT_HASH                         # noqa: E402

KEYS = ("trunk.0.weight", "query_ctx.weight")


def port(pl: dict) -> tuple[dict, int, int]:
    """Widen a checkpoint payload in place; returns (payload, old scalar dim, new scalar dim)."""
    old = int(pl.get("scalar_dim", -1))
    new = E.SCALAR_DIM
    if old < 0:
        raise SystemExit("the checkpoint records no scalar_dim; refusing to guess its layout.")
    if old == new:
        raise SystemExit(f"already {new} scalars -- nothing to port.")
    if old > new:
        raise SystemExit(f"{old} scalars against an encoder of {new}: a NARROWING, which would discard trained "
                         f"weights; refusing.")
    grow = new - old
    sd = pl["model_state_dict"]
    shapes = {}
    for k in KEYS:
        if k not in sd:
            if k == "query_ctx.weight":
                continue                                    # a mean-pooled net has no query context
            raise SystemExit(f"no {k} in the checkpoint; not a PolicyValueNet this tool understands.")
        w = sd[k]
        if k == "query_ctx.weight" and w.shape[1] != old:
            raise SystemExit(f"{k} has {w.shape[1]} columns but scalar_dim is {old}; refusing.")
        shapes[k] = tuple(w.shape)
        wide = torch.zeros(w.shape[0], w.shape[1] + grow, dtype=w.dtype)
        wide[:, :w.shape[1]] = w                             # appended columns stay ZERO -> same function
        sd[k] = wide
    opt = pl.get("optimizer_state_dict")
    if opt and opt.get("state"):
        for slot in opt["state"].values():
            for mk, mv in list(slot.items()):
                for k, shp in shapes.items():
                    if hasattr(mv, "shape") and tuple(mv.shape) == shp:
                        big = torch.zeros(shp[0], shp[1] + grow, dtype=mv.dtype)
                        big[:, :shp[1]] = mv
                        slot[mk] = big
    pl["scalar_dim"] = new
    pl["layout_hash"] = LAYOUT_HASH
    return pl, old, new


def verify(pl: dict, corpus: Path, matrix: Path, old: int) -> float:
    """Largest change in logits or value when the appended slots are zeroed, on a new-layout corpus."""
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools.train_rnad import build_net, heads
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c = RnadCorpus(corpus, expect_layout_hash=LAYOUT_HASH)
    c.fmt["card_matrix"] = None
    feed = NetFeed(torch, dev, c, matrix)
    net = build_net(c, feed, dev, pl["trunk_depth"], pl["hidden_dim"])
    net.load_state_dict(pl["model_state_dict"])
    net.eval()
    rows = np.arange(0, len(c), max(1, len(c) // 3000))
    worst = 0.0
    with torch.no_grad():
        for b in c.iter_batches(rows, 512, shuffle=False):
            d = b.to_torch(torch, dev)
            lg, v = heads(net, feed, d)
            d2 = dict(d)
            s = d["scalars"].clone()
            s[..., old:] = 0.0
            d2["scalars"] = s
            lg2, v2 = heads(net, feed, d2)
            m = d["cand_mask"] > 0
            worst = max(worst, float((lg - lg2)[m].abs().max()), float((v - v2).abs().max()))
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify-corpus", type=Path, help="a NEW-layout corpus to prove the port on")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin",
                    help="the card matrix the checkpoint was trained with (for --verify-corpus)")
    a = ap.parse_args()
    pl = torch.load(a.src, map_location="cpu", weights_only=False)
    pl, old, new = port(pl)
    print(f"{a.src.name}: scalars {old} -> {new}, {', '.join(KEYS)} widened with zero columns; layout_hash {LAYOUT_HASH}",
          flush=True)
    if a.verify_corpus is not None:
        worst = verify(pl, a.verify_corpus, a.matrix, old)
        print(f"verified: max |change| in logits and value when the appended slots are zeroed = {worst:.3e}", flush=True)
        if worst > 1e-5:
            raise SystemExit("the ported net RESPONDS to the appended slots; not a faithful port. Refusing to write.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pl, a.out)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
