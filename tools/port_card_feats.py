"""Can this checkpoint be carried across an APPEND-ONLY widening of the per-card live features, as exactly the same function?

The per-card features (mtg_az.encoding.CARD_FEAT_SLOT_NAMES) follow the card vector wherever a card enters the net:
    card_proj.0.weight          [card | card_feat]                                   -> new columns at the END
    candidate_scorer.0.weight   [hidden | card | card_feat | card | card_feat | 2 | cand_feat]
                                                                                      -> new columns after EACH card_feat
Nothing else reads them (the target embeddings are card-wide only). Zero columns make the port exact: the new features
multiply weights of zero, so the net computes the same function whatever they hold, and they are learned from zero.

*** IT PORTS ONLY A SUFFIX APPEND of card_feat slots; a renamed or reordered slot is refused. *** The optimiser state is
dropped (the candidate scorer's moments would need the same two insertions), so a ported net resumes Adam cold.

    .venv\\Scripts\\python.exe -m tools.port_card_feats --in gen079.pt --out gen079.f.pt [--verify-corpus data/az/c_x]

An exported AZW1 .bin with no .pt behind it (a frozen solver value net) is ported the same way, in place of a
re-export: `--in x.bin --out x.f.bin --old-dim N`. The .bin records no card_feat_dim, so the old width is given and
checked against the matrix width the tensors imply. Tensor order, the matrix signature and every other value are kept.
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


def port(pl: dict) -> tuple[dict, int, int]:
    old = int(pl.get("card_feat_dim", -1))
    new = E.CARD_FEAT_DIM
    if old < 0:
        raise SystemExit("the checkpoint records no card_feat_dim; refusing to guess its layout.")
    widen(pl["model_state_dict"], old, int(pl["hidden_dim"]))
    pl.pop("optimizer_state_dict", None)
    pl["card_feat_dim"] = new
    pl["layout_hash"] = LAYOUT_HASH
    return pl, old, new


def widen(sd: dict, old: int, hid: int) -> None:
    """Widen card_proj and the candidate scorer's two card_feat blocks in place, with zero columns."""
    new = E.CARD_FEAT_DIM
    if old == new:
        raise SystemExit(f"already {new} card features -- nothing to port.")
    if old > new:
        raise SystemExit(f"{old} card features against an encoder of {new}: a NARROWING; refusing.")
    grow = new - old
    cp = sd["card_proj.0.weight"]
    card_dim = cp.shape[1] - old
    wide = torch.zeros(cp.shape[0], cp.shape[1] + grow, dtype=cp.dtype)
    wide[:, :cp.shape[1]] = cp
    sd["card_proj.0.weight"] = wide
    cs = sd["candidate_scorer.0.weight"]
    ent = card_dim + old
    if cs.shape[1] < hid + 2 * ent + 2:
        raise SystemExit(f"candidate_scorer.0.weight {tuple(cs.shape)} is narrower than hidden {hid} + 2 entities "
                         f"of {ent} + 2; not the layout this tool understands.")
    a, b = hid + ent, hid + 2 * ent                 # the end of each card_feat block
    z = torch.zeros(cs.shape[0], grow, dtype=cs.dtype)
    sd["candidate_scorer.0.weight"] = torch.cat([cs[:, :a], z, cs[:, a:b], z, cs[:, b:]], dim=1)


def port_bin(src: Path, out: Path, old: int, card_dim: int | None) -> None:
    """An AZW1 .bin widened in place of a re-export: same tensor order and matrix signature, the new layout_hash."""
    import struct
    from mtg_az.gpu_net import read_weights
    from tools.export_weights import MAGIC, _pstr
    w, _layout, msig = read_weights(src)
    implied = w["card_proj.0.weight"].shape[1] - old
    if card_dim is not None and implied != card_dim:
        raise SystemExit(f"--old-dim {old} leaves a {implied}-wide card vector, not the matrix's {card_dim}; refusing.")
    sd = {k: torch.from_numpy(v) for k, v in w.items()}
    widen(sd, old, int(w["trunk.0.weight"].shape[0]))
    body = bytearray(MAGIC) + _pstr(LAYOUT_HASH) + _pstr(msig) + struct.pack("<i", len(sd))
    for name, t in sd.items():
        arr = np.ascontiguousarray(t.numpy()).astype("<f4")
        body += _pstr(name) + struct.pack("<i", arr.ndim)
        for d in arr.shape:
            body += struct.pack("<i", int(d))
        body += arr.tobytes()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(body))
    print(f"{src.name}: card features {old} -> {E.CARD_FEAT_DIM} (card vector {implied}); wrote {out}", flush=True)


def verify(pl: dict, corpus: Path, matrix: Path, old: int) -> float:
    """Largest change in logits or value when the appended card features are zeroed, on a new-layout corpus."""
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
            for k in ("zone_feat", "cand_pfeat", "cand_sfeat"):
                t = d[k].clone()
                t[..., old:] = 0.0
                d2[k] = t
            lg2, v2 = heads(net, feed, d2)
            m = d["cand_mask"] > 0
            worst = max(worst, float((lg - lg2)[m].abs().max()), float((v - v2).abs().max()))
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify-corpus", type=Path)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--old-dim", type=int, help="a .bin's card_feat width before the append (a .bin records none)")
    ap.add_argument("--card-dim", type=int, help="a .bin's card-vector width, checked against what --old-dim implies")
    a = ap.parse_args()
    if a.src.suffix == ".bin":
        if a.old_dim is None:
            raise SystemExit("a .bin records no card_feat_dim: give --old-dim")
        port_bin(a.src, a.out, a.old_dim, a.card_dim)
        return
    pl = torch.load(a.src, map_location="cpu", weights_only=False)
    pl, old, new = port(pl)
    print(f"{a.src.name}: card features {old} -> {new}; card_proj and both candidate card slots widened with zeros", flush=True)
    if a.verify_corpus is not None:
        worst = verify(pl, a.verify_corpus, a.matrix, old)
        print(f"verified: max |change| when the appended card features are zeroed = {worst:.3e}", flush=True)
        if worst > 1e-5:
            raise SystemExit("the ported net RESPONDS to the appended features; not a faithful port. Refusing to write.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pl, a.out)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
