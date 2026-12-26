"""How do I give a gameplay checkpoint more library zones or candidate features without changing anything it computes?

--add-cand-feat N appends N zero columns to the candidate scorer's first layer: the action features are the LAST part
of its input ([hidden | primary | secondary | 2 flags | action], here and in Java Net), and CandidateFeatures is
append-only, so new columns at the end with zero weight leave every score exactly as it was.

Appends N library zones to a PolicyValueNet checkpoint (policy, clone or judge), zero-initialised: a zero attention
query row per new zone and zero trunk.0 columns for the new zones' pooled vectors (attention and, under sum-pool, sum).
A new zone's pooled vector then meets only zero weights, so the expanded net computes exactly what the original did --
the warm start is exact -- and training moves the new weights off zero only where the new zones carry information.

*** THE COLUMNS ARE INSERTED, NOT APPENDED. *** The trunk input is [zone attn | zone sum | lib attn | lib sum |
(format pool) | scalars] (PolicyValueNet.encode_state; Java Net reads the same order). The new zones' columns go at
the end of the lib-attention block and at the end of the lib-sum block; appending them after the scalars would move
every scalar column and silently change the function. The equality check below runs the two nets and refuses any
difference.

    .venv/Scripts/python.exe -m tools.add_lib_zones --model checkpoints/frf2roll/gen035.pt --add 3 \\
        --out checkpoints/frf2roll/gen035_top.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def expand(payload: dict, add: int) -> dict:
    """Insert `add` zero library zones into the checkpoint dict, in place."""
    sd = payload["model_state_dict"]
    L = int(payload["num_lib_zones"])
    Z = int(payload["num_zones"])
    S = int(payload["scalar_dim"])
    q = sd["lib_query"]
    P = q.shape[1]
    if q.shape[0] != L:
        raise SystemExit(f"lib_query has {q.shape[0]} rows, the checkpoint says {L} library zones")
    w = sd["trunk.0.weight"]
    H, IN = w.shape
    # which of {sum-pool on/off} x {format pool on/off} reproduces the trunk width
    fits = [(m, f) for m in (2, 1) for f in (0, P) if P * (Z + L) * m + f + S == IN]
    if len(fits) != 1:
        raise SystemExit(f"trunk.0 takes {IN} inputs: no single split into {Z} zones and {L} library zones of pool "
                         f"{P} plus {S} scalars ({fits})")
    m, _ = fits[0]
    lib_attn_end = P * Z * m + P * L
    zeros = torch.zeros(H, P * add, dtype=w.dtype)
    parts = [w[:, :lib_attn_end], zeros]
    if m == 2:
        lib_sum_end = lib_attn_end + P * L
        parts += [w[:, lib_attn_end:lib_sum_end], zeros, w[:, lib_sum_end:]]
    else:
        parts += [w[:, lib_attn_end:]]
    sd["trunk.0.weight"] = torch.cat(parts, dim=1).contiguous()
    sd["lib_query"] = torch.cat([q, torch.zeros(add, P, dtype=q.dtype)], dim=0).contiguous()
    if "lib_ctx.weight" in sd:
        # one block of P output rows per library zone, read from the scalars and the board: the new zones' rows are zero
        c = sd["lib_ctx.weight"]
        sd["lib_ctx.weight"] = torch.cat([c, torch.zeros(P * add, c.shape[1], dtype=c.dtype)], dim=0).contiguous()
    payload["num_lib_zones"] = L + add
    payload.setdefault("lib_zone_history", []).append({"from": L, "added": add, "zero_init": True})
    return payload


def expand_cand(payload: dict, add: int) -> dict:
    """Append `add` zero action-feature columns to candidate_scorer.0, in place."""
    sd = payload["model_state_dict"]
    w = sd["candidate_scorer.0.weight"]
    sd["candidate_scorer.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], add, dtype=w.dtype)], dim=1).contiguous()
    payload["cand_feat_dim"] = int(payload["cand_feat_dim"]) + add
    payload.setdefault("cand_feat_history", []).append({"from": payload["cand_feat_dim"] - add, "added": add,
                                                         "zero_init": True})
    return payload


def check_cand(src: dict, out: dict, add: int) -> None:
    """The scorer's first layer on the old input and on it with the new columns filled at random: identical."""
    a = src["model_state_dict"]["candidate_scorer.0.weight"].double()
    b = out["model_state_dict"]["candidate_scorer.0.weight"].double()
    torch.manual_seed(1)
    x = torch.randn(64, a.shape[1], dtype=torch.float64)
    xn = torch.cat([x, torch.randn(64, add, dtype=torch.float64)], dim=1)
    d = float((x @ a.T - xn @ b.T).abs().max())
    print(f"max |candidate scorer layer-0 difference| in float64, new columns random: {d:.3e}", flush=True)
    if d > 1e-9:
        raise SystemExit("the expanded candidate scorer does not compute what the original did")


def check(src: Path, out: Path, card_matrix: Path) -> None:
    """The expanded net with its new zones empty against the original net on the same inputs: identical trunk."""
    from tools.export_weights import matrix_dim
    from mtg_az.net_io import build_net_from_payload, load_payload
    cdim = matrix_dim(card_matrix)
    nets = []
    for path in (src, out):
        p = load_payload(path, "cpu")
        n = build_net_from_payload(p, card_dim=cdim, device="cpu")
        n.load_state_dict(p["model_state_dict"], strict=True)
        nets.append((n.eval(), p))
    (na, pa), (nb, _) = nets
    # in float64: the zero columns add exact zeros, but a wider matrix multiply groups its sums differently, which in
    # float32 moves the last bits; a real change of function shows at full size in either precision
    na, nb = na.double(), nb.double()
    torch.manual_seed(0)
    ci = na.card_proj[0].in_features
    B = 4
    zones = torch.randn(B, int(pa["num_zones"]), int(pa.get("max_cards_per_zone", 20)), ci, dtype=torch.float64)
    la = torch.randn(B, na.num_lib_zones, 60, ci, dtype=torch.float64)
    lb = torch.cat([la, torch.zeros(B, nb.num_lib_zones - na.num_lib_zones, 60, ci, dtype=torch.float64)], dim=1)
    s = torch.randn(B, int(pa["scalar_dim"]), dtype=torch.float64)
    edges = torch.full((B, 24, 5), -1, dtype=torch.long)          # no attachment edges: an empty edge list
    with torch.no_grad():
        ha = na.encode_state(zones, s, lib_zones=la, card_edges=edges)
        hb = nb.encode_state(zones, s, lib_zones=lb, card_edges=edges)
    d = float((ha - hb).abs().max())
    print(f"max |trunk output difference| in float64, new zones empty: {d:.3e} (output scale "
          f"{float(ha.abs().max()):.2f})", flush=True)
    if d > 1e-9:
        raise SystemExit("the expanded net does not compute what the original did")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--add", type=int, default=0, help="library zones to append")
    ap.add_argument("--add-cand-feat", type=int, default=0, help="candidate action-feature columns to append")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin",
                    help="card matrix whose row width is the net's card_dim, for the equality check")
    a = ap.parse_args()
    payload = torch.load(a.model, map_location="cpu", weights_only=False)
    orig = torch.load(a.model, map_location="cpu", weights_only=False)
    L0, C0 = int(payload["num_lib_zones"]), int(payload["cand_feat_dim"])
    if a.add:
        expand(payload, a.add)
    if a.add_cand_feat:
        expand_cand(payload, a.add_cand_feat)
    torch.save(payload, a.out)
    print(f"{a.model}: library zones {L0} -> {payload['num_lib_zones']}, candidate features {C0} -> "
          f"{payload['cand_feat_dim']}, all zero-initialised -> {a.out}", flush=True)
    if a.add_cand_feat:
        check_cand(orig, payload, a.add_cand_feat)
    if a.add:
        check(a.model, a.out, a.check_matrix)


if __name__ == "__main__":
    main()
