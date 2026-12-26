"""How much do a net's outputs move if its big weight matrices are rounded to bf16, int8 or int4?

The Java actor streams its weights from memory on every inference, and bf16 halves those bytes (the arithmetic stays
fp32 either way: a bf16 weight widens to fp32 in the register). Trunk layer 0 is already rounded at save
(train_rnad.round_trunk0_bf16_), which makes its bf16 copy exact. Extending that to the other layers is NOT free: it
changes the net. This measures by how much, on real boards from a corpus: the value head's change, the policy's argmax
agreement and its largest probability change over each decision's candidates. Biases stay fp32 (they are tiny).

--quant int8 / int4 round to a symmetric integer grid with one scale per output row (int4g: one scale per 128 inputs
of a row), the storage a Java kernel would dequantise in its register. --layers picks which matrices: trunk0 alone
(the largest by far), big (every 2-D weight >= --min-numel except trunk0, the bf16 default), or all big including
trunk0. The reference is the net as served, so a layer already rounded to bf16 at save starts exact.

    .venv\\Scripts\\python.exe -m tools.bf16_drift --net checkpoints\\p5pilot\\gen074.pt --corpus data\\az\\c_p5pilot_g075
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH           # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus       # noqa: E402
from mtg_az.rnad_feed import NetFeed            # noqa: E402
from tools.train_rnad import build_net          # noqa: E402


def quantise(w: torch.Tensor, quant: str) -> torch.Tensor:
    """w rounded to the storage grid; returned in w's dtype so the forward pass is unchanged apart from the values."""
    if quant == "bf16":
        return w.to(torch.bfloat16).to(w.dtype)
    if quant in ("int8", "int4"):
        q = 127 if quant == "int8" else 7
        s = (w.abs().amax(dim=1, keepdim=True) / q).clamp_min(1e-12)
        return (w / s).round().clamp(-q, q) * s
    if quant == "int4g":
        g = 128
        rows, cols = w.shape
        pad = (-cols) % g
        wp = torch.nn.functional.pad(w, (0, pad)).view(rows, -1, g)
        s = (wp.abs().amax(dim=2, keepdim=True) / 7).clamp_min(1e-12)
        return ((wp / s).round().clamp(-7, 7) * s).view(rows, -1)[:, :cols]
    raise ValueError(quant)


def round_big_(net, min_numel: int, skip=("trunk.0.weight",), quant: str = "bf16", only=None) -> list[str]:
    """Round 2-D float weights with at least min_numel entries in place (or exactly `only`); returns what was rounded."""
    done = []
    with torch.no_grad():
        for k, p in net.named_parameters():
            if only is not None:
                pick = k in only
            else:
                pick = p.dim() == 2 and p.numel() >= min_numel and k not in skip and p.dtype.is_floating_point
            if pick:
                p.copy_(quantise(p, quant))
                done.append(k)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", type=Path, nargs="+", required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--min-numel", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--quant", choices=["bf16", "int8", "int4", "int4g"], default="bf16")
    ap.add_argument("--layers", choices=["big", "trunk0", "all"], default="big")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    c = RnadCorpus(a.corpus, expect_layout_hash=LAYOUT_HASH)
    f = NetFeed(torch, a.device, c, a.matrix)
    rows = np.sort(np.random.default_rng(0).choice(len(c), min(a.rows, len(c)), replace=False))
    for path in a.net:
        net = build_net(c, f, a.device, 3, 1024)
        net.load_state_dict(torch.load(path, map_location=a.device, weights_only=False)["model_state_dict"])
        net.eval()
        rnet = copy.deepcopy(net)
        if a.layers == "trunk0":
            rounded = round_big_(rnet, a.min_numel, quant=a.quant, only={"trunk.0.weight"})
        else:
            rounded = round_big_(rnet, a.min_numel, skip=() if a.layers == "all" else ("trunk.0.weight",),
                                 quant=a.quant)
        dv, agree, n2, dpmax = [], 0, 0, []
        with torch.no_grad():
            for b in c.iter_batches(rows, a.batch_size, shuffle=False):
                d = b.to_torch(torch, a.device)
                outs = []
                for m in (net, rnet):
                    h = m.encode_state(f.zones(d), d["scalars"], lib_zones=f.lib_zones(d))
                    v = m.value_head(h).squeeze(-1)
                    lg = m.score_candidates(h, **f.candidate_args(d))
                    outs.append((v, lg))
                dv.append((outs[1][0] - outs[0][0]).abs().cpu().numpy())
                mask = d["cand_mask"].bool()
                multi = mask.sum(-1) >= 2
                l0 = outs[0][1].masked_fill(~mask, -1e9)
                l1 = outs[1][1].masked_fill(~mask, -1e9)
                agree += int(((l0.argmax(-1) == l1.argmax(-1)) & multi).sum())
                n2 += int(multi.sum())
                p0, p1 = torch.softmax(l0, -1), torch.softmax(l1, -1)
                dpmax.append(((p1 - p0).abs().amax(-1))[multi].cpu().numpy())
        dv = np.concatenate(dv)
        dp = np.concatenate(dpmax) if dpmax else np.zeros(0)
        print(json.dumps({"net": str(path), "quant": a.quant, "layers_rounded": rounded, "rows": int(len(dv)),
                          "value_abs_change": {"mean": float(dv.mean()), "p99": float(np.quantile(dv, 0.99)),
                                               "max": float(dv.max())},
                          "policy_argmax_agree": agree / max(1, n2), "decisions_2plus": n2,
                          "policy_prob_change_max": {"mean": float(dp.mean()) if len(dp) else None,
                                                     "p99": float(np.quantile(dp, 0.99)) if len(dp) else None,
                                                     "max": float(dp.max()) if len(dp) else None}}, indent=1),
              flush=True)


if __name__ == "__main__":
    main()
