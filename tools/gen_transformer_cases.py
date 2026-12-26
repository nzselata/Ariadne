"""Write TransformerEncoder parity cases from the EXACT layer DraftNet builds.

DraftNet's seq_encoder is two nn.TransformerEncoderLayer with norm_first=True, activation="gelu",
dim_feedforward=2*d_model and dropout=0.0, wrapped in nn.TransformerEncoder(num_layers=2) with no
final norm. Four of those are non-default and each one silently computes a different function if
guessed:

  * norm_first: torch DEFAULTS to POST-norm, x = norm(x + attn(x)). Pre-norm is x += attn(norm(x)).
  * activation: default is ReLU, not GELU.
  * dim_feedforward: default is 2048, not 2*d_model.
  * a final norm exists only when TransformerEncoder is given norm=; DraftNet gives none.

The layer is constructed here the same way DraftNet constructs it, rather than described, so the
cases cannot drift from the model they are meant to shadow.

    .venv\\Scripts\\python.exe -m tools.gen_transformer_cases
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAGIC = b"AZTE"


def case(d_model: int, n_heads: int, n_tokens: int, n_layers: int, seed: int) -> bytes:
    torch.manual_seed(seed)
    # Built exactly as DraftNet builds it.
    enc_layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
        dropout=0.0, batch_first=True, norm_first=True, activation="gelu",
    )
    enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers).eval()
    for p in enc.parameters():           # randomise so zeros cannot hide a bug
        with torch.no_grad():
            p.copy_(torch.randn_like(p) * 0.1)

    x = torch.randn(1, n_tokens, d_model)
    with torch.no_grad():
        y = enc(x).squeeze(0)

    blob = struct.pack("<iiii", d_model, n_heads, n_tokens, n_layers)

    def put(t):
        nonlocal blob
        blob += t.detach().float().contiguous().view(-1).numpy().astype("<f4").tobytes()

    for layer in enc.layers:
        put(layer.self_attn.in_proj_weight)
        put(layer.self_attn.in_proj_bias)
        put(layer.self_attn.out_proj.weight)
        put(layer.self_attn.out_proj.bias)
        put(layer.linear1.weight)
        put(layer.linear1.bias)
        put(layer.linear2.weight)
        put(layer.linear2.bias)
        put(layer.norm1.weight)
        put(layer.norm1.bias)
        put(layer.norm2.weight)
        put(layer.norm2.bias)
    put(x.squeeze(0))
    put(y)
    return blob


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "transformer_cases.bin")
    args = ap.parse_args()
    specs = [
        (32, 4, 8, 2, 0),       # DraftNet's shape: 2 layers
        (32, 4, 1, 2, 1),       # ONE token -- self-attention over a single element is identity-ish
        (64, 8, 45, 2, 2),      # a full 45-pick sequence
        (16, 2, 5, 1, 3),       # single layer, so a two-layer bug cannot hide
    ]
    body = b"".join(case(*s) for s in specs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(MAGIC + struct.pack("<i", len(specs)) + body)
    print(f"wrote {args.out}  {len(specs)} cases, {args.out.stat().st_size / 1e6:.2f} MB")
    for d, h, n, L, _ in specs:
        print(f"  d_model={d} heads={h} tokens={n} layers={L}")


if __name__ == "__main__":
    main()
