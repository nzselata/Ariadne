"""Write SetPool parity cases: real weights, real inputs, and torch's own outputs.

The drafter and builder are being reimplemented in Java while their trainer stays in Python. That
is the configuration this project was burned by once already -- the previous JVM encoder drifted
from its Python twin and every in-JVM evaluation quietly became a different function from the
trained net. So the port ships with a parity test against PyTorch, and this writes its cases.

SetPool is the primitive both nets are built from (pack, drafted pool, format pool, partial deck),
so a drift here is a drift in every context vector either net produces.

Cases deliberately include the awkward shapes rather than only the comfortable one:
  * an EMPTY set -- softmax over all-masked is 0/0, and the two sides must agree it is ZERO
  * a single token -- softmax over one element, where a missing max-subtraction still looks right
  * head counts that actually split, so a Java port that ignores the head dimension fails

    .venv\\Scripts\\python.exe -m tools.gen_setpool_cases --out data/az/setpool_cases.bin
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.net import SetPool          # noqa: E402

MAGIC = b"AZSP"


def case(d_model: int, n_heads: int, n_tokens: int, seed: int):
    torch.manual_seed(seed)
    sp = SetPool(d_model, n_heads).eval()
    tokens = torch.randn(1, max(1, n_tokens), d_model)
    if n_tokens == 0:
        mask = torch.zeros(1, 1, dtype=torch.bool)
    else:
        mask = torch.ones(1, n_tokens, dtype=torch.bool)
    with torch.no_grad():
        out = sp(tokens, mask).squeeze(0)

    a = sp.attn
    blob = b""
    def put(t):
        nonlocal blob
        blob += t.detach().float().contiguous().view(-1).numpy().astype("<f4").tobytes()

    blob += struct.pack("<iii", d_model, n_heads, n_tokens)
    put(sp.query.view(-1))
    put(a.in_proj_weight)
    put(a.in_proj_bias)
    put(a.out_proj.weight)
    put(a.out_proj.bias)
    put(sp.norm.weight)
    put(sp.norm.bias)
    put(tokens[0, :n_tokens] if n_tokens > 0 else torch.zeros(0, d_model))
    put(out)
    return blob


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "setpool_cases.bin")
    args = ap.parse_args()

    specs = [
        (32, 4, 15, 0),     # a booster pack
        (32, 4, 45, 1),     # a full drafted pool
        (64, 8, 1, 2),      # ONE token: a missing max-subtraction still looks right here
        (32, 4, 0, 3),      # EMPTY: softmax over all-masked is 0/0 and must be zero on both sides
        (48, 3, 23, 4),     # head count that does not divide the usual way
    ]
    body = b"".join(case(*s) for s in specs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(MAGIC + struct.pack("<i", len(specs)) + body)
    print(f"wrote {args.out}  {len(specs)} cases, {args.out.stat().st_size / 1e6:.2f} MB")
    for d, h, n, _ in specs:
        print(f"  d_model={d} heads={h} tokens={n}")


if __name__ == "__main__":
    main()
