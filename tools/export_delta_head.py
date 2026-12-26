"""Export the combat delta head so the SOLVER can rank with it (tools/train_delta_rank.py -> .delta.bin).

The solver ranks post-combat boards by the value net, whose head ends in a tanh -- which caps how far
apart two boards can be placed however it is trained. The delta head is an unbounded correction on
the same trunk hidden, and it separates boards by a wider margin with better accuracy, so it is the
part worth serving.

FORMAT (little-endian, matching Net's readers):
    magic "AZDH", int32 version=1, int32 hidden, int32 width
    W1[width][hidden], b1[width], W2[width][width], b2[width], W3[width], b3
applied as  g(h) = W3 . relu(W2 . relu(W1 . h + b1) + b2) + b3,  ADDED to the tanh'd value.

*** ONLY THE --no-pre HEAD IS EXPORTABLE, AND THAT IS NOT A LIMITATION. *** The trained head takes
[h_pre, h_post, h_post - h_pre]; with the pre-combat state dropped the first layer collapses to
(W1_post + W1_diff) . h, a plain hidden->width matrix, which is what this writes. The ablation found
the pre-combat context worth nothing, so the servable head is also the one we would pick on the
numbers.

    .venv\\Scripts\\python.exe tools\\export_delta_head.py --model checkpoints\\value\\delta_g027.pt \\
        --out checkpoints\\value\\delta_g027.delta.bin
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="the .pt written by train_delta_rank --out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    sd = ck["delta_head"]
    hidden, width = int(ck["hidden"]), int(ck["width"])

    w1 = sd["net.0.weight"].numpy()            # (width, 3*hidden)
    b1 = sd["net.0.bias"].numpy()
    w2 = sd["net.2.weight"].numpy()
    b2 = sd["net.2.bias"].numpy()
    w3 = sd["net.4.weight"].numpy().reshape(-1)
    b3 = float(sd["net.4.bias"].numpy().reshape(-1)[0])
    assert w1.shape == (width, 3 * hidden), w1.shape
    # [0, h, h]: the pre-combat block contributes nothing, and the other two both see h.
    w1_eff = (w1[:, hidden:2 * hidden] + w1[:, 2 * hidden:3 * hidden]).astype(np.float32)

    with a.out.open("wb") as f:
        f.write(b"AZDH")
        f.write(struct.pack("<iii", 1, hidden, width))
        for arr in (w1_eff, b1.astype(np.float32), w2.astype(np.float32), b2.astype(np.float32),
                    w3.astype(np.float32)):
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        f.write(struct.pack("<f", b3))
    n = w1_eff.size + b1.size + w2.size + b2.size + w3.size + 1
    print(f"wrote {a.out}  hidden {hidden} width {width}  {n:,} floats  {a.out.stat().st_size / 1e6:.2f} MB")

    # A fixed probe the Java side must reproduce: hand-written inference is where layouts go wrong, and
    # a mismatch here is silent in play (a slightly different ranker, not a crash).
    rng = np.random.default_rng(0)
    h = rng.standard_normal(hidden).astype(np.float32)
    x = np.maximum(w1_eff @ h + b1, 0)
    x = np.maximum(w2 @ x + b2, 0)
    want = float(w3 @ x + b3)
    # Write the probe so the JAVA side can be checked against THIS number rather than against a value
    # someone retypes: <out>.probe holds the hidden vector and the expected g(h).
    probe = a.out.with_suffix(a.out.suffix + ".probe")
    with probe.open("wb") as f:
        f.write(struct.pack("<i", hidden))
        f.write(np.ascontiguousarray(h, dtype="<f4").tobytes())
        f.write(struct.pack("<f", want))
    print(f"PARITY PROBE  seed-0 hidden -> g(h) = {want:.6f}   (written to {probe.name})")


if __name__ == "__main__":
    main()
