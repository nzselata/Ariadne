"""Export a PolicyValueNet to the flat binary the Java actor loads.

The Java forward pass needs the trained parameters, and it
has no PyTorch, no pickle and no JSON parser -- so this writes a self-describing binary that a
BufferedInputStream can walk without a library.

*** THE FILE CARRIES WHAT IT DEPENDS ON, AND JAVA REFUSES A MISMATCH. ***
Weights are meaningless against a different encoder: they address feature slots BY POSITION, so a
layout whose slots moved repoints every one of them with no error, correct shapes and plausible
outputs. The header therefore carries `layout_hash` and the
card-matrix signature, and both are checked at load -- the same contract `net_io` enforces on the
Python side.

FORMAT (little-endian, the JVM reads big-endian by default so the Java loader byte-swaps
explicitly rather than hoping):

    magic   "AZW1"                     4 bytes
    layout_hash                        len-prefixed UTF-8
    matrix_sig                         len-prefixed UTF-8   (identity of the card embedding matrix)
    n_tensors                          int32
    per tensor:
        name                           len-prefixed UTF-8
        ndim                           int32
        dims                           ndim * int32
        data                           prod(dims) * float32

Every tensor is float32 regardless of how it was stored: the net trains in f32, and a Java loader
that has to branch on dtype is a second place for the two sides to disagree.

    # a seeded RANDOM net -- what the parity check wants, since it verifies ARITHMETIC not skill
    .venv\\Scripts\\python.exe -m tools.export_weights --random --seed 0 --out data/az/weights.bin

    # a trained checkpoint
    .venv\\Scripts\\python.exe -m tools.export_weights --model data/az/some.pt --out data/az/weights.bin
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.encoding import (CARD_FEAT_DIM, MAX_ACTIONS, MAX_CARDS,  # noqa: E402
                             MAX_LIB_CARDS, NUM_LIB_ZONES, NUM_ZONES, SCALAR_DIM)
from mtg_az.candidate_layout import cand_feat_dim  # noqa: E402
from mtg_az.layout import LAYOUT_HASH  # noqa: E402
from mtg_az.network import PolicyValueNet  # noqa: E402

MAGIC = b"AZW1"


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def write_weights(net: torch.nn.Module, out: Path, matrix_sig: str) -> tuple[int, int]:
    """Write every parameter and buffer. Returns (n_tensors, n_floats)."""
    named = list(net.state_dict().items())
    body = bytearray()
    total = 0
    for name, t in named:
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy())
        body += _pstr(name)
        body += struct.pack("<i", arr.ndim)
        for d in arr.shape:
            body += struct.pack("<i", int(d))
        body += arr.astype("<f4").tobytes()
        total += arr.size
    head = bytearray(MAGIC)
    head += _pstr(LAYOUT_HASH)
    head += _pstr(matrix_sig)
    head += struct.pack("<i", len(named))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(head + body))
    return len(named), total


def manifest(net: torch.nn.Module) -> str:
    """A stable digest of NAMES, SHAPES and VALUES, for the Java loader to be checked against.

    Shapes alone would pass a loader that read the right dimensions and the wrong bytes -- which is
    the only interesting way this can fail.
    """
    h = hashlib.sha256()
    for name, t in net.state_dict().items():
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy()).astype("<f4")
        h.update(name.encode())
        # Dims as little-endian int32, NOT str(shape). Python renders a 1-D shape as "(512,)" and
        # a hand-written Java equivalent produced "(512, )" -- a pure formatting difference that
        # reported itself as a data mismatch. Cross-language hashes must not go through either
        # language's repr; the layout spec avoids the same trap by being line-based.
        h.update(np.asarray(arr.shape, dtype="<i4").tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def matrix_dim(card_matrix: Path) -> int:
    """The row width of the exported card matrix -- i.e. the net's `card_dim`.

    *** NEVER HARDCODE THIS. *** It was written as a literal 256 here while every real caller in
    the repo passes `embedder.dim`, which is 305: the embedding rows carry the structured block
    appended at load. A net built at 256 loads, exports and passes a manifest check perfectly well,
    and then cannot gather a single row of the matrix it is supposed to address. Reading the width
    from the matrix itself makes the two impossible to disagree.
    """
    with open(card_matrix, "rb") as fh:
        if fh.read(4) != b"AZM1":
            raise SystemExit(f"{card_matrix} is not an AZM1 card matrix")
        for _ in range(2):                                   # skip matrix_sig, digest
            fh.seek(struct.unpack("<i", fh.read(4))[0], 1)
        _rows, dim = struct.unpack("<ii", fh.read(8))
    return int(dim)


def build_random(seed: int, card_dim: int, hidden_dim: int = 1024,
                 trunk_depth: int = 3) -> PolicyValueNet:
    """A seeded, randomly initialised net at the CURRENT layout.

    This is what the forward-pass parity check should use. It verifies ARITHMETIC, not skill, and a
    random net exercises every path without needing a trained checkpoint -- which matters now
    because every existing checkpoint predates the current layout and is (correctly) refused.
    """
    torch.manual_seed(seed)
    _net = PolicyValueNet(
        # SIZE IS A PARAMETER. Pinning hidden_dim here while trunk_depth falls through to the class
        # default makes the parity fixtures exercise a shape nothing trained -- a net that exists
        # nowhere once the defaults move.
        card_dim=card_dim, max_cards_per_zone=MAX_CARDS, hidden_dim=hidden_dim,
        trunk_depth=trunk_depth, max_actions=MAX_ACTIONS,
        num_zones=NUM_ZONES, scalar_dim=SCALAR_DIM, card_feat_dim=CARD_FEAT_DIM,
        num_lib_zones=NUM_LIB_ZONES, pool_mode="attn", card_edges=True,
        # Width read from JAVA'S spec, never hardcoded -- see mtg_az/candidate_layout.py.
        cand_feat_dim=cand_feat_dim(),
        target_slot=True,
        lib_context=True,
    )
    # *** ZERO-INIT PARAMETERS MUST BE PERTURBED, OR THE FIXTURE TESTS NOTHING. ***
    # query_ctx and edge_proj are deliberately zero at init so a warm-started net computes exactly
    # what it computed before. That also means a parity fixture built from a fresh net multiplies
    # them by zero and passes whatever the Java side does with them -- the guard-that-scans-nothing
    # failure this repo has already paid for twice today. A random fixture is supposed to exercise
    # EVERY path, so fill them here. Both export_weights and gen_forward_cases go through this
    # function, so the two sides stay identical by construction.
    with torch.no_grad():
        for mod_name in ("query_ctx", "edge_proj", "edge_rel_embed", "target_slot_proj", "lib_ctx"):
            m = getattr(_net, mod_name, None)
            if m is not None and hasattr(m, "weight"):
                m.weight.normal_(0.0, 0.02)
        # *** lib_ctx AT A SCALE THE PARITY CHECK CAN SEE. *** At 0.02 its offsets move the library attention, and so
        # the trunk input, by less than the float drift between the two implementations: a Java side that ignored it
        # entirely would pass. At 3.0 the library attention is sharp and the offsets decide it, by a margin over the
        # drift even when the library slots carry no features (the GPU check), where library cards differ least.
        if getattr(_net, "lib_ctx", None) is not None:
            _net.lib_ctx.weight.normal_(0.0, 3.0)
    return _net


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, help="checkpoint to export")
    ap.add_argument("--random", action="store_true", help="export a seeded random net instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden-dim", type=int, default=1024,
                    help="--random only; must match tools/gen_forward_cases.py")
    ap.add_argument("--trunk-depth", type=int, default=3, help="--random only")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "weights.bin")
    ap.add_argument("--card-matrix", type=Path,
                    default=ROOT / "data" / "az" / "card_matrix.bin",
                    help="the exported card matrix; its row width IS the net's card_dim")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt",
                    help="read the matrix signature from this file's header, so the exported "
                         "weights and the card index agree about which matrix they address")
    args = ap.parse_args()

    if not args.model and not args.random:
        raise SystemExit("pass --model or --random")

    sig = ""
    if args.card_index.exists():
        for line in args.card_index.read_text(encoding="utf-8").split("\n"):
            if line.startswith("# matrix "):
                sig = line.split(" ", 2)[2].strip()
                break

    cdim = matrix_dim(args.card_matrix)
    if args.random:
        net = build_random(args.seed, cdim, args.hidden_dim, args.trunk_depth)
        src = f"random(seed={args.seed}, card_dim={cdim})"
    else:
        from mtg_az.net_io import build_net_from_payload, load_payload
        payload = load_payload(args.model, "cpu")     # refuses a stale layout_hash
        net = build_net_from_payload(payload, card_dim=cdim, device="cpu")
        net.load_state_dict(payload["model_state_dict"], strict=False)
        src = str(args.model)
    net.eval()

    n, floats = write_weights(net, args.out, sig)
    print(f"wrote {args.out}  ({n} tensors, {floats:,} floats, "
          f"{args.out.stat().st_size / 1e6:.1f} MB) from {src}")
    print(f"layout_hash {LAYOUT_HASH}   matrix {sig or '(unknown)'}")
    print(f"manifest {manifest(net)}")
    if not sig:
        print("WARNING: no matrix signature -- the weights cannot be checked against the card "
              "index, so a mismatched embedding matrix would go unnoticed.")


if __name__ == "__main__":
    main()
