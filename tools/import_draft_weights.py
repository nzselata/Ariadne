"""What trainable checkpoint is an exported drafter or builder .bin? The inverse of export_draft_weights /
export_builder_weights.

Both blobs carry every tensor of the net's state_dict, by name, in float32 (AZD2: DraftNet; AZB1: DeckBuilderNet), so
the trainable net is exactly recoverable from them. This exists for the case where a stack's .pt checkpoints are gone
and only its Java exports survive (a deployed agent bundle): the imported .pt is then re-exported and must reproduce the
original blob BYTE FOR BYTE (--verify), which proves the import lost nothing and that today's code builds the same net
from it. A mismatch means a module was added or changed since the export, and is reported tensor by tensor.

What the blob does not carry is taken from its context, never guessed silently:
  card_matrix   the signature of the matrix the net reads (--matrix: its AZM1 header);
  role          builder_{land,spell,mana} from the file name (--role overrides);
  land net      land_log_sigma / land_offset come from the blob's land.* tensors; land_offset_frozen is True when the
                offset is 0 (tools/fold_land_offset folds it into the bias and freezes it at 0).

    .venv/Scripts/python.exe -m tools.import_draft_weights --bin <agent>/drafter.bin --out <dir>/drafter.pt \
        --matrix <agent>/draft_matrix.bin --verify
"""
from __future__ import annotations

import argparse
import filecmp
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# constants Java reads from the blob but the trainer writes from code (export_builder_weights): not state
BUILDER_DERIVED = ("land_input.scale", "land_head.min")


class Reader:
    def __init__(self, b: bytes):
        self.b, self.o = b, 0

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.b, self.o)[0]
        self.o += 4
        return v

    def s(self) -> str:
        n = self.i32()
        v = self.b[self.o:self.o + n].decode("utf-8")
        self.o += n
        return v

    def tensor(self) -> tuple[str, torch.Tensor]:
        name = self.s()
        dims = [self.i32() for _ in range(self.i32())]
        n = int(np.prod(dims)) if dims else 1
        a = np.frombuffer(self.b, dtype="<f4", count=n, offset=self.o).copy()
        self.o += 4 * n
        return name, torch.from_numpy(a).reshape(dims)


def matrix_signature(path: Path) -> str:
    h = path.read_bytes()[:4 + 4 + 256]
    if h[:4] != b"AZM1":
        raise SystemExit(f"{path}: not an AZM1 card matrix")
    n = struct.unpack("<i", h[4:8])[0]
    return h[8:8 + n].decode("utf-8")


def read_blob(path: Path):
    """(kind, header ints, state_dict, extras) of an AZD2 / AZB1 blob."""
    r = Reader(path.read_bytes())
    magic = r.b[:4]
    r.o = 4
    _sig = r.s()
    if magic == b"AZD2":
        head = dict(zip(("d_model", "static_dim", "ctx_dim", "n_heads", "n_layers", "max_seq"),
                        [r.i32() for _ in range(6)]))
        kind = "drafter"
    elif magic == b"AZB1":
        head = dict(zip(("d_model", "static_dim", "ctx_dim", "n_heads", "sb_ctx"), [r.i32() for _ in range(5)]))
        kind = "builder"
    else:
        raise SystemExit(f"{path}: magic {magic!r} is neither AZD2 (drafter) nor AZB1 (builder)")
    sd, extras = {}, {}
    for _ in range(r.i32()):
        name, t = r.tensor()
        if kind == "builder" and (name.startswith("land.") or name in BUILDER_DERIVED):
            extras[name] = t
        else:
            sd[name] = t
    return kind, head, sd, extras


def parity_cases(path: Path) -> dict:
    """case name -> {tensor name: tensor} of a blob's embedded parity cases ("in.*" recorded inputs, "out.*" torch's
    outputs on them)."""
    r = Reader(path.read_bytes())
    r.o = 4
    r.s()
    for _ in range(6 if r.b[:4] == b"AZD2" else 5):
        r.i32()
    for _ in range(r.i32()):
        r.tensor()
    out = {}
    for _ in range(r.i32()):
        name = r.s()
        out[name] = dict(r.tensor() for _ in range(r.i32()))
    return out


def restore_dtypes(sd: dict, kind: str, head: dict) -> dict:
    """The blob is float32 throughout; buffers the net keeps as integers or bools take their own dtype back, read from a
    freshly built net of the same shape, so a reload matches the original state_dict exactly."""
    if kind == "drafter":
        from mtg_deckbuild.draft_net import DraftNet
        ref = DraftNet(static_dim=head["static_dim"], d_model=head["d_model"]).state_dict()
    else:
        from mtg_deckbuild.net import DeckBuilderNet
        from tools.export_builder_weights import (has_board, has_field, has_land_head, has_land_input,
                                                  has_mana_feat, has_sb_wwd)
        ref = DeckBuilderNet(static_dim=head["static_dim"], d_model=head["d_model"], use_meta=False,
                             board=has_board(sd), sb_wwd=has_sb_wwd(sd), land_input=has_land_input(sd),
                             land_head=has_land_head(sd), field=has_field(sd), mana_feat=has_mana_feat(sd)).state_dict()
    out = {}
    for k, v in sd.items():
        want = ref[k].dtype if k in ref else torch.float32
        out[k] = v.to(want) if want != torch.float32 else v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, required=True, help="the card matrix the net reads (its signature is stamped)")
    ap.add_argument("--role", choices=("land", "spell"), default=None,
                    help="builder role; default from the file name builder_<role>")
    ap.add_argument("--verify", action="store_true",
                    help="re-export the imported .pt and require the original blob byte for byte")
    a = ap.parse_args()

    kind, head, sd, extras = read_blob(a.bin)
    sd = restore_dtypes(sd, kind, head)
    ck = {"model_state_dict": sd, "static_dim": head["static_dim"], "d_model": head["d_model"],
          "card_matrix": matrix_signature(a.matrix), "imported_from": str(a.bin)}
    if kind == "builder":
        role = a.role or next((r for r in ("land", "spell") if f"builder_{r}" in a.bin.name), None)
        if role is None:
            raise SystemExit(f"{a.bin.name}: no builder_<role> in the name; pass --role")
        ck["role"] = role
        if "land.log_sigma" in extras:
            ck["land_log_sigma"] = float(extras["land.log_sigma"].reshape(-1)[0])
            ck["land_offset"] = float(extras.get("land.offset", torch.zeros(1)).reshape(-1)[0])
            ck["land_offset_frozen"] = ck["land_offset"] == 0.0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"{a.bin} -> {a.out}: {kind}, {len(sd)} tensors, static_dim {head['static_dim']}, d_model {head['d_model']}"
          + (f", role {ck['role']}" if kind == "builder" else ""), flush=True)
    if not a.verify:
        return
    tool = "tools.export_draft_weights" if kind == "drafter" else "tools.export_builder_weights"
    with tempfile.TemporaryDirectory() as td:
        re_bin = Path(td) / a.bin.name
        p = subprocess.run([sys.executable, "-m", tool, "--model", str(a.out), "--out", str(re_bin)],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"re-export failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        if filecmp.cmp(a.bin, re_bin, shallow=False):
            print(f"VERIFIED: re-export of {a.out.name} reproduces {a.bin.name} byte for byte", flush=True)
            return
        k2, h2, sd2, ex2 = read_blob(re_bin)
        _, _, sd1, ex1 = read_blob(a.bin)
        differ = [k for k in sd1 if k in sd2 and (sd1[k].shape != sd2[k].shape or not torch.equal(sd1[k], sd2[k]))]
        only_old = [k for k in sd1 if k not in sd2]
        only_new = [k for k in sd2 if k not in sd1]
        # *** A MODULE ADDED SINCE THE EXPORT IS ACCEPTED ONLY IF THE FUNCTION IS UNCHANGED. *** Today's net may carry a
        # module the blob predates (the residual pick scorer, off until switched on). Every tensor the blob has must
        # match, and the parity cases -- torch's outputs on the recorded inputs -- must agree exactly: that is the
        # net's function, not its parameter list.
        c1, c2 = parity_cases(a.bin), parity_cases(re_bin)
        same_in = all(torch.equal(t, c2[cn][k]) for cn in c1 for k, t in c1[cn].items() if k.startswith("in."))
        worst = max((float((t - c2[cn][k]).abs().max()) for cn in c1 for k, t in c1[cn].items()
                     if k.startswith("out.")), default=float("inf"))
        if not differ and not only_old and same_in and worst == 0.0 and h2 == head:
            print(f"VERIFIED (same function): every exported tensor matches; {len(only_new)} tensors added since the "
                  f"export ({', '.join(only_new)}) leave the parity outputs identical", flush=True)
            return
        print(f"MISMATCH: header {head} vs {h2}; {len(differ)} tensors differ {differ[:20]}; missing from the "
              f"re-export {only_old}; added {only_new}; parity inputs identical {same_in}; max |out diff| {worst:.3g}; "
              f"extras {sorted(ex1)} vs {sorted(ex2)}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
