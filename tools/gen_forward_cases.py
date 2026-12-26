"""Does the Java forward pass compute the same function as PyTorch?

Writes inputs AND the PyTorch outputs for a set of encoded
states; `forge.azbridge.NetParity` reads the file, runs the Java net on the same inputs and compares.

*** THE CASES ARE CONSTRUCTED, NOT SAMPLED, AND THAT IS THE POINT. ***
Real M19 positions exercise only part of the card features and never produce an empty zone, an aliased
edge, or a player-target candidate -- the paths where a second implementation of arithmetic
silently disagrees. Random dense inputs would miss them too. So the cases below deliberately
include:

  * a state with EVERY zone empty      -- softmax over all -inf, where PyTorch returns nan and
                                          nan_to_num zeroes it; a Java version that skips the guard
                                          returns nan and poisons the trunk
  * a zone holding exactly ONE card    -- attention weight is 1.0, so a broken mask still looks sane
  * a FULL zone                        -- the pooling tail
  * OUT-OF-RANGE edges                 -- must be dropped, never clamped into a neighbouring zone's
                                          slot 0, which would deliver a real message from the wrong
                                          card and pass every shape check
  * edges sharing a DESTINATION        -- the mean-over-neighbours path
  * candidates with is_player set      -- substitutes self_target_embed / opponent_target_embed for
                                          the card row, and gets the ownership flag the right way
                                          round; this exact kind of flag was inverted once and
                                          raised nothing

FORMAT (little-endian, as AZW1/AZM1):

    magic "AZC1", layout_hash, matrix_sig, n_cases,
    dims: numZones maxCards numLib maxLib cardFeat scalarDim cardDim hidden candFeatDim,
    per case: zone_idx, zone_feat, lib_idx, lib_feat, scalars, edges, candidates,
              then the PyTorch outputs: hidden, value, candidate logits,
              then the trunk INPUT (its width, then the floats): the pooled zone and library blocks and the scalars.
              The hidden state is a poor witness for pooling -- the library blocks barely move it in a random net, so
              a library pool computed wrong passes a hidden-state comparison -- and the trunk input shows them directly.

    .venv\\Scripts\\python.exe -m tools.gen_forward_cases
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.encoding import (CARD_FEAT_DIM, MAX_CARDS,  # noqa: E402
                             MAX_LIB_CARDS, NUM_LIB_ZONES, NUM_ZONES, SCALAR_DIM)
from mtg_az.candidate_layout import cand_feat_dim  # noqa: E402
from mtg_az.layout import LAYOUT_HASH  # noqa: E402
from tools.export_weights import build_random, matrix_dim  # noqa: E402

MAGIC = b"AZC1"
N_CAND = 12


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def load_matrix(path: Path) -> tuple[np.ndarray, str]:
    with open(path, "rb") as fh:
        assert fh.read(4) == b"AZM1"
        sig = fh.read(struct.unpack("<i", fh.read(4))[0]).decode()
        fh.seek(struct.unpack("<i", fh.read(4))[0], 1)          # skip digest
        rows, dim = struct.unpack("<ii", fh.read(8))
        arr = np.frombuffer(fh.read(rows * dim * 4), dtype="<f4").reshape(rows, dim)
    return np.ascontiguousarray(arr), sig


class Case:
    """One encoded state plus its candidate list, as plain numpy."""

    def __init__(self, rng: np.random.Generator, rows: int, cfeat: int, *, fill: str,
                 edges: str, cand: str):
        z, c = NUM_ZONES, MAX_CARDS
        self.zone_idx = np.full(z * c, rows - 1, dtype=np.int32)      # pad row = empty
        self.zone_feat = np.zeros(z * c * cfeat, dtype=np.float32)
        self.lib_idx = np.full(NUM_LIB_ZONES * MAX_LIB_CARDS, rows - 1, dtype=np.int32)
        self.lib_feat = np.zeros(NUM_LIB_ZONES * MAX_LIB_CARDS * cfeat, dtype=np.float32)

        def place(idx_arr, feat_arr, slot, n_slots_feat=cfeat):
            idx_arr[slot] = int(rng.integers(0, rows - 1))
            feat_arr[slot * n_slots_feat:(slot + 1) * n_slots_feat] = \
                rng.normal(0, 1, n_slots_feat).astype(np.float32)

        if fill == "empty":
            pass                                                   # every slot stays padded
        elif fill == "single":
            for zi in range(z):
                place(self.zone_idx, self.zone_feat, zi * c)       # exactly one card per zone
            place(self.lib_idx, self.lib_feat, 0)
        elif fill == "full":
            for slot in range(z * c):
                place(self.zone_idx, self.zone_feat, slot)
            for slot in range(NUM_LIB_ZONES * MAX_LIB_CARDS):
                place(self.lib_idx, self.lib_feat, slot)
        else:                                                      # "mixed": realistic sparsity
            for zi in range(z):
                for ci in range(int(rng.integers(0, 8))):
                    place(self.zone_idx, self.zone_feat, zi * c + ci)
            for zi in range(NUM_LIB_ZONES):
                for ci in range(int(rng.integers(0, 40))):
                    place(self.lib_idx, self.lib_feat, zi * MAX_LIB_CARDS + ci)

        rows_e: list[list[int]] = []
        if edges == "some":
            rows_e = [[0, 0, 1, 0, 1], [0, 0, 2, 1, 2], [3, 2, 0, 0, 0]]   # two share a dst
        elif edges == "outofrange":
            # Must be DROPPED. A clamp would alias slot 99 into the next zone's slot 0.
            rows_e = [[0, 0, 1, 0, 1], [0, 99, 2, 0, 1], [99, 0, 1, 1, 1], [0, 1, 1, 99, 3]]
        self.edges = np.array(rows_e, dtype=np.int32).reshape(-1, 5)

        self.cp_idx = rng.integers(0, rows - 1, N_CAND).astype(np.int32)
        self.cp_feat = rng.normal(0, 1, (N_CAND, cfeat)).astype(np.float32)
        self.cs_idx = rng.integers(0, rows - 1, N_CAND).astype(np.int32)
        self.cs_feat = rng.normal(0, 1, (N_CAND, cfeat)).astype(np.float32)
        if cand == "players":
            # Every combination of the two flags, so an inverted `owned` cannot pass.
            self.is_player = np.array([1, 1, 0, 0] * (N_CAND // 4), dtype=np.int32)
            self.owned = np.array([1, 0, 1, 0] * (N_CAND // 4), dtype=np.int32)
        else:
            self.is_player = np.zeros(N_CAND, dtype=np.int32)
            self.owned = np.zeros(N_CAND, dtype=np.int32)
        # TARGET SLOTS (PolicyValueNet.target_slot): each card target's flat zone slot, -1 for a player / no slot.
        # Slot 0 receives TWO edges and slot 62 (zone 3, slot 2) one in the "some" edge set, so the target vector's
        # message-passing half is exercised, not only its projection; the rest are spread over the grid, -1 included.
        tpick = [0, z * c // 2 + 3, 3 * c + 2, -1, 1, 5 * c + 7]
        self.cs_tslot = np.array([tpick[k % len(tpick)] for k in range(N_CAND)], dtype=np.int32)
        self.cs_tslot[self.is_player == 1] = -1
        self.scalars = rng.normal(0, 1, SCALAR_DIM).astype(np.float32)

        # ACTION FEATURES, shaped like the real thing rather than dense noise: the block is one
        # ApiType one-hot, one zone one-hot, one option-type one-hot and a handful of small cost
        # numbers, so almost all of it is zero. Dense random values would exercise arithmetic the net
        # never sees and would hide a bug in how the sparse case is handled.
        cfd = cand_feat_dim()
        self.cand_feat = np.zeros((N_CAND, cfd), dtype=np.float32)
        if cand != "no_action_features":
            for k in range(N_CAND):
                for slot in rng.choice(cfd, size=3, replace=False):
                    self.cand_feat[k, int(slot)] = 1.0
                for slot in rng.choice(cfd, size=4, replace=False):
                    self.cand_feat[k, int(slot)] = float(rng.integers(1, 5)) / 5.0


def run_torch(net, matrix: torch.Tensor, case: Case, cfeat: int, cdim: int):
    z, c = NUM_ZONES, MAX_CARDS
    cin = cdim + cfeat

    def build(idx, feat, zones_n, slots_n):
        emb = matrix[torch.from_numpy(idx.astype(np.int64))]              # (slots, cdim)
        ft = torch.from_numpy(feat).reshape(zones_n * slots_n, cfeat)
        return torch.cat([emb, ft], dim=-1).reshape(1, zones_n, slots_n, cin)

    zones = build(case.zone_idx, case.zone_feat, z, c)
    libs = build(case.lib_idx, case.lib_feat, NUM_LIB_ZONES, MAX_LIB_CARDS)
    scal = torch.from_numpy(case.scalars).reshape(1, -1)
    edges = torch.from_numpy(case.edges.astype(np.int64)).reshape(1, -1, 5) \
        if case.edges.size else torch.zeros(1, 0, 5, dtype=torch.long)

    cap = {}
    hook = net.trunk[0].register_forward_hook(lambda m, i, o: cap.__setitem__("x", i[0][0].detach().clone()))
    with torch.no_grad():
        hidden, per_card, _ = net.encode_state(zones, scal, lib_zones=libs, card_edges=edges, return_cards=True)
    hook.remove()
    with torch.no_grad():
        tvec = net.target_slot_vectors(per_card, torch.from_numpy(case.cs_tslot.astype(np.int64)).reshape(1, -1)) \
            if net.target_slot_proj is not None else None
        value = net.value_head(hidden).squeeze(-1)
        cand = net.score_candidates(
            hidden, matrix,
            torch.from_numpy(case.cp_idx.astype(np.int64)).reshape(1, -1),
            torch.from_numpy(case.cp_feat).reshape(1, N_CAND, cfeat),
            torch.from_numpy(case.cs_idx.astype(np.int64)).reshape(1, -1),
            torch.from_numpy(case.is_player.astype(np.float32)).reshape(1, -1),
            torch.from_numpy(case.owned.astype(np.float32)).reshape(1, -1),
            torch.from_numpy(case.cs_feat).reshape(1, N_CAND, cfeat),
            torch.ones(1, N_CAND, dtype=torch.bool),
            cand_feat=torch.from_numpy(case.cand_feat).reshape(1, N_CAND, -1),
            target_vec=tvec,
        )
    return (hidden[0].numpy(), float(value[0]), cand[0].numpy(), cap["x"].numpy())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card-matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "forward_cases.bin")
    ap.add_argument("--seed", type=int, default=0, help="the net seed; must match --seed on export")
    ap.add_argument("--hidden-dim", type=int, default=1024,
                    help="must match the --hidden-dim used to export the weights being checked")
    ap.add_argument("--trunk-depth", type=int, default=3,
                    help="TEST BOTH 2 AND 3. Net.java once hardcoded trunk.0 and trunk.2, so a "
                         "fixture at a single depth cannot show that the trunk loop generalises -- "
                         "which is the bug class this file exists to catch")
    ap.add_argument("--zero-lib-features", action="store_true",
                    help="library slots carry no features, as the encoder writes them: the GPU forward (GpuNetJ) "
                         "assumes it and refuses anything else. Off by default so the CPU path's library features "
                         "are exercised.")
    args = ap.parse_args()

    arr, sig = load_matrix(args.card_matrix)
    cdim = matrix_dim(args.card_matrix)
    matrix = torch.from_numpy(arr)
    net = build_random(args.seed, cdim, args.hidden_dim, args.trunk_depth).eval()

    specs = [
        ("empty-zones", dict(fill="empty", edges="none", cand="cards")),
        ("single-card", dict(fill="single", edges="none", cand="cards")),
        ("full-zones", dict(fill="full", edges="none", cand="cards")),
        ("mixed-no-edges", dict(fill="mixed", edges="none", cand="cards")),
        ("mixed-edges", dict(fill="mixed", edges="some", cand="cards")),
        ("edges-out-of-range", dict(fill="full", edges="outofrange", cand="cards")),
        ("player-targets", dict(fill="mixed", edges="some", cand="players")),
        ("full-edges-players", dict(fill="full", edges="some", cand="players")),
        ("no-action-features", dict(fill="mixed", edges="none",
                                    cand="no_action_features")),
    ]

    body = bytearray()
    hidden_dim = None
    for i, (name, kw) in enumerate(specs):
        rng = np.random.default_rng(1000 + i)
        case = Case(rng, arr.shape[0], CARD_FEAT_DIM, **kw)
        if args.zero_lib_features:
            case.lib_feat[:] = 0
        hid, val, cand, x = run_torch(net, matrix, case, CARD_FEAT_DIM, cdim)
        hidden_dim = hid.shape[0]
        body += _pstr(name)
        body += case.zone_idx.astype("<i4").tobytes()
        body += case.zone_feat.astype("<f4").tobytes()
        body += case.lib_idx.astype("<i4").tobytes()
        body += case.lib_feat.astype("<f4").tobytes()
        body += case.scalars.astype("<f4").tobytes()
        body += struct.pack("<i", case.edges.shape[0])
        body += case.edges.astype("<i4").tobytes()
        body += struct.pack("<i", N_CAND)
        body += case.cp_idx.astype("<i4").tobytes()
        body += case.cp_feat.astype("<f4").tobytes()
        body += case.cs_idx.astype("<i4").tobytes()
        body += case.cs_feat.astype("<f4").tobytes()
        body += case.is_player.astype("<i4").tobytes()
        body += case.owned.astype("<i4").tobytes()
        body += case.cs_tslot.astype("<i4").tobytes()
        body += case.cand_feat.astype("<f4").tobytes()
        body += hid.astype("<f4").tobytes()
        body += struct.pack("<f", val)
        body += cand.astype("<f4").tobytes()
        body += struct.pack("<i", x.shape[0])
        body += x.astype("<f4").tobytes()
        print(f"  {name:20s} hidden|{np.abs(hid).mean():.4f}  value {val:+.4f}  "
              f"cand [{cand.min():+.3f}, {cand.max():+.3f}]")

    head = bytearray(MAGIC)
    head += _pstr(LAYOUT_HASH)
    head += _pstr(sig)
    head += struct.pack("<i", len(specs))
    head += struct.pack("<9i", NUM_ZONES, MAX_CARDS, NUM_LIB_ZONES, MAX_LIB_CARDS, CARD_FEAT_DIM,
                        SCALAR_DIM, cdim, hidden_dim, cand_feat_dim())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bytes(head + body))
    print(f"wrote {args.out}  {len(specs)} cases "
          f"({args.out.stat().st_size / 1e6:.1f} MB)  layout {LAYOUT_HASH}  matrix {sig}")


if __name__ == "__main__":
    main()
