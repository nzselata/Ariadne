"""Export DraftNet / DeckBuilderNet for the Java actor, plus an end-to-end parity case.

*** WHY THE WEIGHTS AND THE PARITY CASE ARE ONE FILE. ***
The Java net is a second implementation of a Python model whose trainer stays in Python. This
project has already paid for that configuration once -- a JVM encoder drifted from its twin and
every in-JVM evaluation quietly became a different function from the trained net. Shipping the
weights WITH a recorded input and torch's own output for it means the loader can prove, at load,
that it computes the same function. A weights file that cannot be checked is the failure mode.

*** AND EVERY DEGENERATE SHAPE, WHICH ONE CASE CANNOT COVER. ***
A single mid-draft case leaves the boundary shapes untested, and one of them was a live bug: at
P1P1 a seat owns nothing, so `deck_valid = deck_counts > 0` is ALL FALSE, and torch's SetPool
returns `norm.bias` for an empty set (it zero-fills the pooled vector and applies the LayerNorm
AFTER). Java returned zeros. Every seat's first pick was therefore computed differently, and the
mid-draft case could never have seen it. Cases are plural for that reason.

*** EVERY CONDITIONING INPUT IS EXPORTED AND EXERCISED. ***
skill_proj, event_proj, pos_proj, rank_proj, seen_proj, recency_proj, seq_proj, syn_proj and rank_film are
zero-init ADDITIVE (or FiLM) modules: absent, they are a near no-op on an untrained net and heavily
load-bearing on a trained one, and their omission once manufactured a fictitious "generalisation
collapse" plus a string of wrong conclusions. So the parity case supplies ALL of them with non-zero values -- a case
built with them at their defaults would pass against a Java net that ignored every one.
The residual pick scorer (pick_proj / pick_mlp, zero last layer) is the same hazard, so the random
parity net has it switched on (`pick_on`) and randomised; a trained net carries its own `pick_on`.

FORMAT (little-endian):
    magic "AZD1"
    len-prefixed UTF-8 signature   (refused by the loader on mismatch, like layout_hash)
    int32 d_model, static_dim, ctx_dim, n_heads, n_layers, max_seq
    int32 nTensors, then per tensor: len-prefixed name, int32 ndim, dims..., float32 data
    int32 nCases, then per case: len-prefixed name, int32 nTensors, then tensors ("in.*"/"out.*")
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.draft_net import (DraftNet, MAX_SEQ, POS_FEATS,   # noqa: E402
                                     RANK_FEATS, SKILL_FEATS)

MAGIC = b"AZD2"      # AZD1 carried ONE parity case; see build_cases


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def _tensor(name: str, t: torch.Tensor) -> bytes:
    a = t.detach().float().contiguous()
    out = _pstr(name) + struct.pack("<i", a.dim())
    for d in a.shape:
        out += struct.pack("<i", int(d))
    return out + a.view(-1).numpy().astype("<f4").tobytes()


def build_case(net: DraftNet, static_dim: int, d_model: int, seed: int = 0,
               P: int = 15, D: int = 12, U: int = 40, S: int = 9,
               empty_seen: bool = False, empty_deck: bool = False, synergy: bool = True, castability: bool = True):
    """One decision with EVERY optional input supplied and non-zero.

    *** AN EMPTY POOL IS AN ALL-FALSE MASK, NOT A ZERO-LENGTH AXIS. ***
    `deck_valid = deck_counts > 0`, so a seat that owns nothing still passes D universe slots and
    masks all of them. A zero-length axis is not merely a different spelling -- torch's SetPool
    indexes `key_padding[empty, 0]` and raises on it, so the trainer never produces one. Getting
    this wrong the first time turned a real parity bug into an IndexError in the exporter.
    """
    torch.manual_seed(seed)
    g = {}
    g["deck_static"] = torch.randn(1, D, static_dim)   # D=0 gives a legitimate empty axis
    g["deck_counts"] = (torch.zeros(1, D) if empty_deck
                        else torch.randint(0, 3, (1, D)).float())
    if not empty_deck and D > 0:
        g["deck_counts"].clamp_(min=1.0)          # a non-empty case must actually be non-empty
    g["deck_limits"] = torch.full((1, D), 4.0)
    g["deck_valid"] = g["deck_counts"] > 0        # exactly the trainer's rule
    g["pack_static"] = torch.randn(1, P, static_dim)
    g["pack_counts"] = torch.zeros(1, P)
    g["pack_limits"] = torch.full((1, P), 4.0)
    g["pack_valid"] = torch.ones(1, P, dtype=torch.bool)
    g["cand_legal"] = torch.ones(1, P, dtype=torch.bool)
    g["format_static"] = torch.randn(1, U, static_dim)
    g["skill"] = torch.tensor([0.72])
    g["is_traditional"] = torch.tensor([1.0])
    g["position"] = torch.tensor([7.0])
    g["picks_per_pack"] = torch.tensor([15.0])
    g["rank"] = torch.tensor([4.0])
    g["seen_counts"] = torch.randint(0, 3, (1, D)).float()
    g["seen_valid"] = g["seen_counts"] > 0
    g["deck_recency"] = torch.rand(1, D, 2)      # recency_proj takes 2 features, not 1
    if synergy:
        # each candidate's synergy with the pool (NetDrafter's table); a case without it checks the ABSENT path, which
        # skips syn_proj rather than feeding it zeros
        g["pack_synergy"] = torch.randn(1, P)
    if castability and hasattr(net, "cast_proj"):
        # each candidate's curve inputs (NetDrafter's DraftCastability); absent in the p1p1 case, as the synergy input
        g["pack_castability"] = torch.randn(1, P, 2)
    if castability and hasattr(net, "play_proj"):
        # each candidate's play input (NetDrafter's DraftPlayRate); absent in the p1p1 case, as the curve inputs
        g["pack_play"] = torch.rand(1, P)
    if castability and hasattr(net, "lateness_proj"):
        # each candidate's lateness (NetDrafter's DraftLateness); absent in the p1p1 case, as the play input
        g["pack_lateness"] = torch.randn(1, P, 2)
    if hasattr(net, "seen_timing_proj") and not empty_seen:
        # each passed card's timing, one row per seen universe slot (masked where nothing was seen, as the counts)
        g["seen_timing"] = torch.randn(1, D, 2)
    g["seq_static"] = torch.randn(1, S, static_dim)
    g["seq_valid"] = torch.ones(1, S, dtype=torch.bool)
    if S == 0:
        # Python SKIPS seq_proj entirely on an empty sequence -- it does not feed it zeros.
        g.pop("seq_static")
        g.pop("seq_valid")
    if empty_seen:
        # DraftPicker passes no seen signal until something has been passed, so the module is
        # SKIPPED rather than handed an all-zero count vector.
        g.pop("seen_counts")
        g.pop("seen_valid")
    with torch.no_grad():
        logits, value = net(**g)
    blobs = [_tensor("in." + k, v.float()) for k, v in g.items()]
    blobs.append(_tensor("out.logits", logits))
    blobs.append(_tensor("out.value", value))
    return blobs


def build_cases(net: DraftNet, static_dim: int, d_model: int):
    """The mid-draft case plus the boundary shapes a single case cannot reach."""
    return [
        # name,                       P,  D,  U,  S, empty_seen
        ("mid_draft",   build_case(net, static_dim, d_model, 0, 15, 12, 40, 9, False)),
        # *** P1P1: nothing owned, nothing seen, nothing picked. *** The empty deck set is what
        # caught SetPool returning zeros where torch returns norm.bias.
        ("p1p1",        build_case(net, static_dim, d_model, 1, 15, 12, 40, 0, True, True, synergy=False, castability=False)),
        # One card owned and one pick made: the smallest NON-empty set, so an off-by-one in the
        # pooling loop cannot hide behind a comfortable 12.
        ("second_pick", build_case(net, static_dim, d_model, 2, 14, 1, 40, 1, False, False)),
        # A single candidate: the softmax is degenerate and mu must be exactly 1.
        ("last_card",   build_case(net, static_dim, d_model, 3, 1, 20, 40, 20, False, False)),
    ]


def _pip_cols(spec, static_dim):
    if not spec:
        raise SystemExit("a net built here needs --pip-cols W,U,B,R,G (the card vector's pip columns)")
    cols = [int(x) for x in spec.split(",")]
    if len(cols) != 5 or not all(0 <= c < static_dim for c in cols):
        raise SystemExit(f"--pip-cols must be five columns inside the {static_dim}-wide card vector, got {spec}")
    return cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None,
                    help="a trained DraftNet checkpoint; omit for a random net (parity only)")
    ap.add_argument("--static-dim", type=int, default=32, help="--model overrides this")
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0, help="cold-start init seed")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "draft_net.bin")
    ap.add_argument("--save-checkpoint", type=Path, default=None,
                    help="ALSO write a torch .pt of these exact weights. The Java actor reads the "
                         "blob and the Python trainer reads the .pt, so a generation's two "
                         "artifacts must come from ONE net object -- constructing the same "
                         "architecture twice from the same seed is not the same thing once any "
                         "code path in between touches the global RNG.")
    ap.add_argument("--pip-cols", default=None,
                    help="W,U,B,R,G pip columns of the card vector, for a net built here (cold start or random); a "
                         "--model carries its own (tools/stamp_pip_columns.py)")
    ap.add_argument("--cold-start", action="store_true",
                    help="export a FRESHLY CONSTRUCTED net as generation 0 (torch init, with the "
                         "conditioning tails at their zero init) instead of a randomised one")
    args = ap.parse_args()

    if args.model is not None:
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        static_dim = int(ck["static_dim"])
        d_model = int(ck.get("d_model", 256))
        net = DraftNet(static_dim=static_dim, d_model=d_model)
        net.load_state_dict(ck["model_state_dict"], strict=False)
    elif args.cold_start:
        # *** GENERATION 0: TORCH'S OWN INIT, ZERO-INIT TAILS LEFT ZERO. ***
        # This is a net to TRAIN, not a net to check. Randomising it would destroy exactly the
        # property the architecture is built on -- that every conditioning module starts as an
        # exact no-op, so a fresh net is bit-identical to one without them and an on/off A/B is a
        # real control rather than an init difference.
        #
        # The cost is that this blob's embedded parity case cannot exercise the zero-init paths:
        # against these weights, a Java net implementing NONE of them computes the same answer. So
        # the case here verifies loading, shapes and the non-zero structure, and the STRONG check
        # stays the randomised artifact -- run DraftNetParity against that, not against this.
        static_dim, d_model = args.static_dim, args.d_model
        torch.manual_seed(args.seed)
        net = DraftNet(static_dim=static_dim, d_model=d_model, pip_cols=_pip_cols(args.pip_cols, static_dim))
    else:
        # A RANDOM net is the right parity subject: zero-init modules are invisible against a
        # freshly built net, so every parameter is randomised to make each one load-bearing.
        static_dim, d_model = args.static_dim, args.d_model
        torch.manual_seed(7)
        # a random net's pip columns: any five in range, unless given; the parity case only needs Java to read the same
        net = DraftNet(static_dim=static_dim, d_model=d_model,
                       pip_cols=_pip_cols(args.pip_cols, static_dim) if args.pip_cols
                       else [static_dim - 7 + c for c in range(5)])
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
            # the residual pick scorer is part of the function only when switched on; on, so the case exercises it
            net.pick_on.fill_(1)
    net.eval()

    sd = net.state_dict()
    tensors = b"".join(_tensor(k, v) for k, v in sd.items())
    n_heads = net.pack_pool.attn.num_heads
    n_layers = len(net.seq_encoder.layers)
    ctx_dim = 3 * d_model

    cases = build_cases(net, static_dim, d_model)
    sig = hashlib.sha256(tensors).hexdigest()[:16]

    case_blob = struct.pack("<i", len(cases))
    for name, blobs in cases:
        case_blob += _pstr(name) + struct.pack("<i", len(blobs)) + b"".join(blobs)
    body = (MAGIC + _pstr(sig)
            + struct.pack("<iiiiii", d_model, static_dim, ctx_dim, n_heads, n_layers, MAX_SEQ)
            + struct.pack("<i", len(sd)) + tensors
            + case_blob)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)
    if args.save_checkpoint:
        args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": sd, "static_dim": static_dim, "d_model": d_model},
                   args.save_checkpoint)
        print(f"  checkpoint {args.save_checkpoint}")
    print(f"wrote {args.out}  {args.out.stat().st_size / 1e6:.2f} MB")
    print(f"  signature {sig}")
    print(f"  d_model={d_model} static_dim={static_dim} ctx_dim={ctx_dim} "
          f"heads={n_heads} seq_layers={n_layers} pick_head={'on' if bool(net.pick_on) else 'off'}")
    print(f"  {len(sd)} weight tensors, {len(cases)} parity cases: "
          + ", ".join(n for n, _ in cases))
    print(f"  feature widths: skill={SKILL_FEATS} rank={RANK_FEATS} pos={POS_FEATS} "
          f"max_seq={MAX_SEQ}")


if __name__ == "__main__":
    main()
