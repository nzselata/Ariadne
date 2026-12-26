"""Export DeckBuilderNet for the Java actor, plus parity cases including the degenerate shapes.

The builder is the SECOND net in the draft pod. Same contract as `tools/export_draft_weights.py`:
weights and a recorded input with torch's own output for it travel together, so the loader can
prove at load that Java computes the trained function rather than something that merely runs.

*** THE CASES INCLUDE step=0, AND THAT IS THE ONE THAT MATTERS. ***
`deck_valid = counts > 0`, so at the first step of every build the deck pool sees an EMPTY set --
and torch's SetPool returns `norm.bias` there, not zeros. That exact divergence was live in the
Java SetPool and was found by the drafter's p1p1 case; the builder hits it on step 0 of all eight
seats of every pod. A mid-build case cannot reach it.

*** THE METAGAME CONTEXT IS CUT: ctx_dim IS 3d, NOT 4d. ***
`meta_ctx` is the expected FIELD of opponent decks. It is genuinely unavailable in a draft pod --
all eight seats build simultaneously from pools drafted moments earlier, so no opponent deck exists
at build time -- and it has never been populated anywhere in this repo (`encode_meta` has zero call
sites). Carrying a permanently-zero context costs a quarter of ctx_dim in the query and value heads
and adds a pool that receives no gradient. Exported with use_meta=False; the flag survives for
CONSTRUCTED, where a gauntlet is real.

FORMAT (little-endian): "AZB1", then identical in shape to the drafter's AZD2 blob.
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

from mtg_deckbuild.net import (BOARD_CTX, LAND_HEAD_MIN, LAND_INPUT_CENTRE, LAND_INPUT_UNIT, DeckBuilderNet,  # noqa: E402
                               SB_CTX, SKILL_FEATS, has_board, has_field, has_land_head, has_land_input, has_sb_wwd,
                               has_mana_feat, MANA_FEATS)

MAGIC = b"AZB1"


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def _tensor(name: str, t: torch.Tensor) -> bytes:
    a = t.detach().float().contiguous()
    out = _pstr(name) + struct.pack("<i", a.dim())
    for d in a.shape:
        out += struct.pack("<i", int(d))
    return out + a.view(-1).numpy().astype("<f4").tobytes()


def build_case(net: DeckBuilderNet, static_dim: int, seed: int,
               P: int, U: int, step: int, n_zero_limit: int = 0, board: bool = False, sideboard: bool = False,
               field: bool = False):
    """One build step: `step` cards already placed over a P-slot pool.

    The candidate axis is the UNION universe with out-of-pool slots at limit 0 -- which is how the
    batched builder expresses "card j is not in this pool", and is why `n_zero_limit` is a real
    shape rather than a contrivance: a zero-limit slot must be outside pool_valid AND cand_legal.
    """
    torch.manual_seed(seed)
    limits = torch.full((1, P), 4.0)
    if n_zero_limit:
        limits[0, -n_zero_limit:] = 0.0
    counts = torch.zeros(1, P)
    if step > 0:
        # Place `step` copies among the slots that have a limit, without exceeding it.
        legal = [j for j in range(P) if limits[0, j] > 0]
        g = torch.Generator().manual_seed(seed)
        for _ in range(step):
            for j in legal[torch.randint(len(legal), (1,), generator=g).item():] + legal:
                if counts[0, j] < limits[0, j]:
                    counts[0, j] += 1
                    break
    static = torch.randn(1, P, static_dim)
    g = {
        "deck_static": static,
        "deck_counts": counts,
        "deck_limits": limits,
        "deck_valid": counts > 0,
        "pool_static": static,             # the deck view and the pool view are the SAME tokens
        "pool_counts": counts,
        "pool_limits": limits,
        "pool_valid": limits > 0,
        "cand_legal": (limits - counts > 0) & (limits > 0),
        "format_static": torch.randn(1, U, static_dim),
        "skill": torch.tensor([0.72]),
        "is_traditional": torch.tensor([1.0]),
    }
    if board:
        g["board_ctx"] = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.8]])
    if net.mana_feat and not (sideboard or field):
        # a mana net reading the teacher's land facts is never queried without them: delta spent and life near the
        # scale ManaSim gives, the two flags 0/1, and a share of slots with no facts (all zero)
        mf = torch.cat([torch.randn(1, P, 2) * 0.3, (torch.rand(1, P, MANA_FEATS - 2) < 0.3).float()], -1)
        mf[0, torch.rand(P) < 0.4] = 0.0
        g["mana_feats"] = mf
    if net.land_input:
        # a land-reading spell net is never queried without the count; a different count per case
        g["land_count"] = torch.tensor([float(19 + (seed * 3) % 9)])
    field_counts = field_ctx = None
    if field:
        # the 15's query: no opponent, the FIELD instead -- K decks over the same card axis, each through the deck
        # encoder and pooled; Java recomputes both from the counts
        K = 5
        field_counts = torch.zeros(K, P)
        for k in range(K):
            for j in torch.randperm(P - n_zero_limit)[:12].tolist():
                field_counts[k, j] = float(torch.randint(1, 5, (1,)).item())
        with torch.no_grad():
            vecs = net.encode_deck(static.expand(K, -1, -1), field_counts, limits.expand(K, -1), field_counts > 0)
            field_ctx = net.encode_field(vecs.unsqueeze(0), torch.ones(1, K, dtype=torch.bool))
    elif sideboard:
        g["opp_colors"] = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.65]])
    if sideboard or field:
        if net.sb_wwd:
            miss = (torch.rand(1, P) < 0.2).float()
            g["sb_wwd"] = torch.stack([torch.randn(1, P) * (1 - miss), miss], -1)
    land_logits = None
    with torch.no_grad():
        if sideboard or field:
            logits, value, sb_in, sb_out = net(**g, return_sideboard=True,
                                               **({"field_ctx": field_ctx} if field else {}))
        else:
            logits, value, ctx = net(**g, return_ctx=True)
            if net.land_head:
                land_logits = net.land_count_head(ctx)
    blobs = [_tensor("in." + k, v.float()) for k, v in g.items()]
    if field_counts is not None:
        blobs.append(_tensor("in.field_counts", field_counts))
    blobs.append(_tensor("out.logits", logits))
    blobs.append(_tensor("out.value", value))
    if land_logits is not None:
        blobs.append(_tensor("out.land_logits", land_logits))
    if sideboard or field:
        blobs.append(_tensor("out.sb_in", sb_in))
        blobs.append(_tensor("out.sb_out", sb_out))
    return blobs


def build_cases(net: DeckBuilderNet, static_dim: int):
    return [
        # *** step=0: the deck pool sees an EMPTY set. *** See the module docstring.
        ("step0", build_case(net, static_dim, 0, P=50, U=40, step=0)),
        ("step1", build_case(net, static_dim, 1, P=50, U=40, step=1)),
        ("mid_build", build_case(net, static_dim, 2, P=50, U=40, step=20)),
        # Out-of-pool slots at limit 0: masked out of pool_valid AND cand_legal, and count 0 so
        # they are outside deck_valid too. This is how a shared candidate axis carries per-seat
        # pools, so it is the shape the pod actually runs.
        ("zero_limits", build_case(net, static_dim, 3, P=60, U=40, step=12, n_zero_limit=25)),
    ] + ([
        # SIDEBOARDING: a deck already in place (step 20) boarded against a context; out-of-pool slots included. Not for a
        # spell net that reads the land count: the constructed spell net never sideboards, and BuilderNet.sideboard
        # refuses one.
        ("sideboard", build_case(net, static_dim, 5, P=60, U=40, step=20, n_zero_limit=10, sideboard=True)),
    ] if not net.land_input and not net.field else []) + ([
        # THE 15 AGAINST A FIELD: a finished spell fill (step 24), no opponent, the field's decks pooled -- the query a
        # constructed fill's sideboard candidates come from.
        ("sideboard_field", build_case(net, static_dim, 6, P=60, U=40, step=24, n_zero_limit=10, field=True)),
    ] if net.field else []) + ([
        # The between-games rebuild: the same step-0 query with the board context added. Only a net that carries
        # board_proj has it, and its absence from the game-1 cases above is what shows game 1 never reads it.
        ("board", build_case(net, static_dim, 4, P=50, U=40, step=0, board=True)),
    ] if net.board else [])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--static-dim", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-checkpoint", type=Path, default=None,
                    help="ALSO write a torch .pt of these exact weights. The Java actor reads the "
                         "blob and the Python trainer reads the .pt, so a generation's two "
                         "artifacts must come from ONE net object -- constructing the same "
                         "architecture twice from the same seed is not the same thing once any "
                         "code path in between touches the global RNG.")
    ap.add_argument("--cold-start", action="store_true",
                    help="export a FRESHLY CONSTRUCTED net as generation 0")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "builder_net.bin")
    args = ap.parse_args()

    if args.model is not None:
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        static_dim = int(ck["static_dim"])
        d_model = int(ck.get("d_model", 256))
        sd0 = ck["model_state_dict"]
        net = DeckBuilderNet(static_dim=static_dim, d_model=d_model, use_meta=False, board=has_board(sd0),
                             sb_wwd=has_sb_wwd(sd0), land_input=has_land_input(sd0), land_head=has_land_head(sd0),
                             field=has_field(sd0), mana_feat=has_mana_feat(sd0))
        net.load_state_dict(sd0, strict=False)
    elif args.cold_start:
        # Torch's own init, zero-init tails LEFT zero -- this is a net to train, not to check.
        # Its embedded cases therefore cannot exercise skill_proj/event_proj; the strong check is
        # the randomised artifact, same split as the drafter's.
        static_dim, d_model = args.static_dim, args.d_model
        torch.manual_seed(args.seed)
        net = DeckBuilderNet(static_dim=static_dim, d_model=d_model, use_meta=False)
    else:
        static_dim, d_model = args.static_dim, args.d_model
        torch.manual_seed(7)
        net = DeckBuilderNet(static_dim=static_dim, d_model=d_model, use_meta=False, board=True, sb_wwd=True,
                             land_head=True, field=True, mana_feat=True)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
            # the residual pick scorer is part of the function only when switched on; on, so the cases exercise it
            net.pick_on.fill_(1)
    net.eval()

    sd = net.state_dict()
    tensors = b"".join(_tensor(k, v) for k, v in sd.items())
    n_tensors = len(sd)
    # The FACTORED builder's land net carries one more tensor: the width of its land-count
    # distribution. Hashed with the weights, and read by name in Java (BuilderNetLoader.landLogSigma).
    if args.model is not None and "land_log_sigma" in ck:
        tensors += _tensor("land.log_sigma", torch.tensor([float(ck["land_log_sigma"])]))
        tensors += _tensor("land.offset", torch.tensor([float(ck.get("land_offset", 0.0))]))
        n_tensors += 2
        print(f"  land net: offset {float(ck.get('land_offset', 0.0)):+.4f}")
        print(f"  land net: sigma {torch.tensor(float(ck['land_log_sigma'])).exp().item():.4f}")
    # The land-count input's scale and the land head's first count: Java reads them from here, never its own copy.
    if net.land_input:
        tensors += _tensor("land_input.scale", torch.tensor([LAND_INPUT_CENTRE, LAND_INPUT_UNIT]))
        n_tensors += 1
    if net.land_head:
        tensors += _tensor("land_head.min", torch.tensor([float(LAND_HEAD_MIN)]))
        n_tensors += 1
    n_heads = net.pool_encoder.attn.num_heads
    ctx_dim = 3 * d_model
    cases = build_cases(net, static_dim)
    sig = hashlib.sha256(tensors).hexdigest()[:16]

    case_blob = struct.pack("<i", len(cases))
    for name, blobs in cases:
        case_blob += _pstr(name) + struct.pack("<i", len(blobs)) + b"".join(blobs)
    body = (MAGIC + _pstr(sig)
            + struct.pack("<iiiii", d_model, static_dim, ctx_dim, n_heads, SB_CTX)
            + struct.pack("<i", n_tensors) + tensors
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
    print(f"  d_model={d_model} static_dim={static_dim} ctx_dim={ctx_dim} heads={n_heads} "
          f"pick_head={'on' if bool(net.pick_on) else 'off'}")
    print(f"  {len(sd)} weight tensors, {len(cases)} parity cases: "
          + ", ".join(n for n, _ in cases))
    print(f"  feature widths: skill={SKILL_FEATS} sb_ctx={SB_CTX}"
          + (f" board_ctx={BOARD_CTX} (between-games rebuild)" if net.board else " (no board_proj)")
          + ("; reads the land count" if net.land_input else "")
          + ("; categorical land head" if net.land_head else "")
          + ("; the 15's query reads the field" if net.field else ""))


if __name__ == "__main__":
    main()
