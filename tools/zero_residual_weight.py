"""Which weights read the card matrix's per-card residual column, and can they be set to zero so a net starts reading it from nothing?

The residual is the LAST column of the card matrix (export_card_matrix.append_residual). A run that starts with the
column at 0 for every card leaves whatever weight the warm-start nets learned on it in place, untouched, because a zero
input gets no gradient. Turning the column on then applies that old weight to brand-new values at once: the step-change
shape that shocked every earlier run. Zeroing every weight that reads the column instead makes each net exactly the
same function whatever the column holds, so the residual enters only as fast as training learns to use it.

Where the column enters, by net:
  PolicyValueNet (pilot, label net): card_proj's input [embedding | features]; candidate_scorer's input
    [hidden | primary entity | secondary entity | flags | candidate]; belief_head [hidden | card | 2]; deck_in
    [hidden | card | 6]; deck_q [card] when built with deck card context.
  DraftNet / DeckBuilderNet (drafter, builders): card_proj's input [static | counts], the only place static enters.
  PlayNet (tools/play_estimate): card.0 [static].
Each weight's Adam moments for that column are zeroed too, as for a freshly installed input (tools/port_checkpoint).

*** PROVE IT. *** The weights are not trusted from this map. A PolicyValueNet is rebuilt from the written checkpoint and
run through encode_state, score_candidates, belief_logits and deck_params with the column zero and then filled with
noise; any difference means a consumer was missed, and nothing is written. Every file written is backed up beside
itself as <stem>.pre_reszero.pt first, and a file whose column already reads zero is left alone (a rerun is a no-op).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _sd(payload: dict) -> dict:
    return payload["model_state_dict"]


def plan_for(payload: dict) -> tuple[str, dict[str, list[int]]]:
    """(kind, {tensor name: [input columns that read the residual]})."""
    sd = _sd(payload)
    if "card_feat_dim" in payload:                                   # PolicyValueNet
        cf = int(payload["card_feat_dim"])
        hidden = int(payload["hidden_dim"])
        card_dim = sd["card_proj.0.weight"].shape[1] - cf
        r = card_dim - 1
        ent = card_dim + cf
        plan = {"card_proj.0.weight": [r],
                "candidate_scorer.0.weight": [hidden + r, hidden + ent + r],
                "belief_head.0.weight": [hidden + r],
                "deck_in.weight": [hidden + r]}
        if "deck_q.weight" in sd:
            plan["deck_q.weight"] = [r]
        widths = {"candidate_scorer.0.weight": hidden + 2 * ent + 2 + int(payload.get("cand_feat_dim", 0)),
                  "belief_head.0.weight": hidden + card_dim + 2, "deck_in.weight": hidden + card_dim + 6,
                  "deck_q.weight": card_dim}
        for k, w in widths.items():
            if k in sd and sd[k].shape[1] != w:
                raise SystemExit(f"{k} is {tuple(sd[k].shape)}, expected input width {w} at card_dim {card_dim}; "
                                 f"the layout this tool assumes has changed. Refusing to guess.")
        return "policy", plan
    if "card.0.weight" in sd:                                        # PlayNet (it records static_dim too)
        return "play", {"card.0.weight": [sd["card.0.weight"].shape[1] - 1]}
    if "static_dim" in payload:                                      # DraftNet / DeckBuilderNet
        return "draft", {"card_proj.0.weight": [int(payload["static_dim"]) - 1]}
    raise SystemExit("not a PolicyValueNet, DraftNet/DeckBuilderNet or PlayNet checkpoint")


def zero(payload: dict, plan: dict[str, list[int]]) -> tuple[float, int]:
    """Zero the planned columns and their optimiser moments; (largest |weight| zeroed, moment tensors touched)."""
    sd = _sd(payload)
    before = max(float(sd[k][:, cols].abs().max()) for k, cols in plan.items())
    shapes = {k: tuple(sd[k].shape) for k in plan}
    for k, cols in plan.items():
        sd[k][:, cols] = 0.0
    touched = 0
    for key in ("optimizer_state_dict", "optim_state_dict"):
        opt = payload.get(key)
        if not opt or not opt.get("state"):
            continue
        for slot in opt["state"].values():
            for mv in slot.values():
                if not torch.is_tensor(mv):
                    continue
                for k, cols in plan.items():
                    if tuple(mv.shape) == shapes[k]:
                        mv[:, cols] = 0.0
                        touched += 1
    return before, touched


def insert_before_residual(payload: dict, plan: dict[str, list[int]], k: int) -> int:
    """*** A NEW CARD COLUMN ENTERS AT ZERO WEIGHT. *** Insert k zero input columns just before the residual column in
    every planned tensor and in its optimiser moments, so the net reads [features | k new | residual] and computes
    exactly what it computed on [features | residual] whatever the new columns hold. A DraftNet/DeckBuilderNet's
    static_dim grows by k. Only the draft kind: a PolicyValueNet's card vector enters five tensors at several offsets,
    and nothing that needs the new columns reads one yet. Returns the moment tensors touched."""
    sd = _sd(payload)
    if set(plan) != {"card_proj.0.weight"}:
        raise SystemExit(f"--insert-gih handles the drafter's and builders' card_proj only, not {sorted(plan)}")
    (key, cols), = plan.items()
    r = cols[0]
    old = sd[key]
    shape = tuple(old.shape)
    ins = lambda t: torch.cat([t[:, :r], torch.zeros(t.shape[0], k, dtype=t.dtype), t[:, r:]], dim=1)
    sd[key] = ins(old)
    touched = 0
    for okey in ("optimizer_state_dict", "optim_state_dict"):
        opt = payload.get(okey)
        if not opt or not opt.get("state"):
            continue
        for slot in opt["state"].values():
            for name, mv in list(slot.items()):
                if torch.is_tensor(mv) and tuple(mv.shape) == shape:
                    slot[name] = ins(mv)
                    touched += 1
    payload["static_dim"] = int(payload["static_dim"]) + k
    return touched


def check_policy(path: Path) -> float:
    """Largest output change when the residual column goes from zero to noise, through every head that reads cards."""
    from mtg_az.encoding import CARD_EDGE_COLS
    from mtg_az.net_io import load_policy_value_net
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cf = int(payload["card_feat_dim"])
    card_dim = _sd(payload)["card_proj.0.weight"].shape[1] - cf
    net, payload = load_policy_value_net(path, card_dim=card_dim, device="cpu")
    net = net.double()
    g = torch.Generator().manual_seed(0)
    b, c, k, m = 3, 6, 5, 40
    z = net.num_zones if hasattr(net, "num_zones") else int(payload["num_zones"])
    mc = int(payload.get("max_cards_per_zone", 20))
    nl = int(payload.get("num_lib_zones", 0))

    def pair(*shape):
        """(input with the residual column zero, the same with it filled with noise)."""
        a = torch.randn(*shape, generator=g, dtype=torch.float64)
        col = card_dim - 1
        a0 = a.clone()
        a0[..., col] = 0.0
        a1 = a.clone()
        a1[..., col] = 3.0 * torch.randn(a.shape[:-1], generator=g, dtype=torch.float64)
        return a0, a1

    zones = pair(b, z, mc, card_dim + cf)
    libs = pair(b, nl, mc, card_dim + cf) if nl else (None, None)
    pool = pair(1, m, card_dim + cf)
    emb = pair(m, card_dim)
    cembs = pair(b, k, card_dim)
    scal = torch.randn(b, int(payload.get("scalar_dim", 21)), generator=g, dtype=torch.float64)
    pidx = torch.randint(0, m, (b, c), generator=g)
    sidx = torch.randint(0, m, (b, c), generator=g)
    pfeat = torch.randn(b, c, cf, generator=g, dtype=torch.float64)
    sfeat = torch.randn(b, c, cf, generator=g, dtype=torch.float64)
    isp = (torch.rand(b, c, generator=g) < 0.3).double()
    own = (torch.rand(b, c, generator=g) < 0.5).double()
    mask = torch.ones(b, c, dtype=torch.bool)
    nc = int(payload.get("cand_feat_dim", 0))
    cand = torch.randn(b, c, nc, generator=g, dtype=torch.float64) if nc else None
    outs = []
    with torch.no_grad():
        for i in (0, 1):
            kw = {"lib_zones": libs[i]}
            if getattr(net, "use_card_edges", False):
                kw["card_edges"] = torch.zeros(b, 0, CARD_EDGE_COLS, dtype=torch.long)
            if net.use_format_pool:
                kw["format_pool"] = pool[i]
            h, per, _ = net.encode_state(zones[i], scal, return_cards=True, **kw)
            tv = None
            if net.target_slot_proj is not None:
                tv = net.target_slot_vectors(per, torch.randint(-1, z * mc, (b, c), generator=torch.Generator()
                                                                .manual_seed(1)))
            sc = net.score_candidates(h, emb[i], pidx, pfeat, sidx, isp, own, sfeat, mask, cand_feat=cand,
                                      target_vec=tv)
            bl = net.belief_logits(h, cembs[i])
            lq, pr = net.deck_params(h, cembs[i])
            outs.append([h, per, sc, bl, lq, pr])
    return max(float((x - y).abs().max()) for x, y in zip(*outs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nets", type=Path, nargs="+", help="checkpoints to zero in place")
    ap.add_argument("--dry-run", action="store_true", help="report what would be zeroed, write nothing")
    a = ap.parse_args()
    for p in a.nets:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        kind, plan = plan_for(payload)
        before, touched = zero(payload, plan)
        cols = {k: v for k, v in plan.items()}
        if before == 0.0:
            print(f"{p}: {kind}, residual weights already zero -- left alone", flush=True)
            continue
        print(f"{p}: {kind}, zeroing {cols}; largest |weight| {before:.4f}; optimiser moment tensors {touched}",
              flush=True)
        if a.dry_run:
            continue
        bak = p.with_name(p.stem + ".pre_reszero.pt")
        if not bak.exists():
            shutil.copy2(p, bak)
        tmp = p.with_name(p.stem + ".reszero_tmp.pt")
        torch.save(payload, tmp)
        if kind == "policy":
            diff = check_policy(tmp)
            print(f"  verified: max |output change| with noise in the residual column = {diff:.3e}", flush=True)
            if diff != 0.0:
                tmp.unlink()
                raise SystemExit(f"{p}: the net still RESPONDS to the residual column; a consumer was missed. "
                                 f"Nothing written for this file.")
        tmp.replace(p)
        print(f"  wrote {p} (backup {bak.name})", flush=True)


if __name__ == "__main__":
    main()
