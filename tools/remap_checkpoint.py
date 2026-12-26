"""Warm-start a checkpoint across a card-vector / candidate-vector width change, BY NAME.

*** WHY THIS EXISTS. *** Widening either vector changes the input width of every Linear that
consumes it, so no checkpoint loads and the default is a retrain from scratch. But the new layout is
a SUPERSET of the old in content: 287 of the 365 old script columns survive (the 78 that do not are
labels absent from the M10-M15 pool, so their weights never fired for any card we play), and the 49
structured columns are appended unchanged at both ends. Matching columns by NAME rather than index
lets the trained rows be carried over and the genuinely new ones start at zero -- the net is then
the IDENTICAL function on everything it already knew, and learns only what is new.

    old card vector  = [365 script | 49 structured] = 414
    new card vector  = [390 script | 49 structured] = 439
    old cand vector  = 316   ->   new = 324 (APPEND-ONLY, so old columns keep their index)

*** THE OLD MATRIX SHIPPED NO COLUMN NAMES, so the script mapping had to be recovered by matching
column VALUE PATTERNS across every catalog row (tools/gen_script_matrix now emits
<out>.labels.json so this is never needed again). That map is card_matrix_v2.colmap.json.

*** EVERY CONSUMER AND ITS OFFSET, because the card vector is CONCATENATED, never alone. *** Read
these off mtg_az/network.py; a wrong offset silently scrambles a trained layer rather than failing.

    card_proj.0.weight         [card | card_feat(40)]
    belief_head.0.weight       [hidden | card | step_prior(2)]
    deck_in.weight             [hidden | card | prior(2) | step_prior(2) | vis(2)]
    candidate_scorer.0.weight  [hidden | (card|feat) | (card|feat) | 2 | cand_feat]
    (drafter) card_proj.0.weight   [static | 3]

*** THE OPTIMIZER STATE GOES TOO, or the first step after the warm start is taken with Adam moments
that describe a different function. Moments are remapped exactly like the weights; new columns get
zero moments, which is what a fresh parameter should have.

    .venv\\Scripts\\python.exe -m tools.remap_checkpoint \\
        --ckpt checkpoints/p5pilot/gen019.pt --out checkpoints/p5pilot/gen019_v2.pt \\
        --colmap data/az/card_matrix_v2.colmap.json --kind pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STRUCT = 49


def build_col_map(colmap_path: Path) -> tuple[list[int], int, int]:
    """new card column -> old card column (or -1 for "new, zero-init")."""
    m = json.loads(colmap_path.read_text(encoding="utf-8"))
    # An explicit map covers layouts the script/struct split cannot express -- notably APPENDING a
    # column after the structured block (the per-card residual), where every old index is unchanged
    # and only the last entry is new.
    if "new_to_old" in m:
        n2o = [int(x) for x in m["new_to_old"]]
        return n2o, int(m["old_card_dim"]), len(n2o)
    old_s, new_s = int(m["old_script_dim"]), int(m["new_script_dim"])
    old_to_new = {int(k): int(v) for k, v in m["old_to_new"].items()}
    new_to_old = [-1] * (new_s + STRUCT)
    for o, n in old_to_new.items():
        new_to_old[n] = o
    # The structured block is appended unchanged at BOTH ends, so it maps one-to-one.
    for i in range(STRUCT):
        new_to_old[new_s + i] = old_s + i
    return new_to_old, old_s + STRUCT, new_s + STRUCT


def remap_block(w: torch.Tensor, base: int, old_w: int, new_w: int,
                new_to_old: list[int]) -> torch.Tensor:
    """Replace columns [base, base+old_w) of `w` with a new_w-wide block, gathered by name.

    Handles a 1-D parameter too (self_target_embed / opponent_target_embed are card-WIDE vectors,
    not matrices, and are just as wrong if left at the old width).
    """
    if w.dim() == 1:
        return remap_block(w.unsqueeze(0), base, old_w, new_w, new_to_old).squeeze(0)
    left, right = w[:, :base], w[:, base + old_w:]
    block = w.new_zeros(w.shape[0], new_w)
    src = torch.tensor([o if o >= 0 else 0 for o in new_to_old], dtype=torch.long)
    keep = torch.tensor([o >= 0 for o in new_to_old])
    gathered = w[:, base:base + old_w].index_select(1, src)
    block[:, keep] = gathered[:, keep]
    return torch.cat([left, block, right], dim=1)


def plan_for(kind: str, sd: dict, old_card: int, new_card: int,
             old_cand: int, new_cand: int) -> list[tuple[str, list[tuple[int, str]]]]:
    """(param, [(base, what)]) for each tensor needing surgery, innermost offset LAST.

    Offsets are computed from the tensor's OWN width so a net with different hidden/feat sizes is
    handled without hardcoding: everything except the card blocks is width-preserving.
    """
    out: list[tuple[str, list[tuple[int, str]]]] = []
    if kind == "drafter":
        if "card_proj.0.weight" in sd:
            out.append(("card_proj.0.weight", [(0, "card")]))
        return out
    # pilot / clone
    if "card_proj.0.weight" in sd:
        out.append(("card_proj.0.weight", [(0, "card")]))
    # *** CARD-WIDE 1-D PARAMETERS COUNT TOO. *** self_target_embed / opponent_target_embed are
    # (card_dim,) vectors added to a card's embedding; left at the old width they either fail to
    # load or, worse, line up against the wrong columns. Found only by listing every tensor whose
    # shape mentions the old width -- not by reading the concatenation sites.
    for name, t in list(sd.items()):
        if hasattr(t, "shape") and t.dim() == 1 and int(t.shape[0]) == old_card:
            out.append((name, [(0, "card")]))
    for name in ("belief_head.0.weight", "deck_in.weight"):
        if name in sd:
            w = sd[name].shape[1]
            # [hidden | card | tail]; hidden is whatever is left once card and tail are removed.
            tail = w - old_card - _hidden_of(sd)
            out.append((name, [(_hidden_of(sd), "card")]))
            if tail < 0:
                raise SystemExit(f"{name}: cannot place the card block in width {w}")
    if "candidate_scorer.0.weight" in sd:
        h = _hidden_of(sd)
        feat = _card_feat_of(sd, old_card)
        ent_old = old_card + feat
        # cand_feat is APPEND-ONLY and sits last: widen it in place, then remap both entities,
        # right-to-left so earlier offsets stay valid.
        out.append(("candidate_scorer.0.weight",
                    [(h + 2 * ent_old + 2, "cand"), (h + ent_old, "card"), (h, "card")]))
    return out


def _hidden_of(sd: dict) -> int:
    return int(sd["trunk.0.weight"].shape[0]) if "trunk.0.weight" in sd else 1024


def _card_feat_of(sd: dict, old_card: int) -> int:
    return int(sd["card_proj.0.weight"].shape[1]) - old_card


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--colmap", type=Path, default=ROOT / "data/az/card_matrix_v2.colmap.json")
    ap.add_argument("--kind", choices=("pilot", "drafter"), required=True)
    ap.add_argument("--new-cand", type=int, default=324)
    ap.add_argument("--matrix-sig", default=None, help="stamp this into the checkpoint meta")
    a = ap.parse_args()

    new_to_old, old_card, new_card = build_col_map(a.colmap)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    old_cand = int(ck.get("cand_feat_dim", 0)) or 316
    print(f"{a.ckpt}: card {old_card} -> {new_card}, cand {old_cand} -> {a.new_cand}", flush=True)

    plan = plan_for(a.kind, sd, old_card, new_card, old_cand, a.new_cand)
    if not plan:
        raise SystemExit("nothing to remap -- wrong --kind?")

    # *** THE OPTIMIZER STATE IS DROPPED, DELIBERATELY. *** Its indices are the OPTIMIZER's param
    # order, not the state_dict's: this checkpoint holds 19 entries for 35 parameters, and looking
    # belief_head.0.weight up by its state_dict index (23) returned a (512, 2250) tensor -- which is
    # candidate_scorer's shape. A shape guard caught it, but "remap the moments" is a coin flip on a
    # mapping that is not recoverable from the file. Fresh Adam moments after a warm start cost a
    # few steps of momentum; moments describing a DIFFERENT parameter corrupt the first update.
    for key in ("optimizer_state_dict", "optim_state_dict"):
        if ck.pop(key, None) is not None:
            print(f"   dropped {key} (indices are not recoverable; Adam restarts fresh)", flush=True)
    changed = 0
    for pname, ops in plan:
        before = tuple(sd[pname].shape)
        w = sd[pname]
        for base, what in ops:          # right-to-left, so earlier offsets stay valid
            ow, nw = (old_card, new_card) if what == "card" else (old_cand, a.new_cand)
            n2o = new_to_old if what == "card" else list(range(ow)) + [-1] * (nw - ow)
            w = remap_block(w, base, ow, nw, n2o)
        sd[pname] = w
        changed += 1
        print(f"   {pname:<30}{before} -> {tuple(w.shape)}", flush=True)

    # *** THE DRAFTER'S PIP COLUMNS MOVE WITH THE PORT. *** pip_cols names card-vector columns; left at their old index
    # they would read whatever the new layout put there.
    if "pip_cols" in sd:
        old_to_new = {o: n for n, o in enumerate(new_to_old) if o >= 0}
        old_cols = [int(x) for x in sd["pip_cols"].tolist()]
        if any(c < 0 for c in old_cols):
            raise SystemExit(f"{a.ckpt} carries unstamped pip columns {old_cols}: stamp it first (tools/stamp_pip_columns.py)")
        missing = [c for c in old_cols if c not in old_to_new]
        if missing:
            raise SystemExit(f"pip columns {missing} have no counterpart in the new layout ({a.colmap})")
        sd["pip_cols"] = torch.tensor([old_to_new[c] for c in old_cols], dtype=torch.long)
        print(f"   pip_cols {old_cols} -> {sd['pip_cols'].tolist()}", flush=True)
    if "cand_feat_dim" in ck:
        ck["cand_feat_dim"] = a.new_cand
    if "static_dim" in ck:
        ck["static_dim"] = new_card
    if a.matrix_sig:
        ck["card_matrix"] = a.matrix_sig
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    carried = sum(1 for o in new_to_old if o >= 0)
    print(f"remapped {changed} tensors; {carried}/{new_card} card columns carried, "
          f"{new_card - carried} zero-init -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
