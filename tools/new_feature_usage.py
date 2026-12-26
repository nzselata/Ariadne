"""Is training putting weight on the inputs the new layout added, or leaving them at the zero they were installed at?

Every input appended at the 2026-09-26 layout change entered each net as a ZERO column (an exact port), so the size of
those columns' weights is a direct readout of how much a net has started to use them. Per net and per block, the RMS
of the new columns' weights and its ratio to the RMS of the pre-existing columns of the same tensor:

  pilot / clone (PolicyValueNet)
      scalars     trunk.0.weight, last columns: race clocks + this turn's history
      card_new    card_proj.0.weight, the card-vector columns the colmap marks new (the deeper script parse)
      feat_new    card_proj.0.weight, the per-card live slots appended after the first 40
      effect      candidate_scorer.0.weight, the appended EFFECT block (last columns)
  drafter / builders
      card_new    card_proj.0.weight, the new card-vector columns

Appends one flushed line per net to --out, so a watcher can call it every generation.

    .venv\\Scripts\\python.exe -m tools.new_feature_usage --pilot checkpoints/p5pilot/gen080.pt --draft-work data/az/p5r
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az import encoding as E                                # noqa: E402

OLD_SCALARS, OLD_FEATS, OLD_CAND = 93, 40, 324
COLMAP = ROOT / "data/az/card_matrix_nl.colmap.json"


def rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt()) if t.numel() else 0.0


def split(w: torch.Tensor, new_idx: list[int]) -> tuple[float, float]:
    mask = torch.zeros(w.shape[1], dtype=torch.bool)
    mask[new_idx] = True
    return rms(w[:, mask]), rms(w[:, ~mask])


def card_new_cols() -> list[int]:
    n2o = json.loads(COLMAP.read_text(encoding="utf-8"))["new_to_old"]
    return [i for i, o in enumerate(n2o) if int(o) < 0]


def pvn(path: Path) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    out = {}
    tw = sd["trunk.0.weight"]
    n_sc = E.SCALAR_DIM
    out["scalars"] = split(tw, list(range(tw.shape[1] - (n_sc - OLD_SCALARS), tw.shape[1])))
    cp = sd["card_proj.0.weight"]
    card_dim = cp.shape[1] - E.CARD_FEAT_DIM
    out["card_new"] = split(cp[:, :card_dim], card_new_cols())
    out["feat_new"] = split(cp[:, card_dim:], list(range(OLD_FEATS, E.CARD_FEAT_DIM)))
    cs = sd["candidate_scorer.0.weight"]
    from mtg_az.candidate_layout import cand_feat_dim
    n_cand = cand_feat_dim()
    out["effect"] = split(cs[:, cs.shape[1] - n_cand:], list(range(OLD_CAND, n_cand)))
    if "lib_ctx.weight" in sd:
        # The library query's context (PolicyValueNet.lib_ctx), installed at zero: its columns that read the scalars and
        # those that read the board's attention blocks, each against query_ctx (the board query's scalar context, the
        # nearest trained counterpart) as "old".
        lc, n_s = sd["lib_ctx.weight"], E.SCALAR_DIM
        ref = rms(sd["query_ctx.weight"]) if "query_ctx.weight" in sd else 0.0
        out["libctx_sc"] = (rms(lc[:, :n_s]), ref)
        out["libctx_bd"] = (rms(lc[:, n_s:]), ref)
    return out


def late_inputs(sd: dict) -> dict:
    """The drafter's late inputs (draft_net.add_syn_proj / add_cast_proj / add_play_proj / add_lateness_proj /
    add_seen_timing_proj: synergy; castability and empty turns; play; candidate and passed-card timing), each an
    MLP added to the candidate's token whose last layer is installed at zero. Per input: (RMS of the token shift one input
    unit makes, RMS of its module's last layer). Both are 0 at install and grow as training uses the input. A module the
    checkpoint lacks is absent."""
    out = {}
    for block, prefix, k in (("synergy", "syn_proj", 0), ("castability", "cast_proj", 0), ("empty_turns", "cast_proj", 1),
                             ("play", "play_proj", 0), ("late_ata", "lateness_proj", 0),
                             ("late_alsa", "lateness_proj", 1), ("seen_ata", "seen_timing_proj", 0),
                             ("seen_alsa", "seen_timing_proj", 1)):
        if prefix + ".0.weight" not in sd:
            continue
        w1, b1 = sd[prefix + ".0.weight"].double(), sd[prefix + ".0.bias"].double()
        w2, b2 = sd[prefix + ".2.weight"].double(), sd[prefix + ".2.bias"].double()
        x = torch.zeros(2, w1.shape[1], dtype=torch.float64)
        x[1, k] = 1.0
        y = torch.nn.functional.gelu(x @ w1.T + b1) @ w2.T + b2
        out[block] = (rms(y[1] - y[0]), rms(w2))
    return out


def draft_net(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    cp = sd["card_proj.0.weight"]
    static = int(ck.get("static_dim", cp.shape[1] - 3))
    return {"card_new": split(cp[:, :static], card_new_cols()), **late_inputs(sd)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=Path, nargs="*", default=[])
    ap.add_argument("--draft-work", type=Path, default=None, help="loop work dir: drafter + spell/mana builders")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "logs/new_feature_usage.tsv")
    a = ap.parse_args()
    new = not a.out.exists()
    with open(a.out, "a", encoding="utf-8") as fh:
        if new:
            fh.write("time\ttag\tnet\tblock\tnew_rms\told_rms\tratio\n")
            fh.flush()

        def emit(net: str, res: dict) -> None:
            for block, (nw, ow) in res.items():
                fh.write(f"{time.strftime('%m-%d %H:%M')}\t{a.tag}\t{net}\t{block}\t{nw:.3e}\t{ow:.3e}\t"
                         f"{(nw / ow if ow else 0.0):.4f}\n")
                fh.flush()
                print(f"{net:<28} {block:<9} new {nw:.3e}  old {ow:.3e}  ratio {(nw / ow if ow else 0.0):.4f}",
                      flush=True)

        for p in a.pilot:
            emit(p.name, pvn(p))
        if a.draft_work is not None:
            for n in ("drafter", "builder_spell"):
                p = a.draft_work / f"{n}.pt"
                if p.exists():
                    emit(n, draft_net(p))


if __name__ == "__main__":
    main()
