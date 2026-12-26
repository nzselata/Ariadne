"""Is the strength encoder MEMORISING or underfitting? Train vs held-out fit against the noise ceiling.

Both splits are scored by the SAME function on the SAME kind of card, so the only difference is
whether the encoder saw the label. Read it against the label-noise ceiling, never in isolation:

  train ~= held-out, both under the ceiling  -> underfitting; capacity is the lever
  train ABOVE the ceiling, held-out far below -> memorising; capacity makes it WORSE, and the
                                                 levers are data, regularisation or a better target

**The ceiling is computed here, not hardcoded.** Each row of strength_targets.jsonl carries
`<target>_se`, so with mean noise variance N = E[se^2] the best achievable fit against the OBSERVED
values is `R2_max = 1 - N/Var(observed)`. It is reported both unweighted and precision-weighted,
because the loss is 1/se^2-weighted and scoring it unweighted grades the model partly on cards
nobody can fit -- that mistake moves the apparent ceiling a long way.

The encoder is rebuilt from the CHECKPOINT's own tokenizer and numeric_channel, not from CLI
defaults: serving a net with inputs it was not trained with returns a plausible wrong number.

    python -m tools.encoder_fit_gap checkpoints/enc_pw0/checkpoint-best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.card_features import CardFeatureTable                      # noqa: E402
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer            # noqa: E402
from mtg_embed.train_functional import build_name_to_oracle                   # noqa: E402
from mtg_embed.train_light_strength import (TARGETS, StrengthHead,            # noqa: E402
                                            load_targets, strength_eval)


def ceilings(rows, path: Path):
    """R2_max per target, unweighted and precision-weighted, from the rows' own `_se`."""
    import json
    se = {t: [] for t in TARGETS}
    obs = {t: [] for t in TARGETS}
    keep = {r[0] for r in rows}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r["card"] not in keep:
            continue
        for t in TARGETS:
            if t in r and r.get(f"{t}_se") is not None:
                se[t].append(float(r[f"{t}_se"]))
                obs[t].append(float(r[t]))
    out = {}
    for t in TARGETS:
        if len(se[t]) < 10:
            continue
        s = np.array(se[t]); y = np.array(obs[t])
        w = 1.0 / np.maximum(s ** 2, 1e-3)
        var_u = y.var()
        mu_w = (w * y).sum() / w.sum()
        var_w = (w * (y - mu_w) ** 2).sum() / w.sum()
        out[t] = (1 - (s ** 2).mean() / var_u if var_u else np.nan,
                  1 - (w * s ** 2).sum() / w.sum() / var_w if var_w else np.nan)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--pick-data", type=Path,
                    default=ROOT / "data/deckbuild/17lands_picks_all.jsonl",
                    help="the pickpass corpus, used only to split held-out into warm vs COLD")
    ap.add_argument("--max-picks", type=int, default=4000000)
    args = ap.parse_args()

    d = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = d.get("args", {})
    seed = int(a.get("seed", 42))
    vf = float(a.get("val_fraction", 0.15))
    print(f"{args.checkpoint}")
    print(f"  step {d['step']}, saved weighted mean r {d.get('val_mean_r', float('nan')):+.4f}, "
          f"numeric={d.get('numeric')}")

    feats = CardFeatureTable(args.catalog)
    n2o = build_name_to_oracle(args.catalog, feats)
    tr, va = load_targets(args.strength, n2o, vf, seed)
    print(f"  {len(tr)} TRAIN cards / {len(va)} HELD-OUT cards (split by card, seed {seed})")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Serve it the way it was trained: tokenizer AND numeric_channel from the checkpoint.
    tok = MtgTokenizer.from_checkpoint(d)
    n_tok = d["encoder_state_dict"]["tok_emb.weight"].shape[0]
    enc = LightCardEncoder(n_tok, embedding_dim=d["embedding_dim"], d_model=d["d_model"],
                           n_layers=d["n_layers"], max_len=d["max_len"],
                           numeric_channel=tok.numeric).to(dev)
    enc.load_state_dict(d["encoder_state_dict"]); enc.eval()

    sh = StrengthHead(d["embedding_dim"], beta=d.get("beta"), beta_se=d.get("beta_se"),
                      learnable=float(d.get("prior_weight") or 0) > 0,
                      slope_flex=float(d.get("slope_flex") or 0),
                      colour_identity=bool(d.get("colour_identity"))).to(dev)
    sh.load_state_dict(d["strength_head_state_dict"]); sh.eval()

    # *** "HELD OUT" IS ONLY HELD OUT OF THE STRENGTH REGRESSION. ***
    # The split is by card, but pickpass and contrastive are SEPARATE corpora that still contain
    # those cards: most held-out cards appear in the pickpass data, many times over. Pickpass
    # trains directly on how often a card is taken over its
    # packmates -- which is what ata MEASURES -- so the held-out ata number is leaked. Splitting on
    # pickpass presence separates "label withheld" from "card genuinely unseen"; the COLD group is
    # the honest transfer number and the population that actually matters (the many catalog cards
    # with no 17lands footprint at all).
    seen_names = set()
    if args.pick_data.exists():
        from mtg_embed.train_functional import load_pick_data
        for names, _ in load_pick_data([args.pick_data], n2o, args.max_picks):
            seen_names.update(names)
    warm = [r for r in va if r[0].lower() in seen_names]
    cold = [r for r in va if r[0].lower() not in seen_names]

    # Each group gets its OWN ceiling. Cards absent from pickpass are systematically less played,
    # so their labels are measured worse; scoring them against the pooled ceiling would blame the
    # model for the corpus. `frac` = achieved/achievable is the only number comparable ACROSS rows.
    groups = [("TRAIN cards (saw label)", tr), ("HELD-OUT, all", va)]
    if seen_names:
        groups += [(f"  ..IN pickpass  (n={len(warm)})", warm),
                   (f"  ..COLD, unseen (n={len(cold)})", cold)]
    print(f"\n  {'':30s} " + "  ".join(f"{t + '  (R2w/ceil=frac)':>24s}" for t in TARGETS))
    for name, rows in groups:
        if len(rows) < 30:
            continue
        ev = strength_eval(enc, tok, sh, rows, d["max_len"], dev)
        cg = ceilings(rows, args.strength)
        cells = []
        for t in TARGETS:
            if t in ev and t in cg and cg[t][1]:
                cells.append(f"{ev[t][3]:+6.3f} /{cg[t][1]:+6.3f} ={ev[t][3]/cg[t][1]*100:4.0f}%")
            else:
                cells.append(" " * 24)
        print(f"  {name:30s} " + "  ".join(cells))
    print("\n  (precision-weighted R2 vs that group's OWN label-noise ceiling.")
    print("   COLD is the only row not contaminated by the pickpass objective.)")


if __name__ == "__main__":
    main()
