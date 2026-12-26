"""Acceptance checks for the anchored + numeric strength encoder.

WHY THIS EXISTS RATHER THAN REUSING tools/sweep_strength.py: that tool perturbs the STRUCTURED
vector, which was the only castability channel in the old head. The anchored head blanks those
slots (`CASTABILITY_SLOTS`) and reads cost/body from a separate `cast` input instead, so the old
sweep would report a flat zero response and look like a catastrophic regression when nothing is
wrong. Sweeping the cast vector is the equivalent probe for this architecture.

Checks, in the order they gate on:
  1. QUANTITY MONOTONICITY (Phase 0). Predicted strength across "Draw N cards." and "deals N damage"
     must increase in N. The old encoder was non-monotonic because number words and digits were
     unrelated vocabulary entries with no ordinal structure.
  2. CASTABILITY SIGNS (Phase 2). Mana value down, strict pips down, hybrid UP (a hybrid symbol is
     a castability BONUS -- it goes in more decks than a strict pip), and the body peaking at square
     stats with bigger mass better.
  3. HELD-OUT r, which must not regress below the free-coefficient baseline of 0.507 mean. This is
     the whole trade-off: pinning the ceteris-paribus slopes makes the model a worse predictor of
     the POPULATION, where the partials are ~0. If r collapses, the two quantities are not
     simultaneously representable and that is the finding.

    python -m tools.verify_anchored_strength --ckpt checkpoints/light_strength_anchored/checkpoint-best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_light_strength import (CAST_AXES, CAST_TRANSFORM, TARGETS, StrengthHead,
                                            apply_transform, build_name_to_oracle, load_targets,
                                            strength_eval)

ROOT = Path(__file__).resolve().parent.parent


def load(ckpt: Path, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    tok = MtgTokenizer(ck["vocab"], numeric=bool(ck.get("numeric", False)))
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ck["embedding_dim"], d_model=ck["d_model"],
                           n_layers=ck["n_layers"], max_len=ck["max_len"],
                           numeric_channel=tok.numeric).to(device).eval()
    enc.load_state_dict(ck["encoder_state_dict"])
    beta = ck.get("beta")
    # see eval_contrast_pairs.load: omitting slope_flex silently discards the delta weights
    head = StrengthHead(ck["embedding_dim"],
                        beta=None if beta is None else np.array(beta, np.float32),
                        slope_flex=float(ck.get("slope_flex", 0.0)),
                        colour_identity=bool(ck.get("colour_identity", False))).to(device).eval()
    # A --prior-weight run makes beta a learned Parameter and saves beta_prior/beta_prec alongside
    # it. This head is built non-learnable (beta is a buffer, and ck["beta"] already holds the
    # LEARNED value), so drop the keys it does not have rather than refusing the checkpoint.
    sd = {k: v for k, v in ck["strength_head_state_dict"].items() if k in head.state_dict()}
    head.load_state_dict(sd, strict=True)
    return ck, tok, enc, head


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path,
                    default=ROOT / "checkpoints/light_strength_anchored/checkpoint-best.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--target", default="gih", choices=list(TARGETS))
    ap.add_argument("--baseline-r", type=float, default=0.507)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck, tok, enc, head = load(args.ckpt, device)
    ti = TARGETS.index(args.target)
    print(f"{args.ckpt.name}: step {ck['step']}  numeric={tok.numeric}  anchored={head.anchored}"
          f"  val mean r={ck.get('val_mean_r'):+.3f}", flush=True)
    if head.anchored:
        print("  beta: " + "  ".join(f"{a}={b:+.3f}" for a, b in zip(CAST_AXES, ck["beta"])))

    @torch.no_grad()
    def emb(texts):
        return enc(tok.batch(texts, ck["max_len"], device))

    feats = torch.zeros(1, STRUCTURED_DIM, device=device)

    @torch.no_grad()
    def predict(text, cast):
        c = torch.tensor([cast], dtype=torch.float32, device=device)
        return head(emb([text]), feats, c)[0, ti].item() if head.anchored else \
            head(emb([text]), feats)[0, ti].item()

    def cast_of(mv=4, pips=1, hyb=0, tw=0, ph=0, power=0, tough=0):
        """Build a cast vector the same way castability_vector does -- natural values pushed
        through CAST_TRANSFORM. Hand-rolling raw numbers here would sweep the WRONG units (mass is
        logged, pip density is hinged) and the probe would report a shape the head does not have."""
        natural = {"mv": mv, "pips": pips, "pip_density": pips / max(mv, 1.0), "hybrid": hyb,
                   "twobrid": tw, "phyrexian": ph, "mass": power + tough,
                   "defensive": max(0.0, tough - power), "aggressive": max(0.0, power - tough)}
        return [apply_transform(natural[a], CAST_TRANSFORM[a]) for a in CAST_AXES]

    # ---------------------------------------------------------------- 1. quantity monotonicity
    print("\n=== [1] QUANTITY MONOTONICITY (Phase 0) ===")
    words = ["one", "two", "three", "four", "five", "six", "seven"]
    ok_all = True
    for tmpl in ("Draw {} cards.", "CARDNAME deals {} damage to any target."):
        ys = [predict(tmpl.format(w), cast_of()) for w in words]
        mono = all(b >= a - 1e-4 for a, b in zip(ys, ys[1:]))
        ok_all &= mono
        print(f"  {tmpl:44s} " + " ".join(f"{y:+.2f}" for y in ys) +
              f"   monotone: {'PASS' if mono else 'FAIL'}")
    print(f"  N = {', '.join(words)}")

    # ---------------------------------------------------------------- 2. castability signs
    print("\n=== [2] CASTABILITY SIGNS (Phase 2) ===")
    txt = "Draw three cards."
    mv = [predict(txt, cast_of(mv=m)) for m in range(1, 9)]
    sp = [predict(txt, cast_of(pips=p)) for p in range(4)]
    hy = [predict(txt, cast_of(pips=0, hyb=h)) for h in range(4)]
    print(f"  mana value 1..8   " + " ".join(f"{v:+.2f}" for v in mv) +
          f"   slope {np.polyfit(range(1, 9), mv, 1)[0]:+.3f}/mana  "
          f"{'PASS' if mv[-1] < mv[0] else 'FAIL'}")
    print(f"  strict pips 0..3  " + " ".join(f"{v:+.2f}" for v in sp) +
          f"   {'PASS' if sp[-1] < sp[0] else 'FAIL (harder to cast must not read stronger)'}")
    # At mv=4 the density hinge only bites at 3 pips ({1}{U}{U}{U} -> d=0.75), so the row above is
    # SUPPOSED to be flat for 0..2 -- that is the measured shape, not an under-response. The pip
    # penalty is a two-drop phenomenon, so sweep it where it actually lives:
    dn = [predict(txt, cast_of(mv=2, pips=p)) for p in range(3)]
    print(f"  pips 0..2 at mv=2 " + " ".join(f"{v:+.2f}" for v in dn) +
          f"   (density 0 -> 0.5 -> 1.0)   "
          f"{'PASS' if dn[-1] < dn[1] else 'FAIL (a {U}{U} two-drop must read harder than {1}{U})'}")
    flat4 = abs(sp[2] - sp[0]) < abs(dn[2] - dn[1])
    print(f"  ...and the SAME 1->2 pip step at mv=4 must cost LESS than at mv=2:  "
          f"{'PASS' if flat4 else 'FAIL (penalty is density, not count)'}")
    print(f"  hybrid pips 0..3  " + " ".join(f"{v:+.2f}" for v in hy) +
          f"   {'PASS' if hy[-1] > hy[0] else 'FAIL (hybrid is a castability BONUS)'}")

    print("\n  body shape at fixed mana value -- square stats should win at each mass:")
    body_ok = True
    for mass in (4, 6, 8):
        row = [(p, mass - p) for p in range(mass + 1)]
        ys = [predict("Flying", cast_of(power=p, tough=t)) for p, t in row]
        best = row[int(np.argmax(ys))]
        square = abs(best[0] - best[1]) <= 1
        body_ok &= square
        print(f"    mass {mass}: " + "  ".join(f"{p}/{t}:{y:+.2f}" for (p, t), y in zip(row, ys)) +
              f"   peak {best[0]}/{best[1]} {'PASS' if square else 'FAIL'}")

    # ---------------------------------------------------------------- 3. held-out r
    print("\n=== [3] HELD-OUT-CARD FIT (the trade-off) ===")
    features = CardFeatureTable(args.catalog)
    n2o = build_name_to_oracle(args.catalog, features)
    segments = {c.get("name", ""): c.get("segment", "")
                for c in json.loads(args.catalog.read_text(encoding="utf-8"))}
    _, va = load_targets(args.strength, n2o, args.val_fraction, args.seed, segments)
    ev = strength_eval(enc, tok, head, va, ck["max_len"], device)
    msg = "  ".join(f"{t}: r={ev[t][0]:+.3f} R2={ev[t][1]:+.3f}" for t in TARGETS if t in ev)
    mean_r = float(np.mean([ev[t][0] for t in TARGETS if t in ev]))
    print(f"  {len(va)} held-out cards   {msg}")
    print(f"  mean r {mean_r:+.3f}  vs baseline {args.baseline_r:+.3f}  "
          f"({'PASS' if mean_r >= args.baseline_r else 'REGRESSED -- report the frontier'})")

    print("\n=== SUMMARY ===")
    print(f"  quantity monotonicity : {'PASS' if ok_all else 'FAIL'}")
    print(f"  castability signs     : {'PASS' if (mv[-1] < mv[0] and sp[-1] < sp[0] and hy[-1] > hy[0]) else 'FAIL'}")
    print(f"  square-stat body      : {'PASS' if body_ok else 'FAIL'}")
    print(f"  held-out mean r       : {mean_r:+.3f} (baseline {args.baseline_r:+.3f})")


if __name__ == "__main__":
    main()
