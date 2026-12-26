"""Counterfactual sweeps on the strength-trained encoder: does it price MV, P/T and card type sanely?

Takes real cards, perturbs ONE structured attribute at a time (holding the card's text embedding
fixed), and reads the predicted strength off the head trained in mtg_embed/train_light_strength.py.
Because the same text embedding is reused across the sweep, every difference reported is caused by
the swept attribute alone -- this is a counterfactual, not a correlation across different cards.

WHAT COUNTS AS A PASS
  MV      -- should slope DOWN. In limited, a card that costs more must do more to break even; the
             17lands scale is built from real games where an expensive card is often stranded.
             (Careful: this is NOT "expensive cards are bad", it is "cost held against fixed text".)
  P/T     -- should slope UP, and power should matter at least as much as toughness.
  type    -- planeswalker should price at the top (limited bombs). Read the rest as description,
             NOT as a scoreboard.

*** DO NOT USE instant-vs-sorcery AS A VALIDITY TEST -- it is NOT IDENTIFIED IN THIS DATA. ***
The intuition ("the same effect at instant speed is strictly better") requires observing the same
effect at both speeds, which essentially never happens. So the type bit is a proxy for EFFECT CLASS,
not timing: in limited, sorceries are the bombs and sweepers while instants are mostly cheap combat
tricks. On the raw targets with no network involved (strength ~ MV + is_instant), the is_instant
coefficient is small and mixed in sign across targets, and where it is significant it FAVOURS
sorceries. The network reproduces those signs, so a "wrong" answer here is the model being faithful
to the data, not a defect. The same holds for toughness.
Always re-check a surprising sweep against the model-free OLS before calling it a model failure.

The sweep varies the STRUCTURED vector, not the text, because the encoder never sees cost/type/P-T:
`oracle_text_only` strips them out and card_features.py supplies them (layout comment at
card_features.py:286). Sweeping the text would silently change nothing on these axes.

    python -m tools.sweep_strength
    python -m tools.sweep_strength --target ata --n-cards 400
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
from mtg_embed.train_light_strength import TARGETS, StrengthHead

ROOT = Path(__file__).resolve().parent.parent

# indices into the structured vector (see card_features.py:286)
I_CMC, I_GENERIC = 0, 1
I_PIPS = 2                  # 6 -> WUBRGC
I_TYPES = 15                # 7 -> land, creature, instant, sorcery, enchantment, artifact, planeswalker
TYPE_NAMES = ["land", "creature", "instant", "sorcery", "enchantment", "artifact", "planeswalker"]
I_POWER, I_TOUGH = 23, 24


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/light_strength/checkpoint-best.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--target", default="gih", choices=list(TARGETS))
    ap.add_argument("--n-cards", type=int, default=600, help="real cards averaged over per sweep point")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(ck)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ck["embedding_dim"], d_model=ck["d_model"],
                           n_layers=ck["n_layers"], max_len=ck["max_len"]).to(device).eval()
    enc.load_state_dict(ck["encoder_state_dict"])
    head = StrengthHead(ck["embedding_dim"]).to(device).eval()
    head.load_state_dict(ck["strength_head_state_dict"])
    ti = TARGETS.index(args.target)
    print(f"{args.ckpt.name}: step {ck['step']}, val mean r={ck.get('val_mean_r'):+.3f}  "
          f"sweeping target '{args.target}'", flush=True)

    feats = CardFeatureTable(args.catalog)
    seg = {c["name"]: c.get("segment", "") for c in json.load(args.catalog.open(encoding="utf-8"))}
    names = [json.loads(l)["card"] for l in args.strength.open(encoding="utf-8")]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(names)

    # keep NONLAND cards only: lands have no cost/P-T to sweep and would flatten every curve
    base = []
    for nm in names:
        v = feats.vector(nm)
        if v[I_TYPES] > 0:            # land
            continue
        base.append((nm, v.copy()))
        if len(base) >= args.n_cards:
            break
    texts = [oracle_text_only(seg.get(nm, "")) for nm, _ in base]
    with torch.no_grad():
        emb = enc(tok.batch(texts, ck["max_len"], device))
    V = np.stack([v for _, v in base])
    print(f"{len(base)} nonland cards; mean MV {10*V[:,I_CMC].mean():.2f}, "
          f"{100*V[:,I_TYPES+1].mean():.0f}% creatures", flush=True)

    def predict(mod):
        """mod(V_copy) mutates a copy of the structured matrix; -> mean predicted strength."""
        W = V.copy()
        mod(W)
        with torch.no_grad():
            p = head(emb, torch.tensor(W, dtype=torch.float32, device=device))
        return float(p[:, ti].mean().item())

    def sweep(title, note, values, mod, fmt="{:>5}"):
        print(f"\n=== {title} ===\n    {note}")
        out = [(v, predict(lambda W, v=v: mod(W, v))) for v in values]
        b = out[len(out) // 2][1]
        for v, y in out:
            bar = int(abs(y - b) * 40)
            print(f"  {fmt.format(v)}  {y:+7.3f}  {'delta ' + f'{y-b:+.3f}':>14s}  "
                  f"{('+' if y >= b else '-') * min(bar, 46)}")
        ys = np.array([y for _, y in out]); xs = np.array([float(v) for v, _ in out])
        print(f"    slope {np.polyfit(xs, ys, 1)[0]:+.4f} per unit   "
              f"range {ys.max()-ys.min():.3f}   monotonic: {bool(np.all(np.diff(ys) <= 1e-6) or np.all(np.diff(ys) >= -1e-6))}")
        return out

    def set_mv(W, mv):
        # move total cost, keeping the coloured pips fixed so only GENERIC absorbs the change
        pips = W[:, I_PIPS:I_PIPS + 6].sum(1)
        W[:, I_CMC] = mv / 10.0
        W[:, I_GENERIC] = np.maximum(mv - pips, 0) / 10.0

    sweep("MANA VALUE", "same text, same pips; generic absorbs the cost change",
          list(range(0, 11)), set_mv, "MV {:>2}")

    cre = V[:, I_TYPES + 1] > 0
    print(f"\n(P/T sweeps restricted to the {int(cre.sum())} real creatures)")

    def set_pow(W, p):
        W[cre, I_POWER] = p / 10.0

    def set_tou(W, t):
        W[cre, I_TOUGH] = t / 10.0

    sweep("POWER", "creatures only, toughness untouched", list(range(0, 11)), set_pow, "P {:>2}")
    sweep("TOUGHNESS", "creatures only, power untouched", list(range(0, 11)), set_tou, "T {:>2}")

    print("\n=== CARD TYPE (one-hot replaced; text and cost held fixed) ===")
    print("    descriptive only -- the type bit proxies EFFECT CLASS, not timing (see module docstring)")
    res = {}
    for j, tn in enumerate(TYPE_NAMES):
        def mod(W, j=j):
            W[:, I_TYPES:I_TYPES + 7] = 0.0
            W[:, I_TYPES + j] = 1.0
            if tn != "creature":
                W[:, I_POWER] = 0.0
                W[:, I_TOUGH] = 0.0
        res[tn] = predict(mod)
    for tn, y in sorted(res.items(), key=lambda kv: -kv[1]):
        print(f"  {tn:14s} {y:+7.3f}")
    print(f"\n  instant - sorcery = {res['instant'] - res['sorcery']:+.4f}  "
          f"(NOT a pass/fail signal -- unidentified, see module docstring)")


if __name__ == "__main__":
    main()
