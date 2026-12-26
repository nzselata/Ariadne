"""Does the TEXT embedding carry card strength, or is it all cost/body?

The MV/P-T sweeps in tools/sweep_strength.py vary the STRUCTURED vector while holding the text
embedding fixed, so by construction they say nothing about what the text contributes. This asks the
question they cannot: on the SAME held-out-card split, how far do you get from

    structured features alone (34-d: cost, pips, type flags, P/T)
    text embedding alone     (256-d from the light encoder)
    both

Ridge regression on frozen inputs, so the comparison is about INFORMATION CONTENT, not about who
optimises better. lambda is chosen on an inner split of the training cards only -- never on the
held-out cards -- so no arm gets to peek.

Read it as: if `both` ~= `structured`, the text is contributing nothing and the model is a
cost-and-body calculator. If `text` alone is well above zero AND `both` > `structured`, the text is
carrying real signal that the structured vector does not already encode.

CAVEAT on the strength-tuned encoder: it was trained to make text predictive of strength, so its
embedding is not a neutral text representation. It never saw the HELD-OUT cards' labels, so the
numbers are honest out-of-sample -- but "text helps" here means "text as shaped by this training",
not "raw oracle text inherently predicts power". The --plain-encoder arm (a contrastive/pick-pass
encoder that never saw a strength label) is the neutral version of the same question.

    python -m tools.ablate_text_vs_structured
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_functional import build_name_to_oracle
from mtg_embed.train_light_strength import TARGETS, load_targets

ROOT = Path(__file__).resolve().parent.parent


def ridge_fit(X, y, lam):
    n, d = X.shape
    A = X.T @ X + lam * np.eye(d)
    return np.linalg.solve(A, X.T @ y)


def fit_eval(Xtr, ytr, Xva, yva, lams=(1e-2, 1e-1, 1, 10, 100, 1000, 1e4)):
    """Standardise, pick lambda on an inner split of TRAIN, refit on all train, score on val."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xva = np.hstack([Xva, np.ones((len(Xva), 1))])
    cut = int(len(Xtr) * 0.8)
    best, best_lam = -np.inf, lams[0]
    for lam in lams:
        b = ridge_fit(Xtr[:cut], ytr[:cut], lam)
        p = Xtr[cut:] @ b
        s = -float(((p - ytr[cut:]) ** 2).mean())
        if s > best:
            best, best_lam = s, lam
    b = ridge_fit(Xtr, ytr, best_lam)
    p = Xva @ b
    r = float(np.corrcoef(p, yva)[0, 1])
    r2 = 1.0 - float(((p - yva) ** 2).sum() / ((yva - yva.mean()) ** 2).sum())
    return r, r2, best_lam


def embed_all(ckpt_path, texts, device, batch=512):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(ck)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ck["embedding_dim"], d_model=ck["d_model"],
                           n_layers=ck["n_layers"], max_len=ck["max_len"]).to(device).eval()
    enc.load_state_dict(ck["encoder_state_dict"])
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            out.append(enc(tok.batch(texts[i:i + batch], ck["max_len"], device)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/light_strength/checkpoint-best.pt")
    ap.add_argument("--plain-encoder", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt",
                    help="an encoder that never saw a strength label (neutral text arm)")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42, help="MUST match the training run's seed to reuse its split")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = CardFeatureTable(args.catalog)
    name_to_oracle = build_name_to_oracle(args.catalog, features)
    tr, va = load_targets(args.strength, name_to_oracle, args.val_fraction, args.seed)
    print(f"{len(tr)} train cards / {len(va)} held-out cards (same split as training, seed {args.seed})",
          flush=True)

    texts = [r[1] for r in tr] + [r[1] for r in va]
    S = np.stack([r[2] for r in tr] + [r[2] for r in va])
    Y = np.stack([r[3] for r in tr] + [r[3] for r in va])
    W = np.stack([r[4] for r in tr] + [r[4] for r in va])
    ntr = len(tr)

    arms = {"structured (34-d)": S}
    for tag, p in (("strength-tuned", args.ckpt), ("plain (no strength label)", args.plain_encoder)):
        if not p.exists():
            print(f"  (skipping {tag}: {p} missing)")
            continue
        try:
            E = embed_all(p, texts, device)
        except Exception as e:
            print(f"  (skipping {tag}: {type(e).__name__}: {e} -- likely a stale vocab after the "
                  f"catalog rebuild)")
            continue
        arms[f"text only, {tag}"] = E
        arms[f"text+struct, {tag}"] = np.hstack([E, S])

    print()
    for ti, t in enumerate(TARGETS):
        m = W[:, ti] > 0
        mtr = m[:ntr]; mva = m[ntr:]
        print(f"=== target {t}  ({int(mtr.sum())} train / {int(mva.sum())} held-out cards) ===")
        base = None
        for name, X in arms.items():
            r, r2, lam = fit_eval(X[:ntr][mtr], Y[:ntr][mtr, ti], X[ntr:][mva], Y[ntr:][mva, ti])
            if base is None:
                base = r
            print(f"  {name:34s} r={r:+.3f}  R2={r2:+.3f}   (lam={lam:g}"
                  f"{'' if name.startswith('structured') else f', {r-base:+.3f} vs structured'})")
        print()


if __name__ == "__main__":
    main()
