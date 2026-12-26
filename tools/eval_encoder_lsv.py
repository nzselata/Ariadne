"""Measure how much card-strength information a text encoder carries, on HELD-OUT SETS.

This is the ruler the embedding work was missing. In-corpus validation cannot see the failure that
matters: `castability-anchor-null-on-draft` found three arms indistinguishable on 200k held-out FDN
picks, and they are indeed indistinguishable -- because FDN is in-corpus, where a free encoder can
learn the mapping from data. The question is what survives to sets the model never saw.

Target: LSV's set-review grades (`data/lsv/ratings.jsonl`), thousands of nonland cards over many sets
from ONE consistent rater, many of them absent from 17lands entirely.

Two design choices carry the whole result:

  LEAVE-ONE-SET-OUT, not a random card split. A within-set split lets the probe memorise a format's
  power level, which is exactly the generalisation being measured. Grades are set-relative, so the
  target is centred per set and scored per set.

  RANK-MATCHED via SVD. Comparing a 256-d embedding against 768-d DistilBERT or 476-d bag-of-words at
  full rank measures capacity, not content -- and can get the ordering backwards: a representation
  can lead at low rank and trail at high rank because it barely gains across an 8x capacity
  increase where BoW keeps gaining. The SLOPE of this
  curve is the diagnostic: a flat curve means the encoder has saturated and the ceiling is the
  training objective, not the architecture.

Baselines are not optional here. Bag-of-words is the floor a learned text model must clear, and it
was not being cleared.

Usage:
    .venv\\Scripts\\python.exe -m tools.eval_encoder_lsv \
        --ckpt checkpoints/light_script/checkpoint-best.pt \
        --ckpt checkpoints/textmatched/free/checkpoint-best.pt --baselines
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.card_features import CardFeatureTable            # noqa: E402
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer  # noqa: E402
from mtg_embed.parse import oracle_text_only                        # noqa: E402
from mtg_embed.script_features import ScriptFeatureTable            # noqa: E402

I_TYPES = 15
ALPHAS = (1.0, 10.0, 100.0)
# 512 added for the raw-script arm: it is 1036-d, and the whole point of the rank sweep is that
# a wider representation must be compared at MATCHED rank. Arms narrower than a rank print --.
RANKS = (32, 64, 128, 256, 512)


def spearman(a, b):
    def rk(x):
        r = np.empty(len(x), float)
        r[np.argsort(x)] = np.arange(len(x))
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        s = np.zeros(len(cnt))
        np.add.at(s, inv, r)
        return (s / cnt)[inv]          # average ties: the 0-5 grade scale is heavily tied
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def loso(X, y, sets, alpha):
    """Leave-one-set-out ridge -> (mean per-set Spearman, per-set list)."""
    out = []
    for s in sorted(set(sets)):
        te = sets == s
        A = X[~te]
        mu = A.mean(0)
        A = A - mu
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ y[~te])
        pred = (X[te] - mu) @ w
        if len(pred) > 5:
            out.append(spearman(pred, y[te]))
    return float(np.mean(out)), out


def svd_to(X, k):
    Xc = X - X.mean(0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :k] * S[:k]


def best_loso(X, y, sets):
    """Best over the alpha grid. Reported rather than tuned per-arm on a holdout: the grid is the
    same for every representation, so no arm gets an advantage from selection."""
    return max(loso(X, y, sets, a)[0] for a in ALPHAS)


def load_encoder(path: Path, device):
    """Encoder-only load: works for strength checkpoints AND for script-pretrained ones, which have
    no StrengthHead at all."""
    ck = torch.load(path, map_location=device, weights_only=False)
    tok = MtgTokenizer(ck["vocab"], numeric=bool(ck.get("numeric", False)))
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ck["embedding_dim"],
                           d_model=ck["d_model"], n_layers=ck["n_layers"],
                           max_len=ck["max_len"], numeric_channel=tok.numeric).to(device).eval()
    enc.load_state_dict(ck["encoder_state_dict"])
    return ck, tok, enc


def embed(ck, tok, enc, texts, device, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            out.append(enc(tok.batch(texts[i:i + bs], ck["max_len"], device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, action="append", default=[],
                    help="encoder checkpoint; repeat for several")
    ap.add_argument("--ratings", type=Path, default=ROOT / "data/lsv/ratings.jsonl")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--baselines", action="store_true",
                    help="add bag-of-words and raw DistilBERT reference curves")
    ap.add_argument("--min-cards", type=int, default=40)
    ap.add_argument("--scripts", action="store_true",
                    help="add the RAW Forge-script representation (mtg_embed.script_features): "
                         "the labels the parse encoder is trained to predict, used directly. "
                         "This is the arm that asks whether the learned text model is earning "
                         "its keep, or just approximating data we already have.")
    ap.add_argument("--script-min-cards", type=int, default=5,
                    help="label frequency floor for --scripts (see script_features)")
    ap.add_argument("--script-ablate", action="store_true",
                    help="with --scripts, isolate the WORD COUNT: add a scripts-without-words arm "
                         "and report word-count-alone. Without this the word count rides along "
                         "inside the scripts arm and a gain cannot be attributed to the labels.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    seg = {c["name"]: c.get("segment", "")
           for c in json.load(args.catalog.open(encoding="utf-8"))}

    by_set = collections.defaultdict(dict)
    for line in args.ratings.open(encoding="utf-8"):
        d = json.loads(line)
        by_set[d["set"]][d["card"]] = float(d["grade"])

    names, ys, ss = [], [], []
    for sc in sorted(by_set):
        g = by_set[sc]
        keep = [n for n in sorted(g)
                if feats.resolve_name(n) is not None and feats.vector(n)[I_TYPES] == 0]
        if len(keep) < args.min_cards:
            continue
        yy = np.array([g[n] for n in keep])
        names += keep
        ys.append(yy - yy.mean())        # per-set centred: grades are only comparable within a set
        ss += [sc] * len(keep)
    y, sets = np.concatenate(ys), np.array(ss)
    texts = [oracle_text_only(seg.get(n, "")) for n in names]
    S = np.stack([feats.vector(n) for n in names]).astype(np.float64)
    print(f"{len(names)} nonland cards across {len(set(ss))} sets\n")

    reps: dict[str, np.ndarray] = {}
    for p in args.ckpt:
        if not p.exists():
            print(f"  [missing: {p}]")
            continue
        ck, tok, enc = load_encoder(p, device)
        reps[p.parent.name] = embed(ck, tok, enc, texts, device)

    if args.scripts:
        sft = ScriptFeatureTable(min_cards=args.script_min_cards)
        print(f"  forge scripts: {sft.layout()}")
        # texts= the SAME oracle_text_only strings every other arm is scored on, so the word
        # count is measured on identical input rather than on the script file's own copy.
        SM = sft.matrix(names, texts).astype(np.float64)
        reps["forge scripts"] = SM
        _WORDS = SM[:, [sft.i_words]]
        if args.script_ablate:
            # The same matrix with the word-count column zeroed -- identical rank budget, identical
            # columns otherwise, so any difference is that one feature and nothing else.
            no_words = SM.copy()
            no_words[:, sft.i_words] = 0.0
            reps["scripts -words"] = no_words

    if args.baselines:
        tokb = MtgTokenizer.build([oracle_text_only(c.get("segment", ""))
                                   for c in json.load(args.catalog.open(encoding="utf-8"))],
                                  numeric=False)
        B = np.zeros((len(texts), tokb.vocab_size))
        for i, t in enumerate(texts):
            for tid in set(tokb.encode(t, 64)):
                if 0 <= tid < tokb.vocab_size:
                    B[i, tid] = 1.0
        reps["bag-of-words"] = B[:, B.sum(0) >= 5]
        try:
            from transformers import AutoModel, AutoTokenizer
            dt = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            dm = AutoModel.from_pretrained("distilbert-base-uncased").to(device).eval()
            outs = []
            with torch.no_grad():
                for i in range(0, len(texts), 128):
                    e = dt(texts[i:i + 128], padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(device)
                    h = dm(**e).last_hidden_state
                    m = e["attention_mask"].unsqueeze(-1).to(h.dtype)
                    outs.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
            reps["raw distilbert"] = np.concatenate(outs).astype(np.float64)
        except Exception as e:
            print(f"  [distilbert skipped: {type(e).__name__}: {e}]")

    print(f"structured only (34-d): {best_loso(S, y, sets):+.3f}")
    if args.scripts and args.script_ablate:
        # Scalars, not rows in the rank table: a 1-d feature is narrower than every rank in the
        # sweep and would print `--` on every row, which reads as "not measured".
        print(f"word count only (1-d):   {best_loso(_WORDS, y, sets):+.3f}")
        print(f"word count + structured: {best_loso(np.concatenate([_WORDS, S], 1), y, sets):+.3f}")
    print()
    for title, add_struct in (("TEXT ONLY", False), ("TEXT + STRUCTURED (what the nets consume)", True)):
        print(f"{title} -- mean per-set Spearman, leave-one-set-out, rank-matched")
        print(f"  {'rank':<6}" + "".join(f"{k:>18}" for k in reps))
        for k in RANKS:
            cells = []
            for X in reps.values():
                if X.shape[1] < k:
                    cells.append(f"{'--':>18}")
                    continue
                Z = svd_to(X, k)
                if add_struct:
                    Z = np.concatenate([Z, S], 1)
                cells.append(f"{best_loso(Z, y, sets):>+18.3f}")
            print(f"  {k:<6}" + "".join(cells))
        # FULL rank, untruncated. Without it a wide arm is only ever seen through an SVD, and the
        # question "what does this representation score as it actually is" goes unanswered -- which
        # matters most for the arm we would ship, where the SVD is a step we would rather not add.
        cells = []
        for X in reps.values():
            Z = np.concatenate([X, S], 1) if add_struct else X
            cells.append(f"{best_loso(Z, y, sets):>+18.3f}")
        print(f"  {'full':<6}" + "".join(cells))
        print("  " + " ".join(f"({k}: {X.shape[1]}d)" for k, X in reps.items()))
        print()
    # The slope 32->256 is the saturation diagnostic; print it explicitly so it is not eyeballed.
    print("saturation (rank 256 minus rank 32, text only) -- flat means the objective is the ceiling")
    for name, X in reps.items():
        if X.shape[1] >= 256:
            lo = best_loso(svd_to(X, 32), y, sets)
            hi = best_loso(svd_to(X, 256), y, sets)
            print(f"  {name:<20} {lo:+.3f} -> {hi:+.3f}   delta {hi-lo:+.3f}")


if __name__ == "__main__":
    main()
