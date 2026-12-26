"""Pretrain LightCardEncoder to PARSE oracle text into Forge's card script.

WHY
---
The encoder saturates: it leads bag-of-words at small rank on held-out-set card ranking but barely
improves at rank 256, where bag-of-words keeps gaining. Its 256 dims carry far fewer dims of
information because every objective it has ever had -- contrastive co-play,
pick-vs-pass rate, card strength -- is ~ONE SCALAR PER CARD. Nothing asks it to represent what the
text means, so it learns which words appear on cards that win, which is what a bag of words already
encodes more directly.

This target asks for the meaning. `tools/build_card_script_targets.py` extracts ~400 label
dimensions per card from Forge's human-authored scripts:

    effect verbs (121)  trigger/static/replacement modes (64)  keywords (113)
    direction (49)      numeric parameters (50, as presence + magnitude)

Being high-dimensional is half the point; being OUTCOME-INDEPENDENT is the other half. The task
cannot be satisfied by memorising which words appear on winners, and it covers the many cards with no
17lands data -- the pre-FIRE population where the strength model's ranking currently inverts.

The two failures it targets directly:
  * DIRECTION. Phyrexian Arena is `LoseLife | Defined$ You`; Sign in Blood is `Defined$ Targeted`.
    An outcome-trained encoder can score adding "and you lose 1 life" as a BONUS.
  * MAGNITUDE. Those same cards are `LifeAmount$ 1` and `LifeAmount$ 2`. An outcome-trained encoder
    barely moves between 1 life and 3 life.

Numeric magnitudes are regressed in log1p space and scored by correlation, not accuracy, so the
metric reports whether ordering is learned rather than whether an exact integer was hit.

Output is a checkpoint `mtg_embed/train_light_strength.py --init-from` accepts: the tokenizer is
built from the catalog exactly as that trainer builds it, so the vocab matches and the warm start is
not silently refused.

Usage:
    .venv\\Scripts\\python.exe -m mtg_embed.train_light_script \
        --scripts data/card_scripts.jsonl --steps 30000 --batch 256 \
        --out checkpoints/light_script/checkpoint-best.pt
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.card_features import CardFeatureTable            # noqa: E402
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer  # noqa: E402
from mtg_embed.parse import oracle_text_only                        # noqa: E402

# "flags" added after As Foretold / Fires of Invention exposed the gap: boolean fields on a
# large share of cards were dropped by the numeric-only param regex, including the MayPlay family
# that IS the shared "cast it for free" mechanic.
SET_FIELDS = ("verbs", "trigs", "kws", "dirs", "flags")


def stable_hash(s: str) -> float:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mean per-label AUC over labels that actually vary in this split.

    AUC, not F1: these labels are heavily imbalanced (most cards have none of a given verb), so a
    threshold metric would be dominated by the majority class and would move with calibration rather
    than with ranking.
    """
    aucs = []
    for j in range(y.shape[1]):
        yj = y[:, j]
        n1 = yj.sum()
        if n1 == 0 or n1 == len(yj):
            continue
        r = np.empty(len(yj), float)
        r[np.argsort(p[:, j])] = np.arange(len(yj))
        aucs.append((r[yj == 1].mean() - (n1 - 1) / 2) / (len(yj) - n1))
    return float(np.mean(aucs)) if aucs else float("nan")


class ScriptHeads(nn.Module):
    """One linear head per label group, plus presence+magnitude for numeric parameters.

    *** THE HEADS SEE THE STRUCTURED VECTOR; THE ENCODER DOES NOT. ***
    Mana cost / P-T / type alone already predict much of this target -- a card with a big body and
    combat words is obviously a creature. Without that vector as a CONTROL the encoder earns
    gradient for re-deriving facts every downstream consumer already has from card_features.py,
    which would improve text-only ranking while leaving text+structured flat.

    Handing the structured vector to the HEADS ONLY makes text responsible for the RESIDUAL: the
    encoder is rewarded only for what cost and body cannot explain. Same fixed-effects logic the
    rate-axis estimator uses with text clusters. The embedding itself stays text-only, which is the
    point -- it should represent what the card DOES, not carry a copy of its mana cost.
    """

    def __init__(self, emb_dim: int, sizes: dict[str, int], n_num: int, hidden: int = 512,
                 feature_dim: int = 0):
        super().__init__()
        self.feature_dim = feature_dim
        self.trunk = nn.Sequential(nn.Linear(emb_dim + feature_dim, hidden), nn.GELU())
        self.sets = nn.ModuleDict({k: nn.Linear(hidden, n) for k, n in sizes.items() if n})
        # magnitude is a SEPARATE output from presence: a card that has no NumDmg must not be
        # trained to regress a value, and a card that has one must be scored on the value alone
        self.num_present = nn.Linear(hidden, n_num) if n_num else None
        self.num_value = nn.Linear(hidden, n_num) if n_num else None

    def forward(self, emb, feats=None):
        if self.feature_dim:
            if feats is None:
                raise ValueError("heads were built with a structured control but got feats=None")
            emb = torch.cat([emb, feats], dim=-1)
        h = self.trunk(emb)
        out = {k: m(h) for k, m in self.sets.items()}
        if self.num_present is not None:
            out["num_present"] = self.num_present(h)
            out["num_value"] = self.num_value(h)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts.jsonl")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "checkpoints/light_script/checkpoint-best.pt")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--numeric-text", action="store_true", default=True)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--struct-control", action="store_true",
                    help="give the heads the structured vector so text earns only the residual. "
                         "OFF by default because it measured worse on held-out-set card ranking "
                         "and flattened the saturation slope. The redundancy it "
                         "removes is not waste -- learning that a big body with combat words is "
                         "a creature is structure that organises the space.")
    ap.add_argument("--value-weight", type=float, default=1.0,
                    help="weight on the magnitude regression; magnitude blindness is the thing "
                         "this pretraining is meant to fix, so it is not a throwaway term")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    rows = [json.loads(l) for l in args.scripts.open(encoding="utf-8")]
    print(f"{len(rows)} cards with scripts", flush=True)

    # Vocab must be built the SAME way train_light_strength builds it, or --init-from silently
    # refuses the warm start and this whole run is wasted.
    cat = json.load(args.catalog.open(encoding="utf-8"))
    tok = MtgTokenizer.build([oracle_text_only(c.get("segment", "")) for c in cat],
                             numeric=args.numeric_text)
    print(f"tokenizer vocab: {tok.vocab_size}  numeric={tok.numeric}", flush=True)

    counts = {k: collections.Counter() for k in SET_FIELDS}
    numc: collections.Counter = collections.Counter()
    for r in rows:
        for k in SET_FIELDS:
            counts[k].update(r[k])
        numc.update(r["nums"].keys())
    labels = {k: sorted(t for t, n in counts[k].items() if n >= args.min_count) for k in SET_FIELDS}
    num_keys = sorted(t for t, n in numc.items() if n >= args.min_count)
    idx = {k: {t: i for i, t in enumerate(v)} for k, v in labels.items()}
    nidx = {t: i for i, t in enumerate(num_keys)}
    total_dims = sum(len(v) for v in labels.values()) + len(num_keys)
    print("label space: " + ", ".join(f"{k} {len(v)}" for k, v in labels.items())
          + f", nums {len(num_keys)}  -> {total_dims} dims", flush=True)

    feats_tbl = CardFeatureTable(args.catalog)
    texts = [r["text"] for r in rows]
    SV = np.stack([feats_tbl.vector(r["name"]) if feats_tbl.resolve_name(r["name"]) is not None
                   else np.zeros(feats_tbl.dim, np.float32) for r in rows]).astype(np.float32)
    fdim = SV.shape[1] if args.struct_control else 0
    print(f"structured control: {str(fdim)+chr(45)+chr(100) if args.struct_control else 'OFF (default; measured better)'}",
          flush=True)
    Y = {k: np.zeros((len(rows), len(labels[k])), np.float32) for k in SET_FIELDS}
    NP_ = np.zeros((len(rows), len(num_keys)), np.float32)
    NV = np.zeros((len(rows), len(num_keys)), np.float32)
    for i, r in enumerate(rows):
        for k in SET_FIELDS:
            for t in r[k]:
                if t in idx[k]:
                    Y[k][i, idx[k][t]] = 1.0
        for t, v in r["nums"].items():
            if t in nidx:
                NP_[i, nidx[t]] = 1.0
                NV[i, nidx[t]] = np.log1p(max(float(v), 0.0))

    va = np.array([stable_hash(r["name"]) < args.val_fraction for r in rows])
    tr_i, va_i = np.where(~va)[0], np.where(va)[0]
    print(f"{len(tr_i)} train cards / {len(va_i)} held-out cards", flush=True)

    enc = LightCardEncoder(tok.vocab_size, embedding_dim=args.embedding_dim, d_model=args.d_model,
                           n_layers=args.n_layers, max_len=args.max_len,
                           numeric_channel=tok.numeric).to(device)
    heads = ScriptHeads(args.embedding_dim, {k: len(v) for k, v in labels.items()},
                        len(num_keys), feature_dim=fdim).to(device)
    params = list(enc.parameters()) + list(heads.parameters())
    print(f"encoder {sum(p.numel() for p in enc.parameters())/1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.steps)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed)

    def batch_of(ii):
        b = tok.batch([texts[i] for i in ii], args.max_len, device)
        y = {k: torch.tensor(Y[k][ii], device=device) for k in SET_FIELDS}
        f = None if not fdim else torch.tensor(SV[ii], device=device)
        return b, y, (torch.tensor(NP_[ii], device=device), torch.tensor(NV[ii], device=device)), f

    def evaluate():
        enc.eval(); heads.eval()
        outs = collections.defaultdict(list)
        with torch.no_grad():
            for s in range(0, len(va_i), 512):
                ii = va_i[s:s + 512]
                b, _, _, f = batch_of(ii)
                o = heads(enc(b), f)
                for k, v in o.items():
                    outs[k].append(v.float().cpu().numpy())
        enc.train(); heads.train()
        P = {k: np.concatenate(v) for k, v in outs.items()}
        res = {k: macro_auc(Y[k][va_i], P[k]) for k in SET_FIELDS}
        if num_keys:
            res["nums(presence)"] = macro_auc(NP_[va_i], P["num_present"])
            # magnitude scored ONLY where the parameter is present, by correlation -- the question
            # is whether 1 < 2 < 3 is ordered, not whether the integer is hit exactly
            cs = []
            for j in range(len(num_keys)):
                m = NP_[va_i, j] == 1
                if m.sum() >= 20 and NV[va_i][m, j].std() > 1e-6:
                    cs.append(np.corrcoef(P["num_value"][m, j], NV[va_i][m, j])[0, 1])
            res["nums(magnitude r)"] = float(np.mean(cs)) if cs else float("nan")
        return res

    best, best_step, since = -1e9, 0, 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        ii = rng.choice(tr_i, size=min(args.batch, len(tr_i)), replace=False)
        b, y, (npres, nval), f = batch_of(ii)
        emb = enc(b)
        o = heads(emb, f)
        loss = sum(bce(o[k], y[k]) for k in SET_FIELDS if len(labels[k]))
        if num_keys:
            loss = loss + bce(o["num_present"], npres)
            m = npres > 0
            if m.any():
                loss = loss + args.value_weight * nn.functional.smooth_l1_loss(
                    o["num_value"][m], nval[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate()
            # selection score: mean of the ranking AUCs plus magnitude correlation, so a run that
            # nails common verbs but stays magnitude-blind cannot look best
            score = float(np.nanmean([r[k] for k in SET_FIELDS]
                                     + [r.get("nums(presence)", np.nan),
                                        r.get("nums(magnitude r)", np.nan)]))
            flag = ""
            if score > best:
                best, best_step, since = score, step, 0
                torch.save({"step": step, "encoder_state_dict": enc.state_dict(),
                            "heads_state_dict": heads.state_dict(), "vocab": tok.vocab,
                            "numeric": tok.numeric, "embedding_dim": args.embedding_dim,
                            "d_model": args.d_model, "n_layers": args.n_layers,
                            "max_len": args.max_len, "light": True, "labels": labels,
                            "num_keys": num_keys, "val_score": score,
                            "struct_control": bool(fdim)}, args.out)
                flag = " *best*"
            else:
                since += 1
            print(f"step {step:>6}  loss={loss.item():.4f}  " +
                  "  ".join(f"{k}={r[k]:.3f}" for k in r) + f"  score={score:.4f}{flag}",
                  flush=True)
            if since >= args.patience:
                print(f"early stop: no improvement in {args.patience} evals "
                      f"(best {best:.4f} @ {best_step})", flush=True)
                break
    print(f"best score {best:.4f} @ step {best_step} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
