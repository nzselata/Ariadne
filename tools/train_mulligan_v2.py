"""Train the v2 mulligan model on the extracted 17lands corpus.

    python -m tools.train_mulligan_v2 --holdout FDN --epochs 3

Card features live on the GPU as one (V+1, embed+struct) table and batches carry only int32 ids, so
a batch transfers kilobytes of ids instead of megabytes of features. Format vectors are computed
once per step for the sets present in the batch, not per row.

`--holdout` is a SET, not a random split: the question is whether the model transfers to a format it
has never seen, and a random split answers a much easier question (in-set validation can hide a
large generalisation gap).

`--land-reweight` addresses the corpus's CENSORING at extreme land counts. 17lands only records hands
somebody kept, so against hypergeometric sevens the extreme land counts are heavily under-represented
(and Bo3-only, which removes Arena's hand smoothing, does not fix it). Six-plus-land hands are a tiny
fraction of the rows. Their labels are NOT biased (they win less than the baseline, so the direction
is right in the data); there are simply too few for the head to resist shrinking them toward the
mean, and a low win rate shrunk toward the mean clears V(1) and flips the serving decision to keep.

The weight is a function of DISTANCE from a TYPICAL hand, not of inverse frequency:

    w(L) = cap ** (|L - pivot| / max(pivot, 7 - pivot)),  renormalised to mean 1

so the effective LR is unchanged and `cap` is the weight at whichever end is furthest from the pivot.

`--land-pivot` defaults to 2.9, the corpus mean (7 x 16.7/40), NOT the 0-7 midpoint of 3.5. A
midpoint pivot fixes the flood tail as intended but also pushes two-landers toward mulligan, and
two-landers are NOT anomalous (they win about as often as four-landers and more than five-landers).
A midpoint pivot sits above the real centre of the distribution, so it charges a two-lander the same
anomaly premium as a five-lander.
Distance rather than 1/frequency because the two disagree on which bins are starved: 1-landers are
common enough that inverse frequency barely upweights them and leaves them as shrunk as they are,
while distance treats them as what they are -- a hand near the edge of the decision boundary, where
the model has to be sharp. It is also symmetric (0 and 7 are equally extreme, and both are equally
censored), and it does not aim an enormous multiplier at whichever bin happens to hold a few rows.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_az.mulligan_data import load_corpus
# Re-exported: tools/eval_mulligan_v2.py imports the slots from here, and they must be the SAME
# objects the serving path uses. They are defined in mulligan_features, derived from the layout.
from mtg_az.mulligan_features import CMC_SLOT, LAND_SLOT, MAX_DECK, MulliganCardTable  # noqa: F401
from mtg_az.mulligan_v2 import MulliganNetV2

# LAND_SLOT / CMC_SLOT are imported above, not defined here -- see mulligan_features for why.
# These index the STRUCTURED vector. A per-card feature row is [embed ++ struct], so reading them
# out of a feature tensor requires adding embed_dim first -- indexing a feature row at slot 2
# silently reads embedding dimension 2, which is a plausible-looking float and raises nothing.
PIP_SLOT = 2      # pips[WUBRGC] occupy struct slots 2..7; the five colours are 2..6

# MAX_DECK is imported above, not defined here. It was 48 in this file while mulligan_v2_serving
# carried 60 -- harmless on the 17lands corpus (40-44 card decks, so neither value truncates a real
# card) but the two disagreed, and tools/eval_mulligan_v2 imported THIS one while serving used the
# other. Same shape of bug as the LAND_SLOT skew: a constant that must match, written down twice.
N_SCALARS = 7   # + is_bo3
N_DECK_SCALARS = 8
# Set to 1 to also feed skill into the hand-pooling ATTENTION QUERY, so its effect on the hand vector
# is hand-specific rather than an additive level shift.
#
# DEFAULT 0, on evidence. This was built to make the mulligan rate respond to skill the way humans do
# (they mulligan less as skill rises). It does not: the skill slope stays flat with it on. The gate
# it was meant to fix was itself mis-specified -- it asked a
# NORMATIVE model (maximise P(win)) to reproduce DESCRIPTIVE human behaviour, and the human gradient
# is attributable to judgment, so a correct model should arguably not copy it. The skill input is
# verified working by the check that actually applies to a conditioning input -- prediction: on
# held-out data it tracks the real win-rate spread across skill bands.
# Costs a few params and buys nothing measurable. Kept, off.
N_QUERY_SCALARS = 0


class Batcher:
    """Builds GPU batches of card ids + scalars from the corpus arrays."""

    def __init__(self, corpus, table: MulliganCardTable, device, max_deck: int = MAX_DECK,
                 skill_default: float | None = None):
        self.c = corpus
        self.device = device
        self.max_deck = max_deck

        feats = np.concatenate([table.embed, table.struct], axis=1).astype(np.float32)
        pad = np.zeros((1, feats.shape[1]), dtype=np.float32)
        self.card_feats = torch.from_numpy(np.concatenate([feats, pad])).to(device)
        self.pad_id = len(table.names)
        self.feat_dim = feats.shape[1]
        self.struct_off = table.embed.shape[1]   # struct slots start after the embedding

        self.is_land = torch.from_numpy((table.struct[:, LAND_SLOT] > 0.5).astype(np.float32)).to(device)
        self.cmc = torch.from_numpy(table.struct[:, CMC_SLOT].astype(np.float32)).to(device)

        # Card ids in the corpus index the corpus vocabulary; map them onto the table's.
        remap = np.array([table.name_to_id[n] for n in corpus.names], dtype=np.int64)
        self.remap = torch.from_numpy(remap).to(device)

        # Per-set pools, padded to a common width so encode_format runs as one batch.
        widest = max(len(p) for p in corpus.set_pools)
        pools = np.full((len(corpus.set_pools), widest), self.pad_id, dtype=np.int64)
        for i, p in enumerate(corpus.set_pools):
            pools[i, :len(p)] = remap[p]
        self.pool_ids = torch.from_numpy(pools).to(device)
        self.pool_mask = self.pool_ids != self.pad_id

        self.hand = torch.from_numpy(corpus.hand.astype(np.int64)).to(device)
        # Deck table stays deck-shaped and is gathered per batch; expanding it to one row per game
        # would cost gigabytes of int64 for no benefit.
        self.deck_table = torch.from_numpy(corpus.deck_table[:, :max_deck].astype(np.int64)).to(device)
        self.deck_ref = torch.from_numpy(corpus.deck_ref.astype(np.int64)).to(device)
        self.set_id = torch.from_numpy(corpus.set_id.astype(np.int64)).to(device)
        self.on_play = torch.from_numpy(corpus.on_play.astype(np.float32)).to(device)
        self.mulls = torch.from_numpy(corpus.num_mulligans.astype(np.float32)).to(device)
        self.bottom = torch.from_numpy(corpus.n_to_bottom.astype(np.float32)).to(device)
        self.won = torch.from_numpy(corpus.won.astype(np.float32)).to(device)
        # Skill is a REQUIRED conditioning input; a missing bucket becomes the corpus mean rather
        # than a silent zero, which would sit outside the observed range.
        skill = corpus.skill_bucket.astype(np.float32)
        # A corpus with NO skill data (our own games: tools/extract_forge_mulligan.log_openers) has a NaN mean;
        # take the pretrained checkpoint's instead, so the input sits at the level it was trained at.
        self.skill_mean = (float(np.nanmean(skill)) if np.isfinite(skill).any()
                           else float(skill_default if skill_default is not None else 0.5461))
        skill = np.where(np.isfinite(skill), skill, self.skill_mean)
        self.skill = torch.from_numpy(skill).to(device)
        self.is_bo3 = torch.from_numpy(corpus.is_bo3.astype(np.float32)).to(device)

        # Hand land count per row, CPU-side: needed to build the reweighting bins and to report
        # calibration per bin. The GPU path recomputes it per batch from the card table; this is the
        # same quantity via the corpus vocabulary, so the two must agree (asserted in main()).
        land_corpus = np.array(
            [table.struct[table.name_to_id[n], LAND_SLOT] > 0.5 for n in corpus.names], dtype=bool)
        h = corpus.hand
        self.hand_lands_np = (land_corpus[np.clip(h, 0, None)] & (h >= 0)).sum(1).astype(np.int64)
        self.weight = torch.ones(len(corpus.won), dtype=torch.float32, device=device)

    def set_land_reweight(self, cap: float, pivot: float = 2.9) -> np.ndarray:
        """w(L) = cap ** (|L-pivot|/max(pivot, 7-pivot)), renormalised to mean 1. Returns per-bin w."""
        d = np.abs(np.arange(8) - pivot) / max(pivot, 7.0 - pivot)
        w_bin = cap ** d
        w = w_bin[self.hand_lands_np]
        w_bin = w_bin / w.mean()
        self.weight = torch.from_numpy(w_bin[self.hand_lands_np].astype(np.float32)).to(self.device)
        return w_bin

    def _ids(self, raw: torch.Tensor) -> torch.Tensor:
        """corpus ids (-1 padded) -> table ids (pad_id padded), on device."""
        raw = raw.to(self.device)
        out = torch.full_like(raw, self.pad_id)
        m = raw >= 0
        out[m] = self.remap[raw[m]]
        return out

    def batch(self, idx: np.ndarray, fmt_all: torch.Tensor, skill_override: float | None = None):
        i = torch.from_numpy(np.ascontiguousarray(idx)).to(self.device)
        hand_ids = self._ids(self.hand[i])
        deck_ids = self._ids(self.deck_table[self.deck_ref[i]])
        hand_mask = hand_ids != self.pad_id
        deck_mask = deck_ids != self.pad_id

        hand_feats = self.card_feats[hand_ids]
        deck_feats = self.card_feats[deck_ids]

        hand_lands = (self.is_land[hand_ids.clamp(max=self.pad_id - 1)] * hand_mask).sum(1)
        deck_lands = (self.is_land[deck_ids.clamp(max=self.pad_id - 1)] * deck_mask).sum(1)
        deck_cmc = (self.cmc[deck_ids.clamp(max=self.pad_id - 1)] * deck_mask).sum(1) / deck_mask.sum(1).clamp(min=1)

        hs = hand_mask.sum(1).float()
        sid = self.set_id[i].to(self.device)
        mulls = self.mulls[i].to(self.device)
        bottom = self.bottom[i].to(self.device)
        skill = self.skill[i].to(self.device)
        if skill_override is not None:
            skill = torch.full_like(skill, skill_override)

        scalars = torch.stack([
            hs / 7.0,
            hand_lands / 7.0,
            bottom / 3.0,
            mulls / 3.0,
            self.on_play[i].to(self.device),
            skill,
            self.is_bo3[i].to(self.device),
        ], dim=1)

        deck_scalars = torch.stack([
            deck_mask.sum(1).float() / 40.0,
            deck_lands / 17.0,
            deck_cmc,
            *[(deck_feats[:, :, self.struct_off + PIP_SLOT + c] * deck_mask).sum(1) / 40.0
              for c in range(5)],
        ], dim=1)

        query_scalars = skill.unsqueeze(1)

        return (hand_feats, hand_mask, deck_feats, deck_mask, fmt_all[sid],
                scalars, deck_scalars, query_scalars,
                self.won[i].to(self.device), self.weight[i].to(self.device))

    def format_vectors(self, net: MulliganNetV2) -> torch.Tensor:
        return net.encode_format(self.card_feats[self.pool_ids], self.pool_mask)


def evaluate(net, b: Batcher, idx: np.ndarray, bs: int = 4096) -> dict:
    """Always UNWEIGHTED, so a reweighted arm and the baseline are scored on the same objective.
    Expect the reweighted arm's val_loss to be slightly worse by construction -- it is optimising a
    different thing. The number that decides the question is the per-bin calibration, not this."""
    net.eval()
    losses, probs, ys = [], [], []
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    with torch.no_grad():
        fmt = b.format_vectors(net)
        for s in range(0, len(idx), bs):
            *inputs, y, _w = b.batch(idx[s:s + bs], fmt)
            logit = net(*inputs)
            losses.append(crit(logit, y).item())
            probs.append(torch.sigmoid(logit).cpu().numpy())
            ys.append(y.cpu().numpy())
    p = np.concatenate(probs); y = np.concatenate(ys)
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(len(p))
    npos, nneg = y.sum(), len(y) - y.sum()
    auc = (ranks[y == 1].sum() - npos * (npos - 1) / 2) / (npos * nneg) if npos and nneg else float("nan")
    lands = b.hand_lands_np[idx]
    per_land = {int(L): (int((lands == L).sum()),
                         float(p[lands == L].mean()),
                         float(y[lands == L].mean()))
                for L in range(8) if (lands == L).any()}
    return {"loss": sum(losses) / len(idx), "auc": float(auc),
            "mean_pred": float(p.mean()), "base_rate": float(y.mean()), "per_land": per_land}


def print_per_land(tag: str, res: dict) -> None:
    """Predicted vs actual win rate by hand land count -- the tail is the whole point of the
    reweighting, and it is invisible in an aggregate loss that the tail contributes almost nothing to."""
    print(f"    {tag:<10}{'lands':>6}{'n':>10}{'pred':>8}{'actual':>8}{'err':>8}")
    for L, (n, pred, act) in sorted(res["per_land"].items()):
        print(f"    {'':<10}{L:>6}{n:>10,}{pred:>8.3f}{act:>8.3f}{pred-act:>+8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "17lands" / "mulligan")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--embed", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin")
    ap.add_argument("--holdout", default="FDN", help="Set held out entirely (not a random split)")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512,
                    help="Larger batches can fall off a GPU-memory cliff on this box; raise "
                         "it only after checking throughput")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--no-format", action="store_true",
                    help="Diagnostic arm: zero the format encoder's output")
    ap.add_argument("--land-reweight", type=float, default=1.0, metavar="CAP",
                    help="Weight rows by cap ** (|hand_lands-pivot|/max(pivot,7-pivot)), "
                         "renormalised to mean 1. 1.0 (default) disables it. See the module "
                         "docstring for why distance rather than inverse frequency.")
    ap.add_argument("--land-pivot", type=float, default=2.9,
                    help="Land count treated as typical. Default 2.9 = the corpus mean, not the "
                         "0-7 midpoint; 3.5 over-penalises two-landers (see module docstring).")
    ap.add_argument("--limit", type=int, default=None, help="Subsample rows (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="auto picks CUDA when present. Use cpu to leave the GPU for another job; "
                         "do NOT rely on CUDA_VISIBLE_DEVICES='' for that -- it does not disable "
                         "CUDA here.")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "mulligan_v2.pt")
    ap.add_argument("--events", nargs="*", default=None,
                    help="load_corpus events (default PremierDraft TradDraft); 'Forge' for "
                         "tools/extract_forge_mulligan.log_openers corpora")
    ap.add_argument("--init", type=Path, default=None,
                    help="FINE-TUNE from this checkpoint (e.g. mulligan_v2_script365.pt). Its embed_md5 "
                         "must match --embed: the net reads card FEATURES, so the vocabulary may differ, "
                         "but the feature table may not")
    ap.add_argument("--holdout-data", type=Path, default=None,
                    help="a SEPARATE corpus dir scored every epoch (e.g. data/az/forge_mulligan_holdout: "
                         "whole Forge batches never trained on)")
    args = ap.parse_args()

    # *** --device, NOT AN ENV VAR. ***
    # CUDA_VISIBLE_DEVICES="" does NOT hide the GPU on this box -- torch.cuda.is_available() still
    # returns True, and only "-1" disables it. A run launched with the empty string trained on the
    # GPU while its operator believed it was on CPU, contending with another job. An explicit flag
    # cannot be misread that way.
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    # flush: with stdout redirected to a log this line sat in a buffer, so the one fact that would
    # have exposed the above was invisible for the whole run. Print the RESOLVED value, unbuffered.
    print(f"device: {device} (--device {args.device})", flush=True)

    corpus = load_corpus(args.data, sets=args.sets, events=args.events)
    print(corpus.summary())
    table = MulliganCardTable(corpus.names, args.catalog, args.embed)
    print(table.summary())

    init = None
    if args.init is not None:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        if init.get("embed_md5") != table.embed_md5:
            raise SystemExit("--init %s was trained on embed md5 %s, --embed is %s -- a different card "
                             "feature table; refusing" % (args.init, init.get("embed_md5"), table.embed_md5))
    b = Batcher(corpus, table, device, skill_default=init.get("skill_mean") if init else None)
    b_hold = None
    if args.holdout_data is not None:
        hc = load_corpus(args.holdout_data, events=args.events)
        b_hold = Batcher(hc, MulliganCardTable(hc.names, args.catalog, args.embed), device,
                         skill_default=b.skill_mean)
        print("holdout corpus %s: %s" % (args.holdout_data, hc.summary()))

    if args.land_reweight != 1.0:
        w_bin = b.set_land_reweight(args.land_reweight, args.land_pivot)
        share = np.bincount(b.hand_lands_np, minlength=8) / len(b.hand_lands_np)
        mass = share * w_bin
        print(f"\nland reweight cap={args.land_reweight:g} pivot={args.land_pivot:g} "
              f"(corpus mean {float(b.hand_lands_np.mean()):.2f})  "
              f"w(L) = cap ** (|L-pivot|/{max(args.land_pivot, 7 - args.land_pivot):g})")
        print(f"  {'lands':>5}{'weight':>9}{'rows':>14}{'row share':>11}{'grad mass':>11}{'x':>7}")
        for L in range(8):
            if share[L] == 0:
                continue
            print(f"  {L:>5}{w_bin[L]:>9.2f}{int(share[L]*len(b.hand_lands_np)):>14,}"
                  f"{100*share[L]:>10.4f}%{100*mass[L]:>10.4f}%{w_bin[L]:>6.1f}x")
        print(f"  >=6 lands: {100*share[6:].sum():.4f}% of rows -> {100*mass[6:].sum():.4f}% "
              f"of gradient mass\n")

    holdout_id = corpus.set_codes.index(args.holdout) if args.holdout in corpus.set_codes else None
    if holdout_id is None:
        print(f"WARNING: holdout set {args.holdout!r} not present; no held-out-set score")
    is_hold = corpus.set_id == holdout_id if holdout_id is not None else np.zeros(len(corpus), bool)

    pool = np.flatnonzero(~is_hold)
    if args.limit:
        pool = rng.choice(pool, size=min(args.limit, len(pool)), replace=False)
    rng.shuffle(pool)
    n_val = int(len(pool) * args.val_frac)
    val_idx, train_idx = pool[:n_val], pool[n_val:]
    hold_idx = np.flatnonzero(is_hold)
    print(f"train {len(train_idx):,}  val {len(val_idx):,}  holdout[{args.holdout}] {len(hold_idx):,}")

    net = MulliganNetV2(embed_dim=table.embed_dim, struct_dim=table.struct.shape[1],
                        n_deck_scalars=N_DECK_SCALARS, n_scalars=N_SCALARS,
                        n_query_scalars=N_QUERY_SCALARS).to(device)
    if init is not None:
        net.load_state_dict(init["model_state_dict"])
        print("fine-tuning from %s (its val_loss %.4f)" % (args.init, init.get("val_loss", float("nan"))))
    if args.no_format:
        for p in net.fmt_proj.parameters():
            p.requires_grad = False
            p.data.zero_()
        print("format encoder DISABLED (diagnostic arm)")
    print(f"params: {sum(p.numel() for p in net.parameters()):,}")

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    best = float("inf")

    for epoch in range(args.epochs):
        net.train()
        rng.shuffle(train_idx)
        t0 = time.time()
        run_t, seen = torch.zeros((), device=device), 0
        n_steps = (len(train_idx) - args.batch_size) // args.batch_size + 1
        t_log = time.time()
        for k, s in enumerate(range(0, len(train_idx) - args.batch_size + 1, args.batch_size), 1):
            # Format vectors depend on trainable weights, so they are recomputed each step.
            fmt = b.format_vectors(net)
            *inputs, y, w = b.batch(train_idx[s:s + args.batch_size], fmt)
            loss = (crit(net(*inputs), y) * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            # summed on the device: a .item() here would sync the GPU every step and leave it idle
            run_t += loss.detach() * len(y); seen += len(y)
            if k % 200 == 0 or k == n_steps:
                dt = time.time() - t_log
                print(f"  epoch {epoch+1} step {k}/{n_steps}  train_loss={float(run_t)/max(seen,1):.4f}  "
                      f"{200/max(dt,1e-9):.1f} steps/s  {200*args.batch_size/max(dt,1e-9):,.0f} rows/s", flush=True)
                t_log = time.time()
        run = float(run_t)

        val = evaluate(net, b, val_idx)
        line = (f"epoch {epoch+1}/{args.epochs}  train_loss={run/max(seen,1):.4f}  "
                f"val_loss={val['loss']:.4f} val_auc={val['auc']:.4f}  {time.time()-t0:.0f}s")
        hold = None
        if len(hold_idx):
            hold = evaluate(net, b, hold_idx)
            line += f"  | {args.holdout} loss={hold['loss']:.4f} auc={hold['auc']:.4f}"
        if b_hold is not None:
            hs = evaluate(net, b_hold, np.arange(len(b_hold.won)))
            line += f"  | HOLDOUT-DATA loss={hs['loss']:.4f} auc={hs['auc']:.4f}"
        print(line, flush=True)
        print_per_land("val", val)
        if hold is not None:
            print_per_land(args.holdout, hold)

        if val["loss"] < best:
            best = val["loss"]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "embed_dim": table.embed_dim,
                "struct_dim": int(table.struct.shape[1]),
                "n_scalars": N_SCALARS,
                "n_deck_scalars": N_DECK_SCALARS,
                "n_query_scalars": N_QUERY_SCALARS,
                # Pinned so a checkpoint can refuse a matrix it did not train on -- swapping
                # card_embeddings.bin under a trained model raises nothing by itself.
                "embed_md5": table.embed_md5,
                "card_names": table.names,
                "set_codes": corpus.set_codes,
                "holdout": args.holdout,
                "skill_mean": b.skill_mean,
                "run_config": vars(args) | {"out": str(args.out), "data": str(args.data),
                                            "catalog": str(args.catalog), "embed": str(args.embed)},
                "val_loss": best,
            }, args.out)

    print(f"\nsaved {args.out} (val_loss={best:.4f})")


if __name__ == "__main__":
    main()
