"""Cross-set draft generalization: pick accuracy on sets the net was NEVER trained on.

This is the real weakness -- a DraftNet can score well in-set and collapse transferring to another
set. In-set validation
accuracy hides that completely, because the same set's cards appear on both sides of the split.

Here every evaluation set is DISJOINT from the training sets, so nothing about the target set's cards
was ever seen. The only route to a correct pick is the card representation generalising -- which is
exactly what a better text embedding is supposed to buy.

DETERMINISTIC, EXHAUSTIVE evaluation (not sampled batches like the trainer's val loop): every pick in
the file is scored once, so two arms are compared on identical examples with no sampling noise. That
matters when the effect being measured may be a couple of points.

    python -m tools.draft_crossset_eval --model data/deckbuild/draft_net_m11.pt \
        --embed-matrix data/az/card_embeddings.bin --eval-sets M10 M12 M13
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft import DraftUniverse
from mtg_deckbuild.draft_net import DraftNet
from mtg_deckbuild.train_draft import edition_path_for, load_examples, universe_card_names

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def eval_set(net, examples, universe, device, batch_size=256, skill=None,
             event_traditional=None):
    """-> (top1, top3, mean_rank_pct, n). Exhaustive: every example scored exactly once.

    Mirrors train_draft.make_batch's tensor layout, but walks the examples IN ORDER instead of
    sampling with replacement, so two arms see byte-identical inputs and any difference is signal
    rather than batch-sampling noise. Logits are over PACK POSITIONS (not universe indices), and the
    target is `pack.index(chosen)` -- same as training.
    """
    n_hit = n_hit3 = 0
    ranks = []
    for i in range(0, len(examples), batch_size):
        chunk = [ex for ex in examples[i:i + batch_size]
                 if ex["chosen"] in ex["pack"] and ex["pack"]]
        if not chunk:
            continue
        B = len(chunk)
        deck_counts = torch.zeros(B, universe.U, device=device)
        for b, ex in enumerate(chunk):
            for nm, c in ex["pool_before"].items():
                j = universe.name_to_idx.get(nm)
                if j is not None:
                    deck_counts[b, j] += c
        deck_static = universe.static.unsqueeze(0).expand(B, -1, -1)
        deck_limits = universe.limits.unsqueeze(0).expand(B, -1)
        max_p = max(len(ex["pack"]) for ex in chunk)
        pack_static = torch.zeros(B, max_p, universe.static_dim, device=device)
        pack_valid = torch.zeros(B, max_p, dtype=torch.bool, device=device)
        target = torch.zeros(B, dtype=torch.long, device=device)
        for b, ex in enumerate(chunk):
            for p, nm in enumerate(ex["pack"]):
                j = universe.name_to_idx.get(nm)
                if j is not None:
                    pack_static[b, p] = universe.static[j]
                    pack_valid[b, p] = True
            target[b] = ex["pack"].index(ex["chosen"])
        # *** SKILL AND EVENT CONDITIONING MUST BE PASSED. ***
        # Omitting them was silently destroying this metric. skill_proj/event_proj are zero-init
        # ADDITIVE modules, so leaving them out is a near no-op EARLY in training and load-bearing
        # LATE -- the damage grows with however much the model learned to use them, so omitting
        # them manufactures an entirely fictitious "cross-set generalisation collapse" across
        # training while cross-set accuracy is in fact improving.
        n = B
        sk = (None if skill is None
              else torch.full((n,), float(skill), device=device))
        ev = (None if event_traditional is None
              else torch.full((n,), float(event_traditional), device=device))
        logits, _ = net(deck_static=deck_static, deck_counts=deck_counts, deck_limits=deck_limits,
                        deck_valid=deck_counts > 0, pack_static=pack_static,
                        pack_counts=torch.zeros(B, max_p, device=device),
                        pack_limits=torch.ones(B, max_p, device=device),
                        pack_valid=pack_valid, cand_legal=pack_valid.clone(),
                        format_static=deck_static, skill=sk, is_traditional=ev)
        logits = logits.masked_fill(~pack_valid, -1e9)
        # only score picks whose chosen card actually resolved into the universe
        ok = pack_valid.gather(1, target[:, None]).squeeze(1)
        if not ok.any():
            continue
        lg, tg = logits[ok], target[ok]
        order = lg.argsort(dim=-1, descending=True)
        pos = (order == tg[:, None]).float().argmax(dim=-1)
        n_hit += int((pos == 0).sum())
        n_hit3 += int((pos < 3).sum())
        npack = pack_valid[ok].sum(1).clamp(min=1)
        ranks += (pos.float() / npack.float()).tolist()
    n = len(ranks)
    return (n_hit / n if n else float("nan"), n_hit3 / n if n else float("nan"),
            float(np.mean(ranks)) if n else float("nan"), n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, nargs="+", required=True,
                    help="one or more DraftNet checkpoints (arms to compare)")
    ap.add_argument("--embed-matrix", type=Path, nargs="+", required=True,
                    help="embedding matrix per model (or one shared)")
    ap.add_argument("--label", nargs="+", default=None)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--eval-sets", nargs="+", default=["M10", "M12", "M13", "M14", "M15"])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/deckbuild")
    # CPU default: this is not training. A GPU buys little at batch size 1 and a parallel worker fleet each opening a CUDA context contends hard
    # with whatever IS training. Pass --device cuda deliberately if you have measured a reason.
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-examples", type=int, default=20000, help="cap per set (deterministic prefix)")
    ap.add_argument("--skill", type=float, default=0.65,
                    help="skill bucket to condition on. MUST be set for a skill-trained "
                         "model: omitting it costs a large share of accuracy late in "
                         "training and fakes a cross-set collapse. Pass an empty/negative value "
                         "only as a deliberate ablation.")
    ap.add_argument("--event-traditional", type=float, default=0.0,
                    help="event conditioning (0=Premier, 1=Traditional); same reasoning.")
    args = ap.parse_args()

    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    mats = args.embed_matrix if len(args.embed_matrix) == len(args.model) else args.embed_matrix * len(args.model)
    labels = args.label or [p.stem for p in args.model]

    per_set = {}
    for sc in args.eval_sets:
        f = args.data_dir / f"{sc.lower()}_draft_trajectories.jsonl"
        if not f.exists():
            print(f"  (no trajectories for {sc}: {f.name})")
            continue
        ex = load_examples(f, default_set=sc)[:args.max_examples]
        if ex:
            per_set[sc] = ex
    print(f"eval sets: { {k: len(v) for k, v in per_set.items()} }\n", flush=True)

    from mtg_az.embeddings import MatrixEmbeddingTable
    from mtg_deckbuild.card_features import STRUCTURED_DIM
    results = defaultdict(dict)
    for label, mpath, epath in zip(labels, args.model, mats):
        ck = torch.load(mpath, map_location=device, weights_only=False)
        trained = set(ck.get("trained_sets", []))
        # Same append-once rule as the trainers: the universe adds card_features' 49 dims,
        # so an embedding file that ALSO carries them yields 365+49+49 and will not load a
        # 414-d net. Inferred from the checkpoint rather than flagged, because an eval that
        # needs to be told the shape of the model it is loading can be told wrong.
        want = int(ck.get('static_dim', 0) or 0)
        embedder = MatrixEmbeddingTable(epath, device)
        if want and embedder.dim + STRUCTURED_DIM != want:
            embedder = MatrixEmbeddingTable(epath, device, structured=False)
            if embedder.dim + STRUCTURED_DIM != want:
                raise SystemExit('%s has static_dim=%d; %s gives %d either way'
                                 % (mpath.name, want, epath.name,
                                    embedder.dim + STRUCTURED_DIM))
        net = DraftNet(static_dim=ck["static_dim"], d_model=ck["d_model"]).to(device).eval()
        net.load_state_dict(ck["model_state_dict"])
        print(f"--- {label}: {mpath.name} (trained on {sorted(trained)}) + {epath.name}")
        for sc, ex in per_set.items():
            if sc in trained:
                print(f"    {sc}: SKIPPED (in the training sets -- not a generalization test)")
                continue
            uni = DraftUniverse(embedder, features, universe_card_names(edition_path_for(sc)), device)
            t1, t3, rk, n = eval_set(net, ex, uni, device,
                                     skill=(None if args.skill < 0 else args.skill),
                                     event_traditional=args.event_traditional)
            results[label][sc] = (t1, t3, rk, n)
            print(f"    {sc}: top1 {100*t1:5.2f}%  top3 {100*t3:5.2f}%  mean-rank {100*rk:5.2f}%  (n={n})",
                  flush=True)
        print()

    if len(labels) > 1:
        print("=== cross-set generalization summary (top-1 %) ===")
        sets = sorted({s for r in results.values() for s in r})
        print(f"  {'set':6s} " + "".join(f"{l[:16]:>18s}" for l in labels) + "     delta")
        for s in sets:
            row = [results[l].get(s) for l in labels]
            if any(v is None for v in row):
                continue
            d = 100 * (row[-1][0] - row[0][0])
            print(f"  {s:6s} " + "".join(f"{100*v[0]:17.2f}%" for v in row) + f"  {d:+8.2f}pp")
        means = [np.mean([results[l][s][0] for s in sets if s in results[l]]) for l in labels]
        print(f"  {'MEAN':6s} " + "".join(f"{100*m:17.2f}%" for m in means)
              + f"  {100*(means[-1]-means[0]):+8.2f}pp")


if __name__ == "__main__":
    main()
