"""Top-1 pick accuracy on a HELD-OUT set, overall and split by PLAYER RANK.

Every card in the eval set was absent from training, so nothing about it was ever seen -- the only
route to a correct pick is the card representation generalising, which is exactly what a better
text embedding is supposed to buy. In-set validation cannot see this at all, because the same set's
cards sit on both sides of the split.

*** THE RANK SPLIT IS THE POINT OF USING HUMAN PICKS. ***
Forge-derived labels have no notion of player quality, so "does the net agree more with good
drafters than bad ones?" is unanswerable there. Here rank rides along with every pick. Read it as a
LABEL-QUALITY gradient, not a difficulty gradient: if agreement rises with rank, the net has learned
something closer to good play than to average play; if it is flat, the net is fitting the consensus
including its mistakes.

DETERMINISTIC AND EXHAUSTIVE: every eligible pick is scored exactly once, so arms are compared on
identical examples with zero sampling noise. That matters when the effect may be a couple of points.

    python -m tools.draft_heldout_eval --models data/deckbuild/draftnet_*.pt \
        --store data/deckbuild/pickstore_fdn --set FDN
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft import DraftUniverse
from mtg_deckbuild.draft_net import DraftNet
from mtg_deckbuild.draft_stream import DraftPickStore
from tools.build_17lands_picks import RANK_CODES

ROOT = Path(__file__).resolve().parent.parent
RANK_ORDER = ["bronze", "silver", "gold", "platinum", "diamond", "mythic"]


@torch.no_grad()
def evaluate(net, universe, examples, device, batch=256, skill=None, skill_off=False):
    """-> (per-example correct[bool], per-example pack size). Batched by padding to the widest pack."""
    correct, packsz = [], []
    for i in range(0, len(examples), batch):
        chunk = examples[i:i + batch]
        n = len(chunk)
        # Assemble on CPU, transfer once -- same reason as train_draft.make_batch: writing each
        # card straight into a GPU tensor is ~1000s of tiny CUDA copies per chunk and is pure
        # kernel-launch overhead. `universe.static[safe] * valid` reproduces the zero rows.
        dc = np.zeros((n, universe.U), dtype=np.float32)
        for b, ex in enumerate(chunk):
            for nm, c in ex["pool_before"].items():
                j = universe.name_to_idx.get(nm)
                if j is not None:
                    dc[b, j] += c
        deck_counts = torch.from_numpy(dc).to(device)
        max_p = max(len(ex["pack"]) for ex in chunk)
        pidx = np.full((n, max_p), -1, dtype=np.int64)
        tgt = np.zeros(n, dtype=np.int64)
        for b, ex in enumerate(chunk):
            for p, nm in enumerate(ex["pack"]):
                j = universe.name_to_idx.get(nm)
                if j is not None:
                    pidx[b, p] = j
            tgt[b] = ex["pack"].index(ex["chosen"])
        pack_valid = torch.from_numpy(pidx >= 0).to(device)
        safe = torch.from_numpy(np.maximum(pidx, 0)).to(device)
        pack_static = universe.static[safe] * pack_valid.unsqueeze(-1)
        target = torch.from_numpy(tgt).to(device)
        deck_static = universe.static.unsqueeze(0).expand(n, -1, -1)
        if skill is not None:
            # Condition on a TARGET skill (e.g. the top bucket) rather than the skill of whoever
            # made each pick -- "what would a strong drafter take here", scored against whatever
            # the actual human took.
            sk = torch.full((n,), float(skill), device=device)
        elif skill_off:
            # ABLATION: run a skill-trained model with conditioning OFF. skill_proj is additive, so
            # passing None makes it an exact no-op and isolates how much of a model's advantage
            # comes from conditioning rather than from its weights.
            sk = None
        elif any(ex.get("skill") is not None for ex in chunk):
            sk = torch.tensor([ex.get("skill") if ex.get("skill") is not None else 0.5
                               for ex in chunk], dtype=torch.float32, device=device)
        else:
            sk = None
        state = dict(deck_static=deck_static, deck_counts=deck_counts,
                     deck_limits=universe.limits.unsqueeze(0).expand(n, -1),
                     deck_valid=deck_counts > 0, pack_static=pack_static,
                     pack_counts=torch.zeros(n, max_p, device=device),
                     pack_limits=torch.ones(n, max_p, device=device),
                     pack_valid=pack_valid, cand_legal=pack_valid, format_static=deck_static)
        if sk is not None:
            state["skill"] = sk
        # *** PASSING NOTHING IS NOT THE SAME AS PASSING PREMIER. ***
        # event_proj is additive but NOT identity at 0: after training, event_proj(0.0) =
        # W2.GELU(b1) + b2, which is nonzero. Omitting it runs a model trained WITH event
        # conditioning outside its regime, and costs apparent accuracy.
        if any(ex.get("is_traditional") is not None for ex in chunk):
            state["is_traditional"] = torch.tensor(
                [float(ex.get("is_traditional") or 0.0) for ex in chunk],
                dtype=torch.float32, device=device)
        logits, _ = net(**state)
        pred = logits.argmax(dim=-1)
        correct.extend((pred == target).cpu().numpy().tolist())
        packsz.extend(len(ex["pack"]) for ex in chunk)
    return np.array(correct, bool), np.array(packsz)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--store", type=Path, default=ROOT / "data/deckbuild/pickstore_fdn")
    ap.add_argument("--set", dest="set_code", default="FDN")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--embed-matrices", type=Path, nargs="+", required=True,
                    help="one per model, in the SAME order -- a drafter must be scored with the "
                         "embedding it was trained on or the comparison is meaningless")
    ap.add_argument("--max-picks", type=int, default=120000)
    ap.add_argument("--no-skill", action="store_true",
                   help="disable skill conditioning for ALL models (ablation)")
    ap.add_argument("--skill", type=float, default=None,
                    help="condition every pick on this skill bucket (e.g. 0.65) instead of the "
                         "actual player's; omit to use each pick's own")
    args = ap.parse_args()
    if len(args.models) != len(args.embed_matrices):
        raise SystemExit("--models and --embed-matrices must be the same length and order")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = DraftPickStore(args.store, sets=[args.set_code])
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable

    examples = list(store.iter_all(args.set_code))[:args.max_picks]
    ranks = np.array([ex["rank"] for ex in examples])
    print(f"{len(examples)} held-out picks from {args.set_code}; "
          f"rank mix: {dict(collections.Counter(ranks.tolist()))}")

    results = {}
    keep_by_label: dict[str, np.ndarray] = {}
    for mp, ep in zip(args.models, args.embed_matrices):
        embedder = MatrixEmbeddingTable(ep, device)
        universe = DraftUniverse(embedder, features, store.universe_names(args.set_code), device)
        keep = [i for i, ex in enumerate(examples) if ex["chosen"] in universe.name_to_idx]
        payload = torch.load(mp, map_location=device, weights_only=False)
        if payload["static_dim"] != universe.static_dim:
            raise SystemExit(f"{mp}: static_dim {payload['static_dim']} != universe's "
                             f"{universe.static_dim} -- wrong embedding matrix for this model")
        net = DraftNet(static_dim=universe.static_dim,
                       d_model=payload.get("d_model", 256)).to(device)
        # NON-STRICT on purpose: checkpoints predating skill conditioning have no `skill_proj`.
        # It is zero-initialised, so a missing one stays an exact no-op and the model behaves
        # exactly as it did when trained. Anything else missing IS a real problem, so report it.
        missing, unexpected = net.load_state_dict(payload["model_state_dict"], strict=False)
        # Conditioning modules are additive and ZERO-INITIALISED, so a checkpoint predating one
        # behaves exactly as it did when trained. Anything else missing is a real mismatch.
        OPTIONAL = ("skill_proj", "event_proj")
        real_missing = [k for k in missing if not k.startswith(OPTIONAL)]
        if real_missing or unexpected:
            raise SystemExit(f"{mp}: incompatible checkpoint -- missing {real_missing}, "
                             f"unexpected {list(unexpected)}")
        if missing:
            print(f"  {mp.stem:22s} (pre-skill checkpoint; conditioning inactive)")
        net.eval()
        ok, _ = evaluate(net, universe, [examples[i] for i in keep], device, skill=args.skill,
                         skill_off=args.no_skill)
        results[mp.stem] = (ok, np.array([ranks[i] for i in keep]))
        keep_by_label[mp.stem] = np.array(keep, dtype=np.int64)
        print(f"  {mp.stem:22s} scored {len(keep)} picks "
              f"({len(examples)-len(keep)} unscoreable targets skipped)")

    print("\n" + "=" * 96)
    print(f"[TOP-1 PICK ACCURACY on {args.set_code}]  (never seen in training)")
    print("=" * 96)
    labels = list(results)
    print(f"  {'rank':12s}{'n':>9s}" + "".join(f"{l[:16]:>18s}" for l in labels))
    for rk in ["ALL"] + RANK_ORDER:
        row, n = [], 0
        for l in labels:
            ok, rr = results[l]
            m = np.ones(len(ok), bool) if rk == "ALL" else (rr == rk)
            n = int(m.sum())
            row.append(f"{100*ok[m].mean():17.2f}%" if m.any() else f"{'-':>18s}")
        if n or rk == "ALL":
            print(f"  {rk:12s}{n:>9d}" + "".join(row))
    base = labels[0]
    print(f"\n  deltas vs '{base}':")
    for l in labels[1:]:
        ok0, r0 = results[base]
        ok1, r1 = results[l]
        print(f"    {l:22s} overall {100*(ok1.mean()-ok0.mean()):+.2f}pp   " +
              "  ".join(f"{rk[:4]} {100*(ok1[r1==rk].mean()-ok0[r0==rk].mean()):+.2f}"
                        for rk in RANK_ORDER if (r1 == rk).any() and (r0 == rk).any()))

    # *** PAIRED TEST, NOT A RAW DIFFERENCE OF MEANS. ***
    # Arms are scored on IDENTICAL picks and mostly agree, so the unpaired se
    # badly overstates the uncertainty on a difference -- only the DISCORDANT picks carry any
    # information. McNemar uses exactly those: z = (b-c)/sqrt(b+c) over picks where one arm is
    # right and the other wrong. Without this a small gap is unreadable: it could be a real effect
    # or nothing, and reporting the ordering without it would be reporting noise as a result.
    print(f"\n  paired McNemar vs '{base}' (discordant picks only):")
    ok0, rr0 = results[base]

    def mcnemar(m1, m0, mask):
        b = int((m1 & ~m0 & mask).sum())
        c = int((~m1 & m0 & mask).sum())
        return b, c, ((b - c) / (b + c) ** 0.5 if b + c else 0.0)

    # Bonferroni over the rank cells: these are 6 post-hoc slices, so the per-cell threshold has to
    # move or the most extreme cell will always look "significant" somewhere.
    zcrit = 2.64
    for l in labels[1:]:
        ok1, rr1 = results[l]
        allm = np.ones(len(ok1), bool)
        b, c, z = mcnemar(ok1, ok0, allm)
        if b + c == 0:
            print(f"    {l:24s} IDENTICAL predictions on every pick")
            continue
        flag = "significant" if abs(z) >= 1.96 else "n.s."
        print(f"    {l:24s} ALL      b={b:6d} c={c:6d}  net={b-c:+6d}  z={z:+6.2f}  {flag}")
        for rk in RANK_ORDER:
            m = rr1 == rk
            if not m.any():
                continue
            b, c, z = mcnemar(ok1, ok0, m)
            f = "SIG(bonf)" if abs(z) >= zcrit else ("nominal" if abs(z) >= 1.96 else "n.s.")
            print(f"    {'':24s}   {rk:9s} b={b:5d} c={c:5d}  net={b-c:+5d}  z={z:+6.2f}  {f}")
    # ---- accuracy by position in the draft, against the CHANCE baseline ----
    # *** RAW ACCURACY BY PICK NUMBER IS MISLEADING AND RISES LATE. ***
    # Packs shrink as a draft proceeds, so the number of legal options falls: by the end of a pack
    # there may be 2-3 cards and guessing scores 33-50%. Reporting accuracy alone would show the
    # net "improving" exactly where the decision carries least information. What matters is the
    # LIFT over 1/pack_size -- how much the net beats chance given the options it actually had.
    print("\n" + "=" * 96)
    print("[BY PICK NUMBER]  lift = accuracy - chance, where chance = mean(1/pack_size)")
    print("=" * 96)
    pidx = np.array([ex["pick_index"] for ex in examples])
    psz = np.array([len(ex["pack"]) for ex in examples], dtype=float)
    print(f"  {'pick':>5}{'n':>8}{'packsz':>8}{'chance':>9}" +
          "".join(f"{l[:13]:>15s}" for l in labels) + f"{'lift':>8s}{'norm':>8s}")
    for pk in range(int(pidx.max()) + 1):
        m_all = pidx == pk
        if m_all.sum() < 100:      # ragged tail: a handful of drafts with odd structure
            continue
        chance = float(np.mean(1.0 / psz[m_all]))
        cells = []
        for l in labels:
            ok, _ = results[l]
            kp = keep_by_label[l]
            mm = pidx[kp] == pk
            cells.append(f"{100*ok[mm].mean():14.1f}%" if mm.any() else f"{'-':>15s}")
        ok0 = results[labels[0]][0]
        m0 = pidx[keep_by_label[labels[0]]] == pk
        acc0 = float(ok0[m0].mean()) if m0.any() else float("nan")
        lift = 100 * (acc0 - chance)
        # *** RAW LIFT IS CAPPED AT (1 - chance), SO IT MUST FALL AS PACKS EMPTY. ***
        # At the last pick chance is ~50%, so no model can score more than +50 lift, versus +92
        # available at P1P1. Normalising by the headroom -- the FRACTION of the achievable gap the
        # net actually closes -- is what makes early and late picks comparable at all.
        norm = 100 * (acc0 - chance) / (1.0 - chance)
        print(f"  {pk:>5}{int(m_all.sum()):>8}{psz[m_all].mean():>8.1f}"
              f"{100*chance:>8.1f}%" + "".join(cells) + f"{lift:>+8.1f}{norm:>7.1f}%")

    # ---- does the delta TRACK SKILL? the real test of an outcome-weighted policy ----
    # *** THIS IS THE VALIDATION, NOT TOP-1. ***
    # AWR deliberately moves off the average human pick toward picks that preceded better outcomes,
    # so overall agreement is EXPECTED to fall slightly and says nothing about whether it worked.
    # What must be true if it worked: agreement rises against STRONG drafters and falls against
    # WEAK ones. A uniform shift means the policy merely drifted. Split on the skill BUCKET, not
    # rank -- rank is ~orthogonal to skill and barely predicts outcome.
    sk_all = np.array([ex.get("skill") if ex.get("skill") is not None else np.nan
                       for ex in examples], dtype=float)
    if np.isfinite(sk_all).sum() > 1000 and len(labels) > 1:
        _b = labels[0]
        ok0, _ = results[_b]
        k0 = keep_by_label[_b]
        print("")
        print("=" * 96)
        print("[DELTA BY SKILL]  does the arm agree MORE with stronger drafters?")
        print("=" * 96)
        qs = np.nanquantile(sk_all, [0, .2, .4, .6, .8, 1.0])
        for l in labels[1:]:
            ok1, _ = results[l]
            if not np.array_equal(k0, keep_by_label[l]):
                print("  " + l + ": scored a different pick set; skipping trend")
                continue
            sk = sk_all[k0]
            d = ok1.astype(float) - ok0.astype(float)
            print("  " + l)
            print("    %14s%9s%9s%9s%9s" % ("skill", "n", "base", "arm", "delta"))
            for i in range(5):
                lo, hi = qs[i], qs[i + 1]
                m = (sk >= lo) & ((sk <= hi) if i == 4 else (sk < hi))
                if m.sum() < 50:
                    continue
                print("    %14s%9d%8.2f%%%8.2f%%%+8.2f" % (
                    "%.3f-%.3f" % (lo, hi), int(m.sum()),
                    100 * ok0[m].mean(), 100 * ok1[m].mean(), 100 * d[m].mean()))
            fin = np.isfinite(sk)
            if fin.sum() > 100 and np.nanstd(sk[fin]) > 0 and d[fin].std() > 0:
                r = float(np.corrcoef(sk[fin], d[fin])[0, 1])
                z = r * np.sqrt(int(fin.sum()) - 3)
                verdict = ("CONSISTENT with outcome-weighting" if z > 1.96 else
                           "OPPOSITE of expected" if z < -1.96 else "no skill trend (n.s.)")
                print("    corr(skill, delta) = %+.4f  z=%+.1f   %s" % (r, z, verdict))

    print("\n  NOTE arms are scored on the same picks, but each with ITS OWN embedding matrix --")
    print("  a drafter evaluated through a different embedding than it trained on is meaningless.")


if __name__ == "__main__":
    main()
