"""Held-out-set gates for the v2 mulligan model.

    python -m tools.eval_mulligan_v2 --ckpt data/az/mulligan_v2.pt --set FDN

Every gate has a target measured from the data BEFORE any model existed, so none of them can be
argued into passing after the fact. The targets live in TARGETS below, per (set, mode).

The rate gate is the one that matters most: a head whose mulligan rate is far off the human and
Forge rates is wrong regardless of how its other gates read.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_az.mulligan_data import load_corpus
from mtg_az.mulligan_features import MulliganCardTable
from mtg_az.mulligan_policy import MulliganPolicy
from mtg_az.mulligan_v2 import MulliganNetV2
from tools.train_mulligan_v2 import CMC_SLOT, LAND_SLOT, MAX_DECK

# Targets are per (set, MODE). A mulligan rate is only comparable against a baseline drawn from the
# SAME hand-generating process: Bo1 hands are Arena-smoothed toward the deck land ratio, Bo3 hands
# are hypergeometric. Comparing a hypergeometric model rate against the Bo1 human rate can flip the
# sign of the error -- an apparent excess that the matched comparison shows is a deficit.
TARGETS = {
    ("FDN", "bo1"): {"rate": 0.1203, "price_7_6": 0.626, "price_6_5": 0.696},
    # Bo3 has its OWN price, not Bo1's. Reusing the Bo1 numbers scores the model against the
    # wrong target.
    ("FDN", "bo3"): {"rate": 0.2065, "price_7_6": 0.537, "price_6_5": 0.742},
}


def draw_hand(rng, deck, is_land_np, mode):
    """Bo3/Forge shuffle uniformly. Arena Bo1 draws two hands and keeps the one whose land count is
    closer to the deck ratio; that model reproduces the observed Bo1 rate closely."""
    if mode == "bo3":
        return rng.choice(deck, size=7, replace=False)
    target = 7 * is_land_np[deck].sum() / len(deck)
    h1 = rng.choice(deck, size=7, replace=False)
    h2 = rng.choice(deck, size=7, replace=False)
    return h1 if abs(is_land_np[h1].sum() - target) <= abs(is_land_np[h2].sum() - target) else h2


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    npos, nneg = labels.sum(), len(labels) - labels.sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(len(scores))
    return float((ranks[labels == 1].sum() - npos * (npos - 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "data" / "az" / "mulligan_v2.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "17lands" / "mulligan")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--embed", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin")
    ap.add_argument("--set", default="FDN", help="Held-out set to score")
    ap.add_argument("--decks", type=int, default=400, help="Decks sampled for the rate gate")
    ap.add_argument("--hands-per-deck", type=int, default=20)
    ap.add_argument("--ev-samples", type=int, default=200)
    ap.add_argument("--score-rows", type=int, default=60000, help="Rows for the price/AUC gates")
    ap.add_argument("--mode", choices=("bo1", "bo3"), default="bo3",
                    help="bo1 = Arena-smoothed hands + is_bo3=0; bo3 = hypergeometric hands + "
                         "is_bo3=1. bo3 is the Forge-relevant regime (Forge shuffles uniformly).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    if ck.get("holdout") != args.set:
        print(f"WARNING: checkpoint was trained with holdout={ck.get('holdout')!r}, scoring "
              f"{args.set!r} -- if the model saw this set these numbers are not held-out.")

    corpus = load_corpus(args.data, sets=[args.set])
    table = MulliganCardTable(corpus.names, args.catalog, args.embed)
    if table.embed_md5 != ck.get("embed_md5"):
        raise SystemExit(
            f"embedding mismatch: checkpoint trained on md5 {ck.get('embed_md5')}, "
            f"{args.embed} is {table.embed_md5}. Scoring a checkpoint with a matrix it did not "
            f"train on raises nothing on its own and silently invalidates the result."
        )

    net = MulliganNetV2(embed_dim=ck["embed_dim"], struct_dim=ck["struct_dim"],
                        n_deck_scalars=ck["n_deck_scalars"], n_scalars=ck["n_scalars"],
                        n_query_scalars=ck.get("n_query_scalars", 0)).to(device)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()

    feats = np.concatenate([table.embed, table.struct], axis=1).astype(np.float32)
    card_feats = torch.from_numpy(np.concatenate([feats, np.zeros((1, feats.shape[1]), np.float32)])).to(device)
    pad_id = len(table.names)
    is_land = torch.from_numpy((table.struct[:, LAND_SLOT] > 0.5).astype(np.float32)).to(device)
    cmc = torch.from_numpy(table.struct[:, CMC_SLOT].astype(np.float32)).to(device)
    remap = np.array([table.name_to_id[n] for n in corpus.names], dtype=np.int64)

    # The held-out set's own pool drives the format encoder -- that is the whole point of it.
    pool_ids = torch.from_numpy(remap[corpus.set_pools[0]][None, :]).to(device)
    with torch.no_grad():
        fmt = net.encode_format(card_feats[pool_ids], torch.ones_like(pool_ids, dtype=torch.bool))[0]

    def to_table(a):
        out = np.full(a.shape, -1, dtype=np.int64)
        m = a >= 0
        out[m] = remap[a[m]]
        return out

    pol = MulliganPolicy(net, card_feats, pad_id, is_land, cmc, fmt, device, max_deck=MAX_DECK,
                         struct_off=table.embed.shape[1])
    rng = np.random.default_rng(args.seed)
    BO3 = 1.0 if args.mode == "bo3" else 0.0
    tgt = TARGETS.get((args.set, args.mode), {})
    isl_np = (table.struct[:, LAND_SLOT] > 0.5)
    print(f"mode={args.mode}  (hands: {'hypergeometric' if args.mode=='bo3' else 'Arena-smoothed'}, is_bo3={BO3})")
    print(f"\n=== {args.set}: {len(corpus):,} games, {len(np.unique(corpus.deck_ref)):,} decks ===")

    # ---- gate 1: mulligan rate on fresh sevens from real decks --------------------------------
    rows = rng.choice(len(corpus), size=min(args.decks, len(corpus)), replace=False)
    fired, total = 0, 0
    by_lands = defaultdict(lambda: [0, 0])
    for r in rows:
        deck = to_table(corpus.deck_table[corpus.deck_ref[r]])[:MAX_DECK]
        deck = deck[deck >= 0]
        skill = float(corpus.skill_bucket[r])
        if not np.isfinite(skill):
            skill = ck["skill_mean"]
        on_play = float(corpus.on_play[r])
        for _ in range(args.hands_per_deck):
            hand = draw_hand(rng, deck, isl_np, args.mode)
            mull, _keep, _v = pol.should_mulligan(hand, deck, 0, on_play, skill, BO3,
                                                  samples=args.ev_samples, seed=args.seed)
            nl = int(is_land[torch.from_numpy(hand).to(device)].sum().item())
            by_lands[nl][0] += int(mull); by_lands[nl][1] += 1
            fired += int(mull); total += 1
    rate = fired / max(total, 1)
    print(f"\n[gate 1] mulligan rate on fresh sevens: {rate:.4f}  "
          f"(target {tgt.get('rate', float('nan')):.4f}, n={total})")

    # ---- gate 2: land-count shape -------------------------------------------------------------
    print("\n[gate 2] mulligan rate by hand land count (want a HUMP: near-1.0 at 0-1 and 6-7, "
          "near-0 at 3-4; monotone-increasing is the v1 pathology)")
    for nl in sorted(by_lands):
        m, t = by_lands[nl]
        if t >= 5:
            print(f"    {nl} lands: {m/t:.3f}  (n={t})")

    # ---- gate 3: implied price of a mulligan --------------------------------------------------
    # Measured the same way the price target was: over HUMAN-SELECTED hands, comparing games that
    # went to k mulligans against games that did not. A random-7-vs-random-6 gap is a different
    # quantity and would not be comparable.
    # Select rows BY DECK, not at random: gate 4 needs decks with several games each, and a random
    # sample over that many decks gives almost no deck more than one row.
    order = np.argsort(corpus.deck_ref, kind="stable")
    keys_sorted = corpus.deck_ref[order]
    bounds = np.flatnonzero(np.diff(keys_sorted)) + 1
    groups = np.split(order, bounds)
    groups = [g for g in groups if len(g) >= 8]
    rng.shuffle(groups)
    sel, budget = [], args.score_rows
    for g in groups:
        if budget <= 0:
            break
        sel.append(g[:budget]); budget -= len(g[:budget])
    sel = np.concatenate(sel) if sel else rng.choice(len(corpus), size=1000, replace=False)
    print(f"\nscoring {len(sel):,} rows from {len(groups):,} decks with >=8 games")
    logits = np.zeros(len(sel))
    skill_all = np.where(np.isfinite(corpus.skill_bucket), corpus.skill_bucket, ck["skill_mean"])
    for s in range(0, len(sel), 2048):
        chunk = sel[s:s + 2048]
        logits[s:s + len(chunk)] = pol.score(
            to_table(corpus.hand[chunk]),
            to_table(corpus.deck_table[corpus.deck_ref[chunk]]),          # per-row decks
            corpus.n_to_bottom[chunk].astype(np.float32),
            corpus.num_mulligans[chunk].astype(np.float32),
            corpus.on_play[chunk].astype(np.float32),
            skill_all[chunk].astype(np.float32),
            np.full(len(chunk), BO3, np.float32),
        )
    k = corpus.num_mulligans[sel]
    for a, bnum, key in ((0, 1, "price_7_6"), (1, 2, "price_6_5")):
        if (k == a).sum() > 50 and (k == bnum).sum() > 50:
            gap = logits[k == a].mean() - logits[k == bnum].mean()
            print(f"\n[gate 3] implied {7-a}->{7-bnum} price: {gap:+.3f} logits  "
                  f"(target {tgt.get(key, float('nan')):+.3f})")

    # ---- gate 4: within-deck AUC --------------------------------------------------------------
    # Population AUC is dominated by skill_bucket (which IS the player's win rate) and deck quality.
    # The rule only ever compares hands from ONE deck at ONE skill, so that is what to measure.
    keys = corpus.deck_ref[sel]; y = corpus.won[sel]
    num, den = 0.0, 0
    for dk in np.unique(keys):
        m = keys == dk
        if m.sum() >= 8 and 0 < y[m].sum() < m.sum():
            num += _auc(logits[m], y[m]) * m.sum(); den += m.sum()
    within = num / den if den else float("nan")
    print(f"\n[gate 4] within-deck AUC: {within:.4f} (n={den:,} rows in multi-game decks)  "
          f"| population AUC {_auc(logits, y):.4f} (progress signal only)")

    # ---- gate 5: skill sweep ------------------------------------------------------------------
    print("\n[gate 5] mulligan rate vs skill input (want it to FALL from weak to strong; a FLAT "
          "response means the conditioning input is not binding and nothing else is trustworthy)")
    srows = rng.choice(len(corpus), size=min(120, len(corpus)), replace=False)
    for sk in (0.35, 0.45, 0.55, 0.65, 0.74):
        f2, t2 = 0, 0
        for r in srows:
            deck = to_table(corpus.deck_table[corpus.deck_ref[r]])[:MAX_DECK]
            deck = deck[deck >= 0]
            for _ in range(6):
                hand = draw_hand(rng, deck, isl_np, args.mode)
                mull, _a, _b = pol.should_mulligan(hand, deck, 0, float(corpus.on_play[r]), sk, BO3,
                                                   samples=args.ev_samples, seed=args.seed)
                f2 += int(mull); t2 += 1
        print(f"    skill {sk:.2f}: {f2/max(t2,1):.4f}")

    # ---- gate 6: pre/post-bottom consistency --------------------------------------------------
    # f(7, k, k) is supervised only by the 11 pre-bottom sets; f(best 7-k subset, 0, k) only by the
    # 21 post-bottom ones. The model is never told they describe the same situation, so agreement
    # is evidence the two eras actually fused rather than being averaged into mush.
    print("\n[gate 6] pre/post-bottom consistency: f(7,k,k) vs max_subset f(7-k,0,k)")
    crows = rng.choice(len(corpus), size=min(60, len(corpus)), replace=False)
    for kk in (1, 2):
        diffs = []
        for r in crows:
            deck = to_table(corpus.deck_table[corpus.deck_ref[r]])[:MAX_DECK]
            deck = deck[deck >= 0]
            sk = float(corpus.skill_bucket[r])
            sk = sk if np.isfinite(sk) else ck["skill_mean"]
            hand = draw_hand(rng, deck, isl_np, args.mode)
            pre = pol.score(hand[None, :], deck, kk, kk, float(corpus.on_play[r]), sk, BO3)[0]
            _kept, post = pol.best_bottom(hand, deck, kk, float(corpus.on_play[r]), sk, BO3)
            diffs.append(pre - post)
        d = np.array(diffs)
        print(f"    k={kk}: mean diff {d.mean():+.3f} logits (sd {d.std():.3f})  "
              f"-- want near 0; large |diff| means the eras did not fuse")


if __name__ == "__main__":
    main()
