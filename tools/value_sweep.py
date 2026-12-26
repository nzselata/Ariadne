"""Counterfactual feature sweeps on the frozen attention-pool opener model (checkpoints/opener_attn.pt).

Isolates the model's STRUCTURED-feature sensitivity with zero text-overfit confound: take a base card,
hold its (frozen) text embedding fixed, override ONE structured attribute -- mana value, power,
toughness, or card type (creature/instant/sorcery) -- insert the card into many real openers (one
random slot), and read the model's predicted P(win). Averaged over a sample of base cards + openers,
this is a partial-dependence curve: "if I make a card cost 1 more / be 1 P/T bigger / be a sorcery
instead of a creature, how does predicted win move?"

This is the clean test of what the model actually learned about card attributes, separate from text.

    python -m tools.value_sweep                       # averaged over a base-card sample
    python -m tools.value_sweep --card "Grizzly Bears"  # a single named card
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_opener_attn import OpenerValueNet

# structured-vector indices (see mtg_deckbuild/card_features.py layout comment)
I_CMC, I_GEN, I_CRE, I_INS, I_SOR, I_POW, I_TOU = 0, 1, 16, 17, 18, 23, 24


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_opener/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints/opener_attn.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--card", type=str, default=None, help="sweep one named card (default: average a sample)")
    ap.add_argument("--n-base", type=int, default=40, help="base cards to average over (ignored with --card)")
    ap.add_argument("--openers", type=int, default=384, help="real openers per (base, sweep value)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}
    rows = [json.loads(l) for l in args.obs.open(encoding="utf-8") if json.loads(l).get("hand_size", 7) >= 7]
    cubes = sorted({r["cube_idx"] for r in rows})
    cube_ix = {c: i for i, c in enumerate(cubes)}

    # encoder (frozen) -> a function that embeds any oracle text on demand
    lk = torch.load(args.light, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(lk)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=lk["embedding_dim"], d_model=lk["d_model"],
                           n_layers=lk["n_layers"], max_len=lk["max_len"]).to(device)
    enc.load_state_dict(lk["encoder_state_dict"]); enc.eval()

    def embed(nms):
        with torch.no_grad():
            return F.normalize(enc(tok.batch([oracle_text_only(catalog.get(n, {}).get("segment", "")) for n in nms],
                                             lk["max_len"], device)), dim=-1)

    # opener pool: distinct cards -> cached emb+feat, plus vectorized real 7-card openers
    names = sorted({nm for r in rows for nm in r["opener"]})
    name_ix = {nm: i for i, nm in enumerate(names)}
    emb_cache = embed(names)
    feat_cache = torch.tensor(np.stack([feats.vector(nm) for nm in names]), dtype=torch.float32, device=device)
    pool = [r for r in rows if len(r["opener"]) == 7]
    P = len(pool)
    pool_idx = torch.tensor([[name_ix[nm] for nm in r["opener"]] for r in pool], dtype=torch.long, device=device)
    pool_onp = torch.tensor([[r.get("on_play") or 0] for r in pool], dtype=torch.float32, device=device)
    pool_cube = torch.tensor([cube_ix[r["cube_idx"]] for r in pool], dtype=torch.long, device=device)
    valid7 = torch.ones(1, 7, dtype=torch.bool, device=device)

    mk = torch.load(args.model, map_location=device, weights_only=False)
    net = OpenerValueNet(emb_cache.shape[1], STRUCTURED_DIM, len(cubes), d_model=mk["d_model"]).to(device)
    net.load_state_dict(mk["model_state_dict"]); net.eval()
    g = torch.Generator(device="cpu").manual_seed(args.seed)

    # pick base cards: a named card, or a sample of real nonland cards (creatures for P/T sweeps)
    def is_cre(nm):
        f = feats.features(nm); return bool(f) and "creature" in f.types
    def is_land(nm):
        f = feats.features(nm); return bool(f) and ("land" in f.types or f.is_basic)
    from collections import Counter
    appear = Counter(nm for r in rows for nm in r["opener"])
    if args.card:
        base_names = [args.card]
    else:
        cand = [nm for nm in names if appear[nm] >= 20 and not is_land(nm)]
        idx_sel = torch.randperm(len(cand), generator=g)[:args.n_base]
        base_names = [cand[i] for i in idx_sel.tolist()]
    base_emb = embed(base_names)                                       # (B, emb)
    base_feat = torch.tensor(np.stack([feats.vector(nm) for nm in base_names]), dtype=torch.float32, device=device)
    base_cre = torch.tensor([is_cre(nm) for nm in base_names], dtype=torch.bool)

    @torch.no_grad()
    def predict_with(card_emb, card_feat, mask_base=None):
        """Mean predicted P(win) from inserting (card_emb, card_feat) into a random slot of `openers`
        real openers, averaged over base cards (rows of card_emb/card_feat) and openers."""
        outs = []
        for bi in range(card_emb.shape[0]):
            if mask_base is not None and not mask_base[bi]:
                continue
            sel = torch.randint(P, (args.openers,), generator=g)
            oi = pool_idx[sel]                                          # (S,7)
            e = emb_cache[oi].clone(); fe = feat_cache[oi].clone()
            slot = torch.randint(7, (args.openers,), generator=g)
            ar = torch.arange(args.openers)
            e[ar, slot] = card_emb[bi]; fe[ar, slot] = card_feat[bi]
            hs = torch.zeros_like(pool_onp[sel])           # all 7-card openers here
            p = torch.sigmoid(net(e, fe, valid7.expand(args.openers, -1), pool_onp[sel], hs, pool_cube[sel]))
            outs.append(p.mean().item())
        return float(np.mean(outs)), float(np.std(outs) / max(len(outs), 1) ** 0.5)

    tag = f"card='{args.card}'" if args.card else f"{len(base_names)} base cards"
    print(f"frozen model {args.model.name} | {tag} | {args.openers} openers each\n", flush=True)

    def sweep(title, note, values, make_feat, mask=None):
        print(f"=== {title} ===  ({note})")
        base = None
        for v in values:
            cf = base_feat.clone(); make_feat(cf, v)
            mean, se = predict_with(base_emb, cf, mask)
            d = "" if base is None else f"  (d {100*(mean-base):+.2f}pp)"
            if base is None:
                base = mean
            print(f"  {title.split()[0]:>10}={v:<4}  win={100*mean:5.2f}%  +-{100*se:.2f}{d}")
        print()

    # 1) mana value (override generic cost = v); other feats held at base
    sweep("mana_value", "raising a card's mana value (as generic cost), text fixed",
          [0, 1, 2, 3, 4, 5, 6, 7], lambda cf, v: (cf[:, I_CMC].fill_(v/10.0), cf[:, I_GEN].fill_(v/10.0)))

    # 2) power (creatures only), toughness held at base
    sweep("power", "raising creature power, toughness/text/cost fixed (creature base cards only)",
          [0, 1, 2, 3, 4, 5, 6, 7, 8], lambda cf, v: cf[:, I_POW].fill_(v/10.0), mask=base_cre)

    # 3) toughness (creatures only), power held at base
    sweep("toughness", "raising creature toughness, power/text/cost fixed (creature base cards only)",
          [0, 1, 2, 3, 4, 5, 6, 7, 8], lambda cf, v: cf[:, I_TOU].fill_(v/10.0), mask=base_cre)

    # 4) card type: creature vs instant vs sorcery (one-hot swapped, text/cost fixed)
    print("=== card_type ===  (creature vs instant vs sorcery one-hot, text/cost/P-T fixed)")
    def set_type(cf, which):
        for j in (I_CRE, I_INS, I_SOR):
            cf[:, j].fill_(0.0)
        cf[:, which].fill_(1.0)
    base = None
    for label, j in [("creature", I_CRE), ("instant", I_INS), ("sorcery", I_SOR)]:
        cf = base_feat.clone(); set_type(cf, j)
        mean, se = predict_with(base_emb, cf)
        d = "" if base is None else f"  (d {100*(mean-base):+.2f}pp vs creature)"
        if base is None:
            base = mean
        print(f"  {label:>10}       win={100*mean:5.2f}%  +-{100*se:.2f}{d}")

    # 5) focused instant vs sorcery, on base cards that are ACTUALLY spells (real instant/sorcery text),
    #    paired: same card evaluated with each flag. This is the clean "does the model value the
    #    instant-vs-sorcery distinction" test, without leaning on creature base text.
    print("\n=== instant_vs_sorcery (spell base cards only, paired flag swap) ===")
    def is_spell(nm):
        f = feats.features(nm)
        return bool(f) and ("instant" in f.types or "sorcery" in f.types) and "creature" not in f.types
    spell_names = [nm for nm in names if is_spell(nm) and appear.get(nm, 0) >= 20] if not args.card else \
                  ([args.card] if is_spell(args.card) else [])
    if not spell_names:
        print("  (no spell base cards available)")
    else:
        sel = torch.randperm(len(spell_names), generator=g)[:args.n_base]
        sp_names = [spell_names[i] for i in sel.tolist()]
        sp_emb = embed(sp_names)
        sp_feat = torch.tensor(np.stack([feats.vector(nm) for nm in sp_names]), dtype=torch.float32, device=device)
        cf_i = sp_feat.clone(); set_type(cf_i, I_INS)
        cf_s = sp_feat.clone(); set_type(cf_s, I_SOR)
        mi, si = predict_with(sp_emb, cf_i)
        ms, ss = predict_with(sp_emb, cf_s)
        print(f"  {len(sp_names)} real spells; text/cost held fixed, only the type flag swapped:")
        print(f"     as instant   win={100*mi:5.2f}%  +-{100*si:.2f}")
        print(f"     as sorcery   win={100*ms:5.2f}%  +-{100*ss:.2f}   (instant - sorcery = {100*(mi-ms):+.2f}pp)")


if __name__ == "__main__":
    main()
