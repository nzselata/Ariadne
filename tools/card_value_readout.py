"""Read a per-card value out of the trained attention-pool opener model (mtg_embed/train_opener_attn.py).

The pool predicts P(win | opening hand); a single card has no standalone number there. We define a
card's value as its MARGINAL CONTRIBUTION: swap it into many real openers (one random slot replaced),
holding hand size, cube, and play/draw fixed, and average the change in predicted P(win). Because
opener membership was randomized by the shuffle, this substitution effect is causal on the win scale.

Outputs a ranked card->value table and checks that the card-level values reproduce the linear-fit
causal story (mana value NEGATIVE, creature body POSITIVE) -- now per-card, not just aggregate.

    python -m tools.card_value_readout --out data/deckbuild/cube_opener/card_values.csv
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

BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_opener/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints/opener_attn.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/cube_opener/card_values.csv")
    ap.add_argument("--samples", type=int, default=512, help="real openers sampled per card")
    ap.add_argument("--min-appear", type=int, default=8, help="only score cards seen in >= this many openers")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}
    rows = [json.loads(l) for l in args.obs.open(encoding="utf-8") if json.loads(l).get("hand_size", 7) >= 7]

    # cube index must match training order (sorted unique cube_idx)
    cubes = sorted({r["cube_idx"] for r in rows})
    cube_ix = {c: i for i, c in enumerate(cubes)}

    # distinct cards + appearance counts
    from collections import Counter
    appear = Counter(nm for r in rows for nm in r["opener"])
    names = sorted(appear)
    name_ix = {nm: i for i, nm in enumerate(names)}

    # cache light embeddings + features (same as training)
    lk = torch.load(args.light, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(lk)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=lk["embedding_dim"], d_model=lk["d_model"],
                           n_layers=lk["n_layers"], max_len=lk["max_len"]).to(device)
    enc.load_state_dict(lk["encoder_state_dict"]); enc.eval()
    oracles = [oracle_text_only(catalog.get(nm, {}).get("segment", "")) for nm in names]
    embs = []
    with torch.no_grad():
        for i in range(0, len(oracles), 512):
            embs.append(F.normalize(enc(tok.batch(oracles[i:i+512], lk["max_len"], device)), dim=-1))
    emb_cache = torch.cat(embs)                                                     # (C, emb)
    feat_cache = torch.tensor(np.stack([feats.vector(nm) for nm in names]), dtype=torch.float32, device=device)
    card_dim = emb_cache.shape[1]

    mk = torch.load(args.model, map_location=device, weights_only=False)
    net = OpenerValueNet(card_dim, STRUCTURED_DIM, len(cubes), d_model=mk["d_model"]).to(device)
    net.load_state_dict(mk["model_state_dict"]); net.eval()

    # pre-vectorize the sample pool of real kept-7 openers (7 slots each)
    pool = [r for r in rows if len(r["opener"]) == 7]
    P = len(pool)
    pool_idx = torch.tensor([[name_ix[nm] for nm in r["opener"]] for r in pool], dtype=torch.long, device=device)
    pool_onplay = torch.tensor([[r.get("on_play") or 0] for r in pool], dtype=torch.float32, device=device)
    pool_cube = torch.tensor([cube_ix[r["cube_idx"]] for r in pool], dtype=torch.long, device=device)
    valid7 = torch.ones(1, 7, dtype=torch.bool, device=device)

    g = torch.Generator(device="cpu").manual_seed(args.seed)

    @torch.no_grad()
    def predict(idx_batch, onp, cube):
        e = emb_cache[idx_batch]; fe = feat_cache[idx_batch]
        v = valid7.expand(idx_batch.shape[0], -1)
        hs = torch.zeros_like(onp)                         # all 7-card openers here
        return torch.sigmoid(net(e, fe, v, onp, hs, cube))

    values = {}
    scored = [nm for nm in names if appear[nm] >= args.min_appear]
    print(f"scoring {len(scored)} cards (>= {args.min_appear} appearances) over {args.samples} openers each...", flush=True)
    for k, nm in enumerate(scored):
        sel = torch.randint(P, (args.samples,), generator=g)
        base_idx = pool_idx[sel].clone()                     # (S, 7)
        onp = pool_onplay[sel]; cube = pool_cube[sel]
        base_p = predict(base_idx, onp, cube)
        slot = torch.randint(7, (args.samples,), generator=g)
        mod_idx = base_idx.clone()
        mod_idx[torch.arange(args.samples), slot] = name_ix[nm]
        mod_p = predict(mod_idx, onp, cube)
        values[nm] = (mod_p - base_p).mean().item()
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(scored)}", flush=True)

    # write table + attach features for the diagnostic
    ranked = sorted(values.items(), key=lambda kv: kv[1], reverse=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("card,value_pp,appearances,cmc,power,toughness,is_creature,is_land\n")
        for nm, val in ranked:
            ft = feats.features(nm)
            low = nm.lower()
            is_land = int(low in BASICS or (ft and ("land" in ft.types or ft.is_basic)))
            is_cre = int(bool(ft) and "creature" in ft.types)
            f.write(f"\"{nm}\",{100*val:.3f},{appear[nm]},{ft.cmc if ft else ''},"
                    f"{ft.power if (ft and is_cre) else ''},{ft.toughness if (ft and is_cre) else ''},{is_cre},{is_land}\n")

    print(f"\nwrote {len(ranked)} card values -> {args.out}")
    print("\n=== TOP 15 (highest opener win-value, per +1 card substitution) ===")
    for nm, val in ranked[:15]:
        print(f"  {100*val:+6.2f}pp  {nm}  (n={appear[nm]})")
    print("\n=== BOTTOM 15 ===")
    for nm, val in ranked[-15:]:
        print(f"  {100*val:+6.2f}pp  {nm}  (n={appear[nm]})")

    # card-level causal check: correlate value with MV and body, split by creature/noncreature
    v = np.array([values[nm] for nm in scored])
    cmc = np.array([feats.features(nm).cmc if feats.features(nm) else np.nan for nm in scored])
    iscre = np.array([bool(feats.features(nm)) and "creature" in feats.features(nm).types for nm in scored])
    body = np.array([(feats.features(nm).power + feats.features(nm).toughness) if iscre[i] else np.nan
                     for i, nm in enumerate(scored)])

    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            return float("nan"), int(m.sum())
        return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())

    r_mv, n_mv = corr(cmc, v)
    r_body, n_body = corr(body, v)
    r_mv_cre, _ = corr(cmc[iscre], v[iscre])
    print("\n=== card-level causal check (Pearson r of card value vs feature) ===")
    print(f"  mana value (all cards)      r={r_mv:+.3f}  (n={n_mv})   [expect NEGATIVE]")
    print(f"  mana value (creatures only) r={r_mv_cre:+.3f}          [expect NEGATIVE]")
    print(f"  body P+T (creatures)        r={r_body:+.3f}  (n={n_body})   [expect POSITIVE]")
    print(f"  mean value creatures={100*v[iscre].mean():+.2f}pp  noncreatures={100*v[~iscre].mean():+.2f}pp")

    # opener value is dominated by early-castability (cheap/lands win). Residualize on cost + land-ness
    # to recover "quality FOR its mana value" -- closer to raw card power than the raw substitution value.
    island = np.array([(feats.features(nm) and ("land" in feats.features(nm).types or feats.features(nm).is_basic))
                       or nm.lower() in BASICS for nm in scored], dtype=float)
    m = np.isfinite(cmc)
    Z = np.column_stack([np.ones(m.sum()), cmc[m], island[m]])
    beta, *_ = np.linalg.lstsq(Z, v[m], rcond=None)
    resid = v[m] - Z @ beta
    sc = [nm for i, nm in enumerate(scored) if m[i]]
    order = np.argsort(resid)
    r_body_resid, _ = corr(body[m][iscre[m]], resid[iscre[m]])
    print(f"\n  after residualizing on cost+land:  body P+T (creatures) r={r_body_resid:+.3f}  [expect POSITIVE now]")
    print("\n=== TOP 12 quality-for-cost (value residual after removing MV & land) ===")
    for i in order[::-1][:12]:
        print(f"  {100*resid[i]:+6.2f}pp  {sc[i]}  (mv={cmc[m][i]:.0f}, n={appear[sc[i]]})")
    print("\n=== BOTTOM 12 quality-for-cost ===")
    for i in order[:12]:
        print(f"  {100*resid[i]:+6.2f}pp  {sc[i]}  (mv={cmc[m][i]:.0f}, n={appear[sc[i]]})")


if __name__ == "__main__":
    main()
