"""Counterfactual feature sweeps on the matchup-sequence model (checkpoints/matchup_seq.pt).

Same idea as tools/value_sweep.py, but on the model that actually beats the opener baseline:
hold a base card's (frozen) text embedding fixed, override
ONE structured attribute -- mana value, power, toughness, or card type -- and splice it into a
random SIDE-0 event slot of a REAL paired game (both players' actual draw sequences, opponent
untouched), reading the model's predicted P(side-0 wins). This isolates structured-feature
sensitivity with the opponent's context held fixed, instead of a vacuum opening hand.

STRATIFIED BY CUBE: each base card is only spliced into games from the cube(s) it actually appears
in (the 4 collected cubes differ a lot in size/win rate; see card_value_readout_matchup.py's
docstring) -- inserting into an unrelated cube's games would be an out-of-distribution request for
the model, not a measured effect.

    python -m tools.value_sweep_matchup                       # averaged over a base-card sample
    python -m tools.value_sweep_matchup --card "Grizzly Bears"  # a single named card
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_matchup_seq import EXTRA_DIM, MatchupSeqNet, build_stream

# structured-vector indices (see mtg_deckbuild/card_features.py layout comment)
I_CMC, I_GEN, I_CRE, I_INS, I_SOR, I_POW, I_TOU = 0, 1, 16, 17, 18, 23, 24


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints/matchup_seq.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--card", type=str, default=None, help="sweep one named card (default: average a sample)")
    ap.add_argument("--n-base", type=int, default=40, help="base cards to average over (ignored with --card)")
    ap.add_argument("--games", type=int, default=384, help="real paired games sampled per (base, value)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}
    games = [json.loads(l) for l in args.obs.open(encoding="utf-8")]
    games = [g for g in games if len(g.get("seats", [])) == 2]
    cubes = sorted({g["cube_idx"] for g in games}); cube_ix = {c: i for i, c in enumerate(cubes)}

    lk = torch.load(args.light, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(lk)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=lk["embedding_dim"], d_model=lk["d_model"],
                           n_layers=lk["n_layers"], max_len=lk["max_len"]).to(device)
    enc.load_state_dict(lk["encoder_state_dict"]); enc.eval()

    def embed(nms):
        with torch.no_grad():
            return F.normalize(enc(tok.batch([oracle_text_only(catalog.get(n, {}).get("segment", "")) for n in nms],
                                             lk["max_len"], device)), dim=-1)

    names = sorted({nm for g in games for s in g["seats"] for nm in (list(s["opener"]) + list(s.get("draws") or []))})
    name_ix = {nm: i for i, nm in enumerate(names)}
    emb_cache = embed(names)
    feat_cache = torch.tensor(np.stack([feats.vector(nm) for nm in names]), dtype=torch.float32, device=device)

    mk = torch.load(args.model, map_location=device, weights_only=False)
    L = mk["max_events"]
    net = MatchupSeqNet(mk["card_dim"], STRUCTURED_DIM, len(cubes), d_model=mk["d_model"],
                        n_layers=mk["n_layers"], max_len=L).to(device)
    net.load_state_dict(mk["model_state_dict"]); net.eval()

    # vectorize ALL real games once, identity order (side 0 = seat 0), no swap augmentation needed
    N = len(games)
    idx = np.zeros((N, L), np.int64); ex = np.zeros((N, L, EXTRA_DIM), np.float32)
    pad = np.ones((N, L), bool); sca = np.zeros((N, 3), np.float32); cub = np.zeros(N, np.int64)
    for gi, g in enumerate(games):
        seats = {s["seat"]: s for s in g["seats"]}
        on_play_seat = 0 if seats[0].get("on_play") else 1
        stream = build_stream(seats, on_play_seat, (0, 1))[:L]
        for j, (nm, side, is_open) in enumerate(stream):
            idx[gi, j] = name_ix[nm]
            ex[gi, j] = (1.0 if side == 0 else -1.0, float(is_open), j / max(L - 1, 1))
            pad[gi, j] = False
        sca[gi] = (seats[0]["hand_size"] - 7, seats[1]["hand_size"] - 7, float(seats[0].get("on_play") or 0))
        cub[gi] = cube_ix[g["cube_idx"]]
    idx_t = torch.from_numpy(idx).to(device); ex_t = torch.from_numpy(ex).to(device)
    pad_t = torch.from_numpy(pad).to(device); sca_t = torch.from_numpy(sca).to(device); cub_t = torch.from_numpy(cub).to(device)
    side0_mask = torch.from_numpy((ex[:, :, 0] == 1.0) & (~pad)).to(device)   # (N,L) True at side-0 event slots
    games_by_cube = {c: torch.where(cub_t == c)[0].to(device) for c in range(len(cubes))}

    g_rng = torch.Generator().manual_seed(args.seed)

    def sample_games_with_slot(S, cube_pool):
        """S real games from `cube_pool` (with replacement) + one random SIDE-0 event slot to override."""
        ridx = torch.randint(len(cube_pool), (S,), generator=g_rng).to(device)
        sel = cube_pool[ridx]
        rnd = torch.rand(S, L, generator=g_rng).to(device)
        rnd = rnd.masked_fill(~side0_mask[sel], -1.0)
        slot = rnd.argmax(dim=1)
        return sel, slot

    @torch.no_grad()
    def predict_override(sel, slot, card_emb, card_feat):
        ii = idx_t[sel]
        e = emb_cache[ii].clone(); fe = feat_cache[ii].clone()
        ar = torch.arange(len(sel), device=device)
        e[ar, slot] = card_emb; fe[ar, slot] = card_feat
        return torch.sigmoid(net(e, fe, ex_t[sel], pad_t[sel], sca_t[sel], cub_t[sel]))

    def is_cre(nm):
        f = feats.features(nm); return bool(f) and "creature" in f.types
    def is_land(nm):
        f = feats.features(nm); return bool(f) and ("land" in f.types or f.is_basic)
    appear = Counter()
    native_cubes: dict[str, set[int]] = {}
    for g in games:
        c = cube_ix[g["cube_idx"]]
        for s in g["seats"]:
            for nm in list(s["opener"]) + list(s.get("draws") or []):
                appear[nm] += 1
                native_cubes.setdefault(nm, set()).add(c)

    def cube_pool_for(nm):
        return torch.cat([games_by_cube[c] for c in native_cubes[nm]])

    if args.card:
        base_names = [args.card]
    else:
        cand = [nm for nm in names if appear[nm] >= 20 and not is_land(nm)]
        idx_sel = torch.randperm(len(cand), generator=g_rng)[:args.n_base]
        base_names = [cand[i] for i in idx_sel.tolist()]
    base_emb = embed(base_names)
    base_feat = torch.tensor(np.stack([feats.vector(nm) for nm in base_names]), dtype=torch.float32, device=device)
    base_cre = torch.tensor([is_cre(nm) for nm in base_names], dtype=torch.bool)

    def predict_with(card_emb, card_feat, base_names_here, mask_base=None):
        outs = []
        for bi in range(card_emb.shape[0]):
            if mask_base is not None and not mask_base[bi]:
                continue
            sel, slot = sample_games_with_slot(args.games, cube_pool_for(base_names_here[bi]))
            p = predict_override(sel, slot, card_emb[bi:bi + 1].expand(args.games, -1),
                                 card_feat[bi:bi + 1].expand(args.games, -1))
            outs.append(p.mean().item())
        return float(np.mean(outs)), float(np.std(outs) / max(len(outs), 1) ** 0.5)

    tag = f"card='{args.card}'" if args.card else f"{len(base_names)} base cards"
    print(f"matchup-seq model {args.model.name} | {tag} | {args.games} real paired games each\n", flush=True)

    def sweep(title, note, values, make_feat, mask=None):
        print(f"=== {title} ===  ({note})")
        base = None
        for v in values:
            cf = base_feat.clone(); make_feat(cf, v)
            mean, se = predict_with(base_emb, cf, base_names, mask)
            d = "" if base is None else f"  (d {100*(mean-base):+.2f}pp)"
            if base is None:
                base = mean
            print(f"  {title.split()[0]:>10}={v:<4}  win={100*mean:5.2f}%  +-{100*se:.2f}{d}")
        print()

    sweep("mana_value", "raising a card's mana value (as generic cost), text fixed",
          [0, 1, 2, 3, 4, 5, 6, 7], lambda cf, v: (cf[:, I_CMC].fill_(v / 10.0), cf[:, I_GEN].fill_(v / 10.0)))

    sweep("power", "raising creature power, toughness/text/cost fixed (creature base cards only)",
          [0, 1, 2, 3, 4, 5, 6, 7, 8], lambda cf, v: cf[:, I_POW].fill_(v / 10.0), mask=base_cre)

    sweep("toughness", "raising creature toughness, power/text/cost fixed (creature base cards only)",
          [0, 1, 2, 3, 4, 5, 6, 7, 8], lambda cf, v: cf[:, I_TOU].fill_(v / 10.0), mask=base_cre)

    print("=== card_type ===  (creature vs instant vs sorcery one-hot, text/cost/P-T fixed)")
    def set_type(cf, which):
        for j in (I_CRE, I_INS, I_SOR):
            cf[:, j].fill_(0.0)
        cf[:, which].fill_(1.0)
    base = None
    for label, j in [("creature", I_CRE), ("instant", I_INS), ("sorcery", I_SOR)]:
        cf = base_feat.clone(); set_type(cf, j)
        mean, se = predict_with(base_emb, cf, base_names)
        d = "" if base is None else f"  (d {100*(mean-base):+.2f}pp vs creature)"
        if base is None:
            base = mean
        print(f"  {label:>10}       win={100*mean:5.2f}%  +-{100*se:.2f}{d}")

    print("\n=== instant_vs_sorcery (spell base cards only, paired flag swap) ===")
    def is_spell(nm):
        f = feats.features(nm)
        return bool(f) and ("instant" in f.types or "sorcery" in f.types) and "creature" not in f.types
    spell_names = [nm for nm in names if is_spell(nm) and appear.get(nm, 0) >= 20] if not args.card else \
                  ([args.card] if is_spell(args.card) else [])
    if not spell_names:
        print("  (no spell base cards available)")
    else:
        sel = torch.randperm(len(spell_names), generator=g_rng)[:args.n_base]
        sp_names = [spell_names[i] for i in sel.tolist()]
        sp_emb = embed(sp_names)
        sp_feat = torch.tensor(np.stack([feats.vector(nm) for nm in sp_names]), dtype=torch.float32, device=device)
        cf_i = sp_feat.clone(); set_type(cf_i, I_INS)
        cf_s = sp_feat.clone(); set_type(cf_s, I_SOR)
        mi, si = predict_with(sp_emb, cf_i, sp_names)
        ms, ss = predict_with(sp_emb, cf_s, sp_names)
        print(f"  {len(sp_names)} real spells; text/cost held fixed, only the type flag swapped:")
        print(f"     as instant   win={100*mi:5.2f}%  +-{100*si:.2f}")
        print(f"     as sorcery   win={100*ms:5.2f}%  +-{100*ss:.2f}   (instant - sorcery = {100*(mi-ms):+.2f}pp)")


if __name__ == "__main__":
    main()
