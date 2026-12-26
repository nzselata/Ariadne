"""Per-card value readout for the matchup-sequence model (checkpoints/matchup_seq.pt).

Same substitution idea as tools/card_value_readout.py, but reads the value out of the model that
beats the opener baseline: swap a card into a random SIDE-0
event slot (opener or draw) of a REAL paired game -- opponent's actual sequence untouched -- and
average the change in predicted P(side-0 wins). Because draw order and membership are randomized by
the shuffle, this substitution effect is causal on the win scale, and unlike the opener-only
readout it is measured WITH the opponent's context visible.

STRATIFIED BY CUBE: each card is scored only against its PRIMARY cube's games (the cube it's seen
in most) -- the 4 collected cubes have very different sizes/win-rate-sensitivity, and inserting a
card into an unrelated cube's games is an out-of-distribution request the model was never trained
on for that card.

ABSOLUTE (cube-effect-removed) RANKING: raw per-cube pp is NOT comparable across cubes on its own
-- e.g. a bounce/tap-land can out-rank a premium untapped dual simply because its native cube's
average card pool makes ANY fixing swing more decisive, not because it's a better card. Rather than
a within-cube z-score (still relative, cube-local), this script calibrates a per-cube ADDITIVE
OFFSET using cards that bridge 2+ cubes (mostly basics + format staples, ~128 of them) via a
two-way fixed-effects regression: value(card, cube) = card_effect(card) + cube_offset(cube). The
offset is identified purely from bridging cards' within-card, across-cube variation; every other
(single-cube) card's raw value then has that offset subtracted to land on one common scale. This is
the same idea as bridging Elo across leagues via players who played in both.

    python -m tools.card_value_readout_matchup --out data/deckbuild/cube_everdrawn/card_values.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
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

BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints/matchup_seq.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/card_values.csv")
    ap.add_argument("--samples", type=int, default=256, help="real paired games sampled per card")
    ap.add_argument("--min-appear", type=int, default=8, help="only score cards seen in >= this many games")
    ap.add_argument("--top-n", type=int, default=15, help="how many top/bottom cards to print")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}
    games = [json.loads(l) for l in args.obs.open(encoding="utf-8")]
    games = [g for g in games if len(g.get("seats", [])) == 2]
    cubes = sorted({g["cube_idx"] for g in games}); cube_ix = {c: i for i, c in enumerate(cubes)}

    appear = Counter()
    appear_by_cube: dict[str, Counter] = defaultdict(Counter)
    for g in games:
        c = cube_ix[g["cube_idx"]]
        for s in g["seats"]:
            for nm in list(s["opener"]) + list(s.get("draws") or []):
                appear[nm] += 1
                appear_by_cube[nm][c] += 1
    names = sorted(appear)
    name_ix = {nm: i for i, nm in enumerate(names)}

    lk = torch.load(args.light, map_location=device, weights_only=False)
    tok = MtgTokenizer.from_checkpoint(lk)
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=lk["embedding_dim"], d_model=lk["d_model"],
                           n_layers=lk["n_layers"], max_len=lk["max_len"]).to(device)
    enc.load_state_dict(lk["encoder_state_dict"]); enc.eval()
    oracles = [oracle_text_only(catalog.get(nm, {}).get("segment", "")) for nm in names]
    embs = []
    with torch.no_grad():
        for i in range(0, len(oracles), 512):
            embs.append(F.normalize(enc(tok.batch(oracles[i:i + 512], lk["max_len"], device)), dim=-1))
    emb_cache = torch.cat(embs)
    feat_cache = torch.tensor(np.stack([feats.vector(nm) for nm in names]), dtype=torch.float32, device=device)

    mk = torch.load(args.model, map_location=device, weights_only=False)
    L = mk["max_events"]
    net = MatchupSeqNet(mk["card_dim"], STRUCTURED_DIM, len(cubes), d_model=mk["d_model"],
                        n_layers=mk["n_layers"], max_len=L).to(device)
    net.load_state_dict(mk["model_state_dict"]); net.eval()

    # vectorize ALL real games once, identity order (side 0 = seat 0)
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
    side0_mask = torch.from_numpy((ex[:, :, 0] == 1.0) & (~pad)).to(device)
    games_by_cube = {c: torch.where(cub_t == c)[0].to(device) for c in range(len(cubes))}

    g_rng = torch.Generator().manual_seed(args.seed)

    @torch.no_grad()
    def predict(sel):
        ii = idx_t[sel]
        return torch.sigmoid(net(emb_cache[ii], feat_cache[ii], ex_t[sel], pad_t[sel], sca_t[sel], cub_t[sel]))

    @torch.no_grad()
    def predict_override(sel, slot, name):
        ii = idx_t[sel].clone()
        ar = torch.arange(len(sel), device=device)
        ii[ar, slot] = name_ix[name]
        return torch.sigmoid(net(emb_cache[ii], feat_cache[ii], ex_t[sel], pad_t[sel], sca_t[sel], cub_t[sel]))

    def score_in_pool(nm, pool):
        ridx = torch.randint(len(pool), (args.samples,), generator=g_rng).to(device)
        sel = pool[ridx]
        rnd = torch.rand(args.samples, L, generator=g_rng).to(device)
        rnd = rnd.masked_fill(~side0_mask[sel], -1.0)
        slot = rnd.argmax(dim=1)
        base_p = predict(sel)
        mod_p = predict_override(sel, slot, nm)
        return (mod_p - base_p).mean().item()

    scored = [nm for nm in names if appear[nm] >= args.min_appear]
    primary_cube = {nm: appear_by_cube[nm].most_common(1)[0][0] for nm in scored}

    values = {}
    print(f"scoring {len(scored)} cards (>= {args.min_appear} appearances) over {args.samples} real games each, "
          f"each against its PRIMARY cube only...", flush=True)
    for k, nm in enumerate(scored):
        values[nm] = score_in_pool(nm, games_by_cube[primary_cube[nm]])
        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(scored)}", flush=True)

    # cube-relative normalization (still cube-LOCAL -- kept for reference): raw pp swings aren't on
    # the same scale across formats, so z-score against each cube's own mean/std of scored-card
    # values. This does NOT produce an absolute ranking; see the fixed-effects calibration below for
    # that.
    cube_vals = defaultdict(list)
    for nm in scored:
        cube_vals[primary_cube[nm]].append(values[nm])
    cube_stats = {c: (float(np.mean(v)), float(np.std(v) + 1e-9)) for c, v in cube_vals.items()}
    z = {nm: (values[nm] - cube_stats[primary_cube[nm]][0]) / cube_stats[primary_cube[nm]][1] for nm in scored}
    print("\ncube value-swing scale (mean/std of raw pp, over cards native to that cube):")
    for c, (m, s) in sorted(cube_stats.items()):
        print(f"  cube {c}: mean={100*m:+.2f}pp  std={100*s:.2f}pp  ({len(cube_vals[c])} cards)")

    # --- fixed-effects cube-offset calibration (the ABSOLUTE ranking) ---
    # Bridging cards: enough appearances (>= min_appear) in 2+ of the substantial cubes (0,1,2 --
    # cube 3 has only 8 total games and is excluded as too noisy to calibrate against). For each,
    # score it separately in EACH qualifying cube (not just its primary one).
    RELIABLE_CUBES = [c for c in range(len(cubes)) if len(games_by_cube[c]) >= 100]
    bridge_obs = []   # (card_name, cube, value)
    bridge_names = [nm for nm in scored
                    if sum(1 for c in RELIABLE_CUBES if appear_by_cube[nm][c] >= args.min_appear) >= 2]
    print(f"\ncalibrating cube offsets from {len(bridge_names)} bridging cards "
          f"(reliable cubes: {RELIABLE_CUBES})...", flush=True)
    for nm in bridge_names:
        for c in RELIABLE_CUBES:
            if appear_by_cube[nm][c] >= args.min_appear:
                val = values[nm] if c == primary_cube[nm] else score_in_pool(nm, games_by_cube[c])
                bridge_obs.append((nm, c, val))

    # Model: value(card, cube) = scale_c * card_effect(card) + offset_c, fit by alternating least
    # squares on the bridging cells. The SCALE term matters: tools/diagnose_cube_scale.py finds most
    # cube pairs have a cross-cube regression slope significantly != 1, which a pure additive offset cannot represent -- a card genuinely swings more pp in a wider-spread cube.
    # (Do NOT instead normalize by each cube's own value std: that conflates this scale effect with
    # genuine card-POOL differences -- Vintage really does have a wider bomb-to-filler range than
    # Peasant -- and would erase real signal. Scale must be identified from the SAME cards seen in
    # multiple cubes, which is what the bridging cells do.)
    bridge_name_set = set(bridge_names)
    cube_offset = {c: 0.0 for c in range(len(cubes))}
    cube_scale = {c: 1.0 for c in range(len(cubes))}
    if bridge_obs and len(bridge_names) >= 2:
        bnm_ix = {nm: i for i, nm in enumerate(bridge_names)}
        K, C = len(bridge_names), len(cubes)
        yb = np.array([v for _, _, v in bridge_obs])
        cib = np.array([c for _, c, _ in bridge_obs])
        nib = np.array([bnm_ix[nm] for nm, _, _ in bridge_obs])
        card_eff = np.zeros(K); off = np.zeros(C); scl = np.ones(C)
        for _ in range(200):
            for k in range(K):
                m = nib == k
                if m.sum():
                    card_eff[k] = float(np.sum((yb[m] - off[cib[m]]) * scl[cib[m]]) /
                                        max(np.sum(scl[cib[m]] ** 2), 1e-12))
            for c in range(C):
                m = cib == c
                if m.sum() >= 3:
                    Z = np.column_stack([np.ones(m.sum()), card_eff[nib[m]]])
                    b, *_ = np.linalg.lstsq(Z, yb[m], rcond=None)
                    off[c], scl[c] = float(b[0]), float(b[1])
                elif m.sum():
                    off[c] = float(np.mean(yb[m] - card_eff[nib[m]]))
            card_eff -= card_eff.mean()
            s = float(np.mean(np.abs(scl))) or 1.0
            scl /= s; card_eff *= s
        for c in range(C):
            cube_offset[c] = float(off[c])
            cube_scale[c] = float(scl[c]) if abs(scl[c]) > 1e-6 else 1.0
        print("cube calibration from bridging-card ALS fit (scale*card_effect + offset):")
        for c in RELIABLE_CUBES:
            print(f"  cube {c}: scale={cube_scale[c]:.3f}  offset={100*cube_offset[c]:+.2f}pp")
    else:
        print("not enough bridging cards to calibrate -- absolute values will equal raw values.")

    # invert the per-cube transform to put every card on the common card_effect scale
    absolute = {nm: (values[nm] - cube_offset.get(primary_cube[nm], 0.0)) /
                    cube_scale.get(primary_cube[nm], 1.0) for nm in scored}

    ranked = sorted(values.items(), key=lambda kv: kv[1], reverse=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("card,value_pp,value_pp_absolute,value_z_within_cube,primary_cube,is_bridge,"
                "appearances,cmc,power,toughness,is_creature,is_land\n")
        for nm, val in ranked:
            ft = feats.features(nm)
            low = nm.lower()
            is_land = int(low in BASICS or (ft and ("land" in ft.types or ft.is_basic)))
            is_cre = int(bool(ft) and "creature" in ft.types)
            f.write(f"\"{nm}\",{100*val:.3f},{100*absolute[nm]:.3f},{z[nm]:.3f},{primary_cube[nm]},"
                    f"{int(nm in bridge_name_set)},{appear[nm]},{ft.cmc if ft else ''},"
                    f"{ft.power if (ft and is_cre) else ''},{ft.toughness if (ft and is_cre) else ''},{is_cre},{is_land}\n")

    print(f"\nwrote {len(ranked)} card values -> {args.out}")
    print(f"\n=== TOP {args.top_n} (raw, per-primary-cube pp) ===")
    for nm, val in ranked[:args.top_n]:
        print(f"  {100*val:+6.2f}pp  (abs={100*absolute[nm]:+.2f}, z={z[nm]:+.2f})  {nm}  (cube {primary_cube[nm]}, n={appear[nm]})")
    print(f"\n=== BOTTOM {args.top_n} (raw) ===")
    for nm, val in ranked[-args.top_n:]:
        print(f"  {100*val:+6.2f}pp  (abs={100*absolute[nm]:+.2f}, z={z[nm]:+.2f})  {nm}  (cube {primary_cube[nm]}, n={appear[nm]})")

    aranked = sorted(scored, key=lambda nm: absolute[nm], reverse=True)
    print(f"\n=== TOP {args.top_n} BY ABSOLUTE (cube-effect-removed) VALUE ===")
    for nm in aranked[:args.top_n]:
        print(f"  abs={100*absolute[nm]:+.2f}pp  (raw={100*values[nm]:+6.2f}pp)  {nm}  (cube {primary_cube[nm]}, n={appear[nm]})")
    print(f"\n=== BOTTOM {args.top_n} BY ABSOLUTE VALUE ===")
    for nm in aranked[-args.top_n:]:
        print(f"  abs={100*absolute[nm]:+.2f}pp  (raw={100*values[nm]:+6.2f}pp)  {nm}  (cube {primary_cube[nm]}, n={appear[nm]})")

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
    print(f"  mana value (all cards)      r={r_mv:+.3f}  (n={n_mv})")
    print(f"  mana value (creatures only) r={r_mv_cre:+.3f}")
    print(f"  body P+T (creatures)        r={r_body:+.3f}  (n={n_body})")
    print(f"  mean value creatures={100*v[iscre].mean():+.2f}pp  noncreatures={100*v[~iscre].mean():+.2f}pp")

    # raw matchup value is dominated by castability (cheap/lands win). Residualize on cost + land-ness
    # to recover "quality FOR its mana value" -- the fair power comparison, same as the opener readout.
    island = np.array([(feats.features(nm) and ("land" in feats.features(nm).types or feats.features(nm).is_basic))
                       or nm.lower() in BASICS for nm in scored], dtype=float)
    m = np.isfinite(cmc)
    Z = np.column_stack([np.ones(m.sum()), cmc[m], island[m]])
    beta, *_ = np.linalg.lstsq(Z, v[m], rcond=None)
    resid = v[m] - Z @ beta
    sc = [nm for i, nm in enumerate(scored) if m[i]]
    order = np.argsort(resid)
    r_body_resid, _ = corr(body[m][iscre[m]], resid[iscre[m]])
    print(f"\n  after residualizing on cost+land:  body P+T (creatures) r={r_body_resid:+.3f}")
    print(f"\n=== TOP {args.top_n} quality-for-cost (value residual after removing MV & land) ===")
    for i in order[::-1][:args.top_n]:
        print(f"  {100*resid[i]:+6.2f}pp  {sc[i]}  (mv={cmc[m][i]:.0f}, n={appear[sc[i]]})")
    print(f"\n=== BOTTOM {args.top_n} quality-for-cost ===")
    for i in order[:args.top_n]:
        print(f"  {100*resid[i]:+6.2f}pp  {sc[i]}  (mv={cmc[m][i]:.0f}, n={appear[sc[i]]})")


if __name__ == "__main__":
    main()
