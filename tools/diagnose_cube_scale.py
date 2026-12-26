"""Is cross-cube card value related ADDITIVELY or MULTIPLICATIVELY?

card_value_readout_matchup.py calibrates a per-cube ADDITIVE offset
(value = card_effect + cube_offset) from cards bridging 2+ cubes. But the per-cube value spreads
differ noticeably (Legacy wider than Peasant), which an additive offset cannot fix:
a higher-power cube has a wider bomb-to-filler gap, so the SAME card swings more pp there. If the
true relation is value(card,cube) = scale_c * card_effect + offset_c, additive-only calibration
leaves cards from wide-spread cubes systematically over-ranked at the top (and under at the bottom).

This scores every bridging card SEPARATELY IN EACH of its cubes, then:
  1. pairwise regression value_in_A ~ value_in_B -- slope 1 => additive suffices, slope != 1 => scale
  2. fits additive-only vs scale+offset by alternating least squares, compares residual RMSE
     (with a permutation-style baseline: how much would ANY extra free parameter help?)

    python -m tools.diagnose_cube_scale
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/obs.jsonl")
    ap.add_argument("--light", type=Path, default=ROOT / "checkpoints/light/checkpoint-latest.pt")
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints/matchup_seq.pt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/cube_everdrawn/bridge_values.csv")
    ap.add_argument("--samples", type=int, default=512, help="games sampled per (card, cube) cell")
    ap.add_argument("--min-appear", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = CardFeatureTable(args.catalog)
    catalog = {c["name"]: c for c in json.load(args.catalog.open(encoding="utf-8"))}
    games = [json.loads(l) for l in args.obs.open(encoding="utf-8")]
    games = [g for g in games if len(g.get("seats", [])) == 2]
    cubes = sorted({g["cube_idx"] for g in games}); cube_ix = {c: i for i, c in enumerate(cubes)}

    appear_by_cube: dict[str, Counter] = defaultdict(Counter)
    appear = Counter()
    for g in games:
        c = cube_ix[g["cube_idx"]]
        for s in g["seats"]:
            for nm in list(s["opener"]) + list(s.get("draws") or []):
                appear[nm] += 1; appear_by_cube[nm][c] += 1
    names = sorted(appear); name_ix = {nm: i for i, nm in enumerate(names)}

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
    pad_t = torch.from_numpy(pad).to(device); sca_t = torch.from_numpy(sca).to(device)
    cub_t = torch.from_numpy(cub).to(device)
    side0 = torch.from_numpy((ex[:, :, 0] == 1.0) & (~pad)).to(device)
    by_cube = {c: torch.where(cub_t == c)[0].to(device) for c in range(len(cubes))}
    g_rng = torch.Generator().manual_seed(args.seed)

    @torch.no_grad()
    def cell_value(nm, c):
        pool = by_cube[c]
        sel = pool[torch.randint(len(pool), (args.samples,), generator=g_rng).to(device)]
        rnd = torch.rand(args.samples, L, generator=g_rng).to(device).masked_fill(~side0[sel], -1.0)
        slot = rnd.argmax(1)
        ii = idx_t[sel]
        base = torch.sigmoid(net(emb_cache[ii], feat_cache[ii], ex_t[sel], pad_t[sel], sca_t[sel], cub_t[sel]))
        jj = ii.clone(); jj[torch.arange(len(sel), device=device), slot] = name_ix[nm]
        mod = torch.sigmoid(net(emb_cache[jj], feat_cache[jj], ex_t[sel], pad_t[sel], sca_t[sel], cub_t[sel]))
        return (mod - base).mean().item()

    bridge = [nm for nm in names
              if sum(1 for c in range(len(cubes)) if appear_by_cube[nm][c] >= args.min_appear) >= 2]
    print(f"{len(bridge)} bridging cards (>= {args.min_appear} appearances in 2+ cubes); "
          f"scoring each in every qualifying cube ({args.samples} games/cell)...", flush=True)
    cell = {}
    for k, nm in enumerate(bridge):
        for c in range(len(cubes)):
            if appear_by_cube[nm][c] >= args.min_appear:
                cell[(nm, c)] = cell_value(nm, c)
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(bridge)}", flush=True)

    with args.out.open("w", encoding="utf-8") as f:
        f.write("card,cube,value_pp,appearances_in_cube\n")
        for (nm, c), v in sorted(cell.items()):
            f.write(f"\"{nm}\",{c},{100*v:.4f},{appear_by_cube[nm][c]}\n")
    print(f"wrote {len(cell)} (card,cube) cells -> {args.out}\n")

    # --- 1. pairwise regression: value_in_A ~ a + b * value_in_B. b == 1 => additive suffices ---
    print("=== pairwise cross-cube regression (slope 1.0 => additive offset is sufficient) ===")
    for a in range(len(cubes)):
        for b in range(a + 1, len(cubes)):
            both = [(cell[(nm, a)], cell[(nm, b)]) for nm in bridge
                    if (nm, a) in cell and (nm, b) in cell]
            if len(both) < 15:
                continue
            va = np.array([x[0] for x in both]); vb = np.array([x[1] for x in both])
            X = np.column_stack([np.ones(len(vb)), vb])
            beta, *_ = np.linalg.lstsq(X, va, rcond=None)
            resid = va - X @ beta
            se_slope = float(np.sqrt((resid @ resid) / max(len(vb) - 2, 1) /
                                     max(((vb - vb.mean()) ** 2).sum(), 1e-12)))
            r = float(np.corrcoef(va, vb)[0, 1])
            flag = "  <-- slope != 1" if abs(beta[1] - 1.0) > 2 * se_slope else ""
            print(f"  cube{a} ~ cube{b}: n={len(both):3d}  slope={beta[1]:+.3f} +-{se_slope:.3f}  "
                  f"intercept={100*beta[0]:+.2f}pp  r={r:+.3f}{flag}")

    # --- 2. additive-only vs scale+offset fit (alternating least squares) ---
    keys = sorted(cell); bi = {nm: i for i, nm in enumerate(bridge)}
    y = np.array([cell[k] for k in keys])
    ci = np.array([k[1] for k in keys]); ni = np.array([bi[k[0]] for k in keys])
    K = len(bridge); C = len(cubes)

    def fit(with_scale):
        card = np.zeros(K); off = np.zeros(C); scl = np.ones(C)
        for _ in range(200):
            for k in range(K):
                m = ni == k
                if m.sum():
                    card[k] = float(np.sum((y[m] - off[ci[m]]) * scl[ci[m]]) / max(np.sum(scl[ci[m]] ** 2), 1e-12))
            for c in range(C):
                m = ci == c
                if not m.sum():
                    continue
                if with_scale:
                    Z = np.column_stack([np.ones(m.sum()), card[ni[m]]])
                    b, *_ = np.linalg.lstsq(Z, y[m], rcond=None)
                    off[c], scl[c] = float(b[0]), float(b[1])
                else:
                    off[c] = float(np.mean(y[m] - card[ni[m]]))
            card -= card.mean()
            if with_scale:
                s = float(np.mean(np.abs(scl))) or 1.0
                scl /= s; card *= s
        pred = scl[ci] * card[ni] + off[ci]
        return card, off, scl, float(np.sqrt(np.mean((y - pred) ** 2)))

    _, off_a, _, rmse_a = fit(False)
    card_s, off_s, scl_s, rmse_s = fit(True)
    print(f"\n=== model fit on {len(y)} (card,cube) cells, {K} cards x {C} cubes ===")
    print(f"  additive only   (card + offset)          RMSE = {100*rmse_a:.3f}pp   "
          f"[{K + C - 1} free params]")
    print(f"  scale + offset  (scale*card + offset)    RMSE = {100*rmse_s:.3f}pp   "
          f"[{K + 2*C - 2} free params]")
    print(f"  improvement: {100*(rmse_a - rmse_s):.3f}pp  ({100*(1 - rmse_s/max(rmse_a,1e-12)):.1f}% of RMSE)")
    print("\n  fitted per-cube scale (1.0 = reference spread; >1 = card values swing MORE in this cube):")
    for c in range(C):
        print(f"    cube {c}: scale={scl_s[c]:.3f}  offset={100*off_s[c]:+.2f}pp")


if __name__ == "__main__":
    main()
