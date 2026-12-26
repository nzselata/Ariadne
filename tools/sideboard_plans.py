"""What would the sideboarder bring in and take out for this matchup, and does it agree with its wwd prior? For a
(our archetype, their archetype) pair: a real list of ours (held-out lists first), the estimate a seat carried out of a
real game against a list of theirs (tools/end_of_game_estimates.py), every one of our non-land cards' value per copy
next to the matchup win-when-drawn prior, and the presented board.

The board is the board policy's greedy 60 (Sideboarder.board at -Daz.sbtemp=0): lands pre-slotted, the spell slots
filled one copy at a time, each step the highest-valued copy still available among the 75's spells.

    .venv\\Scripts\\python.exe -m tools.sideboard_plans --ckpt checkpoints/sideboard/warm_v1.pt \\
        --eog data/az/eog_estimates_pool50.npz --pair "Abzan Midrange" "Mono-Red Aggro"
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.mulligan_features import LAND_SLOT, MulliganCardTable  # noqa: E402
from mtg_deckbuild.sideboard_net import SideboardNet  # noqa: E402
from tools.train_sideboarder import FMT, read_75  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--eog", type=Path, required=True)
    ap.add_argument("--wwd", type=Path, default=ROOT / "data/constructed/std_frf_2015/matchup_wwd_pool50.tsv",
                    help="the matchup win-when-drawn prior the net was distilled from (tools/matchup_wwd.py)")
    ap.add_argument("--copy-draw", type=float, default=0.28, help="as train_sideboarder: the chance one copy is drawn")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("OURS", "THEIRS"))
    ap.add_argument("--lists", type=int, default=2, help="lists of ours shown per pair")
    ap.add_argument("--on-play", type=int, default=1)
    ap.add_argument("--prior", type=float, default=None,
                    help="beta, the main-deck prior's weight in the board's logits (default: the checkpoint's)")
    ap.add_argument("--temp", type=float, default=None,
                    help="T: each step's logits are log pi_main(next) + v(next) / T (win probability per copy per nat); "
                         "default the checkpoint's learned T")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = SideboardNet(**ck["cfg"]).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    if a.temp is None:
        a.temp = float(ck.get("T", 0.005))
    names = ck["names"]
    cid = {n: i for i, n in enumerate(names)}
    table = MulliganCardTable(names, a.catalog, Path(ck["embed"]))
    feats = np.concatenate([table.embed, table.struct], axis=1).astype(np.float32)
    is_land = table.struct[:, LAND_SLOT] > 0.5
    PAD = len(names)
    feat_t = torch.from_numpy(np.concatenate([feats, np.zeros((1, feats.shape[1]), np.float32)])).to(dev)
    names_a = {r[0]: r[1] for r in csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = {r[0]: names_a.get(r[1], r[1]) for r in csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                              delimiter="\t") if r and r[0] != "id"}
    seed = {}                                      # (ours, theirs) -> card -> (prior per copy, raw wwd, games drawn)
    for r in csv.DictReader(open(a.wwd, encoding="utf-8"), delimiter="\t"):
        b, nd = float(r["wwd"]), int(r["drawn"])
        seed.setdefault((r["ours"], r["theirs"]), {})[r["card"]] = (
            a.copy_draw * b ** 3 / (b * b + 0.25 / nd + 1e-12), b, nd)
    eog = dict(np.load(a.eog))
    my, opp = eog["my_deck"].astype(str), eog["opp_deck"].astype(str)
    cat = json.loads(a.catalog.read_text(encoding="utf-8"))
    proper = {it["name"].strip('"').lower(): it["name"].strip('"') for it in cat if isinstance(it, dict) and "name" in it}
    vnames = [proper.get(str(v), str(v)) for v in eog["vocab"]]
    v2c = np.array([cid.get(n, PAD) for n in vnames] + [PAD], np.int64)
    held = set(ck.get("held_lists", []))
    field = ck.get("field")
    if field is not None:
        ff = feat_t[torch.tensor([cid[c] for c in field], device=dev)].unsqueeze(0)
        fw = torch.tensor(ck["field_w"], device=dev, dtype=torch.float32).unsqueeze(0)
    rng = np.random.default_rng(0)
    for f, g in a.pair:
        rows = [r for r in range(len(my)) if arch.get(my[r]) == f and arch.get(opp[r]) == g]
        if not rows:
            print(f"\n=== {f} vs {g}: no estimate rows")
            continue
        rows.sort(key=lambda r: (my[r] not in held, rng.random()))
        cell = seed.get((f, g), {})
        shown = set()
        for r in rows:
            if my[r] in shown or len(shown) >= a.lists:
                continue
            shown.add(my[r])
            l75 = read_75(FMT / "dck" / f"{my[r]}.dck")
            cs = [c for c in sorted(l75) if c in cid and not is_land[cid[c]]]
            ev = eog["est_val"][r].astype(np.float32)
            ei = v2c[np.where(ev > 0, eog["est_idx"][r], len(vnames))]
            seen = set(eog["seen_idx"][r][eog["seen_val"][r] > 0].tolist())
            rev = np.array([float(i in seen) for i in eog["est_idx"][r]], np.float32)
            their = (feat_t[torch.tensor(ei, device=dev)].unsqueeze(0), torch.tensor(ev, device=dev).unsqueeze(0),
                     torch.tensor(rev, device=dev).unsqueeze(0))
            n, v, lp0, dm, df = present_board(net, dev, feat_t, cid, PAD, field, ff if field is not None else None,
                                              fw if field is not None else None, l75, cs, their, a.on_play, a.temp,
                                              prior=a.prior if a.prior is not None else float(ck.get("prior_weight", 1.0)))
            top_opp = ", ".join(f"{vnames[k]} {x:.1f}" for k, x in zip(eog["est_idx"][r][:8], eog["est_val"][r][:8]))
            print(f"\n=== {f} ({my[r]}{', HELD OUT' if my[r] in held else ''}) vs {g} ({opp[r]}), "
                  f"{'on the play' if a.on_play else 'on the draw'}")
            print(f"    their estimate: {top_opp} ...")
            print(f"    {'card':<30} {'main':>4} {'side':>4} {'log pi':>7} {'net/copy':>9} {'prior/copy':>10} {'wwd':>7} "
                  f"{'drawn':>6}")
            for c in sorted(cs, key=lambda c: -v[c]):
                sc = cell.get(c)
                print(f"    {c[:30]:<30} {l75[c][0]:>4} {l75[c][1]:>4} {lp0[c]:>+7.2f} {v[c]:>+9.3f} "
                      f"{(f'{sc[0]:+.3f}' if sc else ''):>10} {(f'{sc[1]:+.3f}' if sc else ''):>7} "
                      f"{(str(sc[2]) if sc else ''):>6}")
            delta = {c: n[c] - l75[c][0] for c in cs if n[c] != l75[c][0]}
            print("    BOARD: " + (", ".join(f"{'+' if d > 0 else ''}{d} {c}" for c, d in
                                          sorted(delta.items(), key=lambda kv: -kv[1])) or "no change")
                  + f"  (the matchup's change to the policy's deck, T {a.temp})")


def present_board(net, dev, feat_t, cid, PAD, field, ff, fw, l75, cs, their, on_play, temp, steps=None, prior=1.0):
    """The presented board for one 75 against one opponent estimate, as Sideboarder.board decodes it: (the board's
    main counts, the first step's value per copy, the first step's log pi_main, the matchup decode, the field decode).

    steps=None is the Java decode: the spell slots filled ONE COPY per step, the net re-run before each. steps=k is
    the chunked variant under test: k net runs per decode, each placing a chunk of the remaining slots -- every card's
    remaining copies ranked at that card's current logit, the chunk taking them in order (whole cards first)."""
    tok = torch.tensor([[cid[c] for c in cs]], device=dev)
    cnt = torch.tensor([[[l75[c][0] / 4, l75[c][1] / 4, float(l75[c][0] > 0), float(l75[c][0] == 0)]
                         for c in cs]], device=dev, dtype=torch.float32)
    ctx = torch.tensor([[float(on_play), 0.0]], device=dev)
    pool = torch.tensor([[min(l75[c][0] + l75[c][1], 4) / 4.0 for c in cs]], device=dev)
    cnt_pool = torch.stack([torch.zeros_like(pool), pool, torch.zeros_like(pool), torch.zeros_like(pool)], -1)
    ctx_field = torch.tensor([[float(on_play), -1.0]], device=dev)
    cap = {c: min(l75[c][0] + l75[c][1], 4) for c in cs}

    def step_values(placed):
        """(v, log pi_main) of each card's next copy: the value against this opponent, and the main-deck prior
        (the 75 as a pool, against the field, game-1 context), log-softmaxed over the copies still available."""
        with torch.no_grad():
            pt = torch.tensor([[[placed[c] / 4.0, (cap[c] - placed[c]) / 4.0] for c in cs]], device=dev)
            out = net(feat_t[tok], cnt, tok != PAD, *their, ctx, placed=pt)[0].cpu().numpy()
            if field is None:
                lp = np.zeros(len(cs))
            else:
                lg = net(feat_t[tok], cnt_pool, tok != PAD, ff, fw, torch.zeros_like(fw), ctx_field,
                         placed=pt, head="policy")[0]
                ok = torch.tensor([placed[c] < cap[c] for c in cs], device=dev)
                lp = torch.log_softmax(lg.masked_fill(~ok, -1e9), 0).cpu().numpy()
        return dict(zip(cs, out.tolist())), dict(zip(cs, lp.tolist()))

    v, lp0 = step_values({c: 0 for c in cs})         # the values shown: the first step's
    slots = sum(l75[c][0] for c in cs)

    def decode(matchup: bool) -> dict[str, int]:
        """The policy's greedy 60 from this 75: against this opponent (log pi_main + v / T), or with no
        matchup term (log pi_main alone: the deck it would build against the field)."""
        n_ = {c: 0 for c in cs}
        placed = 0
        k = 0
        while placed < slots:
            avail = [c for c in cs if n_[c] < cap[c]]
            if not avail:
                break
            sv, lp = step_values(n_)
            score = {c: prior * lp[c] + (sv[c] / temp if matchup else 0.0) for c in avail}
            if steps is None:
                n_[max(avail, key=lambda c: score[c])] += 1
                placed += 1
                continue
            take = -(-(slots - placed) // max(1, steps - k))            # this chunk's share of what is left
            for c in sorted(avail, key=lambda c: -score[c]):
                add = min(cap[c] - n_[c], take)
                n_[c] += add
                placed += add
                take -= add
                if take == 0:
                    break
            k += 1
        return n_

    # *** THE BOARD IS THE 60 REBUILT FROM THE 75 AGAINST THIS OPPONENT, APPLIED TO THIS LIST'S OWN MAIN ***
    # (Sideboarder.board): each step beta x log pi_main + v / T, beta the fading warm start; each copy the rebuilt 60
    # plays beyond the main comes in for one it plays fewer of.
    dm = decode(True)
    df = {c: l75[c][0] for c in cs}
    ins = [c for c in cs for _ in range(max(0, dm[c] - df[c]))]
    outs = [c for c in cs for _ in range(max(0, df[c] - dm[c]))]
    n = {c: l75[c][0] for c in cs}
    ins = sorted(ins, key=lambda c: -v[c])
    outs = sorted(outs, key=lambda c: v[c])
    for ci, co in zip(ins, outs):
        if n[ci] < cap[ci] and n[co] > 0:
            n[ci] += 1
            n[co] -= 1
    return n, v, lp0, dm, df


if __name__ == "__main__":
    sys.exit(main())
