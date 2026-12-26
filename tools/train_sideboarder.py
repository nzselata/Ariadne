"""What is each of our cards worth, per copy, against the opponent list this estimate describes? The WARM START of the
sideboarder (mtg_deckbuild.sideboard_net.SideboardNet): distil the matchup win-when-drawn prior (tools/matchup_wwd.py,
the limited loop's estimator per (our archetype, their archetype)) into a net over card FEATURES, so a card with no
prior in a matchup -- a sideboard-only card never drawn there -- is valued from the cards it resembles. The board then
explores around it and the net learns from the games.

One sample per row of the end-of-game estimate table (tools/end_of_game_estimates.py): our list is that seat's deck
(its 75's non-lands as tokens), the opponent is the estimate that seat carried out of a real game against its list,
and the targets are the prior at (our archetype, the archetype of that opponent list): wwd shrunk by its sampling
error (beta^3 / (beta^2 + se^2)) times the chance one copy is drawn. Cards without a prior there have no target.
Held out by OUR LIST (10% never trained on): weighted MSE against predicting zero and the correlation on held-out lists.

    .venv\\Scripts\\python.exe -m tools.train_sideboarder --eog data/az/eog_estimates_pool50_cap.npz \\
        --wwd data/constructed/std_frf_2015/matchup_wwd_pool50.tsv --out checkpoints/sideboard/board_v1.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.mulligan_features import LAND_SLOT, MulliganCardTable  # noqa: E402
from mtg_deckbuild.sideboard_net import SideboardNet  # noqa: E402

FMT = Path(r"C:/Users/nadav/Documents/MagicAI/data/constructed/std_frf_2015")


def read_75(path: Path) -> dict[str, list[int]]:
    """name -> [main copies, side copies]"""
    out, sec = {}, None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            sec = line.lower()
            continue
        m = re.match(r"(\d+)\s+(.+?)(\|.*)?$", line)
        if m and sec in ("[main]", "[sideboard]"):
            e = out.setdefault(m.group(2).strip(), [0, 0])
            e[0 if sec == "[main]" else 1] += int(m.group(1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eog", type=Path, required=True)
    ap.add_argument("--wwd", type=Path, required=True, help="tools/matchup_wwd.py table: the prior")
    ap.add_argument("--min-drawn", type=int, default=10, help="games drawn a (matchup, card) wwd needs to be a target")
    ap.add_argument("--imit-weight", type=float, default=1.0,
                    help="weight of the main-deck prior's imitation loss (nats per step) against the value loss")
    ap.add_argument("--tau", type=float, default=0.03,
                    help="spread of cards' true relative wwd: a card's target weight is tau^2 / (tau^2 + se^2)")
    ap.add_argument("--copy-draw", type=float, default=0.28,
                    help="the chance one copy is drawn in a game (cards seen per game over 60): wwd per drawn game "
                         "times this is the value of one copy")
    ap.add_argument("--embed", type=Path, default=ROOT / "data/az/card_embeddings_script_pruned.bin")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.1, help="share of OUR lists held out")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    names_a = {r[0]: r[1] for r in csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = {r[0]: names_a.get(r[1], r[1]) for r in csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                              delimiter="\t") if r and r[0] != "id"}
    # the prior: per (our archetype, their archetype, card), win-when-drawn and the games it was drawn in
    prior: dict[tuple[str, str], dict[str, tuple[float, int]]] = {}
    for r in csv.DictReader(open(a.wwd, encoding="utf-8"), delimiter="	"):
        n = int(r["drawn"])
        if n < a.min_drawn:
            continue
        prior.setdefault((r["ours"], r["theirs"]), {})[r["card"]] = (float(r["wwd"]), n)
    archs = sorted({k[0] for k in prior})
    eog = dict(np.load(a.eog))
    my, opp = eog["my_deck"].astype(str), eog["opp_deck"].astype(str)
    keep = np.array([(arch.get(m), arch.get(o)) in prior for m, o in zip(my, opp)])
    rows = np.flatnonzero(keep)
    lists = sorted(set(my[rows]))
    l75 = {d: read_75(FMT / "dck" / f"{d}.dck") for d in lists}
    cat = json.loads(a.catalog.read_text(encoding="utf-8"))
    proper = {it["name"].strip('"').lower(): it["name"].strip('"') for it in cat if isinstance(it, dict) and "name" in it}
    vnames = [proper.get(str(v), str(v)) for v in eog["vocab"]]
    # the main-deck prior's data: every real list of the format, and the field it was built against (its average main)
    all_ids = sorted(p_.stem for p_ in (FMT / "dck").glob("*.dck"))
    l75_all = {d: (l75[d] if d in l75 else read_75(FMT / "dck" / f"{d}.dck")) for d in all_ids}
    field_avg: dict[str, float] = {}
    for d in all_ids:
        for c, (mn_, _) in l75_all[d].items():
            field_avg[c] = field_avg.get(c, 0.0) + mn_ / len(all_ids)
    field = sorted(c for c, x in field_avg.items() if x >= 0.02)
    names = sorted({c for d in all_ids for c in l75_all[d]} | set(vnames))
    cid = {n: i for i, n in enumerate(names)}
    table = MulliganCardTable(names, a.catalog, a.embed)
    feats = np.concatenate([table.embed, table.struct], axis=1).astype(np.float32)
    is_land = table.struct[:, LAND_SLOT] > 0.5
    PAD = len(names)
    feat_t = torch.from_numpy(np.concatenate([feats, np.zeros((1, feats.shape[1]), np.float32)])).to(dev)
    v2c = np.array([cid[n] for n in vnames] + [PAD], np.int64)

    L = max(sum(1 for c in l75[d] if not is_land[cid[c]]) for d in lists)
    tok = np.full((len(lists), L), PAD, np.int64)
    cnt = np.zeros((len(lists), L, 4), np.float32)
    names_of = []
    for i, d in enumerate(lists):
        cs = [c for c in sorted(l75[d]) if not is_land[cid[c]]]
        names_of.append(cs)
        for j, c in enumerate(cs):
            mn, sd = l75[d][c]
            tok[i, j] = cid[c]
            cnt[i, j] = (mn / 4.0, sd / 4.0, float(mn > 0), float(mn == 0))
    li = {d: i for i, d in enumerate(lists)}
    s_list = np.array([li[my[r]] for r in rows])
    # targets per sample: the prior at (our archetype, the archetype of the list this row's estimate is of). A card
    # with no prior there (never drawn in that matchup: a sideboard-only card) has NO target -- its value comes from
    # its features, which is how it learns from the cards it resembles
    tgt = np.zeros((len(rows), L), np.float32)
    wt = np.zeros((len(rows), L), np.float32)
    memo: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for n_, r in enumerate(rows):
        i = s_list[n_]
        key = (i, arch[opp[r]])
        if key not in memo:
            pr = prior[(arch[my[r]], arch[opp[r]])]
            b_ = np.zeros(L, np.float64)
            n_d = np.ones(L, np.float64)
            w_ = np.zeros(L, np.float32)
            for j, c in enumerate(names_of[i]):
                if c in pr:
                    b_[j], n_d[j] = pr[c]
                    w_[j] = 1.0
            # *** CENTRED ON THE LIST'S AVERAGE MAIN-DECK CARD IN THE MATCHUP, THEN SHRUNK. *** wwd carries the deck's
            # level: when our deck is the control deck its undrawn games are its short losses, so every card it plays
            # reads high. A board compares cards within one list, so the level is not information, and left in, the net
            # learns "sweepers are good" from the decks whose every card reads high, regardless of who the opponent is.
            # *** A THIN CARD IS FILLED IN BY THE CARDS IT RESEMBLES, NOT SHRUNK TO A CONSTANT. *** Its relative value
            # is the target as measured, weighted by how much of it is signal: tau^2 / (tau^2 + se^2), se of a win rate
            # over its drawn games, tau the spread of true relative values (--tau). Shrunk to zero instead, a thin card
            # reads as the deck's average card whatever it is; weighted, the net predicts it from its features and the
            # opponent's list, learned on the well-measured cards (a sweeper against a creature-light list is a blank,
            # learned from the sweepers drawn there often).
            mw = cnt[i, :, 0] * w_
            c_ = b_ - (float((b_ * mw).sum() / mw.sum()) if mw.sum() > 0 else 0.0)
            t_ = np.where(w_ > 0, a.copy_draw * c_, 0.0).astype(np.float32)
            w_ = np.where(w_ > 0, a.tau ** 2 / (a.tau ** 2 + 0.25 / n_d), 0.0).astype(np.float32)
            memo[key] = (t_, w_)
        tgt[n_], wt[n_] = memo[key]
    est_val = eog["est_val"][rows].astype(np.float32)
    raw = eog["est_idx"][rows].astype(np.int64)
    est_idx = v2c[np.where(est_val > 0, raw, len(vnames))]
    rev = np.zeros_like(est_val)
    for j in range(eog["seen_idx"].shape[1]):
        sj, sv = eog["seen_idx"][rows][:, j:j + 1], eog["seen_val"][rows][:, j:j + 1]
        rev = np.maximum(rev, ((raw == sj) & (sv > 0)).astype(np.float32))
    T = lambda x: torch.as_tensor(x, device=dev)
    # imitation lists: each 75's non-lands as a pool (total copies), the target its main copies
    Li = max(sum(1 for c in l75_all[d] if not is_land[cid[c]]) for d in all_ids)
    tok_im = np.full((len(all_ids), Li), PAD, np.int64)
    pool_im = np.zeros((len(all_ids), Li), np.float32)
    main_im = np.zeros((len(all_ids), Li), np.float32)
    for i, d in enumerate(all_ids):
        for j, c in enumerate(c_ for c_ in sorted(l75_all[d]) if not is_land[cid[c_]]):
            tok_im[i, j] = cid[c]
            pool_im[i, j] = min(sum(l75_all[d][c]), 4)
            main_im[i, j] = min(l75_all[d][c][0], 4)
    im_held = rng.random(len(all_ids)) < a.holdout
    im_tr, im_va = np.flatnonzero(~im_held), np.flatnonzero(im_held)
    tok_im_t, pool_im_t, main_im_t = T(tok_im), T(pool_im), T(main_im)
    field_f = feat_t[T(np.array([cid[c] for c in field]))].unsqueeze(0)
    field_w = T(np.array([field_avg[c] for c in field], np.float32)).unsqueeze(0)
    tok_t, cnt_t, sl_t = T(tok), T(cnt), T(s_list)
    ei_t, ev_t, rv_t, tg_t, wt_t = T(est_idx), T(est_val), T(rev), T(tgt), T(wt)
    held = set(rng.choice(lists, size=int(len(lists) * a.holdout), replace=False))
    is_val = np.array([my[r] in held for r in rows])
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"{len(rows):,} samples over {len(lists):,} lists of {len(archs)} archetypes; train {len(tr):,}, held-out "
          f"{len(va):,} from {len(held)} lists; setup {time.time() - t0:.0f}s", flush=True)

    net = SideboardNet(feats.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    # the two losses on one scale: the value regression over the targets' weighted second moment (its "predict 0"
    # error), the imitation cross-entropy in nats per step
    v_scale = float((wt[tr] * tgt[tr] ** 2).sum() / wt[tr].sum())

    def placed_draw(mn_t, cap_t):
        """A random partial deck: each card's placed copies Binomial(its main copies, f), f uniform per row."""
        f = torch.rand(mn_t.shape[0], 1, device=dev).expand_as(mn_t)
        pl_ = torch.binomial(mn_t, f)
        return pl_, torch.stack([pl_ / 4.0, (cap_t - pl_) / 4.0], -1)

    def forward(ix, placed=True):
        ix = T(ix)
        o = tok_t[sl_t[ix]]
        c = cnt_t[sl_t[ix]]
        ctx = torch.stack([torch.randint(0, 2, (len(ix),), device=dev).float(), torch.zeros(len(ix), device=dev)], 1)
        pl = None
        if placed:
            _, pl = placed_draw(c[..., 0] * 4.0, torch.clamp((c[..., 0] + c[..., 1]) * 4.0, max=4.0))
        p = net(feat_t[o], c, o != PAD, feat_t[ei_t[ix]], ev_t[ix], rv_t[ix], ctx, placed=pl)
        return p, tg_t[ix], wt_t[ix]

    def policy_logits(o, pool, placed_v, pl, play):
        """The main-deck prior's step logits: the 75 shown as a pool, against the field, in game-1 context; copies no
        longer available masked."""
        cnt_p = torch.stack([torch.zeros_like(pool), pool / 4.0, torch.zeros_like(pool), torch.zeros_like(pool)], -1)
        b = o.shape[0]
        ctx = torch.stack([play, torch.full((b,), -1.0, device=dev)], 1)
        lg = net(feat_t[o], cnt_p, o != PAD, field_f.expand(b, -1, -1), field_w.expand(b, -1),
                 torch.zeros_like(field_w).expand(b, -1), ctx, placed=pl, head="policy")
        return lg.masked_fill((o == PAD) | (pool - placed_v <= 0), -1e9)

    def imitation(ix):
        ix = T(ix)
        o, pool, mn_ = tok_im_t[ix], pool_im_t[ix], main_im_t[ix]
        pl_v, pl = placed_draw(mn_, pool)
        lg = policy_logits(o, pool, pl_v, pl, torch.randint(0, 2, (len(ix),), device=dev).float())
        rem = mn_ - pl_v
        tot = rem.sum(1)
        ok = tot > 0
        q = rem / tot.clamp(min=1.0).unsqueeze(1)
        return -(q * torch.log_softmax(lg, 1)).sum(1)[ok].mean()

    @torch.no_grad()
    def evaluate():
        net.eval()
        ps, ys = [], []
        se = sz = n = 0.0
        for s in range(0, len(va), 2048):
            p, y, w = forward(va[s:s + 2048], placed=False)
            m = w >= 0.5                                     # the cards measured well enough to score against
            se += float((w * (p - y) ** 2)[m].sum()); sz += float((w * y ** 2)[m].sum()); n += float(w[m].sum())
            ps.append(p[m].cpu().numpy()); ys.append(y[m].cpu().numpy())
        p, y = np.concatenate(ps), np.concatenate(ys)
        # the main-deck prior on lists it never trained on: its cross-entropy, and its GREEDY 60 against the real main
        ce = float(np.mean([float(imitation(im_va[s:s + 512])) for s in range(0, len(im_va), 512)]))
        o, pool, mn_ = tok_im_t[T(im_va)], pool_im_t[T(im_va)], main_im_t[T(im_va)]
        got = torch.zeros_like(pool)
        for _ in range(int(mn_.sum(1).max())):
            need = got.sum(1) < mn_.sum(1)
            lg = policy_logits(o, pool, got, torch.stack([got / 4.0, (pool - got) / 4.0], -1),
                               torch.ones(len(im_va), device=dev))
            k = lg.argmax(1)
            got[torch.arange(len(im_va), device=dev)[need], k[need]] += 1
        rebuilt = float(torch.minimum(got, mn_).sum() / mn_.sum())
        return se / n, sz / n, float(np.corrcoef(p, y)[0, 1]), ce, rebuilt

    v = evaluate()
    print(f"start: held-out value MSE {v[0]:.6f} (predicting 0: {v[1]:.6f}), corr {v[2]:+.3f}; main-deck prior "
          f"{v[3]:.3f} nats/step, greedy rebuilds {v[4]:.3f} of the real main", flush=True)
    best = float("inf")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    nb = max(1, (len(tr) - a.batch_size + 1) // a.batch_size)
    for ep in range(a.epochs):
        net.train()
        rng.shuffle(tr)
        t1 = time.time()
        for k_ in range(nb):
            p, y, w = forward(tr[k_ * a.batch_size:(k_ + 1) * a.batch_size])
            loss = (w * (p - y) ** 2).sum() / w.sum().clamp(min=1e-6) / v_scale
            loss = loss + a.imit_weight * imitation(rng.choice(im_tr, a.batch_size))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = evaluate()
        flag = ""
        score = v[0] / v[1] + v[3]                           # both held-out losses on the training objective's scale
        if score < best:
            best = score
            flag = "  (best; saved)"
            torch.save({"state": net.state_dict(), "cfg": net.cfg, "names": names, "embed": str(a.embed),
                        "held_lists": sorted(held), "unit_scale": 1.0, "val": v, "field": field,
                        "field_w": [field_avg[c] for c in field]}, a.out)
        print(f"epoch {ep + 1}/{a.epochs}: held-out value MSE {v[0]:.6f} (predicting 0: {v[1]:.6f}), corr {v[2]:+.3f}; "
              f"main-deck prior {v[3]:.3f} nats/step, greedy rebuilds {v[4]:.3f} of the real main  "
              f"{time.time() - t1:.0f}s{flag}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
