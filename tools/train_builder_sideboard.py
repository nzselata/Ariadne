"""Which cards does the builder bring in and take out between games, given its own game-1 deck and what the match showed?

The factored builder's SPELL net sideboards with its own head, DeckBuilderNet.sb_head + opp_proj -- the design of the
17lands sideboarder (mtg_deckbuild/train_sideboard.py) on today's trunk. Java: BuilderNet.sideboard, NetBuilder.board
(the rollout board, DraftRollout.BOARD).

*** THE GAME-1 DECK IS IN THE DECK VIEW. *** The net is queried with deck_counts = the deck being boarded and
deck_limits = the pool, so every card's token carries whether it is in the deck and how many spares the pool holds, and
the deck pool summarises what is being played. Each pool card gets a bring-in and a take-out logit against that deck.
A rebuild from an empty deck cannot say "keep this deck": it re-derives it, and any shift to its scores moves cards.

*** PER-CARD TARGETS, NO-CHANGE TRANSITIONS INCLUDED. *** Bring-in is scored only where the pool has a spare copy,
take-out only where the deck holds one. Most transitions change nothing; they are negatives for every card, which is
what makes "keep the deck" the head's own answer.

*** ONLY sb_head AND opp_proj TRAIN. *** The trunk is the live builder; letting it move would change every game-1 build.

*** SERVED AT OUR SETTINGS. *** skill / is_traditional go in as NetBuilder serves them (SELFPLAY_SKILL,
SELFPLAY_IS_TRADITIONAL), with the format context and the five basics at the universe's cap, so the head reads the
trunk exactly as Java computes it. The sideboard context [opp W,U,B,R,G, won the previous game, game 3 is next, skill
bucket] carries the 17lands player's bucket; Java asks for a strong player's.

*** THE DECODE (NetBuilder.board) *** swaps k SPELL pairs, k = round(min(sum p_in, sum p_out)) over spells: the
expected number of cards a player like this moves, zero whenever the expectation rounds to zero. The mana net then
rebuilds the lands for the boarded spells, as it builds every mana base. The readout below runs that decode on held-out transitions next to what the humans did.

*** VALIDATION HOLDS OUT WHOLE SETS *** (default FDN,BLB,OTJ): M10-M15 are never in 17lands, so transfer to unseen
sets is the question.

    .venv\\Scripts\\python.exe -m tools.train_builder_sideboard --steps 20000
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.rnad_feed import load_card_matrix  # noqa: E402
from mtg_deckbuild.net import BOARD_CTX, DeckBuilderNet, has_board, has_sb_wwd  # noqa: E402
from tools.sideboard_common import (BASIC_LIMIT, BASICS, SELFPLAY_IS_TRADITIONAL, SELFPLAY_SKILL,  # noqa: E402
                                    land_rows, load_17lands_wwd, load_index, other_gpu_users, resolve)

class Data:
    """17lands transitions as per-transition slot lists: the pool's non-basic cards, then the five basics at the cap."""

    def __init__(self, data: Path, index: dict[str, int], is_land: np.ndarray):
        keys = list(index)
        self.basic_rows = np.array([index[b] for b in BASICS], np.int64)
        ents, pools, g1s, g2s, lens, ctxs, sets, fmts = [], [], [], [], [], [], [], []
        self.set_names = []
        self.unresolved = 0
        for si, p in enumerate(sorted(data.glob("*.npz"))):
            z = np.load(p, allow_pickle=True)
            rows = np.array([resolve(str(x), index, keys) for x in z["names"]], dtype=object)
            self.unresolved += int(sum(r is None for r in rows))
            rowmap = np.array([-1 if r is None else r for r in rows], dtype=np.int64)
            fmt = sorted({int(r) for r in rowmap if r >= 0 and r not in set(self.basic_rows.tolist())})
            fmts.append(np.array(fmt, np.int64))
            e = rowmap[z["entries"].astype(np.int64)]
            el = z["entry_len"].astype(np.int64)
            off = np.concatenate([[0], np.cumsum(el)])
            pc, c1, c2 = z["pool_cnt"].astype(np.float32), z["g1_cnt"].astype(np.float32), z["g2_cnt"].astype(np.float32)
            # Re-lay each transition: its resolved non-basic entries, then the five basics (deck counts from the
            # entries, pool at the cap) -- the axis NetBuilder builds on.
            isb = np.isin(e, self.basic_rows)
            keep = (e >= 0) & ~isb
            new_len = np.add.reduceat(keep.astype(np.int64), off[:-1]) if len(el) else np.zeros(0, np.int64)
            new_len = np.where(el > 0, new_len, 0) + 5
            bidx = np.searchsorted(self.basic_rows[np.argsort(self.basic_rows)], e)
            order = np.argsort(self.basic_rows)
            b1 = np.zeros((len(el), 5), np.float32)
            b2 = np.zeros((len(el), 5), np.float32)
            tid = np.repeat(np.arange(len(el)), el)
            for k in np.nonzero(isb)[0]:
                j = order[bidx[k]]
                b1[tid[k], j] += c1[k]
                b2[tid[k], j] += c2[k]
            n_tot = int(new_len.sum())
            E = np.empty(n_tot, np.int64); PC = np.empty(n_tot, np.float32)
            C1 = np.empty(n_tot, np.float32); C2 = np.empty(n_tot, np.float32)
            noff = np.concatenate([[0], np.cumsum(new_len)])
            kept_t = tid[keep]
            # position of each kept entry within its transition
            pos_in = np.arange(keep.sum()) - np.concatenate([[0], np.cumsum(np.bincount(kept_t, minlength=len(el)))])[kept_t]
            dst = noff[kept_t] + pos_in
            E[dst], PC[dst], C1[dst], C2[dst] = e[keep], pc[keep], c1[keep], c2[keep]
            bdst = (noff[1:] - 5)[:, None] + np.arange(5)[None, :]
            E[bdst] = self.basic_rows[None, :]
            PC[bdst] = BASIC_LIMIT
            C1[bdst], C2[bdst] = b1, b2
            ents.append(E); pools.append(PC); g1s.append(C1); g2s.append(C2); lens.append(new_len)
            oc = z["opp_colors"].astype(np.int64)
            bk = z["bucket"].astype(np.float32)
            c = np.zeros((len(el), BOARD_CTX), np.float32)
            for b in range(5):
                c[:, b] = (oc >> b) & 1
            c[:, 5] = z["won_g1"]
            c[:, 6] = (z["transition"] == 2)
            c[:, 7] = np.where(np.isfinite(bk), bk, 0.5)
            ctxs.append(c)
            sets.append(np.full(len(el), si, np.int16))
            self.set_names.append(p.stem)
        self.ent = np.concatenate(ents)
        self.pool = np.concatenate(pools)
        self.g1 = np.concatenate(g1s)
        self.g2 = np.concatenate(g2s)
        self.len = np.concatenate(lens)
        self.off = np.concatenate([[0], np.cumsum(self.len)])
        self.ctx = np.concatenate(ctxs)
        self.set = np.concatenate(sets)
        self.fmt_rows = fmts
        self.is_land = is_land

    def __len__(self):
        return len(self.len)

    def batch(self, idx: np.ndarray, device):
        L = self.len[idx]
        P = int(L.max())
        pos = np.arange(P)[None, :]
        valid = pos < L[:, None]
        src = np.where(valid, self.off[idx][:, None] + pos, 0)
        t = lambda a: torch.from_numpy(np.where(valid, a[src], 0).astype(np.float32)).to(device)
        rows = np.where(valid, self.ent[src], 0)
        return dict(rows=torch.from_numpy(rows).to(device), valid=torch.from_numpy(valid).to(device),
                    pool=t(self.pool), g1=t(self.g1), g2=t(self.g2),
                    land=torch.from_numpy(valid & self.is_land[rows]).to(device),
                    ctx=torch.from_numpy(self.ctx[idx]).to(device),
                    set=torch.from_numpy(self.set[idx].astype(np.int64)).to(device))


MAX_SWAPS = 6          # NetBuilder.BOARD_MAX_SWAPS: a runaway expectation is capped, as the 17lands sideboarder was


def load_spell(path: Path, device, sb_wwd: bool | None = None):
    """The spell net; `sb_wwd` True adds the sideboard path's per-card value input to a checkpoint without one
    (zero-init), None keeps whatever the checkpoint has."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    want = has_sb_wwd(sd) if sb_wwd is None else sb_wwd
    if has_sb_wwd(sd) and not want:
        raise SystemExit(f"{path} carries sb_wwd_proj; it cannot be served without its value input")
    net = DeckBuilderNet(static_dim=int(ck["static_dim"]), d_model=int(ck["d_model"]), use_meta=False,
                         board=has_board(sd), sb_wwd=want)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if unexpected or [k for k in missing if not k.startswith("sb_wwd_proj.")]:
        raise SystemExit(f"{path}: missing {missing} unexpected {unexpected}")
    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith(("sb_head.", "opp_proj.", "sb_wwd_proj.")))
    return ck, net.to(device).eval()


def wwd_table(D, index: dict, stats: Path, device) -> torch.Tensor:
    """(sets, matrix rows) within-set 17lands GIH WR z, NaN where a card has none (too few games, or a basic).
    PremierDraft, which is best-of-one: every game is a game 1, so it is the maindeck value boarding cannot bias."""
    keys = list(index)
    z = load_17lands_wwd(stats)
    rows = max(index.values()) + 1
    t = np.full((len(D.set_names), rows), np.nan, np.float32)
    for si, name in enumerate(D.set_names):
        for n, v in z.get(name, {}).items():
            r = resolve(n, index, keys)
            if r is not None:
                t[si, r] = v
    return torch.from_numpy(t).to(device)


def wwd_feats(table: torch.Tensor, b) -> torch.Tensor:
    """(B, P, 2) [z, missing] per slot: the sideboard path's value input."""
    w = table[b["set"][:, None], b["rows"]]
    miss = torch.isnan(w) | ~b["valid"]
    return torch.stack([torch.nan_to_num(w, nan=0.0).masked_fill(miss, 0.0), miss.float()], -1)


def head_logits(net, M, fmt_ctx, b, ctx=None, wwd=None):
    """(sb_in, sb_out) logits over the batch's slots, the game-1 deck in the deck view."""
    B = b["rows"].shape[0]
    stat = M[b["rows"]]
    g1, pool = b["g1"], b["pool"]
    _, _, sb_in, sb_out = net(deck_static=stat, deck_counts=g1, deck_limits=pool, deck_valid=g1 > 0,
                              pool_static=stat, pool_counts=g1, pool_limits=pool, pool_valid=pool > 0,
                              cand_legal=pool > 0, format_ctx=fmt_ctx[b["set"]],
                              skill=torch.full((B,), SELFPLAY_SKILL, device=pool.device),
                              is_traditional=torch.full((B,), SELFPLAY_IS_TRADITIONAL, device=pool.device),
                              opp_colors=b["ctx"] if ctx is None else ctx, return_sideboard=True,
                              sb_wwd=None if wwd is None else wwd_feats(wwd, b))
    return sb_in, sb_out


def masks(b):
    g1, g2, pool, valid = b["g1"], b["g2"], b["pool"], b["valid"]
    m_in, m_out = valid & (pool - g1 > 0), valid & (g1 > 0)
    return m_in, m_out, (g2 > g1).float(), (g2 < g1).float()


def decode(li, lo, m_in, m_out, land=None):
    """(B, P) signed change the decode makes: +1 per copy in, -1 per copy out (one copy of a card per swap).
    `land` given: SPELL swaps only, as NetBuilder.board decodes (it rebuilds the lands with the mana net after), so the
    readout counts the spell moves the served decode makes."""
    if land is not None:
        m_in, m_out = m_in & ~land, m_out & ~land
    pi = torch.sigmoid(li) * m_in
    po = torch.sigmoid(lo) * m_out
    k = torch.round(torch.minimum(pi.sum(-1), po.sum(-1))).clamp(max=MAX_SWAPS)
    k = torch.minimum(k, torch.minimum(m_in.sum(-1), m_out.sum(-1)).float())
    ri = torch.argsort(torch.argsort(li.masked_fill(~m_in, -1e9), dim=1, descending=True), dim=1)
    ro = torch.argsort(torch.argsort(lo.masked_fill(~m_out, -1e9), dim=1, descending=True), dim=1)
    return (m_in & (ri < k[:, None])).float() - (m_out & (ro < k[:, None])).float()


@torch.no_grad()
def evaluate(net, M, fmts, D, idx, device, wwd=None, bs=256):
    s = {k: 0.0 for k in ("bce_in", "n_in", "bce_out", "n_out", "base_in", "base_out", "rec_in", "k_in", "rec_out",
                          "k_out", "moved", "changed", "h_moved", "h_changed", "hit_in", "hit_out", "colour", "n")}
    won = {w: [0.0, 0.0, 0] for w in (0, 1)}
    # constant-rate baseline: the held-out positive rate per head, by previous result
    for i in range(0, len(idx), bs):
        b = D.batch(idx[i:i + bs], device)
        li, lo = head_logits(net, M, fmts, b, wwd=wwd)
        m_in, m_out, t_in, t_out = masks(b)
        s["bce_in"] += float(F.binary_cross_entropy_with_logits(li[m_in], t_in[m_in], reduction="sum"))
        s["bce_out"] += float(F.binary_cross_entropy_with_logits(lo[m_out], t_out[m_out], reduction="sum"))
        s["n_in"] += int(m_in.sum()); s["n_out"] += int(m_out.sum())
        s["base_in"] += float(t_in[m_in].sum()); s["base_out"] += float(t_out[m_out].sum())
        for lg, t, m, key in ((li, t_in, m_in, "in"), (lo, t_out, m_out, "out")):
            kk = (t * m).sum(1).long()
            rank = lg.masked_fill(~m, -1e9).argsort(1, descending=True).argsort(1)
            s["rec_" + key] += int(((rank < kk[:, None]) & (t > 0) & m).sum()); s["k_" + key] += int(kk.sum())
        ch = decode(li, lo, m_in, m_out, b["land"])
        moved = ch.clamp(min=0).sum(-1)
        h_in = (b["g2"] - b["g1"]).clamp(min=0).sum(-1)
        s["moved"] += float(moved.sum()); s["changed"] += int((moved > 0).sum())
        s["h_moved"] += float(h_in.sum()); s["h_changed"] += int(((b["g2"] != b["g1"]) & b["valid"]).any(-1).sum())
        s["hit_in"] += float(((ch > 0) & (t_in > 0)).sum()); s["hit_out"] += float(((ch < 0) & (t_out > 0)).sum())
        blind = b["ctx"].clone()
        blind[:, :5] = 0.0
        chb = decode(*head_logits(net, M, fmts, b, blind, wwd), m_in, m_out, b["land"])
        s["colour"] += float(0.5 * (ch - chb).abs().sum())
        s["n"] += len(b["set"])
        for w in (0, 1):
            mw = b["ctx"][:, 5] == w
            won[w][0] += float(moved[mw].sum()); won[w][1] += float(h_in[mw].sum()); won[w][2] += int(mw.sum())
    n = s["n"]
    pin, pout = s["base_in"] / max(1, s["n_in"]), s["base_out"] / max(1, s["n_out"])
    ent = lambda p: -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return {"bce_in": s["bce_in"] / max(1, s["n_in"]), "bce_out": s["bce_out"] / max(1, s["n_out"]),
            "base_bce_in": ent(pin), "base_bce_out": ent(pout),
            "recall_in": s["rec_in"] / max(1, s["k_in"]), "recall_out": s["rec_out"] / max(1, s["k_out"]),
            "moved": s["moved"] / n, "changed": s["changed"] / n, "h_moved": s["h_moved"] / n,
            "h_changed": s["h_changed"] / n, "prec_in": s["hit_in"] / max(1.0, s["moved"]),
            "prec_out": s["hit_out"] / max(1.0, s["moved"]), "colour": s["colour"] / n,
            "moved_loss": won[0][0] / max(1, won[0][2]), "moved_win": won[1][0] / max(1, won[1][2]),
            "h_moved_loss": won[0][1] / max(1, won[0][2]), "h_moved_win": won[1][1] / max(1, won[1][2])}


def report(step: int, ev: dict, sec: float) -> str:
    return (f"step {step}: held-out BCE in {ev['bce_in']:.4f} (const {ev['base_bce_in']:.4f}) out {ev['bce_out']:.4f} "
            f"(const {ev['base_bce_out']:.4f}) | recall in {ev['recall_in']:.3f} out {ev['recall_out']:.3f} | {sec:.0f}s\n"
            f"  DECODE per transition: {ev['moved']:.2f} cards in (humans {ev['h_moved']:.2f}) | changes the deck "
            f"{100 * ev['changed']:.1f}% (humans {100 * ev['h_changed']:.1f}%) | of the cards moved, the human moved "
            f"{100 * ev['prec_in']:.0f}% in / {100 * ev['prec_out']:.0f}% out | moves that depend on opp colours "
            f"{ev['colour']:.2f} | after loss {ev['moved_loss']:.2f} (humans {ev['h_moved_loss']:.2f}), after win "
            f"{ev['moved_win']:.2f} (humans {ev['h_moved_win']:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spell", type=Path, default=ROOT / "data/az/p5r/builder_spell.pt", help="read only")
    ap.add_argument("--data", type=Path, default=ROOT / "data/17lands/sideboard")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--index", type=Path, default=ROOT / "data/card_index.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--holdout", default="FDN,BLB,OTJ")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints/builder_sideboard/builder_spell.pt")
    ap.add_argument("--log", type=Path, default=ROOT / "logs/builder_sideboard.tsv")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-size", type=int, default=8000)
    ap.add_argument("--yield-every", type=int, default=100)
    ap.add_argument("--wwd-stats", type=Path, default=ROOT / "data/17lands/card_stats_api.jsonl",
                    help="17lands per-card stats: each card's within-set PremierDraft GIH WR z is the head's value input")
    ap.add_argument("--no-wwd", action="store_true", help="train without the per-card value input")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)

    mat, sig = load_card_matrix(a.matrix)
    M = torch.from_numpy(mat).to(device)
    index = load_index(a.index)
    D = Data(a.data, index, land_rows(index, a.catalog))
    ck, net = load_spell(a.spell, device, sb_wwd=not a.no_wwd)
    wwd = None if a.no_wwd else wwd_table(D, index, a.wwd_stats, device)
    if wwd is not None:
        have = int((~torch.isnan(wwd)).sum())
        print(f"value input: 17lands GIH WR z for {have} (set, card) pairs", flush=True)
    if ck.get("card_matrix") not in (None, sig):
        raise SystemExit(f"{a.spell} was trained on matrix {ck['card_matrix']}, matrix is {sig}")
    with torch.no_grad():
        fmts = torch.cat([net.encode_format(M[torch.from_numpy(f).to(device)][None]) for f in D.fmt_rows])
    hold = {s for s in a.holdout.split(",") if s}
    is_hold = np.isin(D.set, [i for i, s in enumerate(D.set_names) if s in hold])
    train_idx, val_idx = np.nonzero(~is_hold)[0], np.nonzero(is_hold)[0]
    rng = np.random.default_rng(0)
    val = np.sort(rng.choice(val_idx, size=min(a.val_size, len(val_idx)), replace=False))
    trainable = [p for p in net.parameters() if p.requires_grad]
    print(f"{len(D)} transitions from {len(D.set_names)} sets; train {len(train_idx)}, held-out {sorted(hold)} "
          f"{len(val_idx)}; training {sum(p.numel() for p in trainable)} params (sb_head, opp_proj), trunk frozen",
          flush=True)

    opt = torch.optim.Adam(trainable, lr=a.lr)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.log.parent.mkdir(parents=True, exist_ok=True)
    partial = a.out.with_suffix(".partial.pt")
    step, best = 0, float("inf")
    if partial.exists():
        pk = torch.load(partial, map_location=device, weights_only=False)
        net.load_state_dict(pk["model"]); opt.load_state_dict(pk["opt"])
        step, best = pk["step"], pk["best"]
        rng = np.random.default_rng(1000 + step)
        print(f"resumed at step {step} (best {best:.5f})", flush=True)
    logf = open(a.log, "a" if step else "w", encoding="utf-8")
    if not step:
        logf.write("step\ttrain\tbce_in\tbce_out\trecall_in\trecall_out\tmoved\tchanged\th_moved\th_changed\t"
                   "prec_in\tprec_out\tcolour\tmoved_loss\tmoved_win\tsec\n")
        logf.flush()

    def save_best(ev):
        out = copy.copy(ck)
        out["model_state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        out.pop("optim_state_dict", None)
        out["sideboard_head"] = {"data": str(a.data), "holdout": sorted(hold), "step": step, "lr": a.lr,
                                 "from": str(a.spell), "held_out": {k: float(v) for k, v in ev.items()},
                                 "wwd": None if a.no_wwd else "within-set 17lands PremierDraft GIH WR z; serve with our "
                                                              "within-set win-when-drawn z"}
        torch.save(out, a.out)

    t0, run, nrun = time.time(), 0.0, 0
    while True:
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(net, M, fmts, D, val, device, wwd)
            print(report(step, ev, time.time() - t0), flush=True)
            logf.write("\t".join(str(x) for x in [step, f"{run / max(1, nrun):.5f}"] + [
                f"{ev[k]:.5f}" for k in ("bce_in", "bce_out", "recall_in", "recall_out", "moved", "changed", "h_moved",
                                         "h_changed", "prec_in", "prec_out", "colour", "moved_loss", "moved_win")]
                + [f"{time.time() - t0:.0f}"]) + "\n")
            logf.flush()
            run, nrun = 0.0, 0
            score = ev["bce_in"] + ev["bce_out"]
            if score < best:
                best = score
                save_best(ev)
                print(f"  best -> {a.out}", flush=True)
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, partial)
        if step >= a.steps:
            break
        if step % a.yield_every == 0 and other_gpu_users():
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, partial)
            print(f"step {step}: GPU in use; waiting", flush=True)
            while other_gpu_users():
                time.sleep(30)
        b = D.batch(rng.choice(train_idx, size=a.batch, replace=False), device)
        li, lo = head_logits(net, M, fmts, b, wwd=wwd)
        m_in, m_out, t_in, t_out = masks(b)
        loss = (F.binary_cross_entropy_with_logits(li[m_in], t_in[m_in])
                + F.binary_cross_entropy_with_logits(lo[m_out], t_out[m_out]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += float(loss); nrun += 1
        step += 1
    print(f"done: best held-out BCE in+out {best:.5f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
