"""How many copies of each card does the opponent still hold unseen (or in hand) -- as a DISTRIBUTION per card over 0..4
copies, so "they surely run one" and "they may run several" are different answers?

The pool estimator (tools/opp_pool_estimator.py) is one softmax over the vocabulary times the unseen count: it can only
say what share of the unseen cards each card is. Expected copies is all it expresses, and nothing in it knows a list
holds at most four of a card. This head reads the same inputs (seen counts, known-hand counts, public scalars) plus the
count it distributes, and outputs for every card a categorical over its unseen copies: 0..4 for a non-basic, its classes
above 4 minus its seen copies (and, for the hand, its known copies) masked, so an impossible count has no mass; 0..30 for
a basic land. Expected copies, P(at least one) and the spread all come from that.

*** SAME DATA, SAME FOLDS. *** It trains on the estimator's built npz (opp_pool_estimator build) with its by-GAME folds,
so a fold's held-out rows are the old fold model's held-out rows and the two are scored on them side by side:
  draw nats      the old metric: a random unseen card under expected copies normalised (old head raw and capped)
  count nats     per-card log-loss of the true copies, summed over the vocabulary (the old head as a truncated Poisson
                 on its capped expected copies: it states no spread of its own)
  P(>=1)         Brier summed over the vocabulary, and a calibration table, overall and by turn

    .venv\\Scripts\\python.exe -m tools.opp_count_estimator train --data data/az/opp_pool_pool50sp.npz \\
        --vocab data/constructed/std_frf_2015/opp_prior.tsv --old checkpoints/opp_pool/pool50sp \\
        --out checkpoints/opp_count/pool50sp --folds-run 0
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.opp_pool_estimator import (MAX_COPIES, PoolNet, cap_copies, counts, log, read_vocab,  # noqa: E402
                                      scal_norm, unlimited_mask)

NB = 31                      # a basic land's classes: 0..30 unseen copies
NC = MAX_COPIES + 1          # a non-basic's classes: 0..4


class CountNet(nn.Module):
    """[seen V][known V][scalars S][count / 60] -> per non-basic card NC logits, per basic NB logits."""

    def __init__(self, V: int, n_scalars: int, basics: list[int], hidden: int = 512, known: bool = True,
                 hybrid: bool = False):
        super().__init__()
        self.V, self.known, self.basics, self.hybrid = V, known, list(basics), hybrid
        self.trunk = nn.Sequential(nn.Linear(V * (2 if known else 1) + n_scalars + 1, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, V * NC)
        self.basic_head = nn.Linear(hidden, len(self.basics) * NB)
        if hybrid:
            # the share head (the pool estimator's softmax over the vocabulary) and, per class, how a card's capped share
            # of the count moves its copy logits: the deck-level normalisation per-card heads lack
            self.share = nn.Linear(hidden, V)
            self.ka = nn.Parameter(torch.arange(NC, dtype=torch.float32))
            self.kb = nn.Parameter(torch.zeros(NC))
            self.kab = nn.Parameter(torch.arange(NB, dtype=torch.float32))
            self.kbb = nn.Parameter(torch.zeros(NB))

    def forward(self, seen_c, scal, known_c, n_total):
        parts = [seen_c] + ([known_c] if self.known else []) + [scal, (n_total.float() / 60.0).unsqueeze(1)]
        h = self.trunk(torch.cat(parts, 1))
        lg, lb = self.head(h).view(-1, self.V, NC), self.basic_head(h).view(-1, len(self.basics), NB)
        if not self.hybrid:
            return lg, lb, None
        sl = self.share(h)
        e = torch.softmax(sl, 1) * n_total.float().unsqueeze(1)
        le = torch.log(e + 1e-4).unsqueeze(2)
        lg = lg + self.ka.view(1, 1, NC) * le + self.kb.view(1, 1, NC) * e.unsqueeze(2)
        eb, leb = e[:, self.basics].unsqueeze(2), le[:, self.basics]
        lb = lb + self.kab.view(1, 1, NB) * leb + self.kbb.view(1, 1, NB) * eb
        return lg, lb, sl


def log_probs(net, seen_c, scal, known_c, n_total, sub):
    """(B, V, NC) and (B, nb, NB) log-probabilities, classes the rules forbid masked: above 4 - seen - sub for a
    non-basic, above the count being distributed for any card."""
    lg, lb, sl = net(seen_c, scal, known_c, n_total)
    net.last_share = sl
    nt = n_total.float().unsqueeze(1)
    cap = (MAX_COPIES - seen_c - (sub if sub is not None else 0)).clamp(min=0)
    cap = torch.minimum(cap, nt)
    k = torch.arange(NC, device=lg.device, dtype=cap.dtype)
    lg = lg.masked_fill(k.view(1, 1, NC) > cap.unsqueeze(2), float("-inf"))
    kb = torch.arange(NB, device=lb.device, dtype=nt.dtype)
    lb = lb.masked_fill(kb.view(1, 1, NB) > nt.unsqueeze(2), float("-inf"))
    return torch.log_softmax(lg, 2), torch.log_softmax(lb, 2)


def count_nll(lp, lpb, y, basics, nonbasic):
    """Per row: -sum over the vocabulary of log P(true copies). y (B, V) true copies."""
    yn = y.clamp(max=NC - 1).long()
    a = -lp.gather(2, yn.unsqueeze(2)).squeeze(2)                     # (B, V)
    a = torch.where(nonbasic.unsqueeze(0), a, torch.zeros_like(a))
    yb = y[:, basics].clamp(max=NB - 1).long()
    b = -lpb.gather(2, yb.unsqueeze(2)).squeeze(2)
    return a.sum(1) + b.sum(1)


def moments(lp, lpb, basics, nonbasic):
    """(B, V) expected copies and P(at least one) from the per-card distributions."""
    p, pb = lp.exp(), lpb.exp()
    e = (p * torch.arange(NC, device=p.device, dtype=p.dtype)).sum(2)
    ge1 = 1.0 - p[:, :, 0]
    eb = (pb * torch.arange(NB, device=p.device, dtype=p.dtype)).sum(2)
    e[:, basics] = eb
    ge1[:, basics] = 1.0 - pb[:, :, 0]
    return e, ge1


def poisson_lp(e, cap, ncls):
    """The old head's implied per-card distribution: a Poisson on its expected copies truncated to 0..cap."""
    k = torch.arange(ncls, device=e.device, dtype=torch.float64)
    lam = e.double().clamp(min=1e-9).unsqueeze(2)
    lp = k * torch.log(lam) - lam - torch.lgamma(k + 1)
    lp = lp.masked_fill(k.view(1, 1, -1) > cap.double().unsqueeze(2), float("-inf"))
    return torch.log_softmax(lp, 2)


def train(a) -> None:
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    fh = open(a.out / "train.log", "a", encoding="utf-8")
    vocab = read_vocab(a.vocab)
    V = len(vocab)
    unl = unlimited_mask(vocab, dev)
    basics = [i for i in range(V) if bool(unl[i])]
    nonbasic = ~unl
    z = np.load(a.data, mmap_mode="r")
    t0 = time.time()
    G = lambda k: torch.from_numpy(np.ascontiguousarray(z[k])).to(dev)
    seen, unseen, hand, known = G("seen"), G("unseen"), G("hand"), G("known")
    scal = scal_norm(G("scalars"))
    meta = np.asarray(z["meta"])
    turn = torch.from_numpy(meta[:, 3]).to(dev)
    hand_mode = a.target == "hand"
    N = len(meta)
    has_label = (np.asarray(z["hand"]) >= 0).any(1) if hand_mode else np.ones(N, bool)
    log(f"{N:,} examples ({int(has_label.sum()):,} with a label), vocabulary {V} ({len(basics)} basics), target "
        f"{a.target}; loaded in {time.time() - t0:.0f}s", fh)

    def batch(b):
        sc, kc = counts(seen[b], V), counts(known[b], V)
        if hand_mode:
            y = (counts(hand[b], V) - kc).clamp(min=0)
            n = (hand[b] >= 0).sum(1) - (known[b] >= 0).sum(1)
            sub = kc
        else:
            y = counts(unseen[b], V)
            n = (unseen[b] >= 0).sum(1)
            sub = None
        return sc, kc, y, n.clamp(min=0), sub

    gkey = meta[:, 0] * 1_000_000 + meta[:, 1]
    fold = (np.abs((gkey * 2654435761) % 1_000_003) % a.folds).astype(np.int64)
    fold = np.where(has_label, fold, -1)
    prefix = "hand_" if hand_mode else ""

    def fit(idx_tr, tag):
        torch.manual_seed(a.seed)
        net = CountNet(V, scal.shape[1], basics, a.hidden, True, a.hybrid).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        idx_tr = torch.from_numpy(idx_tr).to(dev)
        steps = a.epochs * (len(idx_tr) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
        t1, run, k = time.time(), torch.zeros((), device=dev), 0
        for step in range(steps):
            b = idx_tr[torch.randint(len(idx_tr), (a.batch,), device=dev)]
            sc, kc, y, n, sub = batch(b)
            lp, lpb = log_probs(net, sc, scal[b], kc, n, sub)
            loss = count_nll(lp, lpb, y, basics, nonbasic).mean()
            if net.hybrid:
                loss = loss + (-(y * torch.log_softmax(net.last_share, 1)).sum(1)).mean()
            if a.draw_weight > 0:
                e, _ = moments(lp, lpb, basics, nonbasic)
                q = e + 1e-9
                loss = loss + a.draw_weight * (-(y * torch.log(q / q.sum(1, keepdim=True))).sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.detach(); k += 1
            if (step + 1) % 1000 == 0 or step + 1 == steps:
                log(f"  [{tag}] step {step + 1}/{steps} train count nats/row {float(run) / k:.4f} "
                    f"({k / (time.time() - t1):.0f} steps/s)", fh)
                run, k, t1 = torch.zeros((), device=dev), 0, time.time()
        return net.eval()

    def score(net, old, idx_te, tag):
        """New head vs the old fold model on the same held-out rows."""
        tb = [(0, 5), (6, 10), (11, 15), (16, 999)]
        acc = {k: 0.0 for k in ("n", "draw_new", "draw_old", "draw_oldcap", "cnt_new", "cnt_old", "br_new", "br_old",
                                "sum_err_new", "viol_old", "se_new", "se_old")}
        by_t = {t: {k: 0.0 for k in ("n", "draw_new", "draw_oldcap", "br_new", "br_old")} for t in tb}
        cal = {"new": torch.zeros(10, 2, device=dev, dtype=torch.float64),
               "old": torch.zeros(10, 2, device=dev, dtype=torch.float64)}
        with torch.no_grad():
            for s in range(0, len(idx_te), a.batch):
                b = torch.from_numpy(idx_te[s:s + a.batch]).to(dev)
                sc, kc, y, n, sub = batch(b)
                lp, lpb = log_probs(net, sc, scal[b], kc, n, sub)
                e_new, g_new = moments(lp, lpb, basics, nonbasic)
                # the old head: softmax x count, raw and capped (the served cap)
                p_old = torch.softmax(old(sc, scal[b], kc if old.known else None), 1).double()
                e_raw = p_old * n.double().unsqueeze(1)
                e_cap = cap_copies(e_raw.clone(), sc, unl, sub)
                acc["viol_old"] += float(((e_raw > (MAX_COPIES - sc.double())) & nonbasic).any(1).sum())
                cap_n = torch.minimum((MAX_COPIES - sc - (sub if sub is not None else 0)).clamp(min=0),
                                      n.float().unsqueeze(1))
                lpo = poisson_lp(e_cap[:, :], cap_n, NC)
                lpob = poisson_lp(e_cap[:, basics], n.float().unsqueeze(1).expand(-1, len(basics)), NB)
                cnt_old = count_nll(lpo, lpob, y, basics, nonbasic)
                g_old = 1.0 - lpo[:, :, 0].exp()
                g_old[:, basics] = 1.0 - lpob[:, :, 0].exp()
                cnt_new = count_nll(lp, lpb, y, basics, nonbasic)
                yy = y.double()
                ind = (yy > 0).double()

                def draw(e):
                    q = (e.double() + 1e-9)
                    return -(yy * torch.log(q / q.sum(1, keepdim=True))).sum(1) / yy.sum(1).clamp(min=1)

                d_new, d_old, d_cap = draw(e_new), draw(e_raw), draw(e_cap)
                br_new = ((g_new.double() - ind) ** 2).sum(1)
                br_old = ((g_old - ind) ** 2).sum(1)
                acc["n"] += len(b)
                for k_, v_ in (("draw_new", d_new), ("draw_old", d_old), ("draw_oldcap", d_cap), ("cnt_new", cnt_new),
                               ("cnt_old", cnt_old), ("br_new", br_new), ("br_old", br_old),
                               ("sum_err_new", (e_new.double().sum(1) - n.double()).abs()),
                               ("se_new", ((e_new.double() - yy) ** 2).sum(1)), ("se_old", ((e_cap - yy) ** 2).sum(1))):
                    acc[k_] += float(v_.sum())
                for t in tb:
                    m = (turn[b] >= t[0]) & (turn[b] <= t[1])
                    by_t[t]["n"] += float(m.sum())
                    for k_, v_ in (("draw_new", d_new), ("draw_oldcap", d_cap), ("br_new", br_new),
                                   ("br_old", br_old)):
                        by_t[t][k_] += float(v_[m].sum())
                for nm, g in (("new", g_new.double()), ("old", g_old)):
                    live = (g > 0.02) | (ind > 0)
                    bi = (g[live] * 10).clamp(max=9.999).long()
                    cal[nm].index_put_((bi, torch.zeros_like(bi)), torch.ones_like(g[live]), accumulate=True)
                    cal[nm].index_put_((bi, torch.ones_like(bi)), ind[live] - g[live], accumulate=True)
        n_ = acc["n"]
        log(f"{tag} held-out {int(n_):,} rows:", fh)
        log(f"  draw nats/card:        new {acc['draw_new'] / n_:.4f} | old {acc['draw_old'] / n_:.4f} | old capped "
            f"{acc['draw_oldcap'] / n_:.4f}", fh)
        log(f"  count nats/row:        new {acc['cnt_new'] / n_:.4f} | old capped as Poisson {acc['cnt_old'] / n_:.4f}",
            fh)
        log(f"  P(>=1) Brier/row:      new {acc['br_new'] / n_:.4f} | old {acc['br_old'] / n_:.4f}", fh)
        log(f"  expected copies SE/row: new {acc['se_new'] / n_:.4f} | old capped {acc['se_old'] / n_:.4f}", fh)
        log(f"  new |sum E - count| {acc['sum_err_new'] / n_:.3f} copies; old raw over the copy cap on "
            f"{acc['viol_old'] / n_:.3f} of rows", fh)
        for t, v in by_t.items():
            if v["n"]:
                log(f"  turns {t[0]}-{t[1] if t[1] < 999 else '+'} ({int(v['n']):,}): draw new {v['draw_new'] / v['n']:.4f} "
                    f"old capped {v['draw_oldcap'] / v['n']:.4f} | Brier new {v['br_new'] / v['n']:.4f} old "
                    f"{v['br_old'] / v['n']:.4f}", fh)
        for nm in ("new", "old"):
            c = cal[nm].cpu().numpy()
            log(f"  calibration {nm} (P(>=1) decile: pairs, observed - predicted): "
                + " ".join(f"{i / 10:.1f}:{int(c[i, 0]):,}/{c[i, 1] / max(c[i, 0], 1):+.3f}" for i in range(10)), fh)

    for f in a.folds_run:
        tr, te = np.flatnonzero((fold != f) & (fold >= 0)), np.flatnonzero(fold == f)
        net = fit(tr, f"fold {f}")
        torch.save({"state": net.state_dict(), "V": V, "n_scalars": scal.shape[1], "hidden": a.hidden, "fold": f,
                    "folds": a.folds, "vocab": vocab, "basics": basics, "target": a.target, "known": True,
                    "hybrid": a.hybrid},
                   a.out / f"{prefix}fold{f}.pt")
        ck = torch.load(a.old / f"{prefix}fold{f}.pt", map_location=dev, weights_only=False)
        old = PoolNet(ck["V"], ck["n_scalars"], ck["hidden"], ck.get("known", False)).to(dev)
        old.load_state_dict(ck["state"])
        score(net, old.eval(), te, f"FOLD {f}")
    log(f"wrote {a.out}", fh)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--vocab", type=Path, required=True)
    t.add_argument("--old", type=Path, required=True, help="the pool estimator's fold models, scored alongside")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--folds-run", type=int, nargs="+", default=[0])
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--hybrid", action="store_true",
                   help="keep the share head (softmax over the vocabulary) in the net; each card's share feeds its copy logits")
    t.add_argument("--draw-weight", type=float, default=0.0,
                   help="add the share loss (a random unseen card under expected copies normalised, nats per row)")
    t.add_argument("--target", choices=("pool", "hand"), default="pool")
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
