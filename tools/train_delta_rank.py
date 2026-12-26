"""Is the MARGINAL effect of a combat a better thing to learn than the value of the board it leaves?

The solver ranks plans by V(s') -- the absolute worth of each resulting board -- so every comparison it
makes is a difference of two separately-estimated absolutes, each carrying its own calibration error.
The quantity it actually needs is narrower: *ceteris paribus, how does this combat
move my win chances?* That is A(s_pre, s_post), and it is a much smaller function -- it never has to know
what the board is worth, only what the combat changed -- which is exactly the kind of target that can be
learned from thousands of examples rather than millions.

The pairs make it trainable directly. A base game and its replay diverge only AT the declaration, so they
share the pre-combat state exactly; a pair therefore gives

    A(s_pre, s_alt) - A(s_pre, s_chosen)  ==  the measured advantage

with s_pre appearing on both sides as context rather than as a quantity to estimate. Fitting V by the same
identity would be algebraically identical (s_pre cancels), so the DELTA MODEL is the thing that differs:
it gets the pre-combat board as an input, and it is a small head rather than a 17M-parameter value net.

*** THIS IS OFFLINE ONLY, AND DELIBERATELY SO. *** The solver cannot rank with it until the JVM learns to,
which is a separate build. What this answers first is whether A is a better LEARNING TARGET than V on the
same pairs: same data, same labels, same metrics (`acc`, `acc_w`, `corr`, `margin`), so the two are
directly comparable. If A is not better offline, there is no reason to build the serving half.

The trunk is FROZEN: only the delta head trains. Every arm that moved the 17M-parameter net lost play in
proportion to how far it moved (memory combat-pair-training-hurts-so-far), so the capacity here is small
by design.

    .venv\\Scripts\\python.exe tools\\train_delta_rank.py --corpus data\\az\\c_combatchk_g000 \\
        --init checkpoints\\value\\forgevf_m10.pt --horizon 2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH                   # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus               # noqa: E402
from mtg_az.rnad_feed import NetFeed                    # noqa: E402
from tools.train_rnad import build_net                  # noqa: E402


class DeltaHead(torch.nn.Module):
    """A(s_pre, s_post) from the frozen trunk's two hidden states."""

    def __init__(self, hidden: int, width: int = 256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3 * hidden, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width), torch.nn.ReLU(),
            torch.nn.Linear(width, 1))
        # Start at zero so an untrained delta head ranks exactly as the frozen head does: the first
        # measurement is then the baseline itself, not a random perturbation of it.
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    use_pre = True

    def forward(self, h_pre, h_post):
        if not self.use_pre:
            # ABLATION: a correction that sees only the resulting board. If this matches the full model,
            # the gain is the small residual head and NOT the pre-combat context -- and then the whole
            # thing is a function of s' alone, exportable as an ordinary value net with no JVM work.
            z = torch.zeros_like(h_pre)
            return self.net(torch.cat([z, h_post, h_post], dim=-1)).squeeze(-1)
        # The difference is handed in explicitly -- what CHANGED is the signal, and making the net
        # rediscover it from two 1024-vectors wastes the little data there is.
        return self.net(torch.cat([h_pre, h_post, h_post - h_pre], dim=-1)).squeeze(-1)


def hidden_of(net, feed, d):
    """The frozen trunk's hidden state AND its value: the delta head corrects the existing ranking."""
    with torch.no_grad():
        h = net.encode_state(feed.zones(d), d["scalars"], lib_zones=feed.lib_zones(d), card_edges=feed.card_edges(d))
        return h, net.value_head(h).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, nargs="+", required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--horizon", default="2")
    ap.add_argument("--loss", choices=("corr", "regress"), default="corr")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--batch-pairs", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pre", action="store_true",
                    help="ablation: drop the pre-combat state, making the correction a function of s' alone")
    ap.add_argument("--out", type=Path, help="save the delta head here (offline experiment; optional)")
    a = ap.parse_args()
    # "lam:X" is a lambda-return (see train_solver_rank.build_pairs): a fixed short horizon often
    # disagrees with the realised outcome on decisive pairs.
    if a.horizon == "outcome":
        horizon = "outcome"
    elif a.horizon.startswith("lam:"):
        horizon = float(a.horizon.split(":", 1)[1])
    else:
        horizon = int(a.horizon)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    from tools.train_solver_rank import build_pairs     # same pair construction, same labels

    net = None
    triples, feeds = [], []
    for cp in a.corpus:
        c = RnadCorpus(cp, expect_layout_hash=LAYOUT_HASH)
        f = NetFeed(torch, a.device, c, a.matrix)
        if net is None:
            net = build_net(c, f, a.device, a.trunk_depth, a.hidden_dim)
            net.load_state_dict(torch.load(a.init, map_location=a.device,
                                           weights_only=False)["model_state_dict"])
            net.eval()
        pairs = build_pairs(c, cp / "rollouts.tsv", horizon)
        # The PRE-combat row: the declaring seat's last decision in the BASE game before the one the pair
        # names. Base and replay are the same game up to the declaration, so it is the shared context.
        game, seat, didx = np.asarray(c.game), np.asarray(c.seat), np.asarray(c.decision_index)
        by = {}
        for i in range(len(game)):
            by.setdefault((int(game[i]), int(seat[i])), []).append((int(didx[i]), i))
        for k in by:
            by[k].sort()
        got = []
        for rb, rr, adv, margin in pairs:
            key = (int(game[rb]), int(seat[rb]))
            prev = [i for dd, i in by.get(key, []) if dd < int(didx[rb])]
            if not prev:
                continue
            got.append((prev[-1], rb, rr, adv, margin))
        triples.append((c, f, got))
        print(f"{cp.name}: {len(got)} pairs with a pre-combat row (of {len(pairs)})", flush=True)

    head = DeltaHead(a.hidden_dim, a.width).to(a.device)
    head.use_pre = not a.no_pre
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)

    def split(got, c):
        games = np.asarray(c.game)
        uniq = np.unique([games[p[1]] for p in got])
        held = set(rng.choice(uniq, max(1, int(len(uniq) * a.holdout)), replace=False).tolist())
        return ([p for p in got if games[p[1]] not in held],
                [p for p in got if games[p[1]] in held])

    parts = [(c, f, *split(got, c)) for c, f, got in triples]

    def hiddens(c, f, rows):
        out = {}
        for b in c.iter_batches(np.unique(rows), 512, shuffle=False):
            d = b.to_torch(torch, a.device)
            h, v = hidden_of(net, f, d)
            for j, rw in enumerate(b.row):
                out[int(rw)] = (h[j], float(v[j]))
        return out

    @torch.no_grad()
    def evaluate():
        head.eval()
        hit = n = 0
        wh = wt = 0.0
        ds, advs = [], []
        for c, f, _, te in parts:
            if not te:
                continue
            H = hiddens(c, f, np.array([r for p in te for r in (p[0], p[1], p[2])]))
            for pre, ra, rb, adv, _ in te:
                if abs(adv) < 1e-9:
                    continue
                base = H[rb][1] - H[ra][1]
                d = base + float(head(H[pre][0].unsqueeze(0), H[rb][0].unsqueeze(0))
                                 - head(H[pre][0].unsqueeze(0), H[ra][0].unsqueeze(0)))
                ok = (d > 0) == (adv > 0)
                hit += int(ok)
                n += 1
                wh += abs(adv) * ok
                wt += abs(adv)
                ds.append(d)
                advs.append(adv)
        head.train()
        corr = float(np.corrcoef(ds, advs)[0, 1]) if len(ds) > 2 and np.std(ds) > 0 else float("nan")
        return {"pairs": n, "acc": round(hit / max(1, n), 4), "acc_w": round(wh / max(1e-9, wt), 4),
                "corr": round(corr, 4), "margin": round(float(np.mean(np.abs(ds))) if ds else 0.0, 5)}

    print("START (zero-init: this IS the frozen head's ranking, the baseline to beat) "
          + json.dumps(evaluate()), flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        for c, f, tr, _ in parts:
            perm = rng.permutation(len(tr))
            for s0 in range(0, len(perm), a.batch_pairs):
                chunk = [tr[i] for i in perm[s0:s0 + a.batch_pairs]]
                chunk = [p for p in chunk if abs(p[3]) > 1e-9]
                if len(chunk) < 8:
                    continue
                H = hiddens(c, f, np.array([r for p in chunk for r in (p[0], p[1], p[2])]))
                hp = torch.stack([H[p[0]][0] for p in chunk])
                ha = torch.stack([H[p[1]][0] for p in chunk])
                hb = torch.stack([H[p[2]][0] for p in chunk])
                adv = torch.tensor([p[3] for p in chunk], device=a.device, dtype=hp.dtype)
                base = torch.tensor([H[p[2]][1] - H[p[1]][1] for p in chunk],
                                    device=a.device, dtype=hp.dtype)
                d = base + head(hp, hb) - head(hp, ha)
                pos, neg = adv > 0, adv < 0
                w = torch.ones_like(adv)
                if pos.any() and neg.any():
                    w = torch.where(pos, 0.5 / pos.float().mean(), w)
                    w = torch.where(neg, 0.5 / neg.float().mean(), w)
                if a.loss == "corr":
                    dc = d - (d * w).sum() / w.sum()
                    ac = adv - (adv * w).sum() / w.sum()
                    loss = -((w * dc * ac).sum()
                             / torch.sqrt((w * dc * dc).sum() * (w * ac * ac).sum()).clamp_min(1e-8))
                else:
                    loss = (torch.nn.functional.huber_loss(d, adv, reduction="none", delta=0.2) * w).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        print(f"EPOCH {ep + 1} " + json.dumps(evaluate()), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    if a.out:
        torch.save({"delta_head": head.state_dict(), "width": a.width, "hidden": a.hidden_dim,
                    "init": str(a.init), "horizon": str(horizon)}, a.out)
        print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
