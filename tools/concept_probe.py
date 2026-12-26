"""Does a pilot's trunk already ENCODE a game concept? Linear probes on frozen features, held out by deal.

For each concept label of tools/concept_labels.py, fits a logistic probe on the checkpoint's frozen trunk vector (and,
for per-card survival, the trunk vector joined with that card's own embedding), and the same probe on the raw scalar
inputs alone as the floor. Reports held-out AUC per label. A trunk probe well above the scalar floor means the concept is
there and the policy is free to use it; one at the floor means the trunk does not carry it.

The net is fed exactly as the trainers feed it (RnadCorpus recorded view, NetFeed, encode_state with card edges), so the
probe reads the features the policy reads. Rows are split by DEAL: a rollout corpus replays each deal several times, and
any split by game leaks through those siblings.

    .venv/Scripts/python.exe -m tools.concept_probe --corpus data/az/c_dgm2_g010 --init checkpoints/dgm2/gen010.pt

A corpus with no rollouts.tsv has no replays, so each game is its own deal.
Prints and appends one JSON line per label to <labels dir>/probe_<checkpoint>.jsonl as each finishes.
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

from mtg_az.layout import LAYOUT_HASH           # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus       # noqa: E402
from mtg_az.rnad_feed import NetFeed            # noqa: E402
from tools.train_rnad import build_net          # noqa: E402

MY_BF = 1
# label -> how a probe target is made from it (binary)
STATE_TARGETS = {
    "a3_lost>=2": ("a3_lost", lambda v: v >= 2),
    "a3_lost>=1": ("a3_lost", lambda v: v >= 1),
    "b1_opp_acts": ("b1_opp_acts", lambda v: v >= 1),
    "b2_opp_deploys": ("b2_opp_deploys", lambda v: v >= 1),
    "d1_wasted>=1": ("d1_wasted", lambda v: v >= 1),
    "d1_wasted>=3": ("d1_wasted", lambda v: v >= 3),
    "d1p_wasted_play": ("d1p_wasted_play", lambda v: v >= 1),
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUC (ties averaged)."""
    y = y.astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks); ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def fit_logistic(x_tr, y_tr, x_te, device, l2=1e-3, steps=25):
    """Standardised L2 logistic regression fitted EXACTLY by Newton steps (IRLS): a probe of fixed features needs no
    optimiser to tune and no autograd -- the net is never trained here. Returns held-out scores."""
    xt = torch.as_tensor(x_tr, dtype=torch.float64, device=device)
    mu, sd = xt.mean(0, keepdim=True), xt.std(0, keepdim=True).clamp(min=1e-4)
    xt = torch.cat([(xt - mu) / sd, torch.ones(len(xt), 1, dtype=xt.dtype, device=device)], 1)
    yt = torch.as_tensor(y_tr, dtype=torch.float64, device=device)
    n, d = xt.shape
    reg = torch.eye(d, dtype=xt.dtype, device=device) * (l2 * n)
    reg[-1, -1] = 0.0                                    # the intercept is not shrunk
    w = torch.zeros(d, dtype=xt.dtype, device=device)
    for _ in range(steps):
        p = torch.sigmoid(xt @ w)
        grad = xt.T @ (p - yt) + reg @ w
        hess = (xt * (p * (1 - p)).unsqueeze(1)).T @ xt + reg
        step = torch.linalg.solve(hess, grad)
        w = w - step
        if float(step.abs().max()) < 1e-6:
            break
    xe = (torch.as_tensor(x_te, dtype=torch.float64, device=device) - mu) / sd
    xe = torch.cat([xe, torch.ones(len(xe), 1, dtype=xe.dtype, device=device)], 1)
    return (xe @ w).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None, help="default data/az/concepts/<corpus name>")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--rows", type=int, default=200000, help="rows sampled for the state probes")
    ap.add_argument("--cards", type=int, default=200000, help="battlefield creature slots sampled for survival")
    ap.add_argument("--holdout", type=float, default=0.25, help="share of DEALS held out")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lab_dir = a.labels or ROOT / "data" / "az" / "concepts" / a.corpus.name
    out = lab_dir / ("probe_%s_%s.jsonl" % (a.init.parent.name, a.init.stem))
    log("resolved: %s" % json.dumps({k: str(v) for k, v in vars(a).items()}))

    corpus = RnadCorpus(a.corpus, expect_layout_hash=LAYOUT_HASH)
    n = len(corpus.game)
    labels = {p.stem: np.load(p)[:n] for p in lab_dir.glob("*.npy")} if lab_dir.exists() else {}
    need = {v[0] for v in STATE_TARGETS.values()} | {"a1_surv"}
    missing = need - set(labels)
    if missing:
        raise SystemExit("labels missing in %s: %s (run tools.concept_labels first)" % (lab_dir, sorted(missing)))

    # deal of every corpus game, from the rollout record; games with none (none expected) are dropped
    if (a.corpus / "rollouts.tsv").exists():
        deal_of = {}
        for r in csv.DictReader(open(a.corpus / "rollouts.tsv", encoding="utf-8"), delimiter="\t"):
            deal_of[int(r["game"])] = int(r["deal"])
        deal = np.array([deal_of.get(int(g), -1) for g in corpus.game], np.int64)
    else:
        deal = corpus.game.astype(np.int64)          # no replays: every game is its own deal
    rng = np.random.default_rng(a.seed)
    deals = np.unique(deal[deal >= 0])
    held = np.isin(deal, rng.choice(deals, int(len(deals) * a.holdout), replace=False))
    ok = deal >= 0

    state_any = np.zeros(n, bool)
    for lab, _ in STATE_TARGETS.values():
        state_any |= labels[lab] >= 0
    rows_s = rng.permutation(np.flatnonzero(state_any & ok))[: a.rows]
    surv = labels["a1_surv"]                                    # (n, max_cards)
    rows_c_all, slot_c_all = np.nonzero((surv >= 0) & ok[:, None])
    pick = rng.permutation(len(rows_c_all))[: a.cards]
    rows_c, slot_c = rows_c_all[pick], slot_c_all[pick]
    rows = np.unique(np.r_[rows_s, rows_c])
    log("rows %d (state %d, survival cards %d), held-out deals %.0f%%" % (len(rows), len(rows_s), len(rows_c),
                                                                       100 * a.holdout))

    feed = NetFeed(torch, a.device, corpus, a.matrix)
    net = build_net(corpus, feed, a.device, a.trunk_depth, a.hidden_dim)
    net.load_state_dict(torch.load(a.init, map_location=a.device, weights_only=False)["model_state_dict"])
    net.eval()
    max_cards = int(corpus.fmt["max_cards"])
    pos = {int(r): i for i, r in enumerate(rows)}
    H = np.zeros((len(rows), a.hidden_dim), np.float16)
    S = np.zeros((len(rows), corpus.n_scalars), np.float32)
    C = {}                                                   # (row, slot) -> card embedding
    want_c = {}
    for r, s in zip(rows_c, slot_c):
        want_c.setdefault(int(r), []).append(int(s))
    t0 = time.time(); done = 0
    with torch.no_grad():
        for b in corpus.iter_batches(rows, a.batch_size, shuffle=False):
            d = b.to_torch(torch, a.device)
            h, per_card, _ = net.encode_state(feed.zones(d), d["scalars"], lib_zones=feed.lib_zones(d),
                                              card_edges=feed.card_edges(d), return_cards=True)
            idx = np.array([pos[int(r)] for r in b.row])
            H[idx] = h.float().cpu().numpy().astype(np.float16)
            S[idx] = d["scalars"].float().cpu().numpy()
            pc = per_card.float().cpu().numpy()
            for j, r in enumerate(b.row):
                for s in want_c.get(int(r), ()):
                    C[(int(r), s)] = pc[j, MY_BF * max_cards + s].astype(np.float16)
            done += len(b.row)
            if time.time() - t0 > 30:
                log("  features: %d / %d rows" % (done, len(rows))); t0 = time.time()
    log("features done")

    def report(name: str, y: np.ndarray, tr: np.ndarray, te: np.ndarray, feats: dict) -> None:
        rec = {"label": name, "n_train": int(tr.sum()), "n_test": int(te.sum()), "base_rate": float(y[te].mean())}
        for fname, X in feats.items():
            s = fit_logistic(X[tr], y[tr], X[te], a.device)
            rec["auc_" + fname] = round(auc(y[te], s), 4)
        log(json.dumps(rec))
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "checkpoint": str(a.init), "corpus": str(a.corpus)}) + "\n")

    ix = np.array([pos[int(r)] for r in rows_s])
    for name, (lab, fn) in STATE_TARGETS.items():
        v = labels[lab][rows_s]
        m = v >= 0
        y = fn(v[m]).astype(np.float32)
        h_te = held[rows_s][m]
        report(name, y, ~h_te, h_te, {"scalars": S[ix[m]], "trunk": H[ix[m]].astype(np.float32),
                                      "trunk+scalars": np.c_[H[ix[m]].astype(np.float32), S[ix[m]]]})

    keys = [(int(r), int(s)) for r, s in zip(rows_c, slot_c)]
    ci = np.array([pos[r] for r, _ in keys])
    E = np.stack([C[k] for k in keys]).astype(np.float32)
    y = surv[rows_c, slot_c].astype(np.float32)
    h_te = held[rows_c]
    report("a1_surv", y, ~h_te, h_te, {"scalars+card": np.c_[S[ci], E], "trunk+card": np.c_[H[ci].astype(np.float32), E]})
    log("done -> %s" % out)


if __name__ == "__main__":
    main()
