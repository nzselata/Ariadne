"""How strong is a drafted pool? Predict a seat's pod-centred win share from its pool alone, for the builder's baseline.

The builder is trained on each seat's pod-centred share (train_draft_rnad.centred_rewards). Much of that reward is the
pool the drafter handed it, not the build: a weak pool loses with any deck, so its builder is told "build something
else" when no other build would have done better. A model of the pool's strength gives the builder a baseline:
credit = (share - predicted(pool)), re-centred within the pod (train_draft_rnad --pool-baseline).

*** THE TARGET AND THE PREDICTION ARE BOTH CENTRED WITHIN THE POD. *** Only differences between the eight pools of a
pod are learnable from a pod-centred reward, so the net's raw output is centred over its pod before the loss, and a
fitted model is only ever read the same way. A constant per pod or per set carries no information and is never fitted.

*** CONTEXT-AWARE ENCODER. *** Each pool card is a token (its card-matrix row and the run's wwd value with its measured
flag, through an MLP, plus its copy count); two self-attention layers let every card read the rest of the pool before a
copies-weighted sum (the totals survive, as in tools/contextual_wwd's "attn" arm), so a card's worth can depend on what
else the pool holds (colour depth, curve, a payoff and its enablers). Basic lands are never pool cards: every seat has
them without limit. Several seeds are fitted and averaged: single fits of a net this size on this much data differ.

*** THE DATA IS SCORE FILES, NOT CORPORA. *** One small TSV per generation (`scores`, written by phase4_loop into
<work>/pool_scores/gNNN.tsv before its cleanup deletes the generation) and one per value collection (`export-judge`,
into data/az/pool_scores_judge/): a row per seat with its set, pod, seat, raw win share, games and pool as card names
with counts. Names, not slot ids, so a file still reads after the universe or card matrix changes; a name the current
universe lacks is dropped from its pool and counted. The value collections (tools/collect_value_corpus: every pod
plays a full round robin) are the bulk of the data: the loop alone yields too few seats to learn card worth from.

*** FITTED ON PAST GENERATIONS ONLY. *** `fit` reads the files it is given (the loop passes every one but the current
generation's), predicts the current generation's seats from its build corpus, and scores that prediction against
their shares: an out-of-generation check every generation. Recent loop generations weigh more (--loop-weight halved
every --halflife generations of age) because the pools follow the drafter, which moves; the value collections keep
--judge-weight. Early stopping reads every HOLD_MOD-th pod of the fit files. A pod's eight seats share packs, so no
split is by seat.

`test` is the offline comparison: fit on some generations or score files, score later generations, against the
`ridge` yardstick (ridge regression on hand-built features of the run's wwd table: the best colour pair's mean top-23
spell value, the second pair's, the pair's depth, the pair's sorted top-30 profile, centred within the pod).

    .venv\\Scripts\\python.exe -m tools.pool_strength export-judge --corpora data/az/c_judgecol_k12 ... \\
        --work data/az/an46d --out-dir data/az/pool_scores_judge
    .venv\\Scripts\\python.exe -m tools.pool_strength scores --gen-dir data/az/an46d/g039 --out data/az/an46d/pool_scores/g039.tsv
    .venv\\Scripts\\python.exe -m tools.pool_strength fit --work data/az/an46d --judge-scores data/az/pool_scores_judge/*.tsv \\
        --scores data/az/an46d/pool_scores/g03[78].tsv --predict-gen data/az/an46d/g039 --pred-out data/az/an46d/g039/pool_pred.tsv
    .venv\\Scripts\\python.exe -m tools.pool_strength test --judge-scores data/az/pool_scores_judge/*.tsv \\
        --fit-gens data/az/an46d/g037 --test-gens data/az/an46d/g039 --out logs/pool_strength_test.tsv
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.card_play_rates import card_colours  # noqa: E402
from tools.card_value_filter import measured_cards, read_tsv_values  # noqa: E402
from tools.draft_state import load_universe  # noqa: E402
from tools.train_draft_rnad import centred_rewards, trajectories  # noqa: E402

HOLD_MOD = 10            # every HOLD_MOD-th pod of each fit (file, set), by rank of pod id, is the early-stopping split
PAIRS = [1 << i for i in range(5)] + [(1 << i) | (1 << j) for i, j in itertools.combinations(range(5), 2)]
SCORE_HEADER = "set\tpod\tseat\tshare\tgames\tpool\n"


def universe_dir(work: Path) -> Path:
    """The universe a run drafted from: its launch line's --universe-dir, else the shared limited one."""
    la = work / "launch_args.txt"
    if la.exists():
        argv = shlex.split(la.read_text(encoding="utf8").strip().splitlines()[-1].split("\t", 1)[-1], posix=False)
        if "--universe-dir" in argv:
            p = Path(argv[argv.index("--universe-dir") + 1].strip('"'))
            return p if p.is_absolute() else ROOT / p
    return ROOT / "data/az"


class Cards:
    """Every (run, set) universe's cards in one table: a pool slot is a row id into it."""

    def __init__(self):
        self.rows: list[np.ndarray] = []
        self.names: list[str] = []
        self.work: list[Path] = []
        self.off: dict = {}           # (universe dir, set, work) -> (row offset, n_cards)
        self._u: dict = {}

    def sets(self, work: Path) -> dict:
        ud = universe_dir(work)
        if ud not in self._u:
            self._u[ud] = load_universe(ud / "draft_universe.bin", ud / "card_matrix.bin")
        return self._u[ud]

    def universe(self, work: Path, st: str):
        key = (universe_dir(work), st, work)
        if key not in self.off:
            u = self.sets(work)[st]
            self.off[key] = (len(self.names), u.n_cards)
            self.rows.append(u.statics[:u.n_cards])
            self.names += u.names[:u.n_cards]
            self.work += [work] * u.n_cards
        return self.off[key]

    def index(self, work: Path, st: str) -> dict:
        """card name -> its slot in the (run, set) universe."""
        return {n: i for i, n in enumerate(self.sets(work)[st].names)}

    def matrix(self) -> np.ndarray:
        return np.concatenate(self.rows, 0)


# ---------------------------------------------------------------- score files

def write_scores(rows, out: Path) -> int:
    """rows: (set, pod, seat, share, games, {name: copies}). Written to a temporary file a line at a time, then renamed
    into place, so a file at `out` is always whole (the loop skips a generation whose file exists)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        f.write(SCORE_HEADER)
        f.flush()
        for st, pod, seat, share, games, pool in rows:
            f.write(f"{st}\t{pod}\t{seat}\t{share:.6f}\t{games}\t"
                    + ";".join(f"{nm}*{k}" for nm, k in sorted(pool.items())) + "\n")
            f.flush()
            n += 1
    tmp.replace(out)
    return n


def gen_score_rows(gdir: Path, work: Path):
    """A loop generation's seats from its build corpora (<gdir>/M*/b): the share the corpus recorded and the pool."""
    sets = Cards().sets(work)
    for sd in sorted(p for p in gdir.iterdir() if p.is_dir() and p.name.startswith("M")):
        b = sd / "b"
        if not (b / "pod.npy").exists():
            continue
        u = sets[json.loads((b / "format.json").read_text(encoding="utf-8"))["set"]]
        cols = {c: np.load(b / f"{c}.npy", mmap_mode="r") for c in
                ("pod", "seat", "share", "pool_card", "pool_limit", "pool_nnz")}
        pod, seat = np.asarray(cols["pod"]).ravel(), np.asarray(cols["seat"]).ravel()
        share = np.asarray(cols["share"]).ravel()
        nnz = np.asarray(cols["pool_nnz"]).ravel()
        poff = np.concatenate([[0], np.cumsum(nnz)])
        for sl in trajectories(pod, seat):
            lo = sl.start
            slots = np.asarray(cols["pool_card"][poff[lo]:poff[lo] + nnz[lo]], dtype=np.int64)
            cnt = np.asarray(cols["pool_limit"][poff[lo]:poff[lo] + nnz[lo]])
            pool = {u.names[s]: int(k) for s, k in zip(slots, cnt) if s < u.n_cards}   # basics are every seat's
            yield u.code, int(pod[lo]), int(seat[lo]), float(share[lo]), "", pool


def judge_seat_results(corpus: Path):
    """A value collection's seats as (dump file, set, pod, seat, share, games): the dump holds the seat's deck and pool
    (tools/deck_health.read_dump); the share is its wins (a draw half) over its games, as judge_score_rows reads it."""
    name = corpus.name[2:] if corpus.name.startswith("c_") else corpus.name
    head = (ROOT / "data/az/limited" / name / "decklist.txt").read_text(encoding="utf8").splitlines()[0]
    dumps = [Path(x.strip()) for x in head.split(" from ", 1)[1].split(",")]
    wins, games = {}, {}
    for ln in (corpus / "games.tsv").read_text(encoding="utf8").splitlines()[1:]:
        f = ln.split("\t")
        ab = [tuple(int(x) for x in re.search(r"d(\d+)_pod(\d+)_seat(\d+)", d).groups()) for d in f[9].split(";")]
        w = int(f[7])
        if ab[0][:2] != ab[1][:2]:
            raise SystemExit(f"{corpus}: a game between two pods ({f[9]}); the share is centred within a pod")
        for i, k in enumerate(ab):
            games[k] = games.get(k, 0) + 1
            wins[k] = wins.get(k, 0.0) + (0.5 if w < 0 else float(w == i))
    for k in sorted(games):
        d, pod, seat = k
        yield (dumps[d] / f"pod{pod}_seat{seat}.deck.txt", dumps[d].parent.name, pod, seat, wins[k] / games[k],
               games[k])


def judge_score_rows(corpus: Path):
    """A value collection's seats (tools/collect_value_corpus, e.g. data/az/c_judgecol_k12): every pod plays a full
    round robin, so a seat's share is its wins (a draw half) over its games. The pools are the dumps of the draft that
    made the decks: the decklist header names them, one per set, in the order of the deck files' d<index>."""
    for path, st, pod, seat, share, games in judge_seat_results(corpus):
        pool = {}
        inp = False
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.startswith("# POOL"):
                inp = True
            elif inp and ln.startswith("# "):
                nm = ln[2:].strip()
                pool[nm] = pool.get(nm, 0) + 1
        yield st, pod, seat, share, games, pool


def load_scores(paths: list[Path], cards: Cards, work: Path, run: str, weight) -> list[dict]:
    """Seat records from score files, mapped into `work`'s universe; y is the share centred within (file, set, pod).
    weight(path) gives every seat of a file its weight."""
    out, dropped = [], {}
    for p in paths:
        rows = []
        for ln in p.read_text(encoding="utf-8").splitlines()[1:]:
            st, pod, seat, share, _games, pool = ln.split("\t")
            rows.append((st, int(pod), int(seat), float(share), pool))
        mu = {}
        for st, pod, _s, share, _ in rows:
            mu.setdefault((st, pod), []).append(share)
        w = float(weight(p))
        for st, pod, seat, share, pool in rows:
            off, n_cards = cards.universe(work, st)
            idx = cards.index(work, st)
            cnt = {}
            for item in filter(None, pool.split(";")):
                nm, k = item.rsplit("*", 1)
                r = idx.get(nm)
                if r is None:
                    dropped[nm] = dropped.get(nm, 0) + int(k)
                    continue
                if r >= n_cards:                     # a basic land: every seat's, never the pool's
                    continue
                cnt[r] = cnt.get(r, 0) + int(k)
            rs = sorted(cnt)
            out.append({"run": run, "gen": p.stem, "set": st, "pod": pod, "seat": seat,
                        "y": share - float(np.mean(mu[(st, pod)])), "w": w,
                        "rows": np.array(rs, dtype=np.int64) + off, "cnt": np.array([cnt[r] for r in rs], np.float32)})
    print(f"  {run}: {len(out)} seats from {len(paths)} files"
          + (f"; {sum(dropped.values())} pool cards not in the universe ({', '.join(sorted(dropped)[:8])})"
             if dropped else ""), flush=True)
    return out


def load_seats(gen_dirs: list[Path], cards: Cards) -> list[dict]:
    """One record per built seat of loop generations still on disk: its pool, its pod-centred share."""
    out = []
    for g in gen_dirs:
        work = g.parent
        for sd in sorted(p for p in g.iterdir() if p.is_dir() and p.name.startswith("M")):
            b = sd / "b"
            if not (b / "pod.npy").exists():
                continue
            cols = {c: np.load(b / f"{c}.npy", mmap_mode="r") for c in
                    ("pod", "seat", "share", "pool_card", "pool_limit", "pool_nnz")}
            pod, seat = np.asarray(cols["pod"]).ravel(), np.asarray(cols["seat"]).ravel()
            traj = list(trajectories(pod, seat))
            rew = centred_rewards(cols, traj)
            st = json.loads((b / "format.json").read_text(encoding="utf-8"))["set"]
            off, n_cards = cards.universe(work, st)
            nnz = np.asarray(cols["pool_nnz"]).ravel()
            poff = np.concatenate([[0], np.cumsum(nnz)])
            for sl, r in zip(traj, rew):
                lo = sl.start
                slots = np.asarray(cols["pool_card"][poff[lo]:poff[lo] + nnz[lo]], dtype=np.int64)
                cnt = np.asarray(cols["pool_limit"][poff[lo]:poff[lo] + nnz[lo]], dtype=np.float32)
                keep = slots < n_cards                       # basics are every seat's, never the pool's
                out.append({"run": work.name, "gen": g.name, "set": st, "pod": int(pod[lo]), "w": 1.0,
                            "seat": int(seat[lo]), "y": float(r), "rows": slots[keep] + off, "cnt": cnt[keep]})
        print(f"  {g}: {len(out)} seats so far", flush=True)
    return out


def pod_groups(seats: list[dict]) -> np.ndarray:
    keys = {}
    return np.array([keys.setdefault((s["run"], s["gen"], s["set"], s["pod"]), len(keys)) for s in seats])


def centre(x: np.ndarray, grp: np.ndarray) -> np.ndarray:
    out = x.astype(np.float64).copy()
    for q in np.unique(grp):
        m = grp == q
        out[m] -= out[m].mean(0)
    return out


def r2(y, p, w=None) -> float:
    """y is pod-centred: its mean is 0."""
    w = np.ones_like(y) if w is None else w
    return float(1.0 - np.sum(w * (y - p) ** 2) / max(np.sum(w * y ** 2), 1e-12))


def holdout_mask(seats: list[dict]) -> np.ndarray:
    """Every HOLD_MOD-th pod of each (run, file, set), by rank of pod id."""
    by = {}
    for s in seats:
        by.setdefault((s["run"], s["gen"], s["set"]), set()).add(s["pod"])
    rank = {k: {p: i for i, p in enumerate(sorted(v))} for k, v in by.items()}
    return np.array([rank[(s["run"], s["gen"], s["set"])][s["pod"]] % HOLD_MOD == HOLD_MOD - 1 for s in seats])


# ---------------------------------------------------------------- the yardstick: ridge on wwd-table features

class Table:
    """A run's published wwd values and whether each is measured, by card name."""

    def __init__(self, work: Path, min_neff: float):
        self.wwd = read_tsv_values(work / "wwd.tsv")
        self.meas = measured_cards(work, min_neff)


def ridge_features(seats: list[dict], cards: Cards, tables: dict) -> np.ndarray:
    cat = {c["name"]: c.get("segment", "") for c in json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))}

    def is_land(n):
        parts = [x.strip() for x in cat.get(n, "").split("|")]
        typ = parts[0] if parts and not parts[0].startswith("{") else (parts[1] if len(parts) > 1 else "")
        return "Land" in typ

    cm = card_colours(cards.names)
    mask = (cm.astype(np.int64) * (1 << np.arange(5))).sum(1)
    land = np.array([is_land(n) for n in cards.names])
    X = []
    for s in seats:
        t = tables[cards.work[s["rows"][0]]]
        sp = [(t.wwd.get(cards.names[r], 0.0), mask[r]) for r, k in zip(s["rows"], s["cnt"])
              for _ in range(int(k)) if not land[r]]
        per = []
        for pm in PAIRS:
            v = sorted((w for w, m in sp if (m & ~pm) == 0), reverse=True)
            per.append((np.mean(v[:23]) if v else -0.05, len(v), v))
        per.sort(key=lambda x: -x[0])
        best, second = per[0], per[1]
        X.append([best[0], second[0], best[1], sum(1 for w in best[2][:23] if w > 0)]
                 + (best[2] + [-0.05] * 30)[:30])
    return np.array(X)


def ridge_arm(fit, test, Xf, Xt, lam: float):
    gf, gt = pod_groups(fit), pod_groups(test)
    Zf, Zt = centre(Xf, gf), centre(Xt, gt)
    mu, sd = Zf.mean(0), Zf.std(0) + 1e-9
    A = (Zf - mu) / sd
    yf = np.array([s["y"] for s in fit])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yf)
    return centre(A @ w, gf), centre(((Zt - mu) / sd) @ w, gt)


# ---------------------------------------------------------------- the net

class PoolNet(nn.Module):
    """(pool cards' features, copies) -> one strength per pool. Read only centred within a pod."""

    def __init__(self, d_in: int, h: int, layers: int, dropout: float):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h))
        self.cnt = nn.Linear(3, h)
        self.raw = nn.Linear(d_in, h)
        layer = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def forward(self, F_, q, pad):
        # F_ (B, T, d) card features, q (B, T) copies (0 on padding), pad (B, T) True on padding
        tok = self.phi(F_) + self.cnt(torch.stack([q / 4, (q > 1).float(), (q >= 4).float()], -1))
        tok = self.enc(tok, src_key_padding_mask=pad)
        n = q.sum(1, keepdim=True).clamp_min(1.0)
        # copies-weighted: the pool's totals survive (a distinct-card or softmax average would not)
        pool = (q.unsqueeze(-1) * tok).sum(1) / n
        tot = (q.unsqueeze(-1) * F_).sum(1) / n
        return self.head(torch.cat([pool, self.raw(tot)], -1)).squeeze(-1)


def batch(seats, idx, feats, dev):
    T = max(max(len(seats[i]["rows"]) for i in idx), 1)
    rows = np.zeros((len(idx), T), dtype=np.int64)
    q = np.zeros((len(idx), T), dtype=np.float32)
    for j, i in enumerate(idx):
        k = len(seats[i]["rows"])
        rows[j, :k] = seats[i]["rows"]
        q[j, :k] = seats[i]["cnt"]
    rows_t, q_t = torch.as_tensor(rows, device=dev), torch.as_tensor(q, device=dev)
    return feats[rows_t], q_t, q_t == 0


def centred_t(p, grp):
    """p minus its pod's mean; grp holds 0..G-1 within the batch."""
    G = int(grp.max()) + 1
    s = torch.zeros(G, device=p.device).index_add(0, grp, p)
    n = torch.zeros(G, device=p.device).index_add(0, grp, torch.ones_like(p))
    return p - (s / n)[grp]


def predict(net, seats, feats, dev, bs=512):
    net.eval()
    out = np.zeros(len(seats))
    grp = pod_groups(seats)
    with torch.no_grad():
        for lo in range(0, len(seats), bs):
            idx = list(range(lo, min(lo + bs, len(seats))))
            F_, q, pad = batch(seats, idx, feats, dev)
            out[idx] = net(F_, q, pad).double().cpu().numpy()
    return centre(out, grp)


def fit_net(fit, feats, a, seed, dev, label):
    """One seed: weighted pod-centred MSE, early-stopped on the held-out pods' weighted R^2."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hold = holdout_mask(fit)
    tr = [s for s, h in zip(fit, hold) if not h]
    va = [s for s, h in zip(fit, hold) if h]
    yva, wva = np.array([s["y"] for s in va]), np.array([s["w"] for s in va])
    gtr = pod_groups(tr)
    pods = [np.flatnonzero(gtr == g) for g in range(gtr.max() + 1)]
    net = PoolNet(feats.shape[1], a.hidden, a.layers, a.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_state, since = -1e9, None, 0
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(pods))
        tot, n = 0.0, 0.0
        for lo in range(0, len(order), a.pods_per_batch):
            chosen = [pods[i] for i in order[lo:lo + a.pods_per_batch]]
            idx = np.concatenate(chosen)
            g = torch.as_tensor(np.concatenate([[j] * len(c) for j, c in enumerate(chosen)]), device=dev)
            F_, q, pad = batch(tr, idx, feats, dev)
            y = torch.as_tensor(np.array([tr[i]["y"] for i in idx]), dtype=torch.float32, device=dev)
            w = torch.as_tensor(np.array([tr[i]["w"] for i in idx]), dtype=torch.float32, device=dev)
            loss = (w * (centred_t(net(F_, q, pad), g) - y) ** 2).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * float(w.sum())
            n += float(w.sum())
        v = r2(yva, predict(net, va, feats, dev), wva)
        print(f"    {label} epoch {ep + 1:3d}  train mse {tot / n:.5f}  early-stop R2 {v:+.4f}", flush=True)
        if v > best:
            best, since = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            since += 1
            if since >= a.patience:
                break
    net.load_state_dict(best_state)
    return net, best


def card_features(cards: Cards, fit_rows: np.ndarray, tables: dict | None):
    """The card matrix's columns that vary over the fit pools' cards, standardised on them; with tables, the run's
    wwd value (standardised the same way) and its measured flag appended. Returns the features and the recipe."""
    M = cards.matrix().astype(np.float64)
    sd = M[fit_rows].std(0)
    keep = sd > 1e-6
    mu = M[fit_rows][:, keep].mean(0)
    Z = (M[:, keep] - mu) / sd[keep]
    recipe = {"keep": keep, "mu": mu, "sd": sd[keep]}
    if tables is not None:
        w = np.array([tables[cards.work[i]].wwd.get(n, 0.0) for i, n in enumerate(cards.names)])
        m = np.array([float(bool(tables[cards.work[i]].meas.get(n))) for i, n in enumerate(cards.names)])
        recipe.update(wwd_mu=float(w[fit_rows].mean()), wwd_sd=float(w[fit_rows].std() + 1e-9))
        Z = np.c_[Z, (w - recipe["wwd_mu"]) / recipe["wwd_sd"], m]
    return Z.astype(np.float32), recipe


def report(fh, arm, seed, split, seats, pred, extra=""):
    y = np.array([s["y"] for s in seats])
    groups = {"ALL": np.ones(len(seats), bool)}
    for k in sorted({(s["run"], s["set"]) for s in seats}):
        groups[f"{k[0]}:{k[1]}"] = np.array([(s["run"], s["set"]) == k for s in seats])
    for k in sorted({s["run"] for s in seats}):
        groups[k] = np.array([s["run"] == k for s in seats])
    for name, m in groups.items():
        fh.write(f"{arm}\t{seed}\t{split}\t{name}\t{int(m.sum())}\t{r2(y[m], pred[m]):.5f}\t"
                 f"{np.var(y[m]):.6f}\t{np.var(y[m] - pred[m]):.6f}\t{extra}\n")
    fh.flush()
    print(f"  {arm:6s} seed {seed} {split:5s} R2 {r2(y, pred):+.4f}  "
          + "  ".join(f"{k} {r2(y[groups[k]], pred[groups[k]]):+.3f}" for k in sorted({s['run'] for s in seats})),
          flush=True)


def resolved(a) -> str:
    return "RESOLVED " + " ".join(f"{k}={v}" for k, v in sorted(vars(a).items()) if k != "func")


# ---------------------------------------------------------------- commands

def cmd_scores(a):
    n = write_scores(gen_score_rows(a.gen_dir, a.work or a.gen_dir.parent), a.out)
    print(f"{a.out}: {n} seats", flush=True)


def cmd_export_judge(a):
    for c in a.corpora:
        out = a.out_dir / f"{c.name}.tsv"
        if out.exists():
            print(f"{out}: already written", flush=True)
            continue
        print(f"{out}: {write_scores(judge_score_rows(c), out)} seats", flush=True)


def gen_number(p: Path) -> int | None:
    m = re.fullmatch(r"g(\d+)", p.stem)
    return int(m.group(1)) if m else None


def cmd_fit(a):
    """Fit the ensemble on the given score files, predict --predict-gen's seats, score the prediction, save all."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(resolved(a), flush=True)
    t0 = time.time()
    for p in (a.pred_out, a.model_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    cur = gen_number(a.predict_gen)
    cards = Cards()

    def loop_w(p):
        g = gen_number(p)
        return a.loop_weight * 0.5 ** (max(0, cur - g) / a.halflife) if g is not None and cur is not None \
            else a.loop_weight

    fit = load_scores(a.judge_scores, cards, a.work, "judge", lambda p: a.judge_weight) \
        + load_scores(a.scores, cards, a.work, a.work.name, loop_w)
    if any(s["gen"] == a.predict_gen.name and s["run"] == a.work.name for s in fit):
        raise SystemExit(f"the fit files include {a.predict_gen.name}, the generation it predicts")
    target = load_seats([a.predict_gen], cards)
    tables = {a.work: Table(a.work, a.min_neff)}
    fit_rows = np.unique(np.concatenate([s["rows"] for s in fit]))
    F, recipe = card_features(cards, fit_rows, tables)
    feats = torch.as_tensor(F, device=dev)
    preds, states, es = [], [], []
    for seed in range(a.seeds):
        net, e = fit_net(fit, feats, a, a.seed + seed, dev, f"seed {a.seed + seed}")
        preds.append(predict(net, target, feats, dev))
        states.append({k: v.cpu() for k, v in net.state_dict().items()})
        es.append(e)
    p = np.mean(preds, 0)
    y = np.array([s["y"] for s in target])
    write_rows = [f"{s['set']}\t{s['pod']}\t{s['seat']}\t{v:.6f}\n" for s, v in zip(target, p)]
    tmp = a.pred_out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("set\tpod\tseat\tpred\n")
        for ln in write_rows:
            f.write(ln)
    torch.save({"states": states, "recipe": recipe, "config": {k: getattr(a, k) for k in
                ("hidden", "layers", "dropout")}, "d_in": F.shape[1]}, a.model_out)
    summary = {"fit_seats": len(fit), "fit_files": len(a.judge_scores) + len(a.scores), "seeds": a.seeds,
               "early_stop_r2": [round(x, 4) for x in es], "gen": a.predict_gen.name, "gen_seats": len(target),
               "gen_r2": round(r2(y, p), 4),
               "gen_r2_by_set": {st: round(r2(y[m], p[m]), 4) for st in sorted({s["set"] for s in target})
                                 for m in [np.array([s["set"] == st for s in target])]},
               "seconds": round(time.time() - t0, 1)}
    (a.pred_out.parent / (a.pred_out.stem + ".json")).write_text(json.dumps(summary), encoding="utf-8")
    tmp.replace(a.pred_out)                   # last: the prediction's presence marks the fit as done
    print(json.dumps(summary), flush=True)


def cmd_test(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(resolved(a), flush=True)
    cards = Cards()
    print("fit generations:", flush=True)
    fit = load_seats(a.fit_gens or [], cards)
    if a.judge_scores:
        fit += load_scores(a.judge_scores, cards, a.judge_work, "judge", lambda p: 1.0)
    print("test generations:", flush=True)
    test = load_seats(a.test_gens, cards)
    done = set()
    if a.out.exists() and a.out.stat().st_size:
        done = {(ln.split("\t")[0], ln.split("\t")[1]) for ln in a.out.read_text(encoding="utf8").splitlines()[1:]}
    fh = a.out.open("a", encoding="utf8")
    if not done:
        fh.write("arm\tseed\tsplit\tgroup\tn\tr2\tvar_y\tvar_resid\textra\n")
        fh.flush()
    tables = {w: Table(w, a.min_neff) for w in set(cards.work)}
    fit_rows = np.unique(np.concatenate([s["rows"] for s in fit]))
    for arm in a.arms.split(","):
        if arm == "ridge":
            if (arm, "0") in done:
                print(f"  {arm} already in {a.out}", flush=True)
                continue
            Xf, Xt = ridge_features(fit, cards, tables), ridge_features(test, cards, tables)
            pf, pt = ridge_arm(fit, test, Xf, Xt, a.ridge)
            report(fh, arm, 0, "fit", fit, pf)
            report(fh, arm, 0, "test", test, pt)
            continue
        feats = torch.as_tensor(card_features(cards, fit_rows, tables if arm == "attnw" else None)[0], device=dev)
        preds = []
        for seed in range(a.seeds):
            if (arm, str(seed)) in done:
                print(f"  {arm} seed {seed} already in {a.out}", flush=True)
                continue
            t0 = time.time()
            net, es = fit_net(fit, feats, a, seed, dev, f"{arm}/{seed}")
            pt = predict(net, test, feats, dev)
            preds.append(pt)
            report(fh, arm, seed, "test", test, pt, f"early_stop_r2={es:.4f} secs={time.time() - t0:.0f}")
        if len(preds) > 1:
            report(fh, arm, "ens", "test", test, np.mean(preds, 0))
    fh.close()


def net_args(t):
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-2)
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--patience", type=int, default=20)
    t.add_argument("--pods-per-batch", type=int, default=16)
    t.add_argument("--min-neff", type=float, default=1000.0, help="a card is measured (card_value_filter.measured_cards)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scores", help="write a loop generation's score file from its build corpora")
    s.add_argument("--gen-dir", type=Path, required=True)
    s.add_argument("--work", type=Path, default=None, help="the run (default: the generation's parent)")
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(func=cmd_scores)
    e = sub.add_parser("export-judge", help="write a score file per value collection (round-robin pods)")
    e.add_argument("--corpora", type=Path, nargs="+", required=True)
    e.add_argument("--out-dir", type=Path, default=ROOT / "data/az/pool_scores_judge")
    e.set_defaults(func=cmd_export_judge)
    f = sub.add_parser("fit", help="fit on past score files, predict and score one generation")
    f.add_argument("--work", type=Path, required=True, help="the run: its universe and value table")
    f.add_argument("--judge-scores", type=Path, nargs="*", default=[])
    f.add_argument("--scores", type=Path, nargs="*", default=[], help="the run's past generations' score files")
    f.add_argument("--predict-gen", type=Path, required=True, help="the generation dir whose seats to predict")
    f.add_argument("--pred-out", type=Path, required=True, help="set TAB pod TAB seat TAB pred, pod-centred")
    f.add_argument("--model-out", type=Path, required=True)
    f.add_argument("--judge-weight", type=float, default=1.0, help="each value-collection seat's weight")
    f.add_argument("--loop-weight", type=float, default=2.0,
                   help="a loop seat's weight at age 0; the pools follow the drafter, so recent ones weigh more")
    f.add_argument("--halflife", type=float, default=10.0, help="generations of age that halve a loop seat's weight")
    f.add_argument("--seed", type=int, default=0)
    net_args(f)
    f.set_defaults(func=cmd_fit)
    t = sub.add_parser("test", help="fit on --fit-gens (+ --judge-scores), score on --test-gens, against the ridge")
    t.add_argument("--fit-gens", type=Path, nargs="*", default=[])
    t.add_argument("--judge-scores", type=Path, nargs="*", default=[])
    t.add_argument("--judge-work", type=Path, default=ROOT / "data/az/an46d",
                   help="the run whose universe and value table the --judge-scores pools are read in")
    t.add_argument("--test-gens", type=Path, nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--arms", default="ridge,attn,attnw", help="ridge (yardstick), attn (card vectors), attnw (+ wwd)")
    t.add_argument("--ridge", type=float, default=1.0)
    net_args(t)
    t.set_defaults(func=cmd_test)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
