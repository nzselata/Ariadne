"""Will a card taken now make this seat's final deck? Learn P(played | the pool so far, the pick, the card) from the loop's drafts.

*** WHY A NET AND NOT THE LIFT TABLE. *** The drafter's value term and its conditional play cost both need "if this seat
takes this card here, does it end up in the deck". card_play_rates answers it with a grid: the card's on-colour play
rate times a lift binned by the pool's colour share in the card's colours and by pack. The grid is coarse (a few fit
bins, three packs), carries hand rules (a gold card's fit is its worst colour; colourless cards take no discount)
and sees nothing of the pool but colour mass. This net reads the pool itself, the pick and the card's own vector, and
is fitted on exactly the event the grid estimates: every taken card, labelled by whether the builder put it in that
seat's final deck.

*** IT IS AN ON-POLICY ESTIMATE, AND THAT IS THE POINT. *** The label depends on what this drafter does after the
pick (does it follow a speculative card into its colour?) and what this builder does with the pool. So the estimate
describes the current policy's follow-through, not what is possible; refit every generation, it follows the policy
as it changes. Exploration -- picks the policy would not make, replayed -- is what keeps it from locking a habit in.

*** ONLY THE TAKEN CARD IS LABELLED. *** A candidate passed has no outcome. The net scores every candidate in the pack
at use, and is trusted there only as far as it generalises from taken cards to similar ones; temperature-1 sampling
puts plenty of non-top cards into the labels.

    .venv\\Scripts\\python.exe -m tools.play_estimate fit --gen-dir data/az/p7d/g073 data/az/p7d/g074 \\
        --work data/az/p7d --out data/az/p7d/play_est.pt
    .venv\\Scripts\\python.exe -m tools.play_estimate check --net data/az/p7d/play_est.pt --gen-dir data/az/p7d/g074 \\
        --work data/az/p7d

`check` scores held-out pods against the trainer's current estimate (on-colour play rate x normalised lift) by log
loss and Brier, and prints calibration by the lift grid's own (fit, pack) cells.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.draft_net import pool_features  # noqa: E402
from tools.card_play_rates import FIT_EDGES, PHASE_EDGES, card_colours, pool_colour_share  # noqa: E402
from tools.draft_state import DraftBatcher, load_columns, load_universe  # noqa: E402
from tools.train_draft_rollout import grouped  # noqa: E402

MATRIX = ROOT / "data/az/card_matrix.bin"
UNIVERSE = ROOT / "data/az/draft_universe.bin"
# Every HOLD_MOD-th pod of each set (by rank of pod id within the set) is held out of the fit: a pod's eight seats
# share packs, so a split by seat leaks. By rank, not by id, because the loop deals pod ids to sets round-robin, and
# an id rule would hold out whole sets.
HOLD_MOD = 10


class PlayNet(nn.Module):
    """(pool, pick, candidates) -> (B, P) logit of P(the candidate, if taken, makes this seat's final deck).

    Reads the same keyword tensors DraftBatcher builds for the drafter, so it scores every candidate of a batch the
    drafter is being trained on. The pool axis there is the set's whole card table, the same for every row, which
    is why a card's embedding is computed once per batch from row 0.
    """

    def __init__(self, static_dim: int, pip_cols, d: int = 128):
        super().__init__()
        self.static_dim = static_dim
        self.d = d
        self.register_buffer("pip_cols", torch.as_tensor(list(pip_cols), dtype=torch.long))
        self.card = nn.Sequential(nn.Linear(static_dim, d), nn.GELU(), nn.Linear(d, d))
        # pool, candidate, their product; the pool's pip colour mass; the candidate's pips; pick features
        n_in = 3 * d + 8 + 5 + 5
        self.head = nn.Sequential(nn.Linear(n_in, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, deck_static, deck_counts, pack_static, position, picks_per_pack):
        B, P = pack_static.shape[:2]
        stat = deck_static[0]                                             # (n, static): the set's card table
        cnt = deck_counts.clamp(min=0).to(stat.dtype)                     # (B, n)
        tot = cnt.sum(-1, keepdim=True)
        pool = (cnt @ self.card(stat)) / tot.clamp(min=1.0)               # (B, d)
        pf = pool_features(deck_static, deck_counts, deck_counts > 0, self.pip_cols)   # (B, 8)
        ce = self.card(pack_static)                                       # (B, P, d)
        cp = (pack_static.index_select(-1, self.pip_cols) > 0).to(stat.dtype)          # (B, P, 5)
        ppp = picks_per_pack.clamp(min=1.0)
        pack_no = torch.floor(position / ppp).clamp(0, 2)
        pick = torch.stack([position / (3 * ppp), (position - pack_no * ppp) / ppp,
                            (pack_no == 0).to(stat.dtype), (pack_no == 1).to(stat.dtype),
                            (pack_no == 2).to(stat.dtype)], dim=-1)       # (B, 5)
        rep = lambda x: x.unsqueeze(1).expand(B, P, x.shape[-1])
        x = torch.cat([rep(pool), ce, rep(pool) * ce, rep(pf), cp, rep(pick)], dim=-1)
        return self.head(x).squeeze(-1)


def net_inputs(state: dict) -> dict:
    """The keyword tensors PlayNet reads, out of a DraftBatcher state."""
    return {k: state[k] for k in ("deck_static", "deck_counts", "pack_static", "position", "picks_per_pack")}


def load_play_net(path: Path, static_dim: int, device) -> PlayNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if int(ck["static_dim"]) != static_dim:
        raise SystemExit(f"{path}: fitted on a {ck['static_dim']}-wide card vector, the matrix is {static_dim}: refit it")
    net = PlayNet(static_dim, ck["pip_cols"], d=int(ck["d"]))
    net.load_state_dict(ck["model_state_dict"])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def seat_decks(b: dict) -> dict[int, set[int]]:
    """pod * 8 + seat -> the draft-universe ids in that seat's final deck.

    The deck is the LAST build row's prefix plus the card that row chose (card_play_rates.scan's rule: the builder's
    final decision is not yet in its own prefix)."""
    boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
    bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
    kb = b["pod"].astype(np.int64) * 8 + b["seat"]
    out = {}
    for k in np.unique(kb):
        rb = np.flatnonzero(kb == k)
        last = rb[np.argmax(b["step"][rb])]
        n = int(b["deck_nnz"][last])
        deck = {int(c) for c, q in zip(b["deck_card"][boff[last]:boff[last] + n],
                                       b["deck_count"][boff[last]:boff[last] + n]) if q > 0}
        deck.add(int(b["cand_card"][bcoff[last] + int(b["chosen"][last])]))
        out[int(k)] = deck
    return out


def corpus_dirs(gen_dirs) -> list[Path]:
    """Every set's corpus directory (holding d/ and b/) under the given generation directories."""
    out = []
    for g in map(Path, gen_dirs):
        if (g / "d" / "format.json").exists():
            out.append(g)
        out += sorted(p for p in g.iterdir() if p.is_dir() and (p / "d" / "format.json").exists()
                      and (p / "b").exists())
    return out


def load_part(sd: Path, uni, device) -> dict | None:
    """One set-generation's labelled rows: the batcher, the rows with a final deck, labels, held-out mask."""
    d, b = load_columns(sd / "d"), load_columns(sd / "b")
    fmt = json.loads((sd / "d" / "format.json").read_text())
    u = uni.get(fmt["set"])
    if u is None:
        print(f"  {sd}: set {fmt['set']} is not in the universe -- skipped", flush=True)
        return None
    decks = seat_decks(b)
    off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    pod = d["pod"].astype(np.int64)
    key = pod * 8 + d["seat"]
    rows = np.flatnonzero([int(k) in decks for k in key])
    took = d["cand_card"][off[rows] + d["chosen"][rows].astype(np.int64)].astype(np.int64)
    y = np.array([float(int(t) in decks[int(k)]) for t, k in zip(took, key[rows])], dtype=np.float32)
    rank = np.searchsorted(np.unique(pod), pod[rows])
    return dict(dir=sd, set=fmt["set"], d=d, u=u, bat=DraftBatcher(d, fmt, u, device), rows=rows, y=y,
                held=(rank % HOLD_MOD) == 0)


def taken_logits(net: PlayNet, part: dict, idx: np.ndarray, device) -> torch.Tensor:
    """Logits of the TAKEN card at part rows `rows[idx]`, in idx order (the batcher groups rows; this undoes it)."""
    rows = part["rows"][idx]
    pos = {int(r): i for i, r in enumerate(rows)}
    out = torch.empty(len(rows), device=device)
    for b in grouped(part["bat"], rows, 512):
        state, _, chosen = part["bat"].batch(b, device)
        lg = net(**net_inputs(state))
        out[[pos[int(r)] for r in b]] = lg.gather(1, chosen.unsqueeze(1)).squeeze(1)
    return out


def trainer_estimate(part: dict, work: Path) -> np.ndarray | None:
    """The drafter trainer's CURRENT estimate for each labelled row: on-colour play rate x normalised lift
    (train_draft_rnad.cond_play_log, unpowered, before its floor), colourless cards undiscounted. None without the
    tables."""
    on_p, lift_p = work / "play_oncolour.tsv", work / "play_lift.tsv"
    if not (on_p.exists() and lift_p.exists()):
        return None
    on = {}
    for line in on_p.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) >= 2:
            on[f[0].lower()] = float(f[1])
    base = float(np.mean(list(on.values()))) if on else 0.5
    grid = {}
    for line in lift_p.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) >= 3:
            grid[(float(f[0]), int(f[1]))] = float(f[2])
    fl, ph = sorted({k[0] for k in grid}), sorted({k[1] for k in grid})
    lr = np.array([[grid[(x, z)] for z in ph] for x in fl])
    lr = lr / max(float(lr[-1].max()), 1e-6)
    d, u, rows = part["d"], part["u"], part["rows"]
    names = u.names[:u.n_cards]
    cc = card_colours(names)
    share = pool_colour_share(d, cc)[rows]
    off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    took = d["cand_card"][off[rows] + d["chosen"][rows].astype(np.int64)].astype(np.int64)
    out = np.empty(len(rows))
    for i, (t, r) in enumerate(zip(took, rows)):
        o = on.get(names[t].lower(), base)
        c = cc[t]
        if not c.any():
            out[i] = o
            continue
        fit = float(share[i][c].min())
        fi = min(max(int(np.searchsorted(fl, fit, side="right")) - 1, 0), len(fl) - 1)
        pi = min(max(int(np.searchsorted(ph, int(d["pick_index"][r]), side="right")) - 1, 0), len(ph) - 1)
        out[i] = o * lr[fi, pi]
    return out


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(logloss=float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()), brier=float(((p - y) ** 2).mean()))


def evaluate(net: PlayNet, parts: list[dict], device, work: Path | None, log, cells: bool = False) -> dict:
    """Held-out log loss / Brier, against the trainer's current estimate when its tables exist."""
    ps, ys, olds, fits, phases = [], [], [], [], []
    net.eval()
    with torch.no_grad():
        for part in parts:
            idx = np.flatnonzero(part["held"])
            if not len(idx):
                continue
            ps.append(torch.sigmoid(taken_logits(net, part, idx, device)).cpu().numpy())
            ys.append(part["y"][idx])
            old = trainer_estimate(part, work) if work is not None else None
            olds.append(old[idx] if old is not None else np.full(len(idx), np.nan))
            if cells:
                d, u, rows = part["d"], part["u"], part["rows"][idx]
                cc = card_colours(u.names[:u.n_cards])
                share = pool_colour_share(d, cc)[rows]
                off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
                took = d["cand_card"][off[rows] + d["chosen"][rows].astype(np.int64)].astype(np.int64)
                fits.append(np.array([float(s[cc[t]].min()) if cc[t].any() else 2.0 for s, t in zip(share, took)]))
                phases.append(d["pick_index"][rows].astype(np.int64))
    p, y, old = np.concatenate(ps), np.concatenate(ys), np.concatenate(olds)
    res = dict(n=int(len(y)), played=float(y.mean()), net=scores(p, y))
    if not np.isnan(old).any():
        res["trainer"] = scores(old, y)
    if cells:
        fit, phase = np.concatenate(fits), np.concatenate(phases)
        log("  calibration by the lift grid's cells (colourless cards: fit 'none'):")
        log("  fit_bin\tpack\tn\tplayed\tnet\ttrainer")
        edges = list(FIT_EDGES)
        for fi in range(len(edges)):
            lo = edges[fi]
            hi = edges[fi + 1] if fi + 1 < len(edges) else None
            m_fit = (fit >= lo) & (fit < hi) if hi is not None else (fit >= 2.0)
            lab = f"{lo:.2f}-{hi:.2f}" if hi is not None else "none"
            for pk in range(len(PHASE_EDGES) - 1):
                m = m_fit & (phase >= PHASE_EDGES[pk]) & (phase < PHASE_EDGES[pk + 1])
                if m.sum() < 30:
                    continue
                log(f"  {lab}\t{pk + 1}\t{int(m.sum())}\t{y[m].mean():.3f}\t{p[m].mean():.3f}\t"
                    f"{np.nanmean(old[m]) if not np.isnan(old[m]).all() else float('nan'):.3f}")
    return res


def part_gen(sd: Path) -> int:
    """The generation number of a corpus directory (the last gNNN in its path)."""
    m = re.findall(r"(?:^|[\\/])g(\d{3})(?=[\\/]|$)", str(sd))
    if not m:
        raise SystemExit(f"{sd}: no gNNN generation in its path, so --recency-half-life cannot age it")
    return int(m[-1])


def newest_only(parts: list[dict]) -> list[dict]:
    """The parts of the newest generation: the held-out score that matters for an estimate of the CURRENT policy."""
    newest = max(part_gen(p["dir"]) for p in parts)
    return [p for p in parts if part_gen(p["dir"]) == newest]


def fit(a, log) -> None:
    dev = torch.device(a.device)
    uni = load_universe(a.universe, a.matrix)
    parts = [p for p in (load_part(sd, uni, dev) for sd in corpus_dirs(a.gen_dir)) if p is not None]
    if not parts:
        raise SystemExit(f"no draft+build corpora under {a.gen_dir}")
    for p in parts:
        log(f"  {p['dir']}: {len(p['rows'])} labelled picks ({p['set']}), played {p['y'].mean():.3f}, "
            f"{int(p['held'].sum())} held out")
    static_dim = parts[0]["u"].static_dim
    if a.init is not None and a.init.exists():
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        if int(ck0["static_dim"]) == static_dim:
            net = PlayNet(static_dim, ck0["pip_cols"], d=int(ck0["d"]))
            net.load_state_dict(ck0["model_state_dict"])
            log(f"  warm start: {a.init}")
        else:
            log(f"  {a.init} is {ck0['static_dim']} wide, the matrix {static_dim}: fitting from scratch")
            ck0 = None
    else:
        ck0 = None
    if ck0 is None:
        dck = torch.load(a.work / "drafter.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        if "pip_cols" not in dck or bool((dck["pip_cols"] < 0).any()):
            raise SystemExit(f"{a.work / 'drafter.pt'} carries no pip columns: stamp them first")
        net = PlayNet(static_dim, dck["pip_cols"].tolist(), d=a.d)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    tr = [np.flatnonzero(~p["held"]) for p in parts]
    w = np.array([len(t) for t in tr], dtype=np.float64)
    # *** RECENT GENERATIONS COUNT MORE (--recency-half-life). *** The estimate describes the CURRENT policy's
    # follow-through, and a builder still learning a format plays a card more each generation: with every generation
    # weighted alike, the fit describes the run's average past builder, and the drafter discounts the cards the builder
    # has only lately learned to play. A part's age is its generation's distance from the newest one fitted.
    if a.recency_half_life > 0:
        gens = [part_gen(p["dir"]) for p in parts]
        newest = max(gens)
        w *= np.array([0.5 ** ((newest - g) / a.recency_half_life) for g in gens])
        log(f"  recency: half-life {a.recency_half_life:g} generations; share of the fit by generation: "
            + ", ".join(f"g{g:03d} {sum(x for x, gg in zip(w, gens) if gg == g) / w.sum():.2f}"
                        for g in sorted(set(gens))))
    w /= w.sum()
    log(f"  before: {json.dumps(evaluate(net, parts, dev, a.work, log))}")
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        net.train()
        i = int(rng.choice(len(parts), p=w))
        part = parts[i]
        idx = rng.choice(tr[i], min(a.batch, len(tr[i])), replace=False)
        # one absent-key group per step: a batch the batcher refuses to mix
        g = grouped(part["bat"], part["rows"][idx], a.batch)[0]
        keep = np.isin(part["rows"][idx], g)
        idx = idx[keep]
        lg = taken_logits(net, part, idx, dev)
        loss = F.binary_cross_entropy_with_logits(lg, torch.as_tensor(part["y"][idx], device=dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run.append(float(loss))
        if step % a.log_every == 0 or step == a.steps:
            log(f"  step {step}/{a.steps}  train BCE {np.mean(run):.4f}  {time.time() - t0:.0f} s")
            run = []
    res = evaluate(net, parts, dev, a.work, log, cells=True)
    log(f"  after: {json.dumps(res)}")
    res["newest_generation"] = evaluate(net, newest_only(parts), dev, a.work, log)
    log(f"  after, newest generation's held-out pods only: {json.dumps(res['newest_generation'])}")
    ck = dict(model_state_dict={k: v.cpu() for k, v in net.state_dict().items()}, static_dim=static_dim,
              pip_cols=net.pip_cols.tolist(), d=net.d, trained_on=[str(p["dir"]) for p in parts],
              matrix=str(a.matrix), heldout=res, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = a.out.with_suffix(".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, a.out)               # a reader never sees a half-written net
    log(f"  wrote {a.out}")


def check(a, log) -> None:
    dev = torch.device(a.device)
    uni = load_universe(a.universe, a.matrix)
    parts = [p for p in (load_part(sd, uni, dev) for sd in corpus_dirs(a.gen_dir)) if p is not None]
    net = load_play_net(a.net, parts[0]["u"].static_dim, dev)
    log(json.dumps(evaluate(net, parts, dev, a.work, log, cells=True)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("fit", "check"))
    ap.add_argument("--gen-dir", nargs="+", type=Path, required=True,
                    help="generation directories (each set's corpus under <gen>/<SET>/, or one at <gen>/)")
    ap.add_argument("--work", type=Path, required=True,
                    help="the loop's work dir: drafter.pt for the pip columns, play_oncolour/play_lift for the comparison")
    ap.add_argument("--out", type=Path, default=None, help="fit: where to write the net (default <work>/play_est.pt)")
    ap.add_argument("--init", type=Path, default=None, help="fit: warm start from this net when it exists")
    ap.add_argument("--net", type=Path, default=None, help="check: the net to score")
    ap.add_argument("--matrix", type=Path, default=MATRIX)
    ap.add_argument("--universe", type=Path, default=UNIVERSE)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--recency-half-life", type=float, default=1.0,
                    help="fit: weight each generation's picks by 0.5 ** (its age in generations / this); 0 = alike. "
                         "The estimate is of the CURRENT builder's follow-through, which moves while it learns")
    ap.add_argument("--log", type=Path, default=None, help="also append every line here, flushed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.out is None:
        a.out = a.work / "play_est.pt"
    if a.cmd == "check" and a.net is None:
        a.net = a.out
    fh = open(a.log, "a", encoding="utf-8") if a.log else None

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if fh:
            fh.write(line + "\n")
            fh.flush()

    {"fit": fit, "check": check}[a.cmd](a, log)


if __name__ == "__main__":
    main()
