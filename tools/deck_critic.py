"""What is a partial deck worth, given its pool? A set-based critic V(pool, spells so far) -> the seat's pod-centred win
share, so a spell pick's advantage can be the change in V it causes instead of the whole deck's result.

Builds on: tools/pool_strength (Cards: one card table over every (run, set) universe; judge_seat_results: the value
collections' seats, shares and dumps; holdout_mask / pod_groups / centred_t / r2: the pod-centred target, the pod
hold-out and its scoring; card_features: the card matrix's varying columns, standardised; PoolNet's shape: card tokens,
two self-attention layers, a copies-weighted readout), tools/deck_health (read_dump, Cards.is_land),
tools/card_play_rates.card_colours, and mtg_az/train_speed (the compiled net, the allocator cap).

*** THE DECK SO FAR IS A SECOND COUNT ON EACH POOL CARD. *** Every pool card is a token carrying its pool copies and its
copies in the deck so far (0 for a card not taken), so the critic reads exactly what the spell decode's re-query step
reads -- the pool and the counts so far, in no order. Basic lands are never tokens (every seat has them), and the deck
counts only SPELLS: the spell decode places spells; lands come after.

*** TRAINED ON RANDOM PARTIAL DECKS OF FINISHED DECKS. *** The value collections kept final decks, not the order they
were decoded in. A seat's target is its share whatever the partial deck, so each training row draws a fill f ~ U(0,1)
(and, with --p-full / --p-empty, the full deck or the bare pool) and keeps each spell copy with probability f:
V(partial) is then the expected share of the decks that pass through that partial deck, a Monte-Carlo value over
partial decks of this builder's family. Sampling is one torch.binomial on the GPU per batch: no per-seat Python.

*** EVERYTHING IS PACKED ON THE GPU ONCE. *** Seats are sorted by pod, so a batch of pods is a set of contiguous index
ranges; card rows, pool copies and deck copies live in (N, T) tensors with T the largest pool, so every batch has the
same token width and the compiled forward sees one shape but the batch size.

*** THE TARGET AND THE PREDICTION ARE CENTRED WITHIN THE POD, as in pool_strength. *** Only differences between a pod's
seats are learnable from a pod-centred share; the net's raw output is centred over its pod before the loss.

Readouts (each line flushed): per epoch, the train loss and the held-out pods' R^2 with the full deck and with the bare
pool; at the end, every --test-gen's R^2 (full and bare) and its build effect by deck shape: per shape, the measured
share minus the bare-pool value (what the build did, as the critic's own pool term sees it) against the critic's
V(full) - V(bare) (what the critic says the build did).

    .venv/Scripts/python.exe -m tools.deck_critic --work data/az/wwdswaprank \\
        --judge-corpora data/az/c_judgecol_k1[2-9] data/az/c_judgecol_k2[0-3] \\
        --fit-gens data/az/wwdswaprank/g011 data/az/wwdswaprank/g012 --test-gens data/az/wwdswaprank/g013 \\
        --out data/az/wwdswaprank/deck_critic.pt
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
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az import train_speed  # noqa: E402
from tools.card_play_rates import card_colours  # noqa: E402
from tools.deck_health import Cards as Catalog, read_dump  # noqa: E402
from tools.pool_strength import (Cards, card_features, centred_t, holdout_mask, judge_seat_results,  # noqa: E402
                                 pod_groups, r2)

DECK_SPELLS = 23.0       # the spell count a fill is read against (the readout's fill feature), not a limit
POOL_CARDS = 45.0        # the scale a pool's per-colour counts are read against


# ---------------------------------------------------------------- seats

def gen_seat_results(gdir: Path, sets: list[str]):
    """A loop generation's seats as (dump file, set, pod, seat, share, games), from its s0 dump and base games (winner 0 =
    the seat on the play, -3 a draw). Pod i drafted set i % len(sets) (DraftPlay -Daz.sets, in the loop's order)."""
    dump = gdir / "s0" / "dump"
    wins, games = {}, {}
    for r in csv.DictReader(open(gdir / "s0" / "deviations.tsv.games.tsv", encoding="utf8"), delimiter="\t"):
        if r["phase"] != "base":
            continue
        pod = int(r["decks"].split()[0][3:])
        p0, p1 = (int(x) for x in r["decks"].split()[2].split(","))
        w = int(r["winner"])
        for i, s in enumerate((p0, p1)):
            games[(pod, s)] = games.get((pod, s), 0) + 1
            wins[(pod, s)] = wins.get((pod, s), 0.0) + (0.5 if w not in (0, 1) else float(w == i))
    for (pod, seat) in sorted(games):
        yield dump / f"pod{pod}_seat{seat}.deck.txt", sets[pod % len(sets)], pod, seat, \
            wins[(pod, seat)] / games[(pod, seat)], games[(pod, seat)]


SCORE_HEADER = "set\tpod\tseat\tshare\tgames\tpool\tdeck\n"


def _names(d: dict) -> str:
    return ";".join(f"{nm}*{k}" for nm, k in sorted(d.items()))


def _unnames(s: str) -> dict:
    out = {}
    for item in filter(None, s.split(";")):
        nm, k = item.rsplit("*", 1)
        out[nm] = int(k)
    return out


def cached_rows(results, cache: Path | None):
    """(set, pod, seat, share, games, deck {name: copies}, pool [names]) per seat. *** PARSED ONCE, THEN READ. *** A
    value collection's seats are thousands of small dump files plus a game file, and opening and parsing them is the
    whole load; with `cache`, the first run writes one score file (pool_strength's layout plus a deck column; header
    first, a line at a time, renamed into place whole) and every later run reads that file instead."""
    if cache is not None and cache.exists():
        for ln in cache.read_text(encoding="utf-8").splitlines()[1:]:
            st, pod, seat, share, ng, pool, deck = ln.split("\t")
            pl = [nm for nm, k in _unnames(pool).items() for _ in range(k)]
            yield st, int(pod), int(seat), float(share), int(ng), _unnames(deck), pl
        return
    rows = []
    for path, st, pod, seat, share, ng in results:
        main, pool = read_dump(path)
        rows.append((st, pod, seat, share, ng, dict(main), pool))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(cache.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(SCORE_HEADER)
            for st, pod, seat, share, ng, main, pool in rows:
                pc = {}
                for nm in pool:
                    pc[nm] = pc.get(nm, 0) + 1
                f.write(f"{st}\t{pod}\t{seat}\t{share:.6f}\t{ng}\t{_names(pc)}\t{_names(main)}\n")
                f.flush()
        tmp.replace(cache)
    yield from rows


def load_seats(results, run: str, file: str, cards: Cards, catalog: Catalog, work: Path,
               cache: Path | None = None) -> list[dict]:
    """Seat records: global card rows of the pool's non-basic cards, their pool copies, their copies among the deck's
    SPELLS, and the share centred within (run, file, set, pod). A deck card missing from the pool is an error: the deck
    is built from the pool."""
    raw = list(cached_rows(results, cache))
    catalog.ensure({n for r in raw for n in list(r[5]) + r[6]})
    mu = {}
    for st, pod, _s, share, *_ in raw:
        mu.setdefault((st, pod), []).append(share)
    out, dropped = [], 0
    for st, pod, seat, share, ng, main, pool in raw:
        off, n_cards = cards.universe(work, st)
        idx = cards.index(work, st)
        q, d = {}, {}
        for nm in pool:
            r = idx.get(nm)
            if r is None:
                dropped += 1
                continue
            if r < n_cards:                                   # a basic land is every seat's, never a token
                q[r] = q.get(r, 0) + 1
        for nm, k in main.items():
            r = idx.get(nm)
            if r is None or r >= n_cards or catalog.is_land(nm):
                continue
            if r not in q:
                raise SystemExit(f"{path}: deck card {nm} is not in the pool")
            d[r] = d.get(r, 0) + int(k)
        rs = sorted(q)
        out.append({"run": run, "gen": file, "set": st, "pod": pod, "seat": seat, "games": ng, "w": 1.0,
                    "y": share - float(np.mean(mu[(st, pod)])), "rows": np.array(rs, np.int64) + off,
                    "q": np.array([q[r] for r in rs], np.float32),
                    "d": np.array([min(d.get(r, 0), q[r]) for r in rs], np.float32)})
    print(f"  {run}/{file}: {len(out)} seats" + (f"; {dropped} pool cards not in the universe" if dropped else ""),
          flush=True)
    return out


class Packed:
    """Seats sorted by pod and packed into (N, T) GPU tensors once; a batch of pods is a set of contiguous ranges."""

    def __init__(self, seats: list[dict], feats: torch.Tensor, dev, colours: torch.Tensor | None = None):
        grp = pod_groups(seats)
        order = np.argsort(grp, kind="stable")
        self.seats = [seats[i] for i in order]
        g = grp[order]
        self.starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        self.lens = np.diff(np.r_[self.starts, len(g)])
        T = max(len(s["rows"]) for s in self.seats)
        N = len(self.seats)
        R = np.zeros((N, T), np.int64)
        Q = np.zeros((N, T), np.float32)
        D = np.zeros((N, T), np.float32)
        for i, s in enumerate(self.seats):
            k = len(s["rows"])
            R[i, :k], Q[i, :k], D[i, :k] = s["rows"], s["q"], s["d"]
        self.R, self.Q, self.D = (torch.as_tensor(x, device=dev) for x in (R, Q, D))
        self.y = torch.as_tensor(np.array([s["y"] for s in self.seats]), dtype=torch.float32, device=dev)
        self.w = torch.as_tensor(np.array([s["w"] for s in self.seats]), dtype=torch.float32, device=dev)
        self.feats = feats
        self.colours = colours if colours is not None else torch.zeros(feats.shape[0], 5, device=dev)
        self.dev = dev

    def index(self, pods: np.ndarray):
        """Seat indices and batch pod ids of the given pods: contiguous ranges, vectorised."""
        lens = self.lens[pods]
        starts = self.starts[pods]
        grp = np.repeat(np.arange(len(pods)), lens)
        idx = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(int(lens.sum()))
        return torch.as_tensor(idx, device=self.dev), torch.as_tensor(grp, device=self.dev)

    def inputs(self, idx: torch.Tensor, fill):
        """Card features, pool copies, deck copies at the given fill: 'full', 'empty', or a per-seat tensor of keep
        probabilities (each spell copy kept independently)."""
        q, d = self.Q[idx], self.D[idx]
        if isinstance(fill, str):
            d = d if fill == "full" else torch.zeros_like(d)
        else:
            d = torch.binomial(d, fill.unsqueeze(1).expand_as(d))
        r = self.R[idx]
        return self.feats[r], q, d, self.colours[r]


# ---------------------------------------------------------------- the net

class DeckCritic(nn.Module):
    """(pool cards' features, pool copies, deck copies) -> one value per seat. Read only centred within a pod. Order-free
    over cards: a set function of the pool and the deck so far."""

    def __init__(self, d_in: int, h: int, layers: int, dropout: float, n_struct: int = 0):
        super().__init__()
        self.n_struct = n_struct
        self.phi = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h))
        self.cnt = nn.Linear(3, h)
        self.dk = nn.Linear(3, h)
        layer = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        # *** THE RAW PATH, AS PoolNet's. *** Copies-weighted sums of the cards' own features beside the attended tokens:
        # the card colour columns then reach the head as counts, so "a third colour with two cards" is a linear input,
        # not a small shift in an averaged embedding (without it the critic left the deck-shape effect unexplained).
        self.raw_pool = nn.Linear(d_in, h)
        self.raw_deck = nn.Linear(d_in, h)
        # *** THE COLOUR PROFILES, SORTED. *** Spells per colour in the deck so far and cards per colour in the pool, each
        # raw and sorted high to low (a gold card counts in each of its colours). Raw counts already reach the head
        # through the raw path, but "how deep is my THIRD colour" is the third-largest of five counts -- a sort and a
        # threshold the head would have to assemble from a weak, noisy signal; sorted, it is one linear input.
        # *** AND THE STRUCTURE PROFILE (--structure). *** The deck's and the pool's creature count and spells at each mana
        # value: a deck with too few creatures loses against its pool, and wwd alone does not say how many it holds.
        self.prof = nn.Linear(20 + 2 * n_struct, h)
        self.head = nn.Sequential(nn.Linear(5 * h + 1, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def forward(self, F_, q, d, c):
        # F_ (B, T, d_in); q (B, T) pool copies, 0 on padding; d (B, T) deck copies (<= q); c (B, T, 5 + n_struct):
        # each card's colours, then (with n_struct) its structure flags (structure_table)
        s_ = c[..., 5:]
        c = c[..., :5]
        pad = q == 0
        tok = (self.phi(F_) + self.cnt(torch.stack([q / 4, (q > 1).float(), (q >= 4).float()], -1))
               + self.dk(torch.stack([d / 4, (d > 0).float(), ((d > 0) & (d >= q)).float()], -1)))
        tok = self.enc(tok, src_key_padding_mask=pad)
        nq = q.sum(1, keepdim=True).clamp_min(1.0)
        nd = d.sum(1, keepdim=True)
        pool = (q.unsqueeze(-1) * tok).sum(1) / nq
        deck = (d.unsqueeze(-1) * tok).sum(1) / nd.clamp_min(1.0)
        raw_pool = self.raw_pool((q.unsqueeze(-1) * F_).sum(1) / nq)
        raw_deck = self.raw_deck((d.unsqueeze(-1) * F_).sum(1) / DECK_SPELLS)     # a SUM over the deck: counts survive
        dc = (d.unsqueeze(-1) * c).sum(1) / DECK_SPELLS
        pc = (q.unsqueeze(-1) * c).sum(1) / POOL_CARDS
        parts = [dc, torch.sort(dc, -1, descending=True).values, pc, torch.sort(pc, -1, descending=True).values]
        if self.n_struct:
            parts += [(d.unsqueeze(-1) * s_).sum(1) / DECK_SPELLS, (q.unsqueeze(-1) * s_).sum(1) / POOL_CARDS]
        prof = self.prof(torch.cat(parts, -1))
        return self.head(torch.cat([pool, deck, raw_pool, raw_deck, prof, nd / DECK_SPELLS], -1)).squeeze(-1)


class SimpleCritic(nn.Module):
    """The deck's and the pool's GOOD cards per colour (wwd above the set's median: the pool rule,
    train_draft_rnad.good_card_weights), each raw and sorted high to low -> one value. Nothing about any one card
    reaches it, so it cannot memorise pools or cards: what it fits is colour depth and colour profile alone."""

    def __init__(self, h: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(20, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, F_, q, d, c):
        # c (B, T, 5): each card's GOOD flag in each of its colours (0 for a card at or below its set's median)
        dc = (d.unsqueeze(-1) * c).sum(1) / 10.0
        pc = (q.unsqueeze(-1) * c).sum(1) / 10.0
        return self.mlp(torch.cat([dc, torch.sort(dc, -1, descending=True).values,
                                   pc, torch.sort(pc, -1, descending=True).values], -1)).squeeze(-1)


def make_net(kind: str, d_in: int, a) -> nn.Module:
    return SimpleCritic(a.hidden) if kind == "simple" else DeckCritic(d_in, a.hidden, a.layers, a.dropout,
                                                                      N_STRUCT if getattr(a, "structure", False) else 0)


N_STRUCT = 7             # creature, then mana value 0-1, 2, 3, 4, 5, 6+


X_AS = 3                 # an X spell's mana value for the curve: X is read as 3


def mana_value_and_creature(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per card from data/catalog.json's segment (cost | type | ...): its mana value (each X counted as X_AS) and whether
    it is a creature."""
    import re
    seg = {e["name"]: e.get("segment", "") for e in json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))}
    mv, cr = np.zeros(len(names)), np.zeros(len(names), bool)
    for i, n in enumerate(names):
        parts = [x.strip() for x in seg.get(n, "").split("|")]
        cost = parts[0] if parts and parts[0].startswith("{") else ""
        typ = parts[1] if cost and len(parts) > 1 else (parts[0] if parts else "")
        mv[i] = sum(int(t) if t.isdigit() else (X_AS if t == "X" else 1) for t in re.findall(r"\{([^}]+)\}", cost))
        cr[i] = "Creature" in typ
    return mv, cr


def structure_table(names: list[str]) -> np.ndarray:
    """(n, N_STRUCT) per card: is it a creature, and a one-hot of its mana value (mana_value_and_creature). Lands never
    enter the deck counts (the deck holds spells), so their rows do not matter."""
    mv, cr = mana_value_and_creature(names)
    out = np.zeros((len(names), N_STRUCT), np.float32)
    out[:, 0] = cr
    out[np.arange(len(names)), 1 + np.clip(mv.astype(int) - 1, 0, 5)] = 1.0
    return out


def good_table(cards: Cards, wwd: Path) -> np.ndarray:
    """(n_cards, 5): every card of the card table flagged good in each of its colours, per set (the median is the set's)."""
    from tools.train_draft_rnad import good_card_weights
    out = np.zeros((len(cards.names), 5), np.float32)
    for (_ud, _st, _w), (off, n) in cards.off.items():
        out[off:off + n] = good_card_weights(cards.names[off:off + n], wwd)
    return out


def shape_report(label: str, y, full, bare, sh, log) -> None:
    log(f"  {label}: {'shape':18s} {'seats':>6s} {'measured (y - V bare)':>22s} {'critic (V full - V bare)':>25s} "
        f"{'unexplained (y - V full)':>25s}")
    for k in ("mono", "two colours", "thin second (1-4)", "3+ colours"):
        m = sh == k
        if m.sum() > 1:
            se = np.std(y[m] - bare[m], ddof=1) / np.sqrt(m.sum())
            log(f"  {'':{len(label)}s}  {k:18s} {int(m.sum()):6d} {np.mean(y[m] - bare[m]):+14.4f}+-{se:.4f} "
                f"{np.mean(full[m] - bare[m]):+25.4f} {np.mean(y[m] - full[m]):+25.4f}")


def predict(net, P: Packed, fill: str, bs_pods: int = 256) -> np.ndarray:
    """Every seat's pod-centred value at a fixed fill, in P.seats order."""
    net.eval()
    out = np.zeros(len(P.seats))
    with torch.no_grad():
        for lo in range(0, len(P.starts), bs_pods):
            pods = np.arange(lo, min(lo + bs_pods, len(P.starts)))
            idx, grp = P.index(pods)
            v = centred_t(net(*P.inputs(idx, fill)).float(), grp)
            out[idx.cpu().numpy()] = v.double().cpu().numpy()
    return out


def fit(P: Packed, hold: np.ndarray, a, dev, log):
    """Weighted pod-centred MSE on random partial decks; early-stopped on the held-out pods' R^2 with the full deck."""
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = make_net(a.model, P.feats.shape[1], a).to(dev)
    train_speed.compile_net(net, enabled=a.compile, name="deck critic")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    pod_hold = np.array([hold[s] for s in P.starts])
    tr_pods, va_pods = np.flatnonzero(~pod_hold), np.flatnonzero(pod_hold)
    Pva_idx = np.concatenate([np.arange(P.starts[p], P.starts[p] + P.lens[p]) for p in va_pods])
    yva = P.y.cpu().numpy()[Pva_idx]
    best, best_state, since = -1e9, None, 0
    for ep in range(a.epochs):
        t0 = time.time()
        net.train()
        perm = rng.permutation(tr_pods)
        tot = torch.zeros((), device=dev)
        wsum = 0.0
        for lo in range(0, len(perm), a.pods_per_batch):
            idx, grp = P.index(perm[lo:lo + a.pods_per_batch])
            B = idx.shape[0]
            u = torch.rand(B, device=dev)
            f = torch.rand(B, device=dev)
            f = torch.where(u < a.p_full, torch.ones_like(f), torch.where(u < a.p_full + a.p_empty, torch.zeros_like(f), f))
            F_, q, d, c = P.inputs(idx, f)
            y, w = P.y[idx], P.w[idx]
            loss = (w * (centred_t(net(F_, q, d, c).float(), grp) - y) ** 2).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * w.sum()
            wsum += float(B)
        full = predict(net, P, "full")[Pva_idx]
        bare = predict(net, P, "empty")[Pva_idx]
        v_full, v_bare = r2(yva, full), r2(yva, bare)
        log(f"  epoch {ep + 1:3d}  train mse {float(tot) / wsum:.5f}  held-out R2 full deck {v_full:+.4f}  "
            f"bare pool {v_bare:+.4f}  ({time.time() - t0:.1f} s)")
        if v_full > best:
            best, since = v_full, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            since += 1
            if since >= a.patience:
                break
    net.load_state_dict(best_state)
    return net, best


def shape_of(s: dict, col: np.ndarray) -> str:
    """mono / two colours (2nd colour 5+ spells) / thin second (1-4) / 3+ colours, by the deck's spells' colours."""
    per = (s["d"][:, None] * col[s["rows"]]).sum(0)
    n = int((per > 0).sum())
    if n >= 3:
        return "3+ colours"
    if n == 2:
        return "two colours" if sorted(per)[-2] >= 5 else "thin second (1-4)"
    return "mono" if n == 1 else "colourless"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True, help="the run whose universe the cards are read in")
    ap.add_argument("--judge-corpora", type=Path, nargs="*", default=[])
    ap.add_argument("--fit-gens", type=Path, nargs="*", default=[])
    ap.add_argument("--test-gens", type=Path, nargs="*", default=[])
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data/az/deck_scores_judge",
                    help="one parsed score file per value collection (written on first use, then read)")
    ap.add_argument("--sets", default="M10,M11,M12,M13,M14,M15", help="the loop's -Daz.sets order (pod i -> set i % n)")
    ap.add_argument("--model", choices=("full", "simple"), default="full",
                    help="full: card tokens + raw path + colour profiles; simple: good cards per colour only")
    ap.add_argument("--wwd", type=Path, default=None, help="the wwd table (default <work>/wwd.tsv)")
    ap.add_argument("--card-feats", choices=("matrix", "wwdcolour"), default="matrix",
                    help="--model full: a card is the card matrix's varying columns, or ONLY its wwd and its colours")
    ap.add_argument("--structure", action="store_true",
                    help="--model full: also the deck's and pool's creature count and spells per mana value")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--pods-per-batch", type=int, default=64)
    ap.add_argument("--p-full", type=float, default=0.25, help="share of training rows with the whole deck")
    ap.add_argument("--p-empty", type=float, default=0.1, help="share of training rows with the bare pool")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--log", type=Path, default=None)
    train_speed.add_args(ap)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fh = open(a.log, "a", encoding="utf-8") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    log("deck_critic: " + json.dumps({k: (str(v) if isinstance(v, Path) else
                                          [str(x) for x in v] if isinstance(v, list) else v) for k, v in vars(a).items()}))
    cards, catalog = Cards(), Catalog(ROOT / "data/catalog.json")
    sets = a.sets.split(",")
    fit_seats = []
    for c in a.judge_corpora:
        fit_seats += load_seats(judge_seat_results(c), "judge", c.name, cards, catalog, a.work,
                                cache=a.cache_dir / f"{c.name}.tsv" if a.cache_dir else None)
    for g in a.fit_gens:
        fit_seats += load_seats(gen_seat_results(g, sets), g.parent.name, g.name, cards, catalog, a.work)
    test = {g: load_seats(gen_seat_results(g, sets), g.parent.name, g.name, cards, catalog, a.work) for g in a.test_gens}
    fit_rows = np.unique(np.concatenate([s["rows"] for s in fit_seats]))
    if a.card_feats == "wwdcolour":
        # *** A CARD IS ITS WWD AND ITS COLOURS, NOTHING ELSE. *** Six numbers per card: the critic weighs card quality
        # continuously but has no card-matrix columns to tell one pool from another by, so it cannot memorise them.
        from tools.card_value_filter import read_tsv_values
        wv = read_tsv_values(a.wwd or a.work / "wwd.tsv")
        w = np.array([wv.get(n, 0.0) for n in cards.names])
        recipe = {"card_feats": "wwdcolour", "wwd_mu": float(w[fit_rows].mean()), "wwd_sd": float(w[fit_rows].std() + 1e-9)}
        feats_np = np.c_[(w - recipe["wwd_mu"]) / recipe["wwd_sd"], card_colours(cards.names)].astype(np.float32)
    else:
        feats_np, recipe = card_features(cards, fit_rows, None)
    feats = torch.as_tensor(feats_np, device=dev)
    col = card_colours(cards.names).astype(np.float32)
    tab = col if a.model == "full" else good_table(cards, a.wwd or a.work / "wwd.tsv")
    if a.model == "full" and a.structure:
        tab = np.c_[tab, structure_table(cards.names)]
    colours = torch.as_tensor(tab, device=dev)
    P = Packed(fit_seats, feats, dev, colours)
    hold = dict(zip(range(len(P.seats)), holdout_mask(P.seats)))
    log(f"fit: {len(P.seats)} seats in {len(P.starts)} pods, token width {P.R.shape[1]}, {feats.shape[1]} card features; "
        f"held-out pods {int(sum(hold[s] for s in P.starts))}")
    net, best = fit(P, np.array([hold[i] for i in range(len(P.seats))]), a, dev, log)
    log(f"best held-out R2 (full deck) {best:+.4f}")
    hm = np.array([hold[i] for i in range(len(P.seats))])
    yf, ff, bf = P.y.cpu().numpy(), predict(net, P, "full"), predict(net, P, "empty")
    shape_report("held-out pods", yf[hm], ff[hm], bf[hm], np.array([shape_of(s, col) for s in P.seats])[hm], log)
    for g, seats in test.items():
        Pt = Packed(seats, feats, dev, colours)
        y = Pt.y.cpu().numpy()
        full, bare = predict(net, Pt, "full"), predict(net, Pt, "empty")
        log(f"\ntest {g}: {len(seats)} seats  R2 full deck {r2(y, full):+.4f} (corr {np.corrcoef(y, full)[0, 1]:.3f})  "
            f"bare pool {r2(y, bare):+.4f} (corr {np.corrcoef(y, bare)[0, 1]:.3f})")
        shape_report(g.name, y, full, bare, np.array([shape_of(s, col) for s in Pt.seats]), log)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": a.model, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "recipe": recipe,
                    "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()
                             if not isinstance(v, list)}, "best_r2": best, "d_in": int(feats.shape[1])}, a.out)
        log(f"wrote {a.out}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- per-pick advantages for the builder

class CriticAdvantage:
    """A trained critic, read in a builder corpus's own universe, turning a seat's recorded spell picks into per-pick
    advantages for the outcome step (factored_build, --build-critic).

    *** A PICK IS CREDITED WITH WHAT IT DID TO THE DECK'S VALUE. *** With V' = V(pool, spells so far) - V(pool, no
    spells) (the pool's part cancels), pick t's TD error is V'(after t) - V'(before t), and the last pick's is the deck's
    result minus V'(before it): the result enters once, at the end. A_t = sum_k lambda^(k-t) delta_k (GAE, gamma 1):
    lambda 1 is the result minus V'(before t) on every pick (Monte Carlo with a baseline), lambda 0 credits each pick
    with its own change in V' alone and the whole unexplained remainder to the last pick. Whole-deck credit gave a
    losing three-colour deck's on-colour picks the deck's loss, which pushed its splash card UP at every step it was
    not taken; here those picks get what they changed, about nothing, and the splash pick gets the drop."""

    def __init__(self, path: Path, work: Path, dev):
        from tools.card_value_filter import read_tsv_values
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("recipe", {}).get("card_feats") != "wwdcolour" or ck.get("model", "full") != "full":
            raise SystemExit(f"{path}: per-pick advantages read a --model full --card-feats wwdcolour critic")
        ar = ck["args"]
        self.ns = N_STRUCT if ar.get("structure") else 0
        self.net = DeckCritic(ck["d_in"], ar["hidden"], ar["layers"], 0.0, self.ns).to(dev).eval()
        self.net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["state_dict"].items()})
        self.recipe, self.dev = ck["recipe"], dev
        self.wv = read_tsv_values(Path(ar["wwd"]) if ar.get("wwd") else Path(work) / "wwd.tsv")
        self.catalog = Catalog(ROOT / "data/catalog.json")
        self._tab = {}
        print(f"deck critic: {path} (structure {bool(self.ns)}, best held-out R2 {ck.get('best_r2', float('nan')):+.4f})",
              flush=True)

    def tables(self, u, slots: int):
        """Per slot of a universe: the critic's card features, its colour (+ structure) table, and which slots are pool
        tokens (not basics) and which count in the deck (spells)."""
        key = (u.code, slots)
        if key not in self._tab:
            names = list(u.names[:slots])
            self.catalog.ensure(names)
            w = np.array([self.wv.get(n, 0.0) for n in names])
            col = card_colours(names).astype(np.float32)
            F = np.c_[(w - self.recipe["wwd_mu"]) / self.recipe["wwd_sd"], col].astype(np.float32)
            C = np.c_[col, structure_table(names)] if self.ns else col
            tok = np.arange(slots) < u.n_cards
            spell = tok & ~np.array([self.catalog.is_land(n) for n in names])
            self._tab[key] = tuple(torch.as_tensor(x, device=self.dev) for x in (F, C.astype(np.float32), tok, spell))
        return self._tab[key]

    @torch.no_grad()
    def values(self, u, slots: int, Q: torch.Tensor, D: torch.Tensor, bs: int = 512) -> torch.Tensor:
        """Raw (uncentred) V for rows of pool limits Q and spell counts D, both (B, slots)."""
        F, C, tok, spell = self.tables(u, slots)
        out = []
        for lo in range(0, Q.shape[0], bs):
            q = Q[lo:lo + bs].float() * tok
            d = torch.minimum(D[lo:lo + bs].float() * spell, q)
            B = q.shape[0]
            out.append(self.net(F.unsqueeze(0).expand(B, -1, -1), q, d, C.unsqueeze(0).expand(B, -1, -1)).float())
        return torch.cat(out)

    @torch.no_grad()
    def split_parts(self, u, slots: int, seats: list, rewards: list) -> list:
        """Per seat, (dV (n_picks,), residual): each pick's own change in V' (what the critic explains, credited to that
        pick) and the deck's result minus V' of the final deck (what it does not, credited to every pick as deck
        credit)."""
        Q, D, sizes = [], [], []
        for s in seats:
            cnt, ch = s["cnt_s"].float(), s["ch_s"].long()
            n = int(ch.shape[0])
            after = cnt.clone()
            after[torch.arange(n, device=cnt.device), ch] += 1.0
            lim = s["lim"].float()
            Q.append(lim.unsqueeze(0).expand(2 * n + 1, -1))
            D.append(torch.cat([torch.zeros_like(lim).unsqueeze(0), cnt, after]))
            sizes.append(n)
        V = self.values(u, slots, torch.cat(Q).to(self.dev), torch.cat(D).to(self.dev))
        out, o = [], 0
        for n, r in zip(sizes, rewards):
            before, after = V[o + 1:o + 1 + n] - V[o], V[o + 1 + n:o + 1 + 2 * n] - V[o]
            o += 2 * n + 1
            out.append((after - before, float(r) - float(after[-1])))
        return out

    @torch.no_grad()
    def advantages(self, u, slots: int, seats: list, rewards: list, lam: float) -> list:
        """Per seat, (n_picks,) advantages of its spell picks, in its recorded order."""
        Q, D, sizes = [], [], []
        for s in seats:
            cnt, ch = s["cnt_s"].float(), s["ch_s"].long()
            n = int(ch.shape[0])
            after = cnt.clone()
            after[torch.arange(n, device=cnt.device), ch] += 1.0
            lim = s["lim"].float()
            Q.append(lim.unsqueeze(0).expand(2 * n + 1, -1))
            D.append(torch.cat([torch.zeros_like(lim).unsqueeze(0), cnt, after]))
            sizes.append(n)
        V = self.values(u, slots, torch.cat(Q).to(self.dev), torch.cat(D).to(self.dev))
        out, o = [], 0
        for n, r in zip(sizes, rewards):
            v0, before, after = V[o], V[o + 1:o + 1 + n] - V[o], V[o + 1 + n:o + 1 + 2 * n] - V[o]
            o += 2 * n + 1
            delta = after - before
            delta[-1] = float(r) - before[-1]
            A = torch.zeros_like(delta)
            acc = torch.zeros((), device=delta.device)
            for t in range(n - 1, -1, -1):
                acc = delta[t] + lam * acc
                A[t] = acc
            out.append(A)
        return out


def centre_by_position(vecs: list) -> tuple[list, list]:
    """Each vector minus the mean, over all vectors, of its position's entries. *** A BASELINE BY PICK POSITION. *** The
    critic learned from random subsets of finished decks, but the decode places its strongest cards first, so along a
    real decode V' climbs over the early picks and falls back over the late ones whatever the card: uncentred, every
    early pick is credited and every late one blamed. A baseline that depends only on the position leaves the update
    unbiased and removes that drift. Returns the centred vectors and the per-position means."""
    n = max(int(v.shape[0]) for v in vecs)
    tot = torch.zeros(n, dtype=torch.float64)
    cnt = torch.zeros(n, dtype=torch.float64)
    for v in vecs:
        k = int(v.shape[0])
        tot[:k] += v.double().cpu()
        cnt[:k] += 1
    mean = (tot / cnt.clamp_min(1)).float()
    return [v - mean[:int(v.shape[0])].to(v.device, v.dtype) for v in vecs], mean.tolist()
