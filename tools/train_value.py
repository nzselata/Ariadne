"""Regress a value head on the game outcomes of one or more corpora (e.g. a value collection).

The R-NaD value head predicts outcomes under the net's OWN play, which is what its v-trace targets
measure. For the combat solver that is the wrong judge: it ranks post-combat boards by "who wins
from here if the net keeps playing", and a net that squanders board advantage leaves the solver
preferring chump blocks at high life by razor-thin margins. This fits trunk + value head to `result`
(seat-relative +1/-1) on the corpora given (tools/collect_value_corpus.py) and writes a
separate net for the solver to rank with (cmd `solvervalue`). The policy net is not touched.

Held-out GAMES, not rows (rows of one game share its outcome). The starting net's value error on the
same held-out rows is reported first, so the fit is read against the head it replaces.

    .venv\\Scripts\\python.exe tools\\train_value.py --corpus data\\az\\c_forgevf_b00 data\\az\\c_forgevf_b01 \\
        --init checkpoints\\m19_floor\\gen045.pt --out checkpoints\\value\\forgevf_v1.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH           # noqa: E402
from mtg_az import rnad_corpus                  # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus       # noqa: E402
from mtg_az.rnad_feed import NetFeed            # noqa: E402
from tools.train_rnad import build_net, save_checkpoint   # noqa: E402
from mtg_az import train_speed                  # noqa: E402


def block_order(rows: np.ndarray, block: int, window: int, rng: np.random.Generator) -> np.ndarray:
    """A shuffle that keeps the disk reads local: the rows cut into contiguous blocks, the blocks visited in random
    order, and the rows shuffled within each run of `window` blocks.

    *** A ROW-LEVEL SHUFFLE OF A CORPUS LARGER THAN RAM IS A RANDOM DISK READ PER ROW. *** Every batch gathered its
    rows from the whole memory-mapped corpus, so the page cache never held what the next batch needed and the GPU
    waited on the disk. Here a window's rows are a few contiguous stretches, read once; a batch still mixes the
    games of `window` blocks, which is what the shuffle is for (rows of one game are contiguous and correlated)."""
    rows = np.sort(np.asarray(rows))
    n_blocks = (len(rows) + block - 1) // block
    perm = rng.permutation(n_blocks)
    out = []
    for w in range(0, n_blocks, window):
        idx = np.concatenate([rows[j * block:(j + 1) * block] for j in perm[w:w + window]])
        rng.shuffle(idx)
        out.append(idx)
    return np.concatenate(out) if out else rows


# The net's part of the value forward (encode_state + value head) over plain tensors, compiled by train_speed in main.
# The feed's embedding gathers stay outside it: the feed differs per corpus, and the compiler guards on Python objects,
# so compiling across it would recompile once per corpus.
_NET_VALUE = None


def value_of(net, feed, d, head_only=False):
    """V of a device batch built by `feed.value_batch` (no candidate blocks): the shared value forward
    (NetFeed.trunk), or its compiled twin when main compiled one."""
    if head_only:
        # The trunk is frozen: no graph through it, only the value head trains (the policy the
        # trunk serves -- e.g. a Forge clone's -- is untouched, and the step is much cheaper).
        with torch.no_grad():
            hidden = feed.trunk(net, d)
        return net.value_head(hidden).squeeze(-1)
    if _NET_VALUE is not None:
        # compiled: the card-id form of the zones (network.CardSlots), the same function without the dense card blocks
        return _NET_VALUE(feed.zone_slots(d), d["scalars"], feed.lib_slots(d), feed.card_edges(d))
    return net.value_head(feed.trunk(net, d)).squeeze(-1)


@torch.no_grad()
def evaluate(net, parts, batch_size, device):
    """Held-out MSE, sign accuracy and MSE by turn bucket, over every part's held-out rows."""
    net.eval()
    se = 0.0
    n = 0
    hit = 0
    by_turn = {}
    by_part = {}
    for corpus, feed, _, te in parts:
        pse, pn = 0.0, 0
        for b in corpus.iter_batches(te, batch_size, shuffle=False):
            v = value_of(net, feed, feed.value_batch(b)).float().cpu().numpy()
            y = corpus.result[b.row].astype(np.float32)
            se += float(((v - y) ** 2).sum())
            pse += float(((v - y) ** 2).sum())
            pn += len(y)
            hit += int((np.sign(v) == y).sum())
            n += len(y)
            t = corpus.turn[b.row]
            for bucket, m in (("t<=4", t <= 4), ("t5-8", (t > 4) & (t <= 8)), ("t9-12", (t > 8) & (t <= 12)),
                              ("t13+", t > 12)):
                if m.any():
                    a = by_turn.setdefault(bucket, [0.0, 0])
                    a[0] += float(((v[m] - y[m]) ** 2).sum())
                    a[1] += int(m.sum())
        key = "forge" if "forge" in str(corpus.dir).lower() else "selfplay"
        acc = by_part.setdefault(key, [0.0, 0])
        acc[0] += pse
        acc[1] += pn
    net.train()
    return {"mse": se / max(1, n), "sign_acc": hit / max(1, n), "rows": n,
            "mse_by_turn": {k: round(s / c, 4) for k, (s, c) in by_turn.items()},
            "mse_by_source": {k: round(s / max(1, c), 4) for k, (s, c) in by_part.items()}}


class TrunkCache:
    """The FROZEN trunk's output for every train and held-out row, computed once (fp16).

    With --value-head-only the trunk never changes, yet the uncached loop re-ran it on every row every epoch and on
    the held-out rows at every evaluation -- the whole cost of a head fit, repeated. The trunk has no dropout, so its
    output is the same in train and eval mode and caching changes nothing but fp16 rounding of the features.

    *** ON DISK WHEN IT DOES NOT FIT IN MEMORY (--cache-dir). *** At 2 bytes x the head's input width per row, a
    corpus of a few hundred thousand games is tens of GB: the cache is then fp16 memmaps in --cache-dir, read in
    windows of contiguous chunks (see batches), and keyed by meta.json -- the corpora, init, matrix and split -- so a
    later fit on the same split reuses it instead of re-running the trunk. meta.json is written LAST: a directory
    without it is an unfinished build and is rebuilt.

    *** A ROW THE CACHE CANNOT HOLD IS LEFT OUT, AND COUNTED. *** A runaway board (a creature with tens of thousands of
    power) drives the trunk's output past fp16's range; stored, it is infinite, and one such row turns the loss and
    the held-out MSE into NaN -- which epoch selection then "chose". Such rows, and any row whose label is not finite,
    are marked not-ok and skipped in training and evaluation."""

    WINDOW_CHUNKS = 4
    CHUNK = 65536

    def __init__(self, net, parts, batch_size, device, cache_dir=None, meta=None):
        self.device = device
        self.dir = Path(cache_dir) if cache_dir else None
        if self.dir is not None and self._load(meta):
            print("  trunk cache: reusing %s (train %d rows, held-out %d rows)"
                  % (self.dir, len(self.tr["y"]), len(self.te["y"])), flush=True)
            return
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "meta.json").unlink(missing_ok=True)
        net.eval()
        self.tr = self._build(net, parts, 2, batch_size, device, "train")
        self.te = self._build(net, parts, 3, batch_size, device, "held-out")
        net.train()
        if self.dir is not None:
            (self.dir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=1), encoding="utf8")

    def _load(self, meta):
        mf = self.dir / "meta.json"
        if not mf.exists() or json.loads(mf.read_text(encoding="utf8")) != json.loads(json.dumps(meta, sort_keys=True)):
            return False
        self.tr, self.te = self._open("train"), self._open("held-out")
        return True

    def _open(self, label):
        return {k: np.load(self.dir / ("%s_%s.npy" % (label, k)), mmap_mode="r" if k == "h" else None)
                for k in ("h", "y", "turn", "src", "ok")}

    def _build(self, net, parts, which, batch_size, device, label):
        n = sum(len(p[which]) for p in parts)
        width = net.value_head[0].in_features
        if self.dir is not None:
            h = np.lib.format.open_memmap(self.dir / ("%s_h.npy" % label), mode="w+", dtype=np.float16,
                                          shape=(n, width))
        else:
            h = np.empty((n, width), np.float16)
        y = np.empty(n, np.float32)
        turn = np.empty(n, np.int64)
        src = np.empty(n, np.int8)
        ok = np.empty(n, bool)
        o = 0
        t0 = time.time()
        last = t0
        with torch.no_grad():
            for corpus, feed, tr, te in parts:
                rows = tr if which == 2 else te
                key = 1 if "forge" in str(corpus.dir).lower() else 0
                for b in corpus.iter_batches(rows, batch_size, shuffle=False):
                    hid = feed.trunk(net, feed.value_batch(b)).float()
                    fin = (torch.isfinite(hid) & (hid.abs() <= 65504.0)).all(1)
                    k = len(b.row)
                    h[o:o + k] = torch.nan_to_num(hid, nan=0.0).clamp(-65504.0, 65504.0).to(torch.float16).cpu().numpy()
                    yy = corpus.result[b.row].astype(np.float32)
                    y[o:o + k] = yy
                    turn[o:o + k] = corpus.turn[b.row]
                    src[o:o + k] = key
                    ok[o:o + k] = fin.cpu().numpy() & np.isfinite(yy)
                    o += k
                    if time.time() - last > 60:
                        last = time.time()
                        print("  trunk cache (%s): %d / %d rows (%.0f s, %.0f rows/s)"
                              % (label, o, n, last - t0, o / (last - t0)), flush=True)
        if self.dir is not None:
            h.flush()
            for k_, arr in (("y", y), ("turn", turn), ("src", src), ("ok", ok)):
                np.save(self.dir / ("%s_%s.npy" % (label, k_)), arr)
        print("  trunk cache (%s): %d rows, %.1f GB, %.0f s; %d rows left out (trunk output beyond fp16, or no "
              "finite label)" % (label, n, n * width * 2 / 1e9, time.time() - t0, int((~ok).sum())), flush=True)
        return dict(h=h, y=y, turn=turn, src=src, ok=ok)

    def batches(self, c, batch_size, rng, target=None):
        """Shuffled training batches (features on the device, labels) from cache part `c`: windows of WINDOW_CHUNKS
        random contiguous CHUNKs, read sequentially and shuffled together -- a few thousand games per window, so a
        batch is not one game's rows, and the disk reads stay sequential."""
        n = len(c["y"])
        starts = rng.permutation(np.arange(0, n, self.CHUNK))
        for w in range(0, len(starts), self.WINDOW_CHUNKS):
            spans = [(int(st), min(int(st) + self.CHUNK, n)) for st in starts[w:w + self.WINDOW_CHUNKS]]
            hh = np.concatenate([np.asarray(c["h"][a_:b_]) for a_, b_ in spans])
            tgt = c["y"] if target is None else target
            yy = np.concatenate([tgt[a_:b_] for a_, b_ in spans])
            kk = np.concatenate([c["ok"][a_:b_] for a_, b_ in spans])
            hh, yy = hh[kk], yy[kk]
            perm = rng.permutation(len(yy))
            ht = torch.from_numpy(hh)
            yt = torch.from_numpy(yy)
            for i in range(0, len(perm), batch_size):
                idx = torch.from_numpy(perm[i:i + batch_size])
                yield ht[idx].to(self.device, non_blocking=True).float(), yt[idx].to(self.device, non_blocking=True)

    def values(self, head, c, batch_size):
        """The head's value of every row of cache part `c`, read sequentially (float32)."""
        head.eval()
        n = len(c["y"])
        v = np.zeros(n, np.float32)
        step = batch_size * 16
        with torch.no_grad():
            for i in range(0, n, step):
                v[i:i + step] = head(torch.from_numpy(np.array(c["h"][i:i + step])).to(self.device).float()) \
                    .squeeze(-1).cpu().numpy()
        head.train()
        return v

    def evaluate(self, head, batch_size):
        """The same report as evaluate(), from the cached held-out features (rows marked not-ok left out)."""
        c = self.te
        head.eval()
        n = len(c["y"])
        v = np.zeros(n, np.float32)
        step = batch_size * 16
        with torch.no_grad():
            for i in range(0, n, step):
                v[i:i + step] = head(torch.from_numpy(np.array(c["h"][i:i + step])).to(self.device).float()) \
                    .squeeze(-1).cpu().numpy()
        head.train()
        m_ok = np.asarray(c["ok"])
        y, t, src, v = c["y"][m_ok], c["turn"][m_ok], c["src"][m_ok], v[m_ok]
        e2 = (v - y) ** 2
        by_turn = {}
        for bucket, m in (("t<=4", t <= 4), ("t5-8", (t > 4) & (t <= 8)), ("t9-12", (t > 8) & (t <= 12)),
                          ("t13+", t > 12)):
            if m.any():
                by_turn[bucket] = round(float(e2[m].mean()), 4)
        by_src = {}
        for key, name in ((0, "selfplay"), (1, "forge")):
            m = src == key
            if m.any():
                by_src[name] = round(float(e2[m].mean()), 4)
        return {"mse": float(e2.mean()), "sign_acc": float((np.sign(v) == y).mean()), "rows": int(len(y)),
                "rows_left_out": int((~m_ok).sum()), "mse_by_turn": by_turn, "mse_by_source": by_src}


class LambdaReturns:
    """*** TD(LAMBDA) TARGETS OVER EACH SEAT'S OWN SEQUENCE OF POSITIONS, DECAYED PER TURN. *** A row's target is the
    lambda-return over the same seat's later positions in the same game, ending in the game's outcome:
        G_t = (1 - l_t) V(s_{t+1}) + l_t G_{t+1},   l_t = lam ** (turn_{t+1} - turn_t),   G_last = outcome
    *** LAMBDA IS PER TURN, NOT PER DECISION. *** A seat makes anywhere from one to a dozen decisions in a turn, most of
    them near-identical states (successive priority passes, a target after a cast). Decayed per decision, the horizon in
    game time would stretch and shrink with how busy the turns are; per turn it is fixed -- about 1/(1-lam) turns, the
    unit the rollout labels' horizon is chosen in. Within a turn l_t = 1: a decision inherits the next one's target.
    with every value from that seat's point of view, as the corpus stores both. V is the head being trained, and the
    targets are rebuilt from it every epoch: a bootstrap that never moves is indistinguishable from lambda not
    working. A row the cache could not hold contributes its outcome in place of a value.

    Sequences are found once: rows of one (corpus, game, seat), in cache order, which is decision order (a corpus
    writes a game's decisions in order, and the holdout keeps or drops whole games). The recursion is run as written,
    one vectorised step per distance from a sequence's end: a closed form in powers of lam multiplies rounding error by
    lam^-p on long sequences."""

    def __init__(self, parts, lam, which=2):
        self.lam = lam
        rows = [p[which] for p in parts]
        game = np.concatenate([np.asarray(p[0].game)[r].astype(np.int64) + (i << 40) for i, (p, r) in
                               enumerate(zip(parts, rows))])
        seat = np.concatenate([np.asarray(p[0].seat)[r].astype(np.int64) for p, r in zip(parts, rows)])
        turn = np.concatenate([np.asarray(p[0].turn)[r].astype(np.int64) for p, r in zip(parts, rows)])
        key = game * 4 + seat
        self.order = np.argsort(key, kind="stable")                  # each sequence contiguous, in decision order
        k = key[self.order]
        self.turn = turn[self.order]
        start = np.r_[True, k[1:] != k[:-1]]
        seg = np.cumsum(start) - 1
        first = np.flatnonzero(start)
        self.pos = np.arange(len(k)) - first[seg]                    # position within its sequence
        last = np.r_[first[1:], len(k)] - 1
        self.end = last[seg]                                         # sorted index of its sequence's last row
        self.length = self.end - first[seg] + 1
        print("  lambda-returns: %d rows in %d sequences (longest %d)" % (len(k), len(first), int(self.length.max())),
              flush=True)

    def targets(self, v, y, ok):
        lam = self.lam
        o = self.order
        vv = np.where(ok[o], v[o], y[o]).astype(np.float64)
        z = y[o].astype(np.float64)
        n = len(o)
        dist = self.end - np.arange(n)                               # positions to the sequence's last row
        g = np.empty(n, np.float64)
        g[dist == 0] = z[dist == 0]
        by = np.argsort(dist, kind="stable")
        cut = np.searchsorted(dist[by], np.arange(1, int(dist.max()) + 2))
        for d in range(1, int(dist.max()) + 1):
            i = by[cut[d - 1]:cut[d]]                                # every row d positions from its end
            step = lam ** np.maximum(0, self.turn[i + 1] - self.turn[i])
            g[i] = (1.0 - step) * vv[i + 1] + step * g[i + 1]
        out = np.empty(n, np.float32)
        out[o] = g.astype(np.float32)
        return out


def saturated_games(p: Path, game: np.ndarray) -> np.ndarray:
    """Games of corpus p with a board scalar stored at fp16's limit (a runaway board: a pump loop's creature with tens
    of thousands of power). The stored value is not the board's, and in a full fit such a row's activations take the
    loss to NaN, after which every later step and the held-out MSE are NaN too. The whole game goes, not the row: its
    other rows are the same runaway on the way up. Read from the scalars, where creature power and toughness totals
    live; the trunk-cache path drops the same rows by its own test on the trunk's output."""
    val = np.load(p / "scalars_val.npy", mmap_mode="r")
    nnz = np.load(p / "scalars_nnz.npy", mmap_mode="r").astype(np.int64)
    hit = np.flatnonzero(np.abs(np.asarray(val, dtype=np.float32)) >= 65504.0)
    if not len(hit):
        return np.zeros(0, dtype=np.int64)
    rows = np.searchsorted(np.cumsum(nnz), hit, side="right")
    return np.unique(np.asarray(game)[rows]).astype(np.int64)


def holdout_split(c, p: Path, rng, holdout: float, train_frac: float = 1.0, seed: int = 0):
    """(train mask, held-out mask) over corpus c's rows: a share of its games held out, drawn from rng. Called once
    per corpus in --corpus order with one generator seeded --seed, so a later reader (the calibration tool) that
    repeats the calls gets the held-out games a fit was selected on."""
    games = np.unique(c.game)
    # *** HOLD OUT BY DEAL, NOT BY GAME, WHEN THE CORPUS HAS REPLAYS. ***
    # A rollout corpus is mostly replay games that share a seed and a prefix with their base
    # game (and usually its outcome). Splitting by game leaves each held game's siblings in
    # training, so the held-out MSE is partly recall -- and early stopping selects on it. A head
    # that looks better here can be worse on games it never saw; check with
    # tools/value_head_on_unseen.py.
    unit = c.game.astype(np.int64)
    tsv = p / "rollouts.tsv"
    if tsv.exists():
        import csv
        deal_of = {}
        with tsv.open(newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                deal_of[int(r["game"])] = int(r["deal"])
        # A game missing from the tsv keeps its own unit (offset so it cannot collide with a deal id).
        lut = {g: deal_of.get(int(g), -1 - int(g)) for g in games}
        unit = np.array([lut[g] for g in c.game.tolist()], dtype=np.int64)
    units = np.unique(unit)
    held = rng.choice(units, max(1, int(len(units) * holdout)), replace=False)
    is_held = np.isin(unit, held)
    train_mask = ~is_held
    if train_frac < 1.0:
        # Subsample training UNITS with a separate generator, so the held-out split above is
        # identical across every --train-frac and the curve compares like with like.
        sub_rng = np.random.default_rng(seed + 1)
        tr_units = np.setdiff1d(units, held)
        keep = sub_rng.choice(tr_units, max(1, int(len(tr_units) * train_frac)), replace=False)
        train_mask &= np.isin(unit, keep)
    if tsv.exists():
        print("%s: ROLLOUT corpus -- held out by DEAL (%d deals over %d games)"
              % (p.name, len(units), len(games)), flush=True)
    return train_mask, is_held


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, nargs="+", required=True)
    ap.add_argument("--opp-view", choices=rnad_corpus.OPP_VIEWS, default="recorded",
                    help="the opponent zones to train on: as collected, the backfilled pool estimate, or that plus "
                         "the estimated hand as a third library zone")
    ap.add_argument("--init", type=Path, required=True, help="checkpoint to start from (its layout)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--holdout", type=float, default=0.1, help="share of GAMES held out, per corpus")
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-batch-size", type=int, default=0,
                    help="rows per held-out evaluation batch (0 = --batch-size). Memory only: the held-out scores are sums over the same rows, and training is untouched. A batch of wide hand/library tails gathers batch x tail x card-width "
                         "floats, which after a training epoch can find no contiguous room on the device")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="train on this share of each corpus's TRAINING games (the held-out games are "
                         "unchanged) -- a learning curve: does more data still help?")
    ap.add_argument("--select", default="overall",
                    help="which held-out number picks the checkpoint: 'overall' (default), 'last' (keep the "
                         "final epoch), or a source name from mse_by_source such as 'selfplay'/'forge'. "
                         "Overall MSE is dominated by whichever corpus is largest, which silently decides a "
                         "mixed fit in favour of that distribution")
    ap.add_argument("--no-export", action="store_true", help="skip writing the checkpoint and .bin")
    ap.add_argument("--value-head-only", action="store_true",
                    help="freeze everything but the value head (e.g. give a policy clone a value head "
                         "for its own trunk without moving the policy)")
    ap.add_argument("--cache-trunk", action=argparse.BooleanOptionalAction, default=True,
                    help="with --value-head-only: run the frozen trunk ONCE and train the head on its cached output "
                         "(TrunkCache) instead of re-running it on every row every epoch. --no-cache-trunk = the "
                         "uncached loop")
    ap.add_argument("--td-lambda", type=float, default=None,
                    help="with the trunk cache: train on TD(lambda) returns over each seat's own positions, lambda per "
                         "TURN, rebuilt from the head every epoch, instead of the game outcome; the held-out "
                         "lambda-return loss picks the epoch (outcome MSE is still reported)")
    ap.add_argument("--block-rows", type=int, default=64,
                    help="training order: contiguous blocks of this many rows in random order, rows shuffled within "
                         "--block-window blocks (block_order), so a corpus larger than RAM is read in stretches; 0 = a "
                         "row-level shuffle")
    ap.add_argument("--block-window", type=int, default=1,
                    help="blocks mixed together by --block-rows; 1, because a wider window feeds one stretch of games "
                         "over consecutive steps and a free trunk memorises them")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                    help="training forward under bf16 autocast (weights, gradients and optimiser state stay fp32; "
                         "bf16 needs no loss scaling). The held-out evaluations stay fp32, so they compare with fp32 fits")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="keep the trunk cache as fp16 memmaps in this directory instead of host memory (for corpora "
                         "whose cache does not fit in RAM); reused by a later fit with the same corpora, init, matrix "
                         "and split")
    train_speed.add_args(ap)
    a = ap.parse_args()
    rnad_corpus.DEFAULT_OPP_VIEW = a.opp_view

    rng = np.random.default_rng(a.seed)
    parts = []
    net = None
    for p in a.corpus:
        c = RnadCorpus(p, expect_layout_hash=LAYOUT_HASH)
        f = NetFeed(torch, a.device, c, a.matrix)
        if net is None:
            net = build_net(c, f, a.device, a.trunk_depth, a.hidden_dim)
            net.load_state_dict(torch.load(a.init, map_location=a.device,
                                           weights_only=False)["model_state_dict"])
            first = c
            global _NET_VALUE
            _NET_VALUE = train_speed.compiled(
                lambda z_, s_, l_, e_: net.value_head(net.encode_state(z_, s_, lib_zones=l_, card_edges=e_)).squeeze(-1),
                enabled=a.compile, name="value forward")
        games = np.unique(c.game)
        train_mask, is_held = holdout_split(c, Path(p), rng, a.holdout, a.train_frac, a.seed)
        runaway = saturated_games(Path(p), c.game)
        if len(runaway):
            # applied after the split, so the generator draws and every other game's side are what they were
            out = np.isin(c.game, runaway)
            train_mask &= ~out
            is_held &= ~out
            print("%s: %d RUNAWAY games left out (%d rows): a scalar stored at fp16's limit %s"
                  % (Path(p).name, len(runaway), int(out.sum()), runaway[:10].tolist()), flush=True)
        parts.append((c, f, np.flatnonzero(train_mask), np.flatnonzero(is_held)))
        print("%s: %d rows, %d games, %d held-out rows" % (p.name, len(c), len(games), int(is_held.sum())),
              flush=True)

    meta = {"corpus": [str(Path(p).resolve()) for p in a.corpus], "init": str(Path(a.init).resolve()),
            "init_size": Path(a.init).stat().st_size, "matrix": str(Path(a.matrix).resolve()), "seed": a.seed,
            "holdout": a.holdout, "train_frac": a.train_frac, "batch_size": a.batch_size}
    cache = TrunkCache(net, parts, a.batch_size, a.device, a.cache_dir, meta) \
        if (a.value_head_only and a.cache_trunk) else None

    td = LambdaReturns(parts, a.td_lambda) if (cache is not None and a.td_lambda is not None) else None
    td_te = LambdaReturns(parts, a.td_lambda, which=3) if td is not None else None

    def report():
        r = cache.evaluate(net.value_head, a.batch_size) if cache else evaluate(net, parts, a.eval_batch_size or a.batch_size, a.device)
        if td_te is not None:
            v = cache.values(net.value_head, cache.te, a.batch_size)
            ok = np.asarray(cache.te["ok"])
            g = td_te.targets(v, np.asarray(cache.te["y"]), ok)
            r["td_mse"] = float(((v - g)[ok] ** 2).mean())
        return r

    base = report()
    print("START  held-out " + json.dumps(base), flush=True)
    # KEEP THE BEST EPOCH (by held-out MSE, the start included). Game-level labels make
    # the effective sample count the number of GAMES, not rows, so a value head can overfit within a couple of
    # epochs -- and saving the last epoch would then keep the overfit one.
    def criterion(r):
        """--select: which held-out number picks the checkpoint: 'overall' is the TRAINED objective on the held-out
        data (the value MSE, or the lambda-return loss under TD(lambda))."""
        if a.select == "overall":
            # with TD(lambda) the trained objective is the lambda-return loss: held-out, it picks the epoch
            v = r["td_mse"] if "td_mse" in r else r["mse"]
            return v if np.isfinite(v) else float("inf")      # a NaN is never the best epoch
        if a.select == "last":
            return -1.0                      # always replaced: keep the final epoch
        return r.get("mse_by_source", {}).get(a.select, r["mse"])

    best = (criterion(base), copy.deepcopy(net.state_dict()), 0, base)

    def write(path, res, epoch):
        """Save the net as a checkpoint at `path` and export it for Java beside it (.bin)."""
        save_checkpoint(net, first, argparse.Namespace(hidden_dim=a.hidden_dim, trunk_depth=a.trunk_depth,
                                                       corpus=[str(p) for p in a.corpus], init=str(a.init)),
                        path, stats={"value_fit": res, "value_start": base, "value_epoch": epoch})
        subprocess.run([sys.executable, str(ROOT / "tools" / "export_weights.py"), "--model", str(path),
                        "--out", str(path.with_suffix(".bin"))], check=True)
        print("wrote %s and %s" % (path, path.with_suffix(".bin")), flush=True)

    def keep_epoch(ep, res):
        """*** EVERY EPOCH IS SAVED (<out>_epN), not only the selected one. *** Held-out error does not rank heads the
        way play does, so the epoch that plays best is found by evaluating them, and re-fitting to recover one that
        was not kept costs a whole fit."""
        if not a.no_export:
            write(a.out.with_name("%s_ep%d%s" % (a.out.stem, ep, a.out.suffix)), res, ep)
    # Only the value loss is applied, so only the encoder/trunk and the value head receive gradient;
    # Adam skips parameters whose grad is None, so the policy and other heads are untouched.
    params = list(net.value_head.parameters()) if a.value_head_only else list(net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    steps = 0
    t0 = time.time()
    if a.td_lambda is not None and cache is None:
        raise SystemExit("--td-lambda needs --value-head-only with the trunk cache")
    for ep in range(a.epochs if cache else 0):
        tgt = None
        if td is not None:
            t1 = time.time()
            tgt = td.targets(cache.values(net.value_head, cache.tr, a.batch_size), np.asarray(cache.tr["y"]),
                             np.asarray(cache.tr["ok"]))
            print("  epoch %d lambda-return targets: mean %+.4f, mean |target - outcome| %.4f (%.0f s)"
                  % (ep + 1, float(tgt.mean()), float(np.abs(tgt - cache.tr["y"]).mean()), time.time() - t1),
                  flush=True)
        for hb, yb in cache.batches(cache.tr, a.batch_size, rng, target=tgt):
            v = net.value_head(hb).squeeze(-1)
            loss = torch.nn.functional.mse_loss(v, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            steps += 1
            if steps % 2000 == 0:
                print("step %d loss %.4f (%.0f s)" % (steps, float(loss), time.time() - t0), flush=True)
        res = report()
        print("EPOCH %d held-out " % (ep + 1) + json.dumps(res), flush=True)
        keep_epoch(ep + 1, res)
        if criterion(res) <= best[0]:
            best = (criterion(res), copy.deepcopy(net.state_dict()), ep + 1, res)
    for ep in range(0 if cache else a.epochs):
        order = rng.permutation(len(parts) * 1000) % len(parts)       # interleave corpora
        # cell_budget=0: the value step ships no candidate blocks (NetFeed.value_batch), so a wide row costs it nothing,
        # and splitting a corpus-order batch would change the gradient steps for no saving
        iters = [c.iter_batches(block_order(tr, a.block_rows, a.block_window, rng), a.batch_size, shuffle=False,
                                cell_budget=0)
                 if a.block_rows > 0 else c.iter_batches(tr, a.batch_size, shuffle=True, rng=rng)
                 for c, _, tr, _ in parts]
        alive = [True] * len(parts)
        k = 0
        while any(alive):
            i = int(order[k % len(order)])
            k += 1
            if not alive[i]:
                continue
            try:
                b = next(iters[i])
            except StopIteration:
                alive[i] = False
                continue
            c, f, _, _ = parts[i]
            d = f.value_batch(b)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                v = value_of(net, f, d, head_only=a.value_head_only)
            y = torch.as_tensor(c.result[b.row].astype(np.float32), device=a.device)
            loss = torch.nn.functional.mse_loss(v.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            steps += 1
            if steps % 200 == 0:
                print("step %d loss %.4f (%.0f s)" % (steps, float(loss), time.time() - t0), flush=True)
        res = evaluate(net, parts, a.eval_batch_size or a.batch_size, a.device)
        print("EPOCH %d held-out " % (ep + 1) + json.dumps(res), flush=True)
        keep_epoch(ep + 1, res)
        if criterion(res) <= best[0]:
            best = (criterion(res), copy.deepcopy(net.state_dict()), ep + 1, res)
    if a.epochs > 0:
        net.load_state_dict(best[1])
        res = best[3]
        print("kept epoch %d (--select %s = %.4f; overall MSE %.4f)"
              % (best[2], a.select, best[0], best[3]["mse"]), flush=True)
    else:
        res = base

    if a.no_export:
        return
    write(a.out, res, best[2])


if __name__ == "__main__":
    main()
