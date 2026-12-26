"""How well can heads on the FROZEN policy trunk estimate the opponent's unseen pool and hand, compared with the stateless
public-cards estimator that play uses today? (Design: docs/design_belief_2026-10-13.md, phase 1: teacher forcing.)

Each row is read exactly as recorded: its library zones 1 (their unseen pool) and 2 (their hand) hold the stateless
estimate play computed at that decision. The trunk of the playing net encodes the whole board around it; two heads read
the trunk output:

    pool_logits = pool_head(h)                      softmax over the format's vocabulary: their unseen cards
    hand_logits = pool_logits + hand_delta(h)       their hand is a subset of the unseen pool, so its distribution is
                                                    the pool's reweighted per card

The pool head is scored on the true unseen pool, the hand head on the UNKNOWN part of the true hand (the cards the seat
knows are added exactly, as play does). Both are reported as nats per card on held-out chunks (disjoint deals, pure
self-play: no replay siblings), next to the stateless estimate recorded in the same rows.

    python -m tools.belief_heads --corpus data/az/c_frf2eot8gvfit_c* --hold 2 --init checkpoints/frf2eot8g/gen050.pt \\
        --out checkpoints/belief/frf2eot8g_g050_tf.pt

PHASE 2 (--mode seq): the belief carries forward. Each (game, seat) is swept in decision order; row k reads the heads'
own belief from row k-1, first moved through the public FACTS since then by rule (rule_step: cards that became public
leave the pool and, when the hand shrank, the hand; cards the seat now knows leave the unknown hand; draws move the
library's mass into the hand; each part rescaled to the public counts), written into library zones 1 and 2 exactly as
play fills them (fill_weighted, the twin of ZoneEncode.fillWeighted). Row 0 of a sequence reads the recorded stateless
estimate. The heads train online on their own beliefs (--heads: the phase-1 checkpoint to start from); held-out chunks
are swept without updates and scored against the recorded stateless estimate on the same rows.
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from mtg_az import train_speed  # noqa: E402
from mtg_az.layout import LAYOUT_HASH  # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus  # noqa: E402
from mtg_az.rnad_feed import NetFeed, load_card_matrix  # noqa: E402
import tools.train_rnad as T  # noqa: E402
from tools.train_value import block_order  # noqa: E402
from tools.opp_pool_estimator import (batch_features, read_vocab, counts, nll_per_card, fill_weighted,  # noqa: E402
                                      global_rows, CUTOFF)

POOL_ZONE, HAND_ZONE = 1, 2
# The frozen trunk's forward over plain tensors (card-id zones, network.CardSlots), compiled by train_speed in main. The
# feed's gathers stay outside it: the feed differs per corpus, and compiling across it would recompile per corpus.
TRUNK = None


def trunk(net, feed, d):
    """The frozen trunk's output for a batch dict, through the compiled card-id path."""
    with torch.no_grad():
        return TRUNK(feed.zone_slots(d), d["scalars"], feed.lib_slots(d), feed.card_edges(d)).float()


def log(msg: str, fh=None) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


class BeliefHeads(nn.Module):
    """The belief update: log-probabilities = the PRIOR's (the belief the zones hold: last decision's belief moved
    through the public facts, or the stateless estimate at a sequence's first row) + a learned correction from the
    trunk output. Both corrections start at zero, so an untrained head reproduces the prior exactly and training can
    only add what the board and the opponent's play imply (a Bayes filter: rules predict, the net updates).

    *** THE CORRECTION IS FACTORED THROUGH THE CARDS' OWN FEATURES. *** delta_c = (U h) . (P e_c) + b_c, e_c the card's
    feature row (the card matrix), rank r. A full (hidden x V) matrix learns one weight per card and memorises the
    per-card noise of correlated rows; through card features a read ("held mana up and passed") is one direction that
    moves every card sharing the trait at once, and reaches rare cards."""

    def __init__(self, hidden: int, cards: torch.Tensor, rank: int = 64):
        super().__init__()
        V, D = cards.shape
        self.register_buffer("cards", cards.float())
        self.card_proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(), nn.Linear(128, rank))
        self.h_pool = nn.Linear(hidden, rank)
        self.h_hand = nn.Linear(hidden, rank)
        self.b_pool = nn.Parameter(torch.zeros(V))
        self.b_hand = nn.Parameter(torch.zeros(V))
        for m in (self.h_pool, self.h_hand):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor, prior_pool: torch.Tensor, prior_hand: torch.Tensor):
        """prior_* (B, V) expected copies (the hand's: its UNKNOWN part); returns (pool logits, hand logits)."""
        c = self.card_proj(self.cards)                                   # (V, rank)
        lp = torch.log(prior_pool + 1e-6) + self.h_pool(h) @ c.T + self.b_pool
        lh = torch.log(prior_hand + 1e-6) + self.h_hand(h) @ c.T + self.b_hand
        return lp, lh


def local_to_vocab(corpus_dir: Path, vidx: dict) -> np.ndarray:
    """The corpus's local card id -> vocabulary id (-1 = none), as batch_features maps it."""
    loc2v = {}
    for line in open(corpus_dir / "card_table.txt", encoding="utf-8"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) >= 3 and f[2]:
            loc2v[int(f[0])] = vidx.get(f[2].strip().strip('"').lower(), -1)
    lut = np.full(max(loc2v) + 2, -1, np.int64)
    for k, v in loc2v.items():
        lut[k] = v
    lut[0] = -1
    return lut


def recorded_expected(d: dict, zone: int, L: int, lut: torch.Tensor, V: int) -> torch.Tensor:
    """(B, V) expected copies the RECORDED library zone holds: each card slot 1 + h, and a tail slot (the zone's last
    slot when the row has a tail) its mass spread over its cards by their probabilities -- ZoneEncode.fillWeighted read
    back."""
    B = d["lib_card"].shape[0]
    ids = d["lib_card"][:, zone * L:(zone + 1) * L]
    w = 1.0 + d["lib_h"][:, zone * L:(zone + 1) * L]
    key = "lib_tail" if zone == POOL_ZONE else "hand_tail"
    out = torch.zeros(B, V + 1, device=ids.device)
    v = lut[ids.clamp(min=0, max=len(lut) - 1)]
    real = (ids > 0) & (v >= 0)
    has_tail = torch.zeros(B, dtype=torch.bool, device=ids.device)
    if key + "_idx" in d:
        ti, tp = d[key + "_idx"], d[key + "_p"]
        has_tail = ti[:, 0] >= 0
        mass = w[:, L - 1]                                     # the tail slot's weight is the tail's total mass
        tv = lut[ti.clamp(min=0, max=len(lut) - 1)]
        tok = (ti >= 0) & (tv >= 0) & has_tail.unsqueeze(1)
        out.scatter_add_(1, torch.where(tok, tv, V), torch.where(tok, tp * mass.unsqueeze(1), 0.0))
        real[:, L - 1] &= ~has_tail                            # the tail slot is not one card
    out.scatter_add_(1, torch.where(real, v, V), torch.where(real, w, 0.0))
    return out[:, :V]


MAX_LIB = 60
PROGRESS_EVERY = 200


def unseen_count(lib: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
    """Their hidden cards, from public counts both seats can read exactly: library plus hand, at most a zone's 60."""
    return (lib + hs).clamp(max=MAX_LIB)


def cut(e: torch.Tensor) -> torch.Tensor:
    """Expected copies below CUTOFF dropped, as OppNetEstimate.expected drops them before a zone is filled."""
    return torch.where(e < CUTOFF, torch.zeros_like(e), e)


def rule_step(e_pool, q_hand, seen_prev, seen_now, known_prev, known_now, hs_prev, hs_now, lib_prev, lib_now, u_now):
    """The belief from the previous decision moved through the public facts since then, by rule (no learning).

    e_pool (B, V) expected unseen copies; q_hand (B, V) the distribution of the UNKNOWN part of their hand; seen_* (B, V)
    their public card counts; known_* (B, V) cards of their hand this seat knows; hs_* (B,) hand sizes; lib_* (B,)
    library sizes; u_now (B,) their hidden-card count now (library + hand, at most a zone's 60: unseen_count). Float64
    throughout, as the Java twin (Belief.ruleStep). Returns (expected unseen copies now, expected copies of the unknown
    hand now).
    """
    new_public = (seen_now - seen_prev).clamp(min=0)
    e_hand = q_hand * (hs_prev - known_prev.sum(1)).clamp(min=0).unsqueeze(1)
    draws = (lib_prev - lib_now).clamp(min=0)
    from_hand = (hs_prev + draws - hs_now).clamp(min=0)
    # cards that became public came out of the unseen pool; out of the hand too when the hand gave cards up
    pool = (e_pool - new_public).clamp(min=0)
    take = torch.minimum(new_public, e_hand) * (from_hand > 0).unsqueeze(1)
    hand = (e_hand - take).clamp(min=0)
    # cards the seat now KNOWS are exact: they leave the unknown part
    hand = (hand - (known_now - known_prev).clamp(min=0)).clamp(min=0)
    # each draw moves one card of library-shaped mass (pool minus hand) into the hand
    libd = (pool - hand - known_now).clamp(min=0)
    libd = libd / libd.sum(1, keepdim=True).clamp(min=1e-9)
    hand = hand + libd * draws.unsqueeze(1)
    n_unk = (hs_now - known_now.sum(1)).clamp(min=0)
    pool = pool / pool.sum(1, keepdim=True).clamp(min=1e-9) * u_now.unsqueeze(1)
    hand = hand / hand.sum(1, keepdim=True).clamp(min=1e-9) * n_unk.unsqueeze(1)
    return pool, hand


def zones_from(e: torch.Tensor, gidx: np.ndarray):
    """(B, V) expected copies -> fill_weighted's (rows (B, 60) global, h (B, 60), tails) exactly as play fills a zone:
    sorted heaviest first, ties by vocabulary order (stable sort), fp16 through the corpus."""
    ev = e.double().cpu().numpy()
    order = np.argsort(-ev, axis=1, kind="stable")
    vals = np.take_along_axis(ev, order, axis=1)
    d = (vals > 0).sum(1)
    return fill_weighted(order, vals, d, gidx)


def override_zone(dd: dict, zone: int, L: int, rows: np.ndarray, h: np.ndarray, tails, g2l: torch.Tensor, dev) -> None:
    """Write one library zone of the batch dict (lib_card local ids, lib_h, and its tail) from fill_weighted output."""
    B = rows.shape[0]
    r = torch.from_numpy(rows).to(dev)
    loc = torch.where(r >= 0, g2l[r.clamp(min=0)], torch.zeros_like(r))
    dd["lib_card"] = dd["lib_card"].clone()
    dd["lib_h"] = dd["lib_h"].clone()
    dd["lib_card"][:, zone * L:(zone + 1) * L] = loc
    dd["lib_h"][:, zone * L:(zone + 1) * L] = torch.from_numpy(h).to(dev)
    key = "lib_tail" if zone == POOL_ZONE else "hand_tail"
    if tails is None:
        ti = torch.full((B, 1), -1, dtype=torch.long, device=dev)
        tp = torch.zeros((B, 1), device=dev)
    else:
        tr, tg, tpv, cnt = tails
        T = int(cnt.max())
        ti = torch.full((B, T), -1, dtype=torch.long, device=dev)
        tp = torch.zeros((B, T), device=dev)
        rr = torch.from_numpy(np.repeat(tr, cnt)).to(dev)
        cc = torch.from_numpy(np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)).to(dev)
        ti[rr, cc] = g2l[torch.from_numpy(tg).to(dev)]
        tp[rr, cc] = torch.from_numpy(tpv).to(dev)
    dd[key + "_idx"], dd[key + "_p"] = ti, tp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--hold", type=int, default=2, help="the LAST n chunks are held out (disjoint deals)")
    ap.add_argument("--init", type=Path, required=True, help="the playing net whose trunk is frozen")
    ap.add_argument("--vocab", type=Path, default=ROOT / "data/constructed/std_frf_2015/opp_prior.tsv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--eval-rows", type=int, default=200_000, help="held-out rows scored per held-out chunk")
    ap.add_argument("--eval-every", type=int, default=6, help="score the held-out chunks every N training chunks")
    ap.add_argument("--max-train-chunks", type=int, default=0, help="0 = all; a smaller number for a timing run")
    ap.add_argument("--mode", choices=("tf", "seq", "export", "parity", "backfill", "cards"), default="tf",
                    help="tf: rows as recorded (phase 1); seq: the belief carries forward (phase 2); export: --heads to "
                         "the Java file --out (Belief, -Daz.belief); parity: --corpus recorded by Java with "
                         "-Daz.belief, its zones compared with the ones this sweep computes; backfill: write each "
                         "row's carried-forward belief zones into --corpus as the estimate_hand view's columns; "
                         "cards: per card and card type, where the hand head beats or loses to the prior (held out)")
    ap.add_argument("--heads", type=Path, default=None, help="seq: the heads to start from (a phase-1 checkpoint)")
    train_speed.add_args(ap)
    a = ap.parse_args()
    if a.mode == "export":
        export(a)
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fh = open(str(a.out) + ".log", "a", encoding="utf-8")
    dirs = sorted({Path(d) for g in a.corpus for d in glob.glob(g) if (Path(d) / "rows.json").exists()})
    train_dirs, hold_dirs = dirs[:-a.hold], dirs[-a.hold:]
    if a.max_train_chunks:
        train_dirs = train_dirs[:a.max_train_chunks]
    vocab = read_vocab(a.vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    V = len(vocab)
    log(f"{len(train_dirs)} train chunks, {len(hold_dirs)} held-out chunks, vocabulary {V}, trunk {a.init}", fh)

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    c0 = RnadCorpus(dirs[0], expect_layout_hash=LAYOUT_HASH, opp_view="recorded")
    feed0 = NetFeed(torch, dev, c0, ROOT / "data/az/card_matrix.bin")
    net = T.build_net(c0, feed0, dev, ck.get("trunk_depth", 3), ck.get("hidden_dim", 1024))
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    global TRUNK
    TRUNK = train_speed.compiled(lambda z_, s_, l_, e_: net.encode_state(z_, s_, lib_zones=l_, card_edges=e_),
                                 enabled=a.compile, name="frozen trunk forward")
    gidx_v = global_rows(vocab, ROOT / "data" / "card_index.txt")
    mat, _ = load_card_matrix(ROOT / "data/az/card_matrix.bin")
    heads = BeliefHeads(net.hidden_dim, torch.from_numpy(np.asarray(mat)[gidx_v])).to(dev)
    opt = torch.optim.AdamW(heads.parameters(), lr=a.lr, weight_decay=1e-4)
    L = int(c0.fmt["max_lib_cards"])

    def chunk(d: Path):
        corpus = RnadCorpus(d, expect_layout_hash=LAYOUT_HASH, opp_view="recorded")
        feed = NetFeed(torch, dev, corpus, ROOT / "data/az/card_matrix.bin")
        f = batch_features(str(d), vidx, last_only=False)
        lab = dict(unseen=torch.from_numpy(f["unseen"].astype(np.int64)).to(dev),
                   hand=torch.from_numpy(f["hand"].astype(np.int64)).to(dev),
                   known=torch.from_numpy(f["known"].astype(np.int64)).to(dev))
        lut = torch.from_numpy(local_to_vocab(d, vidx)).to(dev)
        return corpus, feed, lab, lut

    def priors(d, lut, kn):
        """The recorded zones as the prior: zone 1's expected unseen copies, zone 2's minus the known cards."""
        return (recorded_expected(d, POOL_ZONE, L, lut, V),
                (recorded_expected(d, HAND_ZONE, L, lut, V) - kn).clamp(min=0))

    def step_tensors(feed, d, lab, rows):
        h = trunk(net, feed, d)
        r = torch.as_tensor(rows, device=dev)
        y_pool = counts(lab["unseen"][r], V)
        kn = counts(lab["known"][r], V)
        y_hand_all = counts(lab["hand"][r], V)
        y_hand = (y_hand_all - kn).clamp(min=0)            # the unknown part: what the hand head estimates
        return h, y_pool, y_hand, y_hand_all, kn

    def score(dirs_, tag):
        heads.eval()
        tot = dict(pool=0.0, hand=0.0, rec_pool=0.0, rec_hand=0.0)
        n = 0
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for d in dirs_:
                corpus, feed, lab, lut = chunk(d)
                N = len(corpus.game)
                rows = np.sort(rng.choice(N, size=min(a.eval_rows, N), replace=False))
                for b in corpus.iter_batches(rows, a.batch, shuffle=False):
                    dd = b.to_torch(torch, dev)
                    h, y_pool, y_hand, y_all, kn = step_tensors(feed, dd, lab, b.row)
                    lp, lh = heads(h, *priors(dd, lut, kn))
                    tot["pool"] += float(nll_per_card(torch.log_softmax(lp, 1), y_pool).sum())
                    # the full hand: known cards exact, the head's distribution times the unknown count
                    n_unk = y_hand.sum(1, keepdim=True)
                    e_hand = kn + torch.softmax(lh, 1) * n_unk
                    tot["hand"] += float(nll_per_card(torch.log(e_hand / e_hand.sum(1, keepdim=True).clamp(min=1e-9)
                                                                  + 1e-6), y_all).sum())
                    rp = recorded_expected(dd, POOL_ZONE, L, lut, V) + 1e-6
                    rh = recorded_expected(dd, HAND_ZONE, L, lut, V) + 1e-6
                    tot["rec_pool"] += float(nll_per_card(torch.log(rp / rp.sum(1, keepdim=True)), y_pool).sum())
                    tot["rec_hand"] += float(nll_per_card(torch.log(rh / rh.sum(1, keepdim=True)), y_all).sum())
                    n += len(b.row)
        heads.train()
        log(f"{tag}: {n:,} held-out rows | POOL heads {tot['pool'] / n:.4f} vs recorded stateless "
            f"{tot['rec_pool'] / n:.4f} nats/card | HAND heads {tot['hand'] / n:.4f} vs recorded stateless "
            f"{tot['rec_hand'] / n:.4f}", fh)

    if a.mode == "backfill":
        if a.heads is None:
            raise SystemExit("--mode backfill needs --heads (the checkpoint the Java export came from)")
        heads.load_state_dict(torch.load(a.heads, map_location="cpu", weights_only=False)["heads"])
        heads.eval()
        a._backfill = True
        sweep_all(a, net, heads, None, [], dirs, vidx, V, L, dev, fh, chunk)
        return
    if a.mode == "parity":
        if a.heads is None:
            raise SystemExit("--mode parity needs --heads (the checkpoint the Java export came from)")
        heads.load_state_dict(torch.load(a.heads, map_location="cpu", weights_only=False)["heads"])
        heads.eval()
        parity_all(a, net, heads, dirs, vidx, V, L, dev, fh, chunk)
        return
    if a.mode == "seq":
        if a.heads is None:
            raise SystemExit("--mode seq needs --heads (a phase-1 checkpoint)")
        heads.load_state_dict(torch.load(a.heads, map_location="cpu", weights_only=False)["heads"])
        sweep_all(a, net, heads, opt, train_dirs, hold_dirs, vidx, V, L, dev, fh, chunk)
        return
    def per_card(dirs_):
        """Held-out rows, teacher-forced: per vocabulary card, the copies truly in their unknown hand and the summed
        log-probability the prior and the heads gave them; the gain is the heads' extra nats per true copy."""
        import json as _json
        n_true = torch.zeros(V, device=dev, dtype=torch.float64)
        lp_prior = torch.zeros(V, device=dev, dtype=torch.float64)
        lp_head = torch.zeros(V, device=dev, dtype=torch.float64)
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for d in dirs_:
                corpus, feed, lab, lut = chunk(d)
                N = len(corpus.game)
                rows = np.sort(rng.choice(N, size=min(a.eval_rows, N), replace=False))
                for b in corpus.iter_batches(rows, a.batch, shuffle=False):
                    dd = b.to_torch(torch, dev)
                    h, _, y_hand, _, kn = step_tensors(feed, dd, lab, b.row)
                    pp, ph = priors(dd, lut, kn)
                    _, lh = heads(h, pp, ph)
                    lq_head = torch.log_softmax(lh.double(), 1)
                    q_prior = (ph.double() + 1e-6)
                    lq_prior = torch.log(q_prior / q_prior.sum(1, keepdim=True))
                    y = y_hand.double()
                    n_true += y.sum(0)
                    lp_prior += (y * lq_prior).sum(0)
                    lp_head += (y * lq_head).sum(0)
        cat = _json.load(open(ROOT / "data/catalog.json", encoding="utf-8"))
        seg = {}
        for it in (cat if isinstance(cat, list) else []):
            if isinstance(it, dict) and "segment" in it and "name" in it:
                seg[it["name"].strip('"').lower()] = it["segment"]

        def kind(name):
            t = (seg.get(name, "").split("|") + ["", ""])[1].lower()
            for k_ in ("land", "planeswalker", "creature", "instant", "sorcery", "enchantment", "artifact"):
                if k_ in t:
                    return k_
            return "other"
        nt, lpp, lph = n_true.cpu().numpy(), lp_prior.cpu().numpy(), lp_head.cpu().numpy()
        gain = (lph - lpp) / np.maximum(nt, 1)                        # nats per true copy the heads add
        tot = float(nt.sum())
        log(f"PER CARD (held-out, {int(tot):,} true unknown-hand copies): overall gain "
            f"{(lph.sum() - lpp.sum()) / tot:+.4f} nats per copy", fh)
        groups = {}
        for v in range(V):
            k_ = kind(vocab[v])
            g_ = groups.setdefault(k_, [0.0, 0.0])
            g_[0] += nt[v]; g_[1] += lph[v] - lpp[v]
        for k_, (c_, s_) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
            log(f"  by type {k_:<13} {int(c_):>9,} copies  gain {s_ / max(c_, 1):+.4f} nats/copy  "
                f"(share of total gain {100 * s_ / max(lph.sum() - lpp.sum(), 1e-9):5.1f}%)", fh)
        ok = np.flatnonzero(nt >= 2000)
        for title, idx in (("BEST", ok[np.argsort(-gain[ok])][:15]), ("WORST", ok[np.argsort(gain[ok])][:10])):
            log(f"  {title} cards (>= 2,000 true copies):", fh)
            for v in idx:
                log(f"    {vocab[v]:<32} {kind(vocab[v]):<12} {int(nt[v]):>8,} copies  gain {gain[v]:+.4f}", fh)

    if a.mode == "cards":
        heads.load_state_dict(torch.load(a.heads, map_location="cpu", weights_only=False)["heads"])
        heads.eval()
        per_card(hold_dirs)
        return
    score(hold_dirs, "before training")
    rng = np.random.default_rng(1)
    for ep in range(a.epochs):
        for ci, d in enumerate(train_dirs):
            t0 = time.time()
            corpus, feed, lab, lut = chunk(d)
            N = len(corpus.game)
            run, k = 0.0, 0
            # contiguous 64-row blocks in random order, as train_value reads: a row-level shuffle of a memory-mapped
            # corpus is a random disk read per row
            for b in corpus.iter_batches(block_order(np.arange(N), 64, 1, rng), a.batch, shuffle=False):
                dd = b.to_torch(torch, dev)
                h, y_pool, y_hand, _, kn = step_tensors(feed, dd, lab, b.row)
                lp, lh = heads(h, *priors(dd, lut, kn))
                loss = nll_per_card(torch.log_softmax(lp, 1), y_pool).mean() + \
                    nll_per_card(torch.log_softmax(lh, 1), y_hand).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                run += float(loss); k += 1
                if k % PROGRESS_EVERY == 0:
                    log(f"  epoch {ep} chunk {ci}: {k * a.batch:,}/{N:,} rows, loss {run / k:.4f}, "
                        f"{k * a.batch / (time.time() - t0):,.0f} rows/s", fh)
            log(f"epoch {ep} chunk {ci} ({d.name}): {N:,} rows, train loss (pool + hand) {run / max(k, 1):.4f}, "
                f"{N / (time.time() - t0):,.0f} rows/s", fh)
            torch.save({"heads": heads.state_dict(), "V": V, "vocab": vocab, "hidden": net.hidden_dim,
                        "trunk": str(a.init), "chunks_done": ci + 1, "epoch": ep}, a.out)
            if a.eval_every and (ci + 1) % a.eval_every == 0 and ci + 1 < len(train_dirs):
                score(hold_dirs, f"epoch {ep} after {ci + 1} chunks")
        score(hold_dirs, f"after epoch {ep}")
    log(f"wrote {a.out}", fh)


def export(a) -> None:
    """The heads for Java (Belief): little-endian, magic BELIEF1\0, then V, H, R; the vocabulary; then as float32 the card
    vectors C (V, R) = card_proj(cards) computed once here, the pool and hand projections Wp (R, H), bp (R), Wh (R, H),
    bh (R), and the per-card biases b_pool (V), b_hand (V). Java computes logit_v = log(prior_v + 1e-6) + (W h + b) . C_v
    + b_v, the forward of BeliefHeads."""
    import struct
    ck = torch.load(a.heads, map_location="cpu", weights_only=False)
    vocab = read_vocab(a.vocab)
    sd = ck["heads"]
    cards = sd["cards"]
    V, D = cards.shape
    hidden = int(ck["hidden"])
    heads = BeliefHeads(hidden, cards)
    heads.load_state_dict(sd)
    heads.eval()
    with torch.no_grad():
        C = heads.card_proj(heads.cards).float().contiguous()
    R = C.shape[1]
    assert V == len(vocab), (V, len(vocab))
    with open(a.out, "wb") as f:
        f.write(b"BELIEF1\0")
        f.write(struct.pack("<iii", V, hidden, R))
        for n in vocab:
            b = n.encode("utf-8")
            f.write(struct.pack("<i", len(b)) + b)
        for t in (C, heads.h_pool.weight, heads.h_pool.bias, heads.h_hand.weight, heads.h_hand.bias,
                  heads.b_pool, heads.b_hand):
            f.write(t.detach().float().contiguous().numpy().astype("<f4").tobytes())
    print("wrote %s: V %d, hidden %d, rank %d" % (a.out, V, hidden, R), flush=True)


def capture_init(cap: dict, n: int, L: int) -> None:
    """Preallocated per-row zone arrays (GLOBAL rows, -1 pad; h), and tails only for the rows that have one."""
    if cap.get("n") == n:
        return
    cap.update(n=n, pool_g=np.full((n, L), -1, np.int64), pool_h=np.zeros((n, L), np.float32),
               hand_g=np.full((n, L), -1, np.int64), hand_h=np.zeros((n, L), np.float32), pool_t={}, hand_t={})


def capture_belief(cap: dict, rws: np.ndarray, zone: int, zr: np.ndarray, zh: np.ndarray, zt) -> None:
    """Keep a belief zone (fill_weighted output: GLOBAL rows) for these rows."""
    key = "pool" if zone == POOL_ZONE else "hand"
    cap[key + "_g"][rws] = zr
    cap[key + "_h"][rws] = zh
    if zt is not None:
        tr, tg, tpv, cnt = zt
        ends = np.cumsum(cnt)
        for r_, e_, c_ in zip(tr.tolist(), ends.tolist(), cnt.tolist()):
            cap[key + "_t"][int(rws[r_])] = (tg[e_ - c_:e_].copy(), tpv[e_ - c_:e_].copy())


def capture_recorded(cap: dict, rws: np.ndarray, rec: dict, L: int, feed, base: int) -> None:
    """Keep a sequence's first row's RECORDED zones (the stateless estimate play used), as global rows too."""
    l2g = feed.local_to_global[:base]
    for zone, key, tkey in ((POOL_ZONE, "pool", "lib_tail"), (HAND_ZONE, "hand", "hand_tail")):
        rc = rec["lib_card"][:, zone * L:(zone + 1) * L]
        cap[key + "_g"][rws] = torch.where(rc > 0, l2g[rc.clamp(min=0, max=base - 1)],
                                           torch.full_like(rc, -1)).cpu().numpy()
        cap[key + "_h"][rws] = rec["lib_h"][:, zone * L:(zone + 1) * L].cpu().numpy()
        ti = rec.get(tkey + "_idx")
        if ti is not None:
            tig = torch.where(ti >= 0, l2g[ti.clamp(min=0, max=base - 1)], torch.full_like(ti, -1)).cpu().numpy()
            tpn = rec[tkey + "_p"].cpu().numpy()
            for i_ in np.flatnonzero(tig[:, 0] >= 0).tolist():
                m = tig[i_] >= 0
                cap[key + "_t"][int(rws[i_])] = (tig[i_][m].copy(), tpn[i_][m].copy())


def write_belief_columns(d: Path, cap: dict, gidx: np.ndarray, vocab: list, a, L: int) -> None:
    """The estimate_hand view's columns from the captured zones, in the layout tools/opp_pool_estimator.py's backfills
    write: card_table_est.txt (the recorded table, every vocabulary card it lacks appended), lib3_card_est (my library as
    recorded, their pool and hand from the belief, the recorded zones after them), lib3_w_est_* (both zones' weights per
    row, the pool's first), lib_tail_est_* and hand_tail_est_*, and the two meta files the reader checks."""
    import json
    n = cap["n"]
    tab = (d / "card_table.txt").read_text(encoding="utf-8").splitlines()
    g2l, top = {}, 0
    for line in tab:
        if not line.startswith("#"):
            f_ = line.split("\t")
            top = max(top, int(f_[0]))
            if f_[2]:
                g2l.setdefault(int(f_[1]), int(f_[0]))
    added = []
    for v_, g in enumerate(gidx):
        if int(g) not in g2l:
            top += 1
            g2l[int(g)] = top
            added.append(f"{top}\t{g}\t{vocab[v_]}")
    lut = np.zeros(max(int(gidx.max()), max(g2l)) + 1, np.int64)
    for g, l_ in g2l.items():
        lut[g] = l_
    nz = int(json.loads((d / "format.json").read_text()).get("num_lib_zones", 3))
    rec_lib = np.load(d / "lib_card.npy", mmap_mode="r").reshape(n, nz * L)
    loc = lambda g: np.where(g >= 0, lut[np.clip(g, 0, None)], 0)
    pool_z, hand_z = loc(cap["pool_g"]), loc(cap["hand_g"])
    # both zones' weights per row, the pool's first: row-major nonzero over [pool | hand] keeps that order
    hh = np.concatenate([cap["pool_h"], cap["hand_h"]], 1)
    nzr, nzc = np.nonzero(hh)
    w_idx = (L + nzc).astype(np.int16)                         # pool slot j -> L + j, hand slot j -> 2L + j
    w_val = hh[nzr, nzc].astype(np.float16)
    w_nnz = np.bincount(nzr, minlength=n).astype(np.int32)

    def tails(t: dict):
        rows = sorted(t)
        nnz = np.zeros(n, np.int32)
        idx, p_ = [], []
        for r_ in rows:
            nnz[r_] = len(t[r_][0])
            idx.append(lut[t[r_][0]].astype(np.int16))
            p_.append(t[r_][1].astype(np.float16))
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        return cat(idx, np.int16), cat(p_, np.float16), nnz

    pt_idx, pt_p, pt_nnz = tails(cap["pool_t"])
    ht_idx, ht_p, ht_nnz = tails(cap["hand_t"])
    extra = np.asarray(rec_lib[:, 3 * L:]) if nz > 3 else np.zeros((n, 0), np.int16)
    lib3 = np.concatenate([np.asarray(rec_lib[:, :L]), pool_z, hand_z, extra], 1)
    np.save(d / "lib3_card_est.npy", lib3.reshape(-1).astype(np.int16))
    np.save(d / "lib3_w_est_idx.npy", w_idx)
    np.save(d / "lib3_w_est_val.npy", w_val)
    np.save(d / "lib3_w_est_nnz.npy", w_nnz)
    np.save(d / "lib_tail_est_idx.npy", pt_idx)
    np.save(d / "lib_tail_est_p.npy", pt_p)
    np.save(d / "lib_tail_est_nnz.npy", pt_nnz)
    np.save(d / "hand_tail_est_idx.npy", ht_idx)
    np.save(d / "hand_tail_est_p.npy", ht_p)
    np.save(d / "hand_tail_est_nnz.npy", ht_nnz)
    with open(d / "card_table_est.txt", "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(tab + added) + "\n")
    meta = {"belief_heads": str(a.heads), "trunk": str(a.init), "cutoff": CUTOFF, "rows": n,
            "added_cards": len(added), "vocab": str(a.vocab), "tail_rows_pool": len(cap["pool_t"]),
            "tail_rows_hand": len(cap["hand_t"]),
            "note": "carried-forward belief zones (tools/belief_heads.py backfill); a sequence's first row keeps the "
                    "recorded stateless zones"}
    json.dump({**meta, "columns": ["lib_tail_est_*", "card_table_est.txt"]}, open(d / "est_meta.json", "w"), indent=1)
    json.dump({**meta, "columns": ["lib3_card_est", "lib3_w_est_*", "hand_tail_est_*"]},
              open(d / "hand_est_meta.json", "w"), indent=1)


def compare_zone(par: dict, rec: dict, zone: int, L: int, zr: np.ndarray, zh: np.ndarray, zt, feed, base: int, dev):
    """Count where the zone Java recorded differs from the zone this sweep computed for the same rows: the cards in its
    slots (as global rows), their weights h, and the tail (cards and probabilities)."""
    l2g = feed.local_to_global[:base]
    rc = rec["lib_card"][:, zone * L:(zone + 1) * L]
    rg = torch.where(rc > 0, l2g[rc.clamp(min=0, max=base - 1)], torch.full_like(rc, -1)).cpu().numpy()
    rh = rec["lib_h"][:, zone * L:(zone + 1) * L].cpu().numpy()
    B = rg.shape[0]
    cd = (rg != zr)
    hd = np.abs(rh - zh)
    par["slots"] += int(B * L)
    par["card_diff"] += int(cd.sum())
    par["h_diff"] += int((hd > 0).sum())
    par["h_maxdiff"] = max(par["h_maxdiff"], float(hd.max()) if hd.size else 0.0)
    key = "lib_tail" if zone == POOL_ZONE else "hand_tail"
    ti = rec.get(key + "_idx")
    rec_tail = {}
    if ti is not None:
        tp = rec[key + "_p"]
        tig = torch.where(ti >= 0, l2g[ti.clamp(min=0, max=base - 1)], torch.full_like(ti, -1)).cpu().numpy()
        tpn = tp.cpu().numpy()
        for r_ in np.flatnonzero(tig[:, 0] >= 0):
            m = tig[r_] >= 0
            rec_tail[int(r_)] = (tuple(tig[r_][m].tolist()), tuple(np.round(tpn[r_][m], 6).tolist()))
    comp_tail = {}
    if zt is not None:
        tr, tg, tpv, cnt = zt
        off = 0
        for r_, c_ in zip(tr.tolist(), cnt.tolist()):
            comp_tail[int(r_)] = (tuple(tg[off:off + c_].tolist()), tuple(np.round(tpv[off:off + c_], 6).tolist()))
            off += c_
    tail_bad = set()
    for r_ in set(rec_tail) | set(comp_tail):
        par["tail_rows"] += 1
        if rec_tail.get(r_) != comp_tail.get(r_):
            par["tail_diff"] += 1
            tail_bad.add(r_)
    exact = ~(cd.any(1) | (hd > 0).any(1))
    for r_ in tail_bad:
        exact[r_] = False
    if zone == POOL_ZONE:
        par["rows"] += B
        par["_pool_exact"] = exact
    else:
        par["rows_exact"] += int((exact & par.pop("_pool_exact")).sum())


def parity_all(a, net, heads, dirs, vidx, V, L, dev, fh, chunk) -> None:
    """Sweep a corpus Java recorded with -Daz.belief and compare its carried-forward zones with this sweep's."""
    a._parity = True
    sweep_all(a, net, heads, None, [], dirs, vidx, V, L, dev, fh, chunk)


def sweep_all(a, net, heads, opt, train_dirs, hold_dirs, vidx, V, L, dev, fh, chunk) -> None:
    """Phase 2: sweep every (game, seat) in decision order with the belief carried forward."""
    gidx = global_rows(read_vocab(a.vocab), ROOT / "data" / "card_index.txt")

    def sweep(d: Path, train: bool, parity: dict | None = None, capture: dict | None = None):
        corpus, feed, lab, lut = chunk(d)
        # the vocabulary's cards appended to this chunk's local table, so a belief can name any of them
        base = len(feed.local_to_global)
        feed.local_to_global = torch.cat([feed.local_to_global, torch.from_numpy(gidx).to(dev)])
        feed.__dict__.pop("_card_rows", None)
        g2l = torch.zeros(int(gidx.max()) + 1, dtype=torch.long, device=dev)
        g2l[torch.from_numpy(gidx).to(dev)] = base + torch.arange(len(gidx), device=dev)
        lut2 = torch.full((base + len(gidx),), -1, dtype=torch.long, device=dev)
        lut2[:base] = lut[:base] if len(lut) >= base else torch.cat(
            [lut, torch.full((base - len(lut),), -1, dtype=torch.long, device=dev)])
        lut2[base:] = torch.arange(len(gidx), device=dev)
        f = batch_features(str(d), vidx, last_only=False)
        N = len(corpus.game)
        game = np.asarray(corpus.game).astype(np.int64)
        seat = np.asarray(f["seat"]).astype(np.int64)
        seq_key = game * 2 + seat
        order = np.argsort(seq_key, kind="stable")                  # rows grouped by (game, seat), decision order kept
        first = np.r_[True, seq_key[order][1:] != seq_key[order][:-1]]
        seq_id = np.cumsum(first) - 1
        pos = np.arange(N) - np.flatnonzero(first)[seq_id]
        row_pos = np.empty(N, np.int64); row_pos[order] = pos
        row_seq = np.empty(N, np.int64); row_seq[order] = seq_id
        n_seq = int(seq_id.max()) + 1
        prev_row = np.full(N, -1, np.int64)
        prev_row[order[1:]] = np.where(first[1:], -1, order[:-1])
        lib_slot = corpus.fmt["scalars"].index("opp_library_size")
        sidx = np.asarray(np.load(d / "scalars_idx.npy", mmap_mode="r")).astype(np.int64)
        sval = np.asarray(np.load(d / "scalars_val.npy", mmap_mode="r")).astype(np.float32)
        srow = np.repeat(np.arange(N), np.asarray(np.load(d / "scalars_nnz.npy", mmap_mode="r")).astype(np.int64))
        libsz = np.zeros(N, np.float32)
        m = sidx == lib_slot
        libsz[srow[m]] = np.rint(sval[m] * 60)                        # libraries are encoded over 60
        hs = np.rint(np.asarray(f["scal"])[:, 3] * 10).astype(np.float32)   # opp_hand_size, encoded over 10
        seen_ids = torch.from_numpy(np.asarray(f["seen"]).astype(np.int64)).to(dev)
        libsz_t = torch.from_numpy(libsz).to(dev).double()
        hs_t = torch.from_numpy(hs).to(dev).double()
        u_t = unseen_count(libsz_t, hs_t)
        if capture is not None:
            capture_init(capture, N, L)
        st_pool = torch.zeros(n_seq, V, device=dev, dtype=torch.float64)   # each sequence's last belief
        st_hand = torch.zeros(n_seq, V, device=dev, dtype=torch.float64)
        tot = dict(pool=0.0, hand=0.0, rec_pool=0.0, rec_hand=0.0)
        n_rows, run, k_, done = 0, 0.0, 0, 0
        t0 = time.time()
        for step in range(int(row_pos.max()) + 1):
            rows_k = np.flatnonzero(row_pos == step)
            for b in corpus.iter_batches(rows_k, a.batch, shuffle=False):
                rws = np.asarray(b.row)
                dd = b.to_torch(torch, dev)
                rec = dict(dd)                                        # the recorded zones, for the stateless score
                r = torch.from_numpy(rws).to(dev)
                sq = torch.from_numpy(row_seq[rws]).to(dev)
                y_pool = counts(lab["unseen"][r], V)
                kn = counts(lab["known"][r], V)
                y_all = counts(lab["hand"][r], V)
                y_hand = (y_all - kn).clamp(min=0)
                p_pool = recorded_expected(dd, POOL_ZONE, L, lut, V)
                p_hand = (recorded_expected(dd, HAND_ZONE, L, lut, V) - kn).clamp(min=0)
                if step > 0:
                    pr = torch.from_numpy(prev_row[rws]).to(dev)
                    e_pool, e_hand = rule_step(
                        st_pool[sq], st_hand[sq], counts(seen_ids[pr], V).double(), counts(seen_ids[r], V).double(),
                        counts(lab["known"][pr], V).double(), kn.double(), hs_t[pr], hs_t[r], libsz_t[pr], libsz_t[r],
                        u_t[r])
                    for zone, e in ((POOL_ZONE, cut(e_pool)), (HAND_ZONE, cut(e_hand) + kn.double())):
                        zr, zh, zt = zones_from(e, gidx)
                        if parity is not None:
                            compare_zone(parity, rec, zone, L, zr, zh, zt, feed, base, dev)
                            # the size of the disagreement: Java's recorded zone and this sweep's, both read back
                            jz = recorded_expected(rec, zone, L, lut, V).double()
                            tmp = {"lib_card": dd["lib_card"], "lib_h": dd["lib_h"]}
                            ov = dict(dd)
                            override_zone(ov, zone, L, zr, zh, zt, g2l, dev)
                            pz = recorded_expected(ov, zone, L, lut2, V).double()
                            k_ = "l1_" + ("pool" if zone == POOL_ZONE else "hand")
                            parity[k_] = parity.get(k_, 0.0) + float((jz - pz).abs().sum())
                            parity[k_ + "_mass"] = parity.get(k_ + "_mass", 0.0) + float(pz.sum())
                        if capture is not None:
                            capture_belief(capture, rws, zone, zr, zh, zt)
                        override_zone(dd, zone, L, zr, zh, zt, g2l, dev)
                elif capture is not None:
                    capture_recorded(capture, rws, rec, L, feed, base)
                    # the prior the heads correct is what the trunk sees: the filled zones read back (fp16 weights)
                    p_pool = recorded_expected(dd, POOL_ZONE, L, lut2, V)
                    p_hand = (recorded_expected(dd, HAND_ZONE, L, lut2, V) - kn).clamp(min=0)
                h = trunk(net, feed, dd)
                lp, lh = heads(h, p_pool, p_hand)
                if train:
                    loss = nll_per_card(torch.log_softmax(lp, 1), y_pool).mean() + \
                        nll_per_card(torch.log_softmax(lh, 1), y_hand).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    run += float(loss); k_ += 1
                with torch.no_grad():
                    pool_p = torch.softmax(lp.double(), 1)
                    hand_q = torch.softmax(lh.double(), 1)
                    st_pool[sq] = pool_p * u_t[r].unsqueeze(1)
                    st_hand[sq] = hand_q
                    if not train:
                        tot["pool"] += float(nll_per_card(torch.log(pool_p + 1e-12), y_pool).sum())
                        e_full = kn + hand_q * y_hand.sum(1, keepdim=True)
                        tot["hand"] += float(nll_per_card(torch.log(e_full / e_full.sum(1, keepdim=True).clamp(min=1e-9)
                                                                      + 1e-6), y_all).sum())
                        rp = recorded_expected(rec, POOL_ZONE, L, lut, V) + 1e-6
                        rh = recorded_expected(rec, HAND_ZONE, L, lut, V) + 1e-6
                        tot["rec_pool"] += float(nll_per_card(torch.log(rp / rp.sum(1, keepdim=True)), y_pool).sum())
                        tot["rec_hand"] += float(nll_per_card(torch.log(rh / rh.sum(1, keepdim=True)), y_all).sum())
                        n_rows += len(rws)
                done += len(rws)
            if step % 25 == 0:
                log(f"  {d.name} step {step}: {done:,}/{N:,} rows, {done / max(time.time() - t0, 1e-9):,.0f} rows/s"
                    + (f", train loss {run / max(k_, 1):.4f}" if train and k_ else "")
                    + (f", belief pool {tot['pool'] / n_rows:.4f} / hand {tot['hand'] / n_rows:.4f} vs stateless "
                       f"{tot['rec_pool'] / n_rows:.4f} / {tot['rec_hand'] / n_rows:.4f}" if n_rows else ""), fh)
        if parity is not None:
            return parity
        if capture is not None:
            return capture
        if not train and n_rows:
            log(f"SWEEP {d.name}: {n_rows:,} rows | POOL belief {tot['pool'] / n_rows:.4f} vs recorded stateless "
                f"{tot['rec_pool'] / n_rows:.4f} nats/card | HAND belief {tot['hand'] / n_rows:.4f} vs recorded "
                f"stateless {tot['rec_hand'] / n_rows:.4f}", fh)

    if getattr(a, "_backfill", False):
        for d in hold_dirs:
            if (d / "hand_est_meta.json").exists():
                log(f"BACKFILL {d.name}: already has an estimate_hand view (hand_est_meta.json); skipped", fh)
                continue
            t0 = time.time()
            cap = dict(n=None)
            sweep(d, train=False, capture=cap)
            write_belief_columns(d, cap, gidx, read_vocab(a.vocab), a, L)
            log(f"BACKFILL {d.name}: belief zones written ({time.time() - t0:.0f}s)", fh)
        return
    if getattr(a, "_parity", False):
        for d in hold_dirs:
            par = dict(rows=0, slots=0, card_diff=0, h_maxdiff=0.0, h_diff=0, tail_rows=0, tail_diff=0, rows_exact=0)
            sweep(d, train=False, parity=par)
            log(f"PARITY {d.name}: {par['rows']:,} carried-forward zones | rows exact {par['rows_exact']:,} "
                f"({100 * par['rows_exact'] / max(par['rows'], 1):.3f}%) | slot cards differing {par['card_diff']:,} "
                f"of {par['slots']:,} | slot weights differing {par['h_diff']:,} (max |dh| {par['h_maxdiff']:.6f}) | "
                f"tails differing {par['tail_diff']:,} of {par['tail_rows']:,} | expected-copies L1 / mass: pool "
                f"{par.get('l1_pool', 0) / max(par.get('l1_pool_mass', 0), 1e-9):.2e}, hand "
                f"{par.get('l1_hand', 0) / max(par.get('l1_hand_mass', 0), 1e-9):.2e}", fh)
        return
    heads.eval()
    for d in hold_dirs:
        sweep(d, train=False)
    for ep in range(a.epochs):
        for ci, d in enumerate(train_dirs):
            heads.train()
            sweep(d, train=True)
            torch.save({"heads": heads.state_dict(), "V": V, "hidden": net.hidden_dim, "trunk": str(a.init),
                        "mode": "seq", "chunks_done": ci + 1, "epoch": ep}, a.out)
            log(f"epoch {ep} chunk {ci} ({d.name}) swept and saved", fh)
        heads.eval()
        for d in hold_dirs:
            sweep(d, train=False)


if __name__ == "__main__":
    main()
