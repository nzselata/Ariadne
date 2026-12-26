"""What does the opponent still hold unseen (library + hand), given only what is public? Learn it from oracle-view rows.

The rows of a Forge-vs-Forge corpus collected with -Daz.oppview=oracle carry, in library zone 1, the opponent's TRUE
unseen pool (their deck minus battlefield, graveyard and face-up exile; their hand deliberately not subtracted --
from the deciding seat a card in hand and a card in library are the same unknown). That is this estimator's label. Its
input is only what the deciding seat can see of the opponent: their cards on the battlefield (zone 2), in the graveyard
(5) and in exile (7), and a few public scalars. It outputs a distribution over the format's cards; times the number of
unseen cards (public: 60 minus what is visible), that is the expected copies of each card still unseen.

*** ONE EXAMPLE PER (GAME, SEAT, TURN). *** Rows within a turn share nearly all of their public state, so every row
would weight long turns and repeat the same example; the last decision of each turn stands for the turn.

*** CROSS-FITTED. *** The estimates later written into these same rows (the backfill) must come from a model that did
not train on them, or the value head and clone learn to trust in-sample estimates sharper than any they meet in play.
Folds are by GAME. A second split, by the opponent's DECK, is reported too: it says how the estimator does on a list it
has never seen, which the by-game folds cannot (every gauntlet list recurs across games).

Baselines on the same held-out rows: the format's average unseen pool, and a deck mixture over the format's recorded
lists weighted by consistency with the seen cards (the shape of the hand-built OppEstimate).

    .venv\\Scripts\\python.exe -m tools.opp_pool_estimator build --corpora "data/az/c_forge_frf_b*" \\
        --vocab data/constructed/std_frf_2015/opp_prior.tsv --out data/az/opp_pool_frf.npz
    .venv\\Scripts\\python.exe -m tools.opp_pool_estimator train --data data/az/opp_pool_frf.npz \\
        --vocab data/constructed/std_frf_2015/opp_prior.tsv --out checkpoints/opp_pool/frf_v1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_CARDS, NUM_LIB, MAX_LIB = 20, 2, 60
OPP_ZONES = (2, 5, 7)                 # their battlefield, graveyard, exile
DECK = 60
MAX_SEEN, MAX_UNSEEN = 64, 60
MAX_HAND = 20
SCALARS = ("turn", "is_my_turn", "opp_life", "opp_hand_size", "opp_battlefield_size", "opp_mana_total",
           "opp_mana_W", "opp_mana_U", "opp_mana_B", "opp_mana_R", "opp_mana_G")


def read_vocab(prior: Path) -> list[str]:
    """The format's card list, lowercase, from its opponent prior (tools/export_constructed_opp_prior.py)."""
    return [l.split("\t")[1] for l in prior.read_text(encoding="utf-8").splitlines() if l.startswith("card\t")]


def read_decks(prior: Path, vocab: list[str]) -> np.ndarray:
    """(n_decks, V) copies per card of every recorded main deck in the prior."""
    out = []
    for l in prior.read_text(encoding="utf-8").splitlines():
        if l.startswith("deck\t"):
            row = np.zeros(len(vocab), np.float32)
            for kv in l.split("\t")[2].split():
                i, c = kv.split(":")
                row[int(i)] = float(c)
            out.append(row)
    # a format nobody has recorded lists for (a virgin format) has none: the deck-mixture baseline is then skipped
    return np.stack(out) if out else np.zeros((0, len(vocab)), np.float32)


def log(msg: str, fh=None) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


# ------------------------------------------------------------------ build

_DECK_CACHE: dict = {}


def _deck_counts(path: str, vidx: dict) -> np.ndarray:
    """(V,) main-deck copies per vocabulary card of a .dck file."""
    v = _DECK_CACHE.get(path)
    if v is None:
        v = np.zeros(len(vidx), np.int16)
        main = True
        for l in open(path, encoding="utf-8"):
            l = l.strip()
            if l.startswith("["):
                main = l.lower() == "[main]"
            elif main and l and l[0].isdigit():
                k, name = l.split(" ", 1)
                i = vidx.get(name.split("|")[0].strip().lower())
                if i is not None:
                    v[i] += int(k)
        _DECK_CACHE[path] = v
    return v


def _native_unseen(d: str, game: np.ndarray, seat: np.ndarray, seen: np.ndarray, vidx: dict) -> np.ndarray:
    """The unseen-pool label of a native (handzone) corpus: the opponent's main deck minus their face-up public cards
    (seen, already the encoded zones 2/5/7), clamped per card, as sorted vocabulary ids padded with -1 to MAX_UNSEEN --
    the same multiset and truncation the oracle zone gives."""
    import csv
    decks = {}
    for r in csv.DictReader(open(os.path.join(d, "games.tsv"), encoding="utf-8"), delimiter="\t"):
        if r.get("corpus_game"):
            decks[int(r["corpus_game"])] = r["decks"].split(";")
    V = len(vidx)
    M = len(game)
    out = np.full((M, MAX_UNSEEN), -1, np.int64)
    for s0 in range(0, M, 50_000):
        e0 = min(M, s0 + 50_000)
        cnt = np.zeros((e0 - s0, V), np.int16)
        for i in range(s0, e0):
            dk = decks.get(int(game[i]))
            if dk is not None:
                cnt[i - s0] = _deck_counts(dk[1 - int(seat[i])], vidx)
        sv = seen[s0:e0]
        r_, c_ = np.nonzero(sv >= 0)
        np.subtract.at(cnt, (r_, sv[r_, c_]), 1)
        cnt = np.maximum(cnt, 0)
        rr, cc = np.nonzero(cnt)                                # row-major: each row's ids ascending
        k = cnt[rr, cc].astype(np.int64)
        rows_rep = np.repeat(rr, k)
        ids_rep = np.repeat(cc, k)
        start = np.searchsorted(rows_rep, np.arange(e0 - s0))
        pos = np.arange(len(rows_rep)) - start[rows_rep]
        ok = pos < MAX_UNSEEN
        out[s0 + rows_rep[ok], pos[ok]] = ids_rep[ok]
    return out


_ROWS_CACHE: dict = {}


def _vocab_rows(vidx: dict) -> dict:
    """Global card-matrix row -> vocabulary index, resolved as Java's ZoneEncode.indexOf resolves the vocabulary."""
    key = tuple(sorted(vidx.items(), key=lambda kv: kv[1]))
    if key not in _ROWS_CACHE:
        vocab = [n for n, _ in key]
        rows = global_rows(vocab, ROOT / "data" / "card_index.txt")
        if len(set(rows.tolist())) != len(rows):
            raise SystemExit("two vocabulary cards resolve to one card-matrix row: the vocabulary names a card twice")
        _ROWS_CACHE[key] = {int(r): i for i, r in enumerate(rows)}
    return _ROWS_CACHE[key]


def batch_features(d: str, vidx: dict, last_only: bool) -> dict:
    """One corpus batch's estimator inputs and labels, for every row or for the LAST row of each (game, seat, turn).

    Training and backfill read rows through this one function, so the estimator sees identical inputs in both.
    """
    fmt = json.load(open(os.path.join(d, "format.json")))
    # *** WHERE THE UNSEEN-POOL LABEL COMES FROM. *** An oracle-view corpus records it as library zone 1. A corpus Java
    # wrote with -Daz.handzone holds the ESTIMATE there instead, so its label is rebuilt from the opponent's decklist
    # minus their face-up cards in the encoded public zones -- the oracle zone's own definition (deck minus battlefield,
    # graveyard and face-up exile, clamped per card), from the recorded deck and the recorded zones.
    native = int(fmt.get("num_lib_zones", 2)) >= 3
    if not native and "az.oppview=oracle" not in str(fmt.get("run_conditions", "")):
        raise SystemExit(f"{d}: not collected with -Daz.oppview=oracle -- its library zone 1 is not the truth")
    sc_names = fmt["scalars"]
    sc_pos = [sc_names.index(s) for s in SCALARS]
    # *** A CARD IS ITS GLOBAL ROW, NOT ITS NAME. *** Java resolves the vocabulary to card-matrix rows
    # (ZoneEncode.indexOf) and reads the zones by row. A double-faced card's every name (front, back, "front // back")
    # is ONE row, and a corpus card table records that row under whichever name it met -- "ravager of the fells" for
    # every Huntmaster. Matching by name dropped them all from training while Java served them: map by row, as Java does.
    row2v = _vocab_rows(vidx)
    loc2v = {}
    for l in open(os.path.join(d, "card_table.txt"), encoding="utf-8"):
        if l.startswith("#"):
            continue
        f = l.rstrip("\n").split("\t")
        if len(f) >= 3 and f[2]:
            loc2v[int(f[0])] = row2v.get(int(f[1]), -1)
    lut = np.full(max(loc2v) + 2, -1, np.int64)              # local card id -> vocabulary id, -1 = none
    for k, v in loc2v.items():
        lut[k] = v
    lut[0] = -1                                                # the pad
    L = lambda c: np.load(os.path.join(d, c + ".npy"), mmap_mode="r")
    game, seat, turn = np.asarray(L("game")), np.asarray(L("seat")), np.asarray(L("turn"))
    n = len(game)
    if last_only:
        # rows of a game are contiguous and in decision order, so a turn's last row closes its run
        key = game.astype(np.int64) * 4096 + seat.astype(np.int64) * 2048 + turn.astype(np.int64)
        rows = np.flatnonzero(np.r_[key[1:] != key[:-1], True])
    else:
        rows = np.arange(n)
    M = len(rows)
    pick = np.full(n, -1, np.int64)
    pick[rows] = np.arange(M)                                  # row -> example index, -1 = not kept

    def grouped(nnz_col, keep_entry, values, width):
        """Sparse per-row entries -> (M, width) of `values` for kept rows' entries passing keep_entry, -1 pad."""
        nnz = np.asarray(L(nnz_col)).astype(np.int64)
        ex = pick[np.repeat(np.arange(n), nnz)]
        m = (ex >= 0) & keep_entry
        ex, vals = ex[m], values[m]
        pos = np.arange(len(ex)) - np.searchsorted(ex, ex, side="left")           # rank within its example
        out = np.full((M, width), -1, values.dtype)
        ok = pos < width
        out[ex[ok], pos[ok]] = vals[ok]
        return out

    zslot = np.asarray(L("zone_slot")).astype(np.int64)
    zc = np.asarray(L("zone_card")).astype(np.int64)
    zv = lut[np.clip(zc, 0, len(lut) - 1)]
    opp = np.isin(zslot // MAX_CARDS, OPP_ZONES)
    unknown = int((opp & (zv < 0) & (zc != 0)).sum())
    seen = grouped("zone_nnz", opp & (zv >= 0), zv, MAX_SEEN)
    if native:
        unseen = _native_unseen(d, game[rows], seat[rows], seen, vidx)
    else:
        lib = np.asarray(L("lib_card")).reshape(n, NUM_LIB * MAX_LIB)[rows, MAX_LIB:].astype(np.int64)
        unseen_v = lut[np.clip(lib, 0, len(lut) - 1)]
        unknown += int(((unseen_v < 0) & (lib != 0)).sum())
        big = np.iinfo(np.int64).max
        srt = np.sort(np.where(unseen_v < 0, big, unseen_v), axis=1)                # real ids first
        unseen = np.where(srt == big, -1, srt)[:, :MAX_UNSEEN]
    sidx = np.asarray(L("scalars_idx")).astype(np.int64)
    sval = np.asarray(L("scalars_val")).astype(np.float32)
    srow = pick[np.repeat(np.arange(n), np.asarray(L("scalars_nnz")).astype(np.int64))]
    scal = np.zeros((M, len(SCALARS)), np.float32)
    for j, q in enumerate(sc_pos):
        m = (srow >= 0) & (sidx == q)
        scal[srow[m], j] = sval[m]
    # the opponent's TRUE hand (CorpusWriter opp_hand): the hand estimator's label; never an input
    if os.path.exists(os.path.join(d, "opp_hand_nnz.npy")):
        hc = np.asarray(L("opp_hand")).astype(np.int64)
        hv = lut[np.clip(hc, 0, len(lut) - 1)]
        hand = grouped("opp_hand_nnz", hv >= 0, hv, MAX_HAND)
    else:
        hand = np.full((M, MAX_HAND), -1, np.int64)
    # the cards of their hand this seat KNOWS (a Thoughtseize, a card seen going back): an INPUT. Java records them as
    # known_hand; tools.known_hand backfills older corpora as known_hand_idx.
    kcol = "known_hand" if os.path.exists(os.path.join(d, "known_hand.npy")) else "known_hand_idx"
    if not os.path.exists(os.path.join(d, kcol + ".npy")):
        raise SystemExit(f"{d}: no known-hand columns; run tools.known_hand backfill on it first")
    kc = np.asarray(L(kcol)).astype(np.int64)
    kv = lut[np.clip(kc, 0, len(lut) - 1)]
    known = grouped(kcol + "_nnz", kv >= 0, kv, MAX_HAND)
    return dict(seen=seen, unseen=unseen, scal=scal, rows=rows, n=n, unknown=unknown, hand=hand, known=known,
                game=game[rows], seat=seat[rows], turn=turn[rows])


def build(a) -> None:
    vocab = read_vocab(a.vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    seen_rows, unseen_rows, scal_rows, meta_rows, hand_rows, known_rows = [], [], [], [], [], []
    # a FINISHED batch only: the loop collector's stamp (collected.json, written last) or the Forge collector's
    # batch_done.json. Java writes rows.json while a batch is still running, so it does not mark one finished.
    dirs = sorted({d for g in a.corpora for d in glob.glob(g)
                   if os.path.exists(os.path.join(d, "collected.json")) or os.path.exists(os.path.join(d, "batch_done.json"))})
    unknown = 0
    for bi, d in enumerate(dirs):
        f = batch_features(d, vidx, last_only=True)
        if a.game1_only:
            # *** A SIDEBOARDED GAME'S LABEL IS WRONG. *** The unseen-pool label is rebuilt from the opponent's recorded
            # decklist (batch_features), and games.tsv records the 75 a match started with: in games 2 and 3 the
            # opponent plays a boarded 60, so a card boarded in sits in their hand while the rebuilt pool holds none,
            # and the counted retention (hidden copies over unseen copies) is pushed past 1. Game 1 is the main deck.
            import csv
            g1 = {int(r["corpus_game"]) for r in csv.DictReader(open(os.path.join(d, "games.tsv"), encoding="utf-8"),
                                                                 delimiter="\t")
                  if r.get("corpus_game") and "-g" not in r["label"].split("selfplay-", 1)[-1]}
            keep = np.array([int(x) in g1 for x in f["game"]], bool)
            f = dict(f, **{k: f[k][keep] for k in ("seen", "unseen", "hand", "known", "scal", "game", "seat", "turn",
                                                   "rows")})
            log(f"{d}: game 1 only -- {int(keep.sum()):,} of {len(keep):,} examples kept")
        unknown += f["unknown"]
        seen_rows.append(f["seen"].astype(np.int16))
        unseen_rows.append(f["unseen"].astype(np.int16))
        hand_rows.append(f["hand"].astype(np.int16))
        known_rows.append(f["known"].astype(np.int16))
        scal_rows.append(f["scal"])
        meta_rows.append(np.stack([np.full(len(f["rows"]), bi), f["game"], f["seat"], f["turn"]], 1).astype(np.int64))
        log(f"{d}: {len(f['rows']):,} examples from {f['n']:,} rows; total {sum(len(x) for x in seen_rows):,}")
    # the opponent's deck per example, for the by-deck split (games.tsv's corpus_game -> both decks by seat)
    deck_of = {}
    for bi, d in enumerate(dirs):
        import csv
        for r in csv.DictReader(open(os.path.join(d, "games.tsv"), encoding="utf-8"), delimiter="\t"):
            if r.get("corpus_game"):
                deck_of[(bi, int(r["corpus_game"]))] = r["decks"].split(";")
    names = sorted({p for v in deck_of.values() for p in v})
    nidx = {p: i for i, p in enumerate(names)}
    meta = np.concatenate(meta_rows)
    opp_deck = np.array([nidx[deck_of[(b, g)][1 - s]] if (b, g) in deck_of else -1 for b, g, s, _ in meta.tolist()],
                        np.int32)
    np.savez(a.out, seen=np.concatenate(seen_rows), unseen=np.concatenate(unseen_rows), hand=np.concatenate(hand_rows),
             known=np.concatenate(known_rows),
             scalars=np.concatenate(scal_rows), meta=meta, opp_deck=opp_deck, deck_paths=np.array(names),
             batches=np.array(dirs))
    log(f"wrote {a.out}: {len(meta):,} examples, {unknown:,} card ids outside the vocabulary dropped")


# ------------------------------------------------------------------ model

class PoolNet(nn.Module):
    """(seen-card counts over the vocabulary, [known-hand counts over the vocabulary,] public scalars) -> logits over the
    vocabulary for the unseen pool, or for the UNKNOWN part of the hand. The input is laid out in that order; the Java
    twin (OppNetEstimate, OPPNET2) builds the same vector."""

    def __init__(self, V: int, n_scalars: int, hidden: int = 512, known: bool = False):
        super().__init__()
        self.known = known
        self.net = nn.Sequential(nn.Linear(V * (2 if known else 1) + n_scalars, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, V))

    def forward(self, seen_counts, scalars, known_counts=None):
        if self.known:
            return self.net(torch.cat([seen_counts, known_counts, scalars], dim=1))
        return self.net(torch.cat([seen_counts, scalars], dim=1))


class FeaturePoolNet(nn.Module):
    """PoolNet's computation with every PER-CARD weight a function of the card's features: the first layer's column for
    a card (seen, and known-hand), the last layer's row and bias for it, each an MLP of that card's feature vector. No
    parameter belongs to a card, so what the net learns about a card's role carries to every card that shares it, and
    the net covers any card list whose features exist -- the format's whole legal pool, or another format's.

    materialize() writes the equivalent PoolNet for a card list (the export, the Java twin, the backfill and the copy
    cap all read a PoolNet), so the served net is exactly this one evaluated on that list's features."""

    def __init__(self, feats: torch.Tensor, n_scalars: int, hidden: int = 512, known: bool = False, proj: int = 256,
                 depth: int = 1):
        super().__init__()
        self.known = known
        self.register_buffer("feats", feats, persistent=False)
        F = feats.shape[1]

        def card_mlp(out):
            layers = [nn.LayerNorm(F), nn.Linear(F, proj), nn.GELU()]
            for _ in range(depth - 1):
                layers += [nn.Linear(proj, proj), nn.GELU()]
            return nn.Sequential(*layers, nn.Linear(proj, out))
        self.seen_in = card_mlp(hidden)                 # a seen copy's contribution to the first layer
        self.known_in = card_mlp(hidden) if known else None
        self.scal_in = nn.Linear(n_scalars, hidden)     # the public scalars, and the first layer's bias
        self.mid = nn.Linear(hidden, hidden)
        self.out_w = card_mlp(hidden)                   # a card's output row
        self.out_b = card_mlp(1)                        # and its bias

    def card_weights(self, feats=None):
        f = self.feats if feats is None else feats
        return (self.seen_in(f), self.known_in(f) if self.known else None, self.out_w(f), self.out_b(f).squeeze(1))

    def forward(self, seen_counts, scalars, known_counts=None):
        ws, wk, wo, bo = self.card_weights()
        h = seen_counts @ ws + self.scal_in(scalars)
        if self.known:
            h = h + known_counts @ wk
        h = torch.nn.functional.gelu(self.mid(torch.nn.functional.gelu(h)))
        return h @ wo.T + bo

    @torch.no_grad()
    def materialize(self, feats=None) -> "PoolNet":
        """The PoolNet this net is on a card list (its features; default the training list): same layout, same
        numbers -- input [seen V][known V][scalars S], hidden, hidden, output V."""
        ws, wk, wo, bo = self.card_weights(feats)
        V, H = wo.shape
        net = PoolNet(V, self.scal_in.in_features, H, self.known).to(wo.device)
        l1, l2, l3 = [m for m in net.net if isinstance(m, nn.Linear)]
        l1.weight.copy_(torch.cat([ws.T] + ([wk.T] if self.known else []) + [self.scal_in.weight], dim=1))
        l1.bias.copy_(self.scal_in.bias)
        l2.weight.copy_(self.mid.weight)
        l2.bias.copy_(self.mid.bias)
        l3.weight.copy_(wo)
        l3.bias.copy_(bo)
        return net.eval()


def field_play_rates(deck_counts: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(V, 3) per card from a field's decks (D, V) copies: the share of decks playing it, its square root (the small
    shares spread out), and its mean copies where played / 4. What an opponent model knows about a card beyond what the
    card is -- how much the field plays it -- computed from whatever decks the field holds, so a format without lists
    reads it off the league. `weights` (D,) is how often each deck is MET (the matchmaking's weights); uniform by
    default, as the training games met their lists."""
    w = np.ones(len(deck_counts)) if weights is None else np.asarray(weights, np.float64)
    w = w / w.sum()
    played = (deck_counts > 0).astype(np.float64)
    share = w @ played
    mean = (w @ deck_counts) / np.maximum(share, 1e-12) / 4.0
    return np.stack([share, np.sqrt(share), mean], 1).astype(np.float32)


def card_feature_matrix(proper_names: list[str], catalog: Path, embed: Path) -> tuple[np.ndarray, str]:
    """(V, F) card features -- the embedding row and the structured vector, as the mulligan head and the board net read
    a card -- and the embedding's md5 (a checkpoint refuses another matrix)."""
    from mtg_az.mulligan_features import MulliganCardTable
    t = MulliganCardTable(proper_names, catalog, embed)
    return np.concatenate([t.embed, t.struct], axis=1).astype(np.float32), t.embed_md5


def read_proper(prior: Path) -> list[str]:
    """The card list's Forge names (the vocabulary file's third column), in vocabulary order."""
    out = [l.split("\t")[2] for l in prior.read_text(encoding="utf-8").splitlines() if l.startswith("card\t")]
    if any(not n or n.upper() in "WUBRGC" for n in out):
        raise SystemExit(f"{prior}: no Forge names in its card lines -- a feature net needs `opp_pool_estimator vocab`")
    return out


def make_vocab(a) -> None:
    """The vocabulary over the format's WHOLE legal pool (every card a list may hold, lower case, with its Forge name),
    and the prior's recorded decks remapped onto it for the baselines. A card no list ever played is still in it."""
    from tools.merge_constructed_decks import legal_cards
    legal, _ = legal_cards(a.format_file)
    proper = sorted({v for v in legal.values()}, key=str.lower)
    names = [n.lower() for n in proper]
    if len(set(names)) != len(names):
        raise SystemExit("two legal cards share a lower-case name")
    old = read_vocab(a.prior)
    pos = {n: i for i, n in enumerate(names)}
    missing = [n for n in old if n not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} prior cards are not legal in {a.format_file}: {missing[:5]}")
    lines = [f"# vocabulary: the legal pool of {a.format_file.name}; decks from {a.prior}"]
    lines += [f"card\t{n}\t{pr}" for n, pr in zip(names, proper)]
    for l in a.prior.read_text(encoding="utf-8").splitlines():
        if l.startswith("deck\t"):
            f = l.split("\t")
            kv = " ".join(f"{pos[old[int(i)]]}:{c}" for i, c in (x.split(":") for x in f[2].split()))
            lines.append(f"deck\t{f[1]}\t{kv}")
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {a.out}: {len(names)} legal cards ({len(names) - len(old)} more than the prior's), "
        f"{sum(1 for l in lines if l.startswith('deck'))} decks")


def counts(ids: torch.Tensor, V: int) -> torch.Tensor:
    """(B, K) int ids, -1 padded -> (B, V) copy counts."""
    out = torch.zeros(ids.shape[0], V + 1, device=ids.device)
    out.scatter_add_(1, torch.where(ids < 0, V, ids).long(), torch.ones_like(ids, dtype=out.dtype))
    return out[:, :V]


SCAL_DIV = (20, 1, 20, 7, 20, 10, 5, 5, 5, 5, 5)


def scal_norm(s: torch.Tensor) -> torch.Tensor:
    return s / torch.tensor(SCAL_DIV, device=s.device, dtype=s.dtype)


def nll_per_card(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Multinomial NLL of the true unseen multiset y (B, V) under log-probabilities logp, per unseen card."""
    return -(y * logp).sum(1) / y.sum(1).clamp(min=1)


class Examples(dict):
    """Several `build` outputs as one: rows concatenated, each file's batch index offset past the files before it (a
    fold is keyed by (batch, game), so two files' game 0 stay two games), its opponent decks remapped onto one list."""

    def __init__(self, paths: list[Path]):
        super().__init__()
        parts = [np.load(p, allow_pickle=False) for p in paths]
        files = set.intersection(*(set(z.files) for z in parts))
        names = sorted({str(d) for z in parts for d in z["deck_paths"]})
        nidx = {d: i for i, d in enumerate(names)}
        meta, opp, off = [], [], 0
        for z in parts:
            m = z["meta"].copy()
            m[:, 0] += off
            off += len(z["batches"])
            meta.append(m)
            remap = np.array([nidx[str(d)] for d in z["deck_paths"]] + [-1], np.int32)
            opp.append(remap[np.where(z["opp_deck"] >= 0, z["opp_deck"], len(z["deck_paths"]))])
        for k in ("seen", "unseen", "hand", "known", "scalars"):
            if k in files:
                self[k] = np.concatenate([z[k] for z in parts])
        self["meta"], self["opp_deck"] = np.concatenate(meta), np.concatenate(opp)
        self["deck_paths"] = np.array(names)
        self["batches"] = np.concatenate([z["batches"] for z in parts])
        self.files = list(self)


def train(a) -> None:
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    fh = open(a.out / "train.log", "a", encoding="utf-8")
    z = Examples(a.data)
    vocab = read_vocab(a.vocab)
    V = len(vocab)
    seen = torch.from_numpy(z["seen"].astype(np.int64)).to(dev)
    unseen = torch.from_numpy(z["unseen"].astype(np.int64)).to(dev)
    hand_mode = a.target == "hand"
    use_known = not a.no_known
    if use_known and "known" not in z.files:
        raise SystemExit(f"{a.data} has no known-hand column: rebuild it (build reads the known-hand columns)")
    known = torch.from_numpy(z["known"].astype(np.int64)).to(dev) if use_known else None
    # the label: the unseen pool, or the opponent's hand -- with the known cards an input, the part this seat does NOT
    # know (the zone places the known copies exactly; the net predicts the rest)
    label = torch.from_numpy(z["hand"].astype(np.int64)).to(dev) if hand_mode else unseen

    def label_counts(b):
        y = counts(label[b], V)
        return (y - counts(known[b], V)).clamp(min=0) if (hand_mode and use_known) else y

    kc = (lambda b: counts(known[b], V)) if use_known else (lambda b: None)
    scal = scal_norm(torch.from_numpy(z["scalars"]).to(dev))
    meta, opp_deck = z["meta"], z["opp_deck"]
    N = len(meta)
    has_label = (z["hand"] >= 0).any(1) if hand_mode else np.ones(N, bool)
    prefix = "hand_" if hand_mode else ""
    pool_models = {}
    if hand_mode and a.pool_models is not None:
        for f in range(a.folds):
            ck = torch.load(a.pool_models / f"fold{f}.pt", map_location=dev, weights_only=False)
            pnet = PoolNet(ck["V"], ck["n_scalars"], ck["hidden"], ck.get("known", False)).to(dev)
            pnet.load_state_dict(ck["state"])
            pool_models[f] = pnet.eval()
            assert pnet.known == use_known, "the pool fold models' known-hand input differs from this run's"
    log(f"{N:,} examples ({int(has_label.sum()):,} with a label), vocabulary {V}, target {a.target}, known-hand "
        f"input {'ON' if use_known else 'off'}"
        + (f" ({int((z['known'] >= 0).any(1).sum()):,} examples know a card)" if use_known else ""), fh)

    # folds by GAME (batch, game), and a by-DECK split for the generalisation readout
    gkey = meta[:, 0] * 1_000_000 + meta[:, 1]
    fold = (np.abs((gkey * 2654435761) % 1_000_003) % a.folds).astype(np.int64)
    decks = np.unique(opp_deck[opp_deck >= 0])
    rng = np.random.default_rng(a.seed)
    held_decks = set(rng.choice(decks, max(1, len(decks) // a.folds), replace=False).tolist())
    deck_held = np.array([d in held_decks for d in opp_deck])
    fold = np.where(has_label, fold, -1)               # an example without a hand is in no fold
    deck_held_l = deck_held & has_label

    # baselines (fitted on training rows of the split they are scored on)
    prior_decks = torch.from_numpy(read_decks(a.vocab, vocab)).to(dev)            # (D, V)

    def baseline_scores(idx_tr, idx_te, f=None):
        if hand_mode:
            return hand_baselines(idx_tr, idx_te, f)
        out = {}
        with torch.no_grad():
            # the marginal card counts by bincount over chunks: counts() would materialize (rows x V), which on a
            # whole format's legal pool is tens of GB for one column sum
            marg = torch.zeros(V, dtype=torch.float64, device=unseen.device)
            for s in range(0, len(idx_tr), 262144):
                u = unseen[idx_tr[s:s + 262144]]
                marg += torch.bincount(u[u >= 0].long(), minlength=V).double()
            marg = (marg + 0.5).float()
            lp_m = torch.log(marg / marg.sum())
            tot, tot_mix, n = 0.0, 0.0, 0
            # (rows x recorded decks x cards) per batch: small batches, and a subsample of the held-out rows
            sub = idx_te if len(idx_te) <= a.baseline_rows else np.sort(
                np.random.default_rng(0).choice(idx_te, a.baseline_rows, replace=False))
            for s in range(0, len(sub), 64):
                b = sub[s:s + 64]
                y = counts(unseen[b], V)
                tot += float(nll_per_card(lp_m.expand_as(y), y).sum())
                # deck mixture: a recorded list is consistent with what was seen if it holds at least that many
                # copies; posterior uniform over consistent lists (+eps), unseen = (list - seen)+ averaged
                c = counts(seen[b], V)                                         # (B, V)
                ok = (prior_decks.unsqueeze(0) + 1e-6 >= c.unsqueeze(1)).all(2).float()   # (B, D)
                w = ok + 1e-3
                w = w / w.sum(1, keepdim=True)
                rem = (prior_decks.unsqueeze(0) - c.unsqueeze(1)).clamp(min=0)           # (B, D, V)
                ex = (w.unsqueeze(2) * rem).sum(1) + 0.02
                tot_mix += float(nll_per_card(torch.log(ex / ex.sum(1, keepdim=True)), y).sum())
                n += len(b)
        out["format average"] = tot / n
        if len(prior_decks):
            out["deck mixture"] = tot_mix / n
        return out

    def hand_baselines(idx_tr, idx_te, f):
        """The hand under: the format's average hand; a random draw from the TRUE unseen pool (knows their list, not
        which cards they hold); a random draw from the ESTIMATED pool (what the encoder already shows), when the pool
        fold models are given."""
        out = {}
        with torch.no_grad():
            # chunked bincount, as the pool baselines: counts() over every training row is tens of GB
            marg = torch.zeros(V, dtype=torch.float64, device=label.device)
            for s in range(0, len(idx_tr), 262144):
                u = label[idx_tr[s:s + 262144]]
                marg += torch.bincount(u[u >= 0].long(), minlength=V).double()
            marg = (marg + 0.5).float()
            lp_m = torch.log(marg / marg.sum())
            tot_m, tot_true, tot_est, n = 0.0, 0.0, 0.0, 0
            for s in range(0, len(idx_te), a.batch):
                b = torch.from_numpy(idx_te[s:s + a.batch]).to(dev)
                y = label_counts(b)
                tot_m += float(nll_per_card(lp_m.expand_as(y), y).sum())
                u = counts(unseen[b], V) + 1e-6
                tot_true += float(nll_per_card(torch.log(u / u.sum(1, keepdim=True)), y).sum())
                if f in pool_models:
                    lp = torch.log_softmax(pool_models[f](counts(seen[b], V), scal[b], kc(b)), 1)
                    tot_est += float(nll_per_card(lp, y).sum())
                n += len(b)
        out["format average hand"] = tot_m / n
        out["random draw from TRUE pool"] = tot_true / n
        if f in pool_models:
            out["random draw from ESTIMATED pool"] = tot_est / n
        return out

    feats_t, embed_md5, deck_cnt = None, None, None
    if a.dense:
        fm, embed_md5 = card_feature_matrix(read_proper(a.vocab), a.catalog, a.embed)
        feats_t = torch.from_numpy(fm).to(dev)
        log(f"feature net: per-card weights from {fm.shape[1]}-wide card features (embedding {a.embed.name}), "
            f"projection {a.proj}" + (", plus the field's play rates (training decks only)" if a.field_feature else ""),
            fh)
        if a.field_feature:
            vidx = {n: i for i, n in enumerate(vocab)}
            deck_cnt = np.stack([_deck_counts(str(d), vidx) for d in z["deck_paths"]]).astype(np.float32)
    split_feats = {"t": feats_t}                   # the feature table the next fit trains on

    def set_split(train_rows):
        """The card features for a fit on these rows: with --field-feature, the play rates of the decks their games
        were against -- never a held-out deck's."""
        if deck_cnt is None:
            split_feats["t"] = feats_t
            return
        ds = np.unique(opp_deck[train_rows])
        ds = ds[ds >= 0]
        pr = torch.from_numpy(field_play_rates(deck_cnt[ds])).to(dev)
        split_feats["t"] = torch.cat([feats_t, pr], 1)

    def new_net():
        if a.dense:
            return FeaturePoolNet(split_feats["t"], scal.shape[1], a.hidden, use_known, a.proj, a.depth).to(dev)
        return PoolNet(V, scal.shape[1], a.hidden, use_known).to(dev)

    def served(net):
        """(the PoolNet state everything downstream loads, the feature net's own state or None)"""
        if a.dense:
            return net.materialize().state_dict(), {k: v for k, v in net.state_dict().items()}
        return net.state_dict(), None

    def fit(idx_tr, idx_te, tag):
        torch.manual_seed(a.seed)
        set_split(idx_tr)
        net = new_net()
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        idx_tr = torch.from_numpy(idx_tr).to(dev)
        steps = a.epochs * (len(idx_tr) // a.batch)
        t0, run, k = time.time(), torch.zeros((), device=dev), 0
        for step in range(steps):
            b = idx_tr[torch.randint(len(idx_tr), (a.batch,), device=dev)]
            y = label_counts(b)
            logp = torch.log_softmax(net(counts(seen[b], V), scal[b], kc(b)), 1)
            loss = nll_per_card(logp, y).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.detach(); k += 1
            if (step + 1) % 1000 == 0 or step + 1 == steps:
                log(f"  [{tag}] step {step + 1}/{steps} train nll {float(run) / k:.4f} "
                    f"({k / (time.time() - t0):.0f} steps/s)", fh)
                run, k, t0 = torch.zeros((), device=dev), 0, time.time()
        net.eval()
        with torch.no_grad():
            tot = 0.0
            for s in range(0, len(idx_te), a.batch):
                b = torch.from_numpy(idx_te[s:s + a.batch]).to(dev)
                logp = torch.log_softmax(net(counts(seen[b], V), scal[b], kc(b)), 1)
                tot += float(nll_per_card(logp, label_counts(b)).sum())
        return net, tot / max(len(idx_te), 1)

    # by-deck generalisation split
    tr, te = np.flatnonzero(~deck_held & has_label), np.flatnonzero(deck_held_l)
    _, nll = fit(tr, te, "by-deck")
    base = baseline_scores(torch.from_numpy(tr).to(dev), te)
    log(f"BY-DECK held-out ({len(held_decks)} lists never seen): estimator {nll:.4f} nats/card | "
        + " | ".join(f"{k} {v:.4f}" for k, v in base.items()), fh)
    if a.quick:                                   # a configuration probe: the by-deck split and one fold, nothing saved
        tr, te = np.flatnonzero((fold != 0) & (fold >= 0)), np.flatnonzero(fold == 0)
        _, nll = fit(tr, te, "fold 0")
        log(f"QUICK fold 0 held-out games: estimator {nll:.4f} nats/card", fh)
        return
    # cross-fitted by-game folds: one model per fold (for the backfill), scored on its held-out fold
    res = []
    for f in range(a.folds):
        tr, te = np.flatnonzero((fold != f) & (fold >= 0)), np.flatnonzero(fold == f)
        net, nll = fit(tr, te, f"fold {f}")
        st, dst = served(net)
        torch.save({"state": st, "V": V, "n_scalars": scal.shape[1], "hidden": a.hidden,
                    "fold": f, "folds": a.folds, "vocab": vocab, "target": a.target, "known": use_known,
                    "dense": dst, "proj": a.proj, "depth": a.depth, "field_feature": a.field_feature, "embed": str(a.embed), "embed_md5": embed_md5},
                   a.out / f"{prefix}fold{f}.pt")
        base = baseline_scores(torch.from_numpy(tr).to(dev), te, f)
        res.append((nll, base))
        log(f"FOLD {f} held-out games: estimator {nll:.4f} nats/card | "
            + " | ".join(f"{k} {v:.4f}" for k, v in base.items()), fh)
    log("BY-GAME mean over folds: estimator %.4f | " % np.mean([r[0] for r in res])
        + " | ".join(f"{k} {np.mean([r[1][k] for r in res]):.4f}" for k in res[0][1]), fh)
    # the served model: every example
    net, _ = fit(np.flatnonzero(has_label), np.arange(0), "all")
    st, dst = served(net)
    torch.save({"state": st, "V": V, "n_scalars": scal.shape[1], "hidden": a.hidden,
                "fold": -1, "folds": a.folds, "vocab": vocab, "target": a.target, "known": use_known,
                "dense": dst, "proj": a.proj, "depth": a.depth, "field_feature": a.field_feature, "embed": str(a.embed), "embed_md5": embed_md5},
               a.out / f"{prefix}all.pt")
    log(f"wrote {a.out}", fh)


# ------------------------------------------------------------------ the library zone, as Java builds it

CUTOFF = 0.001        # expected copies below this are dropped before the zone is built (the Java twin must agree)


def half_bits(v: np.ndarray) -> np.ndarray:
    """CorpusWriter.floatToHalf, bit for bit (round half up, CLAMP on overflow), float32 -> int64 half bits."""
    bits = np.asarray(v, np.float32).view(np.uint32).astype(np.int64)
    sign = (bits >> 16) & 0x8000
    a = bits & 0x7FFFFFFF
    val = a + 0x1000
    out = np.empty_like(bits)
    over = val >= 0x47800000
    nan = over & (a >= 0x7F800000)
    out[over] = (sign | 0x7BFF)[over]
    out[nan] = (sign | 0x7C00 | np.where((bits & 0x007FFFFF) != 0, 0x200, 0))[nan]
    norm = ~over & (val >= 0x38800000)
    out[norm] = (sign | ((val - 0x38000000) >> 13))[norm]
    zero = ~over & ~norm & (val < 0x33000000)
    out[zero] = sign[zero]
    sub = ~over & ~norm & ~zero
    if sub.any():
        e = a[sub] >> 23
        sh = (e - 102) & 31                                   # Java masks an int shift count to 5 bits
        m = ((bits[sub] & 0x7FFFFF) | 0x800000) + (0x800000 >> sh)
        out[sub] = sign[sub] | ((m & 0xFFFFFFFF) >> (126 - e))
    return out & 0xFFFF


def half_round(v: np.ndarray) -> np.ndarray:
    """CorpusWriter.halfRound: float32 through the corpus's fp16 and back."""
    return half_bits(v).astype(np.uint16).view(np.float16).astype(np.float32)


def fill_weighted(order: np.ndarray, vals: np.ndarray, d: np.ndarray, gidx: np.ndarray):
    """ZoneEncode.fillWeighted on rows already sorted heaviest first, ties by name (vocabulary order).

    order (B, K) vocabulary ids and vals (B, K) float64 expected copies, sorted; d (B,) count of positive entries;
    gidx (V,) global card row per vocabulary id. K >= MAX_LIB + 1 wherever a row has a tail; a tail row needs its
    whole sorted row (K = V), since the tail's mass is summed in order. Returns (rows (B, 60) global, -1 = pad;
    h (B, 60) float32; tails: None, or (tail row indices ascending, their global rows flat, p float32 flat,
    entries per tail row)).
    """
    B = len(d)
    head = np.where(d > MAX_LIB, MAX_LIB - 1, d)
    k = min(order.shape[1], MAX_LIB)
    slot = np.arange(k)[None, :]
    occ = slot < head[:, None]
    rows = np.full((B, MAX_LIB), -1, np.int64)
    h = np.zeros((B, MAX_LIB), np.float32)
    rows[:, :k] = np.where(occ, gidx[order[:, :k]], -1)
    h[:, :k] = np.where(occ, half_round(vals[:, :k].astype(np.float32) - np.float32(1)), 0)
    tr = np.flatnonzero(d > MAX_LIB)
    if not len(tr):
        return rows, h, None
    hd, n = head[tr], d[tr]
    sl = np.arange(order.shape[1])[None, :]
    m = (sl >= hd[:, None]) & (sl < n[:, None])
    vt = np.where(m, vals[tr], 0.0)
    # cumsum is sequential along the row (np.sum is pairwise), so the mass is Java's in-order sum bit for bit; the
    # zeros outside [hd, n) add exactly nothing
    mass = np.cumsum(vt, axis=1)[:, -1]
    rr, cc = np.nonzero(m)                                    # row-major: each tail row's entries contiguous, in order
    tail_g = gidx[order[tr][rr, cc]]
    tail_p = half_round((vt[rr, cc] / mass[rr]).astype(np.float32))
    rows[tr, hd] = gidx[order[tr, hd]]
    h[tr, hd] = half_round(mass.astype(np.float32) - np.float32(1))
    return rows, h, (tr, tail_g, tail_p, (n - hd).astype(np.int64))


def global_rows(vocab: list[str], index: Path) -> np.ndarray:
    """Global card-matrix row per vocabulary card, as ZoneEncode.indexOf resolves it (lower-cased name)."""
    m = {}
    for l in index.read_text(encoding="utf-8").splitlines():
        if l.startswith("#"):
            continue
        i, name = l.split("\t", 1)
        m[name.lower()] = int(i)
    missing = [v for v in vocab if v not in m]
    if missing:
        raise SystemExit(f"{len(missing)} vocabulary cards not in {index}: {missing[:5]}")
    return np.array([m[v] for v in vocab], np.int64)


MAX_COPIES = 4
UNLIMITED = {"plains", "island", "swamp", "mountain", "forest", "wastes", "snow-covered plains", "snow-covered island",
             "snow-covered swamp", "snow-covered mountain", "snow-covered forest"}


def unlimited_mask(vocab: list[str], dev) -> torch.Tensor:
    """(V,) bool: the vocabulary cards a list may hold any number of (the basics), for cap_copies."""
    return torch.tensor([v in UNLIMITED for v in vocab], dtype=torch.bool, device=dev)


def cap_copies(ex: torch.Tensor, seen_c: torch.Tensor, unlimited: torch.Tensor, sub: torch.Tensor | None = None):
    """(B, V) float64 expected copies, capped at what the rules leave unseen: 4 minus the seen copies (minus sub, the
    known hand copies, for the hand zone), basics unlimited; the excess is spread over the cards still under their cap
    in proportion to their mass until nothing is over. The net's softmax knows no copy limit and, off its training
    distribution, piles a library's mass onto one card. Java twin: OppNetEstimate.capCopies, the same arithmetic."""
    cap = MAX_COPIES - seen_c.double() - (sub.double() if sub is not None else 0.0)
    cap = torch.where(unlimited.unsqueeze(0), torch.full_like(cap, float("inf")), cap.clamp(min=0.0))
    for _ in range(ex.shape[1]):
        over = ex > cap
        excess = torch.where(over, ex - cap, torch.zeros_like(ex)).sum(1)
        ex = torch.where(over, cap, ex)
        if not bool((excess > 0).any()):
            break
        free = (ex > 0) & (ex < cap)
        room = torch.where(free, ex, torch.zeros_like(ex)).sum(1)
        f = torch.where(room > 0, 1.0 + excess / room.clamp(min=1e-300), torch.ones_like(room))
        ex = torch.where(free, ex * f.unsqueeze(1), ex)
    return ex


def expected_copies(net, seen, scal, n_unseen, V, dev, known=None, add_known=False, unlimited=None):
    """(B, V) float64 expected unseen copies: float32 softmax times the unseen count, capped by the copy limit
    (cap_copies; unlimited is unlimited_mask of the vocabulary and is required), CUTOFF applied, and the rows sorted
    heaviest first with ties in vocabulary order (stable sort of the negation). known (B, K) ids: the net's known-hand
    input; add_known (the hand zone): the known copies are added AFTER the cutoff, exactly."""
    if unlimited is None:
        raise ValueError("expected_copies needs unlimited (unlimited_mask(vocab)): the copy cap is not optional")
    with torch.no_grad():
        kc = counts(known, V) if known is not None else None
        sc = counts(seen, V)
        p = torch.softmax(net(sc, scal_norm(scal), kc if net.known else None), 1)
        ex = p.double() * n_unseen.double().unsqueeze(1)
        ex = cap_copies(ex, sc, unlimited, kc if add_known else None)
        ex = torch.where(ex < CUTOFF, torch.zeros_like(ex), ex)
        if add_known:
            ex = ex + kc.double()
        neg, order = torch.sort(-ex, dim=1, stable=True)
        d = (ex > 0).sum(1)
    return order, -neg, d


# ------------------------------------------------------------------ the counted estimator (no net)

COUNTED_EPS = 0.3
TURN_BANDS = 16                       # turns 1..15 each a band, then 16 and later as one
RETAIN_SHRINK = 50.0                  # prior strength, in copies, pulling a card's hand retention toward its class rate
# The encoder stores the turn as turn / 50 (StateEncoder: `s[2] = turn / 50f`), and scal_norm divides that by the turn's
# SCAL_DIV, so the turn number is the normalised scalar times this. Stored in every counted checkpoint and export.
TURN_MULT = float(SCAL_DIV[SCALARS.index("turn")] * 50)
CARD_KINDS = ("land", "instant/flash", "creature", "planeswalker", "sorcery/other")
MV_CLASSES = 7                        # mana value 0..5, then 6 and more
N_CLASSES = len(CARD_KINDS) * MV_CLASSES


def coarse_band(t0: torch.Tensor) -> torch.Tensor:
    """0-based turn band -> coarse band: turns 1-4, 5-9, 10 and later. A card's own retention is counted per coarse band
    (its copies are too few for sixteen), the class's per band."""
    return (t0 >= 4).long() + (t0 >= 9).long()


def turn_band(scal_normalised: torch.Tensor, turn_mult: float, tb: int) -> torch.Tensor:
    """(B,) 0-based turn band from the normalised scalars; Java's OppNetEstimate.countedTurn rounds the same product."""
    t = torch.round(scal_normalised[:, SCALARS.index("turn")] * turn_mult).long()
    return t.clamp(1, tb) - 1


def card_classes(vocab: list[str], catalog: Path) -> np.ndarray:
    """(V,) class per vocabulary card: kind (CARD_KINDS) x mana value, from the catalog's segment (cost | type | text).
    A split or double-faced card is found under each face's name too."""
    seg = {}
    for e in json.load(open(catalog, encoding="utf-8")):
        nm, sg = str(e.get("name", "")).lower().strip('"'), e.get("segment")
        if isinstance(sg, str):
            seg.setdefault(nm, sg)
            for face in nm.split(" // "):
                seg.setdefault(face, sg)

    def kind(n):
        p = seg.get(n, "").split("|")
        typ, text = (p[1].lower() if len(p) > 1 else ""), (p[2].lower() if len(p) > 2 else "")
        return (0 if "land" in typ else 1 if ("instant" in typ or "flash" in text) else 2 if "creature" in typ
                else 3 if "planeswalker" in typ else 4)

    def mv(n):
        t = seg.get(n, "").split("|")[0].replace("{", " ").replace("}", " ").split()
        return min(MV_CLASSES - 1, sum(int(x) if x.isdigit() else (1 if x.upper() in "WUBRGC" else 0) for x in t))

    return np.array([kind(n) * MV_CLASSES + mv(n) for n in vocab], np.int64)


class CountedEstimator(nn.Module):
    """PoolNet's interface with no learned weights: a posterior over recorded decklists (pool), times a counted per-card
    hand retention (hand). forward returns LOG-probabilities, so expected_copies' softmax gives back the distribution and
    the backfill, the copy cap and the parity tools run on it unchanged.

    Each list L_d is smoothed with the lists' card marginal m, Ls_d = L_d + eps m, so a card off every list costs a list
    likelihood but never zeroes it. The revealed cards (seen plus the known hand: both are copies of the list) score each
    list as a multinomial draw from Ls_d / |Ls_d|; with a uniform prior that is the posterior w. The unseen pool is the
    posterior mean of each list's remainder, sum_d w_d (Ls_d - seen) / (|Ls_d| - |seen|). The hand is that remainder less
    the known hand copies, times each card's retention at this turn (the share of its unseen copies sitting in the
    hand, counted on training rows): the hand net's question answered by counting.

    The log-likelihood is computed as obs . delta_d - |obs| log |Ls_d| with delta_dc = log Ls_dc - log(eps m_c), which is
    zero off the list: the dropped term obs . log(eps m) is the same for every list and cancels in the softmax. Java
    (OppNetEstimate, OPPCNT1) computes the same form sparsely."""

    def __init__(self, lists: torch.Tensor, eps: float, retention: torch.Tensor | None, turn_mult: float, tb: int):
        super().__init__()
        self.known = True
        self.eps, self.turn_mult, self.tb = float(eps), float(turn_mult), int(tb)
        L = torch.as_tensor(lists, dtype=torch.float32)
        m = L.sum(0) + 0.5
        m = m / m.sum()
        em = self.eps * m
        self.register_buffer("L", L)
        self.register_buffer("m", m)
        self.register_buffer("em", em)
        self.register_buffer("ltot", L.sum(1) + em.sum())
        self.register_buffer("delta", torch.where(L > 0, torch.log(L + em) - torch.log(em), torch.zeros_like(L)))
        self.register_buffer("R", None if retention is None else torch.as_tensor(retention, dtype=torch.float32))

    @property
    def is_hand(self) -> bool:
        return self.R is not None

    def forward(self, seen_counts, scalars, known_counts=None):
        kn = torch.zeros_like(seen_counts) if known_counts is None else known_counts
        obs = seen_counts + kn
        ll = obs @ self.delta.T - obs.sum(1, keepdim=True) * torch.log(self.ltot).unsqueeze(0)
        w = torch.softmax(ll, 1)
        a = w / (self.ltot.unsqueeze(0) - seen_counts.sum(1, keepdim=True)).clamp(min=1.0)
        A = a.sum(1, keepdim=True)
        rem = a @ self.L + A * self.em.unsqueeze(0) - A * seen_counts
        if self.is_hand:
            rem = (rem - kn).clamp(min=1e-9) * self.R[turn_band(scalars, self.turn_mult, self.tb)]
        else:
            rem = rem.clamp(min=1e-9)
        return torch.log(rem) - torch.log(rem.sum(1, keepdim=True))


def counted_from_ck(ck: dict, lists=None) -> CountedEstimator:
    return CountedEstimator(ck["lists"] if lists is None else lists, ck["eps"], ck["retention"], ck["turn_mult"],
                            ck["tb"])


def retention_tables(num, den, cnum, cden, cls: torch.Tensor) -> torch.Tensor:
    """(TB, V) hand retention from counts: num/den (TB, K) hidden-hand / unseen-minus-known copies per turn band and
    class, cnum/cden (3, V) per card and coarse band. A card's rate is shrunk toward its class's at the same coarse band,
    then given the class's shape across the fine bands: card_rate[coarse] x class_rate[band] / class_rate[coarse]."""
    tb = num.shape[0]
    band = coarse_band(torch.arange(tb, device=num.device))
    ret_t = (num + 0.5) / (den + 1.0)                                                     # (TB, K)
    cls_num = torch.stack([num[band == c].sum(0) for c in range(3)])
    cls_den = torch.stack([den[band == c].sum(0) for c in range(3)])
    cls_rate = ((cls_num + 0.5) / (cls_den + 1.0))[:, cls]                               # (3, V)
    card_rate = (cnum + RETAIN_SHRINK * cls_rate) / (cden + RETAIN_SHRINK)                # (3, V)
    return (card_rate[band] * ret_t[:, cls] / cls_rate[band]).float()


def _rows_of(paths: list[Path]) -> dict:
    """The arrays `counted` reads, of one built npz or of several concatenated in order (a collection built a chunk at a
    time, each chunk later backfilled from its own file)."""
    keys = ("meta", "hand", "known", "unseen", "scalars", "seen")
    zs = [np.load(p, allow_pickle=False) for p in paths]
    if len(zs) == 1:
        return zs[0]
    out = {}
    for k in keys:
        # meta as built, batch index included: a game's fold is a function of (batch, game), and backfill, reading
        # one chunk's file, must compute the same fold for the row as the count did, or the row is estimated from
        # counts that include itself. Games of different chunks sharing a key only share a fold.
        parts = [z[k] for z in zs]
        widths = {x.shape[1] for x in parts if x.ndim == 2}
        if len(widths) > 1:
            raise SystemExit(f"{k}: the chunks were built with different widths {sorted(widths)}")
        out[k] = np.concatenate(parts)
    return out


def counted(a) -> None:
    """The counted estimator's fold checkpoints: the lists are every recorded deck of --vocab (the opponent's own list
    among them: most decks met have been met before), the hand retention counted on the rows outside each fold -- one
    sequential pass, per-fold counts, a fold's table = all counts minus its own. Then fold 0's held-out NLL next to the
    nets' (--compare)."""
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    fh = open(a.out / "counted.log", "a", encoding="utf-8")
    log("counted " + " ".join(f"--{k.replace('_', '-')}={v}" for k, v in vars(a).items() if k != "cmd"), fh)
    vocab = read_vocab(a.vocab)
    V = len(vocab)
    lists = torch.from_numpy(read_decks(a.vocab, vocab))
    if not len(lists):
        raise SystemExit(f"{a.vocab} records no decks: the counted pool has no lists to weigh")
    cls_np = card_classes(vocab, a.catalog)
    cls = torch.from_numpy(cls_np).to(dev)
    log(f"counted estimator: {len(lists)} lists, vocabulary {V}, eps {a.eps}, {a.folds} folds, turn x {TURN_MULT:g}, "
        f"{TURN_BANDS} turn bands; classes " + ", ".join(f"{k} {int((cls_np // MV_CLASSES == i).sum())}"
                                                          for i, k in enumerate(CARD_KINDS)), fh)
    z = _rows_of(a.data)
    meta = z["meta"]
    gkey = meta[:, 0] * 1_000_000 + meta[:, 1]
    fold = (np.abs((gkey * 2654435761) % 1_000_003) % a.folds).astype(np.int64)
    hand_np = z["hand"]
    has = (hand_np >= 0).any(1)
    outs = [a.out / f"{p}{f}.pt" for p in ("fold", "hand_fold") for f in range(a.folds)] + [a.out / "all.pt",
                                                                                            a.out / "hand_all.pt"]
    if all(p.exists() for p in outs) and not a.force:
        log(f"{a.out}: every checkpoint present, counting skipped (--force recounts)", fh)
    else:
        known_np, unseen_np, scal_np = z["known"], z["unseen"], z["scalars"]
        rows = np.flatnonzero(has)
        K = N_CLASSES
        onehot = torch.zeros(V, K, device=dev)
        onehot[torch.arange(V, device=dev), cls] = 1.0
        num = torch.zeros(a.folds * TURN_BANDS, K, device=dev, dtype=torch.float64)   # hidden-hand copies
        den = torch.zeros_like(num)                                                   # unseen-minus-known copies
        cnum = torch.zeros(a.folds * 3, V, device=dev, dtype=torch.float64)
        cden = torch.zeros_like(cnum)
        # *** A CHUNK IS SIZED BY THE VOCABULARY. *** Each chunk materialises rows x V count matrices on the device; at
        # a fixed row count a four-format vocabulary overflowed the GPU next to a running collection, Windows paged its
        # memory to the host, and the count crawled. The result does not depend on the chunking.
        step = a.chunk if a.chunk > 0 else max(1_000, (1 << 30) // (8 * V))
        log(f"  counting {len(rows):,} rows with a hand in chunks of {step:,}", fh)
        t0 = time.time()
        for s in range(0, len(rows), step):
            b = rows[s:s + step]
            g = lambda arr: torch.from_numpy(arr[b].astype(np.int64)).to(dev)
            kn = counts(g(known_np), V)
            hid = (counts(g(hand_np), V) - kn).clamp(min=0)
            u = (counts(g(unseen_np), V) - kn).clamp(min=0)
            t = turn_band(scal_norm(torch.from_numpy(scal_np[b]).to(dev)), TURN_MULT, TURN_BANDS)
            f = torch.from_numpy(fold[b]).to(dev)
            num.index_add_(0, f * TURN_BANDS + t, (hid @ onehot).double())
            den.index_add_(0, f * TURN_BANDS + t, (u @ onehot).double())
            cnum.index_add_(0, f * 3 + coarse_band(t), hid.double())
            cden.index_add_(0, f * 3 + coarse_band(t), u.double())
            if (s // step) % 10 == 9 or s + step >= len(rows):
                log(f"  counted {min(s + step, len(rows)):,}/{len(rows):,} rows with a hand, {time.time() - t0:.0f}s", fh)
        num, den = num.view(a.folds, TURN_BANDS, K), den.view(a.folds, TURN_BANDS, K)
        cnum, cden = cnum.view(a.folds, 3, V), cden.view(a.folds, 3, V)
        base = dict(kind="counted", vocab=vocab, V=V, n_scalars=len(SCALARS), known=True, folds=a.folds,
                    eps=float(a.eps), lists=lists, turn_mult=TURN_MULT, tb=TURN_BANDS, data=str(a.data))
        for f in list(range(a.folds)) + [-1]:
            keep = [i for i in range(a.folds) if i != f]
            R = retention_tables(num[keep].sum(0), den[keep].sum(0), cnum[keep].sum(0), cden[keep].sum(0), cls).cpu()
            tag = "all" if f < 0 else f"fold{f}"
            torch.save(dict(base, role="pool", fold=f, retention=None), a.out / f"{tag}.pt")
            torch.save(dict(base, role="hand", fold=f, retention=R), a.out / f"hand_{tag}.pt")
            if f < 0:
                for k, nm in enumerate(CARD_KINDS):
                    r = R[:, cls_np // MV_CLASSES == k].mean(1)
                    log(f"  retention, {nm:14s} turns 3 / 6 / 10: {r[2]:.2f} / {r[5]:.2f} / {r[9]:.2f}", fh)
        log(f"wrote {a.out}: fold{{0..{a.folds - 1}}}.pt, hand_fold*.pt, all.pt, hand_all.pt", fh)
    if a.compare is None:
        return
    # fold 0 held out: the counted checkpoints next to the nets on the same rows
    rng = np.random.default_rng(0)
    rows_p = np.sort(rng.choice(np.flatnonzero(fold == 0), a.eval_rows, replace=False))
    rows_h = np.sort(rng.choice(np.flatnonzero((fold == 0) & has), a.eval_rows, replace=False))
    for role, rows_e, pre in (("pool", rows_p, ""), ("hand", rows_h, "hand_")):
        models = {"counted": load_net(a.out / f"{pre}fold0.pt", dev)[0],
                  "net": load_net(a.compare / f"{pre}fold0.pt", dev)[0]}
        tot = {k: 0.0 for k in models}
        n = 0
        # an npz member is read whole on every access: take this role's rows of each column once
        ev = {k: z[k][rows_e] for k in ("seen", "known", "unseen", "hand", "scalars")}
        with torch.no_grad():
            for s in range(0, len(rows_e), a.eval_batch):
                b = slice(s, s + a.eval_batch)
                g = lambda k: torch.from_numpy(ev[k][b].astype(np.int64)).to(dev)
                seen, kn = counts(g("seen"), V), counts(g("known"), V)
                sc = scal_norm(torch.from_numpy(ev["scalars"][b]).to(dev))
                y = counts(g("unseen"), V) if role == "pool" else (counts(g("hand"), V) - kn).clamp(min=0)
                live = y.sum(1) > 0
                for k, net in models.items():
                    lp = torch.log_softmax(net(seen, sc, kn if net.known else None), 1)
                    tot[k] += float(nll_per_card(lp, y)[live].sum())
                n += int(live.sum())
                log(f"  {role} {min(s + a.eval_batch, len(rows_e)):,}/{len(rows_e):,} rows: "
                    + " | ".join(f"{k} {v / max(n, 1):.4f}" for k, v in tot.items()), fh)
        log(f"FOLD 0 held out, {role}: NLL per {'unseen' if role == 'pool' else 'hidden hand'} card over {n:,} rows: "
            + " | ".join(f"{k} {v / max(n, 1):.4f}" for k, v in tot.items()), fh)


def load_net(path: Path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get("kind") == "counted":
        return counted_from_ck(ck).to(dev).eval(), ck
    net = PoolNet(ck["V"], ck["n_scalars"], ck["hidden"], ck.get("known", False)).to(dev)
    net.load_state_dict(ck["state"])
    return net.eval(), ck


def parity(a) -> None:
    """Python fill_weighted vs Java ZoneEncode.fillWeighted (FillWeightedParity) on estimator outputs plus edge cases."""
    import subprocess
    dev = torch.device(a.device)
    vocab = read_vocab(a.vocab)
    V = len(vocab)
    gidx = global_rows(vocab, a.card_index)
    z = np.load(a.data, allow_pickle=False)
    net, _ = load_net(a.model, dev)
    rng = np.random.default_rng(0)
    early = np.flatnonzero(z["meta"][:, 3] <= 2)
    pick = np.r_[rng.choice(len(z["meta"]), a.cases // 2, replace=False), rng.choice(early, a.cases // 2, replace=False)]
    seen = torch.from_numpy(z["seen"][pick].astype(np.int64)).to(dev)
    unseen = z["unseen"][pick]
    scal = torch.from_numpy(z["scalars"][pick]).to(dev)
    kn = torch.from_numpy(z["known"][pick].astype(np.int64)).to(dev) if net.known else None
    order, vals, d = expected_copies(net, seen, scal, torch.from_numpy((unseen >= 0).sum(1)).to(dev), V, dev, kn,
                                     unlimited=unlimited_mask(vocab, dev))
    order, vals, d = order.cpu().numpy(), vals.cpu().numpy(), d.cpu().numpy()
    cases = []                                                # (name -> value) maps, in vocabulary order
    for r in range(len(pick)):
        cases.append({vocab[order[r, i]]: float(vals[r, i]) for i in range(int(d[r]))})
    # edge cases: ties (name order decides), exact 1.0 (h = 0, stored as nothing), sub-normal tail p, big counts
    cases.append({vocab[i]: 1.0 for i in range(70)})
    cases.append({vocab[i]: 0.25 * (1 + i % 4) for i in range(100)})
    cases.append({**{vocab[i]: 4.0 for i in range(59)}, **{vocab[100 + i]: 0.001 + 1e-7 * i for i in range(300)}})
    cases.append({vocab[i]: 1e-3 * (i + 1) for i in range(61)})
    cases.append({vocab[i]: 60.0 / 7 for i in range(7)})
    tmp = Path(a.work)
    tmp.mkdir(parents=True, exist_ok=True)
    with open(tmp / "fw_in.tsv", "w", encoding="utf-8", newline="") as f:
        for c, m in enumerate(cases):
            for name, v in m.items():
                f.write(f"{c}\t{name}\t{v!r}\n")
    jar = glob.glob(os.path.join(os.environ.get("FORGE_HOME", r"C:\Users\Nadav\Documents\Forge-2.0.14"),
                                 "*jar-with-dependencies.jar"))[0]
    subprocess.run([a.java, "-cp", f"{ROOT / 'forge-bridge' / 'out'};{jar}", "forge.azbridge.FillWeightedParity",
                    str(a.card_index.resolve()), str((tmp / "fw_in.tsv").resolve()), str((tmp / "fw_out.tsv").resolve())],
                   check=True)
    java = {}
    for l in open(tmp / "fw_out.tsv", encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        java[int(f[0])] = f[1:]
    pad = int(open(a.card_index, encoding="utf-8").readline().split()[-1])
    bad, tails = 0, 0
    vpos = {n: i for i, n in enumerate(vocab)}
    for c, m in enumerate(cases):
        ids = np.array([vpos[n] for n in m], np.int64)
        v = np.array(list(m.values()), np.float64)
        o = np.argsort(-v, kind="stable")                     # m is in vocabulary order, so ties fall by name
        rows, h, t = fill_weighted(ids[o][None], v[o][None], np.array([len(v)]), gidx)
        py_rows = ",".join(str(x if x >= 0 else pad) for x in rows[0])
        py_w = ",".join(str(int(x)) for x in h[0].view(np.int32))
        py_tr = ",".join(str(x) for x in t[1]) if t else ""
        py_tp = ",".join(str(int(x)) for x in t[2].view(np.int32)) if t else ""
        tails += t is not None
        jr, jw, jtr, jtp = (java[c] + ["", "", "", ""])[:4]
        if (py_rows, py_w, py_tr, py_tp) != (jr, jw, jtr, jtp):
            bad += 1
            if bad <= 3:
                print(f"case {c} MISMATCH rows {py_rows == jr} w {py_w == jw} tail {py_tr == jtr} p {py_tp == jtp}",
                      flush=True)
    print(f"parity: {len(cases)} cases ({tails} with a tail), {bad} mismatched", flush=True)
    if bad:
        raise SystemExit(1)


def estimate_zone(nets, fold, seen_np, scal_np, count, V, gidx, lut, dev, batch, slot0, known_np=None,
                  add_known=False, unlimited=None):
    """One weighted zone (MAX_LIB slots + tail) for every row: each row scored by its fold's net, expected copies =
    softmax x count, through fill_weighted. Returns local card ids (n, MAX_LIB), the weight entries (slot index
    slot0 + j, h, per-row counts) and the tail entries (local ids, p, per-row counts), each row's entries contiguous
    and in row order."""
    n = len(count)
    zone = np.zeros((n, MAX_LIB), np.int64)
    w_idx, w_val, w_nnz = [], [], np.zeros(n, np.int32)
    t_idx, t_p, t_nnz = [], [], np.zeros(n, np.int32)
    ntail = 0
    for s in range(0, n, batch):
        e = min(n, s + batch)
        seen = torch.from_numpy(seen_np[s:e]).to(dev)
        scal = torch.from_numpy(scal_np[s:e]).to(dev)
        nu = torch.from_numpy(count[s:e]).to(dev)
        fo = torch.from_numpy(fold[s:e]).to(dev)
        kn = torch.from_numpy(known_np[s:e].astype(np.int64)).to(dev) if known_np is not None else None
        order = torch.empty((e - s, V), dtype=torch.long, device=dev)
        vals = torch.empty((e - s, V), dtype=torch.float64, device=dev)
        d_ = torch.empty(e - s, dtype=torch.long, device=dev)
        for f in nets:
            m = fo == f
            if m.any():
                o, v, c = expected_copies(nets[f], seen[m], scal[m], nu[m], V, dev,
                                          None if kn is None else kn[m], add_known, unlimited=unlimited)
                order[m], vals[m], d_[m] = o, v, c
        d_ = d_.cpu().numpy()
        has_tail = d_ > MAX_LIB
        rows, h, _ = fill_weighted(order[:, :MAX_LIB].cpu().numpy(), vals[:, :MAX_LIB].cpu().numpy(),
                                   np.where(has_tail, 0, d_), gidx)                  # heads; tails below
        if has_tail.any():
            tr = np.flatnonzero(has_tail)
            trt = torch.from_numpy(tr).to(dev)
            r2, h2, (t2r, tg, tp, tn) = fill_weighted(order[trt].cpu().numpy(), vals[trt].cpu().numpy(), d_[tr],
                                                      gidx)
            rows[tr], h[tr] = r2, h2
            t_idx.append(lut[tg].astype(np.int16))                    # tr ascending: rows stay in order
            t_p.append(tp.astype(np.float16))
            t_nnz[s + tr[t2r]] = tn
            ntail += len(tr)
        zone[s:e] = np.where(rows >= 0, lut[np.clip(rows, 0, None)], 0)
        # row-major nonzero keeps each row's entries contiguous and in row order, as the per-row layout requires
        nzr, nzc = np.nonzero(h)
        w_idx.append((slot0 + nzc).astype(np.int16))
        w_val.append(h[nzr, nzc].astype(np.float16))
        w_nnz[s:e] = np.count_nonzero(h, axis=1)
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    return (zone, cat(w_idx, np.int16), cat(w_val, np.float16), w_nnz, cat(t_idx, np.int16), cat(t_p, np.float16),
            t_nnz, ntail)


def fold_nets(models: Path, prefix: str, folds: int, vocab, dev) -> dict:
    nets = {}
    for f in range(folds):
        nets[f], ck = load_net(models / f"{prefix}fold{f}.pt", dev)
        assert ck["fold"] == f and ck["folds"] == folds and ck["vocab"] == vocab, f"{prefix}fold{f}.pt does not match"
    if len({n.known for n in nets.values()}) != 1:
        raise SystemExit(f"{models}: the {prefix}fold models disagree on the known-hand input")
    return nets


def backfill(a) -> None:
    """Append the cross-fitted estimate of the opponent's library zone to every row of every built batch."""
    if a.target == "hand":
        return backfill_hand(a)
    dev = torch.device(a.device)
    vocab = read_vocab(a.vocab)
    V = len(vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    gidx = global_rows(vocab, a.card_index)
    z = np.load(a.data, allow_pickle=False)
    batches = [str(b) for b in z["batches"]]
    nets = fold_nets(a.models, "", a.folds, vocab, dev)
    for bi, d in enumerate(batches):
        dd = Path(d)
        if (dd / "est_meta.json").exists() and not a.force:
            log(f"{d}: done, skipped")
            continue
        t0 = time.time()
        ft = batch_features(d, vidx, last_only=False)
        n = ft["n"]
        gkey = bi * 1_000_000 + ft["game"].astype(np.int64)
        fold = (np.abs((gkey * 2654435761) % 1_000_003) % a.folds).astype(np.int64)
        # local card table: the batch's own, plus every estimated card it lacks, appended
        tab = [l for l in (dd / "card_table.txt").read_text(encoding="utf-8").splitlines()]
        g2l, top = {}, 0
        for l in tab:
            if not l.startswith("#"):
                f_ = l.split("\t")
                top = max(top, int(f_[0]))
                if f_[2]:
                    g2l.setdefault(int(f_[1]), int(f_[0]))
        added = []
        for v_, g in enumerate(gidx):
            if int(g) not in g2l:
                top += 1
                g2l[int(g)] = top
                added.append(f"{top}\t{g}\t{vocab[v_]}")
        lut = np.zeros(int(gidx.max()) + 1, np.int64)                 # global -> local, 0 = the local pad
        for g, l_ in g2l.items():
            if g < len(lut):
                lut[g] = l_
        _nz = int(json.loads((dd / "format.json").read_text()).get("num_lib_zones", NUM_LIB))
        lib_est = np.load(dd / "lib_card.npy").reshape(n, _nz * MAX_LIB)[:, :NUM_LIB * MAX_LIB].copy()
        n_unseen = (ft["unseen"] >= 0).sum(1)
        lib_est[:, MAX_LIB:], w_idx, w_val, w_nnz, t_idx, t_p, t_nnz, ntail = estimate_zone(
            nets, fold, ft["seen"], ft["scal"], n_unseen, V, gidx, lut, dev, a.batch, MAX_LIB, ft["known"],
            unlimited=unlimited_mask(vocab, dev))
        assert (lib_est[:, MAX_LIB:][lib_est[:, MAX_LIB:] != 0] > 0).all()
        np.save(dd / "lib_card_est.npy", lib_est.reshape(-1).astype(np.int16))
        np.save(dd / "lib_w_est_idx.npy", w_idx)
        np.save(dd / "lib_w_est_val.npy", w_val)
        np.save(dd / "lib_w_est_nnz.npy", w_nnz)
        np.save(dd / "lib_tail_est_idx.npy", t_idx)
        np.save(dd / "lib_tail_est_p.npy", t_p)
        np.save(dd / "lib_tail_est_nnz.npy", t_nnz)
        with open(dd / "card_table_est.txt", "w", encoding="utf-8", newline="") as f:
            f.write("\n".join(tab + added) + "\n")
        json.dump({"models": str(a.models), "folds": a.folds, "batch_index": bi, "cutoff": CUTOFF,
                   "rows": n, "tail_rows": ntail, "added_cards": len(added), "vocab": str(a.vocab),
                   "columns": ["lib_card_est", "lib_w_est_*", "lib_tail_est_*", "card_table_est.txt"]},
                  open(dd / "est_meta.json", "w"), indent=1)
        log(f"{d}: {n:,} rows, {ntail:,} with a tail, {len(added)} cards appended to the table, "
            f"{time.time() - t0:.0f}s")


def backfill_hand(a) -> None:
    """The cross-fitted estimate of the opponent's HAND as a third weighted zone after the estimate view's two.

    Written as the 3-zone grid the estimate_hand view reads whole: lib3_card_est (my library, their unseen-pool
    estimate, their hand estimate), lib3_w_est_* (both estimated zones' weights, per row), and the hand zone's own
    tail (hand_tail_est_*); the pool zone's tail stays lib_tail_est_*. Expected copies = softmax x the opponent's hand
    size, which is public. Card ids are locals of card_table_est.txt, which the pool backfill already extended by
    every vocabulary card, so the hand zone needs no table of its own.
    """
    dev = torch.device(a.device)
    vocab = read_vocab(a.vocab)
    V = len(vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    gidx = global_rows(vocab, a.card_index)
    z = np.load(a.data, allow_pickle=False)
    batches = [str(b) for b in z["batches"]]
    nets = fold_nets(a.models, "hand_", a.folds, vocab, dev)
    hs = SCALARS.index("opp_hand_size")
    for bi, d in enumerate(batches):
        dd = Path(d)
        if not (dd / "est_meta.json").exists():
            raise SystemExit(f"{d}: no pool estimate (est_meta.json); run the pool backfill first")
        if (dd / "hand_est_meta.json").exists() and not a.force:
            log(f"{d}: done, skipped")
            continue
        t0 = time.time()
        ft = batch_features(d, vidx, last_only=False)
        n = ft["n"]
        gkey = bi * 1_000_000 + ft["game"].astype(np.int64)
        fold = (np.abs((gkey * 2654435761) % 1_000_003) % a.folds).astype(np.int64)
        g2l = {}
        for l in (dd / "card_table_est.txt").read_text(encoding="utf-8").splitlines():
            if not l.startswith("#"):
                f_ = l.split("\t")
                if f_[2]:
                    g2l.setdefault(int(f_[1]), int(f_[0]))
        assert all(int(g) in g2l for g in gidx), f"{d}: card_table_est.txt lacks vocabulary cards"
        lut = np.zeros(int(gidx.max()) + 1, np.int64)
        for g, l_ in g2l.items():
            if g < len(lut):
                lut[g] = l_
        # the encoder records opp_hand_size as count / 10; checked against the true hand, which is never an input
        count = np.rint(ft["scal"][:, hs].astype(np.float64) * 10).astype(np.int64)
        lab = (ft["hand"] >= 0).sum(1)
        ok = lab < MAX_HAND
        bad = float((count[ok] != lab[ok]).mean()) if ok.any() else 0.0
        assert bad < 1e-3, f"{d}: hand size from the scalar disagrees with the true hand on {bad:.2%} of rows"
        known_on = next(iter(nets.values())).known
        n_known = (ft["known"] >= 0).sum(1)
        if known_on and (n_known > count).any():
            # The known-hand record can keep a stale entry for a card that went back to hand and left again (a
            # self-bouncing permanent), so a row may list more known cards than the hand holds. The excess is dropped
            # from the END of the row's known list and counted; a share above the guard means the record is broken.
            over = np.nonzero(n_known > count)[0]
            assert len(over) <= max(10, n // 10000), f"{d}: {len(over)} rows list more known cards than the hand holds"
            for r_ in over:
                keep = np.nonzero(ft["known"][r_] >= 0)[0][:count[r_]]
                row = np.full_like(ft["known"][r_], -1)
                row[:len(keep)] = ft["known"][r_][keep]
                ft["known"][r_] = row
            n_known = (ft["known"] >= 0).sum(1)
            log(f"{d}: {len(over)} row(s) listed more known cards than the hand holds; excess dropped")
        hz, hw_idx, hw_val, hw_nnz, ht_idx, ht_p, ht_nnz, ntail = estimate_zone(
            nets, fold, ft["seen"], ft["scal"], count - n_known if known_on else count, V, gidx, lut, dev, a.batch,
            NUM_LIB * MAX_LIB, ft["known"], add_known=known_on, unlimited=unlimited_mask(vocab, dev))
        lib = np.load(dd / "lib_card_est.npy").reshape(n, NUM_LIB * MAX_LIB)
        # zones a native corpus recorded after the hand zone (-Daz.topzones: the known tops) are not estimates: they
        # ride through unchanged, unweighted. Their card ids are recorded locals, which card_table_est.txt keeps (it
        # extends the recorded table, never renumbers it).
        _nz = int(json.loads((dd / "format.json").read_text()).get("num_lib_zones", NUM_LIB))
        extra = (np.load(dd / "lib_card.npy").reshape(n, _nz * MAX_LIB)[:, 3 * MAX_LIB:] if _nz > 3
                 else np.zeros((n, 0), np.int16))
        np.save(dd / "lib3_card_est.npy", np.concatenate([lib, hz, extra], 1).reshape(-1).astype(np.int16))
        # merge the two zones' weight entries per row: the pool's first, then the hand's (a stable sort on the row)
        pw_nnz = np.load(dd / "lib_w_est_nnz.npy").astype(np.int64)
        r_all = np.concatenate([np.repeat(np.arange(n), pw_nnz), np.repeat(np.arange(n), hw_nnz.astype(np.int64))])
        o = np.argsort(r_all, kind="stable")
        np.save(dd / "lib3_w_est_idx.npy", np.concatenate([np.load(dd / "lib_w_est_idx.npy"), hw_idx])[o])
        np.save(dd / "lib3_w_est_val.npy", np.concatenate([np.load(dd / "lib_w_est_val.npy"), hw_val])[o])
        np.save(dd / "lib3_w_est_nnz.npy", (pw_nnz + hw_nnz).astype(np.int32))
        np.save(dd / "hand_tail_est_idx.npy", ht_idx)
        np.save(dd / "hand_tail_est_p.npy", ht_p)
        np.save(dd / "hand_tail_est_nnz.npy", ht_nnz)
        json.dump({"models": str(a.models), "folds": a.folds, "batch_index": bi, "cutoff": CUTOFF, "rows": n,
                   "tail_rows": ntail, "vocab": str(a.vocab), "known_hand": bool(known_on),
                   "rows_with_known": int((n_known > 0).sum()),
                   "columns": ["lib3_card_est", "lib3_w_est_*", "hand_tail_est_*"]},
                  open(dd / "hand_est_meta.json", "w"), indent=1)
        log(f"{d}: {n:,} rows, {ntail:,} hand tails, mean hand size {count.mean():.2f}, {time.time() - t0:.0f}s")


def export(a) -> None:
    """One estimator net for Java (OppNetEstimate): little-endian, magic OPPNET1 (input: seen V, scalars S) or OPPNET2
    (seen V, known-hand V, scalars S), then V, S, H; the scalar names and their divisors; the vocabulary; then W1 (H, in),
    b1, W2 (H, H), b2, W3 (V, H), b3 as float32."""
    net, ck = load_net(a.model, torch.device("cpu"))
    if ck.get("kind") == "counted":
        write_oppcnt(net, ck, a.out)
        log(f"exported {a.model} (counted {ck['role']}, V {ck['V']}, {len(net.L)} lists) -> {a.out}")
        return
    write_oppnet(net, ck, a.out)
    log(f"exported {a.model} ({ck.get('target', 'pool')}, V {ck['V']}, H {ck['hidden']}) -> {a.out}")


def write_oppcnt(net: CountedEstimator, ck: dict, out: Path) -> None:
    """A counted estimator for Java (OppNetEstimate), little-endian: magic OPPCNT1, then V, S, role (0 pool, 1 hand); the
    scalar names and divisors and the vocabulary as OPPNET writes them; D, eps (float32), the marginal m (V float32, the
    model's own buffer, so Java smooths with the numbers Python did); each list sparse as nnz, nnz card ids, nnz copies
    (float32); then the turn bands TB (0 for the pool), the turn multiplier (float32) and, for the hand, the retention
    (TB, V) float32, band-major."""
    import struct
    vocab = ck["vocab"]
    V, S = ck["V"], ck["n_scalars"]
    assert S == len(SCALARS) == len(SCAL_DIV) and len(vocab) == V == net.L.shape[1]
    assert net.is_hand == (ck["role"] == "hand"), "a counted checkpoint's role and retention disagree"
    L = net.L.detach().cpu().numpy()
    with open(out, "wb") as f:
        f.write(b"OPPCNT1\0")
        f.write(struct.pack("<iii", V, S, 1 if net.is_hand else 0))
        for name, dv in zip(SCALARS, SCAL_DIV):
            b = name.encode("utf-8")
            f.write(struct.pack("<i", len(b)) + b + struct.pack("<f", dv))
        for name in vocab:
            b = name.encode("utf-8")
            f.write(struct.pack("<i", len(b)) + b)
        f.write(struct.pack("<if", len(L), net.eps))
        f.write(net.m.detach().cpu().numpy().astype("<f4").tobytes())
        for row in L:
            nz = np.flatnonzero(row)
            f.write(struct.pack("<i", len(nz)) + nz.astype("<i4").tobytes() + row[nz].astype("<f4").tobytes())
        f.write(struct.pack("<if", net.tb if net.is_hand else 0, net.turn_mult))
        if net.is_hand:
            assert tuple(net.R.shape) == (net.tb, V)
            f.write(net.R.detach().cpu().numpy().astype("<f4").tobytes())


def write_oppnet(net, ck, out: Path) -> None:
    """A PoolNet in the OPPNET layout (export's docstring), written to out."""
    import struct
    vocab = ck["vocab"]
    V, S, H = ck["V"], ck["n_scalars"], ck["hidden"]
    assert S == len(SCALARS) == len(SCAL_DIV) and len(vocab) == V
    lin = [m for m in net.net if isinstance(m, nn.Linear)]
    IN = V * (2 if net.known else 1) + S
    assert [tuple(m.weight.shape) for m in lin] == [(H, IN), (H, H), (V, H)], "unexpected PoolNet shape"
    with open(out, "wb") as f:
        f.write(b"OPPNET2\0" if net.known else b"OPPNET1\0")
        f.write(struct.pack("<iii", V, S, H))
        for name, dv in zip(SCALARS, SCAL_DIV):
            b = name.encode("utf-8")
            f.write(struct.pack("<i", len(b)) + b + struct.pack("<f", dv))
        for name in vocab:
            b = name.encode("utf-8")
            f.write(struct.pack("<i", len(b)) + b)
        for m in lin:
            f.write(m.weight.detach().float().contiguous().numpy().astype("<f4").tobytes())
            f.write(m.bias.detach().float().contiguous().numpy().astype("<f4").tobytes())


AVERAGE_HIDDEN = 8


def export_average(a) -> None:
    """The LEAGUE AVERAGE served as an estimator (pool.bin and hand.bin, OPPNET2, plus field.json): whatever the opponent
    has shown, their unseen cards -- and the unknown part of their hand -- are predicted as the field's mean deck, each
    card's copies per deck over these decks at these weights (how often each is met), as a share of the deck. Every
    weight zero and the last bias the log share, so the net's softmax is that share for any input.

    *** NO LEARNED KNOWLEDGE. *** For a format no one has played: a trained estimator brings its training format's idea
    of what goes with what; this knows only what the league itself fields, until a net is trained on its games."""
    a.out.mkdir(parents=True, exist_ok=True)
    decks = [l.strip() for l in a.decks.read_text(encoding="utf-8").splitlines() if l.strip()]
    w = (np.array([float(x) for x in a.weights.read_text(encoding="utf-8").split()]) if a.weights else
         np.ones(len(decks)))
    if len(w) != len(decks):
        raise SystemExit(f"{len(w)} weights for {len(decks)} decks")
    vocab = read_vocab(a.vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    cnt = np.stack([_deck_counts(d, vidx) for d in decks]).astype(np.float64)
    mean = (w / w.sum()) @ cnt                                   # copies per deck
    share = mean / mean.sum()
    ck = {"vocab": vocab, "V": len(vocab), "n_scalars": len(SCALARS), "hidden": AVERAGE_HIDDEN}
    net = PoolNet(len(vocab), len(SCALARS), AVERAGE_HIDDEN, known=True)
    with torch.no_grad():
        for m in net.net:
            if isinstance(m, nn.Linear):
                m.weight.zero_()
                m.bias.zero_()
        # a card no league deck plays gets a share far below any played card's, not -inf: the zone stays finite
        net.net[-1].bias.copy_(torch.from_numpy(np.log(np.maximum(share, 1e-9))).float())
    for name in ("pool", "hand"):
        write_oppnet(net, ck, a.out / f"{name}.bin")
        torch.save(dict(ck, state=net.state_dict(), known=True, average=True, served_field=str(a.decks)),
                   a.out / f"{name}.pt")
    (a.out / "field.json").write_text(json.dumps({
        "decks": len(decks), "weighted": a.weights is not None, "average": True,
        "top": [[vocab[i], round(float(mean[i]), 3)] for i in np.argsort(-mean)[:15]]}, indent=1), encoding="utf-8")
    log(f"served the league average of {len(decks)} decks ({int((mean > 0).sum())} cards played) -> {a.out}")


def export_field(a) -> None:
    """A feature estimator's pool and hand nets served for a FIELD: each card's play rates computed from these decks at
    these weights (how often each is met), the per-card weights recomputed from the features, written as pool.bin and
    hand.bin (OPPNET) plus field.json. No retraining: the nets read the field, they were not fitted to it."""
    a.out.mkdir(parents=True, exist_ok=True)
    decks = [l.strip() for l in a.decks.read_text(encoding="utf-8").splitlines() if l.strip()]
    w = (np.array([float(x) for x in a.weights.read_text(encoding="utf-8").split()]) if a.weights else None)
    if w is not None and len(w) != len(decks):
        raise SystemExit(f"{len(w)} weights for {len(decks)} decks")
    vocab = read_vocab(a.vocab)
    vidx = {n: i for i, n in enumerate(vocab)}
    cnt = np.stack([_deck_counts(d, vidx) for d in decks]).astype(np.float32)
    if torch.load(a.pool_model, map_location="cpu", weights_only=False).get("kind") == "counted":
        return export_field_counted(a, decks, w, vocab, cnt)
    rates = field_play_rates(cnt, w)
    for name, model in (("pool", a.pool_model), ("hand", a.hand_model)):
        ck = torch.load(model, map_location="cpu", weights_only=False)
        if not ck.get("dense") or not ck.get("field_feature"):
            raise SystemExit(f"{model} is not a feature net trained with --field-feature: it cannot read a field")
        # *** THE SERVED VOCABULARY IS --vocab, NOT TRAINING'S. *** A feature net's weights are per FEATURE, so it is
        # materialized on any card list; the served file must then name that list (and its size), or Java would read
        # the training list's ids against this list's rows.
        if ck["vocab"] != vocab:
            log(f"{model}: trained on {len(ck['vocab'])} cards, served on {a.vocab} ({len(vocab)} cards)")
        ck = dict(ck, vocab=vocab, V=len(vocab))
        fm, md5 = card_feature_matrix(read_proper(a.vocab), a.catalog, Path(ck["embed"]))
        if md5 != ck["embed_md5"]:
            raise SystemExit(f"{model} was trained on another card embedding ({ck['embed_md5']} != {md5})")
        feats = torch.from_numpy(np.concatenate([fm, rates], 1))
        fnet = FeaturePoolNet(feats, ck["n_scalars"], ck["hidden"], ck["known"], ck["proj"], ck.get("depth", 1))
        fnet.load_state_dict(ck["dense"])
        served = fnet.materialize()
        write_oppnet(served, ck, a.out / f"{name}.bin")
        # the served net as a checkpoint too: the parity and backfill tools load THIS field's weights, not training's
        torch.save(dict(ck, state=served.state_dict(), served_field=str(a.decks)), a.out / f"{name}.pt")
    (a.out / "field.json").write_text(json.dumps({
        "decks": len(decks), "weighted": w is not None, "pool_model": str(a.pool_model), "hand_model": str(a.hand_model),
        "top": [[vocab[i], round(float(rates[i, 0]), 4)] for i in np.argsort(-rates[:, 0])[:15]]}, indent=1),
        encoding="utf-8")
    log(f"served {a.pool_model} and {a.hand_model} for a field of {len(decks)} decks"
        f"{' (weighted)' if w is not None else ''} -> {a.out}")


RETAIN_NEIGHBOURS = 10


def neighbour_retention(src_vocab: list[str], src_r: torch.Tensor, vocab: list[str], matrix: Path,
                        index: Path) -> tuple[torch.Tensor, int, int]:
    """(TB, V) hand retention on `vocab` from a table counted on `src_vocab`, for a format whose own games are not
    counted yet. A card the source counted keeps its row; any other card takes the mean of its RETAIN_NEIGHBOURS nearest
    source cards' rows, weighted by similarity, nearness the cosine of the pilot's card vectors -- what a card does, not
    only its kind and cost: a counterspell borrows from counterspells, not from every instant of its cost. Returns the
    table and how many cards kept their own rows and borrowed them."""
    from mtg_az.rnad_feed import load_card_matrix
    mat, _ = load_card_matrix(matrix)
    row = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split("\t")
        row.setdefault(f[1].strip().strip('"').lower(), int(f[0]))

    def vecs(names: list[str]) -> np.ndarray:
        missing = [n for n in names if n not in row]
        if missing:
            raise SystemExit(f"{len(missing)} cards have no row in {index}: {missing[:5]}")
        x = mat[[row[n] for n in names]].astype(np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    src_pos = {n: i for i, n in enumerate(src_vocab)}
    xs = vecs(src_vocab)
    r_src = src_r.double().cpu().numpy()                                       # (TB, V_src)
    out = np.zeros((r_src.shape[0], len(vocab)))
    own = [j for j, n in enumerate(vocab) if n in src_pos]
    new = [j for j, n in enumerate(vocab) if n not in src_pos]
    for j in own:
        out[:, j] = r_src[:, src_pos[vocab[j]]]
    if new:
        sim = vecs([vocab[j] for j in new]) @ xs.T                             # (new, V_src)
        top = np.argsort(-sim, axis=1)[:, :RETAIN_NEIGHBOURS]
        w = np.maximum(np.take_along_axis(sim, top, 1), 0.0)
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
        out[:, new] = np.einsum("nk,tnk->tn", w, r_src[:, top])
    return torch.from_numpy(out).float(), len(own), len(new)


def export_field_counted(a, decks, w, vocab, cnt) -> None:
    """The counted estimator served for a FIELD: its lists are the field's decks (the posterior weighs the lists the
    league actually fields), the hand retention the given checkpoint's (counted on its rows, not on the field). Written
    as pool.bin and hand.bin (OPPCNT1), their .pt and field.json, the layout export_field writes for nets."""
    if w is not None:
        # the posterior's prior over lists is uniform; a meeting weight would be a prior, which this estimator lacks
        raise SystemExit("--weights: the counted estimator's prior over lists is uniform; serve it without weights")
    borrowed = None
    for name, model in (("pool", a.pool_model), ("hand", a.hand_model)):
        ck = torch.load(model, map_location="cpu", weights_only=False)
        if ck.get("kind") != "counted" or ck["role"] != name:
            raise SystemExit(f"{model} is not a counted {name} checkpoint")
        if ck["vocab"] != vocab:
            if not a.neighbour_retention:
                raise SystemExit(f"{model} was counted on another vocabulary than {a.vocab}: its retention is per card "
                                 f"(--neighbour-retention serves it on this vocabulary through card neighbours)")
            if name == "hand":
                r, n_own, n_new = neighbour_retention(ck["vocab"], ck["retention"], vocab, a.matrix, a.card_index)
                borrowed = {"source": str(model), "own_rows": n_own, "neighbour_rows": n_new, "k": RETAIN_NEIGHBOURS}
                log(f"retention on {a.vocab}: {n_own} cards keep their counted rows, {n_new} take their "
                    f"{RETAIN_NEIGHBOURS} nearest counted cards' (card-vector cosine)")
                ck = dict(ck, retention=r)
            ck = dict(ck, vocab=vocab, V=len(vocab))
        ck = dict(ck, lists=torch.from_numpy(cnt), fold=-1, served_field=str(a.decks))
        write_oppcnt(counted_from_ck(ck), ck, a.out / f"{name}.bin")
        # the served estimator as a checkpoint too: the parity and backfill tools load THIS field's lists
        torch.save(ck, a.out / f"{name}.pt")
    mean = cnt.mean(0)
    (a.out / "field.json").write_text(json.dumps({
        "decks": len(decks), "weighted": False, "kind": "counted", "pool_model": str(a.pool_model),
        "hand_model": str(a.hand_model), "neighbour_retention": borrowed,
        "top": [[vocab[i], round(float(mean[i]), 3)] for i in np.argsort(-mean)[:15]]}, indent=1), encoding="utf-8")
    log(f"served counted {a.pool_model} and {a.hand_model} on a field of {len(decks)} decks -> {a.out}")


def replay_java(a, vocab: list[str], S: int) -> None:
    """The oppnetlog trace (-Daz.trace=oppnetlog) without a game: queries built from --replay-data rows exactly as OppNetEstimate.input
    builds them ([seen V][known V][scalars S], each scalar through fp16 and its divisor -- the corpus scalars are already
    fp16 values), run through Java's own forward by OppNetParity on the .bin files beside --pool-model, which writes the
    log java-parity then reads. Half the rows are drawn from rows that know a hand card, so the known-hand path is hit."""
    import subprocess
    V = len(vocab)
    d = a.pool_model.parent
    if a.hand_model.parent != d or not (d / "pool.bin").exists() or not (d / "hand.bin").exists():
        raise SystemExit(f"--replay-data: --pool-model and --hand-model must sit beside pool.bin and hand.bin ({d})")
    z = np.load(a.replay_data, allow_pickle=False)
    hand = z["hand"]
    known = z["known"]
    has, kn_any = (hand >= 0).any(1), (known >= 0).any(1)
    rng = np.random.default_rng(1)
    rows = np.sort(np.r_[rng.choice(np.flatnonzero(has), a.replay // 2, replace=False),
                         rng.choice(np.flatnonzero(has & kn_any), a.replay - a.replay // 2, replace=False)])
    seen, unseen, scal = z["seen"][rows].astype(np.int64), z["unseen"][rows], z["scalars"][rows]
    hand, known = hand[rows], known[rows].astype(np.int64)
    x = np.zeros((len(rows), 2 * V + S), np.float32)
    r_, c_ = np.nonzero(seen >= 0)
    np.add.at(x, (r_, seen[r_, c_]), 1.0)
    r_, c_ = np.nonzero(known >= 0)
    np.add.at(x, (r_, V + known[r_, c_]), 1.0)
    x[:, 2 * V:] = scal.astype(np.float32) / np.asarray(SCAL_DIV, np.float32)
    n_known = (known >= 0).sum(1)
    cnt = {"pool": np.minimum((unseen >= 0).sum(1), MAX_LIB), "hand": np.maximum((hand >= 0).sum(1) - n_known, 0)}
    a.work.mkdir(parents=True, exist_ok=True)
    q = a.work / "oppnet_queries.tsv"
    with open(q, "w", encoding="utf-8", newline="") as f:
        for i in range(len(rows)):
            nz = np.flatnonzero(x[i])
            xs = ",".join(f"{j}:{b}" for j, b in zip(nz, x[i, nz].view(np.int32)))
            for kind in ("pool", "hand"):
                f.write(f"{kind}\t{int(cnt[kind][i])}\t{xs}\n")
    if a.log.exists():
        a.log.unlink()                                       # a failed Java run must not leave an older log to compare
    jar = glob.glob(os.path.join(os.environ.get("FORGE_HOME", r"C:\Users\Nadav\Documents\Forge-2.0.14"),
                                 "*jar-with-dependencies.jar"))[0]
    log(f"replaying {2 * len(rows):,} queries ({int(kn_any[rows].sum()):,} rows know a hand card) through Java on {d}")
    tracedir = a.log.resolve().parent / (a.log.stem + "_trace")
    from tools.agent_bundle import pilot_from_flags      # the estimator alone, as a pilot directory
    subprocess.run([a.java, *pilot_from_flags([f"-Daz.oppnet={d.resolve()}"], "forge.azbridge.OppNetParity"),
                    "-Daz.trace=oppnetlog", f"-Daz.tracedir={tracedir}",
                    "-cp", f"{ROOT / 'forge-bridge' / 'out'};{jar}", "forge.azbridge.OppNetParity",
                    str(a.card_index.resolve()), str(q.resolve())], check=True)
    (tracedir / "oppnetlog.tsv").replace(a.log)              # the trace's fixed name, moved to where --log says


def java_parity(a) -> None:
    """Java OppNetEstimate vs these nets on the inputs Java logged (the oppnetlog trace): the expected copies, and the
    weighted zone fill_weighted builds from them (slots, fp16 weights, tail)."""
    import struct
    dev = torch.device("cpu")
    nets = {k: load_net(m, dev) for k, m in (("pool", a.pool_model), ("hand", a.hand_model))}
    vocab = nets["pool"][1]["vocab"]
    V = len(vocab)
    gidx = global_rows(vocab, a.card_index)
    vpos = {n: i for i, n in enumerate(vocab)}
    f32 = lambda b: struct.unpack("<f", struct.pack("<i", int(b)))[0]
    f64 = lambda b: struct.unpack("<d", struct.pack("<q", int(b)))[0]
    if a.replay_data is not None:
        replay_java(a, vocab, nets["pool"][1]["n_scalars"])
    n = worst = 0
    zone_bad = {"pool": 0, "hand": 0}
    lines = {"pool": 0, "hand": 0}
    for line in open(a.log, encoding="utf-8"):
        kind, count, xs, es = line.rstrip("\n").split("\t")
        net, ck = nets[kind]
        x = torch.zeros(1, V * (2 if net.known else 1) + ck["n_scalars"])
        for e in xs.split(","):
            if e:
                j, b = e.split(":")
                x[0, int(j)] = f32(b)
        with torch.no_grad():
            if ck.get("kind") == "counted":                   # x is [seen V][known V][scalars S], normalised
                p = torch.softmax(net(x[:, :V], x[:, 2 * V:], x[:, V:2 * V]), 1)[0].double()
            else:
                p = torch.softmax(net.net(x), 1)[0].double()
        ex = p * int(count)
        if not a.no_cap:                                      # Java's -Daz.oppcap (default on): OppNetEstimate.capCopies
            sub = x[:, V:2 * V] if (kind == "hand" and net.known) else None
            ex = cap_copies(ex.unsqueeze(0), x[:, :V], unlimited_mask(vocab, dev), sub)[0]
        ex = torch.where(ex < CUTOFF, torch.zeros_like(ex), ex)
        if kind == "hand" and net.known:
            ex = ex + x[0, V:2 * V].double()                 # the known copies, added exactly as the zone adds them
        ex = ex.numpy()
        jv = np.zeros(V)
        for e in es.split("|"):
            if e:
                nm, b = e.rsplit("=", 1)
                jv[vpos[nm]] = f64(b)
        worst = max(worst, float(np.abs(ex - jv).max()))
        zones = []
        for v in (ex, jv):
            o = np.argsort(-v, kind="stable")
            d = int((v > 0).sum())
            r, h, t = fill_weighted(o[None], v[o][None], np.array([d]), gidx)
            zones.append((r.tobytes(), h.tobytes(), None if t is None else (t[1].tobytes(), t[2].tobytes())))
        zone_bad[kind] += zones[0] != zones[1]
        lines[kind] += 1
        n += 1
        if n % 2000 == 0:
            log(f"  {n:,} queries, worst |expected diff| {worst:.2e}, zones differing {zone_bad}")
    log(f"java parity: {lines} queries; worst |expected copies Java - Python| {worst:.2e}; "
        f"zones differing (slots, fp16 weights or tail): {zone_bad}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corpora", nargs="+", required=True,
                   help="globs of corpus batch directories: oracle-view, or native hand-zone corpora (label rebuilt)")
    b.add_argument("--vocab", type=Path, required=True, help="the format's opponent prior (its card list)")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--game1-only", action="store_true",
                   help="best-of-3 corpora: game 1 of each match only (games.tsv labels -g2, -g2b, -g3 are games played "
                        "with boarded decks, whose rebuilt label is the 75 the match started with, not the deck played)")
    q = sub.add_parser("parity")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--vocab", type=Path, required=True)
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    q.add_argument("--java", default=r"C:\Users\nadav\Documents\jdk-25-az\bin\java.exe")
    q.add_argument("--work", default=str(ROOT / "data" / "az" / "opp_pool_parity"))
    q.add_argument("--cases", type=int, default=400)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    k = sub.add_parser("backfill")
    k.add_argument("--data", type=Path, required=True, help="the built npz: its batch list fixes each batch's index")
    k.add_argument("--vocab", type=Path, required=True)
    k.add_argument("--models", type=Path, required=True, help="directory of fold{f}.pt")
    k.add_argument("--folds", type=int, default=5)
    k.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    k.add_argument("--batch", type=int, default=16384)
    k.add_argument("--force", action="store_true")
    k.add_argument("--target", choices=("pool", "hand"), default="pool",
                   help="pool: the unseen-pool zone (fold{f}.pt); hand: the hand zone after it (hand_fold{f}.pt)")
    k.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    j = sub.add_parser("java-parity")
    j.add_argument("--log", type=Path, required=True, help="the oppnetlog trace's file")
    j.add_argument("--pool-model", type=Path, required=True)
    j.add_argument("--hand-model", type=Path, required=True)
    j.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    j.add_argument("--no-cap", action="store_true", help="the Java run had -Daz.oppcap=0: compare without the copy cap")
    j.add_argument("--replay-data", type=Path, default=None,
                   help="a built npz: write --log by replaying its rows through Java's forward (OppNetParity, no game) "
                        "on the pool.bin/hand.bin beside --pool-model, then compare")
    j.add_argument("--replay", type=int, default=2000, help="rows replayed (each a pool and a hand query)")
    j.add_argument("--work", type=Path, default=ROOT / "data" / "az" / "opp_pool_parity")
    j.add_argument("--java", default=r"C:\Users\nadav\Documents\jdk-25-az\bin\java.exe")
    c = sub.add_parser("counted")
    c.add_argument("--data", type=Path, nargs="+", required=True,
                   help="the built npz (or several, one per corpus chunk: counted as one) the retention is counted on")
    c.add_argument("--vocab", type=Path, required=True, help="its vocabulary; every recorded deck in it is a list")
    c.add_argument("--out", type=Path, required=True, help="directory: fold{f}.pt, hand_fold{f}.pt, all.pt, hand_all.pt")
    c.add_argument("--folds", type=int, default=5)
    c.add_argument("--eps", type=float, default=COUNTED_EPS, help="list smoothing: Ls = L + eps x the lists' marginal")
    c.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json", help="card classes for retention")
    c.add_argument("--chunk", type=int, default=0,
                   help="rows per counting chunk; 0 = as many as keep a chunk's rows x vocabulary doubles near 1 GB")
    c.add_argument("--compare", type=Path, default=None,
                   help="a directory of the nets' fold0.pt and hand_fold0.pt: fold 0's held-out NLL next to them")
    c.add_argument("--eval-rows", type=int, default=20_000)
    c.add_argument("--eval-batch", type=int, default=2_000)
    c.add_argument("--force", action="store_true", help="recount even when every checkpoint exists")
    c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    x = sub.add_parser("export")
    x.add_argument("--model", type=Path, required=True, help="a fold or all model (pool or hand)")
    x.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("export-field")
    e.add_argument("--pool-model", type=Path, required=True, help="a feature pool net (all.pt, --field-feature)")
    e.add_argument("--hand-model", type=Path, required=True, help="its hand net (hand_all.pt)")
    e.add_argument("--vocab", type=Path, required=True)
    e.add_argument("--decks", type=Path, required=True, help="the field's .dck paths, one per line")
    e.add_argument("--weights", type=Path, default=None, help="how often each deck is met, in --decks order")
    e.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    e.add_argument("--out", type=Path, required=True, help="directory: pool.bin, hand.bin, field.json")
    e.add_argument("--neighbour-retention", action="store_true",
                   help="a counted estimator counted on another vocabulary: each card the source did not count takes its "
                        "nearest counted cards' hand retention (see neighbour_retention)")
    e.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin",
                   help="card vectors for --neighbour-retention: the pilot's matrix")
    e.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt",
                   help="the matrix's card index (row, name)")
    av = sub.add_parser("export-average")
    av.add_argument("--vocab", type=Path, required=True)
    av.add_argument("--decks", type=Path, required=True, help="the field's .dck paths, one per line")
    av.add_argument("--weights", type=Path, default=None, help="how often each deck is met, in --decks order")
    av.add_argument("--out", type=Path, required=True, help="directory: pool.bin, hand.bin, field.json")
    v = sub.add_parser("vocab")
    v.add_argument("--format-file", type=Path, required=True, help="Forge's format file (its Sets: line)")
    v.add_argument("--prior", type=Path, required=True, help="the format's opponent prior: its recorded decks")
    v.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, nargs="+", required=True, help="one or more `build` outputs, trained as one")
    t.add_argument("--vocab", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--baseline-rows", type=int, default=20000,
                   help="held-out rows the deck-mixture baseline is scored on (it is a rows x decks x cards product)")
    t.add_argument("--target", choices=("pool", "hand"), default="pool",
                   help="what to predict: the unseen pool (library + hand), or the opponent's hand alone")
    t.add_argument("--no-known", action="store_true",
                   help="train without the known-hand input (an OPPNET1 net, the layout before the known hand)")
    t.add_argument("--pool-models", type=Path, default=None,
                   help="with --target hand: the pool estimator's fold models, for the 'draw from the estimated pool' baseline")
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--dense", action="store_true",
                   help="the card-feature net (FeaturePoolNet): every per-card weight an MLP of the card's features, "
                        "served as the PoolNet it equals on the vocabulary; needs a vocabulary from `vocab`")
    t.add_argument("--proj", type=int, default=256, help="the card MLPs' hidden width (--dense)")
    t.add_argument("--depth", type=int, default=1, help="the card MLPs' hidden layers (--dense)")
    t.add_argument("--quick", action="store_true", help="the by-deck split and fold 0 only, nothing saved: a probe")
    t.add_argument("--field-feature", action="store_true",
                   help="(--dense) add each card's play rate in the field's decks to its features: computed per fit "
                        "from the decks of its training games, at serving time from the league")
    t.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    t.add_argument("--embed", type=Path, default=None, help="card embedding matrix (default: the active one)")
    a = ap.parse_args()
    if getattr(a, "dense", False) and a.embed is None:
        from mtg_az.embeddings import ACTIVE_EMBED_MATRIX
        a.embed = ACTIVE_EMBED_MATRIX
    {"vocab": make_vocab, "export-field": export_field, "export-average": export_average, "build": build, "train": train, "parity": parity, "backfill": backfill, "export": export,
     "java-parity": java_parity, "counted": counted}[a.cmd.replace("_", "-")](a)


if __name__ == "__main__":
    main()
