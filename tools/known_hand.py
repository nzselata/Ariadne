"""Which of the opponent's cards does each row's seat KNOW are in the opponent's hand (shown by a Thoughtseize, or seen
going back to it from a public zone)?

Backfills, from a corpus alone, the cards a decision's seat knows are in the opponent's hand at that decision, as a
public-information tracker over the game's rows. Both seats' rows give the opponent's TRUE hand at every row (their own
rows: hand zone 0; ours: the opp_hand label), and the tracker reads it only through events a player at the table sees:

  * REVEAL: our 'discard' choice while our Thoughtseize is on the stack (the caster picks from the revealed hand): every
    card of their hand becomes known.
  * BACK TO HAND: a card leaves their public zones (battlefield, graveyard, face-up exile) and enters their hand in the
    same step (a bounce, a regrowth): that copy becomes known.
  * LEAVING HAND: when copies of a card leave their hand, that many known copies stop being known -- not "the known one
    left", which a player cannot tell from an unknown copy of the same card.

*** KNOWN IS NEVER MORE THAN TRUE. *** Each event moves the known count by at most the true hand's own change, so a known
count never exceeds the true one; asserted per row. Draws never add knowledge.

Writes known_hand_idx.npy (int16 corpus-local card index, one entry per known copy) and known_hand_idx_nnz.npy (int32
per row) into each corpus, plus known_hand_meta.json. Prints and appends per-corpus counts as it goes. A corpus Java
wrote under -Daz.handzone records its own known_hand / known_hand_nnz (KnownHand, live) and needs no backfill; the
names differ so the two can sit side by side for a comparison (--compare) and never overwrite each other.

    .venv/Scripts/python.exe -m tools.known_hand backfill --corpora "data/az/c_frf2vfit_c*"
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.rnad_corpus import CorpusFiles  # noqa: E402  the corpus's files

MAX_CARDS = 20
REVEAL_CARDS = ("thoughtseize",)          # the caster chooses from the whole revealed hand
OWN_HAND, OWN_PUBLIC, OPP_PUBLIC, STACK = (0,), (1, 4, 6), (2, 5, 7), 3


def _names(d: Path) -> dict:
    return CorpusFiles(d).card_names()


def _counts(row: np.ndarray, player: np.ndarray, card: np.ndarray, V: int):
    """Sorted unique keys (row*2+player)*V+card with their multiplicities."""
    key = (row.astype(np.int64) * 2 + player) * V + card
    return np.unique(key, return_counts=True)


def _lookup(keys: np.ndarray, cnt: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.searchsorted(keys, q)
    i = np.minimum(i, len(keys) - 1)
    return np.where(keys[i] == q, cnt[i], 0)


def _changes(hk, hc, prev_ok: np.ndarray, V: int):
    """Per (row, player, card): (dec, inc) of a count from the previous row of the same game. Covers keys present at the
    row (inc, or dec to a smaller nonzero count) and keys present only at the previous row (dec to zero)."""
    row = hk // (2 * V)
    cur_prev = np.where(prev_ok[row], _lookup(hk, hc, hk - 2 * V), 0)          # same (player, card) one row back
    d = hc - cur_prev
    # keys at row t-1 that are absent at row t: a full departure, keyed at row t
    nxt = hk + 2 * V
    nrow = nxt // (2 * V)
    valid = (nrow < len(prev_ok)) & prev_ok[np.minimum(nrow, len(prev_ok) - 1)]
    gone = valid & (_lookup(hk, hc, nxt) == 0)
    keys = np.concatenate([hk, nxt[gone]])
    delta = np.concatenate([d, -hc[gone]])
    o = np.argsort(keys, kind="stable")
    return keys[o], delta[o]


def backfill(d: Path, log) -> dict:
    t0 = time.time()
    files = CorpusFiles(d)
    fmt = files.format()
    types = files.listed(fmt, "decision_types")
    t_discard = types.index("discard")
    names = _names(d)
    V = max(names) + 1
    reveal_ids = np.array([i for i, n in names.items() if n in REVEAL_CARDS], np.int64)

    game = files.load("game")
    seat = files.load("seat").astype(np.int64)
    dtype = files.load("decision_type")
    n = len(game)
    prev_ok = np.zeros(n, bool)
    prev_ok[1:] = game[1:] == game[:-1]
    if np.any(np.diff(np.nonzero(np.r_[True, game[1:] != game[:-1]])[0]) <= 0) or len(np.unique(game)) != \
            int((~prev_ok).sum()):
        raise SystemExit(f"{d}: a game's rows are not contiguous")

    znnz = files.load("zone_nnz").astype(np.int64)
    zrow = np.repeat(np.arange(n), znnz)
    zcard = files.load("zone_card").astype(np.int64)
    zone = files.load("zone_slot").astype(np.int64) // MAX_CARDS
    onnz = files.load("opp_hand_nnz").astype(np.int64)
    orow = np.repeat(np.arange(n), onnz)
    ocard = files.load("opp_hand").astype(np.int64)

    # each player's TRUE hand at every row: their own rows' hand zone, the other seat's opp_hand label
    own = np.isin(zone, OWN_HAND) & (zcard > 0)
    hk, hc = _counts(np.r_[zrow[own], orow], np.r_[seat[zrow[own]], 1 - seat[orow]], np.r_[zcard[own], ocard], V)
    # each player's PUBLIC cards (battlefield, graveyard, face-up exile) at every row, from either seat's view
    pm = (np.isin(zone, OWN_PUBLIC) | np.isin(zone, OPP_PUBLIC)) & (zcard > 0)
    pplayer = np.where(np.isin(zone[pm], OWN_PUBLIC), seat[zrow[pm]], 1 - seat[zrow[pm]])
    pk, pc = _counts(zrow[pm], pplayer, zcard[pm], V)

    hkeys, hdelta = _changes(hk, hc, prev_ok, V)
    pkeys, pdelta = _changes(pk, pc, prev_ok, V)
    # BACK TO HAND: the hand gained copies of a card the same step its public zones lost them
    inc = hdelta > 0
    pub_drop = -np.minimum(_lookup(pkeys, pdelta, hkeys[inc]), 0)
    back = np.minimum(hdelta[inc], pub_drop)
    bk = hkeys[inc][back > 0]
    bn = back[back > 0]
    lk = hkeys[hdelta < 0]                       # LEAVING HAND: copies that left, at the row they are gone
    ln = -hdelta[hdelta < 0]

    # REVEAL rows: our 'discard' decision while one of our reveal cards is on the stack; the revealed player is the other
    on_stack = np.zeros(n, bool)
    sm = (zone == STACK) & np.isin(zcard, reveal_ids)
    on_stack[zrow[sm]] = True
    reveal_rows = np.nonzero(on_stack & (dtype == t_discard))[0]

    # the recurrence runs only where something is known: from a (game, revealed player)'s first event to its game's end
    ev_rows = np.r_[reveal_rows, bk // (2 * V)]
    ev_player = np.r_[1 - seat[reveal_rows], (bk // V) % 2]
    gstart = np.nonzero(~prev_ok)[0]
    gend = np.r_[gstart[1:], n]
    gidx = np.searchsorted(gstart, ev_rows, side="right") - 1
    first = {}
    for gi, p, r in zip(gidx.tolist(), ev_player.tolist(), ev_rows.tolist()):
        k = (gi, p)
        first[k] = min(first.get(k, r), r)
    reveal_set = {(int(r), int(1 - seat[r])) for r in reveal_rows}

    def at(keys, vals, r, p):
        lo = np.searchsorted(keys, (r * 2 + p) * V)
        hi = np.searchsorted(keys, (r * 2 + p + 1) * V)
        return keys[lo:hi] % V, vals[lo:hi]

    known = {}                                   # row -> {card: copies}, rows of the OBSERVER (the other seat) only
    n_reveal = n_back = 0
    for (gi, p), r0 in sorted(first.items()):
        K = {}
        for r in range(r0, gend[gi]):
            c, v = at(lk, ln, r, p)
            for ci, vi in zip(c.tolist(), v.tolist()):
                if ci in K:
                    K[ci] -= vi
                    if K[ci] <= 0:
                        del K[ci]
            if (r, p) in reveal_set:
                c, v = at(hk, hc, r, p)
                K = dict(zip(c.tolist(), v.tolist()))
                n_reveal += 1
            c, v = at(bk, bn, r, p)
            for ci, vi in zip(c.tolist(), v.tolist()):
                K[ci] = K.get(ci, 0) + vi
                n_back += 1
            if K and seat[r] == 1 - p:
                # KNOWN IS NEVER MORE THAN TRUE
                tc, tv = at(hk, hc, r, p)
                true = dict(zip(tc.tolist(), tv.tolist()))
                bad = [ci for ci, vi in K.items() if vi > true.get(ci, 0)]
                if bad:
                    raise SystemExit(f"{d}: row {r}: known {K} exceeds the true hand {true}")
                known[r] = dict(K)

    nnz = np.zeros(n, np.int32)
    idx = []
    for r in sorted(known):
        cards = [c for c, k in sorted(known[r].items()) for _ in range(k)]
        nnz[r] = len(cards)
        idx.extend(cards)
    np.save(d / "known_hand_idx.npy", np.asarray(idx, np.int16))
    np.save(d / "known_hand_idx_nnz.npy", nnz)
    stats = {"rows": n, "rows_with_known": int((nnz > 0).sum()), "known_copies": int(nnz.sum()),
             "reveal_rows": int(len(reveal_rows)), "reveals_applied": n_reveal, "back_to_hand_copies": n_back,
             "games_with_known": len(first), "reveal_cards": list(REVEAL_CARDS), "seconds": round(time.time() - t0, 1)}
    (d / "known_hand_meta.json").write_text(json.dumps(stats, indent=1))
    log(f"{d.name}: {json.dumps(stats)}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--corpora", nargs="+", required=True, help="corpus globs")
    b.add_argument("--log", type=Path, default=ROOT / "logs" / "known_hand.log")
    b.add_argument("--compare", action="store_true",
                   help="also on a corpus that records Java's own known_hand (written beside it, for a comparison)")
    a = ap.parse_args()
    a.log.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    for g in a.corpora:
        for d in sorted(glob.glob(g)):
            dd = Path(d)
            if not ((dd / "collected.json").exists() or (dd / "batch_done.json").exists()):
                log(f"{dd.name}: not finished, skipped")
                continue
            if (dd / "known_hand.npy").exists() and not a.compare:
                log(f"{dd.name}: records Java's known_hand already; skipped (--compare to backfill beside it)")
                continue
            backfill(dd, log)


if __name__ == "__main__":
    main()
