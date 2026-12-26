"""What actually HAPPENED next, per decision row? Concept labels from a corpus's own future, for auxiliary heads.

Each label is read from later rows of the same game, from the deciding seat's view, up to that seat's NEXT UNTAP (its
next turn's first recorded row). A label whose window the game never completes (it ended, or a rollout replay was
truncated) is -1, never a guess. Labels:

  a1_surv       (N, 20) per slot of MY battlefield zone, a creature: are there at least as many creatures of that name on
                my battlefield at my next untap as now (-1: slot empty or not a creature).
  a3_lost       creatures of mine lost (by name count) from the start of the opponent's next turn to my next untap,
                capped; >= 2 is a sweeper or a blowout.
  b1_opp_acts   the opponent's hand shrinks during MY turn (this one, or my next if it is theirs now): they cast at
                instant speed on my turn.
  b2_opp_deploys a creature of theirs is new on their battlefield at my next untap, against the start of their turn.
  d1_wasted     my untapped mana at my last recorded decision before my next untap: mana that went unused for the
                whole turn cycle (lands tapped on my turn stay tapped until my untap, so what is up then was never
                spent), capped.
  d1p_wasted_play d1_wasted > 0 AND my last decision on their turn in the window offered a cast or a non-mana ability
                and I passed: mana expired while I held a play.

The corpus tracks cards by NAME (its card index), not by instance, so survival compares counts of a name.

    .venv/Scripts/python.exe -m tools.concept_labels --corpus data/az/c_dgm2_g010
Writes data/az/concepts/<corpus name>/<label>.npy (int8, -1 = no label) and summary.json; a label already on disk is
kept, so a killed run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MY_BF, OPP_BF = 1, 2          # zone order: my hand, my battlefield, opp battlefield, stack, graveyards, exiles
CAP_LOST, CAP_MANA = 6, 12
MANA_SCALE = 10               # mtg_az/encoding.py scales mana counts into the scalar block by this


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def scalar_col(d, name: str, fmt: dict) -> np.ndarray:
    """One dense scalar column from the sparse scalar triples."""
    k = fmt["scalars"].index(name)
    nnz = d["scalars_nnz"].astype(np.int64)
    rows = np.repeat(np.arange(len(nnz)), nnz)
    hit = d["scalars_idx"][: len(rows)] == k
    out = np.zeros(len(nnz), np.float32)
    out[rows[hit]] = d["scalars_val"][: len(rows)][hit]
    return out


def creature_entries(d, fmt: dict, zone: int):
    """(row, local slot, card) for every CREATURE in `zone`, from the occupied-slot and zone-feature triples."""
    max_cards, fdim = int(fmt["max_cards"]), int(fmt["card_feat_dim"])
    is_cr = fmt["card_feat"].index("is_creature")
    zn = d["zone_nnz"].astype(np.int64)
    zrow = np.repeat(np.arange(len(zn)), zn)
    zslot = d["zone_slot"][: len(zrow)].astype(np.int64)
    zcard = d["zone_card"][: len(zrow)].astype(np.int64)
    fnnz = d["zone_feat_nnz"].astype(np.int64)
    frow = np.repeat(np.arange(len(fnnz)), fnnz)
    fidx = d["zone_feat_idx"][: len(frow)].astype(np.int64)
    # a flat feature index is slot * card_feat_dim + feature
    cr = (fidx % fdim) == is_cr
    cr_key = np.unique(frow[cr] * (8 * max_cards) + fidx[cr] // fdim)
    sel = (zslot // max_cards) == zone
    key = zrow[sel] * (8 * max_cards) + zslot[sel]
    keep = np.isin(key, cr_key)
    return zrow[sel][keep], (zslot[sel][keep] % max_cards), zcard[sel][keep]


def name_counts(rows: np.ndarray, cards: np.ndarray, n_card: int):
    """Sorted unique (row * n_card + card) keys and their counts: a lookup table of 'copies of card on row'."""
    keys, cnt = np.unique(rows * n_card + cards, return_counts=True)
    return keys, cnt


def lookup(keys: np.ndarray, cnt: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.searchsorted(keys, q)
    i = np.minimum(i, len(keys) - 1)
    return np.where(keys[i] == q, cnt[i], 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default data/az/concepts/<corpus name>")
    a = ap.parse_args()
    out = a.out or ROOT / "data" / "az" / "concepts" / a.corpus.name
    out.mkdir(parents=True, exist_ok=True)
    log("corpus %s -> %s" % (a.corpus, out))

    fmt = json.load(open(a.corpus / "format.json"))
    names = ["game", "seat", "turn", "n_cand", "chosen", "decision_type", "scalars_idx", "scalars_val", "scalars_nnz",
             "zone_slot", "zone_card", "zone_nnz", "zone_feat_idx", "zone_feat_nnz",
             "cand_feat_idx", "cand_feat_val", "cand_feat_nnz"]
    d = {n: np.load(a.corpus / f"{n}.npy", mmap_mode="r") for n in names}
    n = min(len(d[k]) for k in ("game", "seat", "turn", "n_cand", "chosen", "decision_type", "scalars_nnz",
                                "zone_nnz", "zone_feat_nnz"))
    d = {k: (np.asarray(v[:n]) if len(v) >= n and k in ("game", "seat", "turn", "n_cand", "chosen", "decision_type",
                                                          "scalars_nnz", "zone_nnz", "zone_feat_nnz") else np.asarray(v))
         for k, v in d.items()}
    game = d["game"].astype(np.int64); seat = d["seat"].astype(np.int64); turn = d["turn"].astype(np.int64)
    mine = scalar_col(d, "is_my_turn", fmt) > 0
    log("%d rows, %d games" % (n, len(np.unique(game))))

    # --- windows: per (game, seat) group, rows in order; my next untap is my next turn's first row ---
    order = np.lexsort((np.arange(n), seat, game))                 # stable: rows stay in corpus order per group
    gs = game[order] * 2 + seat[order]
    t_next = np.where(mine, turn + 2, turn + 1)
    # composite key (group, turn) is non-decreasing along `order`, so one searchsorted finds each window's end
    big = int(turn.max()) + 3
    ckey = gs * big + turn[order]
    q = (game * 2 + seat) * big + t_next
    pos_ref = np.searchsorted(ckey, q, side="left")
    same = (pos_ref < n)
    same[same] = gs[np.minimum(pos_ref[same], n - 1)] == (game * 2 + seat)[same]
    ref = np.where(same, order[np.minimum(pos_ref, n - 1)], -1)    # my next untap's row, -1: never reached
    last = order[np.maximum(pos_ref - 1, 0)]                        # my last row before it (r itself at least)
    # the start of the opponent's next turn, from my side: my first row on their turn in the window, else my last row
    q_opp = (game * 2 + seat) * big + np.where(mine, turn + 1, turn)
    pos_opp = np.searchsorted(ckey, q_opp, side="left")
    ok_opp = pos_opp < pos_ref
    base = np.where(mine, np.where(ok_opp, order[np.minimum(pos_opp, n - 1)], last), np.arange(n))
    has = ref >= 0
    log("windows: %.1f%% of rows reach my next untap" % (100 * has.mean()))

    n_card = int(max(int(d["zone_card"].max()) + 1, 1))
    summary = {"corpus": str(a.corpus), "rows": int(n)}

    def save(name: str, arr: np.ndarray) -> None:
        np.save(out / f"{name}.npy", arr.astype(np.int8))
        lab = arr[arr >= 0]
        summary[name] = {"labelled": int(lab.size), "mean": float(lab.mean()) if lab.size else None}
        json.dump(summary, open(out / "summary.json", "w"), indent=1)
        log("%s: %d labelled, mean %.3f" % (name, lab.size, lab.mean() if lab.size else float("nan")))

    def done(name: str) -> bool:
        if (out / f"{name}.npy").exists():
            log("%s: on disk, kept" % name)
            return True
        return False

    need_cr = not all((out / f"{x}.npy").exists() for x in ("a1_surv", "a3_lost", "b2_opp_deploys"))
    if need_cr:
        mr, ms, mc = creature_entries(d, fmt, MY_BF)
        mkeys, mcnt = name_counts(mr, mc, n_card)
        log("my battlefield creatures: %d entries" % len(mr))

    if not done("a1_surv"):
        a1 = np.full((n, int(fmt["max_cards"])), -1, np.int8)
        r_ok = has[mr]
        now = lookup(mkeys, mcnt, mr * n_card + mc)
        then = lookup(mkeys, mcnt, np.where(r_ok, ref[mr], 0) * n_card + mc)
        a1[mr[r_ok], ms[r_ok]] = (then[r_ok] >= now[r_ok]).astype(np.int8)
        save("a1_surv", a1)

    if not done("a3_lost"):
        # creatures lost from `base` to `ref`: for each name on base, max(0, copies then - copies at ref)
        keyb = np.unique(mr * n_card + mc)
        rows_b, cards_b = keyb // n_card, keyb % n_card
        # map each base row to its rows-of-interest: the rows whose base is that row
        lost = np.zeros(n, np.int64)
        idx = np.flatnonzero(has)
        b_of = base[idx]
        # for every labelled row, sum over creature names present on its base row
        start = np.searchsorted(rows_b, b_of, side="left"); stop = np.searchsorted(rows_b, b_of, side="right")
        cnt_per = stop - start
        rep_row = np.repeat(idx, cnt_per)
        pos = np.repeat(start, cnt_per) + (np.arange(cnt_per.sum()) - np.repeat(np.cumsum(cnt_per) - cnt_per, cnt_per))
        cards = cards_b[pos]
        at_b = lookup(mkeys, mcnt, base[rep_row] * n_card + cards)
        at_r = lookup(mkeys, mcnt, ref[rep_row] * n_card + cards)
        np.add.at(lost, rep_row, np.maximum(0, at_b - at_r))
        a3 = np.where(has, np.minimum(lost, CAP_LOST), -1)
        save("a3_lost", a3)

    if not done("b2_opp_deploys"):
        orow, _, ocard = creature_entries(d, fmt, OPP_BF)
        okeys, ocnt = name_counts(orow, ocard, n_card)
        log("opponent battlefield creatures: %d entries" % len(orow))
        keyr = np.unique(orow * n_card + ocard)
        rows_r, cards_r = keyr // n_card, keyr % n_card
        idx = np.flatnonzero(has)
        r_of = ref[idx]
        start = np.searchsorted(rows_r, r_of, side="left"); stop = np.searchsorted(rows_r, r_of, side="right")
        cnt_per = stop - start
        rep_row = np.repeat(idx, cnt_per)
        pos = np.repeat(start, cnt_per) + (np.arange(cnt_per.sum()) - np.repeat(np.cumsum(cnt_per) - cnt_per, cnt_per))
        cards = cards_r[pos]
        at_r = lookup(okeys, ocnt, ref[rep_row] * n_card + cards)
        at_b = lookup(okeys, ocnt, base[rep_row] * n_card + cards)
        new = np.zeros(n, np.int64)
        np.add.at(new, rep_row, (at_r > at_b).astype(np.int64))
        save("b2_opp_deploys", np.where(has, (new > 0).astype(np.int8), -1))

    if not done("b1_opp_acts"):
        opp_hand = scalar_col(d, "opp_hand_size", fmt)
        # per my row on MY turn: their hand shrank at this row against my previous row in the same turn
        o_hand = opp_hand[order]; o_turn = turn[order]; o_mine = mine[order]
        prev_same = np.r_[False, (gs[1:] == gs[:-1]) & (o_turn[1:] == o_turn[:-1])]
        drop = np.r_[False, o_hand[1:] < o_hand[:-1]] & prev_same & o_mine
        # events counted per (group, turn); a row's label: any event after it in its own turn (mine) or in my next turn
        tkey = gs * big + o_turn
        cum = np.cumsum(drop)
        first = np.searchsorted(tkey, tkey, side="left"); lastp = np.searchsorted(tkey, tkey, side="right") - 1
        after_own = cum[lastp] - cum[np.arange(n)]                  # events later in this turn, in sorted order
        # my next turn (t + 1 when it is theirs now): its whole event count, if any row of it exists
        q_next = gs * big + o_turn + 1
        f2 = np.searchsorted(tkey, q_next, side="left"); l2 = np.searchsorted(tkey, q_next, side="right") - 1
        has_next = l2 >= f2
        ev_next = np.where(has_next, cum[np.maximum(l2, 0)] - np.where(f2 > 0, cum[np.maximum(f2 - 1, 0)], 0), 0)
        # a window is complete only once a later turn has started in the game
        gmax = np.zeros(int(game.max()) + 1, np.int64); np.maximum.at(gmax, game, turn)
        o_game = game[order]
        lab_sorted = np.where(o_mine, np.where(gmax[o_game] > o_turn, (after_own > 0).astype(np.int8), -1),
                              np.where(has_next & (gmax[o_game] > o_turn + 1), (ev_next > 0).astype(np.int8), -1))
        b1 = np.empty(n, np.int8); b1[order] = lab_sorted
        save("b1_opp_acts", b1)

    if not done("d1_wasted") or not done("d1p_wasted_play"):
        # the encoder writes mana source counts divided by MANA_SCALE, stored at reduced precision; a label is a whole
        # number of mana, so anything further from an integer than that precision is a different scale
        mana = scalar_col(d, "my_mana_total", fmt) * MANA_SCALE
        opp_mana = scalar_col(d, "opp_mana_total", fmt) * MANA_SCALE
        assert np.abs(mana - np.rint(mana)).max() < 0.05, "my_mana_total is not a count / %d" % MANA_SCALE
        # *** READ THE MANA AFTER THE LAST ACTION, NOT BEFORE IT. *** My own last row shows my mana BEFORE its pick, so a
        # cast there would count as wasted. The last row of EITHER seat before my next untap is read instead: the
        # opponent's view of my mana comes after everything I spent; my own row counts as is when I passed, and less
        # the pick's mana value when I did not (an approximation: cost changes and X are not in it).
        # games are contiguous but their ids are not in order: search a game-sorted copy (stable, so rows keep order)
        gorder = np.argsort(game, kind="stable")
        gt = game[gorder] * big + turn[gorder]
        lpos = np.searchsorted(gt, game * big + t_next, side="left") - 1
        lrow = gorder[np.maximum(lpos, 0)]
        assert (game[lrow] == game)[has].all(), "the last row before my next untap left the game"
        F = fmt["cand_feat"]
        coff = np.r_[0, np.cumsum(d["n_cand"].astype(np.int64))]
        cfoff = np.r_[0, np.cumsum(d["cand_feat_nnz"].astype(np.int64))]
        mine_last = np.unique(lrow[(seat[lrow] == seat) & has])
        pc = coff[mine_last] + d["chosen"][mine_last].astype(np.int64)
        nf = cfoff[pc + 1] - cfoff[pc]
        fpos = np.repeat(cfoff[pc], nf) + (np.arange(nf.sum()) - np.repeat(np.cumsum(nf) - nf, nf))
        fr = np.repeat(mine_last, nf)
        fidx = np.asarray(d["cand_feat_idx"][fpos]).astype(np.int64); fval = np.asarray(d["cand_feat_val"][fpos])
        pick_pass = np.zeros(n, bool); pick_mv = np.zeros(n)
        pick_pass[fr[(fidx == F.index("is_pass")) & (fval > 0)]] = True
        hit = fidx == F.index("mana_value")
        pick_mv[fr[hit]] = fval[hit].astype(np.float64) * MANA_SCALE
        after = np.where(seat[lrow] == seat, np.where(pick_pass[lrow], mana[lrow], mana[lrow] - pick_mv[lrow]),
                         opp_mana[lrow])
        wasted = np.where(has, np.clip(np.rint(after), 0, CAP_MANA), -1).astype(np.int64)
        if not (out / "d1_wasted.npy").exists():
            save("d1_wasted", wasted)
        if not (out / "d1p_wasted_play.npy").exists():
            # my last SPELL decision on their turn in the window: did it offer a play, and did I pass?
            F = fmt["cand_feat"]
            sp = fmt["decision_types"].index("spell")
            is_spell_row = (d["decision_type"] == sp) & ~mine
            o_sp = is_spell_row[order]
            # last such row at or before `pos_ref - 1` within the group: cumulative max of positions
            pos_arr = np.where(o_sp, np.arange(n), -1)
            lp = np.maximum.accumulate(pos_arr)[np.maximum(pos_ref - 1, 0)]
            # the last spell row must lie in this row's group and window (from the start of their turn, for my rows)
            lpos = np.maximum(lp, 0)
            in_group = gs[lpos] == (game * 2 + seat)
            in_window = order[lpos] >= np.where(mine, base, np.arange(n))
            cand_row = np.where((lp >= 0) & in_group & in_window & has, order[lpos], -1)
            # per such row: a play offered (a spell, or a non-mana ability; not a land, not a pass), and a pass picked
            rows_q = np.unique(cand_row[cand_row >= 0])
            coff = np.r_[0, np.cumsum(d["n_cand"].astype(np.int64))]
            cfoff = np.r_[0, np.cumsum(d["cand_feat_nnz"].astype(np.int64))]
            ip, isp, iab, iman, ild = (F.index(k) for k in ("is_pass", "is_spell", "is_activated_ability",
                                                            "is_mana_ability", "is_land_drop"))
            nq = coff[rows_q + 1] - coff[rows_q]
            cands = np.repeat(coff[rows_q], nq) + (np.arange(nq.sum()) - np.repeat(np.cumsum(nq) - nq, nq))
            crow = np.repeat(rows_q, nq)
            nf = cfoff[cands + 1] - cfoff[cands]
            fpos = np.repeat(cfoff[cands], nf) + (np.arange(nf.sum()) - np.repeat(np.cumsum(nf) - nf, nf))
            fc = np.repeat(np.arange(len(cands)), nf)
            fidx = np.asarray(d["cand_feat_idx"][fpos]).astype(np.int64)
            on = np.asarray(d["cand_feat_val"][fpos]) > 0
            flag = {k: np.zeros(len(cands), bool) for k in (ip, isp, iab, iman, ild)}
            for k in flag:
                flag[k][fc[on & (fidx == k)]] = True
            play = (flag[isp] | (flag[iab] & ~flag[iman])) & ~flag[ild] & ~flag[ip]
            offered = np.zeros(n, bool); passed = np.zeros(n, bool)
            np.logical_or.at(offered, crow, play)
            is_pick = (cands - np.repeat(coff[rows_q], nq)) == d["chosen"][crow]
            passed[crow[is_pick]] = flag[ip][is_pick]
            log("d1p: %d end-of-window rows, %d candidates read" % (len(rows_q), len(cands)))
            held = np.where(cand_row >= 0, offered[np.maximum(cand_row, 0)] & passed[np.maximum(cand_row, 0)], False)
            d1p = np.where(has, ((wasted > 0) & held).astype(np.int8), -1)
            save("d1p_wasted_play", d1p)
    log("done")


if __name__ == "__main__":
    main()
