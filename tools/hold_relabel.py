"""Where did our self-play already HOLD an instant-speed card for the opponent's turn, expressed as HoldOptions' "hold X
until their W" choices?

Hindsight relabelling, offline, over finished corpora. At every decision where Java would offer hold candidates (our
own main phase, stack empty, an instant-speed card or ability among the options -- HoldOptions.build), it writes the
hold candidates exactly as Java builds them (each card's FIRST cast option, then the window), and a target:

  * the hold of card X in window W, when this was the LAST of our main-phase decisions this turn at which X was
    offered, the policy passed here, X was not cast later this turn, and X was cast on the opponent's next turn in W;
  * otherwise the decision's own recorded choice (a cast now, or a pass that held nothing).

Windows, read off the row that cast X on their turn: ANSWER when anything was on the stack; else END (their end step,
or their second main phase), COMBAT (any combat step), EARLY (upkeep, draw, first main phase).

SECOND MAIN (HoldOptions MAIN2): at every decision in our FIRST main phase with the stack empty, every card or ability
castable there (any speed; the first cast option of each, recorded as its representative: the candidate itself is
the PASS with X as its primary, HoldOptions.holdMain2) gets "hold X until our second main phase". Target: when the
policy passed here, this was the last first-main decision offering X, and X's next cast this turn came in our second
main phase with the stack empty.

PASS THE TURN (HoldOptions PASS_TURN, carried as window 5 on the PASS candidate): offered beside them when anything
is castable. Target: when the policy passed here, nothing above was the target, and it cast nothing more on its own
turn with the stack empty.

A corpus that already offered the instant-speed holds (its rows carry is_hold candidates, played with -Daz.holdopts)
gets only the second-main and pass-the-turn candidates (its recorded holds are passes that hold something: never a
target row), and no replan rows: those were offered as played.

REPLANS (HoldOptions.replan): while a card is held, every decision on their turn with a spell or ability of THEIRS on
top of the stack and the held card castable offers that card's holds for the windows still ahead. Their target is the
recorded choice: casting it now if it was cast then, otherwise the pass that keeps the plan (in hindsight the plan's
window is the one the card was finally cast in, so a replan never re-times it).

The fitter (later, on the net that will play) adds these candidates to the recorded ones: a hold candidate is its
representative candidate's row with CandidateFeatures.HOLD_NAMES set -- the same vector Java computes.

EFFECTIVE PICKS (a corpus that recorded every hold kind, HoldOptions with second-main holds): for every row whose
recorded choice is a plain pass that PLAYED OUT exactly as one of the row's hold candidates would have, that candidate's
index, in <corpus>/effective_pick.npy (-1 elsewhere). train_rollout swaps a replay pair's picks for them, so the
rollout label credits the hold the game actually played rather than the bare pass. Exactly, meaning the hold's own
execution (HoldOptions.pick) would have made the same moves:
  * second main: the plain pass ended our first main phase, nothing was cast on our turn before our second main, and
    the first decision there with the stack empty cast X;
  * pass the turn: the plain pass ended our first main phase and nothing was cast on our turn with the stack empty after;
  * their turn: the plain pass ended our main phases, and X was next cast on their turn either in response to
    something (ANSWER) or at the first decision of its window with the stack empty (EARLY / COMBAT / END).

Writes <corpus>/hold_relabel.npz: rows, the CSR of each row's holds (representative candidate index within the row,
window), and target_hold (index into the row's holds, -1 = keep the recorded choice). Prints counts as it goes.

    .venv/Scripts/python.exe -m tools.hold_relabel --corpora "data/az/c_frf2vfit_c0*"
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.rnad_corpus import CorpusFiles  # noqa: E402  the corpus's files

WINDOWS = ("early", "combat", "answer", "end", "main2", "turn")
EARLY, COMBAT, ANSWER, END, MAIN2, PASS_TURN = range(6)
STACK = 3
F_IS_PASS, F_IS_SPELL, F_IS_ACTIVATED = 0, 1, 2


def _instant_spells() -> set[str]:
    """Card names castable at instant speed as SPELLS: instants and flash cards (the catalog's type and text)."""
    out = set()
    for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8")):
        seg = e["segment"].split(" | ")
        if not seg[0].startswith("{"):
            seg = [""] + seg
        _, typ, text = (seg + ["", "", ""])[:3]
        if "Instant" in typ or re.search(r"(^|\n|\. )Flash\b", text):
            out.add(e["name"].lower())
    return out


def relabel(d: Path, instants: set, cand_names: list[str], log) -> dict:
    t0 = time.time()
    files = CorpusFiles(d)
    fmt = files.format()
    sc = files.listed(fmt, "scalars")
    phases = fmt["phases"]
    types = files.listed(fmt, "decision_types")
    t_spell = types.index("spell")
    f_loyalty = cand_names.index("is_loyalty_ability")
    f_land, f_mana = cand_names.index("is_land_drop"), cand_names.index("is_mana_ability")
    f_hold = cand_names.index("is_hold")
    names = files.card_names()

    game = files.load("game")
    seat = files.load("seat").astype(np.int64)
    turn = files.load("turn").astype(np.int64)
    dt = files.load("decision_type")
    n = len(game)
    # scalars: is_my_turn, phase (index / (N-1))
    snnz = files.load("scalars_nnz").astype(np.int64)
    srow = np.repeat(np.arange(n), snnz)
    si = files.load("scalars_idx").astype(np.int64)
    sv = files.load("scalars_val").astype(np.float32)
    mine = np.zeros(n, bool)
    mine[srow[(si == sc.index("is_my_turn")) & (sv > 0.5)]] = True
    phase = np.zeros(n, np.int64)
    pm = si == sc.index("phase_id")
    phase[srow[pm]] = np.rint(sv[pm] * (len(phases) - 1)).astype(np.int64)
    pname = np.array(phases)[phase]
    # the stack: any zone-3 card; and whether its TOP item (slot 0) is ours (the card feature 'mine')
    mc = int(fmt["max_cards"])
    znnz = files.load("zone_nnz").astype(np.int64)
    zrow = np.repeat(np.arange(n), znnz)
    zone = files.load("zone_slot").astype(np.int64) // mc
    stack = np.zeros(n, bool)
    stack[zrow[zone == STACK]] = True
    cf = files.listed(fmt, "card_feat")
    fdim = int(fmt["card_feat_dim"])
    zfn = files.load("zone_feat_nnz").astype(np.int64)
    zfr = np.repeat(np.arange(n), zfn)
    zfi = files.load("zone_feat_idx").astype(np.int64)
    zfv = files.load("zone_feat_val").astype(np.float32)
    top_ours = np.zeros(n, bool)
    top_ours[zfr[(zfi == (STACK * mc) * fdim + cf.index("mine")) & (zfv > 0.5)]] = True
    # candidates: primary card, and the three flags we need from the action features
    nc = files.load("n_cand").astype(np.int64)
    cst = np.r_[0, np.cumsum(nc)]
    prim = files.load("cand_primary").astype(np.int64)
    chosen = files.load("chosen").astype(np.int64)
    fnnz = files.load("cand_feat_nnz").astype(np.int64)
    frow = np.repeat(np.arange(len(fnnz)), fnnz)                       # candidate index of each feature entry
    fi = files.load("cand_feat_idx").astype(np.int64)
    fv = files.load("cand_feat_val").astype(np.float32)
    # is_pass, is_spell, is_activated, loyalty, land drop, mana ability, is_hold (a hold this corpus offered as played)
    cflag = np.zeros((len(fnnz), 7), bool)
    for j, col in enumerate((F_IS_PASS, F_IS_SPELL, F_IS_ACTIVATED, f_loyalty, f_land, f_mana, f_hold)):
        m = (fi == col) & (fv > 0.5)
        cflag[frow[m], j] = True

    played_holds = bool(cflag[:, 6].any())

    def castkey(c: int) -> tuple | None:
        """(card, is_spell) for any cast of a card or ability (not a land, a mana ability, a pass or a hold)."""
        if cflag[c, 0] or cflag[c, 4] or cflag[c, 5] or cflag[c, 6] or not (cflag[c, 1] or cflag[c, 2]):
            return None
        return int(prim[c]), bool(cflag[c, 1])

    def real_pass(r: int) -> bool:
        k = int(chosen[r])
        return 0 <= k < nc[r] and cflag[int(cst[r] + k), 0] and not cflag[int(cst[r] + k), 6]

    def holdable(c: int) -> tuple | None:
        """(card, is_spell) for an instant-speed cast option, else None (HoldOptions.instantSpeed)."""
        if cflag[c, 0] or cflag[c, 6]:
            return None
        card = int(prim[c])
        if cflag[c, 1]:
            return (card, True) if names.get(card, "") in instants else None
        if cflag[c, 2] and not cflag[c, 3]:
            return (card, False)
        return None

    # the rows where Java offers holds, with their representative candidates (first cast option per card name)
    offer = {}
    for r in np.nonzero((dt == t_spell) & mine & ~stack & np.isin(pname, ("MAIN1", "MAIN2")))[0]:
        reps = {}
        for k in range(nc[r]):
            key = holdable(int(cst[r] + k))
            if key is not None and key not in reps:
                reps[key] = k
        if reps:
            offer[int(r)] = reps

    # casts of each card, per (game, seat, turn): the row and how (own turn later / their turn in window W)
    casts = {}
    for r in np.nonzero(dt == t_spell)[0]:
        k = int(chosen[r])
        if not 0 <= k < nc[r]:
            continue
        key = holdable(int(cst[r] + k))
        if key is None:
            continue
        casts.setdefault((int(game[r]), int(seat[r]), int(turn[r]), key), []).append(int(r))

    def window(r: int) -> int:
        if stack[r]:
            return ANSWER
        p = pname[r]
        if p in ("END_OF_TURN", "MAIN2", "CLEANUP"):
            return END
        if p.startswith("COMBAT"):
            return COMBAT
        return EARLY

    # the LAST offered row per (game, seat, turn, card) is the commitment point
    last = {}
    for r, reps in offer.items():
        for key in reps:
            g, s, t = int(game[r]), int(seat[r]), int(turn[r])
            last[(g, s, t, key)] = max(last.get((g, s, t, key), -1), r)

    PH = {p: i for i, p in enumerate(phases)}

    def ahead(r: int) -> list[int]:
        """HoldOptions.windowsAhead at this row's phase."""
        p = pname[r]
        w = [EARLY] if p in ("UNTAP", "UPKEEP", "DRAW", "MAIN1") else []
        if PH.get(p, 0) <= PH["COMBAT_DECLARE_ATTACKERS"]:
            w.append(COMBAT)
        return w + [ANSWER, END]

    entries = {}                      # row -> (holds [(rep k, window)], target index or -1)
    labelled = Counter()
    by_card = Counter()
    held = []                         # (label row, game, seat, turn, key, cast row)
    for r in sorted(offer):
        reps = offer[r]
        holds = [(k, w) for k in reps.values() for w in range(4)]
        tgt = -1
        k_ch = int(chosen[r])
        if 0 <= k_ch < nc[r] and cflag[int(cst[r] + k_ch), 0]:            # passed here
            g, s, t = int(game[r]), int(seat[r]), int(turn[r])
            for key, k in reps.items():
                if last.get((g, s, t, key)) != r:
                    continue
                if any(x > r for x in casts.get((g, s, t, key), [])):    # cast later this turn: not a hold
                    continue
                later = [x for x in casts.get((g, s, t + 1, key), []) if not mine[x]]
                if later:
                    w = window(min(later))
                    tgt = holds.index((k, w))
                    labelled[WINDOWS[w]] += 1
                    by_card[names.get(key[0], "?")] += 1
                    held.append((r, g, s, t, key, min(later)))
                    break
        entries[r] = (holds, tgt)
    if played_holds:                  # the corpus offered the instant-speed holds itself: keep only the new kinds
        entries, held = {}, []
        labelled.clear()
        by_card.clear()
    # second main and pass the turn: our first main phase, stack empty
    main1 = np.nonzero((dt == t_spell) & mine & ~stack & (pname == "MAIN1"))[0]
    later_casts = {}                  # (game, seat, turn) -> [(row, key, proactive)] of every cast this seat chose
    for r in np.nonzero((dt == t_spell) & mine)[0]:
        k = int(chosen[r])
        if 0 <= k < nc[r]:
            key = castkey(int(cst[r] + k))
            if key is not None:
                later_casts.setdefault((int(game[r]), int(seat[r]), int(turn[r])), []).append(
                    (int(r), key, not stack[r]))
    last1 = {}
    m2_offer = {}
    for r in main1:
        reps = {}
        for k in range(nc[r]):
            key = castkey(int(cst[r] + k))
            if key is not None and key not in reps:
                reps[key] = k
        if not reps:
            continue
        pk = next(k for k in range(nc[r]) if cflag[int(cst[r] + k), 0] and not cflag[int(cst[r] + k), 6])
        m2_offer[int(r)] = (reps, pk)
        for key in reps:
            gk = (int(game[r]), int(seat[r]), int(turn[r]), key)
            last1[gk] = max(last1.get(gk, -1), int(r))
    n_main2 = n_pass = 0
    for r, (reps, pk) in m2_offer.items():
        holds, tgt = entries.get(r, ([], -1))
        base = len(holds)
        holds = holds + [(k, MAIN2) for k in reps.values()] + [(pk, PASS_TURN)]
        if tgt < 0 and real_pass(r):
            g, s, t = int(game[r]), int(seat[r]), int(turn[r])
            after = [x for x in later_casts.get((g, s, t), []) if x[0] > r]
            for j, key in enumerate(reps):
                if last1.get((g, s, t, key)) != r:
                    continue
                nxt = next((x for x in after if x[1] == key), None)
                if nxt is not None and pname[nxt[0]] == "MAIN2" and nxt[2]:
                    tgt = base + j
                    labelled["main2"] += 1
                    by_card[names.get(key[0], "?")] += 1
                    n_main2 += 1
                    break
            if tgt < 0 and not any(x[2] for x in after):
                tgt = len(holds) - 1
                labelled["turn"] += 1
                n_pass += 1
        entries[r] = (holds, tgt)
    # the replans: their turn, their item on top of the stack, the held card castable -- up to the row that cast it
    n_replan = 0
    for r0, g, s, t, key, cast_row in held:
        for r in range(r0 + 1, cast_row + 1):
            if int(game[r]) != g or int(seat[r]) != s or int(turn[r]) != t + 1 or mine[r] or not stack[r] \
                    or top_ours[r] or dt[r] != t_spell:
                continue
            k = next((j for j in range(nc[r]) if holdable(int(cst[r] + j)) == key), None)
            if k is None:
                continue
            entries[r] = ([(k, w) for w in ahead(r)], -1)
            n_replan += 1
    n_eff = effective_picks(d, fmt, cand_names, game, seat, turn, dt, t_spell, mine, stack, pname, nc, cst, prim,
                            chosen, cflag, castkey, fi, fv, frow, log)
    if n_eff or "hold_main2" in cand_names and int(fmt["cand_feat_dim"]) == len(cand_names):
        return {"rows": n, "effective_picks": n_eff}  # it offered every hold kind as played: nothing to add to it
    rows, offs, rep_idx, win, target = [], [0], [], [], []
    for r in sorted(entries):
        holds, tgt = entries[r]
        rows.append(r)
        rep_idx.extend(k for k, _ in holds)
        win.extend(w for _, w in holds)
        offs.append(len(rep_idx))
        target.append(tgt)
    np.savez(d / "hold_relabel.npz", rows=np.asarray(rows, np.int64), offsets=np.asarray(offs, np.int64),
             rep=np.asarray(rep_idx, np.int16), window=np.asarray(win, np.int8),
             target_hold=np.asarray(target, np.int16), windows=np.array(WINDOWS))
    stats = {"rows": n, "effective_picks": n_eff, "played_holds": played_holds, "offer_rows": len(rows), "replan_rows": n_replan,
             "holds": len(rep_idx), "main2_targets": n_main2, "pass_turn_targets": n_pass,
             "hold_targets": int(sum(labelled.values())),
             "by_window": dict(labelled), "top_cards": by_card.most_common(12), "seconds": round(time.time() - t0, 1)}
    log(f"{d.name}: {json.dumps(stats)}")
    return stats


def effective_picks(d, fmt, cand_names, game, seat, turn, dt, t_spell, mine, stack, pname, nc, cst, prim, chosen,
                    cflag, castkey, fi, fv, frow, log) -> dict:
    """Writes effective_pick.npy (see the module docstring); returns counts per kind. Nothing for a corpus that did not
    record the second-main and pass-the-turn candidates."""
    if "hold_main2" not in cand_names or int(fmt["cand_feat_dim"]) != len(cand_names):
        return {}
    c_hold = cand_names.index("is_hold")
    w_cols = [cand_names.index(c) for c in ("hold_early", "hold_combat", "hold_answer", "hold_end", "hold_main2",
                                            "pass_turn")]
    cw = np.full(len(cflag), -1, np.int64)                          # each candidate's hold window, -1 = not a hold
    for w, col in enumerate(w_cols):
        cw[frow[(fi == col) & (fv > 0.5)]] = w
    n = len(game)
    eff = np.full(n, -1, np.int16)
    counts = Counter()

    def ch_key(r):
        k = int(chosen[r])
        return castkey(int(cst[r] + k)) if 0 <= k < nc[r] else None

    def plain_pass(r):
        k = int(chosen[r])
        return 0 <= k < nc[r] and cflag[int(cst[r] + k), 0] and cw[int(cst[r] + k)] < 0

    def cand(r, w, card=None):
        for k in range(nc[r]):
            c = int(cst[r] + k)
            if cw[c] == w and (card is None or int(prim[c]) == card):
                return k
        return -1

    spell = dt == t_spell
    bounds = np.r_[0, np.nonzero(np.diff(game))[0] + 1, n]          # a corpus holds each game's rows contiguously
    for gi in range(len(bounds) - 1):
        lo, hi = int(bounds[gi]), int(bounds[gi + 1])
        for r in range(lo, hi):
            if not (spell[r] and mine[r] and not stack[r] and pname[r] in ("MAIN1", "MAIN2") and plain_pass(r)):
                continue
            s, t = int(seat[r]), int(turn[r])
            end = lo + int(np.searchsorted(turn[lo:hi], t + 1, side="right"))   # turns never decrease in a game
            ours = [x for x in range(r + 1, end) if int(seat[x]) == s and int(turn[x]) == t and spell[x]]
            theirs = [x for x in range(r + 1, end) if int(seat[x]) == s and int(turn[x]) == t + 1 and spell[x]
                      and not mine[x]]
            done = False
            if pname[r] == "MAIN1":
                m2 = next((x for x in ours if pname[x] == "MAIN2" and not stack[x]), None)
                before = [x for x in ours if m2 is None or x < m2]
                key = ch_key(m2) if m2 is not None else None
                if m2 is not None and key is not None and not any(ch_key(x) is not None for x in before):
                    k = cand(r, 4, key[0])
                    if k >= 0:
                        eff[r], done = k, True
                        counts["main2"] += 1
                if not done and not any(ch_key(x) is not None and not stack[x] for x in ours):
                    k = cand(r, 5)
                    if k >= 0:
                        eff[r], done = k, True
                        counts["turn"] += 1
            if done or any(pname[x] in ("MAIN1", "MAIN2") and not stack[x] for x in ours):
                continue                                             # not the pass that ended our main phases
            cast_ours = {ch_key(x) for x in ours} - {None}
            first_empty = {}                                         # window -> their turn's first empty-stack decision
            for x in theirs:
                if stack[x]:
                    continue
                p = pname[x]
                w = 0 if p in ("UPKEEP", "DRAW", "MAIN1") else 1 if p == "COMBAT_DECLARE_ATTACKERS" else                     3 if p == "END_OF_TURN" else -1
                if w >= 0:
                    first_empty.setdefault(w, x)
            for x in theirs:
                key = ch_key(x)
                if key is None or key in cast_ours:
                    continue
                w = 2 if stack[x] else next((w for w, y in first_empty.items() if y == x), -1)
                k = cand(r, w, key[0]) if w >= 0 else -1
                if k >= 0:
                    eff[r] = k
                    counts[WINDOWS[w]] += 1
                break                                                # only the first of their-turn casts can be it
    np.save(d / "effective_pick.npy", eff)
    log(f"{d.name}: effective picks {dict(counts)}")
    return dict(counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", required=True)
    ap.add_argument("--candidate-layout", type=Path, default=ROOT / "data" / "candidate_layout.txt",
                    help="any layout holding the ABIL block (is_loyalty_ability); the flag columns are layout-stable")
    ap.add_argument("--log", type=Path, default=ROOT / "logs" / "hold_relabel.log")
    a = ap.parse_args()
    cand_names = [l.split("\t", 1)[1].strip() for l in a.candidate_layout.read_text(encoding="utf-8").splitlines()
                  if l and not l.startswith("#")]
    instants = _instant_spells()

    def log(msg):
        print(msg, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    for g in a.corpora:
        for d in sorted(glob.glob(g)):
            dd = Path(d)
            if (dd / "collected.json").exists() or (dd / "batch_done.json").exists():
                relabel(dd, instants, cand_names, log)


if __name__ == "__main__":
    main()
