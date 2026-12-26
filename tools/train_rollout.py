"""Train the policy on single-deviation ROLLOUTS: what did playing this alternative instead of the greedy pick do to the outcome?

A rollout corpus (`rnad_loop --rollouts K`, SelfPlay cmd "rollout") holds, per deal, one GREEDY base
game and up to K replays of it, each greedy except at ONE decision t where the net played a plausible
alternative (top-k, p >= minp, not tied). A game is an exact function of its seed, so a replay's prefix
IS the base game's -- SelfPlay checks every earlier pick and marks a replay `diverged` otherwise -- and
the seat-relative outcome difference

    A = outcome(replay) - outcome(base)      in {-2, 0, +2}

is a counterfactual advantage of the alternative over the greedy pick AT THAT STATE, under the greedy
continuation. No importance ratio, no temperature, no value baseline: the base game is the baseline,
played on the same deal with the same draws. Policy-only at runtime; the rollout is the real game, so
averaged over deals the advantage is the information-state one.

The update, per deviation row s (the replay's row at t):

    loss = - A/2 * (log pi(alt|s) - log pi(greedy|s))  +  eta * KL(pi(.|s) || pi_ref(.|s))

d/dlogits of the log-ratio is e_alt - e_greedy (the softmax terms cancel), so each row moves exactly two
logits by a bounded amount. pi_ref is the anchor (a trust region). Rows with A == 0 carry only the KL.

    python tools/train_rollout.py --corpus data/az/c_<run>_g000 --init <ck>.pt --out <ck2>.pt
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
from mtg_az.layout import LAYOUT_HASH                              # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus, GRAD_BATCH_CELLS        # noqa: E402
from mtg_az.rnad_feed import NetFeed                               # noqa: E402
from tools import train_rnad as T                                  # noqa: E402
from mtg_az.rollout_loss import gap_readout, masked_kl, pairwise_pg   # noqa: E402,F401  (ONE definition)

# rollouts.tsv winner of a DRAWN game (SelfPlay.ROLL_DRAW): a known outcome worth 0 to both seats, unlike -1
# (unfinished, no outcome) and -2 (retired at the label horizon).
ROLL_DRAW = -3


def outcome(winner: int, seat: int) -> float:
    """The seat's result on the value scale: +1 won, -1 lost, 0 a draw."""
    return 0.0 if winner == ROLL_DRAW else (1.0 if winner == seat else -1.0)


class _ValueAt:
    """V for a seat at the first decision at or after a turn, per game, from the corpus `value` column
    (the PLAYING net's value head, acting-seat perspective).

    *** tail_v: WHAT TO DO WHEN A GAME ENDED INSIDE THE WINDOW. ***
    The original answer was "return the outcome". That is correct as a VALUE and useless as a
    PAIRED LABEL: both legs of a non-flipping deviation then return the same +-1 and cancel to
    exactly 0, so the deviation is scored as if it did nothing. That silently zeroes a large share
    of deviations -- and they are not a random share, they are the LATE ones, where a game ends
    within H turns of the deviation. It is also why a longer H grades FEWER deviations than a
    shorter one: a wider window catches more games ending inside it.

    *** BOTH LEGS ARE READ AT THE SAME TURN: THE FIRST TURN AFTER THE EARLIER GAME ENDED (pair). ***
    There the finished leg is worth its outcome and the other leg its V. So losing later beats losing
    sooner, and winning sooner beats winning later, by as much as the value head says the extra turns
    are worth; two legs that ended on the same turn compare nothing and score 0. Reading each leg at
    its OWN last decision instead (the rule this replaced) took both readings about a turn before
    each leg's end, where a calibrated head reads nearly the same in both, so the pair cancelled to
    noise whatever the deviation did to how long the seat survived.

    *** BUT ONLY WHERE THE OUTCOME SAYS NOTHING. *** A deviation that FLIPPED the game keeps its
    true, certain +-2: estimating there would buy coverage with signal. The caller therefore asks
    for the common turn only for deviations whose outcome difference is 0.
    """

    def __init__(self, corpus, values=None, tail_v: bool = False):
        # value.npy is written by CorpusWriter but not loaded by RnadCorpus (no trainer reads it).
        # `values` overrides it so the label can read a head refit THIS generation -- otherwise the
        # per-generation value fit cannot affect this generation's labels at all, and a mc-vs-td
        # comparison comes back BIT-IDENTICAL.
        self.v = (np.asarray(values, dtype=np.float64) if values is not None
                  else np.asarray(np.load(corpus.dir / "value.npy"), dtype=np.float64))
        assert len(self.v) == len(corpus.game), "value.npy has %d rows, corpus %d" % (len(self.v), len(corpus.game))
        self.c = corpus
        self.tail_v = bool(tail_v)
        self.blocks = {int(corpus.game[b[0]]): b for b in corpus.game_blocks}
        self.end = {g: int(corpus.turn[b].max()) for g, b in self.blocks.items()}   # each game's final turn
        self.n_tail = self.n_outcome = self.n_v = 0     # which branch the label actually came from
        self.last_was_outcome = False                   # did the MOST RECENT call fall back?

    def __call__(self, game: int, seat: int, turn_min: int, winner: int) -> float:
        """The seat's V at its first decision at or after turn_min; its outcome if it has none (the game ended)."""
        self.last_was_outcome = False
        b = self.blocks.get(game)
        if b is not None:
            m = (self.c.seat[b] == seat) & (self.c.turn[b] >= turn_min)
            if m.any():
                self.n_v += 1
                return float(self.v[b[np.argmax(m)]])
        self.n_outcome += 1
        self.last_was_outcome = True
        return outcome(winner, seat)

    def pair(self, ga: int, gb: int, seat: int, turn_min: int, wa: int, wb: int, tail: bool) -> tuple:
        """(V of leg a, V of leg b, either fell back to its outcome) at turn_min -- or, with tail_v and tail, at the
        first turn after the earlier game ended when that comes first (the class docstring)."""
        t = turn_min
        common = self.tail_v and tail and ga in self.end and gb in self.end
        if common:
            t = min(turn_min, min(self.end[ga], self.end[gb]) + 1)
        va = self(ga, seat, t, wa)
        oa = self.last_was_outcome
        vb = self(gb, seat, t, wb)
        ob = self.last_was_outcome
        if common and t < turn_min:
            self.n_tail += 1
        return va, vb, oa or ob


LAM_MAX_H = 12          # horizons blended into a lambda-return before the outcome term takes over


def _uses_value_mode(m) -> bool:
    return isinstance(m, str) and (m == "td" or m.startswith("lam:"))


def load_deviations(corpus, tsv: Path, horizon=0, values=None, tail_v: bool = False,
                    aim_calib=None, effective=None) -> dict:
    """rollouts.tsv -> the deviation rows and their advantages, plus the readout the journal carries.

    horizon 0: A = outcome(replay) - outcome(base). horizon H > 0: A = V(replay) - V(base) for the
    deviating seat at its first decision H or more turns after the deviation (the game's outcome if it
    ended first) -- a GRADED advantage, nonzero for deviations that shift a game without flipping it.

    *** horizon "lam:X": THE LAMBDA-RETURN, BECAUSE A FIXED HORIZON IS BIASED. ***
    A fixed H reads ONE static V-difference at one turn, and 2 turns after a deviation is often too
    early for its effect to exist. Agreement with the realised winner climbs with H -- the same
    monotone climb seen on combat pairs in tools/train_solver_rank.py, where the error is the value
    head's SHORT-HORIZON bias, not noise, and a model fitting an inaccurate proxy "gets good at the
    proxy and worse at the game".

        A = [ (1-lam) * sum_k lam^(k-1) * (V_r(T+k) - V_b(T+k))  +  lam^K * outcome_adv ] / wsum

    lam -> 0 is the H=1 label; lam -> 1 is the pure outcome, unbiased but nonzero on only the few
    deviations that flip the game. The blend keeps every deviation informative while trusting the truth, and
    renormalising by wsum means a game that ended early is not down-weighted. Ported from
    train_solver_rank.build_pairs, which is the one definition of this label.
    """
    lam = None
    if isinstance(horizon, str) and horizon.startswith("lam:"):
        lam = float(horizon.split(":", 1)[1])
        horizon = 1                       # any H > 0 turns the value reader on
    else:
        horizon = int(horizon)
    vat = _ValueAt(corpus, values, tail_v=tail_v) if horizon > 0 else None
    games_of = {}
    with tsv.open(newline="") as f:
        lines = list(csv.DictReader(f, delimiter="\t"))
    base = {}
    for r in lines:
        if r["role"] == "0":
            base[r["deal"]] = int(r["winner"])
            games_of[r["deal"]] = int(r["game"])
    # *** WHICH REPLAYS WERE AIMED. *** SelfPlay lists every replay it aimed at a one-ply value disagreement in
    # aimed.tsv (deal, role, the decision and the alternative, the value gap); every other replay was drawn from
    # the policy. The readout splits by that source so the two kinds of deviation can be compared on one corpus.
    aimed = {}
    _ap = tsv.parent / "aimed.tsv"
    if _ap.exists():
        with _ap.open(newline="") as f:
            for r in csv.DictReader(f, delimiter="	"):
                aimed[(r["deal"], r["role"])] = (r["dev_t"], r["dev_alt"], float(r["gap"]))

    # *** aim_calib (b, c, d): AN AIMED PAIR'S HORIZON LABEL AS THE OUTCOME IT PREDICTS, b * V + c + d * gap. ***
    # The judge that aims a replay also grades it at the horizon, and on the decisions it was confident about it rates
    # its own choice above what the games then show, more so the larger its gap. The coefficients are a regression of
    # the outcome difference on the horizon label and the gap, over aimed pairs whose games finished. Applied only to a pair whose two legs both read V at the horizon: a leg
    # that ended first already carries its outcome, which needs no correction. Policy-drawn pairs are never touched.
    def _cal(x, deal, role):
        am = aimed.get((str(deal), str(role))) if aim_calib is not None else None
        if am is None:
            return x
        b, c, d = aim_calib
        return b * x + c + d * am[2]
    sources, gaps = [], []
    outcome_adv = []
    key = corpus.game.astype(np.int64) * 1_000_000 + corpus.decision_index.astype(np.int64)
    where = {int(k): i for i, k in enumerate(key)}
    rows, alt, grd, adv, types, deals, roles = [], [], [], [], [], [], []
    n_trunc = n_trunc_short = 0
    n_eff_alt = n_eff_base = n_eff_same = 0

    n_aim_replaced = [0]

    def _src(r):
        am = aimed.get((r["deal"], r["role"]))
        if am is not None and am[0] == r["dev_t"] and am[1] != r["dev_alt"]:
            # the aimed alternative was a cast the veto rejected and the replay played the policy's next plausible
            # alternative instead (NetAgent.vetoFallback): a valid replay of what it played, but no longer aimed
            n_aim_replaced[0] += 1
            am = None
        elif am is not None and (am[0], am[1]) != (r["dev_t"], r["dev_alt"]):
            raise SystemExit("aimed.tsv names deal %s role %s at decision %s alt %s, but rollouts.tsv replayed "
                             "decision %s alt %s" % (r["deal"], r["role"], am[0], am[1], r["dev_t"], r["dev_alt"]))
        sources.append("value" if am is not None else "policy")
        gaps.append(am[2] if am is not None else float("nan"))
    pure_v = []          # per deviation: BOTH legs read a real V, no outcome fallback anywhere
    n_rep = n_div = n_unfinished = n_missing = n_mismatch = 0
    n_vetoed = 0
    for r in lines:
        if r["role"] == "0":
            continue
        # *** COMBAT ROWS ARE NOT POLICY DEVIATIONS. *** -Daz.rollcombat replays the solver's runner-up, and its
        # dev_t is a DECLARATION index, not a decision index -- joining it on (game, dev_t) like the rows below
        # would silently land on whatever decision happens to carry that index. They train the solver's value head
        # (a ranking loss on the pair), not the policy, so they are skipped here rather than filtered downstream.
        if r.get("type", "").startswith("combat_"):
            continue
        n_rep += 1
        if r["diverged"] == "2":
            n_vetoed += 1                     # the deviation was a cast that changes nothing: nothing to measure
            continue
        if r["diverged"] == "1":
            n_div += 1
            continue
        wd, wb = int(r["winner"]), base.get(r["deal"], -1)
        # winner -2: SelfPlay rolltrunc retired the replay at its label horizon. It has no outcome; a fixed-horizon
        # V label needs none, as long as BOTH legs read a real V at T+H (checked below).
        trunc = wd == -2
        if trunc and (vat is None or lam is not None):
            raise SystemExit("this corpus has replays truncated at their label horizon: they carry no outcome, so "
                             "only a fixed --value-horizon no longer than the truncation can label them")
        if (wd < 0 and not trunc and wd != ROLL_DRAW) or (wb < 0 and wb != ROLL_DRAW):
            n_unfinished += 1
            continue
        i = where.get(int(r["game"]) * 1_000_000 + int(r["dev_t"]))
        if i is None:
            n_missing += 1
            continue
        s, a, g = int(r["dev_seat"]), int(r["dev_alt"]), int(r["base_pick"])
        # The row must BE the deviation: the replay recorded the alternative, at the deviating seat.
        if int(corpus.chosen[i]) != a or int(corpus.seat[i]) != s:
            n_mismatch += 1
            continue
        # *** THE PICK EACH GAME EFFECTIVELY PLAYED. *** A plain pass that played out exactly as one of the row's hold
        # candidates (tools/hold_relabel.py effective_pick.npy) is credited to that hold, in the replay's row and in the
        # base game's row at the same decision (both offered the same candidates: the replay shares the base's prefix).
        if effective is not None:
            jb = where.get(int(games_of[r["deal"]]) * 1_000_000 + int(r["dev_t"]))
            ea, eg = int(effective[i]), int(effective[jb]) if jb is not None else -1
            if (ea if ea >= 0 else a) == (eg if eg >= 0 else g):
                n_eff_same += 1               # both legs played the same hold: the pair compares nothing
                continue
            if ea >= 0:
                a = ea
                n_eff_alt += 1
            if eg >= 0:
                g = eg
                n_eff_base += 1
        rows.append(i)
        alt.append(a)
        grd.append(g)
        a_out = float("nan") if trunc else outcome(wd, s) - outcome(wb, s)
        if trunc:
            n_trunc += 1
            _a, _b, _o = vat.pair(int(r["game"]), games_of[r["deal"]], s, int(corpus.turn[i]) + horizon, wd, wb,
                                  tail=False)
            if _o:
                n_trunc_short += 1            # stopped before T+H: the horizon is longer than the truncation
                rows.pop(); alt.pop(); grd.pop()
                continue
            outcome_adv.append(a_out)
            pure_v.append(True)
            adv.append(_cal(_a - _b, r["deal"], r["role"]))
            _src(r)
            types.append(r["type"])
            deals.append(int(r["deal"]))
            roles.append(int(r["role"]))
            continue
        outcome_adv.append(a_out)
        if lam is not None:
            t0 = int(corpus.turn[i])
            gr, gb = int(r["game"]), games_of[r["deal"]]
            acc = wsum = 0.0
            for k in range(1, LAM_MAX_H + 1):
                w = (1.0 - lam) * lam ** (k - 1)
                _va, _vb, _ = vat.pair(gr, gb, s, t0 + k, wd, wb, tail=(a_out == 0.0))
                acc += w * (_va - _vb)
                wsum += w
            w = lam ** LAM_MAX_H          # the realised outcome carries the remaining weight
            acc += w * a_out
            wsum += w
            adv.append(acc / wsum)
        elif vat is not None:
            tmin = int(corpus.turn[i]) + horizon
            # the common turn only where the outcome difference is 0 -- see _ValueAt's docstring.
            _a, _b, _o = vat.pair(int(r["game"]), games_of[r["deal"]], s, tmin, wd, wb, tail=(a_out == 0.0))
            # *** CIRCULARITY GUARD. *** If either leg fell back to the OUTCOME, the label is partly
            # the very thing sign agreement scores it against -- and for a decisive deviation that
            # fallback returns +-2 with the correct sign BY CONSTRUCTION. A larger H ends more games
            # inside the window, so raising H inflates sign agreement for free unless these rows are
            # excluded. Scoring must be restricted to pure_v.
            _pure = not _o
            pure_v.append(_pure)
            adv.append(_cal(_a - _b, r["deal"], r["role"]) if _pure else _a - _b)
        else:
            adv.append(a_out)
        _src(r)
        types.append(r["type"])
        deals.append(int(r["deal"]))
        roles.append(int(r["role"]))
    adv_a = np.asarray(adv, dtype=np.float32)
    out_a = np.asarray(outcome_adv, dtype=np.float32)
    if n_trunc_short:
        print("WARNING: %d of %d truncated replays stopped before the label horizon and were dropped -- the "
              "horizon exceeds the truncation" % (n_trunc_short, n_trunc), file=sys.stderr, flush=True)
    # OUTCOME readouts over the pairs whose outcome is known: a truncated replay has none
    known = np.isfinite(out_a)
    graded = None
    if vat is not None and len(adv_a) > 1:
        _rd = vat.n_v + vat.n_tail + vat.n_outcome
        graded = {"horizon": ("lam:%g" % lam) if lam is not None else horizon,
                  "corr_with_outcome_adv": (round(float(np.corrcoef(adv_a[known], out_a[known])[0, 1]), 4)
                                            if known.sum() > 1 else None),
                  "mean_abs": round(float(np.abs(adv_a).mean()), 4),
                  # *** COVERAGE. *** A label that is exactly 0 trains nothing, and the zeros are
                  # not random -- they are the LATE deviations, where the game ended inside H.
                  "label_nonzero": round(float(np.mean(adv_a != 0)), 4),
                  "tail_v": bool(tail_v),
                  "tail_rule": "common_turn",   # both legs read at the first turn after the earlier end
                  "reads": {"V": round(vat.n_v / max(1, _rd), 4),
                            "tail_V": round(vat.n_tail / max(1, _rd), 4),   # pairs read at the common turn
                            "outcome": round(vat.n_outcome / max(1, _rd), 4)},
                  "sign_agree_on_decisive": round(float(np.mean(np.sign(adv_a[known & (out_a != 0)])
                                                                == np.sign(out_a[known & (out_a != 0)]))), 4)}
    # The rates below are always OUTCOME rates (did the winner change), whatever trains.
    by_type = {}
    for t in sorted(set(types)):
        m = np.asarray([x == t for x in types])
        k = m & known
        by_type[t] = {"n": int(m.sum()), "n_outcome": int(k.sum()),
                      "changed": round(float((out_a[k] != 0).mean()), 4) if k.any() else None,
                      "alt_better": round(float((out_a[k] > 0).mean()), 4) if k.any() else None,
                      "alt_worse": round(float((out_a[k] < 0).mean()), 4) if k.any() else None}
    # *** POLICY vs VALUE REPLAYS. *** mean_abs and big (|A| > 0.05) say how much a deviation of that source moves
    # the policy; alt_better (graded A > 0) says how often the alternative really was better at the horizon. For
    # value replays that is how often the one-ply value head's preference survives H turns of play, and
    # gap_corr is whether a larger one-ply gap predicts a larger label. policy_spell restricts the policy replays
    # to the decision type the aim covers, the like-for-like comparison.
    by_source = {}
    src_a = np.asarray(sources)
    gap_a = np.asarray(gaps, dtype=np.float64)
    typ_a = np.asarray(types)
    for name, m in (("value", src_a == "value"), ("policy", src_a == "policy"),
                    ("policy_spell", (src_a == "policy") & (typ_a == "spell"))):
        if not m.any():
            by_source[name] = {"n": 0}
            continue
        x = adv_a[m]
        k = m & known
        e = {"n": int(m.sum()), "mean_abs": round(float(np.abs(x).mean()), 4),
             "big": round(float((np.abs(x) > 0.05).mean()), 4),
             "alt_better": round(float((x > 0).mean()), 4), "alt_worse": round(float((x < 0).mean()), 4),
             "mean": round(float(x.mean()), 4),
             "se": round(float(x.std(ddof=1) / np.sqrt(len(x))), 4) if len(x) > 1 else None,
             "n_outcome": int(k.sum()),
             "outcome_alt_better": round(float((out_a[k] > 0).mean()), 4) if k.any() else None}
        if name == "value" and len(x) > 2:
            e["gap_mean"] = round(float(gap_a[m].mean()), 4)
            e["gap_corr"] = round(float(np.corrcoef(gap_a[m], x)[0, 1]), 4)
        by_source[name] = e
    readout = {"bases": len(base), "replays": n_rep, "diverged": n_div, "vetoed": n_vetoed, "aim_replaced": n_aim_replaced[0], "unfinished": n_unfinished,
               "missing_row": n_missing, "row_mismatch": n_mismatch, "used": len(rows),
               "effective_alt": n_eff_alt, "effective_base": n_eff_base, "effective_same": n_eff_same,
               "truncated": n_trunc, "truncated_short": n_trunc_short,
               "changed": round(float((out_a[known] != 0).mean()), 4) if known.any() else None,
               "alt_better": round(float((out_a[known] > 0).mean()), 4) if known.any() else None,
               "alt_worse": round(float((out_a[known] < 0).mean()), 4) if known.any() else None,
               "by_type": by_type, "by_source": by_source, "graded": graded}
    return {"rows": np.asarray(rows, dtype=np.int64), "alt": np.asarray(alt, dtype=np.int64),
            "greedy": np.asarray(grd, dtype=np.int64), "adv": adv_a, "adv_outcome": out_a,
            "readout": readout, "deal": np.asarray(deals, dtype=np.int64),
            "role": np.asarray(roles, dtype=np.int64),
            "source": np.asarray(sources),
            "pure_v": (np.asarray(pure_v, dtype=bool) if pure_v
                       else np.zeros(len(rows), dtype=bool)),
            "base_games": np.asarray(sorted(games_of.values()), dtype=np.int64)}


def _next_same_seat(corpus, rows) -> np.ndarray:
    """For every row, the row index of that seat's NEXT decision in the same game, or -1 at its last.

    TD needs the successor of THIS seat's information state. The corpus interleaves both seats, so
    the next ROW is usually the opponent's and its value is in the opponent's perspective -- taking
    it would bootstrap off a sign-flipped number. Walking each seat's own subsequence keeps the
    perspective fixed, which is the same reason vtrace_game carries a psgn array.
    """
    nxt = np.full(len(corpus.game), -1, dtype=np.int64)
    key = corpus.game.astype(np.int64) * 4 + corpus.seat.astype(np.int64)
    order = np.argsort(key, kind="stable")          # stable -> decision order within (game, seat)
    ks = key[order]
    for blk in np.split(order, np.flatnonzero(np.diff(ks) != 0) + 1):
        if len(blk) > 1:
            nxt[blk[:-1]] = blk[1:]
    return nxt


def _seat_blocks(corpus, rows) -> tuple:
    """The (game, seat) subsequences of `rows`, padded into one (B, L) index matrix.

    Built ONCE so the lambda recursion below is a handful of vector ops per refresh instead of a
    Python walk over every row. Root refreshes its target on a step budget precisely because the
    refresh has to be cheap enough to do often; a per-row loop 120 times is not.
    """
    rows = np.asarray(rows, dtype=np.int64)
    key = corpus.game[rows].astype(np.int64) * 4 + corpus.seat[rows].astype(np.int64)
    order = np.argsort(key, kind="stable")           # stable -> decision order within (game, seat)
    srt = rows[order]
    cuts = np.flatnonzero(np.diff(key[order]) != 0) + 1
    blocks = np.split(srt, cuts)
    blocks = [b for b in blocks if len(b) >= 2]      # a lone decision has no successor to bootstrap
    if not blocks:
        return np.zeros((0, 0), dtype=np.int64), np.zeros(0, dtype=np.int64)
    L = max(len(b) for b in blocks)
    idx = np.full((len(blocks), L), -1, dtype=np.int64)
    for i, b in enumerate(blocks):
        idx[i, :len(b)] = b
    return idx, np.array([len(b) for b in blocks], dtype=np.int64)


def _lambda_scan(idx: np.ndarray, lens: np.ndarray, v: np.ndarray, outcome: np.ndarray,
                 lam: float, out: np.ndarray) -> None:
    """The backward lambda recursion over every seat subsequence at once, written into `out`.

        G_t = (1-lam) * V(s_{t+1}) + lam * G_{t+1},   seeded at the seat's LAST decision with
        the realised outcome (terminal-only reward, gamma = 1).

    Column t of `idx` is position t of every block simultaneously, so the whole corpus takes L
    vector steps rather than one step per row.
    """
    B, L = idx.shape
    if B == 0:
        return
    g = np.zeros(B, dtype=np.float64)
    last = lens - 1
    for t in range(L - 1, -1, -1):
        active = t < lens
        if not active.any():
            continue
        nxt = idx[:, t + 1] if t + 1 < L else np.zeros(B, dtype=np.int64)
        here = np.where(idx[:, t] >= 0, idx[:, t], 0)
        boot = (1.0 - lam) * v[np.where(nxt >= 0, nxt, 0)] + lam * g
        g = np.where(t == last, outcome[here], boot)
        sel = np.flatnonzero(active)
        out[idx[sel, t]] = g[sel]


def _td_lambda_targets(net, corpus, feed, rows, dev, lam: float) -> np.ndarray:
    """TD(lambda) value targets for EVERY row of the given games, per seat, computed in one backward
    pass over each seat's own subsequence.

        G^lam_t = (1-lam) * sum_n lam^(n-1) G^(n)_t       == the standard backward recursion
        G^lam_t = r_t + gamma * [ (1-lam) V(s_{t+1}) + lam * G^lam_{t+1} ]

    With terminal-only reward and gamma = 1 that is `G_t = (1-lam) V_{t+1} + lam G_{t+1}`, seeded at
    the seat's LAST decision with the realised outcome. lam = 0 is TD(0) (bootstrap off the next
    state alone); lam = 1 is the Monte-Carlo outcome, which is what the head was fitted on before.

    Perspective: walking a seat's OWN subsequence keeps the value in that seat's frame, so no sign
    flip is needed -- the interleaved next row would be the opponent's and negated.
    """
    n = len(corpus.game)
    v_all = _succ_values(net, corpus, feed, np.asarray(rows), dev)      # V under the CURRENT head
    v_by_row = np.zeros(n, dtype=np.float32)
    v_by_row[np.asarray(rows)] = v_all
    y = corpus.result.astype(np.float32).copy()                          # seed: the seat's outcome
    key = corpus.game.astype(np.int64) * 4 + corpus.seat.astype(np.int64)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    keep = set(int(r) for r in np.asarray(rows))
    for blk in np.split(order, np.flatnonzero(np.diff(ks) != 0) + 1):
        blk = [int(i) for i in blk if int(i) in keep]
        if len(blk) < 2:
            continue
        g = y[blk[-1]]                                                   # terminal: the outcome
        for i in range(len(blk) - 2, -1, -1):
            g = (1.0 - lam) * v_by_row[blk[i + 1]] + lam * g
            y[blk[i]] = g
    return y


# *** THE NO-GRAD PASSES' BATCH IS SIZED BY THE CARD VECTOR'S WIDTH. *** Each pass embeds every library slot densely,
# (batch x library slots x card width), with the playing net (and for the labels the judge) resident; a batch that fit at
# one card width runs the GPU out of memory at a wider one. The values are the same per row at any batch size.
EVAL_BATCH = 256


def _succ_values(net, corpus, feed, rows: np.ndarray, dev) -> np.ndarray:
    """V for the given rows under the CURRENT head, no grad -- the TD bootstrap target.

    Returned in corpus order of `rows` (iter_batches yields sorted rows, so the result is scattered
    back by position rather than assumed contiguous). Value-only, so the candidate blocks are never built
    (NetFeed.values); it runs over every row of the corpus.
    """
    out = np.zeros(len(rows), dtype=np.float32)
    pos = {int(r): i for i, r in enumerate(rows)}
    with torch.no_grad():
        for b in corpus.iter_batches(np.sort(np.unique(rows)), EVAL_BATCH, shuffle=False):
            v = feed.values(net, b).float().cpu().numpy()
            for j, r in enumerate(b.row):
                i = pos.get(int(r))
                if i is not None:
                    out[i] = v[j]
    return out


def fit_value_head(net, corpus, feed, rows, epochs: int, lr: float, dev, rng, mode: str = "mc",
                   target_refresh: int = 4, patience: int = 8, fit_batch: int = 8192,
                   holdout_frac: float = 0.2, max_rows: int = 300_000) -> dict:
    """Regress the value HEAD ONLY on these rows, trunk detached.

    The graded advantage reads the playing net's own value head, and rollout training moves the trunk
    under it -- the same drift that decalibrates a clone's head. Fitting the head on the
    base games each generation keeps it calibrated, and detaching the trunk means this pass
    cannot pull the policy.

    mode "mc" (default): the target is the GAME OUTCOME, +-1.
    mode "td": the target is this seat's NEXT state's value (bootstrapped), and the outcome only at
    its last decision.

    *** WHY td MIGHT MATTER FOR THE GRADED LABEL. *** An MC head fits a +-1 coin flip, so most of V
    is terminal noise. The H>0 rollout label is a DIFFERENCE of two such values a few turns apart,
    where that noise can dominate a small positional shift. TD propagates value backward along the trajectory, so adjacent states get
    consistent values and a short-horizon difference reflects position rather than the coin flip.
    Whether that is true HERE is an empirical question -- compare sign_agree_on_decisive between the
    two fits, which is NOT circular for a V-based label (it is only circular for a lambda-return,
    which contains the outcome).

    *** THE REGIME IS ROOT'S (train_root.fit_reg_value), AND EVERY PIECE OF IT IS LOAD-BEARING. ***
    Encode the trunk ONCE into a cached feature matrix, then run many cheap epochs of the head over
    it. That is what makes two other things affordable: refreshing the bootstrap target often (a
    frozen target is not a target network, it is a constant -- see the comment below), and running
    to convergence with held-out early stopping instead of a fixed epoch count. A fixed count is a
    confound: the arms converge at different rates, so an epoch budget chosen for one silently
    handicaps the other.

    Early stopping is on held-out MSE against the OUTCOME, for every mode. It is deliberately NOT
    the mode's own fit target: a bootstrapped target is minimised by a constant V, so stopping on it
    would reward collapse. The outcome is the fixed, honest objective both arms are trying to
    predict, and using one criterion for both is what makes the comparison mean anything.
    """
    opt = torch.optim.Adam(net.value_head.parameters(), lr=lr)
    y_all = corpus.result.astype(np.float32)
    lam = 0.0 if mode == "td" else (
        float(mode.split(":", 1)[1]) if isinstance(mode, str) and mode.startswith("lam:") else None)
    rows = np.sort(np.asarray(rows, dtype=np.int64))     # sorted: iter_batches yields sorted rows,
    if max_rows and len(rows) > max_rows:                # so searchsorted below is the inverse map
        rows = np.sort(rng.choice(rows, size=max_rows, replace=False))

    # ---- the trunk, encoded ONCE. It is detached here anyway (this is a calibration, not a
    # representation change), so caching changes nothing about the arithmetic and everything about
    # what is affordable: the head is 1024->512->1 and an epoch over cached features is cheap.
    net.eval()
    feats = None
    with torch.no_grad():
        for b in corpus.iter_batches(rows, EVAL_BATCH, shuffle=False):
            h = feed.trunk(net, feed.value_batch(b))           # value-only: no candidate blocks
            if feats is None:
                feats = torch.zeros((len(rows), h.shape[1]), device=dev, dtype=h.dtype)
            feats[np.searchsorted(rows, b.row)] = h

    # ---- held out BY GAME. Rows inside a game share an outcome, so a row-wise split leaks the
    # label and every number below would come back flattering. *** BY GAME IS ONLY SAFE WHEN `rows`
    # HOLDS NO REPLAY SIBLINGS *** (base games only, as the loop passes). A replay shares its base
    # game's seed and prefix, so with replays in `rows` the held-out MSE is partly recall.
    gs = np.unique(corpus.game[rows])
    hg = set(rng.choice(gs, size=max(1, int(len(gs) * holdout_frac)), replace=False).tolist())
    is_held = np.isin(corpus.game[rows], list(hg))
    fit_i = torch.as_tensor(np.flatnonzero(~is_held), device=dev)
    held_i = torch.as_tensor(np.flatnonzero(is_held), device=dev)
    y_out = torch.as_tensor(y_all[rows], device=dev, dtype=feats.dtype)   # the OUTCOME, all modes

    def head_v(sel=None):
        return net.value_head(feats if sel is None else feats[sel]).squeeze(-1)

    def head_v_all() -> np.ndarray:
        """V for every cached row, chunked -- the full matrix at once is a needless memory spike."""
        net.eval()
        o = np.empty(len(rows), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(rows), 65536):
                o[s:s + 65536] = net.value_head(feats[s:s + 65536]).squeeze(-1).double().cpu().numpy()
        return o

    def held_outcome_mse():
        net.eval()
        with torch.no_grad():
            return float(((head_v(held_i) - y_out[held_i]) ** 2).mean())

    idx, lens = (_seat_blocks(corpus, rows) if lam is not None else (None, None))
    y_t = y_out.clone()
    n_refresh = 0

    def refresh():
        """Recompute the lambda-return target from the head as it stands NOW.

        *** THIS IS THE PIECE THAT MAKES lambda < 1 MEAN ANYTHING. *** Reward is terminal-only: it
        enters at ONE row per seat per game, and travels ~1/(1-lam) states per refresh. A target
        computed once is not a target network, it is a constant -- the head then learns to reproduce
        its own initial values shifted one state (a tiny target mse, held-out prediction WORSE
        than mc, and a lam sweep that is monotone by construction). Root's root_loop.ps1 names
        the same failure: "at one refresh per generation the front crawls, which is indistinguishable
        from lambda not working."
        """
        nonlocal n_refresh
        v_full = np.zeros(len(y_all), dtype=np.float64)
        v_full[rows] = head_v_all()
        out64 = y_all.astype(np.float64)
        tgt = out64.copy()                             # seed: the seat's realised outcome
        _lambda_scan(idx, lens, v_full, out64, lam, tgt)
        y_t.copy_(torch.as_tensor(tgt[rows], device=dev, dtype=feats.dtype))
        n_refresh += 1

    if lam is not None:
        refresh()
    before = held_outcome_mse()
    best, best_state, since, ep = before, {k: v.clone() for k, v in net.value_head.state_dict().items()}, 0, 0
    first = last = None
    step = 0
    last_refresh = 0
    # The held-out trace is the difference between "this head was already converged" and "the step
    # size is wrong" -- both show up as a fit that never beats its starting point.
    trace = []
    # *** SEED TORCH, NOT JUST numpy. *** randperm below draws from torch's GLOBAL rng; leaving it
    # unseeded makes two runs on identical inputs differ by as much as the mc-vs-lambda effect this
    # function exists to measure, and indistinguishably from it.
    gen = torch.Generator(device=dev).manual_seed(int(rng.integers(0, 2 ** 31)))
    for ep in range(epochs):
        perm = fit_i[torch.randperm(len(fit_i), device=dev, generator=gen)]
        net.train()
        tot, cnt = 0.0, 0
        for s in range(0, len(perm), fit_batch):
            # "stale by target_refresh steps", not "step is a multiple of it" -- the modulo form
            # only fires when the counter happens to line up (Root hit exactly this).
            if lam is not None and target_refresh and step - last_refresh >= target_refresh:
                refresh()
                last_refresh = step
                net.train()
            sel = perm[s:s + fit_batch]
            loss = ((head_v(sel) - y_t[sel]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(sel)
            cnt += len(sel)
            step += 1
        mse = tot / max(1, cnt)
        first = mse if first is None else first
        last = mse
        cur = held_outcome_mse()
        trace.append(round(cur, 4))
        if cur < best - 1e-5:
            best, since = cur, 0
            best_state = {k: v.clone() for k, v in net.value_head.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    net.value_head.load_state_dict(best_state)         # the BEST epoch, not the last
    vs = head_v_all()
    return {"rows": int(len(rows)), "epochs": ep + 1, "mse_first_epoch": round(first or 0.0, 4),
            "mse_last_epoch": round(last or 0.0, 4),
            "held_outcome_mse_before": round(before, 4), "held_outcome_mse_best": round(best, 4),
            "refreshes": n_refresh, "stopped_early": bool(since >= patience),
            # THE WHOLE TRACE, thinned -- never a head-truncation. A trace cut at 40 of 120 epochs
            # cannot answer "had it converged?", which is the only question it exists to answer.
            "held_trace": trace if len(trace) <= 60 else trace[::max(1, len(trace) // 60)] + trace[-1:],
            # *** READ THIS, NOT THE FIT MSE. *** A collapsed head has near-zero spread and a
            # beautiful target MSE; a useful one spreads across [-1, 1].
            "v_sd": round(float(np.std(vs)), 4), "v_min": round(float(vs.min()), 3),
            "v_max": round(float(vs.max()), 3)}


@torch.no_grad()
def pair_gaps(net, corpus, feed, rows, alt_of, grd_of, dev) -> np.ndarray:
    """logit(alt) - logit(greedy) per row -- the quantity the update moves."""
    out = np.zeros(len(rows), dtype=np.float64)
    pos = {int(r): i for i, r in enumerate(rows)}
    net.eval()
    for b in corpus.iter_batches(np.sort(rows), EVAL_BATCH, shuffle=False):
        d = b.to_torch(torch, dev)
        logits, _ = T.heads(net, feed, d)
        gap = (logits.gather(1, torch.as_tensor(alt_of[b.row], device=dev).unsqueeze(1))
               - logits.gather(1, torch.as_tensor(grd_of[b.row], device=dev).unsqueeze(1))).squeeze(1)
        for i, r in enumerate(b.row):
            out[pos[int(r)]] = float(gap[i])
    return out


# ---- THE ON-POLICY GUARD. The base games were played by --init, so on every decision the policy itself picked, the mu
# the Java actor recorded is --init's probability of that pick, and pi/mu computed here before any step must be 1 up to
# float rounding. A different net, a weight reload that no-opped, or a mu on the wrong row moves essentially every row;
# nothing else in this trainer reads mu, so without this check those failures are silent. It is train_rnad's guard
# (assert_on_policy) on train_rollout's rows: a guard only, nothing it computes reaches the update.

# Rows the guard scores when no log-probs of --init are already computed (the keep set, held to --init, is reused).
ONPOLICY_SAMPLE_ROWS = 20_000
# A recorded mu below single-precision resolution has no measurable ratio (a forced pick); such rows are left out.
ONPOLICY_MIN_MU = 1e-6


def onpolicy_mask(corpus, base_games) -> np.ndarray:
    """Per corpus row: the actor's recorded mu is its own probability of a pick the POLICY made there. Base-game
    decisions with a choice, never combat (the solver declares it), never a rule's pick (by_rule: lethal, a trick plan,
    the cast veto...), never a forced pick whose mu is below what single precision resolves."""
    voc = corpus.fmt.get("decision_types") or []
    combat = [i for i, n in enumerate(voc) if n in ("combat_attack", "combat_block")]
    return (np.isin(corpus.game, base_games) & (corpus.n_cand >= 2) & ~np.isin(corpus.decision_type, combat)
            & ~np.asarray(corpus.by_rule, dtype=bool) & (corpus.mu >= ONPOLICY_MIN_MU))


def actor_temperature(corpus, targs) -> float:
    """The temperature the actor's recorded mu is a softmax at: the collection's own request.json (`temp`; a greedy
    collection, temp <= 0, records the untempered softmax), else --actor-temp. Read from the record rather than a flag
    because the loop does not pass --actor-temp to this trainer, and a wrong temperature would halt a healthy run."""
    req = Path(corpus.dir) / "request.json"
    if req.exists():
        t = json.loads(req.read_text(encoding="utf-8")).get("temp")
        if t not in (None, "", "None"):
            return 1.0 if float(t) <= 0.0 else float(t)
    return float(getattr(targs, "actor_temp", 1.0) or 1.0)


def onpolicy_ratios(corpus, rows: np.ndarray, lp: np.ndarray, actor_temp: float = 1.0) -> np.ndarray:
    """pi(chosen) / mu per row, from `lp`, the playing net's log-probs of every candidate stored ragged
    (train_rnad.anchor_log_probs). Under a sampling temperature T the actor's mu is softmax(logits / T); a row's
    log-probs differ from its logits by one constant, which a softmax ignores, so the tempered log-prob is computed
    from them exactly."""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return np.zeros(0)
    off, n = corpus.cand_off[rows], corpus.n_cand[rows].astype(np.int64)
    lpi = lp[off + corpus.chosen[rows].astype(np.int64)].astype(np.float64)
    if actor_temp != 1.0:
        start = np.cumsum(n) - n
        x = lp[np.repeat(off, n) + np.arange(int(n.sum())) - np.repeat(start, n)].astype(np.float64) / actor_temp
        m = np.maximum.reduceat(x, start)
        lpi = lpi / actor_temp - (m + np.log(np.add.reduceat(np.exp(x - np.repeat(m, n)), start)))
    log_mu = np.log(np.maximum(corpus.mu[rows].astype(np.float64), 1e-9))
    return np.exp(np.clip(lpi - log_mu, -20.0, 20.0))


def onpolicy_guard(corpus, rows: np.ndarray, lp: np.ndarray, targs, source: str = "") -> dict:
    """Halt (train_rnad.assert_on_policy, the shipped guard) when the corpus was not played by the net whose log-probs
    `lp` are; otherwise the journal's on-policy numbers. `rows` must already be onpolicy_mask rows."""
    t = actor_temperature(corpus, targs)
    r = onpolicy_ratios(corpus, rows, lp, t)
    dev = T.assert_on_policy(r, targs)
    out = {"onpolicy_rows": int(len(r)), "onpolicy_source": source, "onpolicy_actor_temp": t,
           "onpolicy_dev": float("%.3g" % dev) if len(r) else None,
           "is_ratio": ([round(float(r.mean()), 3), round(float(np.percentile(r, 99)), 3), round(float(r.max()), 3)]
                        if len(r) else None)}
    print("on-policy guard: %s" % json.dumps(out), file=sys.stderr, flush=True)
    return out


def keep_kinds(corpus) -> np.ndarray:
    """One KIND per corpus row, for --keep-strata: decision type x phase x whose turn x stack empty or not x which
    option classes are on offer (creature spell, other spell, activated non-mana ability, land drop).

    A kind is a property of the STATE, never of the choice made in it: the keep-KL holds the whole distribution there.
    The option classes are read from the raw candidate rows on disk, before any merge the reader applied, so a kind
    does not depend on how candidates were bucketed."""
    fmt = corpus.fmt
    S = list(fmt["scalars"])
    R = len(corpus.game)
    sidx, sval, snnz = (corpus._raw[k] for k in ("scalars_idx", "scalars_val", "scalars_nnz"))
    srow = np.repeat(np.arange(R), snnz.astype(np.int64))

    def scalar(name):
        out = np.zeros(R, np.float32)
        if name in S:
            m = sidx == S.index(name)
            out[srow[m]] = sval[m]
        return out
    phases = [n for n in S if n.startswith("phase_is_") and n != "phase_is_"]
    phase = np.argmax(np.stack([scalar(n) for n in phases], 1), 1) if phases else np.zeros(R, np.int64)
    mine_turn = scalar("is_my_turn") > 0
    stacked = scalar("stack_depth") > 0
    raw_n = np.asarray(np.load(corpus.dir / "n_cand.npy", mmap_mode="r")).astype(np.int64)[:R]
    fidx, fval, fnnz = (corpus._raw[k] for k in ("cand_feat_idx", "cand_feat_val", "cand_feat_nnz"))
    C = int(raw_n.sum())
    centry = np.repeat(np.arange(C), fnnz[:C].astype(np.int64))
    names = list(fmt["cand_feat"])

    def cand_has(name):
        out = np.zeros(C, bool)
        if name in names:
            m = (fidx[:len(centry)] == names.index(name)) & (fval[:len(centry)] > 0)
            out[centry[m]] = True
        return out
    spell, ability, mana, land = (cand_has(n) for n in ("is_spell", "is_activated_ability", "is_mana_ability",
                                                         "is_land_drop"))
    creature = cand_has("api_permanentcreature")
    crow = np.repeat(np.arange(R), raw_n)
    bits = np.zeros(R, np.int64)
    for b, m in enumerate((spell & creature, spell & ~creature, ability & ~mana, land)):
        bits |= (np.bincount(crow[m], minlength=R) > 0).astype(np.int64) << b
    dt = corpus.decision_type.astype(np.int64)
    return (((dt * (len(phases) + 1) + phase) * 2 + mine_turn) * 2 + stacked) * 16 + bits


def stratified_sample(rng, rows: np.ndarray, kinds: np.ndarray, budget: int) -> tuple[np.ndarray, int, int]:
    """`budget` of `rows`, an EQUAL share per kind: the largest cap t with sum(min(count_k, t)) <= budget, so every kind
    smaller than t is taken whole -- a rare kind of state is covered in full instead of by its share of the corpus.
    Returns (rows, number of kinds, cap)."""
    if len(rows) <= budget:
        return rows, len(np.unique(kinds)), len(rows)
    uk, inv, cnt = np.unique(kinds, return_inverse=True, return_counts=True)
    s = np.sort(cnt)
    below = np.concatenate([[0], np.cumsum(s)[:-1]])
    t = (budget - below) // (len(s) - np.arange(len(s)))   # the cap if every kind from i up is capped
    cap = int(t[np.flatnonzero(t <= s)[0]]) if (t <= s).any() else int(s[-1])
    order = rng.permutation(len(rows))
    o = order[np.argsort(inv[order], kind="stable")]           # random order within each kind
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rank = np.empty(len(rows), np.int64)
    rank[o] = np.arange(len(rows)) - start[inv[o]]
    return np.sort(rows[rank < cap]), len(uk), cap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="the net that PLAYED the rollouts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--anchor", type=Path, default=None, help="pi_ref for the KL; default --init")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--neg-floor", type=float, default=0.02,
                    help="scale a negative label by min(1, pi(alt)/floor): no pushing down an alternative the policy "
                         "already rejects, which changes nothing there and moves the shared weights (0 = off). "
                         "Forced curricula deviate to alternatives the policy would never sample, so without the "
                         "floor their negative labels drive those logits toward -inf and the gradients grow without bound")
    ap.add_argument("--adv-cap", type=float, default=0.0, help="clip each label to +-cap (0 = off)")
    ap.add_argument("--aimed-weight", type=float, default=1.0,
                    help="weight of an AIMED pair's term against a policy-drawn pair's (1 = equal). Aimed pairs can be a "
                         "small share of the pairs while carrying most of the reproducible signal")
    ap.add_argument("--aim-calib", default=None,
                    help="'b,c,d': an aimed pair's horizon label becomes b * V + c + d * gap, the outcome it predicts "
                         "(fit by regressing outcome on V and gap over aimed pairs whose games finished). Only where both "
                         "legs read V at the horizon")
    ap.add_argument("--train-scope", choices=("all", "scorer"), default="all",
                    help="'scorer': the rollout step trains only the candidate scorer (and the fixed-action and "
                         "player-target heads); the trunk and card projection, which every decision reads, stay put")
    ap.add_argument("--eta", type=float, default=0.2, help="KL(pi || pi_ref) weight")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--rollout-batch", type=int, default=256)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--value-horizon", default=0,
                    help="0: A = outcome difference. H > 0: A = the deviating seat's value-head estimate H "
                         "turns after the deviation, replay minus base (outcome if the game ended first) -- "
                         "graded, so deviations that shift a game without flipping it carry signal")
    # *** ON BY DEFAULT (user decision), paired with rnad_loop's --roll-horizon. ***
    # Without it a larger H DROPS LATE-GAME deviations: a non-flipping deviation within H turns of the end
    # falls back to the SHARED outcome on both legs and scores exactly 0, so it trains nothing -- and the
    # decisions lost are exactly the ones nearest the end, a systematic bias toward early-game learning.
    # tail_v reads both legs at the turn after the earlier one ended, and ONLY where the outcome difference is 0, so a late
    # deviation that flipped the game keeps its true +-2. Its added labels cannot be validated against
    # outcomes by construction (both legs had the same winner) -- the known bias of leaving it off was
    # judged worse than that unvalidated risk.
    ap.add_argument("--effective-holds", action=argparse.BooleanOptionalAction, default=True,
                    help="credit a plain pass that played out exactly as a hold candidate to that hold, in both legs "
                         "of a pair (the corpus's effective_pick.npy from tools/hold_relabel.py; nothing without it)")
    ap.add_argument("--tail-v", action=argparse.BooleanOptionalAction, default=True,
                    help="when a game ended inside the --value-horizon window and the deviation did not flip it, "
                         "read both legs at the first turn after the earlier game ended (a finished leg is worth its "
                         "outcome) instead of the shared outcome at the horizon, which cancels to 0. --no-tail-v "
                         "restores the outcome fallback")
    ap.add_argument("--keep-kl", type=float, default=0.0,
                    help="weight of KL(pi || pi_init) on a sample of ORDINARY base-game states of every type, "
                         "added each step. The deviation rows' KL only guards the states they sit on; the "
                         "shared trunk moves everything else, so decisions with zero deviation rows would drift")
    ap.add_argument("--keep-rows", type=int, default=30000)
    ap.add_argument("--keep-types", default="",
                    help="comma list of decision types whose EVERY base-game row joins the keep set, held to the "
                         "net that played (--init): a type the rollouts never deviate (optional triggers) is a "
                         "small share of states, so a random keep sample barely covers it. *** NEVER a reference "
                         "to another net (user decision): the pilot is held to its own choices, never pulled "
                         "toward Forge's -- that option was removed from this trainer, not left as a flag ***")
    ap.add_argument("--keep-strata", action="store_true",
                    help="draw the keep set with an EQUAL share per kind of state (keep_kinds: decision type x phase "
                         "x whose turn x stack x option classes on offer), not uniformly over rows: a uniform sample "
                         "spends the keep-KL on common states the labels already hold, and a rare state (a flash "
                         "creature castable at their end step) gets a handful of rows, so it drifts")
    ap.add_argument("--keep-ref", choices=("init", "anchor"), default="init",
                    help="what the keep set is held to: the net that played (init) or --anchor, which moves only "
                         "every few generations -- held to the previous net, a small step per generation compounds")
    ap.add_argument("--keep-skip-devs", action="store_true",
                    help="leave the base-game decisions a replay deviated at out of the keep set: the anchor then "
                         "holds every decision the labels say nothing about, and does not resist the ones they do")
    ap.add_argument("--value-fit-epochs", type=int, default=None,
                    help="epochs of a value-HEAD-only fit (trunk detached) on the base games' outcomes, "
                         "after the policy step. Default: 1 with --value-horizon, else 0")
    ap.add_argument("--relabel-after-fit", action="store_true",
                    help="fit the value head BEFORE building the graded label and grade every "
                         "deviation with the refit head, instead of the playing net's value.npy. "
                         "Without this the per-generation fit cannot affect this generation's labels")
    ap.add_argument("--label-net", type=Path, default=None,
                    help="grade every horizon label with THIS net's value head (a judge checkpoint) recomputed on the "
                         "corpus rows, instead of the value the playing net recorded. Default: the recorded value")
    ap.add_argument("--value-fit-mode", default="mc",
                    help="how the per-generation value-head fit is trained: 'mc' regresses on the "
                         "GAME OUTCOME, 'td' bootstraps off this seat's "
                         "next state, and 'lam:X' is TD(lambda) -- the lambda-return over that seat's own "
                         "subsequence (lam 0 == td, lam 1 == mc). The graded rollout label is a "
                         "DIFFERENCE of two V two turns apart, and an MC head is mostly terminal "
                         "noise there -- see fit_value_head")
    ap.add_argument("--value-fit-lr", type=float, default=1e-4)
    ap.add_argument("--shuffle-adv", action="store_true",
                    help="DIAGNOSTIC null: permute the advantages among rows before training")
    ap.add_argument("--holdout-frac", type=float, default=0.0,
                    help="DIAGNOSTIC: hold out this share of DEALS, train on the rest, and report whether "
                         "the held-out decisive pairs move the way their rollouts said (generalisation) "
                         "-- the test of whether the signal is real or the net memorises lucky flips")
    mine, rest = ap.parse_known_args()
    # Device, matrix and net shape come from train_rnad's parser so the two can never disagree.
    targs = T.build_parser().parse_args(["--corpus", str(mine.corpus), "--out", str(mine.out)] + rest)
    targs.init = mine.init
    dev = targs.device

    _calib = None
    if mine.aim_calib:
        _calib = tuple(float(x) for x in mine.aim_calib.split(","))
        if len(_calib) != 3:
            raise SystemExit("--aim-calib takes 'b,c,d'")
    t0 = time.perf_counter()
    corpus = RnadCorpus(mine.corpus, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, dev, corpus, targs.matrix)
    # *** THE LABEL MUST SEE THE HEAD WE JUST FIT, OR THE FIT CANNOT MATTER. ***
    # load_deviations reads value.npy -- the values the PLAYING net recorded -- so a head refit later
    # in this function only reaches labels a GENERATION later, so mc vs td comes back bit-identical
    # without it. With --relabel-after-fit the order becomes
    #   base games -> fit the head -> recompute V on every row -> build the graded label from THAT,
    # which is what makes "fit a bootstrapped value function and grade every deviation by it" testable.
    # The FLAG alone decides, not the mode: if "mc" kept reading value.npy while the td/lam arms
    # read a refit head, the comparison would change the fit mode AND the label source at once.
    # Every arm refits and relabels; only the fit mode differs.
    _relabel = bool(mine.relabel_after_fit)
    # *** THE JUDGE GRADES, NOT THE PLAYER. *** With --label-net the horizon values come from a fixed value net
    # (the combat solver's judge), recomputed here on every row, so the policy's own value head -- carried along by
    # a trunk the policy loss moves -- never grades the policy. Rounded like its bf16-exact export, so the labels and
    # the Java judge that aims the replays read the same net.
    _labv = None
    if mine.label_net is not None:
        if _relabel:
            raise SystemExit("--label-net and --relabel-after-fit both choose the label's value source; pick one")
        _jck = torch.load(mine.label_net, map_location=dev, weights_only=False)
        _sig = _jck.get("card_matrix")
        if _sig and _sig != corpus.fmt.get("card_matrix"):
            raise SystemExit("--label-net was fit on card matrix %s, the corpus was encoded with %s"
                             % (_sig, corpus.fmt.get("card_matrix")))
        _jnet = T.build_net(corpus, feed, dev, targs.trunk_depth, targs.hidden_dim)
        _jnet.load_state_dict(_jck["model_state_dict"])
        T.round_big_bf16_(_jnet)
        _jnet.eval()
        _labv = _succ_values(_jnet, corpus, feed, np.arange(len(corpus.game)), dev)
        del _jnet, _jck
        _rec = np.asarray(np.load(mine.corpus / "value.npy"), dtype=np.float64)
        print("label net %s: %d rows, mean |judge - recorded| %.4f, corr %.4f"
              % (mine.label_net.name, len(_labv), float(np.abs(_labv - _rec).mean()),
                 float(np.corrcoef(_labv, _rec)[0, 1])), file=sys.stderr, flush=True)
    _effp = mine.corpus / "effective_pick.npy"
    _eff = np.load(_effp) if mine.effective_holds and _effp.exists() else None
    if _eff is not None and len(_eff) != len(corpus.game):
        raise SystemExit("%s has %d rows, the corpus %d: rerun tools/hold_relabel.py on it"
                         % (_effp, len(_eff), len(corpus.game)))
    D = load_deviations(corpus, mine.corpus / "rollouts.tsv",
                        horizon=(0 if _relabel else mine.value_horizon), values=_labv, tail_v=mine.tail_v,
                        aim_calib=_calib, effective=_eff)
    ro = D["readout"]
    print("rollouts: %s" % json.dumps(ro), file=sys.stderr, flush=True)
    # A few replays diverge before their deviation -- OPEN: likely float-level differences in the
    # solver's cached value batches flipping a near-tie. Dropped rows are harmless; a rate above this
    # threshold would mean replays no longer share their prefix.
    if ro["replays"] and ro["diverged"] > 0.10 * ro["replays"]:
        raise SystemExit("%d of %d replays DIVERGED before their deviation -- a game is supposed to be an "
                         "exact function of its seed, so the counterfactual is not what was measured"
                         % (ro["diverged"], ro["replays"]))

    net = T.build_net(corpus, feed, dev, targs.trunk_depth, targs.hidden_dim)
    net.load_state_dict(torch.load(mine.init, map_location=dev, weights_only=False)["model_state_dict"])
    T.train_speed.compile_heads(net, targs.compile)
    if _relabel:
        _rng0 = np.random.default_rng(mine.seed)   # rng is created later in main
        _vrows = np.flatnonzero(np.isin(corpus.game, D["base_games"]))
        net.train()
        _vfe = mine.value_fit_epochs if mine.value_fit_epochs is not None else 1
        _vf = fit_value_head(net, corpus, feed, _vrows, _vfe, mine.value_fit_lr, dev, _rng0,
                             mode=mine.value_fit_mode)
        _vf["mode"] = mine.value_fit_mode
        print("value head fit (PRE-LABEL): %s" % json.dumps(_vf), file=sys.stderr, flush=True)
        _allv = _succ_values(net, corpus, feed, np.arange(len(corpus.game)), dev)
        D = load_deviations(corpus, mine.corpus / "rollouts.tsv",
                            horizon=mine.value_horizon, values=_allv, tail_v=mine.tail_v,
                            aim_calib=_calib, effective=_eff)
        print("rollouts (RELABELLED): %s" % json.dumps(D["readout"]), file=sys.stderr, flush=True)
    anchor = T.build_net(corpus, feed, dev, targs.trunk_depth, targs.hidden_dim)
    anchor.load_state_dict(torch.load(mine.anchor or mine.init, map_location=dev,
                                      weights_only=False)["model_state_dict"])
    anchor.eval()
    T.train_speed.compile_heads(anchor, targs.compile)
    if mine.shuffle_adv:
        D["adv"] = np.random.default_rng(mine.seed + 99).permutation(D["adv"])
    D["rows_all"] = D["rows"].copy()
    rows = D["rows"]
    n = corpus.n_cand.shape[0]
    alt_of = np.zeros(n, dtype=np.int64)
    grd_of = np.zeros(n, dtype=np.int64)
    adv_of = np.zeros(n, dtype=np.float32)
    alt_of[rows], grd_of[rows], adv_of[rows] = D["alt"], D["greedy"], D["adv"]
    w_of = np.ones(n, dtype=np.float32)
    if mine.aimed_weight != 1.0:
        is_aim = np.asarray(D["source"]) == "value"
        w_of[rows] = np.where(is_aim, mine.aimed_weight, 1.0)
        print("aimed pairs weighted x%g (%d of %d pairs)" % (mine.aimed_weight, int(is_aim.sum()), len(rows)),
              file=sys.stderr, flush=True)
    lp_ref = T.anchor_log_probs(anchor, corpus, feed, rows, targs.batch_size, dev) if len(rows) else None

    held = np.zeros(0, dtype=np.int64)
    if mine.holdout_frac > 0 and len(rows):
        deals = np.unique(D["deal"])
        hd = np.random.default_rng(mine.seed + 17).choice(deals, int(round(mine.holdout_frac * len(deals))),
                                                          replace=False)
        hm = np.isin(D["deal"], hd)
        held, rows = rows[hm], rows[~hm]
        before_h = pair_gaps(net, corpus, feed, held, alt_of, grd_of, dev)
        before_t = pair_gaps(net, corpus, feed, rows, alt_of, grd_of, dev)

    rng = np.random.default_rng(mine.seed)
    keep_iter, lp_keep, keep_sum = None, None, 0.0
    keep_info = {}
    guard_rows, guard_lp, guard_src = None, None, None
    if mine.keep_kl > 0 and len(rows):
        # combat rows are the solver's (the policy's combat output is never played), and a block declaration on a big
        # board has hundreds of candidates: one in an unbucketed anchor pass pads its whole batch past VRAM
        _voc = corpus.fmt.get("decision_types") or []
        _combat = [i for i, n in enumerate(_voc) if n in ("combat_attack", "combat_block")]
        cand = np.flatnonzero(np.isin(corpus.game, D["base_games"]) & (corpus.n_cand >= 2) & (corpus.n_cand <= 64)
                              & ~np.isin(corpus.decision_type, _combat))
        if mine.keep_strata:
            keep_rows, n_kinds, cap = stratified_sample(rng, cand, keep_kinds(corpus)[cand], mine.keep_rows)
            keep_info = {"keep_kinds": n_kinds, "keep_cap": cap}
            print("keep set: %d rows over %d kinds of state, at most %d per kind" % (len(keep_rows), n_kinds, cap),
                  file=sys.stderr, flush=True)
        else:
            keep_rows = np.sort(rng.choice(cand, min(mine.keep_rows, len(cand)), replace=False))
        vocab = corpus.fmt.get("decision_types") or []
        ktypes = [vocab.index(t) for t in mine.keep_types.split(",") if t and t in vocab]
        type_rows = cand[np.isin(corpus.decision_type[cand], ktypes)] if ktypes else np.zeros(0, np.int64)
        keep_rows = np.union1d(keep_rows, type_rows)
        if mine.keep_skip_devs:
            key = corpus.game.astype(np.int64) * 1_000_000 + corpus.decision_index.astype(np.int64)
            dev_keys = set()
            with (mine.corpus / "rollouts.tsv").open(newline="") as f:
                for r in csv.DictReader(f, delimiter="	"):
                    if r["role"] != "0" and r.get("dev_t") not in (None, "", "-1") and not r.get("type", "").startswith("combat_"):
                        dev_keys.add(int(r["base_game"]) * 1_000_000 + int(r["dev_t"]))
            n0 = len(keep_rows)
            keep_rows = keep_rows[~np.isin(key[keep_rows], np.fromiter(dev_keys, np.int64, len(dev_keys)))]
            type_rows = type_rows[np.isin(type_rows, keep_rows)]
            print("keep set: %d deviation points left out of %d rows" % (n0 - len(keep_rows), n0), file=sys.stderr,
                  flush=True)

        def ref_net(path):
            m = T.build_net(corpus, feed, dev, targs.trunk_depth, targs.hidden_dim)
            m.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["model_state_dict"])
            m.eval()
            return m
        keep_ref = mine.anchor if (mine.keep_ref == "anchor" and mine.anchor is not None) else mine.init
        keep_info["keep_ref"] = str(keep_ref)
        ref_keep = ref_net(keep_ref)
        lp_keep = T.anchor_log_probs(ref_keep, corpus, feed, keep_rows, targs.batch_size, dev)
        del ref_keep
        if keep_ref == mine.init:
            # the net that played, on base-game rows: the on-policy guard reads these log-probs at no extra cost
            guard_rows, guard_lp, guard_src = keep_rows, lp_keep, "keep set"
        print("keep set: %d rows (%d of types %s), held to %s" % (
            len(keep_rows), len(type_rows), mine.keep_types, keep_ref), file=sys.stderr, flush=True)

        def _cycle():
            while True:
                yield from corpus.iter_batches(keep_rows, mine.rollout_batch, shuffle=True, rng=rng,
                                               cell_budget=mine.rollout_batch * GRAD_BATCH_CELLS)
        keep_iter = _cycle()

    # *** THE ON-POLICY GUARD RUNS HERE, BEFORE THE FIRST POLICY STEP, while `net` is still --init's policy (a value-head
    # fit above moves no logit). It draws from its OWN generator, so the rows and order the update trains on are
    # exactly what they would be without it.
    ok = onpolicy_mask(corpus, D["base_games"])
    if guard_rows is None:
        cand_g = np.flatnonzero(ok)
        guard_rows = np.sort(np.random.default_rng(mine.seed + 31).choice(
            cand_g, min(ONPOLICY_SAMPLE_ROWS, len(cand_g)), replace=False))
        guard_src = "sample of %d" % len(cand_g)
        net.eval()
        guard_lp = T.anchor_log_probs(net, corpus, feed, guard_rows, targs.batch_size, dev)
    else:
        guard_rows = guard_rows[ok[guard_rows]]
    onpolicy = onpolicy_guard(corpus, guard_rows, guard_lp, targs, source=guard_src)
    del guard_lp

    params, _ = T.trained_parameters(net)
    if mine.train_scope == "scorer":
        # the policy's option-scoring layers only: the state representation every decision reads stays as it was
        keep = ("candidate_scorer.", "policy_head.", "self_target_embed", "opponent_target_embed")
        named = dict(net.named_parameters())
        params = [p_ for n, p_ in named.items() if n.startswith(keep) and any(p_ is q for q in params)]
        print("train scope: scorer only, %d tensors, %d parameters" % (len(params), sum(p_.numel() for p_ in params)),
              file=sys.stderr, flush=True)
    opt = torch.optim.Adam(params, lr=mine.lr)
    steps, pg_sum, kl_sum, gn = 0, 0.0, 0.0, []
    net.train()
    for _ in range(mine.epochs if len(rows) else 0):
        for b in corpus.iter_batches(rows, mine.rollout_batch, shuffle=True, rng=rng,
                                     cell_budget=mine.rollout_batch * GRAD_BATCH_CELLS):
            d = b.to_torch(torch, dev)
            mask = d["cand_mask"]
            logits, _ = T.heads(net, feed, d)
            lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
            a = torch.as_tensor(alt_of[b.row], device=dev).unsqueeze(1)
            g = torch.as_tensor(grd_of[b.row], device=dev).unsqueeze(1)
            A = torch.as_tensor(adv_of[b.row], device=dev)
            W = torch.as_tensor(w_of[b.row], device=dev) if mine.aimed_weight != 1.0 else None
            pg = pairwise_pg(lp, a.squeeze(1), g.squeeze(1), A, neg_floor=mine.neg_floor, adv_cap=mine.adv_cap,
                             weight=W)
            ref = torch.as_tensor(T.ragged_gather(lp_ref, corpus, b.row, mask.shape[1]), device=dev)
            kl = masked_kl(lp, ref, mask)
            loss = pg + mine.eta * kl
            if keep_iter is not None:
                kb = next(keep_iter)
                kd = kb.to_torch(torch, dev)
                kmask = kd["cand_mask"]
                klog, _ = T.heads(net, feed, kd)
                klp = torch.log_softmax(klog.masked_fill(kmask <= 0, float("-inf")), dim=-1)
                kref = torch.as_tensor(T.ragged_gather(lp_keep, corpus, kb.row, kmask.shape[1]), device=dev)
                kkl = masked_kl(klp, kref, kmask)
                loss = loss + mine.keep_kl * kkl
                keep_sum += float(kkl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn.append(float(torch.nn.utils.clip_grad_norm_(params, mine.grad_clip)))
            opt.step()
            steps += 1
            pg_sum += float(pg)
            kl_sum += float(kl)

    # "lam:X" reads the value head too, so it needs the per-generation value fit exactly as H > 0 does.
    _vh = mine.value_horizon
    _uses_value = (isinstance(_vh, str) and _vh.startswith("lam:")) or int(_vh or 0) > 0
    vfe = mine.value_fit_epochs if mine.value_fit_epochs is not None else (1 if _uses_value else 0)
    value_fit = None
    if vfe > 0:
        vrows = np.flatnonzero(np.isin(corpus.game, D["base_games"]))
        net.train()
        value_fit = fit_value_head(net, corpus, feed, vrows, vfe, mine.value_fit_lr, dev, rng,
                                   mode=mine.value_fit_mode)
        value_fit["mode"] = mine.value_fit_mode
        print("value head fit: %s" % json.dumps(value_fit), file=sys.stderr, flush=True)

    # How far the update moved the deviating pairs, on the rows it trained: the share of rows with a
    # decisive outcome whose logit gap now points the way the rollout said.
    moved = None
    if len(rows):
        net.eval()
        right, tot = 0, 0
        with torch.no_grad():
            for b in corpus.iter_batches(rows, EVAL_BATCH, shuffle=False):
                d = b.to_torch(torch, dev)
                logits, _ = T.heads(net, feed, d)
                gap = (logits.gather(1, torch.as_tensor(alt_of[b.row], device=dev).unsqueeze(1))
                       - logits.gather(1, torch.as_tensor(grd_of[b.row], device=dev).unsqueeze(1))).squeeze(1)
                A = torch.as_tensor(adv_of[b.row], device=dev)
                m = A != 0
                right += int(((gap > 0) == (A > 0))[m].sum())
                tot += int(m.sum())
        moved = round(right / max(1, tot), 4)
    holdout = None
    if len(held):
        # Judged against the OUTCOME advantage whatever trained, so outcome- and value-trained runs
        # are scored on the same question: did held-out pairs move toward what actually won?
        out_of = np.zeros(n, dtype=np.float32)
        out_of[D["rows_all"]] = D["adv_outcome"]
        after_h = pair_gaps(net, corpus, feed, held, alt_of, grd_of, dev)
        holdout = {"train": gap_readout(before_t, pair_gaps(net, corpus, feed, rows, alt_of, grd_of, dev),
                                        out_of[rows]),
                   "held": gap_readout(before_h, after_h, out_of[held])}
        # beside it, the same held-out rows judged against the label the run TRAINED on: under a graded
        # (--value-horizon) label every pair carries a sign, not only the few whose game result moved, so a
        # pattern too thin to show on the decisive pairs can still show here (with the label's own noise)
        if mine.value_horizon not in (0, "0"):
            g = gap_readout(before_h, after_h, adv_of[held])
            # *** WHERE, NOT HOW MUCH. *** gain rewards any shift toward the label's majority sign, so a net that only
            # moved every pair the same way scores on a mostly one-signed label without learning which pairs differ.
            # The shift on pairs the label favours for the alternative minus the shift on pairs it favours for the
            # pick cancels a uniform move: > 0 only if the net learned WHICH held-out pairs go which way.
            dg = np.asarray(after_h) - np.asarray(before_h)
            a_h = adv_of[held]
            pos, neg = dg[a_h > 0], dg[a_h < 0]
            if len(pos) > 1 and len(neg) > 1:
                g["shift_alt_minus_pick"] = round(float(pos.mean() - neg.mean()), 5)
                g["shift_se"] = round(float(np.sqrt(pos.var(ddof=1) / len(pos) + neg.var(ddof=1) / len(neg))), 5)
                g["n_alt_favoured"], g["n_pick_favoured"] = int(len(pos)), int(len(neg))
            holdout["held_trained_label"] = g
        print("HOLDOUT %s" % json.dumps(holdout), file=sys.stderr, flush=True)

    stats = {"mode": "rollout", "rows": int(len(rows)), "steps": steps,
             "entropy_norm": None, "mean_abs_adv": round(float(np.abs(D["adv"]).mean()), 4) if len(rows) else 0.0,
             "value_loss": None, **onpolicy,
             "mean_KL_paid": round(kl_sum / max(1, steps), 5), "pg_loss": round(pg_sum / max(1, steps), 5),
             "grad_norm_preclip": ({"mean": round(float(np.mean(gn)), 4), "p50": round(float(np.median(gn)), 4),
                                    "max": round(float(np.max(gn)), 4)} if gn else None),
             "decisive_rows_pointing_right": moved, "rollout": ro, "holdout": holdout,
             "value_fit": value_fit, "value_horizon": mine.value_horizon,
             "keep_kl": mine.keep_kl, "keep_kl_mean": round(keep_sum / max(1, steps), 5),
             "keep_strata": mine.keep_strata, **keep_info,
             "optimizer": "fresh", "seconds": round(time.perf_counter() - t0, 1)}
    T.save_checkpoint(net, corpus, targs, mine.out, stats, opt=opt)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
