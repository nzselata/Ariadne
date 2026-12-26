"""At what HORIZON does a combat deviation's effect show up, and does the solver's margin predict it?

A combat pair replays one declaration with the solver's runner-up (`-Daz.rollcombat`). Scoring that pair
by the game's eventual winner is unbiased but nearly empty: only a small share of pairs change the winner,
so a generation yields few usable labels. A GRADED label -- the declaring seat's value H
turns after the declaration, replay minus base -- makes every pair informative.

*** THE GRADER IS NOT THE LEARNER, WHICH IS WHY THIS IS NOT CIRCULAR. *** The corpus `value` column is
the POLICY net's value head, recorded as it played. The head being trained is the SOLVER's ranking head
(a separate net, tools/train_value.py). Grading one with the other is a genuine measurement; grading the
solver's head with itself would only confirm its existing preference.

Read the output as:
  * `mean adv` at each H -- the average effect of taking the runner-up. Negative means the solver's pick
    was better. It should get MORE negative as the head's own margin grows, if the margin means anything.
  * `corr` -- correlation between the head's margin (vChosen - vAlt) and minus the graded advantage.
    Positive is the solver being right; ~0 says the margin is noise at the scale it decides by.
  * `usable` -- pairs with a label at that H. Larger H loses pairs to games that ended first; the separate
    `outcome` row is the eventual winner, which is a different quantity from H=0 (the combat itself).

The H with the best signal-to-noise is the one to train on -- short horizons carry less of the game's
randomness, long ones carry more of the consequence.

    .venv\\Scripts\\python.exe tools\\combat_horizon_sweep.py --corpus data\\az\\c_p4pilot_g026 \\
        --rollouts data\\az\\c_p4pilot_g026\\rollouts.tsv
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH           # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus       # noqa: E402

BUCKETS = ((0.0, 0.01), (0.01, 0.03), (0.03, 9e9))


def role_split(a, pairs, per_h_rows) -> None:
    """Each label split by the declaring seat's deck role against the opponent's, and by the declaration's turn band."""
    from collections import defaultdict
    from tools.deviation_value_by_deck import role_bands, role_of
    from tools.matchup_wwd import deck_role_key
    R = role_of(a.deck_roles)
    paths = {}
    with open(Path(a.corpus) / "games.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["label"].endswith("-0"):
                paths[r["label"].split("-")[1]] = r["decks"].split(";")
    diff = {}
    for r in pairs:
        dp, s = paths.get(r["deal"]), int(r["dev_seat"])
        d = None
        if dp is not None and len(dp) == 2:
            km, kt = deck_role_key(dp[s]), deck_role_key(dp[1 - s])
            if km in R and kt in R:
                d = R[km] - R[kt]
        diff[id(r)] = d
    band = dict(zip([id(r) for r in pairs], role_bands(a.deck_roles, [diff[id(r)] for r in pairs])))
    turn = {id(r): int(r.get("decl_turn", -1)) for r in pairs}
    order_b = {"mine earlier": 0, "even": 1, "mine later": 2}
    print(f"\nby the declaring seat's deck role against the opponent's ({a.deck_roles.name}; terciles), label > 0: "
          f"the alternative (the deviation) was better")
    print(f"{'H':>7} {'role':<13} {'turns':<10} {'n':>6} {'mean':>8} {'se':>7}")
    for h, rows in per_h_rows.items():
        cell = defaultdict(list)
        for k, y in rows:
            b = band.get(k)
            if b is None:
                continue
            t = turn[k]
            tb = "t1-4" if t <= 4 else "t5-8" if t <= 8 else "t9-12" if t <= 12 else "t13+"
            cell[(b, "all turns")].append(y)
            cell[(b, tb)].append(y)
        for key in sorted(cell, key=lambda k: (k[1] != "all turns", k[1], order_b[k[0]])):
            v = cell[key]
            if len(v) < 20:
                continue
            print(f"{str(h):>7} {key[0]:<13} {key[1]:<10} {len(v):>6} {st.mean(v):+8.4f} "
                  f"{st.stdev(v) / math.sqrt(len(v)):7.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--horizons", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--deck-roles", type=Path, default=None,
                    help="also split each label by the declaring seat's deck role against the opponent's (a "
                         "tools/matchup_wwd --deck-roles table; tools.deviation_value_by_deck.role_bands) and by turn")
    a = ap.parse_args()

    c = RnadCorpus(a.corpus, expect_layout_hash=LAYOUT_HASH)
    # `value` is a column on disk, not an attribute RnadCorpus loads -- it is the POLICY net's value head
    # as recorded while playing, which is what grades the pair (the solver's head is the thing being judged).
    val = np.load(Path(c.dir) / "value.npy").astype(np.float64)
    game, turn, seat = np.asarray(c.game), np.asarray(c.turn), np.asarray(c.seat)
    # (game, seat) -> its rows, turn-sorted: the value at "turn T" is the first decision at or after T.
    idx: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    order = np.lexsort((turn, seat, game))
    g_s, t_s, se_s, v_s = game[order], turn[order], seat[order], val[order]
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or g_s[i] != g_s[start] or se_s[i] != se_s[start]:
            idx[(int(g_s[start]), int(se_s[start]))] = (t_s[start:i], v_s[start:i])
            start = i

    def value_at(g: int, s: int, t: int):
        e = idx.get((g, s))
        if e is None:
            return None
        ts, vs = e
        k = int(np.searchsorted(ts, t, side="left"))
        return float(vs[k]) if k < len(vs) else None

    base_win, pairs = {}, []
    with a.rollouts.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] == "0":
                base_win[r["deal"]] = int(r["winner"])
            elif r.get("type", "").startswith("combat_") and r["diverged"] != "1":
                pairs.append(r)
    if not pairs:
        print("no combat pairs in", a.rollouts)
        return
    print(f"{len(pairs)} combat pairs from {a.rollouts}")
    # *** H IS TURNS PAST THE DECLARATION, AND H=0 IS THE COMBAT ITSELF -- the immediate result of the combat,
    # not the game result. *** Note train_rollout's
    # --value-horizon overloads 0 to mean the OUTCOME difference, which is a different quantity entirely; the
    # outcome is reported here as its own row rather than as H=0, so the two can never be confused.
    print(f"\n{'H':>7} {'usable':>7} {'mean adv':>10} {'+-':>7} {'corr(margin,-adv)':>18}")
    per_h = {}
    per_h_rows = {}                      # h -> [(pair index, label)], for the role split
    for h in list(a.horizons) + ["outcome"]:
        xs, ys = [], []
        per_h_rows[h] = []
        for r in pairs:
            s, gb, gr = int(r["dev_seat"]), int(r["base_game"]), int(r["game"])
            margin = float(r["p_base"]) - float(r["p_alt"])
            if h == "outcome":
                wb, wr = base_win.get(r["deal"], -1), int(r["winner"])
                if wb < 0 or wr < 0:
                    continue
                adv = (1 if wr == s else -1) - (1 if wb == s else -1)
            else:
                # H=0 is the declaring seat's first decision at or after the declaration's turn -- i.e. once that
                # combat has resolved -- so it reads the trade itself, before later turns dilute it.
                t = int(r.get("decl_turn", -1))
                if t < 0:
                    continue
                vb, vr = value_at(gb, s, t + h), value_at(gr, s, t + h)
                if vb is None or vr is None:
                    continue
                adv = vr - vb
            xs.append(margin)
            ys.append(adv)
            per_h_rows[h].append((id(r), adv))
        if len(ys) < 10:
            print(f"{str(h):>7} {len(ys):>7}   (too few)")
            continue
        se = st.stdev(ys) / math.sqrt(len(ys))
        corr = float(np.corrcoef(xs, [-y for y in ys])[0, 1]) if st.stdev(xs) > 0 else float("nan")
        print(f"{str(h):>7} {len(ys):>7} {st.mean(ys):+10.4f} {se:7.4f} {corr:>18.4f}")
        per_h[h] = (xs, ys)

    if a.deck_roles is not None:
        role_split(a, pairs, per_h_rows)
    for h, (xs, ys) in per_h.items():
        print(f"\n-- H={h} by the head's own margin")
        for lo, hi in BUCKETS:
            v = [y for x, y in zip(xs, ys) if lo <= x < hi]
            if len(v) < 10:
                continue
            se = st.stdev(v) / math.sqrt(len(v))
            lab = f"{lo:.2f}-{hi:.2f}" if hi < 9e9 else f"{lo:.2f}+"
            print(f"   {lab:>12} n {len(v):5d}  mean adv {st.mean(v):+.4f} +- {se:.4f}  z {st.mean(v) / se:+.2f}")


if __name__ == "__main__":
    main()
