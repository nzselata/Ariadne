"""Does the sideboarder win more best-of-3 matches against Forge than the main deck does, on the same deals?

Two eval_vs_forge arms with -Daz.bo3=1 and --keep-corpus, identical but for -Daz.sideboarder: each leg's match.tsv
(SelfPlay's MatchLog) lists every game of every match. Game 1 never sees a board, so the arms must agree on it exactly
(checked and reported first: a disagreement means the arms are not paired). Games 2 and 3 deal slot-held libraries, so
a game 2 differs between the arms only in the cards the board swapped. Paired per (leg, match) and averaged over a
deal's two legs (net on the play in game 1, then on the draw), the standard error taken over deals:

  game 2   the net seat's game-2 result (+1 win, -1 loss, 0 draw), arm minus base, all matches and those whose board
           changed the deck
  match    the net seat's match result (+1 won the match, -1 lost it, 0 undecided)

    .venv\\Scripts\\python.exe -m tools.sideboard_match_eval --arm sbeval_on_eval102 --base sbeval_off_eval102
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(tag: str) -> dict:
    """(leg, match) -> {game: (net result, board)}"""
    out = defaultdict(dict)
    for leg in ("a", "b"):
        p = ROOT / "data" / "az" / f"c_{tag}_{leg}" / "match.tsv"
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                forge = (int(r["forge_seat0"]), int(r["forge_seat1"]))
                net = 0 if forge[1] else 1
                w = int(r["winner_seat"])
                res = 0 if w not in (0, 1) else (1 if w == net else -1)
                out[(leg, int(r["match"]))][int(r["game"])] = (res, r[f"board_seat{net}"])
    return out


def match_result(games: dict) -> int:
    won = sum(1 for g in games.values() if g[0] == 1)
    lost = sum(1 for g in games.values() if g[0] == -1)
    return 1 if won >= 2 else -1 if lost >= 2 else 0


def copies_moved(board: str) -> int:
    """Copies brought in by a board string ("+3 Drown in Sorrow, -2 Read the Bones": 3)."""
    return sum(int(m.group(1)) for m in re.finditer(r"\+(\d+) ", board))


def per_copy(pairs: list[tuple[int, float, int]], what: str, seed: int = 0) -> str:
    """pairs: (deal, game-2 win difference arm minus base, copies the arm's board moved). The gain per copy boarded:
    summed win difference over summed copies, se by resampling deals."""
    if not pairs:
        return f"  {what}: no matches"
    deals = sorted({p[0] for p in pairs})
    by = {d: [0.0, 0] for d in deals}
    for d, w, c in pairs:
        by[d][0] += w
        by[d][1] += c
    arr = np.array([by[d] for d in deals])
    cop = arr[:, 1].sum()
    if cop == 0:
        return f"  {what}: no copies moved"
    est = arr[:, 0].sum() / cop
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(400):
        x = arr[rng.integers(0, len(arr), len(arr))]
        if x[:, 1].sum() > 0:
            bs.append(x[:, 0].sum() / x[:, 1].sum())
    se = float(np.std(bs)) if bs else float("nan")
    return (f"  {what}: {100 * est:+.2f} win% per copy boarded +- {100 * se:.2f} (z {est / se if se > 0 else 0:+.2f}); "
            f"{int(cop):,} copies over {len(pairs):,} matches")


def paired(rows: dict[int, list[float]], what: str) -> None:
    """rows: deal -> per-leg differences; deal mean, se over deals"""
    d = np.array([np.mean(v) for v in rows.values()]) if rows else np.zeros(0)
    if len(d) < 2:
        print(f"  {what}: {len(d)} deals")
        return
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"  {what}: {d.mean():+.4f} +- {se:.4f} (z {d.mean() / se if se > 0 else 0:+.2f}) over {len(d):,} deals, "
          f"{sum(len(v) for v in rows.values()):,} matches", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="eval tag with the sideboarder (<name>_eval<gen>)")
    ap.add_argument("--base", required=True, help="eval tag without it")
    a = ap.parse_args()
    A, B = read(a.arm), read(a.base)
    both = sorted(set(A) & set(B))
    g1_same = sum(1 for k in both if 1 in A[k] and 1 in B[k] and A[k][1][0] == B[k][1][0])
    g1_n = sum(1 for k in both if 1 in A[k] and 1 in B[k])
    print(f"{len(both):,} matches in both arms ({len(A):,} arm, {len(B):,} base); game 1 identical in "
          f"{g1_same:,} of {g1_n:,}", flush=True)
    if g1_same != g1_n:
        print("*** GAME 1 DIFFERS BETWEEN THE ARMS: they are not paired; the numbers below are not a paired test ***",
              flush=True)
    changed = sum(1 for k in both if 2 in A[k] and A[k][2][1])
    with2 = sum(1 for k in both if 2 in A[k])
    print(f"game 2 played in {with2:,} matches; the board changed the deck in {changed:,}", flush=True)
    g2, g2c, mt, mtc = (defaultdict(list) for _ in range(4))
    for k in both:
        deal = k[1]
        if 2 in A[k] and 2 in B[k]:
            d2 = A[k][2][0] - B[k][2][0]
            g2[deal].append(d2)
            if A[k][2][1]:
                g2c[deal].append(d2)
        dm = match_result(A[k]) - match_result(B[k])
        mt[deal].append(dm)
        if 2 in A[k] and A[k][2][1]:
            mtc[deal].append(dm)
    # *** THE KEY NUMBER: GAME-2 WIN% GAIN PER COPY BOARDED. *** Match win% dilutes the board by games it never touched.
    pc = []
    for k in both:
        if 2 in A[k] and 2 in B[k] and A[k][2][1]:
            pc.append((k[1], (A[k][2][0] - B[k][2][0]) / 2.0, copies_moved(A[k][2][1])))
    print(per_copy(pc, "GAME 2, GAIN PER COPY BOARDED"), flush=True)
    # by board size: whether a bigger board buys proportionally more (the board takes its strongest changes first)
    for lo, hi, lab in ((1, 2, "1-2 copies"), (3, 4, "3-4 copies"), (5, 99, "5+ copies")):
        sub = [p for p in pc if lo <= p[2] <= hi]
        if sub:
            gain = sum(p[1] for p in sub) / len(sub)
            print(per_copy(sub, f"  boards moving {lab}") + f"; {100 * gain:+.2f} win% per boarded game 2", flush=True)
    print("arm minus base, the net seat's result (+1 win, -1 loss):")
    paired(g2, "game 2, all")
    paired(g2c, "game 2, board changed")
    paired(mt, "match, all")
    paired(mtc, "match, game-2 board changed")
    for name, T in (("arm", A), ("base", B)):
        ms = [match_result(T[k]) for k in both]
        print(f"  {name}: match score {np.mean(ms):+.4f} (won {sum(m == 1 for m in ms):,}, lost "
              f"{sum(m == -1 for m in ms):,}, undecided {sum(m == 0 for m in ms):,})")
    # the commonest boards, for reading
    cnt = defaultdict(int)
    for k in both:
        for g in (2, 3):
            if g in A[k] and A[k][g][1]:
                cnt[A[k][g][1]] += 1
    for b, n in sorted(cnt.items(), key=lambda x: -x[1])[:15]:
        print(f"  {n:5d}  {b}")


if __name__ == "__main__":
    sys.exit(main())
