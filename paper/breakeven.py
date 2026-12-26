"""What match or game win rate breaks even in each Limited event structure?

Every structure is a payout by number of wins; the win distribution follows from a constant
per-match (or per-game) win probability p, and the breakeven is the p at which the expected payout
equals the entry. Packs are valued at a stated gem price, or at zero for the gems-only breakeven,
because whether a pack is worth anything depends on whether the player wants its cards.

Run from the repo root:  .venv\\Scripts\\python.exe paper\\breakeven.py
"""
from __future__ import annotations

from math import comb


def until(p: float, wins: int, losses: int) -> list[float]:
    """P(finish with w wins) for 'play until `wins` wins or `losses` losses'."""
    q = 1.0 - p
    out = [comb(w + losses - 1, w) * p**w * q**losses for w in range(wins)]
    out.append(sum(comb(wins - 1 + l, l) * p**wins * q**l for l in range(losses)))
    return out


def fixed(p: float, n: int) -> list[float]:
    """P(w wins) when exactly n matches are played."""
    return [comb(n, w) * p**w * (1 - p) ** (n - w) for w in range(n + 1)]


def single_elim(p: float, rounds: int) -> list[float]:
    """P(win exactly w rounds) in a single-elimination bracket."""
    return [p**w * (1 - p) for w in range(rounds)] + [p**rounds]


def breakeven(dist, payout: list[float], entry: float) -> float:
    """Bisect for the p where expected payout equals entry (payout is increasing in p)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        ev = sum(pr * v for pr, v in zip(dist(mid), payout))
        lo, hi = (mid, hi) if ev < entry else (lo, mid)
    return (lo + hi) / 2


def bo3_match(g: float) -> float:
    """Match win probability from a constant game win probability in best-of-3."""
    return g * g * (3 - 2 * g)


def game_for_match(m: float) -> float:
    """The game win rate whose best-of-3 match win rate is m."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bo3_match(mid) < m else (lo, mid)
    return (lo + hi) / 2


PACK_GEMS = 200  # Arena store price of one booster

# MTG Arena prize tables by number of wins: (gems, packs). Premier and Traditional Draft are the
# tables Wizards last published (2020-04-13 and 2022-04-21); Quick Draft is from community pages
# (2026), with its random second pack counted at its expected value.
PREMIER = [(50, 1), (100, 1), (250, 2), (1000, 2), (1400, 3), (1600, 4), (1800, 5), (2200, 6)]
TRADITIONAL = [(100, 1), (250, 1), (1000, 3), (2500, 6)]
QUICK = [(50, 1.20), (100, 1.22), (200, 1.24), (300, 1.26), (450, 1.30), (650, 1.35), (850, 1.40), (950, 2)]


def value(table, pack_gems):
    return [g + k * pack_gems for g, k in table]


if __name__ == "__main__":
    # Magic Online queues (mtgo.com/limited-events, updated 2025-11-18), valued in event tickets.
    # Play Points convert at 10 per ticket (150 PP is offered for the same 15-ticket entry). A booster is
    # valued at 10/3 tickets, the rate implied by the alternative entry of 5 tickets + 3 boosters, or at 0.
    # Qualifier points are not valued.
    for b, label in [(10 / 3, "boosters at 3.33 tix"), (0.0, "boosters at 0")]:
        se = [0, 0, 15 + 4 * b, 15 + 8 * b]  # 8-4: 1st 150 PP + 8 boosters, 2nd 150 PP + 4 boosters
        m = breakeven(lambda p: single_elim(p, 3), se, 15)
        print(f"MTGO 8-4 single elimination  {label:22s} match {m:.3f}  = game {game_for_match(m):.3f}")
        sw = [0, 0, 3 * b, 7 * b]  # Swiss draft / draft league: 3 wins 7 boosters, 2 wins 3 boosters
        m = breakeven(lambda p: fixed(p, 3), sw, 12) if b else float("nan")
        print(f"MTGO Swiss draft (3 rounds)  {label:22s} match {m:.3f}  = game {game_for_match(m):.3f}")
    # Classic paper 8-4: 3 packs in; the winner takes 8 packs, the losing finalist 4.
    m = breakeven(lambda p: single_elim(p, 3), [0, 0, 4, 8], 3)
    print(f"paper 8-4 (packs only):      match {m:.3f}  = game {game_for_match(m):.3f}")
    for name, dist, table, entry, bo3 in [
        ("Premier Draft (Bo1, 7 wins / 3 losses)", lambda p: until(p, 7, 3), PREMIER, 1500, False),
        ("Traditional Draft (Bo3, 3 matches)", lambda p: fixed(p, 3), TRADITIONAL, 1500, True),
        ("Quick Draft (Bo1, 7 wins / 3 losses)", lambda p: until(p, 7, 3), QUICK, 750, False),
    ]:
        for label, pg in [("gems only", 0), (f"packs at {PACK_GEMS} gems", PACK_GEMS)]:
            b = breakeven(dist, value(table, pg), entry)
            extra = f"  = game {game_for_match(b):.3f}" if bo3 else ""
            unit = "match" if bo3 else "game"
            print(f"{name:42s} {label:20s} {unit} {b:.3f}{extra}")
