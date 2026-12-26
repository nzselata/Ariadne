"""How many lands should an identity's build play, judged from the shuffles its games were dealt?

Every game is a land-count experiment: the shuffle gives it more or fewer lands before any decision is made. DrawLog
records, per seat, every library a hand was drawn from (the opening one, then one per mulligan) as a land mask, the
mulligan count and the cards drawn. A deck with one land more or fewer would have dealt the same games with
different probabilities, so its win rate is the identity's own results REWEIGHTED:

  weight(game, L') = prod over the game's shuffles of P_L'(the land pattern it saw) / P_L(the land pattern it saw)

where a hand sent back saw its 7 cards and the kept library saw the cards the game drew, and the chance that a
60-card deck with L lands puts k lands in a given r positions in a given pattern is C(60 - r, L - k) / C(60, L). The win
rate at L' is the weighted mean of the games' results.

*** NO MODEL OF THE GAME OR OF THE MULLIGANS. *** The pilot's own keep decisions (its mulligan head) and results are in
the games; a deck with one more land mulligans less exactly as often as the pilot actually keeps those hands.
*** A GAME IS WEIGHTED ONLY BY THE CARDS IT SAW. *** How long a game lasts depends on its lands, but a likelihood ratio
over what a game saw stays unbiased however the game decided to stop, so every game counts and none is dropped.
The one assumption: a game's result depends on the cards it saw, not on which spell an extra land would have replaced
(that is the card values' business).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DECK = 60
HAND = 7


@dataclass
class Game:
    deck: str
    won: float
    mulligans: int
    masks: list[int]          # every library a hand was drawn from, the kept one last
    reach: int                # positions of the kept library the game drew
    weight: float = 1.0       # its age's weight (old evidence counts for less)
    lands: int = 0            # its deck's land count: each game is reweighted from its own deck


def parse(row: dict) -> Game | None:
    """A draw-log row as a Game; None when it has no shuffle record (a log written before DrawLog recorded them)."""
    sh = row.get("shuffles") or ""
    if not sh or row.get("won") not in ("0", "1"):
        return None
    masks = [int(x.split(":")[1], 16) for x in sh.split(",") if x]
    m = int(row.get("mulligans") or 0)
    drawn = len([x for x in (row.get("drawn_t") or "").split("|") if x])
    # the kept hand (7 drawn, m put back) plus every later draw; the m put back were dealt from the top 7 all the same
    return Game(row["deck"], float(row["won"]), m, masks, drawn + m)


def seen(g: Game) -> list[tuple[int, int]]:
    """(cards seen, lands among them) per shuffle: 7 for a hand sent back, the drawn reach for the kept library."""
    out = []
    for j, mask in enumerate(g.masks):
        r = HAND if j < len(g.masks) - 1 else min(max(g.reach, HAND), DECK)
        out.append((r, bin(mask & ((1 << r) - 1)).count("1")))
    return out


def log_p(L: int, r: int, k: int) -> float:
    """log P(a given pattern of k lands in r given positions | a 60-card deck with L lands)."""
    if k > L or r - k > DECK - L or L > DECK or L < 0:
        return -math.inf
    return math.log(math.comb(DECK - r, L - k)) - math.log(math.comb(DECK, L))


def _log_ratio(g: Game, L: int) -> float:
    """log of P_L(what g saw) / P_{g's deck}(what g saw)."""
    return sum(log_p(L, r, k) - log_p(g.lands, r, k) for r, k in seen(g))


def gain(games: list[Game], L: int, step: int) -> tuple[float, float]:
    """The change in win rate from L to L + step lands, and its se: the games reweighted from their own decks' land
    counts to each, the difference taken on the same games as one linear functional of their results (their shared
    noise cancels); se by the delta method."""
    if not games:
        return 0.0, float("inf")
    y = np.array([g.won for g in games])
    w = []
    for LL in (L, L + step):
        lr = np.array([_log_ratio(g, LL) for g in games])
        w.append(np.array([g.weight for g in games]) * np.exp(lr - lr[np.isfinite(lr)].max()) if np.isfinite(lr).any()
                 else np.zeros(len(games)))
    if w[0].sum() <= 0 or w[1].sum() <= 0:
        return 0.0, float("inf")
    a = w[1] / w[1].sum() - w[0] / w[0].sum()
    d = float(a @ y)
    m = float(w[0] @ y / w[0].sum())
    se = math.sqrt(float(((a * (y - m)) ** 2).sum()) * len(y) / max(len(y) - 1, 1))
    return d, se


def decide(games: list[Game], L: int, variants: int, rng: np.random.Generator, min_se: float = 2.0) -> tuple:
    """The build's land count and each variant's. The build steps one land toward the better side only when that
    side's gain exceeds min_se standard errors (it never moves on noise or without games); each variant draws each
    side's gain from its estimate and steps toward the better draw when it is positive, so variants keep testing the
    neighbours whose games sharpen the estimate."""
    up, se_up = gain(games, L, +1) if L < DECK - 1 else (0.0, float("inf"))
    dn, se_dn = gain(games, L, -1) if L > 1 else (0.0, float("inf"))
    step = 0
    if up > min_se * se_up and up >= dn:
        step = 1
    elif dn > min_se * se_dn:
        step = -1
    nb = L + step
    vs = []
    for _ in range(variants):
        su = rng.normal(up, se_up) if math.isfinite(se_up) else -math.inf
        sd = rng.normal(dn, se_dn) if math.isfinite(se_dn) else -math.inf
        best = max(su, sd)
        vs.append(L + (0 if best <= 0 else (1 if su >= sd else -1)))
    info = {"games": len(games), "add": round(up, 4), "add_se": round(se_up, 4) if math.isfinite(se_up) else None,
            "cut": round(dn, 4), "cut_se": round(se_dn, 4) if math.isfinite(se_dn) else None}
    return nb, vs, info
