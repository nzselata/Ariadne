"""What share of our games reach each of our turns (the weight the builder's joint search gives each goldfish turn), what
is drawing an average card worth, and what is a unit of a card's per-cast value worth?

Builds on forge.azbridge.ManaSim --replay: every recorded seat-game of our kept loop chunks replayed by the builder's
goldfish (the hand the game kept, the cards it drew each turn, the deck's own lands; lands, colours, mana sources and X
by the goldfish's rules), which writes its casts. There is no second model of the goldfish here.

The joint search scores a sampled game as card_pp * sum over the casts by turn N of (the card's per-cast value + draw /
the card's cast rate), plus pairs. *** CURVE COUNTS ONLY AS CASTABILITY (user's rule). *** No term for mana spent and no
worth for casting early: a cast within the horizon counts in full, and a card never cast by then counts nothing.
Weighting each cast by reach[t] (the share of our games still going on our turn t) paid the goldfish, which has no
opponent, for moving casts earlier, and so for a cheap card over a dear one; reach is written for the drafter's
castability input (ManaSim --castability), which the search no longer weights by. A per-turn cast
worth, or a per-turn "nothing cast" penalty, prices a cheap card's early cast as a real play however little the card
does, and buys walls over good cards; what a card does on the turn it is usually cast is already in its value.

*** NO CARD IS PAID FOR BEING EASY TO CAST. *** A per-cast value is wwd over the cast rate, RELATIVE (the average card
0), so alone it lets a card sit uncast for free. The worth of drawing an average card, draw, is added over each card's
OWN cast rate, as its value is: cast as often as it usually is, every card collects exactly draw, so a cheap card that
is always cast gains nothing over a dear one, and only a card this deck casts less (or more) often than usual loses (or
gains) part of it. A flat worth per cast paid the cards cast most often -- cheap, colourless filler -- the most.

*** A CAST IS WORTH AN AVERAGE CARD'S CAST PLUS THE CARD'S OWN DIFFERENCE, ON ONE SCALE. *** A per-cast value (wwd over
the cast rate) is RELATIVE: the average card is 0. Scored alone, a card left uncast cost nothing and a below-average one
was better left in hand, so the worth of casting anything at all had to live in a per-turn "nothing cast" penalty fitted
beside a card term fixed at 100 -- two scales, and the penalty took the whole cost of a screwed or flooded game, which no
choice of card repairs, so it bought cheap filler over good cards. Now one within-deck regression gives both, on the
reached turns' casts: card_pp (on the summed per-cast values) and card_pp * draw (on the summed 1 / cast rate), with
THE DRAW HELD: per turn, the lands and the spells
the game had drawn by then (each with its square), the opening hand's lands, play/draw and mulligans. What is left to
each term is what the deck's cards change, given the cards the game drew.

    .venv/Scripts/python.exe -m tools.joint_weights --cast-value data/az/fdnloop/curve/cast_value.tsv \\
        --replay "data/az/fdnloop/curve/replay/g0*_s*.tsv" --out data/az/fdnloop/curve/joint_weights.json

A turn the game never reached enters each per-turn sum at its deck's mean (demeaned to 0): it says nothing, so the
casts do not carry the game's length.

Writes <out> (JSON) and <out stem>.tsv for the stack: "turn TAB reach" for turns 1..N, "card TAB card_pp",
"draw TAB draw" (per-cast value's units), then "empty TAB turn TAB pp" (the drafter's empty-turn input only).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.pair_drawn_value import Demeaned  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cast-value", type=Path, required=True, help="tools/cast_value's table (card, value, ...)")
    ap.add_argument("--replay", action="append", required=True, help="ManaSim --replay output globs; repeatable")
    ap.add_argument("--out", type=Path, required=True, help="the weights (JSON); <out stem>.tsv for the stack")
    a = ap.parse_args()
    print("joint_weights: " + json.dumps({k: str(v) for k, v in vars(a).items()}), flush=True)
    value, rate = {}, {}
    with a.cast_value.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            value[r["card"].lower()] = float(r["value"])
            rate[r["card"].lower()] = float(r["rate"])
    paths = sorted({p for g in a.replay for p in glob.glob(g)})
    if not paths:
        raise SystemExit(f"no replay output matches {a.replay}")
    Y, P, MU, R, V, KEY, E, OL, HL, HS, EM = [], [], [], [], [], [], [], [], [], [], []
    turns = None
    no_value = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        n_t = sum(1 for k in rows[0] if k.startswith("spent"))
        if "lands1" not in rows[0]:
            raise SystemExit(f"{p}: no per-turn lands and spells drawn (written before ManaSim --replay recorded them): "
                             "replay again")
        if turns is None:
            turns = n_t
        elif n_t != turns:
            raise SystemExit(f"{p}: {n_t} turns, the other replays {turns}")
        for r in rows:
            play = int(r["play"])
            last = int(r["last_turn"])
            reached = [last >= (2 * k - 1 if play else 2 * k) for k in range(1, turns + 1)]
            cv = 0.0
            cast_on = [0.0] * turns   # per turn, the sum of 1 / cast rate over its casts
            for c in (r["casts"] or "").split("|"):
                if not c:
                    continue
                nm, rest = c.rsplit("@", 1)
                t = int(rest.split(":")[0])
                if nm not in rate or rate[nm] <= 0:
                    raise SystemExit(f"{p}: {nm} cast with no cast rate in {a.cast_value}")
                cast_on[t - 1] += 1.0 / rate[nm]
                if reached[t - 1]:
                    if nm not in value:
                        no_value.add(nm)
                    cv += value.get(nm, 0.0)
            Y.append(100.0 * int(r["won"]))
            P.append(float(play))
            MU.append(int(r["mulligans"] or 0))
            R.append(reached)
            V.append(cv)
            E.append([float(cast_on[k]) if reached[k] else np.nan for k in range(turns)])
            EM.append([float(cast_on[k] == 0) if reached[k] else np.nan for k in range(turns)])
            HL.append([float(r[f"lands{k + 1}"]) if reached[k] else np.nan for k in range(turns)])
            HS.append([float(r[f"spells{k + 1}"]) if reached[k] else np.nan for k in range(turns)])
            OL.append(int(r.get("opener_lands") or -1))
            KEY.append(Path(p).stem + "/" + r["deck"])
        print(f"  {Path(p).name}: {len(rows)} seat-games", flush=True)
    if no_value:
        print(f"cast cards with no per-cast value (counted 0): {len(no_value)}, e.g. {sorted(no_value)[:5]}", flush=True)
    y, play, mu, V = np.array(Y), np.array(P), np.array(MU), np.array(V)
    g = np.unique(np.array(KEY), return_inverse=True)[1]
    reach = np.array(R, float).mean(0)
    dm = Demeaned(g, g.max() + 1)
    E, OL = np.array(E, float), np.array(OL)
    HL, HS = np.array(HL, float), np.array(HS, float)
    if (OL < 0).any():
        raise SystemExit("a replay without opener_lands (written before ManaSim --replay recorded it): replay again")

    def deck_mean_fill(M: np.ndarray) -> np.ndarray:
        """A turn the game never reached: its deck's mean on that turn among the games that did (demeaned to 0)."""
        M = M.copy()
        for k in range(turns):
            col = M[:, k]
            ok = ~np.isnan(col)
            cnt = np.bincount(g[ok], minlength=g.max() + 1)
            mean = np.bincount(g[ok], weights=col[ok], minlength=g.max() + 1) / np.maximum(cnt, 1)
            M[:, k] = np.where(ok, col, np.where(cnt[g] > 0, mean[g], col[ok].mean()))
        return M
    E, HL, HS = deck_mean_fill(E), deck_mean_fill(HL), deck_mean_fill(HS)
    EM = deck_mean_fill(np.array(EM, float))
    # *** THE DRAW IS HELD. *** A turn with no cast mostly means a hand stuck on lands or holding none: a game lost to
    # the draw, which no card choice repairs. Holding, per turn, the lands and spells drawn by then (and the opening
    # hand's lands, play/draw, mulligans) leaves the cast terms what the deck's cards change.
    X = np.column_stack([dm(V), dm(play)] + [dm((mu == k).astype(float)) for k in (1, 2, 3)]
                        + [dm(E.sum(1))]
                        + [dm((OL == k).astype(float)) for k in range(0, 8) if k != 3]
                        + [dm(M[:, k] ** q) for M in (HL, HS) for k in range(turns) for q in (1, 2)])
    yd = dm(y)
    b = np.linalg.lstsq(X, yd, rcond=None)[0]
    e = yd - X @ b
    inv = np.linalg.pinv(X.T @ X)
    G = np.stack([np.bincount(g, weights=X[:, c] * e) for c in range(X.shape[1])], 1)
    Vc = inv @ (G.T @ G) @ inv
    se = float(np.sqrt(max(Vc[0, 0], 0.0)))
    if b[0] <= 0:
        raise SystemExit(f"a unit of per-cast value is worth {b[0]:+.1f} pp within deck: no card scale to search with")
    draw = float(b[5] / b[0])
    draw_se = float(np.sqrt(max(Vc[5, 5], 0.0)) / b[0])
    # *** THE DRAFTER'S EMPTY-TURN INPUT KEEPS ITS OWN WEIGHTS. *** How much having a play on a turn matters is a fact
    # about the whole deck, and the drafter learns from outcomes how much to lean on it (DraftCastability: reach x these
    # pp x the change in the chance of an empty turn); the search does not charge them (NetBuilder.jointScore, a table
    # with a draw row), where a per-turn penalty decided single swaps and bought walls. Fitted as the drafter has always
    # had them -- within deck, the card term, mulligans and the opening hand's lands held -- so the input keeps its meaning.
    Xe = np.column_stack([dm(V), dm(play)] + [dm((mu == k).astype(float)) for k in (1, 2, 3)]
                         + [dm(EM[:, k]) for k in range(turns)]
                         + [dm((OL == k).astype(float)) for k in range(0, 8) if k != 3])
    be = np.linalg.lstsq(Xe, yd, rcond=None)[0]
    empty = be[5:5 + turns]
    out = {"seat_games": int(len(y)), "decks": int(g.max() + 1), "turns": turns, "card_pp": float(b[0]),
           "card_pp_se": se, "draw": draw, "draw_se_approx": draw_se, "empty_turn_pp": [float(x) for x in empty],
           "reach": [float(x) for x in reach], "mean_cast_value": float(V.mean()),
           "settings": {k: str(v) for k, v in vars(a).items()}, "replays": paths}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    with Path(str(a.out.with_suffix("")) + ".tsv").open("w", encoding="utf-8") as f:
        f.write("turn\treach\n")
        for k in range(turns):
            f.write("%d\t%.4f\n" % (k + 1, reach[k]))
        f.write("card\t%.4f\n" % b[0])
        f.write("draw\t%.6f\n" % draw)
        for k in range(turns):
            f.write("empty\t%d\t%.4f\n" % (k + 1, empty[k]))
    print(f"{len(y)} seat-games, {g.max() + 1} decks; share reaching our turn 1..N: "
          + " ".join("%.3f" % x for x in reach), flush=True)
    print("card_pp (pp per unit of per-cast value, within deck, the draw held): %+.1f (se %.1f)" % (b[0], se), flush=True)
    print("draw (an average card drawn, per-cast value's units; x card_pp = %.2f pp): %+.4f (se ~%.4f)"
          % (draw * b[0], draw, draw_se), flush=True)
    print("empty-turn pp for the drafter's input, our turn 1..N (not charged by the search): "
          + ", ".join("%+.2f" % x for x in empty), flush=True)


if __name__ == "__main__":
    main()
