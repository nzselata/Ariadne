"""How castable is a card of each mana value in a deck with a given curve, compared with in our usual decks -- the table
the drafter's castability input reads?

Builds on forge.azbridge.ManaSim --castability: every deck a kept loop chunk dumped, and lopsided variants of it, played
by the builder's joint goldfish (no spell draws, a cost reducer at its paid cost, each turn weighted by the share of our
games that reach it), which writes per spell its castability -- copies cast in time per copy -- beside the deck's curve
(spell copies per mana-value bucket: 1, 2, 3, 4, 5, 6+). Nothing here models casting; the goldfish does.

Per bucket m, castability = a_m + sum_b w_mb * curve_b + q_m * curve_m^2 (least squares over every spell row of that
bucket, weighted by its copies): how a curve crowded at m, or thin below it, changes whether an m-drop gets cast in
time. usual_m is the mean castability of m-drops in our real decks (variant 0). Held out by deck (half the decks fit,
the other half scored), the report gives each bucket's R^2, so a table that only memorises shows.

The drafter's input (NetDrafter, DraftCastability) for a candidate is its per-cast value x (castability of its bucket
in the pool's projected curve with it added - usual castability of its bucket).

    .venv/Scripts/python.exe -m tools.draft_castability --rows "data/az/fdnloop/curve/castability/g0*_s*.tsv" \\
        --out data/az/fdnloop/curve/castability/draft_castability.tsv

EMPTY TURNS (the drafter's second input): per turn t, the chance a deck casts nothing on it, linear in the curve counts
(no intercept, as above), from the castability run's per-variant .empty.tsv rows; written as rows "empty", t, w1..w6
(in the bucket columns). The drafter's input for a candidate: sum over t of reach[t] x empty_pp[t] x (the chance in the
projected curve with it - without it), in pp (tools/joint_weights' empty-turn weights).

Writes --out ("bucket, usual, intercept, w1..w6, q, r2_heldout, rows"; header first; then a "mix" row -- our decks'
usual curve in the bucket columns, which fills a pool's empty slots -- and the "empty" rows) and
<out>.json.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

B = 6


def design(curve: np.ndarray, m: int) -> np.ndarray:
    """*** NO INTERCEPT: EVERY DECK HOLDS THE SAME NUMBER OF SPELLS. *** The bucket counts sum to the spell count (23
    with 17 lands), so an intercept beside them is the same column and the per-bucket weights are not identified; each
    w_b is then a's share plus the bucket's own effect. The written intercept is 0."""
    return np.column_stack([np.zeros(len(curve)), curve, curve[:, m] ** 2])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", action="append", required=True, help="ManaSim --castability output globs; repeatable")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print("draft_castability: " + json.dumps({k: str(v) for k, v in vars(a).items()}), flush=True)
    paths = sorted({p for g in a.rows for p in glob.glob(g)})
    if not paths:
        raise SystemExit(f"no castability rows match {a.rows}")
    curve, bucket, copies, cast, variant, deck = [], [], [], [], [], []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                curve.append([int(r["c%d" % (b + 1)]) for b in range(B)])
                bucket.append(int(r["bucket"]) - 1)
                copies.append(int(r["copies"]))
                cast.append(float(r["castability"]))
                variant.append(int(r["variant"]))
                deck.append(Path(p).stem + "/" + r["deck"])
    curve, bucket, copies, cast, variant = map(np.array, (curve, bucket, copies, cast, variant))
    deck = np.array(deck)
    held = np.array([sum(map(ord, d)) % 2 for d in deck])   # a fixed half of the decks, not Python's salted hash
    print(f"{len(cast)} spell rows from {len(paths)} files, {len(np.unique(deck))} decks", flush=True)
    rows_out, meta = [], {"files": paths, "buckets": {}}
    for m in range(B):
        sel = bucket == m
        if sel.sum() < 50:
            print(f"bucket {m + 1}: {int(sel.sum())} rows, too few: no row", flush=True)
            continue
        X, y, w = design(curve[sel], m), cast[sel], copies[sel].astype(float)
        r2 = []
        for h in (0, 1):
            fit, test = held[sel] == h, held[sel] != h
            beta = np.linalg.lstsq(X[fit] * np.sqrt(w[fit])[:, None], y[fit] * np.sqrt(w[fit]), rcond=None)[0]
            pred = X[test] @ beta
            ybar = np.average(y[test], weights=w[test])
            r2.append(1 - np.sum(w[test] * (y[test] - pred) ** 2) / np.sum(w[test] * (y[test] - ybar) ** 2))
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        real = sel & (variant == 0)
        usual = float(np.average(cast[real], weights=copies[real]))
        rows_out.append((m + 1, usual, beta, float(np.mean(r2)), int(sel.sum())))
        meta["buckets"][m + 1] = {"usual": usual, "coef": [float(x) for x in beta], "r2_heldout": [float(x) for x in r2],
                                  "rows": int(sel.sum())}
        print(f"bucket {m + 1}: usual castability {usual:.3f}; held-out R^2 {r2[0]:.2f} / {r2[1]:.2f}; per extra copy at "
              + ", ".join(f"mv{b + 1} {beta[1 + b]:+.4f}" for b in range(B)) + f"; own-bucket square {beta[-1]:+.5f}",
              flush=True)
    # ---- empty turns: per turn, the chance of casting nothing, on the curve ----
    epaths = sorted({str(Path(q).with_name(Path(q).stem + ".empty.tsv")) for q in paths})
    ec, ee = [], []
    for q in epaths:
        if not Path(q).exists():
            raise SystemExit(f"{q}: no empty-turn rows beside the castability rows (ManaSim --castability writes them)")
        with open(q, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                ec.append([int(r["c%d" % (b + 1)]) for b in range(B)])
                ee.append([float(r[k]) for k in sorted((k for k in r if k.startswith("e")), key=lambda k: int(k[1:]))])
    ec, ee = np.array(ec, float), np.array(ee, float)
    empty_rows = []
    for t_ in range(ee.shape[1]):
        w_ = np.linalg.lstsq(ec, ee[:, t_], rcond=None)[0]
        empty_rows.append(w_)
        print("empty turn %d: mean chance %.3f; per extra copy at " % (t_ + 1, ee[:, t_].mean())
              + ", ".join("mv%d %+.4f" % (b + 1, w_[b]) for b in range(B)), flush=True)
    meta["empty"] = [[float(x) for x in w_] for w_ in empty_rows]
    # our decks' usual curve (the real decks, variant 0): the drafter fills a pool's empty slots with it
    real_decks = {}
    for i in range(len(deck)):
        if variant[i] == 0:
            real_decks[deck[i]] = curve[i]
    mix = np.mean(np.array(list(real_decks.values()), float), 0)
    meta["mix"] = [float(x) for x in mix]
    print("our decks' usual curve (spells at mv 1..6+): " + " ".join("%.2f" % x for x in mix), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        f.write("bucket\tusual\tintercept\t" + "\t".join(f"w{b + 1}" for b in range(B)) + "\tq\tr2_heldout\trows\n")
        for m, usual, beta, r2, n in rows_out:
            f.write(f"{m}\t{usual:.6f}\t" + "\t".join(f"{x:.6f}" for x in beta) + f"\t{r2:.4f}\t{n}\n")
        f.write("mix\t0\t0\t" + "\t".join(f"{x:.4f}" for x in mix) + "\t0\t0\t0\n")
        for t_, w_ in enumerate(empty_rows):
            f.write(f"empty\t{t_ + 1}\t0\t" + "\t".join(f"{x:.6f}" for x in w_) + "\t0\t0\t0\n")
    Path(str(a.out) + ".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
