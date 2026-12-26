"""How much is the builder splashing this generation, and is the rate still moving?

*** THIS IS THE BEHAVIOURAL HALF OF A REPRESENTATION-CHANGE QUESTION. *** A change that makes card
power much more legible in one generation (e.g. the residual normalisation; see
tools/residual_weight.py for the weight half) can move the splash rate and colours/deck with it. If
the change is correct but destabilising, the nets must RELEARN power level from it, which predicts
the splash rate keeps moving and then SETTLES. A rate still drifting generation to generation =
still relearning; a rate that has settled while the eval is still down = the new equilibrium is
worse.

*** DO NOT READ A HIGH SPLASH RATE AS A PATHOLOGY BY ITSELF. *** The splash-cut rollout
(DraftRollout.splashDev) cuts EVERY off-colour spell, refills from the on-colour bench and rebuilds
the manabase, and that cut can cost the deck win share -- splashing can pay. What it does NOT
measure is the MARGIN -- splashDev is all-or-nothing, so nothing compares 4 splashed cards to 1.

The wwd split below is context, not a verdict: a splashed card sits below its deck's average because
the thing it displaces is the BENCH, which is worse than both.

A splash is only correct if the card bought is better than what the deck gives up to cast it. This
reads each finished deck's own basics -- the same castability definition as gen_play_rate, because
the pool at pick time answers a different question -- and splits the deck's spells into:
  MAIN   : every colour it needs has >= main_sources basics
  SPLASH : needs at least one colour the deck runs 1..main_sources-1 basics of
then reports the wwd distribution of each. If splashing is disciplined, SPLASH wwd should sit ABOVE
MAIN wwd (you only bend the mana for a card worth bending it for). If it sits at or below, the
splashes are not paying for themselves.
"""
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Nadav\Documents\Magic AI")
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe, load_columns          # noqa: E402
from tools.card_play_rates import card_colours                        # noqa: E402

MAIN_SOURCES = 5   # <=4 sources counts as splashed, matching tools/splash_pips.py
import os
GEN = os.environ.get("P5_GEN", "g029")
# *** THE WORK DIR IS A VARIABLE, NOT data/az/p5. ***
# stats_for_gen() -- which phase4_loop calls with the LIVE generation dir -- rebinds it for the
# call. A hardcoded run dir would silently read the wrong run and journal `splash: {}`: empty, not
# an exception, so the except-guard never fires and it looks like "not yet".
WORK = ROOT / "data/az/p5"
BASICS = (("plains", 0), ("island", 1), ("swamp", 2), ("mountain", 3), ("forest", 4))
CNAME = "WUBRG"


def wwd_table(p: Path) -> dict[str, float]:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            try:
                out[parts[0].strip()] = float(parts[1])
            except ValueError:
                pass
    return out


# The universe and matrix the generation was drafted in: the shared limited files by default; a run with its own
# (phase4_loop --universe-dir) passes them, because a deck slot names a card only in its own universe.
UNIVERSE = ROOT / "data/az/draft_universe.bin"
MATRIX = ROOT / "data/az/card_matrix.bin"


def stats_for_gen(gen_dir: Path, universe: Path | None = None, matrix: Path | None = None) -> dict:
    """Splash rate + wwd split for ONE generation. Called from phase4_loop's journal hook.

    *** MUST BE CALLED WHILE THE CORPUS EXISTS. *** --keep-gens deletes a generation's build corpus
    a couple of generations later, after which its splash rate is unrecoverable. Same reason
    p5_snapshot_metrics.py exists -- capture as it happens.
    """
    import io, contextlib
    global GEN, WORK, UNIVERSE, MATRIX
    old, GEN = GEN, gen_dir.name
    old_work, WORK = WORK, gen_dir.parent
    old_u, old_m = UNIVERSE, MATRIX
    UNIVERSE, MATRIX = universe or UNIVERSE, matrix or MATRIX
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            main()
    finally:
        GEN = old
        WORK = old_work
        UNIVERSE, MATRIX = old_u, old_m
    out = {}
    for line in buf.getvalue().splitlines():
        m = re.search(r"SPLASHED spells\s+n=\s*(\d+)\s+mean ([+-][\d.]+)", line)
        if m:
            out["splash_n"], out["splash_wwd"] = int(m.group(1)), float(m.group(2))
        m = re.search(r"MAIN-colour spells\s+n=\s*(\d+)\s+mean ([+-][\d.]+)", line)
        if m:
            out["main_n"], out["main_wwd"] = int(m.group(1)), float(m.group(2))
        m = re.search(r"colour count: mean ([\d.]+)\s+\((\d+)%", line)
        if m:
            out["colours_mean"], out["pct_3plus"] = float(m.group(1)), int(m.group(2))
    if out.get("splash_n") is not None and out.get("main_n"):
        out["splash_rate"] = out["splash_n"] / (out["splash_n"] + out["main_n"])
    return out


def main() -> None:
    gen = WORK / GEN
    wwd = wwd_table(WORK / "wwd.tsv")
    unis = load_universe(UNIVERSE, MATRIX)

    main_w, splash_w, splash_rows = [], [], []
    ncolours = []
    for st in ["M10", "M11", "M12", "M13", "M14", "M15"]:
        b_dir = gen / st / "b"
        if not b_dir.exists():
            continue
        names = unis[st].names
        b = load_columns(b_dir)
        colours = card_colours(names)
        basic_row = {nm.lower(): i for i, nm in enumerate(names)}
        boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
        bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
        key_b = b["pod"].astype(np.int64) * 8 + b["seat"]
        for k in np.unique(key_b):
            rb = np.flatnonzero(key_b == k)
            last = rb[np.argmax(b["step"][rb])]
            n = int(b["deck_nnz"][last])
            deck_count = {int(c): int(q) for c, q in
                          zip(b["deck_card"][boff[last]:boff[last] + n],
                              b["deck_count"][boff[last]:boff[last] + n]) if q > 0}
            deck = set(deck_count)
            deck.add(int(b["cand_card"][bcoff[last] + int(b["chosen"][last])]))

            src = np.zeros(5, dtype=int)
            for bname, ci in BASICS:
                bi = basic_row.get(bname)
                if bi is not None:
                    src[ci] = deck_count.get(bi, 0)
            is_main = src >= MAIN_SOURCES
            is_splash = (src >= 1) & (src < MAIN_SOURCES)
            ncolours.append(int(is_main.sum() + is_splash.sum()))

            for i in deck:
                cc = colours[i]
                if not cc.any():
                    continue                                   # colourless: castable anywhere
                if (cc & ~(is_main | is_splash)).any():
                    continue                                   # genuinely uncastable; not a splash
                w = wwd.get(names[i])
                if w is None:
                    continue
                if (cc & is_splash).any():
                    splash_w.append(w)
                    splash_rows.append((names[i], w, st, "".join(
                        CNAME[c] for c in range(5) if cc[c] and is_splash[c])))
                else:
                    main_w.append(w)

    def stat(v):
        a = np.array(v)
        return f"n={len(a):5d}  mean {a.mean():+.4f}  median {np.median(a):+.4f}  sd {a.std():.4f}"

    print(f"MAIN-colour spells   {stat(main_w)}")
    print(f"SPLASHED spells      {stat(splash_w)}")
    m, s = np.array(main_w), np.array(splash_w)
    se = (m.std() ** 2 / len(m) + s.std() ** 2 / len(s)) ** 0.5
    print(f"\ndifference (splash - main): {s.mean() - m.mean():+.4f}   z {(s.mean()-m.mean())/se:+.2f}")
    print(f"deck colour count: mean {np.mean(ncolours):.2f}  "
          f"({np.mean(np.array(ncolours)>=3)*100:.0f}% of decks are 3+ colours)")

    print("\n--- the 12 WORST cards being splashed for ---")
    for nm, w, st, c in sorted(splash_rows, key=lambda r: r[1])[:12]:
        print(f"  {w:+.4f}  {nm:26s} [{c}] {st}")
    print("\n--- the 8 BEST cards being splashed for ---")
    for nm, w, st, c in sorted(splash_rows, key=lambda r: -r[1])[:8]:
        print(f"  {w:+.4f}  {nm:26s} [{c}] {st}")


if __name__ == "__main__":
    main()
