"""Did the BUILDER's opinion of these cards change in ONE generation?

`play_rates.tsv` is the wrong instrument for that question: it accumulates with a 0.9 geometric
decay, so a single generation is ~10% of what it reports and a real one-generation swing shows up
diluted by an order of magnitude. This reads ONE generation's corpora directly and reports the
undecayed drafted/played counts, so two generations can be compared like for like.

The drafted/played definition is lifted from tools/card_play_rates.stats_for_gen so the numbers mean
the same thing: a card is "drafted" if it is the chosen candidate of a draft row, and "played" if it
is in the LAST build row's deck prefix plus that row's own chosen card (the builder takes 40 deficit
decisions and the final one is not yet in its own prefix).

    .venv\\Scripts\\python.exe -m tools.gen_play_rate --gen-dir data/az/p5/g020 \\
        --compare data/az/p5/g019 --cards "Unholy Strength" "Mind Control"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.card_play_rates import FIT_EDGES, card_colours, pool_colour_share   # noqa: E402
from tools.draft_state import load_columns, load_universe          # noqa: E402


def rates_for_gen(gen_dir: Path, sets: list[str], universe: Path, matrix: Path,
                  min_sources: int = 4) -> dict[str, list[int]]:
    """name -> [drafted, played] summed over every set in this generation.

    The universe is read ONCE and indexed by set code: a corpus stores universe-LOCAL card indices
    (0..228 for M10), so the names must come from the same universe the corpus was collected
    against or every index silently resolves to a different card.
    """
    unis = load_universe(universe, matrix)
    out: dict[str, list[int]] = {}
    for st in sets:
        d_dir, b_dir = gen_dir / st / "d", gen_dir / st / "b"
        if not (d_dir.exists() and b_dir.exists()):
            continue
        names = unis[st].names
        d, b = load_columns(d_dir), load_columns(b_dir)
        # *** CONDITION ON COLOUR, OR THE NUMBER ANSWERS THE WRONG QUESTION. ***
        # A raw play rate pools the drafts where the card ended up off-colour, and a card the deck
        # cannot cast is not a judgement the builder made. On-colour and off-colour play rates differ
        # by a wide gap that is flat across card quality, so the pooled rate is mostly a readout of
        # how often a card gets taken speculatively. It is not a small correction: two cards can
        # look identical pooled and be inverted on-colour, which makes a real builder pathology
        # look resolved. Same fit definition as card_play_rates: the
        # min share over the card's colours (a gold card needs BOTH), "on colour" = the top two
        # fit bins.
        colours = card_colours(names)
        basic_row = {nm.lower(): i for i, nm in enumerate(names)}
        BASICS = (("plains", 0), ("island", 1), ("swamp", 2), ("mountain", 3), ("forest", 4))
        doff = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
        boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
        bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
        key_d = d["pod"].astype(np.int64) * 8 + d["seat"]
        key_b = b["pod"].astype(np.int64) * 8 + b["seat"]
        for k in np.unique(key_d):
            rd = np.flatnonzero(key_d == k)
            rb = np.flatnonzero(key_b == k)
            if not len(rb):
                continue
            last = rb[np.argmax(b["step"][rb])]
            n = int(b["deck_nnz"][last])
            deck_count = {int(c): int(q) for c, q in zip(b["deck_card"][boff[last]:boff[last] + n],
                                                        b["deck_count"][boff[last]:boff[last] + n]) if q > 0}
            deck = set(deck_count)
            deck.add(int(b["cand_card"][bcoff[last] + int(b["chosen"][last])]))
            # *** CASTABILITY IS DECIDED BY THE FINISHED DECK'S LANDS, NOT THE POOL AT PICK TIME. ***
            # card_play_rates' fit comes from pool_colour_share, whose own docstring says it is
            # "BEFORE this pick: the state the decision saw" -- a PROSPECTIVE measure of what the
            # drafter knew, which is the right input for a DRAFT decision and the wrong one for
            # judging the BUILDER. The bias is worst for the best cards, because they are taken
            # earliest, when the pool is smallest and its share least meaningful: a seat that opens
            # on two black cards and takes Doom Blade third reads as 100% "on colour" and then
            # finishes R/G. A card whose drafting did not change can then show a falling "on-colour"
            # play rate that is entirely an artifact: the decks that "cut" it cannot cast it.
            # The deck's own basics say what it can cast. That is the question the builder answered.
            # A SPLASH IS NOT A COMMITMENT. Counting any single basic as "can cast this colour"
            # underrates good cards, because a W/G deck with two Swamps is castable on paper
            # and benching black removal there is still correct. Require `min_sources` basics of
            # each of the card's colours, so the deck is actually IN that colour.
            deck_colours = np.zeros(5, dtype=bool)
            for bname, ci in BASICS:
                bi = basic_row.get(bname)
                if bi is not None:
                    deck_colours[ci] = deck_count.get(bi, 0) >= min_sources
            seen: set[int] = set()
            for r in rd:
                i = int(d["cand_card"][doff[r] + int(d["chosen"][r])])
                if i in seen:            # one row per (seat, card), like the pooled version
                    continue
                seen.add(i)
                cc = colours[i]
                # Colourless cards go in any deck, so they are always castable. Skipping them
                # would score Ornithopter and Platinum Angel at zero.
                if cc.any() and not bool((cc & ~deck_colours).sum() == 0):
                    continue             # the deck cannot cast it: not the builder's mistake
                e = out.setdefault(names[i], [0, 0])
                e[0] += 1
                e[1] += int(i in deck)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--compare", type=Path, default=None, help="an earlier generation's dir")
    ap.add_argument("--sets", nargs="+", default=["M10", "M11", "M12", "M13", "M14", "M15"])
    ap.add_argument("--cards", nargs="+", default=[])
    ap.add_argument("--top", type=int, default=0, help="also print the N biggest movers")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--min-sources", type=int, default=4,
                    help="basics of a colour the deck must run before it counts as IN that colour")
    a = ap.parse_args()

    cur = rates_for_gen(a.gen_dir, a.sets, a.universe, a.matrix, a.min_sources)
    old = rates_for_gen(a.compare, a.sets, a.universe, a.matrix, a.min_sources) if a.compare else {}
    if not cur:
        raise SystemExit(f"no corpora under {a.gen_dir} for sets {a.sets}")

    def pct(t: list[int] | None) -> float | None:
        return None if not t or t[0] == 0 else 100.0 * t[1] / t[0]

    # A one-generation rate on a handful of draftings is mostly noise, so print the DENOMINATOR
    # next to every rate. Binomial SE on n draftings; a swing inside ~2 SE is not a change.
    def se(t: list[int] | None) -> float | None:
        if not t or t[0] == 0:
            return None
        p = t[1] / t[0]
        return 100.0 * (p * (1 - p) / t[0]) ** 0.5

    rows = a.cards or sorted(cur, key=lambda n: -cur[n][0])[:a.top or 20]
    w = max((len(n) for n in rows), default=12)
    print(f"{'card':<{w}}  {'now':>18}  {'before':>18}   delta")
    for nm in rows:
        c, o = cur.get(nm), old.get(nm)
        pc, po = pct(c), pct(o)
        sc, so = se(c), se(o)
        cs = f"{pc:5.1f}% +-{sc:4.1f} n={c[0]:<4}" if pc is not None else f"{'--':>18}"
        os_ = f"{po:5.1f}% +-{so:4.1f} n={o[0]:<4}" if po is not None else f"{'--':>18}"
        if pc is not None and po is not None:
            z = (pc - po) / ((sc ** 2 + so ** 2) ** 0.5 or 1.0)
            dl = f"{pc - po:+6.1f}pp  z {z:+5.2f}"
        else:
            dl = ""
        print(f"{nm:<{w}}  {cs}  {os_}   {dl}", flush=True)

    if a.top and not a.cards:
        return
    if a.top and old:
        movers = [(nm, pct(cur[nm]) - pct(old[nm]), cur[nm][0])
                  for nm in cur if nm in old and cur[nm][0] >= 20 and old[nm][0] >= 20]
        movers.sort(key=lambda t: -abs(t[1]))
        print(f"\nbiggest movers (>=20 draftings both generations):", flush=True)
        for nm, dl, n in movers[:a.top]:
            print(f"  {nm:<28}{dl:+6.1f}pp   n={n}", flush=True)


if __name__ == "__main__":
    main()
