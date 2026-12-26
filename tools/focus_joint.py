"""What is each focus card worth once the other cards of the decks it was measured in are accounted for?

Builds on: tools/card_values (draw_contrast_rows and the ridge fit: each deck's "won when drawn minus won when not
drawn" contrast for a card, centred on the deck's other cards with the same copy count, is an observation of the card's
value minus their mean value; every card is fitted jointly) and tools/focus_wwd (the focus decklist's focus.tsv, decks/
and draw log; drawn_names for the drawn field).

Why: focus_wwd's win-when-drawn is relative to the card's OWN deck: not drawing it means drawing that deck's other cards
instead, so a card swapped into a deck of strong cards reads low and the same card in a weaker natural deck reads high.
The joint fit places every card on one scale: a deck's other cards carry their own fitted values, learned from every
deck they appear in (focus and field decks alike).

The check printed per focus card: its value rebuilt from its NATURAL decks alone and from its SWAPPED-IN decks alone
(each deck's contrast plus the fitted values of that deck's other cards in the contrast's group), beside the same split
of the DECK-RELATIVE contrasts ("raw": the contrast centred on its deck's other cards, what win-when-drawn measures).
Where the adjustment works, the two adjusted estimates agree where the deck-relative ones did not.

Values are in contrast units (won when drawn minus won when not drawn), centred on the mean card; win-when-drawn is a
smaller quantity (drawn games minus the deck's average), so compare rankings and gaps, not levels. Lands are left out.
Output: one line per focus card, flushed, to stdout and --out (TSV, header first).

    .venv/Scripts/python.exe -m tools.focus_joint --dir data/az/limited/wwd11_veto
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import card_values as cv   # noqa: E402
from tools.card_play_rates import drawn_names   # noqa: E402

IDENT = "limited"


def dck_counts(p: Path) -> Counter:
    """A .dck's main deck: name -> copies (a |SET suffix dropped)."""
    out, main = Counter(), False
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("["):
            main = s.lower() == "[main]"
            continue
        m = re.match(r"^(\d+)\s+(.+)$", s)
        if main and m:
            out[m.group(2).split("|")[0].strip()] += int(m.group(1))
    return out


def land_names() -> set[str]:
    out = set()
    for e in json.load(open(ROOT / "data/catalog.json", encoding="utf-8")):
        seg = e.get("segment", "") if isinstance(e, dict) else ""
        parts = seg.split(" | ")
        if len(parts) > 1 and "Land" in parts[1]:
            out.add(e["name"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="the focus decklist's directory (focus.tsv, decks/)")
    ap.add_argument("--draw-log", type=Path, default=None, help="default <dir>/draw_log.tsv")
    ap.add_argument("--min-games", type=int, default=20, help="a deck with fewer rows gives no contrasts")
    ap.add_argument("--samples", type=int, default=400, help="joint posterior draws for the centred values")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    log = a.draw_log or a.dir / "draw_log.tsv"

    focus = defaultdict(dict)                        # card -> deck stem -> kind
    with (a.dir / "focus.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            focus[r["card"]][r["deck"]] = r["kind"]
    decks = {p.stem: dck_counts(p) for p in (a.dir / "decks").glob("*.dck")}
    lands = land_names()
    games = []
    with log.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d = r.get("deck")
            if d not in decks or r.get("won") not in ("0", "1"):
                continue
            names, _ = drawn_names(r.get("drawn", ""), set(decks[d]))
            games.append({"deck": d, "won": int(r["won"]), "drawn": names, "age": 0})
    cv.log(f"{log}: {len(games):,} rows, {len({g['deck'] for g in games}):,} decks")

    rows = cv.draw_contrast_rows(games, decks, lands, a.min_games)
    obs = [cv.Obs(IDENT, terms, y, var, age, "draw") for _, age, terms, y, var in rows]
    cv.log(f"{len(obs):,} contrasts; fitting every card jointly")
    t = cv.fit(obs, {IDENT: IDENT})
    cen = t.centred(samples=a.samples)
    val = {c: m for (i, c), (m, v) in cen.items()}
    sd = {c: math.sqrt(v) for (i, c), (m, v) in cen.items()}
    cv.log(f"fit: {len(val):,} cards; prior widths {t.info['tau_global']:.4f} / {t.info['tau_colour']:.4f} / "
           f"{t.info['tau_identity']:.4f}")

    # per (deck, card): the raw contrast and the value it implies once the deck's other cards' fitted values are added
    # back. A contrast y = v(c) - mean over its group (c included) of v, so v(c) = (y + mean of the others' v (k-1)/k)
    # / (1 - 1/k) with the others' fitted values; its variance is the contrast's scaled the same way.
    by_card = defaultdict(list)                      # card -> (deck, raw contrast, its var, adjusted, adjusted var)
    for d, _, terms, y, var in rows:
        cards = [c for c in terms if c != cv.DEAD]
        k = len(cards)
        own = max(terms, key=lambda c: terms[c])     # the card whose contrast this is (its weight 1 - 1/k)
        others = [c for c in cards if c != own]
        adj = (y + sum(val.get(c, 0.0) for c in others) / k) / (1.0 - 1.0 / k)
        raw = y + 0.0
        by_card[own].append((d, raw, var, adj, var / (1.0 - 1.0 / k) ** 2))

    def pooled(xs, which):
        """Precision-weighted mean and its se of the contrasts' raw (1) or adjusted (3) values."""
        if not xs:
            return float("nan"), float("nan")
        w = np.array([1.0 / x[2 if which == 1 else 4] for x in xs])
        v = np.array([x[which] for x in xs])
        return float((w * v).sum() / w.sum()), float(1.0 / math.sqrt(w.sum()))

    head = ("card\tdecks\tjoint\tsd\traw_natural\traw_natural_se\traw_swap\traw_swap_se\tadj_natural\tadj_natural_se"
            "\tadj_swap\tadj_swap_se")
    print(head, flush=True)
    fo = a.out.open("w", encoding="utf-8") if a.out else None
    if fo:
        fo.write(head + "\n")
        fo.flush()
    for card in sorted(focus, key=lambda c: -val.get(c, -9)):
        kinds = focus[card]
        xs = [x for x in by_card.get(card, []) if x[0] in kinds]
        nat = [x for x in xs if kinds[x[0]] == "natural"]
        swp = [x for x in xs if kinds[x[0]] == "swap"]
        rn, rns = pooled(nat, 1)
        rs, rss = pooled(swp, 1)
        an, ans = pooled(nat, 3)
        as_, ass = pooled(swp, 3)
        line = (f"{card}\t{len(xs)}\t{val.get(card, float('nan')):+.4f}\t{sd.get(card, float('nan')):.4f}\t"
                f"{rn:+.4f}\t{rns:.4f}\t{rs:+.4f}\t{rss:.4f}\t{an:+.4f}\t{ans:.4f}\t{as_:+.4f}\t{ass:.4f}")
        print(line, flush=True)
        if fo:
            fo.write(line + "\n")
            fo.flush()
    if fo:
        fo.close()


if __name__ == "__main__":
    main()
