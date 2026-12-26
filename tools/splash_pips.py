"""Does the builder splash COLOUR-INTENSIVE cards less than single-pip ones?

A human limited player splashes {1}{B} Doom Blade off four Swamps and does NOT splash {3}{U}{U}
Mind Control off four Islands -- the double pip needs the colour as a main colour, not a splash.
If our builder is colour-blind about intensity it will splash both at the same rate; if it has
learned castability the rate must FALL as pips rise.

The unit here is a (deck, card, required colour) triple, not a card: a card requiring WW and B is
two rows, because the question "how many sources does this deck run for this requirement" is asked
per colour. For each row we record

    pips    : how many pips of that colour the card's mana cost demands
    sources : how many basics of that colour the finished deck runs

and call the row SPLASHED when 1 <= sources < MAIN_SOURCES (the same definition as
tools/splash_rate.py, so the two are comparable). Reported as splash rate by pip count, which is
the internal control -- a colour-blind builder gives the same rate at every pip count.

Cards whose requirement has ZERO sources are counted separately as UNCASTABLE: those are not a
splash decision, they are a mana-base failure, and mixing them in flatters the splash rate.

    .venv\\Scripts\\python.exe -m tools.splash_pips --work data/az/p5r --gens g007 g008
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe, load_columns          # noqa: E402

MAIN_SOURCES = 5
SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
BASICS = (("plains", 0), ("island", 1), ("swamp", 2), ("mountain", 3), ("forest", 4))
CNAME = "WUBRG"


COST_FIELD = re.compile(r"^(\{[^}]*\})+$")


def card_pips(names) -> np.ndarray:
    """(n_cards, 5) PIP COUNT per colour from data/catalog.json -- not just an indicator.

    Generic and {X} are stripped, so {3}{U}{U} is 2 blue pips and {X}{R} is 1 red. Hybrid is left
    as written (M10-M15 carry almost none), so {W/U} reads as one pip of each, which is the
    conservative direction: it over-states the requirement rather than hiding it.

    *** A CARD WITH NO MANA COST HAS NO COLOUR REQUIREMENT, and saying so is the whole guard. ***
    `segment` is pipe-delimited cost|type|text|P/T, but a card with no cost has NO cost field and
    NO leading pipe -- a basic land's whole segment is `Basic Land - Plains`, so `split("|")[0]`
    hands back the type line and the B of "Basic" reads as a black pip. That puts one phantom black
    requirement in every deck that does not run Swamps (filling the "uncastable" column) and counts
    the rest as castable black spells. So field 0 is accepted as a
    cost ONLY if it is a run of {...} tokens; anything else -- every land, basic or not -- is
    colourless. Same defect lives in card_play_rates.card_colours, which callers work around by
    excluding the five basics by name; this catches it at the source instead.
    """
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
    seg = {c["name"]: c.get("segment", "") for c in cat if isinstance(c, dict) and c.get("name")}
    out = np.zeros((len(names), 5), dtype=np.int16)
    for i, nm in enumerate(names):
        field = seg.get(nm, "").split("|")[0].strip()
        if not COST_FIELD.match(field):
            continue                                   # no mana cost: a land, or not in the catalog
        cost = re.sub(r"\{(\d+|X)\}", "", field)
        for j, ch in enumerate("WUBRG"):
            out[i, j] = cost.count(ch)
    return out


def rows_for_gen(gen: Path, unis) -> list[tuple]:
    """(pips, sources, card name, colour, set) per (deck, card, required colour)."""
    rows = []
    for st in SETS:
        b_dir = next((p for p in (gen / st / "b", gen / st / "s0" / "b")
                      if p.exists() and any(p.glob("*.npy"))), None)
        if b_dir is None:
            continue
        names = unis[st].names
        pips = card_pips(names)
        basic_row = {nm.lower(): i for i, nm in enumerate(names)}
        b = load_columns(b_dir)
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

            for i in deck:
                for c in range(5):
                    if pips[i, c] > 0:
                        rows.append((int(pips[i, c]), int(src[c]), names[i], CNAME[c], st))
    return rows


def report(gen_name: str, rows: list[tuple]) -> None:
    pips = np.array([r[0] for r in rows])
    srcs = np.array([r[1] for r in rows])
    uncast = srcs == 0
    splash = (srcs >= 1) & (srcs < MAIN_SOURCES)

    print(f"\n=== {gen_name}   {len(rows):,} (deck, card, colour) requirements ===")
    print(f"{'pips':>5s} {'n':>8s} {'splash%':>9s} {'uncast%':>9s} {'mean src':>9s} "
          f"{'median src':>11s}")
    for p in sorted(set(pips.tolist())):
        m = pips == p
        if m.sum() < 30:
            continue
        print(f"{p:5d} {m.sum():8,d} {splash[m].mean()*100:8.1f}% {uncast[m].mean()*100:8.1f}% "
              f"{srcs[m].mean():9.2f} {np.median(srcs[m]):11.1f}")
    one, heavy = pips == 1, pips >= 2
    d = splash[one].mean() - splash[heavy].mean()
    se = (splash[one].var() / one.sum() + splash[heavy].var() / heavy.sum()) ** 0.5
    print(f"  1-pip minus 2+-pip splash rate: {d*100:+.1f}pp   z {d/se:+.1f}"
          f"   (positive = the builder IS discriminating)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--gens", nargs="*", default=None)
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--worst", type=int, default=12, help="heaviest splashes to list")
    a = ap.parse_args()

    unis = load_universe(a.universe, a.matrix)
    gens = ([a.work / g for g in a.gens] if a.gens else
            sorted(p for p in a.work.glob("g[0-9][0-9][0-9]") if p.is_dir()))
    last_rows = []
    for g in gens:
        rows = rows_for_gen(g, unis)
        if not rows:
            continue
        report(g.name, rows)
        last_rows = rows

    if last_rows:
        print(f"\n--- heaviest requirements still being splashed ({gens[-1].name}) ---")
        bad = [r for r in last_rows if r[0] >= 2 and 1 <= r[1] < MAIN_SOURCES]
        cnt: dict[tuple, int] = {}
        for p, s, nm, c, st in bad:
            cnt[(nm, c, p, st)] = cnt.get((nm, c, p, st), 0) + 1
        for (nm, c, p, st), k in sorted(cnt.items(), key=lambda kv: -kv[1])[:a.worst]:
            print(f"  {k:5d}x  {nm:28s} {p} {c} pips   {st}")


if __name__ == "__main__":
    main()
