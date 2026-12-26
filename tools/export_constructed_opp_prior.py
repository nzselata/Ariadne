"""What does the opponent estimate draw on in a constructed format? Write the format's recorded decks as its prior.

The Java estimate (OppEstimate, -Daz.oppview=estimate) conditions on a prior file of decks, one section per "set",
and picks the section that shares the most non-basic cards with OUR deck. Limited writes one section per set from our
own pods (tools/export_opp_prior.py). A constructed format is one section: every legal main deck in its merged record
(tools/merge_constructed_decks.py), in the same encoding -- the card list with each card's colours, then one line per
deck with its two main colours and its non-zero counts. Pass the file with -Daz.oppprior.

*** THE RECORD IS THE METAGAME, WHICH IS PUBLIC. *** A real player knows the format's lists; what the estimate must
not read is the opponent's registered 75. If an opponent's exact list is in the record, the likelihood finds it from
what they reveal, as a player who recognised the list would.

    .venv\\Scripts\\python.exe -m tools.export_constructed_opp_prior --root data/constructed/std_frf_2015 \\
        --section STD_FRF --out data/constructed/std_frf_2015/opp_prior.tsv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.opp_deck_estimate import COLOURS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="holds decks.tsv and dck/ from merge_constructed_decks")
    ap.add_argument("--decks-file", type=Path, default=None,
                    help="instead of --root: a list of .dck paths, one per line (a league's decks). A cold run's estimate "
                         "must draw on the decks the run itself built, never on a format's recorded lists")
    ap.add_argument("--section", required=True, help="the section's name (it plays the role of a set)")
    ap.add_argument("--exclude", type=Path, default=None,
                    help="a file of deck ids to leave out (e.g. decks held out of the opponent's knowledge)")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if (a.root is None) == (a.decks_file is None):
        raise SystemExit("pass exactly one of --root and --decks-file")
    if a.root is not None:
        skip = set(a.exclude.read_text().split()) if a.exclude else set()
        rows = [r for r in csv.DictReader((a.root / "decks.tsv").open(encoding="utf-8"), delimiter="\t")
                if not r["illegal"] and r["id"] not in skip]
        paths = [a.root / "dck" / f"{r['id']}.dck" for r in rows]
    else:
        paths = [Path(l.strip()) for l in a.decks_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    decks = []
    for dp in paths:
        main, part = Counter(), None
        for line in dp.read_text(encoding="utf-8").splitlines():
            if line.startswith("["):
                part = line.strip("[]")
                continue
            m = re.match(r"(\d+)\s+(.+)$", line)
            if m and part == "Main":
                main[m.group(2).lower()] += int(m.group(1))
        decks.append(main)
    names = sorted({n for d in decks for n in d})
    col = {n: i for i, n in enumerate(names)}
    from tools.deck_health import Cards
    cards = Cards(a.catalog)
    cards.ensure(names)

    def colours(n: str) -> str:
        e = cards.d.get(n)
        return "".join(c for c in COLOURS if e and not e["land"] and e["pips"].get(c, 0) > 0)

    missing = [n for n in names if n not in cards.d]
    if missing:
        raise SystemExit(f"{len(missing)} cards unknown to the catalog, e.g. {missing[:5]}")
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# constructed opp_prior {a.root or a.decks_file} section {a.section} alpha {a.alpha} temp {a.temp} mix {a.mix}\n")
        f.write(f"params\t{a.alpha}\t{a.temp}\t{a.mix}\n")
        f.write(f"set\t{a.section}\t{len(names)}\t{len(decks)}\n")
        for n in names:
            f.write(f"card\t{n}\t{colours(n)}\n")
        for d in decks:
            pips = Counter()
            for n, q in d.items():
                for c in colours(n):
                    pips[c] += q
            top2 = "".join(sorted(c for c, _ in pips.most_common(2)))
            f.write("deck\t" + top2 + "\t" + " ".join(f"{col[n]}:{q}" for n, q in sorted(d.items(), key=lambda kv: col[kv[0]]))
                    + "\n")
    tmp.replace(a.out)
    print(f"wrote {a.out}: section {a.section}, {len(names)} cards, {len(decks)} decks", flush=True)


if __name__ == "__main__":
    main()
