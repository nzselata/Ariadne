"""What deck library does the Java encoder's opponent estimate (-Daz.oppview=estimate) draw on?

Writes our own pods' maindecks, per set, as the prior the estimate conditions on (tools/opp_deck_estimate.py measures
it): each set's card list with each card's colours, then one line per deck -- its two main colours and its non-zero
counts. Java (OppEstimate) loads it once. The estimate's parameters travel in the header, so the file alone says how
it is to be read.

    .venv\\Scripts\\python.exe -m tools.export_opp_prior --gens 49,50,51 --out data/az/opp_prior.tsv
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.opp_deck_estimate import COLOURS, SETS, Prior    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--gens", default="49,50,51")
    ap.add_argument("--store", type=Path, default=None,
                    help="read each generation's decks from <store>/g<NNN>/ instead of <work>/g<NNN>/s0/dump")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/az/opp_prior.tsv")
    ap.add_argument("--sets", default=",".join(SETS),
                    help="the generations' set codes in DraftPlay's pod order (pod i plays set i %% n)")
    a = ap.parse_args()
    prior = Prior(a.work, [int(g) for g in a.gens.split(",")], store=a.store,
                  sets=[s.strip() for s in a.sets.split(",") if s.strip()])
    from tools.deck_health import Cards
    cards = Cards(a.catalog)
    cards.ensure(n for s in prior.sets for n in prior.cards[s])

    def colours(n: str) -> str:
        e = cards.d.get(n)
        return "".join(c for c in COLOURS if e and not e["land"] and e["pips"].get(c, 0) > 0)

    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# opp_prior gens {a.gens} alpha {a.alpha} temp {a.temp} mix {a.mix}\n")
        f.write(f"params\t{a.alpha}\t{a.temp}\t{a.mix}\n")
        for s in prior.sets:
            names, C = prior.cards[s], prior.C[s]
            f.write(f"set\t{s}\t{len(names)}\t{C.shape[0]}\n")
            for n in names:
                f.write(f"card\t{n}\t{colours(n)}\n")
            for row in C:
                pips = Counter()
                for j in row.nonzero()[0]:
                    for c in colours(names[j]):
                        pips[c] += row[j]
                top2 = "".join(sorted(c for c, _ in pips.most_common(2)))
                f.write("deck\t" + top2 + "\t" + " ".join(f"{j}:{int(row[j])}" for j in row.nonzero()[0]) + "\n")
    tmp.replace(a.out)
    print(f"wrote {a.out}: {prior.n} decks per set", flush=True)


if __name__ == "__main__":
    main()
