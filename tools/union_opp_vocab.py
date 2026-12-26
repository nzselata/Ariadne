"""What is the opponent vocabulary of several formats together? Their cards in one list, every recorded deck re-indexed.

The counted estimator counts hand retention per card of one vocabulary (opp_pool_estimator counted); a pilot playing
several formats with one shared retention fit counts on the union of their vocabularies, then serves each format's
field on it (export-field --neighbour-retention: every card of the format is a card of the union, so each keeps its own
counted row). Written in the format the estimator reads: a comment line, `card\t<lower>\t<name>` rows, then
`deck\t<label>\t<index>:<copies> ...` rows indexing the union's card rows.

    python -m tools.union_opp_vocab --vocabs data/constructed/std_*/opp_vocab_legal.tsv --out <union.tsv>
"""
import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vocabs", type=Path, nargs="+", required=True, help="each format's opp_vocab_legal.tsv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cards: list[tuple[str, str]] = []
    row: dict[str, int] = {}
    decks: list[str] = []
    for v in a.vocabs:
        lines = v.read_text(encoding="utf-8").splitlines()
        local = []
        for l in lines:
            if l.startswith("card\t"):
                f = l.split("\t")
                if f[1] not in row:
                    row[f[1]] = len(cards)
                    cards.append((f[1], f[2] if len(f) > 2 else f[1]))
                local.append(row[f[1]])
        n = 0
        for l in lines:
            if l.startswith("deck\t"):
                f = l.split("\t")
                kv = " ".join(f"{local[int(i)]}:{c}" for i, c in (x.split(":") for x in f[2].split()))
                decks.append(f"deck\t{v.parent.name}/{f[1]}\t{kv}")
                n += 1
        print(f"{v}: {len(local)} cards, {n} decks; union now {len(cards)} cards", flush=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        out.write("# vocabulary: the union of " + ", ".join(str(v) for v in a.vocabs) + "\n")
        for low, name in cards:
            out.write(f"card\t{low}\t{name}\n")
        for d in decks:
            out.write(d + "\n")
    print(f"{a.out}: {len(cards)} cards, {len(decks)} decks", flush=True)


if __name__ == "__main__":
    main()
