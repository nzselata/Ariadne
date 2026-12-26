"""How does a paired eval against Forge break down by deck? Per deck, the pairs it played in and who won them.

rnad_loop.evaluate plays each deal twice -- leg a with the net in seat 0, leg b with Forge in seat 0 -- and reports
one pooled paired score. With a constructed deck list the question is per deck: which decks does our pilot play
better than Forge, and which worse. Game gi plays ordered pairing (offset + gi) % n of the deck list (SelfPlay's
round robin: every (i, j) with i != j, i outer, j inner; seat 0 = deck i, on the play).

Per deck it reports, over the deals it appeared in:
  * pair score: the mean of +1 (net won both legs) / 0 (split or a drawn leg) / -1 (Forge won both);
  * net piloting it vs Forge piloting it: the net's win rate with this deck against Forge on the other deck, and
    Forge's win rate with this deck against the net on the other deck -- the same deals, so their difference is
    the piloting gap on this deck, with the deal's luck shared.
Only deals both legs decided count, as in the pooled score. Prints, and writes <out> as TSV.

    .venv\\Scripts\\python.exe -m tools.eval_by_deck --tag frf_zeroshot_eval101 \\
        --decks data/constructed/std_frf_2015/rep_decks.txt --out logs/frf_zeroshot_by_deck.tsv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.pair_score import DRAW, pair_score  # noqa: E402
from tools.rnad_loop import winners  # noqa: E402


def deck_name(path: str) -> str:
    p = Path(path)
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("Name="):
                return line[5:]
    except OSError:
        pass
    return p.stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the eval's log tag: logs/<tag>_a.log and logs/<tag>_b.log")
    ap.add_argument("--decks", type=Path, required=True, help="the deck list file the eval played")
    ap.add_argument("--pair-offset", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    decks = [l.strip() for l in a.decks.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(decks)
    pairings = [(i, j) for i in range(n) for j in range(n) if i != j]
    wa, wb = winners(a.tag + "_a"), winners(a.tag + "_b")
    both = sorted(set(wa) & set(wb))
    stats = {d: dict(deals=0, score=0.0, net_n=0, net_w=0.0, forge_n=0, forge_w=0.0) for d in range(n)}
    for gi in both:
        i, j = pairings[(a.pair_offset + gi) % len(pairings)]
        s = pair_score(wa[gi], wb[gi])
        for d in (i, j):
            stats[d]["deals"] += 1
            stats[d]["score"] += s
        # leg a: net in seat 0 with deck i, Forge with deck j; leg b: Forge with deck i, net with deck j
        win = lambda w, seat: 0.5 if w == DRAW else float(w == seat)
        stats[i]["net_n"] += 1
        stats[i]["net_w"] += win(wa[gi], 0)
        stats[j]["forge_n"] += 1
        stats[j]["forge_w"] += win(wa[gi], 1)
        stats[i]["forge_n"] += 1
        stats[i]["forge_w"] += win(wb[gi], 0)
        stats[j]["net_n"] += 1
        stats[j]["net_w"] += win(wb[gi], 1)
    rows = []
    for d in range(n):
        st = stats[d]
        nw = st["net_w"] / max(st["net_n"], 1)
        fw = st["forge_w"] / max(st["forge_n"], 1)
        rows.append((st["score"] / max(st["deals"], 1), deck_name(decks[d]), st["deals"], nw, fw))
    print(f"{len(both)} deals decided in both legs; pooled paired score "
          f"{sum(pair_score(wa[g], wb[g]) for g in both) / max(len(both), 1):+.4f}")
    print(f"{'pair':>7} {'deals':>5} {'net pilots':>10} {'Forge pilots':>12}  deck")
    for sc, name, k, nw, fw in sorted(rows, reverse=True):
        print(f"{sc:+7.3f} {k:5d} {nw:10.3f} {fw:12.3f}  {name[:90]}")
    if a.out:
        with a.out.open("w", encoding="utf-8") as f:
            f.write("deck\tdeals\tpair_score\tnet_pilot_win\tforge_pilot_win\n")
            for sc, name, k, nw, fw in rows:
                f.write(f"{name}\t{k}\t{sc:.4f}\t{nw:.4f}\t{fw:.4f}\n")


if __name__ == "__main__":
    sys.exit(main())
