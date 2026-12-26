"""What is a card worth each time it is CAST, without the when-cast selection of win-when-cast? Per card: its served
win-when-drawn divided by its cast rate (the share of games that drew it in which it was cast), from
our own games' draw logs.

Why not win-when-cast: removal and sweepers are cast when behind, so the games they are cast in are worse games and
their wwc runs negative while their wwd is positive. wwd credits every draw, so it carries no when-cast selection;
dividing by the cast rate takes out the castability discount wwd holds (a drawn card never cast is taken to have
contributed nothing), so the goldfish that casts the card in a candidate deck applies castability once, for that deck.
*** NO FLOOR. *** wwd is measured against the deck's own average, so the value is relative to the average card cast and
a negative one is an honest "worse than the average card". Floored at 0, a below-average card would score as an
average one.

Also each card's mean MANA PAID per cast, from the draw logs' "name@turn:paid" cast entries (logs written before the
paid mana was recorded give none): a cost reducer (Tolarian Terror) costs the builder's goldfish what our games paid,
not its printed cost (NetBuilder.jointDeck).

The cast rate is shrunk toward the pooled rate of the card's mana value (--prior-strength pseudo-games), so a card
drawn a few times does not get a rate of 0 or 1. Builds on card_play_rates.scan_wwd (both columns: drawn, cast).

    .venv/Scripts/python.exe -m tools.cast_value --wwd data/az/fdnloop/wwd.tsv \\
        --gen data/az/fdnloop/g015 --gen data/az/fdnloop/g016 --out data/az/fdnloop/cast_value.tsv

Writes --out (card, value, wwd, drawn, cast, rate, paid -- blank without a recorded cast; header first, flushed per
line) and <out>.json (settings, counts).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import scan_wwd  # noqa: E402
from tools.cluster_archetypes import COST_FIELD  # noqa: E402


def mana_value(segment: str) -> int:
    f = [x.strip() for x in segment.split("|")]
    cost = f[0] if f and COST_FIELD.match(f[0]) else ""
    return sum(int(x) if x.isdigit() else (0 if x == "X" else 1) for x in re.findall(r"\{([^}]*)\}", cost))


def cast_rates(gens: list[Path]) -> tuple[dict[str, float], dict[str, float]]:
    """Per card: games that drew it, games that cast it, over every generation's draw logs."""
    drawn: dict[str, float] = {}
    cast: dict[str, float] = {}
    for g in gens:
        for out, col in ((drawn, "drawn"), (cast, "cast")):
            for k, (n, _s) in scan_wwd(g, col).items():
                out[k] = out.get(k, 0.0) + n
    return drawn, cast


def paid_mana(gens: list[Path]) -> dict[str, list[float]]:
    """Per card: [casts with a recorded payment, mana paid summed], from every generation's draw logs."""
    import csv
    out: dict[str, list[float]] = {}
    for g in gens:
        for log in sorted(g.glob("s*/draw_log.tsv")):
            with log.open(encoding="utf-8", errors="replace") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    for x in (r.get("cast") or "").split("|"):
                        nm, _, rest = x.rpartition("@")
                        if nm and ":" in rest:
                            e = out.setdefault(nm, [0.0, 0.0])
                            e[0] += 1
                            e[1] += float(rest.split(":", 1)[1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wwd", type=Path, required=True, help="the served value table: card TAB wwd")
    ap.add_argument("--gen", type=Path, action="append", required=True,
                    help="a generation directory whose s*/draw_log.tsv the cast rates come from; repeatable")
    ap.add_argument("--prior-strength", type=float, default=25.0,
                    help="pseudo-games of the pooled cast rate of the card's mana value each card's rate is shrunk toward")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print("cast_value: " + json.dumps({k: str(v) for k, v in vars(a).items()}), flush=True)

    wwd: dict[str, float] = {}
    for line in a.wwd.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) >= 2:
            try:
                wwd[f[0]] = float(f[1])
            except ValueError:
                pass                                    # a header line
    cat = {e["name"]: e.get("segment", "") for e in json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))
           if isinstance(e, dict) and e.get("name")}
    drawn, cast = cast_rates(a.gen)
    paid = paid_mana(a.gen)
    mv = {k: mana_value(cat.get(k, "")) for k in drawn}
    pooled: dict[int, list[float]] = {}
    for k, n in drawn.items():
        p = pooled.setdefault(mv[k], [0.0, 0.0])
        p[0] += cast.get(k, 0.0)
        p[1] += n
    pool_rate = {m: c / n for m, (c, n) in pooled.items() if n > 0}
    all_rate = sum(c for c, _ in pooled.values()) / max(1.0, sum(n for _, n in pooled.values()))
    print("pooled cast rate by mana value: " + ", ".join("mv %d %.2f" % (m, r) for m, r in sorted(pool_rate.items())),
          flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    written = no_draws = 0
    with a.out.open("w", encoding="utf-8") as f:
        f.write("card\tvalue\twwd\tdrawn\tcast\trate\tpaid\n")
        f.flush()
        for k in sorted(wwd):
            n, c = drawn.get(k, 0.0), cast.get(k, 0.0)
            r0 = pool_rate.get(mv.get(k, mana_value(cat.get(k, ""))), all_rate)
            rate = (c + a.prior_strength * r0) / (n + a.prior_strength)
            no_draws += n == 0
            v = wwd[k] / rate if rate > 0 else 0.0
            pd = paid.get(k)
            f.write("%s\t%.6f\t%.6f\t%d\t%d\t%.4f\t%s\n" % (k, v, wwd[k], n, c, rate,
                                                       "%.3f" % (pd[1] / pd[0]) if pd and pd[0] > 0 else ""))
            f.flush()
            written += 1
    summary = {"cards": written, "no_draws": no_draws, "pooled_rate_by_mv": pool_rate,
               "cards_with_paid_mana": sum(1 for v_ in paid.values() if v_[0] > 0), "settings": vars(a)}
    Path(str(a.out) + ".json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("cast_value: %d cards written (%d never drawn in these generations: the pooled rate of their mana value)"
          % (written, no_draws), flush=True)


if __name__ == "__main__":
    main()
