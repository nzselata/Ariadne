"""Which cards does the drafter take at the wrong time for what they are worth? A peer-relative scan.

*** THE FITTED LINE IS NOT GOOD ENOUGH, AND THAT MATTERS. *** Regressing mean pick on wwd gives only
a moderate correlation, and reading residuals off that line flags premium removal such as Doom Blade
as taken "early" -- which is wrong, because removal is structurally under-measured by win-when-drawn (part of
its value is what it DENIES the opponent, which never appears in our own draw log). The same is
true in reverse for engines: a looter's value lands on the cards it finds, not on the games where
it was drawn.

So compare each card to its OWN PEERS instead: the k cards nearest it in wwd. If the measurement
under-rates a whole class, the peers are under-rated the same way and the comparison cancels it.
What survives is a card the drafter treats differently from other cards it values identically --
which is the actual question.

    gap = own mean pick - peer mean pick        negative = taken EARLIER than its value justifies

Read the gap as a statement about the POLICY, not about the card: wwd is usage-conditional (a card
reads much worse while it is being splashed than once it is not), so a card can move here because
how we play it changed.

*** A GAP IS NOT AN ERROR, AND THE BIGGEST ONES CAN BE CORRECT BEHAVIOUR. ***
wwd is a per-card AVERAGE; a pick is a MARGINAL decision. You cannot play four five-drops, so the
fourth is worth far less than its wwd, and a drafter that takes it late is drafting correctly. The
mechanism: the builder plays expensive cards less often at equal wwd, `card_play_rates` records
that as a low play rate for the CARD, and `play_rates.tsv` feeds the drafter's loss (--play-weight).
Play rate can then predict pick position better than card value does.

So this tool finds cards the drafter treats differently from same-value peers, which is a superset
of errors and mostly contains replacement-value effects. A large late gap on a big creature can
survive controls for cost, colour, text density, deckmate strength and game length -- because none
of those is the axis; it is simply the most replaceable member of a class the builder is already
capping. Do not open a defect investigation off a row here without first asking how many cards of
that role the deck already wants.

    .venv\\Scripts\\python.exe -m tools.pick_vs_value --gen g013 --top 15
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys                                                            # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe, load_columns           # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]


def read_tsv(p: Path) -> dict[str, float]:
    out = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        f = ln.split("\t")
        if len(f) >= 2:
            try:
                out[f[0]] = float(f[1])
            except ValueError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--gen", default="g013")
    ap.add_argument("--peers", type=int, default=20, help="k nearest by wwd")
    ap.add_argument("--min-seen", type=int, default=30)
    ap.add_argument("--min-taken", type=int, default=10)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    uni = load_universe(ROOT / "data/az/draft_universe.bin", ROOT / "data/az/card_matrix.bin")
    wwd = read_tsv(a.work / "wwd.tsv")
    rows = []
    for st in SETS:
        d = next((p for p in (a.work / a.gen / st / "d", a.work / a.gen / "s0" / "d" / st)
                  if p.exists()), None)
        if d is None:
            continue
        try:
            c = load_columns(d)
        except Exception:
            continue                                   # generation in flight
        names = list(uni[st].names)
        off = np.concatenate([[0], np.cumsum(c["n_cand"].astype(np.int64))])
        seen = np.zeros(len(names))
        pos: dict[int, list[int]] = {}
        for r in range(len(c["chosen"])):
            cand = c["cand_card"][off[r]:off[r] + int(c["n_cand"][r])]
            ch = int(cand[int(c["chosen"][r])])
            p = int(c["pick_index"][r]) % 15 + 1
            for x in set(cand.tolist()):
                seen[x] += 1
            pos.setdefault(ch, []).append(p)
        for i, n in enumerate(names):
            tk = pos.get(i, [])
            if seen[i] >= a.min_seen and len(tk) >= a.min_taken and n in wwd:
                rows.append([n, st, wwd[n], float(np.mean(tk)), len(tk) / seen[i], len(tk)])
    if not rows:
        raise SystemExit(f"no readable draft corpus for {a.gen}")

    W = np.array([r[2] for r in rows])
    P = np.array([r[3] for r in rows])
    gaps = []
    for j, r in enumerate(rows):
        # peers = nearest by wwd, EXCLUDING every printing of this same card
        same = np.array([x[0] == r[0] for x in rows])
        d = np.abs(W - r[2])
        d[same] = np.inf
        k = np.argsort(d)[:a.peers]
        gaps.append(r[3] - float(np.mean(P[k])))
    for r, g in zip(rows, gaps):
        r.append(g)

    print(f"{a.gen}: {len(rows)} (card, set) rows seen >={a.min_seen}x and taken >={a.min_taken}x; "
          f"peers = {a.peers} nearest by wwd\n")
    hdr = f"{'card':26s} {'set':4s} {'wwd':>8s} {'pick':>6s} {'peers':>6s} {'gap':>7s} {'take%':>7s}"
    for title, key in (("TAKEN TOO EARLY for their measured value", lambda x: x[6]),
                       ("TAKEN TOO LATE for their measured value", lambda x: -x[6])):
        print(f"--- {title} ---")
        print(hdr)
        for r in sorted(rows, key=key)[:a.top]:
            print(f"{r[0]:26s} {r[1]:4s} {r[2]:+8.4f} {r[3]:6.2f} {r[3]-r[6]:6.2f} "
                  f"{r[6]:+7.2f} {r[4]*100:6.1f}%")
        print()


if __name__ == "__main__":
    main()
