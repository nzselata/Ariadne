"""Does Forge's own draft pick order agree with human pick order, on a set we hold out (FDN)?

This is a cleaner probe of the domain gap than reconstructing card value from Forge games
(that route's estimator had a low reliability ceiling, so "Forge disagrees" and "the estimate is
noisy" were tangled together).
Forge's `res/draft/rankings/<set>.rnk` is an AUTHORED list -- an exact, noise-free statement of
what Forge thinks the pick order is -- so any disagreement here is real disagreement, not noise.

Two comparisons, because they answer different questions:
  ata     human average PICK POSITION. Same quantity as the .rnk file: what drafters take first.
  gih_wr  human WIN RATE with the card in hand. What the strength encoder is trained on.

Forge rank 1 = best, low ata = picked early, high gih_wr = good. Reported so that POSITIVE always
means agreement.

Coverage matters as much as correlation: `CardRanker.getRawScore` returns SCORE_UNPICKABLE for any
card absent from the .rnk, so an unranked card is not merely mis-ranked, it is last.

    python -m tools.compare_forge_ranks_to_17lands --set FDN
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without sklearn/scipy (see CLAUDE.md: numpy only)."""
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else float("nan")


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, so ties do not distort the correlation."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average over tie groups
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def load_rnk(path: Path) -> dict[str, int]:
    """`#Rank|Name|Rarity|Set` -> {name: rank}. Rank 1 is the best card."""
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        parts = line.split("|")
        if len(parts) < 2:
            continue
        try:
            rank = int(parts[0].lstrip("#"))
        except ValueError:
            continue
        out.setdefault(parts[1].strip(), rank)
    return out


def load_17lands(path: Path, set_code: str, event: str, min_gih: int):
    rows = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if (r.get("expansion") or "").upper() != set_code.upper():
            continue
        if event and (r.get("event_type") or "") != event:
            continue
        if r.get("ata") is None or r.get("gih_wr") is None:
            continue
        if (r.get("n_gih") or 0) < min_gih:
            continue
        rows[r["card"]] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="FDN")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--stats", type=Path, default=ROOT / "data/17lands/card_stats_all.jsonl")
    ap.add_argument("--min-gih", type=int, default=200,
                    help="drop cards too rare to have a usable win rate")
    ap.add_argument("--show", type=int, default=8, help="worst disagreements to print per side")
    ap.add_argument("--score", action="append", default=[],
                    help="name=file.tsv:column -- another card order to put beside Forge's: a TSV with a 'card' column "
                         "and a score column, HIGHER = better (rows with land=1 are left out). Repeatable")
    args = ap.parse_args()

    forge_home = os.environ.get("FORGE_HOME", r"C:\Users\Nadav\Documents\Forge-2.0.14")
    rnk_path = Path(forge_home) / "res/draft/rankings" / f"{args.set.lower()}.rnk"
    if not rnk_path.exists():
        raise SystemExit(f"no ranking file at {rnk_path}")

    forge = load_rnk(rnk_path)
    human = load_17lands(args.stats, args.set, args.event, args.min_gih)
    if args.score:
        # Other card orders against the same human numbers, on the cards each one scores; the bootstrap se is over cards.
        # Forge's own order is restricted to the same cards so the rows compare like with like.
        rng = np.random.default_rng(0)
        print(f"{args.set}  other card orders ({args.event}, n_gih >= {args.min_gih}); POSITIVE = agreement")
        for spec in args.score:
            name, rest = spec.split("=", 1)
            path, col = rest.rsplit(":", 1)
            lines = Path(path).read_text(encoding="utf-8").splitlines()
            hdr = lines[0].split("\t")
            ci, vi, li = hdr.index("card"), hdr.index(col), (hdr.index("land") if "land" in hdr else None)
            sc = {}
            for l in lines[1:]:
                f = l.split("\t")
                if l.strip() and (li is None or f[li] != "1"):
                    sc[f[ci].lower()] = float(f[vi])
            hk = {k.lower(): k for k in human}
            cs = sorted(set(sc) & set(hk))
            x = np.array([sc[c] for c in cs])
            g = np.array([human[hk[c]]["gih_wr"] for c in cs], float)
            t = np.array([human[hk[c]]["ata"] for c in cs], float)
            bs = [spearman(x[i], g[i]) for i in (rng.integers(0, len(cs), len(cs)) for _ in range(1000))]
            fc = [c for c in cs if hk[c] in forge]
            fr = (-spearman(np.array([forge[hk[c]] for c in fc], float),
                            np.array([human[hk[c]]["gih_wr"] for c in fc], float)) if len(fc) >= 20 else float("nan"))
            print(f"  {name:12s} n={len(cs):3d}  vs GIH WR rho {spearman(x, g):+.3f} (se {np.std(bs):.3f})  "
                  f"vs ATA rho {-spearman(x, t):+.3f}   | Forge .rnk on these cards vs GIH WR {fr:+.3f}", flush=True)
        print()
    shared = sorted(set(forge) & set(human))
    if len(shared) < 20:
        raise SystemExit(f"only {len(shared)} shared cards -- name matching probably failed")

    print(f"{args.set}  ({args.event}, n_gih >= {args.min_gih})")
    print(f"  Forge .rnk cards      : {len(forge)}")
    print(f"  17lands cards         : {len(human)}")
    print(f"  joined on name        : {len(shared)}")
    unranked = sorted(set(human) - set(forge))
    print(f"  17lands cards Forge does NOT rank: {len(unranked)}"
          f"  <- CardRanker scores these SCORE_UNPICKABLE, i.e. dead last")

    frank = np.array([forge[c] for c in shared], float)
    ata = np.array([human[c]["ata"] for c in shared], float)
    gih = np.array([human[c]["gih_wr"] for c in shared], float)

    # sign so that POSITIVE = agreement
    rho_ata = spearman(frank, ata)
    rho_gih = -spearman(frank, gih)
    print(f"\n  Forge rank vs human ATA    (pick order vs pick order) : rho {rho_ata:+.3f}")
    print(f"  Forge rank vs human GIH WR (pick order vs win rate)   : rho {rho_gih:+.3f}")
    print(f"  for reference, human ATA vs human GIH WR              : "
          f"rho {-spearman(ata, gih):+.3f}   <- the human ceiling for the second row")

    # Where does it disagree? Compare within-set percentile ranks.
    fp = _rankdata(frank) / (len(shared) - 1)          # 0 = Forge's best
    hp = _rankdata(ata) / (len(shared) - 1)            # 0 = humans take it first
    gap = fp - hp
    o = np.argsort(gap)
    print(f"\n  Forge rates MUCH higher than humans do (Forge pctile - human pctile):")
    for i in o[:args.show]:
        print(f"    {shared[i][:38]:40s} forge #{int(frank[i]):3d} ({fp[i]*100:4.0f}%)  "
              f"human ata {ata[i]:5.2f} ({hp[i]*100:4.0f}%)   {gap[i]*100:+5.0f}pp")
    print(f"  Humans rate MUCH higher than Forge does:")
    for i in o[::-1][:args.show]:
        print(f"    {shared[i][:38]:40s} forge #{int(frank[i]):3d} ({fp[i]*100:4.0f}%)  "
              f"human ata {ata[i]:5.2f} ({hp[i]*100:4.0f}%)   {gap[i]*100:+5.0f}pp")

    # Is the creature bias from the game-reconstructed estimator also in the AUTHORED list?
    rar = np.array([str(human[c].get("rarity") or "?")[:1].upper() for c in shared])
    print("\n  by rarity (mean percentile, 0 = best; gap>0 means Forge UNDER-rates the group):")
    for r in ("M", "R", "U", "C"):
        m = rar == r
        if m.sum() >= 3:
            print(f"    {r}  n={m.sum():3d}   forge {fp[m].mean()*100:4.0f}%   "
                  f"human {hp[m].mean()*100:4.0f}%   {(fp[m]-hp[m]).mean()*100:+5.0f}pp")


if __name__ == "__main__":
    main()
