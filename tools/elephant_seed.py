"""Within an archetype, which cards in a list win more against a given opposing archetype? The elephant-method seed for
sideboarding, from full-pool self-play (tools/build_frf_pair_lists.py pool_pairs.txt; tools/collect_value_corpus.py).

Every decided game is two observations, one per seat: (my archetype F, the opposing archetype G, my list's main-deck card
counts, whether I was on the play, my result). Per (F, G) cell with enough games, a ridge-regularised linear model of the
result on my list's card counts, CENTRED on F's mean list (so each coefficient is "one more copy than F usually plays"),
with the play/draw seat and the list's land count as covariates (the manabase moves with the cards around it: without
it a card's coefficient soaks up the lands it displaced). Cards no list of F varies on carry no information and are
dropped. Also F's raw win rate against G. Rows are written as they are fitted (flushed), so a partial run is readable.

    python -m tools.elephant_seed --corpora "data/az/c_pool50_c*" --out data/constructed/std_frf_2015/elephant_seed.tsv
"""
import argparse
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FMT = Path(r"C:/Users/nadav/Documents/MagicAI/data/constructed/std_frf_2015")


def read_main(path: Path) -> dict:
    out, sec = {}, None
    for line in path.open(encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("["):
            sec = line.lower()
            continue
        m = re.match(r"(\d+)\s+(.+?)(\|.*)?$", line)
        if m and sec == "[main]":
            name = m.group(2).strip()
            out[name] = out.get(name, 0) + int(m.group(1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-games", type=int, default=300, help="observations per (F, G) cell to fit it")
    ap.add_argument("--ridge", type=float, default=50.0, help="L2 penalty on the card coefficients")
    ap.add_argument("--top", type=int, default=8, help="cards listed per cell and direction")
    ap.add_argument("--boot", type=int, default=50, help="bootstrap refits per cell (resampling its lists)")
    a = ap.parse_args()
    names = {r[0]: r[1] for r in csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = {r[0]: names.get(r[1], r[1]) for r in csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                            delimiter="\t") if r and r[0] != "id"}
    cat = json.load(open(ROOT / "data/catalog.json", encoding="utf-8"))
    # a basic land's segment has no cost field and no separators: its whole segment is its type line
    type_line = lambda seg: (seg.split("|")[1] if "|" in seg else seg).lower()
    is_land = {it["name"].strip('"').lower(): " land" in (" " + type_line(it["segment"]))
               for it in cat if isinstance(it, dict) and "segment" in it}
    obs = defaultdict(list)                      # (F, G) -> [(deck, on_play, won)]
    games = 0
    for d in sorted({p for g in a.corpora for p in glob.glob(g)}):
        tsv = Path(d) / "games.tsv"
        if not tsv.exists() or not (Path(d) / "rows.json").exists():
            continue
        for r in csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"):
            w = int(r["winner"])
            if w not in (0, 1):
                continue                          # unfinished or drawn: no result
            dk = [Path(x).stem for x in r["decks"].split(";")]
            games += 1
            for s in (0, 1):
                f, g = arch.get(dk[s]), arch.get(dk[1 - s])
                if f and g:
                    obs[(f, g)].append((dk[s], 1 if s == 0 else 0, 1.0 if w == s else 0.0))
    lists = {}

    def counts(deck: str) -> dict:
        if deck not in lists:
            lists[deck] = read_main(FMT / "dck" / (deck + ".dck"))
        return lists[deck]
    cells = sorted(obs.items(), key=lambda kv: -len(kv[1]))
    print(f"{games:,} decided games; {len(cells)} (archetype, opposing archetype) cells; fitting those with >= "
          f"{a.min_games} observations", flush=True)
    out = open(a.out, "w", encoding="utf-8", newline="")
    out.write("archetype\topp_archetype\tn\twin_rate\tland_coef\tplay_coef\tcard\tcoef\tse\tz\tf_mean_copies\t"
              "lists_varying\n")
    out.flush()
    fitted = 0
    for (f, g), rows in cells:
        if len(rows) < a.min_games:
            continue
        decks = sorted({d for d, _, _ in rows})
        cards = sorted({c for d in decks for c in counts(d)})
        M = np.array([[counts(d).get(c, 0) for c in cards] for d in decks], np.float64)
        vary = (M.std(0) > 0) & np.array([not is_land.get(c.lower(), False) for c in cards])
        if not vary.any():
            continue
        di = {d: i for i, d in enumerate(decks)}
        D = np.array([di[d] for d, _, _ in rows])
        y = np.array([w for _, _, w in rows])
        play = np.array([p for _, p, _ in rows], np.float64)
        lands = np.array([sum(n for c, n in counts(d).items() if is_land.get(c.lower(), False)) for d in decks],
                         np.float64)[D]
        C = M[:, vary]
        mean = C.mean(0)
        X = np.column_stack([np.ones(len(rows)), play - play.mean(), lands - lands.mean(), C[D] - mean])
        pen = np.r_[0.0, 0.0, 0.0, np.full(C.shape[1], a.ridge)]
        beta = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
        # *** THE BOOTSTRAP RESAMPLES LISTS, NOT GAMES. *** A card's coefficient is identified only by the lists that
        # vary on it; a card a handful of lists play is "those lists against the archetype", and those lists differ in
        # everything else too. Resampling games keeps every list in every draw and reports that as precise. Here each
        # draw takes the cell's lists with replacement and all of each list's games, so the spread is across lists.
        rng = np.random.default_rng(len(rows))
        by_deck = [np.flatnonzero(D == j) for j in range(len(decks))]
        boots = np.empty((a.boot, X.shape[1]))
        for k_ in range(a.boot):
            pick = rng.integers(0, len(decks), len(decks))
            ix = np.concatenate([by_deck[j] for j in pick])
            Xb, yb = X[ix], y[ix]
            boots[k_] = np.linalg.solve(Xb.T @ Xb + np.diag(pen), Xb.T @ yb)
        se = boots[:, 3:].std(0, ddof=1) if a.boot > 1 else np.full(C.shape[1], np.nan)
        cv = beta[3:]
        cn = [c for c, v in zip(cards, vary) if v]
        nvar = (C != np.round(mean)).sum(0)
        order = np.argsort(-cv)
        pick = list(order[:a.top]) + list(order[::-1][:a.top])
        for k in pick:
            out.write(f"{f}\t{g}\t{len(rows)}\t{y.mean():.4f}\t{beta[2]:+.5f}\t{beta[1]:+.5f}\t{cn[k]}\t{cv[k]:+.5f}\t"
                      f"{se[k]:.5f}\t{cv[k] / max(se[k], 1e-9):+.2f}\t{mean[k]:.2f}\t{int(nvar[k])}\n")
        out.flush()
        fitted += 1
        zs = cv / np.maximum(se, 1e-9)
        sig = [f"{cn[k]} {cv[k]:+.3f} (z {zs[k]:+.1f})" for k in np.argsort(-np.abs(zs)) if abs(zs[k]) >= 2][:4]
        print(f"  {f} vs {g}: n {len(rows):,}, win {y.mean():.3f}, {len(decks)} lists, {int(vary.sum())} varying "
              f"cards; |z| >= 2: {'; '.join(sig) if sig else 'none'}", flush=True)
    print(f"wrote {a.out}: {fitted} cells", flush=True)


if __name__ == "__main__":
    sys.exit(main())
