"""What is each of our cards worth, per copy, against an opponent list that looks like THIS one? The elephant regression
(tools/elephant_seed.py) with the opponent side smoothed over list space instead of cut into archetype cells: every
game of our archetype is weighted by how similar its opponent's list is to the target list (cosine similarity of
main-deck card counts, kernel exp((s - 1) / tau)), and the ridge regression of the result on our centred card counts
(play/draw and land count as covariates) is fitted under those weights. Mono-Red, Firedrinker Red and Heroic Red then
inform one another in proportion to how alike their lists are; no label is used. Reports the effective sample size
(Kish) and the coefficients of the cards asked for, against each target list.

    .venv\\Scripts\\python.exe -m tools.kernel_elephant --corpora "data/az/c_pool50_c*" --ours "Abzan Midrange" \\
        --targets d1904 d1420 d1588 d0544 --cards "Drown in Sorrow" Thoughtseize
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.train_sideboarder import FMT, read_75  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", required=True)
    ap.add_argument("--ours", required=True, help="our archetype")
    ap.add_argument("--targets", nargs="+", required=True, help="opponent list ids")
    ap.add_argument("--cards", nargs="+", required=True)
    ap.add_argument("--tau", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--ridge", type=float, default=50.0)
    a = ap.parse_args()
    names_a = {r[0]: r[1] for r in csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = {r[0]: names_a.get(r[1], r[1]) for r in csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                              delimiter="\t") if r and r[0] != "id"}
    cat = json.load(open(ROOT / "data/catalog.json", encoding="utf-8"))
    tline = lambda seg: (seg.split("|")[1] if "|" in seg else seg).lower()
    is_land = {it["name"].strip('"'): " land" in (" " + tline(it["segment"])) for it in cat
               if isinstance(it, dict) and "segment" in it}
    obs = []
    for d in sorted({p for g in a.corpora for p in glob.glob(g)}):
        for r in csv.DictReader(open(Path(d) / "games.tsv", encoding="utf-8"), delimiter="\t"):
            w = int(r["winner"])
            if w not in (0, 1):
                continue
            dk = [Path(x).stem for x in r["decks"].split(";")]
            for s in (0, 1):
                if arch.get(dk[s]) == a.ours:
                    obs.append((dk[s], dk[1 - s], 1.0 if s == 0 else 0.0, 1.0 if w == s else 0.0))
    ours = sorted({o[0] for o in obs})
    opps = sorted({o[1] for o in obs} | set(a.targets))
    lists = {d: read_75(FMT / "dck" / f"{d}.dck") for d in set(ours) | set(opps)}
    cards = sorted({c for d in ours for c in lists[d] if not is_land.get(c, False)})
    M = np.array([[lists[d].get(c, [0, 0])[0] for c in cards] for d in ours], np.float64)
    vary = M.std(0) > 0
    C = M[:, vary]
    cn = [c for c, v in zip(cards, vary) if v]
    lands = np.array([sum(v[0] for c, v in lists[d].items() if is_land.get(c, False)) for d in ours], np.float64)
    oi = {d: i for i, d in enumerate(ours)}
    # opponent main-deck count vectors, unit-normalised, for cosine similarity
    ocards = sorted({c for d in opps for c in lists[d]})
    oc = {c: j for j, c in enumerate(ocards)}
    V = np.zeros((len(opps), len(ocards)))
    for i, d in enumerate(opps):
        for c, (mn, _) in lists[d].items():
            V[i, oc[c]] = mn
    V /= np.linalg.norm(V, axis=1, keepdims=True).clip(min=1e-9)
    op_i = {d: i for i, d in enumerate(opps)}
    D = np.array([oi[o[0]] for o in obs])
    P = np.array([op_i[o[1]] for o in obs])
    play = np.array([o[2] for o in obs])
    y = np.array([o[3] for o in obs])
    X = np.column_stack([np.ones(len(obs)), play - play.mean(), lands[D] - lands.mean(), C[D] - C.mean(0)])
    pen = np.r_[0.0, 0.0, 0.0, np.full(C.shape[1], a.ridge)]
    print(f"{a.ours}: {len(obs):,} observations, {len(ours)} lists, {len(cn)} varying cards", flush=True)
    for t in a.targets:
        sim = V[P] @ V[op_i[t]]
        print(f"\n--- against {t} ({arch.get(t, '?')}); its top cards: "
              + ", ".join(f"{c} {n[0]}" for c, n in sorted(lists[t].items(), key=lambda kv: -kv[1][0])[:6]))
        for tau in a.tau:
            w = np.exp((sim - 1.0) / tau)
            ess = w.sum() ** 2 / (w ** 2).sum()
            Xw = X * w[:, None]
            beta = np.linalg.solve(X.T @ Xw + np.diag(pen) * w.mean(), Xw.T @ y)
            vals = []
            for c in a.cards:
                vals.append(f"{c} {beta[3 + cn.index(c)]:+.3f}" if c in cn else f"{c} (not varied)")
            print(f"   tau {tau:<5} effective n {ess:>8,.0f}: " + "   ".join(vals), flush=True)


if __name__ == "__main__":
    sys.exit(main())
