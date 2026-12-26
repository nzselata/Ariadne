"""What do past formats say about a new format's decks before any game: their SHAPE, and which cards to try first?

Both priors come from the real lists of earlier formats only (--train; none of their pools may share a card with the
target), and both FADE: the identity builder (tools/identity_build.py) leans on them only while its own evidence is thin.

1. SHAPE TEMPLATE. By the number of colours a list's spells use (1, 2, 3, 4+), the mean land count and the mean number
   of spells at each mana value bucket (0-1, 2, 3, 4, 5, 6+). It says how many cards of each cost a first build holds,
   never which cards.
2. FEATURE PRIOR. A ridge from each card's static vector (the shared card matrix) to how often real lists of its
   format main-decked it (log of the smoothed share, centred per format), lambda by leave-one-format-out, applied to
   the target's legal pool. It is a model of which cards HUMANS chose to play, transferred by card features; the
   builder uses it only to order cards its values cannot yet tell apart (try-order), never to exclude one.

Written to <format dir>/cold_priors.json (whole, then renamed); the fit's scores are printed as they are computed.

    .venv\\Scripts\\python.exe -m tools.cold_start_priors --target std_frf_2015
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import mana_solver as ms  # noqa: E402

TRAIN = ["std_som_2010", "std_mbs_2011", "std_nph_2011", "std_m12_2011", "std_isd_2011", "std_dka_2012", "std_avr_2012",
         "std_m13_2012", "std_rtr_2012", "std_gtc_2013", "std_dgm_2013", "std_m14_2013"]
BUCKETS = ("0-1", "2", "3", "4", "5", "6+")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def is_land(name: str, cat: dict) -> bool:
    """A land's catalog segment has no cost field ("Land | ..."); a spell's is "cost | type | ..."."""
    parts = [p.strip() for p in cat.get(name, "").split("|")]
    return name in ms.BASICS or "Land" in parts[0].split() or (len(parts) > 1 and "Land" in parts[1].split()
                                                               and not parts[1].startswith("Enchant"))


def bucket(mv: int) -> int:
    """The template's mana value bucket index: 0-1, 2, 3, 4, 5, 6+."""
    return min(max(mv, 1), 6) - 1


def colours_of(name: str, cat: dict) -> int:
    """The WUBRG bit mask of the coloured pips a spell's cost holds."""
    _, pips = ms.spell_cost(cat.get(name, "").split("|")[0])
    return sum(1 << i for i in range(5) if pips[i])


def main_of(p: Path) -> Counter:
    out, sec = Counter(), None
    for line in open(p, encoding="utf8", errors="replace"):
        line = line.strip()
        if line.startswith("["):
            sec = line.lower()
            continue
        m = re.match(r"(\d+)\s+([^|]+)", line)
        if m and sec == "[main]":
            out[m.group(2).strip().lower()] += int(m.group(1))
    return out


def universe(fmt: str, sub: str, matrix: Path) -> dict[str, np.ndarray]:
    from tools.draft_state import load_universe
    u = next(iter(load_universe(ROOT / "data/constructed" / fmt / sub / "draft_universe.bin", matrix).values()))
    return {u.names[i].lower(): u.statics[i] for i in range(u.n_cards)}


def template(formats: list[str], cat: dict) -> dict:
    """Per colour count (1, 2, 3, 4 = four or more): lists, mean lands, mean spells per bucket."""
    by = defaultdict(list)
    for f in formats:
        for p in (ROOT / "data/constructed" / f / "dck").glob("*.dck"):
            m = main_of(p)
            if sum(m.values()) < 58:
                continue
            lands = sum(q for c, q in m.items() if is_land(c, cat))
            cols, mvb = 0, [0] * 6
            for c, q in m.items():
                if is_land(c, cat):
                    continue
                mv, _ = ms.spell_cost(cat.get(c, "").split("|")[0])
                cols |= colours_of(c, cat)
                mvb[bucket(mv)] += q
            by[min(max(bin(cols).count("1"), 1), 4)].append((lands, mvb))
    out = {}
    for k in sorted(by):
        L = np.array([x[0] for x in by[k]], float)
        C = np.array([x[1] for x in by[k]], float)
        out[str(k)] = {"lists": len(L), "lands": float(L.mean()), "spells": [float(v) for v in C.mean(0)]}
        log(f"template {k} colour(s): {len(L)} lists, lands {L.mean():.1f}, spells per bucket "
            + " ".join(f"{v:.1f}" for v in C.mean(0)))
    return out


def ridge(Xt: np.ndarray, yt: np.ndarray, lam: float):
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Z = (Xt - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (yt - yt.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ beta


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def feature_prior(formats: list[str], target: str, target_sub: str, matrix: Path, cat: dict) -> tuple[dict, dict]:
    X, y, g = [], [], []
    for f in formats:
        stat = universe(f, "builder_full", matrix)
        share, n = Counter(), 0
        for p in (ROOT / "data/constructed" / f / "dck").glob("*.dck"):
            n += 1
            for c in main_of(p):
                share[c] += 1
        rows = [(c, v) for c, v in stat.items() if not is_land(c, cat)]
        t = np.log((np.array([share[c] for c, _ in rows]) + 0.5) / (n + 1))
        X.append(np.stack([v for _, v in rows]))
        y.append(t - t.mean())
        g.append(np.full(len(rows), len(g)))
        log(f"  {f}: {n} lists, {len(rows)} legal spells")
    X, y, g = np.vstack(X), np.concatenate(y), np.concatenate(g)
    keep = X.std(0) > 1e-9
    X = X[:, keep]
    best = None
    for lam in (1e1, 1e2, 1e3, 1e4, 1e5):
        sc = [spearman(ridge(X[g != k], y[g != k], lam)(X[g == k]), y[g == k]) for k in range(len(formats))]
        log(f"  lambda {lam:g}: leave-one-format-out Spearman mean {np.mean(sc):+.3f} (min {min(sc):+.3f})")
        if best is None or np.mean(sc) > best[0]:
            best = (float(np.mean(sc)), lam)
    f_ = ridge(X, y, best[1])
    stat = universe(target, target_sub, matrix)
    pool = sorted(c for c in stat if not is_land(c, cat))
    pred = f_(np.stack([stat[c] for c in pool])[:, keep])
    return {c: float(v) for c, v in zip(pool, pred)}, {"lambda": best[1], "loo_spearman": best[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="std_frf_2015")
    ap.add_argument("--target-sub", default="builder_cold", help="the target's universe directory (its legal pool)")
    ap.add_argument("--train", nargs="+", default=TRAIN, help="past formats whose real lists the priors read")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/constructed/std_frf_2015/builder_cold/card_matrix.bin")
    a = ap.parse_args()
    cat = ms.load_catalog()
    log(f"cold_start_priors: target {a.target}, from {len(a.train)} past formats: {' '.join(a.train)}")
    tpl = template(a.train, cat)
    prior, fit = feature_prior(a.train, a.target, a.target_sub, a.matrix, cat)
    out = ROOT / "data/constructed" / a.target / "cold_priors.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"target": a.target, "train": a.train, "buckets": BUCKETS, "template": tpl,
                               "feature_prior_fit": fit, "feature_prior": prior}, indent=1), encoding="utf-8")
    tmp.replace(out)
    log(f"wrote {out}: template for {len(tpl)} colour counts, feature prior for {len(prior)} spells "
        f"(lambda {fit['lambda']:g}, leave-one-format-out Spearman {fit['loo_spearman']:+.3f})")


if __name__ == "__main__":
    main()
