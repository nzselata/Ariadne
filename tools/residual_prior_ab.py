"""Would a heavy-tailed prior let a genuinely terrible card keep its residual? Gaussian vs horseshoe, offline.

*** THE COMPLAINT THIS ANSWERS. *** `build_card_residual` shrinks with
`keep = n/(n+half)`, which is the Bayes posterior mean under a GAUSSIAN prior of width tau
(half = 1/tau^2, SE = 1/sqrt(n)). That treats a huge observation as mostly noise. The opposite read
-- we should be MORE confident when we see a huge outlier, not less -- is the better model for a
limited set: a few hundred interchangeable cards plus a handful that are genuinely unplayable. For
such a card, Gaussian shrinkage delivers only a fixed fraction of its raw residual no matter how
long the ease-in runs, even when the residual matches a known feature error.

The horseshoe (half-Cauchy scale mixture) is the prior with that property. Its shrinkage
factor carries a U-shaped Beta(1/2,1/2) prior -- mass at "pure noise" and at "pure signal", little in
between -- so it squashes the null cards HARDER than the Gaussian while leaving real outliers almost
untouched. Student-t is merely tail-robust; Laplace/lasso is actively wrong here, applying a constant
penalty that bites hardest on the tails.

Model, per card:   y | theta ~ N(theta, s^2),  theta | lam ~ N(0, tau^2 lam^2),  lam ~ C+(0,1)
                   s = 1/sqrt(support)          (a bootstrap SE tracks this; tools/wwd_bootstrap_se.py)
    E[theta|y] = y * integral( tau^2 lam^2 / (s^2 + tau^2 lam^2) * p(lam|y) dlam )
tau is fitted per rarity by marginal maximum likelihood, so this is not a knob being hand-set.

READ-ONLY: writes nothing the loop consumes. It reports what would change.

    .venv\\Scripts\\python.exe -m tools.residual_prior_ab --work data/az/p5r
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RARITIES = ("common", "uncommon", "rare", "mythic")
TAU_GAUSS = {"common": 0.0187, "uncommon": 0.0259, "rare": 0.0304, "mythic": 0.040}

# log-spaced grid for the local scale; the half-Cauchy has mass over many decades, and a linear
# grid silently truncates the "pure signal" end, which is the half this whole exercise is about.
LAM = np.exp(np.linspace(np.log(1e-4), np.log(1e4), 4000))
P_LAM = (2.0 / (np.pi * (1.0 + LAM ** 2)))                      # C+(0,1) density
DLAM = np.gradient(LAM)
W_LAM = P_LAM * DLAM                                             # quadrature weights


def _marginal(y: np.ndarray, s: np.ndarray, tau: float) -> np.ndarray:
    """p(y_i) under the horseshoe, integrating the local scale out. (n,)"""
    var = s[:, None] ** 2 + (tau ** 2) * (LAM[None, :] ** 2)      # (n, L)
    dens = np.exp(-0.5 * y[:, None] ** 2 / var) / np.sqrt(2 * np.pi * var)
    return (dens * W_LAM[None, :]).sum(axis=1)


def horseshoe_mean(y: np.ndarray, s: np.ndarray, tau: float) -> np.ndarray:
    """E[theta | y] under the horseshoe -- the shrunk residual."""
    var = s[:, None] ** 2 + (tau ** 2) * (LAM[None, :] ** 2)
    dens = np.exp(-0.5 * y[:, None] ** 2 / var) / np.sqrt(2 * np.pi * var)
    post = dens * W_LAM[None, :]
    post = post / np.clip(post.sum(axis=1, keepdims=True), 1e-300, None)
    keep = (tau ** 2) * (LAM[None, :] ** 2) / var                 # 1 - kappa
    return y * (post * keep).sum(axis=1)


def fit_tau(y: np.ndarray, s: np.ndarray) -> float:
    """Marginal maximum likelihood for the global scale -- not a hand-set knob."""
    grid = np.exp(np.linspace(np.log(1e-4), np.log(0.2), 120))
    ll = [np.log(np.clip(_marginal(y, s, t), 1e-300, None)).sum() for t in grid]
    return float(grid[int(np.argmax(ll))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--rarity", type=Path, default=ROOT / "data/card_rarity.tsv")
    ap.add_argument("--cards", nargs="*",
                    default=["Sutured Ghoul", "Thragtusk", "Millstone", "Inferno Titan",
                             "Mind Control", "Unholy Strength", "Doom Blade"])
    a = ap.parse_args()

    rar = {}
    if a.rarity.exists():
        for ln in a.rarity.read_text(encoding="utf-8").splitlines():
            f = ln.split("\t")
            if len(f) >= 2:
                rar[f[0]] = f[1].strip().lower()

    name, raw, sup, cur = [], [], [], []
    for ln in (a.work / "card_residual.tsv").read_text(encoding="utf-8").splitlines():
        f = ln.split("\t")
        if len(f) >= 4:
            try:
                cur.append(float(f[1])); raw.append(float(f[2])); sup.append(float(f[3]))
            except ValueError:
                continue
            name.append(f[0])
    name = np.array(name); raw = np.array(raw); sup = np.array(sup); cur = np.array(cur)
    ok = sup > 0
    name, raw, sup, cur = name[ok], raw[ok], sup[ok], cur[ok]
    s = 1.0 / np.sqrt(sup)

    hs = np.zeros_like(raw)
    ga = np.zeros_like(raw)
    print(f"{'rarity':10s} {'n':>5s} {'tau (MML)':>10s} {'tau now':>9s}   "
          f"{'median |keep|':>14s}  {'keep at |z|>2':>14s}")
    for r in RARITIES:
        m = np.array([rar.get(n, "") == r for n in name])
        if m.sum() < 20:
            continue
        tau_hs = fit_tau(raw[m], s[m])
        hs[m] = horseshoe_mean(raw[m], s[m], tau_hs)
        tg = TAU_GAUSS[r]
        ga[m] = raw[m] * (tg ** 2) / (tg ** 2 + s[m] ** 2)
        kh = np.abs(hs[m]) / np.clip(np.abs(raw[m]), 1e-12, None)
        kg = np.abs(ga[m]) / np.clip(np.abs(raw[m]), 1e-12, None)
        big = np.abs(raw[m]) > 2 * tg
        print(f"{r:10s} {m.sum():5d} {tau_hs:10.4f} {tg:9.4f}   "
              f"HS {np.median(kh)*100:5.1f}% / G {np.median(kg)*100:5.1f}%   "
              f"HS {np.mean(kh[big])*100 if big.any() else float('nan'):5.1f}% / "
              f"G {np.mean(kg[big])*100 if big.any() else float('nan'):5.1f}%")

    print("\n*** THE TEST: the horseshoe must shrink the MIDDLE harder and the TAILS less. ***")
    print("    If it only does the second, the fit is wrong and it is just a weaker prior.\n")
    print(f"{'card':22s} {'rarity':9s} {'sup':>6s} {'raw':>9s} {'gauss':>9s} {'horseshoe':>10s} "
          f"{'keep G':>7s} {'keep HS':>8s}")
    idx = {n: i for i, n in enumerate(name)}
    for c in a.cards:
        i = idx.get(c)
        if i is None:
            continue
        kg = abs(ga[i]) / max(abs(raw[i]), 1e-12)
        kh = abs(hs[i]) / max(abs(raw[i]), 1e-12)
        print(f"{c:22s} {rar.get(c,'?'):9s} {sup[i]:6.0f} {raw[i]:+9.4f} {ga[i]:+9.4f} "
              f"{hs[i]:+10.4f} {kg*100:6.1f}% {kh*100:7.1f}%")

    near = np.abs(raw) < 0.01
    print(f"\n  cards with |raw| < 0.01 (the presumed-noise bulk, n={near.sum()}):")
    print(f"    mean |shrunk|  gaussian {np.abs(ga[near]).mean():.5f}   horseshoe {np.abs(hs[near]).mean():.5f}")
    far = np.abs(raw) > 0.05
    print(f"  cards with |raw| > 0.05 (the tail, n={far.sum()}):")
    print(f"    mean |shrunk|  gaussian {np.abs(ga[far]).mean():.5f}   horseshoe {np.abs(hs[far]).mean():.5f}")


if __name__ == "__main__":
    main()
