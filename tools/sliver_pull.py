"""Does the drafter take slivers BECAUSE it has slivers, or only because they are on-colour?

M14's slivers are the one mechanical synergy in the six-set pool: each sliver buffs the others, so a
pool with four slivers should want a fifth more than its colours alone justify. That makes it the
cleanest available probe of whether the drafter has learned CONTEXT at all, as opposed to a
context-free per-card ranking -- and a per-card value signal (wwd/residual) pushes toward the
latter, so this is the measurement that says whether raising that signal cost us synergy.

The control matters. "Takes more slivers when it has slivers" is confounded: slivers are mostly
green/white/blue, so a pool of slivers is a pool of those colours, and ANY on-colour card gets taken
more. So the same slope is measured for a COLOUR-MATCHED control -- non-sliver cards sharing the
sliver's colours -- and the synergy claim is the EXCESS of the sliver slope over that control.

    .venv\\Scripts\\python.exe -m tools.sliver_pull --gens g027 g028 g029
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys                                                            # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe, load_columns           # noqa: E402
from tools.card_play_rates import card_colours                        # noqa: E402


def slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS slope of y on x, with its SE. numpy only -- no sklearn in this repo."""
    if len(x) < 3 or x.std() == 0:
        return float("nan"), float("nan")
    A = np.stack([np.ones_like(x, dtype=float), x.astype(float)], axis=1)
    beta, *_ = np.linalg.lstsq(A, y.astype(float), rcond=None)
    resid = y - A @ beta
    dof = max(1, len(x) - 2)
    cov = (resid @ resid) / dof * np.linalg.pinv(A.T @ A)
    return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0)))


def measure(gen_dir: Path, st: str, universe: Path, matrix: Path) -> dict | None:
    d_dir = gen_dir / st / "s0" / "d"
    if not d_dir.exists():
        d_dir = gen_dir / st / "d"
    if not d_dir.exists():
        return None
    u = load_universe(universe, matrix)[st]
    names = u.names
    is_sliver = np.array(["sliver" in n.lower() for n in names])
    colours = card_colours(names)
    sliver_mask = colours[is_sliver].any(axis=0)          # the union of sliver colours

    d = load_columns(d_dir)
    coff = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    soff = np.concatenate([[0], np.cumsum(d["seen_nnz"].astype(np.int64))])

    # control: non-sliver cards sharing a sliver colour
    ctrl_card = (~is_sliver) & (colours & sliver_mask).any(axis=1)

    # *** RECONSTRUCT THE POOL FROM THE PICKS, DO NOT TRUST `seen_*`. ***
    # seen_card/seen_count is what the seat has SEEN in packs, not what it OWNS: its total almost
    # never matches pick_index, because a seat sees a whole pack per pick and keeps one. Using it puts
    # "slivers wheeled past me" on the x-axis instead of "slivers I have", which is a different
    # question and a much noisier one. The pool is exactly the chosen cards of this (pod, seat) at a
    # lower pick_index, which the corpus already contains.
    sl_n, sl_y, ct_n, ct_y = [], [], [], []
    pool_ok = 0
    key = d["pod"].astype(np.int64) * 8 + d["seat"]
    for k in np.unique(key):
        rows = np.flatnonzero(key == k)
        rows = rows[np.argsort(d["pick_index"][rows], kind="stable")]
        n_sliv = n_ctrl = 0
        for j, r in enumerate(rows):
            c0, c1 = coff[r], coff[r] + int(d["n_cand"][r])
            cand = d["cand_card"][c0:c1]
            chosen = int(cand[int(d["chosen"][r])])
            # Coverage, not equality: a seat records fewer than all its picks because the FORCED last
            # pick of each pack (one legal card) is not a decision, so pick_index skips 14/29/43
            # and position != pick_index after the first gap. The pool therefore undercounts by
            # up to one last-of-pack card per pack -- constant across generations, so cross-gen
            # comparison is sound. Flag only genuine disorder.
            if j == 0 or int(d["pick_index"][r]) > int(d["pick_index"][rows[j - 1]]):
                pool_ok += 1
            if is_sliver[cand].any():                      # a sliver was available to take
                sl_n.append(n_sliv)
                sl_y.append(float(is_sliver[chosen]))
            if ctrl_card[cand].any():
                ct_n.append(n_ctrl)
                ct_y.append(float(ctrl_card[chosen]))
            n_sliv += int(is_sliver[chosen])
            n_ctrl += int(ctrl_card[chosen])

    b_s, se_s = slope(np.array(sl_n), np.array(sl_y))
    b_c, se_c = slope(np.array(ct_n), np.array(ct_y))
    exc = b_s - b_c
    se_e = float(np.sqrt(se_s ** 2 + se_c ** 2))
    return {"rows": len(d["chosen"]), "pool_ok": pool_ok / max(1, len(d["chosen"])),
            "sliver_decisions": len(sl_n), "base_rate": float(np.mean(sl_y)) if sl_y else float("nan"),
            "b_sliver": b_s, "se_sliver": se_s, "b_ctrl": b_c, "se_ctrl": se_c,
            "excess": exc, "z_excess": exc / se_e if se_e else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", nargs="+", default=["g027", "g028", "g029"])
    ap.add_argument("--set", default="M14")
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    a = ap.parse_args()

    print(f"{a.set}: P(take a sliver) vs slivers already in pool, against a colour-matched control")
    print(f"{'gen':6s} {'picks':>6s} {'poolOK':>7s} {'base':>7s} "
          f"{'sliver pp/card':>16s} {'control pp/card':>16s} {'excess':>9s} {'z':>7s}", flush=True)
    for g in a.gens:
        r = measure(a.work / g, a.set, a.universe, a.matrix)
        if r is None:
            print(f"{g:6s} (no corpus)", flush=True)
            continue
        print(f"{g:6s} {r['sliver_decisions']:6d} {r['pool_ok']*100:6.0f}% {r['base_rate']*100:6.1f}% "
              f"{r['b_sliver']*100:+8.2f} +-{r['se_sliver']*100:4.2f} "
              f"{r['b_ctrl']*100:+8.2f} +-{r['se_ctrl']*100:4.2f} "
              f"{r['excess']*100:+8.2f} {r['z_excess']:+7.2f}", flush=True)


if __name__ == "__main__":
    main()
