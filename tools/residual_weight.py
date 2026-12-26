"""Has the net finished ADAPTING to the normalised residual, or is it still moving?

*** THIS IS THE CONVERGENCE TEST FOR THE RESIDUAL NORMALISATION (from generation NORM_GEN). ***
Column 439 (the wwd residual) used to ship at its raw scale, tiny next to the other columns, so its
effective contribution -- weight x input spread -- was a small fraction of a median feature's and
it ranked near the bottom: wired in and weighing nothing. Normalising it to unit sd multiplied that
contribution many times over in a single generation while the net's own weight barely moved. So the
first normalised generation's policy is the OLD net running on a NEW input scale, and its eval can
fall.

That is an adjustment cost, not a verdict -- you cannot make a feature matter without changing the
function. The question this answers is whether the adjustment is still in progress:

  * effective contribution STILL MOVING generation to generation -> the net is adapting; the eval
    should recover, and a down eval is the shock, not the outcome.
  * SETTLED while the eval is still down -> the scale itself is wrong and needs retuning, and
    waiting longer buys nothing.

Weight norm alone is NOT the measure and reading it that way is the trap: a pre-normalisation net's
col439 weight norm can look LARGER than a post-normalisation net's, yet because it ran against the
raw matrix its EFFECTIVE contribution is far smaller. Always multiply the weight by the sd of the
column in the matrix that net was trained against.

    .venv\\Scripts\\python.exe -m tools.residual_weight --nets data/az/p5/nets
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys                                                           # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe                        # noqa: E402

# The residual is appended as the LAST card column (export_card_matrix.append_residual), whatever the card vector's
# width. A fixed index outlives a widening of the vector and silently measures some other column.
def res_col(width: int) -> int:
    return width - 1
SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]


def column_sds(universe: Path, matrix: Path, sets=None) -> np.ndarray:
    U = load_universe(universe, matrix)
    M = np.concatenate([np.asarray(U[s].statics).reshape(-1, U[s].static_dim) for s in (sets or SETS)], axis=0)
    return M.std(axis=0)


# col439's sd in the RAW matrix, i.e. what every net before NORM_GEN was trained against. Applying
# the post-normalisation sd to those nets overstates their contribution many times over and makes the old ones
# look like they used the residual heavily when they were ignoring it.
LEGACY_RES_SD = 0.0141
NORM_GEN = 29


def measure(net_path: Path, sds: np.ndarray, key: str = "card_proj.0.weight",
            gen: int | None = None) -> dict | None:
    if not net_path.exists():
        return None
    ck = torch.load(net_path, map_location="cpu")
    sd = ck.get("model_state_dict", ck)
    if key not in sd:
        cand = [k for k in sd if k.endswith(key)]
        if not cand:
            return None
        key = cand[0]
    w = sd[key].detach().float().norm(dim=0).numpy()
    if len(w) < len(sds):
        return None                     # trained on a narrower card vector: not comparable column by column
    w = w[:len(sds)]
    rc = res_col(len(sds))
    use = sds.copy()
    if gen is not None and gen < NORM_GEN:          # trained against the raw column
        use[rc] = LEGACY_RES_SD
    eff = w * use
    sds = use
    med = float(np.median(eff[sds > 0]))
    return {"col": rc, "w": float(w[rc]), "eff": float(eff[rc]), "median_eff": med,
            "ratio": float(eff[rc] / med) if med else float("nan"),
            "rank": int((eff > eff[rc]).sum()) + 1, "of": int(len(sds))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", type=Path, default=ROOT / "data/az/p5/nets")
    ap.add_argument("--roles", nargs="+", default=["drafter", "builder_spell"])
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--json", action="store_true", help="one JSON object, for the loop journal")
    a = ap.parse_args()

    sds = column_sds(a.universe, a.matrix)
    gens = sorted(p for p in a.nets.glob("g[0-9][0-9][0-9]") if p.is_dir())
    out = {}
    if not a.json:
        print(f"residual col{res_col(len(sds))}: sd in matrix {sds[res_col(len(sds))]:.4f}   "
              f"(pre-g{NORM_GEN} nets scored against the raw sd {LEGACY_RES_SD})")
        print(f"{'gen':6s} {'role':15s} {'|w|':>8s} {'eff':>9s} {'vs median':>10s} {'rank':>9s}")
    for g in gens:
        for role in a.roles:
            try:
                gn = int(g.name[1:])
            except ValueError:
                gn = None
            r = measure(g / f"{role}.pt", sds, gen=gn)
            if r is None:
                continue
            out[f"{g.name}/{role}"] = r
            if not a.json:
                print(f"{g.name:6s} {role:15s} {r['w']:8.4f} {r['eff']:9.4f} "
                      f"{r['ratio']:9.2f}x {r['rank']:4d}/{r['of']}", flush=True)
    if a.json:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
