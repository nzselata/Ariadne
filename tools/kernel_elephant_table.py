"""What is each of our cards worth, per copy, against every opponent list of the format? tools/kernel_elephant.py for all
(our archetype, opponent list) pairs at once, on the GPU: for each of our archetypes with enough games, every game is
weighted by its opponent list's cosine similarity to the target list (kernel exp((s - 1) / tau)), and the ridge
regression of the result on our centred card counts (play/draw and land count as covariates, penalty scaled by the
mean weight as in the single-target tool) is solved for every target list in one batched solve.

*** EVERY COEFFICIENT CARRIES ITS NOISE: CLUSTER-ROBUST BY OUR LIST. *** A card a few lists of ours play is identified
by those few lists alone, and they differ in everything else too; a per-game variance would call it precise. The
sandwich variance A^-1 (sum over our lists of s_l s_l') A^-1, with s_l the list's weighted score X' w e, is what the
coefficient's se is, and the board distils the coefficient shrunk by it (beta * beta^2 / (beta^2 + se^2)).

Written as an npz: per archetype, its varying cards (the coefficients' columns) and, per target list, the
coefficients, their cluster-robust se and the effective sample size (Kish). The sideboarder's warm start distils this table (tools/train_sideboarder.py).

    .venv\\Scripts\\python.exe -m tools.kernel_elephant_table --corpora "data/az/c_pool50_c*" \\
        --out data/constructed/std_frf_2015/kernel_elephant_tau010.npz
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.train_sideboarder import FMT, read_75  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", required=True)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--ridge", type=float, default=50.0)
    ap.add_argument("--min-games", type=int, default=1000, help="observations an archetype of ours needs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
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
                obs.append((dk[s], dk[1 - s], 1.0 if s == 0 else 0.0, 1.0 if w == s else 0.0))
    all_lists = sorted({o[0] for o in obs} | {o[1] for o in obs})
    lists = {d: read_75(FMT / "dck" / f"{d}.dck") for d in all_lists}
    # every list as a target: unit main-deck count vectors
    ocards = sorted({c for d in all_lists for c in lists[d]})
    oc = {c: j for j, c in enumerate(ocards)}
    V = np.zeros((len(all_lists), len(ocards)), np.float32)
    for i, d in enumerate(all_lists):
        for c, (mn, _) in lists[d].items():
            V[i, oc[c]] = mn
    V /= np.linalg.norm(V, axis=1, keepdims=True).clip(min=1e-9)
    Vt = torch.from_numpy(V).to(dev)
    li = {d: i for i, d in enumerate(all_lists)}
    by_f: dict[str, list] = {}
    for o in obs:
        by_f.setdefault(arch.get(o[0], "?"), []).append(o)
    out = {"targets": np.array(all_lists), "tau": a.tau, "ridge": a.ridge}
    archs = []
    for f, rows in sorted(by_f.items(), key=lambda kv: -len(kv[1])):
        if len(rows) < a.min_games or f == "?":
            continue
        ours = sorted({o[0] for o in rows})
        cards = sorted({c for d in ours for c in lists[d] if not is_land.get(c, False)})
        M = np.array([[lists[d].get(c, [0, 0])[0] for c in cards] for d in ours], np.float64)
        vary = M.std(0) > 0
        if not vary.any():
            continue
        C = M[:, vary]
        cn = [c for c, v in zip(cards, vary) if v]
        lands = np.array([sum(v[0] for c, v in lists[d].items() if is_land.get(c, False)) for d in ours], np.float64)
        oi = {d: i for i, d in enumerate(ours)}
        D = np.array([oi[o[0]] for o in rows])
        D_t = torch.as_tensor(D, device=dev)
        P = torch.as_tensor(np.array([li[o[1]] for o in rows]), device=dev)
        play = np.array([o[2] for o in rows])
        y = torch.as_tensor(np.array([o[3] for o in rows]), device=dev, dtype=torch.float64)
        X = torch.as_tensor(np.column_stack([np.ones(len(rows)), play - play.mean(), lands[D] - lands.mean(),
                                             C[D] - C.mean(0)]), device=dev, dtype=torch.float64)
        p = X.shape[1]
        pen = torch.as_tensor(np.r_[0.0, 0.0, 0.0, np.full(len(cn), a.ridge)], device=dev, dtype=torch.float64)
        # the weighted sums in float32 (a large archetype's n x p^2 block in float64 does not fit), the solve in float64
        XX = (X.unsqueeze(2) * X.unsqueeze(1)).reshape(len(rows), p * p).float()   # n x p^2
        Xy = (X * y.unsqueeze(1)).float()
        coefs, ses, ess = [], [], []
        for s in range(0, len(all_lists), 256):                                     # targets in blocks
            sim = Vt[P] @ Vt[s:s + 256].T                                            # n x T
            w = torch.exp((sim - 1.0) / a.tau)
            A = (w.T @ XX).double().reshape(-1, p, p) + torch.diag_embed(pen.unsqueeze(0) * w.double().mean(0).unsqueeze(1))
            b = (w.T @ Xy).double()
            w = w.double()
            beta = torch.linalg.solve(A, b.unsqueeze(2)).squeeze(2)                # T x p
            # cluster-robust variance by our list: per target, s_l = sum over the list's games of w e x
            e = y.unsqueeze(1) - X @ beta.T                                          # n x T residuals
            we = (w * e).float()                                                      # n x T
            S = torch.zeros(len(ours), we.shape[1], p, device=dev)
            S.index_add_(0, D_t, we.unsqueeze(2) * X.float().unsqueeze(1))           # lists x T x p
            meat = torch.einsum("ltp,ltq->tpq", S, S).double()
            Ainv = torch.linalg.inv(A)
            var = torch.diagonal(Ainv @ meat @ Ainv, dim1=1, dim2=2)
            coefs.append(beta[:, 3:].float().cpu().numpy())
            ses.append(var[:, 3:].clamp(min=0).sqrt().float().cpu().numpy())
            ess.append((w.sum(0) ** 2 / (w ** 2).sum(0)).float().cpu().numpy())
        k = len(archs)
        out[f"a{k}_cards"] = np.array(cn)
        out[f"a{k}_coef"] = np.concatenate(coefs)                                   # targets x cards
        out[f"a{k}_ess"] = np.concatenate(ess)
        out[f"a{k}_se"] = np.concatenate(ses)
        out[f"a{k}_lists"] = np.array(ours)
        archs.append(f)
        print(f"{f}: {len(rows):,} games, {len(ours)} lists, {len(cn)} varying cards, {len(all_lists)} targets  "
              f"({time.time() - t0:.0f}s)", flush=True)
    out["archetypes"] = np.array(archs)
    np.savez(a.out, **out)
    print(f"wrote {a.out}: {len(archs)} archetypes x {len(all_lists)} target lists", flush=True)


if __name__ == "__main__":
    sys.exit(main())
