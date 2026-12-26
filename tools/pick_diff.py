"""What did one generation of training change about the drafter's PICKS, on identical packs?

Observational cross-generation comparisons confound the net with the packs it saw. This scores TWO
drafter checkpoints over ONE recorded corpus -- same packs, same pool states, same candidate sets --
so every difference is the net.

*** IT CARRIES ITS OWN POSITIVE CONTROL, AND WILL NOT REPORT WITHOUT IT. ***
A generation's corpus was sampled from the PREVIOUS generation's net (gen N's draft ran on the nets
exported after training gen N-1), so scoring that corpus with `--net-a nets/g<N-1>` must reproduce mu
to float precision. That is the pi/mu == 1 check from tools/check_draft_state.py, and it is the only
thing standing between this tool and the costliest bug class in the repo -- serving a net
differently than it was trained. If the control fails the
numbers below are meaningless and the tool says so instead of printing them.

The breakdown answers "early speculation or late indiscipline?": every changed pick is bucketed by
position WITHIN its pack (pick_index % 15 -- pick_index is GLOBAL 0..43 and reading it as
within-pack is a mistake made here before), and by whether the newly preferred card is on the
pool's top-2 colours and what its residual is worth.

    .venv\\Scripts\\python.exe -m tools.pick_diff --corpus-gen g029 \\
        --net-a data/az/p5/nets/g028/drafter.pt --net-b data/az/p5/nets/g029/drafter.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys                                                              # noqa: E402
sys.path.insert(0, str(ROOT))
from mtg_deckbuild.draft_net import DraftNet                            # noqa: E402
from tools.draft_state import DraftBatcher, load_columns, load_universe  # noqa: E402
from tools.card_play_rates import card_colours                          # noqa: E402
from tools.train_draft_rnad import row_batches                          # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
PARITY_TOL = 2e-3


def load_net(p: Path, device):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    net = DraftNet(static_dim=ck["static_dim"], d_model=ck["d_model"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval()


def logp_all(net, batcher, n: int, device, batch: int, want=None):
    """(argmax candidate slot, logp of the RECORDED pick, p_want) for every row. `want` (n, K) holds each named card's
    candidate slot in each row, -1 where it was not offered; p_want (n, K) is its probability there, NaN elsewhere."""
    best = np.zeros(n, dtype=np.int64)
    lp_taken = np.zeros(n)
    p_want = None if want is None else np.full(want.shape, np.nan)
    # row_batches groups by absent_key: a batch cannot mix rows where the ACTOR applied the
    # seen/sequence modules with rows where it skipped them, or some rows are computed as a
    # DIFFERENT FUNCTION than the one that produced them. Naive slicing trips the assert.
    with torch.no_grad():
        for rows in row_batches(batcher, n, batch):
            state, legal, idx = batcher.batch(rows, device)
            logits, _ = net(**state)
            masked = logits.masked_fill(legal <= 0, float("-inf"))
            logp = torch.log_softmax(masked, dim=-1)
            best[rows] = masked.argmax(dim=-1).cpu().numpy()
            lp_taken[rows] = torch.gather(logp, 1, idx.unsqueeze(1)).squeeze(1).double().cpu().numpy()
            if want is not None:
                rr = np.asarray(rows)
                w = want[rr]                                                    # (b, K)
                pw = torch.gather(logp.exp(), 1, torch.as_tensor(np.maximum(w, 0), device=logp.device))
                p_want[rr] = np.where(w >= 0, pw.double().cpu().numpy(), np.nan)
    return best, lp_taken, p_want


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-gen", default="g029")
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5")
    ap.add_argument("--net-a", type=Path, required=True, help="the net that SAMPLED this corpus")
    ap.add_argument("--net-b", type=Path, required=True)
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sets", default=",".join(SETS),
                    help="the corpus's sets; a single-set run (a cube) keeps its corpus at <gen>/d")
    ap.add_argument("--cards", default="",
                    help="comma-separated card names: for each, A's and B's mean pick probability and argmax take rate "
                         "at the rows where it was offered")
    a = ap.parse_args()

    device = torch.device(a.device)
    uni = load_universe(a.universe, a.matrix)
    netA, netB = load_net(a.net_a, device), load_net(a.net_b, device)

    agree = changed = total = 0
    rows_out = []
    parity_worst = 0.0
    sets = [x.strip() for x in a.sets.split(",") if x.strip()]
    named = [x.strip() for x in a.cards.split(",") if x.strip()]
    per_card = {nm: [0, 0.0, 0.0, 0, 0] for nm in named}      # offered, sum pA, sum pB, argmax A, argmax B
    for st in sets:
        cdir = next((p for p in (a.work / a.corpus_gen / st / "s0" / "d",
                                 a.work / a.corpus_gen / st / "d",
                                 *((a.work / a.corpus_gen / "d",) if len(sets) == 1 else ())) if p.exists()), None)
        if cdir is None:
            continue
        cols = load_columns(cdir)
        fmt = json.loads((cdir / "format.json").read_text())
        u = uni[fmt["set"]]
        names, colours = u.names, card_colours(u.names)
        res = np.asarray(u.statics).reshape(-1, u.static_dim)[:, u.static_dim - 1]     # the residual: LAST column
        n = len(cols["mu"])
        batcher = DraftBatcher(cols, fmt, u, device)

        coff = np.concatenate([[0], np.cumsum(cols["n_cand"].astype(np.int64))])
        lower = {nm.lower(): i for i, nm in enumerate(names)}
        here = [nm for nm in named if nm.lower() in lower]
        for nm in named:
            if nm not in here:
                print(f"  ({nm}: not in {fmt['set']}'s universe)")
        # each named card's candidate slot in each row, in one vectorised pass over the flat candidate column
        cc = np.asarray(cols["cand_card"]).astype(np.int64)
        row_of = np.repeat(np.arange(n), cols["n_cand"].astype(np.int64))
        slot_of = np.arange(len(cc)) - coff[row_of]
        want = np.full((n, max(len(here), 1)), -1, dtype=np.int64)
        for k, nm in enumerate(here):
            hit = np.flatnonzero(cc == lower[nm.lower()])
            want[row_of[hit][::-1], k] = slot_of[hit][::-1]              # first occurrence in a row wins

        bestA, lpA, pA = logp_all(netA, batcher, n, device, a.batch, want)
        bestB, _, pB = logp_all(netB, batcher, n, device, a.batch, want)
        for k, nm in enumerate(here):
            rw = np.flatnonzero(want[:, k] >= 0)
            c = per_card[nm]
            c[0] += len(rw)
            c[1] += float(pA[rw, k].sum())
            c[2] += float(pB[rw, k].sum())
            c[3] += int((bestA[rw] == want[rw, k]).sum())
            c[4] += int((bestB[rw] == want[rw, k]).sum())

        # *** THE CONTROL. *** netA sampled this corpus, so pi_A must equal mu on every row.
        ratio = np.exp(lpA) / np.clip(cols["mu"].astype(np.float64), 1e-12, None)
        parity_worst = max(parity_worst, float(np.abs(ratio - 1.0).max()))

        key = cols["pod"].astype(np.int64) * 8 + cols["seat"]
        for k in np.unique(key):
            rws = np.flatnonzero(key == k)
            rws = rws[np.argsort(cols["pick_index"][rws], kind="stable")]
            cnt = np.zeros(5)
            for r in rws:
                cand = cols["cand_card"][coff[r]:coff[r] + int(cols["n_cand"][r])]
                ca, cb = int(cand[bestA[r]]), int(cand[bestB[r]])
                total += 1
                if ca == cb:
                    agree += 1
                else:
                    changed += 1
                    top2 = np.argsort(-cnt)[:2] if cnt.sum() > 0 else np.array([0, 1])
                    onA = bool(colours[ca][top2].any()) if colours[ca].any() else True
                    onB = bool(colours[cb][top2].any()) if colours[cb].any() else True
                    rows_out.append(dict(
                        pack_pick=int(cols["pick_index"][r]) % 15,   # GLOBAL 0..43 -> within-pack
                        established=cnt.sum() > 0, onA=onA, onB=onB,
                        resA=float(res[ca]), resB=float(res[cb]),
                        nameA=names[ca], nameB=names[cb]))
                cnt += colours[int(cand[int(cols["chosen"][r])])]

    print(f"PARITY CONTROL: worst |pi_A/mu - 1| = {parity_worst:.2e}  (tol {PARITY_TOL:g})")
    if parity_worst > PARITY_TOL:
        print("  *** CONTROL FAILED -- net-a does not reproduce the corpus it supposedly sampled.")
        print("  *** Either --net-a is the wrong checkpoint or the state rebuild has drifted.")
        print("  *** NOT reporting the diff: it would be measuring my own serving bug.")
        return
    print(f"  OK -- net-a reproduces mu, so differences below are the net.\n")

    print(f"rows {total}   same pick {agree} ({agree/total*100:.1f}%)   CHANGED {changed} ({changed/total*100:.1f}%)")
    if named:
        print(f"\n  {'card':22s} {'offered':>8s} {'mean p A':>9s} {'mean p B':>9s} {'top pick A':>11s} {'top pick B':>11s}")
        for nm in named:
            k, sa, sb, ta, tb = per_card[nm]
            if k:
                print(f"  {nm:22s} {k:8d} {sa / k:9.3f} {sb / k:9.3f} {ta / k:10.1%} {tb / k:10.1%}")
    if not rows_out:
        return
    R = rows_out
    def pct(f): return 100.0 * sum(1 for r in R if f(r)) / len(R)
    print(f"\nOf the {len(R)} changed picks:")
    print(f"  B prefers an OFF-colour card where A was on-colour : {pct(lambda r: r['onA'] and not r['onB']):5.1f}%")
    print(f"  B prefers an ON-colour card where A was off-colour : {pct(lambda r: not r['onA'] and r['onB']):5.1f}%")
    print(f"  both on-colour {pct(lambda r: r['onA'] and r['onB']):5.1f}%   both off {pct(lambda r: not r['onA'] and not r['onB']):5.1f}%")
    dr = np.array([r["resB"] - r["resA"] for r in R])
    print(f"  residual of B's card minus A's: mean {dr.mean():+.4f}  median {np.median(dr):+.4f}")
    print(f"\n  EARLY SPECULATION vs LATE INDISCIPLINE -- by position within the pack:")
    print(f"  {'pack pick':>10s} {'changed':>8s} {'B goes off-colour':>18s} {'mean d(residual)':>17s}")
    for lo, hi, lab in ((0, 2, "1-3"), (3, 7, "4-8"), (8, 14, "9-15")):
        sub = [r for r in R if lo <= r["pack_pick"] <= hi]
        if not sub:
            continue
        off = 100.0 * sum(1 for r in sub if r["onA"] and not r["onB"]) / len(sub)
        d = float(np.mean([r["resB"] - r["resA"] for r in sub]))
        print(f"  {lab:>10s} {len(sub):8d} {off:17.1f}% {d:+17.4f}")
    print("\n  most common cards B newly prefers:")
    from collections import Counter
    for nm, c in Counter(r["nameB"] for r in R).most_common(10):
        print(f"    {c:5d}  {nm}")
    # the other side of the same changed picks: what A takes there (A sampled the corpus, so with A the newer net
    # this is what training moved TOWARD; the list above is what it moved away from)
    print("\n  most common cards A takes where B does not:")
    for nm, c in Counter(r["nameA"] for r in R).most_common(10):
        print(f"    {c:5d}  {nm}")



if __name__ == "__main__":
    main()
