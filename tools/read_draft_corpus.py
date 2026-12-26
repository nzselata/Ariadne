"""What is in a draft R-NaD corpus, and does it reconstruct the state the Java actor encoded?

Two jobs, and the second is the one that matters. The corpus stores the RAW decision -- which
universe cards were on offer, which slot was taken, at what probability -- and NOT the tensors the
net saw, because pool counts, recency and the seen set are all functions of the pick sequence.
That keeps the corpus small and, more importantly, keeps ONE encoder: Java's. The risk it creates
is that Python's reconstruction quietly disagrees with what Java actually fed the net, so this
tool rebuilds the pool state from the pick sequence and checks it against the seen columns Java
did record -- the one piece of derived state present on both sides.

    .venv\\Scripts\\python.exe -m tools.read_draft_corpus <corpus_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(d: Path) -> dict[str, np.ndarray]:
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(d.glob("*.npy"))}


def trajectories(cols: dict[str, np.ndarray]):
    """Yield (pod, seat, row_slice). Rows for one seat are contiguous by construction."""
    pod = np.asarray(cols["pod"]).ravel()
    seat = np.asarray(cols["seat"]).ravel()
    n = len(pod)
    start = 0
    for i in range(1, n + 1):
        if i == n or pod[i] != pod[start] or seat[i] != seat[start]:
            yield int(pod[start]), int(seat[start]), slice(start, i)
            start = i


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path)
    args = ap.parse_args()

    cols = load(args.corpus)
    fmt = json.loads((args.corpus / "format.json").read_text())
    n = len(np.asarray(cols["pod"]).ravel())
    print(f"{args.corpus}: {n} picks, set {fmt['set']}, U={fmt['universe_size']}, "
          f"static_dim={fmt['static_dim']}")
    print(f"  conditioning held fixed: skill={fmt['skill']} rank={fmt['rank']} "
          f"is_traditional={fmt['is_traditional']}")

    mu = np.asarray(cols["mu"]).ravel().astype(np.float64)
    n_cand = np.asarray(cols["n_cand"]).ravel().astype(np.int64)
    chosen = np.asarray(cols["chosen"]).ravel().astype(np.int64)
    share = np.asarray(cols["share"]).ravel().astype(np.float64)
    value = np.asarray(cols["value"]).ravel().astype(np.float64)

    fail = []
    # *** mu MUST BE POSITIVE AND AT MOST 1. *** v-trace divides by it. A zero is not a small
    # number, it is an inf or NaN several transforms downstream, with no line pointing back here.
    if not np.all(mu > 0):
        fail.append(f"{int((mu <= 0).sum())} rows have mu <= 0")
    if not np.all(mu <= 1.0 + 1e-6):
        fail.append(f"{int((mu > 1.0 + 1e-6).sum())} rows have mu > 1")
    # A NaN share is the placeholder for a pod that was never closed: rows with no outcome.
    if not np.all(np.isfinite(share)):
        fail.append(f"{int((~np.isfinite(share)).sum())} rows have no outcome (share is NaN)")
    if not np.all((chosen >= 0) & (chosen < n_cand)):
        fail.append("a chosen slot is outside its candidate block")

    # *** THE UNIFORM CHECK. *** At temperature 1 on a COLD net every logit is near-identical, so
    # mu should sit near 1/n_cand. It is not an assertion (a trained net is meant to move off
    # uniform) but it is the fastest way to see a policy that has collapsed or a mu that is being
    # written for the wrong action.
    uniform = 1.0 / n_cand
    dev = np.abs(mu - uniform) / uniform
    print(f"  mu: min {mu.min():.4f} median {np.median(mu):.4f} max {mu.max():.4f}")
    print(f"  |mu - 1/n_cand| / (1/n_cand): median {np.median(dev):.3f} max {dev.max():.3f}")
    print(f"  value: mean {value.mean():+.4f} sd {value.std():.4f}")
    print(f"  share: {np.unique(np.round(share, 4))[:8]}")

    # ---- trajectory shape ----
    traj = list(trajectories(cols))
    lens = np.array([t[2].stop - t[2].start for t in traj])
    pick_index = np.asarray(cols["pick_index"]).ravel().astype(np.int64)
    n_monotone = 0
    for _, _, sl in traj:
        p = pick_index[sl]
        if not np.all(np.diff(p) > 0):
            n_monotone += 1
    print(f"  {len(traj)} trajectories, {lens.min()}-{lens.max()} picks each")
    if n_monotone:
        # v-trace scans backwards over a trajectory; a non-monotone pick index means the rows are
        # not in decision order and it would bootstrap off the wrong successor state.
        fail.append(f"{n_monotone} trajectories are NOT in pick order")

    # ---- the reconstruction check ----
    # Rebuild the seen set from the packs and picks, and compare against what Java recorded. This
    # is the only derived quantity present on both sides, so it is the only one that can be
    # checked -- and it exercises the same walk a trainer must do to rebuild pool counts, recency
    # and the pick sequence.
    cand = np.asarray(cols["cand_card"]).ravel().astype(np.int64)
    seen_card = np.asarray(cols["seen_card"]).ravel().astype(np.int64)
    seen_count = np.asarray(cols["seen_count"]).ravel().astype(np.float64)
    seen_nnz = np.asarray(cols["seen_nnz"]).ravel().astype(np.int64)
    cand_off = np.concatenate([[0], np.cumsum(n_cand)])
    seen_off = np.concatenate([[0], np.cumsum(seen_nnz)])

    mismatches = 0
    checked = 0
    for _, _, sl in traj:
        seen = {}
        for r in range(sl.start, sl.stop):
            want = dict(zip(seen_card[seen_off[r]:seen_off[r + 1]].tolist(),
                            seen_count[seen_off[r]:seen_off[r + 1]].tolist()))
            got = {k: v for k, v in seen.items() if v > 0}
            if want != got:
                mismatches += 1
            checked += 1
            block = cand[cand_off[r]:cand_off[r + 1]]
            taken = int(block[chosen[r]])
            # Every card the pack offered and we did not take is passed. NOTE the corpus records
            # only the universe-resolvable candidates, so a booster's basic-land slot is absent
            # here exactly as it is absent from the net's candidate set.
            for c in block.tolist():
                if c != taken:
                    seen[c] = seen.get(c, 0.0) + 1.0
    print(f"  seen-set reconstruction: {checked} picks, {mismatches} mismatches")
    if mismatches:
        fail.append(f"{mismatches} picks reconstruct a different seen set than Java recorded")

    if fail:
        print("\nFAILED:")
        for f in fail:
            print("  - " + f)
        raise SystemExit(1)
    print("\ncorpus OK")


if __name__ == "__main__":
    main()
