"""What is in a build R-NaD corpus, and does the stored prefix match the actions that produced it?

The builder's corpus stores, per step, the legal candidates, the chosen slot, mu, and the deck
prefix the decision was made in. The prefix is redundant -- it is just the first t actions tallied
-- and it is stored anyway because that redundancy is the check: if Python's tally of the actions
disagrees with the prefix Java recorded, the two sides disagree about what STATE each decision was
made in, which is the failure v-trace cannot see and cannot survive.

    .venv\\Scripts\\python.exe -m tools.read_build_corpus <corpus_dir>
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


def trajectories(pod: np.ndarray, seat: np.ndarray):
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

    c = load(args.corpus)
    fmt = json.loads((args.corpus / "format.json").read_text())
    pod = np.asarray(c["pod"]).ravel()
    seat = np.asarray(c["seat"]).ravel()
    step = np.asarray(c["step"]).ravel().astype(np.int64)
    n_cand = np.asarray(c["n_cand"]).ravel().astype(np.int64)
    chosen = np.asarray(c["chosen"]).ravel().astype(np.int64)
    mu = np.asarray(c["mu"]).ravel().astype(np.float64)
    value = np.asarray(c["value"]).ravel().astype(np.float64)
    share = np.asarray(c["share"]).ravel().astype(np.float64)
    deck_nnz = np.asarray(c["deck_nnz"]).ravel().astype(np.int64)
    cand = np.asarray(c["cand_card"]).ravel().astype(np.int64)
    deck_card = np.asarray(c["deck_card"]).ravel().astype(np.int64)
    deck_count = np.asarray(c["deck_count"]).ravel().astype(np.float64)

    n_cards = int(fmt["n_cards"])
    deck_size = int(fmt["deck_size"])
    print(f"{args.corpus}: {len(pod)} steps, set {fmt['set']}, "
          f"universe {fmt['universe_size']} = {n_cards} cards + {fmt['n_basics']} basics")

    fail = []
    if not np.all(mu > 0):
        fail.append(f"{int((mu <= 0).sum())} rows have mu <= 0")
    if not np.all(np.isfinite(share)):
        fail.append(f"{int((~np.isfinite(share)).sum())} rows have no outcome (share is NaN)")
    if not np.all((chosen >= 0) & (chosen < n_cand)):
        fail.append("a chosen slot is outside its candidate block")

    uniform = 1.0 / n_cand
    dev = np.abs(mu - uniform) / uniform
    print(f"  mu: min {mu.min():.4f} median {np.median(mu):.4f} max {mu.max():.4f}")
    print(f"  |mu - 1/n_cand| / (1/n_cand): median {np.median(dev):.3f} max {dev.max():.3f}")
    print(f"  n_cand: min {n_cand.min()} median {int(np.median(n_cand))} max {n_cand.max()}")
    print(f"  value: mean {value.mean():+.4f} sd {value.std():.4f}")

    cand_off = np.concatenate([[0], np.cumsum(n_cand)])
    deck_off = np.concatenate([[0], np.cumsum(deck_nnz)])

    traj = list(trajectories(pod, seat))
    lens = np.array([t[2].stop - t[2].start for t in traj])
    print(f"  {len(traj)} trajectories, {lens.min()}-{lens.max()} steps each")
    if not np.all(lens == deck_size):
        fail.append(f"a trajectory is not {deck_size} steps")

    # ---- the reconstruction check ----
    mismatches = 0
    land_counts = []
    for _, _, sl in traj:
        counts: dict[int, float] = {}
        if not np.all(np.diff(step[sl]) == 1) or step[sl][0] != 0:
            fail.append("a trajectory is not in step order")
            break
        for r in range(sl.start, sl.stop):
            want = dict(zip(deck_card[deck_off[r]:deck_off[r + 1]].tolist(),
                            deck_count[deck_off[r]:deck_off[r + 1]].tolist()))
            if want != {k: v for k, v in counts.items() if v > 0}:
                mismatches += 1
            block = cand[cand_off[r]:cand_off[r + 1]]
            taken = int(block[chosen[r]])
            counts[taken] = counts.get(taken, 0.0) + 1.0
        placed = sum(counts.values())
        if placed != deck_size:
            fail.append(f"a trajectory placed {placed} cards, not {deck_size}")
        # Basics are the slots at or beyond n_cards. This is a HEALTH readout, not a check: a
        # cold-started builder has no reason to know a limited deck wants ~17 lands, and the whole
        # point of putting it under the reward is that it loses with the decks it builds.
        land_counts.append(sum(v for k, v in counts.items() if k >= n_cards))
    print(f"  prefix reconstruction: {len(pod)} steps, {mismatches} mismatches")
    if mismatches:
        fail.append(f"{mismatches} steps reconstruct a different deck prefix than Java recorded")

    lc = np.array(land_counts)
    print(f"  BASICS PER DECK: mean {lc.mean():.1f}  range {lc.min()}-{lc.max()}  "
          f"(a human limited deck is ~17)")

    if fail:
        print("\nFAILED:")
        for f in fail:
            print("  - " + f)
        raise SystemExit(1)
    print("\ncorpus OK")


if __name__ == "__main__":
    main()
