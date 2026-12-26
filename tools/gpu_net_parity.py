"""Does the GPU gameplay net (mtg_az.gpu_net) compute the value the Java actor recorded for each corpus row?

Reads a Java-written corpus, rebuilds every sampled row's encoder input exactly as Net received it (card rows via the
corpus's own card table, library weights and tail), runs mtg_az.gpu_net.GpuGameNet on the weights that collected the
corpus, and compares tanh(logit) with the corpus's value column (Net.value at that decision). Prints the error
distribution, and whether each row's result is the same bits when its batch-mates change.

    .venv\\Scripts\\python.exe -m tools.gpu_net_parity --corpus data/az/c_p5pilot_g088 \\
        --weights checkpoints/p5pilot/gen087.bin --matrix data/az/card_matrix.bin --rows 4000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.gpu_net import Boards, GpuGameNet, file_digest  # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus  # noqa: E402
from mtg_az.rnad_feed import load_local_to_global  # noqa: E402


def boards_from_batch(bt, l2g: np.ndarray) -> Boards:
    """A corpus Batch as the raw arrays Net.encodeTrunkInput took."""
    g = lambda loc: l2g[np.clip(loc, 0, len(l2g) - 1)]
    n = len(bt.row)
    zf = bt.zone_feat.dense() if hasattr(bt.zone_feat, "dense") else None
    if zf is None:
        import torch
        zf = bt.zone_feat.to_torch(torch, "cpu").numpy()
    zf = zf.reshape(n, -1, zf.shape[-1])
    if bt.lib_h is not None:
        import torch
        lib_w = 1.0 + bt.lib_h.to_torch(torch, "cpu").numpy().reshape(n, -1)
    else:
        lib_w = np.ones(bt.lib_card.shape, dtype=np.float32)
    # zone slot weights (a collapsed zone's shared slots, CorpusWriter zone_w); always an array, so a reversed copy of
    # the batch reverses it too
    if getattr(bt, "zone_h", None) is not None:
        import torch
        zone_w = 1.0 + bt.zone_h.to_torch(torch, "cpu").numpy().reshape(n, -1)
    else:
        zone_w = np.ones(bt.zone_slot.shape, dtype=np.float32)
    sc_t = bt.scalars.to_torch(__import__("torch"), "cpu").numpy().reshape(n, -1)
    edges = [bt.edges[i, :int(bt.n_edges[i])] for i in range(n)]
    tails = []
    for i in range(n):
        if bt.lib_tail_idx is None or bt.lib_tail_idx[i, 0] < 0:
            tails.append(None)
            continue
        keep = bt.lib_tail_idx[i] >= 0
        tails.append((g(bt.lib_tail_idx[i][keep]), bt.lib_tail_p[i][keep]))
    return Boards(zone_idx=g(bt.zone_slot), zone_feat=zf.astype(np.float32), lib_idx=g(bt.lib_card),
                  lib_w=lib_w.astype(np.float32), scalars=sc_t.astype(np.float32), edges=edges, tails=tails,
                  mean_draws=[[] for _ in range(n)], zone_w=zone_w.astype(np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True, help="the .bin that collected the corpus")
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    corpus = RnadCorpus(a.corpus)
    want = None
    import json
    cj = a.corpus / "collected.json"
    if cj.exists():
        want = json.loads(cj.read_text(encoding="utf-8"))["key"].get("weights_sha256")
    got = file_digest(a.weights)
    if want and want != got:
        raise SystemExit(f"{a.weights} is sha256 {got[:16]}, the corpus was collected with {want[:16]}")
    net = GpuGameNet(a.weights, a.matrix)
    l2g = load_local_to_global(a.corpus / "card_table.txt")
    value = np.load(a.corpus / "value.npy", mmap_mode="r")
    rng = np.random.default_rng(a.seed)
    rows = np.sort(rng.choice(len(corpus), size=min(a.rows, len(corpus)), replace=False))
    print(f"{len(rows)} rows of {len(corpus)}; net hidden {net.hidden}, trunk in {net.trunk_in}, "
          f"scalars {net.scalar_dim}, edges {net.has_edges}", flush=True)

    errs, t_gpu, n_done, bits_same, bits_n = [], 0.0, 0, 0, 0
    for bt in corpus.iter_batches(rows, a.batch, shuffle=False):
        b = boards_from_batch(bt, l2g)
        t = time.perf_counter()
        logit, _ = net.forward(b)
        t_gpu += time.perf_counter() - t
        v = np.tanh(logit)
        ref = np.asarray(value[bt.row], dtype=np.float32)
        errs.append(np.abs(v - ref))
        # Batch invariance on real states: the same boards reversed -> every board has different batch-mates.
        rev = Boards(**{k: (getattr(b, k)[::-1].copy() if isinstance(getattr(b, k), np.ndarray)
                            else list(reversed(getattr(b, k)))) for k in b.__dataclass_fields__})
        logit_r, _ = net.forward(rev)
        bits_same += int((logit_r[::-1].view(np.int32) == logit.view(np.int32)).sum())
        bits_n += len(logit)
        n_done += len(logit)
        e = np.concatenate(errs)
        print(f"  {n_done} rows: |gpu - java| mean {e.mean():.2e} p99 {np.quantile(e, 0.99):.2e} max {e.max():.2e}; "
              f"same bits with other batch-mates {bits_same}/{bits_n}; {1e6 * t_gpu / n_done:.0f} us/board",
              flush=True)


if __name__ == "__main__":
    main()
