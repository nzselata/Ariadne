"""Port a checkpoint across an APPEND-ONLY widening of the per-candidate or the per-card feature block.

The candidate block is Java-owned and grows by appending (see
`candidate-block-is-outside-the-layout-hash`), and `cand_feat` is concatenated LAST in
`PolicyValueNet.score_candidates`. So widening it from N to M adds M-N columns at the very END of
`candidate_scorer.0.weight`, and every other tensor keeps its shape.

*** ZEROING THE NEW COLUMNS MAKES THE PORT EXACT, NOT APPROXIMATE. *** The added features multiply
weights of zero, so the ported net computes bit-for-bit the same function as the original on any
input, whatever those features contain. The new slots then start at zero influence and are learned.
This is verified rather than asserted: the tool scores both nets on a corpus and refuses to write
unless the logits match.

*** IT WILL NOT INVENT WEIGHTS. *** Only a suffix-append to cand_feat is portable. A changed
scalar layout, a different hidden size, a reordered block or a NARROWING are all refused -- porting
those would mean guessing what the old weights meant, and a plausible wrong net is exactly what this
repo keeps paying for.

    tools/port_checkpoint.py --in gen038.pt --out gen038_308.pt --verify-corpus c_something

*** THE PER-CARD BLOCK WIDENS THE SAME WAY, IN THREE PLACES. *** Card features are appended to the card's embedding
wherever a card enters the net: card_proj's input (embedding, features), and the primary and secondary entities of
candidate_scorer's input (hidden, primary, secondary, two flags, candidate features). Zero columns go at the END of each
card-feature block, so every existing column keeps its weight and the new ones start at zero influence. Only those two
linear layers change, so the port is proven exactly by feeding each old and new layer the same input, the new columns
filled with noise (--verify-synthetic): no corpus in the new layout is needed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.candidate_layout import cand_feat_dim              # noqa: E402
from mtg_az.layout import LAYOUT_HASH                          # noqa: E402

KEY = "candidate_scorer.0.weight"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify-corpus", type=Path,
                    help="corpus to prove the ported net scores identically on. Skipping this "
                         "leaves the port unverified, which is the whole point of the tool.")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--random-init", type=int, default=None, metavar="SEED",
                    help="draw the appended candidate columns at random (seeded) instead of zero: for columns that are "
                         "nonzero on one decision only, where the point is to MOVE that decision's probabilities off a "
                         "learned certainty; every row on which they are zero still scores exactly as before")
    ap.add_argument("--init-columns", type=Path, default=None,
                    help="a .npy of the appended columns' weights (rows x appended), e.g. fitted on recorded decisions so "
                         "the decision they describe starts uncertain; every row on which they are zero still scores "
                         "exactly as before")
    ap.add_argument("--init-scale", type=float, default=1.0,
                    help="with --random-init: U(-b, b), b = scale / sqrt(fan_in), nn.Linear's default at scale 1")
    args = ap.parse_args()

    pl = torch.load(args.src, map_location="cpu", weights_only=False)
    old = int(pl.get("cand_feat_dim", -1))
    new = cand_feat_dim()
    if old < 0:
        raise SystemExit("%s records no cand_feat_dim; refusing to guess its layout." % args.src)
    from mtg_az.encoding import CARD_FEAT_DIM
    cf_old = int(pl.get("card_feat_dim", -1))
    if cf_old < 0:
        raise SystemExit("%s records no card_feat_dim; refusing to guess its layout." % args.src)
    if cf_old != CARD_FEAT_DIM:
        port_card_feats(pl, cf_old, CARD_FEAT_DIM, old, new, args)
        return
    if old == new:
        raise SystemExit("%s is already %d wide -- nothing to port." % (args.src, new))
    if old > new:
        raise SystemExit(
            "%s is %d wide and the encoder is %d: this is a NARROWING. Dropping columns would "
            "discard trained weights whose features still exist; refusing." % (args.src, old, new))

    sd = pl["model_state_dict"]
    w = sd[KEY]
    grow = new - old
    if w.shape[1] <= grow:
        raise SystemExit("%s has shape %s, which cannot absorb a %d-column append."
                         % (KEY, tuple(w.shape), grow))
    wide = torch.zeros(w.shape[0], w.shape[1] + grow, dtype=w.dtype)
    wide[:, :w.shape[1]] = w                     # the appended columns stay ZERO -> same function
    if args.init_columns is not None:
        cols = torch.from_numpy(np.load(args.init_columns)).to(w.dtype)
        if tuple(cols.shape) != (w.shape[0], grow):
            raise SystemExit("--init-columns is %s, the append is %s; refusing." % (tuple(cols.shape), (w.shape[0], grow)))
        wide[:, w.shape[1]:] = cols
        print("appended columns from %s (|w| max %.3f)" % (args.init_columns, float(cols.abs().max())))
    elif args.random_init is not None:
        # *** RANDOM, NOT ZERO, ON PURPOSE (--random-init). *** Rows where the new columns are zero still score
        # exactly as before -- the old columns are untouched -- and only the decisions that set them move.
        b = args.init_scale / float(wide.shape[1]) ** 0.5
        g = torch.Generator().manual_seed(args.random_init)
        wide[:, w.shape[1]:] = (torch.rand(w.shape[0], grow, generator=g, dtype=torch.float64) * 2 - 1).to(w.dtype) * b
        x = torch.randn(64, w.shape[1], generator=g, dtype=torch.float64)
        xz = torch.cat([x, torch.zeros(64, grow, dtype=torch.float64)], dim=1)
        worst = float((x @ w.double().T - xz @ wide.double().T).abs().max())
        print("random init: seed %d, bound %.5f; rows with the new columns zero differ by at most %.3e"
              % (args.random_init, b, worst))
        if worst > 1e-9:
            raise SystemExit("the old columns changed under the random init; refusing.")
    sd[KEY] = wide

    # *** ADAM'S MOMENTS MUST BE WIDENED TOO, or the first optimiser step throws. ***
    # load_state_dict does not validate shapes; the mismatch surfaces inside step() as a RuntimeError
    # on a tensor op, long after the cause. Zeroing the appended columns' moments is the standard
    # cold start for a fresh parameter -- with m and v both zero the first update is
    # lr*(1-beta1)/sqrt(1-beta2) ~= 3.2*lr in magnitude, exactly what a freshly initialised weight
    # gets. The slot is found by SHAPE rather than by index, because the optimiser state is keyed by
    # parameter position and this file must not assume that ordering.
    opt = pl.get("optimizer_state_dict")
    patched = 0
    if opt and opt.get("state"):
        for slot in opt["state"].values():
            for mk, mv in list(slot.items()):
                if hasattr(mv, "shape") and tuple(mv.shape) == tuple(w.shape):
                    big = torch.zeros(w.shape[0], w.shape[1] + grow, dtype=mv.dtype)
                    big[:, :w.shape[1]] = mv
                    slot[mk] = big
                    patched += 1
    print("optimiser moments widened: %d tensor(s)" % patched)
    if opt and opt.get("state") and patched == 0:
        raise SystemExit("the checkpoint carries optimiser state but NO moment matched %s's shape "
                         "%s. Writing it would leave Adam with mismatched moments, which throws at "
                         "the first step." % (KEY, tuple(w.shape)))

    pl["cand_feat_dim"] = new
    if "layout_hash" in pl:
        pl["layout_hash"] = LAYOUT_HASH
    print("%s: %s %s -> %s   (%d appended columns, %s)"
          % (args.src.name, KEY, tuple(w.shape), tuple(wide.shape), grow,
             "from " + args.init_columns.name if args.init_columns is not None
             else "zero-initialised" if args.random_init is None else "random, seed %d" % args.random_init))

    if args.verify_corpus is not None and args.random_init is None and args.init_columns is None:
        from mtg_az.rnad_corpus import RnadCorpus
        from mtg_az.rnad_feed import NetFeed
        from tools.train_rnad import build_net, heads
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        c = RnadCorpus(args.verify_corpus, expect_layout_hash=LAYOUT_HASH)
        feed = NetFeed(torch, dev, c, args.matrix)
        net = build_net(c, feed, dev, pl["trunk_depth"], pl["hidden_dim"])
        net.load_state_dict(sd)
        net.eval()
        rows = np.arange(0, len(c), max(1, len(c) // 3000))
        worst = 0.0
        n = 0
        with torch.no_grad():
            for b in c.iter_batches(rows, 512, shuffle=False):
                d = b.to_torch(torch, dev)
                m = d["cand_mask"]
                lg = heads(net, feed, d)[0]
                # The ported net must ignore the appended block entirely: zeroing it changes
                # nothing, because its weights are zero. That is the property being verified.
                d2 = dict(d)
                cf = d["cand_feat"].clone()
                cf[..., old:] = 0.0
                d2["cand_feat"] = cf
                lg2 = heads(net, feed, d2)[0]
                worst = max(worst, float((lg - lg2).abs().max()))
                n += len(b.row)
        print("verified on %d rows: max |logit difference| when the appended block is zeroed = %.3e"
              % (n, worst))
        if worst > 1e-6:
            raise SystemExit("the ported net RESPONDS to the appended block; it is not a faithful "
                             "port. Refusing to write.")

    torch.save(pl, args.out)
    print("wrote %s" % args.out)


def _insert(w: torch.Tensor, at: list[tuple[int, int]]) -> torch.Tensor:
    """Columns of {w} with {n} zero columns inserted before old column {i}, for each (i, n), positions in OLD indices."""
    cols = []
    prev = 0
    for i, n in sorted(at):
        cols.append(w[:, prev:i])
        cols.append(torch.zeros(w.shape[0], n, dtype=w.dtype))
        prev = i
    cols.append(w[:, prev:])
    return torch.cat(cols, dim=1)


def port_card_feats(pl: dict, cf_old: int, cf_new: int, cand_old: int, cand_new: int, args) -> None:
    """The per-card block (and, with it, any candidate append) widened; see the module docstring."""
    if cf_new < cf_old or cand_new < cand_old:
        raise SystemExit("a NARROWING (card %d -> %d, candidate %d -> %d); refusing." % (cf_old, cf_new, cand_old, cand_new))
    sd = pl["model_state_dict"]
    g, gk = cf_new - cf_old, cand_new - cand_old
    cp = sd["card_proj.0.weight"]
    card_dim = cp.shape[1] - cf_old
    cs = sd[KEY]
    hidden = cs.shape[1] - 2 * (card_dim + cf_old) - 2 - cand_old
    if hidden <= 0 or hidden != int(pl.get("hidden_dim", hidden)):
        raise SystemExit("%s is %s: not [hidden | primary | secondary | 2 flags | candidate] at card_dim %d; "
                         "refusing to guess." % (KEY, tuple(cs.shape), card_dim))
    ent = card_dim + cf_old
    plan = {
        "card_proj.0.weight": [(cp.shape[1], g)],
        KEY: [(hidden + ent, g), (hidden + 2 * ent, g), (cs.shape[1], gk)],
    }
    old_w = {k: sd[k].clone() for k in plan}
    for k, at in plan.items():
        sd[k] = _insert(sd[k], at)
    opt = pl.get("optimizer_state_dict")
    patched = 0
    if opt and opt.get("state"):
        for slot in opt["state"].values():
            for mk, mv in list(slot.items()):
                for k, at in plan.items():
                    if hasattr(mv, "shape") and tuple(mv.shape) == tuple(old_w[k].shape):
                        slot[mk] = _insert(mv, at)
                        patched += 1
    print("optimiser moments widened: %d tensor(s)" % patched)
    # *** PROVE IT. *** The same input through the old and the new layer, the new columns filled with noise:
    # the outputs must agree, or the inserted columns are not where the features land.
    rng = torch.Generator().manual_seed(0)
    worst = 0.0
    for k, at in plan.items():
        x_old = torch.randn(64, old_w[k].shape[1], generator=rng, dtype=torch.float64)
        x_new = _insert(x_old, at)
        mask = _insert(torch.zeros_like(x_old), at) == 0
        noise = torch.randn(x_new.shape, generator=rng, dtype=torch.float64)
        ins = _insert(torch.ones_like(x_old), [(i, n) for i, n in at]) == 0
        x_new = torch.where(ins, noise, x_new)
        y_old = x_old @ old_w[k].double().T
        y_new = x_new @ sd[k].double().T
        worst = max(worst, float((y_old - y_new).abs().max()))
        print("%s: %s -> %s" % (k, tuple(old_w[k].shape), tuple(sd[k].shape)))
    print("verified: max |output difference| with noise in every inserted column = %.3e" % worst)
    if worst > 1e-9:
        raise SystemExit("the ported layers RESPOND to the inserted columns; not a faithful port. Refusing to write.")
    pl["card_feat_dim"] = cf_new
    pl["cand_feat_dim"] = cand_new
    pl["layout_hash"] = LAYOUT_HASH
    torch.save(pl, args.out)
    print("wrote %s (card %d -> %d, candidate %d -> %d)" % (args.out, cf_old, cf_new, cand_old, cand_new))


if __name__ == "__main__":
    main()
