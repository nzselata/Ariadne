"""Mint the GENERATION-0 net: an untrained actor, exported so self-play and training agree.

*** THE NET THAT PLAYS GENERATION 0 MUST BE THE NET GENERATION 0 TRAINS FROM. ***
v-trace corrects by `pi/mu`, where `mu` is the probability the ACTOR assigned to the action it
actually chose, recorded per row by the Java harness. If the loop starts self-play from whatever
`data/az/weights.bin` happens to hold and then lets the trainer build a fresh random net, `pi` and
`mu` are two unrelated random initialisations. The ratio is then not "slightly off-policy", it is
meaningless -- and nothing raises, because both nets are individually well formed. So the loop
mints once, exports, and hands the SAME checkpoint to the trainer as --init.

WHY IT NEEDS A CORPUS. Every shape the net takes comes from the corpus's own `format.json`
(num_zones, max_cards, num_lib_zones, scalars, card_feat_dim) plus the card matrix. Those are
written by the Java encoder, so re-deriving them from Python constants would reintroduce the exact
two-sided drift the port exists to remove -- one number transcribed by hand and every in-JVM
evaluation quietly becomes a different function. A two-game bootstrap run is cheaper than that
risk. Any corpus with a matching layout_hash will do; the loop uses a throwaway one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH                      # noqa: E402
from mtg_az.rnad_corpus import OPP_VIEWS, RnadCorpus       # noqa: E402
from mtg_az.rnad_feed import NetFeed                       # noqa: E402
from tools.train_rnad import build_net, save_checkpoint    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True,
                    help="any corpus with a matching layout_hash; only its SHAPES are read")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--opp-view", choices=OPP_VIEWS, default="recorded",
                    help="the view the net will train on; estimate_hand adds a third library zone")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    corpus = RnadCorpus(args.corpus, expect_layout_hash=LAYOUT_HASH, opp_view=args.opp_view)
    feed = NetFeed(torch, args.device, corpus, args.matrix)
    net = build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
    save_checkpoint(net, corpus, args, args.out, {"minted": True, "seed": args.seed})
    n = sum(p.numel() for p in net.parameters())
    print("minted %s: %d parameters, layout %s, matrix %s"
          % (args.out, n, LAYOUT_HASH, corpus.fmt.get("card_matrix")))


if __name__ == "__main__":
    main()
