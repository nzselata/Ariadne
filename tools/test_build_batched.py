"""Assert ``build_decks_batched`` is a STRICT refactor of looping ``build_deck``.

The batched builder exists so that scoring a whole draft pack costs `target_size` forwards instead
of `pack_size * target_size`. That saving is only worth anything if the decks come out the same, so
this is an equality test, not a similarity test: same deck dict, same land count, same everything.

WHAT IS AND IS NOT ASSERTED
  - Deck dicts must be EQUAL for the deterministic decodes (proportional, apportion, hybrid, and
    argmax-at-temperature-0). No tolerance. A mismatch means the batching is wrong.
  - LOGITS are not asserted equal. The batched path puts every pool on one union candidate axis and
    masks the slots a given pool does not own, so attention sums over a longer (zero-weighted) key
    axis and can differ in the last ulp. That may not change any argmax; if it ever does, the deck
    comparison is what catches it, and the honest fix is to look, not to add a tolerance.
  - decode="sample" is skipped. One batched multinomial over (N,P) consumes the generator
    differently from N sequential draws, so the two agree only in distribution.

Pools are REAL: taken from a DraftPickStore, and shaped exactly like the intended consumer's --
one base pool at some pick plus one row per pack candidate, all differing by a single card.

    .venv/Scripts/python.exe -m tools.test_build_batched --sets DSK --n-picks 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.build import BatchedPoolEncoder, build_deck, build_decks_batched
from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft_stream import DraftPickStore
from mtg_deckbuild.encoding import limited_pool_encoder
from mtg_deckbuild.net import DeckBuilderNet, load_compatible_state_dict

DETERMINISTIC_DECODES = ("proportional", "apportion", "hybrid", "argmax")


def candidate_pools(pick: dict) -> list[dict[str, int]]:
    """base pool + one row per pack candidate -- the shape ``deck_value_advantage`` builds."""
    base = dict(pick["pool_before"])
    out = [dict(base)]
    for c in pick["pack"]:
        p = dict(base)
        p[c] = p.get(c, 0) + 1
        out.append(p)
    return out


def load_net(path: Path, static_dim: int, device, seed: int = 0) -> tuple[DeckBuilderNet, str]:
    """A real checkpoint if one is current, otherwise a seeded random init.

    Random init is a perfectly good test subject here -- the question is whether two code paths
    agree given the same weights, not whether the weights are good -- but a trained net is the more
    honest smoke test because its logits are sharply peaked, which is where an off-by-one in the
    candidate axis would actually change a pick.
    """
    torch.manual_seed(seed)
    net = DeckBuilderNet(static_dim=static_dim, d_model=256).to(device)
    tag = f"random init (seed {seed})"
    if path and Path(path).exists():
        payload = torch.load(path, map_location=device, weights_only=False)
        if int(payload["static_dim"]) == static_dim:
            net = DeckBuilderNet(static_dim=static_dim,
                                 d_model=int(payload.get("d_model", 256))).to(device)
            skipped = load_compatible_state_dict(net, payload["model_state_dict"])
            tag = f"{Path(path).name}" + (f" ({len(skipped)} tensors skipped!)" if skipped else "")
        else:
            print(f"  NOTE: {path} has static_dim={payload['static_dim']} != {static_dim}; "
                  f"falling back to random init")
    net.eval()
    return net, tag


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick-store", type=Path, default=ROOT / "data/deckbuild/pickstore_full")
    ap.add_argument("--sets", nargs="*", default=["DSK"])
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--embed-matrix", type=Path, default=ROOT / "data/az/card_embeddings.bin")
    ap.add_argument("--builder", type=Path, default=ROOT / "data/deckbuild/db_ar.pt")
    ap.add_argument("--n-picks", type=int, default=4, help="distinct picks to test")
    ap.add_argument("--min-pool", type=int, default=23,
                    help="only test picks whose pool can already fill a 23-spell deck")
    ap.add_argument("--target-size", type=int, default=40)
    ap.add_argument("--decodes", nargs="*", default=list(DETERMINISTIC_DECODES))
    ap.add_argument("--device", default="cpu",
                    help="cpu by default: this is a correctness test, not a throughput one, and it "
                         "must not fight a training run for the GPU")
    args = ap.parse_args()

    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)
    static_dim = embedder.dim + features.dim

    store = DraftPickStore(args.pick_store, sets=args.sets)
    sc = store.sets[0]
    net, tag = load_net(args.builder, static_dim, device)
    print(f"builder: {tag}   set: {sc}   device: {device}")

    rows = [features.resolve_name(n) for n in store.universe_names(sc)]
    rows = [np.concatenate([embedder.embed_name(n).detach().cpu().numpy().astype(np.float32),
                            np.asarray(features.vector(n), dtype=np.float32)])
            for n in rows if n is not None]
    format_static = torch.from_numpy(np.stack(rows)).to(device).unsqueeze(0)

    picks = []
    for traj in store.iter_trajectories(sc):
        for p in traj["picks"]:
            if sum(p["pool_before"].values()) >= args.min_pool and len(p["pack"]) >= 3:
                picks.append(p)
                break
        if len(picks) >= args.n_picks:
            break
    if not picks:
        print("no eligible picks found -- lower --min-pool or pick another set")
        return 2

    failures = 0
    for decode in args.decodes:
        temp = 0.0 if decode == "argmax" else 1.0
        n_pools = n_match = 0
        for pi, pick in enumerate(picks):
            pools = candidate_pools(pick)
            benc = BatchedPoolEncoder(embedder, features, pools, device, quiet=True)
            bdecks, _ = build_decks_batched(net, benc, target_size=args.target_size,
                                            temperature=temp, decode=decode,
                                            format_static=format_static, skill=0.55,
                                            is_traditional=0.0)
            for row, pool in enumerate(pools):
                enc = limited_pool_encoder(embedder, features, pool, device)
                sdeck, _ = build_deck(net, enc, target_size=args.target_size, temperature=temp,
                                      decode=decode, format_static=format_static, skill=0.55,
                                      is_traditional=0.0)
                n_pools += 1
                if sdeck == bdecks[row]:
                    n_match += 1
                else:
                    failures += 1
                    only_s = {k: v for k, v in sdeck.items() if bdecks[row].get(k) != v}
                    only_b = {k: v for k, v in bdecks[row].items() if sdeck.get(k) != v}
                    print(f"  MISMATCH decode={decode} pick={pi} row={row} "
                          f"(|pool|={sum(pool.values())})\n"
                          f"    looped-only : {only_s}\n    batched-only: {only_b}")
        print(f"  decode={decode:<13} {n_match}/{n_pools} decks identical")

    print("\nPASS -- batched == looped on every deterministic decode" if not failures
          else f"\nFAIL -- {failures} deck(s) differ")
    return 1 if failures else 0


# --------------------------------------------------------------------------------------------
# pytest entry point.
#
# No bridge, but four large artifacts under data/ (pick store, catalog, embedding matrix, builder
# checkpoint). Those are gitignored, so a fresh checkout -- or a git WORKTREE, which does not get
# its own copy -- legitimately has none of them: SKIP in that case rather than fail, and let the
# `data_root` fixture find the tree wherever it lives.
#
# Marked `slow`: even at --n-picks 2 this is 2 picks x 4 decodes x ~16 pools of real deck builds.
# The pytest run uses the smallest sample that still exercises every decode, because the property
# under test (batched == looped) is not statistical -- one disagreeing pool is the whole signal.
# Run `python -m tools.test_build_batched --n-picks 6` for the fuller sweep.
# --------------------------------------------------------------------------------------------
pytestmark = pytest.mark.slow


def test_batched_deckbuild_equals_looped(monkeypatch):
    # THIS CHECKOUT's data/, not the conftest `data_root` fallback: MatrixEmbeddingTable resolves
    # its catalog from mtg_az/../data/catalog.json internally (embeddings._default_catalog), and
    # main() does not thread --catalog through to it. So the artifacts have to sit next to the code,
    # which they do not in a git worktree -- data/ is gitignored and lives only in the main tree.
    needed = {
        "pick store": ROOT / "data" / "deckbuild" / "pickstore_full",
        "catalog": ROOT / "data" / "catalog.json",
        "embedding matrix": ROOT / "data" / "az" / "card_embeddings.bin",
    }
    missing = [f"{k} ({v})" for k, v in needed.items() if not v.exists()]
    if missing:
        pytest.skip("missing artifacts: " + ", ".join(missing))
    monkeypatch.setattr(sys, "argv", [
        "tools.test_build_batched",
        "--pick-store", str(needed["pick store"]),
        "--catalog", str(needed["catalog"]),
        "--embed-matrix", str(needed["embedding matrix"]),
        "--builder", str(ROOT / "data" / "deckbuild" / "db_ar.pt"),  # optional: else random init
        "--n-picks", "2",
    ])
    rc = main()
    # 2 = "no eligible picks in this set". That is a property of the store, not of the code under
    # test, so it is inconclusive rather than a failure.
    if rc == 2:
        pytest.skip("no eligible picks in the store for the default set")
    assert rc == 0, "batched deck build disagreed with the looped build -- see the MISMATCH lines"


if __name__ == "__main__":
    raise SystemExit(main())
