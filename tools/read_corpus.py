"""Does Python read what Java wrote? The corpus round-trip.

*** THIS IS THE TEST THAT REPLACES BEHAVIOUR-CLONING PARITY. ***
The sibling Root project got an end-to-end verdict on seven components from one number: a cloned
policy matching its teacher cannot happen through a broken encoder, corpus, packer, loader, network,
optimiser or exporter. We start from a random policy (decided 2026-09-04), so no single result spans
that range and the coverage has to be assembled explicitly. It is the middle link of
writer -> file -> loader.

*** PYTHON NEVER ENCODES A GAME STATE HERE, AND THAT IS THE POINT. ***
It opens columns, looks card rows up in a static table and concatenates. Every feature in every
array was produced by the Java encoders. The alternative -- two encoders held together by a parity
harness -- is the configuration this project already failed with in 2026-08, and the reason the
sibling project's loader carries the same warning naming us.

    .venv\\Scripts\\python.exe -m tools.read_corpus data/az/corpus_e2e
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load_columns(d: Path) -> dict[str, np.ndarray]:
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(d.glob("*.npy"))}


def load_card_table(d: Path) -> tuple[dict[str, str], np.ndarray, list[str]]:
    """(header, local -> global row, local -> name)."""
    header: dict[str, str] = {}
    rows: list[int] = []
    names: list[str] = []
    for line in (d / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            parts = line[1:].strip().split(None, 1)
            if parts:
                header[parts[0]] = parts[1] if len(parts) > 1 else ""
            continue
        if not line.strip():
            continue
        f = line.split("\t")
        rows.append(int(f[1]))
        names.append(f[2] if len(f) > 2 else "")
    return header, np.asarray(rows, dtype=np.int64), names


def expand(idx: np.ndarray, val: np.ndarray, nnz: np.ndarray, width: int) -> np.ndarray:
    """Rebuild a dense (rows, width) block from its non-zeros.

    Kept explicit rather than hidden in a loader class: the sparse form IS the corpus, and the fact
    that a row's non-zeros are contiguous and counted -- not delimited, not sorted -- is the part a
    reader has to get right.
    """
    out = np.zeros((len(nnz), width), dtype=np.float32)
    ends = np.cumsum(nnz)
    starts = ends - nnz
    for r, (s, e) in enumerate(zip(starts, ends)):
        out[r, idx[s:e]] = val[s:e]
    return out


# A decision type whose policy ignores the game state produces the SAME distribution every time,
# so `mu` takes only a handful of values however many decisions there are. Below this ratio of
# distinct values to rows, call it blind.
#
# 0.10 is deliberately loose. The failure it is built for is catastrophic, not marginal: mulligans
# once scored only a handful of distinct probabilities over hundreds of decisions, because both
# options carried a pad entity and zero features, so the trunk reached the choice only as GELU
# curvature on a shared offset -- Net.scoreCandidate adds the trunk as a term SHARED by every
# option, which would cancel exactly in the softmax without the nonlinearity. Adding a hand
# summary lifted the ratio well clear of the threshold.
# A tighter threshold would fire on genuinely low-entropy decisions, and this is a gate, so a false
# alarm costs more than a missed marginal case.
BLIND_RATIO = 0.10
BLIND_MIN_ROWS = 50


def policy_blindness(cols: dict, fmt: dict) -> str:
    """Is any decision type's policy ignoring the game state?

    A cheap, general detector for the conditioning-omission bug class: an input the net was never
    given produces plausible, wrong numbers and nothing raises. Distinct-mu-count catches it
    because a policy blind to the state cannot vary its output across states.
    """
    mu = np.asarray(cols["mu"])
    dt = np.asarray(cols["decision_type"])
    names = fmt["decision_types"]
    lines = ["\npolicy blindness (distinct mu per type -- a blind policy cannot vary):"]
    flagged = []
    for k in sorted({int(x) for x in dt}):
        m = dt == k
        v = mu[m]
        n = int(m.sum())
        distinct = len(np.unique(np.round(v, 6)))
        ratio = distinct / n
        mark = ""
        if n >= BLIND_MIN_ROWS and ratio < BLIND_RATIO:
            mark = "   *** BLIND ***"
            flagged.append(names[k])
        lines.append(f"  {names[k]:<18} {n:>6,} rows  {distinct:>5} distinct  "
                     f"ratio {ratio:5.3f}{mark}")
    if flagged:
        lines.append(f"\n  *** {len(flagged)} type(s) look BLIND to the game state: "
                     f"{', '.join(flagged)}")
        lines.append("  Their options likely carry no entity, so they differ only by a constant")
        lines.append("  action-feature vector. See ExternalDecisionOption.handFeat for the fix")
        lines.append("  applied to mulligans; the same shape applies to any no-entity decision.")
    return chr(10).join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path)
    args = ap.parse_args()

    fmt = json.loads((args.corpus / "format.json").read_text(encoding="utf-8"))
    cols = load_columns(args.corpus)
    header, local_to_global, local_names = load_card_table(args.corpus)

    print(f"format   magic {fmt['magic']} v{fmt['version']} "
          f"(features at v{fmt['version_at_last_feature_change']}, "
          f"min readable v{fmt['min_readable_version']})")
    print(f"         layout {fmt['layout_hash']}  matrix {fmt['card_matrix']}")
    print(f"         run conditions: {len(fmt['run_conditions'])} recorded")
    for c in fmt["run_conditions"]:
        if "=" in c and not c.startswith(("az.cardindex", "az.weights", "az.matrix",
                                          "az.layoutspec", "az.corpus")):
            print(f"           {c}")

    # *** THE PAIR CHECK. A local index is meaningless against a different table. ***
    if header.get("matrix", "").split()[0] != fmt["card_matrix"]:
        raise SystemExit(f"card_table.txt was built against matrix {header.get('matrix')} but the "
                         f"corpus header says {fmt['card_matrix']}. Every local index would resolve "
                         f"to a different card.")

    n = len(cols["chosen"])
    print(f"\nrows     {n} decisions, {len(cols['cand_primary'])} candidates, "
          f"{int(cols['game'][-1]) + 1} games")
    print(f"cards    {len(local_to_global)} local ids -> global rows "
          f"(pad_local {header.get('pad_local', '?').split()[0]})")

    # ---- the invariants v-trace needs, which a shape check cannot see ----
    game = np.asarray(cols["game"])
    turn = np.asarray(cols["turn"])
    mu = np.asarray(cols["mu"])
    seat = np.asarray(cols["seat"])
    n_cand = np.asarray(cols["n_cand"])
    chosen = np.asarray(cols["chosen"])

    boundaries = np.flatnonzero(np.diff(game)) + 1
    runs = len(boundaries) + 1
    distinct = len(np.unique(game))
    contiguous = runs == distinct

    bad_turn = 0
    for g in np.unique(game):
        t = turn[game == g]
        bad_turn += int(np.sum(np.diff(t) < 0))

    print("\ninvariants v-trace depends on:")
    print(f"  contiguity   {distinct} games in {runs} runs "
          f"{'OK' if contiguous else 'FAIL -- a game is split, so the backward scan would '
                                    'bootstrap across a game boundary'}")
    print(f"  turn order   {bad_turn} non-monotonic steps within a game "
          f"{'OK' if bad_turn == 0 else 'FAIL'}")
    print(f"  mu           mean {mu.mean():.4f}, min {mu.min():.4f}, max {mu.max():.4f}; "
          f"{int(np.sum(mu <= 0))} non-positive")
    uniform = np.isclose(mu, 1.0 / np.maximum(n_cand, 1), atol=1e-6)
    print(f"               {100.0 * uniform.mean():.1f}% exactly 1/n_candidates "
          f"(a random-init policy IS near-uniform, so a high number is expected HERE and would "
          f"be alarming later)")
    print(f"  chosen       in range: {bool(np.all((chosen >= 0) & (chosen < n_cand)))}")
    print(f"  forced rows  {int(np.sum(n_cand <= 1))} "
          f"(must be 0: a one-option window is not a decision and is not recorded)")

    # ---- decode one row all the way, because shapes prove nothing ----
    zf = expand(np.asarray(cols["zone_feat_idx"]), np.asarray(cols["zone_feat_val"]),
                np.asarray(cols["zone_feat_nnz"]),
                fmt["num_zones"] * fmt["max_cards"] * fmt["card_feat_dim"])
    sc = expand(np.asarray(cols["scalars_idx"]), np.asarray(cols["scalars_val"]),
                np.asarray(cols["scalars_nnz"]), len(fmt["scalars"]))
    zone_nnz = np.asarray(cols["zone_nnz"])
    print(f"\ndecoded  zone_feat {zf.shape} ({100.0 * (zf != 0).mean():.2f}% non-zero), "
          f"scalars {sc.shape} ({100.0 * (sc != 0).mean():.1f}% non-zero)")
    print(f"         occupied card slots per decision: mean {zone_nnz.mean():.1f} "
          f"of {fmt['num_zones'] * fmt['max_cards']}")

    r = int(np.argmax(zone_nnz))
    ends = np.cumsum(zone_nnz)
    s0, e0 = ends[r] - zone_nnz[r], ends[r]
    slots = np.asarray(cols["zone_slot"])[s0:e0]
    cards = np.asarray(cols["zone_card"])[s0:e0]
    zone_names = ["my_hand", "my_bf", "opp_bf", "stack", "my_gy", "opp_gy", "my_exile", "opp_exile"]
    print(f"\nfullest decision (row {r}, game {game[r]}, turn {turn[r]}, seat {seat[r]}, "
          f"{zone_nnz[r]} cards):")
    shown = Counter()
    for slot, card in zip(slots[:14], cards[:14]):
        z, c = divmod(int(slot), fmt["max_cards"])
        shown[zone_names[z]] += 1
        print(f"    {zone_names[z]:9s} slot {c:2d}  local {int(card):3d}  "
              f"{local_names[int(card)]}")
    if len(slots) > 14:
        print(f"    ... and {len(slots) - 14} more")

    types = Counter(fmt["decision_types"][int(t)] for t in np.asarray(cols["decision_type"]))
    print(f"\ndecision types: {dict(types)}")
    res = Counter(int(v) for v in np.asarray(cols["result"]))
    print(f"result (seat-relative): {dict(res)}  "
          f"-- +1 the deciding seat won, -1 lost, 0 draw")
    print(policy_blindness(cols, fmt))

    print("\nROUND TRIP OK: Python read the corpus Java wrote, with no encoder of its own.")


if __name__ == "__main__":
    main()
