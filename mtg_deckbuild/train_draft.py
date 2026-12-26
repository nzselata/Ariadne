"""Train DraftNet by imitating the DraftOracle's picks in the synthetic draft-pod dataset built by
tools/build_draft_dataset.py (see mtg_deckbuild/draft_sim.py for the oracle's design).

Unlike train_warmstart.py's order-agnostic SET imitation (a deck has no pick order), this is
straightforward SEQUENCE imitation: cross-entropy against the oracle's actual chosen index within
each pack, since a draft's pick order is itself real signal (early picks are open, later picks are
pool-constrained -- the ordering isn't an artifact to average away, unlike a finished deck's cards).

Forced picks (pack has zero non-land candidates -- the last card of a booster is always a land)
are excluded from training: DraftPicker.pick() (mtg_deckbuild/draft.py) already special-cases that
situation in code (return the land, no forward pass), so the net never needs to learn it.

Also trains DraftNet's value head, when real outcome data is available via one or more
``--selfplay-data`` files (tools/collect_deckbuild_selfplay.py's per-pick draft trajectories, each
tagged with its pod's final win rate -- "final outcome labels all prefixes," same convention as
train_warmstart.py's value target). The oracle-imitation dataset (``--data``) has no real outcomes
(it's pure heuristic imitation, not played games), so its examples are policy-only; value loss is
masked to only the subset of a batch that actually carries a real win-rate label.

``--init`` fine-tunes from an existing checkpoint (via load_compatible_state_dict, so an older
checkpoint missing newer layers like format_pool still loads what's compatible) instead of always
training from scratch -- needed for an iterative draft/play/train loop where each round should
build on the previous round's net, not re-derive it.

``format_static`` (the whole set's card pool, attention-pooled) is threaded through every batch
too -- same universe table already built for deck/pack tokens, just unmasked (see DraftNet.encode_format).

Usage:
    python -m mtg_deckbuild.train_draft --data data/deckbuild/m11_draft_trajectories.jsonl \
        --selfplay-data data/deckbuild/m11_selfplay_draft_trajectories.jsonl \
        --edition "C:\\...\\Forge\\res\\editions\\Magic 2011.txt" --out data/deckbuild/draft_net_m11.pt
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.deck_io import set_code_to_edition_name
from mtg_deckbuild.draft import DraftUniverse
from mtg_deckbuild.draft_net import DraftNet, filter_lands
from mtg_deckbuild.net import load_compatible_state_dict
from tools import forge_paths  # Forge's resource tree, derived from FORGE_HOME (single source; see that module)
from tools.build_17lands_picks import RANK_TO_CODE

ROOT = Path(__file__).resolve().parent.parent
FORGE_EDITIONS_DIR = forge_paths.EDITIONS_DIR

# Batches per held-out set per eval. One batch (the in-corpus metric's budget) is a 128-example
# subsample; it is FIXED across steps (re-seeded rng, see the eval block) so it does not add wobble,
# but 128 examples is a coarse ranking of two nearby checkpoints and this metric now decides which
# one is kept. Four is ~free at eval cadence.
XSET_EVAL_BATCHES = 4


def load_examples(jsonl_path: Path, value: float | None = None,
                  default_set: str = "M11") -> list[dict]:
    """Flatten every trajectory's picks into individual (pool_before, pack, chosen, value,
    set_code) examples, dropping forced (land-only) picks. ``pack`` is stored land-filtered here
    so downstream code never has to think about lands again. ``value`` is None for the oracle
    imitation dataset (no real outcome; policy-only) or a per-trajectory win rate for self-play
    data -- every pick in a trajectory gets the SAME final value, "final outcome labels all
    prefixes". ``set_code`` is read from each record (tagged at collection time); ``default_set``
    covers older untagged files (all M11 before multi-set)."""
    examples: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            traj = json.loads(line)
            traj_value = traj.get("winrate", value)
            traj_set = traj.get("set_code", default_set)
            for pick in traj["picks"]:
                filtered_pack = filter_lands(pick["pack"])
                if not filtered_pack or pick["chosen"] not in filtered_pack:
                    continue
                examples.append({
                    "pool_before": pick["pool_before"],
                    "pack": filtered_pack,
                    "chosen": pick["chosen"],
                    "value": traj_value,
                    "set_code": traj_set,
                })
    return examples


def edition_path_for(set_code: str) -> Path:
    """Locate a set's Forge edition .txt from its set code (multi-set training resolves each
    example's universe from its tag)."""
    return FORGE_EDITIONS_DIR / f"{set_code_to_edition_name(set_code)}.txt"


def build_set_universes(examples: list[dict], embedder, features: CardFeatureTable,
                        device, names_by_set: dict[str, list[str]] | None = None,
                        append_structured: bool = True) -> dict[str, DraftUniverse]:
    """One DraftUniverse per distinct set_code present in ``examples``. All sets share the same
    static_dim (card features are set-independent); only the universe SIZE varies, which is a
    runtime dimension the net handles fine -- so one net trains across every set, and feeding a
    DIFFERENT set's whole-pool format_static each step is what finally makes the (single-set-inert)
    format head learnable."""
    universes: dict[str, DraftUniverse] = {}
    by_set: dict[str, set] = {sc: set(v) for sc, v in (names_by_set or {}).items()}
    for ex in examples:
        s = by_set.setdefault(ex["set_code"], set())
        s.update(ex["pack"])
        s.update(ex["pool_before"])
    for sc in sorted(by_set):
        try:
            names = universe_card_names(edition_path_for(sc))
        except (ValueError, OSError, FileNotFoundError):
            # *** UNIVERSE FROM THE DATA. ***
            # The Forge route needs res/editions/<name>.txt and set_code_to_edition_name knows none
            # of the 32 17lands set codes, so every human-draft set lands here. Deriving the pool
            # from the cards actually observed in packs is not a fallback in the apologetic sense --
            # for a 17lands corpus it is MORE faithful than a Forge edition list, because it is
            # exactly the set of cards the drafter can ever be asked to choose between.
            names = sorted(by_set[sc])
            print(f"  {sc}: no Forge edition file -- universe built from {len(names)} observed "
                  f"cards", flush=True)
        universes[sc] = DraftUniverse(embedder, features, names, device, append_structured)
    return universes


class StoreView:
    """A lazy stand-in for a list of examples, backed by DraftPickStore.

    `make_batch` only ever does `examples[rng.randrange(len(examples))]`, so supplying __len__ and
    __getitem__ is enough to stream the whole corpus through the existing training loop untouched.
    Nothing is materialised until a batch asks for it, which is what lifts the ~250-drafts-per-set
    ceiling that the jsonl format imposed (its O(n^2) pool repetition, not the pick count).
    """

    __slots__ = ("store", "sc", "idx")

    def __init__(self, store, sc: str, idx):
        self.store, self.sc, self.idx = store, sc, list(idx)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> dict:
        return self.store._example(self.sc, self.idx[i])


def group_by_set(examples: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for ex in examples:
        grouped.setdefault(ex["set_code"], []).append(ex)
    return grouped


def parse_val_sets(spec: str | None) -> set[str]:
    """"KTK,DMU" -> {"KTK", "DMU"}. Whitespace/case tolerant; empty string -> empty set, which is
    the "no cross-set validation, behave exactly as before" path in both trainers."""
    return {s.strip().upper() for s in (spec or "").replace(",", " ").split() if s.strip()}


def base_set_code(sc: str) -> str:
    """Strip the `_trad` shard suffix. KTK and KTK_trad are loaded as two "sets" (Premier vs
    Traditional -- different event structure, same card pool), so --val-sets must match BOTH: holding
    out KTK while still training on KTK_trad would leak the entire held-out card pool and the
    cross-set metric would silently become an in-corpus one."""
    return sc[:-5] if sc.endswith("_trad") else sc


def universe_card_names(edition_path: Path) -> list[str]:
    """Card names for building the DraftUniverse, parsed straight from a Forge edition file's
    [cards] section (same shape as tools/m10_draft_eval.py's parse_m10_card_list)."""
    lines = edition_path.read_text(encoding="utf-8").splitlines()
    names: list[str] = []
    in_cards = False
    for line in lines:
        if line.strip() == "[cards]":
            in_cards = True
            continue
        if line.startswith("[") and in_cards:
            break
        if not in_cards or not line.strip():
            continue
        # A collector number can carry a suffix ("177†" in Edge of Eternities); skipping it drops a card
        # boosters still contain.
        m = re.match(r"^\d+\S*\s+[A-Z]\s+(.+?)\s+@", line)
        if m:
            names.append(m.group(1).strip())
    if not names:
        raise ValueError(f"No cards parsed from {edition_path}")
    # *** A BOOSTER'S GUEST SLOT DRAWS FROM [special guests], NOT [cards]. *** Foundations and Edge of Eternities
    # boosters replace a common with a card from that sheet ("1 Sphinx's Tutelage|SPG"); a universe without them makes
    # the Java draft refuse the pack ("card ... is not in universe").
    in_guests = False
    for line in lines:
        if line.strip().lower() == "[special guests]":
            in_guests = True
            continue
        if line.startswith("[") and in_guests:
            break
        m = re.match(r"^\d+\s+(.+?)\|", line) if in_guests else None
        if m and m.group(1).strip() not in names:
            names.append(m.group(1).strip())
    return names


def make_batch(examples: list[dict], universe: DraftUniverse, batch_size: int,
              rng: random.Random, device, use_skill: bool = True, use_rank: bool = True,
              use_seen: bool = True, use_recency: bool = True, use_sequence: bool = True
              ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = [examples[rng.randrange(len(examples))] for _ in range(batch_size)]

    # *** ASSEMBLE ON CPU, TRANSFER ONCE. ***
    # The obvious loop writes each card straight into a GPU tensor, which is ~1300 separate CUDA
    # copies per step -- all kernel-launch overhead, and it dominated the step time.
    # numpy scratch plus a single gather is arithmetically identical and an order of magnitude
    # faster; `universe.static[safe] * valid` reproduces the zero rows for unscoreable cards.
    dc = np.zeros((batch_size, universe.U), dtype=np.float32)
    sc_ = np.zeros((batch_size, universe.U), dtype=np.float32)
    rc = np.zeros((batch_size, universe.U, 2), dtype=np.float32)
    any_seen = any_rec = False
    for b, ex in enumerate(batch):
        for nm, c in ex["pool_before"].items():
            j = universe.name_to_idx.get(nm)  # lands in pool_before have no universe slot -- skipped
            if j is not None:
                dc[b, j] += c
        for nm, c in (ex.get("seen_before") or {}).items():
            j = universe.name_to_idx.get(nm)
            if j is not None:
                sc_[b, j] += c
                any_seen = True
        for nm, r in (ex.get("pool_recency") or {}).items():
            j = universe.name_to_idx.get(nm)
            if j is not None:
                # channel 1 flags "this slot has a recency at all" -- 0.0 is a legitimate value
                # (first pick) and also the fill for every universe slot not in the pool.
                rc[b, j, 0] = r
                rc[b, j, 1] = 1.0
                any_rec = True
    deck_counts = torch.from_numpy(dc).to(device)
    seq_static = seq_valid = None
    if use_sequence:
        seqs = [[universe.name_to_idx.get(n) for n in (ex.get("pool_sequence") or [])]
                for ex in batch]
        seqs = [[j for j in q if j is not None] for q in seqs]
        T = max((len(q) for q in seqs), default=0)
        if T > 0:
            si = np.zeros((batch_size, T), dtype=np.int64)
            sv = np.zeros((batch_size, T), dtype=bool)
            for b, q in enumerate(seqs):
                if q:
                    si[b, :len(q)] = q
                    sv[b, :len(q)] = True
            seq_valid = torch.from_numpy(sv).to(device)
            # Gather from the universe table, then zero the pad slots so a padded row cannot leak
            # card 0's features into the encoder.
            seq_static = universe.static[torch.from_numpy(si).to(device)] * seq_valid.unsqueeze(-1)
    deck_static = universe.static.unsqueeze(0).expand(batch_size, -1, -1)
    deck_limits = universe.limits.unsqueeze(0).expand(batch_size, -1)
    deck_valid = deck_counts > 0

    max_p = max(len(ex["pack"]) for ex in batch)
    pidx = np.full((batch_size, max_p), -1, dtype=np.int64)
    tgt = np.zeros(batch_size, dtype=np.int64)
    vt = np.zeros(batch_size, dtype=np.float32)
    vm = np.zeros(batch_size, dtype=bool)
    for b, ex in enumerate(batch):
        for p, nm in enumerate(ex["pack"]):
            j = universe.name_to_idx.get(nm)
            if j is not None:
                pidx[b, p] = j
        tgt[b] = ex["pack"].index(ex["chosen"])
        if ex["value"] is not None:
            vt[b] = ex["value"]
            vm[b] = True
    valid_np = pidx >= 0
    pack_valid = torch.from_numpy(valid_np).to(device)
    safe = torch.from_numpy(np.maximum(pidx, 0)).to(device)
    pack_static = universe.static[safe] * pack_valid.unsqueeze(-1)
    target = torch.from_numpy(tgt).to(device)
    value_target = torch.from_numpy(vt).to(device)
    value_mask = torch.from_numpy(vm).to(device)
    pack_counts = torch.zeros(batch_size, max_p, device=device)
    pack_limits = torch.ones(batch_size, max_p, device=device)
    cand_legal = pack_valid.clone()

    state = dict(
        deck_static=deck_static, deck_counts=deck_counts, deck_limits=deck_limits, deck_valid=deck_valid,
        pack_static=pack_static, pack_counts=pack_counts, pack_limits=pack_limits, pack_valid=pack_valid,
        cand_legal=cand_legal, format_static=deck_static,  # deck_static already IS the whole universe
    )
    if any(ex.get("is_traditional") is not None for ex in batch):
        state["is_traditional"] = torch.tensor(
            [ex.get("is_traditional", 0.0) or 0.0 for ex in batch],
            dtype=torch.float32, device=device)
    if use_skill and any(ex.get("skill") is not None for ex in batch):
        # Missing skill -> 0.5, i.e. "average player". Coverage is nearly complete, so this is rare; it is a
        # neutral default rather than a no-op, which is the honest reading of an unknown player.
        state["skill"] = torch.tensor([ex.get("skill") if ex.get("skill") is not None else 0.5
                                       for ex in batch], dtype=torch.float32, device=device)
    if seq_static is not None:
        state["seq_static"] = seq_static
        state["seq_valid"] = seq_valid
    if use_seen and any_seen:
        state["seen_counts"] = torch.from_numpy(sc_).to(device)
        state["seen_valid"] = state["seen_counts"] > 0
    if use_recency and any_rec:
        state["deck_recency"] = torch.from_numpy(rc).to(device)
    if use_rank and any(ex.get("rank") is not None for ex in batch):
        # *** LADDER RANK, THE INPUT THE OLD CORPUS WAS FILTERED ON. ***
        # min_rank=platinum discarded about half of all picks, half of it blank-rank Traditional data
        # the gate could not even see. Conditioning on rank is what makes keeping those picks
        # coherent -- the model learns the bias instead of the corpus being purged of it. The store
        # emits the CODE NAME ('', 'bronze', ...); rank_features wants the integer, and an
        # unrecognised value maps to slot 0, which is "unknown" and not "bronze".
        state["rank"] = torch.tensor(
            [RANK_TO_CODE.get(ex.get("rank") or "", 0) for ex in batch],
            dtype=torch.long, device=device)
    if any(ex.get("pick_index") is not None for ex in batch):
        # POSITION IN THE DRAFT. The store has always emitted pick_index; nothing consumed it until
        # 2026-08-06. Missing -> 0 (P1P1), which is the only value that cannot be wrong for a
        # single-pick caller with no draft context. pos_proj is zero-init, so a net that never
        # receives this is bit-identical to one built without it.
        state["position"] = torch.tensor(
            [float(ex.get("pick_index") or 0) for ex in batch],
            dtype=torch.float32, device=device)
        # Per-SET pack size. Without it position_features falls back to 15 and mislabels the pack
        # boundary on every 13- and 14-card set, which is most of them.
        state["picks_per_pack"] = torch.tensor(
            [float(ex.get("picks_per_pack") or 15) for ex in batch],
            dtype=torch.float32, device=device)
    return state, target, value_target, value_mask


def _eval_val_multiset(net, val_by_set, universes, batch_size, rng, device,
                       use_rank: bool = True, use_seen: bool = True,
                       use_recency: bool = True, use_sequence: bool = True):
    """POLICY loss averaged across ALL sets (one batch per set), so checkpoint selection reflects
    generalization across the whole multi-set corpus, not whichever set was sampled last.

    *** POLICY ONLY -- THE VALUE TERM IS NOT PART OF THE CRITERION. ***
    This used to return `policy + value_weight * value_mse`. The value head scores R^2 ~0 against
    `ret` -- it predicts the mean -- so at value_weight 0.5 that folded pure noise into the number
    that PICKS THE CHECKPOINT, larger than the checkpoint-to-checkpoint differences it was choosing
    between. Selecting a drafter partly on a head that
    cannot predict anything is not a trade-off, just a leak.

    `use_rank` must MATCH the training path: validating with a conditioning input the training
    batches never carry (or vice versa) measures a different function than the one being trained,
    and it is checkpoint selection that reads this number."""
    tot_loss = tot_acc = 0.0
    n = 0
    for sc, val_examples in val_by_set.items():
        if not val_examples:
            continue
        state, target, vt, vm = make_batch(val_examples, universes[sc],
                                           min(batch_size, len(val_examples)), rng, device,
                                           use_rank=use_rank, use_seen=use_seen,
                                           use_recency=use_recency, use_sequence=use_sequence)
        logits, _value = net(**state)
        pol = F.cross_entropy(logits, target)
        acc = (logits.argmax(dim=-1) == target).float().mean().item()
        tot_loss += pol.item()
        tot_acc += acc
        n += 1
    return (tot_loss / n if n else float("nan")), (tot_acc / n if n else float("nan"))


def train(args):
    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    # *** THE STRUCTURED BLOCK IS APPENDED ONCE, NOT TWICE. ***
    # MatrixEmbeddingTable(structured=True) appends card_features' 49 dims, and the
    # draft/build universe appends them AGAIN on top of embedder.dim -- so the default
    # gives 365 + 49 + 49 = 463 where the play net's card vector is 414. Pass
    # --no-embed-structured with a script-features matrix to land on 414 and share
    # one representation with the play net. Default stays True so every existing
    # caller and checkpoint is unaffected.
    embedder = MatrixEmbeddingTable(args.embed_matrix, device,
                                    structured=(args.scaled_card_table
                                                or not args.no_embed_structured))

    # ---- load examples: either eagerly from jsonl, or STREAMED from a pick store ----
    store = None
    examples = []
    if args.pick_store:
        from mtg_deckbuild.draft_stream import DraftPickStore
        store = DraftPickStore(Path(args.pick_store))
        print(f"streaming pick store: {len(store.sets)} sets, "
              f"{sum(store.n_picks(s) for s in store.sets)} eligible picks "
              f"(nothing materialised until a batch asks)")
    else:
        for data_path in (args.data if isinstance(args.data, list) else [args.data]):
            examples += load_examples(Path(data_path), default_set=args.default_set)
        print(f"{len(examples)} oracle-imitation examples (forced land-only picks excluded)")
    for selfplay_path in args.selfplay_data or []:
        if not Path(selfplay_path).exists():
            print(f"  WARNING: {selfplay_path} not found, skipping")
            continue
        selfplay_examples = load_examples(Path(selfplay_path), default_set=args.default_set)
        n_valued = sum(1 for e in selfplay_examples if e["value"] is not None)
        print(f"{len(selfplay_examples)} self-play examples from {selfplay_path} ({n_valued} valued)")
        examples += selfplay_examples

    # ---- per-set universes (format_static varies by set -> format head becomes trainable) ----
    universes = build_set_universes(
        examples, embedder, features, device,
        names_by_set=({sc: store.universe_names(sc) for sc in store.sets} if store else None),
        append_structured=not args.scaled_card_table)
    static_dim = next(iter(universes.values())).static_dim
    print(f"sets: {', '.join(f'{sc}({u.U})' for sc, u in universes.items())}  static_dim={static_dim}")

    if args.ablate_embedding:
        # Zero the text-embedding half of every card vector, keeping only the structured features.
        # Same architecture/static_dim -- the embedding just carries no information -- so the drop
        # in held-out accuracy bounds how much the embedding is actually worth on top of features.
        for u in universes.values():
            u.static[:, :embedder.dim] = 0.0
        print(f"ABLATION: zeroed embedding dims [0:{embedder.dim}]; keeping "
              f"{static_dim - embedder.dim} structured features only")

    # ---- per-set train/val split so validation covers every set ----
    # *** --val-sets: SELECT ON HELD-OUT SETS, BECAUSE THAT IS THE TRAINING OBJECTIVE. ***
    # Multi-set training exists for cross-set generalisation, so the checkpoint criterion should be
    # measured where no gradient was spent. A held-out PICK is a different question: it comes from a
    # set the net trained on, so it measures in-domain fit against a card pool the net has already
    # seen thousands of times. Both numbers are honest; they are just not the same number.
    #
    # Measured, they are near-INDEPENDENT rather than in conflict: over a long run held-out pick
    # top-1 rose clearly while cross-set top-1 did not move (inside the noise). So the in-corpus
    # improvement bought
    # no measurable cross-set change: in-corpus loss is a WEAK signal for what we select for, not a
    # misleading one. That is reason enough to select on the target quantity when it is available,
    # and no reason to distrust the in-corpus column, which stays computed and printed.
    #
    # *** DO NOT re-derive this as a cross-set "collapse". *** An earlier reading of the same
    # checkpoints showed a steep drop and was an ARTIFACT: tools/draft_crossset_eval.py called
    # net() without `skill`/`is_traditional`, and skill_proj/event_proj (draft_net.py) are ZERO-INIT
    # ADDITIVE modules -- omitting them is a near no-op on a fresh net and heavily load-bearing on a
    # trained one, which manufactures a steep decline out of a
    # flat line. The tool now takes --skill (default 0.65) and --event-traditional; pass them.
    #
    # Sets named in --val-sets are pulled out of the training pool entirely (no gradient) and become
    # the *best*/patience criterion.
    val_sets = parse_val_sets(args.val_sets)
    xset_by_set: dict[str, list[dict]] = {}
    split_rng = random.Random(42)
    train_by_set: dict[str, list[dict]] = {}
    val_by_set: dict[str, list[dict]] = {}
    if store is not None:
        # Split INDICES, not materialised examples -- the whole point of the store is that no
        # example exists until a batch requests it.
        n_drop = 0
        for sc in store.sets:
            # drop picks whose CHOSEN card the universe cannot score -- see eligible_with
            si = store.eligible_with(sc, set(universes[sc].name_to_idx))
            n_drop += store.n_picks(sc) - len(si)
            if base_set_code(sc) in val_sets:
                # No train/val split: the WHOLE set is validation-only, so there is no sibling-pick
                # leakage to worry about and no reason to throw 90% of it away.
                xset_by_set[sc] = StoreView(store, sc, si)
                continue
            idx = list(range(len(si)))
            split_rng.shuffle(idx)
            n_val = max(1, int(len(idx) * args.val_fraction))
            val_by_set[sc] = StoreView(store, sc, [si[i] for i in idx[:n_val]])
            train_by_set[sc] = StoreView(store, sc, [si[i] for i in idx[n_val:]])
        if n_drop:
            print(f"dropped {n_drop} picks whose chosen card has no universe slot "
                  f"(DFC/adventure front-face naming); they would give cross_entropy = inf")
    else:
        for sc, exs in group_by_set(examples).items():
            if base_set_code(sc) in val_sets:
                xset_by_set[sc] = exs
                continue
            idx = list(range(len(exs)))
            split_rng.shuffle(idx)
            n_val = max(1, int(len(idx) * args.val_fraction))
            val_by_set[sc] = [exs[i] for i in idx[:n_val]]
            train_by_set[sc] = [exs[i] for i in idx[n_val:]]
    if val_sets:
        unmatched = val_sets - {base_set_code(sc) for sc in xset_by_set}
        if unmatched:
            # Loud, because the silent failure is "no cross-set metric exists, so selection quietly
            # falls back to the in-corpus one" -- you would get a run that LOOKS cross-set-selected
            # and is not, and the two criteria are near-independent, so the difference is invisible
            # in the logs.
            print(f"WARNING: --val-sets {sorted(unmatched)} matched NO set in the corpus "
                  f"(available: {sorted({base_set_code(sc) for sc in universes})})")
        if not xset_by_set:
            raise ValueError("--val-sets matched no sets; refusing to run, since selection would "
                             "silently revert to the in-corpus metric this flag exists to replace")
        print(f"held-out SETS (no gradient, drive *best*/--patience): "
              + "  ".join(f"{sc}={len(xset_by_set[sc])}" for sc in sorted(xset_by_set)))
    set_codes = [sc for sc in universes if train_by_set.get(sc)]
    # *** UNIFORM ACROSS SETS, NOT PROPORTIONAL TO DATA VOLUME. ***
    # Set sizes vary by more than 2x, and that ratio reflects Arena's release calendar and
    # 17lands' user base -- not anything about Magic. Weighting by volume would give MOM far more of the
    # gradient steps of BRO for no principled reason, and the whole point of multi-set training is
    # cross-set generalisation, which wants no format dominating. (The flat per-set draft cap used
    # to enforce this implicitly; removing the cap made it an explicit choice.)
    if args.set_sampling == "uniform":
        # *** UNIFORM OVER SETS, PROPORTIONAL WITHIN A SET'S EVENTS. ***
        # Shards are (set, event), so weighting all shards equally gave Traditional half the gradient
        # steps against a small share of the data, and the drafter trained that way scored WORSE
        # on held-out Premier picks than one trained on Premier alone.
        # "Uniform across sets" was always the intent; it is not the same as uniform across shards.
        base = {}
        for sc in set_codes:
            base.setdefault(sc[:-5] if sc.endswith("_trad") else sc, []).append(sc)
        set_weights = []
        for sc in set_codes:
            b_ = sc[:-5] if sc.endswith("_trad") else sc
            sibs = base[b_]
            tot = sum(len(train_by_set[x]) for x in sibs) or 1
            set_weights.append((1.0 / len(base)) * (len(train_by_set[sc]) / tot))
    else:
        set_weights = [len(train_by_set[sc]) for sc in set_codes]
    print(f"set sampling: {args.set_sampling} over {len({sc[:-5] if sc.endswith('_trad') else sc for sc in set_codes})} base sets")
    print(f"split per set: " + "  ".join(f"{sc}={len(train_by_set[sc])}/{len(val_by_set[sc])}"
                                          for sc in set_codes))

    # Batch order and the train/val split are already fixed (Random(0) / Random(42)), but WEIGHT
    # INIT was not -- so two arms differing only in their embedding matrix also differed in their
    # starting weights, and any few-point gap between them would be part embedding, part seed. Pin
    # it so the embedding is genuinely the only difference between arms.
    #
    # --seed varies weight init AND batch order together, so the SAME seed can be run for two arms
    # (keeping them paired) while a DIFFERENT seed measures how much of an arm gap is run-to-run
    # noise. The train/val split stays at 42 regardless: it should not become a third moving part.
    torch.manual_seed(args.seed)
    net = DraftNet(static_dim=static_dim, d_model=args.d_model,
                   pip_cols=next(iter(universes.values())).pip_cols).to(device)
    if args.init and Path(args.init).exists():
        payload = torch.load(args.init, map_location=device, weights_only=False)
        if payload.get("static_dim") == static_dim:
            print(f"fine-tuning from {args.init}")
            skipped = load_compatible_state_dict(net, payload["model_state_dict"])
            if skipped:
                print(f"  (skipped {len(skipped)} incompatible-shape/new tensor(s): {skipped})")
        else:
            print(f"WARNING: {args.init}'s static_dim={payload.get('static_dim')} != {static_dim} "
                  f"-- training from scratch instead")
    else:
        print("training from scratch (no --init checkpoint)")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    best_val_loss = float("inf")
    stale = 0
    # *** EVALUATE ON A FIXED CADENCE, NOT steps//20. ***
    # steps//20 means a long run validates just as rarely as a short one, so early stopping would
    # have almost nothing to act on -- and every run today plateaued long before its step budget.
    log_interval = args.eval_every if args.eval_every > 0 else max(1, args.steps // 20)

    def _save_ckpt(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # `rank_conditioned` rides in the checkpoint because rank_proj is ZERO-INIT: a net trained
        # without rank and one trained with it are indistinguishable by shape, and serving the
        # wrong one is the conditioning-omission failure -- plausible numbers, silently wrong.
        torch.save({"model_state_dict": net.state_dict(), "static_dim": static_dim,
                     "d_model": args.d_model, "trained_sets": set_codes,
                     "rank_conditioned": not args.no_rank,
                     "seen_conditioned": not args.no_seen,
                     "recency_conditioned": not args.no_recency,
                     "sequence_conditioned": not args.no_sequence}, path)

    net.train()
    for step in range(args.steps):
        # sample ONE set per step (weighted by train size); the whole batch shares that set's
        # universe -> avoids variable-U batching AND makes format_static vary step-to-step.
        sc = rng.choices(set_codes, weights=set_weights, k=1)[0]
        state, target, value_target, value_mask = make_batch(
            train_by_set[sc], universes[sc], args.batch, rng, device,
            use_rank=not args.no_rank, use_seen=not args.no_seen,
            use_recency=not args.no_recency, use_sequence=not args.no_sequence)
        logits, value = net(**state)
        policy_loss = F.cross_entropy(logits, target)
        if value_mask.any():
            value_loss = F.mse_loss(torch.sigmoid(value[value_mask]), value_target[value_mask])
        else:
            value_loss = torch.zeros((), device=device)
        loss = policy_loss + args.value_weight * value_loss
        opt.zero_grad(); loss.backward(); opt.step()

        if step % log_interval == 0 or step == args.steps - 1:
            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == target).float().mean().item()
            net.eval()
            with torch.no_grad():
                # *** FRESH Random(1) EVERY EVAL, NOT ONE PERSISTENT RNG. ***
                # A persistent rng draws a DIFFERENT val sample each time, so the v_loss column
                # wobbles from resampling as well as from the model -- and `*best*` then selects
                # partly on which examples got drawn. With a few thousand val examples
                # and a flat post-plateau band, that noise is comparable to the embedding effect
                # these arms exist to measure. Re-seeding fixes the val set across steps AND
                # across arms, so any difference is the model.
                vl, va = _eval_val_multiset(net, val_by_set, universes, args.batch,
                                            random.Random(1), device,
                                            use_rank=not args.no_rank,
                                            use_seen=not args.no_seen,
                                            use_recency=not args.no_recency,
                                            use_sequence=not args.no_sequence)
                # ---- held-out-SET metric: same loss/accuracy function, sets that got no gradient.
                # Re-seeded per eval for the same reason the in-corpus one is (fix the sample so the
                # column moves only when the model does), just with a larger fixed sample because
                # this is now the SELECTION criterion -- see the --val-sets block above for why the
                # in-corpus column is a weak proxy for it (a clear in-corpus gain bought no cross-set
                # gain).
                xl = xa = None
                if xset_by_set:
                    xr = random.Random(1)
                    xls, xas = [], []
                    for _ in range(XSET_EVAL_BATCHES):
                        a_, b_ = _eval_val_multiset(net, xset_by_set, universes, args.batch,
                                                    xr, device,
                                                    use_rank=not args.no_rank,
                                                    use_seen=not args.no_seen,
                                                    use_recency=not args.no_recency,
                                                    use_sequence=not args.no_sequence)
                        xls.append(a_); xas.append(b_)
                    xl, xa = sum(xls) / len(xls), sum(xas) / len(xas)
            net.train()
            crit = vl if xl is None else xl
            marker = ""
            if crit < best_val_loss:
                best_val_loss = crit
                _save_ckpt(args.out)
                marker = " *best*"
                stale = 0
            else:
                stale += 1
            xs = "" if xl is None else f"  |  xset_loss={xl:.4f}  xset_acc={xa:.3f} <-selects"
            print(f"step {step:5d}  loss={loss.item():.4f}  policy={policy_loss.item():.4f}  "
                  f"value={value_loss.item():.4f}  acc={acc:.3f}  |  "
                  f"v_loss={vl:.4f}  v_acc={va:.3f}{xs}{marker}", flush=True)
            if args.patience > 0 and stale >= args.patience:
                print(f"early stop: {stale} evals without improvement "
                      f"(best {'v_loss' if xl is None else 'xset_loss'}={best_val_loss:.4f})",
                      flush=True)
                break

    final = args.out.with_name(args.out.stem + "_final" + args.out.suffix)
    _save_ckpt(final)
    if xset_by_set:
        print(f"selection metric was HELD-OUT-SET loss on {sorted(xset_by_set)} "
              f"(those sets contributed no gradient); the val_loss printed below is that metric")
    print(f"best  -> {args.out}  (val_loss={best_val_loss:.4f})  trained on {set_codes}")
    print(f"final -> {final}")
    return net, universes


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin")
    p.add_argument("--data", type=Path, nargs="+",
                  default=[ROOT / "data" / "deckbuild" / "m11_draft_trajectories.jsonl"],
                  help="One or more oracle-imitation draft trajectory files (may span sets; each "
                       "record's set_code tag selects its universe)")
    p.add_argument("--scaled-card-table", action="store_true",
                   help="the card table the JAVA ACTOR reads. Two card tables exist, identical except the structured block, which card_matrix.bin SCALES by STRUCT_FEATURE_SCALE while the default path here appends it RAW. Both shape-check; a checkpoint trained on one and served on the other sees vectors off by a constant factor on those dims. Set this whenever the checkpoint is for the Java side.")
    p.add_argument("--no-embed-structured", action="store_true",
                   help="the embedding file is TEXT/SCRIPT dims only; the universe's own "
                        "49 structured features are the single copy. Use with a script-"
                        "features matrix to match the play net at 414.")
    p.add_argument("--pick-store", type=Path, default=None,
                   help="DraftPickStore directory (mtg_deckbuild/draft_stream.py). Streams examples "
                        "instead of loading jsonl trajectories into memory, which is what allows "
                        "the full 17lands corpus rather than ~250 drafts/set.")
    p.add_argument("--selfplay-data", type=Path, nargs="+", default=None,
                  help="Optional: one or more per-pick draft trajectory files tagged with real win "
                       "rates (tools/collect_deckbuild_selfplay.py), added to training for value-head signal")
    p.add_argument("--init", type=str, default=None,
                  help="Fine-tune from this checkpoint instead of training from scratch")
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--default-set", default="M11",
                  help="set_code for records lacking a set_code tag (older single-set M11 files)")
    p.add_argument("--ablate-embedding", action="store_true",
                  help="Zero the text-embedding half of every card vector (keep only the 34 "
                       "structured features) -- measures how much the embedding is worth")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=0,
                   help="validate every N steps (0 = steps//20, the old behaviour)")
    p.add_argument("--seed", type=int, default=0,
                   help="weight init + batch order. The SAME seed across arms keeps "
                        "them paired; a SECOND seed measures run-to-run noise.")
    p.add_argument("--patience", type=int, default=20,
                   help="stop after N consecutive evaluations without a new best (0 = never). ON by "
                        "default: every drafter run to date plateaued on the cross-set criterion "
                        "long before its step budget, while in-corpus loss kept falling.")
    p.add_argument("--val-sets", default="",
                   help="comma-separated set codes (e.g. KTK,DMU,WOE) held out of TRAINING and used "
                        "as the *best*/--patience criterion instead of held-out picks. Empty (the "
                        "default) keeps the in-corpus selection. Motivation: cross-set "
                        "generalisation is the objective, and in-corpus accuracy is a weak proxy "
                        "for it -- a long run moved in-corpus top-1 clearly while cross-set "
                        "did not move. A set's _trad shard is held out with it (same card pool).")
    p.add_argument("--set-sampling", default="uniform", choices=["uniform", "weighted"],
                   help="uniform = every set gets equal gradient steps; weighted = "
                        "proportional to draft count (reflects release calendar, not Magic)")
    p.add_argument("--no-sequence", action="store_true",
                   help="withhold the ORDERED pick sequence, leaving only the order-less pool. "
                        "seq_proj is zero-init, so this is an exact control for the architectural "
                        "difference against Puder/DraftEncoder")
    p.add_argument("--no-seen", action="store_true",
                   help="withhold the PASSED-cards signal. seen_proj is zero-init, so this is an "
                        "exact on/off control for the signal-reading input")
    p.add_argument("--no-recency", action="store_true",
                   help="withhold pool pick-order. recency_proj is zero-init, same control")
    p.add_argument("--no-rank", action="store_true",
                   help="withhold ladder rank from the net. rank_proj is zero-init, so this is an "
                        "exact on/off control for the conditioning input the corpus used to be "
                        "FILTERED on (min_rank=platinum discarded about half of all picks)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "deckbuild" / "draft_net_m11.pt")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
