"""Fine-tune DeckBuilderNet on real Forge-AI limited (pool -> 40-card deck) imitation data, so it
learns the LIMITED land ratio (~17/40, from tools/build_limited_deckbuild_dataset.py's harvested
bot decks) instead of only the 60-card CONSTRUCTED ratio train_warmstart.py's M19 precons taught it
(~17/60). Confirmed necessary: giving the (warmstart-only) builder unlimited basics at build time
(the correct limited rule) produces a badly land-heavy deck instead of anything near ~17/23 --
the constructed-only warmstart has no notion of a 40-card deck's correct land count at all.

Same order-agnostic SET imitation as train_warmstart.py (a finished deck has no "order," so a
random prefix's target is the uniform remaining-multiset distribution over the deck built from a
POOL -- but per-example: every bot drafted a different pool, so each training example gets its own
padded candidate set, unlike train_warmstart.py's one shared precon universe.

Fine-tunes from warmstart.pt by default (keeps whatever general card-quality signal it already
learned from constructed play; --init "" to train from scratch).

Also trains DeckBuilderNet's value head when a "winrate" field is present (tools/
collect_deckbuild_selfplay.py's harvested pods carry one; tools/build_limited_deckbuild_dataset.py's
plain bot-imitation data doesn't -- those examples stay policy-only, value loss is masked to the
labeled subset). "Final outcome labels all prefixes," same convention as train_warmstart.py.

``format_static`` (the whole set's card pool, attention-pooled) is passed too, via --edition (the
full non-land card list for whichever set --data was collected from).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mtg_az.losses import deck_count_loss

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.draft_sim import BASIC_LAND_NAMES
from mtg_deckbuild.net import DeckBuilderNet, load_compatible_state_dict
from mtg_deckbuild.train_draft import edition_path_for, parse_val_sets, universe_card_names

ROOT = Path(__file__).resolve().parent.parent
_LAND_LOWER = {n.lower() for n in BASIC_LAND_NAMES}

# Batches per held-out set per eval. The in-corpus metric spends one batch per set, which at
# --batch 64 is a coarse ranking of two nearby checkpoints -- tolerable when it is only a progress
# column, not when it decides which checkpoint is kept. Fixed sample (re-seeded rng per eval), so
# more batches buys resolution, not just noise averaging.
XSET_EVAL_BATCHES = 4


class BatchPrefetcher:
    """Build the next batch on a background thread while the GPU runs the current one.

    *** THE BUILDER IS SPLIT EVENLY CPU/GPU AT BATCH 512, SO HALF THE WALL CLOCK IS AN IDLE GPU. ***
    The drafter is not like this -- it is GPU-bound, and prefetching there would buy little. Here it
    recovers most of that idle time.

    *** A THREAD, NOT DataLoader WORKERS, AND THAT IS DELIBERATE ON WINDOWS. ***
    `num_workers > 0` uses spawn, and this repo has already paid for all five of its failure modes:
    a memmap pickles BY VALUE (the whole cache per worker until a custom __getstate__ shrank it to paths),
    mmap_mode="c" is pagefile-backed and dies with WinError 1455, a closure collate_fn is
    unpicklable, prefetch_factor x pin_memory exhausts pinned host memory, and a killed run orphans
    the worker tree. None of that applies to a thread. The store is small and already resident, so
    there is nothing to page and nothing to ship between processes; the work is numpy plus dict
    lookups in CardCache, which releases the GIL for the parts that matter.

    Depth 2: enough to cover one step's jitter, not enough to hold stale batches. Every batch is
    drawn from the SAME rng in the SAME order as the synchronous path, so prefetching cannot change
    which examples a run sees -- only when they are built.
    """

    def __init__(self, make, depth: int = 2):
        import queue
        import threading
        self._q = queue.Queue(maxsize=depth)
        self._err = None
        self._stop = threading.Event()
        self._make = make
        self._t = threading.Thread(target=self._run, name="batch-prefetch", daemon=True)
        self._t.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                self._q.put(self._make())
        except BaseException as e:          # surfaced on the next get(), never swallowed
            self._err = e
            self._q.put(None)

    def get(self):
        item = self._q.get()
        if item is None:
            raise RuntimeError("batch prefetch thread died") from self._err
        return item

    def close(self):
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except Exception:
            pass


def load_examples(jsonl_path: Path, default_set: str = "M11") -> list[dict]:
    """One example per harvested bot/pod: {"pool": {name: count} (non-land, merged across
    duplicate printings), "deck": {name: count} (the actual 40-card built deck, lands included),
    "value": win rate if this example carries one (tools/collect_deckbuild_selfplay.py), else
    None (tools/build_limited_deckbuild_dataset.py's plain bot-imitation data)}."""
    examples = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            pool: dict[str, int] = {}
            for e in row["pool"]:
                if e["name"].lower() in _LAND_LOWER:
                    continue  # pool's land counts are Forge's own inflated bonus-basics, not signal
                pool[e["name"]] = pool.get(e["name"], 0) + e["count"]
            deck: dict[str, int] = {}
            for e in row["deck"]:
                deck[e["name"]] = deck.get(e["name"], 0) + e["count"]
            examples.append({"pool": pool, "deck": deck, "value": row.get("winrate"),
                             "set_code": row.get("set_code") or default_set})
    return examples


class CardCache:
    """Memoized (embedding ++ structured-feature) row per card name, computed on first use --
    cheap since the same names recur across many pods."""

    def __init__(self, embedder, features: CardFeatureTable, device: torch.device,
                 append_structured: bool = True) -> None:
        self.embedder = embedder
        self.features = features
        self.device = device
        self.append_structured = bool(append_structured)
        self._rows: dict[str, torch.Tensor] = {}
        self._rows_np: dict = {}
        self.static_dim = embedder.dim + (features.dim if self.append_structured else 0)

    def row(self, name: str) -> torch.Tensor | None:
        if name in self._rows:
            return self._rows[name]
        canonical = self.features.resolve_name(name)
        if canonical is None:
            return None
        emb = self.embedder.embed_name(canonical).detach().to(self.device).float()
        if self.append_structured:
            struct = torch.tensor(self.features.vector(canonical), device=self.device)
            row = torch.cat([emb, struct])
        else:
            row = emb          # the embedder already carries the SCALED structured block
        self._rows[name] = row
        return row

    def row_np(self, name: str):
        """CPU numpy view of the same row, memoized separately.

        Batch construction must not touch the GPU per card: the old path did a torch.stack per
        EXAMPLE and then `counts[j] += 1` per card, i.e. thousands of tiny CUDA ops per batch, which
        made the builder heavily CPU-bound and far slower than the drafter. Assembling in
        numpy and transferring once is arithmetically identical and removes all of it.
        """
        if name in self._rows_np:
            return self._rows_np[name]
        r = self.row(name)
        v = None if r is None else r.detach().cpu().numpy()
        self._rows_np[name] = v
        return v


def deck_instances(deck: dict[str, int]) -> list[str]:
    out: list[str] = []
    for nm, c in deck.items():
        out.extend([nm] * c)
    return out


def build_example_np(ex: dict, cache: CardCache, rng: random.Random, prefix_dist: str = "uniform"):
    """One (pool, deck) example -> numpy (static, limits, counts, target) over this example's own
    candidate set (drafted non-lands + the 5 basics at an unlimited limit, matching real limited
    deckbuilding). Pure CPU: the caller assembles the batch and transfers once.

    Same any-order autoregressive target as before -- shuffle the deck's instances, cut at a random
    prefix, and predict the distribution over what REMAINS.

    `prefix_dist` controls WHERE that cut lands, and it matters more than it looks:
      "uniform"  k ~ U[0, n). The historical default. Almost every example hands the model a partial
                 deck it can read the answer off `counts`, while k=0 -- the hardest prediction
                 it ever makes, and the one deck COMPOSITION hinges on -- gets a sliver of the
                 signal. Consequence: p^(0) puts far too little mass on basics compared with humans,
                 so decoding by apportionment against p^(0) builds badly under-landed decks.
      "zero"     k = 0 always, i.e. ONE-SHOT set prediction: the target is the whole deck's
                 composition from the pool alone. Justified for LIMITED because pool -> deck is
                 near-unimodal there (the same pool built twice gives nearly the same spells and
                 colour pair), so the autoregressive ability to COMMIT under ambiguity --
                 its one real advantage over an independent head -- buys little. Decode these
                 with decode="apportion", which is the matching rule.
      "short"    k ~ U[0, n/4). Keeps some conditioning while concentrating signal where the
                 model is weak. Hedge between the two.
    """
    pool = ex["pool"]
    names = list(pool.keys()) + list(BASIC_LAND_NAMES)
    raw_limits = [float(pool[n]) for n in pool] + [30.0] * len(BASIC_LAND_NAMES)

    rows, keep_names, keep_limits = [], [], []
    for nm, lim in zip(names, raw_limits):
        r = cache.row_np(nm)
        if r is not None:
            rows.append(r)
            keep_names.append(nm)
            keep_limits.append(lim)
    if not rows:
        return None
    name_to_idx = {n: i for i, n in enumerate(keep_names)}
    static = np.stack(rows)
    limits = np.asarray(keep_limits, dtype=np.float32)

    insts = deck_instances(ex["deck"])
    rng.shuffle(insts)
    if prefix_dist == "zero":
        k = 0
    elif prefix_dist == "short":
        k = rng.randrange(0, max(1, len(insts) // 4))
    else:
        k = rng.randrange(0, max(1, len(insts)))
    counts = np.zeros(len(keep_names), dtype=np.float32)
    target = np.zeros(len(keep_names), dtype=np.float32)
    for nm in insts[:k]:
        j = name_to_idx.get(nm)
        if j is not None:
            counts[j] += 1.0
    tot = 0
    for nm in insts[k:]:
        j = name_to_idx.get(nm)
        if j is not None:
            target[j] += 1.0
            tot += 1
    if tot:
        target /= tot
    # `tot` is returned because the HURDLE loss needs raw counts, and normalising destroys them:
    # target is a distribution over the remaining multiset, so "2 copies of Shock" and "2/40 of the
    # mass" are the same number only if you still know the denominator.
    return static, limits, counts, target, tot


class _StoreView:
    """Lazy list over a DeckBuildStore, so no example dict exists until a batch asks for it."""

    __slots__ = ("store", "idx")

    def __init__(self, store, idx):
        self.store, self.idx = store, list(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.store[self.idx[i]]

    def subset(self, positions):
        return _StoreView(self.store, [self.idx[i] for i in positions])


def make_batch(examples, cache: CardCache, format_static: torch.Tensor,
              batch_size: int, rng: random.Random, device, prefix_dist: str = "uniform",
              assume_skill: float | None = None, assume_traditional: float | None = None):
    chosen, built = [], []
    while len(built) < batch_size:
        ex = examples[rng.randrange(len(examples))]
        b = build_example_np(ex, cache, rng, prefix_dist)
        if b is not None:
            chosen.append(ex); built.append(b)
    max_p = max(b[0].shape[0] for b in built)
    dim = built[0][0].shape[1]

    # *** ONE NUMPY SCRATCH, ONE TRANSFER PER TENSOR. ***
    # The previous version stacked a GPU tensor per example and wrote counts/targets card-by-card
    # into GPU memory -- thousands of tiny CUDA ops per batch. It left the builder heavily
    # CPU-bound, far slower than the drafter, with the card mostly idle.
    st = np.zeros((batch_size, max_p, dim), dtype=np.float32)
    lim = np.zeros((batch_size, max_p), dtype=np.float32)
    cnt = np.zeros((batch_size, max_p), dtype=np.float32)
    tgt = np.zeros((batch_size, max_p), dtype=np.float32)
    tgt_cnt = np.zeros((batch_size, max_p), dtype=np.float32)
    val = np.zeros((batch_size, max_p), dtype=bool)
    vt = np.zeros(batch_size, dtype=np.float32)
    vm = np.zeros(batch_size, dtype=bool)
    for b, ((s_, l_, c_, t_, tot_), ex) in enumerate(zip(built, chosen)):
        p = s_.shape[0]
        st[b, :p] = s_; lim[b, :p] = l_; cnt[b, :p] = c_; tgt[b, :p] = t_; val[b, :p] = True
        tgt_cnt[b, :p] = t_ * float(tot_)
        if ex.get("value") is not None:
            vt[b] = ex["value"]; vm[b] = True

    static = torch.from_numpy(st).to(device)
    limits = torch.from_numpy(lim).to(device)
    counts = torch.from_numpy(cnt).to(device)
    target = torch.from_numpy(tgt).to(device)
    valid = torch.from_numpy(val).to(device)
    target_counts = torch.from_numpy(tgt_cnt).to(device)
    value_target = torch.from_numpy(vt).to(device)
    value_mask = torch.from_numpy(vm).to(device)

    deck_valid = counts > 0
    pool_valid = valid & (limits > 0)
    cand_legal = (limits - counts > 0) & pool_valid
    # *** assume_* FILLS A CONDITIONING INPUT THE CORPUS DOES NOT CARRY. ***
    # The forgerr M-set rows have no `skill` and no `event`, so a fine-tune on them leaves both
    # inputs UNSET while the eval serves skill=0.65 / traditional=1.0 -- an input the fine-tune
    # never saw, which visibly moves the land count. Passing the serve-time value here makes
    # train and serve agree.
    # *** What this does NOT do: teach skill SENSITIVITY. *** A constant input carries no
    # information, so the net can only absorb it as a bias; nothing holds the model at the
    # 0.65 operating point except where it starts. Serving any OTHER skill after such a fine-tune
    # is extrapolation. Fill it with the value you will actually serve, and only that one.
    if any("event" in ex for ex in chosen) or assume_traditional is not None:
        state_event = torch.tensor(
            [(1.0 if ex.get("event", "").endswith("TradDraft") else 0.0)
             if "event" in ex else float(assume_traditional or 0.0)
             for ex in chosen], dtype=torch.float32, device=device)
    else:
        state_event = None
    sk = None
    if any(ex.get("skill") is not None for ex in chosen) or assume_skill is not None:
        default = 0.5 if assume_skill is None else float(assume_skill)
        sk = torch.tensor([ex.get("skill") if ex.get("skill") is not None else default
                           for ex in chosen], dtype=torch.float32, device=device)
    state = dict(
        deck_static=static, deck_counts=counts, deck_limits=limits, deck_valid=deck_valid,
        pool_static=static, pool_counts=counts, pool_limits=limits, pool_valid=pool_valid,
        cand_legal=cand_legal, format_static=format_static.unsqueeze(0).expand(batch_size, -1, -1),
    )
    if sk is not None:
        state["skill"] = sk
    if state_event is not None:
        state["is_traditional"] = state_event
    return state, target, value_target, value_mask, target_counts


def _eval_val(net, val_examples, cache, format_static, batch_size, rng, device, value_weight,
              prefix_dist="uniform", assume_skill=None, assume_traditional=None):
    """Validation loss on a random batch from the held-out set. Uses the SAME prefix
    distribution as training -- scoring a k=0 model on uniform-k batches would compare two
    different objectives and make the arms look further apart than they are."""
    state, target, vt, vm, _tc = make_batch(val_examples, cache, format_static,
                                            min(batch_size, len(val_examples)), rng, device,
                                            prefix_dist, assume_skill, assume_traditional)
    logits, value = net(**state)
    logp = torch.log_softmax(logits.masked_fill(~state["cand_legal"], float("-inf")), dim=-1)
    pol = -(target * logp.nan_to_num(neginf=0.0)).sum(dim=-1).mean()
    vl = F.mse_loss(torch.sigmoid(value[vm]), vt[vm]) if vm.any() else torch.zeros((), device=device)
    return (pol + value_weight * vl).item(), pol.item(), vl.item()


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
    # --scaled-card-table: the embedder carries the scaled structured block itself and the
    # caller must NOT append it again. See the flag's help.
    embedder = MatrixEmbeddingTable(args.embed_matrix, device,
                                    structured=(args.scaled_card_table
                                                or not args.no_embed_structured))
    cache = CardCache(embedder, features, device,
                      append_structured=not args.scaled_card_table)

    if args.deck_store:
        from mtg_deckbuild.deckbuild_stream import DeckBuildStore
        store = DeckBuildStore(args.deck_store, min_games=args.min_games,
                               min_bucket=args.min_bucket, exclude=args.exclude_sets,
                               keep_unscored=args.keep_unscored, shrink_k=args.shrink_k)
        examples = store            # lazy: __len__/__getitem__ is all make_batch needs
        n_scored = sum(int(np.isfinite(sh["ret"][sh["keep"]]).sum()) for sh in store.shards)
        print(f"deckbuild store: {len(store)} human builds from {len(store.shards)} shards "
              f"(min_games={args.min_games}, min_bucket={args.min_bucket}, "
              f"keep_unscored={args.keep_unscored})")
        print(f"  of these, {n_scored} carry a usable RETURN ({100*n_scored/max(len(store),1):.1f}%);"
              f" the rest train the POLICY only (value_mask False, AWR weight 1.0)")
    else:
        examples = []
        for data_path in args.data:
            examples.extend(load_examples(data_path, default_set=args.default_set))
        n_valued = sum(1 for e in examples if e["value"] is not None)
        print(f"{len(examples)} (pool, deck) examples loaded from {len(args.data)} file(s) "
              f"({n_valued} with a win-rate label)")

    # ---- one format universe PER SET ----
    # The builder's format context is the whole set's card pool. Training every set against a single
    # --edition (the old behaviour) teaches "this is what a legal card pool looks like" for exactly
    # one set, which is half of why an M11-trained builder emitted 28-38 land decks on M20. Same fix
    # that multi-set training gave the drafter: build one universe per set_code and feed each
    # example its OWN, so the format head sees real variation instead of a constant.
    store_names = store.universe_names() if args.deck_store else None
    by_set: dict[str, list] = {}
    if args.deck_store:
        for sc, idxs in store.indices_by_set().items():
            by_set[sc] = _StoreView(store, idxs)
    else:
        for e in examples:
            by_set.setdefault(e["set_code"], []).append(e)
    format_static: dict[str, torch.Tensor] = {}
    for sc in sorted(by_set):
        try:
            # 17lands set codes have no Forge edition file; the store carries the set list itself.
            names = (store_names[sc] if store_names is not None
                     else universe_card_names(edition_path_for(sc)))
        except Exception as exc:
            print(f"  WARNING: no edition for set {sc} ({exc}); dropping {len(by_set[sc])} examples")
            continue
        rows = [r for r in (cache.row(n) for n in names) if r is not None]
        format_static[sc] = torch.stack(rows)
    by_set = {k: v for k, v in by_set.items() if k in format_static}
    if not args.deck_store:
        examples = [e for e in examples if e["set_code"] in format_static]
    print(f"sets: { {k: len(v) for k, v in sorted(by_set.items())} }")
    print(f"format universes: { {k: v.shape[0] for k, v in sorted(format_static.items())} }")

    # ---- train / val split, STRATIFIED BY SET so every set is represented on both sides ----
    # *** --val-sets: SELECT ON HELD-OUT SETS, BECAUSE THAT IS THE TRAINING OBJECTIVE. ***
    # The builder is trained multi-set to build decks in sets it has not seen (that is the whole
    # point of the per-set format universe above), so the checkpoint criterion should be measured
    # where no gradient was spent. A held-out BUILD answers a different question: it shares its
    # set's card pool with training, so it measures in-domain fit. Both are honest numbers.
    #
    # Measured on the sibling drafter (train_draft.py -- same selection question, and it has a
    # cross-set eval tool the builder does not), the two are near-INDEPENDENT rather than in
    # conflict: over a long run held-out-pick top-1 rose clearly while cross-set top-1 did not move
    # (inside the noise). So the in-corpus
    # criterion is a WEAK signal for the thing we want, not a misleading one -- worth replacing when
    # the target quantity is directly measurable, not worth distrusting otherwise. (An earlier
    # reading suggesting cross-set COLLAPSE was an artifact of an eval tool dropping the drafter's
    # zero-init additive conditioning inputs; see the note in train_draft.py before re-deriving it.)
    #
    # Distinct from --exclude-sets, which drops a set from the run entirely (used to keep FDN
    # genuinely out-of-sample for downstream eval): a --val-set is still loaded and still scored, it
    # just never appears in a training batch.
    val_sets = parse_val_sets(args.val_sets)
    if val_sets & set(args.exclude_sets or []):
        raise ValueError(f"{sorted(val_sets & set(args.exclude_sets))} is in BOTH --exclude-sets "
                         f"and --val-sets; --exclude-sets never loads it, so there would be nothing "
                         f"to validate on and selection would revert to the in-corpus metric")
    xset_by_set: dict[str, list[dict]] = {}
    split_rng = random.Random(42)
    train_by_set: dict[str, list[dict]] = {}
    val_by_set: dict[str, list[dict]] = {}
    for sc, ex in by_set.items():
        if sc in val_sets:
            # Whole set, unsplit: it is validation-only, so there is no train-side sibling for a
            # build to leak from (the group_of split below exists purely to prevent that).
            xset_by_set[sc] = ex
            continue
        idx = list(range(len(ex)))
        split_rng.shuffle(idx)
        n_val = max(1, int(len(idx) * args.val_fraction))
        if args.deck_store:
            # *** SPLIT BY DRAFT, NOT BY BUILD. *** A player's successive builds come from the SAME
            # 45-card pool and differ by a card or two; a build in val whose sibling is in train is
            # leakage, and it inflates val accuracy exactly where the model looks best.
            gids = sorted({store.group_of(ex.idx[i]) for i in idx})
            split_rng.shuffle(gids)
            n_vg = max(1, int(len(gids) * args.val_fraction))
            vg = set(gids[:n_vg])
            v_pos = [i for i in idx if store.group_of(ex.idx[i]) in vg]
            t_pos = [i for i in idx if store.group_of(ex.idx[i]) not in vg]
            val_by_set[sc] = ex.subset(v_pos)
            train_by_set[sc] = ex.subset(t_pos)
        else:
            val_by_set[sc] = [ex[i] for i in idx[:n_val]]
            train_by_set[sc] = [ex[i] for i in idx[n_val:]]
    n_tr = sum(len(v) for v in train_by_set.values())
    n_va = sum(len(v) for v in val_by_set.values())
    print(f"split: {n_tr} train, {n_va} val")
    if val_sets:
        unmatched = val_sets - set(xset_by_set)
        if unmatched:
            # Loud: the silent failure is "no cross-set metric exists, so selection quietly falls
            # back to the in-corpus one" -- a run that LOOKS cross-set-selected and is not, which
            # the logs cannot show you because the two criteria are near-independent.
            print(f"WARNING: --val-sets {sorted(unmatched)} matched NO set in the corpus "
                  f"(available: {sorted(by_set) + sorted(xset_by_set)})")
        if not xset_by_set:
            raise ValueError("--val-sets matched no sets; refusing to run, since selection would "
                             "silently revert to the in-corpus metric this flag exists to replace")
        print(f"held-out SETS (no gradient, drive *best*/--patience): "
              + "  ".join(f"{sc}={len(xset_by_set[sc])}" for sc in sorted(xset_by_set)))

    # use_meta=False drops the metagame context (ctx 4d -> 3d). It has never been populated
    # anywhere in this repo -- encode_meta has zero call sites -- and it is genuinely unavailable
    # in a draft pod, where all eight seats build simultaneously. The Java BuilderNet is 3d, so a
    # 4d checkpoint cannot be loaded there at all.
    net = DeckBuilderNet(static_dim=cache.static_dim, d_model=args.d_model,
                         use_meta=not args.no_meta).to(device)
    if args.init and Path(args.init).exists():
        payload = torch.load(args.init, map_location=device, weights_only=False)
        if payload.get("static_dim") == cache.static_dim:
            print(f"fine-tuning from {args.init}")
            skipped = load_compatible_state_dict(net, payload["model_state_dict"])
            if skipped:
                print(f"  (skipped {len(skipped)} incompatible-shape/new tensor(s), kept random init: {skipped})")
        else:
            print(f"WARNING: {args.init}'s static_dim={payload.get('static_dim')} != {cache.static_dim} "
                  f"-- training from scratch instead")
    else:
        print("training from scratch (no --init checkpoint)")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = random.Random(0)
    val_rng = random.Random(1)
    best_val_loss = float("inf")
    stale = 0
    # *** FIXED CADENCE, NOT steps//20. ***
    # The old derivation coupled two knobs that have nothing to do with each other: it gave every
    # run exactly 20 evals, so --patience counted a number of STEPS that changed with --steps.
    # A long --steps with a modest --patience tolerated half the run in stagnation; halving --steps silently
    # halved that tolerance, and lengthening a run loosened it. With --eval-every, --patience means
    # a fixed step count. Same fix train_draft.py already carries.
    log_interval = max(1, args.eval_every)

    def _save_ckpt(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # *** RECORD THE WHOLE ARGV, NOT SIX FIELDS. ***
        # The old six could not answer "was this trained with AWR on?" -- not for builder_v1, not
        # for builder_M_ar, and no log survived either, so the question was permanently
        # unanswerable and every comparison against them was confounded by unknowns
        # (awr_beta, prefix_dist, init, lr). See metrics-need-run-provenance: the same omission
        # already made a set of gameplay losses unattributable. A checkpoint that cannot say how it
        # was trained cannot be compared to anything.
        torch.save({"model_state_dict": net.state_dict(), "static_dim": cache.static_dim,
                     "d_model": args.d_model, "trained_sets": set_codes,
                     "embed_matrix": str(args.embed_matrix), "steps": args.steps,
                     "data": [str(d) for d in args.data],
                     "run_config": {k: (str(v) if isinstance(v, Path) else v)
                                    for k, v in sorted(vars(args).items())}}, path)

    set_codes = sorted(train_by_set)
    if args.set_sampling == "uniform":
        # The corpora are wildly unbalanced (m11_limited_deckbuild alone is most of the rows), so
        # volume-weighted sampling spends most steps on M11 and largely reproduces the
        # single-set builder this multi-set run exists to replace. Uniform gives each set equal
        # gradient share, at the cost of over-sampling the small sets.
        set_weights = [1.0] * len(set_codes)
    else:
        set_weights = [len(train_by_set[s]) for s in set_codes]
    print(f"set sampling: {args.set_sampling} -> "
          f"{ {s: round(w/sum(set_weights), 3) for s, w in zip(set_codes, set_weights)} }")

    net.train()
    def _next_batch():
        # One set per step (weighted by data volume), like train_draft.py: the whole batch shares
        # that set's format_static, which both avoids ragged batching AND makes the format context
        # actually VARY across steps -- a constant format head is an untrainable one.
        sc = rng.choices(set_codes, weights=set_weights, k=1)[0]
        return make_batch(
            train_by_set[sc], cache, format_static[sc], args.batch, rng, device,
            args.prefix_dist, args.assume_skill, args.assume_traditional)

    prefetch = BatchPrefetcher(_next_batch) if args.prefetch else None
    for step in range(args.steps):
        state, target, value_target, value_mask, target_counts = (
            prefetch.get() if prefetch is not None else _next_batch())
        hurdle_on = args.split_head and args.prefix_dist == "zero"
        if hurdle_on:
            logits, value, qty, pres = net(**state, return_quantity=True)
        else:
            logits, value = net(**state)
        logp = torch.log_softmax(logits.masked_fill(~state["cand_legal"], float("-inf")), dim=-1)
        per_ex = -(target * logp.nan_to_num(neginf=0.0)).sum(dim=-1)
        hurdle_loss = torch.zeros((), device=device)
        if hurdle_on:
            # *** (PRESENCE, QUANTITY) -- ONE-SHOT ONLY. ***
            # At prefix_dist=zero the target is the WHOLE deck's counts, so one per-card score has
            # to answer two different questions: "in the deck at all" (colour and quality, read off
            # the pool) and "how many copies" (near-pure card identity -- basics ~8, a drafted
            # 2-of ~2, everything else 1). The play net's deck head had this exact collision and
            # splitting it was worth a lot.
            # It is a SELECTION signal, not just a counting one: humans play each copy of a card
            # they drafted twice noticeably more often than a singleton (17lands), and more still at
            # four. A head that cannot say "my second Shock beats a
            # marginal singleton" cannot express that at all.
            # NOT applied under the AR objective: there the target already carries quantity (mass
            # is proportional to copies remaining) and `counts` conditions each step, which is
            # strictly more expressive than a hurdle factorisation.
            # *** THIS IS mtg_az.losses.deck_count_loss, NOT A REIMPLEMENTATION. ***
            # The first version here was BCE + MSE-on-log-count, invented rather than ported, and
            # it under-predicted badly: higher true copy counts came back far too low. Squared error
            # on a log scale, against mostly singletons and very few threes, pulls everything
            # to the mode -- the same collapse the play net's deck head had before it moved to a
            # zero-truncated Poisson, which was worth a lot there.
            # Two properties that reimplementation lost and this restores:
            #   ZERO-TRUNCATED, not plain Poisson: a plain one still has to explain its own mass at
            #   k=0, which drags the rate down for exactly the cards (basics) whose count matters.
            #   SEPARATE DENOMINATORS: a row has ~20 present cards against ~44 absent. Under one
            #   denominator the absent majority dominates and suppresses "a basic is nine copies".
            legal = state["cand_legal"]
            hurdle_loss = deck_count_loss(qty, pres, target_counts, legal.float())
        if args.awr_beta > 0 and value_mask.any():
            # *** ADVANTAGE-WEIGHTED, NOT PLAIN IMITATION. ***
            # The value head only PREDICTS the return; it never changes which cards get built.
            # Weighting the clone by exp(A/beta) is what makes the win rate shape the build. A
            # build is ONE decision, so there is no TD(lambda) here -- the return IS the advantage
            # once centred. Weights only ever pull TOWARD observed builds, so this cannot collapse
            # the policy the way an off-policy gradient would; worst case it degenerates to
            # imitation. Standardise per batch so beta has a consistent scale.
            with torch.no_grad():
                a_std = torch.zeros_like(per_ex)
                v = value_target[value_mask]
                a_std[value_mask] = (v - v.mean()) / (v.std() + 1e-6)
                w = torch.exp(a_std / args.awr_beta).clamp(0.0, args.weight_clip)
                w[~value_mask] = 1.0
                w = w / w.mean().clamp(min=1e-6)
            policy_loss = (w * per_ex).mean()
        else:
            policy_loss = per_ex.mean()
        if value_mask.any():
            value_loss = F.mse_loss(torch.sigmoid(value[value_mask]), value_target[value_mask])
        else:
            value_loss = torch.zeros((), device=device)
        loss = policy_loss + args.value_weight * value_loss + hurdle_loss
        opt.zero_grad(); loss.backward(); opt.step()

        if step % log_interval == 0 or step == args.steps - 1:
            net.eval()
            with torch.no_grad():
                # average one val batch per SET, so checkpoint selection reflects generalization
                # across the whole corpus rather than whichever set got sampled last
                vls, vps, vvs = [], [], []
                for s in set_codes:
                    if not val_by_set.get(s):
                        continue
                    a, b, c = _eval_val(net, val_by_set[s], cache, format_static[s],
                                        args.batch, val_rng, device, args.value_weight,
                                        args.prefix_dist, args.assume_skill,
                                        args.assume_traditional)
                    vls.append(a); vps.append(b); vvs.append(c)
                vl = sum(vls) / len(vls); vp = sum(vps) / len(vps); vv = sum(vvs) / len(vvs)
                # ---- held-out-SET metric: same _eval_val, over sets that got no gradient.
                # Its rng is re-seeded EVERY eval (unlike val_rng above, which is persistent and so
                # resamples): this column drives checkpoint selection, and a criterion that moves
                # because a different subsample was drawn selects partly on the draw. Fixed sample
                # across steps AND across arms -> any change is the model. See the --val-sets block
                # for why this replaces in-corpus v_loss as the criterion: not because v_loss points
                # the wrong way (it does not), but because it is a weak proxy for cross-set skill
                # (a clear in-corpus gain over a long run bought no cross-set gain on the drafter).
                xl = xp = None
                if xset_by_set:
                    xr = random.Random(1)
                    xls, xps = [], []
                    for s in sorted(xset_by_set):
                        for _ in range(XSET_EVAL_BATCHES):
                            a, b, _c = _eval_val(net, xset_by_set[s], cache, format_static[s],
                                                 args.batch, xr, device, args.value_weight,
                                                 args.prefix_dist, args.assume_skill,
                                                 args.assume_traditional)
                            xls.append(a); xps.append(b)
                    xl = sum(xls) / len(xls); xp = sum(xps) / len(xps)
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
            xs = "" if xl is None else f"  |  xset_loss={xl:.4f}  xset_pol={xp:.4f} <-selects"
            print(f"step {step:5d}  loss={loss.item():.4f}  policy={policy_loss.item():.4f}  "
                  f"value={value_loss.item():.4f}  |  "
                  f"v_loss={vl:.4f}  v_pol={vp:.4f}{xs}{marker}", flush=True)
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
    print(f"best  -> {args.out}  (val_loss={best_val_loss:.4f})")
    print(f"final -> {final}")
    return net


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin")
    p.add_argument("--data", type=Path, nargs="+",
                  default=[ROOT / "data" / "deckbuild" / "m11_limited_deckbuild.jsonl"],
                  help="One or more (pool, deck[, winrate]) jsonl files -- combine the plain "
                       "bot-imitation corpus with real self-play win-rate data here")
    p.add_argument("--scaled-card-table", action="store_true",
                   help="the card table the JAVA ACTOR reads. Two card tables exist, identical except the structured block, which card_matrix.bin SCALES by STRUCT_FEATURE_SCALE while the default path here appends it RAW. Both shape-check; a checkpoint trained on one and served on the other sees vectors off by a constant factor on those dims. Set this whenever the checkpoint is for the Java side.")
    p.add_argument("--no-embed-structured", action="store_true",
                   help="the embedding file is TEXT/SCRIPT dims only; the universe's own "
                        "49 structured features are the single copy. Use with a script-"
                        "features matrix to match the play net at 414.")
    p.add_argument("--set-sampling", default="uniform", choices=["uniform", "weighted"],
                  help="how to pick which set a step trains on (see the note in train())")
    p.add_argument("--default-set", default="M11",
                  help="set_code for rows that carry none (the older single-set corpora). The "
                       "format universe is now resolved PER EXAMPLE from its set_code, so --edition "
                       "is gone: a single shared edition was half of why an M11-trained builder "
                       "emitted 28-38 land decks on M20.")
    p.add_argument("--init", type=str, default="",
                    help="Fine-tune from this checkpoint; \"\" (the default) trains from SCRATCH. "
                         "Do NOT init from warmstart.pt or any pre-architecture-change checkpoint: "
                         "load_compatible_state_dict silently drops query_head/value_head (a large share of "
                         "parameters) and leaves them RANDOM.")   # %% : argparse does help % params
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-prefetch", dest="prefetch", action="store_false", default=True,
                   help="build batches inline instead of on a background thread. The builder is "
                        "split evenly cpu/gpu at batch 512, so prefetching "
                        "recovers most of the idle GPU time; this exists to A/B it, not to be used.")
    p.add_argument("--no-meta", action="store_true",
                   help="drop the metagame context, ctx 4d -> 3d. REQUIRED for a checkpoint "
                        "destined for the Java builder, which has it cut.")
    p.add_argument("--split-head", action="store_true",
                   help="Train a (presence, quantity) HURDLE alongside the distribution head. "
                        "Only meaningful with --prefix-dist zero (one-shot): under the AR "
                        "objective the target already carries quantity and `counts` conditions "
                        "each step, which is strictly more expressive than a hurdle.")
    p.add_argument("--qty-weight", type=float, default=0.5,
                   help="Weight on the quantity half of the hurdle, relative to presence. Note a "
                        "loss weight is NOT a learning rate: under Adam it pulls the TRUNK rather "
                        "than the head (see loss-weight-is-not-a-learning-rate), so if the "
                        "quantity head underfits, give it its own lr rather than raising this.")
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--deck-store", type=Path, default=None,
                   help="streaming human deckbuild store (tools/build_deckbuild_data.py)")
    p.add_argument("--shrink-k", type=float, default=0.0,
                   help="Shrink each build's return toward its shard base by games/(games+k) "
                        "before percentile-ranking. 0 = off (historical). Needed once low-game "
                        "builds are kept: one-game builds are mostly 0-1, so "
                        "unshrunk they occupy the extremes of the ranking on a single game. k=4 "
                        "leaves a 7-0 with ~64%% of its edge and a 1-0 with 20%%.")
    p.add_argument("--keep-unscored", action="store_true",
                   help="Keep builds whose RETURN is too noisy to use (games < --min-games), with "
                        "value=None, so they still train the POLICY. min_games drops a large share of the "
                        "17lands store to protect the value head, "
                        "which already has its own mask -- so the imitation signal was being "
                        "discarded for free. Off by default: existing runs stay bit-identical.")
    p.add_argument("--min-games", type=int, default=3,
                   help="drop builds with fewer recorded games -- their return is mostly noise")
    p.add_argument("--exclude-sets", nargs="*", default=[],
                   help="hold these sets out entirely, e.g. FDN, so they stay out-of-sample -- they "
                        "are never loaded, so they are not validated on either. To hold a set out of "
                        "TRAINING but still score it, use --val-sets.")
    p.add_argument("--val-sets", default="",
                   help="comma-separated set codes held out of TRAINING and used as the "
                        "*best*/--patience criterion in place of held-out builds. Empty (the "
                        "default) keeps the in-corpus selection. Unlike --exclude-sets these sets "
                        "ARE loaded and scored, just never trained on. Motivation: cross-set "
                        "generalisation is the objective, and in-corpus fit is a weak proxy for it "
                        "-- on the sibling drafter, a long run moved in-corpus top-1 clearly "
                        "while cross-set did not move.")
    p.add_argument("--min-bucket", type=float, default=0.0,
                   help="skill gate on user_game_win_rate_bucket (e.g. 0.55)")
    p.add_argument("--prefix-dist", default="uniform", choices=["uniform", "zero", "short"],
                   help="where the any-order prefix is cut. 'zero' makes this a ONE-SHOT "
                        "set predictor (decode with apportion); see build_example_np.")
    # *** SET THESE TO WHAT YOU WILL SERVE, on any corpus that lacks the labels. ***
    # The forgerr M-set rows carry no skill and no event, so a fine-tune on them leaves both inputs
    # unset while the eval serves 0.65 / traditional -- enough to move the land count, an
    # input the net met for the first time at serve time. Passing them here closes that.
    # They train a CONSTANT, so they buy agreement, not skill sensitivity: the net can only absorb
    # a constant as a bias, and serving a DIFFERENT skill afterwards is extrapolation. Pass the one
    # value you will serve. See make_batch.
    p.add_argument("--assume-skill", type=float, default=None,
                   help="fill `skill` for examples that have none (e.g. 0.65). Use the value the "
                        "serving path passes; a constant teaches no skill sensitivity.")
    p.add_argument("--assume-traditional", type=float, default=None,
                   help="fill `is_traditional` for examples with no `event` (1.0 = Traditional).")
    p.add_argument("--awr-beta", type=float, default=0.0,
                   help="advantage-weighted regression temperature; 0 = plain imitation. The "
                        "build is ONE decision, so no TD(lambda) -- weight = exp(A_std/beta).")
    p.add_argument("--weight-clip", type=float, default=20.0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=2000,
                   help="validate/log every N steps. Explicit, NOT steps//20: the derived version "
                        "made --patience mean a different number of steps for every --steps value "
                        "(a long run with a modest patience tolerated half the run stagnant).")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after N consecutive evals without a new best (0 = never). With "
                        "--eval-every this is a fixed step count (N * eval_every). Matters "
                        "for unattended runs: every model here has plateaued well before budget.")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "deckbuild" / "deckbuild_net_m11limited.pt")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
