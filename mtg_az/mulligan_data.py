"""Loader for the extracted 17lands mulligan corpus (see tools/extract_17lands_mulligan.py).

Each set is extracted with SET-LOCAL card ids, because a set's file only names its own cards. This
module stitches them onto one global vocabulary so a single model can see every set, and exposes the
per-set card pool that feeds the format encoder.

The row semantics that matter:

    f(cardset, n_to_bottom, num_mulligans) -> P(win)
      pre-bottom  set, k mulls -> hand is the 7 drawn,   n_to_bottom = k
      post-bottom set, k mulls -> hand is the 7-k kept,  n_to_bottom = 0

At k = 0 the two coincide, which is most of the corpus. `n_to_bottom` is a real quantity the model
needs anyway, not a provenance flag -- but it must be fed on EVERY path, including inference.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PRE_BOTTOM_SETS = {"DFT", "ECL", "EOE", "FDN", "FIN", "MSH", "PIO", "SOS", "TDM", "TLA", "TMT"}


@dataclass
class MulliganCorpus:
    """Rows are games. `hand` and `deck_cards` hold GLOBAL card ids, -1 padded."""

    names: list[str]                  # global vocabulary
    set_codes: list[str]              # one per row's set, indexed by `set_id`
    set_pools: list[np.ndarray]       # global card ids per set -- the format encoder's input

    hand: np.ndarray                  # (N, 7) int32
    # Decks are held ONCE and referenced, never expanded per row: many games share each deck, so
    # materialising a (N, 64) card array costs gigabytes in int32 and more again as an int64 tensor,
    # which does not fit alongside everything else in RAM. Index as deck_table[deck_ref].
    deck_table: np.ndarray            # (D, 64) int32, -1 padded, GLOBAL card ids
    deck_ref: np.ndarray              # (N,) int32 -> row of deck_table
    deck_size: np.ndarray             # (D,) int16, per DECK
    set_id: np.ndarray                # (N,) int16 -> index into set_codes / set_pools
    on_play: np.ndarray               # (N,) uint8
    num_mulligans: np.ndarray         # (N,) uint8
    n_to_bottom: np.ndarray           # (N,) uint8
    won: np.ndarray                   # (N,) uint8
    skill_bucket: np.ndarray          # (N,) float32, NaN where missing
    # 0 = PremierDraft (Bo1, Arena-SMOOTHED opening hands), 1 = TradDraft (Bo3, hypergeometric).
    # A required conditioning input, not a provenance tag: the two events have different
    # hand-generating processes, match structures and player populations. Feed it on every path, inference included.
    is_bo3: np.ndarray                # (N,) uint8

    def __len__(self) -> int:
        return len(self.won)

    def summary(self) -> str:
        pre = sum(1 for s in self.set_codes if s in PRE_BOTTOM_SETS)
        return (
            f"MulliganCorpus: {len(self):,} games, {len(self.set_codes)} sets "
            f"({pre} pre-bottom / {len(self.set_codes) - pre} post-bottom), "
            f"{len(self.names):,} cards, "
            f"k=0 {(self.num_mulligans == 0).mean():.1%}, "
            f"Bo3 {self.is_bo3.mean():.1%}, "
            f"skill known {np.isfinite(self.skill_bucket).mean():.1%}"
        )


def load_corpus(
    data_dir: Path,
    sets: list[str] | None = None,
    exclude: list[str] | None = None,
    events: list[str] | None = None,
    valid_only: bool = True,
) -> MulliganCorpus:
    """Load and merge per-set extractions.

    `valid_only` drops rows whose decklist came back incomplete -- a set's file has columns only for
    its own card list, so a deck holding anything outside it loses those cards from the deck AND the
    hand alike. Training on them would teach
    the model that a 4-card opening hand is a real observation.
    """
    data_dir = Path(data_dir)
    pool_paths = sorted(data_dir.glob("*.*.pool.json"))
    if not pool_paths:
        raise FileNotFoundError(f"no *.pool.json under {data_dir}; run tools.extract_17lands_mulligan")

    exclude = set(exclude or [])
    if events is None:
        events = ["PremierDraft", "TradDraft"]

    # (set, event) pairs present on disk, filtered.
    pairs = []
    for p in pool_paths:
        tag, event = p.name.split(".")[0], p.name.split(".")[1]
        if tag in exclude or (sets is not None and tag not in sets) or event not in events:
            continue
        pairs.append((tag, event))
    if not pairs:
        raise ValueError(f"no (set, event) selected from {len(pool_paths)} files under {data_dir}")

    # The card pool is a property of the SET, so both events share one format vector -- otherwise
    # the format encoder would see 63 "formats" that are really 32, and the n=32 capacity argument
    # for keeping it low-capacity would be quietly violated.
    tags = sorted({t for t, _ in pairs})
    pools: dict[str, list[str]] = {}
    for tag, event in pairs:
        cards = json.loads((data_dir / f"{tag}.{event}.pool.json").read_text(encoding="utf-8"))["cards"]
        pools.setdefault(tag, cards)
    names = sorted({n for cards in pools.values() for n in cards})
    name_to_global = {n: i for i, n in enumerate(names)}

    hands, decks, dsizes, setids, deckrefs, bo3s = [], [], [], [], [], []
    onplay, mulls, bottoms, wons, skills = [], [], [], [], []
    tag_to_id = {t: i for i, t in enumerate(tags)}
    set_pools: list[np.ndarray] = [
        np.array([name_to_global[n] for n in pools[t]], dtype=np.int32) for t in tags
    ]
    deck_base = 0

    for tag, event in sorted(pairs):
        si = tag_to_id[tag]
        z = np.load(data_dir / f"{tag}.{event}.npz")
        # local id -> global id, applied by fancy-indexing so -1 padding survives untouched.
        lut = np.array([name_to_global[n] for n in pools[tag]], dtype=np.int32)

        keep = z["valid"].astype(bool) if valid_only else np.ones(len(z["won"]), dtype=bool)

        hands.append(_remap(z["hand"][keep], lut))
        # The deck TABLE is remapped once per set (~168k rows), not once per game (~800k).
        decks.append(_remap(z["deck_cards"], lut))
        dsizes.append(z["deck_size"])
        # Offset so refs index the concatenated table and never collide across sets.
        deckrefs.append(z["deck_ref"][keep].astype(np.int32) + deck_base)
        deck_base += int(z["deck_cards"].shape[0])
        setids.append(np.full(int(keep.sum()), si, dtype=np.int16))
        # Forge shuffles hypergeometrically, like TradDraft (no Arena Bo1 hand smoothing).
        bo3s.append(np.full(int(keep.sum()), event in ("TradDraft", "Forge"), dtype=np.uint8))
        onplay.append(z["on_play"][keep])
        mulls.append(z["num_mulligans"][keep])
        bottoms.append(z["n_to_bottom"][keep])
        wons.append(z["won"][keep])
        skills.append(z["skill_bucket"][keep])

    return MulliganCorpus(
        names=names,
        set_codes=tags,
        set_pools=set_pools,
        hand=np.concatenate(hands),
        deck_table=np.concatenate(decks),
        deck_ref=np.concatenate(deckrefs),
        deck_size=np.concatenate(dsizes),
        set_id=np.concatenate(setids),
        on_play=np.concatenate(onplay),
        num_mulligans=np.concatenate(mulls),
        n_to_bottom=np.concatenate(bottoms),
        won=np.concatenate(wons),
        skill_bucket=np.concatenate(skills),
        is_bo3=np.concatenate(bo3s),
    )


def _remap(local: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Map set-local ids through `lut`, preserving -1 padding."""
    out = np.full(local.shape, -1, dtype=np.int32)
    mask = local >= 0
    out[mask] = lut[local[mask]]
    return out
