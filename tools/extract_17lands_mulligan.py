"""Extract opening-hand / deck / outcome rows from the 17lands game_data dump.

Produces the training corpus for the v2 mulligan head (see ~/.claude/plans/mulligan-head-v2.md).
Every row is one game: the hand the player actually kept, the deck it came from, whether they were
on the play, how many times they mulliganed, whether they won, and their skill bucket.

Games from one (draft_id, build_index) share a deck, so decks are stored once in a per-set table and
referenced by index -- that turns ~22M x 40 card ids into ~22M int32 refs plus a small table.

Each set also gets its unweighted CARD POOL (every card the set's schema names), which is the input
to the format encoder. Unweighted on purpose: play rates are richer, but a genuinely novel format
would not have them, so the encoder has to learn pool-composition -> format-effect.

Usage:
    python -m tools.extract_17lands_mulligan                     # all Premier sets
    python -m tools.extract_17lands_mulligan --sets FDN KTK      # just these
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# num_mulligans is broken upstream in DMU (~all zeros; verified the column is correctly located and
# HBG parses normally at the same index). Anything mulligan-related must exclude it.
BROKEN_SETS = {"DMU"}

# Bo1 (PremierDraft) and Bo3 (TradDraft) are extracted separately and carried as distinct rows with
# an is_bo3 flag, NOT pooled. Bo3's much higher mulligan rate than Bo1's is explained: Arena
# smooths Bo1 opening hands toward the deck's land ratio, so the two events have genuinely different
# hand-generating processes.
#
# Bo3 is worth extracting for COVERAGE, not just volume. Premier kept hands almost never contain
# 5-landers, Trad's do far more often, and a hypergeometric draw -- what the search's V(k) does,
# and what Forge deals -- puts real mass there. Training on Bo1 alone asks the model about a
# region it has barely seen.
DEFAULT_EVENT = "PremierDraft"

# 17lands changed what opening_hand_<card> MEANS partway through the corpus, by draft date rather
# than by schema version (both groups straddle the old/new column layout, so the schema test does
# not find it). For a game with k mulligans the counts sum to:
#   7 - k  -- the final KEPT hand          ("post-bottom", drafted before ~2024-11-12)
#   7      -- the seven drawn pre-bottoming ("pre-bottom", FDN onward)
# At k = 0 the two are identical, which is most of the corpus. Hardcoded because it is a property
# of the dump, but
# verified against the data per set -- a future re-release could move a set across the line.
PRE_BOTTOM_SETS = {"DFT", "ECL", "EOE", "FDN", "FIN", "MSH", "PIO", "SOS", "TDM", "TLA", "TMT"}

MAX_HAND = 7
# STORAGE width of the extracted deck array -- a DIFFERENT quantity from
# mulligan_features.MAX_DECK, which is how many cards the policy reads at inference. Decks are 40
# but sideboard-y builds run to the mid-40s; padded here, with the real size stored alongside.
MAX_DECK = 64

_NONZERO = re.compile(r"[1-9][0-9]*")


def open_any(path: Path):
    """game_data files are inconsistently packaged: some are real tar.gz, some are plain gz.
    Trying tar first and falling back is the only thing that reads all 33."""
    try:
        tar = tarfile.open(path, "r:gz")
        return tar.extractfile(tar.getmembers()[0])
    except Exception:
        return gzip.open(path, "rb")


class Schema:
    """Resolves the two 17lands layouts.

    Both put a contiguous per-card block at column 18. They differ in where the skill columns live:
      old (AFR-era):  user_win_rate_bucket / user_n_games_bucket are columns 0 and 1, nothing after.
      new (KTK-era):  user_n_games_bucket / user_game_win_rate_bucket are the last two columns.
    Resolving by name is not optional -- the leading columns are reordered between them too.
    """

    def __init__(self, header: list[str]):
        self.header = header
        self.meta_idx = {c: i for i, c in enumerate(header[:18])}
        self.trailing_skill = header[-1] == "user_game_win_rate_bucket"

        if self.trailing_skill:
            self.wr_getter = None  # taken from the rsplit tail
        else:
            if "user_win_rate_bucket" not in self.meta_idx:
                raise ValueError("neither schema matched: no win-rate bucket column found")
            self.wr_meta = self.meta_idx["user_win_rate_bucket"]
            self.ngames_meta = self.meta_idx["user_n_games_bucket"]

        block = header[18:len(header) - (2 if self.trailing_skill else 0)]
        self.block_width = len(block)

        # block-relative column -> (kind, card_name)
        self.block_cols: dict[int, tuple[str, str]] = {}
        pool: set[str] = set()
        for j, col in enumerate(block):
            if col.startswith("opening_hand_"):
                name = col[len("opening_hand_"):]
                self.block_cols[j] = ("hand", name)
                pool.add(name)
            elif col.startswith("deck_"):
                name = col[len("deck_"):]
                self.block_cols[j] = ("deck", name)
                pool.add(name)
        self.pool = sorted(pool)
        if not self.pool:
            raise ValueError("no opening_hand_/deck_ columns found")

    def split_row(self, line: str) -> tuple[list[str], str, str, str]:
        """-> (meta[0:18], block, n_games_bucket, win_rate_bucket).

        Only the first 18 fields are split individually; the ~1400-column card block stays as one
        string for the nonzero scan. Splitting it fully costs minutes over the corpus and the scan
        needs the string anyway.
        """
        if self.trailing_skill:
            head, ngames, wr = line.rsplit(",", 2)
            meta = head.split(",", 18)
            return meta[:18], meta[18], ngames, wr
        meta = line.split(",", 18)
        return meta[:18], meta[18], meta[self.ngames_meta], meta[self.wr_meta]

    def scan(self, block: str):
        """Yield (kind, card_name, count) for the nonzero entries only.

        The block is almost all zeros, so finding the few nonzero fields beats materialising a
        full-width list per row. Comma counting is incremental: each str.count scans only the gap
        since the previous match, so the total scanned per row is one pass over the block.
        """
        pos = 0
        col = 0
        cols = self.block_cols
        for m in _NONZERO.finditer(block):
            start = m.start()
            col += block.count(",", pos, start)
            pos = start
            entry = cols.get(col)
            if entry is not None:
                yield entry[0], entry[1], int(m.group())


def detect_pre_bottom(path: Path, schema: "Schema", probe: int = 400) -> bool:
    """Measure the opening-hand size on mulliganed rows to decide which era this set is from.

    Cheap pre-pass (a few thousand rows). Cross-checked against PRE_BOTTOM_SETS by the caller so a
    re-released dump that moves a set across the line fails loudly instead of silently mislabelling
    every mulligan row in it.
    """
    fh = io.TextIOWrapper(open_any(path), encoding="utf-8", newline="")
    next(fh)  # header
    mull_i = schema.meta_idx["num_mulligans"]
    seen = Counter()
    rows = 0
    for line in fh:
        meta, block, _ng, _wr = schema.split_row(line.rstrip("\r\n"))
        if int(meta[mull_i] or 0) > 0:
            seen[sum(c for kind, _, c in schema.scan(block) if kind == "hand")] += 1
            if sum(seen.values()) >= probe:
                break
        rows += 1
        if rows >= 200_000:
            break
    total = sum(seen.values())
    if total < 20:
        raise ValueError(f"{path.name}: only {total} mulligan rows in probe; cannot detect era")
    return seen[MAX_HAND] / total > 0.9


def _as_bool(v: str) -> int:
    return 1 if v in ("True", "true", "1") else 0


def _as_float(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        return float("nan")


def extract_set(path: Path, out_dir: Path, limit: int | None = None) -> dict:
    tag = path.name.split(".")[1]
    event = path.name.split(".")[2]
    fh = io.TextIOWrapper(open_any(path), encoding="utf-8", newline="")
    header = next(csv.reader(fh))  # csv only for the header: card names contain commas and are quoted
    schema = Schema(header)

    pre_bottom = detect_pre_bottom(path, schema)
    if pre_bottom != (tag in PRE_BOTTOM_SETS):
        raise ValueError(
            f"{tag}: measured pre_bottom={pre_bottom} but PRE_BOTTOM_SETS says "
            f"{tag in PRE_BOTTOM_SETS}. The dump changed; update PRE_BOTTOM_SETS and re-check "
            f"which opening-hand semantics each set uses before trusting any k>=1 row."
        )

    name_to_id = {n: i for i, n in enumerate(schema.pool)}

    hands = []
    deck_refs = []
    on_play = []
    num_mulls = []
    n_to_bottom = []
    won = []
    skill = []
    n_games = []

    deck_table: list[np.ndarray] = []
    deck_sizes: list[int] = []
    deck_key_to_ref: dict[tuple[str, str], int] = {}

    draft_i = schema.meta_idx["draft_id"]
    build_i = schema.meta_idx["build_index"]
    play_i = schema.meta_idx["on_play"]
    mull_i = schema.meta_idx["num_mulligans"]
    won_i = schema.meta_idx["won"]

    n = 0
    size_mismatch = 0
    oversized_decks = 0
    t0 = time.time()

    for line in fh:
        line = line.rstrip("\r\n")
        meta, block, ngames_s, wr_s = schema.split_row(line)

        deck_key = (meta[draft_i], meta[build_i])
        ref = deck_key_to_ref.get(deck_key)

        hand = np.full(MAX_HAND, -1, dtype=np.int16)
        h = 0
        need_deck = ref is None
        deck_arr = np.full(MAX_DECK, -1, dtype=np.int16) if need_deck else None
        d = 0

        for kind, name, count in schema.scan(block):
            if kind == "hand":
                cid = name_to_id[name]
                for _ in range(count):
                    if h < MAX_HAND:
                        hand[h] = cid
                        h += 1
            elif need_deck:
                cid = name_to_id[name]
                for _ in range(count):
                    if d < MAX_DECK:
                        deck_arr[d] = cid
                        d += 1
                    else:
                        oversized_decks += 1

        if need_deck:
            ref = len(deck_table)
            deck_table.append(deck_arr)
            deck_sizes.append(d)
            deck_key_to_ref[deck_key] = ref

        mulls = int(meta[mull_i] or 0)
        # Pre-bottom sets record the seven drawn (k still to be bottomed); post-bottom sets record
        # the final kept hand (nothing left to bottom). Conditioning on the count is what makes the
        # two eras one function -- see the plan's semantics-split section.
        bottom = mulls if pre_bottom else 0
        expected = MAX_HAND if pre_bottom else MAX_HAND - mulls
        if h != expected:
            size_mismatch += 1

        hands.append(hand)
        deck_refs.append(ref)
        on_play.append(_as_bool(meta[play_i]))
        num_mulls.append(mulls)
        n_to_bottom.append(bottom)
        won.append(_as_bool(meta[won_i]))
        skill.append(_as_float(wr_s))
        n_games.append(_as_float(ngames_s))

        n += 1
        if limit and n >= limit:
            break

    hands_a = np.stack(hands) if hands else np.zeros((0, MAX_HAND), dtype=np.int16)
    deck_cards_a = np.stack(deck_table) if deck_table else np.zeros((0, MAX_DECK), dtype=np.int16)
    deck_size_a = np.asarray(deck_sizes, dtype=np.int16)
    deck_ref_a = np.asarray(deck_refs, dtype=np.int32)
    num_mulls_a = np.asarray(num_mulls, dtype=np.uint8)

    # Validity mask. A set's schema only has columns for the cards 17lands gave it; a deck holding
    # anything outside that column set loses those cards silently, from the DECK AND THE HAND alike
    # (PIO, a large reprint pool, reads some rows as undersized decks with short hands).
    # Undersized decks are the tell. Kept rather than dropped so the rate stays auditable, but
    # nothing downstream should train on them -- a 4-card opening hand is not a real observation.
    expected_hand = np.where(
        np.full(len(num_mulls_a), pre_bottom), MAX_HAND, MAX_HAND - num_mulls_a.astype(np.int16)
    )
    hand_ok = (hands_a >= 0).sum(axis=1) == expected_hand
    deck_ok = deck_size_a[deck_ref_a] >= 40 if len(deck_ref_a) else np.zeros(0, dtype=bool)
    valid = (hand_ok & deck_ok).astype(np.uint8)

    payload = {
        "hand": hands_a,
        "deck_ref": deck_ref_a,
        "on_play": np.asarray(on_play, dtype=np.uint8),
        "num_mulligans": num_mulls_a,
        "n_to_bottom": np.asarray(n_to_bottom, dtype=np.uint8),
        "won": np.asarray(won, dtype=np.uint8),
        "skill_bucket": np.asarray(skill, dtype=np.float32),
        "n_games_bucket": np.asarray(n_games, dtype=np.float32),
        "deck_cards": deck_cards_a,
        "deck_size": deck_size_a,
        "valid": valid,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tag}.{event}.npz", **payload)
    # The card POOL is a property of the set, not the event, so both events of a set share one
    # format vector. Writing it per file keeps extraction independent; the loader dedupes by set.
    (out_dir / f"{tag}.{event}.pool.json").write_text(
        json.dumps({"set": tag, "event": event, "cards": schema.pool}, indent=1), encoding="utf-8"
    )

    mull_rate = float((payload["num_mulligans"] > 0).mean()) if n else 0.0
    kept7 = payload["num_mulligans"] == 0
    wr7 = float(payload["won"][kept7].mean()) if kept7.any() else float("nan")
    stats = {
        "set": tag,
        "event": event,
        "games": n,
        "decks": len(deck_table),
        "pool_cards": len(schema.pool),
        "schema": "new" if schema.trailing_skill else "old",
        "hand_semantics": "pre-bottom" if pre_bottom else "post-bottom",
        "mulligan_rate": round(mull_rate, 4),
        "kept7_win_rate": round(wr7, 4),
        "hand_size_mismatch": size_mismatch,
        "invalid_rows": int(n - valid.sum()),
        "invalid_frac": round(float(1.0 - valid.mean()), 5) if n else 0.0,
        "oversized_decks": oversized_decks,
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  {tag} {event[:4]}: {n:>8,} games  {len(deck_table):>7,} decks  {len(schema.pool):>3} pool  "
        f"mull={mull_rate:.4f}  wr7={wr7:.4f}  invalid={stats['invalid_frac']:.4f}  "
        f"[{stats['schema']}/{'pre' if pre_bottom else 'post'}]  {stats['seconds']}s",
        flush=True,
    )
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-data", type=Path, default=ROOT / "data" / "17lands" / "game_data")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "17lands" / "mulligan")
    ap.add_argument("--sets", nargs="*", default=None, help="Set codes to extract (default: all)")
    ap.add_argument("--event-type", default=DEFAULT_EVENT,
                    choices=("PremierDraft", "TradDraft"),
                    help="PremierDraft is Bo1 (smoothed hands); TradDraft is Bo3 (hypergeometric)")
    ap.add_argument("--limit", type=int, default=None, help="Rows per set (smoke tests)")
    args = ap.parse_args()

    paths = sorted(p for p in args.game_data.iterdir() if f".{args.event_type}." in p.name)
    selected = []
    for p in paths:
        tag = p.name.split(".")[1]
        if tag in BROKEN_SETS:
            print(f"  {tag}: SKIPPED (num_mulligans broken upstream)")
            continue
        if args.sets and tag not in args.sets:
            continue
        selected.append(p)

    print(f"Extracting {len(selected)} sets -> {args.out}")
    all_stats = [extract_set(p, args.out, args.limit) for p in selected]

    total = sum(s["games"] for s in all_stats)
    pooled_mull = sum(s["mulligan_rate"] * s["games"] for s in all_stats) / max(total, 1)
    invalid = sum(s["invalid_rows"] for s in all_stats)
    n_pre = sum(1 for s in all_stats if s["hand_semantics"] == "pre-bottom")
    print(f"\nTotal: {total:,} games across {len(all_stats)} sets "
          f"({n_pre} pre-bottom, {len(all_stats) - n_pre} post-bottom)")
    print(f"Pooled mulligan rate: {pooled_mull:.4f}")
    print(f"Invalid rows (incomplete decklist): {invalid:,} ({invalid / max(total, 1):.4%})")
    worst = sorted(all_stats, key=lambda s: -s["invalid_frac"])[:5]
    print("Worst sets by invalid fraction: "
          + ", ".join(f"{s['set']} {s['invalid_frac']:.3%}" for s in worst))

    (args.out / f"extract_stats.{args.event_type}.json").write_text(
        json.dumps({"sets": all_stats, "total_games": total}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
