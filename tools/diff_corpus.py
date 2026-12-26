"""Are two self-play corpora bit-identical? The behaviour test for an engine optimisation.

A clean same-seed run is EXACTLY deterministic (every deal, every decision, zero diffs), so a
column-by-column diff of two corpora is a complete statement about whether a change altered play --
strictly stronger than a win-rate A/B, and it needs one run per arm instead of three.

Reports the FIRST differing row per column, not just a count: "column X differs" says a change
leaked, while "row 4,412 of game 37" says where to look.

`diff_corpus.py A B --by-deal`: B played some of A's deals (a `--deal-indices` arm against a collection chunk, which
stores games in the order its threads finished them). Each deal B played is matched to A's game of the same seed
(games.tsv) and compared column by column on that game's own rows, candidates and ragged elements, so the baseline is
the corpus already on disk and only the changed arm is run.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(d: Path) -> dict[str, np.ndarray]:
    return {f.stem: np.load(f, mmap_mode="r") for f in sorted(d.glob("*.npy"))}


def _games(d: Path) -> dict[str, tuple[int, str]]:
    """seed -> (corpus game, decks) for the self-play games of a corpus; label -> (corpus game, decks) for a rollout
    corpus's base games and replays, which share their deal's seed (their corpus_game; an older rollout corpus has none,
    and its games.tsv line stands in, which is its corpus game only when one thread wrote it)."""
    out = {}
    threads = set()
    unnumbered = False
    with open(d / "games.tsv", encoding="utf8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            if r.get("phase") == "selfplay" and r.get("corpus_game", "") != "":
                out[r["seed"]] = (int(r["corpus_game"]), r["decks"])
            elif r.get("phase") in ("base", "replay"):
                threads.add(r.get("thread"))
                unnumbered |= r.get("corpus_game", "") == ""
                out[r["label"]] = (int(r["corpus_game"]) if r.get("corpus_game", "") != "" else i, r["decks"])
    # several threads write games.tsv in the order games END and the corpus numbers them in the order they START
    if unnumbered and len(threads) > 1:
        raise SystemExit(f"{d.name}: a rollout corpus written by {len(threads)} threads without corpus_game in games.tsv "
                         "-- its rows cannot be matched to labels; rerun it on a build that records corpus_game, or on one "
                         "thread")
    return out


class _Slicer:
    """One game's slice of every column: rows, candidates (n_cand per row), ragged elements (a *_nnz count per row or
    per candidate) and fixed-width blocks (lib_card's slots per row)."""

    SKIP = {"game"}                                   # the corpus-local game number differs by construction
    # Card columns hold LOCAL ids of the corpus's own card_table.txt, numbered in order of first appearance, so the same
    # card has different ids in a one-deal replay and in a chunk: compared as global ids.
    CARD_COLS = {"zone_card", "lib_card", "known_hand", "opp_hand", "hand_tail_idx", "lib_tail_idx", "cand_primary",
                 "cand_secondary"}

    def __init__(self, cols: dict[str, np.ndarray], d: Path):
        from mtg_az.rnad_feed import load_local_to_global
        self.c = cols
        self.l2g = np.asarray(load_local_to_global(d / "card_table.txt"))
        self.game = np.asarray(cols["game"])
        self.R = self.game.shape[0]
        self.n_cand = np.asarray(cols["n_cand"]).astype(np.int64)
        self.C = int(self.n_cand.sum())
        self.cand_off = np.concatenate([[0], np.cumsum(self.n_cand)]).astype(np.int64)
        self.starts = {}

    def count_col(self, name: str):
        base = name
        for suf in ("_idx", "_val", "_p"):
            if name.endswith(suf):
                base = name[: -len(suf)]
                break
        if name in ("zone_card", "zone_slot"):
            base = "zone"
        cnt = base + "_nnz"
        return cnt if cnt in self.c and cnt != name else None

    def _start(self, cnt: str) -> np.ndarray:
        if cnt not in self.starts:
            n = np.asarray(self.c[cnt]).astype(np.int64)
            self.starts[cnt] = np.concatenate([[0], np.cumsum(n)])
        return self.starts[cnt]

    def rows(self, g: int) -> tuple[int, int]:
        r = np.flatnonzero(self.game == g)
        if r.size == 0:
            raise KeyError(g)
        assert r[-1] - r[0] + 1 == r.size, f"game {g}'s rows are not contiguous"
        return int(r[0]), int(r[-1]) + 1

    def slice(self, name: str, r0: int, r1: int) -> np.ndarray:
        x = self.c[name]
        n = x.shape[0]
        cnt = self.count_col(name)
        c0, c1 = int(self.cand_off[r0]), int(self.cand_off[r1])
        if cnt is not None:
            st = self._start(cnt)
            per_row = self.c[cnt].shape[0] == self.R
            e0, e1 = (int(st[r0]), int(st[r1])) if per_row else (int(st[c0]), int(st[c1]))
            return self._global(name, np.asarray(x[e0:e1]))
        if n == self.R:
            return self._global(name, np.asarray(x[r0:r1]))
        if n == self.C:
            return self._global(name, np.asarray(x[c0:c1]))
        if n % self.R == 0:
            w = n // self.R
            return self._global(name, np.asarray(x[r0 * w:r1 * w]))
        raise ValueError(f"column {name}: {n} entries fit neither rows ({self.R}) nor candidates ({self.C})")


    def _global(self, name: str, v: np.ndarray) -> np.ndarray:
        if name not in self.CARD_COLS:
            return v
        v = v.astype(np.int64)
        ok = (v >= 0) & (v < len(self.l2g))
        return np.where(ok, self.l2g[np.clip(v, 0, len(self.l2g) - 1)], v)


def _same(x: np.ndarray, y: np.ndarray) -> bool:
    if x.shape != y.shape:
        return False
    if x.dtype.kind == "f":
        return np.array_equal(x, y) or bool((np.isnan(x) == np.isnan(y)).all()) and np.array_equal(
            np.nan_to_num(x), np.nan_to_num(y))
    return np.array_equal(x, y)


def loaded_or_refuse(a_dir: Path, b_dir: Path):
    """Both corpora's columns. *** A MISSING OR EMPTY CORPUS IS NOT A COMPARISON. *** Without this, a run that died
    before writing anything compared zero columns and printed IDENTICAL as its last line."""
    a, b = load(a_dir), load(b_dir)
    for d, cols in ((a_dir, a), (b_dir, b)):
        if not cols:
            print(f"*** NO CORPUS: {d} has no .npy columns -- nothing was compared, NOT IDENTICAL.", flush=True)
            sys.exit(2)
    return a, b


def by_deal(a_dir: Path, b_dir: Path) -> int:
    a, b = loaded_or_refuse(a_dir, b_dir)
    ga, gb = _games(a_dir), _games(b_dir)
    sa, sb = _Slicer(a, a_dir), _Slicer(b, b_dir)
    cols = sorted((set(a) & set(b)) - _Slicer.SKIP)
    if set(a) != set(b):
        # a column on one side only is a difference: the verdict below cannot be IDENTICAL
        print(f"COLUMN SETS DIFFER  only in {a_dir.name}: {sorted(set(a) - set(b))}  only in {b_dir.name}: "
              f"{sorted(set(b) - set(a))} -- NOT IDENTICAL", flush=True)
        return 1
    print(f"deals in {b_dir.name}: {len(gb)}; {len(cols)} columns compared per deal", flush=True)
    same = differ = missing = 0
    first_bad = {}
    for i, (seed, (g_b, decks_b)) in enumerate(sorted(gb.items(), key=lambda e: e[1][0])):
        if seed not in ga:
            missing += 1
            print(f"  seed {seed}: not in {a_dir.name}", flush=True)
            continue
        g_a, decks_a = ga[seed]
        if decks_a != decks_b:
            differ += 1
            print(f"  seed {seed}: DIFFERENT DECKS -- not the same deal", flush=True)
            continue
        ra, rb = sa.rows(g_a), sb.rows(g_b)
        bad = [k for k in cols if not _same(sa.slice(k, *ra), sb.slice(k, *rb))]
        if bad:
            differ += 1
            for k in bad:
                first_bad.setdefault(k, seed)
            print(f"  seed {seed} (A game {g_a}, B game {g_b}): {ra[1] - ra[0]} vs {rb[1] - rb[0]} rows, "
                  f"{len(bad)} columns differ: {bad[:6]}", flush=True)
        else:
            same += 1
        if (i + 1) % 20 == 0:
            print(f"  ... {i + 1} deals: {same} identical, {differ} differ, {missing} missing", flush=True)
    if differ or missing:
        print(f"\n*** {differ} of {same + differ} deals differ ({missing} not in {a_dir.name}) -- NOT behaviour-neutral."
              f" First deal per column: {first_bad}", flush=True)
        return 1
    print(f"IDENTICAL: {same} deals, {len(cols)} columns each, zero differences.", flush=True)
    return 0


def main() -> int:
    if "--by-deal" in sys.argv:
        args = [x for x in sys.argv[1:] if x != "--by-deal"]
        return by_deal(Path(args[0]), Path(args[1]))
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    a, b = loaded_or_refuse(a_dir, b_dir)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    bad = 0
    if only_a or only_b:
        print(f"COLUMN SETS DIFFER  only in {a_dir.name}: {only_a}  only in {b_dir.name}: {only_b}")
        bad += len(only_a) + len(only_b)   # a column on one side only is a difference
    for k in sorted(set(a) & set(b)):
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            print(f"  DIFF {k}: shape {x.shape} vs {y.shape}")
            bad += 1
            continue
        if x.dtype.kind == "f":
            same = np.array_equal(x, y) or (np.isnan(x) == np.isnan(y)).all() and np.array_equal(
                np.nan_to_num(x), np.nan_to_num(y))
        else:
            same = np.array_equal(x, y)
        if not same:
            ne = np.nonzero((x != y).any(axis=tuple(range(1, x.ndim))) if x.ndim > 1 else x != y)[0]
            print(f"  DIFF {k}: {ne.size} of {x.shape[0]} rows differ, first at row {ne[0]}")
            bad += 1
    n = next((np.asarray(v).shape[0] for v in a.values()), 0)
    if bad:
        print(f"\n*** {bad} column(s) differ over {n} rows -- the change is NOT behaviour-neutral.")
        return 1
    print(f"IDENTICAL: {len(set(a) & set(b))} columns, {n} rows, zero differences.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
