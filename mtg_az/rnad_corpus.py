"""Read the packed self-play corpus as R-NaD needs it: whole games, in order, decoded on the GPU.

WHY NOT `IndexedReplayDataset`. That loader plus `chunk_window_shuffle` exist to RANDOMISE rows for
supervised training, which is the opposite of what v-trace wants (plan item M3). v-trace scans
backwards over one game's timeline with both seats interleaved and must see rows sorted by
`(game, decision index)`; a misordered row makes the estimator bootstrap off the wrong successor
state, which is the one quantity it exists to get right.

The corpus already satisfies that: whole games in contiguous blocks, no decreasing
`decision_index`, no decreasing turn. The in-process writer appends a whole game
under one lock, so the bridge-era failure that scattered combat rows cannot occur. This reader
ASSERTS it rather than assuming it, because the property is load-bearing and cheap to check.

*** THE DECODE HAPPENS ON THE GPU, AND THE REASON IS THE TRANSFER, NOT THE SCATTER. ***

The sparse form IS the corpus: scalars, zone features and candidate features are stored as
(idx, val, nnz) triples. `zone_feat` and `cand_feat` are very sparsely occupied, so expanding on the
CPU and shipping the dense block would push far more bytes across PCIe than the non-zeros do, and
burn host CPU that the self-play side wants for playing games.

So this loader hands over COORDINATES and `Coo.to_torch` materialises on the device with a single
`index_put_`. The host work per batch is then a few `repeat`/`cumsum` calls over the non-zeros
only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TERMINAL_TRUNCATED = 3      # CorpusWriter.TERMINAL_TRUNCATED
TERMINAL_DRAW = 4           # CorpusWriter.TERMINAL_DRAW: a drawn game, whose result 0 IS the outcome

# Padded candidate cells per row of a full batch that an UNSHUFFLED batch may use before it is split (iter_batches).
# A batch pads every candidate tensor to its widest row, and n_cand has a long, rare tail (a spell offered once per
# legal target), so in corpus order one such row multiplies a whole batch's candidate tensors and can tip a card into
# spilling. Relative to the batch size because each caller sized its batch for ordinary rows; set well above the width
# of an ordinary batch, so only that rare tail is split and every ordinary batch is yielded exactly as before.
WIDE_BATCH_CELLS = 96
# The same budget for a GRADIENT pass (the trainers pass it to their shuffled iter_batches). Tighter than the no-grad
# budget above, because the backward holds every per-candidate activation of the forward: at the no-grad budget a batch
# of a very wide decision (a token army offered one option per token) still exhausts the device. Set just above the
# width length bucketing gives an ordinary batch, so only a batch holding that tail is split.
GRAD_BATCH_CELLS = 32


class CorpusFiles:
    """The files of one Java-written corpus directory, by name: format.json, the column `<name>.npy` files and
    card_table.txt. ONE owner of the on-disk layout: RnadCorpus reads through it, and so does any tool that needs
    raw columns without RnadCorpus's training-time checks (tools/hold_relabel, tools/known_hand). A reader that opens
    the files itself is a second place a layout change has to be made."""

    def __init__(self, path: str | Path):
        self.dir = Path(path)

    def format(self) -> dict:
        return json.loads((self.dir / "format.json").read_text())

    @staticmethod
    def listed(fmt: dict, key: str) -> list:
        """A list-valued format.json field; a corpus that recorded the list as its Python repr string is evaluated."""
        v = fmt[key]
        return eval(v) if isinstance(v, str) else v

    def path(self, name: str) -> Path:
        return self.dir / (name + ".npy")

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def load(self, name: str, mmap: bool = False) -> np.ndarray:
        """One column; `mmap` maps it read-only instead of reading it in."""
        return np.load(self.path(name), mmap_mode="r") if mmap else np.load(self.path(name))

    def card_names(self, table: str = "card_table.txt") -> dict[int, str]:
        """corpus-local card index -> card name, from the corpus's card table."""
        out = {}
        for line in open(self.dir / table, encoding="utf-8"):
            if not line.startswith("#"):
                p = line.rstrip("\n").split("\t")
                out[int(p[0])] = p[2] if len(p) > 2 else ""
        return out


def _budget_spans(widths: np.ndarray, budget: int) -> list[tuple[int, int]]:
    """Cut one batch, in order, into consecutive [lo, hi) spans with span length x its widest row <= budget.

    Greedy: each span is as long as the budget allows, so the fewest batches come out and none is reordered. A row
    wider than the whole budget forms a span of its own (it cannot be made smaller)."""
    spans, lo, w = [], 0, 0
    for j, x in enumerate(np.asarray(widths, dtype=np.int64).tolist()):
        nw = max(w, x)
        if j > lo and (j - lo + 1) * nw > budget:
            spans.append((lo, j))
            lo, w = j, x
        else:
            w = nw
    spans.append((lo, len(widths)))
    return spans


@dataclass
class Coo:
    """A batch's non-zeros as flat coordinates, plus the dense shape they expand into."""
    dst: tuple                 # int64 index arrays, one per destination axis
    val: np.ndarray            # float32 values
    shape: tuple               # dense shape to materialise

    def to_torch(self, torch, device):
        """Materialise on `device`. One transfer of the non-zeros, one scatter, no host dense."""
        out = torch.zeros(self.shape, dtype=torch.float32, device=device)
        if len(self.val) == 0:
            return out
        idx = [torch.as_tensor(d, device=device) for d in self.dst]
        out.index_put_(tuple(idx), torch.as_tensor(self.val, device=device))
        return out

    @property
    def nbytes(self) -> int:
        return int(self.val.nbytes + sum(d.nbytes for d in self.dst))

    @property
    def dense_nbytes(self) -> int:
        return int(np.prod(self.shape) * 4)


@dataclass
class Batch:
    """One padded batch, with the big feature blocks left SPARSE until they reach the device."""
    row: np.ndarray            # (B,) corpus row index
    scalars: Coo               # -> (B, n_scalars)
    zone_feat: Coo             # -> (B, zone_slots, card_feat_dim)
    cand_feat: Coo             # -> (B, K, cand_feat_dim)
    cand_pfeat: Coo            # -> (B, K, card_feat_dim)  the PRIMARY entity's card features
    cand_sfeat: Coo            # -> (B, K, card_feat_dim)  the SECONDARY entity's
    zone_slot: np.ndarray      # (B, zone_slots) local card index per slot
    lib_card: np.ndarray       # (B, lib_slots)
    edges: np.ndarray          # (B, max_card_edges, card_edge_cols)
    n_edges: np.ndarray        # (B,)
    cand_mask: np.ndarray      # (B, K)
    cand_primary: np.ndarray   # (B, K)
    cand_secondary: np.ndarray # (B, K)
    cand_owned: np.ndarray     # (B, K) flags bit 0 -- secondary is one of MY permanents
    cand_is_player: np.ndarray # (B, K) flags bit 1 -- secondary is a player, not a card
    cand_tslot: np.ndarray     # (B, K) the target's flat zone slot (zone * max_cards + slot), -1 for none
    chosen: np.ndarray         # (B,)
    mu: np.ndarray             # (B,)
    seat: np.ndarray           # (B,)
    game: np.ndarray           # (B,)
    lib_h: Coo | None = None   # -> (B, lib_slots): per library slot, h = w - 1 of its weight (CorpusWriter lib_w)
    zone_h: Coo | None = None  # -> (B, zone_slots): per zone slot, h = w - 1 of its weight (CorpusWriter zone_w)
    lib_tail_idx: np.ndarray | None = None  # (B, T) LOCAL card indices of the opponent library's tail, -1 padded
    lib_tail_p: np.ndarray | None = None    # (B, T) their probabilities within the tail
    hand_tail_idx: np.ndarray | None = None  # (B, T) the opponent HAND zone's tail (estimate_hand view only)
    hand_tail_p: np.ndarray | None = None

    def to_torch(self, torch, device, candidates: bool = True) -> dict:
        """Everything the net needs, on `device`. The sparse blocks expand here.

        `candidates=False` leaves out the three candidate feature blocks: a value-only consumer never reads them, and
        they are the batch's biggest tensors, dense at (batch x widest row x feature width) -- one wide spell decision
        made them gigabytes of transfer and scatter per step for nothing.
        """
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        return {
            "scalars": self.scalars.to_torch(torch, device),
            "zone_feat": self.zone_feat.to_torch(torch, device),
            **({"cand_feat": self.cand_feat.to_torch(torch, device),
                "cand_pfeat": self.cand_pfeat.to_torch(torch, device),
                "cand_sfeat": self.cand_sfeat.to_torch(torch, device)} if candidates else {}),
            "cand_owned": t(self.cand_owned, torch.float32),
            "cand_is_player": t(self.cand_is_player, torch.float32),
            "zone_slot": t(self.zone_slot, torch.long),
            "lib_card": t(self.lib_card, torch.long),
            # Zone slot weights as h = w - 1 (a collapsed zone's shared slots); a corpus without them: h = 0.
            "zone_h": (self.zone_h.to_torch(torch, device) if self.zone_h is not None
                       else torch.zeros(self.zone_slot.shape, dtype=torch.float32, device=device)),
            # Library slot weights as h = w - 1; a corpus written before they existed is unweighted (h = 0).
            "lib_h": (self.lib_h.to_torch(torch, device) if self.lib_h is not None
                      else torch.zeros(self.lib_card.shape, dtype=torch.float32, device=device)),
            **({"lib_tail_idx": t(self.lib_tail_idx, torch.long), "lib_tail_p": t(self.lib_tail_p, torch.float32)}
               if self.lib_tail_idx is not None else {}),
            **({"hand_tail_idx": t(self.hand_tail_idx, torch.long), "hand_tail_p": t(self.hand_tail_p, torch.float32)}
               if self.hand_tail_idx is not None else {}),
            "edges": t(self.edges, torch.long),
            "n_edges": t(self.n_edges, torch.long),
            "cand_mask": t(self.cand_mask, torch.float32),
            "cand_primary": t(self.cand_primary, torch.long),
            "cand_secondary": t(self.cand_secondary, torch.long),
            "cand_tslot": t(self.cand_tslot, torch.long),
            "chosen": t(self.chosen, torch.long),
            "mu": t(self.mu, torch.float32),
            "seat": t(self.seat, torch.long),
        }

    @property
    def transfer_nbytes(self) -> int:
        """What actually crosses PCIe, against what a CPU-side expand would have sent."""
        sparse = (self.scalars.nbytes + self.zone_feat.nbytes + self.cand_feat.nbytes
                  + self.cand_pfeat.nbytes + self.cand_sfeat.nbytes)
        other = (self.zone_slot.nbytes + self.lib_card.nbytes + self.edges.nbytes
                 + self.cand_mask.nbytes + self.cand_primary.nbytes + self.cand_secondary.nbytes)
        return sparse + other

    @property
    def dense_nbytes(self) -> int:
        return (self.scalars.dense_nbytes + self.zone_feat.dense_nbytes
                + self.cand_feat.dense_nbytes + self.cand_pfeat.dense_nbytes
                + self.cand_sfeat.dense_nbytes)


# Which opponent library zone a corpus is read with when the caller names none: "recorded" (the columns as collected)
# or "estimate" (the backfilled estimate, tools/opp_pool_estimator.py backfill). A trainer sets it once from its flag,
# so every corpus it opens -- including ones opened deep inside helpers -- reads the same view.
DEFAULT_OPP_VIEW = "recorded"

# recorded column -> its backfilled estimate
_EST_COLS = {n: n.replace("lib_card", "lib_card_est").replace("lib_w_", "lib_w_est_").replace("lib_tail_", "lib_tail_est_")
             for n in ("lib_card", "lib_w_idx", "lib_w_val", "lib_w_nnz", "lib_tail_idx", "lib_tail_p", "lib_tail_nnz")}
# estimate_hand: the same, with a THIRD library zone (the opponent's estimated hand) after the two, and that zone's
# own tail (opp_pool_estimator backfill --target hand)
_HAND_COLS = {**_EST_COLS, "lib_card": "lib3_card_est", "lib_w_idx": "lib3_w_est_idx", "lib_w_val": "lib3_w_est_val",
              "lib_w_nnz": "lib3_w_est_nnz", "hand_tail_idx": "hand_tail_est_idx", "hand_tail_p": "hand_tail_est_p",
              "hand_tail_nnz": "hand_tail_est_nnz"}
OPP_VIEWS = ("recorded", "estimate", "estimate_hand")


class RnadCorpus:
    """Column store over one packed corpus directory, plus ragged candidate offsets."""

    def __init__(self, path: str | Path, expect_layout_hash: str | None = None, opp_view: str | None = None,
                 pad_narrower_cand: bool = False):
        self.dir = Path(path)
        files = CorpusFiles(self.dir)
        self.opp_view = opp_view or DEFAULT_OPP_VIEW
        if self.opp_view == "estimate_hand":
            # a corpus Java wrote with -Daz.handzone already holds the estimate_hand grid natively (three library
            # zones, the hand tail): read it as recorded, so one view serves a backfilled corpus and a native one
            _f = files.format()
            if int(_f.get("num_lib_zones", 2)) >= 3 and not (Path(path) / "hand_est_meta.json").exists():
                self.opp_view = "recorded"            # native and never re-estimated: its own zones are the view
        if self.opp_view not in OPP_VIEWS:
            raise ValueError("opp_view %r: one of %s" % (self.opp_view, OPP_VIEWS))
        self._cols = {"estimate": _EST_COLS, "estimate_hand": _HAND_COLS}.get(self.opp_view, {})
        # *** THE ESTIMATE SWAPS THE WHOLE ZONE OR NOTHING. *** Its card ids are locals of card_table_est.txt (the
        # recorded table plus the estimated cards it lacked), so its slots, weights and tail are read together and
        # the feed must resolve them through that table; mixing any one recorded column back in misreads cards.
        self.card_table = self.dir / "card_table.txt"
        if self.opp_view != "recorded":
            for meta in ("est_meta.json",) + (("hand_est_meta.json",) if self.opp_view == "estimate_hand" else ()):
                if not (self.dir / meta).exists():
                    raise ValueError("%s has no backfilled %s: run opp_pool_estimator backfill" % (self.dir, meta))
            self.card_table = self.dir / "card_table_est.txt"
        self.fmt = files.format()
        if self.opp_view == "estimate_hand":
            # the grid the backfill wrote (my library, their pool, their hand): three zones whatever the corpus
            # recorded -- a 2-zone oracle corpus and a re-estimated native 3-zone one alike. "+ 1" read a native
            # corpus as four. Every shape below and the net built from this corpus read it from here.
            # A corpus recorded with -Daz.topzones has its known-top zones after those three; the backfill carries
            # them through (opp_pool_estimator backfill_hand), so the grid is then the recorded count.
            self.fmt["num_lib_zones"] = max(3, int(self.fmt["num_lib_zones"]))

        # *** REFUSE A LAYOUT MISMATCH AT LOAD, DO NOT WARN. ***
        # Two hand-maintained encoders drifting silently is a failure this project already had: a
        # 4-zone/10-scalar snapshot left behind while the other side moved to 6 zones plus per-card
        # features, which made every in-JVM evaluation a different function from the trained net.
        # The hash exists so that cannot recur quietly.
        if expect_layout_hash is not None and self.fmt.get("layout_hash") != expect_layout_hash:
            raise ValueError(
                "corpus layout_hash %s != this build's %s -- the corpus was written by a different "
                "encoder. Regenerate it or check out the matching commit; do NOT train across a "
                "layout change." % (self.fmt.get("layout_hash"), expect_layout_hash))

        # *** AND THE CANDIDATE WIDTH SEPARATELY, BECAUSE THE HASH DOES NOT COVER IT. ***
        # `layout_hash` is derived from `data/encoder_layout.txt`, which has no candidate section --
        # that block's vocabulary is Forge's ApiType enum, so Java owns it and publishes
        # `data/candidate_layout.txt` instead (see mtg_az/candidate_layout). So a candidate-block
        # change moves the width while leaving the hash alone, and until 2026-09-07 the check above
        # would wave that corpus straight through to be reshaped at the wrong stride. Every other
        # block on this path fails loudly; this one did not.
        from mtg_az.candidate_layout import cand_feat_dim
        want = cand_feat_dim()
        got = self.fmt.get("cand_feat_dim")
        if got is None:
            raise ValueError(
                "%s/format.json carries no cand_feat_dim, so it predates 2026-09-07 and was "
                "written at a NARROWER candidate vector than the %d this build reads. That "
                "mismatch is invisible to layout_hash and would silently misalign every candidate "
                "feature. Re-collect the corpus." % (self.dir, want))
        if int(got) != want and not (pad_narrower_cand and int(got) < want):
            raise ValueError(
                "corpus cand_feat_dim %d != this build's %d -- the candidate block moved. "
                "Re-collect the corpus; do NOT train across it." % (int(got), want))
        # pad_narrower_cand (opt-in, tools/fit_hold_columns.py): the block is APPEND-ONLY, so a narrower corpus's columns
        # are this build's first ones and the rest read as zero. Exact only for a net whose weights on those columns
        # are zero (tools/add_lib_zones.py), which is the caller's to guarantee.
        self.cand_padded_from = int(got) if int(got) < want else None

        def col(name):
            return files.load(self._cols.get(name, name), mmap=True)

        def has(name):
            return files.has(self._cols.get(name, name))

        self.game = np.asarray(col("game"))
        self.seat = np.asarray(col("seat"))
        self.chosen = np.asarray(col("chosen"))
        self.mu = np.asarray(col("mu"))
        self.result = np.asarray(col("result"))
        # A rollout replay retired at its label horizon (CorpusWriter.TERMINAL_TRUNCATED) keeps its rows but has no
        # outcome: its stored 0 means UNKNOWN, not a draw. NaN makes a reader that treats it as an outcome fail
        # loudly instead of fitting toward a draw.
        self.truncated = np.zeros(len(self.result), dtype=bool)
        if (self.dir / "terminal_reason.npy").exists():
            self.truncated = np.asarray(col("terminal_reason")) == TERMINAL_TRUNCATED
            if self.truncated.any():
                self.result = self.result.astype(np.float32)
                self.result[self.truncated] = np.nan
        self.decision_index = np.asarray(col("decision_index"))
        self.turn = np.asarray(col("turn"))
        self.n_cand = np.asarray(col("n_cand")).astype(np.int64)
        self.decision_type = np.asarray(col("decision_type"))
        # 1 where a rule, not the policy, made the pick (CorpusWriter by_rule); a corpus written before the column has
        # none marked, which is what its rows were treated as
        self.by_rule = (np.asarray(col("by_rule")).astype(bool) if has("by_rule")
                        else np.zeros(len(self.game), dtype=bool))

        self._raw = {n: np.asarray(col(n)) for n in (
            "scalars_idx", "scalars_val", "scalars_nnz",
            "zone_slot", "zone_card", "zone_nnz",
            "zone_feat_idx", "zone_feat_val", "zone_feat_nnz",
            "lib_card", "edge", "edge_nnz",
            "cand_primary", "cand_secondary", "cand_flags",
            "cand_feat_idx", "cand_feat_val", "cand_feat_nnz",
            "cand_pfeat_idx", "cand_pfeat_val", "cand_pfeat_nnz",
            "cand_sfeat_idx", "cand_sfeat_val", "cand_sfeat_nnz",
        )}

        # Optional: each candidate's target slot (CorpusWriter cand_tslot). A corpus written before it reads as -1
        # everywhere: no target vector, which is exactly what a net without target_slot ever saw.
        self.has_cand_tslot = (self.dir / "cand_tslot.npy").exists()
        if self.has_cand_tslot:
            self._raw["cand_tslot"] = np.asarray(col("cand_tslot"))
        # Optional: zone slot weights (ZoneEncode.COLLAPSE), recorded as h = w - 1 by CorpusWriter.
        self.has_zone_w = has("zone_w_nnz")
        if self.has_zone_w:
            for n in ("zone_w_idx", "zone_w_val", "zone_w_nnz"):
                self._raw[n] = np.asarray(col(n))
        # Optional: library slot weights (mean-library encoding), recorded as h = w - 1 by CorpusWriter.
        self.has_lib_w = has("lib_w_nnz")
        if self.has_lib_w:
            for n in ("lib_w_idx", "lib_w_val", "lib_w_nnz"):
                self._raw[n] = np.asarray(col(n))
        # Optional: the opponent library's tail slot (ragged per row), CorpusWriter lib_tail_*.
        self.has_lib_tail = has("lib_tail_nnz")
        self.tail_start = {}
        # the hand zone's tail: the estimate_hand view's backfill, or a corpus Java wrote with -Daz.handzone
        hand_tail = self.opp_view == "estimate_hand" or (self.opp_view == "recorded" and has("hand_tail_nnz"))
        for z in ("lib_tail", "hand_tail") if hand_tail else ("lib_tail",):
            if z == "lib_tail" and not self.has_lib_tail:
                continue
            for n in ("idx", "p", "nnz"):
                self._raw[f"{z}_{n}"] = np.asarray(col(f"{z}_{n}"))
            nt = self._raw[f"{z}_nnz"].astype(np.int64)
            self.tail_start[z] = (np.cumsum(nt) - nt).astype(np.int64)

        # Ragged candidate offsets: candidate c of row r lives at cand_off[r] + c (through cand_ix once the
        # candidates are collapsed: collapse_candidates).
        self.cand_off = np.concatenate([[0], np.cumsum(self.n_cand)[:-1]]).astype(np.int64)
        self.n_cand_total = int(self.n_cand.sum())
        self.cand_ix = None

        self.n_scalars = len(self.fmt["scalars"])
        self.card_feat_dim = int(self.fmt["card_feat_dim"])
        self.zone_slots = int(self.fmt["num_zones"]) * int(self.fmt["max_cards"])
        self.lib_slots = int(self.fmt["num_lib_zones"]) * int(self.fmt["max_lib_cards"])
        self.edge_cols = int(self.fmt["card_edge_cols"])
        self.max_edges = int(self.fmt["max_card_edges"])

        # *** START OFFSETS ARE CORPUS CONSTANTS AND ARE COMPUTED ONCE. ***
        # `_coo_rows` and `_coo_cand` each opened with np.cumsum(nnz) over the WHOLE column, and
        # between them they run five times per batch: twice over the rows and three times over the
        # candidates. That is O(corpus) work to assemble ONE batch -- it was the entire training
        # step, with the GPU idling -- and invisible because it is one short line that looks like
        # bookkeeping. Hoisting only some of them is not enough: the cost comes back the moment the
        # corpus grows.
        self._starts: dict[str, np.ndarray] = {}
        self.zone_start = (np.cumsum(self._raw["zone_nnz"]) - self._raw["zone_nnz"]).astype(np.int64)
        self.edge_start = (np.cumsum(self._raw["edge_nnz"]) - self._raw["edge_nnz"]).astype(np.int64)

        self._check_order()

    # ------------------------------------------------------------------ integrity

    def _check_order(self) -> None:
        """Whole games contiguous, and each one's decisions non-decreasing.

        A gate, not a warning. v-trace's correctness rests on it, and a non-monotonic turn number
        is an exact detector -- it produced no false positives on the bridge-era corpora.
        """
        g = self.game
        if len(g) == 0:
            raise ValueError("empty corpus: %s" % self.dir)
        starts = np.flatnonzero(np.diff(g) != 0) + 1
        blocks = np.split(np.arange(len(g)), starts)
        if len(blocks) != len(np.unique(g)):
            raise ValueError(
                "games are NOT contiguous (%d blocks for %d games). v-trace needs whole games in "
                "one run of rows." % (len(blocks), len(np.unique(g))))
        for b in blocks:
            if np.any(np.diff(self.decision_index[b]) < 0):
                raise ValueError("decision_index decreases inside game %d" % g[b[0]])
            if np.any(np.diff(self.turn[b]) < 0):
                raise ValueError(
                    "turn number decreases inside game %d -- the exact detector for a misordered "
                    "row. v-trace would bootstrap off the wrong successor state." % g[b[0]])
        self.game_blocks = blocks

    def __len__(self) -> int:
        return len(self.game)

    def cand_dim(self) -> int:
        from mtg_az.candidate_layout import cand_feat_dim
        return cand_feat_dim()

    # ------------------------------------------------------------------ batching

    def iter_batches(self, rows: np.ndarray, batch_size: int, shuffle: bool = False,
                     rng: np.random.Generator | None = None, prefetch: int = 3,
                     bucket: int = 64, cell_budget: int | None = None):
        """Yield padded batches, ASSEMBLED AHEAD OF DEMAND. Rows in the given order unless shuffle.

        The target pass wants `shuffle=False` so writes back into per-candidate arrays stay
        sequential; the gradient pass wants `shuffle=True`.

        PREFETCH, AND IT IS CURRENTLY WORTH NOTHING. The reasoning that led here was wrong in an
        instructive way.

        Assembly once took about as long as the GPU compute, which looked exactly like the sibling
        project's case for a prefetch thread. It was not. A little of it was memmap reads; the rest
        was a `np.cumsum` over every row recomputed to assemble each batch, plus two Python loops
        doing one tiny slice assignment per row. Hoisting the cumsums into __init__ and replacing
        the loops with the same repeat/cumsum gather the zone block already used roughly halved the
        step and left assembly too small to hide. OVERLAP WAS THE WRONG ANSWER TO WORK THAT SHOULD
        NOT HAVE EXISTED.

        The thread is kept because it is free (no speedup, order identical) and it covers a
        regression: if assembly ever grows again, the overlap is already there. A thread rather
        than DataLoader workers because on Windows a process pool re-opens every memmap per worker
        and pays spawn on each epoch -- the sibling project's finding, and this loader has the same
        shape.

        ORDER IS UNCHANGED. One worker draining one generator yields exactly the sequence the
        inline version did, so a seeded run is reproducible batch for batch. `prefetch=0` restores
        fully inline assembly, which is what the equivalence check uses.

        LENGTH BUCKETED, AND THAT IS THE BIG ONE. Every candidate tensor is padded to K, the
        batch's LARGEST n_cand -- so one fat row sets the width for the whole batch. On a Forge
        corpus n_cand is small on average with a long tail, so a random batch is padded far past
        its mean and most of all candidate compute is padding. Sorting by
        n_cand inside a shuffled window of `bucket` batches makes each batch near-uniform in width
        and collapses that waste, then the batch ORDER is shuffled again so training does not see
        widths in ascending order.

        The cost is that rows in a batch now share a similar candidate count, which is a mild
        correlation -- the same trade every length-bucketed text pipeline makes. `bucket=0` restores
        pure random batching. shuffle=False is not bucketed: the target pass needs corpus order.

        AN OVER-WIDE UNSHUFFLED BATCH IS SPLIT, NEVER REORDERED. With shuffle=False nothing bounds a
        batch's width, so one rare wide row pads the whole batch's candidate tensors to its own width.
        A batch whose rows x widest row exceeds `cell_budget` (default batch_size x WIDE_BATCH_CELLS;
        0 = never split) is yielded as consecutive smaller batches instead (`_budget_spans`): the same
        rows, in the same order, with the same contents, so a consumer that writes outputs per row sees
        nothing change but the batch boundaries. A single row wider than the budget goes alone. A
        consumer that needs ONE batch of exactly `batch_size` rows passes cell_budget=0. shuffle=True
        is split only when its trainer passes a cell_budget: length bucketing gathers a window's widest
        rows into one batch, so a single very wide decision (hundreds of options) pads a full batch to
        its width and that batch's per-candidate tensors no longer fit on the device. Its batches under
        the budget are unchanged.

        NOT CHUNK-WINDOWED. The sibling also batches in chunk windows for memmap page locality;
        that is deliberately NOT ported. It addresses a working set larger than RAM, and a
        generation here is entirely resident, so it would buy no pages while making
        every batch a handful of consecutive runs from the same few games. Correlated batches for
        no measured gain is a bad trade; revisit if a corpus ever stops fitting.
        """
        rows = np.asarray(rows)
        if shuffle:
            rng = rng or np.random.default_rng()
            rows = rows[rng.permutation(len(rows))]
            if bucket:
                rows = self._bucket_by_width(rows, batch_size, bucket, rng)
        if shuffle:
            budget = 0 if cell_budget is None else int(cell_budget)
        else:
            budget = batch_size * WIDE_BATCH_CELLS if cell_budget is None else int(cell_budget)

        def produce():
            for i in range(0, len(rows), batch_size):
                chunk = rows[i:i + batch_size]
                w = self.n_cand[chunk]
                if budget and len(chunk) and len(chunk) * int(w.max()) > budget:
                    for lo, hi in _budget_spans(w, budget):
                        yield self._make_batch(chunk[lo:hi])
                else:
                    yield self._make_batch(chunk)

        if not prefetch:
            yield from produce()
            return

        import queue
        import threading
        q: queue.Queue = queue.Queue(maxsize=prefetch)
        DONE = object()
        err = []

        def worker():
            try:
                for b in produce():
                    q.put(b)
            except BaseException as e:          # re-raised in the consumer, never swallowed
                err.append(e)
            finally:
                q.put(DONE)

        t = threading.Thread(target=worker, daemon=True, name="rnad-batch-prefetch")
        t.start()
        try:
            while True:
                item = q.get()
                if item is DONE:
                    break
                yield item
            if err:
                raise err[0]
        finally:
            # A consumer that stops early (break, or an exception) must not leave the worker
            # blocked forever on a full queue holding the corpus open.
            if t.is_alive():
                try:
                    while q.get_nowait() is not DONE:
                        pass
                except queue.Empty:
                    pass

    def _bucket_by_width(self, rows: np.ndarray, batch_size: int, bucket: int,
                         rng: np.random.Generator) -> np.ndarray:
        """Sort by n_cand within windows of `bucket` batches, then shuffle the batch order."""
        window = max(1, batch_size * bucket)
        out = np.empty_like(rows)
        for i in range(0, len(rows), window):
            w = rows[i:i + window]
            out[i:i + window] = w[np.argsort(self.n_cand[w], kind="stable")]
        # Reorder whole batches so widths do not arrive monotonically.
        starts = np.arange(0, len(out), batch_size)
        order = rng.permutation(len(starts))
        return np.concatenate([out[starts[k]:starts[k] + batch_size] for k in order])


    def _make_batch(self, rows: np.ndarray) -> Batch:
        b = len(rows)
        k = int(self.n_cand[rows].max())

        scalars = self._coo_rows("scalars", rows, (b, self.n_scalars))
        zf = self._coo_rows("zone_feat", rows, (b, self.zone_slots * self.card_feat_dim))
        # Split the flat feature axis into (slot, feat) on the COORDINATES -- nothing dense is
        # built here, so the reshape costs two integer ops per non-zero.
        zone_feat = Coo(dst=(zf.dst[0], zf.dst[1] // self.card_feat_dim,
                             zf.dst[1] % self.card_feat_dim),
                        val=zf.val, shape=(b, self.zone_slots, self.card_feat_dim))

        # zone_slot / zone_card store OCCUPIED SLOTS ONLY, counted by zone_nnz -- the pad slot is
        # never written, which is where most of the packing win came from.
        zn = self._raw["zone_nnz"]
        starts = self.zone_start
        n = zn[rows]
        total = int(n.sum())
        zone = np.zeros((b, self.zone_slots), dtype=np.int64)
        if total:
            dst_row = np.repeat(np.arange(b), n)
            src = np.repeat(starts[rows], n) + (
                np.arange(total) - np.repeat(np.cumsum(n) - n, n))
            zone[dst_row, self._raw["zone_slot"][src].astype(np.int64)] = \
                self._raw["zone_card"][src].astype(np.int64)

        lib = self._raw["lib_card"].reshape(-1, self.lib_slots)[rows].astype(np.int64)

        # Same repeat/cumsum gather as the zone block above: one fancy-index instead of a
        # Python loop doing one tiny slice assignment per row.
        en = self._raw["edge_nnz"]
        edges = np.zeros((b, self.max_edges, self.edge_cols), dtype=np.int64)
        ne = en[rows]
        etotal = int(ne.sum())
        if etotal:
            edst_row = np.repeat(np.arange(b), ne)
            eslot = np.arange(etotal) - np.repeat(np.cumsum(ne) - ne, ne)
            esrc = np.repeat(self.edge_start[rows], ne) + eslot
            edges[edst_row, eslot] = self._raw["edge"][esrc]

        nc = self.n_cand[rows]
        cand_mask = (np.arange(k)[None, :] < nc[:, None]).astype(np.float32)
        cp = np.zeros((b, k), dtype=np.int64)
        cs = np.zeros((b, k), dtype=np.int64)
        fl = np.zeros((b, k), dtype=np.int64)
        ts = np.full((b, k), -1, dtype=np.int64)
        ctotal = int(nc.sum())
        if ctotal:
            cdst_row = np.repeat(np.arange(b), nc)
            cslot = np.arange(ctotal) - np.repeat(np.cumsum(nc) - nc, nc)
            csrc = np.repeat(self.cand_off[rows], nc) + cslot
            if self.cand_ix is not None:
                csrc = self.cand_ix[csrc]
            cp[cdst_row, cslot] = self._raw["cand_primary"][csrc]
            cs[cdst_row, cslot] = self._raw["cand_secondary"][csrc]
            fl[cdst_row, cslot] = self._raw["cand_flags"][csrc]
            if self.has_cand_tslot:
                ts[cdst_row, cslot] = self._raw["cand_tslot"][csrc]

        lib_h = self._coo_rows("lib_w", rows, (b, self.lib_slots)) if self.has_lib_w else None
        zone_h = self._coo_rows("zone_w", rows, (b, self.zone_slots)) if self.has_zone_w else None
        tails = {z: self._tail_rows(z, rows) for z in self.tail_start}
        tail_idx, tail_p = tails.get("lib_tail", (None, None))
        hand_tail_idx, hand_tail_p = tails.get("hand_tail", (None, None))
        # *** bit 2: MASKED AT THIS DECISION. *** The veto found the option changes nothing and the actor drew its pick
        # without it (NetAgent.resampleMasked); the recorded mu is over the masked set, so every consumer's softmax must
        # leave it out too, or the importance ratio compares two different distributions. The recorded pick is never
        # masked: a flag on it would be a writer bug, and masking it would put -inf in every loss.
        vetoed = ((fl >> 2) & 1).astype(bool)
        if vetoed.any():
            vetoed[np.arange(b), self.chosen[rows].astype(np.int64)] = False
            cand_mask[vetoed] = 0.0
        return Batch(row=rows, scalars=scalars, zone_feat=zone_feat, lib_h=lib_h, zone_h=zone_h,
                     lib_tail_idx=tail_idx, lib_tail_p=tail_p, hand_tail_idx=hand_tail_idx, hand_tail_p=hand_tail_p,
                     cand_feat=self._coo_cand(rows, k), zone_slot=zone, lib_card=lib,
                     edges=edges, n_edges=en[rows], cand_mask=cand_mask,
                     cand_pfeat=self._coo_cand(rows, k, "cand_pfeat", self.card_feat_dim),
                     cand_sfeat=self._coo_cand(rows, k, "cand_sfeat", self.card_feat_dim),
                     cand_primary=cp, cand_secondary=cs, cand_tslot=ts,
                     # bit 0 owned, bit 1 is_player -- CorpusWriter packs them into one int8
                     cand_owned=(fl & 1).astype(np.float32),
                     cand_is_player=((fl >> 1) & 1).astype(np.float32),
                     chosen=self.chosen[rows],
                     mu=self.mu[rows], seat=self.seat[rows], game=self.game[rows])

    def collapse_candidates(self) -> dict:
        """Merge each row's INTERCHANGEABLE candidates and drop its NO-OP untaps, in place. Returns counts.

        Interchangeable: everything recorded about the option is equal -- its card, its target, its flags and all
        three feature blocks -- and only the target's board slot differs (two tapped Forests, two identical
        tokens). The net cannot tell such options apart except by slot, so they are one choice; the row keeps the
        first and a recorded pick of any of them becomes that one. A no-op untap: an untap ability (api_untap)
        aimed at a card that is not tapped, which changes nothing (Voyaging Satyr offers one per land). A
        recorded pick is never dropped. Rows only shrink: a row's batch padding is set by its widest member, and
        an ability with one option per land padded whole batches.
        """
        n = self.n_cand.astype(np.int64)
        N = int(n.sum())
        if N == 0:
            return {"candidates": 0, "kept": 0, "merged": 0, "noop_untaps": 0}
        row = np.repeat(np.arange(len(n)), n)
        M = np.uint64(0xFFFFFFFFFFFFFFFF)

        def seg_hash(prefix: str, salt: int) -> np.ndarray:
            idx = self._raw[prefix + "_idx"].astype(np.uint64)
            vb = self._raw[prefix + "_val"].view(np.uint16).astype(np.uint64)
            with np.errstate(over="ignore"):
                h = ((idx + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)) ^ ((vb + np.uint64(1))
                                                                                 * np.uint64(0xC2B2AE3D27D4EB4F))
                h ^= h >> np.uint64(29)
                cs = np.concatenate([[np.uint64(0)], np.cumsum(h, dtype=np.uint64)])     # sums wrap mod 2**64
            st = self._block_starts(prefix)
            nnz = self._raw[prefix + "_nnz"].astype(np.int64)
            with np.errstate(over="ignore"):
                return (cs[st + nnz] - cs[st]) & M

        with np.errstate(over="ignore"):
            key = (seg_hash("cand_feat", 11) * np.uint64(3) + seg_hash("cand_pfeat", 13) * np.uint64(5)
                   + seg_hash("cand_sfeat", 17) * np.uint64(7)
                   + self._raw["cand_primary"].astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93)
                   + self._raw["cand_secondary"].astype(np.uint64) * np.uint64(0xA0761D6478BD642F)
                   + self._raw["cand_flags"].astype(np.uint8).astype(np.uint64) * np.uint64(0xE7037ED1A0B428DB))
        gid = np.arange(N)
        order = np.lexsort((gid, key, row))
        first = np.ones(N, bool)
        first[1:] = (row[order][1:] != row[order][:-1]) | (key[order][1:] != key[order][:-1])
        head = order[np.maximum.accumulate(np.where(first, np.arange(N), 0))]
        rep_of = np.empty(N, np.int64)
        rep_of[order] = head

        # no-op untaps: an untap ability whose card target carries no 'tapped' feature
        api = self.fmt["cand_feat"].index("api_untap")
        fi, fn = self._raw["cand_feat_idx"], self._raw["cand_feat_nnz"].astype(np.int64)
        is_untap = np.zeros(N, bool)
        is_untap[np.repeat(gid, fn)[(fi == api) & (self._raw["cand_feat_val"] != 0)]] = True
        si, sn = self._raw["cand_sfeat_idx"], self._raw["cand_sfeat_nnz"].astype(np.int64)
        tapped = np.zeros(N, bool)
        tapped[np.repeat(gid, sn)[(si == self.fmt["card_feat"].index("tapped")) & (self._raw["cand_sfeat_val"] != 0)]] = True
        card_target = (self._raw["cand_secondary"] != 0) & ((self._raw["cand_flags"].astype(np.int64) & 2) == 0)
        noop = is_untap & card_target & ~tapped

        has = n > 0
        ch = np.where(has, np.clip(self.chosen.astype(np.int64), 0, np.maximum(n - 1, 0)), 0)
        chosen_gid = np.where(has, self.cand_off + ch, -1)
        keep = rep_of == gid
        protect = np.zeros(N, bool)
        protect[rep_of[chosen_gid[has]]] = True
        drop_noop = noop & keep & ~protect
        keep &= ~drop_noop
        # a candidate merged into a dropped no-op is dropped with it
        keep_rank = np.cumsum(keep) - 1
        n_new = np.bincount(row[keep], minlength=len(n))
        off_new = np.concatenate([[0], np.cumsum(n_new)[:-1]]).astype(np.int64)
        new_chosen = self.chosen.copy()
        new_chosen[has] = keep_rank[rep_of[chosen_gid[has]]] - off_new[has]
        self.cand_ix = np.flatnonzero(keep).astype(np.int64)
        self.chosen = new_chosen
        self.n_cand = n_new.astype(self.n_cand.dtype)
        self.cand_off = off_new
        self.n_cand_total = int(n_new.sum())
        return {"candidates": N, "kept": int(keep.sum()), "merged": int((rep_of != gid).sum()),
                "noop_untaps": int(drop_noop.sum()), "widest_before": int(n.max()), "widest_after": int(n_new.max())}

    def _block_starts(self, prefix: str) -> np.ndarray:
        """Start offset of every row's (or candidate's) run in a packed block, computed once."""
        cached = self._starts.get(prefix)
        if cached is None:
            nnz = self._raw[prefix + "_nnz"]
            cached = (np.cumsum(nnz) - nnz).astype(np.int64)
            self._starts[prefix] = cached
        return cached

    def _tail_rows(self, z: str, rows: np.ndarray):
        """(B, T) local ids (-1 pad) and probabilities of one tail zone's ragged entries for these rows."""
        nt = self._raw[f"{z}_nnz"][rows].astype(np.int64)
        b = len(rows)
        width = max(1, int(nt.max()) if b else 1)
        idx = np.full((b, width), -1, np.int64)
        p = np.zeros((b, width), np.float32)
        total = int(nt.sum())
        if total:
            dst = np.repeat(np.arange(b), nt)
            pos = np.arange(total) - np.repeat(np.cumsum(nt) - nt, nt)
            src = np.repeat(self.tail_start[z][rows], nt) + pos
            idx[dst, pos] = self._raw[f"{z}_idx"][src]
            p[dst, pos] = self._raw[f"{z}_p"][src]
        return idx, p

    def _coo_rows(self, prefix: str, rows: np.ndarray, shape: tuple) -> Coo:
        """Coordinates for a per-ROW (idx, val, nnz) block.

        A row's non-zeros are CONTIGUOUS and COUNTED, so the whole batch is one gather: build the
        destination row with repeat(), the source offsets with a cumsum, and never touch a dense
        array on the host.
        """
        idx = self._raw[prefix + "_idx"]
        val = self._raw[prefix + "_val"]
        nnz = self._raw[prefix + "_nnz"]
        starts = self._block_starts(prefix)
        n = nnz[rows]
        total = int(n.sum())
        if total == 0:
            return Coo(dst=(np.zeros(0, np.int64), np.zeros(0, np.int64)),
                       val=np.zeros(0, np.float32), shape=shape)
        dst_row = np.repeat(np.arange(len(rows)), n)
        src = np.repeat(starts[rows], n) + (np.arange(total) - np.repeat(np.cumsum(n) - n, n))
        return Coo(dst=(dst_row, idx[src].astype(np.int64)),
                   val=val[src].astype(np.float32), shape=shape)

    def _coo_cand(self, rows: np.ndarray, k: int, prefix: str = "cand_feat",
                  width: int | None = None) -> Coo:
        """Coordinates for a per-CANDIDATE block. Ragged over candidates, not rows.

        Serves cand_feat (the 287-d option vector), cand_pfeat and cand_sfeat (the primary and
        secondary entity card features, 35-d each) -- all three share this layout.
        """
        idx = self._raw[prefix + "_idx"]
        val = self._raw[prefix + "_val"]
        nnz = self._raw[prefix + "_nnz"]
        starts = self._block_starts(prefix)
        width = self.cand_dim() if width is None else width
        shape = (len(rows), k, width)

        nc = self.n_cand[rows]
        n_pairs = int(nc.sum())
        if n_pairs == 0:
            return Coo(dst=(np.zeros(0, np.int64),) * 3, val=np.zeros(0, np.float32), shape=shape)
        within = np.arange(n_pairs) - np.repeat(np.cumsum(nc) - nc, nc)
        cand_ids = np.repeat(self.cand_off[rows], nc) + within
        if self.cand_ix is not None:
            cand_ids = self.cand_ix[cand_ids]
        dst_row = np.repeat(np.arange(len(rows)), nc)

        m = nnz[cand_ids]
        total = int(m.sum())
        if total == 0:
            return Coo(dst=(np.zeros(0, np.int64),) * 3, val=np.zeros(0, np.float32), shape=shape)
        src = np.repeat(starts[cand_ids], m) + (
            np.arange(total) - np.repeat(np.cumsum(m) - m, m))
        return Coo(dst=(np.repeat(dst_row, m), np.repeat(within, m), idx[src].astype(np.int64)),
                   val=val[src].astype(np.float32), shape=shape)
