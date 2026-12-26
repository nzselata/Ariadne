"""Rebuild the net inputs from a Java-written draft/build corpus.

*** THIS IS THE ONE PLACE PYTHON REBUILDS A STATE, AND IT IS THE DRIFT RISK. ***
The port's whole point is that JAVA is the only encoder: it writes columns of indices and Python
looks rows up in a static table. That holds for the CARD VECTORS, which are gathered straight from
the universe. It cannot hold for the tensor SHAPES -- the trainer has to assemble deck/pack/seen/
sequence tensors to call the same torch module -- so this file is a second implementation of the
assembly, and the guard against it drifting is `tools/check_draft_state.py`, which replays a
recorded corpus and asserts the logits it reproduces match the mu the Java actor recorded.

Concretely, the invariant that check enforces is the ON-POLICY one: a generation-0 corpus was
sampled from exactly the weights being loaded, so pi/mu must be 1 to float precision before any
update. Anything wrong here -- a mis-shaped mask, a dropped conditioning input, a prefix off by one
step -- moves that ratio off 1 and is caught immediately, at the cheapest possible cost.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.draft_net import MAX_SEQ


def load_columns(d: Path) -> dict[str, np.ndarray]:
    return {p.stem: np.asarray(np.load(p, mmap_mode="r")).ravel() for p in sorted(d.glob("*.npy"))}


@dataclass
class Universe:
    code: str
    names: list[str]
    statics: np.ndarray          # (n_cards + n_basics, static_dim)
    limits: np.ndarray
    n_cards: int
    n_basics: int

    @property
    def static_dim(self) -> int:
        return self.statics.shape[1]


def load_universe(path: Path, matrix_path: Path) -> dict[str, Universe]:
    """The AZDV blob plus the card matrix it was resolved against."""
    raw = matrix_path.read_bytes()
    assert raw[:4] == b"AZM1", matrix_path
    o = 4
    parts = []
    for _ in range(2):
        n = struct.unpack_from("<i", raw, o)[0]
        parts.append(raw[o + 4:o + 4 + n].decode())
        o += 4 + n
    msig = parts[0]
    rows, dim = struct.unpack_from("<ii", raw, o)
    o += 8
    mat = np.frombuffer(raw, dtype="<f4", count=rows * dim, offset=o).reshape(rows, dim)

    b = path.read_bytes()
    assert b[:4] == b"AZDV", path
    o = 4
    n = struct.unpack_from("<i", b, o)[0]
    sig = b[o + 4:o + 4 + n].decode()
    o += 4 + n
    if sig != msig:
        raise SystemExit(f"universe was resolved against matrix {sig}, matrix is {msig}. A row is "
                         f"a DIFFERENT CARD across builds.")
    static_dim, n_sets = struct.unpack_from("<ii", b, o)
    o += 8
    out: dict[str, Universe] = {}
    for _ in range(n_sets):
        n = struct.unpack_from("<i", b, o)[0]
        code = b[o + 4:o + 4 + n].decode()
        o += 4 + n
        n_cards, n_basics = struct.unpack_from("<ii", b, o)
        o += 8
        names, idx, lims = [], [], []
        for _ in range(n_cards + n_basics):
            n = struct.unpack_from("<i", b, o)[0]
            names.append(b[o + 4:o + 4 + n].decode())
            o += 4 + n
            row, lim = struct.unpack_from("<if", b, o)
            o += 8
            idx.append(row)
            lims.append(lim)
        out[code] = Universe(code, names, mat[np.array(idx)].copy(),
                             np.array(lims, dtype=np.float32), n_cards, n_basics)
    return out


def _offsets(nnz: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(nnz.astype(np.int64))])


def _late_pair(cols: dict, a: str, b: str, what: str) -> np.ndarray | None:
    """(N, 2) the two columns side by side when the corpus carries them finite everywhere, else None (drafted without the
    input). Finite on some entries and NaN on others is refused: a corpus is drafted with an input or without it."""
    x, y = cols.get(a), cols.get(b)
    if x is None or y is None:
        return None
    fin = np.isfinite(x) & np.isfinite(y)
    if fin.any() and not fin.all():
        raise ValueError(f"{a}/{b} are finite for some entries and NaN for others: a corpus is drafted with {what} or "
                         "without it")
    return np.stack([x, y], 1).astype(np.float32) if fin.all() and len(x) else None


class DraftBatcher:
    """Rows [lo, hi) of a draft corpus -> DraftNet kwargs.

    The deck pool, recency and the pick sequence are DERIVED from the trajectory prefix, exactly as
    the actor derived them. The seen set is read from its stored columns. Both were checked against
    Java by `tools/read_draft_corpus.py`, which reconstructs the seen set the same way and compares.
    """

    def __init__(self, cols: dict[str, np.ndarray], fmt: dict, uni: Universe, device):
        self.c = cols
        self.u = uni
        self.device = device
        self.skill = float(fmt["skill"])
        self.rank = float(fmt["rank"])
        self.is_trad = float(fmt["is_traditional"])
        self.cand_off = _offsets(cols["n_cand"])
        self.seen_off = _offsets(cols["seen_nnz"])
        # *** THE SYNERGY INPUT IS READ, NOT REBUILT. *** The actor records each candidate's synergy with the pool
        # (cand_syn, NetDrafter's DraftSynergy); NaN where it gave the net none. A corpus is all one or the other: the
        # stack either holds the pair tables or does not. An older corpus has no column, and is the same as all-NaN.
        syn = cols.get("cand_syn")
        if syn is not None:
            fin = np.isfinite(syn)
            if fin.any() and not fin.all():
                raise ValueError("cand_syn is finite for some candidates and NaN for others: a corpus is drafted with "
                                 "the synergy input or without it")
            syn = syn if fin.all() and len(syn) else None
        self.cand_syn = syn
        # the curve inputs (cand_cast, cand_gap: NetDrafter's DraftCastability), read the same way and all-or-none
        cc, cg = cols.get("cand_cast"), cols.get("cand_gap")
        if cc is not None and cg is not None:
            fin = np.isfinite(cc) & np.isfinite(cg)
            if fin.any() and not fin.all():
                raise ValueError("cand_cast/cand_gap are finite for some candidates and NaN for others: a corpus is "
                                 "drafted with the curve inputs or without them")
            cast = np.stack([cc, cg], 1) if fin.all() and len(cc) else None
        else:
            cast = None
        self.cand_cast = cast
        # the play input (cand_play: NetDrafter's DraftPlayRate), read the same way and all-or-none
        pl = cols.get("cand_play")
        if pl is not None:
            fin = np.isfinite(pl)
            if fin.any() and not fin.all():
                raise ValueError("cand_play is finite for some candidates and NaN for others: a corpus is drafted with "
                                 "the play input or without it")
            pl = pl if fin.all() and len(pl) else None
        self.cand_play = pl
        # the timing inputs (NetDrafter's DraftLateness): per candidate (cand_late_ata/alsa) and per seen entry
        # (seen_late_ata/alsa), each pair read the same way and all-or-none
        self.cand_late = _late_pair(cols, "cand_late_ata", "cand_late_alsa", "the lateness input")
        self.seen_late = _late_pair(cols, "seen_late_ata", "seen_late_alsa", "the seen-timing input")

        # Per row: the universe indices picked BEFORE it, in order. A forced pick (the booster's
        # land slot) is not a recorded row and adds nothing to the pool, so the recorded prefix IS
        # the pool -- which is why the sequence can be derived at all.
        pod, seat = cols["pod"], cols["seat"]
        chosen, cand = cols["chosen"].astype(np.int64), cols["cand_card"].astype(np.int64)
        self.prefix: list[np.ndarray] = [None] * len(pod)
        start = 0
        for i in range(1, len(pod) + 1):
            if i == len(pod) or pod[i] != pod[start] or seat[i] != seat[start]:
                taken = []
                for r in range(start, i):
                    self.prefix[r] = np.array(taken, dtype=np.int64)
                    taken.append(int(cand[self.cand_off[r] + chosen[r]]))
                start = i

    def pack_cards(self, rows: np.ndarray) -> np.ndarray:
        """(B, P) universe ids of each row's pack, 0 where the slot is illegal.

        The same padded layout `batch` builds, exposed so a per-CARD table (play rates, card
        strengths) can be gathered onto the candidate axis. Slot 0 is a real card, so a consumer
        must multiply by the legality mask rather than trust the padding.
        """
        rows = np.asarray(rows)
        P = int(self.c["n_cand"][rows].max())
        out = np.zeros((len(rows), P), dtype=np.int64)
        for b, r in enumerate(rows):
            k = int(self.c["n_cand"][r])
            out[b, :k] = self.c["cand_card"][self.cand_off[r]:self.cand_off[r] + k]
        return out

    def absent_key(self, rows: np.ndarray) -> np.ndarray:
        """Per row: 0 if the seen/sequence modules apply, 1 if the ACTOR skipped them.

        *** THIS IS PER ROW, AND A BATCH CANNOT MIX THE TWO. ***
        torch takes one presence flag for the whole batch, so a batch holding both a P1P1 row and a
        mid-draft row must either apply the modules to the P1P1 row (which the actor did not) or
        skip them for the rest (which it did). Either way some rows are computed as a DIFFERENT
        FUNCTION than the one that generated them.

        It stays invisible while the net is barely trained: seen_proj and seq_proj are zero-init,
        so while the policy sits near uniform their contribution is nil. Once real training gives
        them weight, `check_draft_state` fails with exactly one bad row per trajectory (the P1P1
        row). Keep that health check.
        """
        return (np.asarray(self.c["seen_nnz"])[rows] == 0).astype(np.int64)

    def batch(self, rows: np.ndarray, device):
        """
        *** THE DECK AND SEEN VIEWS SHARE ONE FULL-UNIVERSE AXIS, BECAUSE PYTHON'S FORWARD DOES. ***
        `DraftNet.forward` calls `encode_seen(deck_static, seen_counts, deck_limits, seen_valid)`:
        the seen branch reuses the DECK's static rows and limits and differs only in its counts and
        mask. A compacted per-row layout -- the shape Java uses, where a mask is expressed by
        passing only the real rows -- cannot express that, and trying it raised a shape error
        immediately. So the batcher builds the same tensors the trainer does: U universe slots,
        masked. `deck_static` is an EXPAND of one (U, static_dim) tensor, not a gather, so the wide
        axis costs no memory.
        """
        return self.tensors(self.arrays(rows), device)

    def arrays(self, rows: np.ndarray) -> dict:
        """The per-row half of `batch`: plain numpy arrays, no torch and no device, so it can run in worker
        processes. `tensors` is the other half; `batch` is exactly `tensors(arrays(rows))`."""
        c, u = self.c, self.u
        rows = np.asarray(rows)
        B = len(rows)
        n = u.n_cards

        P = int(c["n_cand"][rows].max())
        pack_idx = np.zeros((B, P), dtype=np.int64)
        pack_valid = np.zeros((B, P), dtype=bool)
        counts = np.zeros((B, n), dtype=np.float32)
        seen = np.zeros((B, n), dtype=np.float32)
        rec = np.zeros((B, n, 2), dtype=np.float32)
        S = max(1, max(len(self.prefix[r]) for r in rows))
        seq_idx = np.zeros((B, S), dtype=np.int64)
        seq_valid = np.zeros((B, S), dtype=bool)

        pack_syn = np.zeros((B, P), dtype=np.float32) if self.cand_syn is not None else None
        pack_cast = np.zeros((B, P, 2), dtype=np.float32) if self.cand_cast is not None else None
        pack_play = np.zeros((B, P), dtype=np.float32) if self.cand_play is not None else None
        pack_late = np.zeros((B, P, 2), dtype=np.float32) if self.cand_late is not None else None
        seen_late = np.zeros((B, n, 2), dtype=np.float32) if self.seen_late is not None else None
        for b, r in enumerate(rows):
            k = int(c["n_cand"][r])
            pack_idx[b, :k] = c["cand_card"][self.cand_off[r]:self.cand_off[r] + k]
            pack_valid[b, :k] = True
            if pack_syn is not None:
                pack_syn[b, :k] = self.cand_syn[self.cand_off[r]:self.cand_off[r] + k]
            if pack_cast is not None:
                pack_cast[b, :k] = self.cand_cast[self.cand_off[r]:self.cand_off[r] + k]
            if pack_play is not None:
                pack_play[b, :k] = self.cand_play[self.cand_off[r]:self.cand_off[r] + k]
            if pack_late is not None:
                pack_late[b, :k] = self.cand_late[self.cand_off[r]:self.cand_off[r] + k]
            k = int(c["seen_nnz"][r])
            if k:
                seen[b, c["seen_card"][self.seen_off[r]:self.seen_off[r] + k]] = \
                    c["seen_count"][self.seen_off[r]:self.seen_off[r] + k]
                if seen_late is not None:
                    seen_late[b, c["seen_card"][self.seen_off[r]:self.seen_off[r] + k]] = \
                        self.seen_late[self.seen_off[r]:self.seen_off[r] + k]
            pre = self.prefix[r]
            if len(pre):
                seq_idx[b, :len(pre)] = pre
                seq_valid[b, :len(pre)] = True
                np.add.at(counts[b], pre, 1.0)
                # Recency: the ORDINAL among picks so far over the number of picks so far, so 1.0
                # is the most recent. A repeat OVERWRITES, holding the last time the card was
                # taken -- matching NetDrafter.record and DraftPickStore._example.
                m = len(pre)
                for t, j in enumerate(pre):
                    rec[b, int(j), 0] = (t + 1.0) / m
                    rec[b, int(j), 1] = 1.0
        return dict(B=B, P=P, pack_idx=pack_idx, pack_valid=pack_valid, counts=counts, seen=seen, rec=rec,
                    seq_idx=seq_idx, seq_valid=seq_valid,
                    position=c["pick_index"][rows].astype(np.float32),
                    picks_per_pack=c["picks_per_pack"][rows].astype(np.float32),
                    row_absent=(np.asarray(c["seen_nnz"])[rows] == 0), pack_syn=pack_syn, pack_cast=pack_cast, pack_play=pack_play,
                    pack_late=pack_late, seen_late=seen_late,
                    chosen=c["chosen"][rows].astype(np.int64))

    def tensors(self, a: dict, device):
        """The device half of `batch`: the net's keyword tensors from `arrays` output."""
        u = self.u
        n = u.n_cards
        B, P = a["B"], a["P"]
        pack_idx, pack_valid, counts, seen, rec = a["pack_idx"], a["pack_valid"], a["counts"], a["seen"], a["rec"]
        seq_idx, seq_valid = a["seq_idx"], a["seq_valid"]
        stat = torch.from_numpy(u.statics[:n]).to(device)
        t = lambda x: torch.as_tensor(x, device=device)
        pack_valid_t = t(pack_valid)
        cnt = t(counts)
        seen_t = t(seen)
        deck_static = stat.unsqueeze(0).expand(B, -1, -1)
        state = dict(
            deck_static=deck_static,
            deck_counts=cnt,
            deck_limits=t(u.limits[:n]).unsqueeze(0).expand(B, -1),
            deck_valid=cnt > 0,
            pack_static=stat[t(pack_idx)] * pack_valid_t.unsqueeze(-1),
            pack_counts=torch.zeros(B, P, device=device),
            pack_limits=torch.ones(B, P, device=device),
            pack_valid=pack_valid_t,
            cand_legal=pack_valid_t,
            # The format pool is the SET's non-land cards -- the same prefix the actor pools, and
            # NOT the basics, which exist only on the builder's axis.
            format_static=deck_static,
            skill=torch.full((B,), self.skill, device=device),
            is_traditional=torch.full((B,), self.is_trad, device=device),
            position=t(a["position"]),
            picks_per_pack=t(a["picks_per_pack"]),
            rank=torch.full((B,), self.rank, device=device),
            seen_counts=seen_t,
            seen_valid=seen_t > 0,
            deck_recency=t(rec),
            seq_static=stat[t(seq_idx)] * t(seq_valid).unsqueeze(-1),
            seq_valid=t(seq_valid),
        )
        # *** ABSENT, NOT EMPTY. *** The actor SKIPS seen_proj/seq_proj when nothing has been seen
        # or picked; feeding them a pooled empty set is a different function, because only the
        # modules' last layer is zero-init.
        #
        # A BATCH IS ABSENT ONLY IF EVERY ROW IN IT IS, which is why the caller groups rows by
        # `absent_key` before batching. Asserted rather than assumed: a mixed batch is silently
        # wrong on a minority of rows, and that is precisely what went unnoticed for sixteen
        # generations.
        row_absent = a["row_absent"]
        if row_absent.any() and not row_absent.all():
            raise AssertionError("batch mixes rows where the actor SKIPPED seen/seq with rows "
                                 "where it applied them; group by absent_key() first")
        if not (seen > 0).any():
            state.pop("seen_counts")
            state.pop("seen_valid")
        if not seq_valid.any():
            state.pop("seq_static")
            state.pop("seq_valid")
        if a.get("pack_syn") is not None:
            state["pack_synergy"] = t(a["pack_syn"])
        if a.get("pack_cast") is not None:
            state["pack_castability"] = t(a["pack_cast"])
        if a.get("pack_play") is not None:
            state["pack_play"] = t(a["pack_play"])
        if a.get("pack_late") is not None:
            state["pack_lateness"] = t(a["pack_late"])
        if a.get("seen_late") is not None and "seen_counts" in state:
            state["seen_timing"] = t(a["seen_late"])
        idx = torch.as_tensor(a["chosen"], device=device)
        return state, pack_valid_t.float(), idx


def seen_valid_any(seen_cnt: np.ndarray) -> bool:
    return bool((seen_cnt > 0).any())


class BuildBatcher:
    """A build TRAJECTORY -> the one net query the actor made, plus its 40 derived steps.

    *** THE TRAINER FITS THE ACTOR, AND THE ACTOR ASKS THE NET ONCE. ***
    NetBuilder queries the net a single time at the EMPTY prefix for a whole-deck composition
    `target = softmax(logits) * 40`, then takes 40 deficit decisions with NO further net queries:

        pi_t(a) = softmax( (target[a] - counts_t[a]) / T )   over the cards still legal at step t

    So a row's policy is not `softmax(net logits)` -- it is a function of ONE net output and the
    prefix. Scoring rows independently, as the old per-row batcher did, computes a different
    distribution than the one that generated them, and pi/mu stops meaning anything.

    This is also why the net must only ever be asked at the empty prefix: it was trained with
    --prefix-dist zero, so `counts` was all-zeros in every training example. Re-querying it mid-deck
    is extrapolation, and the tell is argmax running to an absurd land count because p(basic)
    barely falls as basics accumulate.

    One forward per 40 rows rather than 40, so this is also ~40x cheaper than the old path.
    """

    def __init__(self, cols: dict[str, np.ndarray], fmt: dict, uni: Universe, device):
        self.c = cols
        self.u = uni
        self.device = device
        self.skill = float(fmt["skill"])
        self.is_trad = float(fmt["is_traditional"])
        self.slots = int(fmt["universe_size"])
        self.n_cards = int(fmt["n_cards"])
        self.deck_size = int(fmt["deck_size"])
        # The temperature mu was computed at. Absent means a corpus written before the actor
        # recorded it, and guessing would silently compute a different pi.
        if "temperature" not in fmt:
            raise SystemExit("build corpus has no `temperature`: it predates the apportion decode, "
                             "and its mu cannot be reproduced. Regenerate it.")
        self.temperature = float(fmt["temperature"])
        self.deck_off = _offsets(cols["deck_nnz"])
        self.pool_off = _offsets(cols["pool_nnz"])
        self.cand_off = _offsets(cols["n_cand"])

        pod, seat = cols["pod"], cols["seat"]
        self.traj = []
        start = 0
        for i in range(1, len(pod) + 1):
            if i == len(pod) or pod[i] != pod[start] or seat[i] != seat[start]:
                self.traj.append((start, i))
                start = i

    def __len__(self):
        return len(self.traj)

    def trajectory(self, t: int, device):
        """(state at the empty prefix, counts per step, legal per step, chosen slot per step)."""
        c, u = self.c, self.u
        lo, hi = self.traj[t]
        n = self.slots
        steps = hi - lo

        limits = np.zeros(n, dtype=np.float32)
        k = int(c["pool_nnz"][lo])
        limits[c["pool_card"][self.pool_off[lo]:self.pool_off[lo] + k]] = \
            c["pool_limit"][self.pool_off[lo]:self.pool_off[lo] + k]

        counts = np.zeros((steps, n), dtype=np.float32)
        chosen = np.zeros(steps, dtype=np.int64)
        for j, r in enumerate(range(lo, hi)):
            m = int(c["deck_nnz"][r])
            if m:
                counts[j, c["deck_card"][self.deck_off[r]:self.deck_off[r] + m]] = \
                    c["deck_count"][self.deck_off[r]:self.deck_off[r] + m]
            chosen[j] = c["cand_card"][self.cand_off[r] + int(c["chosen"][r])]

        tt = lambda x: torch.as_tensor(x, device=device)
        lim = tt(limits)
        cnt = tt(counts)
        zero = torch.zeros(1, n, device=device)
        stat = torch.from_numpy(u.statics).to(device).unsqueeze(0)
        # The EMPTY-prefix state, exactly as the actor posed it.
        state = dict(
            deck_static=stat, deck_counts=zero, deck_limits=lim.unsqueeze(0),
            deck_valid=zero > 0,
            pool_static=stat, pool_counts=zero, pool_limits=lim.unsqueeze(0),
            pool_valid=(lim > 0).unsqueeze(0),
            cand_legal=(lim > 0).unsqueeze(0),
            format_static=torch.from_numpy(u.statics[: u.n_cards]).to(device).unsqueeze(0),
            skill=torch.full((1,), self.skill, device=device),
            is_traditional=torch.full((1,), self.is_trad, device=device),
        )
        legal = (lim.unsqueeze(0) - cnt > 0) & (lim.unsqueeze(0) > 0)
        return state, cnt, legal, tt(chosen), lim

    def step_logits(self, net_logits, counts, legal, lim):
        """The actor's per-step scores: (target_share - counts) / T, masked to legal.

        `net_logits` is the single empty-prefix output; target_share = softmax(it) * deck_size over
        the slots that were legal THERE. Returned unnormalised, as NeuRD wants raw scores.
        """
        legal0 = (lim > 0).unsqueeze(0)
        p0 = torch.softmax(net_logits.masked_fill(~legal0, float("-inf")), dim=-1)
        target = p0 * self.deck_size                                   # (1, n)
        return (target - counts) / self.temperature                    # (steps, n)


ROLES = ("land", "spell")
KIND = {"land": 0, "spell": 1}


class FactoredBuildBatcher:
    """A FACTORED build (NetBuilder.buildFactored) -> each of its two nets' decisions, per seat.

    Per seat the actor made two net queries, all at the EMPTY prefix on the same pool, and two
    kinds of decision, which the corpus's `kind` column separates:

        land  (kind 0, one row)  L ~ softmax( -0.5 ((L - L_hat) / sigma)^2 / T ) over the offered
                                 counts, L_hat = 40 x the land net's composition share on land slots.
                                 `cand_card` holds the land COUNTS offered, not slots.
        spell (kind 1, 40-L rows) deficit steps over SPELL slots, target = (40-L) x the spell net's
                                 composition renormalised over spells

    A limited seat's L lands are the limited mana solve's (format.json "lands_by"), not a decision: there are no mana
    rows (kind 2 was the retired mana net's, refused here). A constructed seat's lands are its mana-teacher option.

    Which slots are lands is read from format.json, where Java wrote it -- never decided here.
    """

    def __init__(self, cols: dict[str, np.ndarray], fmt: dict, uni: Universe, device):
        if fmt.get("decode") != "factored":
            raise SystemExit(f"not a factored build corpus (decode={fmt.get('decode')!r})")
        self.c = cols
        self.u = uni
        self.skill = float(fmt["skill"])
        self.is_trad = float(fmt["is_traditional"])
        self.slots = int(fmt["universe_size"])
        self.deck_size = int(fmt["deck_size"])
        self.temperature = float(fmt["temperature"])
        # -Daz.buildfixedlands: the land count was FORCED (Java records it with mu 1), so the land net made no
        # decision on this corpus. -1 = the land net chose. Absent = a corpus written before the field existed.
        self.fixed_lands = int(fmt.get("fixed_lands", -1))
        self.land_slots = np.zeros(self.slots, dtype=bool)
        # The spell/mana SCORE the actor drew from (NetBuilder.LOG_SCORE). Absent = a corpus written before
        # the log score existed, which used the linear deficit.
        self.score = fmt.get("score", "deficit")
        self.score_eps = float(fmt.get("score_eps", 1e-3))
        # How the actor formed each card's target (NetBuilder.CAP_FILL). Absent = the plain share * n.
        self.target_mode = fmt.get("target", "linear")
        # The SPELL decode (NetBuilder.SPELL_TOPK): "rank" = share^(1/T) over the candidates the actor offered,
        # which the corpus records per step; "capfill" = the old target/deficit rule.
        self.spell_rank = fmt.get("spell_decode", "capfill") == "rank"
        # a limited deck's lands are the limited mana solve's: no mana rows (NetBuilder.limitedManaSolve)
        self.lands_solved = fmt.get("lands_by") == "limited_mana_solve"
        if "mana_query" in fmt:
            raise SystemExit("a mana-net build corpus (format.json mana_query): the mana net is retired")
        # WHEN the actor queried the SPELL net (NetBuilder.SPELL_REQUERY): "each" = before every spell step, at that
        # row's recorded counts, so every spell row has its own state (`state_s`). Absent = once, at the empty prefix.
        self.spell_query = fmt.get("spell_query", "empty")
        if self.spell_query not in ("empty", "each"):
            raise SystemExit(f"build corpus has an unknown spell_query {self.spell_query!r}")
        if self.spell_query == "each" and not self.spell_rank:
            raise SystemExit("spell_query 'each' is defined only for the rank spell decode")
        if self.target_mode not in ("linear", "capfill"):
            raise SystemExit(f"build corpus has an unknown target mode {self.target_mode!r}")
        if self.score not in ("deficit", "logdeficit"):
            raise SystemExit(f"build corpus has an unknown score {self.score!r}")
        self.land_slots[np.asarray(fmt["land_slots"], dtype=np.int64)] = True
        # A CONSTRUCTED build (NetBuilder.buildConstructed): cards placed before the first decision (the anchor), which
        # every row's recorded prefix holds; the land count from the land net's CATEGORICAL head; the spell net told the
        # land count. Absent = a limited corpus: nothing pre-placed, the Gaussian, no land input.
        self.pre_placed = int(fmt.get("pre_placed", 0))
        self.land_decode = fmt.get("land_decode", "gaussian")
        if self.land_decode not in ("gaussian", "categorical"):
            raise SystemExit(f"build corpus has an unknown land_decode {self.land_decode!r}")
        self.land_head_min = int(fmt.get("land_head_min", 0))
        self.spell_reads_land = bool(fmt.get("spell_reads_land", False))
        self.deck_off = _offsets(cols["deck_nnz"])
        self.pool_off = _offsets(cols["pool_nnz"])
        self.cand_off = _offsets(cols["n_cand"])
        pod, seat = cols["pod"], cols["seat"]
        self.traj = []
        start = 0
        for i in range(1, len(pod) + 1):
            if i == len(pod) or pod[i] != pod[start] or seat[i] != seat[start]:
                self.traj.append((start, i))
                start = i

    def __len__(self):
        return len(self.traj)

    def seat(self, t: int, device) -> dict:
        c, u = self.c, self.u
        lo, hi = self.traj[t]
        n = self.slots
        kind = np.asarray(c["kind"][lo:hi]).astype(np.int64)
        if kind[0] != 0 or (kind == 0).sum() != 1:
            raise ValueError(f"seat trajectory {t} does not open with exactly one land-count row: {kind[:5]}")
        limits = np.zeros(n, dtype=np.float32)
        k = int(c["pool_nnz"][lo])
        limits[c["pool_card"][self.pool_off[lo]:self.pool_off[lo] + k]] = \
            c["pool_limit"][self.pool_off[lo]:self.pool_off[lo] + k]

        def steps(rows):
            counts = np.zeros((len(rows), n), dtype=np.float32)
            chosen = np.zeros(len(rows), dtype=np.int64)
            # The CANDIDATE SET of each step, as the actor offered it: the spell decode truncates to the top
            # (remaining + K) legal slots (NetBuilder.spellCandidates), so legality alone no longer reconstructs it.
            offered = np.zeros((len(rows), n), dtype=bool)
            for j, r in enumerate(rows):
                m = int(c["deck_nnz"][r])
                if m:
                    counts[j, c["deck_card"][self.deck_off[r]:self.deck_off[r] + m]] = \
                        c["deck_count"][self.deck_off[r]:self.deck_off[r] + m]
                k = int(c["n_cand"][r])
                offered[j, c["cand_card"][self.cand_off[r]:self.cand_off[r] + k]] = True
                chosen[j] = c["cand_card"][self.cand_off[r] + int(c["chosen"][r])]
            return counts, chosen, offered

        r0 = lo
        cand_l = np.asarray(c["cand_card"][self.cand_off[r0]:self.cand_off[r0] + int(c["n_cand"][r0])],
                            dtype=np.int64)
        i_l = int(c["chosen"][r0])
        rows = np.arange(lo, hi)
        rows_s = rows[kind == 1]
        if (kind == 2).any():
            raise ValueError(f"seat {t}: mana rows (kind 2): a mana-net corpus, retired")
        cnt_s, ch_s, off_s = steps(rows_s)
        cnt_0 = steps(np.array([r0]))[0][0]          # the prefix the first queries saw: empty, or the anchor
        L = int(cand_l[i_l])
        # A CONSTRUCTED seat records no mana rows: its lands are the mana teacher's option the option net picked
        # (NetBuilder.chooseManaOption), read from the corpus's mana_options.tsv (load_mana_options).
        mo = getattr(self, "mana_options", None)
        opt_lands = None
        if mo is not None:
            key = (int(c["pod"][r0]), int(c["seat"][r0]))
            if key not in mo:
                raise ValueError(f"seat {t}: no mana rows and no mana option recorded for (pod, seat) {key}")
            opt_lands = mo[key]
            if int(round(float(opt_lands.sum()))) != L:
                raise ValueError(f"seat {t}: L={L} but its chosen mana option holds {opt_lands.sum():.0f} lands")
        if opt_lands is None and not self.lands_solved:
            raise ValueError(f"seat {t}: no record of its lands (neither the limited mana solve nor a mana option)")
        if len(rows_s) != self.deck_size - L - self.pre_placed:
            raise ValueError(f"seat {t}: L={L} but {len(rows_s)} spell rows ({self.pre_placed} placed before the build)")
        if int(cnt_0.sum()) != self.pre_placed:
            raise ValueError(f"seat {t}: the land row's prefix holds {int(cnt_0.sum())} cards, the corpus says "
                             f"{self.pre_placed} were placed before the build")

        tt = lambda x: torch.as_tensor(x, device=device)
        lim = tt(limits)
        # The first queries' prefix as Java recorded it: empty in limited (so this is the zero state), the anchor in
        # constructed. Legal = copies remaining, as Java's forward sets it.
        zero = tt(cnt_0).unsqueeze(0)
        # *** ONE STATIC TABLE ON THE DEVICE, SHARED BY EVERY SEAT. *** Each seat used to upload its own copy of the
        # universe's statics (slots x static width) twice; nothing writes into them (spell_state expands views), so the
        # copies were identical, and a one-universe run with a large pool (a cube of a whole constructed format: 1,217
        # slots against a limited set's few hundred) ran out of GPU memory loading its seats.
        cache = self.__dict__.setdefault("_statics_on", {})
        key = (id(u.statics), str(device))
        if key not in cache:
            cache[key] = (torch.from_numpy(u.statics).to(device).unsqueeze(0),
                          torch.from_numpy(u.statics[: u.n_cards]).to(device).unsqueeze(0))
        stat, format_stat = cache[key]
        state = dict(
            deck_static=stat, deck_counts=zero, deck_limits=lim.unsqueeze(0),
            deck_valid=zero > 0,
            pool_static=stat, pool_counts=zero, pool_limits=lim.unsqueeze(0),
            pool_valid=(lim > 0).unsqueeze(0),
            cand_legal=((lim - zero[0]) > 0).unsqueeze(0) & (lim > 0).unsqueeze(0),
            format_static=format_stat,
            skill=torch.full((1,), self.skill, device=device),
            is_traditional=torch.full((1,), self.is_trad, device=device),
        )
        land = tt(self.land_slots)
        legal0 = lim > 0
        out_s = {}
        if self.spell_query == "each" and len(rows_s):
            out_s["state_s"] = self.spell_state(state, lim, tt(cnt_s))
            if self.spell_reads_land:
                out_s["state_s"]["land_count"] = torch.full((len(rows_s),), float(L), device=device)
        out_t = {} if opt_lands is None else {"opt_lands": tt(opt_lands)}
        out_t["fit_feats"] = tt(self.colour_fit(limits)).unsqueeze(0)
        if "censor" in c:
            # a spell row whose card did not play (the swap pass took it out): the deck's result is no evidence
            # about that pick, so the spell loss leaves it out of the policy gradient (factored_build.pick_exact_loss)
            out_t["censor_s"] = torch.as_tensor(np.asarray(c["censor"][rows_s]) > 0, device=device)
        return dict(state=state, **out_s, **out_t, lim=lim, land=land,
                    spell_group=legal0 & ~land, land_group=legal0 & land,
                    cand_l=tt(cand_l.astype(np.float32)), i_l=i_l, L=L,
                    cnt_s=tt(cnt_s), ch_s=tt(ch_s), off_s=tt(off_s),
                    row_l=r0, rows_s=rows_s)

    def colour_fit(self, limits: np.ndarray) -> np.ndarray:
        """(slots, 2) per card: its colour's share of the pool's coloured cards (a gold card: the min over its colours,
        as card_play_rates.pool_colour_share and the fit grid take it; colourless 1) and a colourless flag -- the spell
        net's fit_feats."""
        col = getattr(self, "_fit_col", None)
        if col is None:
            from tools.card_play_rates import card_colours
            col = self._fit_col = card_colours(self.u.names).astype(bool)
        coloured = col.any(axis=1)
        share = (limits[:, None] * col).sum(axis=0) / max(float(limits[coloured].sum()), 1.0)       # (5,)
        fit = np.where(col, share[None, :], 2.0).min(axis=1)
        fit = np.where(coloured, fit, 1.0)
        return np.stack([fit, (~coloured).astype(np.float64)], axis=1).astype(np.float32)

    @staticmethod
    def spell_state(state: dict, lim, counts):
        """The SPELL net's state at each row of `counts` (R, slots): NetBuilder.apportionRequery's query.

        As Java's BuilderNet.forward builds it: ONE token per slot from counts[i], read by both views, so the deck and
        the pool tokens share the counts; the pool keeps its full limits (the spell net sees the whole pool); legal =
        copies remaining. `lim` is one limits row for every state, or one per state (R, slots)."""
        R = counts.shape[0]
        lm = lim.unsqueeze(0).expand(R, -1) if lim.dim() == 1 else lim
        ex = lambda t: t.expand(R, *t.shape[1:])
        return dict(state, deck_static=ex(state["deck_static"]), deck_counts=counts, deck_limits=lm,
                    deck_valid=counts > 0, pool_static=ex(state["pool_static"]), pool_counts=counts,
                    pool_limits=lm, pool_valid=lm > 0, cand_legal=((lm - counts) > 0) & (lm > 0),
                    format_static=ex(state["format_static"]), skill=ex(state["skill"]),
                    is_traditional=ex(state["is_traditional"]))

    def land_scores(self, net_logits, seat: dict, log_sigma, offset, land_logits=None):
        """(n_offered,) scores of the land-count decision, divided by T.

        Gaussian: L_hat = deck size x the land-slot share + a learned OFFSET (NetBuilder.landOffset). Categorical
        (a constructed corpus whose land net has land_count_head): the head's logit of each offered count."""
        if self.land_decode == "categorical":
            if land_logits is None:
                raise ValueError("a categorical land corpus needs the land net's land_count_head logits")
            idx = (seat["cand_l"].long() - self.land_head_min)
            return (land_logits[0, idx] / self.temperature).unsqueeze(0), None
        legal0 = (seat["lim"] > 0).unsqueeze(0)
        p = torch.softmax(net_logits.masked_fill(~legal0, float("-inf")), dim=-1)
        lhat = (p * seat["land_group"].unsqueeze(0)).sum() * self.deck_size + offset
        d = (seat["cand_l"] - lhat) / torch.exp(log_sigma)
        return (-0.5 * d * d / self.temperature).unsqueeze(0), lhat       # (1, n_offered)

    @staticmethod
    def cap_fill(share, n: int, group, caps):
        """NetBuilder.capFill, differentiably: t_j = min(c_j, lambda * s_j) with sum t_j = n over the group.

        The capped SET is found without gradient (it is piecewise constant); lambda and the free targets are
        then recomputed WITH gradient, so the update still flows to every uncapped card's share. float64
        throughout, as Java's double.
        """
        s = share.double()
        c = torch.clamp(caps.double(), min=0.0) * group
        g = group.bool()
        capped = torch.zeros_like(g)
        with torch.no_grad():
            for _ in range(int(g.sum()) + 1):
                rem = n - (c * capped).sum()
                free = (s * (g & ~capped)).sum()
                lam = rem / free if float(free) > 0 else torch.zeros((), dtype=s.dtype, device=s.device)
                new = g & ~capped & (lam * s >= c)
                if not bool(new.any()):
                    break
                capped = capped | new
        rem = n - (c * capped).sum()
        free = (s * (g & ~capped)).sum()
        lam = rem / free
        return torch.where(capped, c, lam * s).mul(g).to(share.dtype)

    def group_scores(self, net_logits, seat: dict, role: str):
        """(steps, slots) deficit scores for the spell decisions, and their legal masks."""
        if role != "spell":
            raise ValueError(f"only the spell role has group decisions, not {role}")
        group = seat["spell_group"]
        n = self.deck_size - seat["L"]
        counts = seat["cnt_s"]
        p = torch.softmax(net_logits.masked_fill(~group.unsqueeze(0), float("-inf")), dim=-1)
        if self.spell_rank:
            # RANK decode (NetBuilder.pickByShare): per step, share^(1/T) over the candidates the actor OFFERED
            # (its top (remaining + K) legal slots), which the corpus records. pi/mu = 1 is the check that this
            # matches -- see the is_ratio print of the outcome step. Under spell_query "each" the logits are one row
            # per step (state_s), already -inf where the step's state makes a card illegal, as Java's group is.
            legal = seat["off_s"].bool()
            return torch.log(torch.clamp(p, min=1e-30)) / self.temperature, legal
        if self.target_mode == "capfill":
            target = self.cap_fill(p[0], n, group, seat["lim"] - counts[0]).unsqueeze(0)
        else:
            target = p * n
        legal = group.unsqueeze(0) & (seat["lim"].unsqueeze(0) - counts > 0)
        if self.score == "logdeficit":
            return torch.log(torch.clamp(target - counts, min=0.0) + self.score_eps) / self.temperature, legal
        return (target - counts) / self.temperature, legal


def load_mana_options(corpus_dir, slots: int):
    """A constructed build corpus's mana-option record (NetBuilder writes mana_options.tsv): (pod, seat) -> the chosen
    option's lands as copies per slot, or None if the corpus has none. Set it as a FactoredBuildBatcher's
    `mana_options` and every seat without mana rows is completed with its chosen lands (seat["opt_lands"])."""
    from tools.mana_option_net import read_options
    rec = read_options(corpus_dir)
    if not rec:
        return None
    out = {}
    for key, d in rec.items():
        v = np.zeros(slots, dtype=np.float32)
        for j, q in d["lands"].items():
            v[j] = q
        out[key] = v
    return out
