"""Streaming draft-pick store: keep the corpus as numpy, materialise example dicts per BATCH.

*** WHY THE JSONL ROUTE DOES NOT SCALE, AND IT IS NOT THE PICK COUNT. ***
The trajectory format repeats `pool_before` at every pick, so a draft costs O(n^2) to serialise,
and several GB once `load_examples` turns it into Python dicts -- that capped how many drafts per
set training could use. But the underlying arrays are tiny -- a draft's pool is exactly the list of
cards chosen so far, so storing `chosen` once per pick and slicing it backwards reconstructs every
pool for free, as a few bytes of uint16 per pick.

So the cap was never a property of the data, only of the format. Same lesson as
build_17lands_picks.PickStream, which fixed the identical problem for the encoder's pick-vs-pass
loss; this is the drafter's version, and it additionally carries the running pool and the rank.

*** ALL PICKS ARE STORED, ONLY ELIGIBLE ONES ARE SAMPLED. ***
A rank filter must not remove picks from the POOL -- the cards a drafter already took are part of
the state whatever rank the drafter is. `sample_idx` selects what may be asked about; `chosen`
keeps every pick so the pool stays complete.

    from mtg_deckbuild.draft_stream import DraftPickStore
    DraftPickStore.build(Path("data/17lands/picks"), Path("data/deckbuild/pickstore"),
                         min_rank="platinum", max_drafts=2000, exclude=["FDN"])
    store = DraftPickStore(Path("data/deckbuild/pickstore"))
    store.sample("DSK", 128, rng)      # -> [{pool_before, pack, chosen, value}, ...]
"""
from __future__ import annotations

import collections
import json
import shutil
from pathlib import Path

import numpy as np

from mtg_deckbuild.censoring import (DEFAULT_PRIOR_MATCHES, censored_return, event_limits,
                                     is_terminal)
from mtg_deckbuild.draft_net import filter_lands
from tools.build_17lands_picks import (RANK_CODES, RANK_TO_CODE, catalog_name_map,
                                       resolve_catalog_name)


class DraftPickStore:
    """One compact .npz per (set, event). Loaded eagerly -- the arrays are small -- and decoded to
    names only for the picks a batch actually touches."""

    def __init__(self, cache_dir: Path, sets: list[str] | None = None):
        self.dir = Path(cache_dir)
        self.data: dict[str, dict] = {}
        # *** TWO ON-DISK FORMATS. ***
        # .npz loads EAGERLY into RAM, which is fine for a subsample and not fine for the full
        # 17lands corpus (many GB resident, alongside a training job that is itself large).
        # A per-set directory of .npy files can be memory-MAPPED instead, so the OS pages in only
        # the slices a batch touches and the resident set tracks the working set, not the corpus.
        ARR = ("pack_flat", "pack_len", "chosen", "rank", "dstart", "sample_idx",
               "ret", "wins", "losses", "skill")
        for d in sorted(self.dir.iterdir()):
            # `.part` dirs are shards another worker is still writing. Skipping them by name is
            # what makes a store readable WHILE a parallel rebuild runs; without it the loader
            # picked up a half-written set and died on `NoneType.astype`, which is how three of the
            # six workers in the 2026-08-10 rebuild ended in a traceback after finishing their work.
            if not d.is_dir() or d.name.endswith(".part") or not (d / "vocab.json").exists():
                continue
            sc = d.name
            if sets and sc not in sets:
                continue
            rec = {"vocab": json.loads((d / "vocab.json").read_text(encoding="utf-8"))}
            for k in ARR:
                f = d / f"{k}.npy"
                rec[k] = np.load(f, mmap_mode="r") if f.exists() else None
            missing = [k for k in ("pack_flat", "pack_len", "chosen", "dstart", "sample_idx")
                       if rec[k] is None]
            if missing:
                raise ValueError(f"{d} is not a complete pick-store shard -- missing "
                                 f"{', '.join(missing)}. Delete it and rebuild that set.")
            self.data[sc] = rec
        for p in sorted(self.dir.glob("*.npz")):
            sc = p.stem
            if (sets and sc not in sets) or sc in self.data:
                continue
            z = np.load(p, allow_pickle=True)
            self.data[sc] = {"vocab": [str(x) for x in z["vocab"]], "pack_flat": z["pack_flat"],
                             "pack_len": z["pack_len"], "chosen": z["chosen"], "rank": z["rank"],
                             "dstart": z["dstart"], "sample_idx": z["sample_idx"],
                             "ret": z["ret"] if "ret" in z else None,
                             "wins": z["wins"] if "wins" in z else None,
                             "losses": z["losses"] if "losses" in z else None,
                             "skill": z["skill"] if "skill" in z else None}
        if not self.data:
            raise FileNotFoundError(f"no pick-store shards in {cache_dir}")
        self._ends = {sc: np.cumsum(d["pack_len"].astype(np.int64)) for sc, d in self.data.items()}

    # ------------------------------------------------------------------ introspection
    @property
    def sets(self) -> list[str]:
        return sorted(self.data)

    def n_picks(self, sc: str) -> int:
        return int(len(self.data[sc]["sample_idx"]))

    def universe_names(self, sc: str) -> list[str]:
        return sorted(self.data[sc]["vocab"])

    # ------------------------------------------------------------------ example construction
    def _ppp(self, sc: str) -> int:
        """Cards per pack for this set = the largest pack_len in the shard (pack 1 pick 1)."""
        cache = getattr(self, "_ppp_cache", None)
        if cache is None:
            cache = self._ppp_cache = {}
        if sc not in cache:
            cache[sc] = int(np.asarray(self.data[sc]["pack_len"][:200000]).max())
        return cache[sc]

    def _example(self, sc: str, k: int) -> dict:
        d = self.data[sc]
        vocab, ends = d["vocab"], self._ends[sc]
        s, e = int(ends[k] - d["pack_len"][k]), int(ends[k])
        lo = int(d["dstart"][k])
        taken = [int(j) for j in d["chosen"][lo:k]]
        pool = collections.Counter(vocab[j] for j in taken)
        # *** WHAT WE PASSED, AND WHEN WE TOOK WHAT WE TOOK. ***
        # Both are already in the store and neither was ever read. `seen_before` is every card in
        # every earlier pack minus the one taken from it -- the passed-cards signal that tells a
        # drafter a lane is open. `pool_recency` is the pick index each pooled card was taken at,
        # normalised, which restores the ordering `pool_before` throws away.
        seen: collections.Counter = collections.Counter()
        for i in range(lo, k):
            a, b = int(ends[i] - d["pack_len"][i]), int(ends[i])
            for j in d["pack_flat"][a:b]:
                seen[vocab[int(j)]] += 1
            seen[vocab[int(d["chosen"][i])]] -= 1        # we took it; it is in the pool, not passed
        seen = collections.Counter({n: c for n, c in seen.items() if c > 0})
        npicks = max(k - lo, 1)
        recency: dict[str, float] = {}
        for off, j in enumerate(taken):
            recency[vocab[j]] = (off + 1) / npicks       # 1.0 = most recent pick
        # Land-filter the PACK exactly as load_examples does, so the streamed path and the jsonl
        # path present identical examples. Basic lands are free later, so they are never a real
        # decision; the POOL is left alone (lands there simply have no universe slot).
        return {"pool_before": dict(pool),
                "seen_before": dict(seen),
                "pool_recency": recency,
                # The same picks as `pool_before`, IN ORDER. A count dict is permutation-invariant
                # by construction, so the sequence encoder cannot be fed from it.
                "pool_sequence": [vocab[j] for j in taken],
                "pack": filter_lands([vocab[int(j)] for j in d["pack_flat"][s:e]]),
                "chosen": vocab[int(d["chosen"][k])],
                # *** THE VALUE HEAD'S TARGET. Without it the value head trains on nothing. ***
                # An imitation run that drops it logs value=0.0000 and finishes with an UNTRAINED
                # value head -- while ret sits in the store the whole time, next to skill.
                # That is not merely a missing auxiliary loss. AWR's advantage is
                # A_t = delta_t + ..., delta_t = V(s_{t+1}) - V(s_t): with a flat V every delta is
                # ~0 and the advantage collapses to ONE Monte-Carlo return shared by all 45 picks,
                # so a winning draft up-weights the pick that won it and the 44 that came along
                # equally. The per-pick leverage TD(lambda) exists to express is unreachable
                # without this line.
                # `ret` not `wins`: ret is already the [0,1] win rate the head's sigmoid predicts,
                # and wins carries a 255 sentinel for unknown. wins may be the better target, but
                # that is a SCALE effect and needs its own normalisation, so it is a separate
                # experiment rather than a free swap.
                "value": (float(d["ret"][k])
                          if d["ret"] is not None and np.isfinite(d["ret"][k]) else None),
                "rank": RANK_CODES[int(d["rank"][k])],
                # Position within the draft (0 = P1P1). Needed to read accuracy against the CHANCE
                # baseline: packs shrink as a draft proceeds, so late picks have few legal options
                # and raw accuracy rises even as the decision becomes less informative.
                "pick_index": k - int(d["dstart"][k]),
                # Cards per pack FOR THIS SET -- 13, 14 or 15 across the 17lands stores, so
                # a consumer that assumes 15 puts the pack boundary in the wrong place on
                # most sets. Cached per shard: it is a constant of the set, not the pick.
                "picks_per_pack": self._ppp(sc),
                # Player skill for this pick (user_game_win_rate_bucket), or None when unknown.
                # Consumers pass it to DraftNet(skill=...); None means "no adjustment".
                "skill": (float(d["skill"][k])
                          if d["skill"] is not None and np.isfinite(d["skill"][k]) else None),
                # Premier vs Traditional. Shards carry the event in their name (_trad suffix); the
                # model conditions on it rather than the two being pooled into one average.
                "is_traditional": 1.0 if sc.endswith("_trad") else 0.0}

    def example(self, sc: str, k: int) -> dict:
        """One pick by its ROW INDEX k in the shard's flat arrays.

        (set shard, k) is the stable join key back into the store -- `pick_index` alone is not, it
        restarts at 0 every draft. Public wrapper so downstream tools that need to write a row they
        can later re-join (tools/deck_value_advantage.py) do not reach into `_example`.
        """
        return self._example(sc, int(k))

    def sample(self, sc: str, n: int, rng) -> list[dict]:
        idx = self.data[sc]["sample_idx"]
        return [self._example(sc, int(idx[rng.randrange(len(idx))])) for _ in range(n)]

    def eligible_with(self, sc: str, resolvable: set) -> list[int]:
        """Eligible picks whose CHOSEN card the universe can actually score.

        A pick can survive land-filtering and still be untrainable: 17lands names a modal DFC or
        adventure by its front face ("Brazen Borrower") while the catalog stores the full name
        ("Brazen Borrower // Petty Theft"), so those cards resolve to no embedding and get dropped
        from the universe. Their logit is then masked to -inf, and cross_entropy on that target
        returns +inf -- which silently poisons the loss and, worse, checkpoint selection. Filtering
        the target here is the fix; the card stays in packs as an unscoreable distractor, which is
        the honest representation of "the drafter cannot evaluate this card".
        """
        d = self.data[sc]
        vocab = d["vocab"]
        return [int(k) for k in d["sample_idx"] if vocab[int(d["chosen"][k])] in resolvable]

    def iter_all(self, sc: str):
        """Every eligible pick once, in corpus order -- deterministic, for evaluation."""
        for k in self.data[sc]["sample_idx"]:
            yield self._example(sc, int(k))

    # ------------------------------------------------------------------ trajectories (for AWR)
    def draft_bounds(self, sc: str) -> np.ndarray:
        """(D, 2) start/end pick index per draft."""
        d = self.data[sc]
        ds = d["dstart"]
        starts = np.nonzero(np.concatenate([[True], np.diff(ds) != 0]))[0]
        ends = np.append(starts[1:], len(ds))
        return np.stack([starts, ends], axis=1)

    def trajectory(self, sc: str, lo: int, hi: int) -> dict | None:
        """One whole draft in pick order, tagged with its outcome.

        AWR needs the FULL sequence, not independent picks: TD(lambda) assigns credit backward from
        the end-of-event result, so the picks of a draft must stay together and in order.
        Returns None when the draft has no recorded outcome (nothing to weight by).
        """
        d = self.data[sc]
        if d["ret"] is None:
            return None
        r = float(d["ret"][lo])
        if not np.isfinite(r):
            return None
        picks = [self._example(sc, k) for k in range(lo, hi)]
        picks = [p for p in picks if len(p["pack"]) >= 2 and p["chosen"] in p["pack"]]
        if not picks:
            return None
        return {"picks": picks, "winrate": r, "set_code": sc,
                "wins": int(d["wins"][lo]),
                # The raw record, so a consumer can tell an ABANDONED run from a finished one --
                # `winrate` has already had the censoring imputed away (see censoring.py).
                "losses": int(d["losses"][lo]) if d["losses"] is not None else 255}

    def iter_trajectories(self, sc: str):
        for lo, hi in self.draft_bounds(sc):
            t = self.trajectory(sc, int(lo), int(hi))
            if t is not None:
                yield t

    # ------------------------------------------------------------------ construction
    @staticmethod
    def build(pick_dir: Path, cache_dir: Path, min_rank: str | None = "platinum",
              max_drafts: int = 2000, event: str = "PremierDraft",
              only: list[str] | None = None, exclude: list[str] | None = None,
              catalog: Path | None = None, outcome_dir: Path | None = None,
              shard_suffix: str = "", min_bucket: float = 0.0,
              mmap_format: bool = False,
              censor_prior: float = DEFAULT_PRIOR_MATCHES) -> None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        # *** RECONCILE NAMES ONCE, HERE. ***
        # 17lands names a DFC/adventure by its front face; the catalog stores "Front // Back". Left
        # alone those cards get no embedding and no feature row, and a pick whose CHOSEN card is one
        # of them yields cross_entropy = inf. Mapping at build time fixes every downstream consumer
        # at once rather than each one re-deriving it.
        nmap = catalog_name_map(catalog) if catalog else None
        unresolved: collections.Counter = collections.Counter()
        lo = RANK_TO_CODE[min_rank] if min_rank else 0
        exclude = set(exclude or [])
        for p in sorted(Path(pick_dir).glob("*.npz")):
            parts = p.stem.split(".")
            sc, evt = parts[1], parts[2]
            if evt != event or sc in exclude or (only and sc not in only):
                continue
            with np.load(p, allow_pickle=True) as z:
                names = [str(n) for n in z["names"]]
                flat, plen, chosen = z["pack_flat"], z["pack_len"], z["chosen"]
                rank, pno, kno = z["rank"], z["pack_no"], z["pick_no"]
                didx = z["draft_idx"] if "draft_idx" in z else None
            starts_all = np.cumsum(plen.astype(np.int64)) - plen
            # *** DRAFT BOUNDARY = THE pack_no WRAP, NOT (pack_no==0 & pick_no==0). ***
            # The (0,0) rule looks right and is silently catastrophic: the upstream builder drops
            # each draft's very first pick, so (0,0) matches ONCE PER FILE (packs 1 and 2 carry
            # pick_no==0 rows by the thousand; pack 0 has one). That yields a single "draft"
            # spanning the whole corpus -- pool_before then accumulates every card picked before it
            # by every unrelated drafter, and max_drafts becomes a no-op because
            # range(min(max_drafts, 1)) is one iteration. Detecting the 2->0 wrap
            # needs no assumption about where pick numbering starts.
            if didx is not None:
                # EXACT: draft_idx changes on every real draft change, including drafts whose first
                # row was dropped upstream. The wrap rule below still merges those (a few).
                bounds = np.nonzero(np.concatenate([[True], np.diff(didx) != 0]))[0]
            else:
                prev_pno = np.concatenate([[-1], pno[:-1]])
                bounds = np.nonzero((pno == 0) & (prev_pno != 0))[0]
            if len(bounds) == 0:
                continue
            bounds = np.append(bounds, len(plen))
            # A real draft is 3 packs of ~13-15. Anything far outside that means the boundary rule
            # has broken again on some set's numbering, and the failure is otherwise SILENT --
            # training just gets absurd pools and slow batches. Refuse rather than train on it.
            span = float(np.median(np.diff(bounds)))
            if not (20.0 <= span <= 60.0):
                raise ValueError(
                    f"{sc}: implausible median draft length {span:.0f} picks (expected ~38-45). "
                    f"Draft-boundary detection is wrong for this set's pack_no/pick_no encoding; "
                    f"refusing to build a store whose pool_before would span multiple drafts.")
            # ---- per-draft match outcomes, joined on draft_idx (never positionally) ----
            oc = None
            if outcome_dir is not None and didx is not None:
                op = Path(outcome_dir) / f"{sc}.{event}.npz"
                if op.exists():
                    with np.load(op) as oz:
                        if "bucket" not in oz.files:
                            raise ValueError(
                                f"{op} has no `bucket` column -- run tools/add_skill_buckets.py. "
                                f"Normalising returns by RANK leaves nearly all player-skill "
                                f"variance in the signal (rank is ~orthogonal to skill and barely "
                                f"predicts outcome), which is not a usable AWR return.")
                        if "losses" not in oz.files:
                            raise ValueError(
                                f"{op} has no `losses` column -- rebuild it with "
                                f"tools/build_draft_outcomes.py. Without it a run that was "
                                f"ABANDONED cannot be told from one that finished, and 22.7% of "
                                f"Premier drafts are abandoned (see mtg_deckbuild/censoring.py).")
                        oc = (oz["wins"], oz["rank"], oz["bucket"], oz["losses"])
            keep_flat, keep_len, keep_chosen, keep_rank, keep_dstart, samp = [], [], [], [], [], []
            dmeta = []          # (first_out_i, n_picks, wins, cell, losses) per kept draft
            used = set()
            out_i = 0
            # max_drafts <= 0 means ALL drafts. The cap only ever existed because the eager
            # .npz format put the whole corpus in RAM; with --mmap that constraint is gone, and a
            # flat per-set cap also silently rebalances the corpus (it weights a 90k-draft set the
            # same as a 209k one).
            n_drafts = len(bounds) - 1 if max_drafts <= 0 else min(max_drafts, len(bounds) - 1)
            for di in range(n_drafts):
                a, b = int(bounds[di]), int(bounds[di + 1])
                dstart = out_i
                dbucket = float("nan")
                if oc is not None and didx is not None:
                    _gi = int(didx[a])
                    dbucket = float(oc[2][_gi]) if _gi < len(oc[2]) else float("nan")
                # NB the draft is still STORED when it fails the skill gate -- only its
                # sample_idx entries are withheld. Its picks remain part of the pool chain, exactly
                # as with the rank gate.
                if oc is not None:
                    gi = int(didx[a])
                    bv = float(oc[2][gi]) if gi < len(oc[2]) else float("nan")
                    # Peer group = the player's measured win-rate bucket, NOT their ladder rank.
                    # Bucket is ~orthogonal to rank and predicts game outcome far better, so
                    # ranking a draft against same-BUCKET peers is what actually removes player
                    # skill from the return. -1 marks "no bucket" -> no peers -> no return.
                    cell = int(round(bv * 100)) if np.isfinite(bv) else -1
                    dmeta.append([dstart, b - a,
                                  int(oc[0][gi]) if gi < len(oc[0]) else 255, cell,
                                  int(oc[3][gi]) if gi < len(oc[3]) else 255])
                for k in range(a, b):
                    L = int(plen[k])
                    s = int(starts_all[k])
                    keep_flat.append(flat[s:s + L])
                    keep_len.append(L)
                    keep_chosen.append(int(chosen[k]))
                    keep_rank.append(int(rank[k]))
                    keep_dstart.append(dstart)
                    used.add(int(chosen[k]))
                    used.update(int(j) for j in flat[s:s + L])
                    # Eligibility is judged AFTER land filtering, matching load_examples: a pack
                    # that is land-only is a forced pick the net never needs to learn, and a
                    # basic-land pick would not survive `pack.index(chosen)` in make_batch.
                    # *** SKILL GATE, RANK *OR* BUCKET. ***
                    # AWR is advantage-weighted behaviour CLONING -- it imitates the picks it is
                    # shown. Feeding it unfiltered play pulls the policy toward average skill no
                    # matter how clean the return is. Traditional Draft has a blank `rank` column,
                    # so the bucket is the only skill gate available there.
                    if int(rank[k]) >= lo and (min_bucket <= 0.0 or dbucket >= min_bucket):
                        pk = filter_lands([names[int(j)] for j in flat[s:s + L]])
                        if len(pk) >= 2 and names[int(chosen[k])] in pk:
                            samp.append(out_i)
                    out_i += 1
            if not samp:
                print(f"  {sc:5s} skipped -- no picks at rank >= {min_rank}", flush=True)
                continue
            # re-index onto a compact per-set vocab so the ids stay uint16 for any set size
            keep_sorted = sorted(used)
            remap = {g: i for i, g in enumerate(keep_sorted)}
            vocab = []
            for g in keep_sorted:
                nm = names[g]
                if nmap is not None:
                    r = resolve_catalog_name(nm, nmap)
                    if r is None:
                        unresolved[nm] += 1
                    else:
                        nm = r
                vocab.append(nm)
            # *** RETURN = PERCENTILE OF THE IMPUTED FINAL RECORD WITHIN THE (set, bucket) CELL. ***
            # Two corrections stacked, and the order matters. First the record itself is repaired
            # for informative censoring (mtg_deckbuild/censoring.py): a sizeable share of Premier
            # runs are ABANDONED mid-event, they average far fewer wins than finished ones, and many
            # of them were ahead when they walked. Ranking raw `wins` labels every quitter a loser,
            # which is a large bias pointing straight at the tail AWR is here to see. Then
            # the repaired record is ranked within its skill cell, for the reason below.
            #
            # *** ...AND A PERCENTILE, NOT A RAW WIN RATE. ***
            # Arena matchmaking pairs like with like, so mean win rate is ~50% for everyone and is
            # in fact INVERTED against rank (bronze above mythic). Feeding raw win rate to
            # AWR would down-weight the strongest players' picks -- exactly the best labels. The
            # within-rank signal is intact though (deck strength predicts wins at EVERY
            # rank), so ranking each draft against same-rank peers keeps that signal and discards
            # the level difference. Percentile also lands in [0,1], which the sigmoid value head
            # needs. Cost: cardinal information is lost (wins is coarse, 0-7, so this is minor).
            n_pick_total = len(keep_len)
            ret_pp = np.full(n_pick_total, np.nan, dtype=np.float32)
            wins_pp = np.full(n_pick_total, 255, dtype=np.uint8)
            # `losses` rides along beside `wins` so the censoring treatment stays auditable from the
            # store alone -- (wins, losses) is what says whether a run finished, and without it a
            # later reader cannot tell an imputed return from an observed one.
            losses_pp = np.full(n_pick_total, 255, dtype=np.uint8)
            # Per-pick SKILL, for conditioning the policy at train time (see draft_net.skill_proj).
            # Distinct from `ret`: skill says who made the pick, ret says how the draft turned out.
            skill_pp = np.full(n_pick_total, np.nan, dtype=np.float32)
            if dmeta:
                dm = np.array(dmeta, dtype=np.int64)
                valid = (dm[:, 2] != 255) & (dm[:, 3] >= 0) & (dm[:, 4] != 255)
                # Repair the record BEFORE ranking, and drop the drafts that played no match at
                # all. Their raw wins is 0, which under a rank puts a draft
                # nobody ever tested at the BOTTOM of its skill cell.
                # Imputed record -> posterior win rate under the stopping rule. Ranking the
                # posterior rather than a raw win count is what makes 7-0 and 7-2 differ by the
                # right amount; see censoring.censored_return.
                fin = censored_return(dm[:, 2], dm[:, 4], event, valid=valid,
                                      prior_matches=censor_prior)
                valid &= np.isfinite(fin)
                for rk in np.unique(dm[valid, 3]):
                    m = valid & (dm[:, 3] == rk)
                    if m.sum() < 20:      # too few peers to rank against
                        continue
                    w = fin[m]
                    order = w.argsort(kind="mergesort")
                    pct = np.empty(len(w))
                    ranks_ = np.arange(len(w), dtype=np.float64)
                    pct[order] = ranks_
                    # average ties so equal records get equal returns
                    for wv in np.unique(w):
                        t = w == wv
                        pct[t] = pct[t].mean()
                    pct = pct / max(1.0, len(w) - 1.0)
                    for row, pv in zip(dm[m], pct):
                        s0, n0 = int(row[0]), int(row[1])
                        ret_pp[s0:s0 + n0] = pv
                        wins_pp[s0:s0 + n0] = int(row[2])
                        losses_pp[s0:s0 + n0] = int(row[4])
                        skill_pp[s0:s0 + n0] = row[3] / 100.0   # cell id is round(bucket*100)
                # Report the imputation rather than letting it happen silently: if this number
                # drifts to 0 the losses column has gone missing again and every return is back to
                # ranking the record players walked away with.
                cen = valid & ~is_terminal(dm[:, 2], dm[:, 4], *event_limits(event))
                print(f"  {sc:5s} returns: {int(valid.sum())}/{len(dm)} drafts scored, "
                      f"{int(cen.sum())} ({cen.sum() / max(len(dm), 1):.1%}) censored and imputed",
                      flush=True)
            # Suffix keeps Premier and Traditional shards distinct in one store dir. They are
            # loaded as separate "sets", which is what we want: drafting is identical but the
            # EVENT STRUCTURE is not (Premier runs to 7 wins / 3 losses, Traditional is 3 rounds),
            # so returns must be ranked within event or the two win scales get mixed.
            if mmap_format:
                # Write to `<set>.part` and rename, so a shard is either absent or complete. Six
                # workers share this directory and each verifies the whole store when it finishes.
                final = cache_dir / f"{sc}{shard_suffix}"
                d = cache_dir / f"{sc}{shard_suffix}.part"
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True, exist_ok=True)
                (d / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
                for k, arr in (
                        ("pack_flat", np.array([remap[int(j)] for a2 in keep_flat for j in a2],
                                               dtype=np.uint16)),
                        ("pack_len", np.array(keep_len, dtype=np.uint8)),
                        ("chosen", np.array([remap[c] for c in keep_chosen], dtype=np.uint16)),
                        ("rank", np.array(keep_rank, dtype=np.uint8)),
                        ("dstart", np.array(keep_dstart, dtype=np.int32)),
                        ("sample_idx", np.array(samp, dtype=np.int32)),
                        ("ret", ret_pp), ("wins", wins_pp), ("losses", losses_pp),
                        ("skill", skill_pp)):
                    np.save(d / f"{k}.npy", arr)
                if final.exists():
                    shutil.rmtree(final)
                d.rename(final)
                print(f"  {sc:5s} {n_drafts:6d} drafts  {out_i:8d} picks  "
                      f"{len(samp):8d} eligible  {len(vocab):4d} cards  [mmap]", flush=True)
                continue
            np.savez(cache_dir / f"{sc}{shard_suffix}.npz",
                     ret=ret_pp, wins=wins_pp, losses=losses_pp, skill=skill_pp,
                     vocab=np.array(vocab, dtype=object),
                     pack_flat=np.array([remap[int(j)] for arr in keep_flat for j in arr],
                                        dtype=np.uint16),
                     pack_len=np.array(keep_len, dtype=np.uint8),
                     chosen=np.array([remap[c] for c in keep_chosen], dtype=np.uint16),
                     rank=np.array(keep_rank, dtype=np.uint8),
                     dstart=np.array(keep_dstart, dtype=np.int32),
                     sample_idx=np.array(samp, dtype=np.int32))
            print(f"  {sc:5s} {n_drafts:5d} drafts  {out_i:7d} picks  "
                  f"{len(samp):7d} eligible  {len(vocab):4d} cards", flush=True)
        if nmap is not None:
            print(f"  name reconciliation: {len(unresolved)} distinct names could not be mapped to "
                  f"the catalog" + (f" ({', '.join(sorted(unresolved)[:4])})" if unresolved else ""))


if __name__ == "__main__":
    import argparse
    ROOT = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", type=Path, default=ROOT / "data/17lands/picks")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/deckbuild/pickstore")
    # "none" as well as "": PowerShell 5.1 DROPS an empty-string argument when calling a native
    # executable, so `--min-rank ""` reaches python as a bare `--min-rank` and argparse rejects it.
    # Every launcher that wants "no rank gate" should pass `none`.
    ap.add_argument("--min-rank", default="platinum", choices=RANK_CODES[1:] + ["", "none"])
    ap.add_argument("--max-drafts", type=int, default=0,
                   help="per-set draft cap; 0 = ALL (use with --mmap)")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json",
                    help="map 17lands names onto catalog names (DFC front faces); pass empty to skip")
    ap.add_argument("--outcomes", type=Path, default=ROOT / "data/17lands/outcomes",
                    help="per-draft match outcomes (tools/build_draft_outcomes.py); enables AWR")
    ap.add_argument("--shard-suffix", default="",
                    help="appended to shard filenames, e.g. _trad, so events can share a store dir")
    ap.add_argument("--mmap", action="store_true",
                   help="write per-set .npy dirs loaded via mmap instead of eager .npz -- required "
                        "once the corpus outgrows RAM")
    ap.add_argument("--min-bucket", type=float, default=0.0,
                    help="skill gate on user_game_win_rate_bucket; use where rank is blank (Trad)")
    ap.add_argument("--censor-prior", type=float, default=DEFAULT_PRIOR_MATCHES,
                    help="pseudo-matches shrinking an abandoned run's own rate toward the base "
                         "before the imputation; moves the LOSING arm only (censoring.py)")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the whole-store load at the end; use when several workers share "
                         "one --cache, since each would otherwise read the others' shards")
    a = ap.parse_args()
    if a.min_rank == "none":
        a.min_rank = ""
    DraftPickStore.build(a.picks, a.cache, a.min_rank or None, a.max_drafts, a.event,
                         a.only, a.exclude, catalog=a.catalog, outcome_dir=a.outcomes,
                         shard_suffix=a.shard_suffix, min_bucket=a.min_bucket,
                         mmap_format=a.mmap, censor_prior=a.censor_prior)
    if a.no_verify:
        raise SystemExit(0)
    st = DraftPickStore(a.cache)
    tot = sum(st.n_picks(s) for s in st.sets)
    print(f"\n{len(st.sets)} sets, {tot} eligible picks, "
          f"{sum(f.stat().st_size for f in Path(a.cache).rglob('*') if f.is_file())/1e6:.0f} MB on disk")
