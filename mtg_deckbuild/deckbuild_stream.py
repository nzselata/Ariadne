"""Streaming store of human deckbuilds (17lands) in the shape train_deckbuild_limited expects.

Mirrors DraftPickStore: the corpus stays as flat numpy and example dicts are materialised per
batch. `load_examples` builds every pool/deck dict up front, which is fine for a few thousand Forge
bot decks and not fine for millions of human ones.

*** THE RETURN IS PLAY/DRAW-ADJUSTED, THEN RANKED WITHIN (set, skill bucket). ***
Three separate corrections, each measured:
  - being on the play is worth a real edge, and a build with only a handful of games can easily
    draw a lopsided split, so the raw win rate of a good deck that happened to be on the draw understates
    it. Adjusted against the global play/draw rates before anything else.
  - Arena matchmaking pins everyone near 50%, so absolute win rate mostly measures the PLAYER.
  - ladder RANK is ~orthogonal to skill and barely predicts outcome, while
    user_game_win_rate_bucket predicts it several times better. So peers are same-BUCKET, not
    same-rank.
What survives is "did this build beat what this player usually achieves", which is the deck-quality
signal. Cross-player differences in building ability are deliberately discarded -- the skill
CONDITIONING path is what retains those.

Lands are left in `deck` but stripped from `pool`, matching train_deckbuild_limited.load_examples:
basics are unlimited in real limited deckbuilding, so a pool land count is an artifact, and
learning a ceiling from it is exactly the mechanism behind the old 26-30 land bug.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mtg_deckbuild.censoring import event_limits, impute_final_wins, is_terminal

_LAND_LOWER = {"plains", "island", "swamp", "mountain", "forest"}


class DeckBuildStore:
    """One .npz per (set, event) from tools/build_deckbuild_data.py."""

    def __init__(self, cache_dir: Path, sets: list[str] | None = None, min_games: int = 3,
                 min_bucket: float = 0.0, min_bucket_coverage: float = 0.5,
                 exclude: list[str] | None = None, keep_unscored: bool = False,
                 shrink_k: float = 0.0):
        """``keep_unscored`` keeps builds whose RETURN is too noisy to use, with ``value=None``.

        *** min_games IS A FILTER ON THE RETURN, BUT IT DISCARDS THE DECK. ***
        A build with 1-2 recorded games has a return that is mostly noise -- correct, and the
        reason value_weight/AWR should not see it. But the deck itself is a perfectly good HUMAN
        BUILD, and the policy head (which is what actually picks the 40 cards) does not care how
        many games it later won. On the 17lands store min_games=3 drops **a large share of the
        builds** -- imitation signal thrown away to protect a head that already has its own mask
        (train_deckbuild_limited sets value_mask only where `value is not None`).

        With keep_unscored=True those builds come back with value=None: they train the policy, and
        are excluded from both the value loss and the AWR weighting (w=1.0 for unmasked rows). This
        is the same principle as keep-degenerate-label-rows -- fix what consumes the label, do not
        delete the row.

        Default is False so existing callers are bit-identical.
        """
        self.dir = Path(cache_dir)
        self.shards: list[dict] = []
        for p in sorted(self.dir.glob("*.npz")):
            sc = p.stem.split(".")[0]
            if sets and sc not in sets:
                continue
            if exclude and sc in exclude:
                continue
            z = np.load(p, allow_pickle=True)
            evt = p.stem.split(".")[-1]
            names = [str(x) for x in z["names"]]
            elen = z["entry_len"].astype(np.int64)
            off = np.concatenate([np.zeros(1, np.int64), np.cumsum(elen)])
            games = z["games"].astype(np.float64)
            wins = z["wins"].astype(np.float64)
            onp = z["on_play"].astype(np.float64)
            buck = z["bucket"].astype(np.float64)
            cov = float(np.isfinite(buck).mean())
            if cov < min_bucket_coverage:
                # Some dumps are tar-in-gz and name the bucket column differently; without
                # tools/lands17_schema.py's lookup they read as zero coverage and whole shards are
                # dropped. Reaching this branch now means the column really is absent.
                print(f"  skipping {p.stem}: bucket coverage {100*cov:.1f}% -- returns could not "
                      f"be skill-normalised", flush=True)
                continue
            mul = (z["mulligans"].astype(np.float64) if "mulligans" in z
                   else np.zeros(len(games)))
            # *** TRADITIONAL SCORES ON MATCHES, PREMIER ON GAMES. ***
            # Traditional is best-of-three: 2-1 and 1-2 are both 4-4 in games and are opposite
            # results, so a game rate there is measuring the wrong thing. Premier is best-of-one,
            # where the two columns coincide by construction and `games` is what exists on every
            # shard, so it stays the unit there.
            rw, rg = wins, games
            if evt.startswith("Trad") and "matches" in z:
                mw = z["match_wins"].astype(np.float64)
                mm = z["matches"].astype(np.float64)
                if mm.sum() > 0:
                    rw, rg = mw, mm
            grp = (z["group"] if "group" in z else np.arange(len(elen), dtype=np.int32))
            bix = (z["build_index"] if "build_index" in z else np.zeros(len(elen), np.uint8))
            ret = self._returns(rw, rg, onp, buck, min_games, mul, shrink_k,
                                group=grp, build_index=bix, event=evt)
            # The min_games gate stays on OBSERVED play. The censoring repair inside _returns adds
            # imputed decisions to abandoned runs, and letting those count toward the gate would
            # admit decks on volume nobody played.
            scored = np.isfinite(ret) & (games >= min_games)
            bucket_ok = np.isnan(buck) | (buck >= min_bucket)
            # keep_unscored keeps the DECK and drops only its RETURN (see __init__).
            keep = np.nonzero((scored | (keep_unscored & (games >= 1))) & bucket_ok)[0]
            self.shards.append({
                "set": sc, "event": p.stem.split(".")[-1], "names": names,
                "entries": z["entries"], "pool_cnt": z["pool_cnt"], "deck_cnt": z["deck_cnt"],
                "off": off, "ret": ret, "bucket": buck, "keep": keep, "group": grp,
            })
        if not self.shards:
            raise FileNotFoundError(f"no deckbuild shards in {cache_dir}")
        self.index = [(si, int(k)) for si, sh in enumerate(self.shards) for k in sh["keep"]]

    @staticmethod
    def _uncensor(wins, games, group, build_index, event: str):
        """-> (wins, games) with the decisions an ABANDONED run never played added back.

        *** THE RUN IS THE UNIT OF CENSORING; THE BUILD IS THE UNIT OF THE RETURN. ***
        A player quits a DRAFT, not a build, and a draft can hold several builds. So the event
        record is summed over the draft's builds (`group` is the draft id), termination is judged
        there, and the imputed remainder is attributed to the build that was on the table when the
        player walked -- the highest `build_index` in that draft. Earlier builds finished their own
        matches and are complete observations; spreading the imputation across them would dilute a
        real record with a hypothetical one.

        The imputation itself is `censoring.impute_final_wins`: below the base rate a run keeps its
        own rate and is extrapolated down to the terminal record it was heading for, at or above it
        the run is continued at the base rate and gets no credit for a streak it abandoned. Runs
        that played nothing are left alone -- they have games==0 and drop out downstream anyway.
        """
        wins = np.asarray(wins, dtype=np.float64)
        games = np.asarray(games, dtype=np.float64)
        grp = np.asarray(group).astype(np.int64)
        ng = int(grp.max()) + 1 if len(grp) else 0
        if ng == 0:
            return wins, games
        W = np.bincount(grp, weights=wins, minlength=ng)
        G = np.bincount(grp, weights=games, minlength=ng)
        L = G - W
        tot = float(G.sum())
        base = float(W.sum() / tot) if tot > 0 else 0.5
        fin = impute_final_wins(W, L, event, base_rate=base)
        max_wins, max_losses = event_limits(event)
        cen = np.isfinite(fin) & ~is_terminal(W, L, max_wins, max_losses)
        extra_w = np.where(cen, fin - W, 0.0)
        extra_l = np.where(cen, np.maximum(max_losses - L, 0.0), 0.0)

        # Attribute each draft's remainder to its last build. lexsort puts the highest build_index
        # last within a group, so the final occurrence of each group id is that build's row.
        bix = (np.zeros(len(grp), np.int64) if build_index is None
               else np.asarray(build_index).astype(np.int64))
        order = np.lexsort((bix, grp))
        gs = grp[order]
        # Take the last row of each group EXPLICITLY rather than scattering `last_row[gs] = order`
        # and trusting later writes to win: fancy-index assignment with duplicate indices is
        # documented as undefined, and the failure here would be silent -- the imputed remainder
        # landing on an arbitrary build of the draft instead of the one that was abandoned.
        is_last = np.append(gs[1:] != gs[:-1], True) if len(gs) else np.zeros(0, bool)
        last_row = np.full(ng, -1, dtype=np.int64)
        last_row[gs[is_last]] = order[is_last]
        hit = last_row >= 0
        wins = wins.copy()
        games = games.copy()
        np.add.at(wins, last_row[hit], extra_w[hit])
        np.add.at(games, last_row[hit], (extra_w + extra_l)[hit])
        return wins, games

    @staticmethod
    def _returns(wins, games, onp, buck, min_games, mull=None, shrink_k: float = 0.0,
                 group=None, build_index=None, event: str = "PremierDraft"):
        """Win rate, repaired for censoring and adjusted for LUCK -> percentile within (shard, bucket).

        Two covariates, both regressed out on this shard rather than assumed:
          play/draw  -- a small edge, near-balanced in aggregate but lopsided over a handful of games
          MULLIGANS  -- a much larger effect per mulligan, and how many a deck drew is mostly luck

        Mulligans are used ONLY as a covariate. Per-deck mulligan RATE is noise-dominated at this
        sample size (between-deck sd ~= the sampling sd), so it is not a learnable target -- but
        removing it from the win rate strips far more noise per deck than play/draw does.

        `group` (the draft) and `build_index` drive the censoring repair, which happens FIRST and is
        the reason a 1-0 deck no longer sits at the top of its bucket on one game. See
        `_uncensor` and mtg_deckbuild/censoring.py.
        """
        # OBSERVED play stays the yardstick for everything that is about evidence: which rows are
        # eligible, how much each weighs in the regression, and the denominator of the two
        # covariates (on_play and mulligans were counted over observed decisions only, so dividing
        # them by an imputed total would shrink both toward zero and silently weaken the
        # corrections). Only the RATE being ranked uses the repaired numbers.
        obs = np.asarray(games, dtype=np.float64)
        if group is not None:
            wins, games = DeckBuildStore._uncensor(wins, games, group, build_index, event)
        ok = obs >= max(1, min_games)
        wr = np.where(games > 0, wins / np.maximum(games, 1), np.nan)
        share = np.where(obs > 0, onp / np.maximum(obs, 1), 0.5)
        mrate = (np.where(obs > 0, mull / np.maximum(obs, 1), 0.0)
                 if mull is not None else np.zeros(len(obs)))
        m = ok & np.isfinite(wr)
        if m.sum() < 50:
            return np.full(len(wins), np.nan)
        base = float(np.average(wr[m], weights=obs[m]))
        adj = wr.copy()
        for cov in (share, mrate):
            c0 = float(np.average(cov[m], weights=obs[m]))
            x = cov[m] - c0
            denom = float((x * x * obs[m]).sum())
            if denom <= 1e-9:
                continue
            slope = float((x * (adj[m] - base) * obs[m]).sum() / denom)
            adj = adj - slope * (cov - c0)
        # *** OPTIONAL EXTRA SHRINKAGE -- NO LONGER THE CENSORING FIX. ***
        # This scales each deck's deviation from the shard base by games/(games+k), James-Stein
        # style. It was introduced to stop a 1-0 deck landing at the top of its bucket on ONE game,
        # but shrinking toward the mean is SYMMETRIC and the censoring is not: a player who quit at
        # 0-1 was heading for 0-3, and pulling them UP toward average invents deck quality in
        # exactly the tail AWR exists to see. `_uncensor` above now handles that asymmetrically and
        # is the default. What is left here is a plain noise knob for residual small-sample
        # variance, orthogonal to censoring; k=0 disables it and is the default.
        if shrink_k > 0:
            adj = base + (adj - base) * (obs / (obs + float(shrink_k)))
        out = np.full(len(wins), np.nan)
        # NO POOLED FALLBACK for unknown skill. Ranking bucket-less builds against each other
        # would silently restore the player-skill confound for exactly the sets that cannot be
        # corrected -- and the result looks identical downstream. They get NaN and are dropped.
        cells = np.where(np.isfinite(buck), np.round(buck * 100), -1)
        for c in np.unique(cells[ok]):
            if c < 0:
                continue
            sel = ok & (cells == c) & np.isfinite(adj)
            n = int(sel.sum())
            if n < 20:            # too few same-skill peers to rank against
                continue
            v = adj[sel]
            order = v.argsort(kind="mergesort")
            pct = np.empty(n)
            pct[order] = np.arange(n, dtype=np.float64)
            for uv in np.unique(v):          # average ties
                t = v == uv
                pct[t] = pct[t].mean()
            out[np.nonzero(sel)[0]] = pct / max(1.0, n - 1.0)
        return out

    def group_of(self, gi: int) -> tuple:
        """(shard, draft) key for a global index. Successive builds of ONE pool share a draft, so
        splitting on builds would put a sibling of a val build into train -- same pool, near-same
        deck. Callers must split on THIS, not on the build index."""
        si, k = self.index[gi]
        return (si, int(self.shards[si]["group"][k]))

    def indices_by_set(self) -> dict:
        """set_code -> global indices. Premier and Traditional shards of a set merge here: the
        BUILD task is identical (pre-board, unknown opponent); only the event's match structure
        differed, and that was already normalised away when the return was ranked within shard."""
        out: dict = {}
        for gi, (si, _) in enumerate(self.index):
            out.setdefault(self.shards[si]["set"], []).append(gi)
        return out

    def universe_names(self) -> dict:
        """set_code -> every card in the set. The deck_ columns ARE the set list, so no Forge
        edition file is needed (there is none for any 17lands set code)."""
        out: dict = {}
        for sh in self.shards:
            out.setdefault(sh["set"], set()).update(sh["names"])
        return {k: sorted(v) for k, v in out.items()}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        si, k = self.index[i]
        sh = self.shards[si]
        lo, hi = int(sh["off"][k]), int(sh["off"][k + 1])
        idx = sh["entries"][lo:hi]
        pc, dc = sh["pool_cnt"][lo:hi], sh["deck_cnt"][lo:hi]
        names = sh["names"]
        pool, deck = {}, {}
        for j, pcount, dcount in zip(idx, pc, dc):
            nm = names[int(j)]
            if int(dcount) > 0:
                deck[nm] = deck.get(nm, 0) + int(dcount)
            if nm.lower() in _LAND_LOWER:
                continue          # basics are unlimited; a pool land count is an artifact
            if int(pcount) > 0:
                pool[nm] = pool.get(nm, 0) + int(pcount)
        b = sh["bucket"][k]
        # NaN return -> value=None, NOT float('nan'): the trainer sets value_mask from
        # `value is not None`, so a NaN here would enter the value loss and poison it.
        _r = sh["ret"][k]
        return {"pool": pool, "deck": deck,
                "value": (float(_r) if np.isfinite(_r) else None),
                "set_code": sh["set"], "event": sh["event"],
                "skill": float(b) if np.isfinite(b) else None}


if __name__ == "__main__":
    import argparse
    ROOT = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/17lands/deckbuilds")
    ap.add_argument("--min-games", type=int, default=3)
    a = ap.parse_args()
    st = DeckBuildStore(a.cache, min_games=a.min_games)
    print(f"{len(st.shards)} shards, {len(st)} usable builds")
    ex = st[0]
    print(f"sample: set={ex['set_code']} event={ex['event']} value={ex['value']:.3f} "
          f"skill={ex['skill']} pool={sum(ex['pool'].values())} deck={sum(ex['deck'].values())}")
