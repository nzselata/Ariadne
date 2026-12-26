"""Human deckbuilds from 17lands game data: (pool -> 40-card deck) with outcomes and skill.

*** WHY THIS EXISTS: THE BUILDER HAS NEVER SEEN A HUMAN DECK. ***
It is trained on Forge-AI bot decks, and a builder that learns its own predecessor's output is a
closed loop with no human anchor -- a land-count pathology can survive in it indefinitely.
17lands has hundreds of thousands of real limited decks with match results attached.

*** WHAT IS AND IS NOT INCLUDED, AND WHY. ***
  Premier Draft is BEST-OF-ONE: game_number is 1 on every row (Traditional runs 1/2/3).
  So every Premier game is pre-board against an unknown opponent -- exactly the decision the
  builder makes. There is no sideboard contamination to censor.

  ALL builds, not just build_index 0. Later builds are BETWEEN-MATCH rebuilds: not
  opponent-specific (there is no known opponent in Bo1) but the player fixing a mistake, which
  makes the revised build a better label; each build carries its own win rate.

  Traditional Draft: only game 1 of each match becomes a TRAINING EXAMPLE -- games 2-3 are
  post-sideboard, against a deck the builder cannot see. But games 2-3 are still READ, because they
  decide the match (see below).

*** TRADITIONAL IS BEST-OF-THREE, SO THE GAME RATE IS THE WRONG RETURN THERE. ***
2-1 and 1-2 are both 4-4 in games and are not remotely the same result: one is a match win and one
is a match loss. Counting game 1 only is worse still -- it throws away two thirds of every match
and turns a Bo3 record into a coin flip. So each build carries BOTH:

    wins/games              game-1 record, the pre-board games the builder is actually responsible
                            for (and, in Premier, the whole event)
    match_wins/matches      match record, reconstructed by grouping rows within (draft, build,
                            match_number) and taking the majority of `won`

Premier is Bo1, so there the two coincide by construction and no information is added. Both are
written for both events, and DeckBuildStore picks per event -- do not drop the game rate, it is the
lower-variance measure wherever a match is one game.


*** THE POOL IS deck_ + sideboard_. *** Together they are the 45 cards the drafter actually had,
which is what the builder is handed.

*** RETURN, AND WHY IT IS NOT A RAW WIN RATE. ***
Arena matchmaking pins everyone near 50%, and ladder RANK is nearly orthogonal to skill and barely
predicts outcome, while user_game_win_rate_bucket predicts it far better. So the deck's return is
ranked against same-BUCKET peers. `on_play` is carried per build because the play/draw edge is real
and a deck with a handful of games can easily draw a lopsided split by chance.

    python -m tools.build_deckbuild_data --only FDN
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.lands17_schema import bucket_column, find_column  # noqa: E402

csv.field_size_limit(10_000_000)


def convert(path: Path, out: Path, event: str) -> int:
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        deck_c = [(i, c[5:]) for i, c in enumerate(h) if c.startswith("deck_")]
        sb_c = [(i, c[10:]) for i, c in enumerate(h) if c.startswith("sideboard_")]
        if not deck_c:
            return 0
        names = [n for _, n in deck_c]
        nix = {n: j for j, n in enumerate(names)}
        sb_map = [(i, nix[n]) for i, n in sb_c if n in nix]
        i_id, i_bi = find_column(h, "draft_id"), find_column(h, "build_index")
        i_gn, i_won = find_column(h, "game_number"), find_column(h, "won")
        i_op = find_column(h, "on_play")
        i_mu = find_column(h, "num_mulligans")
        # Suffix-tolerant: the AFR/KHM/MID/STX/VOW dumps are tar-in-gz and use the older column
        # name; an exact match finds no bucket column there and would drop those shards whole.
        i_bk = bucket_column(h)
        # match_number is absent from the pre-2022 dumps; there the match boundary is the
        # game_number wrap back to 1, which is equivalent within a draft because rows are ordered.
        i_mn = find_column(h, "match_number")
        need = max(i_id, i_bi, i_gn, i_won, i_op or 0, i_bk or 0, i_mn or 0,
                   max(i for i, _ in deck_c), max([i for i, _ in sb_c], default=0)) + 1

        builds: dict[str, dict] = {}
        # (draft, build, match) -> [games won, games lost]. Filled from EVERY row, including the
        # post-board games 2-3 that never become a training example: they do not describe the
        # build, but they decide the match, and in Traditional the match is the result that counts.
        matches: dict[tuple, list] = {}
        seen_match: dict[tuple, int] = {}
        for row in r:
            if len(row) < need:
                continue
            bkey = (row[i_id], row[i_bi])
            if i_mn is not None:
                mno = row[i_mn]
            else:
                # No match_number: a game_number of 1 opens a new match for this build.
                if row[i_gn] == "1":
                    seen_match[bkey] = seen_match.get(bkey, 0) + 1
                mno = str(seen_match.get(bkey, 1))
            m = matches.setdefault((row[i_id], row[i_bi], mno), [0, 0])
            m[0 if row[i_won] == "True" else 1] += 1
            # *** ALL BUILDS, NOT JUST build_index 0. ***
            # A between-match revision is NOT a metagame read: Premier is best-of-one, so there is
            # no known opponent to tune against. It is the player fixing a mistake, which makes the
            # revised build a BETTER label, and each build carries its OWN win rate. Excluding them
            # throws away games and the more-considered half of the data.
            # The pre-sideboard filter stays -- that is a different concern (games 2-3 in
            # Traditional are post-board, against a deck we cannot see).
            if row[i_gn] != "1":
                continue
            # Key on (draft, build): keying on draft_id alone silently MERGES a player's successive
            # builds and attributes every game to whichever row was seen first.
            key = bkey
            b = builds.get(key)
            if b is None:
                pool = np.zeros(len(names), np.uint8)
                deck = np.zeros(len(names), np.uint8)
                # Counts are written as ints in some sets and floats ("0.0", "1.0") in
                # others, so parse as float and threshold -- int("0.0") raises.
                for i, j in ((i, j) for j, (i, _) in enumerate(deck_c)):
                    v = row[i]
                    if v:
                        c = int(float(v))
                        if c > 0:
                            deck[j] = min(255, c)
                            pool[j] = deck[j]
                for i, j in sb_map:
                    v = row[i]
                    if v:
                        c = int(float(v))
                        if c > 0:
                            pool[j] = min(255, int(pool[j]) + c)
                bk = float(row[i_bk]) if i_bk is not None and row[i_bk] != "" else np.nan
                b = builds[key] = {"pool": pool, "deck": deck, "w": 0, "g": 0, "op": 0,
                                   "mu": 0, "bk": bk, "did": row[i_id],
                                   "bi": int(float(row[i_bi] or 0))}
            b["g"] += 1
            b["w"] += 1 if row[i_won] == "True" else 0
            if i_op is not None and row[i_op] == "True":
                b["op"] += 1
            if i_mu is not None and row[i_mu] not in ("", None):
                b["mu"] += int(float(row[i_mu]))

    if not builds:
        return 0
    # Collapse (draft, build, match) game counts into a MATCH record per build. Majority of games
    # decides the match; a 1-1 is an abandoned match that decided nothing and is not counted either
    # way. In Premier every match is one game, so this reproduces wins/games exactly.
    mrec: dict[tuple, list] = {}
    for (did, bi, _), (gw, gl) in matches.items():
        rec = mrec.setdefault((did, bi), [0, 0])
        if gw > gl:
            rec[0] += 1
        elif gl > gw:
            rec[1] += 1
    ent, pcnt, dcnt, elen = [], [], [], []
    wins, games, onplay, buck, grp, bidx = [], [], [], [], [], []
    # Match record alongside the game record -- see the module docstring. 2-1 and 1-2 are both 4-4
    # in games; only this pair of columns can tell them apart.
    mwins, mplayed = [], []
    # Mulligans are a COVARIATE, not a target. Per-deck mulligan RATE is noise-dominated at a
    # handful of games (between-deck spread is about the sampling spread), so it cannot be learned
    # from. But a mulligan costs far more win rate than the play/draw edge, and how many a deck
    # happened to take is mostly luck, so regressing it out sharpens the return substantially.
    mulls = []
    did_ix: dict = {}
    for key, b in builds.items():
        mw, ml = mrec.get(key, (0, 0))
        mwins.append(min(65535, mw))
        mplayed.append(min(65535, mw + ml))
        nz = np.nonzero(b["pool"])[0]
        ent.append(nz.astype(np.uint16))
        pcnt.append(b["pool"][nz])
        dcnt.append(b["deck"][nz])
        elen.append(len(nz))
        wins.append(b["w"]); games.append(b["g"]); onplay.append(b["op"]); buck.append(b["bk"])
        mulls.append(b["mu"])
        # group id = the DRAFT, so sibling builds of one pool never straddle a train/val split
        grp.append(did_ix.setdefault(b["did"], len(did_ix)))
        bidx.append(min(255, b["bi"]))
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        names=np.asarray(names, dtype=object),
        entries=np.concatenate(ent), pool_cnt=np.concatenate(pcnt),
        deck_cnt=np.concatenate(dcnt), entry_len=np.asarray(elen, np.uint16),
        wins=np.asarray(wins, np.uint16), games=np.asarray(games, np.uint16),
        match_wins=np.asarray(mwins, np.uint16), matches=np.asarray(mplayed, np.uint16),
        on_play=np.asarray(onplay, np.uint16), bucket=np.asarray(buck, np.float32),
        mulligans=np.asarray(mulls, np.uint16),
        group=np.asarray(grp, np.int32), build_index=np.asarray(bidx, np.uint8),
    )
    tmp.replace(out)
    return len(elen)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-dir", type=Path, default=ROOT / "data/17lands/game_data")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/deckbuilds")
    ap.add_argument("--events", nargs="*", default=["PremierDraft", "TradDraft"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="rebuild even if the shard looks current")
    ap.add_argument("--workers", type=int, default=1,
                    help="convert this many (set, event) shards in parallel; each is one full "
                         "pass over a multi-GB csv.gz, so this is the whole runtime")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    todo = []
    for p in sorted(a.game_dir.glob("*.csv.gz")):
        parts = p.name.split(".")
        sc, evt = parts[1], parts[2]
        if evt not in a.events or (a.only and sc not in a.only):
            continue
        dst = a.out / f"{sc}.{evt}.npz"
        if dst.exists() and not a.force:
            with np.load(dst, allow_pickle=True) as z:
                # The cache is keyed on the file existing, so a SCHEMA change would otherwise be
                # invisible -- every set would report "cached" and the new columns would never
                # appear. Rebuild anything written before match records existed.
                stale = [k for k in ("match_wins", "matches") if k not in z.files]
                n = len(z["entry_len"])
            if not stale:
                print(f"  {sc:5s} {evt:12s} {n:7d} builds  (cached)", flush=True)
                continue
            print(f"  {sc:5s} {evt:12s} rebuilding -- missing {', '.join(stale)}", flush=True)
        todo.append((p, dst, evt, sc))

    total = 0
    if a.workers <= 1:
        for p, dst, evt, sc in todo:
            n = convert(p, dst, evt)
            total += n
            print(f"  {sc:5s} {evt:12s} {n:7d} builds", flush=True)
    else:
        with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(convert, p, dst, evt): (sc, evt) for p, dst, evt, sc in todo}
            for fut in cf.as_completed(futs):
                sc, evt = futs[fut]
                n = fut.result()
                total += n
                print(f"  {sc:5s} {evt:12s} {n:7d} builds", flush=True)
    print(f"\n{total} builds written -> {a.out}")


if __name__ == "__main__":
    main()
