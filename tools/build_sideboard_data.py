"""Sideboard transitions from Traditional Draft: (pool, game-1 deck, opp_colors) -> game-2 deck.

*** TRADITIONAL ONLY, BECAUSE PREMIER HAS NO SIDEBOARDING AT ALL. ***
Premier Draft is best-of-one -- game_number is 1 on every row -- so there is no post-board state to
learn from. Traditional runs 1/2/3 and many matches change the deck after game 1, which is the only supervised sideboarding signal in the dataset.

*** WHAT IS LEARNABLE HERE IS THE COLOUR-CONDITIONAL AVERAGE PLAN, NOT A READ OF THE OPPONENT. ***
Opponent DECKS are never recorded anywhere in 17lands -- `opp_rank` is None throughout and
`opp_colors` (almost always populated) is all we get. The human sideboarded knowing the actual decklist; we
see two colours. So the target is necessarily "what do people bring in against WB in this format",
marginalised over the specific decks inside that colour pair. That is the honest ceiling given the
inputs, and it is why real sideboarding needs self-play where both decks are known.

*** prev_won IS THE INPUT, NOT "game 1 result". ***
Boarding happens before game 2 and before game 3, so the decision is conditioned on the PREVIOUS
game's outcome. `won_g1` holds that (g1's result for the ->g2 decision, g2's for ->g3) and
`transition` says which decision it is. P(board) is markedly higher after a loss than after a
win -- an effect that dwarfs opponent colours, and the skill effect FLIPS sign across it
(strong players board even after winning; weak players mostly board only after losing).

*** THE NO-CHANGE CASES ARE TRAINING DATA. ***
Most matches do NOT change the deck. Dropping them would teach the model that sideboarding is
always correct, which is false and expensive -- not boarding is frequently right.

    python -m tools.build_sideboard_data --only FDN
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

csv.field_size_limit(10_000_000)
WUBRG = "WUBRG"


def colour_mask(s: str) -> int:
    return sum(1 << i for i, c in enumerate(WUBRG) if c in (s or ""))


def convert(path: Path, out: Path) -> int:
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
        i_id, i_gn = h.index("draft_id"), h.index("game_number")
        # Some Traditional exports have no `match_number`. Matches are still recoverable: rows are
        # in play order within a draft, so a new match begins wherever game_number resets to 1.
        i_mn = h.index("match_number") if "match_number" in h else None
        i_won, i_oc = h.index("won"), h.index("opp_colors")
        i_bk = h.index("user_game_win_rate_bucket") if "user_game_win_rate_bucket" in h else None
        need = max(i_id, i_mn or 0, i_gn, i_won, i_oc, i_bk or 0,
                   max(i for i, _ in deck_c), max([i for i, _ in sb_c], default=0)) + 1

        def counts(row):
            pool = np.zeros(len(names), np.uint8)
            deck = np.zeros(len(names), np.uint8)
            for j, (i, _) in enumerate(deck_c):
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
            return pool, deck

        # match -> {game_number: (pool, deck, opp_colors, won, bucket)}
        matches: dict[tuple, dict] = {}
        seq: dict[str, int] = {}     # per-draft match counter when match_number is absent
        for row in r:
            if len(row) < need:
                continue
            g = row[i_gn]
            if g not in ("1", "2", "3"):
                continue
            p, d = counts(row)
            bk = float(row[i_bk]) if i_bk is not None and row[i_bk] != "" else np.nan
            if i_mn is not None:
                mkey = row[i_mn]
            else:
                if g == "1":
                    seq[row[i_id]] = seq.get(row[i_id], -1) + 1
                mkey = str(seq.get(row[i_id], 0))
            matches.setdefault((row[i_id], mkey), {})[g] = (
                p, d, colour_mask(row[i_oc]), 1 if row[i_won] == "True" else 0, bk)

    ent, pcnt, g1, g2, elen = [], [], [], [], []
    opp, won, buck, changed = [], [], [], []
    # *** KEEP THE GAME-1 RESULT. *** Boarding correlates with LOSING game 1, and weaker players
    # lose game 1 more often -- so any skill/boarding relationship is confounded unless the game-1
    # outcome can be conditioned on. Without it, "weak players board more" is unfalsifiable.
    won_g1 = []
    trans = []      # which boarding decision this is: 1 = before game 2, 2 = before game 3
    # *** EVERY BOARDING DECISION, NOT JUST THE FIRST. ***
    # Sideboarding happens before game 2 AND before game 3, and the conditioning input is the
    # PREVIOUS game's result -- not game 1's. For the g2->g3 decision the "current" deck is already
    # the boarded one and the player has seen two games. Extracting only g1->g2 both mislabels the
    # input and discards every g2->g3 decision (the matches that reach game 3).
    for (_did, _mn), gm in matches.items():
        for a_g, b_g in (("1", "2"), ("2", "3")):
            if a_g not in gm or b_g not in gm:
                continue
            pa, da, oca, wa, bk = gm[a_g]
            _pb, db, _ocb, wb, _ = gm[b_g]
            nz = np.nonzero(pa)[0]
            if len(nz) == 0:
                continue
            ent.append(nz.astype(np.uint16))
            pcnt.append(pa[nz]); g1.append(da[nz]); g2.append(db[nz])
            elen.append(len(nz))
            opp.append(oca); won.append(wb); buck.append(bk)
            won_g1.append(wa)          # result of the PREVIOUS game (g1 for ->g2, g2 for ->g3)
            trans.append(int(a_g))     # 1 = pre-game-2 decision, 2 = pre-game-3
            changed.append(int(not np.array_equal(da, db)))
    if not elen:
        return 0
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        names=np.asarray(names, dtype=object),
        entries=np.concatenate(ent), pool_cnt=np.concatenate(pcnt),
        g1_cnt=np.concatenate(g1), g2_cnt=np.concatenate(g2),
        entry_len=np.asarray(elen, np.uint16),
        opp_colors=np.asarray(opp, np.uint8), won=np.asarray(won, np.uint8),
        bucket=np.asarray(buck, np.float32), changed=np.asarray(changed, np.uint8),
        won_g1=np.asarray(won_g1, np.uint8), transition=np.asarray(trans, np.uint8),
    )
    tmp.replace(out)
    return len(elen)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-dir", type=Path, default=ROOT / "data/17lands/game_data")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/sideboard")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    total = 0
    for p in sorted(a.game_dir.glob("*.TradDraft.csv.gz")):
        sc = p.name.split(".")[1]
        if a.only and sc not in a.only:
            continue
        dst = a.out / f"{sc}.npz"
        if dst.exists():
            with np.load(dst, allow_pickle=True) as z:
                print(f"  {sc:5s} {len(z['entry_len']):7d} transitions  (cached)", flush=True)
            continue
        n = convert(p, dst)
        total += n
        if n:
            with np.load(dst, allow_pickle=True) as z:
                ch = float(z["changed"].mean())
            print(f"  {sc:5s} {n:7d} transitions   deck changed {100*ch:.1f}%", flush=True)
        else:
            print(f"  {sc:5s} none", flush=True)
    print(f"\n{total} transitions -> {a.out}")


if __name__ == "__main__":
    main()
