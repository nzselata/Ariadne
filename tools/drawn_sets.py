"""Which of its own cards did each seat draw in each game? Per (corpus, game, seat): every card name that was ever in
that seat's own hand at one of its recorded decisions (the opening hand included) and the game turn it was first there,
with its deck, the opponent's deck,
the result, the game's length and whether the seat was on the play -- the rows win-when-drawn is measured on.

*** EVERY DRAW CARRIES WHETHER ITS DECK COULD CAST IT (drawn_castable). *** A spell its deck's lands can never cast
(a colour no land makes, a land type the deck lacks: tools/mana_solver.castable) sat in hand dead: that game is not
evidence about the card, and every reader of these tables (tools/matchup_wwd, tools/postboard_wwd) drops such draws
and refuses a table without the column. Old tables get it with --annotate.

Read from the corpus itself (zone 0 of every row is the deciding seat's hand), so any self-play corpus serves, with no
draw log needed. A card drawn and gone before its seat's next recorded decision is missed; a card put into the hand
from elsewhere (returned, tutored) counts as drawn. On the play: the seat whose first recorded decision on turn 1 was
on its own turn (or on turn 2 was not).

    .venv\\Scripts\\python.exe -m tools.drawn_sets --corpora "data/az/c_pool50_c*" --out data/az/drawn_pool50.npz

*** EVERY COPY, FROM THE DRAW LOG (--draw-logs). *** A hand seen at decisions names a card once however many copies it
holds, so the corpus reading cannot say when a SECOND copy arrived. The draw log (-Daz.drawlog) records every draw with
its turn; --draw-logs reads it (each directory's draw_log.tsv, with its games.tsv for the decks and the game lengths)
into the same table plus a drawn_copy column: one entry per copy drawn, the k-th copy of a card in that seat's game
carrying k (1 for the first), up to --max-copy and never past the copies the deck holds (a card put back into the
library and drawn again is the same copy, not another: it is left out). Card names
are lowercased, as the corpus tables have them. Games with no winner are absent from the draw log, so every row is
finished. on_play is unknown there (-1); no reader of the per-copy table uses it.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAX_CARDS = 20                       # slots per zone; zone 0 = the deciding seat's hand


def card_names(d: Path) -> dict[int, str]:
    out = {}
    for line in (d / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) >= 3 and f[2]:
            out[int(f[0])] = f[2]
    return out


class Castability:
    """Whether a card can be cast from a deck's own lands, per (deck file, card), cached: the deck's MAIN (game 1)."""

    def __init__(self, land_facts: Path):
        from tools.mana_solver import castable, load_catalog, read_dck, read_facts
        self.castable, self.read_dck = castable, read_dck
        self.facts, self.catalog = read_facts(land_facts), load_catalog()
        self.lands: dict[str, dict] = {}
        self.memo: dict[tuple, bool] = {}

    def __call__(self, deck: Path, card: str) -> bool:
        k = (str(deck), card)
        if k not in self.memo:
            if str(deck) not in self.lands:
                self.lands[str(deck)] = {n: q for n, q in self.read_dck(deck).items() if n in self.facts}
            nm = card.lower()
            self.memo[k] = nm in self.facts or self.castable(self.catalog.get(nm, ""), self.lands[str(deck)], self.facts)
        return self.memo[k]


def deck_paths(roots: list[Path]) -> dict[str, Path]:
    """stem -> .dck, the first root (and within it the first place) that has it."""
    out: dict[str, Path] = {}
    for r in roots:
        for pat in ("g[0-9][0-9][0-9]/decks75/*.dck", "league/*.dck", "seed/decks/*.dck"):
            for p in sorted(r.glob(pat)):
                out.setdefault(p.stem, p)
    return out


def annotate(paths: list[Path], deck_roots: list[Path], land_facts: Path) -> None:
    """Add drawn_castable to tables written before it existed: each row's deck resolved by stem among deck_roots (as
    deck_paths resolves them). A table that has the column is left alone; a deck that resolves nowhere is an
    error, never a guess."""
    paths_by_stem = deck_paths(deck_roots)
    cast = Castability(land_facts)
    for p in paths:
        z = dict(np.load(p, allow_pickle=True))
        if "drawn_castable" in z:
            print(f"{p}: already annotated", flush=True)
            continue
        voc = [str(v) for v in z["vocab"]]
        ptr, card, my = z["drawn_ptr"], z["drawn_card"], z["my_deck"]
        out = np.ones(len(card), bool)
        missing = sorted({str(d) for d in my if str(d) not in paths_by_stem})
        if missing:
            raise SystemExit(f"{p}: {len(missing)} decks resolve under no --deck-roots, e.g. {missing[:5]}")
        for i in range(len(my)):
            dp = paths_by_stem[str(my[i])]
            for j in range(ptr[i], ptr[i + 1]):
                out[j] = cast(dp, voc[card[j]])
        z["drawn_castable"] = out
        tmp = p.with_name(p.stem + ".annotating.npz")
        np.savez(tmp, **z)
        tmp.replace(p)
        print(f"{p}: {int((~out).sum())} of {len(out)} draws uncastable", flush=True)


def from_draw_logs(dirs: list[Path], out: Path, land_facts: Path, max_copy: int, game1_only: bool) -> None:
    """The drawn table from draw logs, every copy its own entry (drawn_copy); see the module docstring."""
    from tools.mana_solver import read_dck
    cast = Castability(land_facts)
    held: dict[str, dict] = {}
    vocab: dict[str, int] = {}
    cols = {k: [] for k in ("chunk", "game", "seat", "my_deck", "opp_deck", "won", "turns", "on_play", "n_drawn")}
    cards, turns, copies, casts = [], [], [], []
    for ci, d in enumerate(dirs):
        t0 = time.time()
        meta = {}
        for r in csv.DictReader(open(d / "games.tsv", encoding="utf-8"), delimiter="	"):
            lab = r["label"].split("selfplay-", 1)[-1]
            if game1_only and "-g" in lab:
                continue
            dp = [Path(x) for x in r["decks"].split(";")]
            meta[lab] = (dp, int(r["turns"]))
        kept = 0
        for r in csv.DictReader(open(d / "draw_log.tsv", encoding="utf-8"), delimiter="	"):
            if r["game"] not in meta or r["won"] not in ("0", "1"):
                continue
            dp, tn = meta[r["game"]]
            s = int(r["seat"])
            if dp[s].stem != r["deck"]:
                raise SystemExit(f"{d}: game {r['game']} seat {s} is {r['deck']} in the draw log, {dp[s].stem} in games.tsv")
            seen: dict[str, int] = {}
            if str(dp[s]) not in held:
                held[str(dp[s])] = read_dck(dp[s])
            qty = held[str(dp[s])]
            ids, ts, ks, cs = [], [], [], []
            ev = []
            for x in (r["drawn_t"].split("|") if r["drawn_t"] else []):
                nm, _, t = x.rpartition("@")
                ev.append((int(t), nm.lower()))
            for t, nm in sorted(ev, key=lambda e: e[0]):      # stable: same-turn draws keep the log's order
                k = seen[nm] = seen.get(nm, 0) + 1
                if k > min(max_copy, qty.get(nm, 1)):
                    continue
                ids.append(vocab.setdefault(nm, len(vocab)))
                ts.append(t)
                ks.append(k)
                cs.append(cast(dp[s], nm))
            cols["chunk"].append(ci)
            cols["game"].append(int(r["game"]) if r["game"].isdigit() else -1)
            cols["seat"].append(s)
            cols["my_deck"].append(dp[s].stem)
            cols["opp_deck"].append(dp[1 - s].stem)
            cols["won"].append(int(r["won"]))
            cols["turns"].append(tn)
            cols["on_play"].append(-1)
            cols["n_drawn"].append(len(ids))
            cards.append(np.array(ids, np.int32))
            turns.append(np.array(ts, np.int16))
            copies.append(np.array(ks, np.int8))
            casts.append(np.array(cs, bool))
            kept += 1
        print(f"{d}: {kept:,} (game, seat) rows, {time.time() - t0:.0f}s", flush=True)
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in cards])]).astype(np.int64)
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)
    tmp = out.with_name(out.stem + ".writing.npz")
    np.savez(tmp, **{k: np.array(v) for k, v in cols.items()}, drawn_ptr=ptr, drawn_card=cat(cards, np.int32),
             drawn_turn=cat(turns, np.int16), drawn_copy=cat(copies, np.int8), drawn_castable=cat(casts, bool),
             vocab=np.array(sorted(vocab, key=vocab.get)), chunks=np.array([str(d) for d in dirs]))
    tmp.replace(out)
    print(f"wrote {out}: {len(cols['game']):,} rows, {int(ptr[-1]):,} draws (copies 1..{max_copy}), "
          f"vocabulary {len(vocab)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--land-facts", type=Path, required=True,
                    help="the format's land facts (tools/mana_solver.py facts): which draws their deck could cast")
    ap.add_argument("--annotate", type=Path, nargs="+", default=None,
                    help="add drawn_castable to these existing tables instead of writing one (decks by --deck-roots)")
    ap.add_argument("--deck-roots", type=Path, nargs="*", default=[],
                    help="with --annotate: work dirs whose decklists the tables' decks are (deck_paths roots)")
    ap.add_argument("--game1-only", action="store_true",
                    help="only each match's game 1 (a best-of-3 corpus: games 2 and 3 are played with boards, and their "
                         "replays with sampled ones; games.tsv labels them -g2, -g2b, -g3)")
    ap.add_argument("--draw-logs", type=Path, nargs="+", default=None,
                    help="build the table from these directories' draw_log.tsv and games.tsv, every copy its own entry")
    ap.add_argument("--max-copy", type=int, default=4, help="with --draw-logs: the highest copy recorded")
    a = ap.parse_args()
    if a.draw_logs:
        if a.out is None:
            raise SystemExit("--draw-logs needs --out")
        return from_draw_logs(a.draw_logs, a.out, a.land_facts, a.max_copy, a.game1_only)
    if a.annotate:
        return annotate(a.annotate, a.deck_roots, a.land_facts)
    if not a.corpora or a.out is None:
        raise SystemExit("--corpora and --out are required (or --annotate)")
    cast = Castability(a.land_facts)
    drawn_cast = []
    dirs = sorted({p for g in a.corpora for p in glob.glob(g)})
    vocab: dict[str, int] = {}
    cols = {k: [] for k in ("chunk", "game", "seat", "my_deck", "opp_deck", "won", "turns", "on_play", "n_drawn")}
    drawn_cards = []
    drawn_turns = []
    for ci, d in enumerate(map(Path, dirs)):
        t0 = time.time()
        game = np.load(d / "game.npy")
        seat = np.load(d / "seat.npy").astype(np.int64)
        turn = np.load(d / "turn.npy")
        nnz = np.load(d / "zone_nnz.npy").astype(np.int64)
        card = np.load(d / "zone_card.npy").astype(np.int64)
        slot = np.load(d / "zone_slot.npy")
        n = len(game)
        row = np.repeat(np.arange(n), nnz)
        hand = (slot < MAX_CARDS) & (card > 0)
        key = game.astype(np.int64) * 2 + seat                  # (game, seat)
        k_e, c_e, t_e = key[row[hand]], card[hand], turn[row[hand]]
        names = card_names(d)
        C = int(card.max()) + 1
        pair_all = k_e * C + c_e
        pairs, inv = np.unique(pair_all, return_inverse=True)
        first_t = np.full(len(pairs), np.iinfo(np.int32).max, np.int64)
        np.minimum.at(first_t, inv, t_e)                        # the game turn the card was first in hand
        pk, pc = pairs // C, pairs % C
        # on the play: the first decision on turn 1 or 2, read against is_my_turn
        fmt = json.loads((d / "format.json").read_text())
        imt = fmt["scalars"].index("is_my_turn")
        snn = np.load(d / "scalars_nnz.npy").astype(np.int64)
        sid = np.load(d / "scalars_idx.npy")
        sval = np.load(d / "scalars_val.npy")
        srow = np.repeat(np.arange(n), snn)
        mine = np.zeros(n, bool)
        sel = sid == imt
        mine[srow[sel]] = sval[sel] > 0.5
        early = np.flatnonzero((turn == 1) | (turn == 2))
        _, first_i = np.unique(key[early], return_index=True)
        fr = early[first_i]
        on_play = {int(key[r]): bool((turn[r] == 1) == mine[r]) for r in fr}
        # games: decks by seat, winner, turns
        meta = {}
        for r in csv.DictReader(open(d / "games.tsv", encoding="utf-8"), delimiter="\t"):
            if r.get("corpus_game") and not (a.game1_only and "-g" in r["label"].split("selfplay-", 1)[-1]):
                dp = [Path(x) for x in r["decks"].split(";")]
                meta[int(r["corpus_game"])] = ([x.stem for x in dp], int(r["winner"]), int(r["turns"]), dp)
        keys = np.unique(key)
        starts = np.searchsorted(pk, keys, side="left")
        ends = np.searchsorted(pk, keys, side="right")
        kept = 0
        for kk, s0, s1 in zip(keys.tolist(), starts.tolist(), ends.tolist()):
            g, s = kk // 2, kk % 2
            if g not in meta or kk not in on_play:
                continue
            dk, w, tn, dp = meta[g]
            keep_c = [i for i, c in enumerate(pc[s0:s1].tolist()) if c in names]
            ids = [vocab.setdefault(names[int(pc[s0 + i])], len(vocab)) for i in keep_c]
            drawn_cast.append(np.array([cast(dp[s], names[int(pc[s0 + i])]) for i in keep_c], bool))
            drawn_turns.append(np.array([first_t[s0 + i] for i in keep_c], np.int16))
            cols["chunk"].append(ci)
            cols["game"].append(g)
            cols["seat"].append(s)
            cols["my_deck"].append(dk[s])
            cols["opp_deck"].append(dk[1 - s])
            cols["won"].append(-1 if w not in (0, 1) else int(w == s))
            cols["turns"].append(tn)
            cols["on_play"].append(int(on_play[kk]))
            cols["n_drawn"].append(len(ids))
            drawn_cards.append(np.array(ids, np.int32))
            kept += 1
        print(f"{d.name}: {kept:,} (game, seat) rows, {len(pairs):,} drawn cards, {time.time() - t0:.0f}s", flush=True)
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in drawn_cards])]).astype(np.int64)
    inv = sorted(vocab, key=vocab.get)
    np.savez(a.out, **{k: np.array(v) for k, v in cols.items()}, drawn_ptr=ptr,
             drawn_card=np.concatenate(drawn_cards) if drawn_cards else np.zeros(0, np.int32),
             drawn_turn=np.concatenate(drawn_turns) if drawn_turns else np.zeros(0, np.int16),
             drawn_castable=np.concatenate(drawn_cast) if drawn_cast else np.zeros(0, bool),
             vocab=np.array(inv), chunks=np.array([str(d) for d in dirs]))
    print(f"wrote {a.out}: {len(cols['game']):,} rows, vocabulary {len(inv)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
