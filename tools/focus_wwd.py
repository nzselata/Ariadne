"""What is each focus card's win-when-drawn in a focus-vs-field replay (tools/limited_decklist.py focus mode)?

Builds on: card_play_rates.wwd_rows (the limited loop's estimator, the one the published wwd comes from) and
limited_decklist's focus mode (focus.tsv, decks/). Searched: matchup_wwd (corpus tables via drawn_sets, drops uncastable
draws, which the loop's wwd does not; no SE), wwd_bootstrap_se (splits drawn names on commas, reads the p5r layout only).

Reads the replay's draw log (-Daz.drawlog) and its decks and scores every focus card as the loop does: won minus the
deck's leave-one-out win rate, over the games the card was drawn in; per focus card over all its focus decks, and over
the natural and the swapped-in decks apart. The SE resamples GAMES (a game's two rows share its outcome) and re-runs
the same estimator. A partial log is read as it stands: each line is one finished row.

    .venv/Scripts/python.exe -m tools.focus_wwd --dir data/az/limited/wwd3_fixed [--boots 200]
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import drawn_names   # noqa: E402


def dck_names(p: Path) -> set[str]:
    """The card names of a .dck's main deck (a `|SET` suffix dropped)."""
    out, main = set(), False
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("["):
            main = s.lower() == "[main]"
            continue
        m = re.match(r"^(\d+)\s+(.+)$", s)
        if main and m:
            out.add(m.group(2).split("|")[0].strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="the focus decklist's directory (focus.tsv, decks/)")
    ap.add_argument("--draw-log", type=Path, default=None, help="default <dir>/draw_log.tsv")
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-games", type=Path, default=None,
                    help="a file of game ids (one per line): their rows are dropped for the focus decks of --drop-for, "
                         "whose play those games do not measure (played before a fix to how the card is searched)")
    ap.add_argument("--drop-for", action="append", default=[], help="a focus card --drop-games applies to (repeatable)")
    ap.add_argument("--half", type=int, choices=(0, 1), default=None,
                    help="score only the games whose id has this parity: two halves of the same round, whose drifts a "
                         "split-half check correlates (the pairings are shuffled before they are numbered)")
    ap.add_argument("--out", type=Path, default=None,
                    help="card<TAB>drawn<TAB>wwd<TAB>se over all of each card's focus decks: reset_cards --measured")
    a = ap.parse_args()
    log = a.draw_log or a.dir / "draw_log.tsv"

    focus = defaultdict(dict)                        # card -> deck stem -> kind
    with (a.dir / "focus.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            focus[r["card"]][r["deck"]] = r["kind"]
    decks = {p.stem: dck_names(p) for p in (a.dir / "decks").glob("*.dck")}
    drop_games = set()
    if a.drop_games is not None:
        drop_games = {s.strip() for s in a.drop_games.read_text(encoding="utf-8").split() if s.strip()}
    unknown = set(a.drop_for) - set(focus)
    if unknown:
        raise SystemExit("--drop-for names no focus card: %s" % sorted(unknown))
    drop_decks = {d for c in a.drop_for for d in focus[c]}

    games = defaultdict(list)                        # game -> [(deck, won, drawn)]
    with log.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                won = int(r["won"])
            except (KeyError, ValueError):
                continue
            if r["game"] in drop_games and r["deck"] in drop_decks:
                continue
            if a.half is not None and int(r["game"]) % 2 != a.half:
                continue
            games[r["game"]].append((r["deck"], won, r.get("drawn", "")))
    keys = sorted(games)
    print("%s: %d games, %d rows" % (log, len(keys), sum(len(games[g]) for g in keys)), flush=True)

    cuts = []
    for card in sorted(focus):
        stems = focus[card]
        cuts.append((card, "all focus decks", set(stems)))
        for kind in ("natural", "swap"):
            s = {d for d, k in stems.items() if k == kind}
            if s:
                cuts.append((card, kind, s))

    # *** PARSED ONCE, SCORED AS ARRAYS. *** card_play_rates.wwd_rows' estimator exactly: a row's delta is won minus
    # its deck's leave-one-out win rate over the (resampled) games, a deck with fewer than two rows scores nothing,
    # and a card counts once per row it was drawn in (drawn_names). Every cut keeps all of each of its decks' rows, so
    # a deck's baseline is the same in every cut: each card and cut is a sum over (deck, card) totals. A bootstrap
    # sample is a count per game; its rows carry that count as a weight, which is the duplicated rows' arithmetic.
    card_ix = {c: i for i, c in enumerate(sorted(focus))}
    deck_ix = {}
    r_game, r_deck, r_won = [], [], []
    p_row, p_card = [], []                           # (row, focus card) per focus card drawn in that row
    for gi, g in enumerate(keys):
        for deck, won, drawn in games[g]:
            d = deck_ix.setdefault(deck, len(deck_ix))
            row = len(r_game)
            r_game.append(gi)
            r_deck.append(d)
            r_won.append(won)
            if deck in decks and drawn:
                names, _ = drawn_names(drawn, decks[deck])
                for nm in names:
                    if nm in card_ix:
                        p_row.append(row)
                        p_card.append(card_ix[nm])
    r_game = np.asarray(r_game, dtype=np.int64)
    r_deck = np.asarray(r_deck, dtype=np.int64)
    r_won = np.asarray(r_won, dtype=float)
    p_row = np.asarray(p_row, dtype=np.int64)
    p_card = np.asarray(p_card, dtype=np.int64)
    n_deck, n_card = len(deck_ix), len(card_ix)
    p_key = r_deck[p_row] * n_card + p_card
    cut_decks = [np.asarray([deck_ix[x] for x in s if x in deck_ix], dtype=np.int64) for _, _, s in cuts]
    cut_card = [card_ix[c] for c, _, _ in cuts]

    def score(gw):
        """Per cut: (games drawn, wwd), or None where the card was never drawn, under game weights gw."""
        w = gw[r_game].astype(float)
        dn = np.bincount(r_deck, weights=w, minlength=n_deck)
        dw = np.bincount(r_deck, weights=w * r_won, minlength=n_deck)
        n = dn[r_deck]
        ok = (n >= 2) & (w > 0)
        base = np.where(ok, (dw[r_deck] - r_won) / np.where(ok, n - 1, 1.0), 0.0)
        delta = r_won - base
        wk = (w * ok)[p_row]
        cnt = np.bincount(p_key, weights=wk, minlength=n_deck * n_card).reshape(n_deck, n_card)
        tot = np.bincount(p_key, weights=wk * delta[p_row], minlength=n_deck * n_card).reshape(n_deck, n_card)
        out = []
        for ds, c in zip(cut_decks, cut_card):
            k = cnt[ds, c].sum()
            out.append((int(round(k)), tot[ds, c].sum() / k) if k else None)
        return out

    point = score(np.ones(len(keys), dtype=np.int64))
    rng = np.random.default_rng(a.seed)
    boot = defaultdict(list)
    for _ in range(a.boots):
        pick = rng.integers(0, len(keys), len(keys))
        for i, v in enumerate(score(np.bincount(pick, minlength=len(keys)))):
            if v is not None:
                boot[i].append(v[1])
    print("card\tdecks\tfocus decks\tgames drawn\twwd\tse", flush=True)
    fo = a.out.open("w", encoding="utf-8") if a.out else None
    if fo:
        fo.write("card\tdrawn\twwd\tse\n")
    for i, (c, label, s) in enumerate(cuts):
        v = point[i]
        se = float(np.std(boot[i], ddof=1)) if len(boot[i]) > 1 else float("nan")
        print("%s\t%s\t%d\t%d\t%+.4f\t%.4f" % (c, label, len(s), v[0] if v else 0, v[1] if v else float("nan"), se),
              flush=True)
        if fo and label == "all focus decks" and v:
            fo.write("%s\t%d\t%.6f\t%.6f\n" % (c, v[0], v[1], se))
            fo.flush()
    if fo:
        fo.close()


if __name__ == "__main__":
    main()
