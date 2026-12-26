"""How does each card's win-when-drawn in our own games compare with 17lands' GIH WR and IWD for the same set?

Builds on: tools/drawn_sets (the drawn table it reads), card_play_rates.wwd_rows (the relative estimate, the loop's own),
17lands' aggregates from tools/fetch_17lands_cardstats. Nothing else compares our wwd with 17lands' GIH/IWD
(searched: wwd_vs_lsv compares with LSV's grades, pick_agreement with human picks, compare_forge_ranks_to_17lands
Forge's pick order).

Per card of the set, over our games:

  gih      ABSOLUTE win-when-drawn: the win rate of the seats that drew it (17lands' GIH WR)
  gnd      the win rate of the seats whose deck held it and did not draw it (17lands' GND WR)
  iwd      gih - gnd (17lands' IWD)
  rel      RELATIVE win-when-drawn, the loop's own estimator (card_play_rates.wwd_rows): the mean over draws of
           won minus the deck's leave-one-out win rate, so each draw is scored against its own deck's baseline

and beside them 17lands' gih_wr, gnd_wr and iwd for --event. Then the agreement: Pearson and Spearman correlation of each
of ours with each of theirs over the cards both sides measured at least --min-n times, and the cards that disagree most.

Draws only of cards the deck could cast (drawn_castable), as every reader of drawn tables counts them: a card that sat
dead in hand for want of its colour says nothing about the card. A drawn game (no winner) is left out: 17lands has none.
The TSV is written header first, one card per line, flushed per line.

    .venv/Scripts/python.exe -m tools.wwd_vs_17lands --drawn data/az/fdncol/drawn_k00.npz --set FDN \\
        --out data/az/fdncol/wwd_vs_17lands_k00.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import wwd_rows   # noqa: E402  the loop's relative estimator, not a second copy
from tools.mana_solver import read_dck        # noqa: E402


def their_stats(path: Path, code: str, event: str) -> dict[str, dict]:
    """17lands' aggregates for one set and event type, by lower-case card name."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("expansion") == code and r.get("event_type") == event:
            out[str(r["card"]).lower()] = r
    return out


def ours(drawn: Path) -> tuple[dict[str, dict], dict]:
    """Per card: games drawn and won (castable draws), games held and not drawn and won, and the relative estimate."""
    z = np.load(drawn, allow_pickle=False)
    vocab = [str(v) for v in z["vocab"]]
    ptr, card, cast = z["drawn_ptr"], z["drawn_card"], z["drawn_castable"]
    won, decks = z["won"], z["my_deck"]
    # a row names its deck by stem; the corpora's own games.tsv give the paths (drawn_sets records the corpora)
    path_of: dict[str, Path] = {}
    for ch in z["chunks"]:
        with open(Path(str(ch)) / "games.tsv", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="	"):
                for x in (r.get("decks") or "").split(";"):
                    if x:
                        path_of.setdefault(Path(x).stem, Path(x))
    held_of: dict[str, set[str]] = {}
    acc: dict[str, dict] = {}
    rows = []
    skipped = {"no_winner": 0, "uncastable_draws": int((~cast).sum())}
    for i in range(len(won)):
        if won[i] not in (0, 1):
            skipped["no_winner"] += 1
            continue
        d = str(decks[i])
        if d not in held_of:
            if d not in path_of:
                raise SystemExit(f"deck {d}: in no games.tsv of {list(z['chunks'])}")
            held_of[d] = set(read_dck(path_of[d]))
        held = held_of[d]
        got = {vocab[card[k]] for k in range(ptr[i], ptr[i + 1]) if cast[k]}
        w = int(won[i])
        for n in held:
            e = acc.setdefault(n, {"d": 0, "dw": 0, "nd": 0, "ndw": 0})
            if n in got:
                e["d"] += 1
                e["dw"] += w
            else:
                e["nd"] += 1
                e["ndw"] += w
        rows.append((d, w, "|".join(sorted(got)) + "|"))
    rel, no_deck, unresolved = wwd_rows(rows, held_of)
    for n, (k, s) in rel.items():
        acc.setdefault(n, {"d": 0, "dw": 0, "nd": 0, "ndw": 0})["rel"] = s / k if k else float("nan")
    skipped.update({"rows": len(rows), "no_deck": no_deck, "unresolved": len(unresolved)})
    return acc, skipped


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drawn", type=Path, required=True, help="tools/drawn_sets output for our games")
    ap.add_argument("--set", required=True, help="the set code in 17lands' aggregates (FDN)")
    ap.add_argument("--stats", type=Path, default=ROOT / "data/17lands/card_stats_api.jsonl")
    ap.add_argument("--event", default="PremierDraft", help="17lands event type")
    ap.add_argument("--min-n", type=int, default=200, help="draws a card needs on our side to enter the correlations")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worst", type=int, default=15, help="disagreements listed each way")
    a = ap.parse_args()
    print(f"wwd_vs_17lands: drawn {a.drawn}, set {a.set}, 17lands {a.event} from {a.stats}, min n {a.min_n}, "
          f"out {a.out}", flush=True)
    theirs = their_stats(a.stats, a.set, a.event)
    if not theirs:
        raise SystemExit(f"no 17lands rows for {a.set} {a.event} in {a.stats}")
    acc, skipped = ours(a.drawn)
    print(f"our rows: {skipped}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    joined = []
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("card\tn_drawn\tgih\tn_not_drawn\tgnd\tiwd\trel\tl17_gih\tl17_gnd\tl17_iwd\tl17_n_gih\n")
        f.flush()
        for n in sorted(theirs):
            e = acc.get(n)
            t = theirs[n]
            if e is None or e["d"] == 0:
                f.write(f"{n}\t0\t\t\t\t\t\t{t.get('gih_wr')}\t{t.get('gnd_wr')}\t{t.get('iwd')}\t{t.get('n_gih')}\n")
                f.flush()
                continue
            gih = e["dw"] / e["d"]
            gnd = e["ndw"] / e["nd"] if e["nd"] else float("nan")
            iwd = gih - gnd
            rel = e.get("rel", float("nan"))
            f.write(f"{n}\t{e['d']}\t{gih:.4f}\t{e['nd']}\t{gnd:.4f}\t{iwd:.4f}\t{rel:.4f}\t{t.get('gih_wr')}\t"
                    f"{t.get('gnd_wr')}\t{t.get('iwd')}\t{t.get('n_gih')}\n")
            f.flush()
            if (e["d"] >= a.min_n and t.get("gih_wr") is not None and t.get("iwd") is not None
                    and np.isfinite([gnd, rel]).all()):
                joined.append((n, e["d"], gih, iwd, rel, float(t["gih_wr"]), float(t["iwd"])))
    held = sum(1 for n in theirs if n in acc and acc[n]["d"] > 0)
    print(f"{len(theirs)} cards in 17lands' {a.set}; {held} drawn in our games; {len(joined)} with >= {a.min_n} draws",
          flush=True)
    if len(joined) < 3:
        print("too few cards to correlate", flush=True)
        return
    m = np.array([j[1:] for j in joined], dtype=float)
    cols = {"gih": 1, "iwd": 2, "rel": 3}
    print("correlation over shared cards (Pearson / Spearman):", flush=True)
    for ours_name, ci in cols.items():
        for theirs_name, ti in (("17lands gih", 4), ("17lands iwd", 5)):
            x, y = m[:, ci], m[:, ti]
            ok = np.isfinite(x) & np.isfinite(y)
            print(f"  our {ours_name:3s} vs {theirs_name}: {np.corrcoef(x[ok], y[ok])[0, 1]:+.3f} / "
                  f"{spearman(x[ok], y[ok]):+.3f}  (n {int(ok.sum())})", flush=True)
    # disagreements on the rank scale: our relative estimate against their IWD, both as ranks
    rel_rank = np.argsort(np.argsort(m[:, 3])) / (len(m) - 1)
    iwd_rank = np.argsort(np.argsort(m[:, 5])) / (len(m) - 1)
    gap = rel_rank - iwd_rank
    order = np.argsort(gap)
    print("we rate LOWER than 17lands (rank of our rel vs rank of their iwd, 0..1):", flush=True)
    for k in order[:a.worst]:
        print(f"  {joined[k][0]:32s} ours {rel_rank[k]:.2f} (rel {m[k, 3]:+.3f}, n {int(m[k, 0])})  theirs "
              f"{iwd_rank[k]:.2f} (iwd {m[k, 5]:+.3f})", flush=True)
    print("we rate HIGHER than 17lands:", flush=True)
    for k in order[::-1][:a.worst]:
        print(f"  {joined[k][0]:32s} ours {rel_rank[k]:.2f} (rel {m[k, 3]:+.3f}, n {int(m[k, 0])})  theirs "
              f"{iwd_rank[k]:.2f} (iwd {m[k, 5]:+.3f})", flush=True)


if __name__ == "__main__":
    main()
