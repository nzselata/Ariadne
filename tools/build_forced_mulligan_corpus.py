"""Turn the forced-mulligan log into a mulligan corpus `mtg_az.mulligan_data.load_corpus` can read.

Emits `<SET>.Forge.npz` + `<SET>.Forge.pool.json` -- the same layout the 17lands and Forge corpora
use -- so this data trains with **tools/train_mulligan_v2.py** rather than a bespoke trainer.

*** THAT REUSE IS THE POINT. *** train_mulligan_v2 already carries the format encoder, the deck as
an explicit input, `--land-reweight` with its `--land-pivot 2.9`, and SET-level holdout;
its docstring records the exact failure a hand-rolled trainer walks into -- extreme-land hands are
too rare for the head to resist shrinking them toward the mean, and a shrunk low win rate clears
V(1) and flips the serving decision to keep. A scorer written from scratch here reproduced that
failure precisely (mulliganing far too many sevens, monotone in lands) before anyone read that file.

Tagged by SET because load_corpus derives `set_id` from the filename tag, and that is what feeds
`encode_format`.

*** EVERY ROW IS VALID, WHICH THE OPENERS CORPUS CAN NEVER BE. *** There, only KEPT hands can be
labelled -- a hand the policy threw carries the result of the game that FOLLOWED the mulligan. Here
the keep was FORCED, so `won` is the outcome of keeping THIS hand at THIS size, for hands the policy
would have thrown as much as for the ones it liked. `valid` and `forge_keep` are 1 throughout, and
`--land-reweight`'s censoring rationale does not apply to this corpus (it matches the hypergeometric
at seven cards, tails intact) even though its SHRINKAGE rationale still does.

`opp_mulligans` is carried (7 - opp_n; 255 = not captured). A six that beat a four is not evidence
that sixes are good, and with depth forced independently per seat the opponent's depth varies by
construction rather than averaging out.

    .venv\\Scripts\\python.exe tools/build_forced_mulligan_corpus.py \\
        --log data/az/forcedmull/fm_part1.tsv data/az/forcedmull/fm.tsv \\
        --out data/az/forcedmull/corpus
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.train_draft import universe_card_names   # noqa: E402
from tools.forge_paths import editions_dir                  # noqa: E402

DECK_SLOTS = 64
EDITION = {"M10": "Magic 2010.txt", "M11": "Magic 2011.txt", "M12": "Magic 2012.txt",
           "M13": "Magic 2013.txt", "M14": "Magic 2014.txt", "M15": "Magic 2015.txt"}
BASICS = ["Plains", "Island", "Swamp", "Mountain", "Forest"]


def deck_index(dirs: list[Path]) -> dict[str, list[str]]:
    """deck stem -> its card names, from the .dck files the pilot was handed."""
    out: dict[str, list[str]] = {}
    for d in dirs:
        for f in list(d.rglob("*.dck")) + list(d.rglob("*.deck.txt")):
            stem = f.name.split(".")[0]
            if stem in out:
                continue
            cards: list[str] = []
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("[") or ln.startswith("#"):
                    continue
                n, _, nm = ln.partition(" ")
                if n.isdigit() and nm:
                    cards += [nm.split("|")[0].strip()] * int(n)
            if cards:
                out[stem] = cards
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, nargs="+", required=True)
    ap.add_argument("--decks", type=Path, nargs="+", default=[ROOT / "data" / "az" / "limited"])
    ap.add_argument("--out", type=Path, required=True)
    # *** THE EVENT TAG IS A CONDITIONING INPUT, NOT A LABEL. *** mulligan_data.load_corpus
    # sets is_bo3 = (event in ("TradDraft", "Forge")), and these ARE Forge games -- Forge
    # shuffles hypergeometrically, while is_bo3 = 0 means Arena Bo1 hand smoothing. A tag of
    # "Forced" silently marked every row as smoothed. Do not invent a tag here.
    ap.add_argument("--event", default="Forge", choices=["Forge", "TradDraft"])
    a = ap.parse_args()

    decks = deck_index([Path(d) for d in a.decks])
    pools = {c: set(universe_card_names(editions_dir() / fn)) | set(BASICS)
             for c, fn in EDITION.items()}
    print(f"deck index: {len(decks)} decks", flush=True)

    rows, skip = [], Counter()
    game_no = 0
    for lg in a.log:
        lines = [l for l in lg.read_text(encoding="utf-8", errors="replace").splitlines() if l]
        body = lines[1:] if lines and lines[0].startswith("won") else lines
        # *** TWO CONSECUTIVE LINES ARE ONE GAME'S TWO SEATS. *** Their labels sum to 1, so a split
        # that separates them puts the answer in the test set. Keep games whole: a row that fails a
        # guard takes its partner with it rather than leaving an orphan.
        for gi in range(0, len(body) - 1, 2):
            pair = []
            for si in (0, 1):
                p = body[gi + si].split("\t")
                if len(p) != 7:
                    skip["malformed"] += 1
                    break
                won, on_play, n, opp_n, dk, _odk, hand = p
                hn = [x for x in hand.split("|") if x]
                # A kept hand at size n has exactly n cards. A hard guard because it caught a real
                # defect: the hand was first joined with "," and card names contain commas ("Odric,
                # Master Tactician"), so some rows parsed one card too long.
                if len(hn) != int(n) or not 4 <= int(n) <= 7:
                    skip[f"hand {len(hn)} vs n {n}"] += 1
                    break
                cards = decks.get(dk)
                if cards is None:
                    skip["deck not found"] += 1
                    break
                cs = set(cards) | set(hn)
                fits = [c for c in sorted(pools) if cs <= pools[c]]
                if len(fits) != 1:
                    skip["set ambiguous" if fits else "set unmatched"] += 1
                    break
                pair.append({"set": fits[0], "won": int(won), "on_play": int(on_play),
                             "n": int(n), "opp_n": int(opp_n), "deck": tuple(cards),
                             "hand": hn, "seat": si})
            if len(pair) == 2:
                for r in pair:
                    r["game"] = game_no
                game_no += 1
                rows += pair
            else:
                skip["partner dropped"] += len(pair)

    print(f"parsed {len(rows)} rows in {game_no} games; skipped {dict(skip)}", flush=True)
    if not rows:
        raise SystemExit("no usable rows")

    a.out.mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)

    for code, rs in sorted(by.items()):
        pool = sorted({n for r in rs for n in set(r["deck"]) | set(r["hand"])})
        lid = {n: i for i, n in enumerate(pool)}
        dkey, drows = {}, []
        for r in rs:
            if r["deck"] not in dkey:
                dkey[r["deck"]] = len(drows)
                row = np.full(DECK_SLOTS, -1, dtype=np.int32)
                ids = [lid[n] for n in r["deck"]][:DECK_SLOTS]
                row[:len(ids)] = ids
                drows.append(row)
        hand = np.full((len(rs), 7), -1, dtype=np.int32)
        for i, r in enumerate(rs):
            ids = [lid[n] for n in r["hand"]][:7]
            hand[i, :len(ids)] = ids
        np.savez_compressed(
            a.out / f"{code}.{a.event}.npz",
            hand=hand, deck_cards=np.stack(drows),
            deck_ref=np.array([dkey[r["deck"]] for r in rs], dtype=np.int32),
            deck_size=np.array([int((d >= 0).sum()) for d in drows], dtype=np.int16),
            on_play=np.array([r["on_play"] for r in rs], dtype=np.uint8),
            num_mulligans=np.array([7 - r["n"] for r in rs], dtype=np.uint8),
            # The hand is already POST-bottom (ForcedMulligan captures it at the tuck).
            n_to_bottom=np.zeros(len(rs), dtype=np.uint8),
            won=np.array([r["won"] for r in rs], dtype=np.uint8),
            skill_bucket=np.full(len(rs), np.nan, dtype=np.float32),
            valid=np.ones(len(rs), dtype=np.uint8),
            forge_keep=np.ones(len(rs), dtype=np.uint8),
            opp_mulligans=np.array([255 if r["opp_n"] == 0 else 7 - r["opp_n"] for r in rs],
                                   dtype=np.uint8),
            game=np.array([r["game"] for r in rs], dtype=np.int64),
            seat=np.array([r["seat"] for r in rs], dtype=np.uint8),
            batch=np.zeros(len(rs), dtype=np.int16),
        )
        (a.out / f"{code}.{a.event}.pool.json").write_text(json.dumps({"cards": pool}),
                                                           encoding="utf-8")
        k = Counter(7 - r["n"] for r in rs)
        print(f"  {code}: {len(rs)} rows, {len(drows)} decks, {len(pool)} cards, "
              f"win {np.mean([r['won'] for r in rs]):.4f}, k={dict(sorted(k.items()))}", flush=True)


if __name__ == "__main__":
    main()
