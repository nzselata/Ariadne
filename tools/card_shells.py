"""Which cards are out of place in a deck: is the rest of the deck unlike the real decks that played the card?

A card's SHELL is its mean deck: over the real Standard lists that played it (tools/build_history_corpus), the mean of
each list's other spells, each list a unit vector in the co-play embedding's Standard space (the copies-weighted mean of
its spells' vectors, tools/train_card_embedding --export-z). A card MISFITS a deck when the deck without it is less
alike its shell than real cards are alike their own decks: the cutoff is a low percentile of that match over every
(real list, card) pair, each matched against the card's shell WITHOUT that list (so a list never matches itself).
Ornithopter's lists are Tempered Steel, Quest and Affinity; a burn deck is unlike them, and the card misfits there.

A card with fewer than --min-lists lists has no shell and never misfits (every card printed after the corpus ends).

Writes <out>/shells.npz (card names, their shell vectors, the cutoff) and <out>/shells.json (the settings and the match
distribution). Read by identity_build (Shells, decode_in_shell).

    .venv\\Scripts\\python.exe -m tools.card_shells --out checkpoints/card_prior/shells
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
csv.field_size_limit(10 ** 8)


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main() -> None:
    from tools.train_card_embedding import BASICS, load
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/decklists/history")
    ap.add_argument("--embedding", type=Path, default=ROOT / "checkpoints/card_embedding/cc_pca512_fh_bal")
    ap.add_argument("--family", default="Standard", help="the format family whose lists define the shells")
    ap.add_argument("--percentile", type=float, default=2.0,
                    help="the cutoff: this percentile of real cards' match to their own decks")
    ap.add_argument("--min-lists", type=int, default=5, help="a card needs this many lists to have a shell")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    Z = np.load(a.embedding / f"z_{a.family.lower()}.npy")
    names = (a.embedding / "z_names.txt").read_text(encoding="utf-8").splitlines()
    idx = {n: i for i, n in enumerate(names) if n}
    lands = set(BASICS)
    cat = {}
    for c in json.load(open(ROOT / "data/catalog.json", encoding="utf-8")):
        if isinstance(c, dict) and c.get("name"):
            f = [x.strip() for x in str(c.get("segment", "")).split("|")]
            if len(f) > 1 and "Land" in f[1].split("//")[0]:
                lands.add(str(c["name"]).lower())
    decks, _ = load(a.corpus)
    lists = [{c: q for c, q in m.items() if c in idx and c not in lands} for f, _e, m in decks if f == a.family]

    def vec(m):
        v = sum(Z[idx[c]] * q for c, q in m.items())
        return v / np.linalg.norm(v)
    acc, n = defaultdict(lambda: 0.0), defaultdict(int)
    rests = []
    for m in lists:
        for c in m:
            rest = {x: q for x, q in m.items() if x != c}
            if rest:
                v = vec(rest)
                acc[c] = acc[c] + v
                n[c] += 1
                rests.append((c, v))
    shell_cards = sorted(c for c in acc if n[c] >= a.min_lists)
    real = np.array([float(v @ ((acc[c] - v) / np.linalg.norm(acc[c] - v))) for c, v in rests if n[c] >= a.min_lists])
    cutoff = float(np.percentile(real, a.percentile))
    S = np.stack([acc[c] / np.linalg.norm(acc[c]) for c in shell_cards]).astype(np.float32)
    np.savez(a.out / "shells.npz", cards=np.array(shell_cards), shells=S, cutoff=np.float32(cutoff))
    info = {k: str(v) for k, v in vars(a).items()}
    info.update({"lists": len(lists), "cards_with_shell": len(shell_cards), "real_pairs": int(len(real)),
                 "cutoff": cutoff, "real_match_percentiles": {str(p): float(np.percentile(real, p))
                                                              for p in (1, 2, 5, 10, 25, 50)}})
    (a.out / "shells.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"{len(lists)} {a.family} lists; {len(shell_cards)} cards with a shell; cutoff {cutoff:.3f} "
        f"({a.percentile:g}th percentile of {len(real)} real matches) -> {a.out}")


if __name__ == "__main__":
    main()
