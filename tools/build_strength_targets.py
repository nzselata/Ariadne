"""Join the cross-format card-strength estimates onto catalog cards -> embedding training targets.

Consumes the output of `tools/regress_17lands_crossset.py` for all three targets and emits one row per CATALOG card with whichever are available:

    gih   -- strength from GIH win rate (measured outcome)
    iwd   -- strength from improvement-when-drawn (deck-composition controlled: among games where
             the card was IN THE DECK, drawn vs not drawn -- so deck quality cancels)
    ata   -- strength from average-taken-at (human evaluation, confound-free w.r.t. deck quality)

NAME MATCHING IS THE WHOLE JOB HERE. 17lands names a modal/transform card by its FRONT FACE
("Fable of the Mirror-Breaker") while the Scryfall catalog uses the combined name
("Fable of the Mirror-Breaker // Reflection of Kiki-Jiki"). Matching on exact name alone silently
drops a real slice of cards -- and they are disproportionately the strong modern cards, i.e.
exactly the high end of the scale the embedding most needs. Refreshing the oracle data does NOT fix
this (it recovers almost none of them); front-face resolution does.

Arena REBALANCED cards ("A-Goldspan Dragon") are dropped, not mapped to their base card: they are a
different card balance-wise, so folding them in would attach two different strengths to one text.

    python -m tools.build_strength_targets
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def norm(s: str) -> str:
    """Fold unicode punctuation so 'Sol'kanar' matches 'Sol'kanar'."""
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s.lower() if ch.isalnum())


def build_resolver(catalog):
    """-> fn(17lands name) -> catalog name | None, trying exact, then front-face, then normalised."""
    exact = {c["name"] for c in catalog}
    front, byn = {}, {}
    for c in catalog:
        nm = c["name"]
        byn.setdefault(norm(nm), nm)
        if " // " in nm:
            front.setdefault(nm.split(" // ")[0], nm)
            byn.setdefault(norm(nm.split(" // ")[0]), nm)

    def resolve(name):
        if name.startswith("A-"):        # Arena rebalanced: different card, don't fold in
            return None
        if name in exact:
            return name
        if name in front:
            return front[name]
        return byn.get(norm(name))
    return resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--min-formats", type=int, default=1)
    ap.add_argument("--sources", nargs="+",
                    default=["gih=data/17lands/card_strength.jsonl",
                             "iwd=data/17lands/card_strength_iwd.jsonl",
                             "ata=data/17lands/card_strength_ata.jsonl"])
    args = ap.parse_args()

    catalog = json.load(args.catalog.open(encoding="utf-8"))
    seg = {c["name"]: c.get("segment", "") for c in catalog}
    resolve = build_resolver(catalog)

    merged: dict[str, dict] = {}
    for spec in args.sources:
        tag, path = spec.split("=", 1)
        rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
        hit = miss = 0
        for r in rows:
            if r["n_formats"] < args.min_formats:
                continue
            cn = resolve(r["card"])
            if cn is None:
                miss += 1
                continue
            hit += 1
            m = merged.setdefault(cn, {"card": cn, "segment": seg.get(cn, "")})
            # BOTH of these are SET-REGRESSED (format offsets already removed). Neither is a raw win
            # rate -- do not train on a win rate, it is renormalised per format and a card's value
            # from another set is then worse than no information at all (see the module docstring of
            # regress_17lands_crossset.py). `_noshrink` differs only by the empirical-Bayes step.
            m[tag] = r["strength_shrunk"]
            m[f"{tag}_noshrink"] = r["strength"]
            m[f"{tag}_se"] = r["se"]
            m[f"{tag}_nfmt"] = r["n_formats"]
        print(f"  {tag:4s} {len(rows):6d} rows -> {hit} matched, {miss} unmatched "
              f"({100*miss/max(len(rows),1):.2f}%)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for m in sorted(merged.values(), key=lambda x: x["card"]):
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")

    have = {t: sum(1 for m in merged.values() if t in m) for t in ("gih", "iwd", "ata")}
    allthree = sum(1 for m in merged.values() if all(t in m for t in ("gih", "iwd", "ata")))
    print(f"\n{len(merged)} catalog cards with >=1 target -> {args.out}")
    print(f"  per target: {have}   all three: {allthree}")
    print(f"  catalog coverage: {100*len(merged)/len(catalog):.1f}% of {len(catalog)} cards")
    for t in ("gih", "iwd", "ata"):
        v = np.array([m[t] for m in merged.values() if t in m])
        print(f"  {t}: mean {v.mean():+.3f} sd {v.std():.3f} range [{v.min():+.2f}, {v.max():+.2f}]")


if __name__ == "__main__":
    main()
