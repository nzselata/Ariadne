"""What lands and colours did a generation's builder produce? The deck-health readout phase4_loop journals.

*** THE HEALTH READOUT IS LANDS AND COLOURS, AND IT COMES BEFORE ANY WIN RATE. ***
A cold-started builder has no idea a limited deck wants ~17 lands in two colours. Those two numbers
move first, they move for reasons that are easy to verify by eye, and if they do NOT move the loop
is not learning and no amount of win-rate staring will say why.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def deck_health(bcorp: Path, uni, n_cards: int) -> dict:
    """Lands and colours of the decks this generation actually built.

    Read from the corpus rather than from the log, so it is the same rows the trainer sees. The
    colour figure is the share of coloured pips in the deck's two BIGGEST colours -- a real
    two-colour limited deck is ~0.95+, an incoherent five-colour pile is ~0.5.
    """
    from tools.draft_state import load_columns
    c = load_columns(bcorp)
    # Lands are the basics AND the nonbasic lands. The factored builder's corpus says which slots
    # those are (Java decided, from Forge's type line); an older corpus only knows the basics.
    fmt_path = bcorp / "format.json"
    fmt = json.loads(fmt_path.read_text()) if fmt_path.exists() else {}
    land_slots = set(fmt.get("land_slots", range(n_cards, len(uni.names))))
    if "kind" in c:
        # The factored builder's land-count row carries land COUNTS in cand_card, not slots.
        keep = np.asarray(c["kind"]) != 0
        off_all = np.concatenate([[0], np.cumsum(c["n_cand"].astype(np.int64))])
        cand_rows = np.concatenate([np.arange(off_all[i], off_all[i + 1]) for i in np.where(keep)[0]])
        c = {"cand_card": np.asarray(c["cand_card"])[cand_rows],
             **{k: np.asarray(c[k])[keep] for k in ("pod", "seat", "step", "chosen", "n_cand")}}
    pod, seat, step = c["pod"], c["seat"], c["step"].astype(np.int64)
    chosen, cand = c["chosen"].astype(np.int64), c["cand_card"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(c["n_cand"].astype(np.int64))])

    lands, top2, distinct = [], [], []
    n = len(pod)
    start = 0
    for i in range(1, n + 1):
        if i == n or pod[i] != pod[start] or seat[i] != seat[start]:
            counts: dict[int, int] = {}
            for r in range(start, i):
                j = int(cand[off[r] + chosen[r]])
                counts[j] = counts.get(j, 0) + 1
            lands.append(sum(v for k, v in counts.items() if k in land_slots))
            distinct.append(len(counts))
            pips = np.zeros(5)
            for k, v in counts.items():
                pips += uni.pips[k] * v
            tot = pips.sum()
            top2.append(float(np.sort(pips)[-2:].sum() / tot) if tot > 0 else 1.0)
            start = i
    return {"lands_mean": float(np.mean(lands)), "lands_sd": float(np.std(lands)),
            "lands_min": int(np.min(lands)), "lands_max": int(np.max(lands)),
            "top2_colour_share": float(np.mean(top2)),
            "distinct_cards": float(np.mean(distinct))}


def attach_pips(uni, catalog: Path):
    """Per-universe-slot coloured pip counts, for the colour readout."""
    from mtg_deckbuild.card_features import COLORS, CardFeatureTable
    tbl = CardFeatureTable(catalog)
    pips = np.zeros((len(uni.names), 5), dtype=np.float64)
    basics = {"plains": 0, "island": 1, "swamp": 2, "mountain": 3, "forest": 4}
    for i, nm in enumerate(uni.names):
        low = nm.lower()
        if low in basics:
            pips[i, basics[low]] = 1.0        # a basic counts as one pip of its colour
            continue
        f = tbl.features(tbl.resolve_name(nm) or nm)
        if f is None:
            continue
        # STRICT pips, plus hybrid: a hybrid symbol names a colour without requiring it, and for
        # "is this deck two colours" the identity is the question, not castability.
        for k, col in enumerate(COLORS):
            pips[i, k] = float(f.pips.get(col, 0)) + float(f.hybrid_pips.get(col, 0))
    uni.pips = pips
    return uni
