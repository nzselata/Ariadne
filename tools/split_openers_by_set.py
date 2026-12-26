"""Re-tag the loop's logged openers by SET, so the mulligan head gets a real format key.

*** THE FORMAT KEY WAS NEVER POPULATED, AND THIS IS WHY. *** MulliganNetV2 is format-conditioned
end to end -- `encode_format(pool_feats, mask) -> (S, fmt_dim)`, and `forward(..., fmt_vec)` takes
one vector per row gathered by its set_id -- and `mulligan_data.load_corpus` assigns that set_id
from the FILENAME TAG (`<tag>.<event>.npz` + `<tag>.<event>.pool.json`). But rnad_loop writes one
openers file per GENERATION (`p5pilotg004sp.Forge.npz`), each mixing all six sets, and
`refresh_mulligan_head.merge_openers` then merges every generation into a single tag `P4` over a
union pool. So the trainer saw either ONE format (after the merge) or five GENERATIONS pretending to
be formats (without it). Never six sets.

This tool splits the rows by the set each DECK belongs to and writes `<SET>.Forge.npz` +
`<SET>.Forge.pool.json`, which is exactly the layout load_corpus expects. The trainer then needs no
change at all -- it already builds one format vector per tag.

The rows carry no set id (the npz fields are hand / deck_cards / deck_ref / deck_size / on_play /
num_mulligans / n_to_bottom / won / skill_bucket / valid / forge_keep / game / seat / batch), so the
set is INFERRED from the deck: a limited deck's non-basic cards all come from one set, and the six
core sets' card lists are disjoint enough that the containing set is unique. A deck whose cards do
not all fit one set is dropped and counted, never guessed -- a misassigned deck would train the
format encoder on the wrong pool, which is worse than a smaller corpus.

    .venv\\Scripts\\python.exe tools/split_openers_by_set.py \\
        --openers data/az/openers/p5pilot --out data/az/openers/p5pilot_bysets
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.train_draft import universe_card_names   # noqa: E402
from tools.forge_paths import editions_dir                  # noqa: E402

EDITION = {"M10": "Magic 2010.txt", "M11": "Magic 2011.txt", "M12": "Magic 2012.txt",
           "M13": "Magic 2013.txt", "M14": "Magic 2014.txt", "M15": "Magic 2015.txt"}
BASICS = ["Plains", "Island", "Swamp", "Mountain", "Forest"]
# per-row fields carried through untouched
ROW_FIELDS = ["on_play", "num_mulligans", "n_to_bottom", "won", "skill_bucket", "valid",
              "forge_keep", "game", "seat", "batch"]
# Carried through only when the source has it: `opp_mulligans` was added 2026-09-18 and every
# opener file written before that lacks it. Absent is not zero -- zero means "the opponent kept a
# seven", and 255 means "not recorded" -- so it must never be defaulted in.
OPTIONAL_ROW_FIELDS = ["opp_mulligans"]


def set_pools() -> dict[str, set[str]]:
    d = editions_dir()
    out = {}
    for code, fn in EDITION.items():
        p = d / fn
        if not p.exists():
            raise SystemExit(f"missing edition file {p}")
        out[code] = set(universe_card_names(p)) | set(BASICS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openers", type=Path, required=True, help="data/az/openers/<run>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--event", default="Forge")
    a = ap.parse_args()

    pools = set_pools()
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.openers.glob(f"*.{a.event}.npz"))
    if not files:
        raise SystemExit(f"no *.{a.event}.npz in {a.openers}")

    # name-space per set: the cards we actually SAW, so the pool is the played universe not the
    # printed one (load_corpus indexes ids into this list, so it must be stable per set).
    seen: dict[str, set[str]] = {c: set() for c in pools}
    staged: list[tuple[str, dict]] = []
    dropped = Counter()

    for f in files:
        z = np.load(f)
        names = json.loads(f.with_name(f.name.replace(".npz", ".pool.json"))
                           .read_text(encoding="utf-8"))["cards"]
        decks = z["deck_cards"]
        # which set is each deck? -- the unique set containing every one of its cards
        deck_set = np.full(len(decks), -1, dtype=np.int16)
        codes = sorted(pools)
        for di, row in enumerate(decks):
            cs = {names[x] for x in row[row >= 0]}
            fits = [i for i, c in enumerate(codes) if cs <= pools[c]]
            if len(fits) == 1:
                deck_set[di] = fits[0]
            else:
                dropped["ambiguous" if fits else "unmatched"] += 1
        for i, c in enumerate(codes):
            rows = np.flatnonzero(deck_set[z["deck_ref"]] == i)
            if rows.size == 0:
                continue
            dsel = np.flatnonzero(deck_set == i)
            for d in dsel:
                seen[c] |= {names[x] for x in decks[d][decks[d] >= 0]}
            seen[c] |= {names[x] for x in z["hand"][rows].ravel() if x >= 0}
            staged.append((c, {"file": f, "names": names, "rows": rows, "decks": dsel}))

    print(f"read {len(files)} opener files; dropped decks: {dict(dropped)}")

    for code in sorted(pools):
        parts = [(c, s) for c, s in staged if c == code]
        if not parts:
            print(f"  {code}: no rows"); continue
        pool = sorted(seen[code])
        gid = {n: i for i, n in enumerate(pool)}
        have_opt = [k for k in OPTIONAL_ROW_FIELDS
                    if all(k in np.load(s2["file"]).files for _c2, s2 in parts)]
        fields = ROW_FIELDS + have_opt
        hands, dcards, dref, dsize, scal = [], [], [], [], {k: [] for k in fields}
        for _c, s in parts:
            z = np.load(s["file"]); names = s["names"]
            # The source pool is that GENERATION's union over all six sets, so most of its names
            # belong to other sets; they map to -1 and are never referenced, because `seen[code]`
            # was accumulated from exactly the decks and hands selected for this set.
            lut = np.array([gid.get(n, -1) for n in names] + [-1], dtype=np.int32)
            local = {int(d): j + len(dcards) for j, d in enumerate(s["decks"])}
            for d in s["decks"]:
                row = z["deck_cards"][d]
                dcards.append(lut[row]); dsize.append(int(z["deck_size"][d]))
            hands.append(lut[z["hand"][s["rows"]]])
            dref.append(np.array([local[int(x)] for x in z["deck_ref"][s["rows"]]], dtype=np.int32))
            for k in fields:
                scal[k].append(z[k][s["rows"]])
        out = {"hand": np.concatenate(hands).astype(np.int32),
               "deck_cards": np.stack(dcards).astype(np.int32),
               "deck_ref": np.concatenate(dref).astype(np.int32),
               "deck_size": np.array(dsize, dtype=np.int16)}
        for k in fields:
            out[k] = np.concatenate(scal[k])
        np.savez_compressed(a.out / f"{code}.{a.event}.npz", **out)
        (a.out / f"{code}.{a.event}.pool.json").write_text(json.dumps({"cards": pool}),
                                                           encoding="utf-8")
        print(f"  {code}: {len(out['hand'])} openers, {len(dcards)} decks, {len(pool)} cards"
              f"  win rate {out['won'].mean():.4f}")


if __name__ == "__main__":
    main()
