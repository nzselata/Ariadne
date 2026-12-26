"""Is the drafter learning CARD QUALITY -- and is it paying for it in colour discipline?

*** TRACK CARD QUALITY AND COLOUR DISCIPLINE TOGETHER. *** A drafter can learn one at the expense of
the other, and tracking only one metric hides it: a run can learn to bury junk cards while its pools
lose colour concentration, or keep tight colours while still taking junk early. Card learning counts
only if pick position for the JUNK cards drifts late WHILE pool top-2 holds -- if quality only ever
arrives as colour collapses, the two are coupled and the problem is harder.

Marker cards, read alongside `tools/pool_concentration.py`'s series:
  JUNK   (should drift LATE, take% down): Unholy Strength, Lifelink, Trollhide, Dark Favor
  BOMBS  (should stay EARLY, take% high): Baneslayer Angel, Mind Control, Doom Blade, Royal Assassin
A healthy run separates the two groups. Bombs are easy to pick early, so the JUNK group carries
most of the signal.

*** PERSISTS ITS SERIES. *** --keep-gens deletes a generation's corpus a couple of generations
later, so this appends to <work>/card_eval_history.tsv and reports from
there. Recomputing from disk can only ever see the last two or three.

    .venv\\Scripts\\python.exe -m tools.card_eval_history --work data/az/p5r
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys                                                            # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe, load_columns           # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
JUNK = ["Unholy Strength", "Lifelink", "Trollhide", "Dark Favor"]
BOMBS = ["Baneslayer Angel", "Mind Control", "Doom Blade", "Royal Assassin"]
CARDS = JUNK + BOMBS


def measure(gdir: Path, uni) -> dict | None:
    taken = {c: [] for c in CARDS}
    seen = {c: 0 for c in CARDS}
    any_rows = False
    for st in SETS:
        d = next((p for p in (gdir / st / "s0" / "d", gdir / st / "d")
                  if p.exists() and any(p.glob("*.npy"))), None)
        if d is None:
            continue
        names = uni[st].names
        idx = {n: i for i, n in enumerate(names)}
        c = load_columns(d)
        any_rows = True
        coff = np.concatenate([[0], np.cumsum(c["n_cand"].astype(np.int64))])
        for r in range(len(c["chosen"])):
            cand = c["cand_card"][coff[r]:coff[r] + int(c["n_cand"][r])]
            ch = int(cand[int(c["chosen"][r])])
            pos = int(c["pick_index"][r]) % 15 + 1      # pick_index is GLOBAL 0..43
            for nm in CARDS:
                i = idx.get(nm)
                if i is None:
                    continue
                if i in cand:
                    seen[nm] += 1
                if ch == i:
                    taken[nm].append(pos)
    if not any_rows:
        return None
    out = {}
    for grp, nm_list in (("junk", JUNK), ("bomb", BOMBS)):
        pos, tk, sn = [], 0, 0
        for nm in nm_list:
            pos += taken[nm]
            tk += len(taken[nm])
            sn += seen[nm]
        out[grp + "_pick"] = float(np.mean(pos)) if pos else float("nan")
        out[grp + "_take"] = tk / sn if sn else float("nan")
    p = taken["Unholy Strength"]
    out["us_pick"] = float(np.mean(p)) if p else float("nan")
    out["us_take"] = len(p) / seen["Unholy Strength"] if seen["Unholy Strength"] else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    a = ap.parse_args()
    hist_path = a.work / "card_eval_history.tsv"
    COLS = ["junk_pick", "junk_take", "bomb_pick", "bomb_take", "us_pick", "us_take"]

    hist = {}
    if hist_path.exists():
        for line in hist_path.read_text(encoding="utf-8").splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 1 + len(COLS):
                hist[f[0]] = {k: float(v) for k, v in zip(COLS, f[1:])}

    uni = load_universe(a.universe, a.matrix)
    for g in sorted(p for p in a.work.glob("g[0-9][0-9][0-9]") if p.is_dir()):
        if g.name in hist:
            continue
        try:
            m = measure(g, uni)
        except Exception:
            continue                                    # generation in flight
        if m:
            hist[g.name] = m

    with hist_path.open("w", encoding="utf-8") as f:
        f.write("gen\t" + "\t".join(COLS) + "\n")
        for k in sorted(hist):
            f.write(k + "\t" + "\t".join(f"{hist[k][c]:.4f}" for c in COLS) + "\n")

    print("JUNK should drift LATE and take% DOWN; BOMBS should stay EARLY. They must separate.")
    print(f"{'gen':6s} {'junk pick':>10s} {'junk take':>10s} {'bomb pick':>10s} {'bomb take':>10s} "
          f"{'UnholyStr pick':>15s} {'take':>7s}")
    for k in sorted(hist):
        h = hist[k]
        print(f"{k:6s} {h['junk_pick']:10.2f} {h['junk_take']*100:9.1f}% {h['bomb_pick']:10.2f} "
              f"{h['bomb_take']*100:9.1f}% {h['us_pick']:15.2f} {h['us_take']*100:6.1f}%")
    print("\n  Read with tools/pool_concentration.py: junk drifting late counts only if pool top-2 holds.")


if __name__ == "__main__":
    main()
