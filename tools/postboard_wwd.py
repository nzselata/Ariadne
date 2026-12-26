"""What is each card's postboard win-when-drawn against each opponent archetype? One tally per self-play corpus: every
game 2 and 3 (the games in match.tsv), for every spell in the 60 each seat actually played, its WHOLE-GAME win-when-drawn (as
tools/card_values.draw_contrast_rows measures a card): among that seat's games against the same opponent archetype, by
decks of the same archetype that played the card with the same number of copies, the win rate of the games it was
drawn at all minus the games it was never drawn, centred on the same contrast of the other spells played at that copy
count in the same (archetype, opponent archetype) games. A card is measured only in games where it was in the deck,
against games where it was in the deck too, and a cut card simply stops gaining data.

*** WHY WHOLE-GAME, NOT "DRAWN BY TURN t AGAINST NOT YET". *** The games not yet drawing a card mostly draw it later, so
that comparison measures drawn earlier against drawn later, and reads a card whose payoff does not depend on coming
early at a fraction of its paired-swap value. Drawn at all against never is unbiased once centred: every copy's library
position is random, so the game-length bias of the contrast is the same for every card with the same copy count.

Written per (opponent archetype, card) as mergeable sums -- draws n, n x value, (n x se)^2 -- so tables from many
generations combine (merge()). The archetype is the opponent list's recorded archetype name (meta_report.deck_archetypes),
"?" for a list without one. A table is written once per corpus (an existing --out is kept: resumable).

    .venv\\Scripts\\python.exe -m tools.postboard_wwd --corpus data/az/c_bl2_g010 --out checkpoints/sideboard/bl2/wwd_g010.tsv
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.meta_report import FMT  # noqa: E402
from tools.cluster_archetypes import is_land, read_dck  # noqa: E402
from tools.meta_report import deck_archetypes  # noqa: E402
from tools.sideboard_never_in import MOVE  # noqa: E402

HEADER = "archetype\tcard\tn\tnum\tvar\n"


def tally(corpus: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(opponent archetype, card) -> (draws, draws x value, (draws x se)^2) over the corpus's postboard games."""
    npz = ROOT / "data" / "az" / f"drawn_{corpus.name}.npz"
    if not npz.exists():
        subprocess.run([sys.executable, "-m", "tools.drawn_sets", "--corpora", str(corpus), "--out", str(npz)],
                       cwd=ROOT, check=True)
    arch = deck_archetypes()
    with open(corpus / "match.tsv", encoding="utf-8") as fh:
        post = [r for r in csv.DictReader(fh, delimiter="\t") if int(r["game"]) >= 2]
    mains = {d: read_dck(FMT / "dck" / f"{d}.dck") for d in {r[f"deck_seat{s}"] for r in post for s in (0, 1)}}
    every = sorted({c for m in mains.values() for c in m})
    land = dict(zip(every, is_land(every).tolist()))           # one catalog read for every name
    spells = {d: {c: k for c, k in m.items() if not land[c]} for d, m in mains.items()}

    # the spells each seat played in each postboard game, by corpus game id
    played: dict[tuple[int, int], dict[str, int]] = {}
    for r in post:
            for s in (0, 1):
                n = dict(spells[r[f"deck_seat{s}"]])
                for m in MOVE.finditer(r[f"board_seat{s}"]):
                    n[m.group(3)] = n.get(m.group(3), 0) + (1 if m.group(1) == "+" else -1) * int(m.group(2))
                n = {c: k for c, k in n.items() if k > 0}
                played[int(r["corpus_game"]), s] = n

    z = np.load(npz, allow_pickle=True)
    voc = [str(v) for v in z["vocab"]]
    ptr = z["drawn_ptr"]
    # (my archetype, opponent archetype, card, copies) -> [games, wins, drawn games, wins when drawn]
    cell: dict[tuple[str, str, str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for i, (g, s) in enumerate(zip(z["game"].tolist(), z["seat"].tolist())):
        n = played.get((g, s))
        won = int(z["won"][i])
        if n is None or won < 0:
            continue
        drawn = {voc[k] for k in z["drawn_card"][ptr[i]:ptr[i + 1]].tolist()}
        mine, theirs = arch.get(str(z["my_deck"][i]), "?"), arch.get(str(z["opp_deck"][i]), "?")
        for c, k in n.items():
            t = cell[(mine, theirs, c, k)]
            t[0] += 1
            t[1] += won
            if c.lower() in drawn:                                # drawn_sets names are lower case
                t[2] += 1
                t[3] += won
    return whole_game(cell)


def whole_game(cell: dict) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(my archetype, opponent archetype, card, copies) -> [games, wins, drawn games, wins when drawn] into the table's
    (opponent archetype, card) -> (draws, draws x value, (draws x se)^2): each cell's drawn-minus-never contrast,
    centred on the mean contrast of the cells with the same (archetypes, copies), pooled by precision."""
    contrast: dict[tuple[str, str, int], list] = defaultdict(list)
    for (mine, theirs, c, k), (ng, wg, nd, wd) in cell.items():
        k1, k0 = nd, ng - nd
        if k1 < 3 or k0 < 3:
            continue
        p1, p0 = wd / k1, (wg - wd) / k0
        var = max(p1 * (1 - p1), 0.05) / k1 + max(p0 * (1 - p0), 0.05) / k0
        contrast[(mine, theirs, k)].append((c, p1 - p0, var, k1))
    acc: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])   # sum w y, sum w, draws
    for (mine, theirs, k), cs in contrast.items():
        if len(cs) < 2:
            continue
        mean_y = float(np.mean([y for _, y, _, _ in cs]))
        for c, y, var, k1 in cs:
            t = acc[(theirs, c)]
            t[0] += (y - mean_y) / var
            t[1] += 1.0 / var
            t[2] += k1
    out = {}
    for key, (swy, sw, n) in acc.items():
        v, se = swy / sw, float(np.sqrt(1.0 / sw))
        out[key] = (float(n), v * n, (se * n) ** 2)
    return out


def write(tab: dict, out: Path) -> None:
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(HEADER)
        for (a, c), (n, num, var) in sorted(tab.items()):
            fh.write(f"{a}\t{c}\t{n:.9g}\t{num:.9g}\t{var:.9g}\n")
    tmp.replace(out)                                           # whole or absent: a killed write never reads as a tally


def read(path: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    return {(r["archetype"], r["card"]): (float(r["n"]), float(r["num"]), float(r["var"]))
            for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")}


def merge(paths: list[Path], decay: float) -> dict[tuple[str, str], tuple[float, float]]:
    """Tables oldest first, each weighted decay^(generations before the newest): (archetype, card) -> (wwd, se).
    *** DECAY SCALES EVIDENCE, NOT THE ESTIMATE. *** An older table counts as fewer draws (its n and n x value scaled by
    w, its variance sum by w, so its se grows by 1/sqrt(w)); a card no longer played keeps its last value, held ever
    more loosely, instead of drifting back to zero."""
    acc = defaultdict(lambda: [0.0, 0.0, 0.0])
    for k, p in enumerate(paths):
        w = decay ** (len(paths) - 1 - k)
        for key, (n, num, var) in read(p).items():
            t = acc[key]
            t[0] += w * n
            t[1] += w * num
            t[2] += w * var
    return {k: (num / n, float(np.sqrt(var)) / n) for k, (n, num, var) in acc.items() if n > 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        print(f"{a.out} exists: kept", flush=True)
        return
    tab = tally(a.corpus)
    write(tab, a.out)
    print(f"{a.out}: {sum(t[0] for t in tab.values()):,.0f} comparable draws over {len(tab):,} (archetype, card) cells",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
