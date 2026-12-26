"""Does our pilot's edge over Forge's pilot shrink on decks built to win late (control) and grow on decks built to win early?

Builds on: paper/deck_pilot_paired.py (its match scoring and pod-clustered se over the full / inv / deck-only arms) and
tools/matchup_wwd.py card_roles / deck_role (a deck's role: the copies-weighted late-minus-early landmark win-when-drawn of
its spells).

Per match key (pod, seat_a, seat_b, g), with x = our deck's match result in each arm:

    gain on our deck    = x_full - x_deckonly   (our pilot vs Forge's pilot driving OUR deck, Forge piloting the other)
    gain on Forge's deck = x_deckonly - x_inv   (our pilot vs Forge's pilot driving FORGE's deck, Forge piloting ours)

Each is our pilot's gain on the deck it drives, against the same opposing deck and pilot, so it is labelled by that
deck's role (and by the role difference, driven minus opposing). A pilot that plays every deck the same way, as if it
were midrange, should gain less on high-role decks.

*** THE ROLE TABLE AND THE EVAL COME FROM DIFFERENT GAMES. *** Card roles are measured on a self-play corpus (--by-turn),
never on the eval's games, so a deck's label never carries the result it is compared with.

Every set and table is reported separately (never pooled); terciles are cut within each set and table.

    .venv\\Scripts\\python.exe -m tools.pilot_gain_by_deck_role --by-turn data/az/wwd_by_turn_judgecol_k24_35.tsv
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from deck_pilot_paired import clustered, matches, our_seats  # noqa: E402
from tools.deck_health import read_dump  # noqa: E402
from tools.matchup_wwd import card_roles, deck_role  # noqa: E402


def slope(y, x, pods):
    """OLS slope of y on x (x standardised to sd 1) with its pod-clustered se."""
    x = (np.asarray(x, float) - np.mean(x)) / np.std(x)
    y = np.asarray(y, float)
    A = np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ b
    XtX_inv = np.linalg.inv(A.T @ A)
    by = {}
    for xi, ri, p in zip(A, r, pods):
        by[p] = by.get(p, 0) + xi * ri
    S = sum(np.outer(v, v) for v in by.values())
    g = len(by)
    V = XtX_inv @ S @ XtX_inv * g / (g - 1)
    return float(b[1]), float(np.sqrt(V[1, 1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT / "logs/paper_b3bda53"))
    ap.add_argument("--sets", default="M10,M11,M12,M13,M14,M15")
    ap.add_argument("--by-turn", type=Path, required=True, help="a matchup_wwd --landmark-by-turn table")
    ap.add_argument("--early", default="1-6")
    ap.add_argument("--late", default="11-60")
    ap.add_argument("--out", type=Path, default=ROOT / "logs/paper_b3bda53/pilot_gain_by_deck_role.tsv")
    a = ap.parse_args()
    print(f"resolved: root={a.root} sets={a.sets} by_turn={a.by_turn} early={a.early} late={a.late} out={a.out}",
          flush=True)
    val, is_land = card_roles(a.by_turn, tuple(int(x) for x in a.early.split("-")),
                              tuple(int(x) for x in a.late.split("-")))
    root = Path(a.root)
    cols = ["set", "table", "decks", "split", "cell", "n", "gain", "se"]
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        out.write("\t".join(cols) + "\n")
        out.flush()

        def emit(*row):
            line = "\t".join(str(v) if isinstance(v, (str, int)) else f"{v:.4f}" for v in row)
            out.write(line + "\n")
            out.flush()
            print(line, flush=True)
        print("\t".join(cols), flush=True)
        for s in a.sets.split(","):
            for t in ("1v7", "7v1"):
                d = {arm: root / f"{arm}_{s.lower()}_dump" / f"{s}_{t}_T0" for arm in ("full", "inv", "deck")}
                if not all((p / "games.tsv").exists() for p in d.values()):
                    print(f"{s} {t}: an arm is missing, skipped", flush=True)
                    continue
                F, I, D = (matches(d[x]) for x in ("full", "inv", "deck"))
                ours = our_seats(d["deck"])
                role = {}

                def role_of(pod, seat):
                    if (pod, seat) not in role:
                        m, _ = read_dump(d["deck"] / f"pod{pod}_seat{seat}.deck.txt")
                        role[(pod, seat)] = deck_role({c.lower(): q for c, q in m.items()}, val, is_land)[0]
                    return role[(pod, seat)]
                rows = []  # (gain, driven role, opposing role, pod, whose deck)
                for k in sorted(set(F) & set(I) & set(D)):
                    pod, sa, sb, _ = k
                    us, them = (sa, sb) if (pod, sa) in ours else (sb, sa)
                    ro, rt = role_of(pod, us), role_of(pod, them)
                    rows.append((F[k] - D[k], ro, rt, pod, "ours"))
                    rows.append((D[k] - I[k], rt, ro, pod, "forge"))
                rows = [r for r in rows if np.isfinite(r[1]) and np.isfinite(r[2])]
                for who in ("both", "ours", "forge"):
                    R = [r for r in rows if who == "both" or r[4] == who]
                    if len(R) < 30:
                        continue
                    y = np.array([r[0] for r in R])
                    pods = [r[3] for r in R]
                    emit(s, t, who, "all", "all", len(R), *clustered(y, pods))
                    for name, x in (("role", np.array([r[1] for r in R])),
                                    ("role_diff", np.array([r[1] - r[2] for r in R]))):
                        emit(s, t, who, name, "slope_per_sd", len(R), *slope(y, x, pods))
                        cuts = np.quantile(x, [1 / 3, 2 / 3])
                        band = np.digitize(x, cuts)
                        for b, lab in enumerate(("early", "mid", "late")):
                            m = band == b
                            emit(s, t, who, name, lab, int(m.sum()),
                                 *clustered(y[m], [p for p, mm in zip(pods, m) if mm]))


if __name__ == "__main__":
    sys.exit(main())
