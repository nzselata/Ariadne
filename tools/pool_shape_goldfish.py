"""How much wwd does each colour shape of a drafted pool CAST over turns 1-6 -- does a third colour pay for itself, and
does it still once a below-average card cast cannot count against the deck?

The decks: NetBuilder's forced shapes (-Daz.buildshape=1 with -Daz.buildshapes=2,3, build only: -Daz.gpp=0) -- every
pool decoded as "play your best cards" in its top 1, 2 and 3 colours by good-card count, the mana net decoding the lands.
The games: ManaSim's limited goldfish, run in the build JVM (-Daz.goldfish=N -Daz.goldfishfacts=...): on the play, turns
1..6, the same sampled 40-card orders for every deck; a drawing spell draws (its Forge script), an X spell is cast only
with mana left after the rest at X >= 1, and every spell counts as castable by its mana alone (removal and counterspells
cast as if the opponent gave them a target). Each dump directory's goldfish.tsv holds, per deck and card, the mean
copies cast by the end of each turn and left in hand after turn 6, and the deck's mean mana spent.

The goldfish never reads what a card is worth, so a value table scores a profile as a dot product, and several tables
score in one pass. Per table and deck: the value cast by turn 6, that averaged over turns 1..6 (earlier casts count
more), the value left in hand, plus the spells cast and mana spent; "neg6" is the part of the turn-6 value from cards
whose value is below 0. A table is NAME=PATH (a "name TAB value" TSV, e.g. a run's wwd.tsv), optionally :FLOOR (each card
counts max(value, FLOOR)). Pools are paired across shapes by (set, direction, pod, seat); a shape the builder could not
make for a pool ("shape short" in the deck dump) leaves that pool out of its comparisons.

Builds on: forge.azbridge.ManaSim.limitedProfile / drawsOf and NetBuilder.shapePass. *** THE LIMITED GOLDFISH HAS NO
PYTHON TWIN. *** It was checked once against a Python port of these rules (exact on sampled decks), and the port was
removed: a second, slower copy is what the next analysis would reach for. Profiles come only from the build JVM.

    .venv/Scripts/python.exe -m tools.pool_shape_goldfish --profiles mono=<dumps>/mono two=<dumps>/shape2 three=<dumps>/shape3 \\
        --tables wwd=data/az/wwdswaprank/wwd.tsv wwd0=data/az/wwdswaprank/wwd.tsv:0 wwc=<dir>/wwc.tsv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import mana_solver as ms  # noqa: E402

SHAPES = ("mono", "two", "three")


# ------------------------------------------------------------------------------------------------- the profiles
def read_profiles(arm_dirs: dict[str, Path], name: str = "goldfish.tsv") -> dict:
    """arm -> {keys (n_decks, 4: set, dir, pod, seat), short (n_decks,), deck (n_rows,), card (n_rows,), cast (n_rows, 6),
    hand (n_rows,), spent (n_decks,)} from every <arm dir>/<set>_<dir>_T0/goldfish.tsv."""
    out = {}
    for arm, d in arm_dirs.items():
        keys, short, spent, deck, card, cast, hand = [], [], [], [], [], [], []
        for f in sorted(Path(d).glob(f"*_T0/{name}")):
            st, direction = f.parent.name.split("_")[:2]
            idx = {}
            for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
                k = (st, direction, r["pod"], r["seat"])
                if k not in idx:
                    dump = f.parent / f"pod{r['pod']}_seat{r['seat']}.deck.txt"
                    note = re.search(r"^# swaps: (.*)$", dump.read_text(encoding="utf-8", errors="replace"), re.M)
                    idx[k] = len(keys)
                    keys.append(k)
                    short.append(bool(note) and "short" in note.group(1))
                    spent.append(float(r["spent"]))
                deck.append(idx[k])
                card.append(r["card"])
                cast.append([float(r[f"cast{t}"]) for t in range(1, ms.TURNS + 1)])
                hand.append(float(r["hand"]))
        out[arm] = dict(keys=keys, short=np.array(short), spent=np.array(spent), deck=np.array(deck, dtype=np.int64),
                        card=np.array(card), cast=np.array(cast), hand=np.array(hand))
    return out


def read_table(spec: str) -> tuple[str, dict, float | None]:
    name, _, rest = spec.partition("=")
    path, _, floor = rest.rpartition(":") if re.search(r":-?[0-9.]+$", rest) else (rest, "", "")
    vals = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        n, _, v = line.partition("\t")
        try:
            vals[n.lower()] = float(v)
        except ValueError:
            continue
    return name, vals, (float(floor) if floor else None)


def score(prof: dict, vals: dict, floor: float | None) -> dict:
    """Per deck: value cast by turn 6 (v6), averaged over turns 1..6 (vavg), left in hand (stranded), the part of v6 from
    cards below 0 (neg6), spells cast by turn 6 (cast6), mana spent. A card absent from the table counts 0."""
    raw = np.array([vals.get(c, 0.0) for c in prof["card"]])
    w = raw if floor is None else np.maximum(raw, floor)
    n = len(prof["keys"])

    def per_deck(x):
        return np.bincount(prof["deck"], weights=x, minlength=n)

    return dict(v6=per_deck(prof["cast"][:, -1] * w), vavg=per_deck(prof["cast"].mean(1) * w),
                stranded=per_deck(prof["hand"] * w), neg6=per_deck(prof["cast"][:, -1] * np.minimum(w, 0.0)),
                cast6=per_deck(prof["cast"][:, -1]), spent=prof["spent"])


def compare(profs: dict, scores: dict, a: str, b: str, sets: list[str] | None):
    """(rows, metric names): per set (and all), b subtracted from a on the pools both built to their shape."""
    ia = {k: i for i, k in enumerate(profs[a]["keys"]) if not profs[a]["short"][i]}
    ib = {k: i for i, k in enumerate(profs[b]["keys"]) if not profs[b]["short"][i]}
    common = [k for k in ia if k in ib]
    out = []
    for st in (sets or sorted({k[0] for k in common})) + ["all"]:
        ks = [k for k in common if st == "all" or k[0] == st]
        if len(ks) < 2:
            continue
        xa = np.array([ia[k] for k in ks])
        xb = np.array([ib[k] for k in ks])
        row = {"set": st, "pools": len(ks)}
        for m in ("vavg", "v6", "neg6", "stranded", "cast6", "spent"):
            d = scores[a][m][xa] - scores[b][m][xb]
            row[m] = (d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else float("nan"))
        row["ahead"] = float(np.mean(scores[a]["vavg"][xa] > scores[b]["vavg"][xb]))
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", nargs="+", required=True, help="ARM=DIR: the dump root holding <set>_<dir>_T0/goldfish.tsv")
    ap.add_argument("--tables", nargs="+", required=True, help="NAME=PATH[:FLOOR]")
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--profile-name", default="goldfish.tsv",
                    help="the profile file in each leg dir (the build's goldfish.tsv, or a limited lab dir command's NAME)")
    ap.add_argument("--out", type=Path, default=None, help="also write the comparison rows here (TSV)")
    a = ap.parse_args()
    profs = read_profiles({s.partition("=")[0]: Path(s.partition("=")[2]) for s in a.profiles}, a.profile_name)
    for arm, p in profs.items():
        print(f"{arm}: {len(p['keys'])} decks ({int(p['short'].sum())} short), {len(p['card'])} card rows", flush=True)
    pairs = [(x, y) for x, y in (("three", "two"), ("two", "mono")) if x in profs and y in profs]
    rows_out = []
    for spec in a.tables:
        name, vals, floor = read_table(spec)
        scores = {arm: score(p, vals, floor) for arm, p in profs.items()}
        print(f"\n=== {name}" + (f" (floor {floor:g})" if floor is not None else ""), flush=True)
        print(f"{'set':5s} {'compare':11s} {'pools':>5s} " + " ".join(f"{m:>9s} {'z':>5s}" for m in
              ("vavg", "v6", "neg6", "stranded", "cast6", "spent")) + f" {'ahead':>6s}", flush=True)
        for x, y in pairs:
            for r in compare(profs, scores, x, y, a.sets):
                print(f"{r['set']:5s} {x + '-' + y:11s} {r['pools']:5d} " + " ".join(
                    f"{r[m][0]:+9.4f} {r[m][1]:+5.1f}" for m in ("vavg", "v6", "neg6", "stranded", "cast6", "spent"))
                    + f" {r['ahead']:6.1%}", flush=True)
                rows_out.append({"table": name, "compare": f"{x}-{y}", **{k: (v if not isinstance(v, tuple) else v[0])
                                                                          for k, v in r.items()}})
    if a.out is not None and rows_out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows_out)


if __name__ == "__main__":
    main()
