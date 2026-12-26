"""How does the pilot do against Forge on lists it never trained with, per archetype? Reads an eval_vs_forge run on a deck
file with explicit pairs (tools/build_frf_pair_lists.py) and reports the paired score and, per archetype, our win rate
piloting its lists vs Forge's win rate piloting the same lists against us (the edge), with game counts.

    python -m tools.wide_eval_edges --tag wide50bv4_eval102 \\
        --archetypes C:/Users/nadav/Documents/MagicAI/data/constructed/std_frf_2015/wide_eval_decks.archetypes.tsv

With --formats (each a format directory holding deck_archetypes.tsv and archetypes.tsv, plus archetype_names.tsv where
archetypes were renamed) the decks are keyed by their format directory and every number is reported per format: the
multi-format loop's own eval (logs/multi4_eval<gen>), whose deck ids repeat across formats.

    python -m tools.wide_eval_edges --tag multi4_eval15 --formats data/constructed/std_som_2010 \\
        data/constructed/std_isd_2011 data/constructed/std_dgm_2013 data/constructed/std_frf_2015 \\
        --out logs/multi4_eval15_edges.tsv

The edge is paired: in each deal an archetype's list sits in the same seat in both legs, once piloted by us and once by
Forge against us, so per (deal, seat) the difference of the two outcomes cancels the deal's luck; the edge is their
mean and its se is over those differences. A drawn leg counts as no win for either pilot.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def format_archetypes(dirs):
    """{'<format>/<deck stem>': archetype name} over the format directories."""
    out = {}
    for d in dirs:
        d = Path(d)
        names = {r["archetype"]: r["name"] for r in csv.DictReader(open(d / "archetypes.tsv", encoding="utf-8"),
                                                                     delimiter="\t")}
        renamed = d / "archetype_names.tsv"
        if renamed.exists():
            names.update({r["archetype"]: r["name"] for r in csv.DictReader(open(renamed, encoding="utf-8"),
                                                                            delimiter="\t")})
        for r in csv.DictReader(open(d / "deck_archetypes.tsv", encoding="utf-8"), delimiter="\t"):
            out[f"{d.name}/{r['id']}"] = names.get(r["archetype"], "archetype " + r["archetype"])
    return out


def mean_se(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan")
    return m, se


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="the eval's log tag: logs/<tag>_a.games.tsv and _b")
    ap.add_argument("--archetypes", type=Path, default=None, help="deck stem -> archetype TSV (one format)")
    ap.add_argument("--formats", nargs="+", default=None, help="format directories: report per format")
    ap.add_argument("--logs", type=Path, default=ROOT / "logs")
    ap.add_argument("--min-games", type=int, default=20, help="archetypes with fewer (deal, seat) pairs are not listed")
    ap.add_argument("--out", type=Path, default=None, help="also write the per-archetype rows as TSV")
    a = ap.parse_args()
    if (a.archetypes is None) == (a.formats is None):
        raise SystemExit("give --archetypes or --formats")
    if a.formats:
        arch = format_archetypes(a.formats)

        def key(path):
            p = Path(path)
            return p.parent.parent.name, f"{p.parent.parent.name}/{p.stem}"
    else:
        arch = {r["deck"]: r["archetype"] for r in csv.DictReader(open(a.archetypes, encoding="utf-8"), delimiter="\t")}

        def key(path):
            return "all", Path(path).stem
    print(f"{a.tag}: archetypes for {len(arch)} decks; formats {a.formats or '-'}; min games {a.min_games}", flush=True)
    legs = {}
    for leg, net_seat in (("a", 0), ("b", 1)):
        for r in csv.DictReader(open(a.logs / f"{a.tag}_{leg}.games.tsv", encoding="utf-8"), delimiter="\t"):
            decks = [key(x) for x in r["decks"].split(";")]
            legs.setdefault((r["seed"], r["decks"]), {})[leg] = (int(r["winner"]), net_seat, decks)
    scores = defaultdict(list)                 # format -> pair scores
    diffs = defaultdict(list)                  # (format, archetype) -> per (deal, seat): our win - Forge's win
    ours = defaultdict(lambda: [0, 0])         # (format, archetype) -> [our wins piloting it, games]
    theirs = defaultdict(lambda: [0, 0])       # (format, archetype) -> [Forge's wins piloting it vs us, games]
    missing = 0
    for v in legs.values():
        if len(v) < 2:
            continue
        fmt = v["a"][2][0][0]
        won = 0
        for leg in ("a", "b"):
            w, s, _ = v[leg]
            won += (w == s)
            won -= (w == 1 - s)
        scores[fmt].append(won / 2)            # +1 won both, 0 split (or two draws), -1 lost both; a draw leg is 0
        for seat in (0, 1):
            fk = v["a"][2][seat]
            name = arch.get(fk[1])
            if name is None:
                missing += 1
                name = "?"
            k = (fmt, name)
            us_leg = "a" if v["a"][1] == seat else "b"           # the leg where we pilot this seat
            fg_leg = "b" if us_leg == "a" else "a"
            us_won = int(v[us_leg][0] == seat)
            fg_won = int(v[fg_leg][0] == seat)
            diffs[k].append(us_won - fg_won)
            ours[k][0] += us_won
            ours[k][1] += 1
            theirs[k][0] += fg_won
            theirs[k][1] += 1
    if missing:
        print(f"WARNING: {missing} (deal, seat) lists had no archetype", flush=True)
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    if out:
        out.write("format\tarchetype\tn\tours\tforge\tedge\tse\n")
        out.flush()
    for fmt in sorted(scores):
        m, se = mean_se(scores[fmt])
        s = scores[fmt]
        print(f"\n== {fmt}: {len(s)} pairs, paired score {m:+.3f} (se {se:.3f}); won both {sum(x > 0 for x in s)}, "
              f"split {sum(x == 0 for x in s)}, lost both {sum(x < 0 for x in s)}", flush=True)
        print(f"{'archetype':<38} {'n':>5} {'ours':>6} {'Forge':>6} {'edge':>7} {'se':>6}", flush=True)
        rows = [(k[1], diffs[k]) for k in diffs if k[0] == fmt]
        for name, d in sorted(rows, key=lambda r: -mean_se(r[1])[0]):
            k = (fmt, name)
            e, ese = mean_se(d)
            o, t = ours[k], theirs[k]
            if out:
                out.write(f"{fmt}\t{name}\t{len(d)}\t{o[0] / o[1]:.4f}\t{t[0] / t[1]:.4f}\t{e:.4f}\t{ese:.4f}\n")
                out.flush()
            if len(d) < a.min_games:
                continue
            print(f"{name[:38]:<38} {len(d):>5} {o[0] / o[1]:>6.2f} {t[0] / t[1]:>6.2f} {e:>+7.3f} {ese:>6.3f}",
                  flush=True)
    if out:
        out.close()


if __name__ == "__main__":
    main()
