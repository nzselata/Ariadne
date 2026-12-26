"""What does a constructed loop's winner's metagame look like after a generation, and do our own fills hold their own in
it? For each generation of a tools/build_loop.py run: the matchmaking weights the NEXT generation plays (the loop's own
field_weights over its league, from <gen>/meta.tsv, with the run's recorded --meta-prior/--meta-temp/--meta-floor), the
weight per archetype, mono-red's share and the watched archetypes' (never summed across archetypes), the effective
number of decks, and our best fill's record against the field next to the best harvested list's.

*** OUR FILLS COUNT IN THE ARCHETYPE THEY ARE. *** A fill takes the archetype of the real list closest to its 60 (the
build step's own report.tsv: the overlap is the sum of the copies both share over 60), and only a fill sharing less than
NOVEL_OVERLAP with every real list is counted apart, as NOVEL: a tuned Abzan list is Abzan, not a separate deck in the
field. Our fills' total share is reported beside the archetypes, never as one of them. One JSON line per generation appended to <work>/meta_track.jsonl (flushed); a generation already
there is skipped.

    .venv\\Scripts\\python.exe -m tools.meta_report --run fl4
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FMT = ROOT / "data" / "constructed" / "std_frf_2015"


def field_weights(record: dict, league: list[str], prior: float, temp: float, floor: float) -> np.ndarray:
    """The matchmaking weight of every league deck: exp(its prior-shrunk win rate against the field / temp), mixed
    with a uniform floor. `record` is deck stem -> (decayed wins, decayed matches)."""
    rec = [record.get(Path(d).stem, (0.0, 0.0)) for d in league]
    wr = np.array([(w + 0.5 * prior) / (n + prior) for w, n in rec])
    z = np.exp((wr - wr.max()) / temp)
    return (1 - floor) * z / z.sum() + floor / len(league)

# the archetypes counted as red aggro: fast red decks whose win condition is damage (a matchup class for the board
# analyses; the metagame report never sums them -- WR, mono-red and Jeskai are different decks)
RED_AGGRO = {"WR Chained to the Rocks", "Mono-Red Aggro", "R Firedrinker Satyr", "Rdw", "Red/Green Beatdown",
             "R Akroan Crusader"}
# the mono-red family: one archetype under several recorded names
MONO_RED = {"Mono-Red Aggro", "R Firedrinker Satyr", "Rdw", "R Akroan Crusader"}
# reported by name every generation, whatever their weight
# a fill sharing less than this with every real list is a new archetype, not a variant of one
NOVEL_OVERLAP = 0.5
WATCH = ("WR Chained to the Rocks", "Jeskai Aggro", "Jeskai Tokens", "Abzan Midrange", "UB Control", "Sidisi-Whip",
         "WBG Whip of Erebos", "G/R Devotion", "G/W Devotion")


def deck_archetypes() -> dict[str, str]:
    """Harvested list id (d0036) -> its recorded archetype's name."""
    an = {r[0]: r[1] for r in csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    return {r[0]: an.get(r[1], r[1]) for r in csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                         delimiter="\t") if r and r[0] != "id"}


def fill_archetypes(work: Path) -> dict[str, str]:
    """Every fill's archetype (stem -> name): its nearest real list's, from each generation's decks/report.tsv (rows in
    builds.tsv's order), or NOVEL below NOVEL_OVERLAP; a fill whose generation wrote no report is UNLABELLED."""
    out: dict[str, str] = {}
    for gd in sorted(work.glob("g[0-9][0-9][0-9]")):
        b, r = gd / "decks" / "builds.tsv", gd / "decks" / "report.tsv"
        if not (b.exists() and r.exists()):
            continue
        builds = list(csv.DictReader(open(b, encoding="utf-8"), delimiter="\t"))
        rows = list(csv.DictReader(open(r, encoding="utf-8"), delimiter="\t"))
        assert len(builds) == len(rows), f"{gd}: builds.tsv and report.tsv disagree on the number of fills"
        for bb, rr in zip(builds, rows):
            out[bb["file"][:-len(".dck")]] = (rr["nearest_archetype"] if float(rr["nearest_overlap"]) >= NOVEL_OVERLAP
                                              else "NOVEL")
    return out


def report(work: Path, g: int, cfg: dict) -> dict:
    seed = [l.strip() for l in Path(cfg["gauntlet"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    league = seed + sorted(str(p) for h in range(g + 1) for p in (work / "league").glob(f"g{h:03d}_*.dck"))
    record = {r["deck"]: (float(r["wins"]), float(r["n"]))
              for r in csv.DictReader(open(work / f"g{g:03d}" / "meta.tsv", encoding="utf-8"), delimiter="\t")}
    prior, temp, floor = float(cfg["meta_prior"]), float(cfg["meta_temp"]), float(cfg["meta_floor"])
    w = field_weights(record, league, prior, temp, floor)
    arch = deck_archetypes()
    fills = fill_archetypes(work)
    share = defaultdict(float)
    mono = ours = ours_red = 0.0
    best_fill = best_list = None
    for d, wt in zip(league, w):
        stem = Path(d).stem
        wins, n = record.get(stem, (0.0, 0.0))
        wr = (wins + 0.5 * prior) / (n + prior)
        if stem.startswith("g") and "_" in stem:
            a = fills.get(stem, "UNLABELLED")
            ours += wt
            share[a] += wt
            mono += wt if a in MONO_RED else 0.0
            ours_red += wt if a in MONO_RED else 0.0
            if best_fill is None or wr > best_fill[1]:
                best_fill = (stem, wr, n)
        else:
            a = arch.get(stem, "?")
            share[a] += wt
            mono += wt if a in MONO_RED else 0.0
            if best_list is None or wr > best_list[1]:
                best_list = (f"{stem} {a}", wr, n)
    top = sorted(share.items(), key=lambda kv: -kv[1])[:10]
    order = np.argsort(-w)
    top20_ours = sum(1 for j in order[:20] if Path(league[j]).stem.startswith("g"))
    return {"gen": g, "league": len(league), "effective_decks": round(float(1 / np.sum(w ** 2)), 1),
            "mono_red_share": round(mono, 4), "watched": {k: round(share.get(k, 0.0), 4) for k in WATCH},
            "our_share": round(ours, 4), "our_mono_red_share": round(ours_red, 4),
            "novel_share": round(share.get("NOVEL", 0.0), 4),
            "our_decks_in_top20": top20_ours,
            "best_fill": [best_fill[0], round(best_fill[1], 3), round(best_fill[2], 1)] if best_fill else None,
            "best_list": [best_list[0], round(best_list[1], 3), round(best_list[2], 1)] if best_list else None,
            "top_archetypes": [[k, round(v, 4)] for k, v in top],
            # every archetype's share: a deck leaving the top ten must not read as falling to zero
            "shares": {k: round(v, 4) for k, v in sorted(share.items(), key=lambda kv: -kv[1])}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    work = ROOT / "checkpoints" / "constructed_build" / a.run
    cfg = json.loads((work / "run_config.json").read_text(encoding="utf-8"))
    track = work / "meta_track.jsonl"
    have = set()
    if track.exists():
        have = {json.loads(l)["gen"] for l in track.read_text(encoding="utf-8").splitlines() if l.strip()}
    g = 0
    with open(track, "a", encoding="utf-8") as fh:
        while (work / f"g{g:03d}" / "meta.tsv").exists():
            if g not in have:
                rec = report(work, g, cfg)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(json.dumps(rec), flush=True)
            g += 1


if __name__ == "__main__":
    sys.exit(main())
