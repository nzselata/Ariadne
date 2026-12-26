"""Which distinct decks were played before THS, in every constructed format, as Forge card names with their format and
the legality snapshot they were played under? The corpus the cross-format card embedding learns from.

Reads the fetched lists (tools/merge_constructed_decks.load_source): MTGTop8's Standard seasons under
data/constructed/std_*/mtgtop8 and its other formats under data/decklists/mtgtop8/<format>, and the archived SCG
decks (tools/fetch_scg_wayback, data/decklists/scg/decks.tsv) when present. Cards are named as Forge names them
(a card no Forge edition prints is kept under its own name and counted). Copies across sources are dropped by
merge_constructed_decks' rule: the same player with the same 75 within a few days. A deck dated on or after --cut,
or holding a card first printed on or after it, is left out.

Each deck's era is the format's archived snapshot (Forge res/formats/Archived/<family>) in force on its date; the
snapshot's sets and banned list give the era's legal pool, written once per era (pools.tsv) for the trainer's
"legal but never played" negatives.

Writes <out>/decks.tsv (one row per deck, flushed as written; main and side as name:copies) and <out>/pools.tsv.

    .venv\\Scripts\\python.exe -m tools.build_history_corpus --out data/decklists/history
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.merge_constructed_decks import SAME_DECK_DAYS, first_printed, load_source, norm  # noqa: E402

STD_SEASONS = ("zen_2009", "m10_2009", "wwk_2010", "roe_2010", "m11_2010", "som_2010", "mbs_2011", "nph_2011",
               "m12_2011", "isd_2011", "dka_2012", "avr_2012", "m13_2012", "rtr_2012", "gtc_2013", "dgm_2013",
               "m14_2013")
FETCHED = {"legacy": "Legacy", "modern": "Modern", "block": "Block", "extended": "Extended", "vintage": "Vintage",
           "standard_pre_m10": "Standard"}
SCG_FORMAT = {"standard": "Standard", "type 2": "Standard", "extended": "Extended", "modern": "Modern",
              "legacy": "Legacy", "type 1.5": "Legacy", "vintage": "Vintage", "type 1": "Vintage"}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def forge_names() -> dict[str, str]:
    """norm(name) -> the name as Forge's edition files print it."""
    import re
    from tools.forge_paths import editions_dir
    out = {}
    for ed in editions_dir().glob("*.txt"):
        body = ed.read_text(encoding="utf-8", errors="replace").split("[cards]", 1)[-1].split("\n[", 1)[0]
        for line in body.splitlines():
            m = re.match(r"\s*\S+\s+([CURMSLT])\s+(.+?)(?:\s+@.*)?$", line)
            if m:
                out.setdefault(norm(m.group(2)), m.group(2).strip())
    return out


def scg_decks(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        fam = SCG_FORMAT.get(r["format"].strip().lower())
        if not fam or not r["date"] or not r["main"]:
            continue
        parse = lambda s: Counter({x.rsplit(":", 1)[0]: int(x.rsplit(":", 1)[1]) for x in s.split(";") if x})
        out.append(dict(source="scg", sid=r["deck_id"], date=dt.date.fromisoformat(r["date"]), event=r["event"],
                        place=r["finish"], level="", archetype=r["deck"], player=r["player"], family=fam,
                        main=parse(r["main"]), side=parse(r["side"])))
    return out


def main() -> None:
    from tools.extract_decklists import card_sets, snapshots
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/decklists/history")
    ap.add_argument("--cut", default="2013-09-27", help="THS's release: decks and cards from it on are left out")
    a = ap.parse_args()
    log("build_history_corpus: " + json.dumps({k: str(v) for k, v in vars(a).items()}))
    cut = dt.date.fromisoformat(a.cut)
    a.out.mkdir(parents=True, exist_ok=True)

    decks = []
    for s in STD_SEASONS:
        for d in load_source(ROOT / "data/constructed" / f"std_{s}", "mtgtop8"):
            decks.append(dict(d, family="Standard"))
    for sub, fam in FETCHED.items():
        for d in load_source(ROOT / "data/decklists/mtgtop8", sub, kind="mtgtop8"):
            decks.append(dict(d, family=fam))
    mt = len(decks)
    decks += scg_decks(ROOT / "data/decklists/scg/decks.tsv")
    log(f"read {mt} MTGTop8 lists and {len(decks) - mt} SCG lists")

    names, first = forge_names(), first_printed(include_loose=True)
    sets, _ = card_sets()
    snaps = snapshots()
    eff = {f: [r[0] for r in rows] for f, rows in snaps.items()}

    def era(fam: str, date: dt.date):
        rows = snaps.get(fam)
        if not rows:
            return None
        i = bisect.bisect_right(eff[fam], date) - 1
        return rows[i] if i >= 0 else None

    unknown, why = Counter(), Counter()
    by_key: dict[tuple, list[int]] = defaultdict(list)
    kept: list[dict] = []
    for d in sorted(decks, key=lambda x: (x["date"], x["source"] != "mtgtop8")):
        if d["date"] >= cut:
            why["dated on or after the cut"] += 1
            continue
        for part in ("main", "side"):
            c = Counter()
            for n, q in d[part].items():
                k = norm(n)
                if k not in names:
                    unknown[n] += q
                c[names.get(k, n)] += q
            d[part] = c
        cards = set(d["main"]) | set(d["side"])
        if any(first.get(norm(c), dt.date(1900, 1, 1)) >= cut for c in cards):
            why["holds a card first printed on or after the cut"] += 1
            continue
        if sum(d["main"].values()) < 40:
            why["main deck under 40 cards"] += 1
            continue
        key = (norm(d["player"]), tuple(sorted(d["main"].items())), tuple(sorted(d["side"].items())))
        hit = next((i for i in by_key[key] if abs((kept[i]["date"] - d["date"]).days) <= SAME_DECK_DAYS), None)
        if hit is not None:
            kept[hit]["sources"].append(f"{d['source']}:{d['sid']}")
            why["copy of a deck from another source"] += 1
            continue
        e = era("Standard" if d["family"] == "Block" else d["family"], d["date"])
        d["snapshot"] = e[1] if e else ""
        d["sources"] = [f"{d['source']}:{d['sid']}"]
        by_key[key].append(len(kept))
        kept.append(d)
    log(f"{len(kept)} decks kept; left out: {dict(why)}")

    enc = lambda c: ";".join(f"{n}:{q}" for n, q in sorted(c.items()))
    with open(a.out / "decks.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tdate\tfamily\tsnapshot\tevent\tplace\tplayer\tarchetype\tmain\tside\tsources\n")
        for i, d in enumerate(kept, 1):
            f.write(f"h{i:06d}\t{d['date']}\t{d['family']}\t{d['snapshot']}\t{d['event']}\t{d['place']}\t"
                    f"{d['player']}\t{d['archetype']}\t{enc(d['main'])}\t{enc(d['side'])}\t{' '.join(d['sources'])}\n")
            f.flush()
    # every era's legal pool: the snapshot's sets, less its banned cards (Block decks use the Standard snapshot)
    by_set = defaultdict(set)
    for k, ss in sets.items():
        if k in names and first.get(k, dt.date(1900, 1, 1)) < cut:
            for s in ss:
                by_set[s].add(names[k])
    used = Counter(d["snapshot"] for d in kept if d["snapshot"])
    with open(a.out / "pools.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("snapshot\tfamily\teffective\tdecks\tcards\n")
        for fam, rows in snaps.items():
            for eff_d, sname, ssets, banned, _r in rows:
                if sname not in used:
                    continue
                pool = set().union(*(by_set[s] for s in ssets)) - banned
                f.write(f"{sname}\t{fam}\t{eff_d}\t{used[sname]}\t{';'.join(sorted(pool))}\n")
                f.flush()
    fam_n = Counter(d["family"] for d in kept)
    log(f"by format: {dict(fam_n)}; eras: {len(used)}; names no Forge edition prints: {len(unknown)} "
        f"({sum(unknown.values())} copies), most common {unknown.most_common(8)}")


if __name__ == "__main__":
    main()
