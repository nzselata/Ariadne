"""Are this generation's drafted pools and built decks colour-coherent, and are their mana bases sound?

Read from the deck dumps the loop writes (<gen>/s0/dump/pod*_seat*.deck.txt: the maindeck, then the whole pool as
'# ' lines), per set (DraftPlay gives pod i set i % 6, in M10..M15 order):

  pool_top2      the drafter: share of the pool's coloured pips in its two most-pipped colours
  deck_top2      the builder: the same share over the maindeck's spells
  pool_top1      the drafter: the share in the pool's ONE most-pipped colour (top2 cannot tell a mono pool from a
                 two-colour one: both are near 1)
  deck_top1      the builder: the same over the maindeck's spells; well above pool_top1 is the builder narrowing a
                 two-colour pool to one colour
  offcolour      share of decks holding a basic of a colour no maindeck card uses -- in its mana cost OR an activated
                 ability's cost, as the builder's dead-basic rule counts it (Door to Nothingness uses all five)
  inverted       share of decks where a colour with MORE pips has FEWER sources than a colour with fewer pips
  lands          mean land count

Appends one flushed line per set to --out, so a generation's row survives whatever happens after it.

    .venv\\Scripts\\python.exe -m tools.deck_health --gen 48
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_deckbuild.card_features import CardFeatureTable       # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
COLOURS = "WUBRG"
BASIC = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}


def read_dump(p: Path) -> tuple[Counter, list[str]]:
    main, pool, in_pool = Counter(), [], False
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("# POOL"):
            in_pool = True
            continue
        if in_pool:
            if s.startswith("# "):
                pool.append(s[2:].strip())
            continue
        if s and not s.startswith("#"):
            n, _, name = s.partition(" ")
            if n.isdigit():
                main[name.strip()] += int(n)
    return main, pool


CACHE = ROOT / "data/cache/deck_health_cards.v3.json"
# A colour symbol inside an activated ability's COST: the text before a ':' (e.g. "{R}: Flinthoof Boar gains haste").
_COST = __import__("re").compile(r"((?:\{[^}]+\}|[^:.{}\n])*?):")


class Cards:
    """Per-card coloured pips, colours produced and land-ness, for the names the dumps use.

    Parsing the whole catalog costs minutes and the answer only changes with the catalog, so it is built once per
    catalog (keyed on its mtime and size) and extended with any name a later dump adds. M10-M15 have no multi-face
    cards, so the Forge script zip the full table reads for them is skipped.
    """

    def __init__(self, catalog: Path):
        self.catalog = catalog
        st = catalog.stat()
        self.key = f"{st.st_mtime_ns}:{st.st_size}"
        self.d = {}
        if CACHE.exists():
            c = json.loads(CACHE.read_text(encoding="utf-8"))
            if c.get("key") == self.key:
                self.d = c["cards"]
        self.table = None

    def ensure(self, names) -> None:
        missing = [n for n in set(names) if n not in self.d and n not in BASIC]
        if not missing:
            return
        if self.table is None:
            self.table = CardFeatureTable(self.catalog, cardsfolder_zip=None)
            # The table is keyed by printed name; callers pass either that or a lowercased one (the card index).
            self.canon = {k.lower(): k for k in self.table._by_name}
            from mtg_embed.parse import oracle_text_only
            self.text = {str(c["name"]): oracle_text_only(c.get("segment", ""))
                         for c in json.loads(self.catalog.read_text(encoding="utf-8"))}
        for n in missing:
            f = self.table.features(self.canon.get(n.lower(), n))
            if f is None:
                self.d[n] = None
                continue
            ability = set()
            for cost in _COST.findall(self.text.get(self.canon.get(n.lower(), n), "")):
                ability |= {c for c in COLOURS if "{" + c + "}" in cost}
            self.d[n] = {"pips": {c: f.pips.get(c, 0) + f.hybrid_pips.get(c, 0) for c in COLOURS},
                         "ability": sorted(ability),
                         "produces": sorted(c for c in f.produces if c in COLOURS), "land": "land" in f.types}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps({"key": self.key, "cards": self.d}), encoding="utf-8")

    def pips(self, name: str) -> Counter:
        e = self.d.get(name)
        return Counter() if e is None or e["land"] else Counter(e["pips"])

    def ability_colours(self, name: str) -> set[str]:
        e = self.d.get(name)
        return set(e.get("ability", [])) if e is not None else set()

    def is_land(self, name: str) -> bool:
        e = self.d.get(name)
        return name in BASIC or (e is not None and e["land"])

    def sources(self, name: str) -> set[str]:
        if name in BASIC:
            return {BASIC[name]}
        e = self.d.get(name)
        return set(e["produces"]) if e is not None and e["land"] else set()


def top2_share(p: Counter) -> float | None:
    tot = sum(p.values())
    if tot == 0:
        return None
    return sum(v for _, v in p.most_common(2)) / tot


def top1_share(p: Counter) -> float | None:
    tot = sum(p.values())
    if tot == 0:
        return None
    return p.most_common(1)[0][1] / tot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "logs/deck_health.tsv")
    a = ap.parse_args()
    dump = a.work / f"g{a.gen:03d}" / "s0" / "dump"
    files = sorted(dump.glob("pod*_seat*.deck.txt"))
    if not files:
        raise SystemExit(f"no deck dumps in {dump}")
    t = Cards(a.catalog)
    dumps = [(f, *read_dump(f)) for f in files]
    t.ensure(n for _, main, pool in dumps for n in list(main) + pool)
    rows = {s: {"pool": [], "deck": [], "pool1": [], "deck1": [], "off": [], "inv": [], "lands": []} for s in SETS}
    for f, main, pool in dumps:
        pod = int(f.name.split("_")[0][3:])
        st = SETS[pod % len(SETS)]
        pp = Counter()
        for n in pool:
            pp.update(t.pips(n))
        dp, src, lands = Counter(), Counter(), 0
        for n, k in main.items():
            for c, v in t.pips(n).items():
                dp[c] += v * k
            s = t.sources(n)
            if t.is_land(n):
                lands += k
            for c in s:
                src[c] += k
        r = rows[st]
        if top2_share(pp) is not None:
            r["pool"].append(top2_share(pp))
        if top2_share(dp) is not None:
            r["deck"].append(top2_share(dp))
        if top1_share(pp) is not None:
            r["pool1"].append(top1_share(pp))
        if top1_share(dp) is not None:
            r["deck1"].append(top1_share(dp))
        used = {c for c in COLOURS if dp[c] > 0}
        for n in main:
            used |= t.ability_colours(n)
        r["off"].append(any(main[b] > 0 and c not in used for b, c in BASIC.items()))
        used = [c for c in COLOURS if dp[c] > 0]
        r["inv"].append(any(dp[x] > dp[y] and src[x] < src[y] for x in used for y in used))
        r["lands"].append(lands)
    header = "time\tgen\tset\tdecks\tpool_top2\tdeck_top2\toffcolour\tinverted\tlands\tpool_top1\tdeck_top1\n"
    new = not a.out.exists()
    if not new and a.out.read_text(encoding="utf-8").split("\n", 1)[0] + "\n" != header:
        raise SystemExit(f"{a.out} was written with other columns: give a new --out")
    with open(a.out, "a", encoding="utf-8") as fh:
        if new:
            fh.write(header)
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        for st in SETS:
            r = rows[st]
            line = (f"{time.strftime('%m-%d %H:%M')}\t{a.gen}\t{st}\t{len(r['off'])}\t{mean(r['pool']):.4f}\t"
                    f"{mean(r['deck']):.4f}\t{mean(r['off']):.4f}\t{mean(r['inv']):.4f}\t{mean(r['lands']):.2f}\t"
                    f"{mean(r['pool1']):.4f}\t{mean(r['deck1']):.4f}")
            fh.write(line + "\n")
            fh.flush()
            print(line.replace("\t", "  "), flush=True)


if __name__ == "__main__":
    main()
