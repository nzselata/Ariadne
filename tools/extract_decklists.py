"""Which cards are in each deck of decklists.txt (every MTGTop8 list to ~2020, one deck per line, each card written as
its rules text with its name replaced by "~")? Recover the lists as card names.

    split   stream the file once: each line's main deck and sideboard (split at "[SIDEBOARD]") as card segments
            (split at "[~]"). Every distinct segment gets an id the first time it is seen (segments.tsv, appended);
            each deck is one row of decks.tsv: line number, then main and side as id:copies lists.
    match   name every segment from data/catalog.json. The file's text is an older Oracle wording ("~ enters the
            battlefield") than the catalog's ("this creature enters"), so both sides are normalised (self-references to
            "~", "enters the battlefield" to "enters", whitespace dropped, lower case) and matched exactly; a segment
            left over is matched within its exact cost, type line and power/toughness to the catalog card whose text
            shares the most words, and its score is written so a weak match can be read and rejected. Basic lands
            (text-free in the catalog) are named by the mana they add.

Both stages write as they go, flushed per row, and resume: split skips the deck lines already in decks.tsv (the
segment ids are re-read from segments.tsv), match skips segments already named.

    .venv\\Scripts\\python.exe -m tools.extract_decklists split --src decklists.txt --out data/decklists
    .venv\\Scripts\\python.exe -m tools.extract_decklists match --out data/decklists
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIDE = "[SIDEBOARD]"
SEP = "[~]"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------- split

def split(src: Path, out: Path, every: int = 5000) -> None:
    out.mkdir(parents=True, exist_ok=True)
    seg_path, deck_path = out / "segments.tsv", out / "decks.tsv"
    ids: dict[str, int] = {}
    if seg_path.exists():
        for line in open(seg_path, encoding="utf-8"):
            k, s = line.rstrip("\n").split("\t", 1)
            if k != "id":
                ids[s] = int(k)
    done = 0
    if deck_path.exists():
        with open(deck_path, encoding="utf-8") as f:
            done = sum(1 for _ in f) - 1
    sf = open(seg_path, "a", encoding="utf-8", newline="\n")
    if sf.tell() == 0:
        sf.write("id\tsegment\n")
        sf.flush()
    df = open(deck_path, "a", encoding="utf-8", newline="\n")
    if df.tell() == 0:
        df.write("line\tmain\tside\n")
        df.flush()
    done = max(done, 0)
    log(f"split: {len(ids)} segments and {done} decks already on disk")
    t0 = time.time()
    n = 0
    with open(src, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if n <= done:
                continue
            main, _, side = line.partition(SIDE)
            parts = []
            for half in (main, side):
                cnt = Counter()
                for seg in half.split(SEP):
                    seg = " ".join(seg.split())
                    if not seg:
                        continue
                    k = ids.get(seg)
                    if k is None:
                        k = ids[seg] = len(ids)
                        sf.write(f"{k}\t{seg}\n")
                    cnt[k] += 1
                parts.append(",".join(f"{k}:{q}" for k, q in cnt.items()))
            sf.flush()
            df.write(f"{n}\t{parts[0]}\t{parts[1]}\n")
            df.flush()
            if n % every == 0:
                log(f"split: {n} decks, {len(ids)} distinct segments, {n / (time.time() - t0):.0f} decks/s")
    log(f"split: done, {n} decks, {len(ids)} distinct segments, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------------------- match

SELF = re.compile(r"\bthis (creature|land|artifact|enchantment|spell|aura|equipment|vehicle|planeswalker|permanent|"
                  r"card|saga|token|battle|class|case|room|siege)\b", re.I)
BASIC = {"{w}": "Plains", "{u}": "Island", "{b}": "Swamp", "{r}": "Mountain", "{g}": "Forest", "{c}": "Wastes"}


def older(text: str) -> str:
    """The wording differences between the file's Oracle text and the catalog's, removed from either side: reminder
    text (the file keeps it), "Tribal" (now "Kindred"), "enters the battlefield" (now "enters")."""
    t = re.sub(r"\([^()]*\)", " ", text).replace("−", "-")
    t = re.sub(r"\[\s*([+-]?)\s*(\d+|X)\s*\]", r"\1\2", t)     # loyalty costs: the file writes "[ + 2 ]"
    t = t.replace("Tribal", "Kindred").replace("’", "'")
    return re.sub(r"enters the battlefield", "enters", t, flags=re.I)


def norm(text: str) -> str:
    t = older(text).lower()
    t = re.sub(r"\s+", "", t)
    return t


def soft(text: str) -> str:
    """Lower case, self-references ~, the older "enters the battlefield" as "enters"; spaces kept (for words)."""
    return older(SELF.sub("~", text)).lower()


def fields(seg: str) -> list[str]:
    return [p.strip() for p in seg.split(" | ")]


def catalog_keys(c: dict) -> tuple[str, str, str]:
    """(full normalised segment, bucket key: cost|type|P/T, normalised text) of a catalog card, its name written ~."""
    name = c["name"]
    seg = c.get("segment") or ""
    faces = [name] + [x.strip() for x in name.split("//")] if "//" in name else [name]
    short = name.split(",")[0]
    f = fields(seg)
    t_at = 1 if f and "{" in f[0] and "—" not in f[0] else 0      # the type line keeps names (a planeswalker's type)
    for i in range(len(f)):
        if i == t_at:
            continue
        for nm in sorted(set(faces + [short]), key=len, reverse=True):
            if nm and len(nm) > 2:
                f[i] = f[i].replace(nm, "~")
    s = SELF.sub("~", " | ".join(f))
    return norm(s), bucket(s), soft(text_of(s))


def text_of(seg: str) -> str:
    f = fields(seg)
    return " ".join(f[2:-1] if len(f) > 3 else f[2:] if len(f) == 3 else f[1:])


def bucket(seg: str) -> str:
    f = fields(seg)
    cost = f[0] if f and "{" in f[0] and "—" not in f[0] and "Land" not in f[0] else ""
    typ = f[1] if cost and len(f) > 1 else f[0]
    pt = f[-1] if re.fullmatch(r"[\d*+X]+\s*/\s*[\d*+X]+", f[-1] or "") else ""
    return norm(cost) + "|" + norm(typ) + "|" + norm(pt)


def words(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9{}~+/]+", t.lower()))


def src_mtime(out: Path) -> float:
    """When the source file was written (its modification time): no card printed after it can be in it."""
    return (ROOT / "decklists.txt").stat().st_mtime


def match(out: Path) -> None:
    seg_path, name_path = out / "segments.tsv", out / "segment_names.tsv"
    segs = {}
    for line in open(seg_path, encoding="utf-8"):
        k, s = line.rstrip("\n").split("\t", 1)
        if k != "id":
            segs[int(k)] = s
    done = set()
    if name_path.exists():
        for line in open(name_path, encoding="utf-8"):
            k = line.split("\t", 1)[0]
            if k != "id":
                done.add(int(k))
    import datetime as dt
    from tools.merge_constructed_decks import first_printed, norm as name_key
    first = first_printed()
    cutoff = dt.date.fromtimestamp(src_mtime(out))
    far = dt.date(9999, 1, 1)
    cat = [c for c in json.load(open(ROOT / "data/catalog.json", encoding="utf-8")) if isinstance(c, dict) and c.get("name")]
    # *** CARDS WITH THE SAME TEXT ARE TOLD APART BY DATE. *** A name-free segment cannot separate cards whose cost,
    # type line, text and body are identical (an original dual and a later land of the same type); the file predates
    # every card printed after it was written, so among equals the earliest printing before the file wins.
    when = {c["name"]: first.get(name_key(c["name"]), far) for c in cat}
    cat = [c for c in cat if when[c["name"]] <= cutoff]
    cat.sort(key=lambda c: (when[c["name"]], c["name"]))
    exact, by_bucket = {}, defaultdict(list)
    for c in cat:
        full, b, t = catalog_keys(c)
        exact.setdefault(full, c["name"])
        by_bucket[b].append((c["name"], words(t)))
    log(f"match: {len(segs)} segments ({len(done)} already named), catalog {len(cat)} cards")
    fh = open(name_path, "a", encoding="utf-8", newline="\n")
    if fh.tell() == 0:
        fh.write("id\tname\thow\tscore\n")
        fh.flush()
    how = Counter()
    for k, s in sorted(segs.items()):
        if k in done:
            continue
        f = fields(s)
        name, h, score = "", "none", 0.0
        if f[0].startswith("Basic") and "Land" in f[0]:
            m = re.search(r"add (\{[wubrgc]\})", s.lower())
            if m and m.group(1) in BASIC:
                name, h, score = BASIC[m.group(1)], "basic", 1.0
        if not name:
            n = exact.get(norm(SELF.sub("~", s)))
            if n:
                name, h, score = n, "exact", 1.0
        if not name:
            ws = words(soft(text_of(s)))
            best = None
            for nm, cw in by_bucket.get(bucket(s), []):
                j = len(ws & cw) / max(len(ws | cw), 1)
                if best is None or j > best[0] + 1e-12:
                    best = (j, nm)
            if best is not None:
                score, name, h = best[0], best[1], "fuzzy"
        how[h] += 1
        fh.write(f"{k}\t{name}\t{h}\t{score:.3f}\n")
        fh.flush()
    log(f"match: done {dict(how)}")


# ------------------------------------------------------------------------------------------------------- classify

FAMILIES = ("Standard", "Extended", "Modern", "Legacy", "Vintage")     # narrowest first


def snapshots() -> dict[str, list[tuple]]:
    """Per format family, Forge's archived legality snapshots in date order: (effective date, name, sets, banned,
    restricted)."""
    import datetime as dt
    from tools.forge_paths import res
    out = {}
    for fam in FAMILIES:
        rows = []
        for f in sorted((res() / "formats" / "Archived" / fam).glob("*.txt")):
            kv = {}
            for line in f.read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    kv[k.strip()] = v.strip()
            if "Effective" not in kv or "Sets" not in kv:
                continue
            split_ = lambda s: {x.strip() for x in s.split(";") if x.strip()}
            rows.append((dt.date.fromisoformat(kv["Effective"]), kv.get("Name", f.stem),
                         {x.strip() for x in kv["Sets"].split(",") if x.strip()},
                         split_(kv.get("Banned", "")), split_(kv.get("Restricted", ""))))
        out[fam] = sorted(rows, key=lambda r: r[0])
    return out


def card_sets() -> tuple[dict[str, set[str]], dict[str, "object"]]:
    """norm(name) -> the set codes of every Forge edition printing it; and set code -> its release date."""
    import datetime as dt
    from tools.forge_paths import editions_dir
    from tools.merge_constructed_decks import norm as name_key
    sets, dates = defaultdict(set), {}
    for ed in editions_dir().glob("*.txt"):
        txt = ed.read_text(encoding="utf-8", errors="replace")
        # *** EVERY CODE OF AN EDITION. *** The format snapshots name some sets by an older code (Conflux is CON with
        # Code2 CFX, Commander 2011 CMD with Code2 COM), so a card is in a set under any of its codes.
        head = txt.split("[cards]", 1)[0]
        codes = re.findall(r"^(?:Code|Code2|Alias|ScryfallCode)=(\w+)", head, re.M)
        d = re.search(r"^Date=(\d{4}-\d{2}-\d{2})", head, re.M)
        if not codes:
            continue
        if d:
            for c in codes:
                dates.setdefault(c, dt.date.fromisoformat(d.group(1)))
        body = txt.split("[cards]", 1)[-1].split("\n[", 1)[0]
        for line in body.splitlines():
            m = re.match(r"\s*\S+\s+([CURMSLT])\s+(.+?)(?:\s+@.*)?$", line)
            if m:
                sets[name_key(m.group(2))].update(codes)
    return sets, dates


def classify(out: Path, cut_set: str) -> None:
    """Each deck's earliest possible date (its newest card's first printing), whether it lies before --cut-set's
    release, and for those its format: the narrowest family (Standard, Extended, Modern, Legacy, Vintage) whose
    snapshot in force on that date allows every card (by set, banned list, and restricted cards at one copy). Writes
    decks_meta.tsv (every deck) and decks_named.tsv (the kept decks, as card names)."""
    import bisect
    from tools.merge_constructed_decks import first_printed, norm as name_key
    names = {}
    for line in open(out / "segment_names.tsv", encoding="utf-8"):
        k, nm, how, _ = line.rstrip("\n").split("\t")
        if k != "id" and nm:
            names[k] = nm
    first = first_printed()
    sets, set_date = card_sets()
    cut = set_date[cut_set]
    snaps = snapshots()
    eff = {f: [r[0] for r in rows] for f, rows in snaps.items()}
    basics = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"}
    meta_path, named_path = out / "decks_meta.tsv", out / "decks_named.tsv"
    done = 0
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            done = max(sum(1 for _ in f) - 1, 0)
    mf = open(meta_path, "a", encoding="utf-8", newline="\n")
    nf = open(named_path, "a", encoding="utf-8", newline="\n")
    if mf.tell() == 0:
        mf.write("line\tdate\tnewest\tunnamed\tkept\tformat\tsnapshot\n")
        mf.flush()
    if nf.tell() == 0:
        nf.write("line\tformat\tsnapshot\tdate\tmain\tside\n")
        nf.flush()
    log(f"classify: cut before {cut_set} ({cut}); {done} decks already classified")
    kept, fam_n = 0, Counter()
    with open(out / "decks.tsv", encoding="utf-8") as f:
        next(f)
        for n, line in enumerate(f, 1):
            if n <= done:
                continue
            ln, m, s = line.rstrip("\n").split("\t")
            halves, unnamed = [], 0
            for part in (m, s):
                c = Counter()
                for x in part.split(",") if part else []:
                    k, q = x.split(":")
                    if k in names:
                        c[names[k]] += int(q)
                    else:
                        unnamed += int(q)
                halves.append(c)
            cards = (set(halves[0]) | set(halves[1])) - basics
            dates = [(first.get(name_key(c)), c) for c in cards]
            dates = [x for x in dates if x[0] is not None]
            d0, newest = max(dates) if dates else (None, "")
            keep = d0 is not None and d0 < cut
            fam_name, snap_name = "", ""
            if keep:
                total = halves[0] + halves[1]
                for fam in FAMILIES:
                    i = bisect.bisect_right(eff[fam], d0) - 1
                    if i < 0:
                        continue
                    _, sname, ssets, banned, restricted = snaps[fam][i]
                    if all(sets.get(name_key(c), set()) & ssets for c in cards) and not (cards & banned) \
                            and all(total[c] <= 1 for c in cards & restricted):
                        fam_name, snap_name = fam, sname
                        break
                kept += 1
                fam_n[fam_name or "none"] += 1
                enc = lambda c: ";".join(f"{k}:{q}" for k, q in sorted(c.items()))
                nf.write(f"{ln}\t{fam_name}\t{snap_name}\t{d0}\t{enc(halves[0])}\t{enc(halves[1])}\n")
                nf.flush()
            mf.write(f"{ln}\t{d0 or ''}\t{newest}\t{unnamed}\t{int(keep)}\t{fam_name}\t{snap_name}\n")
            mf.flush()
            if n % 20000 == 0:
                log(f"classify: {n} decks, {kept} kept, {dict(fam_n)}")
    log(f"classify: done, {kept} kept (this pass), {dict(fam_n)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["split", "match", "classify"])
    ap.add_argument("--src", type=Path, default=ROOT / "decklists.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "data/decklists")
    ap.add_argument("--cut-set", default="THS",
                    help="classify: keep only decks whose every card was first printed before this set's release")
    a = ap.parse_args()
    log("extract_decklists: " + json.dumps({k: str(v) for k, v in vars(a).items()}))
    if a.stage == "split":
        split(a.src, a.out)
    elif a.stage == "match":
        match(a.out)
    else:
        classify(a.out, a.cut_set)


if __name__ == "__main__":
    main()
