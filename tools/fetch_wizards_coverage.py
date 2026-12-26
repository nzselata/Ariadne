"""Which decklists did Wizards' own event coverage publish before THS (Pro Tours, Worlds, Nationals, Grands Prix;
often every deck above a record, not only a top 8)? Recover them from the Internet Archive's snapshots of
wizards.com's coverage pages.

    index   the Wayback CDX API's archived pages under each coverage URL family whose address names decks
            (<out>/index.tsv: one row per page, its newest 200 snapshot), appended per CDX page with
            <out>/index_done.txt so a killed run resumes. A page of decklists usually holds many decks, so this
            index is what decides whether the archive is worth fetching.

    .venv\\Scripts\\python.exe -m tools.fetch_wizards_coverage index --out data/decklists/wizards
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (research; decklist archive)"}
FAMILIES = ("www.wizards.com/Magic/Magazine/Article.aspx?x=mtg/daily/eventcoverage/",
            "www.wizards.com/default.asp?x=mtgevent/",
            "www.wizards.com/magic/magazine/article.aspx?x=mtg/daily/eventcoverage/")
DECKISH = re.compile(r"deck|t8|top8|18pt|18points|decklist", re.I)


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def get(url: str, timeout: float = 300.0, tries: int = 10) -> str:
    """One request, retried with a growing wait: the archive answers 503 or refuses connections when busy or when a
    client asks too often, and either is a request to slow down."""
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read() \
                .decode("utf-8", "replace")
        except Exception as e:
            wait = min(30 * (attempt + 1), 300)
            log(f"retry {attempt + 1} in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def index(out: Path, delay: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    idx, done_p = out / "index.tsv", out / "index_done.txt"
    seen = set()
    if idx.exists():
        seen = {l.split("\t")[2].rstrip("\n").lower() for l in open(idx, encoding="utf-8") if l[0].isdigit()}
    done = set(done_p.read_text(encoding="utf-8").split("\n")) if done_p.exists() else set()
    fh = open(idx, "a", encoding="utf-8", newline="\n")
    if fh.tell() == 0:
        fh.write("timestamp\tfamily\toriginal\n")
        fh.flush()
    for fam in FAMILIES:
        base = (f"http://web.archive.org/cdx/search/cdx?url={fam}&matchType=prefix&collapse=urlkey"
                f"&filter=statuscode:200")
        n = int(get(base + "&showNumPages=true").strip() or 0)
        log(f"index: {fam}: {n} CDX pages")
        for p in range(n):
            key = f"{fam}|{p}"
            if key in done:
                continue
            time.sleep(delay)
            new = 0
            for line in get(base + f"&fl=timestamp,original&page={p}").split("\n"):
                if " " not in line:
                    continue
                ts, orig = line.split(" ", 1)
                orig = orig.strip()
                if not DECKISH.search(orig) or orig.lower() in seen:
                    continue
                seen.add(orig.lower())
                fh.write(f"{ts}\t{fam}\t{orig}\n")
                new += 1
            fh.flush()
            with open(done_p, "a", encoding="utf-8") as d:
                d.write(key + "\n")
            log(f"index: {fam} page {p + 1}/{n}: +{new} deck pages, {len(seen)} in all")
    log(f"index: done, {len(seen)} deck pages")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["index"])
    ap.add_argument("--out", type=Path, default=ROOT / "data/decklists/wizards")
    ap.add_argument("--delay", type=float, default=5.0, help="seconds between CDX pages")
    a = ap.parse_args()
    log("fetch_wizards_coverage: " + json.dumps({k: str(v) for k, v in vars(a).items()}))
    index(a.out, a.delay)


if __name__ == "__main__":
    main()
