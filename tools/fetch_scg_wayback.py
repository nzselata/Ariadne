"""Which decks did StarCityGames' old deck database hold (SCG events, and Wizards' Pro Tours, Grands Prix, PTQs and
Nationals, often deeper than a top 8)? Recover them from the Internet Archive's snapshots of its deck pages.

The live database's deck pages are built for browsers and are not fetched here; the archived pages of the old
database (sales.starcitygames.com/deckdatabase/displaydeck.php?DeckID=N) carry the full list as plain HTML.

    index   the Wayback CDX API's list of archived deck pages, one row per deck id (its newest 200 snapshot):
            <out>/index.tsv, appended per CDX page, with <out>/index_pages_done.txt so a killed run resumes at the
            next page.
    listings  every deck of the live old database's listings by event type (deck id, name, finish, player, event,
            format, date, location; no lists): the map that decides which archived pages to fetch.
    decks   each indexed deck in id order: the archived page as the archive sent it (<out>/html/<id>.html.gz) and its
            parse, one row of <out>/decks.tsv (date, event, finish, format, place, deck, player, main and side as
            name:copies). --workers threads fetch, each spacing its requests by --delay; a page on disk is parsed, never
            fetched again. Deck ids follow entry order, roughly the calendar, so the run stops after --stop-after
            consecutive decks dated on or after --cut.

    .venv\\Scripts\\python.exe -m tools.fetch_scg_wayback index --out data/decklists/scg
    .venv\\Scripts\\python.exe -m tools.fetch_scg_wayback decks --out data/decklists/scg
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (research; decklist archive)"}
CDX = ("http://web.archive.org/cdx/search/cdx?url=sales.starcitygames.com/deckdatabase/displaydeck.php"
       "&matchType=prefix&collapse=urlkey&filter=statuscode:200&fl=timestamp,original")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def get(url: str, timeout: float = 300.0, tries: int = 10) -> str:
    """One request, retried with a growing wait. The archive refuses connections when a client asks too often, so a
    refusal is a request to slow down: the waits grow to minutes before the run gives up."""
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read() \
                .decode("utf-8", "replace")
        except Exception as e:
            wait = min(30 * (attempt + 1), 300)
            log(f"retry {attempt + 1} in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def index(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    idx, done_p = out / "index.tsv", out / "index_pages_done.txt"
    seen = set()
    if idx.exists():
        for line in open(idx, encoding="utf-8"):
            k = line.split("\t", 1)[0]
            if k.isdigit():
                seen.add(int(k))
    done = {int(x) for x in done_p.read_text().split()} if done_p.exists() else set()
    n_pages = int(get(CDX.split("&fl=")[0] + "&showNumPages=true").strip())     # with fl= the count reads "- -"
    log(f"index: {n_pages} CDX pages, {len(done)} done, {len(seen)} deck ids on disk")
    fh = open(idx, "a", encoding="utf-8", newline="\n")
    if fh.tell() == 0:
        fh.write("deck_id\ttimestamp\toriginal\n")
        fh.flush()
    for p in range(n_pages):
        if p in done:
            continue
        t0 = time.time()
        new = 0
        for line in get(CDX + f"&page={p}").split("\n"):
            m = re.search(r"DeckID=(\d+)", line)
            if not m or int(m.group(1)) in seen:
                continue
            ts, orig = line.split(" ", 1)
            seen.add(int(m.group(1)))
            fh.write(f"{m.group(1)}\t{ts}\t{orig.strip()}\n")
            new += 1
        fh.flush()
        with open(done_p, "a") as d:
            d.write(f"{p}\n")
        log(f"index: page {p + 1}/{n_pages}: +{new} deck ids, {len(seen)} in all ({time.time() - t0:.0f}s)")
    log(f"index: done, {len(seen)} deck ids, range {min(seen)}..{max(seen)}")


CARD = re.compile(r"(\d+)\s*(?:&nbsp;|\s)*<a[^>]*singlesearch=[^>]*>([^<]+)</a>", re.I)
# the format is a few words ("Extended", "Kamigawa Block"): unbounded, the match starts at the title's "A Magic: the
# Gathering Deck" and swallows the page up to the real line
OLD_META = re.compile(r"\bAn? ([A-Z][\w.'-]*(?: [\w.'-]+){0,3}) deck, by (.{1,80}?) (\S+) place at an? (.{1,60}?) "
                      r"tournament(?: in (.{1,120}?))? on (\d{4}-\d{2}-\d{2})")
NEW_PLACED = re.compile(r"(\S+)\s+Place at (.+?) on (\d{1,2})/(\d{1,2})/(\d{4})", re.I)
COLS = ("deck_id", "date", "event", "finish", "format", "place", "deck", "player", "main", "side")


def flat(h: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", h)).split())


def parse(h: str) -> dict:
    """One archived deck page (either layout of the old database) as a row. The list is read only from the deck's own
    block: the page also links similar decks and other cards elsewhere."""
    row = {"date": "", "event": "", "finish": "", "format": "", "place": "", "deck": "", "player": ""}
    t = re.search(r"<title>(.*?)</title>", h, re.S | re.I)
    if t:
        m = re.match(r"(.*?), by (.*?)(?: - A Magic.*)?$", flat(t.group(1)))
        if m:
            row["deck"], row["player"] = m.group(1), m.group(2)
    m = OLD_META.search(flat(h))
    if m:
        row.update(format=m.group(1).removesuffix(" Magic"), finish=m.group(3), event=m.group(4), place=(m.group(5) or "").strip(),
                   date=m.group(6))
    else:
        pp = re.search(r'class="deck_played_placed">(.*?)</header>', h, re.S)
        fm = re.search(r'class="deck_format">(.*?)</div>', h, re.S)
        if pp:
            m = NEW_PLACED.search(flat(pp.group(1)))
            if m:
                row.update(finish=m.group(1), event=m.group(2),
                           date=f"{m.group(5)}-{int(m.group(3)):02d}-{int(m.group(4)):02d}")
        if fm:
            row["format"] = flat(fm.group(1))
    starts = [i for i in (h.find("Maindeck:"), h.find("deck_card_wrapper")) if i >= 0]
    if not starts:
        return dict(row, main="", side="")
    start = min(starts)
    ends = [i for i in (h.find("Apprentice Format", start), h.find("deck_social_buttons", start)) if i >= 0]
    block = h[start:min(ends) if ends else len(h)]
    sb = re.search(r"Sideboard", block)
    halves = (block[:sb.start()], block[sb.start():]) if sb else (block, "")
    enc = lambda part: ";".join(f"{html.unescape(n).strip()}:{q}" for q, n in CARD.findall(part))
    return dict(row, main=enc(halves[0]), side=enc(halves[1]))


def decks(out: Path, workers: int, delay: float, cut: str, stop_after: int) -> None:
    import gzip
    import threading
    from concurrent.futures import ThreadPoolExecutor
    rows = []
    for line in open(out / "index.tsv", encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0].isdigit():
            rows.append((int(f[0]), f[1], f[2]))
    rows.sort()
    (out / "html").mkdir(exist_ok=True)
    path = out / "decks.tsv"
    have = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            k = line.split("\t", 1)[0]
            if k.isdigit():
                have.add(int(k))
    fh = open(path, "a", encoding="utf-8", newline="\n")
    if fh.tell() == 0:
        fh.write("\t".join(COLS) + "\n")
        fh.flush()
    todo = [r for r in rows if r[0] not in have]
    log(f"decks: {len(rows)} indexed, {len(have)} parsed, {len(todo)} to go; {workers} workers, {delay}s apart")
    last: dict[int, float] = {}

    def page(r):
        did, ts, orig = r
        f = out / "html" / f"{did}.html.gz"
        if f.exists():
            return did, gzip.decompress(f.read_bytes()).decode("utf-8", "replace")
        me = threading.get_ident()
        wait = last.get(me, 0.0) + delay - time.time()
        if wait > 0:
            time.sleep(wait)
        h = get(f"http://web.archive.org/web/{ts}id_/{orig}", timeout=120)
        last[me] = time.time()
        tmp = f.with_suffix(".part")
        tmp.write_bytes(gzip.compress(h.encode("utf-8")))
        tmp.replace(f)                               # a partial page never looks fetched
        return did, h

    late, n, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        for k in range(0, len(todo), 50):
            chunk = todo[k:k + 50]
            for did, h in ex.map(page, chunk):
                r = parse(h)
                fh.write("\t".join([str(did)] + [r[c].replace("\t", " ") for c in COLS[1:]]) + "\n")
                fh.flush()
                n += 1
                if r["date"]:
                    late = late + 1 if r["date"] >= cut else 0
            log(f"decks: {n}/{len(todo)} ({n / (time.time() - t0):.1f}/s), last id {chunk[-1][0]}, "
                f"{late} consecutive on or after {cut}")
            if late >= stop_after:
                log(f"decks: stopped, {late} consecutive decks dated on or after {cut}")
                break
    log("decks: done")


EVENT_TYPES = ("Pro_Tour", "Grand_Prix", "Worlds", "World_Championship", "Nationals", "Magic_Online_Championship",
               "Grand_Prix_Trial", "Pro_Tour_Qualifier", "Regionals", "States",
               # the SCG Open series' slug is not known; candidates that 404 are skipped
               "StarCityGames.com_Open_Series", "StarCityGames_Open_Series", "SCG_Open_Series", "Open_Series",
               "StarCityGames.com_Open", "SCG_Open", "StarCityGames.com_Invitational", "SCG_Invitational")
LIST_COLS = ("deck_id", "deck", "finish", "player", "event", "format", "date", "location", "event_type")


def listings(out: Path, delay: float) -> None:
    """Every deck of the live old database's listings by event type (served as plain HTML, 25 rows a page, no
    decklists): <out>/listings.tsv, appended per page, <out>/listings_done.txt one line per finished event type."""
    import urllib.error
    import urllib.parse
    out.mkdir(parents=True, exist_ok=True)
    path, done_p = out / "listings.tsv", out / "listings_done.txt"
    have = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            k = line.split("\t", 1)[0]
            if k.isdigit():
                have.add(int(k))
    done = set(done_p.read_text(encoding="utf-8").split()) if done_p.exists() else set()
    fh = open(path, "a", encoding="utf-8", newline="\n")
    if fh.tell() == 0:
        fh.write("\t".join(LIST_COLS) + "\n")
        fh.flush()
    cell = re.compile(r'<td class="deckdbbody2?"[^>]*>(.*?)</td>', re.S)
    for et in EVENT_TYPES:
        if et in done:
            continue
        page, n, total = 1, 0, None
        while True:
            u = f"https://old.starcitygames.com/decks/{urllib.parse.quote(et, safe='_.')}/0000-00-00___0_0/{page}"
            try:
                time.sleep(delay)
                h = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read() \
                    .decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    log(f"listings: {et}: no such event type")
                    break
                raise
            if total is None:
                m = re.search(r"([\d,]+) Magic decks", h)
                total = m.group(1) if m else "?"
            chunks = re.split(r'<a href="https://old\.starcitygames\.com/decks/(\d+)">', h)[1:]
            rows = 0
            for did, body in zip(chunks[0::2], chunks[1::2]):
                name = flat(body.split("</a>", 1)[0])
                fin = re.search(r'finish_display_\d+">(.*?)</span>', body)
                tds = [flat(x) for x in cell.findall(body)][1:6]     # the first cell is the finish, read above
                if not fin or len(tds) < 5:
                    continue
                rows += 1
                if int(did) in have:
                    continue
                have.add(int(did))
                fh.write("\t".join([did, name, flat(fin.group(1))] + [x.replace("\t", " ") for x in tds] + [et]) + "\n")
                n += 1
            fh.flush()
            if rows == 0:
                break
            if page % 20 == 0:
                log(f"listings: {et} page {page}, {n} new decks (of {total})")
            page += 1
        if total is not None or page > 1:
            with open(done_p, "a", encoding="utf-8") as d:
                d.write(et + "\n")
        log(f"listings: {et} done, {n} new decks (listing says {total})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["index", "listings", "decks"])
    ap.add_argument("--out", type=Path, default=ROOT / "data/decklists/scg")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--delay", type=float, default=1.0, help="decks: seconds between one worker's requests")
    ap.add_argument("--cut", default="2013-09-27", help="decks: the date the run stops after (THS's release)")
    ap.add_argument("--stop-after", type=int, default=1000,
                    help="decks: stop after this many consecutive decks dated on or after --cut")
    a = ap.parse_args()
    log("fetch_scg_wayback: " + json.dumps({k: str(v) for k, v in vars(a).items()}))
    if a.stage == "index":
        index(a.out)
    elif a.stage == "listings":
        listings(a.out, a.delay)
    else:
        decks(a.out, a.workers, a.delay, a.cut, a.stop_after)


if __name__ == "__main__":
    main()
