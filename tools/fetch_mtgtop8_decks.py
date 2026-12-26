"""Which decks were played in a past constructed format? Fetch every MTGTop8 deck in a date window, with its list.

Walks MTGTop8's deck search (format + date window, every competition level), appends one index row per deck as it is
read, then saves each deck's plain-text export (main deck, then `Sideboard`, MTGO style) to <out>/decks/<deck_id>.txt
and each event's page facts to events.tsv. Every file is appended and flushed per row, and a rerun skips what is
already on disk, so a killed fetch resumes where it stopped.

    .venv\\Scripts\\python.exe -m tools.fetch_mtgtop8_decks --format ST --start 09/02/2015 --end 26/03/2015 \\
        --out data/constructed/std_frf_2015/mtgtop8

Dates are dd/mm/yyyy, as MTGTop8 takes them. The search is a POST form whose pages are addressed by `current_page`.
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://mtgtop8.com/"
UA = {"User-Agent": "Mozilla/5.0 (research; decklist archive)"}

ROW = re.compile(
    r"<tr class=hover_tr>.*?deck_ref\[\d+\] value=(?P<deck>\d+)>.*?"
    r"<a href=event\?e=(?P<event>\d+)&d=\d+&f=\w+>(?P<name>.*?)</a>.*?"
    r"<a class=player href=search\?player=[^>]*>(?P<player>.*?)</a>.*?"
    r"<td class=S11><a href=event\?e=\d+&f=\w+>(?P<ename>.*?)</a></td>\s*"
    r"<td align=center>(?P<level>.*?)</td>\s*"
    r"<td class=S12 align=center>(?P<rank>.*?)</td>\s*"
    r"<td class=S11>(?P<date>.*?)</td>", re.S)


def get(url: str, data: dict | None = None, delay: float = 1.0) -> str:
    """One request, politely spaced; retried a few times on a network error."""
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    for attempt in range(4):
        try:
            time.sleep(delay)
            req = urllib.request.Request(url, data=body, headers=UA)
            return urllib.request.urlopen(req, timeout=60).read().decode("latin-1")
        except Exception as e:                       # a dropped connection must not lose the run
            print(f"  retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"giving up on {url}")


def level_of(cell: str) -> str:
    """The level column as the names of its star images (e.g. 'star,star,star' or 'bigstar')."""
    return ",".join(re.findall(r"/graph/(\w+)\.png", cell)) or html.unescape(re.sub("<[^>]+>", "", cell)).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--format", default="ST")
    ap.add_argument("--start", required=True, help="dd/mm/yyyy, inclusive")
    ap.add_argument("--end", required=True, help="dd/mm/yyyy, inclusive")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "decks").mkdir(exist_ok=True)

    form = {"format": a.format, "date_start": a.start, "date_end": a.end,
            "compet_check[P]": "1", "compet_check[M]": "1", "compet_check[C]": "1", "compet_check[R]": "1"}
    idx_path = a.out / "index.tsv"
    seen = set()
    if idx_path.exists():
        for line in idx_path.read_text(encoding="utf-8").split("\n")[1:]:
            if line:
                seen.add(line.split("\t")[0])
    fresh = not idx_path.exists()
    idx = idx_path.open("a", encoding="utf-8")
    if fresh:
        idx.write("deck_id\tevent_id\tdeck_name\tplayer\tevent\tlevel\trank\tdate\n")
        idx.flush()

    # ---- the index: page through the search until a page brings no deck not already listed ----
    page = 1
    while True:
        h = get(BASE + "search", dict(form, current_page=str(page)), a.delay)
        rows = list(ROW.finditer(h))
        new = 0
        for m in rows:
            if m["deck"] in seen:
                continue
            seen.add(m["deck"])
            new += 1
            f = [m["deck"], m["event"], m["name"], m["player"], m["ename"], level_of(m["level"]), m["rank"], m["date"]]
            idx.write("\t".join(html.unescape(re.sub("<[^>]+>", "", x)).strip().replace("\t", " ") for x in f) + "\n")
            idx.flush()
        total = re.search(r"(\d+) decks? match", h)
        print(f"page {page}: {len(rows)} rows, {new} new, {len(seen)} listed"
              f"{' of ' + total.group(1) if total else ''}", flush=True)
        if not rows or (new == 0 and page > 1):
            break
        page += 1
    idx.close()

    # ---- each deck's list, then each event's page ----
    # split on "\n" only: splitlines() also breaks on Unicode separators (U+0085) a deck or player name can hold, and
    # the halves would be read as rows, an event name landing in the event id column
    lines = [l for l in idx_path.read_text(encoding="utf-8").split("\n")[1:] if l]
    decks = [l.split("\t") for l in lines]
    for i, d in enumerate(decks, 1):
        p = a.out / "decks" / f"{d[0]}.txt"
        if p.exists() and p.stat().st_size > 0:
            continue
        txt = get(BASE + f"mtgo?d={d[0]}", None, a.delay)
        tmp = p.with_suffix(".part")
        tmp.write_text(txt, encoding="utf-8", newline="")      # exactly what the server sent
        tmp.replace(p)                               # a partial export never looks like a deck
        if i % 25 == 0 or i == len(decks):
            print(f"decks {i}/{len(decks)}", flush=True)

    ev_path = a.out / "events.tsv"
    have = set()
    if ev_path.exists():
        have = {l.split("\t")[0] for l in ev_path.read_text(encoding="utf-8").split("\n")[1:] if l}
    fresh = not ev_path.exists()
    ev = ev_path.open("a", encoding="utf-8")
    if fresh:
        ev.write("event_id\tname\tplayers\tdate\n")
        ev.flush()
    events = sorted({d[1] for d in decks} - have, key=int)
    for j, e in enumerate(events, 1):
        h = get(BASE + f"event?e={e}&f={a.format}", None, a.delay)
        name = re.search(r"<div class=event_title>(.*?)</div>", h, re.S)
        players = re.search(r"(\d+)\s+players", h)          # absent for small online events
        date = re.search(r"class=meta_arch.*?</div>\s*<div[^>]*>\s*(\d\d/\d\d/\d\d)", h, re.S)
        clean = lambda s: " ".join(html.unescape(re.sub("<[^>]+>", " ", s)).split()) if s else ""
        ev.write(f"{e}\t{clean(name.group(1) if name else '')}\t{players.group(1) if players else ''}\t"
                 f"{date.group(1) if date else ''}\n")
        ev.flush()
        if j % 10 == 0 or j == len(events):
            print(f"events {j}/{len(events)}", flush=True)
    print(f"done: {len(decks)} decks under {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
