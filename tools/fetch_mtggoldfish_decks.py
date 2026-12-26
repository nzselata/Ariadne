"""Which decks were played in a past constructed format? Fetch every MTGGoldfish tournament deck in a date window.

The companion to tools/fetch_mtgtop8_decks.py: MTGGoldfish often lists deeper than MTGTop8 (a Grand Prix's day-2
decks, an SCG Open's top 32, an MTGO PTQ's top 32), so the two are merged and de-duplicated downstream. Walks the
tournament search (format + date window), appends each tournament and each of its decks (placement, archetype,
player) as read, then saves each deck's plain-text download (main deck, a blank line, sideboard) to
<out>/decks/<deck_id>.txt. Every file is appended and flushed per row, and a rerun skips what is already on disk.

    .venv\\Scripts\\python.exe -m tools.fetch_mtggoldfish_decks --format standard --start 02/09/2015 \\
        --end 03/26/2015 --out data/constructed/std_frf_2015/mtggoldfish

Dates are mm/dd/yyyy, as MTGGoldfish takes them.
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.mtggoldfish.com"
UA = {"User-Agent": "Mozilla/5.0 (research; decklist archive)"}

T_ROW = re.compile(r"<td>(\d{4}-\d\d-\d\d)</td>\s*<td>\s*<a href=\"/tournament/(\d+)\">(.*?)</a>", re.S)
D_ROW = re.compile(r"<tr class='tournament-decklist-(?:odd|event)'>\s*<td class='text-end'>\s*(.*?)\s*</td>\s*"
                   r"<td>\s*<a href=\"/deck/(\d+)\">(.*?)</a>.*?<a href=\"/player/[^\"]*\">(.*?)</a>", re.S)


def get(url: str, delay: float) -> str:
    """One request, politely spaced; retried a few times on a network error. A 400/404 is an answer, not an error:
    the search answers 400 for a page past its last, so it returns "" at once."""
    for attempt in range(4):
        try:
            time.sleep(delay)
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return ""
            print(f"  retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
        except Exception as e:                       # a dropped connection must not lose the run
            print(f"  retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"giving up on {url}")


def text(s: str) -> str:
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", s)).split())


def appender(path: Path, header: str):
    fresh = not path.exists()
    f = path.open("a", encoding="utf-8")
    if fresh:
        f.write(header + "\n")
        f.flush()
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--format", default="standard")
    ap.add_argument("--start", required=True, help="mm/dd/yyyy, inclusive")
    ap.add_argument("--end", required=True, help="mm/dd/yyyy, inclusive")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--skip-name", default="",
                    help="a regular expression: tournaments whose name matches it are listed but their decks are not "
                         "fetched (e.g. MTGO dailies and leagues)")
    a = ap.parse_args()
    skip = re.compile(a.skip_name, re.I) if a.skip_name else None
    (a.out / "decks").mkdir(parents=True, exist_ok=True)

    # ---- the tournaments ----
    t_path = a.out / "tournaments.tsv"
    have_t = {l.split("\t")[0] for l in t_path.read_text(encoding="utf-8").splitlines()[1:]} if t_path.exists() else set()
    tf = appender(t_path, "tournament_id\tdate\tname")
    q = {"tournament_search[name]": "", "tournament_search[format]": a.format,
         "tournament_search[date_range]": f"{a.start} - {a.end}", "commit": "Search"}
    page = 1
    while True:
        h = get(f"{BASE}/tournament_searches/create?{urllib.parse.urlencode(dict(q, page=page))}", a.delay)
        rows = T_ROW.findall(h)
        new = [r for r in rows if r[1] not in have_t]
        for d, tid, name in new:
            have_t.add(tid)
            tf.write(f"{tid}\t{d}\t{text(name)}\n")
            tf.flush()
        print(f"tournament page {page}: {len(rows)} rows, {len(new)} new, {len(have_t)} listed", flush=True)
        if not rows or not new:
            break
        page += 1
    tf.close()
    tours = [l.split("\t") for l in t_path.read_text(encoding="utf-8").splitlines()[1:]]

    # ---- each tournament's decks ----
    i_path = a.out / "index.tsv"
    done_t = set()
    if i_path.exists():
        done_t = {l.split("\t")[1] for l in i_path.read_text(encoding="utf-8").splitlines()[1:]}
    done_mark = a.out / "tournaments_done.txt"
    done_t |= set(done_mark.read_text().split()) if done_mark.exists() else set()
    idx = appender(i_path, "deck_id\ttournament_id\tdate\ttournament\tplace\tdeck_name\tplayer")
    mark = done_mark.open("a", encoding="utf-8")
    for j, (tid, d, name) in enumerate(tours, 1):
        if tid in done_t:
            continue
        if skip is not None and skip.search(name):
            continue
        h = get(f"{BASE}/tournament/{tid}", a.delay)
        for place, did, dname, player in D_ROW.findall(h):
            idx.write(f"{did}\t{tid}\t{d}\t{name}\t{text(place)}\t{text(dname)}\t{text(player)}\n")
        idx.flush()
        mark.write(tid + "\n")                       # a tournament with no parsed rows is still done
        mark.flush()
        if j % 10 == 0 or j == len(tours):
            print(f"tournaments {j}/{len(tours)}", flush=True)
    idx.close()
    mark.close()

    # ---- each deck's list ----
    decks = [l.split("\t")[0] for l in i_path.read_text(encoding="utf-8").splitlines()[1:]]
    for k, did in enumerate(decks, 1):
        p = a.out / "decks" / f"{did}.txt"
        if p.exists() and p.stat().st_size > 0:
            continue
        body = get(f"{BASE}/deck/download/{did}", a.delay)
        if not body.strip():
            print(f"  deck {did}: no download", flush=True)
            continue
        tmp = p.with_suffix(".part")
        tmp.write_text(body, encoding="utf-8", newline="")     # exactly what the server sent
        tmp.replace(p)                               # a partial download never looks like a deck
        if k % 25 == 0 or k == len(decks):
            print(f"decks {k}/{len(decks)}", flush=True)
    print(f"done: {len(decks)} decks from {len(tours)} tournaments under {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
