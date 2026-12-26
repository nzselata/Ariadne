"""Which two-card combos does Commander Spellbook list? (the ground truth the loop finder and its sweep ranker are scored on)

Pages through the public Commander Spellbook API (backend.commanderspellbook.com/variants, query ``cards=2``) and
appends one JSON line per combo variant to --out, flushed per line: its id, the two cards (name, the zones they start
in, any state the card must be in), what it produces, what else it requires, the mana it needs, its prerequisites and
its format legalities. A rerun skips the variants already in --out and continues from where the file ends, so a
killed fetch resumes.

    .venv/Scripts/python.exe -m tools.fetch_spellbook_combos --out data/loops/spellbook_2card.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://backend.commanderspellbook.com/variants/"


def slim(v: dict) -> dict:
    """The fields the finder and the ranker read; images, prices and salt are dropped."""
    return {
        "id": v.get("id"),
        "cards": [{
            "name": u["card"]["name"],
            "type_line": u["card"].get("typeLine", ""),
            "zones": u.get("zoneLocations", []),
            "battlefield_state": u.get("battlefieldCardState", ""),
            "graveyard_state": u.get("graveyardCardState", ""),
            "exile_state": u.get("exileCardState", ""),
            "library_state": u.get("libraryCardState", ""),
            "must_be_commander": u.get("mustBeCommander", False),
        } for u in v.get("uses", [])],
        "requires": [r.get("template", {}).get("name", "") for r in v.get("requires", [])],
        "produces": [p["feature"]["name"] for p in v.get("produces", [])],
        "mana_needed": v.get("manaNeeded", ""),
        "mana_value_needed": v.get("manaValueNeeded"),
        "easy_prerequisites": v.get("easyPrerequisites", ""),
        "notable_prerequisites": v.get("notablePrerequisites", ""),
        "legalities": v.get("legalities", {}),
        "popularity": v.get("popularity"),
        "status": v.get("status"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--page", type=int, default=100)
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between requests (a shared public API)")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    have: set = set()
    if a.out.exists():
        with open(a.out, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    have.add(json.loads(ln)["id"])
    offset = len(have)
    print(f"{len(have)} variants already in {a.out}; continuing at offset {offset}", flush=True)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as out:
        while True:
            q = urllib.parse.urlencode({"format": "json", "q": "cards=2", "ordering": "id", "limit": a.page,
                                        "offset": offset})
            req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "mtg-loopfinder/1 (research)"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        page = json.load(r)
                    break
                except Exception as e:  # noqa: BLE001  a transient network error is retried, then raised
                    if attempt == 4:
                        raise
                    print(f"  offset {offset}: {e}; retrying", flush=True)
                    time.sleep(5 * (attempt + 1))
            results = page.get("results", [])
            added = 0
            for v in results:
                if v.get("id") in have:
                    continue
                if len(v.get("uses", [])) != 2:
                    continue
                have.add(v["id"])
                out.write(json.dumps(slim(v), ensure_ascii=False) + "\n")
                out.flush()
                added += 1
            offset += len(results)
            print(f"offset {offset}: +{added}, {len(have)} total, {time.time() - t0:.0f}s", flush=True)
            if not page.get("next") or not results:
                break
            time.sleep(a.pause)
    print(f"done: {len(have)} two-card variants in {a.out}", flush=True)


if __name__ == "__main__":
    main()
