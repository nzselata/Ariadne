"""Pull 17lands per-(card, expansion, event_type) aggregates from the /api/card_data endpoint.

*** THE ENDPOINT THAT ACTUALLY WORKS ***
    https://www.17lands.com/api/card_data?expansion={EXP}&event_type={EVT}&time_period=ALL_TIME
    -> {"copyright":..., "notes":..., "data":[ {name, avg_pick, avg_seen, ever_drawn_win_rate, ...} ]}
NOT `/card_ratings/data?...&format=...`, which returns every card with EVERY STATISTIC NULL no matter
what date parameters you pass (it silently looks like an empty window). The difference is the path
(`/api/card_data`) and the parameter name (`event_type`, not `format`). Found by reading
performance.getEntriesByType('resource') in the live page.

WHY THIS MATTERS BEYOND CONVENIENCE -- the CUBE expansions are here and are the cross-set bridge:
the S3 public dumps have no cube files at all, and reprint overlap between normal sets is far too
thin to calibrate set offsets (337 non-land cards span 2+ sets; the MEDIAN connected set-pair shares
exactly ONE card). A cube draws cards from all of Magic's history into ONE format, so every cube card
gets a value on a single common scale -- which is what lets MH3 and KHM cards be compared at all.
"Cube - Powered" alone returns hundreds of rated cards, including the whole Power Nine.

    python -m tools.fetch_17lands_cardstats                 # every expansion x event type
    python -m tools.fetch_17lands_cardstats --only-cubes
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request as urlreq
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://www.17lands.com/api/card_data"
FILTERS = "https://www.17lands.com/data/filters"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
CUBE_LIKE = ("Cube", "Chaos", "Remix")


def get_json(url, timeout=90):
    req = urlreq.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urlreq.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/card_stats_api.jsonl")
    ap.add_argument("--events", nargs="+", default=["PremierDraft", "TradDraft"])
    ap.add_argument("--only-cubes", action="store_true", help="only Cube/Chaos/Remix expansions")
    ap.add_argument("--expansions", nargs="+", default=None,
                    help="explicit expansion list (e.g. to re-pull ones that 403'd on a prior sweep)")
    ap.add_argument("--missing-from", type=Path, default=None,
                    help="only fetch expansions absent from this existing jsonl")
    ap.add_argument("--sleep", type=float, default=0.7, help="politeness delay between requests")
    args = ap.parse_args()

    f = get_json(FILTERS)
    expansions = args.expansions or f["expansions"]
    if args.only_cubes:
        expansions = [e for e in expansions if any(e.startswith(c) for c in CUBE_LIKE)]
    if args.missing_from and args.missing_from.exists():
        have = {json.loads(l)["expansion"] for l in args.missing_from.open(encoding="utf-8")}
        expansions = [e for e in expansions if e not in have]
        print(f"skipping {len(have)} expansions already in {args.missing_from.name}", flush=True)
    print(f"{len(expansions)} expansions x {len(args.events)} event types", flush=True)

    rows, kept, empty = [], 0, 0
    for i, exp in enumerate(expansions, 1):
        for evt in args.events:
            url = (f"{API}?expansion={urllib.parse.quote_plus(exp)}"
                   f"&event_type={urllib.parse.quote_plus(evt)}&time_period=ALL_TIME")
            try:
                payload = get_json(url)
            except Exception as e:
                print(f"  [{i}/{len(expansions)}] {exp:22s} {evt:13s} ERROR {type(e).__name__}", flush=True)
                continue
            data = payload.get("data") if isinstance(payload, dict) else payload
            if not data:
                empty += 1
                continue
            rated = 0
            for c in data:
                rec = {"expansion": exp, "event_type": evt, "card": c.get("name"),
                       "rarity": c.get("rarity"), "color": c.get("color"),
                       "ata": c.get("avg_pick"), "alsa": c.get("avg_seen"),
                       "n_seen": c.get("seen_count"), "n_picked": c.get("pick_count"),
                       "gih_wr": c.get("ever_drawn_win_rate"),
                       "n_gih": c.get("ever_drawn_game_count"),
                       "oh_wr": c.get("opening_hand_win_rate"),
                       "gd_wr": c.get("drawn_win_rate"),
                       "gnd_wr": c.get("never_drawn_win_rate"),
                       "n_gnd": c.get("never_drawn_game_count"),
                       "iwd": c.get("drawn_improvement_win_rate"),
                       "gp_wr": c.get("win_rate"), "n_gp": c.get("game_count"),
                       "play_rate": c.get("play_rate")}
                if rec["gih_wr"] is not None:
                    rated += 1
                rows.append(rec)
            kept += 1
            print(f"  [{i}/{len(expansions)}] {exp:22s} {evt:13s} {len(data):4d} cards, {rated:4d} rated",
                  flush=True)
            time.sleep(args.sleep)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"\n{kept} (expansion,event) combos with data, {empty} empty -> {len(rows)} rows -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
