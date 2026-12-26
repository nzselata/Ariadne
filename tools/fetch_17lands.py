"""Download the 17lands public datasets (human draft+play data) to data/17lands/.

WHY: everything upstream of this was measured through Forge, which stacks two independent error
sources -- it DRAFTS badly (its cube ranking file is literal raw-power order, so it takes Black Lotus
first regardless of fit, producing decks that lose more than they win) and it PLAYS complex cards
badly. 17lands data is humans
doing both, at a volume Forge self-play cannot reach.

Files (public, no auth):
  {BASE}/game_data/game_data_public.{SET}.{FORMAT}.csv.gz    -- one row per GAME (has the drawn/
      opening-hand card columns needed to compute GIH win rates ourselves)
  {BASE}/draft_data/draft_data_public.{SET}.{FORMAT}.csv.gz  -- one row per PICK (pick order / ATA /
      ALSA: human EVALUATION, confound-free, and the signal that would rate Black Lotus correctly)

NOTE the card_ratings API (www.17lands.com/card_ratings/data) is NOT usable -- it returns card
metadata with every statistic null regardless of date window. Compute aggregates from these CSVs.

Resumable: complete files (size == Content-Length) are skipped, partial files resume via HTTP Range.

    python -m tools.fetch_17lands --kinds game_data            # start here
    python -m tools.fetch_17lands                              # everything
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request as urlreq
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://17lands-public.s3.amazonaws.com/analysis_data"

SETS = ("MSH SOS TMT ECL TLA OM1 EOE FIN TDM DFT PIO FDN DSK BLB MH3 OTJ MKM LCI WOE LTR MOM MAT "
        "SIR ONE BRO DMU HBG SNC NEO DBL VOW MID AFR STX KHM KLR ZNR AKR M21 IKO THB ELD M20 WAR "
        "M19 DOM RIX GRN RNA KTK XLN").split()
# cube/special expansions are listed by 17lands but carry almost no data (Cube - Powered has ~351
# card-games all-time, every win rate below their reporting threshold) -- included for completeness.
EXTRA = ["Cube", "Cube - Powered", "Cube - Planar", "Chaos", "Remix - Artifacts"]
KINDS = {"game_data": "game_data_public", "draft_data": "draft_data_public"}
FORMATS = ["PremierDraft", "TradDraft", "Sealed", "QuickDraft"]


def head(url):
    try:
        r = urlreq.urlopen(urlreq.Request(url, method="HEAD"), timeout=30)
        return int(r.headers.get("Content-Length", 0))
    except Exception:
        return 0


def fetch(url, dest: Path, expect: int, retries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if expect and have == expect:
        return "skip", have
    for attempt in range(retries):
        try:
            req = urlreq.Request(url)
            mode = "wb"
            if have and expect and have < expect:
                req.add_header("Range", f"bytes={have}-")
                mode = "ab"
            with urlreq.urlopen(req, timeout=120) as r, dest.open(mode) as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            got = dest.stat().st_size
            if not expect or got == expect:
                return ("resume" if mode == "ab" else "new"), got
            have = got
        except Exception as e:
            if attempt == retries - 1:
                return f"FAIL {type(e).__name__}", dest.stat().st_size if dest.exists() else 0
            time.sleep(2 * (attempt + 1))
            have = dest.stat().st_size if dest.exists() else 0
    return "FAIL", have


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    ap.add_argument("--formats", nargs="+", default=["PremierDraft", "TradDraft"], choices=FORMATS)
    ap.add_argument("--sets", nargs="+", default=None, help="default: all known expansions")
    ap.add_argument("--include-extra", action="store_true", help="also try cube/chaos expansions")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads (be polite)")
    ap.add_argument("--probe-only", action="store_true", help="only report what exists and how big")
    args = ap.parse_args()

    sets = args.sets or (SETS + (EXTRA if args.include_extra else []))
    jobs = []
    for kind in args.kinds:
        for s in sets:
            for f in args.formats:
                name = f"{KINDS[kind]}.{s}.{f}.csv.gz"
                jobs.append((kind, s, f, f"{BASE}/{kind}/{name}", args.out / kind / name))

    print(f"probing {len(jobs)} candidate files...", flush=True)
    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(lambda j: head(j[3]), jobs))
    live = [(j, sz) for j, sz in zip(jobs, sizes) if sz > 0]
    total = sum(sz for _, sz in live)
    print(f"{len(live)} files exist, {total/2**30:.2f} GB compressed", flush=True)
    if args.probe_only:
        for (kind, s, f, url, dest), sz in sorted(live, key=lambda x: -x[1])[:20]:
            print(f"  {kind:10s} {s:6s} {f:13s} {sz/2**20:8.1f} MB")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    done = {"new": 0, "skip": 0, "resume": 0, "fail": 0}
    got_bytes = [0]
    t0 = time.time()

    def work(item):
        (kind, s, f, url, dest), sz = item
        status, n = fetch(url, dest, sz)
        got_bytes[0] += n
        key = "fail" if status.startswith("FAIL") else status
        done[key] = done.get(key, 0) + 1
        el = time.time() - t0
        print(f"[{sum(done.values()):3d}/{len(live)}] {status:8s} {kind:10s} {s:6s} {f:13s} "
              f"{n/2**20:8.1f} MB  ({got_bytes[0]/2**30:.2f} GB, {el/60:.1f} min)", flush=True)
        return (kind, s, f, str(dest), n, status)

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(work, live))

    man = args.out / "manifest.json"
    man.write_text(json.dumps([
        {"kind": k, "set": s, "format": f, "path": p, "bytes": n, "status": st}
        for k, s, f, p, n, st in results], indent=1), encoding="utf-8")
    print(f"\ndone: {done}  -> {man}", flush=True)
    if done.get("fail"):
        print("some files failed; re-run to resume (complete files are skipped)", file=sys.stderr)


if __name__ == "__main__":
    main()
