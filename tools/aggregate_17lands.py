"""Aggregate the 17lands public CSVs into per-(card, set, format) statistics.

Produces BOTH targets the embedding will be trained on:

  PERFORMANCE (from game_data, one row per game):
    gih_wr   -- win rate in games where the card was in the opening hand or drawn ("games in hand"),
                the standard 17lands card-quality metric
    gnd_wr   -- win rate in games where it was in the DECK but never seen
    iwd      -- gih_wr - gnd_wr, "improvement when drawn". This is a WITHIN-DECK-POOL contrast, so it
                cancels most deck-quality confounding -- the exact failure mode that made Forge's
                Power Nine rank in the bottom third.
    deck_wr  -- win rate of every game where the card was in the deck at all (confounded, for ref)

  EVALUATION (from draft_data, one row per pick):
    ata      -- average taken at (mean pick number when taken): how early humans take it
    alsa     -- average last seen at: how long it survives in the pack
    Human evaluation is confound-free w.r.t. deck quality and is the signal that correctly rates
    a bomb as a bomb regardless of whether the drafter built around it.

Card columns are per-set (each file has its own ~270 cards x 5 prefixes). Names containing commas are
CSV-quoted, so csv.DictReader is mandatory -- a naive split(',') shreds "Altanak, the Thrice-Called".

    python -m tools.aggregate_17lands --kinds game_data draft_data
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
csv.field_size_limit(1 << 24)


def agg_game_file(path: Path, chunk_rows: int = 16000):
    """-> ({card: counters}, n_games) for one game_data file, vectorised with numpy.

    Fast path: the 18 metadata columns come first and every card column after them is a small
    integer, and data rows contain no embedded commas (checked against the header comma count),
    so we can `split(',')` and slice the numeric tail wholesale instead of
    doing ~1400 dict lookups per row. Header parsing still uses csv.reader because card NAMES are
    quoted when they contain commas ("Altanak, the Thrice-Called").
    """
    import numpy as np
    st = {}
    ngames = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        hdr = next(csv.reader(fh))
        pref = ("deck_", "opening_hand_", "drawn_", "tutored_")
        card_cols = [i for i, h in enumerate(hdr) if h.startswith(pref + ("sideboard_",))]
        if not card_cols:
            return {}, 0
        # the card block is contiguous but is FOLLOWED by float columns
        # (user_n_games_bucket, user_game_win_rate_bucket) -- slice to the block or int cast fails.
        first, last = min(card_cols), max(card_cols)
        won_i = hdr.index("won")
        idx = {p: {} for p in pref}
        for i, h in enumerate(hdr):
            for p in pref:
                if h.startswith(p):
                    idx[p][h[len(p):]] = i - first
        # Require deck_/opening_hand_/drawn_; TUTORED IS OPTIONAL -- some sets omit a card's column
        # (AFR's "+2 Mace" has no opening_hand_) and some sets have NO tutored_ columns at all
        # (AFR). Intersecting on tutored_ would silently yield zero cards.
        cards = sorted(set(idx["deck_"]) & set(idx["opening_hand_"]) & set(idx["drawn_"]))
        di = np.array([idx["deck_"][c] for c in cards], dtype=np.int64)
        oi = np.array([idx["opening_hand_"][c] for c in cards], dtype=np.int64)
        ri = np.array([idx["drawn_"][c] for c in cards], dtype=np.int64)
        has_tu = all(c in idx["tutored_"] for c in cards) and bool(idx["tutored_"])
        ti = np.array([idx["tutored_"][c] for c in cards], dtype=np.int64) if has_tu else None
        if not cards:
            return {}, 0
        acc = {k: np.zeros(len(cards), np.int64) for k in
               ("deck_n", "deck_w", "gih_n", "gih_w", "gnd_n", "gnd_w", "oh_n", "oh_w")}

        # Parse the numeric card block with np.fromstring (C speed). Building a numpy UNICODE array
        # of the split row instead costs a fixed-width dtype's worth of memory per cell, on the
        # order of GB per chunk, and thrashes -- do not go back to that.
        ncard = last - first + 1
        n_after = len(hdr) - 1 - last
        buf = np.empty((chunk_rows, ncard), np.float32)
        won_buf = np.empty(chunk_rows, bool)
        k = 0

        def flush(k):
            if not k:
                return
            a = buf[:k]
            w = won_buf[:k][:, None]
            deck = a[:, di] > 0
            tot = a[:, oi] + a[:, ri]
            if ti is not None:
                tot = tot + a[:, ti]
            seen = tot > 0
            oh = a[:, oi] > 0
            acc["deck_n"] += deck.sum(0);             acc["deck_w"] += (deck & w).sum(0)
            g = deck & seen;   acc["gih_n"] += g.sum(0);  acc["gih_w"] += (g & w).sum(0)
            nd = deck & ~seen; acc["gnd_n"] += nd.sum(0); acc["gnd_w"] += (nd & w).sum(0)
            o = deck & oh;     acc["oh_n"] += o.sum(0);   acc["oh_w"] += (o & w).sum(0)

        for line in fh:
            pos = -1
            try:
                for _ in range(first):
                    pos = line.index(",", pos + 1)
                end = len(line)
                for _ in range(n_after):
                    end = line.rindex(",", 0, end)
                row = np.fromstring(line[pos + 1:end], dtype=np.float32, sep=",")
                if row.shape[0] != ncard:
                    continue
                buf[k] = row
                # line[:pos] is exactly the metadata columns (won_i < first), so this split is 18-wide
                won_buf[k] = line[:pos].split(",")[won_i] == "True"
            except (ValueError, IndexError):
                continue
            k += 1
            ngames += 1
            if k >= chunk_rows:
                flush(k); k = 0
        flush(k)
    for j, c in enumerate(cards):
        st[c] = {k: int(v[j]) for k, v in acc.items()}
    return st, ngames


def agg_draft_file(path: Path, chunk_rows: int = 20000):
    """-> ({card: {'taken_n','taken_sum','seen_n','seen_sum'}}, n_picks) for one draft_data file.

    taken_* -> ATA (average taken at): how early humans PICK it. Confound-free w.r.t. deck quality,
               unlike any win-rate metric, and the signal that rates a bomb as a bomb regardless of
               whether the drafter built around it.
    seen_*  -> average pick number at which the card was still sitting in a pack (a "how long does it
               wheel" signal, close to 17lands' ALSA; true ALSA needs per-draft last-seen tracking).

    Same np.fromstring fast path as agg_game_file -- pack_card_* is a contiguous numeric block.
    """
    import numpy as np
    st = {}
    npicks = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        hdr = next(csv.reader(fh))
        pk = [i for i, h in enumerate(hdr) if h.startswith("pack_card_")]
        if not pk:
            return {}, 0
        first, last = min(pk), max(pk)
        cards = [hdr[i][len("pack_card_"):] for i in range(first, last + 1)]
        pick_i, pn_i = hdr.index("pick"), hdr.index("pick_number")
        n_after = len(hdr) - 1 - last
        seen_n = np.zeros(len(cards), np.int64)
        seen_sum = np.zeros(len(cards), np.float64)
        taken = defaultdict(lambda: [0, 0.0])
        buf = np.empty((chunk_rows, len(cards)), np.float32)
        pnb = np.empty(chunk_rows, np.float32)
        k = 0

        def flush(k):
            if not k:
                return
            m = buf[:k] > 0
            seen_n[:] += m.sum(0)
            seen_sum[:] += (m * pnb[:k][:, None]).sum(0)

        for line in fh:
            pos = -1
            try:
                for _ in range(first):
                    pos = line.index(",", pos + 1)
                end = len(line)
                for _ in range(n_after):
                    end = line.rindex(",", 0, end)
                row = np.fromstring(line[pos + 1:end], dtype=np.float32, sep=",")
                if row.shape[0] != len(cards):
                    continue
                meta = line[:pos].split(",")
                pn = float(meta[pn_i] or 0) + 1.0
                p = meta[pick_i]
                if p:
                    t = taken[p]; t[0] += 1; t[1] += pn
                buf[k] = row; pnb[k] = pn
            except (ValueError, IndexError):
                continue
            k += 1
            npicks += 1
            if k >= chunk_rows:
                flush(k); k = 0
        flush(k)
    for j, c in enumerate(cards):
        if seen_n[j] or c in taken:
            st[c] = {"seen_n": int(seen_n[j]), "seen_sum": float(seen_sum[j]),
                     "taken_n": taken.get(c, [0, 0.0])[0], "taken_sum": taken.get(c, [0, 0.0])[1]}
    return st, npicks


def _one(job):
    """Process a single CSV and CACHE the result. Runs in a worker process.

    Per-file caching is what makes a 125-file / multi-hour sweep survivable: the first version of
    this script only wrote output after every file finished, so one bad file (or one stray kill)
    threw away hours of work. A cached file is skipped on the next run, so re-running is free.
    """
    kind, f, cache_dir = job
    parts = f.name.split(".")
    expo, fmt = parts[-4], parts[-3]
    cf = cache_dir / f"{kind}.{expo}.{fmt}.json"
    if cf.exists():
        try:
            return kind, expo, fmt, json.loads(cf.read_text(encoding="utf-8")), -1, None
        except Exception:
            pass  # corrupt cache -> recompute
    try:
        st, n = (agg_game_file(f) if kind == "game_data" else agg_draft_file(f))
    except Exception as e:
        return kind, expo, fmt, {}, 0, f"{type(e).__name__}: {e}"
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(st), encoding="utf-8")
    return kind, expo, fmt, st, n, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/17lands")
    ap.add_argument("--out", type=Path, default=ROOT / "data/17lands/card_stats.jsonl")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/17lands/_agg_cache")
    ap.add_argument("--kinds", nargs="+", default=["game_data", "draft_data"])
    ap.add_argument("--formats", nargs="+", default=["PremierDraft", "TradDraft"])
    ap.add_argument("--workers", type=int, default=6,
                    help="parallel files. Each worker holds a chunk buffer; the job is CPU-bound on gzip+numpy, so keep this <= cores-2.")
    ap.add_argument("--limit-files", type=int, default=0, help="debug: only process N files per kind")
    args = ap.parse_args()

    jobs = []
    for kind in args.kinds:
        files = sorted((args.data / kind).glob("*.csv.gz"))
        files = [f for f in files if any(f".{fmt}." in f.name for fmt in args.formats)]
        if args.limit_files:
            files = files[:args.limit_files]
        jobs += [(kind, f, args.cache) for f in files]

    cached = sum(1 for k, f, c in jobs
                 if (c / f"{k}.{f.name.split('.')[-4]}.{f.name.split('.')[-3]}.json").exists())
    print(f"{len(jobs)} files ({cached} already cached), {args.workers} workers", flush=True)

    out = defaultdict(dict)   # (set, format) -> card -> stats
    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for kind, expo, fmt, st, n, err in ex.map(_one, jobs):
            done += 1
            if err:
                print(f"  [{done}/{len(jobs)}] {kind:10s} {expo:6s} {fmt:13s} FAILED {err}", flush=True)
                continue
            for card, s in st.items():
                out[(expo, fmt)].setdefault(card, {}).update(s)
            tag = "cached" if n < 0 else f"{n} rows"
            print(f"  [{done}/{len(jobs)}] {kind:10s} {expo:6s} {fmt:13s} {len(st):4d} cards, {tag}",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for (expo, fmt), cards in sorted(out.items()):
            for card, s in cards.items():
                rec = {"set": expo, "format": fmt, "card": card}
                rec.update(s)
                gn, gw = s.get("gih_n", 0), s.get("gih_w", 0)
                dn, dw = s.get("gnd_n", 0), s.get("gnd_w", 0)
                if gn:
                    rec["gih_wr"] = gw / gn
                if dn:
                    rec["gnd_wr"] = dw / dn
                if gn and dn:
                    rec["iwd"] = gw / gn - dw / dn
                if s.get("deck_n"):
                    rec["deck_wr"] = s["deck_w"] / s["deck_n"]
                if s.get("taken_n"):
                    rec["ata"] = s["taken_sum"] / s["taken_n"]
                if s.get("seen_n"):
                    rec["alsa"] = s["seen_sum"] / s["seen_n"]
                fh.write(json.dumps(rec) + "\n")
                n_rows += 1
    print(f"\nwrote {n_rows} (card,set,format) rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
