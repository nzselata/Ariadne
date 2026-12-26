"""Extract EVERY 17lands human draft pick into a compact per-set store, labelled with player rank.

*** WHY: THE PICK-VS-PASS LOSS IS CURRENTLY TRAINED ON FORGE'S DRAFT AI. ***
`mtg_embed/train_light_strength.py` sums three losses and only ONE of them is 17lands:

    strength     data/17lands/strength_targets.jsonl            human
    pickpass     data/deckbuild/m*_draft_trajectories.jsonl     <- FORGE AI picks
    contrastive  Forge-built limited decks + Decklists.txt      <- Forge / constructed

So the model gets castability slopes measured on humans while its text embedding is shaped by a
drafter whose cube ranking file is literal raw-power order (#1 Black Lotus, #2 Mox Sapphire, #3 Sol
Ring, #4 Ancestral Recall) -- the exact competence problem that motivated the 17lands pivot.
`load_pick_data`'s docstring still claims "Oracle trajectories (Forge's own picks) are the cleanest
source"; that has been falsified.

*** WHY A BINARY STORE AND NOT THE EXISTING JSONL FORMAT ***
The corpus is hundreds of millions of picks. A JSONL row spells out every card name in the pack, so
the full corpus as JSONL runs to tens of GB; as uint16 card indices it is roughly an order of
magnitude smaller.

Reading the raw dumps is the whole cost of this job, so it is done ONCE and nothing is thrown away:
every pick is kept and `rank` is stored as a LABEL rather than used as a filter, leaving
reweighting, rank-restriction and skill-conditioned analysis as later decisions that need no
re-extraction. (Card indices need uint16, not uint8: PIO.PremierDraft has 403 pack_card columns.)

Per output .npz, one per input file:
    names      (V,)  card names; every index below points in here
    pack_flat  uint16, concatenated pack contents
    pack_len   uint8,  how many cards in each pick's pack -> offsets = cumsum
    chosen     uint16, the taken card
    rank       uint8,  code into RANK_CODES ('' = unknown = 0)
    pack_no    uint8,  0..2
    pick_no    uint8,  position within the pack
    draft_idx  int32,  index of this pick's draft in CSV order (counted over ALL rows)

*** DO NOT DETECT DRAFT BOUNDARIES WITH (pack_no == 0 and pick_no == 0). ***
That rule was here and it is wrong. ECL's export omits P1P1 on every draft, so the pattern matched
almost never and the entire set collapsed into a single "draft" -- pools then spanned unrelated
drafters and nothing complained. Use the pack_no 2->0 wrap, which assumes nothing about where pick
numbering starts (mtg_deckbuild/draft_stream.py), or `draft_idx` when an exact key is needed.

`draft_idx` counts draft_id changes across every CSV row, INCLUDING rows dropped here as short or
unparseable. Some drafts lose their first row, so a positional join against the CSV silently
misattributes them; this index is the join key that does not.

CSV CAVEAT (documented at tools/aggregate_17lands.py:44-48): card names contain commas and are
quoted, so headers must be parsed with csv.reader, never `line.split(',')`.

    python -m tools.build_17lands_picks --workers 6
    python -m tools.build_17lands_picks --sets KTK DSK --emit-jsonl data/deckbuild/17lands_picks.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PACK_RE = re.compile(r"^pack_card_(.+)$")

# index 0 is the empty/unknown rank, so a missing value never masquerades as bronze
RANK_CODES = ["", "bronze", "silver", "gold", "platinum", "diamond", "mythic"]


def _fold(s: str) -> str:
    """Case/accent/punctuation-insensitive key. NFKD strips accents; the several apostrophe and
    dash codepoints in circulation collapse to one each."""
    import re as _re
    import unicodedata as _ud
    s = _ud.normalize("NFKD", s)
    s = "".join(c for c in s if not _ud.combining(c))
    for a, b in (("’", "'"), ("‘", "'"), ("ʼ", "'"),
                 ("—", "-"), ("–", "-")):
        s = s.replace(a, b)
    return _re.sub(r"\s+", " ", s).strip().lower()


def catalog_name_map(catalog_path) -> dict:
    """17lands card name -> catalog card name, for the names that differ.

    *** THE GAP IS DOUBLE-FACED CARDS, AND IT IS NOT SMALL. *** 17lands names a modal DFC or
    adventure by its FRONT FACE ("Brazen Borrower"); the catalog stores the full name
    ("Brazen Borrower // Petty Theft"). Nearly every name across the pick stores that fails an
    exact match is exactly this. Unmapped they resolve to no embedding and no feature
    row, so they sit in packs as unscoreable cards -- and when one is the CHOSEN card its logit is
    masked to -inf, making cross_entropy return inf and quietly poisoning both the loss and
    checkpoint selection.

    exact -> fold -> front-face resolves almost all of them, and must stay unambiguous.

    *** ALCHEMY 'A-' PREFIXES ARE DELIBERATELY NOT STRIPPED. *** "A-Monster Manual" is a REBALANCED
    card with different stats, not an alias for "Monster Manual", and 17lands measures the two
    independently -- which is why build_strength_targets drops them from the pointwise targets.
    Mapping them together would silently merge two different cards. They stay unresolved (1 name).
    """
    import json as _json
    from pathlib import Path as _Path
    names = [c.get("name", "") for c in
             _json.loads(_Path(catalog_path).read_text(encoding="utf-8"))]
    exact = set(names)
    by_fold, front = {}, {}
    for n in names:
        by_fold.setdefault(_fold(n), set()).add(n)
        if "//" in n:
            front.setdefault(_fold(n.split("//")[0]), set()).add(n)
    return {"__exact__": exact, "__fold__": by_fold, "__front__": front}


def resolve_catalog_name(name: str, maps: dict) -> str | None:
    """-> catalog name, or None if it cannot be resolved unambiguously."""
    if name in maps["__exact__"]:
        return name
    k = _fold(name)
    for table in ("__fold__", "__front__"):
        c = maps[table].get(k)
        if c and len(c) == 1:
            return next(iter(c))
    return None
RANK_TO_CODE = {r: i for i, r in enumerate(RANK_CODES)}


def convert(path: Path, out: Path) -> int:
    """Stream one draft_data file -> compact .npz. Returns the number of picks written."""
    packs: list[np.ndarray] = []
    plen, chosen, rank, packno, pickno, draftix = [], [], [], [], [], []
    n_short = 0
    # *** EXPLICIT JOIN KEY, COUNTED OVER *ALL* CSV ROWS INCLUDING DROPPED ONES. ***
    # Rows get dropped below (short rows, unparseable pick), and when the dropped row is the one
    # that STARTS a draft, that draft merges into the previous one.
    # Anything joined to these files by position (per-draft match outcomes, for one) would then be
    # attached to the wrong draft, silently. A monotonic index over CSV draft_id changes survives
    # any row dropping, so downstream joins are exact instead of positional.
    dcur, dix = None, -1
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        cols = [(i, m.group(1)) for i, c in enumerate(header) if (m := PACK_RE.match(c))]
        names = [n for _, n in cols]
        name_ix = {n: i for i, n in enumerate(names)}
        idxs = [i for i, _ in cols]
        try:
            pick_col = header.index("pick")
        except ValueError:
            return 0
        rank_col = header.index("rank") if "rank" in header else None
        did_col = header.index("draft_id") if "draft_id" in header else None
        pn_col = header.index("pack_number") if "pack_number" in header else None
        pk_col = header.index("pick_number") if "pick_number" in header else None

        # Some rows are SHORT (truncated writes in the public dumps). Guard the width rather than
        # trusting the header: one ragged row used to abort the whole 61-file run.
        need = max(max(idxs, default=0), pick_col,
                   rank_col or 0, pn_col or 0, pk_col or 0, did_col or 0) + 1
        for row in reader:
            if len(row) < need:
                n_short += 1
                continue
            # Advance the draft counter BEFORE any row is dropped, so the index counts CSV drafts,
            # not surviving ones -- that is the whole point of it being a stable join key.
            if did_col is not None and len(row) > did_col and row[did_col] != dcur:
                dcur = row[did_col]
                dix += 1
            ch = row[pick_col]
            ci = name_ix.get(ch)
            if ci is None:
                continue
            pack = [k for k, i in enumerate(idxs) if (v := row[i]) and v not in ("0", "0.0")]
            # *** KEEP picks whose pack has < 2 cards (the last pick of each pack). ***
            # They are useless for the listwise pick-vs-pass loss -- there is nothing to rank
            # against -- but the card still ENTERS THE POOL, and the running pool is reconstructed
            # as the cumulative chosen-so-far within a draft. Dropping them silently corrupts the
            # pool of every later pick. Consumers filter on pack_len >= 2 instead.
            packs.append(np.asarray(pack, dtype=np.uint16))
            plen.append(len(pack))
            chosen.append(ci)
            rank.append(RANK_TO_CODE.get((row[rank_col] or "").lower(), 0) if rank_col is not None else 0)
            packno.append(int(row[pn_col] or 0) if pn_col is not None else 0)
            pickno.append(int(row[pk_col] or 0) if pk_col is not None else 0)
            draftix.append(dix)

    if n_short:
        print(f"    {path.name}: skipped {n_short:,} short rows", flush=True)
    if not packs:
        return 0
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        names=np.asarray(names, dtype=object),
        pack_flat=np.concatenate(packs).astype(np.uint16),
        pack_len=np.asarray(plen, dtype=np.uint8),
        chosen=np.asarray(chosen, dtype=np.uint16),
        rank=np.asarray(rank, dtype=np.uint8),
        pack_no=np.asarray(packno, dtype=np.uint8),
        pick_no=np.asarray(pickno, dtype=np.uint8),
        draft_idx=np.asarray(draftix, dtype=np.int32),
    )
    tmp.replace(out)     # atomic: an interrupted run never leaves a half file looking complete
    return len(plen)


def _one(job):
    path, out_dir = job
    out = out_dir / (path.name.replace(".csv.gz", "") + ".npz")
    if out.exists():
        with np.load(out, allow_pickle=True) as z:
            return path.name, int(z["pack_len"].shape[0]), True
    try:
        return path.name, convert(path, out), False
    except Exception as e:                    # one unreadable file must not abort 60 good ones
        print(f"    ERROR {path.name}: {type(e).__name__}: {e}", flush=True)
        return path.name, -1, False


# ------------------------------------------------------------------------------------- loading

def iter_drafts(path, min_rank: str | None = None):
    """Yield one draft at a time as [(pool_before, pack, chosen)], names as written by 17lands.

    *** THE RUNNING POOL IS RECONSTRUCTED, NOT STORED. *** Checked against the `pool_*` columns:
    the pool equals cumulative-chosen-so-far, and a draft's rows are contiguous and ordered by
    (pack_number, pick_number). Storing the pool explicitly would cost many GB for something
    exactly derivable. This is what makes the store usable for DRAFTER training, not just the
    pick-vs-pass loss -- the Forge trajectory format is {pool_before, pack, chosen} too.

    Requires every pick to be present, which is why `convert` keeps pack_len < 2 rows.
    """
    lo = RANK_TO_CODE[min_rank] if min_rank else None
    with np.load(path, allow_pickle=True) as z:
        names = [str(n) for n in z["names"]]
        flat, plen, chosen = z["pack_flat"], z["pack_len"], z["chosen"]
        rank, pno, kno = z["rank"], z["pack_no"], z["pick_no"]
        ends = np.cumsum(plen.astype(np.int64))
        starts = ends - plen
        draft, pool = [], []
        for k in range(len(plen)):
            if pno[k] == 0 and kno[k] == 0 and draft:      # a new draft begins here
                yield draft
                draft, pool = [], []
            if lo is None or int(rank[k]) >= lo:
                draft.append((list(pool), [names[int(j)] for j in flat[starts[k]:ends[k]]],
                              names[int(chosen[k])]))
            pool.append(names[int(chosen[k])])
        if draft:
            yield draft


class PickStream:
    """All eligible picks held as numpy, decoded to names one BATCH at a time.

    *** WHY: `load_pick_data`'s in-memory list of Python strings is what forced --max-picks. ***
    That cap is inherited from the Forge era, when far fewer picks existed. It is not a
    property of the data: the arrays themselves are small as uint16, it is the eager decoding to `list[str]` that costs tens of GB.

    The cap only binds when a run consumes more pick-samples than the pool holds, so this matters
    for LONG runs. Touching every platinum+ pick even once is far beyond a practical run; the useful
    regime is tens of thousands of steps drawn from a pool far larger than they consume.

    Card names are folded to a single global uint16 vocab (the catalog has ~35k names, so uint16 is
    safe) and cards missing from `name_to_oracle` are dropped at build time, along with any pick
    left with fewer than 2 cards or whose chosen card was dropped.
    """

    def __init__(self, paths, name_to_oracle, min_rank: str | None = None):
        lo = RANK_TO_CODE[min_rank] if min_rank else 0
        self.vocab: list[str] = []
        gid: dict[str, int] = {}
        flats, lens, chosen_pos = [], [], []
        for p in paths:
            with np.load(p, allow_pickle=True) as z:
                local = []
                for n in z["names"]:
                    low = str(n).lower()
                    if low not in name_to_oracle:
                        local.append(-1)
                        continue
                    if low not in gid:
                        gid[low] = len(self.vocab)
                        self.vocab.append(low)
                    local.append(gid[low])
                local = np.asarray(local, dtype=np.int64)
                plen, rank, chosen = z["pack_len"], z["rank"], z["chosen"]
                ends = np.cumsum(plen.astype(np.int64))
                starts = ends - plen
                flat = z["pack_flat"]
                for k in np.nonzero((plen >= 2) & (rank >= lo))[0]:
                    ci = local[int(chosen[k])]
                    if ci < 0:
                        continue
                    g = local[flat[starts[k]:ends[k]]]
                    g = g[g >= 0]
                    if g.size < 2:
                        continue
                    pos = int(np.nonzero(g == ci)[0][0]) if (g == ci).any() else -1
                    if pos < 0:
                        continue
                    flats.append(g.astype(np.uint16))
                    lens.append(g.size)
                    chosen_pos.append(pos)
        self.flat = np.concatenate(flats) if flats else np.zeros(0, np.uint16)
        self.len = np.asarray(lens, dtype=np.uint8)
        self.pos = np.asarray(chosen_pos, dtype=np.uint8)
        self.ends = np.cumsum(self.len.astype(np.int64))
        self.starts = self.ends - self.len

    def __len__(self):
        return len(self.len)

    def sample(self, n: int, rng):
        """-> [(pack names, chosen index)] -- the shape `pickpass_step` consumes."""
        idx = rng.integers(0, len(self.len), size=n) if hasattr(rng, "integers") else \
            [rng.randrange(len(self.len)) for _ in range(n)]
        out = []
        for k in idx:
            k = int(k)
            names = [self.vocab[j] for j in self.flat[self.starts[k]:self.ends[k]]]
            out.append((names, int(self.pos[k])))
        return out


def load_pick_store(paths, name_to_oracle, max_picks: int, min_rank: str | None = None,
                    seed: int = 0):
    """-> [(lowercased pack names kept in the catalog, index of the chosen card)], the same shape
    `mtg_embed.train_functional.load_pick_data` returns, so it is a drop-in swap for the Forge
    trajectories. `min_rank` filters at LOAD time; the store itself keeps every rank."""
    lo = RANK_TO_CODE[min_rank] if min_rank else 0
    paths = list(paths)
    rng = np.random.default_rng(seed)
    # *** CHOOSE INDICES FIRST, MATERIALISE ONLY THOSE. *** The platinum+ corpus is tens of millions
    # of picks; building every one as a list of strings before truncating would need tens of GB. Sampling
    # evenly per file also keeps set coverage balanced instead of letting the biggest sets dominate.
    # Allocate the budget across files that actually HAVE eligible picks. Dividing by len(paths)
    # silently under-fills whenever a filter empties some files -- min_rank='platinum' leaves many
    # stores empty (rank is absent from every TradDraft file and from some sets), so a request would
    # come back well short and confound "human picks" with "less data".
    counts = {}
    for p in paths:
        with np.load(p, allow_pickle=True) as z:
            counts[p] = int(((z["pack_len"] >= 2) & (z["rank"] >= lo)).sum())
    live = [p for p in paths if counts[p] > 0]
    if not live:
        return []
    per_file = max(1, -(-max_picks // len(live)))     # ceil, so rounding never under-fills
    out = []
    for p in live:
        with np.load(p, allow_pickle=True) as z:
            names = [str(n) for n in z["names"]]
            low = [n.lower() for n in names]
            ok = np.array([n in name_to_oracle for n in low])
            plen, rank = z["pack_len"], z["rank"]
            # pack_len < 2 rows exist ONLY to keep the pool chain intact -- never trainable
            elig = np.nonzero((plen >= 2) & (rank >= lo))[0]
            if elig.size == 0:
                continue
            take = elig if elig.size <= per_file else rng.choice(elig, per_file, replace=False)
            ends = np.cumsum(plen.astype(np.int64))
            starts = ends - plen
            flat, chosen = z["pack_flat"], z["chosen"]
            for k in take:
                ci = int(chosen[k])
                if not ok[ci]:
                    continue
                kept, chosen_idx = [], None
                for j in flat[starts[k]:ends[k]]:
                    j = int(j)
                    if not ok[j]:
                        continue
                    if j == ci:
                        chosen_idx = len(kept)
                    kept.append(low[j])
                if chosen_idx is not None and len(kept) >= 2:
                    out.append((kept, chosen_idx))
    random.Random(seed).shuffle(out)
    return out[:max_picks]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft-dir", type=Path, default=ROOT / "data/17lands/draft_data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/17lands/picks")
    ap.add_argument("--sets", nargs="*", default=None, help="expansion codes; default = all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--emit-jsonl", type=Path, default=None,
                    help="also write a sampled trajectory JSONL for the existing --pick-data path")
    ap.add_argument("--jsonl-picks", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(args.draft_dir.glob("draft_data_public.*.csv.gz"))
    if args.sets:
        want = {s.upper() for s in args.sets}
        files = [f for f in files if f.name.split(".")[1].upper() in want]
    if not files:
        raise SystemExit(f"no draft_data files under {args.draft_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{len(files)} files, {args.workers} workers -> {args.out_dir}", flush=True)
    total, done, failed = 0, 0, []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for name, n, cached in ex.map(_one, [(f, args.out_dir) for f in files]):
            done += 1
            if n < 0:
                failed.append(name)
                print(f"  [{done:2d}/{len(files)}] {name:52s}    FAILED", flush=True)
                continue
            total += n
            print(f"  [{done:2d}/{len(files)}] {name:52s} {n:9,d} picks"
                  f"{'  (cached)' if cached else ''}", flush=True)
    if failed:
        print(f"\n{len(failed)} file(s) failed and were skipped: {', '.join(failed)}")
    size = sum(f.stat().st_size for f in args.out_dir.glob("*.npz"))
    print(f"\n{total:,} picks kept -> {args.out_dir}  ({size/1073741824:.2f} GB)")

    if args.emit_jsonl:
        rng = random.Random(args.seed)
        stores = sorted(args.out_dir.glob("*.npz"))
        per = max(1, args.jsonl_picks // max(len(stores), 1))
        args.emit_jsonl.parent.mkdir(parents=True, exist_ok=True)
        w = 0
        with args.emit_jsonl.open("w", encoding="utf-8") as fh:
            for p in stores:
                with np.load(p, allow_pickle=True) as z:
                    names = [str(n) for n in z["names"]]
                    flat, plen, chosen = z["pack_flat"], z["pack_len"], z["chosen"]
                    rank = z["rank"]
                    ends = np.cumsum(plen.astype(np.int64)); starts = ends - plen
                    sel = range(len(plen)) if len(plen) <= per else \
                        rng.sample(range(len(plen)), per)
                    for k in sel:
                        pack = [names[int(j)] for j in flat[starts[k]:ends[k]]]
                        fh.write(json.dumps({"rank": RANK_CODES[int(rank[k])], "picks": [
                            {"pack": pack, "chosen": names[int(chosen[k])]}]}) + "\n")
                        w += 1
        print(f"sampled {w:,} picks -> {args.emit_jsonl}")
        print(f"use as:  --pick-data {args.emit_jsonl}")


if __name__ == "__main__":
    main()
