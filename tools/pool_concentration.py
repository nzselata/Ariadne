"""Is the drafter's colour discipline eroding? Pool top-2 colour share, per generation.

*** THIS IS THE PRIMARY COLOUR-DISCIPLINE METRIC. *** Self-play can erode pool top-2 share slowly and
monotonically, generation after generation, and a slow slope is only visible as a series; this is
how you read it. The human baseline on the same metric is `tools/human_pool_concentration.py`.

Read it as a SLOPE, not a level. The absolute number depends on the sets in the generation and on
pack luck; what matters is whether successive generations trend down.

Deck top-2 is reported alongside because the two decoupling is the tell: the builder can absorb a
degrading pool for many generations, so deck metrics stay clean while the pool rots.
`builder gain` (deck minus pool) is how much concentrating the builder is doing -- when the pool
falls and the gain holds, the drafter is the problem.

*** DO NOT COMPARE `gain` ACROSS DIFFERENT POOL LEVELS. *** It is bounded by (1 - pool): at pool
0.65 the ceiling is 0.35, at pool 0.80 it is only 0.20. A run with a much better pool can read a
far SMALLER gain while its deck top-2 went UP, and that is NOT the builder getting worse. Compare
DECK top-2 across runs; use `gain` only to attribute movement WITHIN a run where the pool level is
similar. `headroom` below makes this explicit.

    .venv\\Scripts\\python.exe -m tools.pool_concentration --work data/az/p5r
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys                                                            # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.gen_play_rate import load_universe, load_columns           # noqa: E402
from tools.card_play_rates import card_colours                        # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]


def _dir(base: Path, st: str, kind: str, single: bool = False) -> Path | None:
    """The generation's draft (d) or build (b) corpus: the generation dir, or -- once the loop has deleted it -- the
    copy phase4_loop --play-est-all keeps in <work>/play_est_corpora/<gen>/<set>/. A single-set run (a cube) keeps
    its corpus at <gen>/<kind>."""
    store = base.parent / "play_est_corpora" / base.name / st / kind
    for p in (base / st / "s0" / kind, base / st / kind, *((base / kind,) if single else ()), store):
        if p.exists() and any(p.glob("*.npy")):
            return p
    return None


def stats_for_gen(gdir: Path, uni, sets=SETS) -> dict | None:
    pool, deck = [], []
    for st in sets:
        d, b = _dir(gdir, st, "d", len(sets) == 1), _dir(gdir, st, "b", len(sets) == 1)
        if d is None:
            continue
        col = card_colours(uni[st].names)
        # *** EXCLUDE BASIC LANDS FROM EVERY COLOUR COUNT. ***
        # card_colours() resolves all five basics to BLACK: a land has no mana cost, so catalog.json's
        # `segment` (cost|type|text) shifts left and the parse reads the wrong field. Packs contain no
        # basics, so POOL numbers were never affected -- but a built deck is ~16 basics of 40, and
        # counting those as black puts a phantom black column in every deck, which corrupts deck
        # top-2, deck colour counts and the 4+-colour figures.
        basics = {i for i, n in enumerate(uni[st].names)
                  if n.lower() in ("plains", "island", "swamp", "mountain", "forest")}
        c = load_columns(d)
        coff = np.concatenate([[0], np.cumsum(c["n_cand"].astype(np.int64))])
        kd = c["pod"].astype(np.int64) * 8 + c["seat"]
        for kk in np.unique(kd):
            cnt = np.zeros(5)
            for r in np.flatnonzero(kd == kk):
                cnt += col[int(c["cand_card"][coff[r] + int(c["chosen"][r])])]
            if cnt.sum() > 0:
                pool.append(np.sort(cnt)[-2:].sum() / cnt.sum())
        if b is None:
            continue
        bb = load_columns(b)
        boff = np.concatenate([[0], np.cumsum(bb["deck_nnz"].astype(np.int64))])
        kb = bb["pod"].astype(np.int64) * 8 + bb["seat"]
        for kk in np.unique(kb):
            rr = np.flatnonzero(kb == kk)
            last = rr[np.argmax(bb["step"][rr])]
            n = int(bb["deck_nnz"][last])
            cnt = np.zeros(5)
            for x, q in zip(bb["deck_card"][boff[last]:boff[last] + n],
                            bb["deck_count"][boff[last]:boff[last] + n]):
                if q > 0 and int(x) not in basics:      # a deck's colours are its SPELLS
                    cnt += col[int(x)] * int(q)
            if cnt.sum() > 0:
                deck.append(np.sort(cnt)[-2:].sum() / cnt.sum())
    if not pool:
        return None
    out = {"pool": float(np.mean(pool)), "n_pool": len(pool)}
    if deck:
        out["deck"] = float(np.mean(deck))
        out["gain"] = out["deck"] - out["pool"]
        # fraction of the AVAILABLE concentration the builder actually captured: comparable across
        # runs in a way the raw gain is not (see the docstring).
        head = 1.0 - out["pool"]
        out["headroom"] = out["gain"] / head if head > 1e-9 else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--history", type=Path, default=None,
                    help="append/read a persistent TSV. DEFAULT <work>/pool_history.tsv")
    ap.add_argument("--sets", default=",".join(SETS), help="the run's sets (a cube is one)")
    a = ap.parse_args()
    sets = [x.strip() for x in a.sets.split(",") if x.strip()]
    hist_path = a.history or (a.work / "pool_history.tsv")
    uni = load_universe(a.universe, a.matrix)
    gens = sorted({p.name: p for p in (*a.work.glob("g[0-9][0-9][0-9]"),
                                       *(a.work / "play_est_corpora").glob("g[0-9][0-9][0-9]"))
                   if p.is_dir()}.items())
    gens = [a.work / name for name, _ in gens]
    # *** THE CORPORA DO NOT SURVIVE, SO THE SERIES HAS TO BE BUILT AS IT HAPPENS. ***
    # --keep-gens deletes a generation's corpus a couple of generations later, so recomputing from
    # disk can only ever see the last two or three, and the slope would silently become "over the
    # last 3 generations". Same lesson as p5_snapshot_metrics.py.
    hist: dict[str, dict] = {}
    if hist_path.exists():
        for line in hist_path.read_text(encoding="utf-8").splitlines()[1:]:
            f = line.split("	")
            if len(f) >= 5:
                hist[f[0]] = {"pool": float(f[1]), "deck": float(f[2]),
                              "headroom": float(f[3]), "dev": int(f[4])}
    print(f"{'gen':6s} {'pool top-2':>11s} {'delta':>8s} {'deck top-2':>11s} {'gain':>8s} "
          f"{'of headroom':>12s} {'seats':>6s}")
    fresh = {}
    for g in gens:
        # *** A GENERATION IN FLIGHT IS NORMAL, NOT AN ERROR. ***
        # The hourly check runs while a draft step is mid-write, and numpy raises EOFError on a
        # partially flushed .npy. Skip that generation instead of taking the whole readout down --
        # the point of this tool is to be readable at any moment.
        try:
            s = stats_for_gen(g, uni, sets)
        except Exception as e:
            print(f"{g.name:6s} (in flight: {type(e).__name__})", flush=True)
            continue
        if s is None:
            continue
        fresh[g.name] = s
    # *** SPLASH-DEVIATION COUNT IS A LEADING INDICATOR. ***
    # DraftRollout.splashDev returns null when a deck has no off-colour spell to cut, so the number
    # of deviations a generation produces scales with how much the builder is splashing. It rises
    # BEFORE pool top-2 has moved much. Free, already in the corpus, one line per set.
    # (printing happens after the merge below, from the persistent series)
    devmap = {}
    for g in gens:
        n = 0
        for st in sets:
            f = g / st / "s0" / "deviations.tsv"
            if not f.exists():
                f = g / st / "deviations.tsv"
            if not f.exists() and len(sets) == 1:
                f = g / "deviations.tsv"
            if f.exists():
                try:
                    n += max(0, sum(1 for _ in f.open(encoding="utf-8")) - 1)
                except OSError:
                    pass
        devmap[g.name] = n
    # merge this pass into the persistent series, then report from THAT
    for name, st in fresh.items():
        hist[name] = {"pool": st["pool"], "deck": st.get("deck", float("nan")),
                      "headroom": st.get("headroom", float("nan")), "dev": devmap.get(name, 0)}
    with hist_path.open("w", encoding="utf-8") as f:
        f.write("gen\tpool_top2\tdeck_top2\theadroom\tsplash_dev_rows\n")
        for k in sorted(hist):
            h = hist[k]
            f.write(f"{k}\t{h['pool']:.6f}\t{h['deck']:.6f}\t{h['headroom']:.6f}\t{h['dev']}\n")
    prev = None
    vals = []
    for k in sorted(hist):
        h = hist[k]
        d = "" if prev is None else f"{h['pool'] - prev:+8.4f}"
        mark = "" if k in fresh else "  (from history)"
        print(f"{k:6s} {h['pool']:11.4f} {d:>8s} {h['deck']:11.4f} "
              f"{h['pool'] and (h['deck']-h['pool']):8.4f} {h['headroom']*100:11.0f}%{mark}", flush=True)
        prev = h["pool"]; vals.append(h["pool"])
    dev = [(k, hist[k]["dev"]) for k in sorted(hist)]
    if dev:
        print("\n  splash-deviation rows (rises as splashing rises -- an EARLY warning): "
              + "  ".join(f"{k} {v}" for k, v in dev))

    if len(vals) >= 3:
        x = np.arange(len(vals), dtype=float)
        slope = float(np.polyfit(x, np.array(vals), 1)[0])
        print(f"\n  SLOPE over {len(vals)} generations: {slope:+.5f} / generation")
        print("  Human baseline on the same metric: tools/human_pool_concentration.py")


if __name__ == "__main__":
    main()
