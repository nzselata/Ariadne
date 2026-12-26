"""Capture each generation's card-quality metrics BEFORE its corpora are deleted.

*** THE CORPORA DO NOT SURVIVE, SO THE TIME SERIES HAS TO BE BUILT AS IT HAPPENS. ***
phase4_loop deletes a generation's draft/build corpora a few generations later, so "when did the
drafter learn this?" cannot be answered retrospectively: by the time the question is asked, most of
the generations are gone and the series has two points. Everything here is derived from a
generation's own corpora, so it is computable ONLY while they exist.

One JSON line per generation, appended, idempotent (an already-recorded generation is skipped), so
this is safe to run from a cron as often as you like. Never raises: a bad generation is logged and
skipped rather than killing the run that called it.

What it records, per generation:
  * drafter_corr   corr(pick earliness, wwd) over cards with >=25 takes -- how well the DRAFTER's
                   revealed pick order tracks win-when-drawn. In-pack position (pick_index % 15),
                   NOT the global index: the global one mixes in-pack position with which packs a
                   card happened to appear in, and that artifact produces a confidently wrong
                   "this card is now taken N picks later".
  * builder_corr   corr(play rate, wwd) over the same cards -- how well the BUILDER's deck
                   selection tracks it. Castability is decided by the FINISHED DECK's basics
                   (>=4 sources), not by pool share at pick time; see tools/gen_play_rate.
  * cards          per-card play rate and mean in-pack pick, for a watchlist.
  * eval           1v7 / 7v1 agent share per set, parsed from logs/p4_eval_g<NNN>_<SET>.log.

    .venv\\Scripts\\python.exe -m tools.p5_snapshot_metrics --work data/az/p5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.draft_state import load_columns, load_universe        # noqa: E402
from tools.gen_play_rate import rates_for_gen                    # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
WATCH = ["Mind Control", "Unholy Strength", "Weakness", "Doom Blade", "Pacifism",
         "Oakenform", "Peel from Reality", "Serra Angel", "Solemn Offering", "Fireball"]


def load_wwd(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.rstrip("\n").split("\t")
        if len(f) >= 2:
            try:
                out[f[0].strip()] = float(f[1])
            except ValueError:
                pass
    return out


def pick_positions(gen_dir: Path, unis) -> dict[str, list[int]]:
    """name -> in-pack pick positions (0..14) across every set of this generation."""
    acc: dict[str, list[int]] = {}
    for st in SETS:
        d_dir = gen_dir / st / "d"
        if not d_dir.exists():
            continue
        names = list(unis[st].names)
        d = load_columns(d_dir)
        off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
        chosen = d["chosen"].astype(np.int64)
        cand = d["cand_card"]
        pidx = np.asarray(d["pick_index"]).ravel()
        for r in range(len(chosen)):
            acc.setdefault(names[int(cand[off[r] + chosen[r]])], []).append(int(pidx[r]) % 15)
    return acc


def blunder_rates(gen_dir: Path, unis) -> dict:
    """*** TWO UNAMBIGUOUS ERRORS, the real test. ***

    The aggregate correlations and the per-card play rates both have get-out clauses: curve,
    colour, deck composition. These two do not, which is the point of them:

      * `us_splash`  -- Unholy Strength played in a deck running <=4 Swamps. A one-mana aura is the
        worst conceivable splash; you splash for impact, never for +2/+1.
      * `mc_blue_bench` -- Mind Control in the pool, the deck runs >=6 Islands, and it is CUT. A
        committed blue deck has no construction argument for leaving it out.

    The bar: if Unholy Strength is still being splashed, or Mind Control still left on the bench in
    decks with >5 Islands, something is broken EVEN IF the agent beats Forge -- it is then beating
    Forge despite these errors, not because of them.
    """
    US, MC = "unholy strength", "mind control"
    sp_hit = sp_tot = mc_hit = mc_tot = 0
    for st in SETS:
        b_dir, d_dir = gen_dir / st / "b", gen_dir / st / "d"
        if not (b_dir.exists() and d_dir.exists()):
            continue
        names = list(unis[st].names)
        brow = {n.lower(): i for i, n in enumerate(names)}
        b, d = load_columns(b_dir), load_columns(d_dir)
        boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
        bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
        doff = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
        kb = b["pod"].astype(np.int64) * 8 + b["seat"]
        kd = d["pod"].astype(np.int64) * 8 + d["seat"]
        step = np.asarray(b["step"]).ravel()
        for k in np.unique(kb):
            rb, rd = np.flatnonzero(kb == k), np.flatnonzero(kd == k)
            if not len(rd):
                continue
            last = rb[np.argmax(step[rb])]
            n = int(b["deck_nnz"][last])
            dc = {int(c): int(q) for c, q in zip(b["deck_card"][boff[last]:boff[last] + n],
                                                 b["deck_count"][boff[last]:boff[last] + n]) if q > 0}
            deck = set(dc)
            deck.add(int(b["cand_card"][bcoff[last] + int(b["chosen"][last])]))
            pool = {int(d["cand_card"][doff[r] + int(d["chosen"][r])]) for r in rd}
            ui, mi = brow.get(US), brow.get(MC)
            if ui is not None and ui in deck:
                sp_tot += 1
                sp_hit += int(dc.get(brow.get("swamp", -1), 0) <= 4)
            if mi is not None and mi in pool and dc.get(brow.get("island", -1), 0) >= 6:
                mc_tot += 1
                mc_hit += int(mi not in deck)
    pct = lambda h, t: round(100.0 * h / t, 2) if t else None
    return {"us_splash_pct": pct(sp_hit, sp_tot), "us_splash_n": sp_tot,
            "mc_blue_bench_pct": pct(mc_hit, mc_tot), "mc_blue_bench_n": mc_tot}


def parse_eval(g: int) -> dict:
    out: dict[str, dict[str, float]] = {}
    for st in SETS:
        p = ROOT / "logs" / f"p4_eval_g{g:03d}_{st}.log"
        if not p.exists():
            continue
        for line in p.read_text(errors="replace").splitlines():
            m = re.match(r"(1v7|7v1).*agent\s+([0-9.]+)", line)
            if m:
                out.setdefault(st, {})[m.group(1)] = float(m.group(2))
    return out


def corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | tuple[None, None]:
    if len(x) < 30:
        return None, None
    r = float(np.corrcoef(x, y)[0, 1])
    return round(r, 4), round((1 - r ** 2) / np.sqrt(len(x) - 1), 4)


def snapshot(work: Path, g: int, unis, wwd: dict[str, float], min_takes: int) -> dict | None:
    gen_dir = work / f"g{g:03d}"
    # *** ONLY RECORD A FINISHED GENERATION. ***
    # A generation mid-draft has corpora for the sets done so far, and recording it writes a row
    # computed from a fraction of the data -- which the idempotent skip then makes permanent.
    # set_done.json is the loop's own per-set completion marker.
    if not all((gen_dir / st / "set_done.json").exists() for st in SETS):
        return None
    if not any((gen_dir / st / "d").exists() for st in SETS):
        return None
    pp = pick_positions(gen_dir, unis)
    pr = rates_for_gen(gen_dir, SETS, ROOT / "data/az/draft_universe.bin",
                       ROOT / "data/az/card_matrix.bin", 4)
    common = [n for n in pp if n in wwd and len(pp[n]) >= min_takes
              and n in pr and pr[n][0] >= min_takes]
    w = np.array([wwd[n] for n in common])
    early = np.array([-float(np.mean(pp[n])) for n in common])
    play = np.array([100.0 * pr[n][1] / pr[n][0] for n in common])
    dr, dse = corr(early, w)
    bu, bse = corr(play, w)
    rec = {
        "gen": g,
        "n_cards": len(common),
        "drafter_corr": dr, "drafter_se": dse,
        "builder_corr": bu, "builder_se": bse,
        "eval": parse_eval(g),
        "blunders": blunder_rates(gen_dir, unis),
        "cards": {n: {"play_pct": round(100.0 * pr[n][1] / pr[n][0], 2), "n_play": pr[n][0],
                      "pick": round(float(np.mean(pp[n])), 3), "n_takes": len(pp[n]),
                      "wwd": round(wwd.get(n, float("nan")), 5)}
                  for n in WATCH if n in pr and n in pp and pr[n][0] > 0},
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-takes", type=int, default=25)
    a = ap.parse_args()
    out = a.out or (a.work / "metrics_timeline.jsonl")

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(int(json.loads(line)["gen"]))
                except (ValueError, KeyError):
                    pass

    unis = load_universe(ROOT / "data/az/draft_universe.bin", ROOT / "data/az/card_matrix.bin")
    wwd = load_wwd(a.work / "wwd.tsv")
    gens = sorted(int(p.name[1:]) for p in a.work.glob("g[0-9][0-9][0-9]") if p.is_dir())
    wrote = 0
    for g in gens:
        if g in done:
            continue
        try:
            rec = snapshot(a.work, g, unis, wwd, a.min_takes)
        except Exception:                       # a cron must not die on one bad generation
            print(f"gen {g}: snapshot FAILED\n{traceback.format_exc()}", flush=True)
            continue
        if rec is None:
            continue
        # *** ARCHIVE THE wwd TABLE THIS GENERATION WAS SCORED AGAINST. ***
        # wwd.tsv is OVERWRITTEN every generation, so without this the lagged analysis can never be
        # done retroactively -- same failure as the overwritten drafter checkpoints and the launch
        # command that lived only in a context window. It matters because wwd is accumulated across
        # generations INCLUDING the one being graded, and it is a within-support estimator (a
        # benched card is never drawn, so it never earns a wwd, so nothing pulls it up). Scoring a
        # builder against a target partly derived from its own decks is circular. With these
        # archives, gen N's builder can be scored against gen N-1's table instead.
        try:
            src = a.work / "wwd.tsv"
            if src.exists():
                hist = a.work / "wwd_history"
                hist.mkdir(parents=True, exist_ok=True)
                dst = hist / f"g{g:03d}.tsv"
                if not dst.exists():
                    dst.write_bytes(src.read_bytes())
                    rec["wwd_archived"] = str(dst.relative_to(a.work))
        except OSError as e:                          # archiving must never lose the metrics row
            print(f"gen {g}: wwd archive failed ({e})", flush=True)
        with out.open("a", encoding="utf-8") as f:   # append + flush per line, per the repo rule
            f.write(json.dumps(rec) + "\n")
        wrote += 1
        print(f"gen {g}: drafter {rec['drafter_corr']} builder {rec['builder_corr']} "
              f"({rec['n_cards']} cards, eval sets {len(rec['eval'])})", flush=True)
    print(f"{wrote} new generation(s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
