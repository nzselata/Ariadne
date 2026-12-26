"""Per loop generation: are the drafter's synergy and curve inputs growing, and how are card wwd and the pair table's synergy
shifting as the decks change?

Builds on: tools/new_feature_usage.late_inputs (the drafter's late-input readout), tools/pair_drawn_value.main_colours
(the deck colour rule the pair table's colour rows and rates use), NetBuilder.pairCentre's centring rule (each spell copy
gives up half a typical deck's pairs in its colours), and tools/p5r_nightly's pattern of one appended row per generation,
unattended, before the loop's cleanup reaches the generation's files.

Reads only what the loop leaves per generation g (phase4_loop): nets/g<g>/drafter.pt (the drafter trained through g),
g<g>/s0/stack (the tables g drafted and built with: build_values.tsv, pair_values.tsv, pair_rates.tsv, pair_colours.tsv),
the decks g built (pairs/g<g>_s0/dump, the kept copy; else g<g>/s0/dump) and pairs/fit_g<g>/pair_values.json (the pair
refit after g). One row per generation, appended and flushed once all of those exist; generations already in --out are
skipped, so a restart resumes. With --poll it waits for new generations until killed.

Columns:
  gih_w, gih_residual_w, ata_w,       RMS of the drafter's first-layer weights on the card-matrix columns GIH, GIH
  alsa_w, residual_w                  residual, ATA, ALSA and wwd residual: all but the residual start at 0
  synergy, castability, empty_turns   RMS of the token shift one input unit makes (new_feature_usage.late_inputs): 0 at
                                      install, growing as the drafter uses the input. Units: the synergy input is
                                      0.1 x a pp sum, the curve inputs pp. *_last: RMS of the module's last layer.
  play, late_ata, late_alsa,          the same for the play input and the timing inputs (candidate lateness and passed
  seen_ata, seen_alsa                 cards' timing against ATA and ALSA), each in its pinned scale's units
  deck_wwd                            mean wwd per spell copy of the decks built (the generation's own build values)
  all_wwd                             mean wwd over the table's measured spells; wwd_corr_prev: its correlation with the
                                      previous generation's over the cards both measure
  deck_pair                           mean per deck of the pair term in pp: every two spell copies' pair value (the
                                      colour row for the deck's colours where the table has one), as the builder sums it
  deck_pair_beyond                    the same less each copy's half of a typical deck's pairs in its colours: the part
                                      the builder acts on
  open_comp, open_cost, open_follow,  tools/draft_openness.summary on g's draft corpus and decks: colour-packs shared
  open_pay, open_corr, open_pairs     with the feeding seats; share per colour-pack shared; signal reading (a colour
                                      making the deck per card of it seen past ATA in pack 1, own picks held); share
                                      per open card of the deck's colours (pair held); corr(open, shared); distinct
                                      colour pairs per pod. nan once the loop has deleted g's corpus
  commit_8, commit_14, commit_21      tools/pool_commitment.offpair_ratio on g's draft corpus: a colour outside the pool's
                                      deepest pair after k picks ending in the final deepest pair, per one inside it (1 =
                                      no commitment). The play input is fitted to these pairs, so a drafter locking in
                                      harder than the reference (17lands mythic, printed at start) shows here first
  table_sd                            sd of the table's adj_pp; label_cal, tribal_pp, own_cal, colour_cal, moved_corr:
                                      the refit after g (pair_values.json)

    .venv/Scripts/python.exe -m tools.feature_drift_log --work data/az/fdnloop --poll 120
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.pair_drawn_value import BASICS, main_colours, spell_colours  # noqa: E402

# tools/draft_openness.summary's trend numbers, per generation
OPEN = ("comp", "cost", "follow", "pay", "corr", "pairs")
# pool_commitment.offpair_ratio's picks: how firmly the pool's pair after k picks is kept, against a fixed 17lands reference
COMMIT_KS = (8, 14, 21)
COMMIT_REF = dict(set="FDN", rank=6, drafts=2000, seed=0)
LATE = ("synergy", "castability", "empty_turns", "play", "late_ata", "late_alsa", "seen_ata", "seen_alsa")
COLUMNS = (["gen"] + list(LATE) + [x + "_last" for x in LATE] + ["gih_w", "gih_residual_w", "ata_w", "alsa_w",
                                                                    "residual_w"]
           + ["decks", "deck_wwd", "all_wwd", "wwd_corr_prev", "deck_pair", "deck_pair_beyond", "table_sd", "label_cal",
              "tribal_pp", "own_cal", "colour_cal", "moved_corr"]
           + ["open_" + k for k in OPEN] + [f"commit_{k}" for k in COMMIT_KS])


def base_width() -> int:
    """The card features' own width before the appended value columns: the active script matrix plus the scaled
    structured block every row carries (mtg_deckbuild.card_features.STRUCTURED_DIM)."""
    from mtg_az.embeddings import ACTIVE_EMBED_MATRIX
    from mtg_deckbuild.card_features import STRUCTURED_DIM
    from tools.build_card_residual import read_matrix
    return int(read_matrix(Path(ACTIVE_EMBED_MATRIX))[1].shape[1]) + int(STRUCTURED_DIM)


def read_deck(p: Path) -> Counter:
    c = Counter()
    for ln in open(p, encoding="utf-8"):
        if ln.startswith("# POOL"):
            break
        m = re.match(r"(\d+) (.+)$", ln.strip())
        if m:
            c[m.group(2).lower()] += int(m.group(1))
    return c


def tsv(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")) if p.is_file() else []


def key(a: str, b: str) -> tuple:
    return (a, b) if a <= b else (b, a)


def row(work: Path, g: int, prev_wwd: dict | None):
    """Generation g's row and its wwd table, or None while any of its inputs is missing."""
    import torch
    from tools.new_feature_usage import late_inputs
    gd = work / f"g{g:03d}" / "s0"
    stack = gd / "stack"
    drafter = work / "nets" / f"g{g:03d}" / "drafter.pt"
    fit = work / "pairs" / f"fit_g{g:03d}" / "pair_values.json"
    dump = work / "pairs" / f"g{g:03d}_s0" / "dump"
    if not dump.is_dir():
        dump = gd / "dump"
    if not (drafter.is_file() and fit.is_file() and (stack / "build_values.tsv").is_file() and dump.is_dir()):
        return None
    r = {"gen": g}
    ck = torch.load(drafter, map_location="cpu", weights_only=False)
    li = late_inputs(ck["model_state_dict"])
    for x in LATE:
        r[x], r[x + "_last"] = li.get(x, (float("nan"), float("nan")))
    # the card-matrix columns [... | GIH | GIH residual | residual]: RMS of card_proj's weights on each (0 at install)
    w = ck["model_state_dict"]["card_proj.0.weight"]
    sdim = int(ck["static_dim"])
    rms = lambda j: float(w[:, j].float().pow(2).mean().sqrt())
    r["residual_w"] = rms(sdim - 1)
    # [base | GIH | GIH residual | ATA | ALSA | residual]: the value columns a checkpoint carries, by its width
    extra = sdim - base_width() - 1
    nan2 = (float("nan"), float("nan"))
    r["gih_w"], r["gih_residual_w"] = (rms(base_width()), rms(base_width() + 1)) if extra >= 2 else nan2
    r["ata_w"], r["alsa_w"] = (rms(base_width() + 2), rms(base_width() + 3)) if extra >= 4 else nan2
    wwd = {x["name"].lower(): float(x["wwd"]) for x in tsv(stack / "build_values.tsv") if x.get("measured", "1") != "0"}
    decks = [read_deck(p) for p in sorted(dump.glob("pod*_seat*.deck.txt"))]
    r["decks"] = len(decks)
    copies = [(c, n) for d in decks for c, n in d.items() if c in wwd]
    r["deck_wwd"] = sum(wwd[c] * n for c, n in copies) / max(1, sum(n for _, n in copies))
    r["all_wwd"] = float(np.mean(list(wwd.values()))) if wwd else float("nan")
    both = [c for c in wwd if prev_wwd and c in prev_wwd]
    r["wwd_corr_prev"] = (float(np.corrcoef([wwd[c] for c in both], [prev_wwd[c] for c in both])[0, 1])
                          if len(both) > 2 else float("nan"))
    pv = {key(x["card_a"], x["card_b"]): float(x["adj_pp"]) for x in tsv(stack / "pair_values.tsv")}
    pc: dict = {}
    for x in tsv(stack / "pair_colours.tsv"):
        pc.setdefault(x["colours"], {})[key(x["card_a"], x["card_b"])] = float(x["adj_pp"])
    rates: dict = {}
    for x in tsv(stack / "pair_rates.tsv"):
        rates.setdefault(x["colours"], {})[x["card"]] = float(x["deck_rate"])
    r["table_sd"] = float(np.std(list(pv.values()))) if pv else float("nan")
    colour_of = spell_colours(sorted({c for d in decks for c in d}))
    raw, beyond = [], []
    for d in decks:
        cols = main_colours(d, colour_of)
        over = pc.get(cols, {})

        def val(a, b):
            k = key(a, b)
            return over.get(k, pv.get(k, 0.0))
        spells = [c for c, n in d.items() for _ in range(n) if c not in BASICS and c in colour_of]
        s = sum(val(spells[i], spells[j]) for i in range(len(spells)) for j in range(i + 1, len(spells))
                if spells[i] != spells[j])
        centre = sum(0.5 * sum(q * val(c, k) for k, q in rates.get(cols, {}).items() if k != c) for c in spells)
        raw.append(s)
        beyond.append(s - centre)
    r["deck_pair"] = float(np.mean(raw)) if raw else float("nan")
    r["deck_pair_beyond"] = float(np.mean(beyond)) if beyond else float("nan")
    meta = json.loads(fit.read_text(encoding="utf-8"))
    r["label_cal"] = meta.get("calibration", float("nan"))
    r["tribal_pp"] = (meta.get("tribal") or {}).get("published_pp", float("nan"))
    r["own_cal"] = meta.get("own_calibration", float("nan"))
    r["colour_cal"] = (meta.get("colour_own") or {}).get("calibration", float("nan"))
    r["moved_corr"] = (meta.get("moved") or {}).get("corr", float("nan"))
    r.update(openness(work, g, dump))
    r.update(commitment(work, g))
    return r, wwd


def openness(work: Path, g: int, dump: Path) -> dict:
    """Generation g's open_* columns (tools/draft_openness.summary) from its draft corpus and decks; nan when the corpus
    is gone (the loop's cleanup) or unreadable, so the rest of the row is never held up by it."""
    nan = {"open_" + k: float("nan") for k in OPEN}
    corpus = next((c for c in (work / f"g{g:03d}" / "d", work / f"g{g:03d}" / "s0" / "d")
                   if (c / "cand_card.npy").is_file() and (c / "cand_card.npy").stat().st_size > 0), None)
    if corpus is None:
        return nan
    try:
        from tools import draft_openness as do
        st = json.loads((corpus / "format.json").read_text(encoding="utf-8"))["set"]
        ctx = do.context(work, work.parent / (work.name + "_universe"), st)
        S, C = do.collect(corpus, dump, f"g{g:03d}", ctx, log=lambda *x: None)
        return {"open_" + k: v for k, v in do.summary(S, C).items()}
    except Exception as e:                       # a diagnostic column never stops the log
        print(f"gen {g}: openness unreadable ({type(e).__name__}: {e})", flush=True)
        return nan


def draft_corpus(work: Path, g: int) -> Path | None:
    return next((c for c in (work / f"g{g:03d}" / "d", work / f"g{g:03d}" / "s0" / "d")
                 if (c / "cand_card.npy").is_file() and (c / "cand_card.npy").stat().st_size > 0), None)


def value_table(p: Path) -> dict:
    out = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        f = ln.split("\t")
        try:
            out[f[0].lower()] = float(f[1])
        except (ValueError, IndexError):
            pass
    return out


def commitment(work: Path, g: int) -> dict:
    """Generation g's commit_* columns (pool_commitment.offpair_ratio) from its draft corpus, its pools valued by the
    build values g built with; nan when the corpus is gone or unreadable."""
    nan = {f"commit_{k}": float("nan") for k in COMMIT_KS}
    corpus = draft_corpus(work, g)
    bv = work / f"g{g:03d}" / "s0" / "stack" / "build_values.tsv"
    if corpus is None or not bv.is_file():
        return nan
    try:
        from tools import pool_commitment as pc
        from tools.draft_state import load_universe
        st = json.loads((corpus / "format.json").read_text(encoding="utf-8"))["set"]
        ud = work.parent / (work.name + "_universe")
        uni = load_universe(ud / "draft_universe.bin", ud / "card_matrix.bin")[st]
        drafts, _, vals = pc.ours(corpus, uni, value_table(bv), 10 ** 9)
        return {f"commit_{k}": v for k, v in pc.offpair_ratio(drafts, vals, COMMIT_KS).items()}
    except Exception as e:                       # a diagnostic column never stops the log
        print(f"gen {g}: commitment unreadable ({type(e).__name__}: {e})", flush=True)
        return nan


def commitment_reference(work: Path) -> dict:
    """The commit_* reference: 17lands drafters (COMMIT_REF) valued by the work dir's table, computed once and kept in
    <work>/commit_reference.json so every generation is read against the same numbers."""
    p = work / "commit_reference.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    from tools import pool_commitment as pc
    store = ROOT / "data/17lands/picks" / f"draft_data_public.{COMMIT_REF['set']}.PremierDraft.npz"
    vt = work / ("wwd_build.tsv" if (work / "wwd_build.tsv").exists() else "wwd.tsv")
    if not store.is_file() or not vt.is_file():
        return {}
    drafts, _, vals = pc.humans(store, value_table(vt), COMMIT_REF["rank"], COMMIT_REF["drafts"], COMMIT_REF["seed"])
    ref = dict(COMMIT_REF, table=str(vt), n=len(drafts),
               ratio={str(k): v for k, v in pc.offpair_ratio(drafts, vals, COMMIT_KS).items()})
    p.write_text(json.dumps(ref), encoding="utf-8")
    return ref


def fmt(v) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else "%.6g" % v
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default <work>/feature_drift.tsv")
    ap.add_argument("--from-gen", type=int, default=15)
    ap.add_argument("--poll", type=int, default=0, help="seconds between looks for the next generation; 0 = one pass")
    a = ap.parse_args()
    out = a.out or a.work / "feature_drift.tsv"
    print("feature_drift_log: " + json.dumps({k: str(v) for k, v in vars(a).items()}), flush=True)
    print("commit_* reference: " + json.dumps(commitment_reference(a.work)), flush=True)
    old = tsv(out)
    done = {int(x["gen"]) for x in old}
    if not out.is_file():
        out.write_text("\t".join(COLUMNS) + "\n", encoding="utf-8")
    elif old and list(old[0].keys()) != COLUMNS:
        # a column added since the file was started: the rows already written keep their values, nan in the new ones
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text("\t".join(COLUMNS) + "\n" + "".join("\t".join(x.get(c, "nan") for c in COLUMNS) + "\n"
                                                           for x in old), encoding="utf-8")
        tmp.replace(out)
    prev_wwd, g = None, a.from_gen
    while True:
        if g in done:
            # *** A ROW ALREADY WRITTEN IS NEVER RECOMPUTED. *** The loop's cleanup deletes old generations' dirs, so a
            # restart that recomputed them would wait forever on one it can no longer read. Only its build values are
            # carried forward, for the next row's correlation, when they still exist.
            bv = a.work / f"g{g:03d}" / "s0" / "stack" / "build_values.tsv"
            prev_wwd = ({x["name"].lower(): float(x["wwd"]) for x in tsv(bv) if x.get("measured", "1") != "0"}
                        if bv.is_file() else None)
            g += 1
            continue
        got = row(a.work, g, prev_wwd)
        if got is None:
            if a.poll <= 0:
                break
            time.sleep(a.poll)
            continue
        r, prev_wwd = got
        if g not in done:
            with open(out, "a", encoding="utf-8") as f:
                f.write("\t".join(fmt(r[c]) for c in COLUMNS) + "\n")
                f.flush()
            print("gen %d: %s" % (g, "  ".join("%s %s" % (c, fmt(r[c])) for c in COLUMNS[1:])), flush=True)
        g += 1


if __name__ == "__main__":
    main()
