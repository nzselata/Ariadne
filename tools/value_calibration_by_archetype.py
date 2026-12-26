"""Is a value net calibrated per archetype, and can it rank positions within one? On the held-out games of the corpora it
was fit on, per format and deciding seat's archetype and per turn band: its mean prediction vs the mean outcome (bias),
its MSE, and its AUC (how often a won position outscores a lost one of the same archetype and band; 0.5 = no resolution).

A control deck's positions valued too low everywhere is a BIAS (a recalibration fixes it); positions it cannot order is
missing RESOLUTION (only better labels or inputs fix that). The two look the same in a pooled MSE.

The held-out games are train_value's own split (holdout_split, the same seed and holdout, the corpora in the fit's
--corpus order). Corpus k's draw depends only on the corpora before it, so --corpus lists the fit's FIRST corpora and
only those are opened. --pilot scores a second net (the pilot's own value head) on the same rows, each net reading the
opponent zones it was trained on. Archetypes are also pooled per format into CONTROL (by name) and the rest, the
comparison the measurement exists for.

Rows are scored as they arrive and written to <out>.rows.tsv (flushed per batch); the summary is computed from them at
the end, or again with --from-rows. It needs the GPU to itself: never run it beside a live loop's serve JVM.

--unseen scores EVERY row of corpora the net never trained on (no holdout split). Without --formats (limited) every row
is format "limited", archetype "?".

*** THE LATE GAME (--life-shift K): does the net know the long game is its own? *** Three readouts, in <out>.late.tsv:
  1. RESOLUTION BY TURNS LEFT. Per row-turn band and by how many turns the game went on after the row, the net's AUC
     beside two linear baselines fit on the other half of the games: BOARD (life, turn, creatures, power, toughness,
     untapped, lands, mana) and BOARD+CARDS (plus hand, graveyard and library sizes). Near the end the board decides;
     in the rows far from the end the winner is who wins the long game, and a net above BOARD+CARDS there reads card
     quality, not counts. The baselines are fit on all rows of the band (never on turns left, which is the future).
  2. COMEBACKS: rows far from the end where BOARD says the seat is behind. The net's AUC and its mean value for the
     seats that go on to win vs those that lose.
  3. TIME AND LIFE. The net re-valued with K life added to both seats (time), to mine only and to theirs only. Adding
     time pulls any value toward zero, whatever the net knows, so the time effect is read as its RESIDUAL after a fit on
     V (and V^2) per band: does it predict who wins the long games, and does it track the deck-quality difference
     (mean within-set wwd z of the two decklists, --wwd)? Own life against their life (mine-only minus the K damage
     to them) is the solver's incentive: a control seat should value its own life over chip damage.
  4. WHAT REMOVAL IN HAND IS WORTH (--removal-from TABLE: the spell column of a tools/deviation_value_by_deck
     --kill-out table, the cards the pilot cast as kills). On every row whose seat holds one, the net re-values the row
     with that card taken out of the hand (its slot emptied, the hand size one lower), and, where the hand also holds a
     basic land, with the land taken out instead. V minus each is what the net prices the card at; the removal's
     premium over a land is the price of the answer itself, net of having one more card. Split by whether their side
     has a creature, the biggest one's printed power + toughness, and the turn. Hands are the seat's own cards, so the
     edit touches nothing the seat cannot see.
*** THE EDIT IS MADE ONLY WHERE NEITHER SEAT HAS A CLOCK. *** Life reaches the encoding through the two life slots AND
the race slots (RaceFeatures, a block simulation Python cannot repeat). With no clock at a life total there is none at a
higher one, so on those rows the edited input is the one Java would have written (except a card whose own stats read
its controller's life). Every other row gets no counterfactual (NaN), never a half-edited input.

    .venv\\Scripts\\python.exe -m tools.value_calibration_by_archetype --init checkpoints/multi4/judge_v8.pt \\
        --opp-view estimate_hand --pilot checkpoints/multi4/gen020.pt --pilot-opp-view recorded \\
        --corpus data/az/c_multi4pool_c00 data/az/c_multi4pool_c01 data/az/c_multi4pool_c02 data/az/c_multi4pool_c03 \\
        --formats data/constructed/std_som_2010 data/constructed/std_isd_2011 data/constructed/std_dgm_2013 \\
            data/constructed/std_frf_2015 --out logs/judge_v8_calibration
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH           # noqa: E402
from mtg_az import rnad_corpus                  # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus       # noqa: E402
from mtg_az.rnad_feed import NetFeed            # noqa: E402
from tools.train_rnad import build_net          # noqa: E402
from tools.train_value import holdout_split, value_of   # noqa: E402
from tools.wide_eval_edges import format_archetypes    # noqa: E402

BANDS = (("t<=4", 0, 4), ("t5-8", 5, 8), ("t9-12", 9, 12), ("t13+", 13, 10 ** 6))
LEFT = (("left<=4", 0, 4), ("left5-10", 5, 10), ("left11+", 11, 10 ** 6))   # game turns from the row to the game's end
BOARD = ("my_life", "opp_life", "turn", "is_my_turn", "my_creature_count", "opp_creature_count", "my_total_power",
         "opp_total_power", "my_total_toughness_left", "opp_total_toughness_left", "my_untapped_creatures",
         "opp_untapped_creatures", "my_lands", "opp_lands", "my_mana_capacity", "opp_mana_capacity",
         "my_battlefield_size", "opp_battlefield_size")
CARDS = ("my_hand_size", "opp_hand_size", "my_graveyard_size", "opp_graveyard_size", "my_library_size",
         "opp_library_size")
CLOCKS = ("race_my_clock_inv", "race_opp_clock_inv")
CONTROL_WORDS = {"control", "flash", "go"}


def is_control(name: str) -> bool:
    """An archetype the control comparison pools, by a WHOLE word of its name (the archetype tables name shells by what
    they are): substrings caught Goblins and Golgari as "go"."""
    import re
    return bool(CONTROL_WORDS & set(re.findall(r"[a-z]+", name.lower())))


def auc(v, y):
    """P(a won position's value > a lost one's), ties half; NaN without both kinds. Draws (y == 0) are left out."""
    w, l_ = v[y > 0], v[y < 0]
    if len(w) == 0 or len(l_) == 0:
        return float("nan")
    allv = np.concatenate([w, l_])
    order = allv.argsort(kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2          # tied values share their average rank
        i = j + 1
    return float((ranks[:len(w)].sum() - len(w) * (len(w) + 1) / 2) / (len(w) * len(l_)))


def group_table(label, v, y, t, g, fmt, ctl):
    """Per format and group (control / other), overall and per turn band: AUC / bias and rows."""
    print(f"\n{label}: per format, CONTROL vs OTHER (cells: auc / bias  rows)", flush=True)
    print(f"{'format':<14} {'group':<8} {'games':>6} {'all':>18} " + " ".join(f"{b:>18}" for b, _, _ in BANDS),
          flush=True)
    for f_ in sorted(set(fmt)):
        for gname, gm in (("control", ctl), ("other", ~ctl)):
            m = (fmt == f_) & gm
            if not m.any():
                continue
            cells = []
            for lo, hi in ((0, 10 ** 6),) + tuple((lo, hi) for _, lo, hi in BANDS):
                mb = m & (t >= lo) & (t <= hi)
                cells.append(f"{auc(v[mb], y[mb]):.2f}/{v[mb].mean() - y[mb].mean():+.2f} {mb.sum():>6}"
                             if mb.sum() >= 50 else "-")
            print(f"{f_:<14} {gname:<8} {len(set(g[m])):>6} " + " ".join(f"{c:>18}" for c in cells), flush=True)


def summarize(rows_path: Path, min_rows: int, out_path: Path | None):
    cols = defaultdict(list)
    with open(rows_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            for k, x in r.items():
                cols[k].append(x)
    v = np.array(cols["v"], dtype=np.float64)
    vp = np.array(cols["vp"], dtype=np.float64) if cols.get("vp") and cols["vp"][0] != "" else None
    y = np.array(cols["y"], dtype=np.float64)
    t = np.array(cols["turn"], dtype=np.int64)
    g = np.array([f"{a}:{b}" for a, b in zip(cols["corpus"], cols["game"])])
    fmt = np.array(cols["format"])
    arch = np.array(cols["archetype"])
    ctl = np.array([is_control(x) for x in arch])
    print(f"{rows_path}: {len(v)} held-out rows, {len(set(g))} games", flush=True)
    print("control archetypes: " + "; ".join(sorted(set(arch[ctl]))), flush=True)
    print(f"JUDGE ALL: bias {v.mean() - y.mean():+.3f}  mse {((v - y) ** 2).mean():.3f}  auc {auc(v, y):.3f}", flush=True)
    if vp is not None:
        print(f"PILOT ALL: bias {vp.mean() - y.mean():+.3f}  mse {((vp - y) ** 2).mean():.3f}  auc {auc(vp, y):.3f}",
              flush=True)
    group_table("JUDGE", v, y, t, g, fmt, ctl)
    if vp is not None:
        group_table("PILOT value head", vp, y, t, g, fmt, ctl)
    out = open(out_path, "w", encoding="utf-8") if out_path else None
    if out:
        out.write("net\tformat\tarchetype\tcontrol\tband\trows\tgames\tmean_v\tmean_y\tbias\tmse\tauc\n")
    print(f"\nJUDGE per archetype (archetypes with {min_rows}+ rows; band cells auc/bias)", flush=True)
    for f_ in sorted(set(fmt)):
        mf = fmt == f_
        print(f"\n== {f_}", flush=True)
        print(f"{'archetype':<36} {'rows':>6} {'games':>5} {'mean_y':>6} {'bias':>6} {'auc':>5} | "
              + " ".join(f"{b:>11}" for b, _, _ in BANDS), flush=True)
        for a_ in sorted(set(arch[mf]), key=lambda a: auc(v[mf & (arch == a)], y[mf & (arch == a)])):
            m = mf & (arch == a_)
            if out:
                for name, vv in (("judge", v), ("pilot", vp)):
                    if vv is None:
                        continue
                    for b, lo, hi in (("all", 0, 10 ** 6),) + BANDS:
                        mb = m & (t >= lo) & (t <= hi)
                        if mb.any():
                            out.write(f"{name}\t{f_}\t{a_}\t{int(is_control(a_))}\t{b}\t{mb.sum()}\t{len(set(g[mb]))}"
                                      f"\t{vv[mb].mean():.4f}\t{y[mb].mean():.4f}\t{vv[mb].mean() - y[mb].mean():.4f}"
                                      f"\t{((vv[mb] - y[mb]) ** 2).mean():.4f}\t{auc(vv[mb], y[mb]):.4f}\n")
            if m.sum() < min_rows:
                continue
            bands = []
            for b, lo, hi in BANDS:
                mb = m & (t >= lo) & (t <= hi)
                bands.append(f"{auc(v[mb], y[mb]):.2f}/{v[mb].mean() - y[mb].mean():+.2f}" if mb.sum() >= 50 else "-")
            print(f"{('*' if is_control(a_) else ' ') + a_[:35]:<36} {m.sum():>6} {len(set(g[m])):>5} "
                  f"{y[m].mean():>+6.2f} {v[m].mean() - y[m].mean():>+6.2f} {auc(v[m], y[m]):>5.3f} | "
                  + " ".join(f"{x:>11}" for x in bands), flush=True)
    if out:
        out.close()


def _split_half(g):
    """True for the games the baselines are FIT on, by a hash of the game key: the readouts score the other half."""
    import zlib
    return np.array([zlib.crc32(x.encode()) % 2 == 0 for x in g])


def _ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    w, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return w


def _pred(w, X):
    return np.column_stack([np.ones(len(X)), X]) @ w


def late_game_summary(cols, out_path: Path):
    """The three late-game readouts of the module docstring, from the rows file's columns."""
    def f64(k):
        return np.array(cols[k], dtype=np.float64)
    v, y, t = f64("v"), f64("y"), np.array(cols["turn"], dtype=np.int64)
    left = np.array(cols["end_turn"], dtype=np.int64) - t
    g = np.array([f"{a}:{b}" for a, b in zip(cols["corpus"], cols["game"])])
    fit = _split_half(g)
    keep = (y != 0) & np.isfinite(y)
    Xb = np.column_stack([f64("s_" + k) for k in BOARD])
    Xc = np.column_stack([Xb] + [f64("s_" + k) for k in CARDS])
    pb = np.full(len(v), np.nan)
    pc = np.full(len(v), np.nan)
    for _, lo, hi in BANDS:
        mb = (t >= lo) & (t <= hi) & keep
        if (mb & fit).sum() < 100:
            continue
        pb[mb] = _pred(_ols(Xb[mb & fit], y[mb & fit]), Xb[mb])
        pc[mb] = _pred(_ols(Xc[mb & fit], y[mb & fit]), Xc[mb])
    ev = ~fit & keep
    out = open(out_path, "w", encoding="utf-8")
    out.write("readout\tband\tleft\tsubset\trows\tgames\tstat\tvalue\n")

    def put(readout, band, lf, subset, m, stat, val):
        out.write(f"{readout}\t{band}\t{lf}\t{subset}\t{int(m.sum())}\t{len(set(g[m]))}\t{stat}\t{val:.4f}\n")
        out.flush()

    print("\nLATE GAME 1: AUC by turns left (scored on the half of the games the baselines were not fit on)", flush=True)
    print(f"{'band':<7} {'left':<9} {'rows':>7} {'net':>6} {'board':>6} {'+cards':>6} {'net-+cards':>10}", flush=True)
    for b, lo, hi in BANDS:
        for lf, l0, l1 in LEFT:
            m = ev & (t >= lo) & (t <= hi) & (left >= l0) & (left <= l1) & np.isfinite(pc)
            if m.sum() < 200:
                continue
            an, ab, ac = auc(v[m], y[m]), auc(pb[m], y[m]), auc(pc[m], y[m])
            print(f"{b:<7} {lf:<9} {m.sum():>7} {an:>6.3f} {ab:>6.3f} {ac:>6.3f} {an - ac:>+10.3f}", flush=True)
            for st, val in (("auc_net", an), ("auc_board", ab), ("auc_board_cards", ac)):
                put(1, b, lf, "all", m, st, val)

    print("\nLATE GAME 2: COMEBACKS -- rows 11+ turns from the end where BOARD says the seat is behind", flush=True)
    print(f"{'band':<7} {'rows':>7} {'won%':>6} {'net auc':>8} {'+cards auc':>10} {'net V won':>10} {'net V lost':>10} "
          f"{'board won':>10} {'board lost':>10}", flush=True)
    for b, lo, hi in BANDS:
        m = ev & (t >= lo) & (t <= hi) & (left >= 11) & (pb < 0)
        if m.sum() < 200:
            continue
        w, l_ = m & (y > 0), m & (y < 0)
        print(f"{b:<7} {m.sum():>7} {100 * w.sum() / m.sum():>5.1f}% {auc(v[m], y[m]):>8.3f} {auc(pc[m], y[m]):>10.3f} "
              f"{v[w].mean():>+10.3f} {v[l_].mean():>+10.3f} {pb[w].mean():>+10.3f} {pb[l_].mean():>+10.3f}", flush=True)
        for st, val in (("won_share", w.sum() / m.sum()), ("auc_net", auc(v[m], y[m])),
                        ("auc_board_cards", auc(pc[m], y[m])), ("net_v_won", v[w].mean()),
                        ("net_v_lost", v[l_].mean()), ("board_won", pb[w].mean()), ("board_lost", pb[l_].mean())):
            put(2, b, "left11+", "board_behind", m, st, val)

    if "v_time" not in cols:
        out.close()
        return
    vt, vm, vo = f64("v_time"), f64("v_me"), f64("v_opp")
    dq = f64("deck_q") - f64("opp_deck_q")
    has = np.isfinite(vt) & keep
    dt = vt - v
    own = (vm - v) - (v - vo)            # K of my life minus K of damage to them, in value
    dt_r = np.full(len(v), np.nan)
    own_r = np.full(len(v), np.nan)
    for _, lo, hi in BANDS:
        mb = has & (t >= lo) & (t <= hi)
        if mb.sum() < 100:
            continue
        X = np.column_stack([v[mb], v[mb] ** 2])
        dt_r[mb] = dt[mb] - _pred(_ols(X, dt[mb]), X)
        own_r[mb] = own[mb] - _pred(_ols(X, own[mb]), X)
    shift = cols.get("life_shift", ["?"])[0]
    print(f"\nLATE GAME 3: +{shift} life, rows with no clock either way (every game: the residual is on V alone)",
          flush=True)
    print(f"{'band':<7} {'left':<9} {'rows':>7} {'dTime':>7} {'auc dT_r':>8} {'r(dT_r,dq)':>10} {'myLife':>7} "
          f"{'theirs':>7} {'auc own_r':>9} {'r(own_r,dq)':>11} {'auc dq':>6}", flush=True)

    def corr(a_, b_):
        return float(np.corrcoef(a_, b_)[0, 1]) if len(a_) > 2 and a_.std() > 0 and b_.std() > 0 else float("nan")
    for b, lo, hi in BANDS:
        for lf, l0, l1 in LEFT + (("any", 0, 10 ** 6),):
            m = has & (t >= lo) & (t <= hi) & (left >= l0) & (left <= l1) & np.isfinite(dt_r) & np.isfinite(dq)
            if m.sum() < 200:
                continue
            row = {"d_time": dt[m].mean(), "auc_dtime_resid": auc(dt_r[m], y[m]),
                   "r_dtime_resid_deckq": corr(dt_r[m], dq[m]),
                   "d_my_life": (vm - v)[m].mean(), "d_their_damage": (v - vo)[m].mean(),
                   "auc_own_resid": auc(own_r[m], y[m]), "r_own_resid_deckq": corr(own_r[m], dq[m]),
                   "auc_deckq": auc(dq[m], y[m])}
            print(f"{b:<7} {lf:<9} {m.sum():>7} {row['d_time']:>+7.3f} {row['auc_dtime_resid']:>8.3f} "
                  f"{row['r_dtime_resid_deckq']:>+10.3f} {row['d_my_life']:>+7.3f} {row['d_their_damage']:>+7.3f} "
                  f"{row['auc_own_resid']:>9.3f} {row['r_own_resid_deckq']:>+11.3f} {row['auc_deckq']:>6.3f}", flush=True)
            for st, val in row.items():
                put(3, b, lf, "no_clock", m, st, val)
    out.close()


def removal_summary(cols, out_path: Path):
    """Readout 5 of the module docstring, from the rows file's columns."""
    def f64(k):
        return np.array(cols[k], dtype=np.float64)
    v, vr, vl = f64("v"), f64("v_drop_removal"), f64("v_drop_land")
    t = np.array(cols["turn"], dtype=np.int64)
    pt, nc = f64("opp_max_pt"), f64("opp_creatures")
    card = np.array(cols["hand_removal"])
    has = np.isfinite(vr)
    both = has & np.isfinite(vl)
    dr, dl = v - vr, v - vl
    out = open(out_path, "a", encoding="utf-8")
    print(f"\nLATE GAME 5: WHAT REMOVAL IN HAND IS WORTH TO THE NET ({int(has.sum())} rows holding removal, "
          f"{int(both.sum())} of them also a basic land)", flush=True)
    print(f"{'cell':<26} {'rows':>7} {'removal':>8} {'land':>8} {'premium':>8} {'se':>7}", flush=True)

    def row(name, m):
        mb = m & both
        if m.sum() < 50:
            return
        prem = (dr - dl)[mb]
        se = prem.std() / np.sqrt(len(prem)) if len(prem) > 1 else float("nan")
        print(f"{name:<26} {int(m.sum()):>7} {dr[m].mean():>+8.4f} {dl[mb].mean() if mb.any() else float('nan'):>+8.4f} "
              f"{prem.mean() if mb.any() else float('nan'):>+8.4f} {se:>7.4f}", flush=True)
        for st, val in (("removal", dr[m].mean()), ("land", dl[mb].mean() if mb.any() else float("nan")),
                        ("premium", prem.mean() if mb.any() else float("nan"))):
            out.write(f"5\t{name}\t\thand_removal\t{int(m.sum())}\t0\t{st}\t{val:.5f}\n")
        out.flush()
    row("all", has)
    print("-- their board", flush=True)
    row("no creature of theirs", has & (nc == 0))
    for lo, hi, nm in ((1, 3, "biggest P+T<=3"), (4, 5, "biggest P+T 4-5"), (6, 7, "biggest P+T 6-7"),
                       (8, 99, "biggest P+T 8+")):
        row(nm, has & (nc > 0) & (pt >= lo) & (pt <= hi))
    print("-- turn", flush=True)
    for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 99)):
        row(f"t{lo}-{hi}", has & (t >= lo) & (t <= hi))
    print("-- turn x their board", flush=True)
    for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 99)):
        row(f"t{lo}-{hi} no creature", has & (t >= lo) & (t <= hi) & (nc == 0))
        row(f"t{lo}-{hi} creature", has & (t >= lo) & (t <= hi) & (nc > 0))
    print("-- by card (the most-held)", flush=True)
    names, counts = np.unique(card[has], return_counts=True)
    for nm in names[np.argsort(-counts)][:15]:
        row(nm[:26], has & (card == nm))
    out.close()


def deck_quality(wwd_path: Path):
    """{deck path: copies-weighted mean within-set wwd z of its non-land cards found in the table} (a card in several
    sets takes its mean). The quality of a seat's whole deck, read without any outcome of the games scored here."""
    per = defaultdict(list)
    for ln in open(wwd_path, encoding="utf-8"):
        if ln.startswith("#") or not ln.strip():
            continue
        _, name, z = ln.rstrip("\n").split("\t")
        per[name.lower()].append(float(z))
    zmap = {k: sum(x) / len(x) for k, x in per.items()}
    memo = {}

    def q(path: str) -> float:
        if path not in memo:
            tot = n = 0.0
            main = False
            for ln in open(path, encoding="utf-8"):
                ln = ln.strip()
                if ln.startswith("["):
                    main = ln.lower() == "[main]"
                    continue
                if not main or not ln:
                    continue
                cnt, _, name = ln.partition(" ")
                z = zmap.get(name.split("|")[0].strip().lower())
                if z is not None:
                    tot += int(cnt) * z
                    n += int(cnt)
            memo[path] = tot / n if n else float("nan")
        return memo[path]
    return q


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init", type=Path, help="the value net checkpoint (train_value's output)")
    ap.add_argument("--corpus", type=Path, nargs="+",
                    help="the fit's FIRST corpora, in its --corpus order; every one listed is scored")
    ap.add_argument("--opp-view", choices=rnad_corpus.OPP_VIEWS, default="recorded", help="as the fit was trained")
    ap.add_argument("--pilot", type=Path, default=None, help="also score this net's value head (the pilot's)")
    ap.add_argument("--pilot-opp-view", choices=rnad_corpus.OPP_VIEWS, default="recorded",
                    help="the opponent zones the pilot reads")
    ap.add_argument("--holdout", type=float, default=0.1, help="as the fit")
    ap.add_argument("--seed", type=int, default=0, help="as the fit")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--formats", nargs="+", default=None,
                    help="format directories (deck -> archetype); omitted for limited: format 'limited', archetype '?'")
    ap.add_argument("--unseen", action="store_true",
                    help="score EVERY row: corpora the net never trained on (no holdout split)")
    ap.add_argument("--life-shift", type=float, default=0.0,
                    help="> 0: the late-game readouts; re-value no-clock rows with this much life added (both, mine, "
                         "theirs) and write turns-left, the baseline inputs and the deck qualities per row")
    ap.add_argument("--wwd", type=Path, default=None,
                    help="--life-shift: the per-card within-set wwd table the deck qualities are read from")
    ap.add_argument("--removal-from", type=Path, default=None,
                    help="readout 4, what removal in hand is worth: a tools/deviation_value_by_deck --kill-out table, "
                         "whose spell column names the removal")
    ap.add_argument("--removal-min", type=int, default=30,
                    help="with --removal-from: a card is removal when it was cast as a kill at least this many times")
    ap.add_argument("--games-per-corpus", type=int, default=0,
                    help="> 0: score only this many games per corpus, drawn with --seed (a run sized to minutes)")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--min-rows", type=int, default=300, help="archetypes with fewer held-out rows are not printed")
    ap.add_argument("--out", type=Path, required=True, help="prefix: <out>.rows.tsv and <out>.tsv")
    ap.add_argument("--from-rows", action="store_true", help="only summarise an existing <out>.rows.tsv")
    a = ap.parse_args()
    rows_path = Path(str(a.out) + ".rows.tsv")
    if not a.from_rows:
        print("resolved: " + " ".join(f"{k}={v}" for k, v in sorted(vars(a).items())), flush=True)
        arch = format_archetypes(a.formats) if a.formats else {}
        late = a.life_shift > 0
        if late and a.wwd is None:
            raise SystemExit("--life-shift needs --wwd (the deck-quality table)")
        dq = deck_quality(a.wwd) if late else None
        header = "corpus\tgame\tseat\tturn\tformat\tarchetype\tv\tvp\ty"
        if late:
            # s_ prefix: the scalar "turn" would otherwise shadow the row's own turn column
            header += ("\tend_turn\tlife_shift\t" + "\t".join("s_" + k for k in BOARD + CARDS + CLOCKS)
                       + "\tdeck_q\topp_deck_q\tv_time\tv_me\tv_opp")
        removal_names = None
        if a.removal_from is not None:
            # a card counts as removal when the pilot cast it as a kill at least --removal-min times: a pump aimed at an
            # Illusion (sacrificed when targeted) is a kill too, but holding a Giant Growth is not holding an answer
            from collections import Counter as _Counter
            _held = _Counter(r["spell"] for r in csv.DictReader(open(a.removal_from, encoding="utf-8"), delimiter="\t")
                             if r.get("spell") and r["spell"] != "?")
            removal_names = {nm for nm, k in _held.items() if k >= a.removal_min}
            header += "\thand_removal\topp_max_pt\topp_creatures\tv_drop_removal\tv_drop_land"
            import json as _json
            _seg = {str(e["name"]).lower(): str(e.get("segment", ""))
                    for e in _json.load(open(ROOT / "data/catalog.json", encoding="utf-8"))}

            def _pt(nm):
                parts = [x.strip() for x in _seg.get(nm, "").split("|")]
                try:
                    return sum(int(x) for x in parts[-1].split("/")[:2]) if parts and "/" in parts[-1] else None
                except ValueError:
                    return None
            print(f"readout 4: {len(removal_names)} removal cards from {a.removal_from}", flush=True)
        ck = torch.load(a.init, map_location=a.device, weights_only=False)
        pk = torch.load(a.pilot, map_location=a.device, weights_only=False) if a.pilot else None
        rng = np.random.default_rng(a.seed)
        done = set()
        if rows_path.exists():
            # *** RESUME: a corpus counts as scored only with its #END line. *** A corpus cut off mid-way keeps none of
            # its rows and is scored again, so no game is counted twice.
            keep = open(rows_path, encoding="utf-8").readlines()
            if keep and keep[0].rstrip("\n") != header:
                raise SystemExit(f"{rows_path} was written with other columns: score to a new --out")
            done = {ln.rstrip("\n").split("\t")[1] for ln in keep if ln.startswith("#END\t")}
            with open(rows_path, "w", encoding="utf-8") as fh:
                fh.writelines(ln for ln in keep if ln.startswith(("corpus\t", "#END\t")) or ln.split("\t")[0] in done)
            print(f"resuming: corpora already scored {sorted(done)}", flush=True)
        out = open(rows_path, "a", encoding="utf-8")
        if out.tell() == 0:
            out.write(header + "\n")
            out.flush()
        net = pnet = None
        t0 = last = time.time()
        scored = 0
        for p in a.corpus:
            c = RnadCorpus(p, expect_layout_hash=LAYOUT_HASH, opp_view=a.opp_view)
            if a.unseen:
                is_held = np.ones(len(c.game), dtype=bool)
            else:
                _, is_held = holdout_split(c, Path(p), rng, a.holdout, 1.0, a.seed)   # in order: repeats the fit's draws
            if a.games_per_corpus > 0:
                games = np.unique(c.game)
                pick = np.random.default_rng(a.seed).choice(games, min(len(games), a.games_per_corpus), replace=False)
                is_held = is_held & np.isin(c.game, pick)
            if p.name in done:
                continue
            sidx = {n: i for i, n in enumerate(c.fmt["scalars"])}
            if removal_names is not None:
                from tools.read_corpus import load_card_table
                _, _, cnames = load_card_table(Path(p))
                rem_ids = np.array([i for i, nm in enumerate(cnames) if nm in removal_names], dtype=np.int64)
                land_ids = np.array([i for i, nm in enumerate(cnames)
                                     if nm in ("plains", "island", "swamp", "mountain", "forest")], dtype=np.int64)
                pt_of = np.array([(_pt(nm) if nm else None) or -1 for nm in cnames], dtype=np.int64)
                mcz = int(c.fmt["max_cards"])
            if late:
                missing = [k for k in BOARD + CARDS + CLOCKS if k not in sidx]
                if missing:
                    raise SystemExit(f"{p}: scalars {missing} are not in this corpus's layout")
            f = NetFeed(torch, a.device, c, a.matrix)
            if net is None:
                net = build_net(c, f, a.device, ck["trunk_depth"], ck["hidden_dim"])
                net.load_state_dict(ck["model_state_dict"])
                net.eval()
            cp = fp = pit = None
            te = np.flatnonzero(is_held)
            if pk is not None:
                cp = RnadCorpus(p, expect_layout_hash=LAYOUT_HASH, opp_view=a.pilot_opp_view)
                fp = NetFeed(torch, a.device, cp, a.matrix)
                if pnet is None:
                    pnet = build_net(cp, fp, a.device, pk["trunk_depth"], pk["hidden_dim"])
                    pnet.load_state_dict(pk["model_state_dict"])
                    pnet.eval()
                pit = cp.iter_batches(te, a.batch_size, shuffle=False)
            decks = {}
            ends = {}
            for r in csv.DictReader(open(Path(p) / "games.tsv", encoding="utf-8"), delimiter="\t"):
                if r.get("corpus_game", "") != "":
                    decks[int(r["corpus_game"])] = r["decks"].split(";")
                    ends[int(r["corpus_game"])] = int(r["turns"])
            for b in c.iter_batches(te, a.batch_size, shuffle=False):
                db = f.value_batch(b)
                v = value_of(net, f, db).float().cpu().numpy()
                if late:
                    sc = db["scalars"]
                    sv = sc.float().cpu().numpy()
                    # no clock either way: the race slots stay what Java wrote at any higher life (module docstring)
                    noclock = (sc[:, sidx["race_my_clock_inv"]] == 0) & (sc[:, sidx["race_opp_clock_inv"]] == 0)
                    cf = {}
                    for name, dm, do in (("time", 1, 1), ("me", 1, 0), ("opp", 0, 1)):
                        s2 = sc.clone()
                        s2[:, sidx["my_life"]] += dm * a.life_shift / 20.0     # the slot is life / 20 (StateEncoder)
                        s2[:, sidx["opp_life"]] += do * a.life_shift / 20.0
                        vv = value_of(net, f, {**db, "scalars": s2}).float()
                        cf[name] = torch.where(noclock, vv, torch.full_like(vv, float("nan"))).cpu().numpy()
                if removal_names is not None:
                    # zone 0 of the seat's own view is its hand: one removal (or a basic land) taken out, its slot
                    # emptied (id 0, the pad: the net masks it) and its features zeroed, the hand size one lower
                    zs = db["zone_slot"]
                    hand = zs[:, :mcz].cpu().numpy()
                    opp_bf = zs[:, 2 * mcz:3 * mcz].cpu().numpy()
                    in_rem = np.isin(hand, rem_ids)
                    in_land = np.isin(hand, land_ids)
                    r_slot = np.where(in_rem.any(1), in_rem.argmax(1), -1)
                    l_slot = np.where(in_land.any(1), in_land.argmax(1), -1)
                    opt = np.where(opp_bf > 0, pt_of[np.clip(opp_bf, 0, len(pt_of) - 1)], -1)
                    opp_max_pt = opt.max(1)
                    opp_n = (opt > 0).sum(1)

                    def dropped(slots):
                        z2, f2, s2 = zs.clone(), db["zone_feat"].clone(), db["scalars"].clone()
                        live = np.flatnonzero(slots >= 0)
                        if len(live):
                            ri = torch.as_tensor(live, device=zs.device)
                            si = torch.as_tensor(slots[live], device=zs.device)
                            z2[ri, si] = 0
                            f2[ri, si] = 0
                            s2[ri, sidx["my_hand_size"]] -= 0.1            # the slot is hand size / 10 (StateEncoder)
                        vv = value_of(net, f, {**db, "zone_slot": z2, "zone_feat": f2, "scalars": s2}).float()
                        out_ = vv.cpu().numpy().astype(np.float64)
                        out_[slots < 0] = np.nan
                        return out_
                    v_dr = dropped(r_slot)
                    v_dl = dropped(np.where(r_slot >= 0, l_slot, -1))
                rows = b.row
                vp = None
                if pit is not None:
                    bp = next(pit)
                    if not np.array_equal(bp.row, rows):
                        raise SystemExit("the pilot's batches are not the judge's rows")
                    vp = value_of(pnet, fp, fp.value_batch(bp)).float().cpu().numpy()
                y = c.result[rows].astype(np.float32)
                lines = []
                for i, r in enumerate(rows):
                    gm, seat = int(c.game[r]), int(c.seat[r])
                    d = decks.get(gm)
                    if d is None or seat >= len(d):
                        fm, an = "?", "?"
                    else:
                        dp = Path(d[seat])
                        fm = dp.parent.parent.name
                        an = arch.get(f"{fm}/{dp.stem}", "?")
                    if not a.formats:
                        fm, an = "limited", "?"
                    pv = "" if vp is None else f"{vp[i]:.5f}"
                    ln = f"{p.name}\t{gm}\t{seat}\t{int(c.turn[r])}\t{fm}\t{an}\t{v[i]:.5f}\t{pv}\t{y[i]:.0f}"
                    if late:
                        sl = "\t".join(f"{sv[i, sidx[k]]:.5g}" for k in BOARD + CARDS + CLOCKS)
                        q_me = dq(d[seat]) if d is not None and seat < len(d) else float("nan")
                        q_op = dq(d[1 - seat]) if d is not None and len(d) == 2 else float("nan")
                        ln += (f"\t{ends.get(gm, -1)}\t{a.life_shift:g}\t{sl}\t{q_me:.4f}\t{q_op:.4f}"
                               f"\t{cf['time'][i]:.5f}\t{cf['me'][i]:.5f}\t{cf['opp'][i]:.5f}")
                    if removal_names is not None:
                        rn = cnames[int(hand[i, r_slot[i]])] if r_slot[i] >= 0 else ""
                        ln += (f"\t{rn}\t{int(opp_max_pt[i])}\t{int(opp_n[i])}\t{v_dr[i]:.5f}\t{v_dl[i]:.5f}")
                    lines.append(ln + "\n")
                out.writelines(lines)
                out.flush()
                scored += len(rows)
                if time.time() - last > 60:
                    last = time.time()
                    print(f"  {p.name}: {scored} rows scored, {last - t0:.0f} s", flush=True)
            out.write(f"#END\t{p.name}\n")
            out.flush()
            print(f"{p.name}: {len(te)} held-out rows scored ({scored} total, {time.time() - t0:.0f} s)", flush=True)
        out.close()
    # the summary reads rows only, never END markers
    clean = Path(str(a.out) + ".rows.clean.tsv")
    # only corpora scored to their #END: a run stopped mid-corpus leaves that corpus's rows cut at an arbitrary game
    lines = open(rows_path, encoding="utf-8").readlines()
    ended = {ln.rstrip("\n").split("\t")[1] for ln in lines if ln.startswith("#END\t")}
    cut = {ln.split("\t", 1)[0] for ln in lines[1:] if not ln.startswith("#END")} - ended
    if cut:
        print(f"summary leaves out the unfinished corpora {sorted(cut)}", flush=True)
    with open(clean, "w", encoding="utf-8") as fo:
        fo.writelines(ln for i, ln in enumerate(lines)
                      if i == 0 or (not ln.startswith("#END") and ln.split("\t", 1)[0] in ended))
    summarize(clean, a.min_rows, Path(str(a.out) + ".tsv"))
    cols = defaultdict(list)
    with open(clean, encoding="utf-8") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        if "end_turn" in (rd.fieldnames or []):
            for r in rd:
                for k, x in r.items():
                    cols[k].append(x)
            late_game_summary(cols, Path(str(a.out) + ".late.tsv"))
    if a.removal_from is not None:
        cols = defaultdict(list)
        with open(clean, encoding="utf-8") as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            if "v_drop_removal" in (rd.fieldnames or []):
                for r in rd:
                    for k, x in r.items():
                        cols[k].append(x)
                removal_summary(cols, Path(str(a.out) + ".late.tsv"))


if __name__ == "__main__":
    main()
