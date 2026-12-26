"""Did how open our colours were in a pod change the decks we drafted and how they did, and did our drafters read it?

Builds on: tools/draft_state (load_columns, load_universe), tools/pair_drawn_value (main_colours, spell_colours),
tools/feature_drift_log.read_deck (the deck dumps), tools/pool_strength.centre (pod-centring). Searched: pool_strength, deck_health, pool_concentration,
human_pool_concentration (pools, share and colour concentration only; nothing on neighbours or signals).

Per drafted seat of each generation given (its draft corpus d/ and deck dumps dump/), with the deck's colour pair by the
one rule (pair_drawn_value.main_colours):

  competition   per pack, the colours the seat's deck shares with the deck of the seat FEEDING it that pack (0-2; the
                feeder read from the corpus itself: the seat whose pick-1 pack, minus its pick, is this seat's pick 2)
  openness      in pack 1, picks 2-8, how late the candidates of each colour were against their usual pick (pick within
                the pack minus ATA, card_draft_position.tsv): their mean, and the count of cards seen PAST their ATA
                (cards that would usually be gone; the mean is dominated by how many weak cards a pack holds)
  quality       the deck's mean build value per spell copy (wwd_build.tsv, else wwd.tsv); the seat's pod win share

  A. share and quality against competition (total over the three packs; and per feeder: packs 1 and 3 share one)
  B. signal reading: for each seat and colour, whether the colour ends in the deck, against its pack-1 lateness, with
     the seat's own picks of it by then held fixed (a linear probability fit, colour fixed effects)
  C. share and quality against the openness of the deck's own colours

Share and quality are compared within the pod (pod-centred). Every slope carries a pod-clustered standard error. Rows
print as they are computed.

    .venv\\Scripts\\python.exe -m tools.draft_openness --work data/az/fdnloop --gens g026 g027
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.draft_state import load_columns, load_universe     # noqa: E402
from tools.feature_drift_log import read_deck                  # noqa: E402
from tools.pair_drawn_value import COLS, main_colours, spell_colours  # noqa: E402
from tools.pool_strength import centre                         # noqa: E402

EARLY = range(2, 9)          # pack-1 picks (within the pack, 1-based) the openness reading uses


def p(*a):
    print(*a, flush=True)


def ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray):
    """OLS coefficients with pod-clustered (sandwich) standard errors."""
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    return b, np.sqrt(np.diag(XtX @ meat @ XtX))


def feeders(d, off, idx, ppp, seats) -> dict[int, int]:
    """Pack number -> the seat offset that feeds a seat that pack, read from the corpus (the majority over pods)."""
    out = {}
    for pk in range(3):
        cnt = Counter()
        for (pod, s, pick), r in idx.items():
            if pick != pk * ppp + 1:
                continue
            got = sorted(d["cand_card"][off[r]:off[r + 1]].tolist())
            for dl in (-1, 1):
                q = idx.get((pod, (s + dl) % seats, pk * ppp))
                if q is None:
                    continue
                c = d["cand_card"][off[q]:off[q + 1]].tolist()
                c.pop(int(d["chosen"][q]))
                if sorted(c) == got:
                    cnt[dl] += 1
        if not cnt:
            raise SystemExit(f"pack {pk + 1}: no pick-2 pack matches a neighbour's pick-1 pack")
        out[pk] = cnt.most_common(1)[0][0]
    return out


def context(work: Path, universe_dir: Path, set_code: str, values: Path | None = None) -> dict:
    """What every generation's reading shares: card colours, each card's ATA (the work dir's card_draft_position.tsv)
    and per-card build values (`values`, else the work dir's wwd_build.tsv, else wwd.tsv)."""
    uni = load_universe(universe_dir / "draft_universe.bin", universe_dir / "card_matrix.bin")[set_code]
    names = [n.lower() for n in uni.names]
    col_of = spell_colours(names)
    cmask = np.array([col_of[n] if n in col_of else np.zeros(5, bool) for n in names])   # (U, 5)
    pos = {}
    for ln in (work / "card_draft_position.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        f = ln.split("\t")
        pos[f[0].lower()] = float(f[1])
    ata_mean = float(np.mean(list(pos.values())))
    vt = values or work / ("wwd_build.tsv" if (work / "wwd_build.tsv").exists() else "wwd.tsv")
    val = {}
    for ln in vt.read_text(encoding="utf-8").splitlines()[1:]:
        f = ln.split("\t")
        try:
            val[f[0].lower()] = float(f[1])
        except (ValueError, IndexError):
            pass
    return dict(col_of=col_of, cmask=cmask, ata=np.array([pos.get(n, ata_mean) for n in names]), val=val,
                desc=f"values: {vt.name} ({len(val)} cards); ATA: card_draft_position.tsv ({len(pos)} cards)")


def collect(corpus: Path, dump: Path, gname: str, ctx: dict, log=p) -> tuple[list, list]:
    """One generation's seat rows and seat x colour rows, from its draft corpus and its deck dumps."""
    col_of, cmask, ata, val = ctx["col_of"], ctx["cmask"], ctx["ata"], ctx["val"]
    seat_rows, colour_rows = [], []
    d = load_columns(corpus)
    off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    ppp = int(d["picks_per_pack"][0])
    seats = int(d["seat"].max()) + 1
    idx = {(int(d["pod"][r]), int(d["seat"][r]), int(d["pick_index"][r])): r for r in range(len(d["pod"]))}
    fd = feeders(d, off, idx, ppp, seats)
    log(f"{gname}: {len(d['pod'])} picks, {seats} seats, {ppp} picks per pack; feeder offset per pack {fd}")
    decks, share = {}, {}
    for (pod, s, _), r in idx.items():
        share[(pod, s)] = float(d["share"][r])
    for (pod, s) in share:
        decks[(pod, s)] = read_deck(dump / f"pod{pod}_seat{s}.deck.txt")
    for (pod, s), dk in decks.items():
        pair = main_colours(dk, col_of)
        if not pair:
            continue
        pm = np.array([c in pair for c in COLS])
        spells = [(c, n) for c, n in dk.items() if c in col_of]
        q = sum(val.get(c, 0.0) * n for c, n in spells) / max(1, sum(n for _, n in spells))
        comp = []
        for pk in range(3):
            fdk = decks.get((pod, (s + fd[pk]) % seats))
            fp = main_colours(fdk, col_of) if fdk is not None else ""
            comp.append(sum(c in fp for c in pair))
        # pack-1 lateness of each colour's candidates, and the seat's own picks of each colour by then
        late_sum, late_n, own, past = np.zeros(5), np.zeros(5), np.zeros(5), np.zeros(5)
        for w in EARLY:
            r = idx.get((pod, s, w - 1))
            if r is None:
                continue
            cc = d["cand_card"][off[r]:off[r + 1]].astype(np.int64)
            lat = w - ata[cc]
            for k in range(5):
                m = cmask[cc, k]
                late_sum[k] += lat[m].sum()
                late_n[k] += m.sum()
                past[k] += (lat[m] > 0).sum()
        for w in range(1, max(EARLY) + 1):
            r = idx.get((pod, s, w - 1))
            if r is not None:
                own += cmask[int(d["cand_card"][off[r] + int(d["chosen"][r])])]
        late = np.where(late_n > 0, late_sum / np.maximum(late_n, 1), np.nan)
        open_deck = float(np.nanmean(late[pm])) if np.isfinite(late[pm]).any() else np.nan
        seat_rows.append(dict(gen=gname, pod=f"{gname}/{pod}", share=share[(pod, s)], quality=q, pair=pair,
                              comp=sum(comp), comp1=comp[0], comp2=comp[1], comp3=comp[2], open=open_deck,
                              past=float(past[pm].sum())))
        for k in range(5):
            if np.isfinite(late[k]):
                colour_rows.append(dict(gen=gname, pod=f"{gname}/{pod}", colour=k, in_deck=float(pm[k]),
                                        late=late[k], own=own[k], past=past[k]))
    log(f"{gname}: {len(seat_rows)} seats with a two-colour deck")
    return seat_rows, colour_rows


def summary(S: list, C: list) -> dict:
    """The trend numbers (feature_drift_log's open_* columns):
      comp     mean colour-packs shared with the feeding seats (0-6; the packs-1-and-3 feeder counts twice)
      cost     pod-centred share per colour-pack shared
      follow   a colour making the deck per card of it seen past its ATA in pack 1, own picks by pick 8 held: the
               signal reading; above 0 = the drafter moves into colours the packs say are open
      pay      pod-centred share per card of the deck's colours seen past ATA, the deck's colour pair held
      corr     correlation of that count with comp: negative = open-looking colours end up less contested
      pairs    distinct colour pairs per pod"""
    g = np.array([r["pod"] for r in S])
    gi = np.unique(g, return_inverse=True)[1]
    sh = centre(np.array([r["share"] for r in S]), gi)
    cb = np.array([r["comp"] for r in S], dtype=float)
    out = {"comp": float(cb.mean())}
    out["cost"] = float(ols(sh, np.column_stack([np.ones(len(S)), cb]), g)[0][1])
    y = np.array([r["in_deck"] for r in C])
    fe = np.array([[r["colour"] == k for k in range(1, 5)] for r in C], dtype=float)
    X = np.column_stack([np.ones(len(C)), [r["past"] for r in C], [r["own"] for r in C], fe])
    out["follow"] = float(ols(y, X, np.array([r["pod"] for r in C]))[0][1])
    pairs = sorted({r["pair"] for r in S})
    pfe = np.array([[r["pair"] == q for q in pairs[1:]] for r in S], dtype=float)
    pst = np.array([r["past"] for r in S])
    out["pay"] = float(ols(sh, np.column_stack([np.ones(len(S)), pst, pfe]), g)[0][1])
    out["corr"] = float(np.corrcoef(pst, cb)[0, 1])
    by_pod: dict = {}
    for r in S:
        by_pod.setdefault(r["pod"], set()).add(r["pair"])
    out["pairs"] = float(np.mean([len(v) for v in by_pod.values()]))
    return out


def report(S: list, C: list, scope: str) -> None:
    g = np.array([r["pod"] for r in S])
    gi = np.unique(g, return_inverse=True)[1]
    yc = {k: centre(np.array([r[k] for r in S]), gi) for k in ("share", "quality")}
    p(f"\n=== {scope}: {len(S)} seats, {len(set(g))} pods ===")
    p("A. competition (colour-packs shared with the feeding seats) -> pod-centred outcome")
    cb = np.array([r["comp"] for r in S])
    for v in range(int(cb.max()) + 1):
        m = cb == v
        if m.sum():
            p(f"   comp {v}: {m.sum():4d} seats  share {yc['share'][m].mean():+.4f}  quality {yc['quality'][m].mean():+.4f}")
    for yk in ("share", "quality"):
        y = yc[yk]
        b, se = ols(y, np.column_stack([np.ones(len(S)), cb]), g)
        # packs 1 and 3 share a feeder, so the per-feeder split is two terms: that seat, and pack 2's
        b2, se2 = ols(y, np.column_stack([np.ones(len(S)), [r["comp1"] for r in S], [r["comp2"] for r in S]]), g)
        p(f"   {yk:8s} per colour-pack shared {b[1]:+.4f} (se {se[1]:.4f}, z {b[1] / se[1]:+.1f}); per colour shared with "
          f"the packs-1-and-3 feeder {b2[1]:+.4f} ({se2[1]:.4f}), the pack-2 feeder {b2[2]:+.4f} ({se2[2]:.4f})")
    p("B. signal reading: colour in the deck ~ its pack-1 lateness + own picks of it by pick 8 (+ colour effects)")
    y = np.array([r["in_deck"] for r in C])
    own = np.array([r["own"] for r in C])
    fe = np.array([[r["colour"] == k for k in range(1, 5)] for r in C], dtype=float)
    gc = np.array([r["pod"] for r in C])
    for nm, x in (("mean lateness", np.array([r["late"] for r in C])),
                  ("cards seen past ATA", np.array([r["past"] for r in C]))):
        b, se = ols(y, np.column_stack([np.ones(len(C)), x, own, fe]), gc)
        b0, se0 = ols(y, np.column_stack([np.ones(len(C)), x, fe]), gc)
        p(f"   {nm}: {b[1]:+.4f} (se {se[1]:.4f}, z {b[1] / se[1]:+.1f}) with own picks held; {b0[1]:+.4f} "
          f"(se {se0[1]:.4f}) alone; sd {x.std():.2f}   per own pick of the colour {b[2]:+.4f}")
    p("C. openness of the deck's own colours (pack 1, picks 2-8) -> pod-centred outcome")
    m = np.array([np.isfinite(r["open"]) for r in S])
    o = np.array([r["open"] for r in S])[m]
    pairs = sorted({r["pair"] for r in S})
    pfe = np.array([[r["pair"] == q for q in pairs[1:]] for r in S], dtype=float)
    pst = np.array([r["past"] for r in S])
    for yk in ("share", "quality"):
        b, se = ols(yc[yk][m], np.column_stack([np.ones(int(m.sum())), o]), g[m])
        bf, sef = ols(yc[yk][m], np.column_stack([np.ones(int(m.sum())), o, pfe[m]]), g[m])
        bp, sep = ols(yc[yk], np.column_stack([np.ones(len(S)), pst, pfe]), g)
        p(f"   {yk:8s} mean lateness: {b[1]:+.4f} (se {se[1]:.4f}), with the deck's colour pair held {bf[1]:+.4f} "
          f"({sef[1]:.4f});  per card of its colours seen past ATA (pair held) {bp[1]:+.4f} (se {sep[1]:.4f}, "
          f"z {bp[1] / sep[1]:+.1f})")
    sm = summary(S, C)
    p("   trend numbers: " + "  ".join(f"{k} {v:+.4f}" for k, v in sm.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/fdnloop")
    ap.add_argument("--universe-dir", type=Path, default=ROOT / "data/az/fdnloop_universe")
    ap.add_argument("--set", default="FDN")
    ap.add_argument("--gens", nargs="+", required=True, help="generation dirs under --work holding d/ and dump/")
    a = ap.parse_args()
    p("draft_openness:", {k: str(v) for k, v in vars(a).items()})
    ctx = context(a.work, a.universe_dir, a.set)
    p(ctx["desc"])
    seat_rows, colour_rows = [], []
    for gname in a.gens:
        S, C = collect(a.work / gname / "d", a.work / gname / "dump", gname, ctx)
        seat_rows += S
        colour_rows += C
    for scope in a.gens + ["pooled"]:
        S = [r for r in seat_rows if scope == "pooled" or r["gen"] == scope]
        C = [r for r in colour_rows if scope == "pooled" or r["gen"] == scope]
        if S:
            report(S, C, scope)


if __name__ == "__main__":
    main()
