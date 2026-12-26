"""How much more is a card worth when drawn, for the partners its own effect wants in its deck: the first partner, and
each one after it?

Partner classes come from tools/partner_classes (each card's effect filters, membership by Forge's matcher, and the
cards that make the events it cares about). Per class of card a, over the decks holding a (pilot self-play draw logs,
loaded by tools.pair_drawn_value.load): won, demeaned within the deck, is fitted on x = drawn-by-T(a) demeaned within
the deck (the shuffle randomises it, so the deck's quality drops out) and on x times each partner term, centred:
    first = 1 if the deck holds any partner,   more = partners beyond the first.
The slopes are pp of a's drawn lift. A term no deck varies on (every deck has a partner) is reported unidentified, not
fitted. Standard errors are clustered by deck; the halves split decks by their chunk. Each slope is shrunk toward zero
by the method of moments over all classes, so a noisy class says little.

Rows are written as they are fitted (header first, flushed); a rerun keeps the rows already in --out.

    .venv\\Scripts\\python.exe -m tools.partner_lift --partners data/az/fdnloop/partners --out data/az/fdnloop/partners/partner_lift.tsv
        --turn 12 --deck-roots "data/az/limited;data/az/fdnloop/pairs" data/az/fdnvc/drawn_k*.npz ...
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLLINEAR = 0.95
sys.path.insert(0, str(ROOT))
from tools.pair_drawn_value import drawn_paths, lands_of, load  # noqa: E402

COLS = ["card", "source", "param", "filter", "class_size", "decks", "mean_partners", "share_none", "first_mean",
        "more_mean", "drawn_pp", "drawn_se", "first_pp", "first_se", "more_pp", "more_se", "first_h0", "first_h1",
        "more_h0", "more_h1", "members"]
MIN_SIDE = 0.02          # a term whose decks are nearly all on one side is not identified
# shrinkage groups by class size, as a share of the universe: a class of nearly every card ("your creatures") carries
# deck composition, not a need, and must not borrow the spread the narrow classes show
SIZE_GROUPS = ((0.0, 0.15), (0.15, 0.5), (0.5, 1.01))


def creatures_of(vocab):
    """Creature cards, read from data/catalog.json's type field as lands_of reads lands."""
    import json
    from tools.cluster_archetypes import COST_FIELD
    cat = {e["name"].lower(): e.get("segment", "") for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8"))
           if isinstance(e, dict) and e.get("name")}
    out = np.zeros(len(vocab), dtype=bool)
    for i, c in enumerate(vocab):
        f = [x.strip() for x in cat.get(c, "").split("|")]
        typ = f[1] if COST_FIELD.match(f[0]) and len(f) > 1 else f[0]
        out[i] = "Creature" in typ.split()
    return out


def fit(x, yd, g, rows, terms, ng):
    """OLS of yd on [x, x*term...] over `rows`; returns slopes and deck-clustered se of the terms, or None."""
    X = np.column_stack([x[rows]] + [x[rows] * t[rows] for t in terms])
    yy = yd[rows]
    XtX = X.T @ X
    if np.linalg.cond(XtX) > 1e10:
        return None
    b = np.linalg.solve(XtX, X.T @ yy)
    e = yy - X @ b
    sc = np.zeros((ng, X.shape[1]))
    np.add.at(sc, g[rows], X * e[:, None])
    inv = np.linalg.inv(XtX)
    V = inv @ (sc.T @ sc) @ inv
    return b[1:], np.sqrt(np.diag(V)[1:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partners", type=Path, required=True, help="tools/partner_classes' output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build-table", type=Path, default=None,
                    help="also write the builder's table (Stack build_partners.tsv) from the shrunk slopes")
    ap.add_argument("--turn", type=int, default=12)
    ap.add_argument("--deck-roots", required=True, help="';'-separated roots the draw logs' decks are under")
    ap.add_argument("--min-decks", type=int, default=100)
    ap.add_argument("drawn", nargs="+", help="draw-log globs (.npz)")
    a = ap.parse_args()
    print(f"partner_lift: partners {a.partners}, out {a.out}, build table {a.build_table}, turn {a.turn}, deck roots "
          f"{a.deck_roots}, min decks {a.min_decks}, drawn {a.drawn}", flush=True)
    classes = []
    for name in ("partner_members.tsv", "partner_events.tsv"):
        classes += list(csv.DictReader(open(a.partners / name, encoding="utf-8"), delimiter="\t"))
    vocab, D, y, play, g, chunk, G = load(drawn_paths(a.drawn), [Path(r) for r in a.deck_roots.split(";")], a.turn,
                                          lambda s: print(s, flush=True))
    ng, V = G.shape
    vi = {c: j for j, c in enumerate(vocab)}
    land = lands_of(vocab)
    cre = creatures_of(vocab) & ~land
    cnt = np.bincount(g, minlength=ng).astype(float)
    # *** NET OF THE DECK'S CREATURE COUNT. *** Every card is worth more drawn in a deck of more creatures (a placebo class
    # of every creature, fitted for every card, reproduces the broad classes' slopes card for card). A class that is
    # most of the creatures would take that general effect as its own; with the deck's creatures (and those drawn) in
    # every fit, a class's slopes are what ITS members add beyond being creatures.
    cre_d = G[:, cre].sum(1).astype(float)
    cre_k = D[:, cre].sum(1).astype(float)

    def dm(v):
        return v - (np.bincount(g, weights=v, minlength=ng) / cnt)[g]

    yd = dm(y)
    dchunk = np.empty(ng, dtype=object)
    dchunk[g] = chunk
    par = np.array([zlib.crc32(str(c).encode()) % 2 for c in dchunk])
    # *** ONE FIT PER CARD, ALL ITS CLASSES TOGETHER. *** Two classes of one card overlap (a trigger on power 4+ and an
    # anthem over every creature); fitted apart, each would take the other's effect and the builder would add both.
    # A class whose members are another class's of the same card (an anthem and its count) is one class.
    # *** SPELLS ONLY. *** The builder's swaps choose spells; the land count and the basics are the mana solve's. A land
    # partner counted by distinct name measures how many colours and duals a deck has, and lands drawn by the turn
    # stand for flood and screw: neither is what the card needs. A class of lands alone is no class here.
    by_card = {}
    for r in classes:
        mem = tuple(sorted({m.lower() for m in r["members"].split(";") if m and not (m.lower() in vi and land[vi[m.lower()]])}
                           - {r["card"].lower()}))
        if mem:
            by_card.setdefault(r["card"], {}).setdefault(mem, []).append(r)
    done = set()
    if a.out.exists() and a.out.stat().st_size:
        done = {r["card"] for r in csv.DictReader(open(a.out, encoding="utf-8"), delimiter="\t")}
    fresh = not done
    with open(a.out, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if fresh:
            w.writerow(COLS)
            f.flush()
        for i, (card, cls) in enumerate(sorted(by_card.items())):
            j = vi.get(card.lower())
            if card in done or j is None or land[j] or G[:, j].sum() < a.min_decks:
                continue
            da = G[:, j]
            rows_a = da[g]
            x = np.where(rows_a, dm(D[:, j].astype(float)), 0.0)
            per = []
            for mem in cls:
                idx = [vi[m] for m in mem if m in vi]
                n_d = G[:, idx].sum(1).astype(float) if idx else np.zeros(ng)
                # *** NET OF THE PAIR TABLE. *** k = the class's partners DRAWN by the turn, per game. With x*k in the
                # fit, first and more are what partners in the DECK add with the drawn ones held fixed (a tutor's
                # target in the library, a count of creatures not yet drawn); the drawn-together part is the pair
                # table's, which the builder already adds, and is reported here only to compare.
                k = D[:, idx].sum(1).astype(float) if idx else np.zeros(len(y))
                per.append((mem, idx, n_d, (n_d >= 1).astype(float), np.maximum(n_d - 1, 0), k))
            res = {}
            for nm, sel in (("all", da), ("h0", da & (par == 0)), ("h1", da & (par == 1))):
                terms, names = [], []
                for ctl in ((cre_d - cre_d[sel].mean())[g], cre_k - cre_k[sel[g]].mean()):
                    terms.append(ctl)
                    names.append((-1, "control"))
                for ci, (mem, idx, n_d, first, more, k) in enumerate(per):
                    if not idx:
                        continue
                    if k[sel[g]].std() > 0:
                        terms.append(k - k[sel[g]].mean())
                        names.append((ci, "drawn"))
                    if MIN_SIDE < first[sel].mean() < 1 - MIN_SIDE:
                        terms.append((first - first[sel].mean())[g])
                        names.append((ci, "first"))
                    if (more[sel] > 0).mean() > MIN_SIDE:
                        terms.append((more - more[sel].mean())[g])
                        names.append((ci, "more"))
                # *** A CLASS THAT IS THE CREATURES IS THE CONTROL. *** A term that moves with the control's (|corr| above
                # COLLINEAR over these rows) cannot be told from it: dropped, so the card's other classes still fit.
                rs = sel[g]
                keep = [i for i, t in enumerate(terms) if i < 2 or all(
                    abs(np.corrcoef(t[rs], c[rs])[0, 1]) < COLLINEAR for c in terms[:2] if c[rs].std() > 0 and t[rs].std() > 0)]
                terms, names = [terms[i] for i in keep], [names[i] for i in keep]
                out = fit(x, yd, g, sel[g], terms, ng) if terms else None
                if out is not None:
                    for key, b, se in zip(names, *out):
                        res[(nm, *key)] = (float(b), float(se))
            nan = (float("nan"), float("nan"))
            for ci, (mem, idx, n_d, first, more, k) in enumerate(per):
                r = cls[mem][0]
                srcs = " | ".join(f"{q['source']} {q['param']}={q['filter']}" for q in cls[mem])
                w.writerow([card, srcs, r["param"] if len(cls[mem]) == 1 else "several", r["filter"], len(idx),
                            int(da.sum()), f"{n_d[da].mean():.3f}", f"{1 - first[da].mean():.4f}",
                            f"{first[da].mean():.4f}", f"{more[da].mean():.4f}",
                            *(f"{v:+.4f}" for t in ("drawn", "first", "more") for v in res.get(("all", ci, t), nan)),
                            *(f"{res.get((h, ci, t), nan)[0]:+.4f}" for t in ("first", "more") for h in ("h0", "h1")),
                            ";".join(m for m in mem if m in vi)])
            f.flush()
            if i % 20 == 0:
                print(f"partner_lift: {i + 1} of {len(by_card)} cards", flush=True)
    shrink(a.out, V, a.build_table)


def shrink(path: Path, universe: int, build_table: Path | None) -> None:
    """Method-of-moments shrinkage toward zero per term and class-size group, written beside the fit as
    <out>.shrunk.tsv, then a summary; with build_table, the builder's table of every class with a nonzero term."""
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
    for t in ("drawn", "first", "more"):
        for lo, hi in SIZE_GROUPS:
            grp = [r for r in rows if lo <= int(r["class_size"]) / universe < hi]
            if not grp:
                continue
            b = np.array([float(r[f"{t}_pp"]) for r in grp])
            s = np.array([float(r[f"{t}_se"]) for r in grp])
            ok = np.isfinite(b) & np.isfinite(s) & (s > 0)
            tau2 = max(0.0, float(np.mean(b[ok] ** 2 - s[ok] ** 2))) if ok.any() else 0.0
            msg = f"{t} classes of {lo:.0%}-{min(hi, 1):.0%} of the universe: {ok.sum()} identified, sd beyond noise " \
                  f"{math.sqrt(tau2):.2f} pp, |z|>2: {(np.abs(b[ok] / s[ok]) > 2).sum() if ok.any() else 0}"
            if t != "drawn":
                h0 = np.array([float(r[f"{t}_h0"]) for r in grp])
                h1 = np.array([float(r[f"{t}_h1"]) for r in grp])
                hk = np.isfinite(h0) & np.isfinite(h1)
                same = np.mean(np.sign(h0[hk]) == np.sign(h1[hk])) if hk.any() else float("nan")
                msg += f", halves agree in sign {same:.0%} of {hk.sum()}"
            print(msg, flush=True)
            for r, bi, si, k in zip(grp, b, s, ok):
                v = bi * tau2 / (tau2 + si ** 2) if k and tau2 > 0 else 0.0
                if t != "drawn":
                    # *** AND BY ITS OWN HALVES. *** The group's spread is inflated by its noisiest classes, so they shrink
                    # themselves too little; each class is shrunk again by how far its two halves (decks split by chunk)
                    # agree: 2 h0 h1 / (h0^2 + h1^2), 1 when they match, 0 when they differ in sign or one is missing.
                    # *** NO NEGATIVE TERM. *** A partner the card's own effect asks for cannot make it worse; a negative
                    # slope is the decks those partners come in, not the card, and would push its partners out.
                    h0, h1 = float(r[f"{t}_h0"]), float(r[f"{t}_h1"])
                    agree = 2 * h0 * h1 / (h0 * h0 + h1 * h1) if math.isfinite(h0 * h1) and h0 * h0 + h1 * h1 > 0 else 0.0
                    v = max(0.0, v * max(0.0, agree))
                r[f"{t}_shrunk"] = f"{v:+.4f}"
    out = path.with_suffix(".shrunk.tsv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"shrunk -> {out}", flush=True)
    if build_table is not None:
        write_build_table(rows, build_table)


def write_build_table(rows: list, out: Path) -> None:
    """The builder's partner table: card TAB members (';') TAB first TAB more TAB first_mean TAB more_mean, one row per
    class with a nonzero shrunk term. The builder adds first*([n>=1]-first_mean) + more*(max(n-1,0)-more_mean) per copy
    of the card, n its distinct partners in the deck: centred on the decks it was measured in, so a card's mean value
    stays its table value and only a deck with more or fewer partners than ours usually hold moves it.
    *** IN THE VALUE TABLE'S UNIT. *** The fit is in pp of win per drawn copy (won x 100); the builder adds these to
    build_values.tsv's per-card values, a win share per drawn copy, so the table holds the slopes / 100. Written in pp,
    one partner would outweigh a whole deck of card values."""
    n = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("card\tmembers\tfirst\tmore\tfirst_mean\tmore_mean\n")
        for r in rows:
            fs, ms = float(r["first_shrunk"]) / 100.0, float(r["more_shrunk"]) / 100.0
            if fs == 0.0 and ms == 0.0:
                continue
            f.write(f"{r['card']}\t{r['members']}\t{fs:.6f}\t{ms:.6f}\t{r['first_mean']}\t{r['more_mean']}\n")
            n += 1
    print(f"build table: {n} classes -> {out}", flush=True)


if __name__ == "__main__":
    main()
