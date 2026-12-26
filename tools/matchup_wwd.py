"""What is each card's win-when-drawn in each matchup? card_play_rates.wwd_rows (the limited loop's estimator: won
minus the deck's leave-one-out win rate, averaged over the games the card was drawn) run separately on every (our
archetype, opponent archetype) bin, so each deck's baseline is its own win rate in that matchup.

Rows come from tools/drawn_sets.py (a corpus's own record of each seat's hand); decklists from the format's .dck files.

    .venv\\Scripts\\python.exe -m tools.matchup_wwd --drawn data/az/drawn_pool50.npz \\
        --out data/constructed/std_frf_2015/matchup_wwd_pool50.tsv

--card-out reads that table back (--table) and writes one value per card for the whole format: in each matchup bin
the card's wwd minus the bin's drawn-weighted mean wwd, then averaged over bins weighted by the games it was drawn in.
*** CENTRED PER BIN, NOT POOLED. *** wwd carries its deck's level (a control deck's undrawn games are its short losses,
so every card it plays reads high); a value compared ACROSS archetypes must not inherit that, so each card is measured
against the other cards drawn in its own matchup. Writes card<TAB>wwd and, beside it, card<TAB>drawn
(<stem>_support.tsv): the --wwd / --support inputs of tools/build_card_residual.py.

    .venv\\Scripts\\python.exe -m tools.matchup_wwd --table data/constructed/std_frf_2015/matchup_wwd_pool50.tsv \\
        --card-out data/constructed/std_frf_2015/anchor/card_wwd.tsv

--colour-terms (with --limited and --base): per card whose rules text asks for a colour it is not (an activation in
that colour, a basic land type, "if it's black"), how much more it wins when drawn in a deck holding that colour,
shrunk toward the group of such cards: NetBuilder's -Daz.buildpairtable.

--limited: a LIMITED table (40-card decks, no archetype files): a deck's "archetype" is its MAIN TWO COLOURS, the top
two of its spells' colours by copies (limited_pairs). --limited-by ours bins by our pair only (the conditional wwd of a
card by the deck it is in); theirs by the opponent's pair (how good the card is AGAINST that deck: against_deltas);
ours_theirs by both pairs. An "all" bin, every row
pooled, is written beside them, so a card's conditional value reads against its unconditional one from the same games.

    .venv\\Scripts\\python.exe -m tools.matchup_wwd --limited --drawn <dir>/drawn_judge.npz \\
        --out <dir>/pair_wwd.tsv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import wwd_rows  # noqa: E402
from tools.train_sideboarder import FMT, read_75  # noqa: E402


PAIR_NAMES = ["".join("WUBRG"[i] for i in range(5) if m >> i & 1) or "C" for m in range(32)]


def limited_pairs(counts: np.ndarray) -> np.ndarray:
    """Each 40-card deck's main two colours as a WUBRG bit mask (PAIR_NAMES spells it), from its (decks, 5) spell colour
    counts: the top two colours by copies, a gold card counting for each of its colours, ties broken in WUBRG order. One
    colour when only one has spells; 0 ("C") for none. Lands count for no colour (card_colours reads mana costs)."""
    top = np.argsort(-counts, axis=1, kind="stable")[:, :2]
    live = np.take_along_axis(counts, top, axis=1) > 0
    return ((1 << top) * live).sum(axis=1)


def limited_arrays(drawn: Path) -> dict:
    """A tools/drawn_sets table of LIMITED games as arrays: integer deck ids for both seats, every deck's main as
    (deck, name, copies) triples with ONE catalog read, each deck's main pair (limited_pairs), the per-draw index arrays
    and which draws count (castable, in the seat's own main, a finished game). Decks are the .dck files the corpus's
    games.tsv names, keyed by (table chunk, file stem): stems repeat across corpora."""
    import json
    from tools.card_play_rates import card_colours
    from tools.mana_solver import read_dck
    z = np.load(drawn)
    voc = [str(v) for v in z["vocab"]]
    V = len(voc)
    vid = {v.lower(): i for i, v in enumerate(voc)}
    chunks = [Path(str(c)) for c in z["chunks"]]
    won = z["won"].astype(np.int64)
    n = len(won)
    ptr, card = z["drawn_ptr"].astype(np.int64), z["drawn_card"].astype(np.int64)
    cast_ok = castable_draws(z, drawn)
    ck = z["chunk"].astype(str)
    keys = np.concatenate([np.char.add(np.char.add(ck, ":"), z["my_deck"].astype(str)),
                           np.char.add(np.char.add(ck, ":"), z["opp_deck"].astype(str))])
    uniq, inv = np.unique(keys, return_inverse=True)
    d_my, d_opp = inv[:n], inv[n:]
    D = len(uniq)
    deck_dir = {}
    for ci, d in enumerate(chunks):
        with open(d / "games.tsv", encoding="utf-8") as fh:
            row = next(r for r in csv.DictReader(fh, delimiter="\t") if r.get("decks"))
        deck_dir[str(ci)] = Path(row["decks"].split(";")[0]).parent
    names: dict[str, int] = {}
    dd, nn, qq = [], [], []
    for di, k in enumerate(uniq.tolist()):
        ci, stem = k.split(":", 1)
        for nm, q in read_dck(deck_dir[ci] / f"{stem}.dck").items():
            dd.append(di)
            nn.append(names.setdefault(nm, len(names)))
            qq.append(q)
    dd, nn, qq = np.array(dd), np.array(nn), np.array(qq, np.float64)
    cat = {str(c["name"]).lower(): c for c in json.load(open(ROOT / "data/catalog.json", encoding="utf-8"))
           if isinstance(c, dict) and c.get("name")}
    name_list = list(names)
    col = card_colours([str(cat[nm]["name"]) if nm in cat else nm for nm in name_list]).astype(np.float64)
    counts = np.zeros((D, 5))
    np.add.at(counts, dd, qq[:, None] * col[nn])
    pair = limited_pairs(counts)
    name_vid = np.array([vid.get(nm, -1) for nm in name_list])
    in_main = np.unique(dd[name_vid[nn] >= 0] * V + name_vid[nn][name_vid[nn] >= 0])
    rr = np.repeat(np.arange(n), np.diff(ptr))
    draw_ok = cast_ok & np.isin(d_my[rr] * V + card, in_main) & (won[rr] >= 0)
    print(f"{n:,} seat-games, {D:,} decks, {len(card):,} draws; pairs: "
          + ", ".join(f"{PAIR_NAMES[m]} {c}" for m, c in zip(*np.unique(pair, return_counts=True))), flush=True)
    return dict(voc=voc, V=V, won=won, n=n, rr=rr, card=card, draw_ok=draw_ok, played=won >= 0, d_my=d_my,
                d_opp=d_opp, D=D, pair=pair, dd=dd, nn=nn, qq=qq, names=name_list, segments=[
                    str(cat[nm].get("segment", "")) if nm in cat else "" for nm in name_list])


def against_deltas(A: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per row: (delta, usable) for binning by the OPPONENT. delta = won - the seat's deck's leave-one-out win rate over
    ALL its games - the matchup shift of (our pair, their pair): the mean of (won - deck baseline) over every row of
    that pair matchup.

    *** NOT A BASELINE PER (BIN, DECK). *** A limited deck plays a handful of games spread over many opposing pairs, so
    almost no deck has two games in one opponent bin, and wwd_rows' within-bin leave-one-out would drop nearly every
    row. The deck's own level comes from all its games; the shift takes out how decks of our pair fare against that
    pair, so what is left in a card's opponent bin is the card, not its colours' matchup."""
    won, d, played = A["won"], A["d_my"], A["played"]
    D = A["D"]
    nd = np.bincount(d[played], minlength=D)
    wd = np.bincount(d[played], weights=won[played], minlength=D)
    use = played & (nd[d] >= 2)
    base = won - (wd[d] - won) / np.maximum(nd[d] - 1, 1)
    mk = A["pair"][d] * 32 + A["pair"][A["d_opp"]]
    sh_n = np.bincount(mk[use], minlength=32 * 32)
    sh_s = np.bincount(mk[use], weights=base[use], minlength=32 * 32)
    shift = sh_s / np.maximum(sh_n, 1)
    return np.where(use, base - shift[mk], 0.0), use


COLOUR_CASES = ["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG", "W", "U", "B", "R", "G"]


def against_values(drawn: Path, base: Path, out_dir: Path, min_cell: int, measured: dict[str, str] | None = None,
                   min_spread: float = 0.0, seed: int = 0) -> None:
    """Per opponent case (a colour pair it has shown, or one colour), a build value table: the game-1 table (base,
    "name TAB wwd TAB measured", NetBuilder's -Daz.buildwwdtable) with each card's value moved by its SHRUNK shift
    against that case. Writes out_dir/against_<case>.tsv for COLOUR_CASES and out_dir/shifts.tsv (every nonzero shift).

    The shift of card c against pair P is (c's wwd against P) - (c's pooled wwd), both on against_deltas, so the base
    table keeps its own level and a rebuilt deck differs from game 1 only by what the opponent showed.
    *** SHRUNK PER CARD, NOT BY ONE RELIABILITY. *** A hoser's real spread across pairs dwarfs a filler card's, and one
    shared reliability would pull exactly the hosers back toward neutral. Per-draw noise s2 is calibrated on a
    split-half over opponent decks (E[(wA - wB)^2] = s2 (1/nA + 1/nB)); a card's real spread tau2 is its draw-weighted
    between-pair variance minus that noise; a cell keeps tau2 / (tau2 + s2 / n) of its shift.
    *** A THIN CELL DOES NOT MOVE AT ALL (min_cell). *** A rare spread over many pairs has cells so noisy that their
    scatter reads as a large real spread, and the per-card shrink then keeps it; only cells with min_cell draws count,
    both for the card's spread and for its shifts. Cells under min_cell
    draws, and cards in fewer than two such cells, do not move.
    One colour shown: the draw-weighted mean of the shrunk shifts over the pairs holding that colour (mono included).
    measured {card: colours}: that card's shift is instead its RAW measured split, ungated and unshrunk -- its wwd
    against every pair holding one of those colours, pooled, and against all the others -- for a card whose edge is
    known and whose per-pair cells are too thin to pass min_cell.
    min_spread: only a card whose real spread across opponent pairs (sqrt tau2) reaches it moves at all, its whole
    profile; every other card keeps its game-1 value. A measured card always moves."""
    A = limited_arrays(drawn)
    V, rr, card, D = A["V"], A["rr"], A["card"], A["D"]
    delta, use = against_deltas(A)
    m = A["draw_ok"] & use[rr]
    c_, dl = card[m], delta[rr[m]]
    opp = A["d_opp"][rr[m]]
    k = A["pair"][opp] * V + c_

    def cells(sel):
        N = np.bincount(k[sel], minlength=32 * V).reshape(32, V).astype(np.float64)
        S = np.bincount(k[sel], weights=dl[sel], minlength=32 * V).reshape(32, V)
        return N, S

    h = np.random.default_rng(seed).random(D) < 0.5
    (NA, SA), (NB, SB) = cells(h[opp]), cells(~h[opp])
    both = (NA >= min_cell // 2) & (NB >= min_cell // 2)
    s2 = float(np.sum((SA / np.maximum(NA, 1) - SB / np.maximum(NB, 1))[both] ** 2)
               / np.sum((1 / np.maximum(NA, 1) + 1 / np.maximum(NB, 1))[both]))
    N, S = cells(np.ones(len(k), bool))
    mu = S.sum(0) / np.maximum(N.sum(0), 1)
    dev = S / np.maximum(N, 1) - mu[None]
    live = N >= min_cell
    live &= (live.sum(0) >= 2)[None]
    NL = np.where(live, N, 0.0)
    tau2 = np.maximum(0.0, (np.sum(NL * dev ** 2, axis=0) - live.sum(0) * s2) / np.maximum(NL.sum(0), 1))
    keep = np.where(live, tau2[None] / (tau2[None] + s2 / np.maximum(N, 1)), 0.0)
    keep[:, np.sqrt(tau2) < min_spread] = 0.0
    shift = keep * dev
    lower = [v.lower() for v in A["voc"]]
    for nm, cols in (measured or {}).items():
        c = lower.index(nm.lower())
        hit = np.array([any(x in PAIR_NAMES[b] for x in cols.upper()) for b in range(32)])
        lv = {}
        for side, msk in (("vs " + cols, hit), ("vs the rest", ~hit)):
            n_, s_ = N[msk, c].sum(), S[msk, c].sum()
            lv[side] = (s_ / max(n_, 1), int(n_))
            shift[msk, c] = s_ / max(n_, 1) - mu[c]
        NL[:, c] = N[:, c]
        print(f"  measured {A['voc'][c]}: pooled {mu[c]:+.3f}; " + "; ".join(
            f"{k} {v:+.3f} ({n} draws, shift {v - mu[c]:+.3f})" for k, (v, n) in lv.items()), flush=True)
    print(f"against values: cells with >= {min_cell} draws; per-draw noise variance {s2:.4f} (split-half over opponent decks); "
          f"{int((tau2 > 0).sum())} cards with real spread, {int(live.any(0).sum())} with live cells", flush=True)
    case_shift = {}
    for case in COLOUR_CASES:
        if len(case) == 2:
            b = sum(1 << "WUBRG".index(x) for x in case)
            case_shift[case] = shift[b]
        else:
            bs = [b for b in range(32) if b >> "WUBRG".index(case) & 1 and bin(b).count("1") <= 2]
            w = NL[bs]
            case_shift[case] = np.sum(w * shift[bs], axis=0) / np.maximum(w.sum(0), 1)
    voc_l = {v.lower(): i for i, v in enumerate(A["voc"])}
    rows = [ln.split("\t") for ln in base.read_text(encoding="utf-8").splitlines()]
    assert rows[0][:2] == ["name", "wwd"], f"{base}: not a build value table"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "shifts.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("case\tcard\tshift\tspread\n")
        for case in COLOUR_CASES:
            body = [rows[0]]
            for r in rows[1:]:
                i = voc_l.get(r[0].lower())
                d = float(case_shift[case][i]) if i is not None else 0.0
                body.append([r[0], f"{float(r[1]) + d:.6f}", *r[2:]])
                if d != 0.0:
                    fh.write(f"{case}\t{r[0]}\t{d:+.6f}\t{np.sqrt(tau2[i]):.4f}\n")
            tmp = out_dir / f"against_{case}.tsv.tmp"
            tmp.write_text("\n".join("\t".join(x) for x in body) + "\n", encoding="utf-8")
            tmp.replace(out_dir / f"against_{case}.tsv")
            fh.flush()
    print(f"wrote {len(COLOUR_CASES)} tables against_<case>.tsv and shifts.tsv to {out_dir}", flush=True)


COLOUR_WORD = {"white": "W", "blue": "U", "black": "B", "red": "R", "green": "G"}
LAND_TYPE = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}
# a colour named about OUR side: what the card does with our own cards of that colour. A colour named about the
# opponent's cards (Deathmark's "green or white creature") is not a colour the card needs.
_OWN_COLOUR_PATTERNS = [
    r"if it's (white|blue|black|red|green)",
    r"(white|blue|black|red|green) (?:creature|creatures|spell|spells|permanent|permanents) you control",
    r"you cast an? (white|blue|black|red|green) spell",
    r"player casts an? (white|blue|black|red|green) spell",
    r"another target (white|blue|black|red|green) creature you control",
]


def needed_colours(segment: str) -> str:
    """The colours a card's RULES TEXT asks of its deck beyond its own cost's: mana symbols in an activation or other
    cost, a basic land type it counts or checks, a colour it does something with on our side ("if it's black", "black
    creatures you control", "you cast a black spell"). A colourless card's own colours are none, so everything it asks
    counts. '' for a land (its colours are the mana solver's) and for a card that asks for three or more (a fetcher like
    Farseek names land types it searches for, not colours it needs)."""
    import re
    parts = segment.split(" | ")
    if len(parts) < 3 or "Land" in parts[1]:
        return ""
    cost = parts[0]
    text = " | ".join(parts[2:-1]) if len(parts) > 3 else parts[2]
    own = set(re.findall(r"[WUBRG]", cost))
    asked = set(re.findall(r"\{(?:\d+/)?([WUBRG])(?:/[WUBRGP])?\}", text))
    asked |= {c for t, c in LAND_TYPE.items() if re.search(rf"\b{t}s?\b", text)}
    for pat in _OWN_COLOUR_PATTERNS:
        asked |= {COLOUR_WORD[w.lower()] for w in re.findall(pat, text, re.IGNORECASE)}
    need = asked - own
    return "".join(c for c in "WUBRG" if c in need) if 0 < len(need) < 3 else ""


def colour_terms(drawn: Path, base: Path, out: Path, min_side: int = 100) -> None:
    """Per card whose text asks for a colour it is not (needed_colours): how much more it wins when drawn in a deck whose
    main pair holds one of those colours than in one that does not, as a shift on each side that keeps the card's
    pooled value. Rows and deltas as limited_table's "ours" bins (won minus the deck's leave-one-out win rate).

    *** ONE CONTRAST PER CARD, NOT A FREE SPREAD OVER PAIRS. *** What such a card does across our pairs is known in
    advance -- its colour is in the deck or it is not -- and a free per-pair spread on a few hundred draws a cell reads
    Prized Elephant's real Forest effect as zero. The contrast pools every in-colour pair against every other.

    *** SHRUNK TOWARD ZERO, NEVER TOWARD THE GROUP'S MEAN. *** A card keeps tau2 / (tau2 + se2) of its own measured
    contrast, tau2 the real size of these contrasts (method of moments over cards with min_side draws on both sides:
    the precision-weighted mean square of their contrasts minus their noise). A thin or unmeasured card stays at its
    pooled value. The group's mean is set by the creatures whose need is plain (Dauntless River Marshal, Crimson
    Muckwader); lent to a thin card it moved life-gain trinkets measured at nothing (Angel's Feather) above the 23-spell
    cut in every deck of their colour.

    Writes name, need, shift_in, shift_out (NetBuilder's -Daz.buildpairtable reads those four), then the diagnostics.
    The shifts are around the card's pooled value: shift_in * n_in + shift_out * n_out = 0, so the --base table keeps
    its level for the deck mix these games had."""
    import json
    A = limited_arrays(drawn)
    voc, V, won, rr, card, D = A["voc"], A["V"], A["won"], A["rr"], A["card"], A["D"]
    played, d_my, pair = A["played"], A["d_my"], A["pair"]
    b = pair[d_my]
    kd = b * D + d_my
    n_bd = np.bincount(kd[played], minlength=32 * D)
    w_bd = np.bincount(kd[played], weights=won[played], minlength=32 * D)
    nr = n_bd[kd]
    use = played & (nr >= 2)
    delta = np.where(use, won - (w_bd[kd] - won) / np.maximum(nr - 1, 1), 0.0)
    m = A["draw_ok"] & use[rr]
    c_, dl, pb = card[m], delta[rr[m]], b[rr[m]]
    cat = {str(c["name"]).lower(): str(c.get("segment", ""))
           for c in json.load(open(ROOT / "data/catalog.json", encoding="utf-8")) if isinstance(c, dict) and c.get("name")}
    names = [ln.split("\t")[0] for ln in base.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    vid = {v.lower(): i for i, v in enumerate(voc)}
    rows = []
    for nm in names:
        need = needed_colours(cat.get(nm.lower(), ""))
        if not need:
            continue
        mask = sum(1 << "WUBRG".index(x) for x in need)
        i = vid.get(nm.lower())
        sel = c_ == i if i is not None else np.zeros(len(c_), bool)
        x, inn = dl[sel], (pb[sel] & mask) != 0
        n_in, n_out = int(inn.sum()), int((~inn).sum())
        mu_in = float(x[inn].mean()) if n_in else 0.0
        mu_out = float(x[~inn].mean()) if n_out else 0.0
        s2 = float(x.var()) if len(x) > 1 else 0.0
        se2 = s2 * (1 / n_in + 1 / n_out) if n_in and n_out else float("inf")
        rows.append(dict(name=nm, need=need, n_in=n_in, n_out=n_out, mu_in=mu_in, mu_out=mu_out,
                         diff=mu_in - mu_out, se2=se2))
    fit = [r for r in rows if r["n_in"] >= min_side and r["n_out"] >= min_side]
    w = np.array([1 / r["se2"] for r in fit])
    d = np.array([r["diff"] for r in fit])
    tau2 = max(0.0, float(np.sum(w * d ** 2) / np.sum(w)) - len(fit) / float(np.sum(w))) if len(fit) else 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("name\tneed\tshift_in\tshift_out\tdraws_in\tdraws_out\traw_in\traw_out\traw_diff\tse\tkeep\tdiff\n")
        for r in rows:
            keep = tau2 / (tau2 + r["se2"]) if np.isfinite(r["se2"]) else 0.0
            dh = keep * r["diff"]
            n = r["n_in"] + r["n_out"]
            f_in = r["n_in"] / n if n else 0.5
            sh_in, sh_out = dh * (1 - f_in), -dh * f_in
            fh.write(f"{r['name']}\t{r['need']}\t{sh_in:+.6f}\t{sh_out:+.6f}\t{r['n_in']}\t{r['n_out']}\t{r['mu_in']:+.5f}"
                     f"\t{r['mu_out']:+.5f}\t{r['diff']:+.5f}\t{np.sqrt(r['se2']) if np.isfinite(r['se2']) else float('nan'):.5f}"
                     f"\t{keep:.3f}\t{dh:+.5f}\n")
    tmp.replace(out)
    print(f"colour terms: {len(rows)} cards whose text asks for another colour; real contrast size sd {np.sqrt(tau2):.4f} "
          f"over {len(fit)} cards with >= {min_side} draws a side, shrunk toward 0 -> {out}", flush=True)


def limited_table(drawn: Path, out: Path, by: str) -> None:
    """The --limited table: per bin of our pair (ours), the opponent's (theirs) or both (ours_theirs), plus the pooled
    "all" bin.

    *** ARRAYS, NOT ROWS. *** A judge table is hundreds of thousands of seat-games; the per-row path (a drawn string
    per row, re-split and resolved by wwd_rows) is the slow one. Here: decks get integer ids, the baselines and the
    per-(bin, card) sums are bincounts over the drawn_sets arrays. all / ours / ours_theirs: wwd_rows' numbers exactly (a
    row's delta is won minus its deck's leave-one-out win rate within the bin, a deck with one row in a bin is skipped;
    a card counts once per game it was drawn: drawn_sets stores each card once per (game, seat)). theirs: the deltas of
    against_deltas."""
    A = limited_arrays(drawn)
    voc, V, won, n, rr, card, D = A["voc"], A["V"], A["won"], A["n"], A["rr"], A["card"], A["D"]
    draw_ok, played, d_my, d_opp, pair = A["draw_ok"], A["played"], A["d_my"], A["d_opp"], A["pair"]
    bins = {"all": np.zeros(n, np.int64),
            "ours": pair[d_my],
            "theirs": pair[d_opp],
            "ours_theirs": pair[d_my] * 32 + pair[d_opp]}
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("ours\ttheirs\tcard\tgames\tdrawn\twwd\n")
        for kind in ("all", by):
            b = bins[kind]
            B = int(b.max()) + 1
            if kind == "theirs":
                delta, use = against_deltas(A)
            else:
                kd = b * D + d_my
                n_bd = np.bincount(kd[played], minlength=B * D)
                w_bd = np.bincount(kd[played], weights=won[played], minlength=B * D)
                nr = n_bd[kd]
                use = played & (nr >= 2)
                delta = np.where(use, won - (w_bd[kd] - won) / np.maximum(nr - 1, 1), 0.0)
            m = draw_ok & use[rr]
            kc = b[rr[m]] * V + card[m]
            cnt = np.bincount(kc, minlength=B * V)
            sm = np.bincount(kc, weights=delta[rr[m]], minlength=B * V)
            games = np.bincount(b[played], minlength=B)
            for k in np.flatnonzero(cnt):
                bi, c = divmod(int(k), V)
                ours, theirs = {"all": ("all", "*"), "ours": (PAIR_NAMES[bi], "*"), "theirs": ("*", PAIR_NAMES[bi]),
                                "ours_theirs": (PAIR_NAMES[bi // 32], PAIR_NAMES[bi % 32])}[kind]
                fh.write(f"{ours}\t{theirs}\t{voc[c]}\t{games[bi]}\t{cnt[k]}\t{sm[k] / cnt[k]:.5f}\n")
                n_rows += 1
            fh.flush()
    print(f"wrote {out}: {n_rows} (bin, card) rows ({by} bins and the pooled all bin)", flush=True)


def castable_draws(z, p) -> np.ndarray:
    """The table's per-draw castability (tools/drawn_sets drawn_castable). *** AN UNCASTABLE DRAW IS NOT A DRAW. *** The
    card sat dead in a deck that could not cast it: counting that game would rate the card by its deck's mana. A table
    without the column is refused (tools.drawn_sets --annotate adds it), never read as if every draw were castable."""
    if "drawn_castable" not in z.files:
        raise SystemExit(f"{p}: no drawn_castable column; annotate it (python -m tools.drawn_sets --annotate {p} "
                         f"--deck-roots <work dirs> --land-facts <facts>)")
    return z["drawn_castable"].astype(bool)


def raw_values(drawn: list[Path], k: int = 20, min_cards: int = 30, fallback_rel: float = 0.215,
               seed: int = 1, weights: list[float] | None = None) -> tuple[dict[str, tuple[float, float, float, float]], dict]:
    """Each card's RAW win-when-drawn -- the win rate of the games it was drawn in, deck strength included -- shrunk in
    two layers, over one or more tools/drawn_sets.py tables: card -> (value, list mean, lists, games, sd), and the fit.

    *** RAW, NOT RELATIVE TO THE DECK. *** For choosing what to build around, a card that only lifts a losing deck is not
    worth building around: the value is the win rate of the decks that draw it.

    *** THE EVIDENCE IS COUNTED IN LISTS, NOT GAMES. *** A card played in two lists has a value that is mostly those two
    lists' strength, however many games they played. So:
      1. each (card, list) win rate is shrunk toward the pool's average by its game count (binomial noise at the pool's
         average, so a card drawn once never reads 1.0; prior spread from the well-measured cells);
      2. each card's value is the mean of its lists' values, shrunk toward the mean card by L r / (1 + (L - 1) r), L its
         lists and r the reliability of one list, from a split-half over the cards played in at least 2k lists (k lists
         a half, Spearman-Brown); with fewer than min_cards such cards, r = fallback_rel.
    Unfinished games are left out.

    *** sd: HOW LITTLE A VALUE KNOWS. *** Layer 2 is the posterior mean of a card whose true value spreads tau^2 around
    the mean card, seen through L lists each of reliability r = tau^2 / (tau^2 + list noise); its posterior variance is
    tau^2 (1 - L r / (1 + (L - 1) r)). tau^2 = r x the spread of the (card, list) values, which is tau^2 plus the list
    noise. A card no list drew has sd tau (fit "prior_sd"). The anchor draw samples on these, so a card measured in a
    few bad lists is explored about as much as one never drawn, and a card measured in many lists sits at its value.

    *** weights: OLD EVIDENCE COUNTS AS LESS EVIDENCE. *** Table i's games each count weights[i] (a decay by age): in a
    list's win rate and its game count (so its noise grows), and a list counts as the mean weight of its games toward the
    card's number of lists. A decayed league's evidence fades instead of vanishing at a window's edge, so the values move
    with the league without swinging on one generation's games. A deck is the same list in every table it appears in."""
    if weights is None:
        weights = [1.0] * len(drawn)
    if len(weights) != len(drawn):
        raise ValueError(f"{len(weights)} weights for {len(drawn)} draw tables")
    names: dict[str, int] = {}
    deck_ids: dict[str, int] = {}
    C, Dk, W, Wt = [], [], [], []
    wins_all, wt_all = [], []
    for p, wt in zip(drawn, weights):
        z = np.load(p, allow_pickle=True)
        voc = [str(v) for v in z["vocab"]]
        vmap = np.array([names.setdefault(v, len(names)) for v in voc], np.int64)
        won = z["won"].astype(np.float64)
        ok = won >= 0
        dk = np.array([deck_ids.setdefault(str(d), len(deck_ids)) for d in z["my_deck"]], np.int64)
        game_of = np.repeat(np.arange(len(won)), np.diff(z["drawn_ptr"]))
        keep = ok[game_of] & castable_draws(z, p)
        C.append(vmap[z["drawn_card"][keep]]); Dk.append(dk[game_of][keep]); W.append(won[game_of][keep])
        Wt.append(np.full(int(keep.sum()), float(wt)))
        wins_all.append(won[ok]); wt_all.append(np.full(int(ok.sum()), float(wt)))
    gc, gd, gw, gwt = np.concatenate(C), np.concatenate(Dk), np.concatenate(W), np.concatenate(Wt)
    pbar = float(np.average(np.concatenate(wins_all), weights=np.concatenate(wt_all)))
    key = gc * (len(deck_ids) + 1) + gd
    u, inv = np.unique(key, return_inverse=True)
    n_raw = np.bincount(inv).astype(np.float64)
    n_cl = np.bincount(inv, weights=gwt)                               # effective games: decayed
    p_cl = np.bincount(inv, weights=gwt * gw) / n_cl
    lw = n_cl / n_raw                                                  # a list counts as its games' mean weight
    c_of = u // (len(deck_ids) + 1)
    noise = pbar * (1 - pbar) / n_cl
    big = n_cl >= 30
    s2 = max(0.0, float(np.var(p_cl[big]) - np.mean(noise[big]))) if big.any() else 0.0
    p_cl = pbar + (p_cl - pbar) * s2 / (s2 + noise)                     # layer 1: the list's value, by its games
    nC = len(names)
    lists = np.bincount(c_of, minlength=nC)
    eff_lists = np.bincount(c_of, weights=lw, minlength=nC)
    games = np.bincount(c_of, weights=n_cl, minlength=nC)
    lmean = np.bincount(c_of, weights=lw * p_cl, minlength=nC) / np.maximum(eff_lists, 1e-12)
    rng = np.random.default_rng(seed)
    order = np.argsort(c_of, kind="stable")
    starts = np.searchsorted(c_of[order], np.arange(nC))
    a_, b_ = [], []
    for c in np.flatnonzero(lists >= 2 * k):
        idx = order[starts[c]:starts[c] + lists[c]]
        s = rng.permutation(idx)
        a_.append(p_cl[s[:k]].mean()); b_.append(p_cl[s[k:2 * k]].mean())
    if len(a_) >= min_cards:
        rk = float(np.corrcoef(a_, b_)[0, 1])
        rel = max(1e-3, min(1.0, rk / (k - (k - 1) * rk)))
    else:
        rk, rel = float("nan"), fallback_rel
    has = lists > 0
    m = float(lmean[has].mean())
    keep_frac = eff_lists * rel / (1 + (eff_lists - 1) * rel)
    val = m + (lmean - m) * keep_frac                                  # layer 2: the card's value, by its lists
    tau2 = rel * float(np.var(p_cl))
    sd = np.sqrt(tau2 * (1.0 - keep_frac))
    inv_names = {i: n for n, i in names.items()}
    out = {inv_names[c]: (float(val[c]), float(lmean[c]), float(eff_lists[c]), float(games[c]), float(sd[c]))
           for c in np.flatnonzero(has)}
    return out, {"pool_average": pbar, "list_spread": s2 ** 0.5, "split_k": k, "split_cards": len(a_),
                 "split_corr": rk, "per_list_reliability": rel, "prior": m, "prior_sd": tau2 ** 0.5}


def card_values(table: Path, out: Path) -> None:
    bins: dict[tuple[str, str], list[tuple[str, int, float]]] = defaultdict(list)
    for r in csv.DictReader(open(table, encoding="utf-8"), delimiter="\t"):
        bins[(r["ours"], r["theirs"])].append((r["card"], int(r["drawn"]), float(r["wwd"])))
    num, den = defaultdict(float), defaultdict(float)
    for rows in bins.values():
        n = np.array([d for _, d, _ in rows], np.float64)
        w = np.array([v for _, _, v in rows], np.float64)
        mean = float((n * w).sum() / max(n.sum(), 1.0))
        for c, d, v in rows:
            num[c] += d * (v - mean)
            den[c] += d
    out.parent.mkdir(parents=True, exist_ok=True)
    sup = out.with_name(out.stem + "_support.tsv")
    with open(out, "w", encoding="utf-8", newline="\n") as fw, open(sup, "w", encoding="utf-8", newline="\n") as fs:
        for c in sorted(den):
            if den[c] > 0:
                fw.write(f"{c}\t{num[c] / den[c]:.6f}\n")
                fs.write(f"{c}\t{den[c]:.0f}\n")
    print(f"wrote {out} and {sup}: {len(den)} cards from {len(bins)} matchups", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drawn", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--raw-out", type=Path, default=None,
                    help="write every card's RAW win-when-drawn over the --drawn tables, shrunk by games then by lists "
                         "(raw_values): card, value, list_mean, lists, games, prior (the value of a card with no lists), sd "
                         "(the value's posterior sd), prior_sd (the sd of a card with no lists)")
    ap.add_argument("--weights", type=float, nargs="+", default=None,
                    help="with --raw-out: one weight per --drawn table (its games count this much: a decay by age)")
    ap.add_argument("--table", type=Path, help="a table this tool wrote, read back for --card-out")
    ap.add_argument("--card-out", type=Path, help="write the format-level per-card value from --table")
    ap.add_argument("--limited", action="store_true",
                    help="a limited table: bin by each deck's main two colours (limited_pairs), decks from games.tsv")
    ap.add_argument("--limited-by", choices=["ours", "theirs", "ours_theirs"], default="ours",
                    help="with --limited: bin by our pair, the opponent's pair (against_deltas), or both")
    ap.add_argument("--against-values", type=Path, default=None,
                    help="with --limited: write per-opponent-case build value tables to this directory (against_values), "
                         "moving --base by each card's shrunk shift")
    ap.add_argument("--base", type=Path, default=None, help="with --against-values: the game-1 build value table; "
                    "with --colour-terms: the build value table whose cards are written")
    ap.add_argument("--colour-terms", type=Path, default=None,
                    help="with --limited and --base: write the per-card colour terms (colour_terms), NetBuilder's "
                         "-Daz.buildpairtable")
    ap.add_argument("--min-side", type=int, default=100,
                    help="with --colour-terms: a card enters the group's fit with this many draws in and out of colour")
    ap.add_argument("--measured", nargs="*", default=[],
                    help="with --against-values: CARD=COLOURS, the card's raw split vs pairs holding those colours and "
                         "vs the rest, ungated and unshrunk (e.g. Flashfreeze=RG)")
    ap.add_argument("--min-cell", type=int, default=300,
                    help="with --against-values: a (card, opponent pair) cell moves only with this many draws")
    ap.add_argument("--min-spread", type=float, default=0.0,
                    help="with --against-values: only cards whose real spread across opponent pairs reaches this move")
    a = ap.parse_args()
    print(f"matchup_wwd: {vars(a)}", flush=True)
    if a.limited and a.colour_terms:
        return colour_terms(a.drawn[0], a.base, a.colour_terms, a.min_side)
    if a.limited and a.against_values:
        return against_values(a.drawn[0], a.base, a.against_values, a.min_cell,
                              dict(x.split("=", 1) for x in a.measured), a.min_spread)
    if a.limited:
        return limited_table(a.drawn[0], a.out, a.limited_by)
    if a.card_out:
        return card_values(a.table, a.card_out)
    if a.raw_out:
        vals, fit = raw_values(a.drawn, weights=a.weights)
        a.raw_out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.raw_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("card\tvalue\tlist_mean\tlists\tgames\tprior\tsd\tprior_sd\n")
            for c, (v, lm, nl, ng, sd) in sorted(vals.items(), key=lambda kv: -kv[1][0]):
                fh.write(f"{c}\t{v:.6f}\t{lm:.6f}\t{nl:.2f}\t{ng:.1f}\t{fit['prior']:.6f}\t{sd:.6f}"
                         f"\t{fit['prior_sd']:.6f}\n")
        print(f"wrote {a.raw_out}: {len(vals)} cards from {len(a.drawn)} draw table(s); "
              + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in fit.items()), flush=True)
        return
    if len(a.drawn) != 1:
        raise SystemExit("the matchup table reads ONE --drawn table")
    names_a = {r[0]: r[1] for r in csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = {r[0]: names_a.get(r[1], r[1]) for r in csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                              delimiter="\t") if r and r[0] != "id"}
    z = np.load(a.drawn[0])
    voc = [str(v) for v in z["vocab"]]
    my, opp, won = z["my_deck"].astype(str), z["opp_deck"].astype(str), z["won"]
    ptr, card = z["drawn_ptr"], z["drawn_card"]
    cast_ok = castable_draws(z, a.drawn[0])
    decks, proper = {}, {}
    for d in sorted(set(my)):
        p = FMT / "dck" / f"{d}.dck"
        if p.exists():
            main_ = {c for c, (m, _) in read_75(p).items() if m > 0}
            decks[d] = main_
            proper[d] = {c.lower(): c for c in main_}
    bins = defaultdict(list)
    for i in range(len(won)):
        if won[i] < 0 or my[i] not in decks:
            continue
        drawn = "|".join(proper[my[i]][voc[card[j]]] for j in range(ptr[i], ptr[i + 1])
                         if voc[card[j]] in proper[my[i]] and cast_ok[j])
        bins[(arch.get(my[i], "?"), arch.get(opp[i], "?"))].append((my[i], int(won[i]), drawn))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("ours\ttheirs\tcard\tgames\tdrawn\twwd\n")
        for (ours, theirs), rows in sorted(bins.items()):
            w, _, _ = wwd_rows(rows, decks)
            for c, (n, s) in sorted(w.items()):
                fh.write(f"{ours}\t{theirs}\t{c}\t{len(rows)}\t{int(n)}\t{s / n:.5f}\n")
                n_rows += 1
    print(f"wrote {a.out}: {len(bins)} matchups, {n_rows} (matchup, card) rows", flush=True)


if __name__ == "__main__":
    sys.exit(main())
