"""Is a card worth more when its deck-mate is drawn with it? Per card pair, from the shuffle in our own games.

Builds on: tools/drawn_sets (the drawn tables it reads: per seat-game, every card first in hand and its game turn, and
whether its deck could cast it). Nothing else values card PAIRS from draws (card_values and archetype_wwd value a card
per identity or colour pair, alone).

Within a deck, which of its cards a game draws by a given turn is set by the shuffle, so it is a randomised treatment;
the deck itself (chunk x deck dump) is a fixed effect and drops out. For every pair (a, b) that sits in enough decks:
games of decks holding both, linear probability of a win (pp) on
  a drawn by turn T, b drawn by turn T, a x b (THE PAIR BONUS: both drawn, beyond each alone),
  lands drawn by T (dummies: land COPIES where the drawn table records copies -- the loop's own tables -- and, where it
  records each name once (the fdncol corpus tables), the distinct land names, its only land information; a deck is
  in one table, so each deck is compared on its own kind), on the play;
deck fixed effects, standard errors clustered by deck. Draws its deck could not cast count as not drawn, as every
reader of the drawn tables treats them. T is a GAME turn (both players' turns counted). Games shorter than T are left
out: a card's chance to be drawn by T is set before the game, but reaching T is not, so a short T keeps that cut small.

A pair's sample is whole decks, so every column is demeaned within its deck ONCE, over all games; a pair then only
gathers its decks' rows and partials the controls out. Only the product a x b is demeaned per pair.

What it reports, since one pair's estimate is noisy:
  tau       the spread of true pair bonuses beyond sampling noise (method of moments over pairs);
  null      the same fit with b's draw shuffled among the games of each deck (keeps every marginal, breaks a x b);
  halves    each pair fitted on two disjoint sets of decks (alternate chunks), and the two estimates correlated:
            if pair value is learnable from our games, the halves agree.
Writes <out>.tsv (one pair per line, header first, flushed per line), <out>.colours.tsv (each pair inside each deck
colour pair, the same fit and halves: fit_pairs' cells) and <out>.log.

    .venv/Scripts/python.exe -m tools.pair_drawn_value --drawn "data/az/fdncol/drawn_k0[0-5].npz" \\
        --decks data/az/limited --out data/az/fdncol/pair_drawn_value --turn 6 --min-decks 30
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASICS = {"plains", "island", "swamp", "mountain", "forest"}


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def read_dck(p: Path) -> Counter:
    main, part = Counter(), None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            part = line.strip("[]"); continue
        m = re.match(r"(\d+)\s+(.+?)(\|.*)?$", line.strip())
        if m and part == "Main":
            main[m.group(2).lower()] += int(m.group(1))
    return main


def deck_file(roots, chunk: str, deck: str) -> Path:
    """A drawn table's deck: <root>/<chunk>/decks/<deck>.dck under the first root holding it (the base collection's decks
    and the loop's kept generations live under different roots)."""
    for r in ([roots] if isinstance(roots, (str, Path)) else roots):
        f = Path(r) / chunk / "decks" / (deck + ".dck")
        if f.is_file():
            return f
    raise FileNotFoundError(f"deck {deck} of chunk {chunk}: no {chunk}/decks/{deck}.dck under {roots}")


def drawn_paths(globs) -> list:
    """Every drawn table the globs name, in order, each once."""
    out = []
    for gl in ([globs] if isinstance(globs, str) else globs):
        out += [p for p in sorted(glob.glob(str(gl))) if p not in out]
    return out


def land_counts(drawn_paths, turn: int) -> tuple[np.ndarray, np.ndarray]:
    """Per seat-game of load()'s rows (same tables, same order, games reaching T): the land entries drawn by T, and
    whether the table records copies (then they are land copies; else each land name once)."""
    n_all, cp_all = [], []
    for p in drawn_paths:
        z = np.load(p, allow_pickle=True)
        land = lands_of([str(x) for x in z["vocab"]])
        keep = z["turns"] >= turn
        ptr = z["drawn_ptr"]
        row = np.repeat(np.arange(len(keep)), np.diff(ptr))
        hit = (z["drawn_turn"] <= turn) & land[z["drawn_card"]]
        n = np.bincount(row[hit], minlength=len(keep))
        n_all.append(n[keep])
        cp_all.append(np.full(int(keep.sum()), "drawn_copy" in z.files))
    return np.concatenate(n_all), np.concatenate(cp_all)


def row_gens(drawn_paths, turn: int) -> np.ndarray:
    """Per seat-game of load()'s rows (same tables, same order, games reaching T): the loop generation that played it,
    read from its table's name (pairs/gNNN_sK.npz); -1 for a table from outside the loop (the base collection)."""
    out = []
    for p in drawn_paths:
        z = np.load(p, allow_pickle=True)
        m = re.match(r"g(\d+)_", Path(p).name)
        out.append(np.full(int((z["turns"] >= turn).sum()), int(m.group(1)) if m else -1))
    return np.concatenate(out)


def read_since(path) -> dict:
    """card (lower-case) -> the first generation whose games measure its pairs (card<TAB>gen<TAB>why, header first).
    *** A CARD THE PILOT NOW PLAYS DIFFERENTLY KEEPS ONLY ITS NEW GAMES. *** A pair's bonus is a within-deck contrast,
    so it stays evidence whoever drafted the deck, but not once the engine changes how one of its cards is played: its
    older games measure play the engine no longer makes. Every other pair keeps all its games."""
    out = {}
    if path is None or not Path(path).is_file():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 2 and f[0].strip():
            out[f[0].strip().lower()] = int(f[1])
    return out


def since_arg(table: dict, vocab, drawn_paths, turn: int):
    """fit_pairs' since from a read_since table: None when it names no card of the vocabulary."""
    vi = {c: i for i, c in enumerate(vocab)}
    cut_of = {vi[c]: k for c, k in table.items() if c in vi}
    return (row_gens(drawn_paths, turn), cut_of) if cut_of else None


COLS = "WUBRG"


def main_colours(deck: Counter, colour_of: dict) -> str:
    """*** ONE RULE FOR A DECK'S COLOUR PAIR. *** Its two colours with the most spell copies (colour_of: card -> its five
    colour flags, spells only), "" when fewer than two have any; ties go W, U, B, R, G. The pair table's colour-keyed
    terms and its rates both group decks by it, so a colour row and the rates that centre it describe the same decks."""
    cnt = Counter({COLS[k]: sum(n for c, n in deck.items() if c in colour_of and colour_of[c][k]) for k in range(5)})
    main = "".join(sorted((c for c, n in cnt.most_common(2) if n > 0), key=COLS.index))
    return main if len(main) == 2 else ""


def spell_colours(names) -> dict:
    """card (lower-case) -> its five colour flags, for the spells among names (tools/card_play_rates.card_colours)."""
    from tools.card_play_rates import card_colours
    cased = {e["name"].lower(): e["name"] for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8"))
             if isinstance(e, dict) and e.get("name")}
    names = [n for n, l in zip(names, lands_of(list(names))) if not l]
    col = card_colours([cased.get(n, n) for n in names]) > 0     # the catalog is keyed by printed name
    return dict(zip(names, col))


def load(drawn_paths, deck_root, turn: int, log, colours: bool = False):
    """Drawn-by-T matrix (seat-games x cards, union vocabulary by name), won, on_play, deck group, chunk, deck lists;
    with colours, also each deck group's colour pair (main_colours)."""
    vocab, vi = [], {}
    parts = []
    for p in drawn_paths:
        z = np.load(p, allow_pickle=True)
        for c in (str(x) for x in z["vocab"]):
            if c not in vi:
                vi[c] = len(vocab); vocab.append(c)
        remap = np.array([vi[str(x)] for x in z["vocab"]])
        keep = z["turns"] >= turn
        ptr = z["drawn_ptr"]
        row = np.repeat(np.arange(len(keep)), np.diff(ptr))
        hit = (z["drawn_turn"] <= turn) & z["drawn_castable"] & keep[row]
        chunk_names = np.array([Path(str(c)).name.replace("c_", "", 1) for c in z["chunks"]])
        parts.append(dict(keep=keep, row=row[hit], card=remap[z["drawn_card"][hit]], won=z["won"], play=z["on_play"],
                          chunk=chunk_names[z["chunk"]], deck=z["my_deck"].astype(str)))
        log("  %s: %d seat-games, %d reach game turn %d" % (Path(p).name, len(keep), int(keep.sum()), turn))
    V = len(vocab)
    Ds, won, play, chunk, deck = [], [], [], [], []
    for q in parts:
        idx = np.flatnonzero(q["keep"]); newrow = np.full(len(q["keep"]), -1); newrow[idx] = np.arange(len(idx))
        D = np.zeros((len(idx), V), bool); D[newrow[q["row"]], q["card"]] = True
        Ds.append(D); won.append(q["won"][idx]); play.append(q["play"][idx])
        chunk.append(q["chunk"][idx]); deck.append(q["deck"][idx])
    D = np.vstack(Ds); won = np.concatenate(won); play = np.concatenate(play)
    chunk = np.concatenate(chunk); deck = np.concatenate(deck)
    key = np.char.add(np.char.add(chunk, "/"), deck)
    ukeys, g = np.unique(key, return_inverse=True)
    G = np.zeros((len(ukeys), V), bool)
    colour_of = spell_colours(vocab) if colours else None
    deck_cp = []
    for k, uk in enumerate(ukeys):
        ch, dk = uk.split("/", 1)
        dl = read_dck(deck_file(deck_root, ch, dk))
        for c in dl:
            if c in vi:
                G[k, vi[c]] = True
        if colours:
            deck_cp.append(main_colours(dl, colour_of))
    out = (vocab, D, won.astype(float) * 100, play.astype(float), g, chunk, G)
    return out + (np.array(deck_cp),) if colours else out


def lands_of(vocab):
    """Basic and nonbasic lands, read from data/catalog.json as cluster_archetypes.is_land reads them."""
    from tools.cluster_archetypes import COST_FIELD
    cat = {e["name"].lower(): e.get("segment", "") for e in json.load(open(ROOT / "data" / "catalog.json", encoding="utf8"))
           if isinstance(e, dict) and e.get("name")}
    out = np.array([c in BASICS for c in vocab])
    for i, c in enumerate(vocab):
        f = [x.strip() for x in cat.get(c, "").split("|")]
        typ = f[1] if COST_FIELD.match(f[0]) and len(f) > 1 else f[0]
        out[i] |= "Land" in typ.split()
    return out


class Demeaned:
    """Every column demeaned within its deck once; a pair's fit gathers whole decks, so its demeaning is unchanged."""

    def __init__(self, g, ng):
        self.g, self.cnt = g, np.bincount(g, minlength=ng).astype(float)

    def __call__(self, x):
        return x - (np.bincount(self.g, weights=x, minlength=len(self.cnt)) / self.cnt)[self.g]

    def product(self, rows, x):
        """Demean x (already restricted to rows) within deck, using only those rows' decks."""
        gs = self.g[rows]
        return x - (np.bincount(gs, weights=x, minlength=len(self.cnt)) / self.cnt)[gs]


def fit(yd, Ad, Bd, Pd, Cd, gs):
    """A*B coefficient after Ad, Bd and controls (all within-deck demeaned), deck-clustered se."""
    M = np.column_stack([Ad, Bd, Cd])
    beta = np.linalg.lstsq(M, np.column_stack([yd, Pd]), rcond=None)[0]
    ry, rp = yd - M @ beta[:, 0], Pd - M @ beta[:, 1]
    den = rp @ rp
    if den < 1e-9:
        return np.nan, np.nan
    b = (rp @ ry) / den
    sc = np.bincount(gs, weights=rp * (ry - b * rp))
    return b, math.sqrt(sc @ sc) / den


def tau(est, se):
    """Spread of true values beyond noise: sqrt(max(0, var(est) - mean(se^2))), with inverse-variance centring."""
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    e, s = est[ok], se[ok]; w = 1 / s ** 2
    mu = np.average(e, weights=w)
    return math.sqrt(max(0.0, np.mean((e - mu) ** 2) - np.mean(s ** 2))), mu, int(ok.sum())


COLUMNS = ["card_a", "card_b", "decks", "games", "bonus_pp", "se", "null_pp", "null_se", "half0_pp", "half0_se",
           "half1_pp", "half1_se", "null_half0_pp", "null_half0_se", "null_half1_pp", "null_half1_se"]


CELL_COLUMNS = ["card_a", "card_b", "colours", "decks", "games", "bonus_pp", "se", "half0_pp", "half0_se", "half1_pp",
                "half1_se"]
CELL_MIN_DECKS = 10


def fit_pairs(vocab, D, y, play, g, chunk, G, min_decks, seed, log, out_path=None, pairs=None, lands=None,
              cells=None, threads: int = 1, since=None):
    """Every nonland pair in >= min_decks decks (or the given (i, j) list): the pair bonus, its within-deck-shuffle
    null and both halves (alternate chunks). Rows (i, j, decks, games, then COLUMNS[4:]), written to out_path as they
    are fitted when one is given.
    With cells = (path, each deck group's colour pair): the same bonus and halves inside each colour pair's decks
    (>= CELL_MIN_DECKS of them; a half with fewer than 5 is NaN), written to path (CELL_COLUMNS) as they are fitted.
    *** A PAIR'S VALUE DEPENDS ON THE DECK IT IS IN. *** Held out, a pair's own term measured in the same colour pair
    predicts the other half's decks of that colour pair, and its term pooled over colours adds nothing beside it.
    With since = (each row's generation, row_gens; card index -> first generation, read_since): a pair holding such a
    card is fitted on the games from the later of its cards' generations on, and counts only those games' decks. A deck
    is one chunk's, so it lies wholly on one side of the cut and its demeaning is unchanged."""
    t0 = time.time()
    n, V = D.shape; ng = G.shape[0]
    is_land = lands_of(vocab)
    log("  nonbasic lands: %s" % ", ".join(c for c, l in zip(vocab, is_land) if l and c not in BASICS))
    chunks = sorted(set(chunk.tolist())); half = np.array([chunks.index(c) % 2 for c in chunk])
    dm = Demeaned(g, ng)
    yd = dm(y)
    if lands is None:
        # no land counts given: the distinct land names drawn (what a table without copies records)
        ln = D[:, is_land].sum(1)
        Cd = np.column_stack([dm((ln == k).astype(float)) for k in range(0, 9) if k != 3] + [dm(play)])
    else:
        n_l, cp = lands
        nc = np.minimum(n_l, 10); nn = np.minimum(n_l, 6)
        Cd = np.column_stack([dm(((nc == k) & cp).astype(float)) for k in range(0, 11) if k != 5]
                             + [dm(((nn == k) & ~cp).astype(float)) for k in range(0, 7) if k != 2] + [dm(play)])
    Df = D.astype(float)
    Dd = np.column_stack([dm(Df[:, j]) for j in range(V)])
    rng = np.random.default_rng(seed)
    perm = np.lexsort((rng.random(n), g)); within = np.empty(n, int)   # a within-deck shuffle of the rows
    within[np.argsort(g, kind="stable")] = perm
    Dp = Df[within]; Dpd = np.column_stack([dm(Dp[:, j]) for j in range(V)])
    co = G.T.astype(np.int32) @ G.astype(np.int32)
    row_gen, cut_of = since if since else (None, {})
    deck_gen = np.full(ng, -1)
    if cut_of:
        deck_gen[g] = row_gen
    co_cut = {c: (G & (deck_gen >= k)[:, None]).T.astype(np.int32) @ G[:, c].astype(np.int32) for c, k in cut_of.items()}

    def cut(i, j):
        return max(cut_of.get(i, -1), cut_of.get(j, -1)) if (i in cut_of or j in cut_of) else None

    def decks(i, j):
        k = cut(i, j)
        if k is None:
            return int(co[i, j])
        if cut_of.get(i, -1) == k:
            return int(co_cut[i][j])
        return int(co_cut[j][i])
    cand = pairs if pairs is not None else [(i, j) for i in range(V) for j in range(i + 1, V)
                                            if decks(i, j) >= min_decks and not is_land[i] and not is_land[j]]
    log("seat-games %d, decks %d, chunks %s; nonland pairs in >= %d decks: %d  (%.0fs)" % (
        n, ng, chunks, min_decks, len(cand), time.time() - t0))
    if cut_of:
        log("pairs measured from a generation on: " + ", ".join("%s from g%03d" % (vocab[c], k) for c, k in
                                                                  sorted(cut_of.items(), key=lambda t: vocab[t[0]])))
    out = open(out_path, "w", encoding="utf8") if out_path else None
    if out:
        out.write("\t".join(COLUMNS) + "\n"); out.flush()
    cout, deck_cp = (open(cells[0], "w", encoding="utf8"), cells[1]) if cells else (None, None)
    if cout:
        cout.write("\t".join(CELL_COLUMNS) + "\n"); cout.flush()
    def one(ij):
        """Pair (i, j): its result row, its line for out_path and its colour-cell lines. Reads the arrays above only."""
        i, j = ij
        rows = np.flatnonzero(G[g, i] & G[g, j])
        k = cut(i, j)
        if k is not None:
            rows = rows[row_gen[rows] >= k]
        gs = g[rows]
        A, B = Df[rows, i], Df[rows, j]
        P = dm.product(rows, A * B)
        b, s = fit(yd[rows], Dd[rows, i], Dd[rows, j], P, Cd[rows], gs)
        Bn = Dp[rows, j]
        bn, sn = fit(yd[rows], Dd[rows, i], Dpd[rows, j], dm.product(rows, A * Bn), Cd[rows], gs)
        Pn = dm.product(rows, A * Bn)
        h = []
        for hv in (0, 1):
            m = half[rows] == hv
            r2 = rows[m]
            enough = len(np.unique(g[r2])) >= 5
            h.append(fit(yd[r2], Dd[r2, i], Dd[r2, j], P[m], Cd[r2], g[r2]) if enough else (np.nan, np.nan))
            h.append(fit(yd[r2], Dd[r2, i], Dpd[r2, j], Pn[m], Cd[r2], g[r2]) if enough else (np.nan, np.nan))
        r = (i, j, decks(i, j), len(rows), b, s, bn, sn, h[0][0], h[0][1], h[2][0], h[2][1],
             h[1][0], h[1][1], h[3][0], h[3][1])
        line = ("%s\t%s\t%d\t%d" % (vocab[i], vocab[j], r[2], r[3]) + "".join("\t%.3f" % x for x in r[4:]) + "\n")
        cells_out = []
        if cells:
            cp = deck_cp[gs]
            for c in np.unique(cp):
                if not c:
                    continue
                m = cp == c
                r2 = rows[m]
                nd = len(np.unique(g[r2]))
                if nd < CELL_MIN_DECKS:
                    continue
                est = list(fit(yd[r2], Dd[r2, i], Dd[r2, j], P[m], Cd[r2], g[r2]))
                for hv in (0, 1):
                    mh = m & (half[rows] == hv)
                    r3 = rows[mh]
                    est += (list(fit(yd[r3], Dd[r3, i], Dd[r3, j], P[mh], Cd[r3], g[r3]))
                            if len(np.unique(g[r3])) >= 5 else [np.nan, np.nan])
                cells_out.append("%s\t%s\t%s\t%d\t%d" % (vocab[i], vocab[j], c, nd, len(r2))
                                 + "".join("\t%.3f" % x for x in est) + "\n")
        return r, line, cells_out

    # *** PAIRS ARE INDEPENDENT, SO THEY RUN ON THREADS; THEIR RESULTS ARE TAKEN IN ORDER. *** Each pair reads the shared
    # arrays and fits on its own rows, and numpy's least squares releases the GIL, so threads run in parallel without
    # copying the arrays; Executor.map yields in submission order, so the files are written in the serial order.
    res = []
    import concurrent.futures as _cf
    pool = _cf.ThreadPoolExecutor(threads) if threads > 1 else None
    it = pool.map(one, cand) if pool else map(one, cand)
    try:
        for k, (r, line, cells_out) in enumerate(it):
            res.append(r)
            if out:
                out.write(line)
                out.flush()
            if cout:
                cout.write("".join(cells_out))
                cout.flush()
            if (k + 1) % 1000 == 0:
                log("  %d / %d pairs  (%.0fs)" % (k + 1, len(cand), time.time() - t0))
    finally:
        if pool:
            pool.shutdown()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drawn", required=True, nargs="+", help="globs of drawn_sets tables")
    ap.add_argument("--decks", type=Path, nargs="+", default=[ROOT / "data" / "az" / "limited"],
                    help="roots holding each chunk's decks (<root>/<chunk>/decks/<deck>.dck)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--turn", type=int, default=6)
    ap.add_argument("--min-decks", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8, help="pairs fitted at once (results written in pair order)")
    ap.add_argument("--since", type=Path, default=None,
                    help="card<TAB>gen<TAB>why: a card's pairs measured only on games from that generation on (read_since)")
    a = ap.parse_args()
    log = Log(a.out.with_suffix(".log"))
    paths = drawn_paths(a.drawn)
    log("pair_drawn_value: drawn %s (%d tables), decks %s, turn %d, min decks %d, seed %d, since %s" % (
        a.drawn, len(paths), a.decks, a.turn, a.min_decks, a.seed, a.since))
    t0 = time.time()
    vocab, D, y, play, g, chunk, G, deck_cp = load(paths, a.decks, a.turn, log, colours=True)
    log("deck colour pairs: " + ", ".join("%s %d" % kv for kv in Counter(deck_cp.tolist()).most_common()))
    n_l, cp = land_counts(paths, a.turn)
    log("land counts: %d seat-games with land copies, %d with distinct land names only" % (int(cp.sum()), int((~cp).sum())))
    res = fit_pairs(vocab, D, y, play, g, chunk, G, a.min_decks, a.seed, log, a.out.with_suffix(".tsv"), lands=(n_l, cp),
                    cells=(a.out.with_suffix(".colours.tsv"), deck_cp), threads=a.threads,
                    since=since_arg(read_since(a.since), vocab, paths, a.turn))
    R = np.array([r[2:] for r in res], float)
    log("\npair bonus = both drawn by game turn %d, beyond each alone (pp of win rate)" % a.turn)
    for name, e, s in (("real", R[:, 2], R[:, 3]), ("null (b shuffled within deck)", R[:, 4], R[:, 5])):
        t, mu, m = tau(e, s)
        z = e / s
        log("  %-30s pairs %5d  mean %+.3f  tau %.3f  share |z|>=2.5: %.4f (normal 0.0124)  |z|>=3.5: %.5f (0.00047)" % (
            name, m, mu, t, np.nanmean(np.abs(z) >= 2.5), np.nanmean(np.abs(z) >= 3.5)))
    for name, c0 in (("real", 6), ("null", 10)):
        ok = np.isfinite(R[:, c0]) & np.isfinite(R[:, c0 + 2]) & (R[:, c0 + 1] > 0) & (R[:, c0 + 3] > 0)
        e0, e1, s0, s1 = R[ok, c0], R[ok, c0 + 2], R[ok, c0 + 1], R[ok, c0 + 3]
        w = 1 / (s0 ** 2 + s1 ** 2)
        m0, m1 = np.average(e0, weights=w), np.average(e1, weights=w)
        prod = (e0 - m0) * (e1 - m1)
        cov = np.average(prod, weights=w)
        se = math.sqrt(np.sum(w ** 2 * (prod - cov) ** 2)) / w.sum()
        log("  halves %-5s (alternate chunks, disjoint decks): pairs %d, corr %+.3f, weighted cov %+.3f pp^2 (se %.3f, "
            "pairs taken as independent); cov is the true spread squared if pair value carries across decks" % (
                name, ok.sum(), np.corrcoef(e0, e1)[0, 1], cov, se))
    zz = R[:, 2] / R[:, 3]
    log("\nlargest pair bonuses (pp, se, decks, both halves):")
    for t in np.argsort(-np.nan_to_num(zz, nan=-99))[:25]:
        log("  %+6.2f (%.2f)  %4d decks  [%+.1f / %+.1f]  %s + %s" % (R[t, 2], R[t, 3], R[t, 0], R[t, 6], R[t, 8],
                                                                     vocab[res[t][0]], vocab[res[t][1]]))
    log("done (%.0fs)" % (time.time() - t0))


if __name__ == "__main__":
    main()
