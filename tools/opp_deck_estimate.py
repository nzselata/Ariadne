"""How well can an opponent's unseen cards be estimated from what they have revealed, using our own pods' decks as the prior?

Replaces the ORACLE the encoder feeds the net today (library zone 1 = the opponent's true remaining deck) with an
estimate, and measures it on real games -- where every recorded decision row carries both the revealed cards (the
opponent's battlefield, graveyard and exile) and the truth (zone 1 itself).

  prior      every maindeck our loop built in the given generations (the deck dumps), per set: the field an opponent
             in self-play is drawn from
  estimate   a likelihood-weighted mixture of those decks: deck D's weight is the probability of revealing the
             revealed multiset from D (each revealed card drawn from D's 40, add-alpha smoothed), so decks holding the
             revealed cards dominate. P(card unseen) and expected unseen copies are that mixture over each deck's
             count minus what is already revealed
  baseline   colour-pair consensus: decks of the set whose two main colours match the colours revealed

Scored per decision row on the set's non-basic cards: log-loss and Brier of P(card is among the unseen), and
precision@k with k = the true number of distinct unseen non-basics, split by turn.

    .venv\\Scripts\\python.exe -m tools.opp_deck_estimate --corpus data/az/c_nl_held --gens 49,50,51 --rows 4000

--judge ... --trick-prior OUT: does the QUALITY and SHAPE of what an opponent revealed predict how many tricks they still
hide, beyond the mixture? Per (game, seat) at the game's end: truth = the opponent decklist's instants (counters left
out: the trick-capable cards) not revealed; the mixture's expected hidden instants; the revealed spells' mean
win-when-drawn (--wwd), creature share, mean mana value, instants shown and colour pair. Rows go to OUT as computed;
then held-out squared error, folds by OPPONENT DECK, of y ~ mixture (an OLS recalibration) against y ~ mixture +
features, and the mixture's residual by the revealed cards' mean wwd. Trick reading's hidden-trick odds start from the
mixture, so this says whether those features should correct it.

--trick-odds TRACE...: are the per-trick odds trick reading weighs (CombatTricks.heldChance, on the Java blended
estimate) calibrated against the hands opponents really hold? Reads -Daz.trace=trickreaddiag files (one line per live
block decision: each payable trick of the estimate with its predicted chance, and the payable tricks the real hand
held); each (decision, trick) is one Bernoulli. Calibration by predicted-chance bin and by hand size, and the one-number
correction the reading would apply -- a scale k on the trick's expected unseen copies, P = 1 - (1 - hand/unseen)^(k e),
by maximum likelihood with its se by games -- beside a free two-number logistic recalibration as the yardstick.
"""
from __future__ import annotations

import argparse
import math
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
BASICS = {"plains", "island", "swamp", "mountain", "forest"}
OPP_ZONES = (2, 5, 7)            # opponent battlefield, graveyard, exile (mtg_az.encoding zone order)
COLOURS = "WUBRG"


def read_main(p: Path) -> Counter:
    out = Counter()
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("# POOL"):
            break
        if s and not s.startswith("#"):
            n, _, name = s.partition(" ")
            if n.isdigit():
                out[name.strip().lower()] += int(n)
    return out


def card_colours(catalog: Path) -> dict[str, set[str]]:
    from tools.deck_health import Cards
    t = Cards(catalog)
    return t


class Prior:
    """Per set: the deck library as a (decks x cards) count matrix over the set's card list."""

    def __init__(self, work: Path, gens: list[int], store: Path | None = None, sets: list[str] | None = None):
        """`store`: a directory of g<NNN>/ deck-dump copies (the loop keeps them past its generation pruning). `sets`:
        the generation's set codes in DraftPlay's pod order (pod i plays set i % n); default the six core sets."""
        self.sets = list(sets or SETS)
        decks = {s: [] for s in self.sets}
        for g in gens:
            d = (store / f"g{g:03d}") if store is not None else (work / f"g{g:03d}" / "s0" / "dump")
            for f in sorted(d.glob("pod*_seat*.deck.txt")):
                pod = int(f.name.split("_")[0][3:])
                decks[self.sets[pod % len(self.sets)]].append(read_main(f))
        self.cards, self.col, self.C = {}, {}, {}
        for s, ds in decks.items():
            names = sorted({n for d in ds for n in d})
            self.cards[s] = names
            self.col[s] = {n: i for i, n in enumerate(names)}
            self.C[s] = np.array([[d.get(n, 0) for n in names] for d in ds], dtype=np.float64)
        self.n = {s: len(v) for s, v in decks.items()}

    def set_of(self, names: list[str]) -> str | None:
        best, hit = None, 0
        for s in self.sets:
            h = sum(1 for n in names if n in self.col[s] and n not in BASICS)
            if h > hit:
                best, hit = s, h
        return best


def estimate(C: np.ndarray, rev: np.ndarray, alpha: float, temp: float = 1.0,
             now: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """P(card among the unseen) and expected unseen copies, under the likelihood-weighted deck mixture. `temp` < 1
    tempers the likelihood: the library holds a few hundred decks, not the opponent's, so a mixture that collapses
    onto the best-matching handful is overconfident about everything those decks happen to share."""
    tot = C.sum(1, keepdims=True)
    loglik = temp * (np.log((C + alpha) / (tot + alpha * C.shape[1])) * rev[None, :]).sum(1)
    # a deck that holds FEWER copies than were revealed cannot be the opponent's
    loglik[(C < rev[None, :]).any(1)] -= 50.0
    w = np.exp(loglik - loglik.max())
    w /= w.sum()
    # `rev` is the evidence (with history: every copy ever seen); `now` what is public at this moment -- a card seen
    # earlier and since returned to a hidden zone is part of the unseen pool, and certainly in the deck
    remain = np.clip(C - (rev if now is None else now)[None, :], 0, None)
    return w @ (remain > 0), w @ remain


def mixture_expected(C: np.ndarray, REV: np.ndarray, cols: np.ndarray, alpha: float, temp: float,
                     chunk: int = 64) -> np.ndarray:
    """estimate()'s expected unseen copies summed over the columns `cols`, for every row of `REV`
    (pairs x cards, revealed copies) at once: the likelihood table is shared, so each pair's deck log-likelihood is one
    row of a matrix product, and "a deck holding fewer copies than were revealed" and the copies left are batched
    comparisons, chunked so a chunk's pairs x decks x cards stays small. Equal to estimate() pair by pair."""
    tot = C.sum(1, keepdims=True)
    logp = np.log((C + alpha) / (tot + alpha * C.shape[1]))
    loglik = temp * (REV @ logp.T)                                    # pairs x decks
    Ci = C[:, cols]
    out = np.zeros(len(REV))
    for a in range(0, len(REV), chunk):
        R = REV[a:a + chunk]
        ll = loglik[a:a + chunk].copy()
        ll[(C[None, :, :] < R[:, None, :]).any(-1)] -= 50.0
        w = np.exp(ll - ll.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        remain = np.clip(Ci[None, :, :] - R[:, None, cols], 0, None).sum(-1)   # chunk x decks
        out[a:a + chunk] = (w * remain).sum(1)
    return out


def consensus(C: np.ndarray, names: list[str], rev_names: list[str], cards, rev_basics=()) -> np.ndarray:
    """Colour-pair baseline: P(card present) among decks whose top-2 colours cover the revealed colours."""
    def colours(n):
        e = cards.d.get(n)
        return {c for c in COLOURS if e and not e["land"] and e["pips"].get(c, 0) > 0}
    basic_colour = {"plains": "W", "island": "U", "swamp": "B", "mountain": "R", "forest": "G"}
    # a revealed basic says which colour the deck plays as surely as a spell does
    seen = set().union(*[colours(n) for n in rev_names], {basic_colour[n] for n in rev_basics})
    if seen:
        keep = []
        for i in range(C.shape[0]):
            pips = Counter()
            for j in np.flatnonzero(C[i]):
                for c in colours(names[j]):
                    pips[c] += C[i, j]
            top = {c for c, _ in pips.most_common(2)}
            keep.append(seen <= top)
        keep = np.array(keep)
        if keep.sum() >= 5:
            C = C[keep]
    return (C > 0).mean(0)


def corpus_names(corpus: Path) -> dict[int, str]:
    """Corpus-local card id -> lower-case name, through the card index the corpus was recorded with (run_conditions
    its pilot's card index), not the repo default: a run on another universe numbers its cards differently."""
    import json
    rc = json.loads((corpus / "format.json").read_text(encoding="utf-8")).get("run_conditions") or []
    from tools.agent_bundle import recorded_pilot_file
    ci = recorded_pilot_file(rc, "card_index", str(ROOT / "data/card_index.txt"))
    p = Path(ci)
    if not p.exists():
        p = Path(ci.replace("/MagicAI/", "/Magic AI/"))
    glob_name = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and "\t" in line:
            r, n = line.split("\t", 1)
            glob_name.setdefault(int(r), n.strip().lower())
    local = {}
    for line in (corpus / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and "\t" in line:
            f = line.split("\t")
            local[int(f[0])] = glob_name.get(int(f[1]), "")
    return local


def game_evidence(corpus: Path) -> dict[tuple[int, int], Counter]:
    """(game, seat) -> the most copies of each card the seat ever saw the opponent hold in public (battlefield,
    graveyard, exile) over the game: what that seat knows of the opponent's deck when the game ends. Vectorised over
    every occupied slot of every row (a Python loop over rows is too slow for a whole collection)."""
    nnz = np.load(corpus / "zone_nnz.npy", mmap_mode="r")
    slot = np.load(corpus / "zone_slot.npy", mmap_mode="r")
    card = np.load(corpus / "zone_card.npy", mmap_mode="r")
    game = np.load(corpus / "game.npy").astype(np.int64)
    seat = np.load(corpus / "seat.npy").astype(np.int64)
    row_of = np.repeat(np.arange(len(nnz), dtype=np.int64), np.asarray(nnz))
    z = np.asarray(slot) // 20
    m = (z == 2) | (z == 5) | (z == 7)
    K = int(np.asarray(card).max()) + 1
    key, cnt = np.unique(row_of[m] * K + np.asarray(card)[m], return_counts=True)       # copies per (row, card)
    row, c = key // K, key % K
    key2 = (game[row] * 2 + seat[row]) * K + c
    order = np.argsort(key2, kind="stable")
    key2, cnt = key2[order], cnt[order]
    starts = np.flatnonzero(np.r_[True, key2[1:] != key2[:-1]])
    mx = np.maximum.reduceat(cnt, starts)
    local = corpus_names(corpus)
    out: dict[tuple[int, int], Counter] = {}
    for k, v in zip(key2[starts], mx):
        gs, ci = divmod(int(k), K)
        n = local.get(ci, "")
        if n:
            out.setdefault((gs // 2, gs % 2), Counter())[n] = int(v)
    return out


def judge_decks_of(corpus: Path) -> dict[int, list[Path]]:
    """corpus game -> its two deck files (games.tsv's decks column; seat s plays against decks[1 - s])."""
    out = {}
    for r in csv.DictReader(open(corpus / "games.tsv", encoding="utf-8"), delimiter="\t"):
        if r.get("corpus_game", "").isdigit():
            out[int(r["corpus_game"])] = [Path(x) for x in r["decks"].split(";")]
    return out


def deck_group(p: Path) -> str:
    """A deck file's set group: the d<k>_ prefix of its name."""
    return p.name.split("_")[0]


def judge_prior(prior_corpora: list[Path]):
    """The --prior-corpora decks per set group: (names, column of each name, deck x card copy matrix), each deck once."""
    from tools.mana_solver import read_dck
    lists: dict[str, list[Counter]] = {}
    seen = set()
    for pc in prior_corpora:
        for ds in judge_decks_of(pc).values():
            for p in ds:
                if p not in seen:
                    seen.add(p)
                    lists.setdefault(deck_group(p), []).append(Counter({k.lower(): v for k, v in read_dck(p).items()}))
    names = {g: sorted({n for d in ds for n in d}) for g, ds in lists.items()}
    col = {g: {n: i for i, n in enumerate(ns)} for g, ns in names.items()}
    C = {g: np.array([[d.get(n, 0) for n in names[g]] for d in lists[g]], dtype=np.float64) for g in lists}
    return names, col, C


def judge_main(a) -> None:
    """--judge: score the estimate a seat holds when a game ENDS (its game-2 knowledge) on a self-play collection whose
    games.tsv names both decks: truth = the opponent's decklist (seat s plays against decks[1 - s]), evidence = everything
    the opponent showed in public during the game, prior = the decks of the --prior-corpora collections of the same
    set group (the d<k>_ prefix of the deck file), never the opponent's own deck."""
    from tools.mana_solver import read_dck
    from tools.deck_health import Cards
    t0 = time.time()

    decks_of, group = judge_decks_of, deck_group
    names, col, C = judge_prior(a.prior_corpora)
    print(f"prior: {sum(len(m) for m in C.values())} decks from {len(a.prior_corpora)} collections, per group "
          f"{ {g: len(m) for g, m in sorted(C.items())} } ({time.time() - t0:.0f} s)", flush=True)
    games = decks_of(a.judge)
    ev = game_evidence(a.judge)
    print(f"evidence: {len(ev)} (game, seat) pairs ({time.time() - t0:.0f} s)", flush=True)
    cards = Cards(a.catalog)
    cards.ensure(n for ns in names.values() for n in ns)
    rng = np.random.default_rng(0)
    keys = [k for k in ev if k[0] in games]
    keys = [keys[i] for i in rng.choice(len(keys), min(a.pairs, len(keys)), replace=False)]
    res = {"est": [], "cons": []}
    bins = {}
    for n_done, (g, s) in enumerate(keys, 1):
        opp_path = games[g][1 - s]
        gr = group(opp_path)
        if gr not in C:
            continue
        truth = Counter({k.lower(): v for k, v in read_dck(opp_path).items()})
        rev_c = ev[(g, s)]
        nm, cl, Cg = names[gr], col[gr], C[gr]
        rev = np.zeros(len(nm))
        for n, v in rev_c.items():
            if n in cl:
                rev[cl[n]] = v
        p_est, _ = estimate(Cg, rev, a.alpha, a.temp)
        rev_names = [n for n, v in rev_c.items() for _ in range(v)]
        p_con = consensus(Cg, nm, [n for n in rev_names if n not in BASICS], cards, [n for n in rev_names if n in BASICS])
        # the cards to find: the opponent's non-basics not shown in this game (a name outside the prior counts as a miss)
        hidden = {n for n in truth if n not in BASICS and rev_c.get(n, 0) == 0}
        cand = [i for i, n in enumerate(nm) if n not in BASICS and rev_c.get(n, 0) == 0]
        if not hidden or not cand:
            continue
        y = np.array([1.0 if nm[i] in hidden else 0.0 for i in cand])
        k = len(hidden)
        n_rev = sum(v for n, v in rev_c.items() if n not in BASICS)
        for key, p in (("est", p_est), ("cons", p_con)):
            q = np.clip(p[cand], 1e-4, 1 - 1e-4)
            ll = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).sum() + (k - y.sum()) * -np.log(1e-4)) / len(cand)
            prec = float(y[np.argsort(-q)[:k]].sum() / k)
            res[key].append((ll, prec, k, n_rev))
            bins.setdefault((key, min(n_rev // 3, 4)), []).append(prec)
        if n_done % 1000 == 0:
            print(f"  {n_done}/{len(keys)} pairs ({time.time() - t0:.0f} s)", flush=True)
    for key in ("est", "cons"):
        r = np.array(res[key])
        print(f"{key:5s} {len(r)} (game, seat): log-loss {r[:, 0].mean():.4f}  precision@k {r[:, 1].mean():.3f}  "
              f"(k = hidden non-basics, mean {r[:, 2].mean():.1f}; non-basics shown, mean {r[:, 3].mean():.1f})", flush=True)
    print("precision@k by non-basic cards the opponent showed (estimate | consensus):")
    for b in range(5):
        e, c = bins.get(("est", b)), bins.get(("cons", b))
        if e:
            lab = f"{3 * b}-{3 * b + 2}" if b < 4 else "12+"
            print(f"  {lab:>6s} shown  n {len(e):5d}  {np.mean(e):.3f} | {np.mean(c):.3f}", flush=True)


PAIRS = ["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG"]


def card_facts() -> dict[str, tuple]:
    """lower-case name -> (an instant that is not a counter, creature, land, mana value, colours), from the catalog."""
    from tools import mana_solver as ms
    out = {}
    for n, seg in ms.load_catalog().items():
        f = [x.strip() for x in seg.split("|")]
        has_cost = bool(f) and f[0].startswith("{")
        typ = (f[1] if has_cost and len(f) > 1 else f[0] if f else "").lower()
        text = (f[2] if has_cost and len(f) > 2 else f[1] if len(f) > 1 else "").lower()
        mv = float(ms.spell_cost(f[0])[0]) if has_cost else 0.0
        cols = {c for c in COLOURS if has_cost and c in f[0].replace("{X}", "")}
        out[n] = ("instant" in typ and "counter target" not in text, "creature" in typ, "land" in typ, mv, cols)
    return out


def trick_prior_main(a) -> None:
    """--judge ... --trick-prior OUT (see the module docstring)."""
    from tools.mana_solver import read_dck
    t0 = time.time()
    facts = card_facts()
    wwd = {}
    for line in Path(a.wwd).read_text(encoding="utf-8").splitlines():
        n, _, v = line.partition("\t")
        try:
            wwd[n.lower()] = float(v)
        except ValueError:
            pass
    names, col, C = judge_prior(a.prior_corpora)
    inst = {g: np.array([facts.get(n, (False,))[0] for n in names[g]]) for g in names}
    print(f"prior: {sum(len(m) for m in C.values())} decks ({time.time() - t0:.0f} s)", flush=True)
    games = judge_decks_of(a.judge)
    ev = game_evidence(a.judge)
    keys = [k for k in ev if k[0] in games]
    rng = np.random.default_rng(0)
    keys = [keys[i] for i in rng.choice(len(keys), min(a.pairs, len(keys)), replace=False)]
    print(f"evidence: {len(ev)} pairs, {len(keys)} sampled ({time.time() - t0:.0f} s)", flush=True)
    cols = ["deck", "group", "y_hidden_instants", "mix_expected", "n_revealed", "rev_wwd", "rev_creature_share",
            "rev_mv", "rev_instants"] + [f"pair_{p}" for p in PAIRS]
    out = Path(a.trick_prior)
    out.parent.mkdir(parents=True, exist_ok=True)
    # pass 1: each pair's truth, evidence and features (cheap, per pair); pass 2: the mixture for all of a group's pairs
    # at once -- the likelihood table is the same for every pair, so it is one matrix product, not a pass per pair
    truth_of: dict[Path, Counter] = {}
    meta = {}
    for g, s in keys:
        opp = games[g][1 - s]
        gr = deck_group(opp)
        if gr not in C:
            continue
        if opp not in truth_of:
            truth_of[opp] = Counter({k.lower(): v for k, v in read_dck(opp).items()})
        rev_c = ev[(g, s)]
        spells = [(n, v) for n, v in rev_c.items() if n not in BASICS and not facts.get(n, (False, False, True))[2]]
        nsp = sum(v for _, v in spells)
        if nsp == 0:
            continue
        y = sum(max(0, q - rev_c.get(n, 0)) for n, q in truth_of[opp].items() if facts.get(n, (False,))[0])
        rw = sum(v * wwd.get(n, 0.0) for n, v in spells) / nsp
        cr = sum(v for n, v in spells if facts.get(n, (0, False))[1]) / nsp
        mv = sum(v * facts.get(n, (0, 0, 0, 0.0))[3] for n, v in spells) / nsp
        ri = sum(v for n, v in spells if facts.get(n, (False,))[0])
        cnt = Counter()
        for n, v in spells:
            for c in facts.get(n, (0, 0, 0, 0, set()))[4]:
                cnt[c] += v
        top = "".join(sorted([c for c, _ in cnt.most_common(2)], key=COLOURS.index))
        meta.setdefault(gr, []).append((rev_c, [str(opp), gr, y, None, nsp, rw, cr, mv, ri]
                                        + [1.0 if top == p else 0.0 for p in PAIRS]))
    print(f"features: {sum(len(v) for v in meta.values())} pairs ({time.time() - t0:.0f} s)", flush=True)
    rows = []
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(cols) + "\n")
        fh.flush()
        for gr, items in sorted(meta.items()):
            Cg, nm, cl = C[gr], names[gr], col[gr]
            REV = np.zeros((len(items), len(nm)))
            for i, (rev_c, _) in enumerate(items):
                for n, v in rev_c.items():
                    if n in cl:
                        REV[i, cl[n]] = v
            mix = mixture_expected(Cg, REV, inst[gr], a.alpha, a.temp)
            for i in range(0, len(items), max(1, len(items) // 5)):           # the batch IS estimate(), checked
                _, ref = estimate(Cg, REV[i], a.alpha, a.temp)
                assert abs(float(ref[inst[gr]].sum()) - mix[i]) < 1e-9, (gr, i, float(ref[inst[gr]].sum()), mix[i])
            for i, (_, r) in enumerate(items):
                r[3] = float(mix[i])
                rows.append(r)
                fh.write("\t".join(f"{x:.5f}" if isinstance(x, float) else str(x) for x in r) + "\n")
            fh.flush()
            print(f"  group {gr}: {len(items)} pairs ({time.time() - t0:.0f} s)", flush=True)
    deck = np.array([r[0] for r in rows])
    y = np.array([r[2] for r in rows], dtype=float)
    X_mix = np.array([[1.0, r[3]] for r in rows])
    X_all = np.array([[1.0, r[3], r[4], r[5], r[6], r[7], r[8]] + r[9:] for r in rows], dtype=float)
    ud = np.unique(deck)
    fold_of = {d: k % a.folds for k, d in enumerate(np.random.default_rng(1).permutation(ud))}
    fold = np.array([fold_of[d] for d in deck])

    def cv(X):
        err = np.zeros(len(y))
        for f in range(a.folds):
            tr, te = fold != f, fold == f
            beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            err[te] = y[te] - X[te] @ beta
        return err

    e0 = y - y.mean()
    e_mix, e_all = cv(X_mix), cv(X_all)
    d = e_mix ** 2 - e_all ** 2
    by_deck = np.array([d[deck == u].mean() for u in ud])
    print(f"\n{len(rows)} (game, seat) rows, {len(ud)} opponent decks; hidden instants mean {y.mean():.2f} (sd {y.std():.2f}); "
          f"mixture expectation mean {X_mix[:, 1].mean():.2f}")
    print(f"held-out MSE: constant {np.mean(e0 ** 2):.4f} | mixture raw {np.mean((y - X_mix[:, 1]) ** 2):.4f} | "
          f"mixture recalibrated {np.mean(e_mix ** 2):.4f} | mixture + features {np.mean(e_all ** 2):.4f}")
    print(f"features' gain (MSE drop): {d.mean():+.4f} (se by deck {by_deck.std(ddof=1) / np.sqrt(len(ud)):.4f}); "
          f"R2 mixture {1 - np.mean(e_mix ** 2) / np.mean(e0 ** 2):.3f}, with features {1 - np.mean(e_all ** 2) / np.mean(e0 ** 2):.3f}")
    rw = X_all[:, 3]
    qs = np.quantile(rw, [0.2, 0.4, 0.6, 0.8])
    print("mixture residual (truth - recalibrated mixture) by the revealed cards' mean wwd, quintiles:")
    for k in range(5):
        lo = -np.inf if k == 0 else qs[k - 1]
        hi = np.inf if k == 4 else qs[k]
        m = (rw > lo) & (rw <= hi)
        print(f"  q{k + 1} (wwd {rw[m].mean():+.4f}): n {m.sum():5d}  truth {y[m].mean():.2f}  mixture {X_mix[m, 1].mean():.2f}  "
              f"residual {e_mix[m].mean():+.3f} (se {e_mix[m].std() / np.sqrt(m.sum()):.3f})", flush=True)


def _trick_odds_rows(path: Path):
    """Per decision with a hand and at least one candidate: (game, hand, unseen, [(name, p)], {held names}, missed)."""
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        a = ln.split("\t")
        if len(a) < 10 or not a[0].lstrip("-").isdigit():
            continue
        hand, unseen = int(a[4]), int(a[5])
        cands = [(x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1])) for x in a[8].split("|") if ":" in x]
        held = {x for x in a[9].split("|") if x}
        if hand > 0 and unseen > 0 and cands:
            out.append((int(a[0]), hand, unseen, cands, held, len(held - {c for c, _ in cands})))
    return out


def _trick_odds_flat(rs, tag: str) -> dict:
    """One Bernoulli per (decision, candidate): q = hand/unseen, e = the expected copies heldChance was given (recovered
    exactly by inverting P = 1 - (1 - q)^e), p = the predicted chance, y = held."""
    g, q, e, p, y, h = [], [], [], [], [], []
    for game, hand, unseen, cands, held, _ in rs:
        qq = min(1.0, hand / unseen)
        for name, pp in cands:
            if pp <= 0 or qq >= 1:
                continue
            pp = min(pp, 1 - 1e-9)
            g.append(f"{tag}:{game}")
            q.append(qq)
            p.append(pp)
            y.append(1.0 if name in held else 0.0)
            h.append(hand)
            e.append(math.log(1 - pp) / math.log(1 - qq))
    return dict(g=np.array(g), q=np.array(q), e=np.array(e), p=np.array(p), y=np.array(y), h=np.array(h))


def _nll(p, y) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _scaled(d: dict, k: float):
    return 1 - (1 - d["q"]) ** (k * d["e"])


def _fit_scale(d: dict) -> float:
    """Maximum-likelihood k for P = 1 - (1 - q)^(k e): a grid, then a golden-section refinement."""
    ks = np.exp(np.linspace(math.log(0.2), math.log(8.0), 400))
    i = int(np.argmin([_nll(_scaled(d, k), d["y"]) for k in ks]))
    lo, hi = ks[max(0, i - 2)], ks[min(len(ks) - 1, i + 2)]
    for _ in range(60):
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if _nll(_scaled(d, m1), d["y"]) < _nll(_scaled(d, m2), d["y"]):
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


def _fit_logistic(d: dict) -> tuple[float, float]:
    """logit P = a + b logit p by Newton: the free two-number recalibration, as the yardstick for one number."""
    x = np.log(d["p"] / (1 - d["p"]))
    a, b = 0.0, 1.0
    for _ in range(50):
        s = 1 / (1 + np.exp(-np.clip(a + b * x, -30, 30)))
        w = s * (1 - s)
        ga, gb = (d["y"] - s).sum(), ((d["y"] - s) * x).sum()
        haa, hab, hbb = w.sum(), (w * x).sum(), (w * x * x).sum()
        det = haa * hbb - hab * hab
        a += (hbb * ga - hab * gb) / det
        b += (haa * gb - hab * ga) / det
    return a, b


def _game_bootstrap_k(d: dict, n: int = 100) -> float:
    """se of the fitted k, resampling whole games (one game's decisions share a hand)."""
    games = np.unique(d["g"])
    idx = {gg: np.flatnonzero(d["g"] == gg) for gg in games}
    rng = np.random.default_rng(0)
    ks = []
    for _ in range(n):
        pick = np.concatenate([idx[gg] for gg in rng.choice(games, size=len(games))])
        ks.append(_fit_scale({k: v[pick] for k, v in d.items()}))
    return float(np.std(ks))


def _trick_odds_report(name: str, d: dict) -> None:
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 1.0]

    def bins(pp, label):
        print(f"  {label}: bin            n   predicted  held", flush=True)
        for lo, hi in zip(edges, edges[1:]):
            m = (pp >= lo) & (pp < hi)
            if m.sum():
                print(f"      [{lo:.2f},{hi:.2f})  {m.sum():8,}   {pp[m].mean():.4f}    {d['y'][m].mean():.4f}", flush=True)

    print(f"\n=== {name}: {len(d['y']):,} (decision, trick) pairs over {len(np.unique(d['g'])):,} games; "
          f"held {int(d['y'].sum()):,}", flush=True)
    print(f"  mean predicted {d['p'].mean():.4f}, held {d['y'].mean():.4f}, held/predicted "
          f"{d['y'].sum() / d['p'].sum():.2f}, log loss {_nll(d['p'], d['y']):.4f}", flush=True)
    bins(d["p"], "as predicted")
    print("  by hand size: hand         n   predicted  held", flush=True)
    for hs in sorted(set(d["h"].tolist())):
        m = d["h"] == hs
        if m.sum() >= 200:
            print(f"      {hs:2d}        {m.sum():8,}   {d['p'][m].mean():.4f}    {d['y'][m].mean():.4f}", flush=True)
    k = _fit_scale(d)
    a, b = _fit_logistic(d)
    x = np.log(d["p"] / (1 - d["p"]))
    print(f"  FIT: scale on expected copies k = {k:.3f} (se {_game_bootstrap_k(d):.3f}, by games), log loss "
          f"{_nll(_scaled(d, k), d['y']):.4f}; free logistic a {a:+.3f} b {b:.3f}, log loss "
          f"{_nll(1 / (1 + np.exp(-(a + b * x))), d['y']):.4f}", flush=True)
    bins(_scaled(d, k), f"after k = {k:.3f}")


def trick_odds_main(a) -> None:
    """--trick-odds TRACE...: (see the module docstring)."""
    parts = []
    for t in a.trick_odds:
        rs = _trick_odds_rows(t)
        print(f"{t}: {len(rs):,} block decisions with a payable candidate; payable tricks really held "
              f"{sum(len(r[4]) for r in rs):,}, of them not among the candidates {sum(r[5] for r in rs):,}", flush=True)
        d = _trick_odds_flat(rs, t.parent.name)
        _trick_odds_report(t.parent.name, d)
        parts.append(d)
    if len(parts) > 1:
        _trick_odds_report("pooled", {k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trick-odds", type=Path, nargs="+", default=None,
                    help="trickreaddiag trace files: the per-trick odds calibration (module docstring)")
    ap.add_argument("--trick-prior", type=Path, default=None,
                    help="with --judge: the hidden-trick test (module docstring), rows written to this file")
    ap.add_argument("--wwd", type=Path, default=ROOT / "data/az/wwdswaprank/wwd.tsv",
                    help="with --trick-prior: the card win-when-drawn table the revealed cards' quality is read from")
    ap.add_argument("--folds", type=int, default=5, help="with --trick-prior: folds by opponent deck")
    ap.add_argument("--judge", type=Path, default=None,
                    help="score END-OF-GAME estimates on this self-play collection (games.tsv names both decks); see judge_main")
    ap.add_argument("--prior-corpora", type=Path, nargs="*", default=[],
                    help="with --judge: the collections whose decks form the prior")
    ap.add_argument("--pairs", type=int, default=4000, help="with --judge: (game, seat) pairs sampled")
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--gens", default="49,50,51")
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=1.0, help="likelihood temperature (see estimate)")
    ap.add_argument("--mix", type=float, default=0.0, help="blend weight on the colour-pair consensus")
    ap.add_argument("--crossgame", action="store_true",
                    help="also condition on everything the SAME opponent deck revealed in one earlier game (a stand-in "
                         "for game 1 of a match), merged into the in-game history")
    ap.add_argument("--history", action="store_true",
                    help="condition on every card seen earlier in the game (per seat), not only what is public now")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "logs/opp_deck_estimate.tsv")
    a = ap.parse_args()
    if a.trick_odds:
        trick_odds_main(a)
        return
    if a.judge is not None and a.trick_prior is not None:
        trick_prior_main(a)
        return
    if a.judge is not None:
        judge_main(a)
        return
    if a.corpus is None:
        raise SystemExit("--corpus is required (or --judge)")
    t0 = time.time()
    prior = Prior(a.work, [int(g) for g in a.gens.split(",")])
    print(f"prior: {prior.n} decks per set ({time.time() - t0:.0f} s)", flush=True)

    from mtg_az.rnad_corpus import RnadCorpus
    corpus = RnadCorpus(a.corpus)
    glob_name = {}
    for line in (ROOT / "data/card_index.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#") and "\t" in line:
            r, n = line.split("\t", 1)
            glob_name.setdefault(int(r), n.strip().lower())
    local = {}
    for line in (a.corpus / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#") and "\t" in line:
            f = line.split("\t")
            local[int(f[0])] = glob_name.get(int(f[1]), "")
    turn = np.load(a.corpus / "turn.npy", mmap_mode="r")
    from tools.deck_health import Cards
    cards = Cards(a.catalog)
    cards.ensure(n for s in SETS for n in prior.cards[s])

    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(corpus), min(a.rows, len(corpus)), replace=False))
    zs = corpus.zone_slots // 8
    seen_at = {}
    if a.crossgame:
        a.history = True
    if a.history:
        # running max-count multiset of revealed cards per (game, perspective seat), rows in recorded order
        game = np.load(a.corpus / "game.npy", mmap_mode="r")
        seatc = np.load(a.corpus / "seat.npy", mmap_mode="r")
        want = set(int(r) for r in rows)
        run = {}
        for b in corpus.iter_batches(np.arange(len(corpus)), 1024, shuffle=False):
            for i in range(len(b.row)):
                r = int(b.row[i])
                k = (int(game[r]), int(seatc[r]))
                cur = Counter(local.get(int(x), "") for z in OPP_ZONES for x in b.zone_slot[i, z * zs:(z + 1) * zs] if x > 0)
                acc = run.setdefault(k, Counter())
                for n, v in cur.items():
                    if v > acc[n]:
                        acc[n] = v
                if r in want:
                    seen_at[r] = Counter(acc)
        print(f"history: running seen-multisets built over {len(corpus)} rows ({time.time() - t0:.0f} s)", flush=True)
        if a.crossgame:
            # Pair each (game, seat) with ANOTHER game against the identical opponent deck. The deck is identified
            # from the rows themselves (public cards + library zone 1 = the whole list): games.tsv is in finish order,
            # not game-id order. The oracle is used only to FIND the pairing; the estimate sees revealed cards only.
            sig = {}
            for b in corpus.iter_batches(np.arange(len(corpus)), 1024, shuffle=False):
                for i2 in range(len(b.row)):
                    r = int(b.row[i2])
                    k = (int(game[r]), int(seatc[r]))
                    if k in sig:
                        continue
                    full = Counter(local.get(int(x), "") for z in OPP_ZONES for x in b.zone_slot[i2, z * zs:(z + 1) * zs] if x > 0)
                    full.update(local.get(int(x), "") for x in b.lib_card[i2, 60:120] if x > 0)
                    sig[k] = tuple(sorted(full.items()))
            by_deck = {}
            for k, d in sig.items():
                by_deck.setdefault(d, []).append(k)
            paired = 0
            for r in list(want):
                k = (int(game[r]), int(seatc[r]))
                others = [o for o in by_deck.get(sig.get(k), []) if o != k]
                if not others:
                    continue
                prev = run[others[0]]            # everything that deck revealed over the whole other game
                merged = Counter(seen_at.get(r, Counter()))
                for n, v in prev.items():
                    merged[n] = max(merged[n], v)
                seen_at[r] = merged
                paired += 1
            print(f"crossgame: {len(by_deck)} distinct opponent decks; {paired} sampled rows got another game's evidence",
                  flush=True)
    res = {"est": [], "cons": []}
    by_turn = []
    done = 0
    for b in corpus.iter_batches(rows, 256, shuffle=False):
        for i in range(len(b.row)):
            rev_names = [local.get(int(x), "") for z in OPP_ZONES for x in b.zone_slot[i, z * zs:(z + 1) * zs] if x > 0]
            unseen = [local.get(int(x), "") for x in b.lib_card[i, 60:120] if x > 0]
            st = prior.set_of(rev_names + unseen)
            if st is None:
                continue
            names, col, C = prior.cards[st], prior.col[st], prior.C[st]
            rev = np.zeros(len(names))
            for n in rev_names:
                if n in col:
                    rev[col[n]] += 1
            now = rev
            if a.history:
                rev = np.zeros(len(names))
                for n, v in seen_at.get(int(b.row[i]), Counter()).items():
                    if n in col:
                        rev[col[n]] = v
                rev = np.maximum(rev, now)
                rev_names = [n for n, v in seen_at.get(int(b.row[i]), Counter()).items() for _ in range(v)] or rev_names
            p_est, _ = estimate(C, rev, a.alpha, a.temp, now)
            p_con = consensus(C, names, [n for n in rev_names if n not in BASICS], cards,
                              [n for n in rev_names if n in BASICS])
            p_est = (1 - a.mix) * p_est + a.mix * p_con
            truth = np.zeros(len(names))
            for n in set(unseen):
                if n in col:
                    truth[col[n]] = 1
            nb = np.array([n not in BASICS for n in names])
            k = int(truth[nb].sum())
            if k == 0:
                continue
            tr = int(turn[int(b.row[i])])
            for key, p in (("est", p_est), ("cons", p_con)):
                q = np.clip(p[nb], 1e-4, 1 - 1e-4)
                y = truth[nb]
                ll = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
                brier = float(((q - y) ** 2).mean())
                top = np.argsort(-q)[:k]
                prec = float(y[top].mean())
                res[key].append((ll, brier, prec))
                by_turn.append((key, min(tr, 12), prec))
            done += 1
        print(f"  {done} rows scored ({time.time() - t0:.0f} s)", flush=True)
    new = not a.out.exists()
    with open(a.out, "a", encoding="utf-8") as fh:
        if new:
            fh.write("time\tcorpus\tgens\talpha\ttemp\tmix\tmodel\trows\tlogloss\tbrier\tprec_at_k\n")
        for key in ("est", "cons"):
            r = np.array(res[key])
            line = (f"{time.strftime('%m-%d %H:%M')}\t{a.corpus.name}\t{a.gens}\t{a.alpha}\t{a.temp}\t{a.mix}\t{key}\t{len(r)}\t"
                    f"{r[:, 0].mean():.4f}\t{r[:, 1].mean():.4f}\t{r[:, 2].mean():.4f}")
            fh.write(line + "\n")
            fh.flush()
            print(line.replace("\t", "  "), flush=True)
    bt = {}
    for key, t, p in by_turn:
        bt.setdefault((key, t), []).append(p)
    print("precision@k by turn (estimate | consensus):")
    for t in range(0, 13):
        e, c = bt.get(("est", t)), bt.get(("cons", t))
        if e:
            print(f"  turn {t:>2}{'+' if t == 12 else ' '}  n {len(e):5d}  {np.mean(e):.3f} | {np.mean(c):.3f}")


if __name__ == "__main__":
    main()
