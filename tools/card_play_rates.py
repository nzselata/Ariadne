"""How often does a drafted card actually MAKE the deck, and how often has a deviation audited it?

Two signals the loop was throwing away, both free (no games, no variance):

  * PLAY RATE -- the builder decides, 384 times a generation, whether a drafted card is worth a deck
    slot. A first-pick card the builder discards half the time is a wasted pick, and we know it
    seconds after the draft ends; some high picks are benched most of the time while solid
    creatures are nearly always played.
  * AUDIT COUNT -- how many rollout deviations have ever asked "what if you took something else
    instead of this card". Uniform sampling left many cards NEVER audited, including every card at
    the top of the drafter's own pick order, because a small deviation budget spread over every
    pick gives a typical card a fraction of one expected deviation a generation.

Counts ACCUMULATE in a small JSON state file, because the loop deletes a generation's corpora a few
generations later and a card seen 22 times per generation needs the history to say anything.

Writes two derived tables, both keyed by CARD NAME (so they survive a universe rebuild and mean the
same thing across sets):
  play_rates.tsv  name, rate      -- consumed by train_draft_rnad --play-rates
  dev_audit.tsv   name, audited   -- consumed by the Java draft step, -Daz.devaudit

    .venv\\Scripts\\python.exe -m tools.card_play_rates --gen-dir data/az/p4/g029 --work data/az/p4
"""
from __future__ import annotations

import argparse
import itertools
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.draft_state import load_columns, load_universe            # noqa: E402


def scan(gen_dir: Path, uni) -> tuple[dict[str, list[int]], int]:
    """(drafted, played, deviated) per card name for one generation, plus the number of seats."""
    names = uni.names
    stats: dict[str, list[int]] = {}

    def bump(i: int, slot: int, by: int = 1) -> None:
        stats.setdefault(names[i], [0, 0, 0, 0])[slot] += by

    d = load_columns(gen_dir / "d")
    b = load_columns(gen_dir / "b")
    doff = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
    bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
    key_d = d["pod"].astype(np.int64) * 8 + d["seat"]
    key_b = b["pod"].astype(np.int64) * 8 + b["seat"]
    seats = 0
    for k in np.unique(key_d):
        rd = np.flatnonzero(key_d == k)
        rb = np.flatnonzero(key_b == k)
        if not len(rb):
            continue
        seats += 1
        pool = {int(d["cand_card"][doff[r] + int(d["chosen"][r])]) for r in rd}
        # The deck is the LAST build row's prefix plus the card that row chose: the builder takes 40
        # deficit decisions and the final one is not yet in its own prefix.
        last = rb[np.argmax(b["step"][rb])]
        n = int(b["deck_nnz"][last])
        deck = {int(c) for c, q in zip(b["deck_card"][boff[last]:boff[last] + n],
                                       b["deck_count"][boff[last]:boff[last] + n]) if q > 0}
        deck.add(int(b["cand_card"][bcoff[last] + int(b["chosen"][last])]))
        for i in pool:
            bump(i, 0)
            if i in deck:
                bump(i, 1)
        # SEEN IN A PACK, whether or not taken. With `drafted` this gives the drafter's REVEALED
        # preference (picked / seen) with no net inference -- the other half of the disagreement
        # signal that says which cards we are likely to be wrong about.
        for r in rd:
            k = int(d["n_cand"][r])
            for c in d["cand_card"][doff[r]:doff[r] + k]:
                bump(int(c), 3)

    # Per-card DECK ADVANTAGE, accumulated as precision-weighted moments.
    #
    # *** ONE GENERATION'S DEVIATIONS CANNOT ANSWER ANYTHING ABOUT ONE CARD. ***
    # A card audited a handful of times gives a mean with an error bar wider than any plausible
    # effect: the builder is not ignoring the signal, there is no signal yet at that n. And the
    # loop threw it away: deviations train once and the gen dir is wiped, so nothing ever pooled.
    #
    # A spell/splash deviation swaps `alt` IN and `greedy` OUT together, so its outcome advantage is
    # a CONTRAST between the two cards, not a property of either. Decomposing it as +adv to the card
    # added and -adv to the card removed is the natural attribution, and it is unbiased if the
    # partner card is uncorrelated with the deviation's value -- which sampling makes approximately
    # true. `pairs` is the number of paired games behind the estimate, so it is the precision weight.
    adv: dict[str, list[float]] = {}

    def bump_adv(i: int, x: float, w: float) -> None:
        a = adv.setdefault(names[i], [0.0, 0.0, 0.0, 0.0, 0.0])
        a[0] += w              # S0: sum of weights
        a[1] += w * x          # S1
        a[2] += w * x * x      # S2
        a[3] += w * w          # sum of w^2, for the effective sample size
        a[4] += 1              # deviations seen

    dev = gen_dir / "deviations.tsv"
    if dev.exists():
        with dev.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                kind = row.get("kind")
                if kind in ("pick", "pickwwd"):
                    bump(int(row["greedy"]), 2)
                elif kind in ("spell", "splash", "twocolour"):
                    try:
                        x = float(row["adv_outcome"])
                        w = float(row["pairs"])
                        a_i, g_i = int(row["alt"]), int(row["greedy"])
                    except (ValueError, KeyError):
                        continue
                    if w <= 0:
                        continue
                    if 0 <= a_i < len(names):
                        bump_adv(a_i, x, w)
                    if 0 <= g_i < len(names):
                        bump_adv(g_i, -x, w)

    return stats, seats, adv


FIT_EDGES = (0.0, 0.02, 0.08, 0.16, 0.26, 0.40, 1.01)
PHASE_EDGES = (0, 15, 30, 45)

PAIRS = list(itertools.combinations(range(5), 2))
PAIR_MASK = np.array([[c in pr for c in range(5)] for pr in PAIRS])        # (10, 5)
DECK_SPELLS = 23


class PoolDepth:
    """Card values and colours over one name list (a source's own card ids), and a pool's DEPTH in each colour pair:
    the sum of its 23 best spells castable in the pair (colours within it; a colourless spell in every pair; lands
    never), a slot the pool cannot fill counting `filler`, a low playable's value (the 10th percentile of the valued
    spells), and no spell counting less. The filler is what keeps a pair the pool barely holds from scoring as if its
    empty slots were free."""

    def __init__(self, names, table: dict, filler_q: float = 0.10):
        from tools.pair_drawn_value import spell_colours
        low = [n.lower() for n in names]
        col_of = spell_colours(low)
        self.names = list(names)
        self.colour = np.array([col_of.get(n, np.zeros(5, bool)) for n in low])            # (U, 5)
        self.spell = np.array([n in col_of for n in low])
        v = np.array([table.get(n, np.nan) for n in low])
        known = v[np.isfinite(v) & self.spell]
        self.filler = float(np.quantile(known, filler_q))
        # a spell valued below the filler counts AS the filler: an open slot is filled by a low playable later, so a
        # weak card never makes its pairs shallower than leaving the slot open, and taking it never argues against its
        # own colours
        self.value = np.maximum(np.where(np.isfinite(v), v, self.filler), self.filler)
        # (n_pairs, U): castable in the pair
        self.castable = np.array([self.spell & ~(self.colour & ~PAIR_MASK[j]).any(1) for j in range(len(PAIRS))])

    def strength(self, pools: np.ndarray) -> np.ndarray:
        """(n, n_pairs) depth of each pool, pools (n, L) card ids with -1 for no card."""
        ok = pools >= 0
        ids = np.where(ok, pools, 0)
        vals = np.where(ok, self.value[ids], -np.inf)
        out = np.empty((len(pools), len(PAIRS)))
        for j in range(len(PAIRS)):
            top = -np.sort(-np.where(ok & self.castable[j][ids], vals, -np.inf), axis=1)[:, :DECK_SPELLS]
            s = np.where(np.isfinite(top), top, self.filler).sum(1)
            out[:, j] = s + self.filler * max(0, DECK_SPELLS - top.shape[1])
        return out

    def best_pair(self, pools: np.ndarray) -> np.ndarray:
        """(n,) the deepest pair of each pool (ties to the lower pair index)."""
        return self.strength(pools).argmax(1)


def deck_pairs(gen_dir: Path, uni) -> dict[int, int]:
    """Seat key (pod * 8 + seat) -> the PAIRS index of its built deck's two main colours (pair_drawn_value.main_colours,
    the one rule for a deck's pair), -1 when the deck has fewer than two colours."""
    from tools.pair_drawn_value import COLS, main_colours, spell_colours
    from collections import Counter
    b = load_columns(gen_dir / "b")
    boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
    bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
    kb = b["pod"].astype(np.int64) * 8 + b["seat"]
    low = [n.lower() for n in uni.names]
    colour_of = spell_colours(low)
    step = b["step"].astype(np.int64)
    out = {}
    for k in np.unique(kb):
        rb = np.flatnonzero(kb == k)
        last = rb[np.argmax(step[rb])]
        s0, nnz = boff[last], int(b["deck_nnz"][last])
        deck = Counter({low[int(c)]: int(q) for c, q in zip(b["deck_card"][s0:s0 + nnz], b["deck_count"][s0:s0 + nnz])
                        if q > 0})
        deck[low[int(b["cand_card"][bcoff[last] + int(b["chosen"][last])])]] += 1
        m = main_colours(deck, colour_of)
        out[int(k)] = PAIRS.index(tuple(COLS.index(c) for c in m)) if m else -1
    return out


def fit_depth_theta(S: np.ndarray, y: np.ndarray, ridge: float = 1.0, iters: int = 100) -> float:
    """theta maximising sum log softmax(theta * S)[y] (a conditional logit with depth its one feature), by Newton steps;
    the small ridge keeps a perfectly separated pick finite."""
    th = 0.0
    idx = np.arange(len(y))
    for _ in range(iters):
        u = th * S
        u -= u.max(1, keepdims=True)
        p = np.exp(u)
        p /= p.sum(1, keepdims=True)
        m = (p * S).sum(1)
        g = (S[idx, y] - m).sum() - ridge * th
        h = (p * (S - m[:, None]) ** 2).sum() + ridge
        step = g / h
        th += step
        if abs(step) < 1e-10 * max(1.0, abs(th)):
            break
    return float(th)


def scan_depth(gen_dir: Path, uni, depth: PoolDepth, pair_of: dict[int, int]) -> tuple[np.ndarray, int]:
    """Per pick index j, the theta of P(the deck's pair = P | the pool after pick j) = softmax(theta_j * depth_P) over
    one generation's seats whose deck has a pair, and the number of those seats. The pool after pick j holds the card
    taken at j, so the input reads theta at the candidate's own pick index on the pool with the candidate added. A forced
    pick (no draft row) is no card, as the drafter's counts hold no spell for it."""
    d = load_columns(gen_dir / "d")
    off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    n_picks = 3 * int(d["picks_per_pack"][0])
    pick = d["pick_index"].astype(np.int64)
    key = d["pod"].astype(np.int64) * 8 + d["seat"].astype(np.int64)
    seats, si = np.unique(key, return_inverse=True)
    D = np.full((len(seats), n_picks), -1, dtype=np.int64)
    D[si, pick] = d["cand_card"].astype(np.int64)[off[:-1] + d["chosen"].astype(np.int64)]
    y = np.array([pair_of.get(int(k), -1) for k in seats])
    ok = y >= 0
    D, y = D[ok], y[ok]
    theta = np.zeros(n_picks)
    for j in range(n_picks):
        S = depth.strength(np.where(np.arange(n_picks)[None, :] <= j, D, -1))
        theta[j] = fit_depth_theta(S, y)
    return theta, int(ok.sum())


def write_play_depth(path: Path, depth: PoolDepth, theta: np.ndarray) -> None:
    """play_depth.tsv, the play input's depth model whole (DraftPlayRate reads it): the filler, theta per pick index, and
    every spell's value and colour mask (bit b = WUBRG[b]). Written with the values and colours it was fitted with, so the
    Java side scores depth exactly as the fit did; a card absent from it is not a spell and never counts toward depth."""
    lines = ["kind\tkey\tvalue\tmask", f"filler\t\t{float(depth.filler)!r}\t"]
    lines += [f"theta\t{j}\t{float(t)!r}\t" for j, t in enumerate(theta)]
    for i in np.flatnonzero(depth.spell):
        mask = int(sum(1 << b for b in range(5) if depth.colour[i, b]))
        lines.append(f"card\t{depth.names[i]}\t{float(depth.value[i])!r}\t{mask}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


COST_FIELD = re.compile(r"^(\{[^}]*\})+$")


def card_colours(names) -> np.ndarray:
    """(n_cards, 5) WUBRG indicator from each card's mana cost in data/catalog.json.

    Generic and {X} are stripped first, so {2}{W}{W} is mono-white and {X}{R} is mono-red. A card
    the catalog does not carry reads as colourless, which is the conservative default: colourless
    is its own category below rather than "fits everything".

    *** A CARD WITH NO MANA COST HAS NO COLOUR, AND THE GUARD IS THAT FIELD 0 IS A COST. ***
    `segment` is pipe-delimited cost|type|text|P-T, but a card with no cost carries NO cost field
    and no leading pipe: a basic land's entire segment is `Basic Land - Plains`, so `split("|")[0]`
    returned the TYPE line and the B of "Basic" made every basic land BLACK. Nonbasic lands were
    fine (`Land | ...` has a pipe and no WUBRG in field 0), so this was the five basics exactly.
    Field 0 is now accepted only if it is a run of {...} tokens.

    *** THIS WAS NOT ONLY A REPORTING BUG -- IT WAS IN THE BUILD LOSS. ***
    `train_draft_rnad` passes `card_colours(U.names)` as `build_col`, over the FULL builder axis
    (basics included, because the build head's policy axis includes them), and
    `factored_build.build_cond_value` computes `have = counts @ col`. A 40-card deck is ~16 basics,
    so every deck read as ~16 black sources plus its real spells: black was the top "colour" of a
    WU deck, and the conditional wwd discount -- the term whose whole job is to stop off-colour
    cards -- was scored against a phantom colour. Callers that had noticed the symptom worked
    around it by excluding the five basics by name (`pool_concentration`, `splash_pips`); the
    training path had no such guard. Pool metrics were never affected: packs contain no basics.
    """
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
    seg = {c["name"]: c.get("segment", "") for c in cat if isinstance(c, dict) and c.get("name")}
    out = np.zeros((len(names), 5), dtype=bool)
    for i, nm in enumerate(names):
        field = seg.get(nm, "").split("|")[0].strip()
        if not COST_FIELD.match(field):
            continue                            # no mana cost: a land, or absent from the catalog
        cost = re.sub(r"\{(\d+|X)\}", "", field)
        for j, ch in enumerate("WUBRG"):
            out[i, j] = ch in cost
    return out


def pool_before_pick(cols, per_card: np.ndarray) -> np.ndarray:
    """(n_rows, k): the sum of `per_card` (n_cards, k) over a seat's picks BEFORE each row's pick.

    *** VECTORISED: this is an EXCLUSIVE GROUPED CUMSUM, not a loop. *** Rows are grouped by seat and ordered by
    pick, so each row sees exactly the pool the seat held when it made that pick, never the card it is choosing.
    """
    n = len(np.asarray(cols["pod"]).ravel())
    k = per_card.shape[1]
    if n == 0:
        return np.zeros((0, k), dtype=np.float64)
    off = np.concatenate([[0], np.cumsum(np.asarray(cols["n_cand"]).astype(np.int64))])
    pod = np.asarray(cols["pod"]).ravel().astype(np.int64)
    seat = np.asarray(cols["seat"]).ravel().astype(np.int64)
    pick = np.asarray(cols["pick_index"]).ravel().astype(np.int64)
    cand = np.asarray(cols["cand_card"])
    chosen = np.asarray(cols["chosen"]).astype(np.int64)
    key = pod * 8 + seat
    took = cand[off[:n] + chosen]                    # the card this row chose
    c = per_card[took].astype(np.float64)            # (n, k)
    order = np.lexsort((pick, key))                  # by seat, then pick order
    cs = np.cumsum(c[order], axis=0)
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    gid = np.zeros(n, dtype=np.int64)
    gid[starts[1:]] = 1
    gid = np.cumsum(gid)                             # group index per row
    base = np.vstack([np.zeros((1, k)), cs[starts[1:] - 1]])[gid]
    excl = cs - c[order] - base                      # the pool BEFORE this pick
    out = np.empty_like(excl)
    out[order] = excl                                # back to corpus row order
    return out


def pool_colour_share(cols, colours: np.ndarray) -> np.ndarray:
    """(n_rows, 5): the share of a seat's POOL SO FAR that contains each colour, at each pick.

    *** THIS IS THE STOCK A SEAT ACTUALLY ACQUIRED, WHICH IS WHY IT TRACKS A COLOUR DRYING UP. ***
    Nothing here declares a seat "in white". If white stops coming, the pool stops accumulating it
    and the share falls on its own -- there is no commitment to unwind, and no ratchet that keeps
    paying for a colour the packs have stopped supplying. Colourless picks are excluded from the
    denominator so a pile of artifacts does not dilute every colour toward zero.
    """
    c = colours.astype(np.float64)
    s = pool_before_pick(cols, np.hstack([c, c.any(axis=1, keepdims=True).astype(np.float64)]))
    if len(s) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return (s[:, :5] / np.maximum(s[:, 5], 1.0)[:, None]).astype(np.float32)


def scan_conditional(gen_dir: Path, uni, colours: np.ndarray, pair_of: dict[int, int]):
    """P(a taken card makes the deck), split by COLOUR FIT at pick time and by how late the pick is.

    *** MARGINAL PLAY RATE IS MOSTLY A COLOUR STATISTIC, NOT A CARD STATISTIC. *** On-colour cards
    are played far more often than off-colour ones, a gap that is FLAT across card quality. So a
    drafter trained on marginal play rate learns "stay on colour", which is exactly the
    on-colour-marginal-over-off-colour-bomb
    mistake -- the term gets stronger at the thing we want it to stop doing.

    Split by pick index it separates the two cases the marginal blends. A card in a colour the seat
    has NOTHING in is often played at early picks and almost never at late ones: early the pick
    defines the colours, late it is a dead card. That swing is the whole "is this a bomb I move
    into, or a marginal I cannot cast" question, and it is measurable rather than assumed.

    Returns (lift, onplay, n) where lift is the (fit bin x phase) play-rate grid, onplay is each
    card's play rate GIVEN its colours lie in its deck's pair (pair_of: deck_pairs) -- its playability with colour
    screened off, which is what separates a card that always makes the deck in its colours from one that never does --
    and n is the row count. Conditioned on the deck's FINAL pair, not on the pool's colours at pick time: the play input
    multiplies it by the chance the card's colours are in that pair, so the two halves must split on the same event.
    """
    d = load_columns(gen_dir / "d")
    b = load_columns(gen_dir / "b")
    doff = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    boff = np.concatenate([[0], np.cumsum(b["deck_nnz"].astype(np.int64))])
    bcoff = np.concatenate([[0], np.cumsum(b["n_cand"].astype(np.int64))])
    kd = d["pod"].astype(np.int64) * 8 + d["seat"]
    kb = b["pod"].astype(np.int64) * 8 + b["seat"]
    share = pool_colour_share(d, colours)
    nfit, nph = len(FIT_EDGES) - 1, len(PHASE_EDGES) - 1
    grid_w = np.zeros((nfit, nph))
    grid_n = np.zeros((nfit, nph))
    on_w: dict[str, list[float]] = {}
    rows = 0
    for k in np.unique(kd):
        rd = np.flatnonzero(kd == k)
        rb = np.flatnonzero(kb == k)
        if not len(rb):
            continue
        last = rb[np.argmax(b["step"][rb])]
        nnz = int(b["deck_nnz"][last])
        deck = {int(c) for c, q in zip(b["deck_card"][boff[last]:boff[last] + nnz],
                                       b["deck_count"][boff[last]:boff[last] + nnz]) if q > 0}
        deck.add(int(b["cand_card"][bcoff[last] + int(b["chosen"][last])]))
        for r in rd:
            ci = int(d["cand_card"][doff[r] + int(d["chosen"][r])])
            cc = colours[ci]
            played = float(ci in deck)
            rows += 1
            if not cc.any():
                # Colourless: no fit question, so EVERY row is an "on colour" row for it. Skipping
                # these left every artifact with no rate at all -- Ornithopter and Platinum Angel
                # scored 0, i.e. the term was silent on exactly the cards whose whole argument is
                # that they go in any deck.
                e = on_w.setdefault(uni.names[ci], [0.0, 0.0])
                e[0] += 1
                e[1] += played
                continue
            fit = float(share[r][cc].min())          # a gold card needs BOTH colours, so: min
            fi = int(np.searchsorted(FIT_EDGES, fit, side="right")) - 1
            pi = int(np.searchsorted(PHASE_EDGES, int(d["pick_index"][r]), side="right")) - 1
            fi = min(max(fi, 0), nfit - 1)
            pi = min(max(pi, 0), nph - 1)
            grid_w[fi, pi] += played
            grid_n[fi, pi] += 1
            pr = pair_of.get(int(k), -1)
            if pr >= 0 and not (cc & ~PAIR_MASK[pr]).any():
                e = on_w.setdefault(uni.names[ci], [0.0, 0.0])
                e[0] += 1
                e[1] += played
    return grid_w, grid_n, on_w, rows


def scan_draft_position(gen_dir: Path, uni) -> tuple[dict, dict]:
    """How late each card goes in our pods, from one generation's draft corpus: (ata, alsa), name -> [n, sum].
      ATA   the pick within its pack (1..picks per pack) at which a copy is taken;
      ALSA  per seat and pack round, the last pick within the pack at which that seat saw the card, averaged per card
            (17lands' "last seen at", one seat's view; no copy tracking needed).
    *** THE BASELINE AN OPEN SIGNAL IS READ AGAINST. *** A card still in a pack well past its usual pick says the seats
    upstream are not taking its colour; with these in the card vector the drafter can see "later than usual" across a
    pack and what it has passed. Measured in our own pods, so it is how OUR drafters treat the card."""
    d = load_columns(gen_dir / "d")
    off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    ppp = np.maximum(d["picks_per_pack"].astype(np.int64), 1)
    pick = d["pick_index"].astype(np.int64)
    within, rnd = pick % ppp + 1, pick // ppp
    ata: dict[str, list[float]] = {}
    last: dict[tuple, int] = {}
    for r in range(len(pick)):
        cands = d["cand_card"][off[r]:off[r + 1]]
        c = int(cands[int(d["chosen"][r])])
        e = ata.setdefault(uni.names[c], [0.0, 0.0])
        e[0] += 1
        e[1] += float(within[r])
        key = (int(d["pod"][r]), int(d["seat"][r]), int(rnd[r]))
        for ci in set(int(x) for x in cands):
            k = key + (ci,)
            if within[r] > last.get(k, 0):
                last[k] = int(within[r])
    alsa: dict[str, list[float]] = {}
    for k, w in last.items():
        e = alsa.setdefault(uni.names[k[3]], [0.0, 0.0])
        e[0] += 1
        e[1] += w
    return ata, alsa


def write_draft_position(work: Path, state: dict) -> None:
    """card_draft_position.tsv (card, ata, alsa, their effective counts), each shrunk toward its mean over cards by 8
    picks of prior, and its PINNED centring and scale (card_draft_position.tsv.scale: "ata_mean ata_sd alsa_mean
    alsa_sd"), fixed the first time it is written: the card matrix's two columns are (value - mean) / sd, and a scale
    recomputed each generation would rescale the input under the nets' weights on it."""
    ata, alsa = state["ata"], state.get("alsa", {})
    def est(tab):
        tot = sum(v[0] for v in tab.values())
        glob = sum(v[1] for v in tab.values()) / max(tot, 1e-9)
        return {nm: (v[1] + 8.0 * glob) / (v[0] + 8.0) for nm, v in tab.items()}, glob
    ea, ga = est(ata)
    el, gl = est(alsa)
    if "pos_scale" not in state:
        va, vl = np.array(list(ea.values())), np.array(list(el.values()))
        state["pos_scale"] = [float(va.mean()), float(max(va.std(), 1e-6)), float(vl.mean()), float(max(vl.std(), 1e-6))]
    with open(work / "card_draft_position.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("card\tata\talsa\tata_n\talsa_n\n")
        for nm in sorted(set(ea) | set(el)):
            f.write(f"{nm}\t{ea.get(nm, ga):.4f}\t{el.get(nm, gl):.4f}\t{ata.get(nm, [0])[0]:.1f}\t"
                    f"{alsa.get(nm, [0])[0]:.1f}\n")
    (work / "card_draft_position.tsv.scale").write_text("\t".join(repr(x) for x in state["pos_scale"]),
                                                        encoding="utf-8")


def gen_dirs(work: Path):
    """Every directory holding ONE generation's corpora, single-set or per-set.

    A multi-set generation writes g047/M10/, g047/M11/, ... because cand_card indexes into that
    SET's universe and the corpora cannot be merged. A single-set generation still writes g047/
    directly. Both shapes are folded, and `tag_of` keys them distinctly so a set is never folded
    twice or skipped.
    """
    out = []
    for gd in sorted(work.glob("g[0-9][0-9][0-9]")):
        if (gd / "d").exists() or list(gd.glob("s*/draw_log.tsv")):
            out.append(gd)
        for sub in sorted(gd.iterdir()) if gd.is_dir() else []:
            # *** A DRAFT-STEP SHARD (s0, s1, ...) IS NOT A GENERATION DIR. *** Its d/ holds one subfolder per set,
            # already fanned out into gNNN/<SET>/, not corpus columns; set_of() cannot name its set and falls back
            # to the set being folded, so reading it as a corpus crashed the whole step and every table this tool
            # writes (wwd, play rates, the conditional surface) silently stopped updating.
            if re.fullmatch(r"s\d+", sub.name):
                continue
            if sub.is_dir() and ((sub / "d").exists() or list(sub.glob("s*/draw_log.tsv"))):
                out.append(sub)
    return out


def tag_of(work: Path, gdir: Path) -> str:
    return "/".join(gdir.relative_to(work).parts)


def set_of(gdir: Path, default: str) -> str:
    """Which SET this generation dir holds, so a fold never reads it with another set's universe.

    *** THE FOLDS ARE SET-SPECIFIC AND gen_dirs() IS NOT. *** A multi-set generation writes
    g000/M10, g000/M11, ... and this module is invoked once per set with that set's universe. Without
    this check the win-when-drawn and conditional folds walked EVERY subdir with whichever universe
    was loaded, and M15's card indices ran off M10's smaller name table (IndexError). Most folds
    died, only the last set landed in play_rates.tsv, and the outcome step then refused the table
    outright. Caught on the first live generation.
    """
    f = gdir / "d" / "format.json"
    if f.exists():
        try:
            return json.loads(f.read_text())["set"]
        except Exception:
            pass
    return gdir.name if gdir.name.upper().startswith("M") and gdir.name[1:].isdigit() else default


def shrink_wwd(wwd_state: dict, rarity: dict[str, str], se_scale: float, calib_n: float):
    """Every card's win-when-drawn, shrunk toward a prior by how precisely it is measured.

    *** NO FLOOR. *** A card used to enter wwd.tsv only once its DECAYED support passed a threshold, and
    a card below it was simply absent: its residual became 0 ("the features are right") and the
    drafter's and builder's wwd terms saw nothing. Decayed support levels off at a few generations'
    draws, so a mythic drawn a few dozen times a generation hovered AT the threshold and flickered in
    and out, and a benched card with a well-measured negative fell out and was forgotten. Shrinkage
    replaces the cliff: a card moves smoothly from its prior toward its own measurement as evidence
    arrives.

    *** THE PRIOR IS PER RARITY, BECAUSE RARITY IS DESIGN. *** Commons are built to a narrow power band
    and rares and mythics to swing, so each rarity gets its own mean and spread tau (empirical Bayes,
    method of moments on the cards with n_eff >= calib_n: tau^2 = observed variance minus mean sampling
    variance). A card keeps n / (n + se_scale^2 / tau^2) of its distance from its prior mean.

    *** A THIN CARD'S PRIOR MEAN COMES FROM THE OTHER THIN CARDS, NOT FROM THE WELL-MEASURED ONES. ***
    A card stays thin because the drafter and builder do not play it, mostly because it is bad, so the
    well-measured cards of a rarity are the PLAYED ones and their mean flatters exactly the cards the
    prior matters for. Thin cards (n_eff < calib_n) of the higher rarities (rare, mythic) and of the
    lower ones (common, uncommon) are each pooled, and a thin card is shrunk toward the precision-
    weighted mean of the OTHER thin cards in its pool (leave-one-out, so a card does not pull its own
    prior), with its own rarity's tau. Too few others to estimate that mean: the rarity prior.

    n is the effective sample size of the DECAYED mean (v[0]^2 / v[3]), not the raw count, so old
    evidence that has decayed away is not counted as precision the current mean does not have.

    Returns (shrunk, raw, n_eff, prior) where prior maps a group -> (mean, tau, half, n_cards).
    """
    raw: dict[str, float] = {}
    neff: dict[str, float] = {}
    for nm, v in wwd_state.items():
        if v[0] <= 0:
            continue
        raw[nm] = v[1] / v[0]
        sw2 = v[3] if len(v) > 3 and v[3] > 0 else v[0]
        neff[nm] = v[0] * v[0] / sw2
    se2 = se_scale * se_scale

    def fit(names):
        cal = [n for n in names if neff[n] >= calib_n]
        if len(cal) < 20:
            return None
        x = np.array([raw[n] for n in cal])
        noise = float(np.mean([se2 / neff[n] for n in cal]))
        tau2 = max(float(x.var()) - noise, 0.005 ** 2)       # a floor, so no group is shrunk to a point
        return float(x.mean()), tau2 ** 0.5, len(cal)

    glob = fit(list(raw))
    if glob is None:
        return dict(raw), raw, neff, {}
    groups: dict[str, list[str]] = {}
    for n in raw:
        groups.setdefault(rarity.get(n, "?"), []).append(n)
    prior = {r: fit(names) or glob for r, names in groups.items()}
    pool_of = lambda r: "rare+mythic (thin)" if r in ("rare", "mythic") else "common+uncommon (thin)"
    thin: dict[str, list[str]] = {}
    for n in raw:
        if neff[n] < calib_n:
            thin.setdefault(pool_of(rarity.get(n, "?")), []).append(n)
    out_prior = {r: (m, tau, se2 / (tau * tau), k) for r, (m, tau, k) in prior.items()}
    shrunk = {}
    for n in raw:
        r = rarity.get(n, "?")
        m, tau, _ = prior[r]
        if neff[n] < calib_n:
            others = [o for o in thin[pool_of(r)] if o != n]
            if len(others) >= 3:
                w = np.array([1.0 / (tau * tau + se2 / neff[o]) for o in others])
                m = float((w * np.array([raw[o] for o in others])).sum() / w.sum())
        shrunk[n] = m + (raw[n] - m) * neff[n] / (neff[n] + se2 / (tau * tau))
    for g, names in thin.items():
        w = np.array([1.0 / (se2 / neff[o]) for o in names])
        out_prior[g] = (float((w * np.array([raw[o] for o in names])).sum() / w.sum()), float("nan"), float("nan"), len(names))
    return shrunk, raw, neff, out_prior


DECK_LINE = re.compile(r"^(\d+)\s+(.+?)\s*$")


def deck_names(gen_dir: Path) -> dict[str, set[str]]:
    """Deck id as the draw log writes it (pod<P>s<S>) -> the card names in that seat's MAINDECK.

    From the -Daz.dumpdir decklists (`N Name` lines; `#` lines are the rest of the pool). A drawn card
    comes from the library, so the seat's own maindeck is the complete set of names a draw can be.
    """
    out: dict[str, set[str]] = {}
    for f in sorted(gen_dir.glob("**/dump/pod*_seat*.deck.txt")):
        m = re.match(r"pod(\d+)_seat(\d+)", f.name)
        key = f"pod{m.group(1)}s{m.group(2)}" if m else None
        if key is None or key in out:
            continue
        out[key] = {mm.group(2) for ln in f.read_text(encoding="utf-8", errors="replace").splitlines()
                    if (mm := DECK_LINE.match(ln))}
    return out


def drawn_names(drawn: str, deck: set[str]) -> tuple[set[str], list[str]]:
    """The distinct cards in a draw-log `drawn` field, resolved against the seat's own maindeck.

    *** A CARD NAME CAN CONTAIN A COMMA, AND THE OLD FIELD IS COMMA-JOINED. *** Splitting on "," alone
    cut "Krenko, Mob Boss" into "Krenko" and " Mob Boss": every planeswalker and comma-named legend
    earned its win-when-drawn under fragments that match no card in the deck. Guessing which fragments
    belong together (a leading space, "is this a card in the pool?") is a guess about the string; the
    seat's decklist is the answer, because every drawn card is one of its names. So consecutive
    fragments are joined by LONGEST MATCH against the deck, and anything that matches no deck card is
    returned, not credited. A `|`-joined field (no card name contains `|`) is split directly and still
    checked against the deck.

    Returns (names, unresolved fragments).
    """
    if "|" in drawn:
        parts = [p for p in drawn.split("|") if p]
        return {p for p in parts if p in deck}, [p for p in parts if p not in deck]
    toks = drawn.split(",")
    names: set[str] = set()
    bad: list[str] = []
    i = 0
    while i < len(toks):
        for j in range(min(len(toks), i + 4), i, -1):
            cand = ",".join(toks[i:j])
            if cand in deck:
                names.add(cand)
                i = j
                break
        else:
            if toks[i]:
                bad.append(toks[i])
            i += 1
    return names, bad


def wwd_rows(rows, decks: dict[str, set[str]]) -> tuple[dict[str, list[float]], int, list[str]]:
    """Win-when-drawn from draw-log rows (deck, won, drawn): per card [games drawn, summed delta], delta = won minus
    the deck's leave-one-out win rate over the rows given -- so a caller that bins rows (by matchup) gets each deck's
    baseline within its bin. Also returns the rows with no decklist and the unresolved name fragments."""
    deck_n: dict[str, int] = {}
    deck_w: dict[str, int] = {}
    for deck, won, _ in rows:
        deck_n[deck] = deck_n.get(deck, 0) + 1
        deck_w[deck] = deck_w.get(deck, 0) + won
    wwd: dict[str, list[float]] = {}
    no_deck = 0
    unresolved: list[str] = []
    for deck, won, drawn in rows:
        n = deck_n.get(deck, 0)
        if n < 2:
            continue        # a deck with one game IS its own baseline: delta is identically 0
        # Leave-one-out, or every row is pulled toward its own outcome.
        base = (deck_w[deck] - won) / (n - 1)
        delta = won - base
        if deck not in decks:
            no_deck += 1
            continue        # no decklist, so no way to know which names this field holds
        names, bad = drawn_names(drawn, decks[deck])
        unresolved.extend(bad)
        for nm in names:
            e = wwd.setdefault(nm, [0.0, 0.0])
            e[0] += 1
            e[1] += delta
    return wwd, no_deck, unresolved


GIH_TURN = 12


def gih_rows(rows, decks: dict[str, set[str]]) -> tuple[dict[str, list[float]], int, list[str]]:
    """Games-in-hand win rate from draw-log rows (deck, won, drawn): per card [games drawn, summed (won - 1/2)].
    *** ABSOLUTE, NOT WITHIN THE DECK. *** wwd_rows subtracts the deck's own win rate, so a card in a deck that wins
    more is credited nothing for it; this keeps it, so a card of a strong archetype reads higher (17lands' GIH beside
    its IIH). The 1/2 is self-play's mean result, so the value is centred where wwd is."""
    out: dict[str, list[float]] = {}
    no_deck = 0
    unresolved: list[str] = []
    for deck, won, drawn in rows:
        if deck not in decks:
            no_deck += 1
            continue
        names, bad = drawn_names(drawn, decks[deck])
        unresolved.extend(bad)
        for nm in names:
            e = out.setdefault(nm, [0.0, 0.0])
            e[0] += 1
            e[1] += won - 0.5
    return out, no_deck, unresolved


def scan_gih(gen_dir: Path, turn: int = GIH_TURN) -> dict[str, list[float]]:
    """GIH for one generation (gih_rows) over the cards each seat drew BY GAME TURN `turn` (the draw log's
    "name@turn|..." field, opening hand at 0). *** A FIXED TURN, NOT EVER DRAWN. *** Longer games draw more cards, and
    for a fast deck a long game is mostly a lost one, so "ever drawn" credits a fast deck's cards with its losses; a
    turn cut-off asks only what drawing the card early did. Reads the generation's chunk draw logs (s*/draw_log.tsv)
    or a kept copy's own draw_log.tsv, with its decks from the same dir (deck_names)."""
    logs = sorted(gen_dir.glob("s*/draw_log.tsv")) or ([gen_dir / "draw_log.tsv"] if (gen_dir / "draw_log.tsv").exists()
                                                      else [])
    if not logs:
        return {}
    decks = deck_names(gen_dir)
    rows = []
    for draw_log in logs:
        with draw_log.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                try:
                    won = int(row["won"])
                except (ValueError, KeyError):
                    continue
                kept = []
                for x in (row.get("drawn_t") or "").split("|"):
                    nm, _, t = x.rpartition("@")
                    if nm and t.lstrip("-").isdigit() and int(t) <= turn:
                        kept.append(nm)
                rows.append((row.get("deck", "?"), won, "|".join(kept) + "|"))
    out, no_deck, unresolved = gih_rows(rows, decks)
    print(f"{gen_dir.name}: GIH by game turn {turn} from {len(rows)} seat-games; {no_deck} rows had no decklist; "
          f"{len(unresolved)} fragments matched no card in their own deck", flush=True)
    return out


def scan_wwd(gen_dir: Path, column: str = "drawn") -> dict[str, list[float]]:
    """Win-when-drawn for one generation, from every draw log it produced. column="cast": the same estimator over the
    cards each seat CAST (the log's "name@turn|..." field) -- win-when-cast.

    Separate from scan() because the PILOT step writes its log AFTER the generation has already
    been folded -- the loop calls card_play_rates between the draft and pilot steps so the play
    rates include the current generation. Folded on its own schedule, it is picked up one
    generation later instead of never."""
    wwd: dict[str, list[float]] = {}
    # *** THE DRAFT STEP'S BASE GAMES ONLY. ***
    # The pilot step is a rollout run: its games exist to serve gameplay deviations, and mixing that
    # population in adds noise to a statistic whose whole value is being low-variance. The draft
    # step's base games are the clean sample -- already enough for hundreds of drawn games per card.
    # Replays are excluded at the source (DraftRollout records base only).
    draw_logs = [p for p in sorted(gen_dir.glob("s*/draw_log.tsv")) if p.exists()]
    if draw_logs:
        decks = deck_names(gen_dir)
        no_deck = 0
        unresolved: list[str] = []
        rows = []
        for draw_log in draw_logs:
            with draw_log.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    try:
                        won = int(row["won"])
                    except (ValueError, KeyError):
                        continue
                    if column == "cast":
                        # "name@turn|..." -> "name|..." (a "|"-joined field, which drawn_names splits directly)
                        field = "|".join(x.rsplit("@", 1)[0] for x in (row.get("cast") or "").split("|") if x) + "|"
                    else:
                        field = row.get(column, "")
                    rows.append((row.get("deck", "?"), won, field))
        wwd, no_deck, unresolved = wwd_rows(rows, decks)
        print(f"{gen_dir.name}: drawn cards resolved against {len(decks)} decklists; {no_deck} draw rows had "
              f"no decklist (skipped); {len(unresolved)} fragments matched no card in their own deck"
              + (f" e.g. {sorted(set(unresolved))[:5]}" if unresolved else ""), flush=True)
    return wwd



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", type=Path, action="append", default=None,
                    help="a generation directory (gNNN) to fold in; repeatable")
    ap.add_argument("--work", type=Path, required=True, help="the phase-4 work dir: holds the state "
                                                             "file and the two output tables")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--set", dest="set_code", default="M10")
    ap.add_argument("--prior-strength", type=float, default=25.0,
                    help="shrinkage toward the global play rate, in pseudo-draftings. A card drafted "
                         "20 times a generation needs it: the raw rate of a 3-sighting rare is noise")
    ap.add_argument("--floor", type=float, default=0.05,
                    help="lowest play rate written. The trainer takes a log of this, so a hard 0 "
                         "would be an infinite penalty on a card the builder happened never to run")
    ap.add_argument("--decay", type=float, default=0.9,
                    help="geometric decay applied to the drafted/played counts before each new "
                         "generation is folded in, so the rate is RECENT history. 0.9 is a ~6.6 "
                         "generation half-life. 1.0 = lifetime, "
                         "which lets a fixed engine defect keep condemning a card forever")
    ap.add_argument("--cond-decay", type=float, default=0.8,
                    help="per-GENERATION decay on the conditional play tables' sums (play_oncolour.tsv, play_lift.tsv: "
                         "the drafter's play input), so they follow the current builder; 1.0 = the run's whole history")
    ap.add_argument("--wwd-decay", type=float, default=0.8,
                    help="per-GENERATION decay on the running win-when-drawn sums. Card values move as the pilot "
                         "changes, but one generation's per-card estimate is mostly sampling noise, so this averages "
                         "a few generations (0.8 is a ~3 generation half-life) rather than following the last one")
    ap.add_argument("--adv-decay", type=float, default=0.95,
                    help="decay on the running DECK ADVANTAGE moments. Slower than --decay because "
                         "the advantage starts from far less evidence: effective sample size "
                         "saturates at (deviations per generation) / (1 - this)")
    ap.add_argument("--wwd-min-games", type=int, default=200,
                    help="effective drawn games a card needs to CALIBRATE the per-rarity wwd prior (its mean "
                         "and spread). Not a floor: every drawn card is written, shrunk by its precision")
    ap.add_argument("--wwd-se-scale", type=float, default=0.5,
                    help="c in SE = c/sqrt(n) for one drawn game's (won - deck baseline); the same noise "
                         "scale build_card_residual's --se-scale uses")
    ap.add_argument("--rarity", type=Path, default=ROOT / "data" / "card_rarity.tsv",
                    help="card -> rarity, for the per-rarity wwd prior")
    # --slope-smooth / --wwd-slope-default / --wwd-max-slope are GONE (2026-09-18). They were the
    # knobs on a regression of the deviation advantages against wwd, used to scale wwd before
    # writing it. wwd is now written verbatim; the deviations are support only. Nothing passes
    # these (phase4_loop sends --work/--gen-dir/--set), so removing them breaks no caller.
    ap.add_argument("--prefer-w", type=float, default=2.0,
                    help="how much P(take | seen) raises a card's deviation priority. NOT raw "
                         "appearances, which mostly measure rarity: a rare the drafter takes "
                         "whenever it sees it is a confident systematic preference, and that is "
                         "where being wrong is expensive")
    ap.add_argument("--disagree-w", type=float, default=3.0,
                    help="how much |drafter's revealed preference - builder's play rate| raises "
                         "priority. A card taken early and benched means one of the two nets is "
                         "wrong, and a deviation is what settles which")
    ap.add_argument("--forget-boost", type=float, default=4.0,
                    help="posterior sd multiplier for a forgotten card, so Thompson sampling draws "
                         "it preferentially. Inflates UNCERTAINTY, never the mean: we are claiming "
                         "ignorance about the card, not that it is good")
    ap.add_argument("--forget-boost-gens", type=int, default=8,
                    help="generations the boost lasts; it decrements as generations fold in")
    ap.add_argument("--forget", default=None,
                    help="comma-separated card names whose accumulated play rate and deck advantage "
                         "are DISCARDED (not decayed): use when the evidence was gathered under a "
                         "defect, so the card the statistics describe no longer exists")
    ap.add_argument("--forget-x", action="store_true",
                    help="--forget every card with {X} in its mana cost. They all resolved for X=0 "
                         "until 2026-09-17, so every play rate and advantage for them measures a "
                         "blank")
    ap.add_argument("--adv-only", action="store_true",
                    help="fold ONLY the deck-advantage moments from the given generations, for "
                         "backfilling generations whose play/audit counts are already counted")
    ap.add_argument("--top", type=int, default=0, help="also print the N most- and least-played")
    a = ap.parse_args()

    uni = load_universe(a.universe, a.matrix)[a.set_code]
    state_path = a.work / "draft_card_stats.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"gens": [], "cards": {}}

    state.setdefault("adv", {})
    state.setdefault("adv_gens", [])
    folded = False

    # *** EVIDENCE GATHERED UNDER A BUG IS NOT EVIDENCE, AND MUST NOT BE DECAYED -- IT MUST GO. ***
    # Every X spell resolved for X=0 until 2026-09-17: Consume Spirit dealt no damage, Mind Spring
    # drew no cards, Protean Hydra entered as a 0/0 and died. So their play rates and their
    # deck-advantage posteriors measure blanks, and the loop would otherwise spend many generations
    # decaying the memory of a card that no longer exists.
    # Forgetting them restores the PRIOR: the play rate shrinks to the global mean, so the drafter
    # stops being penalised for taking them, and the advantage posterior returns to N(0, tau^2) --
    # maximum uncertainty, which is exactly what Thompson sampling tries first. That IS the forced
    # exploration, with no special case in the sampler.
    forget = set()
    if a.forget:
        forget |= {n.strip().lower() for n in a.forget.split(",") if n.strip()}
    if a.forget_x:
        for row in json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8")):
            cost = row.get("segment", "").split("|")[0]
            if "{X}" in cost:
                forget.add(row["name"].lower())
    if forget:
        hit = []
        for nm in list(state["cards"]):
            if nm.lower() in forget:
                hit.append(nm)
                old = state["cards"][nm]
                state["cards"][nm] = [0, 0, old[2]] + old[3:]        # keep AUDIT and SEEN
                state["adv"].pop(nm, None)
        # *** FORGETTING RESTORES NEUTRALITY, WHICH IS NOT THE SAME AS FORCING A TRIAL. ***
        # tau is small and the measurements barely move the posterior, so EVERY card sits at
        # roughly N(0, tau^2) and Thompson sampling is near-uniform over the set. A forgotten card
        # would therefore be tried at the average rate, not preferentially. So mark it for an
        # explicit optimism bonus: its posterior sd is inflated for the next --forget-boost-gens
        # generations, which makes Thompson draw it more often without touching its MEAN -- we are
        # claiming ignorance about the card, not that it is good.
        boost = state.setdefault("boost", {})
        for nm in hit:
            boost[nm] = a.forget_boost_gens
        print(f"forgot {len(hit)} card(s) -- play rate back to the global mean, advantage back to "
              f"the prior, posterior sd x{a.forget_boost} for {a.forget_boost_gens} generations: "
              f"{', '.join(sorted(hit))}", flush=True)
    for g in (a.gen_dir or []):
        # *** KEYED ON THE GENERATION, NOT THE LEAF. *** The per-set layout is gNNN/<SET>/, whose leaf is the SET
        # name alone: keyed on that, every generation after the first read as "already folded" and each set's play
        # rates and deviation advantages froze at their first generation. tag_of (gNNN/<SET>) is what the
        # win-when-drawn and conditional folds already use.
        try:
            tag = tag_of(a.work.resolve(), g.resolve())
        except ValueError:
            tag = g.resolve().name
        if tag in state["gens"] and not (a.adv_only and tag not in state["adv_gens"]):
            print(f"{tag}: already folded in, skipping", flush=True)
            continue
        if a.adv_only:
            # Backfill the advantage table from a generation whose play/audit counts are ALREADY
            # folded in: those must not be counted twice, only the moments are new.
            if not (g / "deviations.tsv").exists():
                print(f"{tag}: no deviations.tsv, skipping", flush=True)
                continue
            _, _, adv_b = scan(g, uni)
            for nm, mom in adv_b.items():
                cur = state["adv"].setdefault(nm, [0.0, 0.0, 0.0, 0.0, 0.0])
                for j in range(5):
                    cur[j] += mom[j]
            state["adv_gens"].append(tag)
            folded = True
            print(f"{tag}: advantage backfilled ({sum(m[4] for m in adv_b.values()):.0f} card-sides)",
                  flush=True)
            continue
        if not (g / "b").is_dir() or not (g / "d").is_dir():
            print(f"{tag}: no corpus on disk, skipping", flush=True)
            continue
        s, seats, adv = scan(g, uni)
        # *** THE PLAY RATE IS RECENT HISTORY, NOT LIFETIME. ***
        # A rate averaged over the whole run answers "did the builder play this card", when the
        # question the drafter needs answered is "does the builder play it NOW". The builder is
        # TRAINED EVERY GENERATION, so a lifetime rate is a mixture over builders that no longer
        # exist, and the drafter would keep paying for their opinions. The same applies to an engine
        # defect that gets fixed: a card that could not be cast has a play rate that records the bug
        # rather than the card.
        # Counts decay geometrically, so a generation's evidence is worth `decay^age`: the half-life
        # is several generations, and a card drafted a few dozen times a generation settles at an
        # effective few hundred observations, which the shrinkage prior is sized for.
        # AUDIT counts do NOT decay: "has this card ever been audited" is a coverage fact, not a
        # statement about the current builder.
        # *** ONCE PER GENERATION, NOT ONCE PER SET. *** The loop runs this tool once per set, and every run
        # decays EVERY card, so decaying on each fold applied the rate six times a generation and the stated
        # half-lives were a fraction of what the flags say. The first set of a generation decays; the rest add.
        gen_id = tag.split("/")[0]
        decayed = state.setdefault("decayed_gens", [])
        if gen_id not in decayed:
            decayed.append(gen_id)
            for v in state["cards"].values():
                v[0] *= a.decay
                v[1] *= a.decay
                if len(v) > 3:
                    v[3] *= a.decay          # seen decays with drafted
            # The advantage decays too -- a card's worth changes as both nets change -- but SLOWER, since
            # its effective sample size saturates at (per-generation n) / (1 - decay) and it starts from
            # far less evidence than the play rate does.
            for v in state.setdefault("adv", {}).values():
                for j in range(5):
                    v[j] *= a.adv_decay
            # *** v[2] IS CUMULATIVE AND DOES NOT DECAY -- IT IS A COVERAGE FACT. ***
            # v[0]/v[1] decay because a card's VALUE drifts as the nets change. Its estimate's
            # PRECISION does not: having observed a card thousands of times is permanent, and must not be
            # forgotten because the builder stopped playing it. Using the decayed count for shrinkage
            # created a LIMIT CYCLE on bad cards -- negative residual -> avoided -> support decays ->
            # shrinkage rises -> residual -> 0 -> the features rehabilitate it -> picked again. Same
            # argument the AUDIT counts above already make.
            # v[3] is the SUM OF SQUARED WEIGHTS, so v[0]^2 / v[3] is the effective sample size of the
            # decayed mean v[1]/v[0]. Decay scales v[0] by d and v[3] by d^2, which leaves that n_eff
            # UNCHANGED: a card that stops being drawn keeps the precision it had, in both directions.
            # That is what stops a measured card, good or bad, drifting back to "unknown" merely
            # because the builder stopped playing it.
            for v in state.setdefault("wwd", {}).values():
                while len(v) < 3:
                    v.append(v[0])            # seed cumulative from the count we already have
                while len(v) < 4:
                    v.append(v[0])            # unknown weights: n_eff = v[0], the conservative end
                v[0] *= a.wwd_decay
                v[1] *= a.wwd_decay
                v[3] *= a.wwd_decay * a.wwd_decay
            # The ON-COLOUR counts decay with the play rates they refine. Left cumulative, a card's
            # on-colour rate stayed anchored to the builder and the colour structure of the run's first
            # generations: a card benched on colour back when decks ran three colours kept being taught
            # to the drafter as unplayable long after the current builder played it every time.
            for v in state.setdefault("oncolour", {}).values():
                v[0] *= a.decay
                v[1] *= a.decay
        for nm, rec in s.items():
            cur = state["cards"].setdefault(nm, [0, 0, 0, 0])
            while len(cur) < 4:
                cur.append(0)
            for j in range(min(len(rec), 4)):
                cur[j] += rec[j]
        for nm, mom in adv.items():
            cur = state["adv"].setdefault(nm, [0.0, 0.0, 0.0, 0.0, 0.0])
            for j in range(5):
                cur[j] += mom[j]
        state["gens"].append(tag)
        state["adv_gens"].append(tag)
        folded = True
        # The boost is spent per GENERATION folded in, not per invocation, so a diagnostic re-run
        # does not burn it.
        for nm, left in list(state.get("boost", {}).items()):
            if left > 0:
                state["boost"][nm] = left - 1
        print(f"{tag}: {seats} seats, {sum(v[0] for v in s.values()):,} pool cards, "
              f"{sum(v[1] for v in s.values()):,} played, {sum(v[2] for v in s.values())} audited",
              flush=True)

    # WIN WHEN DRAWN, folded on ITS OWN schedule over every generation dir that has a draw log.
    # The pilot's log lands after that generation was folded, so tying it to `gens` would drop half
    # the games silently -- the pilot's half.
    state.setdefault("wwd_gens", [])
    for gdir in gen_dirs(a.work):
        tag = tag_of(a.work, gdir)
        if set_of(gdir, a.set_code) != a.set_code:
            continue                      # another set's dir; its own invocation folds it
        if tag in state["wwd_gens"]:
            continue
        e = scan_wwd(gdir)
        if not e:
            continue
        for nm, v in e.items():
            cur = state.setdefault("wwd", {}).setdefault(nm, [0.0, 0.0, 0.0, 0.0])
            while len(cur) < 3:
                cur.append(0.0)
            while len(cur) < 4:
                cur.append(cur[0])            # unknown weights: n_eff = v[0], the conservative end
            cur[3] += v[0]                # each new sighting enters at weight 1, so w^2 = 1
            cur[0] += v[0]
            cur[1] += v[1]
            cur[2] += v[0]                # cumulative sightings, never decayed
        state["wwd_gens"].append(tag)
        print(f"{tag}: win-when-drawn folded ({sum(v[0] for v in e.values()):,.0f} card-sightings, "
              f"{len(e)} cards)", flush=True)

    # THE CONDITIONAL play surface, folded on the same schedule as the play rates themselves (it is
    # a draft-step statistic: pool at pick time vs final deck, both already on disk).
    colours = card_colours(uni.names)
    state.setdefault("cond_gens", [])
    nfit, nph = len(FIT_EDGES) - 1, len(PHASE_EDGES) - 1
    gw = np.array(state.get("cond_w", np.zeros((nfit, nph)).tolist()), dtype=float)
    gn = np.array(state.get("cond_n", np.zeros((nfit, nph)).tolist()), dtype=float)
    # the on-colour rate's event is the deck's final pair (scan_conditional); sums kept under an earlier definition
    # describe another event and are dropped rather than decayed into it
    # (pair_gens: the generations folded into the on-colour rate and the depth model, which a definition change
    # restarts; the fit-grid keeps cond_gens)
    if state.get("oncolour_def") != "deck_pair":
        state["oncolour"] = {}
        state["pair_gens"] = []
        state["depth_theta"] = []
        state["oncolour_def"] = "deck_pair"
    state.setdefault("pair_gens", [])
    vt = a.work / ("wwd_build.tsv" if (a.work / "wwd_build.tsv").exists() else "wwd.tsv")
    depth = None
    if vt.exists():
        table = {}
        for ln in vt.read_text(encoding="utf-8").splitlines():
            f = ln.split("\t")
            try:
                table[f[0].lower()] = float(f[1])
            except (ValueError, IndexError):
                pass
        depth = PoolDepth(list(uni.names), table)
    for gdir in gen_dirs(a.work):
        tag = tag_of(a.work, gdir)
        if set_of(gdir, a.set_code) != a.set_code:
            continue                      # another set's dir; its own invocation folds it
        if not (gdir / "d").exists() or not (gdir / "b").exists():
            continue
        need_grid, need_pair = tag not in state["cond_gens"], tag not in state["pair_gens"]
        if not (need_grid or need_pair):
            continue
        pair_of = deck_pairs(gdir, uni)
        w_g, n_g, on_g, nrows = scan_conditional(gdir, uni, colours, pair_of)
        if not nrows:
            continue
        # *** DECAYED, SO THE TABLES DESCRIBE TODAY'S BUILDER. *** "Made the deck" is the builder's decision; summed
        # undecayed, the tables kept describing builders the run has since replaced (a colour the builder used to cut
        # stayed "unplayable" long after it stopped cutting it).
        if need_grid:
            gw = gw * a.cond_decay + w_g
            gn = gn * a.cond_decay + n_g
            state["cond_gens"].append(tag)
            print(f"{tag}: conditional play folded ({int(n_g.sum()):,} coloured picks)", flush=True)
        if need_pair:
            onc = state.setdefault("oncolour", {})
            for v in onc.values():
                v[0] *= a.cond_decay
                v[1] *= a.cond_decay
            for nm, v in on_g.items():
                cur = onc.setdefault(nm, [0.0, 0.0])
                cur[0] += v[0]
                cur[1] += v[1]
            if depth is not None:
                th, n_seats = scan_depth(gdir, uni, depth, pair_of)
                state["depth_theta"] = (state.get("depth_theta", []) + [[tag, th.tolist(), n_seats]])[-12:]
                print(f"{tag}: depth model fitted on {n_seats} seats ({vt.name}): theta at picks 1/8/15/22/29/36 "
                      + " ".join(f"{th[j]:.1f}" for j in (0, 7, 14, 21, 28, 35) if j < len(th)), flush=True)
            state["pair_gens"].append(tag)
            print(f"{tag}: on-colour play folded ({sum(int(v[0]) for v in on_g.values()):,} on-pair picks)", flush=True)
    state["cond_w"], state["cond_n"] = gw.tolist(), gn.tolist()
    # THE PLAY INPUT'S DEPTH MODEL (DraftPlayRate): theta per pick, each generation's fit decayed as the play sums are,
    # with the card values and colours of today's table
    if depth is not None and state.get("depth_theta"):
        fits = state["depth_theta"]
        wts = np.array([a.cond_decay ** (len(fits) - 1 - i) for i in range(len(fits))])
        L = min(len(f[1]) for f in fits)
        theta = (wts[:, None] * np.array([f[1][:L] for f in fits])).sum(0) / wts.sum()
        write_play_depth(a.work / "play_depth.tsv", depth, theta)
        print(f"  play depth: {len(fits)} generation fit(s), filler {depth.filler:.4f}, theta at picks 1/8/15/22/29/36 "
              + " ".join(f"{theta[j]:.1f}" for j in (0, 7, 14, 21, 28, 35) if j < L), flush=True)
    # HOW LATE EACH CARD GOES (ATA, ALSA), folded on the same schedule and decayed the same way: the drafters move.
    state.setdefault("pos_gens", [])
    for gdir in gen_dirs(a.work):
        tag = tag_of(a.work, gdir)
        if set_of(gdir, a.set_code) != a.set_code:
            continue
        if tag in state["pos_gens"] or not (gdir / "d").exists():
            continue
        g_ata, g_alsa = scan_draft_position(gdir, uni)
        if not g_ata:
            continue
        for key, new in (("ata", g_ata), ("alsa", g_alsa)):
            cur = state.setdefault(key, {})
            for v in cur.values():
                v[0] *= a.cond_decay
                v[1] *= a.cond_decay
            for nm, v in new.items():
                e = cur.setdefault(nm, [0.0, 0.0])
                e[0] += v[0]
                e[1] += v[1]
        state["pos_gens"].append(tag)
        print(f"{tag}: draft position folded ({int(sum(v[0] for v in g_ata.values())):,} picks)", flush=True)
    if state.get("ata"):
        write_draft_position(a.work, state)
    if gn.sum() > 0:
        # The grid, shrunk toward the global rate where a cell is thin so a 3-row corner cannot
        # become a hard 0 or 1 that silences or shouts about a whole region of the draft.
        glob = gw.sum() / gn.sum()
        rate = (gw + 20.0 * glob) / (gn + 20.0)
        (a.work / "play_lift.tsv").write_text("\n".join(
            f"{FIT_EDGES[i]:.4f}\t{PHASE_EDGES[j]}\t{rate[i, j]:.6f}\t{int(gn[i, j])}"
            for i in range(nfit) for j in range(nph)), encoding="utf-8")
        onc = state.get("oncolour", {})
        # *** SHRINK, DO NOT THRESHOLD. *** A hard cut excluded the cards this signal exists to
        # move: Baneslayer Angel had 12 on-colour picks against a cut of 15 and scored 0 -- the best
        # card in the set, silent because it is rare. That is the same shape as the drafter's
        # rare-card blind spot. Every card that was ever taken on-colour gets an estimate, pulled
        # toward the global rate in proportion to how little evidence it has.
        on_glob = (sum(v[1] for v in onc.values()) / max(sum(v[0] for v in onc.values()), 1)) if onc else 0.0
        (a.work / "play_oncolour.tsv").write_text("\n".join(
            f"{nm}\t{(v[1] + 8.0 * on_glob) / (v[0] + 8.0):.6f}\t{int(v[0])}"
            for nm, v in sorted(onc.items())), encoding="utf-8")
        print(f"  conditional play: {int(gn.sum()):,} picks; fit {FIT_EDGES[0]:.2f}->"
              f"{FIT_EDGES[-2]:.2f} at picks 0-14 {100 * rate[0, 0]:.0f}%->{100 * rate[-1, 0]:.0f}%, "
              f"at 30-44 {100 * rate[0, 2]:.0f}%->{100 * rate[-1, 2]:.0f}%; "
              f"{sum(1 for v in state.get('oncolour', {}).values() if v[0] >= 15)} cards with an "
              f"on-colour rate", flush=True)

    cards = state["cards"]
    tot_d = sum(v[0] for v in cards.values())
    tot_p = sum(v[1] for v in cards.values())
    gmean = (tot_p / tot_d) if tot_d else 0.5
    m = a.prior_strength
    rates = {nm: max(a.floor, (v[1] + m * gmean) / (v[0] + m)) for nm, v in cards.items()}

    (a.work / "play_rates.tsv").write_text(
        "\n".join(f"{nm}\t{r:.6f}" for nm, r in sorted(rates.items())), encoding="utf-8")
    (a.work / "dev_audit.tsv").write_text(
        "\n".join(f"{nm}\t{v[2]}" for nm, v in sorted(cards.items())), encoding="utf-8")
    # NOTE: state is written AGAIN at the end -- the deck-advantage section below puts the smoothed
    # wwd slope into it, and writing only here silently dropped it (the EMA had no history and the
    # scale factor kept jumping, which is the exact thing the smoothing exists to stop).
    state_path.write_text(json.dumps(state), encoding="utf-8")

    # ---- DECK ADVANTAGE: the running per-card estimate, and whether it has resolved anything yet ----
    # A weighted mean's precision is set by the EFFECTIVE sample size S0^2 / sum(w^2), not by the
    # number of deviations: one 28-pair deviation is worth several 6-pair ones. Reporting how many
    # cards clear |z| > 2 each generation is the answer to "when does this become useful" -- it is a
    # curve to watch, not a threshold to assume.
    # *** THE PER-CARD VARIANCE IS NOT USABLE AT THESE SAMPLE SIZES -- USE A POOLED ONE. ***
    # The first run of this reported a huge |z| for a card off TWO deviations: two observations
    # that happen to land close together have a sample variance near zero and therefore an absurd
    # z. It claimed dozens of cards resolved when none were. A deviation's
    # outcome advantage has roughly the same spread whatever card it is about, so estimate that
    # spread ONCE across every card and divide by each card's effective sample size.
    all_moments = [v for v in state.get("adv", {}).values() if v[0] > 0]
    tot0 = sum(v[0] for v in all_moments)
    tot1 = sum(v[1] for v in all_moments)
    tot2 = sum(v[2] for v in all_moments)
    pooled_var = max(tot2 / tot0 - (tot1 / tot0) ** 2, 1e-6) if tot0 > 0 else 1.0
    adv_rows = []
    for nm, (s0, s1, s2, sw2, n) in state.get("adv", {}).items():
        if s0 <= 0 or n < 2 or sw2 <= 0:
            continue
        mean = s1 / s0
        n_eff = (s0 * s0) / sw2
        se = (pooled_var / n_eff) ** 0.5
        adv_rows.append((nm, n, n_eff, mean, se, (mean / se) if se > 0 else 0.0))
    adv_rows.sort(key=lambda r: -abs(r[5]))
    (a.work / "card_advantage.tsv").write_text(
        "\n".join(["card\tdeviations\tn_eff\tadv\tse\tz"] +
                  [f"{nm}\t{int(n)}\t{ne:.1f}\t{m:.4f}\t{se:.4f}\t{z:+.2f}"
                   for nm, n, ne, m, se, z in sorted(adv_rows)]), encoding="utf-8")
    resolved = [r for r in adv_rows if abs(r[5]) > 2]
    med_se = (sorted(r[4] for r in adv_rows)[len(adv_rows) // 2]) if adv_rows else float("nan")
    # Only when a generation was actually folded in: this file is the CURVE of how fast the
    # estimate sharpens, and a diagnostic re-run that adds no data must not add a point to it.
    hist = a.work / "advantage_history.tsv"
    if folded:
        if not hist.exists():
            hist.write_text("gens\tcards\tdeviations\tmedian_se\tresolved_z2\n", encoding="utf-8")
        with hist.open("a", encoding="utf-8") as fh:
            fh.write(f"{len(state['adv_gens'])}\t{len(adv_rows)}\t{int(sum(r[1] for r in adv_rows))}"
                     f"\t{med_se:.4f}\t{len(resolved)}\n")
    print(f"\nDECK ADVANTAGE: {len(adv_rows)} cards, {int(sum(r[1] for r in adv_rows))} deviations "
          f"pooled, per-deviation sd {pooled_var ** 0.5:.3f}, median SE {med_se:.3f}, "
          f"{len(resolved)} cards resolved at |z|>2"
          f"\n  -> {a.work / 'card_advantage.tsv'}  (history: {hist.name})", flush=True)
    for nm, n, ne, m, se, z in adv_rows[:6]:
        print(f"    {nm[:26]:<26} adv {m:+.3f} +- {se:.3f}  (z {z:+.1f}, {int(n)} deviations, "
              f"n_eff {ne:.0f})")

    # ---- what the SPELL deviation should try next: cards that win but are not being played ----
    #
    # *** THE SPELL DEVIATION ONLY EVER TESTED THE MARGINAL SWAP. *** DraftRollout picked inJ as the
    # benched spell with the HIGHEST share and outJ as the played spell with the LOWEST, so the only
    # cards ever tried were the ones the net already almost played. A card the net rates far below
    # the cut could never be discovered however good it was -- the audit could re-check the builder's
    # borderline calls but never overturn a confident mistake.
    #
    # The weight is an upper confidence bound on the card's deck advantage, scaled by how often the
    # builder refuses it: try what might win AND is not being played. While nothing is resolved the
    # UCB is dominated by kappa*SE, so this explores uncertain, rarely-played cards; as the estimate
    # sharpens, adv takes over and it exploits. The shrinkage is what makes that transition
    # automatic rather than a generation someone has to pick.
    if adv_rows:
        m = np.array([r[3] for r in adv_rows])
        se_a = np.array([r[4] for r in adv_rows])
        tau2 = max(float(m.var() - (se_a ** 2).mean()), 1e-6)    # empirical-Bayes between-card var
        # *** NO EXTERNAL PRIOR: A POSTERIOR AND THOMPSON SAMPLING. ***
        # An earlier version shrank toward FORGE'S rank, which put Act of Treason and Earthquake at
        # the top of the try-next list. That prior is mis-specified for us: Forge's order encodes
        # ABSOLUTE card quality, while what we need is quality CONDITIONAL ON OUR PILOT -- and those
        # cards are good precisely because of lines (slamming the door in a race, breaking a stall
        # with a sweeper) our pilot cannot execute. The prior would have spent the exploration budget
        # on cards whose value we cannot realise.
        #
        # So: conjugate normal-normal, prior N(0, tau^2) -- zero is the honest null for a CONTRAST --
        # and a likelihood whose variance is the pooled per-deviation variance over the card's
        # effective sample size. Java then draws one sample per candidate and takes the argmax
        # (Thompson sampling), which needs no exploration constant and no (1 - play rate) factor:
        # the candidates are the cards benched in THAT deck, so "is not being played" is already true
        # of every one of them by construction, and multiplying by it again just biased the draw
        # toward globally-rare cards.
        #
        # Note what the numbers say: tau is smaller than the SE of a card with several deviations.
        # The spread of true card values is SMALLER than our measurement noise, so these
        # draws are near-uniform today. That is the honest state -- we cannot yet tell cards apart --
        # and the posterior tightens on its own as evidence arrives.
        # *** WIN-WHEN-DRAWN IS THE PRIOR MEAN; DEVIATIONS ARE THE LIKELIHOOD. ***
        # The two per-card signals fail in opposite ways: deviations are unbiased and bounded below
        # usefulness (their SE floor is above the between-card spread tau), win-when-drawn has
        # orders of magnitude more data per card and is biased instead.
        #
        # *** THERE IS NO SLOPE FIT. WWD IS USED AT FACE VALUE. ***
        # Writing wwd.tsv as `slope * wwd`, with slope regressed from the DEVIATION advantages on
        # wwd, inverts the data: wwd carries orders of magnitude more samples
        # per card, and the deviation side is mostly noise, so the fit is a noisy scalar gate on the only per-card
        # signal that has enough data to mean anything. It also degrades to OFF rather than to
        # neutral -- the fit needs >= 20 deviation rows, deviations fall to a handful per set once
        # decks converge, so it never runs and every row of wwd.tsv is exactly 0 while a large
        # draw-log history sits behind them. Both consumers -- the drafter's dwwd term and the
        # builder's wwd term -- are then multiplied by zero.
        #
        # DEVIATIONS ARE FOR SUPPORT, AND ONLY SUPPORT. Their job is to manufacture sightings for
        # cards the builder benches (a benched card is never drawn, so it never earns a wwd, so
        # nothing pulls it up -- see the wwd_support note below). They are not a calibration source
        # and must never again be made a multiplier on wwd.
        wwd_state = state.get("wwd", {})
        rarity = {}
        if a.rarity.exists():
            for line in a.rarity.read_text(encoding="utf-8").splitlines()[1:]:
                f = line.split("\t")
                if len(f) >= 2:
                    rarity[f[0].strip()] = f[1].strip()
        wwd, wwd_raw, wwd_neff, wwd_prior = shrink_wwd(wwd_state, rarity, a.wwd_se_scale, a.wwd_min_games)
        # *** TWO TABLES, BECAUSE THE RESIDUAL MUST NOT SEE THE SHRUNK ONE. *** build_card_residual
        # shrinks the RESIDUAL itself, toward the feature prediction. Fed a shrunk wwd, a thin card's
        # value would already sit at its rarity's MEAN, and its residual would come out as (mean -
        # prediction): a number about the rarity, not the card. So it reads the raw means (it finds
        # wwd_raw.tsv beside wwd.tsv), and the consumers that use wwd directly get the shrunk values.
        (a.work / "wwd_raw.tsv").write_text(
            "\n".join(f"{nm}\t{v:.6f}" for nm, v in sorted(wwd_raw.items())), encoding="utf-8")
        (a.work / "wwd_neff.tsv").write_text(
            "\n".join(f"{nm}\t{v:.1f}" for nm, v in sorted(wwd_neff.items())), encoding="utf-8")
        for r, (m, tau, half, k) in sorted(wwd_prior.items()):
            if tau != tau:                      # a thin pool: only a mean, each card keeps its rarity's tau
                print(f"  wwd prior [{r}]: mean {m:+.4f} over {k} cards with n_eff < {a.wwd_min_games}; "
                      f"each shrinks toward the others' mean with its own rarity's tau", flush=True)
                continue
            print(f"  wwd prior [{r}]: mean {m:+.4f}, tau {tau:.4f} from {k} cards with n_eff >= "
                  f"{a.wwd_min_games}; a card keeps half its distance from the mean at n_eff {half:.0f}",
                  flush=True)
        stats = {}
        for nm, n, ne, mm, se, _z in adv_rows:
            mu0 = wwd.get(nm, 0.0)
            prec = 1.0 / tau2 + (1.0 / (se * se) if se > 0 else 0.0)
            post_m = (mu0 / tau2 + (mm / (se * se) if se > 0 else 0.0)) / prec
            stats[nm] = (post_m, (1.0 / prec) ** 0.5)
        # The table the BUILDER and the DRAFTER train against: win-when-drawn, SHRUNK by precision and
        # otherwise unscaled. How much it matters is the caller's to set via the term weights
        # (--wwd-weight, --dwwd-weight) and the ramp -- one knob, in one place, that a human chose. Not a
        # scalar refitted every generation from noise.
        (a.work / "wwd.tsv").write_text(
            "\n".join(f"{nm}\t{v:.6f}" for nm, v in sorted(wwd.items())), encoding="utf-8")
        # *** WHERE THE DEVIATION BUDGET IS WORTH SPENDING: cards WWD has no sample on. ***
        # WWD is a WITHIN-SUPPORT estimator -- a card the builder benches is never drawn, so it never
        # earns a WWD, so nothing ever pulls it up, so it stays benched: some cards have NO wwd row at
        # all and others sit near zero play, while staples have hundreds of drawn-game sightings.
        # Deviations are the only mechanism in the loop that manufactures support, and spread over
        # every card they resolve nothing (a sample or two each, SE floor above tau). Concentrated
        # on the few low-play cards they get enough each for the per-card SE to fall under tau.
        # Every count, NOT just those clearing --wwd-min-games: a card absent here has zero support,
        # which is the maximum-priority case and must not be confused with "filtered out".
        (a.work / "wwd_support.tsv").write_text(
            "\n".join(f"{nm}\t{int(v[0])}" for nm, v in sorted(wwd_state.items())), encoding="utf-8")
        # CUMULATIVE sightings alongside. build_card_residual shrinks against this, so a card
        # that has been well measured STAYS well measured even if the builder stops playing it.
        (a.work / "wwd_support_cum.tsv").write_text(
            "\n".join(f"{nm}\t{int(v[2] if len(v) > 2 else v[0])}"
                      for nm, v in sorted(wwd_state.items())), encoding="utf-8")
        if wwd:
            # Report the TABLE THAT WAS WRITTEN, not a fit statistic. The bug this replaces was
            # invisible precisely because the inputs (wwd_support.tsv) looked healthy while the
            # output was all zeros -- so print the output's own spread and extremes.
            vs = np.array(sorted(wwd.values()))
            nz = int((np.abs(vs) > 1e-9).sum())
            lo = sorted(wwd.items(), key=lambda kv: kv[1])[:3]
            hi = sorted(wwd.items(), key=lambda kv: -kv[1])[:3]
            rv = np.array([v for n, v in wwd_raw.items() if wwd_neff[n] >= a.wwd_min_games])
            print(f"  win-when-drawn: {len(wwd)} cards written, SHRUNK by precision (no floor, no slope fit); "
                  f"{nz} nonzero, sd {vs.std():.4f} (raw sd over n_eff >= {a.wwd_min_games}: "
                  f"{rv.std() if rv.size else float('nan'):.4f}), range {vs.min():+.4f}..{vs.max():+.4f}",
                  flush=True)
            print("    worst: " + ", ".join(f"{n} {v:+.4f}" for n, v in lo)
                  + "  |  best: " + ", ".join(f"{n} {v:+.4f}" for n, v in hi), flush=True)
            if nz == 0:
                print("    *** EVERY wwd IS ZERO -- the per-card signal is DEAD, not weak. ***", flush=True)
        for nm in cards:                     # never audited: the prior itself
            stats.setdefault(nm, (0.0, tau2 ** 0.5))
        # *** THE BUDGET IS TOO SMALL TO SPEND UNIFORMLY. ***
        # A few hundred deviations a generation over a whole set is a sample or two per card, and
        # with the decay n_eff saturates low -- an SE floor above the true between-card spread tau.
        # Spread evenly, the per-card estimate can NEVER become reliable. So spend it where the
        # expected value of information is highest, which is uncertainty x exposure x disagreement:
        #
        #   EXPOSURE      a card in most decks costs more when we are wrong about it than one in
        #                 few; a staple common is drafted far more often than a rare.
        #   DISAGREEMENT  the drafter takes it early and the builder benches it (or the reverse).
        #                 One of the two nets is wrong and a deviation settles which -- e.g. a card
        #                 high in the pick order that is often benched. No external
        #                 prior needed -- both halves come from our own corpus, and the drafter's
        #                 revealed preference is picked/seen, needing no net inference.
        #
        # Implemented by inflating the posterior SD, so it rides the existing Thompson sampler in
        # Java and needs no change there. Optimism in the face of uncertainty, aimed.
        seen_tot = {nm: (v[3] if len(v) > 3 else 0) for nm, v in cards.items()}
        max_seen = max(seen_tot.values()) if seen_tot else 1
        pick_rate = {nm: (cards[nm][0] / seen_tot[nm]) if seen_tot.get(nm) else 0.0 for nm in cards}
        pr_vals = sorted(v for v in pick_rate.values() if v > 0)

        def pct(v):
            """Where this pick rate sits among the cards actually seen -- the drafter's preference."""
            if not pr_vals or v <= 0:
                return 0.0
            return float(np.searchsorted(pr_vals, v) / len(pr_vals))

        # *** NEUTRAL UNTIL `seen` HAS ACTUALLY BEEN COLLECTED. *** It was added later, so every
        # card in an existing state file has 0 -- and then pick_rate is 0 for everything, the
        # percentile is 0, and `disagree` silently collapses to the PLAY RATE. The budget would be
        # aimed by a quantity that means nothing, and it would look like it was working.
        # *** THE PREFERENCE IS P(take | seen), NOT HOW OFTEN THE CARD APPEARS. ***
        # Raw `seen` is mostly a measure of RARITY: a common is seen far more often than a rare but
        # taken at a lower rate, while the rare is taken whenever it is offered. Weighting by
        # appearances ranks the common far above the rare, when the rare is
        # the one the drafter reaches for whenever it is offered -- a confident, systematic
        # preference, which is exactly where being wrong is expensive and a deviation is
        # informative. P(take | seen) is scale-free and says so directly.
        prio = {}
        have_seen = max_seen > 0
        for nm in cards:
            if not have_seen or not seen_tot.get(nm):
                prio[nm] = 1.0
                continue
            want = pick_rate.get(nm, 0.0)                      # P(take | seen)
            disagree = abs(pct(want) - rates.get(nm, gmean))   # drafter wants it, builder benches it
            prio[nm] = (1.0 + a.prefer_w * want) * (1.0 + a.disagree_w * disagree)
        if not have_seen:
            print("  deviation priority NEUTRAL: `seen` counts not collected yet (they start with "
                  "the next generation folded in)", flush=True)

        # Cards whose history was discarded as invalid: inflate the SD so Thompson tries them.
        boosted = state.get("boost", {})
        for nm, left in list(boosted.items()):
            if left > 0 and nm in stats:
                mu, sd = stats[nm]
                stats[nm] = (mu, sd * a.forget_boost)
        # Then the EVI priority, on every card.
        for nm in list(stats):
            mu, sd = stats[nm]
            stats[nm] = (mu, sd * prio.get(nm, 1.0))
        if boosted:
            print(f"  exploration boost x{a.forget_boost} on {sum(1 for v in boosted.values() if v > 0)}"
                  f" card(s), generations left: "
                  + ", ".join(f"{n}:{v}" for n, v in sorted(boosted.items()) if v > 0), flush=True)
        (a.work / "dev_spell_stats.tsv").write_text(
            "\n".join(f"{nm}\t{mu:.6f}\t{sd:.6f}" for nm, (mu, sd) in sorted(stats.items())),
            encoding="utf-8")
        best = sorted(stats.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:6]
        print(f"  tau {tau2 ** 0.5:.3f} (between-card sd of true advantage) vs median measurement "
              f"SE {med_se:.3f} -- draws are near-uniform until SE falls below tau"
              f"\n  -> {a.work / 'dev_spell_stats.tsv'}; highest posterior mean+sd: "
              + ", ".join(f"{nm} {mu:+.3f}+-{sd:.3f}" for nm, (mu, sd) in best), flush=True)

    state_path.write_text(json.dumps(state), encoding="utf-8")   # wwd counts + the gens folded in

    never = sum(1 for v in cards.values() if v[2] == 0)
    print(f"{len(cards)} cards over {len(state['gens'])} generations; global play rate {gmean:.3f}; "
          f"{never} never audited by a deviation\n  -> {a.work / 'play_rates.tsv'}\n"
          f"  -> {a.work / 'dev_audit.tsv'}", flush=True)
    if a.top:
        order = sorted(cards, key=lambda nm: -rates[nm])
        for title, sel in (("MOST played", order[:a.top]), ("LEAST played", order[::-1][:a.top])):
            print(f"\n{title}")
            for nm in sel:
                v = cards[nm]
                print(f"  {nm[:30]:<30}{v[0]:>6.0f} drafted{v[1]:>6.0f} played  rate {rates[nm]:.3f}"
                      f"  audited {v[2]}")


if __name__ == "__main__":
    main()
