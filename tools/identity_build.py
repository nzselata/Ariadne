"""Given an identity's card values, which 60 is its build, and which variants does a value sample propose?

An IDENTITY is a colour structure (the colours its spells may use) plus a cluster of decks within it
(tools/identities.py). Its card values come from tools/card_values.py: v(identity, card) for every spell and every
land-count step "<land#k>" (the worth of a deck's k-th land, against a spell), and the identity's two MANA RATES (below).
All are on one scale: a pair's terms compare them directly. A land has no value of its own: which lands a deck plays is
the mana solver's choice, never a card decision.

THE DECODE (one function, two uses: the BUILD decodes the posterior means, each VARIANT one joint posterior draw):
  1. Spells: the castable spells (coloured pips within the structure) by value, in playsets (four copies, the last one
     partial). The SHAPE TEMPLATE (tools/cold_start_priors.py) fades in through the mana value buckets: each bucket's
     count is lam * the template's + (1 - lam) * what pure value order puts there, lam being how much of the chosen
     cards' value is still prior (their posterior variance over their prior variance, among the chosen cards). The
     template decides how many cards of each cost while nothing is known, never which cards.
  2. Ties in value (every card nobody has measured sits at the same prior mean) break by the FEATURE PRIOR, then name:
     that prior orders what is tried first and never excludes a card.
  3. Land count: given (tools/land_count: from the shuffles the identity's games were dealt; the build moves at most
     one land a round from its last count, starting at the template's, and never without evidence; a variant at most
     one land from its build's).
  4. Adding a colour (variants only): when the best spell needing exactly one colour outside the structure draws a value
     above the lowest playset in the variant, it replaces that playset and the variant plays the wider structure. Its
     games decide; a structure is adopted as an identity of its own only when the means say so (identities.py).
  5. Mana: the teacher's hull for the actual spells and land count (forge.azbridge.ManaSim --hull-batch: the bases on
     the upper edge of the convex hull of life paid against mana spent). Each vertex is scored by the identity's MANA
     RATES, v(MANA_SPENT) * mana spent + v(MANA_LIFE) * life paid, both per sampled game: every vertex is the best base
     at some exchange rate of life for mana, so choosing one IS choosing that rate. The rates are learned from pairs
     whose decks share their spells and land count and differ only in the vertex (d_mana), never from land-for-land
     swaps. Ties (nothing measured) go to the first vertex, the most mana.

A build is a function of the values: identities carry no build of their own, so a build never lags its evidence.

    library use: plan_identity(...), solve_mana(...), write_deck(...)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import mana_solver as ms  # noqa: E402
from tools.cold_start_priors import bucket, colours_of, is_land  # noqa: E402

COLOURS = "WUBRG"
COPIES = 4
DECK = 60


def land_key(k: int) -> str:
    """The value key of a deck's k-th land (k counted from 1)."""
    return f"<land#{k}>"


# The identity's mana rates: the value of one more mana spent, and of one more life paid, per sampled goldfish game.
MANA_SPENT = "<mana:spent>"
MANA_LIFE = "<mana:life>"
MANA_KEYS = (MANA_SPENT, MANA_LIFE)


def vertex_score(vertex: tuple, samples: int, values: dict[str, float]) -> float:
    """A hull vertex (spent, life, lands) under an identity's mana rates; spent and life are totals over `samples`."""
    return (values.get(MANA_SPENT, 0.0) * vertex[0] + values.get(MANA_LIFE, 0.0) * vertex[1]) / samples


def mask_of(colours: str) -> int:
    return sum(1 << COLOURS.index(c) for c in colours)


def colours_str(mask: int) -> str:
    return "".join(c for i, c in enumerate(COLOURS) if mask >> i & 1)


@dataclass
class Card:
    name: str            # as the catalog spells it
    mv: int
    bucket: int
    mask: int            # coloured pips' colours
    line: str            # the ManaSim spells-file fields after name and copies


@dataclass
class Pool:
    """A format's legal cards: spells (lower-case name -> Card), land facts (lower-case name -> fact row) and the
    proper spelling of every name."""
    spells: dict[str, Card]
    facts: dict
    proper: dict[str, str]
    facts_path: Path


def load_pool(fmt_dir: Path, universe_sub: str = "builder_cold", matrix: Path | None = None) -> Pool:
    from tools.draft_state import load_universe
    matrix = matrix or fmt_dir / universe_sub / "card_matrix.bin"
    u = next(iter(load_universe(fmt_dir / universe_sub / "draft_universe.bin", matrix).values()))
    cat = ms.load_catalog()
    import json as _j
    proper = {str(c["name"]).lower(): str(c["name"]) for c in _j.load(open(ROOT / "data/catalog.json", encoding="utf-8"))
              if isinstance(c, dict) and c.get("name")}
    facts_path = fmt_dir / "land_facts.tsv"
    facts = ms.read_facts(facts_path)
    spells = {}
    for n in (x.lower() for x in u.names):
        if n in facts or is_land(n, cat):
            continue
        seg = cat.get(n, "")
        mv, pips = ms.spell_cost(seg.split("|")[0])
        line = f"{mv}\t" + "\t".join(str(p) for p in pips) + f"\t{int(ms.is_permanent(seg))}\t{ms.land_needs(seg)}"
        spells[n] = Card(proper.get(n, n), mv, bucket(mv), colours_of(n, cat), line)
    for n, f in facts.items():
        proper[n] = f.get("name") or proper.get(n, n)
    return Pool(spells, facts, proper, facts_path)


def load_priors(fmt_dir: Path) -> dict:
    p = fmt_dir / "cold_priors.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run python -m tools.cold_start_priors --target {fmt_dir.name}")
    return json.loads(p.read_text(encoding="utf-8"))


def template_for(priors: dict, mask: int) -> dict:
    k = min(max(bin(mask).count("1"), 1), 4)
    return priors["template"][str(k)]


# ------------------------------------------------------------------------------------------------------------ decode

def order_key(values: dict[str, float], prior: dict[str, float]):
    return lambda c: (-values.get(c, 0.0), -prior.get(c, 0.0), c)


def take(cards: list[str], n: int) -> Counter:
    """Playsets down the list until n copies; the last one partial."""
    out = Counter()
    for c in cards:
        if n <= 0:
            break
        q = min(COPIES, n)
        out[c] = q
        n -= q
    return out


def bucket_targets(pure: Counter, pool: Pool, tpl: dict, lam: float, n: int) -> list[int]:
    """Per bucket: lam * the template's count scaled to n spells + (1 - lam) * the pure decode's, rounded by largest
    remainder to sum to n."""
    ts = np.array(tpl["spells"], float)
    ts = ts * n / max(ts.sum(), 1e-9)
    ps = np.zeros(6)
    for c, q in pure.items():
        ps[pool.spells[c].bucket] += q
    want = lam * ts + (1 - lam) * ps
    base = np.floor(want).astype(int)
    rem = n - int(base.sum())
    for b in np.argsort(-(want - base), kind="stable")[:rem]:
        base[b] += 1
    return base.tolist()


def decode_spells(pool: Pool, mask: int, values: dict[str, float], prior: dict[str, float], tpl: dict, lam: float,
                  n: int, exclude: frozenset[str] | set[str] = frozenset()) -> Counter:
    """The spells (lower-case name -> copies): castable ones by value, bucket counts from the fading template; cards in
    `exclude` are not candidates."""
    cand = sorted((c for c, s in pool.spells.items() if s.mask & ~mask == 0 and c not in exclude),
                  key=order_key(values, prior))
    pure = take(cand, n)
    tgt = bucket_targets(pure, pool, tpl, lam, n)
    out = Counter()
    for b in range(6):
        out.update(take([c for c in cand if pool.spells[c].bucket == b], tgt[b]))
    short = n - sum(out.values())
    if short > 0:
        # a bucket the pool cannot fill: the rest by value, among cards not yet at four
        for c in cand:
            if short <= 0:
                break
            q = min(COPIES - out[c], short)
            if q > 0:
                out[c] += q
                short -= q
    return out


class Shells:
    """tools/card_shells: each card's mean real deck in the co-play space and the cutoff below which a card misfits."""

    def __init__(self, path: Path, embedding: Path, family: str = "Standard"):
        d = np.load(Path(path) / "shells.npz")
        self.shell = {str(c): v for c, v in zip(d["cards"], d["shells"])}
        self.cutoff = float(d["cutoff"])
        Z = np.load(Path(embedding) / f"z_{family.lower()}.npy")
        names = (Path(embedding) / "z_names.txt").read_text(encoding="utf-8").splitlines()
        self.z = {n: Z[i] for i, n in enumerate(names) if n}

    def misfits(self, spells: Counter) -> set[str]:
        """The cards of `spells` whose shell the rest of the spells resemble less than the cutoff."""
        out = set()
        tot = sum((self.z[c] * q for c, q in spells.items() if c in self.z), np.zeros(1))
        for c, q in spells.items():
            if c not in self.shell or c not in self.z:
                continue
            rest = tot - self.z[c] * q
            nr = np.linalg.norm(rest)
            if nr > 0 and float(rest @ self.shell[c]) / nr < self.cutoff:
                out.add(c)
        return out


def decode_in_shell(pool: Pool, priors: dict, mask: int, values: dict[str, float], prior: dict[str, float], tpl: dict,
                    lam: float, n: int) -> Counter:
    """decode_spells, then (with priors["shells"]) every card that misfits the rest of the deck is excluded and the
    deck decoded again, until no card misfits. *** THE BUILD CHANGES EVERY CARD'S MATCH. *** A card's misfit is
    measured against the deck it ends up in, so the check repeats after each refill; an excluded card stays excluded
    for this deck."""
    shells = priors.get("shells")
    excl: set[str] = set()
    while True:
        sp = decode_spells(pool, mask, values, prior, tpl, lam, n, excl)
        bad = shells.misfits(sp) if shells is not None else set()
        if not bad:
            return sp
        excl |= bad


def worst_copy(spells: Counter, values: dict[str, float], prior: dict[str, float]) -> str:
    return max(spells, key=order_key(values, prior))


@dataclass
class Plan:
    """One deck to build: its spells and land count; its mana comes from the hull (solve_mana)."""
    stem: str
    identity: str
    role: str                       # "b" (the build) or "v1", "v2", ...
    mask: int
    spells: Counter
    n_lands: int
    values: dict[str, float] = field(repr=False, default_factory=dict)   # what chooses its hull vertex
    lands: Counter = field(default_factory=Counter)
    vertex: int = -1
    added: str = ""                 # the off-colour spell a variant added, if any
    not_vertex: str = ""            # a mana deviation: the plan whose chosen hull vertex this one must not take


def expected_build(pool: Pool, priors: dict, mask: int, draws: list[dict[str, float]], prior: dict[str, float],
                   tpl: dict, lam: float, n: int) -> Counter:
    """THE EXPECTED BEST DECK under the posterior: each draw decoded as any deck is (decode_in_shell), each card's
    copies its mean over the draws, the n slots filled by whole expected copies and then the largest remainders, at
    most four of a card. A card ahead in every draw gets four; cards whose order the draws disagree on share copies, the
    more the closer they are. *** NO COPY COUNT IS A RULE. *** Spread comes only from the posterior's uncertainty, so
    copies consolidate as evidence narrows it."""
    total = Counter()
    for d in draws:
        total += decode_in_shell(pool, priors, mask, d, prior, tpl, lam, n)
    exp = {c: q / len(draws) for c, q in total.items()}
    out = Counter({c: min(COPIES, math.floor(e)) for c, e in exp.items()})
    left = n - sum(out.values())
    for c in sorted(exp, key=lambda c: (-(exp[c] - math.floor(exp[c])), -exp[c], c)):
        if left <= 0:
            break
        if out[c] < COPIES:
            out[c] += 1
            left -= 1
    return +out


def plan_identity(pool: Pool, priors: dict, identity: str, mask: int, means: dict[str, float],
                  draws: list[dict[str, float]], lam: float, stem: str, n_build: int, n_variants: list[int],
                  build_draws: list[dict[str, float]] | None = None) -> list[Plan]:
    """The identity's build (with n_build lands: the expected best deck over build_draws when given, else decoded from
    the means) and one variant per draw (with its n_variants count). lam: the template's weight (see the module
    docstring); the caller measures it from the posterior."""
    prior = priors["feature_prior"]
    tpl = template_for(priors, mask)
    nb = n_build
    sp_b = (expected_build(pool, priors, mask, build_draws, prior, tpl, lam, DECK - nb) if build_draws
            else decode_in_shell(pool, priors, mask, means, prior, tpl, lam, DECK - nb))
    out = [Plan(f"{stem}_b", identity, "b", mask, sp_b, nb, means)]
    for q, (v, nl) in enumerate(zip(draws, n_variants), 1):
        sp = decode_in_shell(pool, priors, mask, v, prior, tpl, lam, DECK - nl)
        vmask, added = mask, ""
        off = [c for c, s in pool.spells.items() if bin(s.mask & ~mask).count("1") == 1]
        if off:
            best = min(off, key=order_key(v, prior))
            low = worst_copy(sp, v, prior)
            if v.get(best, 0.0) > v.get(low, 0.0):
                # the added playset takes the lowest-valued copies' places
                free = 0
                for c in sorted(sp, key=order_key(v, prior), reverse=True):
                    if free >= COPIES:
                        break
                    k = min(sp[c], COPIES - free)
                    sp[c] -= k
                    free += k
                sp = +sp
                sp[best] += free
                vmask, added = mask | pool.spells[best].mask, best
        out.append(Plan(f"{stem}_v{q}", identity, f"v{q}", vmask, sp, nl, v, added=added))
    return out


def deviations(pool: Pool, priors: dict, build: Plan, means: dict[str, float], draw: dict[str, float],
               lam: float, untried: frozenset[str] | set[str] = frozenset(), ladder: dict[str, float] | None = None,
               n_untried: int = 1) -> list[Plan]:
    """The build's SINGLE DEVIATIONS, each one decision changed and paired with the build on the same deal (the
    limited loop's DraftRollout kinds, beside the full-draw variants that explore):
      d_spell   the playset with the lowest value in `draw` out, the castable spell with the highest value in `draw`
                that the build does not play in, at the same copies
      d_untried the n_untried playsets with the lowest means out, the n_untried castable spells of `untried` (no deck
                has played them yet) first in `ladder` order (a prior over cards nobody has played: the cross-format
                card embedding's ladder; the means when there is none) in, each at the copies it replaces.
                *** AN UNPLAYED CARD IS NOT EXPLORED BY THE DRAWS. *** Its value is the value net's extrapolation plus
                the levels' prior, whose width is fitted on played cards, so a card the net underrates never makes a
                variant. This deviation works down every identity's unplayed cards, so each is tried within a bounded
                number of rounds; the ladder only decides which come first.
      d_mana    the build's spells and land count on another hull vertex: the best under `draw` but the build's own
      d_land+   one more land, d_land- one fewer: the spells decoded from the means at that count
      d_colour  the build's least-used colour (fewest pips over its spells) removed: its spells decoded from the means
                within the other colours (a build of one colour has none)
    Every deviation's mana is re-solved for its spells like any plan (solve_mana)."""
    prior = priors["feature_prior"]
    tpl = template_for(priors, build.mask)
    stem, ident, mask, sp, L = build.stem[:-2], build.identity, build.mask, build.spells, build.n_lands
    out = []

    def swap(vals: dict[str, float], pick: set[str] | None, tag: str, role: str) -> None:
        low = worst_copy(sp, vals, prior)
        cand = [c for c, s in pool.spells.items() if s.mask & ~mask == 0 and c not in sp
                and (pick is None or c in pick)]
        if cand:
            best = min(cand, key=order_key(vals, prior))
            d = Counter(sp)
            k = d.pop(low)
            d[best] = min(k, COPIES)
            if sum(d.values()) < sum(sp.values()):
                d[low] = sum(sp.values()) - sum(d.values())        # a copy count the swap could not carry stays
            out.append(Plan(f"{stem}_{tag}", ident, role, mask, d, L, means))

    if sp:
        swap(draw, None, "dspell", "d_spell")
        cand = [c for c, s in pool.spells.items() if s.mask & ~mask == 0 and c not in sp and c in untried]
        if cand and n_untried > 0:
            rank = (lambda c: (-ladder.get(c, -math.inf), -means.get(c, 0.0), c)) if ladder else order_key(means, prior)
            d = Counter(sp)
            # the playsets that leave are the build's own lowest-mean ones, chosen before any untried card enters (an
            # untried card's own mean can be the lowest, and it must not evict the card swapped in before it)
            out_ = sorted(sp, key=order_key(means, prior), reverse=True)
            for new, low in zip(sorted(cand, key=rank)[:n_untried], out_):
                d[new] = d.pop(low)                         # a playset's copies never exceed COPIES, so all carry
            out.append(Plan(f"{stem}_duntried", ident, "d_untried", mask, d, L, means))
    out.append(Plan(f"{stem}_dmana", ident, "d_mana", mask, Counter(sp), L, draw, not_vertex=build.stem))
    for step, tag in ((1, "dlandp"), (-1, "dlandm")):
        if 1 <= L + step < DECK:
            out.append(Plan(f"{stem}_{tag}", ident, f"d_land{'+' if step > 0 else '-'}", mask,
                            decode_in_shell(pool, priors, mask, means, prior, tpl, lam, DECK - L - step), L + step,
                            means))
    pips = Counter()
    for c, q in sp.items():
        for i in range(5):
            if pool.spells[c].mask >> i & 1:
                pips[i] += q
    used = [i for i in range(5) if pips[i] > 0]
    if len(used) >= 2:
        drop = min(used, key=lambda i: (pips[i], i))
        m2 = mask & ~(1 << drop)
        out.append(Plan(f"{stem}_dcolour", ident, "d_colour", m2,
                        decode_in_shell(pool, priors, m2, means, prior, template_for(priors, m2), lam, DECK - L), L,
                        means))
    return out


# ------------------------------------------------------------------------------------------------------------ mana

def spells_file(pool: Pool, spells: Counter, path: Path) -> None:
    path.write_text("".join(f"{c}\t{q}\t{pool.spells[c].line}\n" for c, q in sorted(spells.items()) if q),
                    encoding="utf-8")


def read_hulls(path: Path) -> dict[str, list[tuple[int, int, Counter]]]:
    """ManaSim --hull-batch output: id -> vertices (spent, life, lands), only for decks closed by their done row."""
    rows, done = {}, set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if f[0] == "done":
                done.add(f[1])
                continue
            rows.setdefault(f[0], {})[int(f[1])] = (int(f[2]), int(f[3]),
                                                    Counter({kv.split("=")[0]: int(kv.split("=")[1]) for kv in f[4:]}))
    return {k: [v[j] for j in sorted(v)] for k, v in rows.items() if k in done}


def solve_mana(pool: Pool, plans: list[Plan], work: Path, java_cmd: list[str], cwd: Path, samples: int, seed: int,
               threads: int, log=print, to_jvm=str) -> None:
    """Each plan's hull in one ManaSim batch (resumes from its output file), then each plan's vertex: the highest under
    the plan's own mana rates (vertex_score), the first on a tie. to_jvm: a path as the JVM is handed it."""
    work.mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in plans:
        sp = work / f"{p.stem}.spells.tsv"
        spells_file(pool, p.spells, sp)
        jobs.append(f"{p.stem}\t{to_jvm(sp)}\t{p.n_lands}")
    (work / "hull_jobs.tsv").write_text("".join(j + "\n" for j in jobs), encoding="utf-8")
    out = work / "hulls.tsv"
    have = read_hulls(out)
    if any(p.stem not in have for p in plans):
        cmd = java_cmd + ["--hull-batch", to_jvm(pool.facts_path), to_jvm(work / "hull_jobs.tsv"), str(samples),
                          str(seed), str(threads), to_jvm(out)]
        log(f"mana: {sum(p.stem not in have for p in plans)} hulls to solve")
        subprocess.run(cmd, cwd=cwd, check=True)
        have = read_hulls(out)
    chosen = {}
    for p in sorted(plans, key=lambda x: bool(x.not_vertex)):    # a mana deviation after the plan it deviates from
        verts = have[p.stem]
        score = [vertex_score(v, samples, p.values) for v in verts]
        if p.not_vertex and chosen.get(p.not_vertex) is not None and len(verts) > 1:
            score[chosen[p.not_vertex]] = -math.inf
        p.vertex = int(np.argmax(score))
        p.lands = verts[p.vertex][2]
        chosen[p.stem] = p.vertex


def write_deck(pool: Pool, p: Plan, path: Path) -> None:
    from mtg_deckbuild.deck_io import write_dck
    deck = {pool.proper.get(c, c): q for c, q in p.spells.items() if q}
    for n, q in p.lands.items():
        deck[pool.proper.get(n, n)] = deck.get(pool.proper.get(n, n), 0) + q
    if sum(deck.values()) != DECK:
        raise ValueError(f"{p.stem}: {sum(deck.values())} cards")
    write_dck(deck, path, name=p.stem, set_code="")
