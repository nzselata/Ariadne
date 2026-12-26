"""Which identities does a round play, and against which field?

IDENTITY = colour structure + a cluster of decks within it. Clusters carry no state: every round the live decks (the
last round's builds and variants) are clustered again from scratch, within each colour structure, so identities can
split, merge and drift. A variant that added a colour still counts in its parent's structure: it is that identity's
exploration, and its evidence is its parent's.

THE CLUSTERING IS CHOSEN BY HELD-OUT PREDICTION. Per structure, each candidate (a distance -- cosine over spell copies,
or Jaccard over spell sets -- and a cut of its average-linkage tree into k clusters, k = 1 .. the number of decks) is
scored by how well each deck's draw contrasts are predicted by its cluster-mates' alone (leave one deck out; Gaussian
negative log-likelihood, so a prediction from few or noisy mates pays for its noise). One cluster is the null; a finer
clustering wins only when decks really differ in what their cards do, by more than --split-se standard errors of the
score difference (the best of several noisy candidates otherwise wins by chance), and its clusters lie at least
--split-distance apart (any split shifts every prediction alike, so near-identical decks would otherwise split). *** NEVER LET A DECK PREDICT ITSELF. *** With its
own games in its cluster's mean (even another half of them), every split of identical decks scores better than none.

STARTING STRUCTURES: every mono-colour and two-colour structure, and every three-colour structure some legal land makes
all three colours of (a tri-land). Others appear only by ADOPTION: when an identity's means put its best spell needing
one colour outside its structure above its build's lowest playset, the wider structure becomes an identity (if none is
live there); the add-a-colour variants' pairs are what move those means.

THE FIELD: the identity-versus-identity table of base games (each base game is its build against an opponent build),
each game weighted by 1 / (1/4 + q * age), q the per-round drift of matchup cells measured between the last round's
results and the earlier ones. The field is the symmetric equilibrium of that table (a linear program), averaged over
draws of every cell from its posterior (Beta, uniform prior): no temperature, and a cyclic format gives a mixed field.
With no games at all it is uniform.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

COLOURS = "WUBRG"


def starting_structures(facts: dict) -> list[str]:
    out = [c for c in COLOURS]
    out += [a + b for i, a in enumerate(COLOURS) for b in COLOURS[i + 1:]]
    tri = set()
    for f in facts.values():
        cols = set(f.get("free") or "")
        if len(cols) == 3:
            tri.add("".join(c for c in COLOURS if c in cols))
    return out + sorted(tri, key=lambda s: [COLOURS.index(c) for c in s])


# ------------------------------------------------------------------------------------------------- held-out contrasts

def deck_contrasts(games: list[dict], cards: Counter, lands: set[str], min_games: int = 10) -> dict[str, tuple]:
    """Per spell of a deck: (win rate drawn - win rate never drawn, its variance), centred within copy count."""
    gs = [g for g in games if g["won"] in (0, 1)]
    if len(gs) < min_games:
        return {}
    won = np.array([g["won"] for g in gs], float)
    groups = defaultdict(list)
    for c, n in cards.items():
        if c in lands:
            continue
        m = np.array([c in g["drawn"] for g in gs])
        k1, k0 = int(m.sum()), int((~m).sum())
        if k1 < 2 or k0 < 2:
            continue
        p1, p0 = won[m].mean(), won[~m].mean()
        groups[n].append((c, p1 - p0, max(p1 * (1 - p1), 0.05) / k1 + max(p0 * (1 - p0), 0.05) / k0))
    out = {}
    for cs in groups.values():
        if len(cs) < 2:
            continue
        mu = float(np.mean([y for _, y, _ in cs]))
        for c, y, v in cs:
            out[c] = (y - mu, v)
    return out


def heldout_score(labels: list[int], contrasts: list[dict]) -> float:
    return float(heldout_terms(labels, contrasts).sum())


def between_deck_var(labels: list[int], contrasts: list[dict]) -> float | None:
    """tau_b^2: how far a deck's contrast for a card scatters around its cluster's mean beyond the decks' own noise,
    by method of moments over every (cluster, card) measured in at least two of the cluster's decks; None when no
    cluster has such a card (every cluster a single deck)."""
    cells = defaultdict(list)
    for lab, d in zip(labels, contrasts):
        for c, (y, v) in d.items():
            cells[(lab, c)].append((y, v))
    num = den = 0.0
    for ys in cells.values():
        m = len(ys)
        if m < 2:
            continue
        y = np.array([a for a, _ in ys])
        v = np.array([b for _, b in ys])
        num += float(((y - y.mean()) ** 2).sum()) - float(v.sum()) * (m - 1) / m
        den += m - 1
    return max(num / den, 0.0) if den > 0 else None


def heldout_terms(labels: list[int], contrasts: list[dict], tau_b2: float | None = None) -> np.ndarray:
    """Per (deck, card), in deck order and each deck's card order: the Gaussian negative log-likelihood of the deck's
    contrast under the posterior predictive of its cluster's effect for that card -- the structure's prior N(0, the
    spread of true card effects) updated by its cluster-mates' contrasts (the deck itself left out), each mate weighted
    by 1 / (its noise + tau_b^2), the prediction carrying tau_b^2 for the deck's own deviation (between_deck_var of
    this clustering unless given). A card none of its mates measured is predicted by the prior alone.

    *** A CARD DOES NOT HAVE ONE EFFECT PER CLUSTER. *** Without tau_b^2 the mates' mean predicts as if it did, with
    confidence the decks' own spread does not support.
    *** THE MATES UPDATE THE PRIOR; THEY DO NOT REPLACE IT. *** A mate's contrast is noisy, and when true effects are
    small, predicting a noisy mate's value is worse than predicting the prior's 0: one deck per cluster (the prior
    alone, everywhere) would win by declining to pool at all. Updated, a cluster's prediction is never worse than the
    prior in expectation, and a split wins only when group-specific evidence predicts better."""
    ys = [(y, v) for d in contrasts for y, v in d.values()]
    sig2 = max(float(np.mean([y * y - v for y, v in ys])), 1e-6) if ys else 1.0
    if tau_b2 is None:
        tau_b2 = between_deck_var(labels, contrasts)
        if tau_b2 is None:
            tau_b2 = between_deck_var([0] * len(contrasts), contrasts) or 0.0
    sums = defaultdict(lambda: [0.0, 0.0])
    for lab, d in zip(labels, contrasts):
        for c, (y, v) in d.items():
            sums[(lab, c)][0] += y / (v + tau_b2)
            sums[(lab, c)][1] += 1 / (v + tau_b2)
    nll = []
    for lab, d in zip(labels, contrasts):
        for c, (y, v) in d.items():
            s, w = sums[(lab, c)]
            s, w = s - y / (v + tau_b2), w - 1 / (v + tau_b2)
            prec = 1.0 / sig2 + max(w, 0.0)
            pred, pv = s / prec, 1.0 / prec + tau_b2
            nll.append((y - pred) ** 2 / (v + pv) + math.log(v + pv))
    return np.array(nll)


def distances(decks: list[Counter], metric: str) -> np.ndarray:
    names = sorted({c for d in decks for c in d})
    at = {c: i for i, c in enumerate(names)}
    X = np.zeros((len(decks), len(names)))
    for i, d in enumerate(decks):
        for c, q in d.items():
            X[i, at[c]] = q
    if metric == "cosine":
        U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return np.clip(1 - U @ U.T, 0, 2)
    B = (X > 0).astype(float)
    inter = B @ B.T
    union = B.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return 1 - inter / np.maximum(union, 1e-12)


def average_linkage(D: np.ndarray, k: int) -> list[int]:
    """Agglomerative average linkage cut at k clusters (deterministic: ties merge the lowest indices first)."""
    clusters = [[i] for i in range(len(D))]
    while len(clusters) > k:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = float(D[np.ix_(clusters[a], clusters[b])].mean())
                if best is None or d < best[0] - 1e-12:
                    best = (d, a, b)
        _, a, b = best
        clusters[a] += clusters[b]
        del clusters[b]
    lab = [0] * len(D)
    for j, cl in enumerate(sorted(clusters, key=min)):
        for i in cl:
            lab[i] = j
    return lab


@dataclass
class Choice:
    structure: str
    metric: str
    k: int
    score: float
    null_score: float
    labels: list[int]


def cluster_structure(structure: str, decks: list[Counter], contrasts: list[dict], split_se: float = 2.0,
                      min_distance: float = 0.3) -> Choice:
    """The candidate with the best held-out score among those that beat one cluster by more than split_se standard
    errors of the score difference (from its per-(deck, card) terms) and whose every two clusters lie at least
    min_distance apart (average distance between their decks); one cluster if none does.

    *** A SPLIT MUST SEPARATE DIFFERENT DECKS. *** Any split moves every held-out prediction the same tiny way (each
    deck has fewer mates, so its prediction leans further on the prior), so its per-term gains are nearly equal, their
    standard error is nearly 0, and a split of near-identical decks passes the score test on that shift alone. The
    distance floor keeps one identity's own build and its near variants together.
    *** A SPLIT MUST BEAT ITS OWN NOISE. *** The best of several candidates on a noisy score nearly always edges out the
    null by chance: a structure's decks at the cold start share few cards, every candidate scores within noise of one
    cluster, and taking the minimum split structures into one identity per deck. Each identity then claims an equal
    share of every round's games, so a noise split multiplies the round and fragments the evidence.
    *** ONE tau_b^2 FOR EVERY CANDIDATE, measured under one cluster. *** Re-estimated per candidate it shifts every
    prediction a hair the same way, and a split that changes nothing passes on that shift's tiny standard error."""
    tau_b2 = between_deck_var([0] * len(decks), contrasts) or 0.0
    nt = heldout_terms([0] * len(decks), contrasts, tau_b2)
    null = float(nt.sum())
    best = Choice(structure, "-", 1, null, null, [0] * len(decks))
    if len(decks) < 2:
        return best
    for metric in ("cosine", "jaccard"):
        D = distances(decks, metric)
        for k in range(2, len(decks) + 1):
            lab = average_linkage(D, k)
            if cluster_gap(D, lab) < min_distance:
                continue
            t = heldout_terms(lab, contrasts, tau_b2)
            gain = nt - t
            se = math.sqrt(len(gain)) * float(gain.std()) if len(gain) > 1 else math.inf
            s = float(t.sum())
            # a tie (the split changes no prediction: its gains are rounding, their se ~0) goes to one cluster
            if gain.sum() > max(split_se * se, 1e-6 * abs(null)) and s < best.score - 1e-9:
                best = Choice(structure, metric, k, s, null, lab)
    return best


def cluster_gap(D: np.ndarray, labels: list[int]) -> float:
    """The smallest average distance between the decks of two of the clusters."""
    ks = sorted(set(labels))
    idx = {a: [i for i, l in enumerate(labels) if l == a] for a in ks}
    return min((float(D[np.ix_(idx[a], idx[b])].mean()) for n, a in enumerate(ks) for b in ks[n + 1:]),
               default=math.inf)


def nearest(deck: Counter, members: dict[str, list[Counter]], metric: str) -> str:
    """The cluster (id -> its decks) whose decks are on average closest to `deck`."""
    best = None
    for cid, ds in members.items():
        D = distances([deck] + ds, metric if metric != "-" else "cosine")
        d = float(D[0, 1:].mean())
        if best is None or d < best[0]:
            best = (d, cid)
    return best[1]


# ------------------------------------------------------------------------------------------------------------ field

def matchup_counts(results: list[tuple[str, str, float, int]], q: float) -> dict[tuple[str, str], tuple[float, float]]:
    """(identity a, identity b, a's result, age) -> per ordered cell (a, b), a < b: weighted (wins of a, games)."""
    cells = defaultdict(lambda: [0.0, 0.0])
    for a, b, r, age in results:
        if a == b:
            continue
        w = 0.25 / (0.25 + q * age)
        if a > b:
            a, b, r = b, a, 1.0 - r
        cells[(a, b)][0] += w * r
        cells[(a, b)][1] += w
    return {k: (v[0], v[1]) for k, v in cells.items()}


def matchup_drift(results: list[tuple[str, str, float, int]], min_games: int = 10) -> float:
    """q: the per-round variance of real change in a matchup cell, from cells holding games of the newest round (the
    youngest age present: a loop planning round r from rounds before r sees its newest games at age 1) and of earlier
    rounds: their squared difference less what binomial noise explains, per round of mean age gap."""
    if not results:
        return 0.0
    young = min(x[3] for x in results)
    new = defaultdict(list)
    old = defaultdict(list)
    for a, b, r, age in results:
        if a == b:
            continue
        if a > b:
            a, b, r = b, a, 1.0 - r
        (new if age == young else old)[(a, b)].append((r, age - young))
    terms = []
    for k in new:
        if len(new[k]) >= min_games and len(old.get(k, [])) >= min_games:
            p1 = np.mean([r for r, _ in new[k]])
            p0 = np.mean([r for r, _ in old[k]])
            noise = max(p1 * (1 - p1), 0.05) / len(new[k]) + max(p0 * (1 - p0), 0.05) / len(old[k])
            gap = np.mean([age for _, age in old[k]])
            terms.append(((p1 - p0) ** 2 - noise) / max(gap, 1.0))
    return max(float(np.mean(terms)), 0.0) if terms else 0.0


def equilibrium(P: np.ndarray) -> np.ndarray:
    """The symmetric zero-sum game with payoff P[i, j] - 1/2 (P[i, j]: i beats j): a mixture x maximising its worst
    expected payoff against every pure identity."""
    from scipy.optimize import linprog
    n = len(P)
    A = P - 0.5
    # variables x_1..x_n, v: maximise v s.t. (A^T x)_j >= v, sum x = 1, x >= 0
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-A.T, np.ones((n, 1))])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=np.hstack([np.ones((1, n)), np.zeros((1, 1))]), b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if not res.success:
        return np.full(n, 1.0 / n)
    x = np.clip(res.x[:n], 0, None)
    return x / x.sum()


def field_weights(ids: list[str], cells: dict[tuple[str, str], tuple[float, float]], draws: int,
                  rng: np.random.Generator) -> np.ndarray:
    """The equilibrium averaged over `draws` posterior draws of the table; uniform with no games at all."""
    n = len(ids)
    if not cells:
        return np.full(n, 1.0 / n)
    at = {i: j for j, i in enumerate(ids)}
    acc = np.zeros(n)
    for _ in range(draws):
        P = np.full((n, n), 0.5)
        for a in range(n):
            for b in range(a + 1, n):
                w, g = cells.get((ids[a], ids[b]), (0.0, 0.0))
                p = rng.beta(1.0 + w, 1.0 + g - w)
                P[a, b], P[b, a] = p, 1.0 - p
        acc += equilibrium(P)
    return acc / draws
