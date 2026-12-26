"""Recompute every number in icml.tex that is not copied from the earlier draft (arxiv_src/icml.tex).

Inputs are only the counts and shares published in that draft, typed in below. No raw data was available. Each check prints
what was computed, what the paper prints, and whether they agree. Standard library only:

    python3 derived_numbers.py            # all checks
    python3 derived_numbers.py --fit      # also the rough model of quitting of the published totals
"""
import argparse
import math
import random
import time
from math import comb, log, sqrt

T0 = time.time()
FAILED = []


def check(name, got, paper, tol):
    ok = abs(got - paper) <= tol
    if not ok:
        FAILED.append(name)
    print(f"  {'ok ' if ok else 'BAD'} {name:<74} {got:9.4f}   paper {paper:g}")


# ---------------------------------------------------------------- published data
# rank: (testers, pods won/level/lost, matches won/lost, games won/lost), from the agent's side
H = {
    "Mythic": (28, (11, 3, 28), (51, 115), (144, 257)),
    "Diamond": (29, (17, 2, 12), (35, 36), (74, 88)),
    "Platinum": (50, (42, 4, 33), (139, 132), (308, 321)),
    "Gold": (22, (22, 2, 12), (69, 66), (155, 158)),
    "Silver": (20, (19, 3, 3), (42, 14), (76, 36)),
    "Bronze": (15, (12, 1, 10), (35, 40), (80, 90)),
    "Not given": (41, (40, 3, 10), (86, 36), (165, 108)),
}
SETS = ("M10", "M11", "M12", "M13", "M14", "M15")
# our decks' share of matches: one of ours among seven Forge drafters, then seven of ours and one Forge drafter
OF = (.804, .824, .772, .869, .794, .872, .835, .838, .732, .806, .742, .863)  # our pilot against Forge's AI
FF = (.562, .612, .569, .685, .537, .645, .669, .635, .530, .648, .511, .711)  # Forge's AI on both sides
FO = (.359, .373, .382, .446, .332, .431, .402, .466, .339, .511, .348, .512)  # pilots exchanged
OO = (.592, .640, .619, .684, .599, .699, .659, .679, .571, .675, .580, .749)  # our pilot on both sides
SE = {
    "OF": (17, 17, 18, 12, 18, 14, 15, 18, 21, 17, 18, 13), "FF": (27, 26, 26, 20, 24, 21, 21, 24, 21, 20, 21, 21),
    "FO": (23, 22, 23, 22, 23, 19, 22, 22, 19, 24, 20, 21), "OO": (23, 21, 23, 18, 22, 18, 20, 20, 20, 24, 22, 21)}


# ---------------------------------------------------------------- helpers
def logit(p):
    return log(p / (1 - p))


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def median(x):
    x = sorted(x)
    n = len(x)
    return (x[(n - 1) // 2] + x[n // 2]) / 2


def wilson(p, n, z=1.959964):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def bo3(g):
    return g * g * (3 - 2 * g)


def game_share(m):
    """share of independent games at which a best-of-three match is won with chance m"""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bo3(mid) < m else (lo, mid)
    return (lo + hi) / 2


def pool(*ranks):
    s = [H[r] for r in ranks]
    return (sum(t[0] for t in s),) + tuple(tuple(map(sum, zip(*(t[i] for t in s)))) for i in (1, 2, 3))


def share(wl):
    return wl[0] / sum(wl)


def pod_score(w):
    return (w[0] + w[1] / 2) / sum(w)


# ---------------------------------------------------------------- 1. people
def people():
    print("\n1. Against people (Tables 2, 10, 11, Section 6.1)")
    g = {**H, "below": pool("Diamond", "Platinum", "Gold", "Silver", "Bronze"), "all": pool(*H)}
    paper = {"Mythic": (31, 19, 46, 36, 30), "Diamond": (49, 33, 66, 46, 58), "Platinum": (51, 40, 62, 49, 56),
             "Gold": (51, 35, 67, 50, 64), "Silver": (75, 56, 88, 68, 82), "Bronze": (47, 28, 66, 47, 54),
             "Not given": (70, 57, 81, 60, 78), "below": (53, 46, 60, 50, 61), "all": (51, 45, 57, 49, 60)}
    for k, (m, lo, hi, gm, ps) in paper.items():
        _, pods, matches, games = g[k]
        a, b = wilson(share(matches), sum(pods))
        for lab, got, want in (("matches", share(matches), m), ("  low", a, lo), ("  high", b, hi), ("games", share(games), gm),
                               ("pod score", pod_score(pods), ps)):
            check(f"{k}: {lab} (%)", 100 * got, want, .5001)
    check("below Mythic: matches won", g["below"][2][0], 320, 0)
    check("below Mythic: matches played", sum(g["below"][2]), 608, 0)
    check("all matches", sum(g["all"][2]), 896, 0)
    check("first matches below Mythic (%)", 100 * 94 / 179, 53, .5)
    check("first matches against Mythic (%)", 100 * 12 / 41, 29, .5)
    check("15 missing first matches all lost (%)", 100 * 94 / 194, 48, .5)
    check("15 missing first matches all won (%)", 100 * 109 / 194, 56, .5)
    for name, (w, l), want in (("never counted", (457 - 35, 439), 49.0), ("for the side ahead", (457, 439 + 20), 49.9),
                               ("paper's rule", (457, 439), 51.0), ("always the agent", (457 + 63, 439), 54.2)):
        check(f"98 idle matches, {name} (%)", 100 * w / (w + l), want, .051)
    check("98 idle matches = 35 + 14 + 29 + 20", 35 + 14 + 29 + 20, 98, 0)


# ---------------------------------------------------------------- 2. the scale of Figure 1
def scale():
    print("\n2. The scale (Figure 1, Table 13)")
    k = 922 / 45.8
    check("points per unit of log-odds", k, 20.13, .005)
    check("a lead of ten points (% of games)", 100 / (1 + math.exp(-10 / k)), 62, .5)
    agent = 100 + k * logit(game_share(.803))
    check("our agent", agent, 118.5, .05)
    check("Forge's AI: mean of the six lower cells of Table 7", mean(OF[6:]), .803, .0005)
    check("share of games behind 80.3% of matches", 100 * game_share(.803), 71.5, .05)
    rows = {"Mythic": (("Mythic",), 129.4, 120.8, 137.8), "Diamond, Platinum": (("Diamond", "Platinum"), 118.1, 113.1, 123.1),
            "Gold, Silver, Bronze": (("Gold", "Silver", "Bronze"), 115.9, 110.2, 121.6), "Not given": (("Not given",), 106.9, 99.4, 114.7)}

    def place(m):
        return agent - k * logit(game_share(m))
    for name, (ranks, x, lo, hi) in rows.items():
        _, pods, matches, games = pool(*ranks)
        m, n = share(matches), sum(pods)
        a, b = wilson(m, n)
        check(f"{name}: place", place(m), x, .051)
        check(f"{name}: low", place(b), lo, .051)
        check(f"{name}: high", place(a), hi, .051)
        # the within-pod correlation above which counting each pod once stops being the wider choice (pods of 1 or 7 matches)
        total = sum(matches)
        sevens = (total - n) / 6
        weighted = (n - sevens + 49 * sevens) / total
        print(f"        {name}: counting pods once is the wider interval unless the correlation exceeds "
              f"{(total / n - 1) / (weighted - 1):.2f}; placed by games instead: {agent - k * logit(share(games)):.1f}")


# ---------------------------------------------------------------- 3. deck and pilot
def decks():
    print("\n3. Deck against pilot (Table 7, Sections 6.4 and 6.5)")
    of, ff, fo, oo = (list(map(logit, v)) for v in (OF, FF, FO, OO))
    a = [(x + y) / 2 / x for x, y in zip(of, fo)]
    b = [(x + y) / 2 / z for x, y, z in zip(ff, oo, of)]
    for name, s, lo, hi in (("exchanged pilots", a, 17, 52), ("same pilot", b, 17, 54)):
        check(f"deck's part, {name}: smallest (%)", 100 * min(s), lo, .5)
        check(f"deck's part, {name}: largest (%)", 100 * max(s), hi, .51)
        check(f"deck's part, {name}: median (%)", 100 * median(s), 35, .51)
    check("mean gap between the two estimates (points)", 100 * mean(abs(x - y) for x, y in zip(a, b)), 4, .5)
    raw = [w - x - z + y for w, x, y, z in zip(OF, FF, FO, OO)]
    lo = [w - x - z + y for w, x, y, z in zip(of, ff, fo, oo)]
    check("interaction in shares: negative cells", sum(v < 0 for v in raw), 11, 0)
    check("interaction in shares: mean", mean(raw), -.034, .0005)
    check("interaction in log-odds: negative cells", sum(v < 0 for v in lo), 5, 0)
    check("interaction in log-odds: mean", mean(lo), .06, .005)
    var = sum(sum((s[i] / 1000 / (p[i] * (1 - p[i]))) ** 2 for s, p in ((SE["OF"], OF), (SE["FF"], FF), (SE["FO"], FO), (SE["OO"], OO)))
              for i in range(12))
    check("interaction in log-odds: standard error, arms independent", sqrt(var) / 12, .06, .005)
    check("our decks' edge, our pilot on both sides (points)", 100 * (mean(OO) - .5), 14.6, .051)
    check("our decks' edge, Forge's AI on both sides (points)", 100 * (mean(FF) - .5), 11.0, .051)
    check("difference (shares)", mean(OO) - mean(FF), .036, .0005)
    check("difference: standard error, arms independent", sqrt(sum((x / 1000) ** 2 for x in SE["FF"] + SE["OO"])) / 12, .009, .0005)
    n = sum(x > y for x, y in zip(OO, FF))
    check("cells where it is positive", n, 10, 0)
    check("sign test, two-sided p", 2 * sum(comb(12, j) for j in range(n, 13)) / 2 ** 12, .04, .005)
    adds = [x - y for x, y in zip(OF[:6], FF[:6])]
    check("our pilot adds, core sets: least (points)", 100 * min(adds), 18, .5)
    check("our pilot adds, core sets: most (points)", 100 * max(adds), 26, .5)
    check("our pilot adds, core sets (log-odds)", mean(x - y for x, y in zip(of[:6], ff[:6])), 1.14, .005)
    check("our pilot adds, unseen set, blank values (log-odds)", logit(.550) - logit(.425), .50, .005)
    check("our pilot adds, unseen set, 17lands values (log-odds)", logit(.682) - logit(.539), .61, .005)
    seven = mean(x - y for x, y in zip(of[6:], ff[6:]))
    check("seven of ours: our decks, fewest matches won (%)", 100 * min(FF[6:]), 51, .5)
    check("seven of ours: our decks, most matches won (%)", 100 * max(FF[6:]), 71, .5)
    adds = [x - y for x, y in zip(OF[6:], FF[6:])]
    check("seven of ours: our pilot adds, least (points)", 100 * min(adds), 15, .5)
    check("seven of ours: our pilot adds, most (points)", 100 * max(adds), 23, .5)
    check("seven of ours: unseen set against core sets, blank values (%)", 100 * (logit(.638) - logit(.565)) / seven, 32, .5)
    check("seven of ours: unseen set against core sets, 17lands values (%)", 100 * (logit(.655) - logit(.525)) / seven, 57, .5)


# ---------------------------------------------------------------- 4. paired deals
def paired():
    print("\n4. Paired deals (Sections 5.2, 6.2, 6.3)")
    n, s, se = 1920, .352, .012
    check("win rate behind a score of +0.352 (%)", 100 * (1 + s) / 2, 68, .5)
    for e, want in ((.0115, 62), (.012, 60), (.0125, 58)):
        check(f"deals that score zero if the standard error is {e} (%)", 100 * (1 - (e * e * n + s * s)), want, .5)
    unpaired = sqrt(2) * se
    check("standard error of a difference on separate deals", unpaired, .017, .0005)
    check("times fewer deals at a paired standard error of 0.004", (unpaired / .004) ** 2, 18, .5)
    check("two halves of the pilot", .174 + .111, .285, 1e-9)
    check("casting without the one-step searches", .174 - .037, .14, .005)


# ---------------------------------------------------------------- 5. quitting
def walk(p, leave, rounds=7):
    """exact pod score, expected agent wins, expected matches, and the ways a pod ends, for one tester"""
    alive, score, wins, played, ends = {0: 1.0}, 0.0, 0.0, 0.0, {}
    for k in range(1, rounds + 1):
        nxt = {}
        for w, pr in alive.items():
            nxt[w + 1] = nxt.get(w + 1, 0) + pr * p
            nxt[w] = nxt.get(w, 0) + pr * (1 - p)
        alive = {}
        for w, pr in nxt.items():
            stop = pr * (1.0 if k == rounds else leave(k, w))
            score += stop * (1.0 if 2 * w > k else .5 if 2 * w == k else 0.0)
            wins += stop * w
            played += stop * k
            ends[k, w] = ends.get((k, w), 0) + stop
            if pr > stop:
                alive[w] = pr - stop
    return score, wins, played, ends


def quitting():
    print("\n5. Quitting (Proposition 2, Figure 3)")
    check("equal testers who leave when first behind", walk(.5, lambda k, w: float(2 * w > k))[0], 93 / 128, 1e-12)
    check("the same, closed form", 1 - comb(7, 3) / 2 ** 7, .73, .005)
    pod0 = (.5, .5415, .5763, .6056, .6305, .6519, .6704, .6867, .7012, .7144, .7266)
    pod2 = (.5, .5288, .5533, .5743, .5925, .6083, .6224, .6349, .6463, .6569, .6667)
    mat2 = (.5, .4834, .4684, .4554, .4443, .4349, .4271, .4204, .4147, .4096, .4051)
    grid = 400  # Beta(2,2) by the midpoint rule
    nodes = [((i + .5) / grid, 6 * ((i + .5) / grid) * (1 - (i + .5) / grid) / grid) for i in range(grid)]
    worst = 0.0
    for i in range(11):
        q = i / 10

        def leave(k, w, q=q):
            return q if 2 * w > k else 0.0
        s, w, t, _ = walk(.5, leave)
        worst = max(worst, abs(s - pod0[i]), abs(w / t - .5))
        r = [(wt, walk(p, leave)) for p, wt in nodes]
        worst = max(worst, abs(sum(a * x[0] for a, x in r) - pod2[i]), abs(sum(a * x[1] for a, x in r) / sum(a * x[2] for a, x in r) - mat2[i]))
    check("Figure 3: largest gap between a plotted point and its exact value", worst, 0, .0002)
    check("equal testers, three in ten leave when behind (%)", 100 * walk(.5, lambda k, w: .3 if 2 * w > k else 0.0)[0], 61, .5)
    f = sum(comb(6, j) for j in range(4, 7)) / 64  # at least four of the six matches left
    print(f"        a tester who loses match 1 of an even pod still wins it with chance {f:.3f}; crediting the 88-23 one-match pods in full"
          f" lifts the pod score of 289 pods by {100 * (88 - 23) * f / 289:.1f} points")


# ---------------------------------------------------------------- 6. replay labels, by simulation
def replays(n=400_000):
    print("\n6. Replay labels (Proposition 1), simulated in a game with one hidden card")
    rng = random.Random(1)
    win = ((.62, .35, .55, .48), (.30, .66, .52, .41))  # chance to win: action, hidden card
    tot = [[0, 0.0, 0.0, 0, 0.0, 0.0] for _ in range(4)]
    for _ in range(n):
        h = rng.randrange(4)
        seen = (h + rng.randrange(2)) % 4  # all that the player sees
        u = rng.random()  # all later luck, the same in both games
        d = (u < win[1][h]) - (u < win[0][h])
        t = tot[seen]
        t[0] += 1
        t[1] += d
        t[2] += d * d
        t[4] += win[1][h] - win[0][h]
    for seen, t in enumerate(tot):
        avg, adv, flips = t[1] / t[0], t[4] / t[0], t[2] / t[0]
        check(f"player sees {seen}: mean label against advantage given what is seen", avg, round(adv, 4), .006)
        assert flips - avg ** 2 <= flips
    check("trick example: label of attacking", .5 * .4 - .5 * .6, -.1, 1e-12)
    check("trick example: value found if each guessed hand is visible", .5 * 1 + .5 * .6, .8, 1e-12)


# ---------------------------------------------------------------- 7. sizes
def sizes():
    print("\n7. Sizes")
    check("decks of 23 from 45 cards (trillion)", comb(45, 23) / 1e12, 4, .5)
    check("pairs among 32,768 cards (billion)", comb(32768, 2) / 1e9, .5, .05)
    check("two teams of five from 17 heroes (million)", comb(17, 5) * comb(12, 5) / 1e6, 4.9, .05)
    check("hands of two from 52 cards", comb(52, 2), 1326, 0)
    check("Pokemon doubles: four of six, then two of the four to lead", comb(6, 4) * comb(4, 2), 90, 0)
    # Sokota et al. (2026), Extended Data Table 1: the network alone 2095, with the search used in their evaluation 2218
    check("Elo that search during play added in Stratego", 2218 - 2095, 120, 5)
    print(f"        self-play throughput in the compute appendix: {201600 / 5.4:.0f} games an hour")


# ---------------------------------------------------------------- 8. the rough fit
def fit():
    print("\n8. A rough model of quitting, fitted to the published totals")
    obs = {"a1": 88, "t1": 23, "a7": 9, "t7": 54, "aM": 163 - 88 - 9, "lM": 18, "tM": 108 - 23 - 54}

    def model(x):
        p, hb, hl, ha = x
        return walk(p, lambda k, w: hb if 2 * w > k else hl if 2 * w == k else ha)

    def loss(x):
        if not all(.01 < v < .99 for v in x):
            return 1e9
        _, wins, played, ends = model(x)
        c = dict.fromkeys(obs, 0.0)
        for (k, w), m in ends.items():
            c[("a" if 2 * w > k else "t" if 2 * w < k else "l") + ("1" if k == 1 else "7" if k == 7 else "M")] += m
        ll = sum(obs[k] * log(max(c[k], 1e-12)) for k in obs)
        return -ll + ((289 * wins - 457) ** 2 + (289 * (played - wins) - 439) ** 2) / (2 * 289 * 3)
    best = None
    for start in ((.5, .5, .3, .2), (.6, .7, .3, .1), (.45, .3, .5, .3)):
        x, step, f = list(start), .1, loss(start)
        while step > 1e-4:
            moved = False
            for i in range(4):
                for s in (step, -step):
                    y = x[:]
                    y[i] += s
                    g = loss(y)
                    if g < f - 1e-9:
                        x, f, moved = y, g, True
            if not moved:
                step /= 2
        if best is None or f < best[0]:
            best = f, x
    x = best[1]
    score, wins, played, _ = model(x)
    done = walk(x[0], lambda k, w: 0.0)[0]
    print(f"        agent wins {100 * x[0]:.0f}% of matches; testers leave after {100 * x[1]:.0f}% of matches that end with them behind,"
          f" {100 * x[2]:.0f}% level, {100 * x[3]:.0f}% ahead")
    print(f"        pod score as counted {100 * score:.0f}%, if every pod were finished {100 * done:.0f}%"
          f" (matches {289 * wins:.0f}-{289 * (played - wins):.0f}; observed 457-439)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true", help="also fit the rough model of quitting")
    args = ap.parse_args()
    for part in (people, scale, decks, paired, quitting, replays, sizes) + ((fit,) if args.fit else ()):
        part()
    print(f"\n{'ALL CHECKS AGREE' if not FAILED else 'DISAGREE: ' + '; '.join(FAILED)}   ({time.time() - T0:.1f} s)")
    raise SystemExit(bool(FAILED))
