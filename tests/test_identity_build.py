"""The identity builder's decode (tools/identity_build.py), the identities and field (tools/identities.py) and the loop's
reading of variant pairs (tools/identity_loop.py), on synthetic pools and games: no JVM, no files."""
from collections import Counter
from pathlib import Path

import numpy as np

from tools import card_values as cv
from tools import identities as idn
from tools import identity_build as ib
from tools import identity_loop as il

W, U, B, R, G = 1, 2, 4, 8, 16


def pool(n_per: int = 12) -> ib.Pool:
    """n_per spells per colour (mana values cycling 1..6) plus a few gold ones; basics and one tri-land."""
    spells = {}
    for ci, c in enumerate("wubrg"):
        for k in range(n_per):
            mv = 1 + k % 6
            spells[f"{c}{k:02d}"] = ib.Card(f"{c}{k:02d}", mv, ib.bucket(mv), 1 << ci, f"{mv}\t1\t0\t0\t0\t0\t1\t0")
    for k in range(4):
        spells[f"wb{k}"] = ib.Card(f"wb{k}", 3, ib.bucket(3), W | B, "3\t1\t0\t1\t0\t0\t1\t0")
    facts = {n: {"name": n.title(), "free": c} for n, c in ib.ms.BASICS.items()}
    facts["sandsteppe citadel"] = {"name": "Sandsteppe Citadel", "free": "WBG"}
    return ib.Pool(spells, facts, {n: n for n in spells}, Path("facts.tsv"))


TPL = {"lands": 23.0, "spells": [10.0, 10.0, 8.0, 5.0, 3.0, 1.0]}


def test_decode_respects_copies_colours_and_count():
    P = pool()
    rng = np.random.default_rng(0)
    vals = {c: float(rng.normal()) for c in P.spells}
    for mask in (W, W | B, W | B | G):
        for lam in (0.0, 0.5, 1.0):
            sp = ib.decode_spells(P, mask, vals, {}, TPL, lam, 37)
            assert sum(sp.values()) == 37
            assert max(sp.values()) <= ib.COPIES
            assert all(P.spells[c].mask & ~mask == 0 for c in sp)
            assert sp == ib.decode_spells(P, mask, vals, {}, TPL, lam, 37)


def test_ties_break_by_feature_prior():
    P = pool()
    prior = {c: (1.0 if c in ("w03", "w07") else 0.0) for c in P.spells}
    sp = ib.decode_spells(P, W, {}, prior, TPL, 0.0, 8)
    assert set(sp) == {"w03", "w07"}


def test_template_sets_bucket_counts_only_while_lam_is_one():
    P = pool(24)
    vals = {c: (1.0 if P.spells[c].mv == 1 else 0.0) for c in P.spells}
    pure = ib.decode_spells(P, W, vals, {}, TPL, 0.0, 36)
    assert sum(q for c, q in pure.items() if P.spells[c].mv == 1) == 16      # pure value: every one-drop playset
    tpl = ib.decode_spells(P, W, vals, {}, TPL, 1.0, 36)
    per = Counter()
    for c, q in tpl.items():
        per[P.spells[c].bucket] += q
    want = np.array(TPL["spells"]) * 36 / sum(TPL["spells"])
    assert all(abs(per[b] - want[b]) < 1.0 + 1e-9 for b in range(6))


def test_variant_adds_a_colour_only_when_the_off_colour_card_wins():
    P = pool()
    priors = {"feature_prior": {}, "template": {"1": TPL, "2": TPL, "3": TPL, "4": TPL}}
    base = {c: 0.0 for c in P.spells}
    low = dict(base)
    plans = ib.plan_identity(P, priors, "W.0", W, base, [low], 1.0, "t", 23, [23])
    assert plans[1].mask == W and not plans[1].added
    high = dict(base)
    high["b05"] = 1.0
    plans = ib.plan_identity(P, priors, "W.0", W, base, [high], 1.0, "t", 23, [24])
    v = plans[1]
    assert v.added == "b05" and v.mask == W | B and v.spells["b05"] == ib.COPIES
    assert sum(v.spells.values()) == ib.DECK - v.n_lands


def test_equilibrium():
    rps = np.array([[0.5, 1.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, 0.5]])
    assert np.allclose(idn.equilibrium(rps), 1 / 3, atol=1e-6)
    dom = np.array([[0.5, 0.8, 0.9], [0.2, 0.5, 0.6], [0.1, 0.4, 0.5]])
    assert np.allclose(idn.equilibrium(dom), [1, 0, 0], atol=1e-6)
    assert np.allclose(idn.field_weights(["a", "b"], {}, 4, np.random.default_rng(0)), 0.5)


def test_field_follows_a_measured_dominant_identity():
    cells = {("a", "b"): (900.0, 1000.0), ("a", "c"): (900.0, 1000.0), ("b", "c"): (500.0, 1000.0)}
    f = idn.field_weights(["a", "b", "c"], cells, 16, np.random.default_rng(0))
    assert f[0] > 0.95


def _games(rng, n, effect: dict) -> list[dict]:
    """n games of a deck holding cards x0..x7 (4 copies each); each drawn with prob 1/2; win prob 0.5 + sum effects."""
    out = []
    for _ in range(n):
        drawn = {f"x{k}" for k in range(8) if rng.random() < 0.5}
        p = 0.5 + sum(effect.get(c, 0.0) for c in drawn)
        out.append({"won": int(rng.random() < p), "drawn": drawn})
    return out


def test_clustering_splits_only_when_decks_differ():
    rng = np.random.default_rng(1)
    cards = Counter({f"x{k}": 4 for k in range(8)})
    eff_a = {"x0": 0.2, "x1": -0.2}
    eff_b = {"x0": -0.2, "x1": 0.2}

    def halves(eff):
        return idn.deck_contrasts(_games(rng, 1500, eff), cards, set())

    decks = [cards] * 6
    differ = [halves(eff_a) for _ in range(3)] + [halves(eff_b) for _ in range(3)]
    ch = idn.cluster_structure("W", decks, differ, 2.0, 0.0)          # identical lists: the score test alone
    assert ch.k == 2 or (ch.k > 2 and len({tuple(ch.labels[:3]), tuple(ch.labels[3:])}) == 2)
    assert set(ch.labels[:3]).isdisjoint(ch.labels[3:])
    for _ in range(5):
        same = [halves(eff_a) for _ in range(6)]
        assert idn.cluster_structure("W", decks, same, 2.0, 0.0).k == 1


def test_starting_structures_take_tri_lands():
    P = pool()
    s = idn.starting_structures(P.facts)
    assert len(s) == 5 + 10 + 1 and "WBG" in s


def _pair_rd(nb, nv, swaps, cards_b=None, cards_v=None, vb=0, vv=0):
    return {"decks": {"b": {"n_lands": nb, "cards": cards_b or {}, "vertex": vb},
                      "v": {"n_lands": nv, "cards": cards_v or {}, "vertex": vv}},
            "pairs": [{"played": "1", "base_result": "0.0", "variant_result": "1.0", "base_deck": "b",
                       "variant_deck": "v", "match": "0", "swaps": swaps}]}


def test_pair_rows_map_land_count_steps_and_drop_land_swaps():
    lands = {"plains", "swamp"}
    rd = _pair_rd(23, 24, "W03>Plains:1|Swamp>Plains:1|W04>W09:0")
    rows = il.pair_rows(rd, 2, 5, {"b": "W.0"}, lands)
    assert rows[0]["identity"] == "W.0" and rows[0]["age"] == 3
    # the land-for-land slot is no term; the spell-for-land slot is the land-count step
    assert rows[0]["swaps"] == [("w03", ib.land_key(24), True), ("w04", "w09", False)]
    assert rows[0]["mana"] == {}


def test_pair_rows_drop_a_spell_aligned_against_a_land():
    # equal land counts, yet a spell sits in a land's slot: aligned by name, not by type -- no evidence
    lands = {"plains", "swamp"}
    drop = Counter()
    assert il.parse_pairs(_pair_rd(23, 23, "Plains>W09:1|W04>Swamp:0"), lands, drop) == []
    assert drop["spell aligned against a land"] == 1


def test_a_vertex_pair_observes_the_mana_rates():
    lands = {"plains", "swamp"}
    cards = {"w01": 4, "plains": 12, "swamp": 12}
    rd = _pair_rd(24, 24, "Plains>Swamp:1", cards, {"w01": 4, "plains": 11, "swamp": 13}, 0, 1)
    rd["hulls"] = {"b": [(2400, 300, Counter()), (2380, 100, Counter())],
                   "v": [(2400, 300, Counter()), (2380, 100, Counter())]}
    rd["mana_samples"] = 200
    rows = il.pair_rows(rd, 2, 5, {"b": "W.0"}, lands)
    assert rows[0]["swaps"] == []
    assert rows[0]["mana"] == {ib.MANA_SPENT: -0.1, ib.MANA_LIFE: -1.0}
    obs = cv.pair_observations(rows)
    assert obs[0].terms == {ib.MANA_SPENT: -0.1, ib.MANA_LIFE: -1.0}
    # an unmeasured rate ties every vertex: the first (most mana) is played
    v = rd["hulls"]["b"]
    assert max(range(2), key=lambda j: (ib.vertex_score(v[j], 200, {}), -j)) == 0
    assert ib.vertex_score(v[1], 200, {ib.MANA_LIFE: -0.01}) > ib.vertex_score(v[0], 200, {ib.MANA_LIFE: -0.01})


def test_retirement_needs_every_recent_round_under_the_bar():
    h = lambda wb, wbr: {"identities": ["W.0", "B.0", "WB.0", "WBR.0"],
                         "structure": {"W.0": "W", "B.0": "B", "WB.0": "WB", "WBR.0": "WBR"},
                         "field": {"W.0": 0.0, "B.0": 1.0 - wb - wbr, "WB.0": wb, "WBR.0": wbr}}
    # uniform share 0.25; under half of it (0.125) in all three rounds -> WBR and W (a starting structure, held at 0)
    # retire; WB (once above) does not
    hist = [h(0.3, 0.1), h(0.1, 0.05), h(0.1, 0.0)]
    assert il.retired_structures(hist, 3, 0.5) == {"WBR", "W"}
    assert il.retired_structures(hist[1:], 3, 0.5) == set()          # too few rounds to judge


def test_matchup_drift_finds_the_newest_round_at_any_age():
    rng = np.random.default_rng(3)
    # a cell whose win rate moved from 0.3 to 0.7 between the older rounds and the newest; the newest games are age 1,
    # as a loop planning round r sees round r-1
    res = [("a", "b", float(rng.random() < 0.3), 2) for _ in range(400)] + \
          [("a", "b", float(rng.random() < 0.7), 1) for _ in range(400)]
    assert idn.matchup_drift(res) > 0.1
    same = [("a", "b", float(rng.random() < 0.5), age) for age in (1, 2) for _ in range(400)]
    assert idn.matchup_drift(same) < 0.01


def test_decks_that_merely_differ_do_not_split_into_one_identity_each():
    """Six decks whose card effects each scatter at random (no groups): pooling with the between-deck spread predicts
    better than each deck alone, so the structure stays one identity; two real groups still split."""
    rng = np.random.default_rng(4)
    cards = Counter({f"x{k}": 4 for k in range(8)})
    base = {"x0": 0.15, "x1": -0.15}
    scattered = []
    for _ in range(6):
        eff = {c: base.get(c, 0.0) + rng.normal(0, 0.06) for c in cards}
        scattered.append(idn.deck_contrasts(_games(rng, 1500, eff), cards, set()))
    assert idn.cluster_structure("W", [cards] * 6, scattered, 2.0, 0.0).k == 1
    groups = [idn.deck_contrasts(_games(rng, 1500, e), cards, set())
              for e in [{"x0": 0.2, "x1": -0.2}] * 3 + [{"x0": -0.2, "x1": 0.2}] * 3]
    ch = idn.cluster_structure("W", [cards] * 6, groups, 2.0, 0.0)
    assert ch.k >= 2 and set(ch.labels[:3]).isdisjoint(ch.labels[3:])
    # the same evidence on six identical lists: under the distance floor they are one deck, and do not split
    assert idn.cluster_structure("W", [cards] * 6, groups, 2.0, 0.3).k == 1


def test_single_deviations_change_one_decision_each():
    P = pool()
    priors = {"feature_prior": {}, "template": {"1": TPL, "2": TPL, "3": TPL, "4": TPL}}
    rng = np.random.default_rng(7)
    means = {c: float(rng.normal(0, 0.05)) for c in P.spells}
    draw = {c: float(rng.normal(0, 0.05)) for c in P.spells}
    b = ib.plan_identity(P, priors, "WB.0", W | B, means, [], 1.0, "t", 23, [])[0]
    ds = {d.role: d for d in ib.deviations(P, priors, b, means, draw, 1.0)}
    assert set(ds) == {"d_spell", "d_mana", "d_land+", "d_land-", "d_colour"}
    changed = (ds["d_spell"].spells - b.spells) + (b.spells - ds["d_spell"].spells)
    assert len(set(ds["d_spell"].spells) ^ set(b.spells)) == 2 and sum(ds["d_spell"].spells.values()) == 37
    assert ds["d_mana"].spells == b.spells and ds["d_mana"].not_vertex == b.stem
    assert ds["d_land+"].n_lands == 24 and sum(ds["d_land+"].spells.values()) == 36
    assert ds["d_land-"].n_lands == 22 and sum(ds["d_land-"].spells.values()) == 38
    dc = ds["d_colour"]
    assert bin(dc.mask).count("1") == 1 and all(P.spells[c].mask & ~dc.mask == 0 for c in dc.spells)
    mono = ib.plan_identity(P, priors, "W.0", W, means, [], 1.0, "m", 22, [])[0]
    assert "d_colour" not in {d.role for d in ib.deviations(P, priors, mono, means, draw, 1.0)}
    _ = changed
    # d_untried: the best-mean castable card no deck has played, in for the build's worst-mean playset
    castable = [c for c, s in P.spells.items() if s.mask & ~(W | B) == 0 and c not in b.spells]
    untried = set(castable[::2])
    du = {d.role: d for d in ib.deviations(P, priors, b, means, draw, 1.0, untried)}["d_untried"]
    new = set(du.spells) - set(b.spells)
    assert new == {max(untried, key=lambda c: means[c])}
    assert set(b.spells) - set(du.spells) == {min(b.spells, key=lambda c: means[c])}
    assert sum(du.spells.values()) == 37
    # with a ladder and n_untried=4: the 4 untried cards the ladder ranks highest, for the 4 worst-mean playsets
    ladder = {c: float(rng.normal()) for c in untried}
    du4 = {d.role: d for d in ib.deviations(P, priors, b, means, draw, 1.0, untried, ladder, 4)}["d_untried"]
    assert set(du4.spells) - set(b.spells) == set(sorted(untried, key=lambda c: -ladder[c])[:4])
    assert set(b.spells) - set(du4.spells) == set(sorted(b.spells, key=lambda c: means[c])[:4])
    assert sum(du4.spells.values()) == 37


def test_untried_cards_are_handed_out_one_identity_each():
    """Every identity can cast the same top cards; handed out in turns, no card goes to two identities and each takes
    at most per_deck, its own best unclaimed ones first."""
    P = pool()
    priors = {"feature_prior": {}, "template": {"1": TPL, "2": TPL, "3": TPL, "4": TPL}}
    rng = np.random.default_rng(3)
    means = {c: float(rng.normal(0, 0.05)) for c in P.spells}
    structure = {"WB.0": "WB", "WB.1": "WB", "W.0": "W"}
    planned = {i: ib.plan_identity(P, priors, i, ib.mask_of(s), means, [], 1.0, i, 23, []) for i, s in structure.items()}
    untried = {c for c in P.spells if all(c not in planned[i][0].spells for i in planned)}
    ladder = {c: float(rng.normal()) for c in untried}
    vals = {i: (means, [], 1.0) for i in structure}
    got = il.hand_out_untried(P, planned, structure, untried, ladder, vals, 4)
    flat = [c for cs in got.values() for c in cs]
    assert len(flat) == len(set(flat))
    assert all(len(cs) <= 4 for cs in got.values())
    first = sorted(planned)[0]
    mine = [c for c in untried if P.spells[c].mask & ~ib.mask_of(structure[first]) == 0]
    assert max(mine, key=lambda c: ladder[c]) in got[first]     # the first in turn order gets its top card


def test_expected_build_spreads_copies_only_where_the_draws_disagree():
    # white spells: w00 far ahead in every draw; w01..w04 a near tie the draws order differently; the rest far behind
    P = pool(24)
    rng = np.random.default_rng(1)
    whites = [c for c in P.spells if c.startswith("w") and not c.startswith("wb")]
    draws = []
    for _ in range(200):
        d = {c: -5.0 + 0.01 * rng.normal() for c in P.spells}
        d["w00"] = 5.0
        for c in ("w01", "w02", "w03", "w04"):
            d[c] = 1.0 + rng.normal()
        draws.append(d)
    lam0 = {"lands": 23.0, "spells": [0.0] * 6}
    sp = ib.expected_build(P, {}, W, draws, {}, lam0, 0.0, 9)
    assert sum(sp.values()) == 9
    assert sp["w00"] == 4                                   # ahead in every draw: a full four
    tied = [sp[c] for c in ("w01", "w02", "w03", "w04")]
    assert sum(tied) == 5 and max(tied) < 4                  # the near tie shares the rest; no card of it gets four
