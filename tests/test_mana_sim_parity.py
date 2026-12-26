"""The mana teacher's two implementations agree exactly: tools/mana_solver.py (the reference) reproduces the totals,
teacher base and per-land deltas forge.azbridge.ManaSim wrote into the fixture (tools/mana_sim_parity.py records it;
re-run that after changing either side)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/mana_sim_parity.json"


@pytest.mark.skipif(not FIXTURE.exists(), reason="no parity fixture recorded (python -m tools.mana_sim_parity)")
def test_python_reproduces_java():
    from tools import mana_solver as M
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    facts_path = ROOT / fx["facts"]
    if not facts_path.exists():
        pytest.skip(f"no land facts at {facts_path}")
    facts = M.read_facts(facts_path)
    ords = M.orders(fx["samples"], fx["seed"])
    for c in fx["cases"]:
        deck = M.Deck.from_costs({n: (v[0], v[1], tuple(v[2]), *v[3:]) for n, v in c["costs"].items()})
        j = c["java"]
        assert list(deck.evaluate(c["lands"], facts, ords)) == j["own"], c["deck"]
        opts = M.teachers(deck, sum(c["lands"].values()), facts, set(facts), ords)
        for name, (base, ts, tl) in zip(M.TEACHERS, opts):
            assert [ts, tl] == j["teacher"][name], (c["deck"], name)
            assert dict(sorted(base.items())) == j["base"][name], (c["deck"], name)
        feats = M.features(deck, opts[0][0], facts, sorted(facts), ords)
        assert {n: [v[0], v[1]] for n, v in feats.items()} == j["delta"], c["deck"]
        if "hull" in j:
            hl = M.hull(deck, sum(c["lands"].values()), facts, set(facts), ords)
            assert [[o[1], o[2], dict(sorted(o[0].items()))] for o in hl] == j["hull"], c["deck"]
