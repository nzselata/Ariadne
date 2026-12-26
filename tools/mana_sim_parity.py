"""Does forge.azbridge.ManaSim compute exactly what tools/mana_solver.py (the reference) computes? Run the Java simulation
on fixed decks, diff it against the Python reference, and record the Java output as the fixture
tests/test_mana_sim_parity.py replays without a JVM.

    python -m tools.mana_sim_parity            # diff and rewrite tests/fixtures/mana_sim_parity.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import mana_solver as M  # noqa: E402
from tools.constructed_build import FORGE, java_cmd  # noqa: E402

FACTS = ROOT / "data/constructed/std_frf_2015/land_facts.tsv"
FIXTURE = ROOT / "tests/fixtures/mana_sim_parity.json"
# a human Jeskai list (three colours, painlands, fetches, tri-lands, temples) and a mono-black league deck
DECKS = [ROOT / "data/constructed/std_frf_2015/dck/d0006.dck",
         ROOT / "checkpoints/constructed_build/frfcold3/league/g008_29_2.dck",
         # a three-colour list whose curve teacher pays well over the life cap: exercises the capped solve
         ROOT / "data/constructed/std_frf_2015/dck/d0141.dck",
         # a heavy-devotion league deck playing Nykthos: exercises the devotion activation
         ROOT / "checkpoints/constructed_build/frfcold4/league/g002_6_3.dck",
         # a human red-white list with 4 Chained to the Rocks: exercises the land-type need (a Mountain on the field)
         ROOT / "data/constructed/std_frf_2015/dck/d0016.dck",
         # a mono-white list with Chained to the Rocks and only Plains: the teacher must offer Mountains it has no pip for
         ROOT / "tests/fixtures/decks/mono_white_chained.dck",
         # a human Abzan list with Urborg (every land a Swamp), fetches and Sandsteppe Citadel: exercises the granted type
         ROOT / "data/constructed/std_frf_2015/dck/d1078.dck"]
SAMPLES = 24
SEED = 7


def case(deck_path: Path, facts: dict, cat: dict) -> dict:
    lands, spells = M.split_deck(M.read_dck(deck_path), facts)
    costs = {}
    for n, q in spells.items():
        mv, pips = M.spell_cost(cat.get(n, "").split("|")[0])
        costs[n] = (q, mv, list(pips), int(M.is_permanent(cat.get(n, ""))), M.land_needs(cat.get(n, "")),
                    *M.spell_yard(cat.get(n, "")), *M.spell_top(cat.get(n, "")))
    return {"deck": deck_path.name, "lands": dict(sorted(lands.items())), "costs": costs}


def python_out(c: dict, facts: dict) -> dict:
    deck = M.Deck.from_costs({n: (v[0], v[1], tuple(v[2]), *v[3:]) for n, v in c["costs"].items()})
    ords = M.orders(SAMPLES, SEED)
    own = deck.evaluate(c["lands"], facts, ords)
    opts = M.teachers(deck, sum(c["lands"].values()), facts, set(facts), ords)
    feats = M.features(deck, opts[0][0], facts, sorted(facts), ords)
    hl = M.hull(deck, sum(c["lands"].values()), facts, set(facts), ords)
    return {"own": list(own), "teacher": {n: [o[1], o[2]] for n, o in zip(M.TEACHERS, opts)},
            "hull": [[o[1], o[2], dict(sorted(o[0].items()))] for o in hl],
            "base": {n: dict(sorted(o[0].items())) for n, o in zip(M.TEACHERS, opts)},
            "delta": {n: [v[0], v[1]] for n, v in feats.items()}}


def java_out(c: dict) -> dict:
    with tempfile.TemporaryDirectory() as td:
        sp, ld = Path(td) / "spells.tsv", Path(td) / "lands.tsv"
        sp.write_text("".join(f"{n}\t{v[0]}\t{v[1]}\t" + "\t".join(str(x) for x in v[2])
                              + "".join(f"\t{x}" for x in v[3:]) + "\n"
                              for n, v in sorted(c["costs"].items())), encoding="utf-8")
        ld.write_text("".join(f"{n}\t{q}\n" for n, q in c["lands"].items()), encoding="utf-8")
        cmd = java_cmd("forge.azbridge.ManaSim", {}) + [str(FACTS), str(sp), str(ld), str(SAMPLES), str(SEED)]
        r = subprocess.run(cmd, cwd=FORGE, capture_output=True, text=True, check=True)
    out = {"delta": {}, "teacher": {}, "base": {}, "hull": []}
    for line in r.stdout.splitlines():
        f = line.split("\t")
        if f[0] == "own":
            out["own"] = [int(f[1]), int(f[2])]
        elif f[0] == "teacher":
            out["teacher"][f[1]] = [int(f[2]), int(f[3])]
        elif f[0] == "base":
            out["base"][f[1]] = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in f[2:]}
        elif f[0] == "hull":
            out["hull"].append([int(f[2]), int(f[3]), {kv.split("=")[0]: int(kv.split("=")[1]) for kv in f[4:]}])
        elif f[0] == "delta":
            out["delta"][f[1]] = [int(f[2]), int(f[3])]
    return out


def main() -> None:
    facts = M.read_facts(FACTS)
    cat = M.load_catalog()
    cases, bad = [], 0
    for d in DECKS:
        c = case(d, facts, cat)
        j = java_out(c)
        p = python_out(c, facts)
        same = all(j[k] == p[k] for k in ("own", "teacher", "base", "hull", "delta"))
        print(f"{d.name}: {'EXACT' if same else 'DIFFERENT'} | own {j['own']} vs {p['own']} | teacher {j['teacher']} vs "
              f"{p['teacher']}", flush=True)
        if not same:
            bad += 1
            for k in ("own", "teacher", "base", "hull"):
                if j[k] != p[k]:
                    print(f"  {k}: java {j[k]}\n  {' ' * len(k)}  python {p[k]}", flush=True)
            for n in sorted(set(j["delta"]) | set(p["delta"])):
                if j["delta"].get(n) != p["delta"].get(n):
                    print(f"  delta {n}: java {j['delta'].get(n)} python {p['delta'].get(n)}", flush=True)
        cases.append({**c, "java": j})
    if bad:
        raise SystemExit(f"{bad} of {len(DECKS)} decks differ: fixture NOT written")
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps({"samples": SAMPLES, "seed": SEED, "facts": str(FACTS.relative_to(ROOT)),
                                   "cases": cases}, indent=1), encoding="utf-8")
    print(f"all {len(DECKS)} decks exact; fixture -> {FIXTURE}", flush=True)


if __name__ == "__main__":
    main()
