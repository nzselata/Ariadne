"""Which cards does a manual value reset send back to their prior, and with what record? Resets the named an46d cards'
card values to their prior: mw = prior_w, vw = prior_vw, mr = 0, vr = its rarity's residual prior, published the same,
n = 0. Everything it replaces is copied first to data/az/an46d/pre_<tag>_reset/ (refused if that exists: a reset runs
once); the value file records the reset with its why.

    .venv/Scripts/python.exe -m tools.reset_cards --cards cards.json --tag <tag> --why "..."
    .venv/Scripts/python.exe -m tools.reset_cards --rebuild --gen <gen> [--sets FDN]   # then the index, matrix, universe
    (--work / --universe name another run; the default is data/az/an46d)

--measured T (card<TAB>drawn<TAB>wwd, e.g. tools/focus_wwd --out): a card whose PLAY CHANGED (the engine now searches
what it did not) keeps none of its old evidence, which measured play the engine no longer makes: it is reset to its
prior as above and then the new measurement is folded in by the filter's own step (card_value_filter.kalman_step, noise
c^2/drawn with the filter's c), into the wwd estimate and the residual estimate (the measurement less the card's
feature prediction), and published at once. So the card moves as far from its prior as the new evidence is precise.

--since-gen G: the same reset, for a card whose play changed at generation G while the run went on: its evidence from G
on is the new play's, so it is refolded generation by generation from the run's own histories (wwd_history.tsv,
gih_history.tsv), each by the filter's own step (its drift q between generations, noise c^2/drawn), into wwd, GIH and
both residuals, and published at once. The older generations' evidence is what is dropped. The pair table drops the
same games by its own file (<work>/pairs/since.tsv, pair_drawn_value.read_since).
"""
import argparse
import json
import shutil
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import card_value_filter as cvf      # noqa: E402


ap = argparse.ArgumentParser()
ap.add_argument("--cards", type=Path, help="a JSON list of card names")
ap.add_argument("--tag", help="the backup directory's tag: data/az/an46d/pre_<tag>_reset/")
ap.add_argument("--why", help="recorded with the reset in the value file")
ap.add_argument("--rebuild", action="store_true", help="rebuild the card index, matrix and draft universe")
ap.add_argument("--measured", type=Path, default=None,
                help="card<TAB>drawn<TAB>wwd: fold each reset card's new measurement in after the reset (docstring)")
ap.add_argument("--since-gen", type=int, default=None,
                help="refold each reset card's wwd and GIH from this generation's evidence on (docstring)")
ap.add_argument("--gen", type=int, help="the generation the rebuild is for (the loop's next)")
ap.add_argument("--sets", default="M10,M11,M12,M13,M14,M15",
                help="--rebuild: the run's sets, as its loop names them (the draft universe is built for these)")
ap.add_argument("--work", type=Path, default=ROOT / "data/az/an46d", help="the run's work dir (its value filter)")
ap.add_argument("--universe", type=Path, default=ROOT / "data/az/an46d_universe", help="the run's universe dir")
# --rebuild re-exports the judge from a .pt beside its .bin (and a trained pilot), stamping the new matrix: name the
# ones THIS run plays with, or a shared judge is overwritten with another run's card index
ap.add_argument("--frozen-pilot", default=str(ROOT / "checkpoints/an46d_pilot/gen027.bin"),
                help="--rebuild: the run's frozen pilot (never re-exported)")
ap.add_argument("--solver-value", type=Path, default=ROOT / "data/az/an46_draft/judge/judge_jc2.bin",
                help="--rebuild: the run's judge; re-exported only when a .pt sits beside it")
ap.add_argument("--frozen-pilot-matrix", type=Path, default=None,
                help="--rebuild: the frozen pilot's own matrix (phase4_loop --frozen-pilot-matrix), whose paired index "
                     "the pilot and judge are checked against")
a = ap.parse_args()
WORK, UNI = a.work, a.universe

if a.rebuild:
    from tools import phase4_loop               # noqa: E402
    ns = types.SimpleNamespace(work=WORK, universe_dir=UNI, cube=None, frozen_pilot=a.frozen_pilot,
                               frozen_pilot_matrix=a.frozen_pilot_matrix, solver_value=a.solver_value,
                               solver_refit=False)
    out = phase4_loop.rebuild_representation(ns, a.sets.split(","), a.gen,
                                             WORK / "card_residual.tsv", time.time())
    print("representation rebuilt:", out, flush=True)
    raise SystemExit(0)

cards = json.loads(a.cards.read_text(encoding="utf-8"))
if a.since_gen is not None and a.measured is not None:
    raise SystemExit("--measured and --since-gen are two sources of the new evidence: give one")


def history_since(path: Path, gen: int) -> list[tuple[str, dict]]:
    """The history's generations from `gen` on, in order: (tag, {card: (draws, win_sum)})."""
    import re
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        t, n, k, w = line.split("\t")
        m = re.match(r"g(\d+)", t)
        if m and int(m.group(1)) >= gen:
            out.setdefault(t, {})[n] = (float(k), float(w))
    return sorted(out.items(), key=lambda kv: int(re.match(r"g(\d+)", kv[0]).group(1)))


since_w = since_g = None
if a.since_gen is not None:
    since_w = history_since(WORK / "wwd_history.tsv", a.since_gen)
    since_g = history_since(WORK / "gih_history.tsv", a.since_gen) if (WORK / "gih_history.tsv").exists() else []
    if not since_w:
        raise SystemExit(f"wwd_history.tsv holds no generation from g{a.since_gen:03d} on")
    missing = [nm for nm in cards if not any(nm in d for _, d in since_w)]
    if missing:
        raise SystemExit(f"no draws of {missing} from g{a.since_gen:03d} on: a card reset for changed play needs its "
                         f"new evidence")
measured = {}
if a.measured is not None:
    for line in a.measured.read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 3 and f[0]:
            measured[f[0]] = (float(f[1]), float(f[2]))
    missing = [nm for nm in cards if nm not in measured or measured[nm][0] <= 0]
    if missing:
        raise SystemExit(f"--measured holds no draws for {missing}: a card reset for changed play needs its new evidence")
bak = WORK / f"pre_{a.tag}_reset"
if bak.exists():
    raise SystemExit(f"{bak} exists: this reset already ran (restore from it first to run again)")
bak.mkdir()
for p in [WORK / f for f in ("value_filter.json", "wwd.tsv", "card_residual.tsv", "card_residual.tsv.scale",
                             "wwd_filter.tsv", "card_gih.tsv", "card_gih.tsv.scale", "wwd_build.tsv")] + [UNI / f for f in ("card_index.txt", "card_matrix.bin",
                                                                     "draft_universe.bin")]:
    if p.exists():
        shutil.copy2(p, bak / (("uni_" if p.parent == UNI else "") + p.name))
print(f"backed up to {bak}", flush=True)

st = json.loads((WORK / "value_filter.json").read_text(encoding="utf-8"))
tau_default = sorted(st["tau_r"].values())[len(st["tau_r"]) // 2] if st.get("tau_r") else 0.02
for nm in cards:
    c = st["cards"][nm]
    tau = st["tau_r"].get(c["rar"], tau_default)
    old = (c["pw"], c["n"])
    c.update({"mw": c["prior_w"], "vw": c["prior_vw"], "mr": 0.0, "vr": tau * tau, "pw": c["prior_w"], "pr": 0.0,
              "n": 0.0})
    print(f"  reset {nm}: published {old[0]:+.4f} on {old[1]:.0f} draws -> prior {c['prior_w']:+.4f}", flush=True)
    if "gih" in st and "mg" in c:
        # its GIH (and GIH residual) back to the prior a card with no evidence holds (card_value_filter.fold_gih)
        v0 = st["gih"]["prior_sd"] ** 2
        print(f"    GIH: published {c.get('pg', 0.0):+.4f} on {c.get('ng', 0.0):.0f} draws -> 0", flush=True)
        c.update({"mg": 0.0, "vg": v0, "ng": 0.0, "mgr": 0.0, "vgr": v0, "pg": 0.0, "pgr": 0.0})
    if nm in measured:
        k, x = measured[nm]
        r = st["c"] ** 2 / k
        c["mw"], c["vw"] = cvf.kalman_step(c["mw"], c["vw"], 0.0, x, r)
        if nm in st["pred"]:
            c["mr"], c["vr"] = cvf.kalman_step(c["mr"], c["vr"], 0.0, x - st["pred"][nm], r)
        c["n"], c["pw"], c["pr"] = k, c["mw"], c["mr"]
        print(f"    folded {x:+.4f} on {k:.0f} draws (se {r ** 0.5:.4f}): published {c['pw']:+.4f} "
              f"(se {c['vw'] ** 0.5:.4f}), residual {c['pr']:+.4f}", flush=True)
    if since_w is not None:
        # every generation from the cut, in order, through the filter's own step: drift q, then the generation's
        # measurement when the card was drawn (a generation without its draws still drifts)
        n_w = 0.0
        for _, d in since_w:
            k, w = d.get(nm, (0.0, 0.0))
            x, r = (w / k, st["c"] ** 2 / k) if k > 0 else (None, None)
            c["mw"], c["vw"] = cvf.kalman_step(c["mw"], c["vw"], st["q"], x, r)
            if nm in st["pred"]:
                c["mr"], c["vr"] = cvf.kalman_step(c["mr"], c["vr"], st["q"], None if x is None else x - st["pred"][nm],
                                                   r)
            n_w += k
        c["n"], c["pw"], c["pr"] = n_w, c["mw"], c["mr"]
        print(f"    refolded {len(since_w)} generations from g{a.since_gen:03d} ({n_w:.0f} draws): published "
              f"{c['pw']:+.4f} (se {c['vw'] ** 0.5:.4f}), residual {c['pr']:+.4f}", flush=True)
        if "gih" in st and since_g:
            gq, gp = st["gih"]["q"], st["gih"]["pred"]
            for _, d in since_g:
                k, w = d.get(nm, (0.0, 0.0))
                x, r = (w / k, cvf.GIH_C ** 2 / k) if k > 0 else (None, None)
                c["mg"], c["vg"] = cvf.kalman_step(c["mg"], c["vg"], gq, x, r)
                if nm in gp:
                    c["mgr"], c["vgr"] = cvf.kalman_step(c["mgr"], c["vgr"], gq, None if x is None else x - gp[nm], r)
                c["ng"] += k
            c["pg"], c["pgr"] = c["mg"], c["mgr"]
            print(f"    GIH refolded {len(since_g)} generations ({c['ng']:.0f} draws): published {c['pg']:+.4f} "
                  f"(se {c['vg'] ** 0.5:.4f}), residual {c['pgr']:+.4f}", flush=True)
st.setdefault("manual_resets", []).append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "cards": cards, "why": a.why,
                                           **({"measured": str(a.measured), "folded": {nm: measured[nm] for nm in cards}}
                                              if measured else {}),
                                           **({"since_gen": a.since_gen} if a.since_gen is not None else {})})
(WORK / "value_filter.json").write_text(json.dumps(st), encoding="utf-8")
cvf.write_outputs(WORK, st)
if "gih" in st:
    cvf.write_gih_outputs(WORK, st)
with open(WORK / "value_filter.log", "a", encoding="utf-8") as f:
    f.write(f"manual reset {time.strftime('%Y-%m-%d %H:%M:%S')}: {', '.join(cards)} set to their prior"
            + (f" and {a.measured} folded in" if measured else "")
            + (f" and refolded from g{a.since_gen:03d}" if a.since_gen is not None else "") + f" ({a.why})\n")
print("value file reset; run with --rebuild before the loop resumes", flush=True)
