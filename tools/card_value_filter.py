"""What is each card's win-when-drawn NOW, and what should the drafter be shown of it this generation?

Two per-card values reach the drafter: the win-when-drawn table (a training target: wwd.tsv) and the
residual (an INPUT column of the card matrix: card_residual.tsv, the part of wwd its features cannot
predict). Both used to be rebuilt every generation from a 0.8-decayed average, which gave one
generation's draws a fifth of the weight. One generation's per-card estimate is mostly sampling noise,
so each refresh re-drew a noise-sized change for every card, and because the drafter leans hard on the
residual column, the refresh moved its picks more than its own training step did.

This replaces that with an estimate that moves in proportion to evidence, and a publication rule that
moves what the drafter sees slowly and boundedly:

  ESTIMATE  a Kalman filter per card. Each generation's raw mean is a measurement with variance
            c^2/n (c re-measured each generation by split-half on the last two generations' draws); the
            true value may drift q per generation. A card drawn often moves quickly on consistent
            evidence; one drawn rarely barely moves on one generation, but its estimate still sharpens
            as its draws accumulate. Two filters share the data: WWD (prior: its rarity's mean) and
            RESIDUAL (the same draws minus a FROZEN feature prediction; prior 0), so a thin card's
            residual shrinks toward "the features are right", not toward its rarity.

  PUBLISH   the published value is the estimate once it has caught up. Until then (the resume starts
            every card at the values the resumed nets were trained on) each generation moves it a
            quarter of the way, and the residual's steps are scaled down if the drafter's picks would
            move more than --budget-pp (measured: the same drafter scored on this generation's packs
            through the old and the candidate matrix). No dead band: a gate would park a card up to
            z standard errors from its estimate indefinitely.

*** THE FEATURE PREDICTION IS REFIT ONLY WHEN THE CARD FEATURES CHANGE (--refit), NEVER ON A SCHEDULE. ***
Every consumer of the residual also sees the card's features, and the prediction is a fixed function of them, so a
refit carries no information: it only moves value between the prediction and the residual, which re-scales the
consumers' inputs for nothing. When the features do change, the refit's re-centring is PUBLISHED AT ONCE -- the
published residual moves with the estimate -- so the whole shift lands in one generation and every consumer (drafter,
builders, pilot, anchors) is distilled across it once. Sent through the gradual catch-up instead, the shift reached
the nets over several generations after the distillation, undistilled. The catch-up is for evidence only.
The residual column's normalisation scale is PINNED (written beside card_residual.tsv), so no refresh rescales
every card.

Every generation's per-card draws are appended to wwd_history.tsv; c and q are logged.

    .venv/Scripts/python.exe -m tools.card_value_filter init   --work data/az/p5r --start-wwd W --start-residual R --seed-gens g041,g042
    .venv/Scripts/python.exe -m tools.card_value_filter update --work data/az/p5r --gen 43 [--drafter D --budget-pp 1.2]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
STATE = "value_filter.json"
HIGH = ("rare", "mythic")


def log(msg: str) -> None:
    print(msg, flush=True)


def read_tsv(p: Path) -> dict[str, float]:
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            name, _, v = line.partition("\t")
            try:
                out[name] = float(v.split("\t")[0])
            except ValueError:
                pass
    return out


def read_residual(p: Path) -> dict[str, float]:
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 2:
                try:
                    out[f[0]] = float(f[1])
                except ValueError:
                    pass
    return out


def rarities() -> dict[str, str]:
    out = {}
    for line in (ROOT / "data" / "card_rarity.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 2:
            out[f[0].strip()] = f[1].strip()
    return out


# ------------------------------------------------------------------ the filter (pure; tested)

def kalman_step(m: float, v: float, q: float, x: float | None, r: float | None) -> tuple[float, float]:
    """One generation: drift (v += q), then, if the card was drawn, fold in measurement x of variance r."""
    v = v + q
    if x is None or r is None or not math.isfinite(r) or r <= 0:
        return m, v
    k = v / (v + r)
    return m + k * (x - m), (1.0 - k) * v


def q_for_half_life(c: float, n_typ: float, half_life: float) -> float:
    """Drift variance q at which a card drawn n_typ times a generation moves halfway to a new level in
    `half_life` generations: the steady-state gain K solves (1-K)^h = 1/2, and K^2 r / (1-K) = q."""
    k = 1.0 - 0.5 ** (1.0 / half_life)
    r = c * c / max(n_typ, 1.0)
    return k * k * r / (1.0 - k)


def publish_step(pub: float, target: float, se: float, frac: float, min_step: float) -> float:
    """Move a published value toward its estimate: all the way once within one SE, else `frac` of the
    remaining gap (at least `min_step`, never past the target)."""
    gap = target - pub
    if abs(gap) <= se:
        return target
    step = max(abs(gap) * frac, min_step)
    return pub + math.copysign(min(step, abs(gap)), gap)


def split_half_c(a: dict, b: dict, min_n: int = 50) -> float | None:
    """The per-draw noise scale c from two independent generations: their covariance across cards is the
    true between-card variance, so the rest of one generation's variance is noise, scaled by 1/n."""
    ks = [k for k in a if k in b and a[k][0] >= min_n and b[k][0] >= min_n]
    if len(ks) < 100:
        return None
    xa = np.array([a[k][1] / a[k][0] for k in ks])
    xb = np.array([b[k][1] / b[k][0] for k in ks])
    cov = float(np.cov(xa, xb)[0, 1])
    noise = float(xa.var(ddof=1)) - cov
    inv_n = float(np.mean([1.0 / a[k][0] for k in ks]))
    if noise <= 0 or inv_n <= 0:
        return None
    return math.sqrt(noise / inv_n)


# ------------------------------------------------------------------ features: the frozen prediction

def fit_prediction(targets: dict[str, float], precision: dict[str, float], min_n: float) -> dict[str, float]:
    """A ridge from the card's script features to its wwd, fitted on well-measured cards, predicting EVERY
    card in the feature matrix. Lambda by 5-fold out-of-fold R^2."""
    from mtg_az.embeddings import ACTIVE_EMBED_MATRIX
    from tools.build_card_residual import read_matrix
    idx, mat = read_matrix(Path(ACTIVE_EMBED_MATRIX))
    # a multi-face card's row is named "front // back"; the draw logs and the filter name it by its front face, as the
    # card index does (every face resolves to the one row), so the front face is an alias here too
    for full in [n for n in idx if " // " in n]:
        idx.setdefault(full.split(" // ")[0], idx[full])
    fit = [n for n in targets if precision.get(n, 0.0) >= min_n and n.lower() in idx]
    # *** A FIT ON TOO FEW CARDS IS NOT A FIT. *** The first fit of a fresh run (phase4_loop --value-refit-at) comes
    # after a few generations; if too few cards have min_n effective draws by then, stop here, loudly, rather than
    # publish a prediction fitted to a handful of cards (the loop stops on this exit, and a relaunch with a later
    # --value-refit-at fixes it).
    if len(fit) < 50:
        raise SystemExit(f"feature prediction: only {len(fit)} cards have >= {min_n:g} effective draws (need 50); "
                         f"refit later (phase4_loop --value-refit-at)")
    X = np.column_stack([np.stack([mat[idx[n.lower()]] for n in fit]).astype(np.float64), np.ones(len(fit))])
    y = np.array([targets[n] for n in fit])
    rng = np.random.default_rng(0)
    order = rng.permutation(len(fit))
    folds = np.array_split(order, 5)
    best = None
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        oof = np.zeros(len(fit))
        for f in folds:
            tr = np.setdiff1d(order, f)
            w = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ y[tr])
            oof[f] = X[f] @ w
        r2 = 1.0 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if best is None or r2 > best[0]:
            best = (r2, lam)
    w = np.linalg.solve(X.T @ X + best[1] * np.eye(X.shape[1]), X.T @ y)
    log(f"  feature prediction refit on {len(fit)} cards: lambda {best[1]}, out-of-fold R2 {best[0]:+.3f}")
    names = {}
    for n in targets:
        if n.lower() in idx:
            names[n] = float(np.append(mat[idx[n.lower()]].astype(np.float64), 1.0) @ w)
    return names


# ------------------------------------------------------------------ outputs

def column_scale(residual: dict[str, float]) -> float:
    """The residual column's normalisation as export_card_matrix.append_residual computes it: the sd of
    the nonzero values over the cards the card index knows."""
    known = set()
    for line in (ROOT / "data" / "card_index.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            known.add(line.split("\t", 1)[1].strip().strip('"').lower())
    v = np.array([x for n, x in residual.items() if n.strip().lower() in known and x != 0.0])
    return float(v.std()) if v.size and float(v.std()) > 1e-9 else 1.0


def read_tsv_values(p: Path) -> dict:
    """name -> float from a two-column TSV (wwd.tsv, wwd_neff.tsv); lines that do not parse are skipped."""
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        nm, _, v = line.partition("\t")
        try:
            out[nm] = float(v.split("\t")[0])
        except ValueError:
            pass
    return out


def measured_cards(work: Path, min_neff: float) -> dict:
    """name -> whether its published wwd is well measured: n_eff >= min_neff in wwd_neff.tsv AND the value filter's
    own draws >= min_neff. *** BOTH. *** wwd_neff.tsv comes from the raw draw log, which still counts the draws a manual
    reset discarded (tools/reset_cards.py sets the filter's n to 0 and the value to its prior), so on its own it
    rates a reset card as well measured at its prior. A normal card passes both: its draws are at least its n_eff."""
    neff = read_tsv_values(work / "wwd_neff.tsv") if (work / "wwd_neff.tsv").exists() else {}
    st = json.loads((work / "value_filter.json").read_text(encoding="utf-8")) if (work / "value_filter.json").exists() \
        else {"cards": {}}
    return {n: neff.get(n, 0.0) >= min_neff and st["cards"].get(n, {}).get("n", 0.0) >= min_neff for n in neff}


def write_build_values(work: Path, out: Path, min_neff: float) -> Path:
    """The forced shape pass's value table (NetBuilder.shapePass, -Daz.buildwwdtable): "name TAB wwd TAB measured TAB
    colour" for every card of the published wwd table, measured by measured_cards. Written whole, then renamed into place.

    *** TWO VALUES: wwd RANKS CARDS INSIDE THE DECK'S COLOURS, colour CHOOSES THE COLOURS. *** wwd is a within-deck
    contrast (drawn vs not drawn in the same deck), the right comparison between two cards of one colour pair. GIH is the
    result of the decks that drew a card: across decks it carries how strong an archetype is, which wwd cannot see, but
    inside one pair it mostly carries which versions of the deck a card lands in. So colour = wwd + beta x GIH
    (wwd_build.tsv) only counts a pool's good cards per colour; the fill, the pair and partner terms and the joint search
    rank by wwd. A run without GIH writes wwd in both. A reader of the old three-column table takes its one value for
    both jobs, which is how that table was built with."""
    wwd = read_tsv_values(work / "wwd.tsv")
    colour = read_tsv_values(work / "wwd_build.tsv") if (work / "wwd_build.tsv").exists() else wwd
    if set(colour) != set(wwd):
        raise SystemExit(f"{work}: wwd_build.tsv and wwd.tsv name different cards "
                         f"({len(set(colour) ^ set(wwd))} differ): one value table must cover both")
    meas = measured_cards(work, min_neff)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("name\twwd\tmeasured\tcolour\n" + "".join(f"{n}\t{v:.6f}\t{1 if meas.get(n) else 0}\t{colour[n]:.6f}\n"
                                                             for n, v in sorted(wwd.items())), encoding="utf-8")
    tmp.replace(out)
    return out


def write_outputs(work: Path, st: dict, residual_path: Path | None = None) -> None:
    cards = st["cards"]
    (work / "wwd.tsv").write_text(
        "\n".join(f"{n}\t{c['pw']:.6f}" for n, c in sorted(cards.items())), encoding="utf-8")
    rp = residual_path or (work / "card_residual.tsv")
    with open(rp, "w", encoding="utf-8") as f:
        f.write("card\tresidual\traw_residual\tgames\thas_support\n")
        for n, c in sorted(cards.items()):
            f.write(f"{n}\t{c['pr']:.6f}\t{c['mr']:.6f}\t{c['n']:.0f}\t{1 if c['n'] > 0 else 0}\n")
    rp.with_name(rp.name + ".scale").write_text(repr(st["res_scale"]), encoding="utf-8")
    if residual_path is None:
        write_gih_outputs(work, st)
    with open(work / "wwd_filter.tsv", "w", encoding="utf-8") as f:
        f.write("card\trarity\tdraws\twwd_est\twwd_se\twwd_published\tresidual_est\tresidual_se\t"
                "residual_published\tfeature_prediction\n")
        for n, c in sorted(cards.items()):
            f.write(f"{n}\t{c['rar']}\t{c['n']:.0f}\t{c['mw']:.6f}\t{math.sqrt(c['vw']):.6f}\t{c['pw']:.6f}\t"
                    f"{c['mr']:.6f}\t{math.sqrt(c['vr']):.6f}\t{c['pr']:.6f}\t{st['pred'].get(n, 0.0):.6f}\n")


GIH_C = 0.5          # the sd of one game's result: GIH's per-draw noise is known, not measured


def write_gih_outputs(work: Path, st: dict) -> None:
    """card_gih.tsv (published GIH and GIH residual, the matrix's two GIH columns; then the estimates and draws), its
    PINNED scales (card_gih.tsv.scale), and wwd_build.tsv: published wwd + beta x published GIH, the value that chooses
    a deck's colours (write_build_values' colour column), never the one that ranks cards inside them. Nothing when the
    run has no GIH state (gih-init)."""
    g = st.get("gih")
    if not g:
        return
    cards = st["cards"]
    with open(work / "card_gih.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("card\tgih\tgih_residual\tgih_est\tgih_residual_est\tgih_draws\n")
        for n, c in sorted(cards.items()):
            if "pg" in c:
                f.write(f"{n}\t{c['pg']:.6f}\t{c['pgr']:.6f}\t{c['mg']:.6f}\t{c['mgr']:.6f}\t{c['ng']:.0f}\n")
    (work / "card_gih.tsv.scale").write_text(f"{g['scale'][0]!r}\t{g['scale'][1]!r}", encoding="utf-8")
    b = float(g.get("beta", 0.0))
    (work / "wwd_build.tsv").write_text(
        "\n".join(f"{n}\t{c['pw'] + b * c.get('pg', 0.0):.6f}" for n, c in sorted(cards.items())), encoding="utf-8")


def gih_stats(gen_dir: Path) -> dict[str, tuple[float, float]]:
    from tools.card_play_rates import scan_gih
    return {n: (v[0], v[1]) for n, v in scan_gih(gen_dir).items()}


def summed(per_dir: list[dict[str, tuple[float, float]]]) -> dict[str, tuple[float, float]]:
    """Per-card (draws, win sum) of several directories as one measurement. *** EACH DIRECTORY IS SCANNED ON ITS OWN. ***
    A collection's chunks reuse pod numbers, and deck_names keys a decklist by pod<P>s<S>, so one folder over all of
    them would resolve a chunk's draws against another chunk's deck; both estimators are sums over seat-games within
    a deck, so adding the per-chunk sums is the pooled estimate exactly."""
    out: dict[str, list[float]] = {}
    for d in per_dir:
        for n, (k, s_) in d.items():
            acc = out.setdefault(n, [0.0, 0.0])
            acc[0] += k
            acc[1] += s_
    return {n: (k, s_) for n, (k, s_) in out.items()}


def fold_gih(st: dict, stats: dict, publish: bool, frac: float, min_step: float) -> dict:
    """One generation into the GIH filters (GIH, and GIH less its frozen feature prediction), like wwd's; with publish,
    each published value moves toward its estimate as wwd's does. Returns the proposed published values (pg, pgr)."""
    g, cards = st["gih"], st["cards"]
    if stats:
        g["n_typ"] = float(np.median([k for k, _ in stats.values()]))
    g["q"] = q_for_half_life(GIH_C, g["n_typ"], st["half_life"])
    for n, (k, s_) in stats.items():
        cards.setdefault(n, {"rar": "?", "n": 0.0, "mw": 0.0, "vw": 0.03 ** 2, "mr": 0.0, "vr": 0.03 ** 2, "pw": 0.0,
                             "pr": 0.0, "prior_w": 0.0, "prior_vw": 0.03 ** 2})
    for n, cd in cards.items():
        cd.setdefault("mg", 0.0); cd.setdefault("vg", g["prior_sd"] ** 2); cd.setdefault("ng", 0.0)
        cd.setdefault("mgr", 0.0); cd.setdefault("vgr", g["prior_sd"] ** 2)
        cd.setdefault("pg", 0.0); cd.setdefault("pgr", 0.0)
        k, s_ = stats.get(n, (0.0, 0.0))
        x = s_ / k if k > 0 else None
        r = GIH_C * GIH_C / k if k > 0 else None
        cd["mg"], cd["vg"] = kalman_step(cd["mg"], cd["vg"], g["q"], x, r)
        if n in g["pred"]:
            cd["mgr"], cd["vgr"] = kalman_step(cd["mgr"], cd["vgr"], g["q"], None if x is None else x - g["pred"][n], r)
        cd["ng"] += k
    if not publish:
        return {}
    return {n: (publish_step(cd["pg"], cd["mg"], math.sqrt(cd["vg"]), frac, min_step),
                publish_step(cd["pgr"], cd["mgr"], math.sqrt(cd["vgr"]), frac, min_step)) for n, cd in cards.items()}


def fit_gih_beta(gen_dir, cards: dict) -> dict:
    """*** HOW MUCH OF GIH THE BUILDER SHOULD ADD TO wwd, FROM OUR OWN GAMES. *** Per seat-game, the result on the sum of
    the published wwd and the sum of the published GIH of the spells drawn by GIH's game turn (least squares with an
    intercept). wwd is measured within the deck, so across decks it misses what GIH carries (a strong archetype); the
    ratio of the two slopes is GIH's worth in wwd's units, beta. Nothing usable (wwd not positive) gives beta 0.
    gen_dir: one directory or a list of them, each resolved against its own decklists (see summed)."""
    import csv
    from tools.card_play_rates import GIH_TURN, deck_names, drawn_names
    dirs = list(gen_dir) if isinstance(gen_dir, (list, tuple)) else [gen_dir]
    pairs = []
    for gd in dirs:
        logs = sorted(gd.glob("s*/draw_log.tsv")) or ([gd / "draw_log.tsv"] if (gd / "draw_log.tsv").exists() else [])
        decks_gd = deck_names(gd)
        pairs += [(lg, decks_gd) for lg in logs]
    X, y = [], []
    for lg, decks in pairs:
        with lg.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                deck = decks.get(row.get("deck", "?"))
                if deck is None:
                    continue
                kept = []
                for x in (row.get("drawn_t") or "").split("|"):
                    nm, _, t = x.rpartition("@")
                    if nm and t.lstrip("-").isdigit() and int(t) <= GIH_TURN:
                        kept.append(nm)
                names, _ = drawn_names("|".join(kept) + "|", deck)
                cs = [cards[n] for n in names if n in cards and "pg" in cards[n]]
                X.append((1.0, sum(c["pw"] for c in cs), sum(c["pg"] for c in cs)))
                y.append(float(row["won"]))
    if len(y) < 1000:
        return {"beta": 0.0, "games": len(y), "why": "too few games"}
    X, y = np.array(X), np.array(y)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    cov = np.linalg.inv(X.T @ X) * float(res @ res) / (len(y) - 3)
    out = {"games": len(y), "b_wwd": float(b[1]), "b_gih": float(b[2]), "se_wwd": float(math.sqrt(cov[1, 1])),
           "se_gih": float(math.sqrt(cov[2, 2]))}
    out["beta"] = float(max(0.0, b[2] / b[1])) if b[1] > 0 else 0.0
    return out


def append_history(work: Path, tag: str, stats: dict) -> None:
    p = work / "wwd_history.tsv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8") as f:
        if new:
            f.write("gen\tcard\tdraws\twin_sum\n")
        for n, (k, s) in sorted(stats.items()):
            f.write(f"{tag}\t{n}\t{k:.0f}\t{s:.6f}\n")


def read_history(work: Path) -> dict[str, dict[str, tuple[float, float]]]:
    out: dict[str, dict] = {}
    p = work / "wwd_history.tsv"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines()[1:]:
            g, n, k, s = line.split("\t")
            out.setdefault(g, {})[n] = (float(k), float(s))
    return out


# ------------------------------------------------------------------ the pick-shift budget

def pick_shift_pp(drafter: Path, corpus_root: Path, universe: Path, old_matrix: Path, new_matrix: Path,
                  sets: list[str] = SETS) -> float:
    """sd (percentage points) of per-card mean pick probability when the same drafter reads this generation's
    packs through the new matrix instead of the old one."""
    import torch
    from tools.draft_rank_shift import load_drafter, mean_pick_prob
    from tools.draft_state import DraftBatcher, load_columns, load_universe
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_drafter(drafter, dev)
    u_old, u_new = load_universe(universe, old_matrix), load_universe(universe, new_matrix)
    diffs = []
    for sc in sets:
        # a multi-set generation writes <gen>/<SET>/d, a single-set one <gen>/d
        cd = corpus_root / sc / "d" if len(sets) > 1 else corpus_root / "d"
        if not (cd / "format.json").exists():
            continue
        cols = load_columns(cd)
        fmt = json.loads((cd / "format.json").read_text())
        n = len(np.asarray(cols["pod"]).ravel())
        uo, un = u_old[fmt["set"]], u_new[fmt["set"]]
        to, so = mean_pick_prob(net, DraftBatcher(cols, fmt, uo, dev), n, uo.names, len(uo.names), 256, dev)
        tn, sn = mean_pick_prob(net, DraftBatcher(cols, fmt, un, dev), n, un.names, len(un.names), 256, dev)
        for i in range(len(uo.names)):
            if so[i] >= 40:
                diffs.append(tn[i] / sn[i] - to[i] / so[i])
    return 100.0 * float(np.std(diffs)) if diffs else 0.0


def export_matrix(residual: Path, out_matrix: Path, card_index: Path, gih: Path | None = None,
                  position: Path | None = None) -> None:
    subprocess.run([sys.executable, "-m", "tools.export_card_matrix", "--residual", residual, "--out", out_matrix,
                    "--card-index", card_index, *(["--gih", gih] if gih else []),
                    *(["--position", position] if position else [])], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


# ------------------------------------------------------------------ commands

def cmd_init(a) -> None:
    """Resume: estimates from all live evidence, published values = what the resumed nets trained on. With --fresh, an
    empty state for a run with no history: every card enters at its first draws, from a prior of 0 with the default
    spread."""
    from tools.card_play_rates import shrink_wwd
    work = a.work
    if a.fresh:
        work.mkdir(parents=True, exist_ok=True)
        st = {"version": 1, "c": a.c_default, "q": 0.0, "n_typ": 150.0, "half_life": a.half_life, "gens": [],
              "pred": {}, "pred_gen": a.gen, "tau_r": {}, "cards": {}, "res_scale": a.res_scale,
              "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (work / STATE).write_text(json.dumps(st), encoding="utf-8")
        write_outputs(work, st)
        log(f"value filter initialised EMPTY in {work}: c {a.c_default}, half-life {a.half_life} gens, residual "
            f"column scale {a.res_scale!r}")
        return
    rar = rarities()
    live = json.loads((work / "draft_card_stats.json").read_text(encoding="utf-8"))["wwd"]
    hist = read_history(work)
    for tag in [t for t in a.seed_gens.split(",") if t] if a.seed_gens else []:
        if tag not in hist:
            from tools.card_play_rates import scan_wwd
            s = {n: (v[0], v[1]) for n, v in scan_wwd(work / tag).items()}
            append_history(work, tag, s)
            hist[tag] = s
    tags = sorted(hist)
    c = split_half_c(hist[tags[-2]], hist[tags[-1]]) if len(tags) >= 2 else None
    c = min(max(c if c else a.c_default, 0.2), 0.6)
    # The rarity prior (and the thin rare/mythic pool) from all live evidence, at the measured c.
    shr, raw, neff, prior = shrink_wwd(live, rar, c, 200)
    thin_mean = next((v[0] for g, v in prior.items() if "thin" in g), None)
    n_typ = float(np.median([k for k, _ in hist[tags[-1]].values()])) if tags else 150.0
    q = q_for_half_life(c, n_typ, a.half_life)
    start_w, start_r = read_tsv(a.start_wwd), read_residual(a.start_residual)
    # Feature prediction on the live estimates of well-measured cards; residual prior spread per rarity.
    pred = fit_prediction(raw, neff, a.ridge_min_n)
    tau_r = {}
    for r in ("common", "uncommon", "rare", "mythic"):
        ks = [n for n in raw if rar.get(n) == r and n in pred and neff[n] >= a.ridge_min_n]
        if len(ks) >= 20:
            x = np.array([raw[n] - pred[n] for n in ks])
            noise = float(np.mean([c * c / neff[n] for n in ks]))
            tau_r[r] = math.sqrt(max(float(x.var()) - noise, 0.005 ** 2))
    tau_r_default = float(np.median(list(tau_r.values()))) if tau_r else 0.02
    cards = {}
    for n in set(raw) | set(start_w) | set(start_r):
        r = rar.get(n, "?")
        pm, pt, _, _ = prior.get(r, prior.get("common"))
        n_eff = neff.get(n, 0.0)
        if thin_mean is not None and r in HIGH and n_eff < 200:
            pm = thin_mean
        mw, vw, mr, vr = pm, pt * pt, 0.0, tau_r.get(r, tau_r_default) ** 2
        if n in raw and n_eff > 0:
            rr = c * c / n_eff
            mw, vw = kalman_step(mw, vw, 0.0, raw[n], rr)
            if n in pred:
                mr, vr = kalman_step(mr, vr, 0.0, raw[n] - pred[n], rr)
        cards[n] = {"rar": r, "n": float(live.get(n, [0])[0]) if n in live else 0.0, "mw": mw, "vw": vw,
                    "mr": mr, "vr": vr, "pw": start_w.get(n, 0.0), "pr": start_r.get(n, 0.0),
                    "prior_w": pm, "prior_vw": pt * pt}
    st = {"version": 1, "c": c, "q": q, "n_typ": n_typ, "half_life": a.half_life, "gens": tags,
          "pred": pred, "pred_gen": a.gen, "tau_r": tau_r, "cards": cards,
          "res_scale": column_scale(start_r), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (work / STATE).write_text(json.dumps(st), encoding="utf-8")
    write_outputs(work, st)
    gw = np.array([abs(c_["mw"] - c_["pw"]) / math.sqrt(c_["vw"]) for c_ in cards.values()])
    log(f"value filter initialised: {len(cards)} cards; c {c:.3f} (split-half {tags[-2:] if len(tags) >= 2 else 'n/a'}), "
        f"q {q:.2e} (half-life {a.half_life} gens at {n_typ:.0f} draws/gen); residual column scale pinned at "
        f"{st['res_scale']:.5f}; published = the resumed nets' values; {int((gw > 1).sum())} cards more than 1 SE "
        f"from their estimate (these catch up)")


def cmd_update(a) -> None:
    from tools.card_play_rates import scan_wwd
    work = a.work
    st = json.loads((work / STATE).read_text(encoding="utf-8"))
    rar = rarities()
    tag = a.tag or f"g{a.gen:03d}"
    # the evidence: the loop's own generation directory, or (--gen-dir) directories played outside the loop by the
    # system the run serves, folded as this ONE generation under --tag
    gdirs = [d.resolve() for d in a.gen_dir] if a.gen_dir else [work / tag]
    t0 = time.time()
    if tag in st["gens"]:
        # *** A RE-RUN OF A GENERATION REWRITES WHAT IT PUBLISHED, NOTHING MORE. *** The loop re-runs this step when
        # it resumes a generation that stopped after it; publishing again would take a second catch-up step for
        # the same evidence, moving the served residual twice as far as one generation is allowed to.
        write_outputs(work, st)
        log(f"{tag}: already folded and published; outputs rewritten from the saved state, no new step")
        return
    else:
        stats = summed([{n: (v[0], v[1]) for n, v in scan_wwd(d).items()} for d in gdirs])
        log(f"{tag}: {len(gdirs)} director{'y' if len(gdirs) == 1 else 'ies'}, {sum(k for k, _ in stats.values()):.0f} "
            f"card draws")
        append_history(work, tag, stats)
    hist = read_history(work)
    tags = sorted(hist)
    if len(tags) >= 2:
        ce = split_half_c(hist[tags[-2]], hist[tags[-1]])
        if ce:
            st["c"] = min(max(0.5 * st["c"] + 0.5 * ce, 0.2), 0.6)
    if stats:
        st["n_typ"] = float(np.median([k for k, _ in stats.values()]))
    st["q"] = q_for_half_life(st["c"], st["n_typ"], st["half_life"])
    c, q = st["c"], st["q"]
    cards = st["cards"]
    # Refit the feature prediction (--refit, or a scheduled --ridge-every > 0); re-centre the residual estimates so
    # the card's WWD estimate is unchanged (the residual is wwd - prediction), and move the PUBLISHED residual by the
    # same amount, so the whole re-centring reaches the nets this generation, to be distilled across once.
    if a.refit or (a.ridge_every > 0 and a.gen - st["pred_gen"] >= a.ridge_every):
        old = st["pred"]
        new = fit_prediction({n: cd["mw"] for n, cd in cards.items()},
                             {n: c * c / cd["vw"] for n, cd in cards.items()}, a.ridge_min_n)
        for n, cd in cards.items():
            if n in old and n in new:
                cd["mr"] += old[n] - new[n]
                cd["pr"] += old[n] - new[n]
            elif n in new and cd["n"] > 0:
                # The card's FIRST prediction (a run started with init --fresh tracks no residual until one exists):
                # the residual is its wwd estimate minus the prediction, with that estimate's precision, published
                # in full like any refit -- the consumers must read the column at zero weight when it first fills
                # (tools/zero_residual_weight), or this is the step change that shocks them.
                cd["mr"], cd["vr"] = cd["mw"] - new[n], cd["vw"]
                cd["pr"] = cd["mr"]
        st["pred"], st["pred_gen"] = new, a.gen
        print(f"REFIT at gen {a.gen}: the re-centring is published in full now -- distil EVERY residual consumer "
              f"(drafter, builders, pilot, anchors) across it before training on it", flush=True)
    moved_2se = 0
    if stats:
        for n, (k, s) in stats.items():
            cards.setdefault(n, {"rar": rar.get(n, "?"), "n": 0.0, "mw": 0.0, "vw": 0.03 ** 2, "mr": 0.0,
                                 "vr": 0.03 ** 2, "pw": 0.0, "pr": 0.0, "prior_w": 0.0, "prior_vw": 0.03 ** 2})
        for n, cd in cards.items():
            k, s = stats.get(n, (0.0, 0.0))
            x = s / k if k > 0 else None
            r = c * c / k if k > 0 else None
            before = cd["mw"]
            cd["mw"], cd["vw"] = kalman_step(cd["mw"], cd["vw"], q, x, r)
            if n in st["pred"]:
                cd["mr"], cd["vr"] = kalman_step(cd["mr"], cd["vr"], q, None if x is None else x - st["pred"][n], r)
            cd["n"] += k
            moved_2se += abs(cd["mw"] - before) > 2 * math.sqrt(cd["vw"])
        st["gens"].append(tag)
    gih_prop = {}
    if st.get("gih"):
        gstats = summed([gih_stats(d) for d in gdirs])
        with open(work / "gih_history.tsv", "a", encoding="utf-8") as f:
            for n, (k, s_) in sorted(gstats.items()):
                f.write(f"{tag}\t{n}\t{k:.0f}\t{s_:.6f}\n")
        gih_prop = fold_gih(st, gstats, True, a.frac, a.min_step)
    # Publish. The wwd table (a training target) catches up freely; the residual (an INPUT) under the budget.
    for cd in cards.values():
        cd["pw"] = publish_step(cd["pw"], cd["mw"], math.sqrt(cd["vw"]), a.frac, a.min_step)
    proposed = {n: publish_step(cd["pr"], cd["mr"], math.sqrt(cd["vr"]), a.frac, a.min_step)
                for n, cd in cards.items()}
    scale_used, shift = 1.0, None
    if a.drafter and a.budget_pp > 0:
        tmp = work / "_value_filter_candidate"
        tmp.mkdir(exist_ok=True)
        cur_m, univ = a.matrix, a.universe
        for attempt in range(3):
            cand = {n: cards[n]["pr"] + scale_used * (proposed[n] - cards[n]["pr"]) for n in cards}
            cst = dict(st, cards={n: dict(cd, pr=cand[n], **({"pg": cd["pg"] + scale_used * (gih_prop[n][0] - cd["pg"]),
                                                              "pgr": cd["pgr"] + scale_used * (gih_prop[n][1] - cd["pgr"])}
                                                             if n in gih_prop else {}))
                                  for n, cd in cards.items()})
            write_outputs(tmp, cst, tmp / "card_residual.tsv")
            write_gih_outputs(tmp, cst)
            # the candidate matrix must have every column the served one has: the run's draft-position columns too
            pos = work / "card_draft_position.tsv"
            export_matrix(tmp / "card_residual.tsv", tmp / "card_matrix.bin", a.card_index,
                          tmp / "card_gih.tsv" if gih_prop else None, pos if pos.exists() else None)
            shift = pick_shift_pp(a.drafter, a.packs or work / tag, univ, cur_m, tmp / "card_matrix.bin", a.sets)
            if shift <= a.budget_pp or shift <= 1e-9:
                break
            scale_used *= a.budget_pp / shift * 0.95
        shutil.rmtree(tmp, ignore_errors=True)
    for n, cd in cards.items():
        cd["pr"] = cd["pr"] + scale_used * (proposed[n] - cd["pr"])
        if n in gih_prop:
            cd["pg"] = cd["pg"] + scale_used * (gih_prop[n][0] - cd["pg"])
            cd["pgr"] = cd["pgr"] + scale_used * (gih_prop[n][1] - cd["pgr"])
    if st.get("gih"):
        st["gih"]["fit"] = fit_gih_beta(gdirs, cards)
        st["gih"]["beta"] = st["gih"]["fit"]["beta"]
        st["gih"]["gens"].append(tag)
        log(f"{tag}: GIH: beta {st['gih']['beta']:.3f} ({json.dumps(st['gih']['fit'])})")
    (work / STATE).write_text(json.dumps(st), encoding="utf-8")
    write_outputs(work, st)
    behind_w = sum(abs(cd["mw"] - cd["pw"]) > math.sqrt(cd["vw"]) for cd in cards.values())
    behind_r = sum(abs(cd["mr"] - cd["pr"]) > math.sqrt(cd["vr"]) for cd in cards.values())
    log(f"{tag}: value filter: c {c:.3f}, q {q:.2e}; {len(stats)} cards drawn; {moved_2se} estimates moved > 2 SE "
        f"(should be rare); still catching up: wwd {behind_w}, residual {behind_r}; residual step x{scale_used:.2f}"
        + (f" (pick shift {shift:.2f} pp, budget {a.budget_pp:.2f})" if shift is not None else " (no budget check)")
        + f" ({time.time() - t0:.0f} s)")


def cmd_gih_init(a) -> None:
    """*** GIH FOR A RUN THAT ALREADY HAS A VALUE FILTER. *** Fold every given generation's draws into the GIH filter,
    in order; fit GIH's frozen feature prediction on the estimates; then publish both columns IN FULL and pin their
    scales at the published values' spread (column_scale, the residual's rule). In full is safe only because no net
    reads the columns yet: they enter every net at zero weight (tools/zero_residual_weight --insert-gih). Refuses a
    state that already has GIH."""
    work = a.work
    st = json.loads((work / STATE).read_text(encoding="utf-8"))
    if st.get("gih"):
        raise SystemExit(f"{work / STATE} already has GIH state (initialised at {st['gih'].get('created')})")
    st["gih"] = {"n_typ": 150.0, "q": 0.0, "pred": {}, "prior_sd": a.prior_sd, "gens": [], "beta": 0.0,
                 "turn": __import__("tools.card_play_rates", fromlist=["GIH_TURN"]).GIH_TURN,
                 "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(work / "gih_history.tsv", "w", encoding="utf-8") as f:
        f.write("gen\tcard\tdraws\twin_sum\n")
    for gd in a.gen_dirs:
        stats = gih_stats(gd)
        with open(work / "gih_history.tsv", "a", encoding="utf-8") as f:
            for n, (k, s_) in sorted(stats.items()):
                f.write(f"{gd.name}\t{n}\t{k:.0f}\t{s_:.6f}\n")
        fold_gih(st, stats, False, 0.0, 0.0)
        st["gih"]["gens"].append(gd.name)
        log(f"  folded {gd}: {len(stats)} cards")
    cards = st["cards"]
    pred = fit_prediction({n: cd["mg"] for n, cd in cards.items() if cd.get("ng", 0) > 0},
                          {n: GIH_C * GIH_C / cd["vg"] for n, cd in cards.items() if cd.get("ng", 0) > 0},
                          a.ridge_min_n)
    st["gih"]["pred"] = pred
    for n, cd in cards.items():
        cd.setdefault("mg", 0.0); cd.setdefault("vg", a.prior_sd ** 2); cd.setdefault("ng", 0.0)
        cd["mgr"], cd["vgr"] = (cd["mg"] - pred[n], cd["vg"]) if (n in pred and cd["ng"] > 0) else (0.0, a.prior_sd ** 2)
        cd["pg"], cd["pgr"] = (cd["mg"], cd["mgr"]) if cd["ng"] > 0 else (0.0, 0.0)
    st["gih"]["scale"] = [column_scale({n: cd["pg"] for n, cd in cards.items()}),
                          column_scale({n: cd["pgr"] for n, cd in cards.items()})]
    st["gih"]["fit"] = fit_gih_beta(a.gen_dirs[-1], cards)
    st["gih"]["beta"] = st["gih"]["fit"]["beta"]
    (work / STATE).write_text(json.dumps(st), encoding="utf-8")
    write_outputs(work, st)
    g = np.array([cd["pg"] for cd in cards.values() if cd["ng"] > 0])
    log(f"GIH initialised from {len(a.gen_dirs)} generations: {len(g)} cards drawn, published GIH sd {g.std():.4f}; "
        f"scales pinned at {st['gih']['scale']}; beta {st['gih']['beta']:.3f} ({json.dumps(st['gih']['fit'])})")


def cmd_predict(a) -> None:
    """The feature prediction for cards the filter never measured (a set the loop never played): the same ridge
    (fit_prediction) refitted on the filter's current estimates, applied to every named card. A read, never a write:
    the filter's state is untouched."""
    st = json.loads((a.work / "value_filter.json").read_text(encoding="utf-8"))
    c, cards = st["c"], st["cards"]
    targets = {n: cd["mw"] for n, cd in cards.items()}
    precision = {n: c * c / cd["vw"] for n, cd in cards.items()}
    names = [l.strip() for l in a.names.read_text(encoding="utf-8").splitlines() if l.strip()]
    for n in names:                      # the named cards ride along with no precision: predicted, never fitted on
        targets.setdefault(n, 0.0)
    pred = fit_prediction(targets, precision, a.ridge_min_n)
    stored = st.get("pred", {})
    both = [n for n in stored if n in pred]
    if both:
        log(f"  refit vs the filter's stored prediction on {len(both)} measured cards: r = "
            f"{np.corrcoef([pred[n] for n in both], [stored[n] for n in both])[0, 1]:+.3f}")
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("card\tpred\tmeasured\n")
        for n in names:
            if n in pred:
                f.write(f"{n}\t{pred[n]:.6f}\t{int(n in cards)}\n")
    tmp.replace(a.out)
    log(f"  predicted {sum(n in pred for n in names)} of {len(names)} named cards -> {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gih-init", help="add GIH to an existing value filter (cmd_gih_init)")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--gen-dirs", type=Path, nargs="+", required=True,
                   help="the generations to fold, oldest first (a generation dir or a kept copy holding a draw_log.tsv)")
    p.add_argument("--prior-sd", type=float, default=0.05, help="GIH's prior spread around 0 (the self-play mean)")
    p.add_argument("--ridge-min-n", type=float, default=1000.0)
    p = sub.add_parser("predict", help="the feature prediction for named cards (read-only; see cmd_predict)")
    p.add_argument("--work", type=Path, required=True, help="the dir holding value_filter.json")
    p.add_argument("--names", type=Path, required=True, help="card names, one per line")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ridge-min-n", type=float, default=1000.0,
                   help="effective draws a card needs to be fitted by the feature prediction")
    for name in ("init", "update"):
        p = sub.add_parser(name)
        p.add_argument("--work", type=Path, default=ROOT / "data" / "az" / "p5r")
        p.add_argument("--gen", type=int, required=True, help="init: the generation the resume starts at; "
                                                                   "update: the generation just drafted")
        p.add_argument("--half-life", type=float, default=9.0,
                       help="generations a card with the typical draws needs to move halfway to a new level")
        p.add_argument("--ridge-min-n", type=float, default=1000.0,
                       help="effective draws a card needs to be fitted by the feature prediction")
        if name == "init":
            p.add_argument("--start-wwd", type=Path, default=None, help="the wwd table the resumed nets trained on")
            p.add_argument("--start-residual", type=Path, default=None,
                           help="the card_residual.tsv the resumed nets were served")
            p.add_argument("--fresh", action="store_true",
                           help="an empty state, for a run with no history (no --start-wwd / --start-residual)")
            p.add_argument("--res-scale", type=float, default=1.0,
                           help="--fresh: the residual column's PINNED scale (the .scale beside card_residual.tsv). "
                                "A run whose nets were trained on a residual column must give the scale they were "
                                "trained against: at 1.0 the column carries raw wwd units, a few hundredths, and a "
                                "net reads it as nearly nothing")
            p.add_argument("--seed-gens", default="", help="generation dirs to seed the per-generation history")
            p.add_argument("--c-default", type=float, default=0.35)
        else:
            p.add_argument("--frac", type=float, default=0.25, help="catch-up: fraction of the gap per generation")
            p.add_argument("--min-step", type=float, default=0.0005)
            p.add_argument("--ridge-every", type=int, default=0,
                           help="refit the feature prediction every N generations; 0 = never on a schedule (see the "
                                "module docstring: refit only when the card features change, with --refit)")
            p.add_argument("--refit", action="store_true",
                           help="refit the feature prediction this generation (after a card-feature change)")
            p.add_argument("--drafter", type=Path, default=None, help="the drafter about to be trained (budget check)")
            p.add_argument("--tag", default=None,
                           help="the history's name for this generation (default g<gen>); --gen-dir needs one of its "
                                "own, g<NNN><suffix>, so it sorts after the loop generation it followed")
            p.add_argument("--gen-dir", type=Path, nargs="+", default=None,
                           help="fold these directories (each s*/draw_log.tsv + dump, scanned on its own) as ONE "
                                "generation, instead of <work>/<tag>: games the run's system played outside the loop")
            p.add_argument("--packs", type=Path, default=None,
                           help="the generation directory whose draft packs (its d/) the budget check reads; default "
                                "<work>/<tag>. --gen-dir evidence without a draft corpus names a loop generation's")
            p.add_argument("--budget-pp", type=float, default=1.2,
                           help="max sd of per-card pick-probability change the residual refresh may cause")
            # the run's own card representation and sets (phase4_loop --universe-dir): the budget check reads the
            # matrix the drafter is served and its universe, never the shared ones of another run
            p.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
            p.add_argument("--universe", type=Path, default=ROOT / "data" / "az" / "draft_universe.bin")
            p.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
            p.add_argument("--sets", type=lambda x: [c.strip() for c in x.split(",") if c.strip()],
                           default=list(SETS), help="the generation's set codes, comma-separated")
    a = ap.parse_args()
    a.work = a.work.resolve()
    if a.cmd == "update" and a.gen_dir and not a.tag:
        raise SystemExit("--gen-dir needs --tag: a directory outside the loop must not take the loop generation's name")
    if a.cmd == "predict":
        cmd_predict(a)
        return
    if a.cmd == "gih-init":
        cmd_gih_init(a)
        return
    if a.cmd == "init" and not a.fresh and (a.start_wwd is None or a.start_residual is None):
        ap.error("init needs --start-wwd and --start-residual, or --fresh")
    (cmd_init if a.cmd == "init" else cmd_update)(a)


if __name__ == "__main__":
    main()
