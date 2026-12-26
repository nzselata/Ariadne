"""Does the builder find the format's metagame from self-play? The identity loop (constructed, game 1, frozen pilot).

A ROUND: evidence -> identities -> card values -> field -> builds and variants -> self-play -> next round.
  1. EVIDENCE: every earlier round's variant pairs (variant_pairs.tsv: a variant replayed on its base build's deal,
     slot-aligned, when a changed slot was seen) and draw log (each seat's drawn cards and result).
  2. IDENTITIES (tools/identities.py): round 0 plays the starting colour structures; later rounds recluster the last
     round's decks within each colour structure (distance and cluster count chosen by held-out draw effects). Older
     decks join the nearest cluster of their structure, or inform only the structure and global levels.
  3. VALUES (tools/card_values.py): pairs and within-copy-count draw contrasts, pooled card -> colour structure ->
     identity with fitted widths, old evidence discounted at the measured per-round drift.
  4. RETIREMENT: a structure (starting or adopted) whose identities held under --retire-below of their uniform share of
     the field in each of the last --retire-after rounds stops being live (its evidence still informs the colour and
     global levels) and cannot be adopted again for that many rounds.
     ADOPTION: an identity whose values put an off-colour spell above its lowest playset by more than --adopt-se
     standard errors makes the wider structure an identity too. FIELD: the equilibrium of the aged identity matchup table, averaged over its uncertainty.
  5. BUILDS AND VARIANTS (tools/identity_build.py): each identity's build from its means, --variants variants from
     joint posterior draws, mana from the teacher's hull (ManaSim --hull-batch).
  6. SELF-PLAY: --deals deals per identity (equal budget), its build against an opponent build drawn from the field,
     seats alternating, each variant replayed on the deal when a changed slot was seen (SelfPlay "variants").
  7. YARDSTICK every --yard-every rounds, never read by the loop: each build against the format's real lists
     (--yard-lists), game 1.

*** THE PILOT IS FROZEN AND ITS SETTINGS ARE RECORDED. *** Its config is a pilot_config_variant of --pilot-config naming
this run's estimator directory; the estimator (counted, from --est-pool/--est-hand) is re-served each round for that
round's builds, and the copies' opponent prior is the builds' (export_constructed_opp_prior).

*** EVERY STEP RESUMES. *** Each finished step is journalled (<work>/journal.jsonl, flushed) and skipped on restart.
A round's plan is a function of the evidence on disk and (--seed, round), and is written before its games start; the
mana batch resumes per deck; the games resume per match (collect_value_corpus, MatchResume). A corpus is read once:
its variant pairs are copied into the round and it is deleted (--keep-corpora keeps it).

    .venv\\Scripts\\python.exe -m tools.identity_loop --run il1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import card_values as cv  # noqa: E402
from tools import identities as idn  # noqa: E402
from tools import identity_build as ib  # noqa: E402
from tools import land_count as LC  # noqa: E402
from tools.jvm import REPO_JUNCTION, repo_path  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
J = REPO_JUNCTION.as_posix()          # the space-free path every JVM is handed (tools.jvm owns it)
csv.field_size_limit(10 ** 8)


def log(work: Path, rec: dict) -> None:
    rec["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(work / "journal.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
    print(json.dumps(rec), flush=True)


def done(work: Path) -> set[tuple]:
    p = work / "journal.jsonl"
    out = set()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "step" in r:
                out.add((r["step"], r["round"]))
    return out


def say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def run(cmd: list, logf: Path) -> None:
    cmd = [str(c) for c in cmd]
    with open(logf, "a", encoding="utf-8") as fh:
        fh.write(f"\n# {time.strftime('%H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"step failed (exit {r.returncode}): {' '.join(cmd)} -- see {logf}")


# ---------------------------------------------------------------------------------------------------- evidence

def read_round(rd: Path) -> dict:
    decks = json.loads((rd / "decks.json").read_text(encoding="utf-8"))
    pairs = list(csv.DictReader(open(rd / "variant_pairs.tsv", encoding="utf-8"), delimiter="\t")) \
        if (rd / "variant_pairs.tsv").exists() else []
    games, lands = [], []
    if (rd / "draw_log.tsv").exists():
        for g in csv.DictReader(open(rd / "draw_log.tsv", encoding="utf-8"), delimiter="\t"):
            # drawn_t ("name@turn|..."): the drawn column separates names by commas, which card names contain
            drawn = {x.rsplit("@", 1)[0].lower() for x in g["drawn_t"].split("|") if x}
            games.append({"game": g["game"], "deck": g["deck"], "won": int(g["won"]), "drawn": drawn})
            lg = LC.parse(g)
            if lg is not None:
                lands.append(lg)
    hulls = ib.read_hulls(rd / "mana" / "hulls.tsv")
    cfg = rd.parent / "run_config.json"
    samples = int(json.loads(cfg.read_text(encoding="utf-8")).get("mana_samples", 0)) if cfg.exists() else 0
    return {"decks": decks, "pairs": pairs, "games": games, "lands": lands, "hulls": hulls, "mana_samples": samples}


def pair_rows(rd: dict, rnd: int, now: int, ident_of: dict, lands: set) -> list[dict]:
    """A round's played variant pairs as card_values rows (parse_pairs), with their identity and age."""
    return attach_pairs(parse_pairs(rd, lands), rnd, now, ident_of)


def attach_pairs(parsed: list[tuple], rnd: int, now: int, ident_of: dict) -> list[dict]:
    """parse_pairs' rows of round `rnd` as card_values rows, with their base deck's identity and age as of round `now`."""
    return [{"identity": ident_of[bd], "base_won": br, "variant_won": vr, "age": now - rnd, "swaps": sw, "mana": mana}
            for bd, _vd, br, vr, sw, mana in parsed if bd in ident_of]


def parse_pairs(rd: dict, lands: set, dropped: Counter | None = None) -> list[tuple]:
    """A round's played variant pairs, identity-free: (base deck, variant deck, base result, variant result, swaps,
    mana terms). swaps: (out key, in key, seen) per changed slot.
    *** A LAND IS NEVER A TERM. *** Which lands a deck plays is the mana solver's output for its spells, so a land
    slot swapped for a land is no evidence about either land: whatever the re-solved mana did belongs to the spells
    that changed it. A spell swapped for a land is the land-count step (<land#k>) when the variant plays one more land,
    and the reverse; there are exactly as many such slots as the counts differ by (GameSession.alignedSlots puts a land
    in a land's slot). A pair with more was aligned slot by name (rounds played before that rule) and lines a spell up
    against a land it never replaced: it is dropped.
    MANA TERMS: a pair whose decks share their spells and land count differs only in its hull vertex (d_mana); it
    observes the identity's mana rates, weighted by the vertices' differences in mana spent and life paid per sampled
    game (identity_build.vertex_score)."""
    dropped = Counter() if dropped is None else dropped
    hulls, samples = rd.get("hulls", {}), rd.get("mana_samples", 0)
    out = []
    for row in rd["pairs"]:
        if row["played"] != "1":
            continue
        br, vr = float(row["base_result"]), float(row["variant_result"])
        if br < 0 or vr < 0:
            continue
        b, v = rd["decks"].get(row["base_deck"]), rd["decks"].get(row["variant_deck"])
        if b is None or v is None:
            continue
        lb, lv = b["n_lands"], v["n_lands"]
        raw = []
        for s in row["swaps"].split("|"):
            if s:
                oi, seen = s.rsplit(":", 1)
                o, i = (x.lower() for x in oi.split(">", 1))
                raw.append((o, i, seen == "1"))
        if sum((o in lands) != (i in lands) for o, i, _ in raw) > abs(lv - lb):
            dropped["spell aligned against a land"] += 1
            continue
        swaps = []
        for o, i, seen in raw:
            if o in lands and i in lands:
                continue
            if o not in lands and i in lands:
                i = ib.land_key(lb + 1)
            elif o in lands and i not in lands:
                o = ib.land_key(lb)
            swaps.append((o, i, seen))
        mana = {}
        sb = {c: q for c, q in b["cards"].items() if c not in lands}
        sv = {c: q for c, q in v["cards"].items() if c not in lands}
        if sb == sv and lb == lv and any(seen for *_, seen in raw):
            hb, hv = hulls.get(row["base_deck"]), hulls.get(row["variant_deck"])
            if hb and hv and samples and 0 <= b["vertex"] < len(hb) and 0 <= v["vertex"] < len(hv):
                xb, xv = hb[b["vertex"]], hv[v["vertex"]]
                mana = {k: d / samples for k, d in ((ib.MANA_SPENT, xv[0] - xb[0]), (ib.MANA_LIFE, xv[1] - xb[1])) if d}
            else:
                dropped["vertex pair without its hull"] += 1
        if swaps or mana:
            out.append((row["base_deck"], row["variant_deck"], br, vr, swaps, mana))
    return out


def base_results(rd: dict, rnd: int, now: int, ident_of: dict) -> list[tuple]:
    """Each deal's base game once: (base identity, opponent identity, base result, age)."""
    return attach_bases(parse_bases(rd), rnd, now, ident_of)


def parse_bases(rd: dict) -> list[tuple]:
    """Each deal's base game once, identity-free: (base deck, opponent deck, base result)."""
    seen, out = set(), []
    for row in rd["pairs"]:
        k = row["match"]
        br = float(row["base_result"])
        if k in seen or br < 0:
            continue
        seen.add(k)
        out.append((row["base_deck"], row["opp_deck"], br))
    return out


def attach_bases(parsed: list[tuple], rnd: int, now: int, ident_of: dict) -> list[tuple]:
    out = []
    for bd, od, br in parsed:
        a, b = ident_of.get(bd), ident_of.get(od)
        if a and b:
            out.append((a, b, br, now - rnd))
    return out


EVIDENCE_VERSION = 3     # 3: no land terms; a pair carries its mana-rate terms


def round_evidence(rd: Path, lands: set) -> dict:
    """A finished round's evidence in identity-free form, parsed once and kept (<round>/evidence.pkl, written whole
    then renamed): its played pairs, each deal's base result, its per-deck draw contrasts and its game count. A plan
    attaches the identities and ages of its own round. A round's evidence never changes once its games are in, so
    re-reading every earlier round's logs at every plan is repeated work that grows with the run."""
    import pickle
    p = rd / "evidence.pkl"
    if p.exists():
        ev = pickle.loads(p.read_bytes())
        if ev.get("version") == EVIDENCE_VERSION:
            return ev
        # an older layout: parsed again from the round's logs, which are kept
    r = read_round(rd)
    decks = {st: Counter(d["cards"]) for st, d in r["decks"].items()}
    ev = {"version": EVIDENCE_VERSION, "pairs": parse_pairs(r, lands), "bases": parse_bases(r),
          "draws": cv.draw_contrast_rows([{**g, "age": 0} for g in r["games"]], decks, lands),
          "games": len(r["games"]), "lands": r["lands"]}
    tmp = rd / "evidence.pkl.tmp"
    tmp.write_bytes(pickle.dumps(ev, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(p)
    return ev


def contrasts_of(rd: dict, stem: str, lands: set) -> dict:
    return idn.deck_contrasts([g for g in rd["games"] if g["deck"] == stem], Counter(rd["decks"][stem]["cards"]), lands)


# ---------------------------------------------------------------------------------------------------- the plan

def hand_out_untried(pool: ib.Pool, planned: dict, structure: dict, untried, ladder, vals: dict,
                     per_deck: int) -> dict[str, set[str]]:
    """identity -> the untried cards its d_untried deck tries this round. In turns (per_deck of them, the identities
    in name order, each turn starting one identity later), each identity takes its best-ranked untried castable card
    (by the ladder, else its means) that no identity has taken this round and its build does not play.
    *** ONE IDENTITY PER CARD PER ROUND. *** Chosen independently, every identity that can cast the ladder's top
    colourless or mono-colour cards picks the same ones, and a round tries a few dozen distinct cards instead of one
    per swap; handed out, each swap tries a different card, so the pool is covered in a few rounds."""
    ids = sorted(planned)
    key = {}
    for i in ids:
        mask, m = ib.mask_of(structure[i]), vals[i][0]
        sp = planned[i][0].spells
        cs = [c for c in untried if c in pool.spells and pool.spells[c].mask & ~mask == 0 and c not in sp]
        key[i] = sorted(cs, key=(lambda c: (-ladder.get(c, -math.inf), -m.get(c, 0.0), c)) if ladder
                        else (lambda c: (-m.get(c, 0.0), c)))
    taken, out = set(), {i: set() for i in ids}
    for turn in range(per_deck):
        for i in ids[turn % len(ids):] + ids[:turn % len(ids)] if ids else []:
            c = next((c for c in key[i] if c not in taken), None)
            if c is not None:
                taken.add(c)
                out[i].add(c)
    return out


def read_ladder(path: Path | None) -> dict[str, float] | None:
    """card (lower case) -> its ladder score, from a ladder file (columns card and ladder or power)."""
    if not path or not Path(path).exists():
        return None
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="	"):
        out[r["card"].lower()] = float(r.get("ladder") or r.get("power"))
    return out


def value_keys(pool: ib.Pool) -> list[str]:
    """Every value an identity carries: its spells and its mana rates. Lands carry none (parse_pairs)."""
    return sorted(pool.spells) + list(ib.MANA_KEYS)


def identity_values(t, ident: str, keys: list[str], n_draws: int, rng: np.random.Generator,
                    cold: tuple[dict[str, float], float] | None = None):
    """(means, draws) of one identity's values. With no table every value is its prior: mean 0 and the three levels'
    starting widths, or with `cold` = (card -> standardised prior score, sd in score steps) a spell's mean is
    TAU_START x its score and its sd that many steps (the cold prior: how far the prior trusts its own order)."""
    if t is None:
        sd = cv.TAU_START * math.sqrt(3)
        if cold is None:
            return {}, [dict(zip(keys, rng.normal(0, sd, len(keys)).tolist())) for _ in range(n_draws)]
        score, steps = cold
        mu = np.array([cv.TAU_START * score[k] if k in score else 0.0 for k in keys])
        s = np.array([cv.TAU_START * steps if k in score else sd for k in keys])
        means = {k: float(m) for k, m, in_ in zip(keys, mu, [k in score for k in keys]) if in_}
        return means, [dict(zip(keys, (mu + s * rng.standard_normal(len(keys))).tolist())) for _ in range(n_draws)]
    ks = [(ident, k) for k in keys]
    means = {k: v for (_, k), v in t.means(ks).items()}
    draws = [{k: v for (_, k), v in d.items()} for d in t.draw_many(rng, n_draws, ks)] if n_draws else []
    return means, draws


def template_weight(t, pool: ib.Pool, mask: int, means: dict, draws: list[dict], priors: dict, n_spells: int) -> float:
    """lam: how much of the pure-value choice's values is still prior -- among the spells pure value order would play,
    the variance of each one's value relative to their mean, over the draws, against its prior variance."""
    if t is None:
        return 1.0
    cand = sorted((c for c, s in pool.spells.items() if s.mask & ~mask == 0),
                  key=ib.order_key(means, priors["feature_prior"]))
    chosen = list(ib.take(cand, n_spells))
    if len(chosen) < 2 or len(draws) < 2:
        return 1.0
    X = np.array([[d.get(c, 0.0) for c in chosen] for d in draws])
    X -= X.mean(1, keepdims=True)
    prior_var = sum(x * x for x in t.taus) * (1 - 1 / len(chosen))
    return float(np.clip(X.var(0).mean() / max(prior_var, 1e-12), 0.0, 1.0))


def adopt(pool: ib.Pool, priors: dict, mask: int, means: dict, draws: list[dict], lam: float, nb: int,
          min_se: float = 2.0) -> tuple[int | None, dict]:
    """The wider structure an identity's values call for: its best spell needing one colour outside the structure,
    when that spell's value beats its build's (nb lands) lowest playset by more than min_se standard errors, the error
    being the spread of the difference over the identity's joint posterior draws. A bare comparison of means adopts
    almost every round: the best of many noisy off-colour means beats the build's weakest card by chance alone.
    Returns (the wider mask or None, the comparison)."""
    if not means:
        return None, {}
    prior = priors["feature_prior"]
    tpl = ib.template_for(priors, mask)
    sp = ib.decode_spells(pool, mask, means, prior, tpl, lam, ib.DECK - nb)
    off = [c for c, s in pool.spells.items() if bin(s.mask & ~mask).count("1") == 1]
    if not off or not sp:
        return None, {}
    best = min(off, key=ib.order_key(means, prior))
    low = ib.worst_copy(sp, means, prior)
    gain = means.get(best, 0.0) - means.get(low, 0.0)
    diffs = np.array([d.get(best, 0.0) - d.get(low, 0.0) for d in draws])
    se = float(diffs.std(ddof=1)) if len(diffs) >= 2 else math.inf
    info = {"spell": best, "over": low, "gain": round(gain, 5), "se": round(se, 5)}
    return (mask | pool.spells[best].mask if gain > min_se * se else None), info


def retired_structures(hist: list[dict], after: int, below: float) -> set[str]:
    """The structures to retire: live in each of the last `after` rounds' plans (hist, oldest first), and each round
    holding less than `below` times its uniform share of the field (its identities' count over all identities).
    A starting structure retires like an adopted one: every identity costs a round --deals deals, so one the field
    passes over would otherwise be paid for in every round of the run."""
    if len(hist) < after or after <= 0:
        return set()
    out = None
    for h in hist[-after:]:
        n = len(h["identities"])
        by_s = defaultdict(list)
        for i in h["identities"]:
            by_s[h["structure"][i]].append(h["field"][i])
        low = {s for s, ws in by_s.items() if sum(ws) < below * len(ws) / n}
        out = low if out is None else out & low
    return out or set()


_VALUE_NET: dict = {}          # the card features (computed once) and this round's trained nets


def value_net_cfg(a):
    """The value net's training settings, as tools/train_value_net reads them."""
    import argparse as _ap
    return _ap.Namespace(hidden=a.vn_hidden, lr=1e-3, weight_decays=a.vn_weight_decays, epochs=3000, patience=200,
                         eval_every=10, bf16=True, compile=True, seed=a.seed)


def plan_round(a, work: Path, r: int, pool: ib.Pool, priors: dict, logf: Path) -> dict:
    rd = work / f"r{r:03d}"
    rd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([a.seed, r])
    lands = set(pool.facts)
    decks_of = {q: json.loads((work / f"r{q:03d}" / "decks.json").read_text(encoding="utf-8")) for q in range(r)}
    evidence = {q: round_evidence(work / f"r{q:03d}", lands) for q in range(r)}

    # ---- retirement: an adopted structure the field has passed over for --retire-after rounds ----
    hist = [json.loads((work / f"r{q:03d}" / "plan.json").read_text(encoding="utf-8"))
            for q in range(max(r - a.retire_after, 0), r)]
    retired = sorted(retired_structures(hist, a.retire_after, a.retire_below)) if r else []
    blocked = set(retired) | {x for h in hist for x in h.get("retired", [])}

    # ---- identities: recluster the last round's decks within each structure ----
    ident_of: dict[str, str] = {}
    structure: dict[str, str] = {}
    clustering = []
    if r == 0:
        ids = [f"{s}.0" for s in idn.starting_structures(pool.facts)]
        for i in ids:
            structure[i] = i.split(".")[0]
    else:
        last = read_round(work / f"r{r - 1:03d}")
        by_s = defaultdict(list)
        for stem, d in last["decks"].items():
            if d["structure"] not in retired:
                by_s[d["structure"]].append(stem)
        members: dict[str, dict[str, list[Counter]]] = {}
        metric_of = {}
        for s, stems in sorted(by_s.items()):
            # *** A SPLASH VARIANT PROBES ITS PARENT; IT IS NOT A CANDIDATE MEMBER. *** A variant that added a colour
            # plays a different deck (another colour and its mana), so its card effects differ and it would split off
            # as an identity of its own -- whose build decodes back in the parent's colours, without the splash. Only
            # decks within the structure's colours are clustered; a splash variant's evidence joins the nearest cluster.
            stems = sorted(x for x in stems if ib.mask_of(last["decks"][x]["colours"]) & ~ib.mask_of(s) == 0)
            splash = sorted(x for x in by_s[s] if x not in stems)
            if not stems:
                stems, splash = sorted(by_s[s]), []
            decks = [Counter({c: q for c, q in last["decks"][x]["cards"].items() if c not in lands}) for x in stems]
            ch = idn.cluster_structure(s, decks, [contrasts_of(last, x, lands) for x in stems], a.split_se,
                                       a.split_distance)
            clustering.append({"structure": s, "decks": len(stems), "splash_variants": len(splash), "metric": ch.metric,
                               "k": ch.k, "heldout": round(ch.score, 2), "null": round(ch.null_score, 2)})
            metric_of[s] = ch.metric
            members[s] = defaultdict(list)
            for x, lab, dk in zip(stems, ch.labels, decks):
                i = f"{s}.{lab}"
                ident_of[x] = i
                structure[i] = s
                members[s][i].append(dk)
            for x in splash:
                dk = Counter({c: q for c, q in last["decks"][x]["cards"].items() if c not in lands})
                ident_of[x] = idn.nearest(dk, members[s], ch.metric)
        ids = sorted(structure)
        for q in range(r - 1):
            for stem, d in decks_of[q].items():
                s = d["structure"]
                if s in members:
                    dk = Counter({c: n for c, n in d["cards"].items() if c not in lands})
                    ident_of[stem] = idn.nearest(dk, members[s], metric_of[s])
                else:
                    ident_of[stem] = f"{s}~"
                    structure[f"{s}~"] = s
    for q in range(r):
        for stem, d in decks_of[q].items():
            ident_of.setdefault(stem, f"{d['structure']}~")
            structure.setdefault(ident_of[stem], d["structure"])

    # ---- values ----
    rows, draws, n_games = [], [], 0
    for q, ev in evidence.items():
        rows += attach_pairs(ev["pairs"], q, r, ident_of)
        draws += [cv.Obs(ident_of[d], terms, y, var, r - q, "draw") for d, _, terms, y, var in ev["draws"]
                  if d in ident_of]
        n_games += ev["games"]
    obs = cv.pair_observations(rows) + draws
    colour_of = dict(structure)
    # drift: last round's table (fitted on the rounds before it) against a fit on the newest round's evidence alone --
    # disjoint evidence, so their noise is independent (cv.measure_drift)
    # ---- the value net (tools/train_value_net): what a card is worth from its features, in its identity's deck ----
    offset, net_info = None, None
    if a.value_net and r >= 1:
        import torch
        from tools import train_value_net as tvn
        if "features" not in _VALUE_NET:
            _VALUE_NET["features"] = (cv.embedding_features(sorted(pool.spells), a.card_embedding)
                                      if a.card_embedding else cv.card_features(sorted(pool.spells), a.scripts))
        prev_q = json.loads((work / f"r{r - 1:03d}" / "plan.json").read_text(encoding="utf-8")).get("q_values") or 0.0
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tr_vn, nets, net_info = tvn.fit_round([(a.run, q) for q in range(r)], r, prev_q, pool,
                                              _VALUE_NET["features"], value_net_cfg(a), dev, say)
        if nets:
            last_builds = {d["identity"]: stem for stem, d in decks_of[r - 1].items() if d["role"] == "b"}
            contexts = {i: (f"{a.run}/{last_builds[i]}" if i in last_builds else None) for i in structure}
            offset = tvn.offsets(tr_vn, nets, contexts, dict(structure))
            _VALUE_NET["round"] = (tr_vn, nets)

    q_drift = 0.0
    prev_t = cv.read_table(work / f"r{r - 1:03d}" / "values.tsv") if r >= 2 else {}
    if prev_t:
        t_new = cv.fit([o for o in obs if o.age == 1], colour_of, 0.0, offset)
        if t_new is not None:
            older = Counter(o.age for o in obs if o.age >= 2)
            gap = sum((age - 1) * n for age, n in older.items()) / max(sum(older.values()), 1)
            q_drift = cv.measure_drift(prev_t, t_new.centred(samples=200, seed=r), gap)
    t = cv.fit(obs, colour_of, q_drift, offset) if obs else None
    if t is not None:
        cv.write_table(t, rd / "values.tsv", cv.evidence_counts(obs))
    keys = value_keys(pool)
    cold = None
    if a.cold_prior_sd > 0 and a.prior_ladder:
        lad = read_ladder(a.prior_ladder)
        zs = np.array([lad[c] for c in pool.spells])
        cold = ({c: (lad[c] - zs.mean()) / zs.std() for c in pool.spells}, a.cold_prior_sd)

    # ---- each identity's values and template weight; adoption ----
    vals = {}

    def values_of(i: str) -> None:
        mask = ib.mask_of(structure[i])
        means, draws = identity_values(t, i, keys, a.variants + a.lam_draws + a.build_draws, rng, cold)
        tpl = ib.template_for(priors, mask)
        vals[i] = (means, draws, template_weight(t, pool, mask, means, draws, priors, ib.DECK - int(round(tpl["lands"]))))

    for i in sorted(ids):
        values_of(i)

    # ---- land counts: from the shuffles the identity's games were dealt (tools/land_count) ----
    shuffled = []
    for q, ev in evidence.items():
        for g in ev.get("lands", []):
            if g.deck in decks_of[q]:
                g.weight = 0.25 / (0.25 + q_drift * (r - q))   # aged as card values are (a game's variance ~ 1/4)
                g.lands = decks_of[q][g.deck]["n_lands"]       # each game is reweighted from its own deck's count
                shuffled.append(g)
    land_rng = np.random.default_rng([a.seed, r, 1])
    prev_lands = {d["identity"]: d["n_lands"] for d in (decks_of[r - 1].values() if r else []) if d["role"] == "b"}
    by_ident = defaultdict(list)
    for g in shuffled:
        if g.deck in ident_of:
            by_ident[ident_of[g.deck]].append(g)
    lands_of = {}

    def lands_for(i: str) -> None:
        start = prev_lands.get(i) or int(round(ib.template_for(priors, ib.mask_of(structure[i]))["lands"]))
        lands_of[i] = LC.decide(by_ident.get(i, []), start, a.variants, land_rng, a.land_se)

    for i in sorted(ids):
        lands_for(i)
    adopted = []
    if t is not None:
        live_structs = {structure[i] for i in ids}
        for i in sorted(ids):
            w, why = adopt(pool, priors, ib.mask_of(structure[i]), vals[i][0], vals[i][1], vals[i][2],
                           lands_of[i][0], a.adopt_se)
            if w is not None:
                s2 = ib.colours_str(w)
                if s2 not in live_structs and s2 not in blocked:
                    live_structs.add(s2)
                    ids.append(f"{s2}.0")
                    structure[f"{s2}.0"] = s2
                    colour_of[f"{s2}.0"] = s2
                    adopted.append({"from": i, "structure": s2, **why})
                    if offset is not None and "round" in _VALUE_NET:
                        # a new identity has no build yet: the card form under its colour structure
                        from tools import train_value_net as tvn
                        t.offset.update(tvn.offsets(*_VALUE_NET["round"], {f"{s2}.0": None}, {f"{s2}.0": s2}))
                    values_of(f"{s2}.0")
                    lands_for(f"{s2}.0")
    ids = sorted(ids)

    # ---- field ----
    results = []
    for q, ev in evidence.items():
        results += attach_bases(ev["bases"], q, r, ident_of)
    q_match = idn.matchup_drift(results)
    cells = idn.matchup_counts([x for x in results if x[0] in structure and x[1] in structure], q_match)
    cells = {k: v for k, v in cells.items() if k[0] in ids and k[1] in ids}
    field = idn.field_weights(ids, cells, a.field_draws, rng)

    # ---- builds and variants ----
    plans = []
    lams = {}
    played = {c for q in range(r) for d in decks_of[q].values() for c in d["cards"]}
    untried = frozenset(c for c in pool.spells if c not in played)
    ladder = read_ladder(a.untried_ladder)
    # every identity's means, so a card's standing can be read off disk ("why is X low?") without refitting the round
    with open(rd / "means.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("identity\tcard\tmean\trank\tplayed\n")
        for i in ids:
            m, mask = vals[i][0], ib.mask_of(structure[i])
            cs = sorted((c for c, s in pool.spells.items() if s.mask & ~mask == 0), key=lambda c: -m.get(c, 0.0))
            for k, c in enumerate(cs, 1):
                f.write(f"{i}\t{c}\t{m.get(c, 0.0):.5f}\t{k}\t{int(c in played)}\n")
    planned = {}
    for i in ids:
        means, draws, lam = vals[i]
        lams[i] = round(lam, 3)
        nb, nvs, _ = lands_of[i]
        planned[i] = ib.plan_identity(pool, priors, i, ib.mask_of(structure[i]), means, draws[:a.variants], lam,
                                      f"r{r:03d}_{i.replace('.', '_')}", nb, nvs,
                                      draws[len(draws) - a.build_draws:] if a.build_draws > 0 else None)
    assigned = hand_out_untried(pool, planned, structure, untried, ladder, vals, a.untried_per_deck)
    for i in ids:
        means, draws, lam = vals[i]
        mine = planned[i]
        if a.deviations and draws[a.variants:]:
            mine += ib.deviations(pool, priors, mine[0], means, draws[a.variants], lam, assigned.get(i, set()),
                                  ladder, len(assigned.get(i, ())))
        plans += mine
    from tools.constructed_build import FORGE, java_cmd
    ib.solve_mana(pool, plans, rd / "mana", java_cmd("forge.azbridge.ManaSim", {}), FORGE, a.mana_samples, a.seed,
                  a.threads, log=say, to_jvm=lambda q: repo_path(q, split_safe=False))
    ddir = rd / "decks"
    ddir.mkdir(exist_ok=True)
    meta = {}
    for p in plans:
        ib.write_deck(pool, p, ddir / f"{p.stem}.dck")
        cards = Counter(p.spells) + Counter(p.lands)
        meta[p.stem] = {"identity": p.identity, "structure": structure[p.identity], "colours": ib.colours_str(p.mask),
                        "n_lands": p.n_lands, "role": p.role, "vertex": p.vertex, "added": p.added,
                        "cards": dict(sorted(cards.items()))}
    (rd / "decks.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # ---- the decklist: equal deals per identity, opponents from the field, seats alternating ----
    builds = {p.identity: p.stem for p in plans if p.role == "b"}
    variants = defaultdict(list)
    for p in plans:
        if p.role != "b":
            variants[p.identity].append(p.stem)
    stems = [p.stem for p in plans]
    # every build twice: SelfPlay pairs two distinct deck lines, and an identity may meet its own build
    mirror = {i: len(stems) + k for k, i in enumerate(ids)}
    paths = [repo_path(ddir / f"{x}.dck", split_safe=False) for x in stems] + [repo_path(ddir / f"{builds[i]}.dck", split_safe=False) for i in ids]
    at = {x: k for k, x in enumerate(stems)}
    lines = []
    for d in range(a.deals):
        for i in ids:
            o = ids[int(rng.choice(len(ids), p=field))]
            b, op = at[builds[i]], (mirror[o] if o == i else at[builds[o]])
            vs = ",".join(str(at[v]) for v in variants[i])
            seat = (d + len(lines)) % 2
            if seat == 0:
                lines.append(f"pair {b} {op}" + (f" variants 0:{vs}" if vs else ""))
            else:
                lines.append(f"pair {op} {b}" + (f" variants 1:{vs}" if vs else ""))
    (rd / "decklist.txt").write_text("\n".join(paths) + "\n" + "".join(f"{x}\n" for x in lines), encoding="utf-8")
    (rd / "est_field.txt").write_text("".join(f"{ddir / (builds[i] + '.dck')}\n" for i in ids), encoding="utf-8")
    # every build's lands and curve, so a round's decks can be read at a glance (spells per mana value 0-1 .. 6+)
    builds = {}
    for p_ in plans:
        if p_.role == "b":
            curve = [0] * 6
            for c, q_ in p_.spells.items():
                curve[pool.spells[c].bucket] += q_
            builds[p_.identity] = f"{p_.n_lands}L " + "/".join(str(x) for x in curve)
    plan = {"identities": ids, "structure": {i: structure[i] for i in ids}, "field": dict(zip(ids, field.round(4).tolist())),
            "builds": builds, "lands": {i: {"build": lands_of[i][0], "variants": lands_of[i][1], **lands_of[i][2]}
                                       for i in ids},
            "shuffled_games": len(shuffled), "value_net": net_info,
            "retired": retired,
            "template_weight": lams, "adopted": adopted, "clustering": clustering, "pair_rows": len(rows),
            "games_read": n_games, "obs": len(obs), "q_values": q_drift, "q_matchups": q_match,
            "taus": list(t.taus) if t is not None else None, "games": len(lines)}
    (rd / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return plan


# ---------------------------------------------------------------------------------------------------- games

def collect(a, work: Path, r: int, name: str, decklist: Path, est_field: Path, drawlog: Path, games: int, seed: int,
            logf: Path) -> Path:
    """Serve the estimator and the copies' opponent prior for est_field's decks, then play the decklist (resumes)."""
    est = work / "est"
    run([PY, "-m", "tools.opp_pool_estimator", "export-field", "--pool-model", a.est_pool, "--hand-model", a.est_hand,
         "--vocab", a.est_vocab, "--decks", est_field, "--out", est], logf)
    prior = decklist.parent / f"{decklist.stem}_opp_prior.tsv"
    run([PY, "-m", "tools.export_constructed_opp_prior", "--decks-file", est_field, "--section", "LEAGUE",
         "--out", prior], logf)
    flags = (a.play_flags.replace("{oppnet}", repo_path(est, split_safe=False)) + f" -Daz.oppprior={repo_path(prior, split_safe=False)} -Daz.drawlog={repo_path(drawlog, split_safe=False)}"
             + f" -Daz.drawsec={a.draw_sec}")
    run([PY, "-m", "tools.collect_value_corpus", "--name", name, "--init", a.pilot_net, "--pilot-config",
         work / "pilot_config.json", "--solver-value", a.solver_value, "--decklist", repo_path(decklist, split_safe=False), "--games", games,
         "--seed", seed, "--pair-offset", 0, "--threads", a.threads, "--jvm-flags", flags], logf)
    return ROOT / "data" / "az" / f"c_{name}"


def drop_corpus(a, name: str) -> None:
    if a.keep_corpora:
        return
    shutil.rmtree(ROOT / "data" / "az" / f"c_{name}", ignore_errors=True)
    w = ROOT / "data" / "az" / f"weights_{name}.bin"
    if w.exists():
        w.unlink()


def failed_plays(logf: Path) -> int:
    return sum(line.count("AI failed to play") for line in open(logf, encoding="utf-8", errors="replace"))


def yardstick(a, work: Path, r: int, logf: Path) -> dict:
    rd = work / f"r{r:03d}"
    meta = json.loads((rd / "decks.json").read_text(encoding="utf-8"))
    builds = sorted(s for s, d in meta.items() if d["role"] == "b")
    reals = [x.strip() for x in a.yard_lists.read_text(encoding="utf-8").splitlines() if x.strip()]
    paths = [repo_path(rd / "decks" / f"{b}.dck", split_safe=False) for b in builds] + reals
    lines = []
    for d in range(a.yard_deals):
        for i in range(len(builds)):
            for j in range(len(reals)):
                k = len(builds) + j
                lines.append(f"pair {i} {k}" if (d + j) % 2 == 0 else f"pair {k} {i}")
    dl = rd / "yard_decklist.txt"
    dl.write_text("\n".join(paths) + "\n" + "".join(f"{x}\n" for x in lines), encoding="utf-8")
    ef = rd / "yard_est_field.txt"
    ef.write_text("".join(f"{rd / 'decks' / (b + '.dck')}\n" for b in builds)
                  + "".join(f"{ROOT / Path(x).relative_to(J)}\n" for x in reals), encoding="utf-8")
    name = f"{a.run}_y{r:03d}"
    collect(a, work, r, name, dl, ef, rd / "yard_draw_log.tsv", len(lines), a.seed + 7_000_000 + r, logf)
    drop_corpus(a, name)
    won = defaultdict(list)
    for g in csv.DictReader(open(rd / "yard_draw_log.tsv", encoding="utf-8"), delimiter="\t"):
        if g["deck"] in meta:
            won[meta[g["deck"]]["identity"]].append(int(g["won"]))
    per = {i: round(float(np.mean(v)), 3) for i, v in sorted(won.items())}
    allg = [x for v in won.values() for x in v]
    return {"games": len(allg), "mean_vs_real": round(float(np.mean(allg)), 4) if allg else None,
            "best": max(per.items(), key=lambda kv: kv[1]) if per else None, "per_identity": per}


# ---------------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--format-dir", type=Path, default=ROOT / "data/constructed/std_frf_2015")
    ap.add_argument("--universe", default="builder_cold", help="the format's legal pool (<format-dir>/<this>)")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--deals", type=int, default=150, help="deals per identity per round (each the build's base game)")
    ap.add_argument("--variants", type=int, default=4, help="variants per identity per round (joint posterior draws)")
    ap.add_argument("--lam-draws", type=int, default=16, help="extra posterior draws measuring the template's weight")
    ap.add_argument("--field-draws", type=int, default=64, help="posterior draws of the matchup table averaged")
    ap.add_argument("--mana-samples", type=int, default=200, help="sampled orders per goldfish evaluation")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20151101)
    ap.add_argument("--pilot-config", type=Path, default=ROOT / "checkpoints/constructed_build/frfcold4/pilot_config.json")
    ap.add_argument("--pilot-net", type=Path, default=ROOT / "checkpoints/frfcold4_pilot/gen037.pt")
    ap.add_argument("--solver-value", default=f"{J}/checkpoints/multi4/judge_v9_full.bin")
    ap.add_argument("--est-pool", type=Path, default=ROOT / "checkpoints/constructed_build/frfcold4/est_models/g044/all.pt")
    ap.add_argument("--est-hand", type=Path,
                    default=ROOT / "checkpoints/constructed_build/frfcold4/est_models/g044/hand_all.pt")
    ap.add_argument("--est-vocab", type=Path, default=ROOT / "data/constructed/std_frf_2015/builder_cold/opp_vocab_legal.tsv")
    ap.add_argument("--play-flags", default="-Daz.handzone=1 -Daz.topzones=1 -Daz.rollhold=0 "
                                            "-Daz.rollholdother=0 -Daz.rolleot=0 -Daz.oppnet={oppnet} "
                                            "-Daz.mullmargin=0.04 -Daz.gamecapsec=180 -Daz.confirmsource=1")
    ap.add_argument("--yard-every", type=int, default=5, help="the yardstick after every this many rounds (0: never)")
    ap.add_argument("--yard-deals", type=int, default=2, help="deals per (build, real list) pairing in the yardstick")
    ap.add_argument("--yard-lists", type=Path, default=ROOT / "data/constructed/std_frf_2015/rep_decks.txt")
    ap.add_argument("--retire-after", type=int, default=3,
                    help="a structure (starting or adopted) retires after this many rounds under --retire-below (hand-set)")
    ap.add_argument("--retire-below", type=float, default=0.5,
                    help="the field weight, as a fraction of a uniform share, a structure must stay under to "
                         "retire (hand-set)")
    ap.add_argument("--split-se", type=float, default=2.0,
                    help="a structure splits into clusters only when the split's held-out gain exceeds this many "
                         "standard errors (hand-set)")
    ap.add_argument("--adopt-se", type=float, default=2.0,
                    help="an identity adopts a wider colour structure only when its best off-colour spell beats its "
                         "lowest playset by more than this many standard errors (hand-set)")
    ap.add_argument("--split-distance", type=float, default=0.3,
                    help="a split's clusters must lie at least this far apart (average cosine or Jaccard distance "
                         "between their decks), so one identity's build and its near variants stay together (hand-set)")
    ap.add_argument("--land-se", type=float, default=2.0,
                    help="a build steps one land only when that side's estimated gain exceeds this many standard "
                         "errors (hand-set)")
    ap.add_argument("--value-net", action=argparse.BooleanOptionalAction, default=True,
                    help="train the value net (tools/train_value_net, deck and card forms) every round and put its "
                         "values under every identity's (card_values offsets)")
    ap.add_argument("--vn-hidden", type=int, default=128)
    ap.add_argument("--vn-weight-decays", type=float, nargs="+", default=[3.0, 10.0, 30.0, 100.0, 300.0],
                    help="the value net's weight decays, the one with the lowest held-out loss kept each round")
    ap.add_argument("--card-embedding", type=Path, default=None,
                    help="the value net's card features from this cross-format card embedding's Standard vectors "
                         "(tools/train_card_embedding --export-z); unset = the script features")
    ap.add_argument("--prior-ladder", type=Path,
                    default=ROOT / "checkpoints/card_prior/rate_coplay_std/frf_prior.tsv",
                    help="the FEATURE PRIOR: the order of cards nothing has measured, which is the whole of a round-0 "
                         "build (columns card, ladder); unset = cold_start_priors' feature prior")
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts_fx.jsonl",
                    help="the card scripts the value net's features are built from")
    ap.add_argument("--deviations", action=argparse.BooleanOptionalAction, default=True,
                    help="beside the full-draw variants, every build's single deviations (identity_build.deviations: "
                         "spell, mana, land +1/-1, colour), each paired with the build on the same deal")
    ap.add_argument("--untried-per-deck", type=int, default=4,
                    help="d_untried swaps this many of the build's lowest-mean playsets for untried cards")
    ap.add_argument("--untried-ladder", type=Path,
                    default=ROOT / "checkpoints/card_prior/rate_coplay_std/frf_prior.tsv",
                    help="the order untried cards are tried in: a ladder over the pool (columns card, ladder or power); "
                         "a missing file falls back to the means")
    ap.add_argument("--shells", type=Path, default=ROOT / "checkpoints/card_prior/shells",
                    help="tools/card_shells' output: a card whose real decks the rest of a build is unlike (below the "
                         "shells' cutoff) is kept out of that build (identity_build.decode_in_shell); unset = no check")
    ap.add_argument("--shell-embedding", type=Path, default=ROOT / "checkpoints/card_embedding/cc_pca512_fh_bal",
                    help="the co-play embedding the shells were measured in")
    ap.add_argument("--build-draws", type=int, default=100,
                    help="the build is the expected best deck over this many posterior draws (identity_build."
                         "expected_build): copies spread over cards the posterior cannot yet order; 0 = decode the means")
    ap.add_argument("--cold-prior-sd", type=float, default=0.5,
                    help="with no evidence, a spell's prior mean is TAU_START x its standardised --prior-ladder score and "
                         "its sd this many score steps (user's choice: coherence with room to explore); 0 = the old "
                         "flat prior (mean 0)")
    ap.add_argument("--plan-only", action="store_true",
                    help="plan the next unplanned round and stop before its games (to read the builds first)")
    ap.add_argument("--draw-sec", type=int, default=5,
                    help="a game still running after this many wall-clock seconds is a draw (SelfPlay -Daz.drawsec; "
                         "0 = off): board stalls between weak decks are charged as draws instead of played out "
                         "(user's choice)")
    ap.add_argument("--keep-corpora", action="store_true")
    a = ap.parse_args()

    work = ROOT / "checkpoints" / "identity_loop" / a.run
    work.mkdir(parents=True, exist_ok=True)
    logf = work / "commands.log"
    cfg = {k: str(v) for k, v in vars(a).items()}
    if (work / "run_config.json").exists():
        old = json.loads((work / "run_config.json").read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "rounds"} != {k: v for k, v in cfg.items() if k != "rounds"}:
            raise SystemExit(f"{work}/run_config.json differs from these flags: a run resumes with its own settings")
    (work / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    say("identity_loop: " + json.dumps(cfg))
    if "{oppnet}" not in a.play_flags:
        raise SystemExit("--play-flags must name the run's estimator as -Daz.oppnet={oppnet}")
    (work / "est").mkdir(exist_ok=True)
    if not (work / "pilot_config.json").exists():
        run([PY, "-m", "tools.pilot_config_variant", "--from", a.pilot_config, "--out", work / "pilot_config.json",
             "--solver-value", a.solver_value, "--oppnet", repo_path(work / "est", split_safe=False)], logf)
    pool = ib.load_pool(a.format_dir, a.universe)
    priors = ib.load_priors(a.format_dir)
    if a.prior_ladder:
        # the feature prior (the order of cards nothing has measured): the given ladder, every pool spell scored
        lad = read_ladder(a.prior_ladder)
        if lad is None:
            raise SystemExit(f"--prior-ladder {a.prior_ladder} does not exist")
        missing = sorted(c for c in pool.spells if c not in lad)
        if missing:
            raise SystemExit(f"{len(missing)} pool spells have no ladder score: {missing[:10]}")
        priors["feature_prior"] = {c: lad[c] for c in pool.spells}
    if a.shells:
        priors["shells"] = ib.Shells(a.shells, a.shell_embedding)
    say(f"pool: {len(pool.spells)} spells, {len(pool.facts)} lands; priors from {len(priors['train'])} formats")
    have = done(work)
    for r in range(a.rounds):
        rd = work / f"r{r:03d}"
        if ("plan", r) not in have:
            t0 = time.time()
            plan = plan_round(a, work, r, pool, priors, logf)
            log(work, {"step": "plan", "round": r, "sec": round(time.time() - t0, 1),
                       **{k: plan[k] for k in ("identities", "field", "template_weight", "adopted", "clustering",
                                               "pair_rows", "games_read", "obs", "q_values", "q_matchups", "taus", "retired", "builds", "shuffled_games",
                                               "value_net",
                                               "games")}})
            if a.plan_only:
                say(f"identity_loop: round {r} planned (--plan-only); its decks are in {rd / 'decks'}")
                return
        if ("collect", r) not in have:
            t0 = time.time()
            plan = json.loads((rd / "plan.json").read_text(encoding="utf-8"))
            name = f"{a.run}_r{r:03d}"
            before = failed_plays(logf)
            corpus = collect(a, work, r, name, rd / "decklist.txt", rd / "est_field.txt", rd / "draw_log.tsv",
                             plan["games"], a.seed + 1_000_000 * (r + 1), logf)
            shutil.copyfile(corpus / "variant_pairs.tsv", rd / "variant_pairs.tsv")
            drop_corpus(a, name)
            round_evidence(rd, set(pool.facts))
            rows = list(csv.DictReader(open(rd / "variant_pairs.tsv", encoding="utf-8"), delimiter="\t"))
            deals = len({x["match"] for x in rows})
            played = sum(x["played"] == "1" for x in rows)
            log(work, {"step": "collect", "round": r, "sec": round(time.time() - t0, 1), "deals": deals,
                       "variant_rows": len(rows), "variants_played": played,
                       "draw_log_rows": sum(1 for _ in open(rd / "draw_log.tsv", encoding="utf-8")) - 1,
                       "failed_plays": failed_plays(logf) - before})
        if a.yard_every and (r + 1) % a.yard_every == 0 and ("yard", r) not in have:
            t0 = time.time()
            res = yardstick(a, work, r, logf)
            log(work, {"step": "yard", "round": r, "sec": round(time.time() - t0, 1), **res})
    say("identity_loop: all rounds done")


if __name__ == "__main__":
    main()
