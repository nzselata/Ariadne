"""What is a deviation pair's TRUE value difference -- and how well does each label estimate it?

A rollout corpus labels every deviation pair with a graded difference A = V(replay @ T+H) - V(base @ T+H). Scoring
that label against the pair's own realised outcome difference is CIRCULAR at long horizons: whenever the game ends
inside H, the label IS the realised outcome. The honest reference is the pair's expected outcome difference, which
this measures directly: each sampled pair is replayed from its base game's seed, both arms (the base pick and the
alternative), into K futures RE-DETERMINISED at the turn after the deviation (the opponent's hand redealt from their
hidden pool, both libraries reshuffled, the generator reseeded -- forge.azbridge.Branch.redeterminise), with the SAME
K seeds for both arms. Q = mean over k of (outcome_alt - outcome_base) for the deviating seat.

Then every label -- the playing net's value head and, optionally, a second value net (the solver head), at each
horizon -- is scored against Q: MSE and correlation, pair by pair. Nothing in Q comes from the pair's own game past
the deviation turn, so no label can match it by construction.

*** COMBAT PAIRS (a source collected with -Daz.rollcombat). *** The pair is the combat solver's pick against its
runner-up at one declaration, and two things are read against Q. The SOLVER: Q by the solver's own margin between
the two (does a confident pick really win, and are its near-ties real ties). And each VALUE HEAD as an evaluator
(--heads): its value of the deviating seat's first position after the declaration's turn, both arms, averaged over
the K futures, so the heads are ranked on boards that combat choices actually produce, by the true difference.

The replays must reproduce the source's prefix exactly, so the JVM runs the SAME build that played the source plus
the branch hooks (--classes), with the source's weights, decks, seed, pairing offset, solver and mulligan heads --
all read from the corpus's request.json / format.json, never retyped. Rows are appended and flushed as games finish
(<out>/rollouts.tsv, one line per replay); the summary is recomputed from whatever is there.

    .venv\\Scripts\\python.exe -m tools.branch_pairs --corpus data/az/branchsrc_g080 --pairs 200 --k 16 \\
        --classes <scratch>/fb_branch/out --out data/az/branch_g080
    .venv\\Scripts\\python.exe -m tools.branch_pairs --corpus data/az/branchsrc_g080 --out data/az/branch_g080 \\
        --score-only --horizons 2,4,6,8 --second-value checkpoints/value/solverfit_p5vfit54k_head.pt
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.agent_bundle import recorded_pilot_file  # noqa: E402  a corpus's recorded pilot files


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def by_sha(want: str, patterns: list[str]) -> Path:
    """The file among `patterns` whose sha256 is `want` (the request records digests, not paths)."""
    want = want.split(":")[-1]
    for pat in patterns:
        for f in sorted(glob.glob(str(ROOT / pat)), key=os.path.getmtime, reverse=True):
            if sha256(Path(f)) == want:
                return Path(f)
    raise SystemExit(f"no file with sha256 {want[:12]} under {patterns}")


def run_conditions(corpus: Path) -> dict:
    fmt = json.loads((corpus / "format.json").read_text())
    out = {}
    for x in fmt.get("run_conditions", []):
        if "=" in x:
            k, v = x.split("=", 1)
            out[k] = v
    return out


def sample_pairs(corpus: Path, n: int, seed: int, kind: str = "all", any_source: bool = False) -> list[tuple[int, int]]:
    """(deal, role) of `n` usable deviation pairs of `kind` (policy, combat or all): replays whose prefix reproduced,
    uniformly at random. `any_source`: every pair, whatever the source replay's flag says -- the branch replays
    re-check reproduction themselves, so a source whose flag is wrong costs only replays that fail that check."""
    rows = []
    with (corpus / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            combat = r.get("type", "").startswith("combat_")
            if kind != "all" and combat != (kind == "combat"):
                continue
            if r["role"] != "0" and (r["diverged"] == "0" or any_source):
                rows.append((int(r["deal"]), int(r["role"])))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    return sorted(rows[i] for i in idx)


def play(a) -> None:
    from mtg_az.selfplay_server import SelfPlayServer
    req = json.loads((a.corpus / "request.json").read_text())
    rc = run_conditions(a.corpus)
    weights = by_sha(req["weights_sha256"], [f"checkpoints/{a.run}/gen*.bin", "data/az/weights*.bin"])
    solver = by_sha(req["solvervalue"], ["checkpoints/value/*.bin"]) if req.get("solvervalue", "None") != "None" else None
    mull = (by_sha(req["mullhead"], ["data/az/mulligan*.mull.txt"])
            if req.get("mullhead", "None") != "None" else None)
    decks = Path(rc["az.decklist"])
    pairs = sample_pairs(a.corpus, a.pairs, a.seed, a.kind, a.any_source)
    a.out.mkdir(parents=True, exist_ok=True)
    plan = a.out / "plan.tsv"
    with plan.open("w", newline="") as f:
        f.write("deal\trole\tk\tarm\n")
        for di, role in pairs:
            for k in range(a.k):
                for arm in (0, 1):
                    f.write(f"{di}\t{role}\t{k}\t{arm}\n")
    (a.out / "provenance.json").write_text(json.dumps({
        "source": str(a.corpus.resolve()), "weights": str(weights), "solver": str(solver), "mullhead": str(mull),
        "decks": str(decks), "seed": req["seed"], "pairoffset": req["pairoffset"], "pairs": len(pairs), "k": a.k,
        "classes": str(a.classes), "xexpand": rc.get("az.xexpand")}, indent=1))
    print(f"{len(pairs)} pairs x {a.k} branches x 2 arms = {2 * a.k * len(pairs)} replays; weights {weights.name}, "
          f"solver {solver and solver.name}, mull head {mull and mull.name}, decks {decks}", flush=True)
    os.environ["AZ_BRIDGE_OUT"] = str(Path(a.classes).resolve())
    # The source's own matrix and game cap, or the prefix does not reproduce: the matrix is a net input.
    flags = f"-Daz.xexpand={rc.get('az.xexpand', '1')}" + "".join(
        f" -Daz.{k}={rc['az.' + k]}" for k in ("matrix", "gamecapsec") if "az." + k in rc)
    server = SelfPlayServer(ROOT, f"branch_{a.corpus.name}", ROOT / "data" / "az" / f"serve_branch_{a.corpus.name}",
                            decks, a.threads, a.xmx, flags)
    server.start()
    try:
        server.batch(games=2 * a.k * len(pairs), seed=int(req["seed"]), corpus=a.out / "c", weights=weights,
                     temp=0.0, timeout=a.timeout, solvervalue=solver, rollout=int(req.get("rollout", "5")),
                     solvercombat=int(req["solvercombat"]) if req.get("solvercombat", "None") != "None" else None,
                     solverdiscard=int(req["solverdiscard"]) if req.get("solverdiscard", "None") != "None" else None,
                     mullhead=mull, mullheadseat=int(req["mullheadseat"]) if req.get("mullheadseat", "None") != "None" else None,
                     pairoffset=int(req.get("pairoffset", "0")),
                     extra_spec={"branchsrc": str(a.corpus.resolve()), "branchplan": str(plan.resolve())})
    finally:
        server.stop()


def q_table(out: Path) -> dict:
    """(deal, role) -> per-branch outcome differences (alt - base) for the deviating seat, both arms reproduced."""
    arms = {}
    with (out / "c" / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            code = int(r["role"])
            role, k, arm = code // 1000, (code % 1000) // 2, code % 2
            if r["diverged"] != "0":
                continue                               # the prefix did not reproduce: not this pair's state
            w, s = int(r["winner"]), int(r["dev_seat"])
            y = 0.0 if w < 0 else (1.0 if w == s else -1.0)
            arms.setdefault((int(r["deal"]), role), {}).setdefault(k, {})[arm] = y
    return {p: [ks[k][1] - ks[k][0] for k in sorted(ks) if 0 in ks[k] and 1 in ks[k]] for p, ks in arms.items()}


def mean_se(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"))


def combat_readout(a, Q: dict) -> None:
    """The solver's pick against its runner-up: Q by the solver's own margin, then each value head as an evaluator."""
    src = {}
    with (a.corpus / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("type", "").startswith("combat_") and r["role"] != "0":
                # combat rows: p_base / p_alt are the solver's minimax values of its pick and its runner-up
                src[(int(r["deal"]), int(r["role"]))] = (float(r["p_base"]) - float(r["p_alt"]), r["type"][7:])
    keys = sorted(p for p in Q if p in src)
    if not keys:
        return
    q = np.array([np.mean(Q[p]) for p in keys])
    se = np.array([np.std(Q[p], ddof=1) / np.sqrt(len(Q[p])) for p in keys])
    margin = np.array([src[p][0] for p in keys])
    kind = np.array([src[p][1] for p in keys])
    print(f"\nCOMBAT PAIRS: {len(keys)}. Q = the runner-up's outcome minus the pick's, mean over futures (negative: the "
          f"pick was better); 'runner-up better' = Q > 2 se of that pair, 'pick better' = Q < -2 se", flush=True)
    for name, m in [("all", np.ones(len(keys), bool)), ("attacks", kind == "attack"), ("blocks", kind == "block")]:
        if m.sum() < 2:
            continue
        mq, sq = mean_se(q[m])
        print(f"  {name:8s} n {m.sum():5d}  mean Q {mq:+.4f} se {sq:.4f}  runner-up better {np.mean(q[m] > 2 * se[m]):.3f}"
              f"  pick better {np.mean(q[m] < -2 * se[m]):.3f}", flush=True)
    print("  by the solver's margin (its pick minus its runner-up):", flush=True)
    for lo, hi in [(0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 9.0)]:
        m = (margin >= lo) & (margin < hi)
        if m.sum() < 2:
            continue
        mq, sq = mean_se(q[m])
        top = "inf" if hi > 1 else "%.2f" % hi
        print(f"    {lo:.2f}-{top:5s} n {m.sum():5d}  mean Q {mq:+.4f} se {sq:.4f}  |Q| mean "
              f"{np.mean(np.abs(q[m])):.4f}  runner-up better {np.mean(q[m] > 2 * se[m]):.3f}  pick better "
              f"{np.mean(q[m] < -2 * se[m]):.3f}", flush=True)
    print(f"  corr(Q, -margin) {np.corrcoef(q, -margin)[0, 1]:+.4f}; mean per-pair se {se.mean():.4f}", flush=True)
    heads_vs_q(a, keys, q, se)


def heads_vs_q(a, keys, q, se) -> None:
    """Each head's predicted difference: V(deviating seat's first position after the declaration's turn), runner-up arm
    minus pick arm, each averaged over the futures. A game over before that position reads its outcome."""
    import torch
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools import train_rnad as T
    from tools import train_rollout as R
    games = {}                                       # (deal, role, k, arm) -> (corpus game, dev seat, turn, outcome)
    with (a.out / "c" / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            code = int(r["role"])
            if r["diverged"] != "0":
                continue
            w, s = int(r["winner"]), int(r["dev_seat"])
            y = 0.0 if w < 0 else (1.0 if w == s else -1.0)
            games[(int(r["deal"]), code // 1000, (code % 1000) // 2, code % 2)] = (int(r["game"]), s,
                                                                                  int(r["decl_turn"]), y)
    c = RnadCorpus(a.out / "c", expect_layout_hash=LAYOUT_HASH)
    first = {}                                       # corpus game -> {(seat, turn): its first row}
    for i in np.lexsort((c.decision_index, c.game)):
        first.setdefault(int(c.game[i]), {}).setdefault((int(c.seat[i]), int(c.turn[i])), int(i))
    row_of = {}
    for key, (g, s, t, y) in games.items():
        later = [(tt, r) for (ss, tt), r in first.get(g, {}).items() if ss == s and tt > t]
        row_of[key] = min(later)[1] if later else None
    by_pair = {}
    for (di, role, k, arm), (g, s, t, y) in games.items():
        by_pair.setdefault((di, role), []).append((arm, row_of[(di, role, k, arm)], y))
    rows = np.array(sorted({r for r in row_of.values() if r is not None}), dtype=np.int64)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    heads = {"playing net (value.npy)": np.asarray(np.load(a.out / "c" / "value.npy", mmap_mode="r"))}
    if a.heads:
        feed = NetFeed(torch, dev, c, Path(recorded_pilot_file(run_conditions(a.corpus), "card_matrix")))
        for h in a.heads:
            ck = torch.load(h, map_location=dev, weights_only=False)
            net = T.build_net(c, feed, dev, int(ck.get("trunk_depth", 3)), int(ck.get("hidden_dim", 1024)))
            net.load_state_dict(ck["model_state_dict"])
            net.eval()
            full = np.zeros(len(c.game), np.float32)
            full[rows] = R._succ_values(net, c, feed, rows, dev)
            heads[Path(h).stem] = full
            del net
    sig = np.abs(q) > 2 * se
    print(f"\nVALUE HEADS as evaluators of the boards the two choices lead to ({sig.sum()} pairs with |Q| > 2 se):",
          flush=True)
    for name, vals in heads.items():
        pred = np.full(len(keys), np.nan)
        for j, p in enumerate(keys):
            arm = {0: [], 1: []}
            for ar, r, y in by_pair.get(p, []):
                arm[ar].append(y if r is None else float(vals[r]))
            if arm[0] and arm[1]:
                pred[j] = np.mean(arm[1]) - np.mean(arm[0])
        m = ~np.isnan(pred)
        agree = np.mean(np.sign(pred[m & sig]) == np.sign(q[m & sig])) if (m & sig).any() else float("nan")
        print(f"  {name[:40]:40s} corr {np.corrcoef(pred[m], q[m])[0, 1]:+.4f}  sign agreement where Q is clear "
              f"{agree:.3f}  slope of Q on prediction {np.polyfit(pred[m], q[m], 1)[0]:.2f}", flush=True)


def score(a) -> None:
    import torch
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    from tools import train_rollout as R
    Q = {p: d for p, d in q_table(a.out).items() if len(d) >= max(2, a.min_k)}
    if not Q:
        raise SystemExit("no pair has enough reproduced branches yet")
    kk = np.array([len(d) for d in Q.values()])
    q = {p: float(np.mean(d)) for p, d in Q.items()}
    q_se = np.array([np.std(d, ddof=1) / np.sqrt(len(d)) for d in Q.values()])
    print(f"pairs with Q: {len(Q)} (branches per pair: median {np.median(kk):.0f}, min {kk.min()}); "
          f"Q sd across pairs {np.std(list(q.values())):.3f}, mean per-pair se {q_se.mean():.3f}", flush=True)
    combat_readout(a, Q)
    Q = {p: d for p, d in Q.items() if p[1] > 0}        # combat roles are negative
    if not Q:
        return
    q = {p: float(np.mean(d)) for p, d in Q.items()}
    corpus = RnadCorpus(a.corpus, expect_layout_hash=LAYOUT_HASH)
    tsv = a.corpus / "rollouts.tsv"
    values = {"playing net (value.npy)": None}
    if a.second_value:
        from mtg_az.rnad_feed import NetFeed
        from tools import train_rnad as T
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        feed = NetFeed(torch, dev, corpus, Path(recorded_pilot_file(run_conditions(a.corpus), "card_matrix")))
        ck = torch.load(a.second_value, map_location=dev, weights_only=False)
        net = T.build_net(corpus, feed, dev, int(ck.get("trunk_depth", 3)), int(ck.get("hidden_dim", 1024)))
        net.load_state_dict(ck["model_state_dict"])
        net.eval()
        values[Path(a.second_value).stem] = R._succ_values(net, corpus, feed, np.arange(len(corpus.game)), dev)
    keys = sorted(Q)
    qv = np.array([q[p] for p in keys])
    # The REALISED outcome difference of the source pair, scored the same way: the single-draw estimate the
    # branches average over, and the noise floor every label is also carrying.
    D0 = R.load_deviations(corpus, tsv, horizon=0)
    pos0 = {(int(d), int(r)): i for i, (d, r) in enumerate(zip(D0["deal"], D0["role"]))}
    real = np.array([D0["adv"][pos0[p]] if p in pos0 else np.nan for p in keys])
    ok = ~np.isnan(real)
    print(f"  {'realised outcome diff (1 draw)':34s} MSE vs Q {np.mean((real[ok] - qv[ok]) ** 2):.4f}  "
          f"corr {np.corrcoef(real[ok], qv[ok])[0, 1]:.4f}", flush=True)
    base_err = None
    for name, vals in values.items():
        for H in [int(h) for h in a.horizons.split(",")]:
            D = R.load_deviations(corpus, tsv, horizon=H, values=vals, tail_v=True)
            pos = {(int(d), int(r)): i for i, (d, r) in enumerate(zip(D["deal"], D["role"]))}
            lab = np.array([D["adv"][pos[p]] if p in pos else np.nan for p in keys])
            m = ~np.isnan(lab)
            err = (lab - qv) ** 2
            line = (f"  {name[:22]:22s} H={H:<3d}          MSE vs Q {np.nanmean(err):.4f}  "
                    f"corr {np.corrcoef(lab[m], qv[m])[0, 1]:.4f}")
            if base_err is None:
                base_err = err
            else:
                d = err - base_err
                line += f"  vs first row {np.nanmean(d):+.4f} se {np.nanstd(d, ddof=1) / np.sqrt(m.sum()):.4f}"
            print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="the SOURCE rollout corpus (request.json, bases.tsv)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", default="p5pilot", help="checkpoints/<run> holds the source's weights (found by sha256)")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--k", type=int, default=16, help="re-determinised futures per arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", type=Path, default=ROOT / "forge-bridge" / "out",
                    help="the build that played the source plus the branch hooks")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--xmx", default="12g")
    ap.add_argument("--timeout", type=float, default=6 * 3600)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--horizons", default="2,4,6,8,10")
    ap.add_argument("--min-k", type=int, default=4, help="pairs with fewer reproduced branches are not scored")
    ap.add_argument("--kind", choices=("all", "policy", "combat"), default="all",
                    help="which deviation pairs to sample: the policy's, the combat solver's (-Daz.rollcombat), or both")
    ap.add_argument("--any-source", action="store_true",
                    help="sample pairs whatever the source replay's diverged flag says (the branch replays re-check)")
    ap.add_argument("--heads", type=Path, nargs="*", default=[],
                    help="combat pairs: value nets (.pt) to rank as evaluators of the boards each choice leads to")
    ap.add_argument("--second-value", type=Path, default=None,
                    help="a second value net (.pt) to grade with, e.g. the solver head")
    a = ap.parse_args()
    if not a.score_only:
        play(a)
    score(a)


if __name__ == "__main__":
    main()
