"""Train the combat solver's value head to RANK, from same-seed pairs where it played its runner-up.

The solver picks the plan its value head scores highest, and without this nothing tests that choice:
combat is declared by the solver rather than the policy, so it never enters the corpus and no ordinary
replay deviates on it. Fitted by OUTCOME REGRESSION over spell rows, the head never sees a board from a
plan it rejected, and cannot learn where its own ranking is wrong. A refit that way can fit better and
rank worse: held-out MSE falls while the top-2 margin shrinks and play gets worse.

`-Daz.rollcombat=N` fixes the data: each base game is replayed taking the solver's RUNNER-UP at one
declaration, so every pair is a direct test of one ranking decision with the deal luck cancelled by the
shared seed. This trains on those pairs.

WHAT IS RANKED, AND WHAT LABELS IT
  * The two states are the post-combat boards themselves: `s_chosen` from the base game and `s_alt` from
    the replay, both the declaring seat's first row at or after the declaration's turn. Both are already
    in the corpora -- no state has to be synthesised.
  * The label is the graded advantage at --horizon H, or the game outcome (--horizon outcome).
    *** THE GRADER IS NOT THE LEARNER. *** The label comes from the corpus `value` column, which is the
    POLICY net's value head; the net trained here is the SOLVER's ranking head. Grading a head with
    itself would only confirm its existing preference.
  * MIND WHAT H=0 MEANS HERE. At H=0 the label is the policy head's own opinion of the two post-combat
    boards, so training on it DISTILS the policy's value head into the solver's -- legitimate, but it
    learns nothing from what actually happened. H>=1 mixes in realised consequence; `outcome` is pure
    consequence and pays for it in variance (only a small share of pairs change a winner).

THE LOSS is pairwise-logistic on the margin the solver actually consumes, `(V(s_alt) - V(s_chosen))/tau`,
against the sign of the advantage, weighted by its size. tau defaults to 0.01 because the head's margins
are small, far below 1: at tau=1 the loss is flat at the scale the solver decides by.
A small outcome-regression term (--anchor-weight) keeps the absolute scale pinned, since a pure
difference loss leaves it free to drift.

*** GATE IT ON A PAIRED PLAY EVAL, NOT ON THIS SCRIPT'S NUMBERS. *** The standing lesson from the refit
is that a better fit was a worse ranker; held-out pair accuracy here is necessary, not sufficient.

    .venv\\Scripts\\python.exe tools\\train_solver_rank.py --corpus data\\az\\c_p4pilot_g026 \\
        --init checkpoints\\value\\forgevf_m10.pt --out checkpoints\\value\\solver_rank_g026.pt --horizon 1
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH                       # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus                   # noqa: E402
from mtg_az.rnad_feed import NetFeed                        # noqa: E402
from tools.train_rnad import build_net, save_checkpoint     # noqa: E402
from tools.train_value import value_of                      # noqa: E402


LAM_MAX_H = 12          # horizons blended into a lambda-return before the outcome term takes over


def build_pairs(corpus, rollouts: Path, horizon) -> list[tuple[int, int, float, float]]:
    """(row of the chosen board, row of the runner-up board, advantage, the head's own margin)."""
    game = np.asarray(corpus.game)
    turn = np.asarray(corpus.turn)
    seat = np.asarray(corpus.seat)
    val = np.load(Path(corpus.dir) / "value.npy").astype(np.float64)   # the POLICY head: the grader
    order = np.lexsort((turn, seat, game))
    g_s, t_s, se_s = game[order], turn[order], seat[order]
    idx: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or g_s[i] != g_s[start] or se_s[i] != se_s[start]:
            idx[(int(g_s[start]), int(se_s[start]))] = (t_s[start:i], order[start:i])
            start = i

    def row_at(g: int, s: int, t: int):
        """The declaring seat's first row at or after turn t -- i.e. once that combat has resolved."""
        e = idx.get((g, s))
        if e is None:
            return None
        ts, rows = e
        k = int(np.searchsorted(ts, t, side="left"))
        return int(rows[k]) if k < len(rows) else None

    base_win, out = {}, []
    with rollouts.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] == "0":
                base_win[r["deal"]] = int(r["winner"])
                continue
            if not r.get("type", "").startswith("combat_") or r["diverged"] == "1":
                continue
            s, gb, gr = int(r["dev_seat"]), int(r["base_game"]), int(r["game"])
            t = int(r.get("decl_turn", -1))
            if t < 0:
                continue
            rb, rr = row_at(gb, s, t), row_at(gr, s, t)          # the two post-combat boards
            if rb is None or rr is None:
                continue
            wb, wr = base_win.get(r["deal"], -1), int(r["winner"])
            out_adv = (None if wb < 0 or wr < 0
                       else float((1 if wr == s else -1) - (1 if wb == s else -1)))
            if horizon == "outcome":
                if out_adv is None:
                    continue
                adv = out_adv
            elif isinstance(horizon, float):
                # *** THE LAMBDA-RETURN LABEL, BECAUSE A FIXED HORIZON IS BADLY BIASED. ***
                # A graded advantage at a short fixed H correlates only weakly with the outcome the two
                # games actually reached, and often disagrees in sign on pairs that changed a winner.
                # The agreement climbs monotonically with H, so the error is the value head's
                # SHORT-HORIZON bias, not noise -- and a model flexible enough to fit an inaccurate
                # proxy gets good at the proxy and worse at the game, which paired play evals confirm.
                # So blend every horizon with the realised result, weighting later evidence more:
                #     (1-lam) * sum_k lam^k * V_{T+k}   +   lam^K * outcome
                # lam -> 0 is the old H=1 label; lam -> 1 is the pure outcome, unbiased but nonzero on
                # only the few pairs that change a winner. The blend keeps every pair informative while trusting the truth.
                lam = horizon
                wsum = 0.0
                acc = 0.0
                k = 1
                while k <= LAM_MAX_H:
                    lb, lr = row_at(gb, s, t + k), row_at(gr, s, t + k)
                    if lb is None or lr is None:
                        break
                    w = (1.0 - lam) * lam ** (k - 1)
                    acc += w * float(val[lr] - val[lb])
                    wsum += w
                    k += 1
                if out_adv is not None:
                    w = lam ** (k - 1)
                    acc += w * out_adv
                    wsum += w
                if wsum <= 0:
                    continue
                adv = acc / wsum          # renormalised: a game that ended early is not down-weighted
            else:
                lb, lr = row_at(gb, s, t + horizon), row_at(gr, s, t + horizon)
                if lb is None or lr is None:
                    continue
                adv = float(val[lr] - val[lb])
            out.append((rb, rr, adv, float(r["p_base"]) - float(r["p_alt"])))
    return out


def batched_values(net, feed, corpus, rows: np.ndarray, batch_size: int, device, grad: bool):
    """V for exactly these rows, returned in a row -> tensor-index map (iter_batches may reorder)."""
    want = np.unique(rows)
    vals, where = [], {}
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for b in corpus.iter_batches(want, batch_size, shuffle=False):
            d = b.to_torch(torch, device)
            v = value_of(net, feed, d)
            for j, rw in enumerate(b.row):
                where[int(rw)] = (len(vals), j)
            vals.append(v)
    return vals, where


def gather(vals, where, rows) -> torch.Tensor:
    return torch.stack([vals[where[int(r)][0]][where[int(r)][1]] for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, nargs="+", required=True)
    ap.add_argument("--rollouts", type=Path, nargs="+",
                    help="rollouts.tsv per corpus; defaults to <corpus>/rollouts.tsv")
    ap.add_argument("--init", type=Path, required=True, help="the value net to start from (its layout)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--horizon", default="1",
                    help="the LABEL. An integer is turns past the declaration (0 = the combat itself, NOT "
                         "train_rollout's convention where 0 means the outcome); 'outcome' is the realised "
                         "result; 'lam:0.8' is a lambda-return blending every horizon with the outcome. A fixed "
                         "short horizon is badly biased -- it often disagrees with the outcome on decisive "
                         "pairs -- so prefer lam: see build_pairs")
    ap.add_argument("--keep-ref", type=float, default=1.0,
                    help="*** THE COLLATERAL-DAMAGE TERM, AND IT IS THE POINT. *** Weight of an L2 penalty "
                         "pulling V toward the FROZEN head's value on a broad sample of states (--keep-rows), "
                         "not just the pair rows. We sample only a small fraction of a generation's combat "
                         "declarations, but the update moves every parameter and so re-ranks all the others "
                         "too -- where the head was already monotone against outcomes. Without this, the "
                         "head plays WORSE in proportion to how far it moves, which is what an "
                         "unconstrained update on a good function looks like. 0 disables it")
    ap.add_argument("--keep-rows", type=int, default=20000,
                    help="rows sampled per corpus for the keep-ref penalty")
    ap.add_argument("--hinge-k", type=float, default=1.0,
                    help="--loss hinge: the separation demanded, as a multiple of |advantage|")
    ap.add_argument("--loss", choices=("corr", "hinge", "regress", "logistic"), default="regress",
                    help="'regress' fits the MARGIN to the measured advantage (both are value differences, so "
                         "they should match in size, not only in sign) -- this is what moves separation. "
                         "'logistic' scores only the sign and can improve accuracy purely by "
                         "leaning to the majority class, leaving corr and margin flat")
    ap.add_argument("--balance", action=argparse.BooleanOptionalAction, default=True,
                    help="equalise the weight of better/worse pairs. The chosen plan wins most informative "
                         "pairs, so without this a constant bias toward it raises accuracy while learning nothing")
    ap.add_argument("--huber-delta", type=float, default=0.2,
                    help="--loss regress: below this the fit is squared, above it linear, so a handful of huge "
                         "swings cannot drag the whole head")
    ap.add_argument("--tau", type=float, default=0.01,
                    help="margin scale of the logistic. The head's margins are far below 1, so a "
                         "tau near 1 makes the loss flat exactly where the solver decides")
    ap.add_argument("--anchor-weight", type=float, default=0.1,
                    help="weight of an outcome-regression term on the same rows: a pure difference loss "
                         "constrains only V(a) - V(b) and lets the absolute scale drift")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-pairs", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.15, help="share of GAMES held out")
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--value-head-only", action="store_true",
                    help="freeze the trunk; only the value head moves")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    if a.horizon == "outcome":
        horizon = "outcome"
    elif a.horizon.startswith("lam:"):
        horizon = float(a.horizon.split(":", 1)[1])      # a float means a lambda-return
    else:
        horizon = int(a.horizon)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    net, parts = None, []
    for k, cp in enumerate(a.corpus):
        c = RnadCorpus(cp, expect_layout_hash=LAYOUT_HASH)
        f = NetFeed(torch, a.device, c, a.matrix)
        if net is None:
            net = build_net(c, f, a.device, a.trunk_depth, a.hidden_dim)
            net.load_state_dict(torch.load(a.init, map_location=a.device,
                                           weights_only=False)["model_state_dict"])
        ro = (a.rollouts[k] if a.rollouts and k < len(a.rollouts) else cp / "rollouts.tsv")
        pairs = build_pairs(c, ro, horizon)
        games = np.asarray(c.game)
        held = set(rng.choice(np.unique(games), max(1, int(len(np.unique(games)) * a.holdout)),
                              replace=False).tolist())
        tr = [p for p in pairs if int(games[p[0]]) not in held]
        te = [p for p in pairs if int(games[p[0]]) in held]
        parts.append((c, f, tr, te))
        print(f"{cp.name}: {len(pairs)} pairs ({len(tr)} train / {len(te)} held out), "
              f"informative |adv|>0: {sum(1 for p in pairs if abs(p[2]) > 1e-9)}", flush=True)
    if not any(len(p[2]) for p in parts):
        raise SystemExit("no combat pairs: was the batch played with -Daz.rollcombat > 0?")

    def evaluate():
        """Held-out pair accuracy: does the head order the pair the way the advantage did?

        Plain accuracy counts a 0.001 swing and a 0.5 swing alike, and many pairs are near-ties whose
        label is noise -- so a head can look better by winning coin flips. `acc_w` weights each pair by the
        size of the advantage it is being judged on, which is what the loss optimises and what play cares
        about. `corr` and `margin` say whether the head SEPARATES the pairs or merely orders them: a head
        can order better (AUC up) while its margins shrink, which is the failure this is watching for.
        """
        net.eval()
        hit = n = agree0 = 0
        wh = wt = 0.0
        ds, advs = [], []
        for c, f, _, te in parts:
            if not te:
                continue
            rows = np.array([r for p in te for r in (p[0], p[1])])
            vals, where = batched_values(net, f, c, rows, 1024, a.device, grad=False)
            for rb, rr, adv, _ in te:
                if abs(adv) < 1e-9:
                    continue
                d = float(gather(vals, where, [rr])[0] - gather(vals, where, [rb])[0])
                ok = (d > 0) == (adv > 0)
                hit += int(ok)
                n += 1
                agree0 += int(d < 0)
                wh += abs(adv) * ok
                wt += abs(adv)
                ds.append(d)
                advs.append(adv)
        net.train()
        corr = float(np.corrcoef(ds, advs)[0, 1]) if len(ds) > 2 and np.std(ds) > 0 else float("nan")
        return {"pairs": n, "acc": round(hit / max(1, n), 4),
                "acc_w": round(wh / max(1e-9, wt), 4),
                "corr": round(corr, 4),
                "margin": round(float(np.mean(np.abs(ds))) if ds else 0.0, 5),
                "kept_pick": round(agree0 / max(1, n), 4)}

    print("START  held-out " + json.dumps(evaluate()), flush=True)
    # The keep-ref reference: the FROZEN head's value on a broad sample of states, captured before a single
    # update. Sampled from the whole corpus, not the pair rows -- the states the pairs never mention are
    # exactly the ones an unconstrained update quietly re-ranks.
    keep_rng = np.random.default_rng(a.seed + 7)
    keep_pools, ref_vals = [], []
    for c, f, _, _ in parts:
        if a.keep_ref <= 0:
            keep_pools.append(None)
            ref_vals.append({})
            continue
        pool = keep_rng.choice(len(c), min(a.keep_rows, len(c)), replace=False)
        vals, where = batched_values(net, f, c, pool, 1024, a.device, grad=False)
        ref_vals.append({int(r): float(gather(vals, where, [r])[0]) for r in pool})
        keep_pools.append(pool)
    if a.keep_ref > 0:
        print(f"keep-ref: holding the head to the frozen values on {len(keep_pools[0]):,} sampled states "
              f"(weight {a.keep_ref})", flush=True)
    params = list(net.value_head.parameters()) if a.value_head_only else list(net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    best = (evaluate()["acc"], copy.deepcopy(net.state_dict()), 0)
    t0 = time.time()
    for ep in range(a.epochs):
        for pi, (c, f, tr, _) in enumerate(parts):
            keep_pool, ref_val = keep_pools[pi], ref_vals[pi]
            perm = rng.permutation(len(tr))
            for s in range(0, len(perm), a.batch_pairs):
                chunk = [tr[i] for i in perm[s:s + a.batch_pairs]]
                chunk = [p for p in chunk if abs(p[2]) > 1e-9]
                if not chunk:
                    continue
                rows = np.array([r for p in chunk for r in (p[0], p[1])])
                vals, where = batched_values(net, f, c, rows, 1024, a.device, grad=True)
                vb = gather(vals, where, [p[0] for p in chunk])
                vr = gather(vals, where, [p[1] for p in chunk])
                adv = torch.tensor([p[2] for p in chunk], device=a.device, dtype=vb.dtype)
                d = vr - vb
                # *** CLASS-BALANCED, BECAUSE A BASE-RATE SHIFT IS NOT LEARNING. ***
                # The chosen plan is better in most informative pairs, so any loss scored on the SIGN of the
                # margin can be satisfied by leaning toward the chosen side: accuracy then rises in lockstep
                # with kept_pick while corr and the margin itself sit still. Equalising the weight of the two
                # label signs removes the free lunch.
                w = torch.ones_like(adv)
                if a.balance:
                    pos, neg = (adv > 0), (adv < 0)
                    if pos.any() and neg.any():
                        w = torch.where(pos, 0.5 / pos.float().mean(), w)
                        w = torch.where(neg, 0.5 / neg.float().mean(), w)
                if a.loss == "corr":
                    # *** SCALE- AND OFFSET-FREE. *** Pearson correlation between the head's margin and the
                    # measured advantage, over the batch. A constant bias cancels (offset-invariant) and so
                    # does shrinking every margin by the same factor (scale-invariant), so neither of the two
                    # ways the earlier losses "improved" can register here. It can only be reduced by getting
                    # the SHAPE right, which is what ranking is.
                    dc = d - (d * w).sum() / w.sum()
                    ac = adv - (adv * w).sum() / w.sum()
                    num = (w * dc * ac).sum()
                    den = torch.sqrt((w * dc * dc).sum() * (w * ac * ac).sum()).clamp_min(1e-8)
                    loss = -(num / den)
                elif a.loss == "hinge":
                    # Demand a separation PROPORTIONAL to how much the outcome actually differed, and pay
                    # nothing for exceeding it: the gradient can only ever push the two boards apart, never
                    # together, which is the failure mode of fitting d to a noisy adv.
                    loss = (torch.nn.functional.relu(a.hinge_k * adv.abs() - torch.sign(adv) * d) * w).mean()
                elif a.loss == "regress":
                    # *** BOTH SIDES ARE VALUE DIFFERENCES, SO FIT ONE TO THE OTHER. *** adv is the policy
                    # head's value H turns on, replay minus base; d is this head's difference over the same two
                    # boards. A value function is a martingale in expectation, so d SHOULD equal adv -- and
                    # fitting the magnitude is what moves separation, which a sign loss never asked for.
                    loss = (torch.nn.functional.huber_loss(d, adv, reduction="none", delta=a.huber_delta)
                            * w).mean()
                else:
                    loss = (torch.nn.functional.softplus(-torch.sign(adv) * d / a.tau) * adv.abs() * w).mean()
                if a.keep_ref > 0 and keep_pool is not None:
                    # Hold the head still WHERE THE PAIRS SAY NOTHING. The reference is the frozen head's own
                    # value on states drawn from the whole corpus, so the update is free to re-rank the boards
                    # the pairs speak to and pays for anything it changes elsewhere.
                    kr = keep_rng.choice(keep_pool, min(a.batch_pairs, len(keep_pool)), replace=False)
                    kv, kw = batched_values(net, f, c, kr, 1024, a.device, grad=True)
                    cur = gather(kv, kw, kr)
                    ref = torch.tensor([ref_val[int(x)] for x in kr], device=a.device, dtype=cur.dtype)
                    loss = loss + a.keep_ref * ((cur - ref) ** 2).mean()
                if a.anchor_weight > 0:
                    res = torch.tensor(
                        np.concatenate([np.asarray(c.result)[[p[0] for p in chunk]],
                                        np.asarray(c.result)[[p[1] for p in chunk]]]),
                        device=a.device, dtype=vb.dtype)
                    loss = loss + a.anchor_weight * ((torch.cat([vb, vr]) - res) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        ev = evaluate()
        print(f"EPOCH {ep + 1}  held-out " + json.dumps(ev), flush=True)
        if ev["acc"] > best[0]:
            best = (ev["acc"], copy.deepcopy(net.state_dict()), ep + 1)
    net.load_state_dict(best[1])
    print(f"BEST epoch {best[2]} held-out pair accuracy {best[0]:.4f} in {time.time() - t0:.0f} s", flush=True)
    if not a.no_export:
        # The checkpoint must carry the fields export_weights rebuilds the net from: omit them and it
        # constructs a differently shaped net, loads strict=False, and exports a partly random actor.
        save_checkpoint(net, parts[0][0],
                        argparse.Namespace(hidden_dim=a.hidden_dim, trunk_depth=a.trunk_depth,
                                           corpus=[str(p) for p in a.corpus], init=str(a.init)),
                        a.out, stats={"rank_fit": best[0], "rank_epoch": best[2],
                                      "horizon": str(horizon), "tau": a.tau,
                                      "anchor_weight": a.anchor_weight})
        subprocess.run([sys.executable, str(ROOT / "tools" / "export_weights.py"),
                        "--model", str(a.out), "--out", str(a.out.with_suffix(".bin"))], check=True)
        print(f"wrote {a.out} and {a.out.with_suffix('.bin')}", flush=True)
    print("*** NOT VALIDATED UNTIL A PAIRED PLAY EVAL SAYS SO: a better fit was a worse ranker before. ***")


if __name__ == "__main__":
    main()
