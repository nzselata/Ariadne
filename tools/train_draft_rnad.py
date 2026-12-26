"""R-NaD on a draft pod: train the drafter and the builder from a Java-written corpus.

One generation. `tools/phase4_loop.py` is what alternates generate -> train -> export.

*** THE POD IS ZERO-SUM BY CENTRING, NOT BY CONSTRUCTION. ***
Win shares do not sum to a constant: a seat's share is wins over DECIDED games, and pods drop a
different number of games each. R-NaD's convergence argument needs a zero-sum game, so the reward
is `share_i - mean(share)` over the pod. That is the n-player analogue of the two-seat +1/-1 the
gameplay trainer uses, and it is why `share` is stored per row rather than a win flag.

*** EACH SEAT'S TRAJECTORY IS ITS OWN TIMELINE, WHICH IS NOT TRUE OF A GAME. ***
`rnad.vtrace_game` scans one game's INTERLEAVED timeline because between two of a seat's decisions
the opponent acts, and the importance ratio has to span those moves. A draft has no such
interleaving within a seat's sequence: seat 3's picks follow one another, and the other seats'
picks are not rows on seat 3's trajectory. So the same function is called with `actors` all equal
to the player, which is the single-actor special case -- `c_is` resets to 1 at every row, so the
ratio is per-row, and the regularisation coefficient `sgn` is +1 throughout. The seats interact
through WHAT IS PASSED, which reaches the policy as the state (`seen`), not through the estimator.

Reusing the tested function rather than writing the single-actor scan by hand is deliberate: it is
the same code path the gameplay trainer runs, with its planted-defect tests, and a second
implementation of a v-trace recursion is exactly the kind of thing that agrees until it does not.

    .venv\\Scripts\\python.exe -m tools.train_draft_rnad --draft-corpus <dir> --build-corpus <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az import rnad, train_speed                             # noqa: E402
from mtg_deckbuild.draft_net import DraftNet, MAX_SEQ, pad_optim_state   # noqa: E402
from mtg_deckbuild.net import DeckBuilderNet                     # noqa: E402
from tools.draft_state import (BuildBatcher, DraftBatcher,       # noqa: E402
                               load_columns, load_universe)


def row_batches(batcher, n_rows: int, batch: int, shuffle_seed=None):
    """Row-index batches that never MIX rows the actor treated differently.

    Grouped by `absent_key` first, chunked second. A batch holding both a row where the actor
    skipped seen_proj/seq_proj and one where it applied them cannot be expressed by torch's
    single per-batch flag, so some of its rows would be computed as a different function than the
    one that generated them.
    """
    import numpy as np
    rows = np.arange(n_rows)
    key = batcher.absent_key(rows)
    out = []
    for k in np.unique(key):
        g = rows[key == k]
        if shuffle_seed is not None:
            np.random.RandomState(shuffle_seed + int(k)).shuffle(g)
        for i in range(0, len(g), batch):
            out.append(g[i:i + batch])
    return out


def build_step_logp(net, batcher, t, device, temperature_scores=True):
    """One build trajectory's per-step log-policy, EXACTLY as the actor derived it.

    Returns (scores, logp, legal, chosen, value) where `scores` are the raw NeuRD scores
    (target_share - counts)/T and `logp` their masked log-softmax. One net call per trajectory.
    """
    state, counts, legal, chosen, lim = batcher.trajectory(t, device)
    logits, value = net(**state)
    scores = batcher.step_logits(logits, counts, legal, lim)
    logp = torch.log_softmax(scores.masked_fill(~legal, float("-inf")), dim=-1)
    return scores, logp, legal, chosen, value


def anchor_logp(anchors, state, legal, alpha: float):
    """log pi_reg = alpha * log pi_prev + (1 - alpha) * log pi_prev_prev, per action.

    Interpolated in LOG space, so the result is a geometric mean of the two anchor policies and is
    deliberately left UNNORMALISED -- which is what the reference does, and what the KL and the
    per-action q_vr term are defined against. `anchors` is (prev, prev_prev); when they are the
    same object (generation 0, or the first phase) this is just that one anchor and the ratio
    against the current net is exactly zero at generation 0.
    """
    prev, prev_prev = anchors
    with torch.no_grad():
        lp = torch.log_softmax(prev(**state)[0].masked_fill(legal <= 0, float("-inf")), dim=-1)
        if prev_prev is prev:
            return lp
        lp2 = torch.log_softmax(prev_prev(**state)[0].masked_fill(legal <= 0, float("-inf")), dim=-1)
    return alpha * lp + (1.0 - alpha) * lp2


def trajectories(pod: np.ndarray, seat: np.ndarray):
    n = len(pod)
    start = 0
    for i in range(1, n + 1):
        if i == n or pod[i] != pod[start] or seat[i] != seat[start]:
            yield slice(start, i)
            start = i


def centred_rewards(cols: dict, traj: list[slice]) -> np.ndarray:
    """One reward per trajectory: the seat's share minus its POD's mean share.

    Centred within the pod, not over the whole corpus: pods differ in how hard their eight seats
    were to beat, and a global mean would import that between-pod variation into every seat's
    reward as a constant offset. Within a pod the eight rewards sum to zero, which is the property
    the transform needs.
    """
    pod = np.asarray(cols["pod"]).ravel()
    share = np.asarray(cols["share"]).ravel().astype(np.float64)
    r = np.array([share[sl.start] for sl in traj])
    p = np.array([pod[sl.start] for sl in traj])
    out = np.zeros_like(r)
    for q in np.unique(p):
        m = p == q
        out[m] = r[m] - r[m].mean()
    return out


def vtrace_targets(values, ratios, kl, reward, eta, gamma, lam, c_bar, rho_bar, n_players):
    """Per-trajectory v-trace. Returns (v_target, disc_rew, next_vt, is_carry)."""
    n = len(values)
    actors = np.zeros(n, dtype=np.int64)          # single-actor sequence; see the module docstring
    result = np.full(n, reward, dtype=np.float64)
    return rnad.vtrace_game(values, actors, result, kl, ratios, 0, eta=eta, gamma=gamma,
                            lam=lam, c_bar=c_bar, rho_bar=rho_bar, n_players=n_players)


def run_build_head(net, batcher, cols, opt, args, device, anchors, log, epoch=0):
    """The BUILD head, trajectory-shaped because the actor is.

    A seat's 40 steps share ONE net query, so a trajectory is the unit of both the forward pass and
    the update -- scoring rows independently would compute a different policy than the one that
    generated them. Otherwise identical to the draft head: v-trace over the trajectory, NeuRD on
    the per-step scores.
    """
    pod = np.asarray(cols["pod"]).ravel()
    seat = np.asarray(cols["seat"]).ravel()
    traj = list(trajectories(pod, seat))
    rewards = centred_rewards(cols, traj)
    mu = np.asarray(cols["mu"]).ravel().astype(np.float64)
    n_rows = len(pod)
    T = len(batcher)
    assert T == len(traj), f"{T} batcher trajectories against {len(traj)} corpus trajectories"

    cur_lp = np.zeros(n_rows)
    kl_row = np.zeros(n_rows)
    val_row = np.zeros(n_rows)
    net.eval()
    with torch.no_grad():
        for t, sl in enumerate(traj):
            _, logp, legal, chosen, value = build_step_logp(net, batcher, t, device)
            rlogp = _anchor_step_logp(anchors, batcher, t, device, args.alpha)
            pi = logp.exp() * legal
            kl = (pi * torch.where(legal, logp - rlogp, torch.zeros_like(logp))).sum(-1)
            take = torch.gather(logp, 1, chosen.unsqueeze(1)).squeeze(1)
            cur_lp[sl] = take.double().cpu().numpy()
            kl_row[sl] = kl.double().cpu().numpy()
            # ONE value per trajectory: the actor produced one, at the empty prefix.
            val_row[sl] = float(value)

    ratios = np.exp(cur_lp) / np.clip(mu, 1e-9, None)
    if epoch == 0:
        log["is_ratio"] = [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))]
    else:
        log["is_ratio_last_epoch"] = [float(np.min(ratios)), float(np.median(ratios)),
                                      float(np.max(ratios))]

    v_t = np.zeros(n_rows)
    d_r = np.zeros(n_rows)
    n_vt = np.zeros(n_rows)
    is_c = np.zeros(n_rows)
    for sl, rew in zip(traj, rewards):
        a, b, c, d = vtrace_targets(val_row[sl], ratios[sl], kl_row[sl], rew,
                                    args.eta, args.gamma, args.lam, args.c_bar, args.rho_bar,
                                    args.n_players)
        v_t[sl], d_r[sl], n_vt[sl], is_c[sl] = a, b, c, d

    net.train()
    order = np.random.RandomState(args.seed + epoch).permutation(T)
    tot_p = tot_v = 0.0
    nb = 0
    wwd_aux: list[float] = []
    for t in order:
        sl = traj[t]
        scores, logp, legal, chosen, value = build_step_logp(net, batcher, int(t), device)
        with torch.no_grad():
            rlogp = _anchor_step_logp(anchors, batcher, int(t), device, args.alpha)
        q = -args.eta * torch.where(legal, logp - rlogp,
                                    torch.zeros_like(logp)).detach() * legal
        corr = torch.as_tensor(
            (d_r[sl] + is_c[sl] * n_vt[sl] - val_row[sl]) / np.clip(mu[sl], 1e-9, None),
            dtype=torch.float32, device=device)
        q = q.scatter_add(1, chosen.unsqueeze(1), corr.unsqueeze(1))
        scores_f = torch.where(legal, scores, torch.zeros_like(scores))
        pol = rnad.neurd_loss(scores_f, q, legal.float(), clip=args.neurd_clip,
                              threshold=args.threshold)
        tgt = torch.as_tensor(v_t[sl], dtype=torch.float32, device=device)
        # The value head fired once, so it is fit to the trajectory's mean target.
        val = torch.nn.functional.smooth_l1_loss(value.squeeze(), tgt.mean())
        loss = pol + args.value_weight * val

        # *** PLAY MORE OF WHAT WINS WHEN DRAWN (user's design). ***
        # The only per-card signal with enough data to rank cards: the draft step's base games give
        # each card hundreds of drawn games, against a deviation or two. Scored against each
        # deck's own leave-one-out baseline, so it is the card's marginal contribution rather than
        # its deck's quality, and converted into advantage units by the slope fitted against the
        # (unbiased) deviation estimates -- so a confounded statistic scales itself to nothing.
        #
        # *** IT IS A NUDGE ON THE RANKING, NOT AN OVERRIDE. *** It adds a per-card bonus to the
        # policy's own scores; curve, colours and castability stay where they live, in the net's
        # weights and the limited mana solve. Keep the weight small and WATCH `colours_mean` in the draft
        # readout -- the failure mode this must never reach is the five-colour pile.
        # The build head's policy axis IS the builder's card index (counts/limits/chosen are all
        # indexed by it), so the per-card table lines up directly and broadcasts over the 40 steps.
        wtab = getattr(args, "wwd_table", None)
        if wtab is not None and args.wwd_weight > 0:
            # *** THIS IS THE LEGACY SINGLE-NET BUILDER AND THE LOOP DOES NOT USE IT. ***
            # Whenever builder_spell.pt exists the factored path runs instead, so the live, COLOUR-
            # CONDITIONED version of this term is factored_build.deck_cond_value -- change that one.
            # This flat form is kept only so the legacy branch still trains if anyone runs it.
            w = wtab.to(device)
            loss = loss - args.wwd_weight * (logp.exp() * legal * w).sum(dim=-1).mean()
            wwd_aux.append(float((logp.exp() * legal * w).sum(dim=-1).mean().detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()
        tot_p += float(pol)
        tot_v += float(val)
        nb += 1
    log["policy_loss"] = tot_p / max(1, nb)
    log["value_loss"] = tot_v / max(1, nb)
    log["rows"] = n_rows
    log["trajectories"] = T
    log["reward_sd"] = float(rewards.std())
    if wwd_aux:
        # The term AS THE LOSS SAW IT, and whether it was the conditional form. Without this the
        # only evidence is the table loading, which says nothing about which branch ran -- and the
        # flat branch at a high weight is exactly what once cost a gate.
        log["wwd_aux"] = float(np.mean(wwd_aux))
        log["wwd_in_loss"] = log["wwd_aux"] * float(args.wwd_weight)
        log["wwd_conditional"] = getattr(args, "build_col", None) is not None
    return log


def _anchor_step_logp(anchors, batcher, t, device, alpha):
    """log pi_reg per step, from the two anchors' OWN empty-prefix queries."""
    prev, prev_prev = anchors
    state, counts, legal, _chosen, lim = batcher.trajectory(t, device)
    with torch.no_grad():
        sc = batcher.step_logits(prev(**state)[0], counts, legal, lim)
        lp = torch.log_softmax(sc.masked_fill(~legal, float("-inf")), dim=-1)
        if prev_prev is prev:
            return lp
        sc2 = batcher.step_logits(prev_prev(**state)[0], counts, legal, lim)
        lp2 = torch.log_softmax(sc2.masked_fill(~legal, float("-inf")), dim=-1)
    return alpha * lp + (1.0 - alpha) * lp2


def merge_logs(logs: list[dict]) -> dict:
    """One stats dict from several corpora's: row-weighted means, the extreme ratios, and each set's own.

    *** THE RATIO KEY DEPENDS ON THE EPOCH, AND MERGING MUST NOT ASSUME ONE. ***
    run_head writes `is_ratio` only at epoch 0 (the actor-vs-trainer parity check, which must be ~1)
    and `is_ratio_last_epoch` after (training drift, which must NOT be read as a parity failure).
    This merged on `is_ratio` unconditionally, so MULTI-CORPUS plus --epochs > 1 raised KeyError --
    exactly the M10-M15 configuration (six corpora, --og-epochs 8). Caught by a 2-set smoke
    before the first overnight run. Merge whichever key is present, under its own name,
    so the two never get conflated.
    """
    rows = np.array([lg["rows"] for lg in logs], dtype=float)
    w = rows / rows.sum()
    out = {"rows": int(rows.sum()), "trajectories": int(sum(lg["trajectories"] for lg in logs))}
    for key in ("is_ratio", "is_ratio_last_epoch"):
        have = [lg[key] for lg in logs if key in lg]
        if len(have) == len(logs):
            out[key] = [min(v[0] for v in have), float(np.median([v[1] for v in have])),
                        max(v[2] for v in have)]
    for key in ("draft_ratio", "draft_ratio_last_epoch"):
        have = [(wi, lg[key]) for wi, lg in zip(w, logs) if key in lg]
        if have:      # [min, median of the sets' medians, share of drafts below 0.5 (row-weighted)]
            out[key] = [min(v[0] for _, v in have), float(np.median([v[1] for _, v in have])),
                        float(sum(wi * v[2] for wi, v in have) / sum(wi for wi, _ in have))]
    for key in ("ppo_clipped", "ppo_clipped_last_epoch"):
        have = [(wi, lg[key]) for wi, lg in zip(w, logs) if key in lg]
        if have:
            out[key] = float(sum(wi * v for wi, v in have) / sum(wi for wi, _ in have))
    ap_ = {lg["set"]: lg["adv_parts_sd"] for lg in logs if lg.get("adv_parts_sd")}
    if ap_:
        out["adv_parts_sd"] = ap_            # epoch 0's, per set (later epochs carry none, so the merge keeps these)
    vc = [(wi, lg["value_corr"]) for wi, lg in zip(w, logs) if lg.get("value_corr") is not None]
    if vc:
        out["value_corr"] = float(sum(wi * v for wi, v in vc) / sum(wi for wi, _ in vc))
    per_keys = ("rows", "entropy", "p_top", "reward_sd", "gate_blocked", "policy_loss",
                "is_ratio", "is_ratio_last_epoch", "draft_ratio", "value_corr", "adv_parts_sd", "ppo_clipped",
                "ppo_clipped_last_epoch")
    out["per_set"] = {lg["set"]: {k: lg[k] for k in per_keys if k in lg} for lg in logs}
    for k in ("policy_loss", "value_loss", "reward_sd", "gate_blocked", "entropy", "p_top"):
        out[k] = float(sum(wi * lg[k] for wi, lg in zip(w, logs)))
    out["gate"] = logs[0]["gate"]
    return out


def builder_rank_tables(args, U) -> dict:
    """The spell ranking term's tables on universe U's axis (factored_build.rank_pairs_loss): rank_val, the value
    table (wwd.tsv) by name; rank_ok, n_eff >= --rank-min-neff from the wwd_neff.tsv beside it; rank_col, card colours;
    rank_unit, the spread the gaps are measured in (the same unit as the value term). Empty when the term is off."""
    if not (args.wwd and getattr(args, "rank_weight", 0.0) > 0):
        return {}
    def rd(q):
        out = {}
        for line in q.read_text(encoding="utf-8").splitlines():
            nm, _, v = line.partition("\t")
            if v:
                out[nm.lower()] = float(v)
        return out
    neff_p = args.wwd.with_name("wwd_neff.tsv")
    if not neff_p.exists():
        raise SystemExit(f"--rank-weight needs {neff_p} beside --wwd (the n_eff a pair's cards are checked against)")
    vals = rd(args.wwd)
    # measured by n_eff AND the value filter's own draws: a manual reset zeroes the latter, not the raw draw log
    # (card_value_filter.measured_cards)
    from tools.card_value_filter import measured_cards
    meas = {k.lower(): v for k, v in measured_cards(args.wwd.parent, args.rank_min_neff).items()}
    names = [n.lower() for n in U.names]
    arr = np.array([vals.get(n, 0.0) for n in names], dtype=np.float32)
    ok = np.array([bool(meas.get(n)) and n in vals for n in names])
    ref = wwd_unit_reference(args.wwd, args.wwd_unit_min_neff)
    src = np.array([ref[n] for n in names if n in ref], dtype=np.float32) if ref is not None else arr[arr != 0]
    unit = float(src[src != 0].std()) if (src != 0).any() else 1.0
    from tools.card_play_rates import card_colours as _cc
    print(f"rank term: {int(ok.sum())}/{len(names)} cards measured at n_eff >= {args.rank_min_neff:g}, margin "
          f"{args.rank_margin:g}, unit {unit:.5f}, castable = in the deck's two MAIN colours (all its colours when it "
          f"plays two or fewer, else its top two by spells), weight {args.rank_weight}", flush=True)
    return {"rank_val": torch.as_tensor(arr), "rank_ok": torch.as_tensor(ok), "rank_col": torch.as_tensor(_cc(U.names)),
            "rank_unit": unit}


def builder_wwd_tables(args, U) -> dict:
    """The BUILDER's per-card win-when-drawn tables on universe U's axis (wwd_table, build_col, build_lift,
    fit_edges), for factored_build.deck_cond_value; wwd_table None when --wwd is off."""
    T = builder_rank_tables(args, U)
    # The win-when-drawn table on the BUILDER's axis (cards + basics), by name so it survives a
    # universe rebuild. Basics stay 0: the limited mana solve owns the land slots.
    T['wwd_table'] = None
    if args.wwd and args.wwd_weight > 0:
        vals = {}
        for line in args.wwd.read_text(encoding="utf-8").splitlines():
            nm, _, v = line.partition("	")
            if v:
                vals[nm.lower()] = float(v)
        arr = np.array([vals.get(n.lower(), 0.0) for n in U.names], dtype=np.float32)
        # *** NORMALISE BY ITS OWN SPREAD, OR THE WEIGHT IS NOT A WEIGHT. ***
        # wwd.tsv is in ADVANTAGE units (slope x raw wwd), which are tiny -- so at a modest weight
        # the term was negligible against the policy loss and measurably INERT: the same-corpus
        # A/B of a checkpoint trained with it against one without scored ~0 on E_pi[wwd], and
        # play rates across generations moved AGAINST it. Causal units are
        # the right scale for the POSTERIOR, where they are compared with deviation estimates in
        # the same units; they are the wrong scale for a LOSS, where the only thing that matters is
        # the term's size relative to the policy loss. Dividing by the table's own sd makes
        # --wwd-weight mean "this many sd of card signal per unit of policy mass", which is
        # comparable across generations as the slope moves and across sets as the spread differs.
        ref = wwd_unit_reference(args.wwd, args.wwd_unit_min_neff)
        unit_src = arr
        if ref is not None:
            unit_src = np.array([ref[n.lower()] for n in U.names if n.lower() in ref], dtype=np.float32)
        sd = float(unit_src[unit_src != 0].std()) if (unit_src != 0).any() else 0.0
        print(f"  wwd unit: sd of {'RAW wwd over cards with n_eff >= ' + str(args.wwd_unit_min_neff) if ref is not None else 'the table itself'}",
              flush=True)
        if sd > 1e-9:
            arr = arr / sd
        T['wwd_table'] = torch.as_tensor(arr)
        print(f"win-when-drawn: {sum(1 for n in U.names if n.lower() in vals)}/{len(U.names)} "
              f"builder slots matched, raw sd {sd:.5f} -> normalised |value| max "
              f"{np.abs(arr).max():.2f} sd, weight {args.wwd_weight}", flush=True)
        # THE COLOUR CONDITIONING for the build head. Needs the lift grid, same file the drafter
        # reads; without it the term falls back to the FLAT per-card table, which is the form that
        # produced 26 four-colour decks at weight 3.0. `build_col` spans U.names (basics included)
        # because the build head's policy axis does.
        T['build_col'] = None
        if args.play_lift:
            from tools.card_play_rates import card_colours as _bc
            bgrid = {}
            for line in args.play_lift.read_text(encoding="utf-8").splitlines():
                f = line.split("\t")
                if len(f) >= 3:
                    bgrid[(float(f[0]), int(f[1]))] = float(f[2])
            bfit = sorted({k[0] for k in bgrid})
            bph = sorted({k[1] for k in bgrid})
            bl = np.array([[bgrid[(fl, pl)] for pl in bph] for fl in bfit], dtype=np.float32)
            bl = bl / max(float(bl[-1].max()), 1e-6)
            # The COMMITTED column only. A builder never speculates -- it is assembling a final
            # deck, so the drafter's "early, no fit still has real value" leniency does not apply.
            # What replaces it is `conf` in build_cond_value: the discount ramps in as the deck's
            # colours become determined, so an EMPTY prefix implies no penalty rather than a total one.
            T['build_lift'] = torch.as_tensor((bl[:, -1] ** args.build_lift_pow).copy())
            T['build_col'] = torch.as_tensor(_bc(U.names))
            if getattr(args, "build_discount", "splash") == "top2":
                # the one pool rule: the pool's top two by good-card count (good_card_weights)
                T['build_good'] = torch.as_tensor(good_card_weights(U.names, args.wwd).astype(np.float32))
            T['fit_edges'] = torch.as_tensor(np.array(bfit, dtype=np.float32))
            print(f"  builder wwd is CONDITIONAL on deck colour: lift "
                  f"{float(T['build_lift'][0]):.2f} (no fit) .. {float(T['build_lift'][-1]):.2f} "
                  f"(on colour), ramped in over the first {args.build_cond_full} cards; discount mode "
                  f"{getattr(args, 'build_discount', 'splash')}" + (f" (colours at or above "
                  f"{getattr(args, 'build_splash_share', 1.01):.2f} of the deck's pips undiscounted)"
                  if getattr(args, "build_discount", "splash") == "splash" else ""), flush=True)
        else:
            print("  builder wwd is FLAT (no --play-lift): keep --wwd-weight <= 0.5", flush=True)
    return T


def wwd_unit_reference(path, min_neff: float):
    """RAW win-when-drawn of the well-measured cards, keyed by lower-case name, or None.

    *** THE UNIT OF THE WWD TERMS MUST NOT MOVE WHEN THE TABLE'S CONTENTS DO. *** Both wwd terms divide
    the table by a spread so --wwd-weight / --dwwd-weight read as "sd of card signal". wwd.tsv is now
    shrunk by precision and carries every drawn card, so its OWN spread is narrower than the raw table's
    and would strengthen every well-measured card's term by the ratio, in one step, with no change to
    what we know about those cards. So when card_play_rates has written the raw means and effective
    sample sizes beside it, the spread is taken from the raw values of the cards with n_eff >= min_neff:
    the population the table used to be, so the unit carries over and only thin cards change.
    """
    from pathlib import Path as _P
    raw_p, neff_p = _P(path).with_name("wwd_raw.tsv"), _P(path).with_name("wwd_neff.tsv")
    if not (raw_p.exists() and neff_p.exists()):
        return None
    def rd(q):
        out = {}
        for line in q.read_text(encoding="utf-8").splitlines():
            nm, _, v = line.partition("	")
            if v:
                out[nm.lower()] = float(v)
        return out
    raw, neff = rd(raw_p), rd(neff_p)
    return {n: v for n, v in raw.items() if neff.get(n, 0.0) >= min_neff}


def _tab(args, batcher, key):
    """This BATCHER's per-card table, not dparts[0]'s.

    Every table here is on one set's card axis; indexing M15's pack ids into M10's 229-entry table
    is a CUDA device-side assert, which is exactly how the first multi-set generation died.
    """
    t = getattr(args, "tables", None)
    if t is None:
        return getattr(args, key, None)
    return t.get(getattr(batcher.u, "code", None), {}).get(key)


def draft_protected_colours(good: np.ndarray) -> np.ndarray:
    """(n, 5) bool: the colours a pool's colour discount leaves alone (the drafter's --draft-discount top2, the
    builder's --build-discount top2).

    `good` is the pool's count of good cards per colour (pool @ good_card_weights). Until the pool holds good cards of
    two colours nothing is discounted: every colour passes. From then on its top two by good-card count are kept (ties
    to the lower colour, W U B R G) and only the rest are discounted.
    """
    key = np.where(good > 0, good, -np.inf)
    top = np.argsort(-key, axis=1, kind="stable")[:, :2]
    keep = np.zeros(good.shape, dtype=bool)
    np.put_along_axis(keep, top, True, axis=1)
    keep[(good > 0).sum(axis=1) < 2] = True
    return keep


def _unprotected_only(lift, ccol, cond, rows_b, device):
    """The colour-fit lift with every card inside the seat's protected colours put back to 1.

    *** THE GRID ALONE SAYS A SECOND COLOUR IS WORTH LESS THAN THE FIRST. *** Its cells are keyed on a colour's share of
    the pool, so every colour under the top cell -- a real second colour included -- is discounted at every pick, and a
    second-colour card is priced below a main-colour one: the drafter learns that two colours are worse than one. With
    --draft-discount top2 the grid reaches only cards with a colour outside the pool's top two (cond["keep"]).
    """
    if cond is None or cond.get("keep") is None:
        return lift
    keep = cond["keep"].to(device)[rows_b].unsqueeze(1)                       # (B, 1, 5)
    outside = (ccol & ~keep).any(dim=-1)                                      # (B, P)
    return torch.where(outside, lift, torch.ones_like(lift))


def cond_value(args, batcher, rows_b, device, cond, pe=None):
    """(B, P) value of each candidate IN THIS SEAT'S CURRENT DRAFT, not on average.

    onplay(card) * wwd(card) * lift(colour fit at this pick, how late the pick is)

    With `pe` (the learned play estimate, tools/play_estimate.py: P(the card, if taken here, makes this seat's
    deck)) the product onplay x lift is replaced by pe, blended in by --play-est-alpha. Both are on one scale:
    wwd divided by the same spread, so a blend moves the estimate and not the term's size.

    *** THE MARGINAL PLAY RATE IS MOSTLY A COLOUR STATISTIC. *** On-colour cards are played far
    more often than off-colour ones, a gap that is FLAT across card quality. So P(played) x wwd discounts
    an off-colour BOMB by a number that is really about colour frequency, and a drafter trained on
    it learns "stay on colour" -- the on-colour-marginal-over-off-colour-bomb mistake, reinforced.

    Splitting by pick index separates what the marginal blends: a card in a colour the seat has
    NOTHING in is often played at early picks and almost never at late ones. Early, the pick
    DEFINES the colours and the bomb keeps most of its value; late it is uncastable. Fit is a stock
    the seat actually acquired, so a colour drying up shows up on its own -- the pool stops
    accumulating it and the discount arrives without anything having to notice.
    """
    pack = torch.as_tensor(batcher.pack_cards(rows_b), device=device)          # (B, P) card ids
    ccol = _tab(args, batcher, "card_col").to(device)[pack]                    # (B, P, 5) WUBRG
    share = cond["share"].to(device)[rows_b].unsqueeze(1)                      # (B, 1, 5)
    # A gold card needs BOTH its colours, so the fit is the MIN over the colours it actually has;
    # colours it does not have must not drag that min down, hence the 2.0 sentinel.
    fit = torch.where(ccol, share.expand_as(ccol), torch.full_like(share.expand_as(ccol), 2.0))
    fit = fit.min(dim=-1).values                                               # (B, P)
    fi = torch.clamp(torch.bucketize(fit, _tab(args, batcher, "fit_edges").to(device), right=True) - 1,
                     0, _tab(args, batcher, "lift").shape[0] - 1)
    ph = torch.clamp(torch.bucketize(cond["pick"].to(device)[rows_b], _tab(args, batcher, "phase_edges").to(device),
                                     right=True) - 1, 0, _tab(args, batcher, "lift").shape[1] - 1)
    lift = _tab(args, batcher, "lift").to(device)[fi, ph.unsqueeze(1).expand_as(fi)]              # (B, P)
    lift = _unprotected_only(lift, ccol, cond, rows_b, device)
    # Colourless cards have no fit question; their own on-colour rate already carries their (low)
    # base rate, so they take no colour discount.
    lift = torch.where(ccol.any(dim=-1), lift, torch.ones_like(lift))
    old = _tab(args, batcher, "dwwd_card").to(device)[pack] * lift
    if pe is None:
        return old
    new = _tab(args, batcher, "dwwd_wwd").to(device)[pack] * pe
    return (1.0 - args.play_est_alpha) * old + args.play_est_alpha * new


PLAY_COND_FLOOR = 0.02


def cond_play_log(args, batcher, rows_b, device, cond, pe=None):
    """(B, P) log P(this card makes THIS SEAT's deck): on-colour play rate x the colour-fit lift, floored.

    With `pe` the probability is the learned play estimate, blended in by --play-est-alpha (in probability, so
    the floor and the log apply to the blend), in place of the grid.

    *** THE MARGINAL PLAY RATE CANNOT SAY "NOT IN YOUR DECK". *** play_rates.tsv is one number per card,
    averaged over every pool, so a card this seat will never play carries its average rate and costs
    nothing -- and off-colour cards taken over an on-colour upgrade tend to have the HIGHER average rate,
    so the marginal term rewards exactly those picks. Conditioning on the seat's own colour fit at the
    pick (the same fit and pick-phase grid cond_value uses, UNpowered, so it stays a probability) makes
    the cost "this card will not make your deck and that one will". Early picks keep a sizeable lift
    even with no fit, so a colour-defining pick stays cheap. Colourless cards take no discount. The
    floor keeps the log finite; below it every card is equally unplayable.
    """
    pack = torch.as_tensor(batcher.pack_cards(rows_b), device=device)          # (B, P) card ids
    ccol = _tab(args, batcher, "card_col").to(device)[pack]                    # (B, P, 5) WUBRG
    share = cond["share"].to(device)[rows_b].unsqueeze(1)                      # (B, 1, 5)
    fit = torch.where(ccol, share.expand_as(ccol), torch.full_like(share.expand_as(ccol), 2.0))
    fit = fit.min(dim=-1).values                                               # (B, P)
    lift_raw = _tab(args, batcher, "lift_raw").to(device)
    fi = torch.clamp(torch.bucketize(fit, _tab(args, batcher, "fit_edges").to(device), right=True) - 1,
                     0, lift_raw.shape[0] - 1)
    ph = torch.clamp(torch.bucketize(cond["pick"].to(device)[rows_b], _tab(args, batcher, "phase_edges").to(device),
                                     right=True) - 1, 0, lift_raw.shape[1] - 1)
    lift = lift_raw[fi, ph.unsqueeze(1).expand_as(fi)]
    lift = _unprotected_only(lift, ccol, cond, rows_b, device)
    lift = torch.where(ccol.any(dim=-1), lift, torch.ones_like(lift))
    p = _tab(args, batcher, "onplay").to(device)[pack] * lift
    if pe is not None:
        p = (1.0 - args.play_est_alpha) * p + args.play_est_alpha * pe
    return torch.log(torch.clamp(p, min=PLAY_COND_FLOOR))


def good_card_weights(names, wwd_path) -> np.ndarray:
    """(n, 5) per card: 1 in each of its colours when it is a GOOD card -- its wwd above the median of this set's cards
    in the table -- else 0. A pool's count of good cards per colour is pool @ this.

    *** THE ONE POOL RULE: A POOL'S TWO COLOURS ARE ITS TOP TWO BY GOOD-CARD COUNT. *** The Python twin of
    DraftRollout.poolPair, used by the drafter's top-two discount and the builder's (deck_cond_value, --build-discount
    top2). Counting cards, not weighing them: one bomb is worth a splash, not a second colour. A gold card counts for
    each of its colours; a card absent from the table is not good.
    """
    from tools.card_play_rates import card_colours
    if wwd_path is None:
        raise SystemExit("a pool's colours count good cards (wwd above the set's median): --wwd is required")
    wv = {}
    for line in Path(wwd_path).read_text(encoding="utf-8").splitlines():
        nm, _, v = line.partition("\t")
        if v.strip():
            wv[nm.lower()] = float(v)
    have = [wv[n.lower()] for n in names if n.lower() in wv]
    if not have:
        raise SystemExit(f"{wwd_path} holds no card of this set: a pool's colours count good cards")
    line = float(np.median(have))
    good = np.array([n.lower() in wv and wv[n.lower()] > line for n in names], dtype=np.float64)
    return card_colours(names).astype(np.float64) * good[:, None]


def draft_keep_for_corpus(args, cols, U) -> np.ndarray:
    """(n_rows, 5) the drafter's protected colours before each pick of one draft corpus."""
    from tools.card_play_rates import card_colours, pool_before_pick
    return draft_protected_colours(pool_before_pick(cols, good_card_weights(U.names, args.wwd)))


def draft_term_tables(args, batcher, rows_b, device, cond, pe):
    """The drafter's per-card tables at a batch of picks, (B, P) each or None when the term is off: the play cost's
    log p_play (the conditional blend as configured) and the card-value term's value."""
    lp = dv = None
    plog = _tab(args, batcher, "play_log")
    if plog is not None and args.play_weight > 0:
        lp = plog.to(device)[torch.as_tensor(batcher.pack_cards(rows_b), device=device)]
        if args.play_cond_alpha > 0 and cond is not None and _tab(args, batcher, "onplay") is not None:
            lp = ((1.0 - args.play_cond_alpha) * lp
                  + args.play_cond_alpha * cond_play_log(args, batcher, rows_b, device, cond, pe))
    if cond is not None and _tab(args, batcher, "dwwd_card") is not None and args.dwwd_weight > 0:
        dv = cond_value(args, batcher, rows_b, device, cond, pe)
    return lp, dv


def draft_extra_terms(args, batcher, rows_b, device, cond, logp, legal, pe, gstats):
    """The drafter's per-batch terms beside the policy and value losses -- the conditional play cost and the card-value
    term -- as one tensor to ADD to the batch's (row-mean) loss. Shared by the two-pass and the single-pass steps."""
    extra = torch.zeros((), device=device)
    plog = _tab(args, batcher, "play_log")
    if plog is not None and args.play_weight > 0:
        pack = torch.as_tensor(batcher.pack_cards(rows_b), device=device)   # (B, P) card ids
        lp = plog.to(device)[pack]                                          # log p_play
        if args.play_cond_alpha > 0 and cond is not None and _tab(args, batcher, "onplay") is not None:
            # The CONDITIONAL play rate, blended in over --play-cond-ramp generations: its costs
            # spread several times wider than the marginal's, so a one-step swap would multiply
            # the term's strength at once.
            lp = (1.0 - args.play_cond_alpha) * lp                     + args.play_cond_alpha * cond_play_log(args, batcher, rows_b, device, cond, pe)
        aux = (logp.exp() * legal * lp).sum(dim=-1).mean()
        extra = extra - args.play_weight * aux
        gstats.setdefault("play_aux", []).append(float(aux.detach()))
    # *** THE DRAFTER'S DIRECT LINE TO "DOES THIS CARD WIN?" ***
    # Until now it had none. Card value reached the pick policy only as play rate (the BUILDER's
    # revealed preference) and through the deviation posterior -- two lossy hops, and play rate
    # says "the builder runs this", not "this wins". The table is P(played) x wwd, not wwd: a
    # card that wins when drawn but never makes the deck is worth nothing to DRAFT, and the
    # product is exactly "give the builder cards it wants, that win when it draws them". Values
    # arrive pre-normalised by their own sd (see --dwwd loading), so the weight is in sd of card
    # signal. Same shape as the play term -- a per-card bonus on the policy's own scores, NOT an
    # override of curve/colour/castability, which live in the weights and the mana solve. WATCH
    # colours_mean and the piles/wide counters: the failure mode is the five-colour pile.
    if cond is not None and _tab(args, batcher, "dwwd_card") is not None and args.dwwd_weight > 0:
        dv = cond_value(args, batcher, rows_b, device, cond, pe)
        daux = (logp.exp() * legal * dv).sum(dim=-1).mean()
        extra = extra - args.dwwd_weight * daux
        gstats.setdefault("dwwd_aux", []).append(float(daux.detach()))
    return extra


def run_head_draft(net, batcher, cols, opt, args, device, anchors, log, epoch=0, accumulate: bool = False,
                   weight: float = 1.0, cond=None):
    """--draft-credit draft: the drafter's outcome step in ONE pass. A draft is one action (draft_weights): with no
    v-trace there is nothing to compute before the update except each draft's ratio, which needs only that draft's own
    picks -- so each batch holds WHOLE drafts, forwards them (one call per input group: row_batches' rule that rows the
    actor treated differently never share a call), forms every draft's weight from those forwards and takes one backward.
    The same loss as run_head's two passes on the same weights (no dropout: train and eval compute the same), and the
    same readouts, from the same forwards."""
    from tools import factored_build as FB
    pod = np.asarray(cols["pod"]).ravel()
    seat = np.asarray(cols["seat"]).ravel()
    traj = list(trajectories(pod, seat))
    rewards = np.asarray(centred_rewards(cols, traj), dtype=np.float64)
    mu = np.asarray(cols["mu"]).ravel().astype(np.float64)
    n_rows = len(pod)
    key = batcher.absent_key(np.arange(n_rows))
    order = np.random.RandomState(args.seed + epoch).permutation(len(traj))
    batches, cur, nrow = [], [], 0
    for t in order:
        k = traj[t].stop - traj[t].start
        if cur and nrow + k > args.batch:
            batches.append(cur)
            cur, nrow = [], 0
        cur.append(int(t))
        nrow += k
    if cur:
        batches.append(cur)
    cur_lp = np.zeros(n_rows)
    val_row = np.zeros(n_rows)
    ent_row = np.zeros(n_rows)
    ptop_row = np.zeros(n_rows)
    play_cur, play_ref, dwwd_cur, dwwd_ref, rho_all = [], [], [], [], []
    # PPO's pi_old: each draft's log pi at the start of the step, kept on the batcher across the step's epochs
    if epoch == 0 or getattr(batcher, "ppo_old_lp", None) is None:
        batcher.ppo_old_lp = np.full(len(traj), np.nan)
        batcher.ppo_old_A = np.zeros(len(traj))
    old_lp, old_A = batcher.ppo_old_lp, batcher.ppo_old_A
    ppo_parts: dict = {}
    n_clipped = 0
    gstats = {}
    tot_p = tot_v = 0.0
    net.train()
    if args.full_batch and not accumulate:
        opt.zero_grad(set_to_none=True)
    raw = {}                                   # the measuring pass's raw parts per draft: {name: (n_traj,)}

    def step_batch(tb, measure):
        nonlocal tot_p, tot_v, n_clipped
        rows_all = np.concatenate([np.arange(traj[t].start, traj[t].stop) for t in tb])
        dpos = np.repeat(np.arange(len(tb)), [traj[t].stop - traj[t].start for t in tb])
        takes, kls, vals, rows_seen, dids = [], [], [], [], []
        fresh = measure
        bonus_parts: dict = {}
        for k in np.unique(key[rows_all]):
            m = key[rows_all] == k
            rows_b, d_b = rows_all[m], dpos[m]
            state, legal, idx = batcher.batch(rows_b, device)
            logits, value = net(**state)
            logp = torch.log_softmax(logits.masked_fill(legal <= 0, float("-inf")), dim=-1)
            with torch.no_grad():
                rlogp = anchor_logp(anchors, state, legal, args.alpha)
                pe = None
                if cond is not None and getattr(args, "play_net", None) is not None:
                    from tools.play_estimate import net_inputs as _pe_inputs
                    pe = torch.sigmoid(args.play_net(**_pe_inputs(state)))
            ratio_log = torch.where(legal > 0, logp - rlogp, torch.zeros_like(logp))
            pi = logp.exp() * legal
            takes.append(torch.gather(logp, 1, idx.unsqueeze(1)).squeeze(1))
            kls.append((pi * ratio_log).sum(-1))
            vals.append(value)
            rows_seen.append(rows_b)
            dids.append(d_b)
            if fresh:
                # *** THE PER-CARD TERMS ARE PART OF THE DRAFT'S ADVANTAGE, FIXED AT THE START OF THE STEP. *** Each pick
                # earns a bonus against what the starting policy would have taken there on average -- card value and
                # play cost -- summed into its draft's advantage, so PPO's one clip bounds them with the outcome.
                with torch.no_grad():
                    lp_t, dv_t = draft_term_tables(args, batcher, rows_b, device, cond, pe)
                    pi0 = logp.exp() * legal
                    for nm_, tab_ in (("play", lp_t), ("value", dv_t)):
                        if tab_ is not None:
                            b_ = tab_.gather(1, idx.unsqueeze(1)).squeeze(1) - (pi0 * tab_).sum(-1)
                            bonus_parts.setdefault(nm_, []).append((d_b, b_.double().cpu().numpy()))
            with torch.no_grad():
                ent_row[rows_b] = (-(pi * torch.where(legal > 0, logp, torch.zeros_like(logp))).sum(-1)
                                   ).double().cpu().numpy()
                ptop_row[rows_b] = pi.max(-1).values.double().cpu().numpy()
                plog_e = _tab(args, batcher, "play_log")
                if plog_e is not None:
                    lp_e = plog_e.to(device)[torch.as_tensor(batcher.pack_cards(rows_b), device=device)]
                    play_cur.append(float((pi * lp_e).sum(dim=-1).mean()))
                    play_ref.append(float(((rlogp.exp() * legal) * lp_e).sum(dim=-1).mean()))
                if cond is not None and _tab(args, batcher, "dwwd_card") is not None:
                    dv_e = cond_value(args, batcher, rows_b, device, cond)
                    dwwd_cur.append(float((pi * dv_e).sum(dim=-1).mean()))
                    dwwd_ref.append(float(((rlogp.exp() * legal) * dv_e).sum(dim=-1).mean()))
        take = torch.cat(takes)
        kl = torch.cat(kls)
        value = torch.cat(vals)
        rows = np.concatenate(rows_seen)
        did = torch.as_tensor(np.concatenate(dids), device=device)
        cur_lp[rows] = take.detach().double().cpu().numpy()
        val_row[rows] = value.detach().double().cpu().numpy()
        # *** PPO ON THE DRAFT. *** log pi(draft) from THIS forward; its ratio is to this net at the start of the step
        # (old_lp, filled on the first epoch), so it is exactly 1 there; no anchor KL -- the clip bounds the step.
        nd = len(tb)
        L = torch.zeros(nd, dtype=take.dtype, device=device).index_add(0, did, take)
        res = torch.as_tensor(rewards[tb], dtype=torch.float64, device=device)
        if measure:
            first = np.array([traj[t].start for t in tb])
            v0 = np.zeros(nd) if args.baseline == "zero" else val_row[first]
            raw.setdefault("result", np.zeros(len(traj)))[tb] = rewards[tb] - v0
            for nm_, chunks_ in bonus_parts.items():
                tot = np.zeros(nd)
                for d_b, v_ in chunks_:
                    np.add.at(tot, d_b, v_)
                raw.setdefault(nm_, np.zeros(len(traj)))[tb] = tot
            old_lp[tb] = L.detach().double().cpu().numpy()
            return
        L_old = torch.as_tensor(old_lp[tb], dtype=L.dtype, device=device)
        A = torch.as_tensor(old_A[tb], dtype=L.dtype, device=device)
        pol_sum = -FB.ppo_surrogate(L, L_old, A, float(args.ppo_eps), float(args.ppo_dual_clip)).sum()
        rho = torch.exp(L.detach() - L_old)
        n_clipped += int(FB.ppo_clipped(L.detach(), L_old, A, float(args.ppo_eps), float(args.ppo_dual_clip)).sum())
        val_sum = torch.nn.functional.smooth_l1_loss(value, res.to(value.dtype)[did], reduction="sum")
        loss = (pol_sum + args.value_weight * val_sum) / n_rows
        if args.full_batch:
            (loss * weight).backward()
        else:
            opt.zero_grad(set_to_none=True)
            (loss * n_rows / len(rows)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
        tot_p += float(pol_sum)
        tot_v += float(val_sum)
        rho_all.append(rho.cpu().numpy())

    if epoch == 0:
        # *** THE MEASURING PASS. *** Each draft's starting log pi (PPO's pi_old) and raw advantage parts, through the same
        # per-batch code with no gradient; the card terms are then scaled to --card-term-share of the result's spread and
        # every draft's advantage is fixed for the step.
        with torch.no_grad():
            for tb in batches:
                step_batch(tb, True)
        k = getattr(args, "card_term_share", None)
        scale = (FB.card_term_scales(raw, k) if k is not None else
                 {"result": 1.0, "play": float(args.play_weight), "value": float(args.dwwd_weight)})
        old_A[:] = sum(scale.get(n_, 0.0) * v for n_, v in raw.items())
        log["card_term_scale"] = scale
        ppo_parts.update({n_: (scale.get(n_, 0.0) * v).tolist() for n_, v in raw.items()})
    for tb in batches:
        step_batch(tb, False)
    ratios = np.exp(cur_lp) / np.clip(mu, 1e-9, None)
    rho_all = np.concatenate(rho_all)
    if epoch == 0:
        log["is_ratio"] = [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))]
        R_row = np.repeat(rewards, [sl.stop - sl.start for sl in traj])
        log["value_corr"] = float(np.corrcoef(val_row, R_row)[0, 1]) if np.std(val_row) > 0 else None
        log["draft_ratio"] = [float(np.min(rho_all)), float(np.median(rho_all)), float(np.mean(rho_all < 0.5))]
        log["ppo_clipped"] = n_clipped / max(1, len(traj))
        # each advantage part's spread across drafts at the current weights: what decides which one drives the step
        log["adv_parts_sd"] = {k: float(np.std(v)) for k, v in ppo_parts.items()}
    else:
        log["is_ratio_last_epoch"] = [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))]
        log["draft_ratio_last_epoch"] = [float(np.min(rho_all)), float(np.median(rho_all)),
                                         float(np.mean(rho_all < 0.5))]
        log["ppo_clipped_last_epoch"] = n_clipped / max(1, len(traj))
    log["ppo_eps"] = float(args.ppo_eps)
    log["ppo_dual_clip"] = float(args.ppo_dual_clip)
    if args.full_batch and not accumulate:
        log["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip))
        opt.step()
    log["policy_loss"] = tot_p / n_rows
    log["value_loss"] = tot_v / n_rows
    log["rows"] = n_rows
    log["trajectories"] = len(traj)
    log["reward_sd"] = float(rewards.std())
    log["single_pass"] = True
    log["gate"] = "none (draft credit)"
    log["gate_blocked"] = 0.0
    log["entropy"] = float(ent_row.mean())
    log["p_top"] = float(ptop_row.mean())
    if gstats.get("play_aux"):
        log["play_logp"] = float(np.mean(gstats["play_aux"]))
        log["play_rate_of_picks"] = float(np.exp(log["play_logp"]))
    if gstats.get("dwwd_aux"):
        log["dwwd_aux"] = float(np.mean(gstats["dwwd_aux"]))
        log["dwwd_in_loss"] = log["dwwd_aux"] * float(args.dwwd_weight)
    if play_cur:
        log["play_rate_start"] = float(np.exp(np.mean(play_cur)))
        log["play_rate_anchor"] = float(np.exp(np.mean(play_ref)))
        log["play_vs_anchor"] = log["play_rate_start"] - log["play_rate_anchor"]
    if dwwd_cur:
        log["dwwd_start"] = float(np.mean(dwwd_cur))
        log["dwwd_anchor"] = float(np.mean(dwwd_ref))
        log["dwwd_vs_anchor"] = log["dwwd_start"] - log["dwwd_anchor"]
    return log


def run_head(name, net, batcher, cols, opt, args, device, anchors, log, epoch=0,
             accumulate: bool = False, weight: float = 1.0, cond=None):
    """One net's full pass over its corpus: v-trace targets, then NeuRD + value.

    *** THE ANCHOR IS TWO FROZEN NETS INTERPOLATED IN LOG-POLICY SPACE, NOT A MOVING AVERAGE. ***
    R-NaD's two-timescale reference is
        log pi_reg = alpha * log pi_prev + (1 - alpha) * log pi_prev_prev
    over the two PREVIOUS anchors, ramped over the first half of each phase. Both are FIXED within
    a phase; they advance only at a phase boundary.

    The first version of this blended reference WEIGHTS toward the CURRENT net every generation,
    which is wrong three ways and each one matters:
      * it chases the live policy, so there is no stationary target to regularise against -- which
        is the entire point of the two timescales;
      * a weight average is not a geometric interpolation of two policies, so it is not the
        quantity the schedule names even when alpha is right;
      * the ramp was ad-hoc (0.25 + 0.75*pos) rather than min(1, 2*pos).
    It was NOT anchored back to the start -- an EMA decays -- but "not that particular bug" is not
    the same as correct. `tools/train_rnad.py` has done this correctly all along; this now mirrors
    it line for line.
    """
    if name == "draft" and getattr(args, "draft_credit", "pick") == "draft":
        if not getattr(args, "single_pass", True):
            raise SystemExit("draft credit is PPO in the single-pass step (run_head_draft); it has no two-pass version")
        return run_head_draft(net, batcher, cols, opt, args, device, anchors, log, epoch=epoch, accumulate=accumulate,
                              weight=weight, cond=cond)
    pod = np.asarray(cols["pod"]).ravel()
    seat = np.asarray(cols["seat"]).ravel()
    traj = list(trajectories(pod, seat))
    rewards = centred_rewards(cols, traj)
    mu = np.asarray(cols["mu"]).ravel().astype(np.float64)
    chosen = np.asarray(cols["chosen"]).ravel().astype(np.int64)
    n_rows = len(pod)

    # ---- pass 1: current and reference policy at every row, no grad ----
    cur_lp = np.zeros(n_rows)
    ref_lp = np.zeros(n_rows)
    kl_row = np.zeros(n_rows)
    val_row = np.zeros(n_rows)
    ent_row = np.zeros(n_rows)
    ptop_row = np.zeros(n_rows)
    play_cur: list[float] = []
    play_ref: list[float] = []
    dwwd_cur: list[float] = []
    dwwd_ref: list[float] = []
    net.eval()
    groups = row_batches(batcher, n_rows, args.batch)
    with torch.no_grad():
        for rows_b in groups:
            state, legal, idx = batcher.batch(rows_b, device)
            logits, value = net(**state)
            logp = torch.log_softmax(logits.masked_fill(legal <= 0, float("-inf")), dim=-1)
            rlogp = anchor_logp(anchors, state, legal, args.alpha)
            pi = logp.exp() * legal
            # *** THE PLAY METRIC IS ONLY MEANINGFUL AGAINST THE ANCHOR ON THE SAME ROWS. ***
            # Reported alone it fell across generations and looked like the term failing. It was
            # not: each generation's number is measured on ITS OWN packs and pools, so it is not
            # comparable across generations. Scored on one fixed corpus the same two nets go the
            # other way on every play measure. So record the ANCHOR's value on these
            # exact rows too and read the DELTA.
            plog_e = _tab(args, batcher, "play_log")
            if plog_e is not None:
                lp_e = plog_e.to(device)[torch.as_tensor(batcher.pack_cards(rows_b), device=device)]
                play_cur.append(float((pi * lp_e).sum(dim=-1).mean()))
                play_ref.append(float(((rlogp.exp() * legal) * lp_e).sum(dim=-1).mean()))
            # Same construction for the card-VALUE term, and for the same reason: E_pi[P(played) x
            # wwd] on its own is not comparable across generations (its own packs, and the table is
            # renormalised each fold), so record the anchor's value on these exact rows and read the
            # delta. This is the number that says whether the drafter's new direct line to card
            # value actually moved the pick policy, rather than us inferring it from pick orders.
            if cond is not None and _tab(args, batcher, "dwwd_card") is not None:
                dv_e = cond_value(args, batcher, rows_b, device, cond)
                dwwd_cur.append(float((pi * dv_e).sum(dim=-1).mean()))
                dwwd_ref.append(float(((rlogp.exp() * legal) * dv_e).sum(dim=-1).mean()))
            # KL(pi || pi_reg) at the state, which is what the reward transform charges the actor.
            # Same -inf minus -inf hazard; masked_fill AFTER the product would work here (it
            # REPLACES rather than scales) but the two lines are written the same way on purpose.
            kl = (pi * torch.where(legal > 0, logp - rlogp,
                                   torch.zeros_like(logp))).sum(-1)
            take = torch.gather(logp, 1, idx.unsqueeze(1)).squeeze(1)
            cur_lp[rows_b] = take.double().cpu().numpy()
            rtake = torch.gather(rlogp, 1, idx.unsqueeze(1)).squeeze(1)
            ref_lp[rows_b] = rtake.double().cpu().numpy()
            kl_row[rows_b] = kl.double().cpu().numpy()
            val_row[rows_b] = value.double().cpu().numpy()
            # HOW SHARP IS THE POLICY THE ACTOR PLAYED. The gate's failure mode is a policy that
            # stops sharpening and nothing else says so; this is the per-generation readout.
            ent_row[rows_b] = (-(pi * torch.where(legal > 0, logp, torch.zeros_like(logp))).sum(-1)
                               ).double().cpu().numpy()
            ptop_row[rows_b] = pi.max(-1).values.double().cpu().numpy()

    if epoch == 0:
        # how well the value head predicts each seat's result on rows it never trained on (leverage needs it to)
        R_row = np.repeat(np.asarray(rewards, dtype=np.float64), [sl.stop - sl.start for sl in traj])
        log["value_corr"] = float(np.corrcoef(val_row, R_row)[0, 1]) if np.std(val_row) > 0 else None
    if args.baseline == "zero":
        val_row[:] = 0.0
    pi_taken = np.exp(cur_lp)
    ratios = pi_taken / np.clip(mu, 1e-9, None)
    # *** THE ON-POLICY INVARIANT. *** Generation 0's corpus was sampled from these exact weights,
    # so before any update pi/mu must be 1 to float precision. It is the cheapest possible check
    # that the Java actor and the Python trainer are the same function, and it costs nothing.
    # *** RECORD IT ON THE FIRST EPOCH ONLY. ***
    # The invariant is "the corpus was sampled from THESE weights", which holds before any update
    # and not after. With --epochs > 1 every later epoch re-estimates targets against a policy that
    # has legitimately moved, so pi/mu is meaningfully off 1 there -- logging the LAST epoch's
    # value would turn the actor-vs-trainer parity check into a readout of how much training
    # happened, and it would look exactly like drift.
    if epoch == 0:
        log["is_ratio"] = [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))]
    else:
        log["is_ratio_last_epoch"] = [float(np.min(ratios)), float(np.median(ratios)),
                                      float(np.max(ratios))]

    v_t = np.zeros(n_rows)
    d_r = np.zeros(n_rows)
    n_vt = np.zeros(n_rows)
    is_c = np.zeros(n_rows)
    for sl, rew in zip(traj, rewards):
        a, b, c, d = vtrace_targets(val_row[sl], ratios[sl], kl_row[sl], rew,
                                    args.eta, args.gamma, args.lam, args.c_bar, args.rho_bar,
                                    args.n_players)
        v_t[sl], d_r[sl], n_vt[sl], is_c[sl] = a, b, c, d

    # ---- pass 2: the update ----
    # *** --full-batch (the default): every row's gradient is ACCUMULATED and ONE step is taken. ***
    # Many steps over one generation's rows add no information -- they take a bigger step in the same
    # noisy direction, and on the builder the visiting order alone moved the land count +-1.7 per
    # generation. Row-batches are still used, but only to bound memory.
    net.train()
    tot_p = tot_v = 0.0
    nb = 0
    gstats = {}
    upd = row_batches(batcher, n_rows, args.batch, shuffle_seed=args.seed + epoch)
    np.random.RandomState(args.seed + epoch).shuffle(upd)
    # accumulate=True: part of a MULTI-CORPUS step -- the caller zeroes, clips and steps once over every
    # corpus, and `weight` is this corpus's share of all the rows (so the step is the full-batch mean).
    if args.full_batch and not accumulate:
        opt.zero_grad(set_to_none=True)
    for rows_b in upd:
        state, legal, idx = batcher.batch(rows_b, device)
        logits, value = net(**state)
        logp = torch.log_softmax(logits.masked_fill(legal <= 0, float("-inf")), dim=-1)
        with torch.no_grad():
            rlogp = anchor_logp(anchors, state, legal, args.alpha)
            pe = None
            if cond is not None and getattr(args, "play_net", None) is not None:
                from tools.play_estimate import net_inputs as _pe_inputs
                pe = torch.sigmoid(args.play_net(**_pe_inputs(state)))       # (B, P)

        # q_vr(a) = -eta*log(pi(a)/pi_reg(a)) + 1{a taken} * (disc_rew + is*next_vt - v) / mu
        # TM's form: the per-action term is the LOG RATIO against the anchor, not log pi.
        #
        # *** THE MASK GOES INSIDE THE SUBTRACTION, NOT AFTER IT. ***
        # An illegal slot is -inf in BOTH log-softmaxes, and (-inf) - (-inf) is NaN. Multiplying by
        # a zero mask afterwards does not clear it -- 0 * NaN is NaN -- so the NaN reaches
        # neurd_loss's `(pi * q_vr).sum()`, poisons the advantage of every LEGAL action in the
        # state, and the first optimiser step writes NaN into every weight. Measured exactly that:
        # policy and value both NaN on the first generation, with is_ratio still a clean 1.0.
        ratio_log = torch.where(legal > 0, logp - rlogp, torch.zeros_like(logp))
        q = -args.eta * ratio_log.detach() * legal
        t = torch.as_tensor(
            (d_r[rows_b] + is_c[rows_b] * n_vt[rows_b] - val_row[rows_b])
            / np.clip(mu[rows_b], 1e-9, None), dtype=torch.float32, device=device)
        q = q.scatter_add(1, idx.unsqueeze(1), t.unsqueeze(1))

        # *** THE NET RETURNS -inf IN ILLEGAL SLOTS, AND neurd_loss MULTIPLIES BY THE MASK. ***
        # Both DraftNet and DeckBuilderNet apply `masked_fill(~cand_legal, -inf)` INSIDE forward,
        # so the logits arrive already masked. neurd_loss centres with `(logits * legal).sum()`,
        # and -inf * 0 is NaN -- which propagates to every legal slot through the centre and makes
        # the whole policy loss NaN while the value loss stays perfectly finite. Replacing the
        # illegal slots with a finite placeholder is safe because every use of them in neurd_loss
        # is multiplied by the same mask, and `where` keeps the gradient off them.
        logits_f = torch.where(legal > 0, logits, torch.zeros_like(logits))
        pol = rnad.neurd_loss(logits_f, q, legal, clip=args.neurd_clip, threshold=args.threshold,
                              floor=(args.gate_floor if getattr(args, "gate", "centred") == "floor"
                                     else None),
                              stats=gstats)
        tgt = torch.as_tensor(v_t[rows_b], dtype=torch.float32, device=device)
        val = torch.nn.functional.smooth_l1_loss(value, tgt)
        loss = pol + args.value_weight * val

        # *** THE BUILDER'S VERDICT IS A FREE, ZERO-VARIANCE LABEL ON EVERY PICK, AND THE OUTCOME
        # GRADIENT CANNOT SEE IT. *** A drafted card the builder benches never enters a game, so it
        # has no effect on the win share that labels this row -- the only cost of a wasted pick is
        # its opportunity cost, diluted across 45 picks feeding a 23-spell deck and buried in a noisy
        # seat win share. Some of the drafter's top-rated cards reach the deck only a minority of the
        # time and lose when they do, and many generations moved them not at all.
        # Meanwhile the builder says which cards are playable hundreds of times a generation, for free.
        #
        # The term is E_pi[-log p_play(a)]: it costs the policy mass placed on cards the builder
        # will not run, in proportion to how unplayable they are, and is INDIFFERENT between cards
        # of equal playability -- so it shapes the top of the order without flattening it. Rates
        # come from tools/card_play_rates.py (shrunk toward the global rate, floored so the log is
        # finite). Off by default: --play-weight 0.
        loss = loss + draft_extra_terms(args, batcher, rows_b, device, cond, logp, legal, pe, gstats)
        if args.full_batch:
            (loss * (len(rows_b) / n_rows) * weight).backward()
        else:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
        tot_p += float(pol)
        tot_v += float(val)
        nb += 1
    if args.full_batch and not accumulate:
        log["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip))
        opt.step()
    log["policy_loss"] = tot_p / max(1, nb)
    log["value_loss"] = tot_v / max(1, nb)
    log["rows"] = n_rows
    log["trajectories"] = len(traj)
    log["reward_sd"] = float(rewards.std())
    log["gate"] = getattr(args, "gate", "centred")
    log["gate_blocked"] = gstats.get("gate_blocked", 0) / max(1, gstats.get("gate_forced", 0))
    log["entropy"] = float(ent_row.mean())
    log["p_top"] = float(ptop_row.mean())
    if gstats.get("play_aux"):
        # E_pi[log p_play] under the policy: exp() of it reads as "the play rate of the average card
        # this policy takes". NOT comparable across generations -- see play_vs_anchor.
        log["play_logp"] = float(np.mean(gstats["play_aux"]))
        log["play_rate_of_picks"] = float(np.exp(log["play_logp"]))
    # The card-value term's contribution AS THE LOSS SAW IT. Without this, `dwwd_start` (a pass-1
    # diagnostic) is the only evidence the term exists, and that fires off the same tables whether
    # or not the loss block's guard passes -- so a term that silently never entered the gradient
    # would look identical to one that did. Multiply by --dwwd-weight for its size against the
    # policy loss. A term that defaults off is invisible unless its effect is printed.
    if gstats.get("dwwd_aux"):
        log["dwwd_aux"] = float(np.mean(gstats["dwwd_aux"]))
        log["dwwd_in_loss"] = log["dwwd_aux"] * float(args.dwwd_weight)
    if play_cur:
        # THE number to watch: the policy against its ANCHOR on the SAME rows. Positive = this
        # generation's picks are likelier to survive deckbuilding than the anchor's were.
        log["play_rate_start"] = float(np.exp(np.mean(play_cur)))
        log["play_rate_anchor"] = float(np.exp(np.mean(play_ref)))
        log["play_vs_anchor"] = log["play_rate_start"] - log["play_rate_anchor"]
    if dwwd_cur:
        # In sd of card signal (the table is normalised at load), so positive = this generation's
        # picks carry more "the builder plays it AND it wins when drawn" than the anchor's.
        log["dwwd_start"] = float(np.mean(dwwd_cur))
        log["dwwd_anchor"] = float(np.mean(dwwd_ref))
        log["dwwd_vs_anchor"] = log["dwwd_start"] - log["dwwd_anchor"]
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft-corpus", type=Path, nargs="+", default=None,
                    help="one or more draft corpora. SEVERAL (one per set, a mixed-set generation) train "
                         "as ONE full-batch step over all their rows. Omitted: the FACTORED BUILDER ALONE "
                         "(--build-corpus, --builder-work), e.g. a constructed build, which has no draft")
    ap.add_argument("--build-rewards", type=Path, default=None,
                    help="TSV with pod, seat and reward columns: each build seat's reward scored outside its corpus "
                         "(a constructed fill's paired result, tools/fill_pair_rewards.py), in place of the "
                         "corpus's own share; centred within the pod as the share is")
    ap.add_argument("--build-corpus", type=Path, nargs="+", default=None,
                    help="the matching build corpora, same order as --draft-corpus")
    ap.add_argument("--pool-baseline", type=Path, default=None,
                    help="tools/pool_strength's prediction for these seats (set, pod, seat, pred): the BUILDER's reward "
                         "becomes (share - pred) re-centred within the pod, so a seat is credited for its build "
                         "against what its pool predicts, not for the pool. The drafter's reward is untouched")
    ap.add_argument("--wwd", type=Path, default=None,
                    help="card_play_rates' wwd.tsv (name<TAB>value): win-when-drawn, scored against "
                         "each deck's own leave-one-out baseline and converted to advantage units "
                         "by the slope fitted against the deviation estimates. Added to the BUILD "
                         "head so the builder plays more of what wins when drawn")
    ap.add_argument("--rewards-centred", action="store_true",
                    help="with --build-rewards: the rewards are already relative to each seat's group (build_loop's swap "
                         "variants: a group spans its fills' corpus and its variants'); take them as they are")
    ap.add_argument("--wwd-weight", type=float, default=0.0,
                    help="weight on the win-when-drawn term in the build head, in SD OF CARD SIGNAL "
                         "per unit of policy mass (the table is normalised by its own spread at "
                         "load; in raw advantage units 0.5 was measurably inert). A NUDGE on the "
                         "ranking, not an override -- curve, colours and castability live in the "
                         "net's weights and the mana solve. Watch colours_mean: the failure mode is "
                         "the five-colour pile")
    ap.add_argument("--play-oncolour", type=Path, default=None,
                    help="card_play_rates' play_oncolour.tsv: P(a card makes the deck GIVEN the "
                         "seat is in its colours). The card's playability with colour screened "
                         "off -- a card that always makes the deck on colour against one that never does")
    ap.add_argument("--play-lift", type=Path, default=None,
                    help="card_play_rates' play_lift.tsv: the play rate by (colour fit at pick "
                         "time, how late the pick is). Supplies the situational discount that the "
                         "MARGINAL play rate blends away -- often played for a card in a colour the seat "
                         "has nothing in at early picks, almost never for the same card at late picks")
    ap.add_argument("--rank-weight", type=float, default=0.0,
                    help="weight on the spell builder's ranking term (factored_build.rank_pairs_loss): a pairwise "
                         "loss pushing a benched, castable card above the card picked whenever the value table rates "
                         "it better by --rank-margin with both cards well measured. 0 = off")
    ap.add_argument("--rank-margin", type=float, default=0.01,
                    help="the value gap (wwd.tsv units) a benched card must beat the picked one by to form a pair")
    ap.add_argument("--rank-min-neff", type=float, default=1000.0,
                    help="both cards of a pair need at least this many effective draws (wwd_neff.tsv)")
    ap.add_argument("--train-drafter", action=argparse.BooleanOptionalAction, default=True,
                    help="--no-train-drafter: the drafter is loaded (its tables and states) but takes no step and is "
                         "not rewritten -- for an offline check of the builder on FIXED pools, where no drafter change "
                         "can reach a deck")
    ap.add_argument("--fast-build-step", action=argparse.BooleanOptionalAction, default=True,
                    help="the spell role's outcome step on stacked rows, every per-seat term reduced by "
                         "index_add (factored_build.fast_chunk_loss); --no-fast-build-step = the per-seat path")
    ap.add_argument("--seat-rows", type=int, default=256,
                    help="state rows per stacked forward in the builder's outcome step: memory, not math (a chunk's "
                         "seats are summed into one backward either way)")
    ap.add_argument("--check-fast-build", action="store_true",
                    help="DIAGNOSTIC: compare the stacked build step with the per-seat path on the first chunks of each "
                         "builder role (losses and gradients), print, and write no weights")
    ap.add_argument("--card-term-share", type=float, default=0.25,
                    help="draft and deck credit: each per-card term (play cost, card value; wwd, rank) is scaled each "
                         "step so its spread across drafts/decks is this share of the game result's (the result leads)")
    ap.add_argument("--build-critic", default=None,
                    help="a tools/deck_critic critic (--model full --card-feats wwdcolour): each spell pick's advantage is "
                         "its change in the critic's deck value, the result entering at the last pick (needs "
                         "--build-ppo-clip step)")
    ap.add_argument("--build-critic-credit", choices=("split", "gae"), default="split",
                    help="--build-critic: split = each pick's own change in the critic's value plus the deck's "
                         "unexplained remainder (result minus the final deck's value) on every pick; gae = discounted "
                         "TD errors (--build-critic-lambda)")
    ap.add_argument("--build-critic-centre", action=argparse.BooleanOptionalAction, default=True,
                    help="--build-critic: subtract each pick position's mean critic credit (a baseline by position)")
    ap.add_argument("--build-critic-lambda", type=float, default=0.9,
                    help="--build-critic: GAE lambda over the picks (1 = result minus value on every pick, 0 = each "
                         "pick's own change)")
    ap.add_argument("--build-ppo-eps", type=float, default=None,
                    help="the builder's PPO clip (default --ppo-eps, which the drafter keeps)")
    ap.add_argument("--build-minibatch", type=int, default=0,
                    help="the builder's deck-credit step: an optimiser step every ~N decks (0 = one step per epoch)")
    ap.add_argument("--build-ppo-clip", choices=("deck", "step"), default="deck",
                    help="the builder's deck-credit PPO: one ratio per deck (the product of its picks'), or one per pick "
                         "with the deck's advantage on each")
    ap.add_argument("--ppo-dual-clip", type=float, default=3.0,
                    help="the drafter's dual clip (factored_build.ppo_surrogate): an action with a negative advantage "
                         "gets no gradient once its ratio passes this; 0 = off")
    ap.add_argument("--ppo-eps", type=float, default=0.2,
                    help="draft and deck credit: PPO's clip on the draft's / deck's ratio to the step's starting policy")
    ap.add_argument("--single-pass", action=argparse.BooleanOptionalAction, default=True,
                    help="with draft-wise / deck-wise credit, ONE forward per row with gradient (no v-trace pass first); "
                         "--no-single-pass = the two-pass step, for an exactness check")
    ap.add_argument("--draft-credit", choices=("pick", "draft"), default="pick",
                    help="the drafter's outcome credit: 'pick' = NeuRD on v-trace per pick; 'draft' = the draft as one "
                         "action, -rho(draft) A log pi(draft) with A the draft's result (no v-trace)")
    ap.add_argument("--value-head-weight", type=float, default=0.0,
                    help="with --baseline zero: train the value heads (drafter and builders) on the result with this "
                         "weight, DETACHED from the trunk so the policy cannot move; nothing reads them yet")
    ap.add_argument("--build-credit", choices=("pair", "deck"), default="pair",
                    help="the outcome step's credit for the SPELL and MANA nets: 'pair' = each pick by its own v-trace "
                         "advantage; 'deck' = the deck as one action, -rho(deck) A log pi(deck) "
                         "(factored_build.deck_exact_loss)")
    ap.add_argument("--build-cond-full", type=int, default=23,
                    help="cards in the deck prefix at which the BUILDER's colour discount reaches "
                         "full strength. Below it the discount is scaled by prefix_size/this, "
                         "because an empty prefix means 'colours not yet determined', NOT 'off "
                         "colour' -- without the ramp every card's fit is 0 at step 0 and the term "
                         "zeroes itself. 23 = the spell slots of a 40-card limited deck")
    ap.add_argument("--wwd-unit-min-neff", type=float, default=200.0,
                    help="effective drawn games a card needs to count toward the wwd terms' unit (see "
                         "wwd_unit_reference); card_play_rates calibrates its prior on the same population")
    ap.add_argument("--dwwd-lift-pow", type=float, default=2.0,
                    help="exponent on the colour-fit lift grid: higher = more colour discipline, "
                         "same ordering. Greedy-value off-colour picks in packs 2-3 fall only "
                         "slightly as the exponent rises, staying above the policy's own rate, so "
                         "it SATURATES around 2. 1.0 = the raw measured "
                         "play probability. 0 = no colour discount: an off-colour card is valued as if "
                         "on colour. DRAFTER ONLY; the builder's lift has --build-lift-pow")
    ap.add_argument("--play-est", type=Path, default=None,
                    help="tools/play_estimate.py's net: P(a card taken here makes this seat's deck), read from the "
                         "pool, the pick and the card. Replaces on-colour play rate x the lift grid in the value term "
                         "and the conditional play cost, blended in by --play-est-alpha")
    ap.add_argument("--play-est-alpha", type=float, default=1.0,
                    help="share of the learned play estimate in both terms (1 = it alone; 0 = the grid)")
    ap.add_argument("--build-lift-pow", type=float, default=2.0,
                    help="exponent on the BUILDER's committed-column lift (its wwd term's colour discount). "
                         "Separate from --dwwd-lift-pow so the drafter's discount can be removed while the "
                         "builder, which assembles a final deck, still prices an unplayable card as unplayable")
    ap.add_argument("--build-discount", choices=("splash", "grid", "top2", "sequential"),
                    default="splash",
                    help="which cards the BUILDER's colour discount reaches: splash = a colour under "
                         "--build-splash-share of the deck's pips; grid = every card, by the whole grid; top2 = nothing "
                         "until the POOL holds good cards of two colours, then cards with a colour outside its top two "
                         "by good-card count (good = wwd above the set's median; good_card_weights); sequential = "
                         "nothing until the deck has spells of two colours, then cards with a colour outside the two it "
                         "has most of")
    ap.add_argument("--build-splash-share", type=float, default=0.16,
                    help="the BUILDER's colour discount applies only to a card whose colour is less than this share "
                         "of the deck's coloured pips (a splash); a card of a real second colour counts in full. "
                         "1.01 = the whole grid discounts, as before")
    ap.add_argument("--draft-discount", choices=("grid", "top2"), default="grid",
                    help="which cards the DRAFTER's colour discount (value term and conditional play cost) reaches: "
                         "grid = every coloured card, by its colour's share of the pool so far; top2 = nothing until "
                         "the pool holds good cards of two colours, then only cards with a colour outside its top two "
                         "by good-card count (good_card_weights)")
    ap.add_argument("--play-lift-pow", type=float, default=1.0,
                    help="exponent on the colour-fit lift inside the CONDITIONAL play cost (cond_play_log). "
                         "1.0 = the measured probability that the card makes this seat's deck; 0 = the card's "
                         "on-colour play rate alone, i.e. the cost says whether the card is playable, not "
                         "whether it is in the pool's colours")
    ap.add_argument("--dwwd-weight", type=float, default=0.0,
                    help="weight on the DRAFTER's card-value term, P(builder plays it) x wwd, "
                         "normalised by its own spread. The drafter's only direct line to 'does "
                         "this card win' -- until this, value reached the pick policy only as play "
                         "rate and through the deviation posterior. Needs --wwd and --play-rates. "
                         "Watch colours_mean and piles/wide")
    ap.add_argument("--play-rates", type=Path, default=None,
                    help="tools/card_play_rates.py's play_rates.tsv (name<TAB>rate): how often the "
                         "BUILDER runs a drafted card. With --play-weight > 0 the pick policy pays "
                         "E_pi[-log rate], which costs mass on cards the builder benches. The "
                         "outcome gradient cannot see this: a benched card never enters a game")
    ap.add_argument("--play-weight", type=float, default=0.0,
                    help="weight on the play-rate term (0 = off, the pre-2026-09-16 behaviour)")
    ap.add_argument("--universe", type=Path, default=ROOT / "data" / "az" / "draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    ap.add_argument("--drafter", type=Path, default=None, help="required with --draft-corpus")
    ap.add_argument("--builder", type=Path, default=None)
    ap.add_argument("--build-roles", type=lambda v: [x.strip() for x in v.split(",") if x.strip()],
                    default=[],
                    help="the factored builder roles to train (comma list: land, spell; default none: the builder nets "
                         "are untrained by design, the user's). A fixed land count is decoded "
                         "greedily and teaches nothing by outcome, so Phase 4 trains spell only")
    ap.add_argument("--builder-work", type=Path, default=None,
                    help="the FACTORED builder: builder_{land,spell}.pt and their anchors "
                         "(builder_<role>.anchor.pt, .anchor_prev.pt) in this directory, updated in "
                         "place. See tools/factored_build.py.")
    ap.add_argument("--build-lr", type=float, default=None, help="the builder nets' lr (default --lr)")
    ap.add_argument("--build-optim", choices=("adam", "sgd"), default="adam",
                    help="the builder nets' optimizer. sgd: a step proportional to the gradient, so a reward the games "
                         "did not resolve moves nothing (factored_build.Role.optimizer); adam keeps its state across "
                         "generations")
    ap.add_argument("--land-scalar-lr", type=float, default=0.03,
                    help="lr for the LAND net's sigma and offset, in their own Adam group and updated by the "
                         "exact policy gradient (factored_build.train_role). At the net's lr they were frozen.")
    ap.add_argument("--land-update", choices=("exact", "neurd"), default="exact",
                    help="the LAND role's update: 'exact' (default) = -A log pi(L) + eta KL(pi||pi_reg) for net, offset "
                         "and sigma alike; 'neurd' = the old NeuRD-for-the-net path (biased on this Gaussian, see "
                         "factored_build.train_role_parts)")
    ap.add_argument("--land-sigma-min", type=float, default=0.5,
                    help="floor on the land-count sigma, so the land count keeps being explored")
    ap.add_argument("--baseline", choices=("zero", "value"), default="zero",
                    help="the advantage baseline. ZERO (default) uses the pod mean -- the rewards are "
                         "already centred within each pod -- and switches the value loss off. Measured "
                         "on warm-start nets: both value heads sat well below the centred "
                         "rewards and barely correlated with them; as the "
                         "land decision's baseline that offset cut the gradient's correlation with the "
                         "ideal statistic sharply and added a large spurious push.")
    ap.add_argument("--no-full-batch", dest="full_batch", action="store_false",
                    help="the drafter takes one optimiser step per row-batch instead of one per "
                         "generation")
    ap.add_argument("--drafter-anchor", type=Path, default=None, help="pi_prev")
    ap.add_argument("--drafter-anchor-prev", type=Path, default=None, help="pi_prev_prev")
    ap.add_argument("--builder-anchor", type=Path, default=None)
    ap.add_argument("--builder-anchor-prev", type=Path, default=None)
    ap.add_argument("--out-drafter", type=Path, default=None, help="required with --draft-corpus")
    ap.add_argument("--out-builder", type=Path, default=None)
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--c-bar", type=float, default=1.0)
    ap.add_argument("--rho-bar", type=float, default=float("inf"))
    ap.add_argument("--n-players", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--adam-beta1", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--neurd-clip", type=float, default=10000.0)
    ap.add_argument("--threshold", type=float, default=2.0,
                    help="the centred-logit gate's band, used only with --gate centred")
    ap.add_argument("--gate", choices=("floor", "centred"), default="floor",
                    help="the DRAFTER's NeuRD gate. 'floor' (default since 2026-09-11): stop pushing an "
                         "action down once pi < --gate-floor / n_legal, never block an upward push. "
                         "'centred': the reference's +-threshold band, which flattened the drafter -- "
                         "see rnad.apply_force_with_floor")
    ap.add_argument("--gate-floor", type=float, default=1e-3,
                    help="total probability budget for floored actions (per action: /n_legal)")
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="log pi_reg = alpha*log pi_prev + (1-alpha)*log pi_prev_prev. Supplied by "
                         "the loop from rnad.anchor_alpha at the generation's MIDPOINT -- a ramp "
                         "that is linear over the generation has its midpoint as the "
                         "representative value, and the targets are all computed up front.")
    ap.add_argument("--dry-run", action="store_true",
                    help="train in memory, report what the builder update would do, save nothing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--journal", type=Path, default=None)
    train_speed.add_args(ap)
    args = ap.parse_args()
    # *** THE CONDITIONAL PLAY TERM IS ALWAYS ON; ITS BLEND STATE LIVES IN THE WORK DIR. ***
    # <builder-work>/play_conditional.json records the generations it has trained on; its blend share rises 1/ramp per
    # GENERATION, keyed on the draft corpus's generation dir, so a retried step does not advance it twice. A work dir
    # without the file STARTS the blend here: it used to be the on-switch, and a new run built from another run's nets
    # silently trained the drafter on the marginal play rate, which rewards off-colour picks, and its decks widened.
    args.play_cond_alpha = 0.0
    if args.draft_corpus and args.builder_work is not None:
        _pc = Path(args.builder_work) / "play_conditional.json"
        if not _pc.exists():
            _pc.write_text(json.dumps({"ramp_gens": 5, "note": "conditional play term (cond_play_log) blended in "
                                       "1/ramp per generation from the first generation listed", "generations": []},
                                      indent=1), encoding="utf-8")
            print(f"play term: no {_pc.name} in the work dir -- STARTING the conditional blend", flush=True)
        _st = json.loads(_pc.read_text(encoding="utf-8"))
        # the generation dir is the nearest gNNN above the corpus: <gen>/<SET>/d in a multi-set run, <gen>/d in a
        # single-set one (a cube), where parents[1] is the WORK dir and every generation would count as one
        _cp = Path(args.draft_corpus[0]).resolve()
        _gd = str(next((p for p in _cp.parents if re.fullmatch(r"g\d{3}", p.name)), _cp.parents[1]))
        _seen = _st.setdefault("generations", [])
        if _gd not in _seen:
            _seen.append(_gd)
            _pc.write_text(json.dumps(_st, indent=1), encoding="utf-8")
        args.play_cond_alpha = min(1.0, (_seen.index(_gd) + 1) / max(1, int(_st.get("ramp_gens", 5))))

    # *** TEMPORARY BRIDGE, 2026-09-20: CAP dwwd AT THE NEW DEFAULT. ***
    # phase4_loop's default is now 0.5 (see its --dwwd-weight comment for why 3.0's justification
    # expired when the residual was normalised). A loop process started BEFORE that edit already
    # parsed 3.0 and passes it explicitly, and restarting it would redo the generation -- but this
    # trainer is spawned fresh per generation, so the cap lands on the NEXT one with no restart.
    # REMOVE once no pre-2026-09-20 loop process is running; with the new default it is a no-op.
    if getattr(args, "dwwd_weight", 0.0) > 0.5:
        print(f"[dwwd bridge] capping --dwwd-weight {args.dwwd_weight} -> 0.5 "
              f"(3.0's compensation expired when the residual was normalised)", flush=True)
        args.dwwd_weight = 0.5

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if args.baseline == "zero":
        # nothing reads the value head, so it must not pull the trunk: it trains only with --value-head-weight, and then
        # DETACHED (value_detach on every net), on the result -- for later use as a per-pick leverage signal
        args.value_weight = float(args.value_head_weight)
    uni = load_universe(args.universe, args.matrix)
    out = {"time": time.time(), "device": str(device), "eta": args.eta, "alpha": args.alpha}
    if args.draft_corpus is None:
        if args.build_corpus is None or args.builder_work is None:
            raise SystemExit("without --draft-corpus this trains the factored builder alone: give --build-corpus and "
                             "--builder-work")
        u = uni[json.loads((args.build_corpus[0] / "format.json").read_text())["set"]]
        # one table set per universe the build corpora are on, as the draft path builds them
        args.tables = {c: builder_wwd_tables(args, uni[c]) for c in
                       sorted({json.loads((bc / "format.json").read_text())["set"] for bc in args.build_corpus})}
        train_factored_builder(args, uni, u, device, out)
        finish(args, out)
        return
    if args.drafter is None or args.out_drafter is None:
        raise SystemExit("--draft-corpus needs --drafter and --out-drafter")

    # ---------------- drafter ----------------
    if args.build_corpus is not None and len(args.build_corpus) != len(args.draft_corpus):
        raise SystemExit("--build-corpus must list one corpus per --draft-corpus, in the same order")
    # One (cols, fmt, universe) per corpus: each corpus is ONE set, read against ITS universe.
    dparts = []
    for dc in args.draft_corpus:
        cols_i = load_columns(dc)
        fmt_i = json.loads((dc / "format.json").read_text())
        dparts.append((cols_i, fmt_i, uni[fmt_i["set"]]))
    dcols, dfmt, u = dparts[0]
    # *** EVERY PER-CARD TABLE IS ON ONE SET'S CARD AXIS, SO THERE MUST BE ONE PER SET. ***
    # These were built once against dparts[0]'s universe (M10, 229 cards) and then indexed with
    # EVERY corpus's card ids. M15 has 249, so `pack` ran off the end of the table and CUDA raised
    # a device-side assert inside the play-rate lookup. The tables are keyed by card NAME, so the
    # fix is to build one per universe and select it by the batcher's own `u.code` at use time.
    # Same failure shape as the fold bug an hour earlier: a per-set table read with another set's
    # indices. Anything added here later must be built inside this loop too.
    set_codes = sorted({f_i["set"] for _, f_i, _ in dparts})
    unis = {c: uni[c] for c in set_codes}
    args.tables = {}
    for _code, U in unis.items():
        T = {}
        T.update(builder_wwd_tables(args, U))
        # Play rates are keyed by NAME and gathered onto the universe's card axis here, once: a table
        # built against a different universe build would otherwise silently shift by a card.
        T['play_log'] = None
        if args.play_rates and args.play_weight > 0:
            rate = {}
            for line in args.play_rates.read_text(encoding="utf-8").splitlines():
                nm, _, v = line.partition("\t")
                if v:
                    rate[nm.lower()] = float(v)
            miss = [n for n in U.names[:U.n_cards] if n.lower() not in rate]
            vals = np.array([rate.get(n.lower(), float("nan")) for n in U.names[:U.n_cards]])
            if len(miss) > len(vals) * 0.5:
                raise SystemExit(f"--play-rates matched only {len(vals) - len(miss)} of {len(vals)} "
                                 f"cards in {U.code}: wrong table for this set")
            # A card the table has never seen gets the global mean, not a penalty.
            vals[np.isnan(vals)] = np.nanmean(vals)
            T['play_log'] = torch.as_tensor(np.log(vals), dtype=torch.float32)
            print(f"play rates: {len(vals) - len(miss)}/{len(vals)} cards matched, mean rate "
                  f"{float(np.mean(vals)):.3f}, weight {args.play_weight}", flush=True)
        # The DRAFTER's card-value inputs. The per-card half is ON-COLOUR playability x win-when-drawn
        # ("if I am in its colours, does it make the deck, and does it win?"); the situational half is
        # the lift grid, applied per row in cond_value. Splitting them is the point: the marginal play
        # rate multiplies the two together and the colour term dominates, so an off-colour bomb and an
        # unplayable card get the same discount.
        T['dwwd_card'] = None
        T['card_col'] = None
        if args.dwwd_weight > 0 and args.wwd and args.play_oncolour and args.play_lift:
            from tools.card_play_rates import card_colours as _card_colours
            wv, on = {}, {}
            for line in args.wwd.read_text(encoding="utf-8").splitlines():
                nm, _, v = line.partition("\t")
                if v:
                    wv[nm.lower()] = float(v)
            for line in args.play_oncolour.read_text(encoding="utf-8").splitlines():
                f = line.split("\t")
                if len(f) >= 2:
                    on[f[0].lower()] = float(f[1])
            grid = {}
            for line in args.play_lift.read_text(encoding="utf-8").splitlines():
                f = line.split("\t")
                if len(f) >= 3:
                    grid[(float(f[0]), int(f[1]))] = float(f[2])
            fit_lo = sorted({k[0] for k in grid})
            ph_lo = sorted({k[1] for k in grid})
            lift = np.array([[grid[(fl, pl)] for pl in ph_lo] for fl in fit_lo], dtype=np.float32)
            # Normalise so a WELL-FITTING pick is lift 1.0 and the grid only ever DISCOUNTS. Without
            # this the term's overall scale would move with the global play rate every generation.
            lift = lift / max(float(lift[-1].max()), 1e-6)
            # *** THE COLOUR-DISCIPLINE KNOB, CALIBRATED NOT GUESSED. *** lift^gamma sharpens the
            # discount without reordering anything. Following this value term greedily on late packs
            # takes an off-colour card more often than the policy does at gamma 1; gamma 2 brings that
            # down, and gamma 4 barely further -- it SATURATES, because the worst-fit bin is already
            # ~0 and what is left sits in the middle fit bins where a large value gap wins at any
            # exponent. So 2.0, and the residual gap is deliberate: the builder's
            # on/off gap is FLAT across card quality, i.e. it never splashes for a bomb, and a little
            # more willingness is the direction we want. The failure to guard is the five-colour PILE,
            # which `piles`/`wide` in the draft readout measure directly -- watch those, not this.
            if args.dwwd_lift_pow != 1.0:
                lift = lift ** args.dwwd_lift_pow
            val = np.array([on.get(n.lower(), 0.0) * wv.get(n.lower(), 0.0)
                            for n in U.names[:U.n_cards]], dtype=np.float32)
            hit = sum(1 for n in U.names[:U.n_cards] if n.lower() in on and n.lower() in wv)
            ref = wwd_unit_reference(args.wwd, args.wwd_unit_min_neff)
            unit_src = val
            if ref is not None:
                unit_src = np.array([on.get(n.lower(), 0.0) * ref[n.lower()] for n in U.names[:U.n_cards]
                                     if n.lower() in ref], dtype=np.float32)
            sd = float(unit_src[unit_src != 0].std()) if (unit_src != 0).any() else 0.0
            if sd <= 1e-9:
                print("drafter wwd: card table is all zeros -- term OFF this generation", flush=True)
            else:
                T['dwwd_card'] = torch.as_tensor(val / sd)
                # wwd alone on the same scale, for the learned play estimate to multiply (cond_value)
                T['dwwd_wwd'] = torch.as_tensor(np.array([wv.get(n.lower(), 0.0) for n in U.names[:U.n_cards]],
                                                         dtype=np.float32) / sd)
                T['card_col'] = torch.as_tensor(_card_colours(U.names[:U.n_cards]))
                T['lift'] = torch.as_tensor(lift)
                T['fit_edges'] = torch.as_tensor(np.array(fit_lo, dtype=np.float32))
                T['phase_edges'] = torch.as_tensor(np.array(ph_lo, dtype=np.int64))
                top = sorted(((float(val[i] / sd), U.names[i]) for i in range(U.n_cards)), reverse=True)
                print(f"drafter wwd (CONDITIONAL): {hit}/{U.n_cards} cards, raw sd {sd:.5f}, weight "
                      f"{args.dwwd_weight}; lift {lift[0, 0]:.2f} (no fit, early) .. "
                      f"{lift[0, -1]:.2f} (no fit, late) .. 1.00 (on colour); pulls UP "
                      + ", ".join(f"{n} {v:+.1f}" for v, n in top[:3]) + "; pulls DOWN "
                      + ", ".join(f"{n} {v:+.1f}" for v, n in top[-3:]), flush=True)
        # The CONDITIONAL play term's tables (cond_play_log): per-card on-colour play rate and the
        # UNPOWERED lift grid -- a probability, unlike the value term's sharpened lift.
        if args.play_cond_alpha > 0 and args.play_oncolour and args.play_lift:
            from tools.card_play_rates import card_colours as _pc_colours
            on2 = {}
            for line in args.play_oncolour.read_text(encoding="utf-8").splitlines():
                f = line.split("	")
                if len(f) >= 2:
                    on2[f[0].lower()] = float(f[1])
            base = float(np.mean(list(on2.values()))) if on2 else 0.5
            grid2 = {}
            for line in args.play_lift.read_text(encoding="utf-8").splitlines():
                f = line.split("	")
                if len(f) >= 3:
                    grid2[(float(f[0]), int(f[1]))] = float(f[2])
            fl2 = sorted({k[0] for k in grid2})
            pl2 = sorted({k[1] for k in grid2})
            lr = np.array([[grid2[(x, y)] for y in pl2] for x in fl2], dtype=np.float32)
            lr = lr / max(float(lr[-1].max()), 1e-6)
            # The colour half of the cost. At 0 every lift is 1 (0**0 included), so an off-colour card pays only
            # for being unplayable in general, and whether speculating pays is left to the outcome step.
            if args.play_lift_pow != 1.0:
                lr = lr ** args.play_lift_pow
            T['onplay'] = torch.as_tensor(np.array([on2.get(n.lower(), base) for n in U.names[:U.n_cards]],
                                                   dtype=np.float32))
            T['lift_raw'] = torch.as_tensor(lr)
            T['card_col'] = torch.as_tensor(_pc_colours(U.names[:U.n_cards]))
            T['fit_edges'] = torch.as_tensor(np.array(fl2, dtype=np.float32))
            T['phase_edges'] = torch.as_tensor(np.array(pl2, dtype=np.int64))
            print(f"play term: CONDITIONAL share {args.play_cond_alpha:.2f} ({_code}); lift "
                  f"{lr[0, 0]:.2f} (no fit, early) .. {lr[0, -1]:.2f} (no fit, late) .. 1.00, floor "
                  f"{PLAY_COND_FLOOR}, lift pow {args.play_lift_pow}", flush=True)
        elif args.play_cond_alpha > 0:
            print(f"*** play term: CONDITIONAL share {args.play_cond_alpha:.2f} wanted but no --play-oncolour/--play-lift "
                  f"tables ({_code}): the drafter trains on the MARGINAL play rate, which rewards off-colour picks ***",
                  flush=True)
        args.tables[_code] = T
    # dparts[0]'s tables stay on `args` so the LEGACY single-net paths keep working unchanged.
    for _k, _v in args.tables[dfmt['set']].items():
        setattr(args, _k, _v)
    net = DraftNet(static_dim=u.static_dim, d_model=torch.load(
        args.drafter, map_location="cpu", weights_only=False)["d_model"])
    ck = torch.load(args.drafter, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_state_dict"])
    net.to(device)
    train_speed.prepare_net(net, args, "drafter")
    net.value_detach = args.baseline == "zero"           # nothing reads the value: it must not pull the trunk

    def load_draft(path):
        a = DraftNet(static_dim=u.static_dim, d_model=ck["d_model"])
        a.load_state_dict(torch.load(path, map_location="cpu",
                                     weights_only=False)["model_state_dict"])
        return train_speed.prepare_net(a.to(device).eval(), args, "drafter (reference)")

    prev = load_draft(args.drafter_anchor or args.drafter)
    prev_prev = prev if args.drafter_anchor_prev is None else load_draft(args.drafter_anchor_prev)
    ref = (prev, prev_prev)
    args.play_net = None
    if args.play_est is not None:
        from tools.play_estimate import load_play_net
        args.play_net = load_play_net(args.play_est, u.static_dim, device)
        print(f"play estimate: {args.play_est} (share {args.play_est_alpha}) replaces on-colour play rate x lift "
              f"in the value term and the conditional play cost", flush=True)

    batchers = [DraftBatcher(c_i, f_i, u_i, device) for c_i, f_i, u_i in dparts]
    # Per DRAFT CORPUS, the state cond_value needs per row: the seat's pool colour shares BEFORE
    # each pick, and how late the pick is. Computed once here (an O(rows) pass) rather than per
    # epoch, and indexed by the same row ids the batcher is given.
    conds = [None] * len(dparts)
    if getattr(args, "dwwd_card", None) is not None or getattr(args, "onplay", None) is not None:
        from tools.card_play_rates import card_colours as _cc, pool_colour_share as _pcs
        for i, (c_i, _, u_i) in enumerate(dparts):
            conds[i] = {"share": torch.as_tensor(_pcs(c_i, _cc(u_i.names))),
                        "pick": torch.as_tensor(np.asarray(c_i["pick_index"]).ravel().astype(np.int64))}
            if args.draft_discount == "top2":
                conds[i]["keep"] = torch.as_tensor(draft_keep_for_corpus(args, c_i, u_i))
        print(f"drafter wwd: pool colour shares for {sum(len(c['pick']) for c in conds if c):,} "
              f"rows across {len(dparts)} corpus/corpora; discount mode {args.draft_discount}", flush=True)
        if args.draft_discount == "top2":
            kk = np.concatenate([c["keep"].numpy() for c in conds if c])
            print(f"  draft discount top2: {np.mean(kk.all(axis=1)):.1%} of picks pass every colour (pool under two "
                  f"colours); the rest protect two", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(args.adam_beta1, 0.999))
    # *** THE OPTIMISER'S STATE SURVIVES THE GENERATION. *** One step from a FRESH Adam (beta1 = 0)
    # moves every weight by exactly +-lr whatever its gradient's size; with one step per generation
    # that would be all the steps there ever are. Saved in the checkpoint, restored here.
    if "optim_state_dict" in ck:
        opt.load_state_dict(pad_optim_state(net, ck["optim_state_dict"]))
        for g in opt.param_groups:
            g["lr"] = args.lr
            g["betas"] = (args.adam_beta1, 0.999)
    out["draft"] = {"trained": bool(args.train_drafter)}
    for ep in range(args.epochs if args.train_drafter else 0):
        if len(dparts) == 1:
            run_head("draft", net, batchers[0], dcols, opt, args, device, ref, out["draft"], ep,
                     cond=conds[0])
        else:
            # *** ONE STEP OVER EVERY SET. *** Accumulate each corpus's full-batch gradient weighted by its
            # share of the rows, then clip and step once: the update is a compromise across formats, not a
            # pull toward whichever set happened to be last.
            total = sum(len(np.asarray(c_i["pod"]).ravel()) for c_i, _, _ in dparts)
            opt.zero_grad(set_to_none=True)
            logs = []
            for (c_i, f_i, _), b_i, cond_i in zip(dparts, batchers, conds):
                lg = {}
                run_head("draft", net, b_i, c_i, opt, args, device, ref, lg, ep, accumulate=True,
                         weight=len(np.asarray(c_i["pod"]).ravel()) / total, cond=cond_i)
                lg["set"] = f_i["set"]
                logs.append(lg)
            out["draft"]["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip))
            opt.step()
            out["draft"].update(merge_logs(logs))
    if args.train_drafter:
        save(args.out_drafter, net, ck, u.static_dim, opt)

    # ---------------- builder ----------------
    if args.build_corpus is not None and args.builder_work is not None:
        train_factored_builder(args, uni, u, device, out)
    elif args.build_corpus is not None and args.builder is not None:
        if len(args.build_corpus) != 1:
            raise SystemExit("the legacy single-net builder trains on ONE corpus")
        bcols = load_columns(args.build_corpus[0])
        bfmt = json.loads((args.build_corpus[0] / "format.json").read_text())
        bck = torch.load(args.builder, map_location="cpu", weights_only=False)
        bnet = DeckBuilderNet(static_dim=u.static_dim, d_model=bck["d_model"], use_meta=False)
        bnet.load_state_dict(bck["model_state_dict"])
        bnet.to(device)

        def load_build(path):
            a = DeckBuilderNet(static_dim=u.static_dim, d_model=bck["d_model"], use_meta=False)
            a.load_state_dict(torch.load(path, map_location="cpu",
                                         weights_only=False)["model_state_dict"])
            return a.to(device).eval()

        bprev = load_build(args.builder_anchor or args.builder)
        bprev_prev = (bprev if args.builder_anchor_prev is None
                      else load_build(args.builder_anchor_prev))
        bref = (bprev, bprev_prev)
        bbatch = BuildBatcher(bcols, bfmt, u, device)
        bopt = torch.optim.Adam(bnet.parameters(), lr=args.lr, betas=(args.adam_beta1, 0.999))
        out["build"] = {}
        for ep in range(args.epochs):
            run_build_head(bnet, bbatch, bcols, bopt, args, device, bref, out["build"], ep)
        save(args.out_builder, bnet, bck, u.static_dim)

    finish(args, out)


def build_rewards_table(path: Path) -> dict:
    """(pod, seat) -> reward, from a TSV with pod, seat and reward columns (--build-rewards)."""
    import csv
    return {(int(r["pod"]), int(r["seat"])): float(r["reward"])
            for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")}


def pool_baseline_table(path: Path) -> dict:
    """(set, pod, seat) -> the pool's predicted pod-centred share (--pool-baseline)."""
    import csv
    return {(r["set"], int(r["pod"]), int(r["seat"])): float(r["pred"])
            for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="	")}


def pool_baselined(rewards: np.ndarray, pods: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(reward - pred), re-centred within each pod: a pod's eight rewards still sum to zero, and a seat whose pool
    predicts exactly its result gets zero whatever the pod's spread."""
    out = np.asarray(rewards, dtype=np.float64) - pred
    for q in np.unique(pods):
        m = pods == q
        out[m] -= out[m].mean()
    return out


def train_factored_builder(args, uni, u, device, out: dict) -> None:
    """The FACTORED builder's update (tools/factored_build.train_role_parts) on every --build-corpus: one reward per
    seat, centred within its pod -- the corpus's own win share, or with --build-rewards a reward scored outside it (a
    constructed fill's paired result against its group-mates). Every role's net and anchors live in --builder-work."""
    from tools import factored_build as FB
    from tools.draft_state import FactoredBuildBatcher, load_mana_options
    table = build_rewards_table(args.build_rewards) if args.build_rewards else None
    parts = []
    pool_pred = pool_baseline_table(args.pool_baseline) if args.pool_baseline else None
    if pool_pred is not None and table is not None:
        raise SystemExit("--pool-baseline baselines the corpus's own share; not with --build-rewards")
    pb_before, pb_after = [], []
    for bc in args.build_corpus:
        bcols = load_columns(bc)
        bfmt = json.loads((bc / "format.json").read_text())
        bb = FactoredBuildBatcher(bcols, bfmt, uni[bfmt["set"]], device)
        # a constructed corpus's mana-option record: each seat's chosen lands complete its finished 60 (no mana rows)
        bb.mana_options = load_mana_options(bc, bb.slots)
        seats = [bb.seat(t, device) for t in range(len(bb))]
        traj = list(trajectories(np.asarray(bcols["pod"]), np.asarray(bcols["seat"])))
        if table is not None:
            # *** A SEAT WITHOUT A SCORED RESULT IS AN ERROR, NOT A ZERO. *** A zero would read as "as good as its
            # group", and a seat whose games were lost to a crash would quietly train as average.
            pod, seat = np.asarray(bcols["pod"]).ravel(), np.asarray(bcols["seat"]).ravel()
            keys = [(int(pod[sl.start]), int(seat[sl.start])) for sl in traj]
            missing = [k for k in keys if k not in table]
            if missing:
                raise SystemExit(f"{bc}: no reward in {args.build_rewards} for (pod, seat) {missing[:5]}")
            bcols = dict(bcols)
            share = np.zeros(len(pod), dtype=np.float64)
            for sl, k in zip(traj, keys):
                share[sl] = table[k]
            bcols["share"] = share
        if table is not None and args.rewards_centred:
            # the caller's rewards are already relative to each seat's whole group, which can span corpora (a group's
            # fills and its swap variants): re-centring per corpus would compare a variant only with the other variants
            rewards = np.array([table[k] for k in keys], dtype=np.float64)
        else:
            rewards = centred_rewards(bcols, traj)
        if pool_pred is not None:
            # *** A SEAT WITHOUT A PREDICTION IS AN ERROR, NOT A ZERO. *** A zero baseline would credit that seat for
            # its pool while its pod-mates are credited for their builds.
            pod, seat = np.asarray(bcols["pod"]).ravel(), np.asarray(bcols["seat"]).ravel()
            keys = [(bfmt["set"], int(pod[sl.start]), int(seat[sl.start])) for sl in traj]
            missing = [k for k in keys if k not in pool_pred]
            if missing:
                raise SystemExit(f"{bc}: no pool prediction in {args.pool_baseline} for {missing[:5]}")
            pb_before.append(rewards)
            rewards = pool_baselined(rewards, np.array([k[1] for k in keys]), np.array([pool_pred[k] for k in keys]))
            pb_after.append(rewards)
        parts.append((bb, seats, rewards, bcols))
    if pool_pred is not None:
        rb, ra = np.concatenate(pb_before), np.concatenate(pb_after)
        out["pool_baseline"] = {"seats": int(len(rb)), "reward_var": float(np.var(rb)),
                                "baselined_var": float(np.var(ra)), "explained": float(1 - np.var(ra) / np.var(rb))}
    unknown = sorted(set(args.build_roles) - set(FB.ROLES))
    if unknown:
        raise SystemExit(f"--build-roles {unknown}: the builder roles are {FB.ROLES} (the mana net is retired)")
    for role in FB.ROLES:
        if role not in args.build_roles:
            continue                                   # e.g. a GREEDY land count has no mu to learn from
        path = FB.role_path(args.builder_work, role)
        r = FB.Role(role, path, u.static_dim, device, speed=args)
        r.net.value_detach = args.baseline == "zero"     # nothing reads the value: it must not pull the trunk
        a1 = FB.role_path(args.builder_work, role, ".anchor.pt")
        a2 = FB.role_path(args.builder_work, role, ".anchor_prev.pt")
        prev = FB.Role(role, a1 if a1.exists() else path, u.static_dim, device, trainable=False, speed=args)
        prev_prev = prev if not a2.exists() else FB.Role(role, a2, u.static_dim, device,
                                                           trainable=False, speed=args)
        opt_r = r.optimizer(args.build_lr if args.build_lr is not None else args.lr,
                            args.adam_beta1,
                            scalar_lr=args.land_scalar_lr if role == "land" else None, kind=args.build_optim)
        out[f"build_{role}"] = {}
        # *** THE BUILDER GETS --epochs STEPS, LIKE THE DRAFT HEAD. ***
        # This call sat OUTSIDE the `for ep in range(args.epochs)` that wraps run_head, so
        # --og-epochs 8 meant 8 steps for the drafter and 1 for the builder. The anchors stay
        # frozen across the epochs (R-NaD's reference is fixed within a step) and the optimizer
        # persists, so this is 8 Adam steps on one corpus -- exactly what the draft head does.
        for ep in range(args.epochs):
            FB.train_role_parts(r, (prev, prev_prev), parts, opt_r, args, out[f"build_{role}"],
                                vtrace_targets, epoch=ep)
        if args.dry_run:
            print(f"dry run: builder_{role} NOT saved", flush=True)
            continue
        r.save(path, u.static_dim, opt_r)


def finish(args, out: dict) -> None:
    print(json.dumps(out, indent=2, default=float))
    if args.journal:
        args.journal.parent.mkdir(parents=True, exist_ok=True)
        with args.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, default=float) + "\n")


def save(path: Path, net, ck: dict, static_dim: int, opt=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"model_state_dict": net.state_dict(), "static_dim": static_dim, "d_model": ck["d_model"]}
    if opt is not None:
        out["optim_state_dict"] = opt.state_dict()
    torch.save(out, path)


if __name__ == "__main__":
    main()
