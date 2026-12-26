"""Is one generation's gameplay policy gradient reward SIGNAL or noise, and how many games would make it signal?

Splits ONE self-play corpus into K game-disjoint parts, computes each part's full-batch policy
gradient EXACTLY as tools/train_rnad.py does (its own compute_targets and policy_loss, at its own
defaults), and takes the pairwise cosine between parts. Two independent estimates of the same
gradient agree only as far as they share a component. The same is repeated with the game OUTCOMES
PERMUTED AMONG GAMES -- the shuffled-reward null -- which keeps every reward-independent part of the
update (the value baseline's step-to-step differences, the KL term, the gate) and destroys only the
reward. Agreement above the null is reward signal.

    per-part gradient  g_k = s + b + n_k          s: reward signal, b: reward-independent but
                                                  consistent, n_k: sampling noise (var ~ 1/games)
    cos(real)  ~ (|s|^2 + |b|^2) / T              cos(null) ~ |b|^2 / T        T = E|g_k|^2

so S = cos(real) - cos(null) and B = cos(null) are shares of one part's squared norm, the noise is
N = 1 - S - B, and at m times the part's games the reward-signal share is S / (S + B + N/m). Printed
at 1x / 2x / 4x the WHOLE corpus (m = K, 2K, 4K), and at ONE optimiser step of the trainer's batch
size, which is what an Adam step actually sees.

The same method applies to the drafter's pod reward. A trained value baseline need not raise the
signal share: V's step-to-step differences can push the policy in a direction just as consistent
under shuffled rewards, i.e. bias. --baseline zero makes that comparison here.

HOW TO READ IT for the two questions it exists for:
  * Are the games per generation enough? If the 1x reward-signal share is small (well under a
    half), each generation's update is mostly noise and more games per step is the lever.
  * Should the lr change? A higher lr moves the policy faster ALONG THE NOISE when the per-step share
    is small; raising it only pays once the per-step share is large.

    .venv\\Scripts\\python.exe tools\\grad_snr.py --corpus data\\az\\c_<run>_g<N> \\
        --init checkpoints\\<run>\\gen<N-1>.pt --parts 4 --shuffles 2

`--init` must be the net that PLAYED the corpus (the loop's gen<N-1>.pt for corpus g<N>); the
on-policy guard refuses anything else. Anything after the tool's own flags is passed to the
trainer's parser (e.g. --gate centred, --eta 0.2, --lam 0.95).
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.layout import LAYOUT_HASH                              # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus                          # noqa: E402
from mtg_az.rnad_feed import NetFeed                               # noqa: E402
from tools import train_rnad as T                                  # noqa: E402


class _ZeroValue(torch.nn.Module):
    """value_head replacement for --baseline zero: V == 0 everywhere, so the v-trace advantage of a
    row is its return alone -- the drafter's shipped baseline."""

    def forward(self, h):
        return h.new_zeros(h.shape[0], 1)


def deck_pairing(corpus, corpus_dir: Path | None = None) -> np.ndarray:
    """Per game block: an id for its ORDERED deck pairing (seat 0's deck, seat 1's deck), or -1.

    Game ids are assigned by the writer, not by deal, so the pairing is read off the cards: library
    zone 1 is `opp_unseen` (deck minus visible), and at a seat's FIRST recorded decision -- the
    mulligan, before anything is visible -- it holds the opponent's whole deck. The set of distinct
    cards in it is the deck's signature.
    """
    # *** THE WRITER'S OWN RECORD FIRST. *** games.tsv names each game's two decks in seat order. The library-zone
    # signature below reads the opponent's deck only when the encoder shows it; under the opponent ESTIMATE that zone
    # holds the prior's mean, every game then looks like one pairing, and the within-pairing null silently becomes
    # the global one.
    gt = corpus_dir / "games.tsv" if corpus_dir is not None else None
    if gt is not None and gt.exists():
        import csv as _csv
        pair_of, ids = {}, {}
        with gt.open(newline="") as f:
            for r in _csv.DictReader(f, delimiter="	"):
                if r.get("corpus_game") not in (None, "") and r.get("decks"):
                    pair_of[int(r["corpus_game"])] = ids.setdefault(r["decks"], len(ids))
        out = np.full(len(corpus.game_blocks), -1, dtype=np.int64)
        for i, b in enumerate(corpus.game_blocks):
            out[i] = pair_of.get(int(corpus.game[b[0]]), -1)
        return out
    lib = np.asarray(corpus._raw["lib_card"]).reshape(len(corpus), corpus.lib_slots)
    half = corpus.lib_slots // 2
    sigs: dict[frozenset, int] = {}
    out = np.full(len(corpus.game_blocks), -1, dtype=np.int64)
    for i, b in enumerate(corpus.game_blocks):
        deck = {}
        for s in (0, 1):
            rows = b[corpus.seat[b] == s]
            if len(rows):
                ids = frozenset(int(x) for x in np.unique(lib[rows[0], half:]) if x > 0)
                deck[1 - s] = sigs.setdefault(ids, len(sigs))
        if 0 in deck and 1 in deck:
            out[i] = deck[0] * 1000 + deck[1]
    return out


def shuffled_results(corpus, rng, strata=None) -> np.ndarray:
    """Game outcomes PERMUTED AMONG GAMES, re-expressed seat-relative per row.

    The stored `result` is relative to each row's own seat (+1 if that seat won), so a game's
    outcome is one number -- seat 0's result -- and a permutation moves that number between games.
    Every row of a game gets the permuted game's seat-0 outcome, flipped for seat 1. Deal structure,
    decisions and the actor's probabilities are untouched; only which game was won moves.

    `strata` (one label per game block) restricts the permutation to games sharing a label. With
    the ordered deck pairing as the label, the null KEEPS the matchup's win rate, so "actions the
    stronger deck takes" no longer counts as signal -- only what varies within a matchup does.
    """
    res = corpus.result.astype(np.float64)
    blocks = corpus.game_blocks
    seat0 = np.zeros(len(blocks))
    for i, b in enumerate(blocks):
        s = corpus.seat[b]
        r = res[b]
        seat0[i] = r[0] if s[0] == 0 else -r[0]
    if strata is None:
        perm = rng.permutation(len(blocks))
    else:
        perm = np.arange(len(blocks))
        for lab in np.unique(strata):
            m = np.flatnonzero(strata == lab)
            perm[m] = m[rng.permutation(len(m))]
    out = np.empty_like(res)
    for i, b in enumerate(blocks):
        r0 = seat0[perm[i]]
        out[b] = np.where(corpus.seat[b] == 0, r0, -r0)
    return out.astype(corpus.result.dtype)


def part_gradient(net, corpus, feed, rows, corr, lp_reg, args, params) -> torch.Tensor:
    """The full-batch policy gradient over `rows`: the trainer's per-batch policy_loss, weighted by
    the batch's share of rows, so it equals the gradient of the mean loss over the whole part."""
    net.zero_grad(set_to_none=True)
    net.train()
    exact_ids = T.exact_type_ids(corpus, getattr(args, "exact_types", None))
    n = len(rows)
    # Same allocation fix as compute_targets' ref_full: a torch.as_tensor here allocates a device
    # tensor every batch, and part_gradient is most of a grad_snr run (several per arm), so it is
    # the one worth not re-allocating.
    _ex_all = np.isin(corpus.decision_type, exact_ids) if exact_ids else None
    _ex_buf = None
    # *** BATCHES OF NEAR-UNIFORM WIDTH. *** A batch pads every candidate tensor to its widest row, and n_cand is
    # heavy-tailed, so batches in corpus order spend most of their candidate compute on padding.
    # SAFE: this function sums per-batch gradients weighted by each batch's share of rows, so the result does not
    # depend on how rows are grouped -- only float associativity moves.
    # *** AND A WIDTH BUDGET. *** Width bucketing alone still lets one batch be batch_size x the widest rows,
    # which on this card spilled past its memory (crawling) or, with the allocator capped, failed. The target pass's
    # budgeted batches (train_rnad._width_budget_batches) cap rows x width; the order is by width, which the sum
    # above makes irrelevant.
    for b, _pos in T._width_budget_batches(corpus, np.sort(rows), args.batch_size):
        d = b.to_torch(torch, args.device)
        logits, _ = T.heads(net, feed, d)
        ex = None
        if exact_ids:
            ex_np = _ex_all[b.row]
            if _ex_buf is None or _ex_buf.shape[0] < ex_np.shape[0]:
                _ex_buf = torch.empty(ex_np.shape, device=args.device, dtype=torch.bool)
            ex = _ex_buf[:ex_np.shape[0]]
            ex.copy_(torch.from_numpy(ex_np))
        loss = T.policy_loss(logits, d, b.row, corpus, corr, lp_reg, args, exact_rows=ex)
        (loss * (len(b.row) / n)).backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
                      for p in params]).float().cpu()


def cosines(gs) -> list[float]:
    return [float(a @ b / (a.norm() * b.norm() + 1e-30)) for a, b in itertools.combinations(gs, 2)]


def signal_share(s: float, b: float, m: float) -> float:
    """Reward-signal share of the squared norm at m times one part's games (see the docstring)."""
    n = max(0.0, 1.0 - s - b)
    return s / (s + b + n / m) if s > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="the net that PLAYED the corpus")
    ap.add_argument("--anchor", type=Path, default=None,
                    help="pi_reg; default --init, which makes log(pi/pi_reg) exactly 0 so the KL "
                         "term cannot pose as consistent signal. Pass the run's real anchor to "
                         "measure the update with its regularisation included")
    ap.add_argument("--parts", type=int, default=4, help="K game-disjoint parts")
    ap.add_argument("--shuffles", type=int, default=1,
                    help="independent outcome permutations for the null (each gives K parts)")
    ap.add_argument("--baseline", choices=("value", "zero"), default="value",
                    help="'value' = the trainer's v-trace with the value head (what runs); "
                         "'zero' = V == 0, the drafter's baseline, for comparison")
    ap.add_argument("--null", choices=("games", "pairing"), default="games",
                    help="'games': permute outcomes among ALL games. 'pairing': only among games "
                         "of the same ORDERED deck pairing, so matchup strength stays in the null "
                         "and only within-matchup outcome variation counts as signal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-games", type=int, default=0,
                    help="measure on this many randomly chosen whole games (0 = all): a yes/no question about B or S "
                         "rarely needs the whole corpus, and every part is a full forward and backward pass")
    ap.add_argument("--split-pass", type=float, default=0.0,
                    help="also report the gate's blocked share and S/B separately for CONFIDENT-PASS rows (pass offered "
                         "with pi(pass) >= this) and for every other row: whether near-forced passes are where the gate "
                         "turns into a reward-independent push. 0 = off")
    ap.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    mine, rest = ap.parse_known_args()
    args = T.build_parser().parse_args(["--corpus", str(mine.corpus), "--out", "unused"] + rest)
    args.init = mine.init

    if torch.cuda.is_available():
        # *** A SPILL MUST RAISE, NOT CRAWL. *** On Windows the driver lets CUDA allocations overflow into shared system
        # memory instead of failing, and once the caching allocator holds those pages every later batch runs over PCIe
        # at a fraction of the card's speed, while utilisation still reads 100%. Capping the process below the card
        # turns that silent slowdown into an out-of-memory error.
        torch.cuda.set_per_process_memory_fraction(0.95, torch.device(args.device).index or 0)
    corpus = RnadCorpus(mine.corpus, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, args.device, corpus, args.matrix)
    ck = torch.load(mine.init, map_location=args.device, weights_only=False)
    net = T.build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
    net.load_state_dict(ck["model_state_dict"])
    target = copy.deepcopy(net)
    if mine.baseline == "zero":
        target.value_head = _ZeroValue()
    T.load_critic(args, corpus, feed)
    params, _ = T.trained_parameters(net)

    rows = np.arange(len(corpus))
    if mine.max_games:
        _all = np.unique(corpus.game)
        _keep = np.random.default_rng(mine.seed + 7).choice(_all, min(mine.max_games, len(_all)), replace=False)
        rows = np.flatnonzero(np.isin(corpus.game, _keep))
    anchor = net
    if mine.anchor is not None:
        anchor = T.build_net(corpus, feed, args.device, args.trunk_depth, args.hidden_dim)
        anchor.load_state_dict(torch.load(mine.anchor, map_location=args.device,
                                          weights_only=False)["model_state_dict"])
    anchor.eval()
    # *** STAGE LINES, BECAUSE THIS TOOL USED TO RUN BLIND FOR ~20 MINUTES. ***
    # anchor_log_probs is a full forward pass over the WHOLE corpus and it ran before the first
    # print, so a 748k-row corpus produced a zero-byte log for twenty minutes and there was no way
    # to tell a slow run from a hung one -- exactly what CLAUDE.md's "EVERYTHING DUMPS RESULTS AS
    # THEY ARRIVE" exists to prevent. Every stage below announces itself and its cost.
    _t0 = [time.time()]

    def stage(msg):
        now = time.time()
        print("[%6.1fs] %s" % (now - _t0[0], msg), flush=True)

    if mine.anchor is None:
        # *** THE DEFAULT ANCHOR IS THE INIT NET, SO THE KL IS EXACTLY 0 -- DON'T PAY A PASS FOR IT.
        # --anchor defaults to --init precisely "so log(pi/pi_reg) is exactly 0 and the KL term
        # cannot pose as consistent signal" (see the flag's help). anchor IS net, so
        # anchor_log_probs re-runs the very forward pass compute_targets is about to run, only to
        # produce a reference that cancels. 44.6 s of a ~21 min arm.
        #
        # NOT lp_reg = zeros: the KL is sum_a pi*(log pi - log pi_reg), so a zero REFERENCE gives
        # sum_a pi*log pi = -entropy, not 0. The reference has to be the net's own log-probs. None
        # tells compute_targets exactly that, and it sets the KL to 0 without the extra pass.
        lp_reg = None
        stage("anchor = init: KL is 0 by construction, anchor forward pass SKIPPED")
    else:
        stage("corpus %s loaded: %d rows; anchor forward pass over all of them..."
              % (mine.corpus.name, len(corpus)))
        lp_reg = T.anchor_log_probs(anchor, corpus, feed, rows, args.batch_size, args.device)
        stage("anchor log-probs done")

    rng = np.random.default_rng(mine.seed)
    games = np.unique(corpus.game[rows])
    # *** PARTS ARE DEAL-DISJOINT. *** With --deal-repeat a deal's twins share its outcome
    # structure; split across parts, they make real-outcome gradients agree for a reason that does
    # not carry to new deals, and the shuffle destroys it -- fake signal that game-disjoint parts
    # would report as real.
    did = T.deal_ids(corpus)
    deals = np.unique([did[int(g)] for g in games])
    part_of_deal = dict(zip(rng.permutation(deals).tolist(),
                            np.arange(len(deals)) % mine.parts))
    parts_g = [np.array([g for g in games if part_of_deal[did[int(g)]] == k]) for k in range(mine.parts)]
    if len(deals) < len(games):
        print("deal-disjoint parts: %d games on %d deals" % (len(games), len(deals)), flush=True)
    parts = [np.flatnonzero(np.isin(corpus.game, pg)) for pg in parts_g]
    print("corpus %s: %d games, %d rows -> %d parts of ~%d games / ~%d rows; baseline %s, gate %s, "
          "eta %g, anchor %s" % (mine.corpus.name, len(games), len(corpus), mine.parts,
                                 len(games) // mine.parts, len(corpus) // mine.parts, mine.baseline,
                                 args.gate, args.eta, mine.anchor or "= init"), flush=True)

    real_res = corpus.result.copy()
    strata = None
    if mine.null == "pairing":
        strata = deck_pairing(corpus, mine.corpus)
        labs, cnt = np.unique(strata, return_counts=True)
        print("null: outcomes permuted WITHIN ordered deck pairing -- %d pairings, %d-%d games each, "
              "%d games unidentified" % ((labs >= 0).sum(), cnt[labs >= 0].min(), cnt[labs >= 0].max(),
                                         int((strata < 0).sum())), flush=True)

    # The shuffled-reward null permutes OUTCOMES only, and the forward half of compute_targets is a
    # function of the STATES -- so it is computed once here and reused by every shuffle instead of
    # two full passes over every row per shuffle. See compute_targets' fwd_cache.
    by_split: dict = {}
    fwd_cache: dict = {}
    box = {}              # the first target pass's pi(pass) per corpus row
    split = {}            # name -> corpus-row mask, built from the first target pass's pi(pass)

    def gate_census(corr):
        """Per category: legal logits given a nonzero force, and the share the gate blocked (REAL outcomes)."""
        forced = np.zeros(len(corpus), dtype=np.int64)
        blocked = np.zeros(len(corpus), dtype=np.int64)
        exact_ids = T.exact_type_ids(corpus, getattr(args, "exact_types", None))
        with torch.no_grad():
            for b, _ in T._width_budget_batches(corpus, np.sort(rows), args.batch_size):
                d = b.to_torch(torch, args.device)
                logits, _ = T.heads(net, feed, d)
                ex_np = np.isin(corpus.decision_type[b.row], exact_ids) if exact_ids else np.zeros(len(b.row), bool)
                stt = {}
                T.policy_loss(logits, d, b.row, corpus, corr, lp_reg, args, stats=stt,
                              exact_rows=torch.as_tensor(ex_np, device=args.device))
                nr = b.row[~ex_np]
                forced[nr] += stt["rows_forced"].cpu().numpy()
                blocked[nr] += stt["rows_blocked"].cpu().numpy()
        for name, m in split.items():
            f, bl = forced[m].sum(), blocked[m].sum()
            print("gate on %-13s rows %8d   forced logits %9d   blocked %.4f   pi(pass) mean %s"
                  % (name, int(m.sum()), int(f), bl / max(f, 1),
                     "%.3f" % float(np.nanmean(box["pp"][m])) if np.isfinite(box["pp"][m]).any() else "  -  "), flush=True)

    def grads_for(result, label):
        corpus.result = result
        stage("%s: v-trace targets (lam %g)%s..."
              % (label, args.lam, "" if not fwd_cache.get("filled") else ", forward half cached"))
        corr, _, st = T.compute_targets(net, target, corpus, feed, rows, lp_reg, args,
                                        fwd_cache=fwd_cache)
        # The target pass iterates unbucketed, so its widest batches set the allocator's high-water mark; release it
        # before the gradient parts, whose bucketed batches need far less.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if mine.split_pass and not split:
            _pp = np.full(len(corpus), np.nan)
            _pp[rows] = fwd_cache["p_pass"]
            box["pp"] = _pp
            inr = np.zeros(len(corpus), dtype=bool)
            inr[rows] = True
            cp = inr & (_pp >= mine.split_pass)
            split.update({"confident-pass": cp, "other-pass": inr & np.isfinite(_pp) & ~cp,
                          "no-pass": inr & ~np.isfinite(_pp)})
            gate_census(corr)
        gs = []
        for k, p in enumerate(parts):
            gs.append(part_gradient(net, corpus, feed, p, corr, lp_reg, args, params))
            stage("%s: part %d/%d gradient done (%d rows)" % (label, k + 1, len(parts), len(p)))
        if mine.split_pass:
            for name, m in (("confident-pass", split["confident-pass"]),
                            ("rest", split["other-pass"] | split["no-pass"])):
                sub = []
                for k, p in enumerate(parts):
                    q = p[m[p]]
                    sub.append(part_gradient(net, corpus, feed, q, corr, lp_reg, args, params) * (len(q) / len(p)))
                by_split.setdefault(name, {})[label] = sub
            stage("%s: split gradients done" % label)
        return gs, st

    g_real, st = grads_for(real_res, "REAL")
    print("is_ratio mean/p99/max %.4f / %.4f / %.4f (must be ~1: --init played this corpus)"
          % (st["ratio_mean"], st["ratio_p99"], st["ratio_max"]), flush=True)
    c_real = cosines(g_real)
    c_null, n_null = [], []
    for s in range(mine.shuffles):
        g_s, _ = grads_for(shuffled_results(corpus, np.random.default_rng(1000 + s), strata),
                           "NULL %d/%d" % (s + 1, mine.shuffles))
        c_null += cosines(g_s)
        n_null += [float(g.norm()) for g in g_s]
    corpus.result = real_res
    for name, d_ in by_split.items():
        cr = cosines(d_["REAL"])
        cn = [c for k_, v_ in d_.items() if k_ != "REAL" for c in cosines(v_)]
        print("SPLIT %-14s cos real %+.4f (se %.4f)   cos null %+.4f (se %.4f)   S %+.4f   B %.3f   |g| %.3e"
              % (name, np.mean(cr), np.std(cr) / np.sqrt(len(cr)), np.mean(cn), np.std(cn) / np.sqrt(len(cn)),
                 np.mean(cr) - np.mean(cn), max(0.0, float(np.mean(cn))),
                 float(np.mean([float(g.norm()) for g in d_["REAL"]]))), flush=True)

    r, rse = float(np.mean(c_real)), float(np.std(c_real) / np.sqrt(len(c_real)))
    z, zse = float(np.mean(c_null)), float(np.std(c_null) / np.sqrt(len(c_null)))
    S, B = r - z, max(0.0, z)
    print("\n|g| per part: real %s   shuffled %s"
          % (" ".join("%.3e" % float(g.norm()) for g in g_real),
             " ".join("%.3e" % v for v in n_null)))
    print("pairwise cosine, REAL outcomes     : %+.4f (se %.4f, %d pairs)" % (r, rse, len(c_real)))
    print("pairwise cosine, SHUFFLED outcomes : %+.4f (se %.4f, %d pairs)" % (z, zse, len(c_null)))
    print("difference (reward signal share of ONE part's |g|^2): %+.4f (se ~%.4f)"
          % (S, float(np.hypot(rse, zse))))
    part_games = len(games) / mine.parts
    part_rows = len(corpus) / mine.parts
    out = {"corpus": str(mine.corpus), "games": int(len(games)), "rows": int(len(corpus)),
           "parts": mine.parts, "baseline": mine.baseline, "gate": args.gate, "eta": args.eta,
           "cos_real": r, "cos_real_se": rse, "cos_null": z, "cos_null_se": zse,
           "signal_share": {}}
    if S <= 0:
        print("\nNO DETECTABLE REWARD SIGNAL at this size: real agreement does not exceed the "
              "shuffled null. The per-step update is noise; more games per step is the lever.")
    print("\nimplied REWARD-SIGNAL share of the gradient's squared norm:")
    for label, m in (("1 trainer step (%d rows)" % args.batch_size, args.batch_size / part_rows),
                     ("one part (%d games)" % part_games, 1.0),
                     ("1x corpus (%d games)" % len(games), float(mine.parts)),
                     ("2x corpus (%d games)" % (2 * len(games)), 2.0 * mine.parts),
                     ("4x corpus (%d games)" % (4 * len(games)), 4.0 * mine.parts)):
        v = signal_share(S, B, m)
        out["signal_share"][label] = v
        print("  %-30s %.3f" % (label, v))
    print("  (reward-independent consistent share B = %.3f: what the baseline/KL/gate push the same "
          "way whatever the outcomes were)" % B)
    if mine.json:
        mine.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
