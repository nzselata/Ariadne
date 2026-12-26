"""Which decisions did training actually CHANGE? Greedy-pick flip rate of each net vs a reference net, by decision type.

Greedy play (every eval) only changes where the argmax changes, so this is the number that predicts an
eval move -- KL and logit gaps do not. Scored on a sample of ordinary states: the base games of a
rollout corpus (`rollouts.tsv` role 0) or, for any other corpus, all its rows.

It is how collateral drift shows up: decision types with ZERO training rows (mulligans, discards)
can still flip off the reference, which train_rollout --keep-kl/--keep-types exists to prevent.

--by-sharpness also says WHERE the policy moved: rows are grouped by the reference net's top-option
probability, and each group reports its flip rate, the change in the probability of the reference's top
option, KL(ref || net) and the change in normalised entropy. That separates sharpening the near-ties from
softening the near-certain decisions, which an average entropy cannot.

    python tools/greedy_flips.py c_arm_clone_roll3_g010 checkpoints/clone/forge_clone_v1_vh.pt \
        checkpoints/arm_clone_roll3/gen005.pt checkpoints/arm_clone_roll3/gen010.pt
    python tools/greedy_flips.py c_ppo46_g000 checkpoints/ppo46/gen000_init.pt checkpoints/ppo46/gen004.pt \
        --matrix data/az/ppo46_stack/card_matrix.bin --skip-rule --by-sharpness
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.layout import LAYOUT_HASH       # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus   # noqa: E402
from mtg_az.rnad_feed import NetFeed        # noqa: E402
from tools import train_rnad as T           # noqa: E402

# Groups of the reference net's top-option probability. The last two separate "almost certain" from "certain", where
# a sampled actor almost never tries anything else and so an outcome-trained update has almost nothing to say.
SHARP_EDGES = (0.0, 0.5, 0.9, 0.98, 0.999, 1.0 + 1e-9)


OPTION_KINDS = ("is_pass", "is_land_drop", "is_spell", "is_activated_ability", "is_mana_ability", "is_trigger")


def tabulate_flips(cdir, corpus, rows, ref, cur, flip, top: int = 25) -> None:
    """Every flipped row, counted by whose turn and phase it is and by the KIND of the reference's pick and the net's
    (pass / spell / land_drop / activated_ability ...), from the corpus's own columns: where the two nets disagree, and
    which way. Each cell also gives its share of all scored rows in that turn-and-phase."""
    ld = lambda c: np.load(cdir / (c + ".npy"), mmap_mode="r")
    ncand = np.asarray(ld("n_cand")).astype(np.int64)
    cstart = np.concatenate([[0], np.cumsum(ncand)[:-1]])
    fnnz = np.asarray(ld("cand_feat_nnz")).astype(np.int64)
    fstart = np.concatenate([[0], np.cumsum(fnnz)[:-1]])
    fidx, fval = ld("cand_feat_idx"), ld("cand_feat_val")
    snnz = np.asarray(ld("scalars_nnz")).astype(np.int64)
    sstart = np.concatenate([[0], np.cumsum(snnz)[:-1]])
    sidx, sval = ld("scalars_idx"), ld("scalars_val")
    cfeat, scal = corpus.fmt["cand_feat"], corpus.fmt["scalars"]
    kind_col = {cfeat.index(k): k[3:] for k in OPTION_KINDS if k in cfeat}

    def kind(r, j):
        c = cstart[r] + j
        f0 = fstart[c]
        ks = [kind_col[int(k)] for k, v in zip(fidx[f0:f0 + fnnz[c]], fval[f0:f0 + fnnz[c]]) if v != 0 and int(k) in kind_col]
        return "/".join(ks) or "-"

    def where(r):
        s0 = sstart[r]
        on = {scal[int(k)] for k, v in zip(sidx[s0:s0 + snnz[r]], sval[s0:s0 + snnz[r]]) if v > 0.5}
        phase = ",".join(sorted(x[9:] for x in on if x.startswith("phase_is_"))) or "?"
        return ("my " if "is_my_turn" in on else "their ") + phase

    prim, sec = ld("cand_primary"), ld("cand_secondary")
    card = {}
    for ln in (cdir / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if ln and not ln.startswith("#"):
            f = ln.split("\t")
            card[int(f[0])] = f[-1]

    def what(r, j):
        c = cstart[r] + j
        p_, s_ = card.get(int(prim[c]), "-"), card.get(int(sec[c]), "")
        return (p_ or "-") + ((" -> " + s_) if s_ and s_ != "-" else "")

    from collections import Counter, defaultdict
    cells, at = Counter(), Counter()
    named = defaultdict(Counter)
    ref_top, cur_top = ref.argmax(-1), cur.argmax(-1)
    for i, r in enumerate(rows):
        w = where(int(r))
        at[w] += 1
        if flip[i]:
            key = (w, kind(int(r), int(ref_top[i])), kind(int(r), int(cur_top[i])))
            cells[key] += 1
            named[key][(what(int(r), int(ref_top[i])), what(int(r), int(cur_top[i])))] += 1
    print("  FLIPS BY TURN, PHASE AND PICK KIND (reference -> net): %d flipped rows" % int(flip.sum()), flush=True)
    for (w, a, b), k in cells.most_common(top):
        print("    %-34s %-20s -> %-20s %6d  (%.1f%% of that phase's rows)" % (w, a, b, k, 100.0 * k / at[w]),
              flush=True)
    for key, k in cells.most_common(top):
        if not any(x.startswith(("activated", "spell")) for x in key[1:]):
            continue
        print("  %s  %s -> %s  (%d rows): the picks, by card" % (key + (k,)), flush=True)
        for (x, y), m in named[key].most_common(8):
            print("      %4d  %-40s -> %s" % (m, x[:40], y[:60]), flush=True)


def print_examples(cdir, corpus, rows, ref, cur, flip, ref_ptop, names, n, band, where_filter="") -> None:
    """Flipped rows from one band of the reference's top-option probability, each option named; with `where_filter`,
    only rows whose "my/their PHASE" contains it (e.g. "their COMBAT_DECLARE_ATTACKERS").

    Read from the corpus's own columns (the candidate's source card is a LOCAL id of its card_table.txt), so what is
    printed is what the encoder was given, not a re-derivation of the game."""
    lo, hi = (float(x) for x in band.split(","))
    pick = np.flatnonzero(flip & (ref_ptop >= lo) & (ref_ptop < hi))
    ld = lambda c: np.load(cdir / (c + ".npy"), mmap_mode="r")
    if where_filter:
        snnz0 = np.asarray(ld("scalars_nnz")).astype(np.int64)
        sstart0 = np.concatenate([[0], np.cumsum(snnz0)[:-1]])
        sidx0, sval0, scal0 = ld("scalars_idx"), ld("scalars_val"), corpus.fmt["scalars"]

        def where(r):
            on = {scal0[int(k)] for k, v in zip(sidx0[sstart0[r]:sstart0[r] + snnz0[r]],
                                                sval0[sstart0[r]:sstart0[r] + snnz0[r]]) if v > 0.5}
            return ("my " if "is_my_turn" in on else "their ") + (
                ",".join(sorted(x[9:] for x in on if x.startswith("phase_is_"))) or "?")

        pick = np.asarray([i for i in pick if where_filter in where(int(rows[i]))], dtype=np.int64)
    print("  EXAMPLES: %d flipped rows with ref top p in [%g, %g)%s" % (len(pick), lo, hi,
                                                                       " at " + where_filter if where_filter else ""),
          flush=True)
    if not len(pick):
        return
    pick = np.sort(np.random.default_rng(1).choice(pick, min(n, len(pick)), replace=False))
    ncand = np.asarray(ld("n_cand")).astype(np.int64)
    cstart = np.concatenate([[0], np.cumsum(ncand)[:-1]])
    prim, sec = ld("cand_primary"), ld("cand_secondary")
    fnnz = np.asarray(ld("cand_feat_nnz")).astype(np.int64)
    fstart = np.concatenate([[0], np.cumsum(fnnz)[:-1]])
    fidx, fval = ld("cand_feat_idx"), ld("cand_feat_val")
    snnz = np.asarray(ld("scalars_nnz")).astype(np.int64)
    sstart = np.concatenate([[0], np.cumsum(snnz)[:-1]])
    sidx, sval = ld("scalars_idx"), ld("scalars_val")
    cfeat, scal = corpus.fmt["cand_feat"], corpus.fmt["scalars"]
    kind_col = {cfeat.index(k): k[3:] for k in OPTION_KINDS if k in cfeat}
    card = {}
    for ln in (cdir / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if ln and not ln.startswith("#"):
            f = ln.split("\t")
            card[int(f[0])] = f[-1]
    for i in pick:
        r = int(rows[i])
        s0 = sstart[r]
        on = {scal[int(k)] for k, v in zip(sidx[s0:s0 + snnz[r]], sval[s0:s0 + snnz[r]]) if v > 0.5}
        phase = ",".join(sorted(x[9:] for x in on if x.startswith("phase_is_"))) or "?"
        mine = "my turn" if "is_my_turn" in on else "their turn"
        dt = int(corpus.decision_type[r])
        print("  row %d  game %d turn %d %s %s  type %s" % (r, int(corpus.game[r]), int(corpus.turn[r]), mine, phase,
                                                             names[dt] if dt < len(names) else dt), flush=True)
        order = np.argsort(-np.exp(ref[i]))
        for j in order[:min(len(order), int(ncand[r]), 6)]:
            c = cstart[r] + j
            f0 = fstart[c]
            kinds = [kind_col[int(k)] for k, v in zip(fidx[f0:f0 + fnnz[c]], fval[f0:f0 + fnnz[c]])
                     if v != 0 and int(k) in kind_col]
            p_, s_ = card.get(int(prim[c]), "-"), card.get(int(sec[c]), "")
            print("      ref %.3f -> %.3f  %-18s %s%s" % (np.exp(ref[i, j]), np.exp(cur[i, j]), "/".join(kinds) or "-",
                                                         p_, (" -> " + s_) if s_ and s_ != "-" else ""), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", help="corpus directory name under data/az")
    ap.add_argument("nets", nargs="+", help="the reference checkpoint, then the checkpoints compared with it")
    ap.add_argument("--matrix", type=Path, default=None,
                    help="the card matrix the nets read (default: the trainer's). A net read through another matrix "
                         "sees inputs it never trained on and moves plausibly and wrongly")
    ap.add_argument("--net-matrices", default="",
                    help="comma list, one card matrix per net in --nets order (empty entry = --matrix): nets trained on "
                         "different matrices over the SAME card index (ids mean the same cards) each read their own")
    ap.add_argument("--rows", type=int, default=60000, help="rows sampled (seed 0)")
    ap.add_argument("--skip-rule", action="store_true",
                    help="leave out rows a rule or the solver decided: the policy did not choose there")
    ap.add_argument("--by-sharpness", action="store_true",
                    help="also break each net's change down by the reference net's top-option probability")
    ap.add_argument("--device", default=None, help="default: the trainer's (cuda when available)")
    ap.add_argument("--overlap", action="store_true",
                    help="with two compared nets (e.g. one update trained on each half of a corpus): do they flip the "
                         "SAME rows to the SAME pick? Noise flips different rows in each half; signal flips the same ones")
    ap.add_argument("--examples", type=int, default=0,
                    help="print this many FLIPPED rows per compared net from --example-band: every option with its card, "
                         "kind and probability under the reference and the net")
    ap.add_argument("--flip-kinds", action="store_true",
                    help="count every flipped row by whose turn, the phase, and the kind of each net's pick "
                         "(pass / spell / land drop / ability): where two nets disagree, and which way")
    ap.add_argument("--example-where", default="",
                    help="only --examples whose \"my/their PHASE\" contains this, e.g. \"their COMBAT_DECLARE_ATTACKERS\"")
    ap.add_argument("--example-band", default="0.9,0.98",
                    help="lo,hi of the reference's top-option probability the --examples are drawn from")
    a = ap.parse_args()
    if len(a.nets) < 2:
        raise SystemExit("give a reference net and at least one net to compare with it")

    cdir = ROOT / "data" / "az" / a.corpus
    targs = T.build_parser().parse_args(["--corpus", "x", "--out", "y"] + (["--device", a.device] if a.device else []))
    print("device %s, matrix %s" % (targs.device, a.matrix or targs.matrix), flush=True)
    matrix = a.matrix or targs.matrix
    corpus = RnadCorpus(cdir, expect_layout_hash=LAYOUT_HASH)
    feed = NetFeed(torch, targs.device, corpus, matrix)
    per_net = [m.strip() for m in a.net_matrices.split(",")] if a.net_matrices else []
    if per_net and len(per_net) != len(a.nets):
        raise SystemExit("--net-matrices names %d matrices for %d nets" % (len(per_net), len(a.nets)))
    feeds = {}

    def feed_for(i):
        """The feed of net i: its own matrix when --net-matrices names one, else the shared one."""
        m = per_net[i] if per_net and per_net[i] else ""
        if not m:
            return feed
        if m not in feeds:
            feeds[m] = NetFeed(torch, targs.device, corpus, Path(m),
                               same_index_path=Path(m).with_name("card_index.txt"))
            print("net %d reads matrix %s" % (i, m), flush=True)
        return feeds[m]
    ok = corpus.n_cand >= 2
    if a.skip_rule:
        ok &= ~T.rule_rows(corpus, np.arange(len(corpus)))
    if (cdir / "rollouts.tsv").exists():
        with (cdir / "rollouts.tsv").open(newline="") as f:
            base_games = {int(r["game"]) for r in csv.DictReader(f, delimiter="\t") if r["role"] == "0"}
        ok &= np.isin(corpus.game, list(base_games))
    rows = np.flatnonzero(ok)
    rows = np.sort(np.random.default_rng(0).choice(rows, min(a.rows, len(rows)), replace=False))
    names = corpus.fmt.get("decision_types") or []
    dtype = corpus.decision_type[rows]

    # One padded (rows, widest) array per net, illegal slots at -inf: every comparison below is then a whole-array op.
    width = int(corpus.n_cand[rows].max())
    n_legal = corpus.n_cand[rows].astype(np.float64)

    # The PASS option's slot per row (cand_feat slot 0 is is_pass), -1 where the row offers none. Filled by the first
    # policy() call: the candidate set is the corpus's, the same for every net.
    pass_col = np.full(len(rows), -1, dtype=np.int64)

    def policy(path):
        """(rows, width) log-probabilities over each row's legal candidates, -inf past them, in `rows` order."""
        feed = feed_for(a.nets.index(path))
        net = T.build_net(corpus, feed, targs.device, targs.trunk_depth, targs.hidden_dim)
        net.load_state_dict(torch.load(ROOT / path, map_location=targs.device,
                                       weights_only=False)["model_state_dict"])
        net.eval()
        # float64, as the groups' edges compare probabilities: float32 moves a row sitting on an edge to the next group
        out = np.full((len(rows), width), -np.inf, dtype=np.float64)
        at = 0
        with torch.no_grad():
            for b in corpus.iter_batches(rows, 1024, shuffle=False):
                d = b.to_torch(torch, targs.device)
                lg, _ = T.heads(net, feed, d)
                mask = d["cand_mask"] > 0
                lp = torch.log_softmax(lg.float().masked_fill(~mask, float("-inf")), -1)
                out[at:at + len(b.row), :lp.shape[1]] = lp.cpu().numpy()
                is_pass = ((d["cand_feat"][..., 0] > 0.5) & mask).cpu().numpy()
                pass_col[at:at + len(b.row)] = np.where(is_pass.any(-1), is_pass.argmax(-1), -1)
                at += len(b.row)
        assert at == len(rows), "scored %d of %d rows" % (at, len(rows))
        return out

    def plogp(lp):
        """sum_a p log p per row, 0 at the -inf padding (0 * -inf is NaN, so it is selected out)."""
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(lp), np.exp(lp) * lp, 0.0).sum(-1)

    ref = policy(a.nets[0])
    ref_top = ref.argmax(-1)
    ref_ptop = np.exp(ref.max(-1)).astype(np.float64)
    ref_ent = -plogp(ref) / np.log(n_legal)
    pass_row = pass_col >= 0
    ref_top_is_pass = pass_row & (ref_top == pass_col)
    ref_ppass = np.where(pass_row, np.exp(np.take_along_axis(ref, np.maximum(pass_col, 0)[:, None], 1)[:, 0]), np.nan)
    print("%d rows (n_cand >= 2%s); reference %s" % (len(rows), ", policy's own picks" if a.skip_rule else "",
                                                     a.nets[0]), flush=True)
    if a.by_sharpness:
        grp = np.digitize(ref_ptop, SHARP_EDGES[1:-1])
        print("reference sharpness groups (top-option probability): " + ", ".join(
            "%.3g-%.3g %.1f%%" % (SHARP_EDGES[g], min(1.0, SHARP_EDGES[g + 1]), 100 * (grp == g).mean())
            for g in range(len(SHARP_EDGES) - 1)), flush=True)
    tops, dps = [], []
    for p in a.nets[1:]:
        cur = policy(p)
        top = cur.argmax(-1)
        tops.append(top)
        dps.append(np.exp(np.take_along_axis(cur, ref_top[:, None], 1)[:, 0]) - ref_ptop)
        flip = top != ref_top
        by = {names[int(t)] if int(t) < len(names) else str(t): round(float(flip[dtype == t].mean()), 4)
              for t in np.unique(dtype) if (dtype == t).sum() >= 200}
        print("%-45s greedy flips %.4f  by type %s" % (Path(p).name, flip.mean(), by), flush=True)
        if a.examples:
            print_examples(cdir, corpus, rows, ref, cur, flip, ref_ptop, names, a.examples, a.example_band, a.example_where)
        if a.flip_kinds:
            tabulate_flips(cdir, corpus, rows, ref, cur, flip)
        if not a.by_sharpness:
            continue
        # p(new) of the REFERENCE's top option, KL(ref || new) and the normalised-entropy change, per row
        dp = np.exp(np.take_along_axis(cur, ref_top[:, None], 1)[:, 0]).astype(np.float64) - ref_ptop
        legal = np.isfinite(ref)
        with np.errstate(invalid="ignore"):          # the padding's 0 * inf is computed, then selected out
            kl = np.where(legal, np.exp(ref) * (ref - np.where(legal, cur, 0.0)), 0.0).sum(-1)
        dent = -plogp(cur) / np.log(n_legal) - ref_ent
        # WHERE THE PROBABILITY WENT: the change in the PASS option's probability, on rows that offer a pass whose top
        # option is not the pass. A drift toward passivity shows here before any top option flips.
        dpass = np.where(pass_row & ~ref_top_is_pass,
                         np.exp(np.where(pass_col >= 0, np.take_along_axis(cur, np.maximum(pass_col, 0)[:, None], 1)[:, 0],
                                         -np.inf)) - ref_ppass, np.nan)
        for g in range(len(SHARP_EDGES) - 1):
            k = grp == g
            if not k.any():
                continue
            kp = k & np.isfinite(dpass)
            print("    ref top p %.3g-%.3g  rows %5.1f%%  flips %.4f  d p(ref top) %+.4f  KL %.5f (share %4.1f%%)  "
                  "d entropy %+.4f  d p(pass) %+.4f on %d rows whose top is not pass"
                  % (SHARP_EDGES[g], min(1.0, SHARP_EDGES[g + 1]), 100 * k.mean(), flip[k].mean(),
                     dp[k].mean(), kl[k].mean(), 100 * kl[k].sum() / max(kl.sum(), 1e-30),
                     dent[k].mean(), np.nanmean(dpass[kp]) if kp.any() else float("nan"), kp.sum()), flush=True)

    if a.overlap and len(tops) >= 2:
        fa, fb = tops[0] != ref_top, tops[1] != ref_top
        both = fa & fb
        same = both & (tops[0] == tops[1])
        n = len(ref_top)
        # If the two updates flipped rows independently at their own rates, this many rows would flip in both.
        chance = fa.sum() * fb.sum() / max(n, 1)
        print("OVERLAP %s vs %s: flips %d and %d of %d rows; both %d (independent flipping would give %.1f); "
              "both to the same pick %d; of A's flips, %.1f%% also flipped in B (%.1f%% to the same pick)"
              % (Path(a.nets[1]).name, Path(a.nets[2]).name, fa.sum(), fb.sum(), n, both.sum(), chance, same.sum(),
                 100 * both.sum() / max(fa.sum(), 1), 100 * same.sum() / max(fa.sum(), 1)), flush=True)
        # *** THE FLIP OVERLAP ALONE CANNOT SEPARATE SIGNAL FROM NOISE. *** A near-tie flips under ANY small push, so two
        # pure-noise updates still flip many of the same near-ties. The correlation of the two updates' change in the
        # reference's top-option probability, row by row, does: independent noise gives about zero whatever the
        # near-tie structure, and a shared direction gives a positive value.
        da, db = dps[0], dps[1]
        grp = np.digitize(ref_ptop, SHARP_EDGES[1:-1])

        def corr(k):
            x, y = da[k], db[k]
            return float(np.corrcoef(x, y)[0, 1]) if k.sum() > 2 and x.std() > 0 and y.std() > 0 else float("nan")

        moved = (np.abs(da) > 1e-3) & (np.abs(db) > 1e-3)
        print("DIRECTION: corr of d p(ref top) between the two, all rows %+.3f; same sign where both moved > 1e-3: "
              "%.1f%% of %d rows (noise: 50%%)" % (corr(np.ones(len(da), bool)),
                                                   100 * (np.sign(da[moved]) == np.sign(db[moved])).mean(),
                                                   moved.sum()), flush=True)
        for g in range(len(SHARP_EDGES) - 1):
            k = grp == g
            m = k & moved
            print("    ref top p %.3g-%.3g  rows %5d  corr %+.3f  same sign %.1f%% of %d" % (
                SHARP_EDGES[g], min(1.0, SHARP_EDGES[g + 1]), k.sum(), corr(k),
                100 * (np.sign(da[m]) == np.sign(db[m])).mean() if m.any() else float("nan"), m.sum()), flush=True)


if __name__ == "__main__":
    main()
