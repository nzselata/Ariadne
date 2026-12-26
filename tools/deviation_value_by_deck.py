"""What did each kind of rollout deviation do, by the deviating seat's deck? The trainer's own horizon label (the
judge's value H turns after the deviation, replay minus base, from the deviating seat's side), split by deck and by
whether the deviation was an end-step curriculum cast (-Daz.rolleot) or an ordinary policy alternative.

    python tools/deviation_value_by_deck.py c_<run>_gNNN --label-net checkpoints/frf2/judge_v2_p.pt [--horizon 6]

A deviation below the ordinary deviations' probability floor (--roll-minp 0.02) was scheduled by a curriculum: at a
spell decision the end-step curriculum (in the opponent's end step) or the X-ability curriculum (elsewhere), at a target decision the target curriculum (--roll-force target:W). Reads a KEPT rollout
corpus; it changes nothing.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus")
    ap.add_argument("--label-net", type=Path, required=True)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--matrix", default="data/az/card_matrix.bin")
    ap.add_argument("--device", default="cpu", help="cpu (default: leaves the GPU to a live run) or cuda")
    ap.add_argument("--by-card", action="store_true", help="the curricula's deviations by card, over every deck")
    ap.add_argument("--deck", default="", help="only this deck's deviations (e.g. d2301), broken down by card too")
    ap.add_argument("--by-format", action="store_true",
                    help="key the deviations by the deviating deck's FORMAT (its constructed directory) instead of the "
                         "deck, and break each format down by decision type: a multi-format corpus's deck ids repeat")
    ap.add_argument("--split-type", default="",
                    help="one decision type (e.g. confirm_pay) broken down by turn band, by the card on its candidates and "
                         "by direction (the deviation took the pass/decline candidate, or left it)")
    a = ap.parse_args()

    import torch
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools import train_rnad as T
    from tools import train_rollout as TR

    cdir = ROOT / "data" / "az" / a.corpus
    dev = torch.device(a.device)
    corpus = RnadCorpus(cdir)
    feed = NetFeed(torch, dev, corpus, a.matrix)
    ck = torch.load(a.label_net, map_location=dev, weights_only=False)
    net = T.build_net(corpus, feed, dev, ck["trunk_depth"], ck["hidden_dim"])
    net.load_state_dict(ck["model_state_dict"])
    T.round_big_bf16_(net)
    net.eval()
    # *** ONLY THE ROWS THE LABEL READS ARE VALUED. *** A label reads one value per (game, seat): the seat's first
    # decision at the horizon turn, or its last if the game ended first. The trainer's own label code is run once with
    # a recorder in place of the values to learn which rows those are, the judge values just them, and the code runs
    # again on those values -- the trainer's label exactly, at a few rows per deviation instead of the whole corpus.
    seen = set()

    class _Rec:
        def __init__(self, v):
            self.v = v

        def __getitem__(self, i):
            seen.add(int(i))
            return self.v[i]

        def __len__(self):
            return len(self.v)

    base_value_at = TR._ValueAt

    class _Probe(base_value_at):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.v = _Rec(self.v)

    TR._ValueAt = _Probe
    try:
        TR.load_deviations(corpus, cdir / "rollouts.tsv", horizon=a.horizon,
                           values=np.zeros(len(corpus.game)), tail_v=True)
    finally:
        TR._ValueAt = base_value_at
    need = np.array(sorted(seen), dtype=np.int64)
    print("valuing the %d rows the labels read (of %d) with %s ..." % (len(need), len(corpus.game), a.label_net.name),
          flush=True)
    vals = np.zeros(len(corpus.game), dtype=np.float64)
    vals[need] = TR._succ_values(net, corpus, feed, need, dev)
    D = TR.load_deviations(corpus, cdir / "rollouts.tsv", horizon=a.horizon, values=vals, tail_v=True)
    rows, adv = D["rows"], D["adv"]

    # the deviation's identity: (corpus game, decision index) -> (deal, deviating seat, the alternative's probability)
    info = {}
    base_of = {}
    with (cdir / "rollouts.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] != "0" and r["diverged"] == "0":
                info[(int(r["game"]), int(r["dev_t"]))] = (r["deal"], int(r["dev_seat"]), float(r["p_alt"]), r["type"],
                                                           r["role"])
                base_of[(int(r["game"]), int(r["dev_t"]))] = int(r["base_game"])
    decks = {}
    formats = {}
    with (cdir / "games.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["label"].endswith("-0"):
                decks[r["label"].split("-")[1]] = [p.split("/")[-1][:-4] for p in r["decks"].split(";")]
                formats[r["label"].split("-")[1]] = [p.split("/")[-3] if p.count("/") >= 2 else "?"
                                                     for p in r["decks"].split(";")]
    # the card each deviation played: the alternative's primary card, from the deviation row's candidates
    cp = np.load(cdir / "cand_primary.npy", mmap_mode="r")
    coff = np.concatenate([[0], np.cumsum(np.asarray(np.load(cdir / "n_cand.npy"), dtype=np.int64))])
    names = {}
    for line in (cdir / "card_table.txt").open(encoding="utf8"):
        if not line.startswith("#"):
            parts = line.rstrip("\n").split("\t")
            names[int(parts[0])] = parts[-1] if len(parts) > 2 and parts[-1] else "?"
    # *** AN END-STEP DEVIATION IS IDENTIFIED BY THE CURRICULUM'S OWN CONDITION *** -- a spell decision in the OPPONENT's
    # end step where the base game passed -- read from the row's phase scalars, never from the alternative's probability
    # (an end-step cast can be above the ordinary floor, and the target curriculum is below it too).
    sc = corpus.fmt["scalars"]
    sc = sc if isinstance(sc, list) else __import__("ast").literal_eval(sc)
    i_mine, i_ph = sc.index("is_my_turn"), sc.index("phase_id")
    end_ph = 12 / 13.0                       # StateEncoder.PHASE_NAMES: END_OF_TURN of 14 slots
    their_end = np.zeros(len(rows), dtype=bool)
    order = np.argsort(rows)
    srt = np.asarray(rows)[order]
    k = 0
    for bt in corpus.iter_batches(srt, 1024, shuffle=False):
        s_ = bt.to_torch(torch, "cpu")["scalars"].numpy()
        for j in range(s_.shape[0]):
            their_end[order[k]] = s_[j, i_mine] < 0.5 and abs(s_[j, i_ph] - end_ph) < 1e-3
            k += 1
    # --split-type: the decline candidate is the one carrying the is_pass candidate feature (index 0 of cand_feat)
    fi = np.load(cdir / "cand_feat_idx.npy", mmap_mode="r")
    foff = np.concatenate([[0], np.cumsum(np.asarray(np.load(cdir / "cand_feat_nnz.npy"), dtype=np.int64))])
    i_pass = list(corpus.fmt["cand_feat"]).index("is_pass")

    def is_pass(c):
        return i_pass in set(np.asarray(fi[foff[c]:foff[c + 1]]).tolist())

    # --split-type also asks whether the BASE game's seat cast a spell later in the turn of the decision: a payment whose
    # mana went unused costs its life for nothing, so the two cases are the labels' context, kept apart
    g_all = np.asarray(corpus.game)
    di_all = np.asarray(corpus.decision_index)
    dt_all = np.asarray(np.load(cdir / "decision_type.npy", mmap_mode="r"))
    seat_all = np.asarray(np.load(cdir / "seat.npy", mmap_mode="r"))
    ch_all = np.asarray(np.load(cdir / "chosen.npy", mmap_mode="r"))
    i_spell = list(corpus.fmt["decision_types"]).index("spell")
    first_row = {}
    for idx in np.argsort(g_all, kind="stable")[::-1]:
        first_row[int(g_all[idx])] = int(idx)

    def base_cast_after(bg, t):
        k = first_row.get(bg)
        if k is None:
            return None
        while k < len(g_all) and g_all[k] == bg and di_all[k] != t:
            k += 1
        if k >= len(g_all) or g_all[k] != bg:
            return None
        s0, tu = seat_all[k], corpus.turn[k]
        k += 1
        while k < len(g_all) and g_all[k] == bg and corpus.turn[k] == tu:
            if seat_all[k] == s0 and dt_all[k] == i_spell and not is_pass(coff[k] + int(ch_all[k])):
                return True
            k += 1
        return False

    split = defaultdict(list)
    by_card = defaultdict(list)
    agg = defaultdict(list)
    by_type = defaultdict(list)
    for i, r in enumerate(rows):
        key = (int(corpus.game[r]), int(corpus.decision_index[r]))
        if key not in info:
            continue
        deal, seat, p_alt, dtype, role = info[key]
        deck = (formats if a.by_format else decks).get(deal, ["?", "?"])[seat]
        if a.deck and deck != a.deck:
            continue
        # below the ordinary floor only a curriculum schedules a deviation: a SPELL decision's is the end-step curriculum,
        # a TARGET decision's the target curriculum (rnad_loop --roll-force target:W)
        passed = int(D["greedy"][i]) >= 0 and names.get(int(cp[coff[r] + int(D["greedy"][i])]), "?") in ("", "?")
        kind = ("end-step cast" if dtype == "spell" and their_end[i] and passed
                else "X-ability" if dtype == "spell" and p_alt < 0.02
                else "target (forced)" if dtype == "target" and p_alt < 0.02 else "ordinary")
        agg[(deck, kind)].append(float(adv[i]))
        by_type[(deck, dtype)].append(float(adv[i]))
        if a.split_type and dtype == a.split_type:
            t = int(corpus.turn[r])
            band = "t1-2" if t <= 2 else "t3-4" if t <= 4 else "t5-8" if t <= 8 else "t9+"
            cards = sorted({names.get(int(cp[c]), "?") for c in range(coff[r], coff[r + 1])} - {"", "?"})
            took = "took decline" if is_pass(coff[r] + int(D["alt"][i])) else "left decline"
            bc = base_cast_after(base_of.get(key, -1), int(corpus.decision_index[r]))
            ctx = band + (" base cast" if bc else " base no cast" if bc is False else " base ?")
            # every cell also pooled over all decks ("ALL"): a rare decision (a tribute) is thin in any one deck
            for dk in (deck, "ALL"):
                for key in ((dk, band, took), (dk, ctx, took), (dk, "card:" + ("/".join(cards) or "?"), took)):
                    split[key].append(float(adv[i]))
        if a.deck or (a.by_card and kind != "ordinary"):
            j = coff[r] + int(D["alt"][i])
            by_card[(kind, names.get(int(cp[j]), "?") if j < coff[r + 1] else "?")].append(float(adv[i]))
    print("\nlabel = judge value %d turns after the deviation, replay minus base, deviating seat's side" % a.horizon)
    print("%-8s %-14s %6s %8s %8s %8s %8s" % ("deck", "deviation", "n", "mean", "se", ">+0.1", "<-0.1"))
    for (deck, kind) in sorted(agg, key=lambda k: (k[0], k[1])):
        v = np.array(agg[(deck, kind)])
        print("%-8s %-14s %6d %+8.3f %8.3f %7.0f%% %7.0f%%" % (deck, kind, len(v), v.mean(),
              v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, 100 * (v > 0.1).mean(), 100 * (v < -0.1).mean()))
    if a.by_format:
        # the size of the signal, not only its mean: a format whose deviations are mostly near zero teaches little
        print("\nby format and decision type: n, mean, se, mean |adv|, share beyond +-0.1")
        print("%-14s %-16s %6s %8s %8s %8s %8s %8s" % ("format", "decision", "n", "mean", "se", "mean|a|", ">+0.1",
                                                        "<-0.1"))
        for (fm, dt) in sorted(by_type, key=lambda k: (k[0], -len(by_type[k]))):
            v = np.array(by_type[(fm, dt)])
            print("%-14s %-16s %6d %+8.3f %8.3f %8.3f %7.0f%% %7.0f%%" % (fm, dt, len(v), v.mean(),
                  v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, np.abs(v).mean(), 100 * (v > 0.1).mean(),
                  100 * (v < -0.1).mean()))
    if split:
        print("\n%s deviations by turn band and by card, and by direction (label > 0: the deviation was better)"
              % a.split_type)
        print("%-14s %-32s %-13s %6s %8s %7s %7s %7s" % ("deck/format", "turn or card", "direction", "n", "mean", "se",
                                                        ">+0.1", "<-0.1"))
        for k in sorted(split, key=lambda k: (k[0], k[1].startswith("card:"), k[1], k[2])):
            v = np.array(split[k])
            if len(v) < 5:
                continue
            print("%-14s %-32s %-13s %6d %+8.3f %7.3f %6.0f%% %6.0f%%" % (k[0], k[1][:32], k[2], len(v), v.mean(),
                  v.std(ddof=1) / np.sqrt(len(v)), 100 * (v > 0.1).mean(), 100 * (v < -0.1).mean()))
    if by_card:
        print("\n%s, by the card the deviation played" % (a.deck or "every deck's curriculum deviations"))
        print("%-14s %-28s %5s %8s %7s %7s %7s %7s" % ("deviation", "card", "n", "mean", "se", ">0", ">+0.1", "<-0.1"))
        for (kind, nm) in sorted(by_card, key=lambda k: (k[0], -len(by_card[k]))):
            v = np.array(by_card[(kind, nm)])
            print("%-14s %-28s %5d %+8.3f %7.3f %6.0f%% %6.0f%% %6.0f%%" % (kind, nm[:28], len(v), v.mean(),
                  v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan"), 100 * (v > 0).mean(),
                  100 * (v > 0.1).mean(), 100 * (v < -0.1).mean()))
    allv = {k: np.concatenate([np.array(agg[x]) for x in agg if x[1] == k] or [np.zeros(0)])
            for k in ("named card", "end-step cast", "X-ability", "target (forced)", "ordinary")}
    for k, v in allv.items():
        if len(v) < 2:
            continue
        print("ALL %-14s n %d mean %+.3f se %.3f" % (k, len(v), v.mean(), v.std(ddof=1) / np.sqrt(len(v))))


if __name__ == "__main__":
    main()
