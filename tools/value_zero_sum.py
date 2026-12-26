"""Is the judge zero-sum? Its value of the SAME position from both seats should sum to about zero; how far does it not?

Builds on: tools/value_calibration_by_archetype.py's judge-on-corpus scoring (RnadCorpus, NetFeed, train_rnad.build_net,
train_value.value_of); nothing pairs the two seats' views of one position (searched: value_calibration_by_archetype,
value_separation, value_vs_truth, dual_path_recording_diff, check_seat_attribution).

Two seats facing one game: when one seat passes priority, the other decides next in the same step, and the public
game is unchanged. Such consecutive decision rows by different seats (same game, turn and phase) are taken as a pair
only if every PUBLIC fact agrees once the sides are swapped -- both life totals, both battlefields, the stack, both
graveyards, both exiles (card names per zone, as multisets), both hand SIZES -- so the two rows differ only in what each
seat cannot see (the other's hand, its estimate of the other's library). A perfect evaluator with equal information
gives V(A) + V(B) = 0; with hidden hands it is still zero on average over the hidden cards, so a sum that sits away
from zero, or moves with what is hidden, is a value the net gives one side of a position and not the other.

Reported: the sum's mean, spread and |sum| overall, by turn band and by how decided the position is (|V(A) - V(B)| / 2),
and against the difference in hand sizes. Each net reads the opponent zones it was trained on (--opp-view). Rows are
streamed to <out>.pairs.tsv as they are valued; the summary is read from it (--from-pairs reads it alone).

    .venv/Scripts/python.exe -m tools.value_zero_sum --corpus data/az/c_judgecol_k24 \\
        --init data/az/an46_draft/judge/judge_jc2.f70.pt --matrix data/az/an46d_universe/judge/card_matrix.bin \\
        --games 2000 --device cpu --out logs/zero_sum_jc2f70
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az import rnad_corpus                  # noqa: E402
from mtg_az.layout import LAYOUT_HASH           # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus       # noqa: E402
from mtg_az.rnad_feed import NetFeed            # noqa: E402
from tools.train_rnad import build_net          # noqa: E402
from tools.train_value import value_of          # noqa: E402

# the encoder's zones, each seat's view: 0 my hand, 1 my battlefield, 2 their battlefield, 3 stack, 4 my graveyard,
# 5 their graveyard, 6 my exile, 7 their exile. Seen from the other seat, zone z is zone SWAP[z] (hands are hidden).
SWAP = {1: 2, 2: 1, 3: 3, 4: 5, 5: 4, 6: 7, 7: 6}


def summarize(path: Path) -> None:
    d = np.genfromtxt(path, delimiter="\t", names=True, dtype=None, encoding="utf-8")
    va, vb, turn, ha, hb = d["v_a"], d["v_b"], d["turn"], d["hand_a"], d["hand_b"]
    s = va + vb
    print(f"\n{len(s)} same-position pairs from {path}")
    print(f"V(A) + V(B): mean {s.mean():+.4f}  sd {s.std():.4f}  mean |sum| {np.abs(s).mean():.4f}  "
          f"share |sum| > 0.2: {(np.abs(s) > 0.2).mean():.1%}")

    def table(title, keys):
        print(f"\n-- {title}")
        print(f"{'cell':<16} {'pairs':>7} {'mean sum':>9} {'se':>7} {'mean |sum|':>10}")
        for name, m in keys:
            if m.sum() < 30:
                continue
            v = s[m]
            print(f"{name:<16} {int(m.sum()):>7} {v.mean():>+9.4f} {v.std() / np.sqrt(len(v)):>7.4f} "
                  f"{np.abs(v).mean():>10.4f}")
    table("by turn", [(f"t{lo}-{hi}", (turn >= lo) & (turn <= hi)) for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 99))])
    dec = np.abs(va - vb) / 2
    table("by how decided (|V(A) - V(B)| / 2)", [(f"{lo:.1f}-{hi:.1f}", (dec >= lo) & (dec < hi))
                                                for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01))])
    # the seat holding MORE cards: does each seat over-value its own hidden hand (or the other's)?
    dh = ha - hb
    table("by hand sizes, A minus B", [(f"{k:+d}" if abs(k) < 3 else ("<=-3" if k < 0 else ">=+3"),
                                         (dh == k) if abs(k) < 3 else ((dh <= -3) if k < 0 else (dh >= 3)))
                                        for k in (-3, -2, -1, 0, 1, 2, 3)])
    # with more cards in A's hand, does A's own value rise as fast as B's view of the same position falls?
    if dh.std() > 0:
        ka = np.polyfit(dh, va, 1)[0]
        kb = np.polyfit(dh, -vb, 1)[0]
        print(f"\nper card of hand-size advantage: A's own value {ka:+.4f}, minus B's value of the same position "
              f"{kb:+.4f} (equal if the two seats price a hidden card alike)")


def creature_summary(path: Path) -> None:
    """--creature-probe: what ONE creature is worth to each seat (forge.azbridge.CreatureProbe's table). gain = the
    value the probing seat gains when the opponent's creature is gone; loss = what its controller loses; their sum is 0
    when the two seats agree on the creature."""
    import csv
    lines = open(path, encoding="utf-8").read().split("\n")
    # the header was written without its line end in the first collection: its first record follows on the same line,
    # so the header is cut at its own last column name
    last = "v_pol_them_gone"
    cut = lines[0].index(last) + len(last)
    head, first = lines[0][:cut], lines[0][cut:]
    recs = list(csv.DictReader([head] + ([first] if first.strip() else []) + [ln for ln in lines[1:] if ln.strip()],
                               delimiter="\t"))
    f = lambda k: np.array([float(r[k]) for r in recs])
    pw, tg, turn = f("power"), f("toughness"), f("turn").astype(int)
    nthem, nme = f("their_creatures").astype(int), f("my_creatures").astype(int)
    for net, me0, me1, th0, th1 in (("judge", "v_judge_me", "v_judge_me_gone", "v_judge_them", "v_judge_them_gone"),
                                   ("policy head", "v_pol_me", "v_pol_me_gone", "v_pol_them", "v_pol_them_gone")):
        gain = f(me1) - f(me0)
        loss = f(th0) - f(th1)
        print(f"\n{net}: {len(recs)} probed creatures; gain = what killing it is worth to us, loss = what losing it costs"
              f" its controller (equal when the seats agree)")
        print(f"{'cell':<22} {'n':>6} {'gain':>8} {'loss':>8} {'gain-loss':>10} {'se':>7}")

        def row(name, m):
            if m.sum() < 30:
                return
            d = (gain - loss)[m]
            print(f"{name:<22} {int(m.sum()):>6} {gain[m].mean():>+8.4f} {loss[m].mean():>+8.4f} {d.mean():>+10.4f} "
                  f"{d.std() / np.sqrt(len(d)):>7.4f}")
        row("all", np.ones(len(recs), bool))
        pt = pw + tg
        for lo, hi, nm in ((-99, 3, "P+T<=3"), (4, 5, "P+T 4-5"), (6, 7, "P+T 6-7"), (8, 99, "P+T 8+")):
            row(nm, (pt >= lo) & (pt <= hi))
        for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 99)):
            row(f"t{lo}-{hi}", (turn >= lo) & (turn <= hi))
        row("their only creature", nthem == 1)
        row("one of several", nthem > 1)
        row("we have no creature", nme == 0)
        row("t1-4, P+T<=3", (turn <= 4) & (pt <= 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--creature-probe", type=Path, default=None,
                    help="summarise a forge.azbridge.CreatureProbe table (-Daz.trace=creatureprobe) instead: what one creature "
                         "is worth to each seat")
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--init", type=Path, default=None, help="the value net (train_value's checkpoint)")
    ap.add_argument("--opp-view", choices=rnad_corpus.OPP_VIEWS, default="recorded", help="as the net was trained")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--games", type=int, default=2000, help="games sampled (--seed); 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cpu", help="cpu (default: leaves the GPU to a live run) or cuda")
    ap.add_argument("--out", type=Path, default=Path("logs/zero_sum"), help="prefix: <out>.pairs.tsv")
    ap.add_argument("--from-pairs", action="store_true", help="only summarise an existing <out>.pairs.tsv")
    a = ap.parse_args()
    if a.creature_probe is not None:
        return creature_summary(a.creature_probe)
    if a.corpus is None or a.init is None:
        raise SystemExit("--corpus and --init are required (or --creature-probe)")
    out_path = Path(str(a.out) + ".pairs.tsv")
    if a.from_pairs:
        return summarize(out_path)
    print("resolved: " + " ".join(f"{k}={v}" for k, v in sorted(vars(a).items())), flush=True)
    c = RnadCorpus(a.corpus, expect_layout_hash=LAYOUT_HASH, opp_view=a.opp_view)
    game = np.asarray(c.game).astype(np.int64)
    seat = np.asarray(c.seat).astype(np.int64)
    turn = np.asarray(c.turn).astype(np.int64)
    games = np.unique(game)
    if 0 < a.games < len(games):
        games = np.random.default_rng(a.seed).choice(games, a.games, replace=False)
    keep_g = np.isin(game, games)
    sc = list(c.fmt["scalars"])
    i_ml, i_ol, i_ph = sc.index("my_life"), sc.index("opp_life"), sc.index("phase_id")
    i_mh, i_oh = sc.index("my_hand_size"), sc.index("opp_hand_size")
    mc = int(c.fmt["max_cards"])
    znnz = np.asarray(np.load(c.dir / "zone_nnz.npy", mmap_mode="r"), dtype=np.int64)
    zend = np.cumsum(znnz)
    zslot = np.load(c.dir / "zone_slot.npy", mmap_mode="r")
    zcard = np.load(c.dir / "zone_card.npy", mmap_mode="r")
    snn = np.asarray(np.load(c.dir / "scalars_nnz.npy", mmap_mode="r"), dtype=np.int64)
    send = np.cumsum(snn)
    sidx = np.load(c.dir / "scalars_idx.npy", mmap_mode="r")
    sval = np.load(c.dir / "scalars_val.npy", mmap_mode="r")

    def scal(r):
        v = np.zeros(len(sc), np.float64)
        s0, e0 = send[r] - snn[r], send[r]
        v[np.asarray(sidx[s0:e0])] = np.asarray(sval[s0:e0])
        return v

    def zones(r):
        s0, e0 = zend[r] - znnz[r], zend[r]
        z = np.asarray(zslot[s0:e0]) // mc
        cd = np.asarray(zcard[s0:e0])
        return {k: tuple(sorted(cd[z == k].tolist())) for k in range(8)}

    # rows in corpus order are each game's decisions in order (the trainers rely on it); a pair is two consecutive
    # rows of one game, different seats, same turn and phase, whose public state is the same with the sides swapped
    rows = np.flatnonzero(keep_g)
    pairs = []
    for x, y in zip(rows[:-1], rows[1:]):
        if game[x] != game[y] or seat[x] == seat[y] or turn[x] != turn[y]:
            continue
        sa, sb = scal(x), scal(y)
        if (sa[i_ph] != sb[i_ph] or abs(sa[i_ml] - sb[i_ol]) > 1e-6 or abs(sa[i_ol] - sb[i_ml]) > 1e-6
                or abs(sa[i_mh] - sb[i_oh]) > 1e-6 or abs(sa[i_oh] - sb[i_mh]) > 1e-6):
            continue
        za, zb = zones(x), zones(y)
        if all(za[k] == zb[SWAP[k]] for k in SWAP):
            pairs.append((int(x), int(y), int(round(sa[i_mh] * 10)), int(round(sb[i_mh] * 10))))
    print(f"{len(games)} games, {len(rows)} rows: {len(pairs)} same-position pairs", flush=True)
    if not pairs:
        return
    ck = torch.load(a.init, map_location=a.device, weights_only=False)
    feed = NetFeed(torch, a.device, c, a.matrix)
    net = build_net(c, feed, a.device, ck["trunk_depth"], ck["hidden_dim"])
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    need = np.unique(np.array([p[0] for p in pairs] + [p[1] for p in pairs], dtype=np.int64))
    vals = {}
    pending = list(pairs)
    t0 = last = time.time()
    # each pair is written the moment both its rows are valued, so a stopped run leaves every finished pair on disk
    with open(out_path, "w", encoding="utf-8", newline="\n") as fo, torch.no_grad():
        fo.write("game\trow_a\trow_b\tturn\thand_a\thand_b\tv_a\tv_b\n")
        fo.flush()
        for b in c.iter_batches(need, a.batch_size, shuffle=False):
            v = value_of(net, feed, feed.value_batch(b)).float().cpu().numpy()
            for r, vv in zip(b.row, v):
                vals[int(r)] = float(vv)
            still = []
            for x, y, ha, hb in pending:
                if x in vals and y in vals:
                    fo.write(f"{game[x]}\t{x}\t{y}\t{turn[x]}\t{ha}\t{hb}\t{vals[x]:.5f}\t{vals[y]:.5f}\n")
                else:
                    still.append((x, y, ha, hb))
            pending = still
            fo.flush()
            if time.time() - last > 30:
                last = time.time()
                print(f"  valued {len(vals)} / {len(need)} rows, {last - t0:.0f} s", flush=True)
    summarize(out_path)


if __name__ == "__main__":
    main()
