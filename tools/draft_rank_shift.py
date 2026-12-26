"""Which cards does ONE training step move up or down the drafter's pick order?

Two drafter checkpoints scored on the SAME packs -- the corpus the step trained on -- so the
difference is the step, with none of the draft-to-draft noise that comparing two generations' pick
rates carries. (Comparing generations cannot separate "the net changed" from "the packs and the
other seats changed"; a card's pick rate moves when its competition moves.)

Per card: the mean probability the policy puts on it across every pack it appeared in. Reported
against the per-card value the run is training toward, so a term that is working shows up as a
positive correlation between the shift and the value -- not just as a plausible-looking top ten.

    .venv\\Scripts\\python.exe -m tools.draft_rank_shift --corpus data/az/p4/g044/d \\
        --before <pre.pt> --after data/az/p4/drafter.pt [--value-from data/az/p4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.draft_net import DraftNet                     # noqa: E402
from tools.draft_state import (DraftBatcher, load_columns,       # noqa: E402
                               load_universe)
from tools.train_draft_rnad import row_batches                   # noqa: E402


def load_drafter(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DraftNet(static_dim=ck["static_dim"], d_model=ck["d_model"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval()


def mean_pick_prob(net, batcher, n_rows, cards, n_cards, batch, device):
    """Per card: (summed policy mass over packs containing it, number of such packs)."""
    tot = np.zeros(n_cards)
    seen = np.zeros(n_cards)
    with torch.no_grad():
        for rows in row_batches(batcher, n_rows, batch):
            state, legal, _ = batcher.batch(rows, device)
            logits, _ = net(**state)
            pi = torch.softmax(logits.masked_fill(legal <= 0, float("-inf")), dim=-1)
            pi = torch.where(legal > 0, pi, torch.zeros_like(pi)).cpu().numpy()
            pack = batcher.pack_cards(rows)
            lg = legal.cpu().numpy()
            for b in range(len(rows)):
                for j in range(pack.shape[1]):
                    if lg[b, j] > 0:
                        tot[pack[b, j]] += pi[b, j]
                        seen[pack[b, j]] += 1
    return tot, seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="a draft corpus dir (…/d)")
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--value-from", type=Path, default=None,
                    help="work dir holding wwd.tsv + play_oncolour.tsv, to correlate the shift "
                         "against the value the step was trained toward")
    ap.add_argument("--min-packs", type=int, default=40)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--cards", default="", help="comma-separated names to always print")
    ap.add_argument("--universe", type=Path, default=ROOT / "data" / "az" / "draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cols = load_columns(a.corpus)
    fmt = json.loads((a.corpus / "format.json").read_text())
    u = load_universe(a.universe, a.matrix)[fmt["set"]]
    batcher = DraftBatcher(cols, fmt, u, device)
    n_rows = len(np.asarray(cols["pod"]).ravel())
    print(f"{n_rows:,} pick rows from {a.corpus}, set {fmt['set']}, {u.n_cards} cards", flush=True)

    out = {}
    for tag, path in (("before", a.before), ("after", a.after)):
        net = load_drafter(path, device)
        out[tag] = mean_pick_prob(net, batcher, n_rows, u.names, len(u.names), a.batch, device)
        print(f"  scored {tag}: {path.name}", flush=True)

    tb, sb = out["before"]
    ta, sa = out["after"]
    rows = []
    for i in range(u.n_cards):
        if sb[i] < a.min_packs:
            continue
        pb, pa = tb[i] / sb[i], ta[i] / sa[i]
        rows.append([u.names[i], pb, pa, pa - pb, int(sb[i])])
    # Rank by mean pick probability, so a card's MOVE in the order is reported, not just its mass.
    order_b = {r[0]: k for k, r in enumerate(sorted(rows, key=lambda r: -r[1]), 1)}
    order_a = {r[0]: k for k, r in enumerate(sorted(rows, key=lambda r: -r[2]), 1)}
    for r in rows:
        r.append(order_b[r[0]] - order_a[r[0]])          # + = moved UP the order

    val = {}
    if a.value_from:
        def tab(p, c=1):
            d = {}
            f = a.value_from / p
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    x = line.split("\t")
                    if len(x) > c:
                        d[x[0]] = float(x[c])
            return d
        wv, on = tab("wwd.tsv"), tab("play_oncolour.tsv")
        val = {n: wv.get(n, 0.0) * on.get(n, 0.0) for n in set(wv) | set(on)}

    def line(r):
        v = val.get(r[0])
        return (f"{r[0][:26]:<26}{100 * r[1]:>8.2f}%{100 * r[2]:>8.2f}%{100 * r[3]:>+8.2f}"
                f"{r[5]:>+7}{r[4]:>7}" + (f"{v:>+10.4f}" if v is not None else f"{'-':>10}"))

    rows.sort(key=lambda r: -r[3])
    print(f"\n{'card':<26}{'before':>8}{'after':>8}{'change':>8}{'rank':>7}{'packs':>7}{'value':>10}")
    print("  --- moved UP ---")
    for r in rows[:a.top]:
        print(line(r))
    print("  --- moved DOWN ---")
    for r in rows[-a.top:]:
        print(line(r))
    want = [c.strip() for c in a.cards.split(",") if c.strip()]
    if want:
        print("  --- asked for ---")
        by = {r[0]: r for r in rows}
        for c in want:
            print(line(by[c]) if c in by else f"{c[:26]:<26}{'(under --min-packs)':>30}")

    if val:
        d = np.array([r[3] for r in rows])
        v = np.array([val.get(r[0], 0.0) for r in rows])
        keep = v != 0
        if keep.sum() > 5:
            c = float(np.corrcoef(d[keep], v[keep])[0, 1])
            hi, lo = np.percentile(v[keep], 75), np.percentile(v[keep], 25)
            print(f"\ncorr(pick-prob change, trained value) = {c:+.3f}  over {int(keep.sum())} cards")
            print(f"  top-quartile value moved {100 * d[keep][v[keep] >= hi].mean():+.3f} pp, "
                  f"bottom-quartile {100 * d[keep][v[keep] <= lo].mean():+.3f} pp")
            print("  (positive = the step moved the order toward what it was trained to want)")


if __name__ == "__main__":
    main()
