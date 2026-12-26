"""When does our drafter lock into its colours -- how much card quality does it give up to stay in them, by pick?

Builds on: tools/draft_state (DraftBatcher, load_columns, load_universe: the actor's exact inputs from a draft corpus),
tools/check_draft_state's way of loading a drafter checkpoint, tools/pair_drawn_value.spell_colours, and each
generation's own net with the matrix it trained on (phase4_loop's nets/gNNN/: drafter.pt, card_matrix.bin,
draft_universe.bin). Searched: card_eval_history, pool_concentration, deck_health, draft_openness (none measures
commitment by pick).

One draft corpus's decisions (a sample of them), scored by each drafter given. Per decision, every candidate's logit is
taken against two things about it: its value (the work dir's builder value, wwd_build.tsv, else wwd.tsv: one table for
every net, so the nets are compared on one scale) and whether it is OFF the pool's two colours at that moment (a colour
outside the two colours holding most of the pool's coloured cards; a colourless card is on). Within each decision (the
logits demeaned per decision, so only differences between candidates count) the fit is

    logit = b * value + c * off

by pick window. The colour penalty -c/b is the card value, in pp of win rate, the drafter gives up to stay in its two
colours: near 0 = it still takes the best card whatever its colour (open), large = locked in. Decisions where the pool
has fewer than two colours are skipped. With --check, the corpus's own drafter (the one that sampled it) is checked
first: its pi must equal the recorded mu.

    .venv\\Scripts\\python.exe -m tools.draft_lockin --work data/az/fdnloop --corpus g030 --nets g029 g030 --check g029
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
from mtg_deckbuild.draft_net import DraftNet                                     # noqa: E402
from tools.draft_state import DraftBatcher, load_columns, load_universe          # noqa: E402
from tools.pair_drawn_value import spell_colours                                 # noqa: E402

WINDOWS = [("P1 p1-3", 0, 3), ("P1 p4-6", 3, 6), ("P1 p7-9", 6, 9), ("P1 p10-14", 9, 14), ("P2 p1-5", 14, 19),
           ("P2 p6-9", 19, 23), ("P2 p10-14", 23, 28), ("P3 p1-7", 28, 35), ("P3 p8-14", 35, 42)]


def p(*a):
    print(*a, flush=True)


def load_net(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DraftNet(static_dim=ck["static_dim"], d_model=ck["d_model"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/fdnloop")
    ap.add_argument("--corpus", required=True, help="the generation whose draft corpus is scored (<work>/<gen>/d)")
    ap.add_argument("--nets", nargs="+", required=True, help="generations whose drafter scores it (<work>/nets/<gen>)")
    ap.add_argument("--check", default=None, help="the generation whose drafter sampled the corpus: pi/mu checked")
    ap.add_argument("--sample", type=int, default=12000, help="decisions scored (a fixed random sample)")
    ap.add_argument("--drop", nargs="*", default=[],
                    help="ablations, each scored as its own column with the FIRST --nets net: a '+'-joined set of the "
                         "net's input keys left out (pack_synergy, pack_castability, pack_play, pack_lateness, "
                         "seen_timing, seen_counts+seen_valid, deck_recency, seq_static+seq_valid)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    p("draft_lockin:", {k: str(v) for k, v in vars(a).items()})
    device = torch.device(a.device)
    corpus = a.work / a.corpus / "d"
    cols = load_columns(corpus)
    fmt = json.loads((corpus / "format.json").read_text(encoding="utf-8"))
    n_rows = len(cols["pick_index"])
    rows = np.sort(np.random.default_rng(0).choice(n_rows, size=min(a.sample, n_rows), replace=False))
    # rows grouped as the trainer groups them: a batch is all seen-absent or all seen-present (draft_state)
    absent = np.asarray(cols["seen_nnz"])[rows] == 0
    groups = [rows[absent], rows[~absent]]
    vt = a.work / ("wwd_build.tsv" if (a.work / "wwd_build.tsv").exists() else "wwd.tsv")
    val = {}
    for ln in vt.read_text(encoding="utf-8").splitlines():
        f = ln.split("\t")
        try:
            val[f[0].lower()] = float(f[1])
        except (ValueError, IndexError):
            pass
    p(f"corpus {corpus}: {n_rows} decisions, {len(rows)} sampled; values {vt.name}")

    def score(gen: str, check: bool, drop=()):
        nd = a.work / "nets" / gen
        u = load_universe(nd / "draft_universe.bin", nd / "card_matrix.bin")[fmt["set"]]
        net = load_net(nd / "drafter.pt", device)
        batcher = DraftBatcher(cols, fmt, u, device)
        names = [n.lower() for n in u.names[:u.n_cards]]
        col_of = spell_colours(names)
        cmask = np.array([col_of.get(n, np.zeros(5, bool)) for n in names], dtype=float)
        v_card = np.array([val.get(n, 0.0) for n in names])
        X, Y, W, D = [], [], [], []           # per candidate: value, off, demeaned logit, window
        logp_chosen, mu = [], []
        with torch.no_grad():
            for grp in groups:
                for s in range(0, len(grp), a.batch):
                    rb = grp[s:s + a.batch]
                    arr = batcher.arrays(rb)
                    state, legal, idx = batcher.tensors(arr, device)
                    for k in drop:
                        state.pop(k, None)              # absent: the module is skipped, as the actor skips it
                    logits, _ = net(**state)
                    lg = logits.float().cpu().numpy()
                    if check:
                        lp = torch.log_softmax(logits.masked_fill(legal <= 0, float("-inf")), -1)
                        logp_chosen += torch.gather(lp, 1, idx.unsqueeze(1)).squeeze(1).cpu().tolist()
                        mu += list(np.asarray(cols["mu"])[rb])
                    mass = arr["counts"] @ cmask                                   # (B, 5) pool's coloured cards
                    for b in range(len(rb)):
                        k = int(arr["pack_valid"][b].sum())
                        if k < 2 or (mass[b] > 0).sum() < 2:
                            continue
                        top2 = np.argsort(-mass[b])[:2]
                        pair = np.zeros(5, bool)
                        pair[top2] = True
                        cand = arr["pack_idx"][b, :k]
                        off = ((cmask[cand] > 0) & ~pair).any(1).astype(float)
                        x = v_card[cand]
                        y = lg[b, :k]
                        if not np.isfinite(y).all() or off.std() == 0:
                            continue
                        X.append(np.column_stack([x - x.mean(), off - off.mean()]))
                        Y.append(y - y.mean())
                        D.append(np.full(k, int(arr["position"][b])))
        if check:
            r = np.exp(np.array(logp_chosen)) / np.clip(np.array(mu), 1e-12, None)
            p(f"  check {gen} on {a.corpus}: pi/mu median {np.median(r):.6f}, worst |diff| {np.abs(r - 1).max():.2e}")
        X, Y, D = np.concatenate(X), np.concatenate(Y), np.concatenate(D)
        out = []
        for name, lo, hi in WINDOWS:
            m = (D >= lo) & (D < hi)
            if m.sum() < 50:
                out.append((name, np.nan, np.nan, np.nan, int(m.sum())))
                continue
            beta = np.linalg.lstsq(X[m], Y[m], rcond=None)[0]
            out.append((name, beta[0], beta[1], -beta[1] / beta[0] * 100 if beta[0] > 0 else np.nan, int(m.sum())))
        return out

    res = {}
    if a.check:
        res[a.check] = score(a.check, True)
    for g in a.nets:
        if g not in res:
            res[g] = score(g, False)
    for dset in a.drop:
        res[f"-{dset}"[:20]] = score(a.nets[0], False, tuple(dset.split("+")))
    p("\ncolour penalty: card value (pp of win rate) given up to stay in the pool's two colours, by pick window")
    p("window        " + "  ".join(f"{g[:12]:>12}" for g in res) + "     (candidates)")
    for i, (name, _, _, _, n) in enumerate(next(iter(res.values()))):
        p(f"{name:12s}  " + "  ".join(f"{res[g][i][3]:12.2f}" for g in res) + f"     ({n})")
    p("\nraw slopes per net (logit per unit of value, logit for being off-colour):")
    for g, out in res.items():
        p(f"  {g}: " + "  ".join(f"{name.split()[1]}:{b:.1f}/{c:+.2f}" for name, b, c, _, _ in out))


if __name__ == "__main__":
    main()
