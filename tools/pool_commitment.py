"""How committed is a drafted pool to its colour pair at each pick -- by what the pool holds, and by what the drafter did?

Builds on: tools/draft_state (load_columns, load_universe), tools/pair_drawn_value.spell_colours, the 17lands pick store
(tools/build_17lands_picks: data/17lands/picks/draft_data_public.<SET>.<event>.npz), and the builder's card values
(<work>/wwd_build.tsv, else wwd.tsv), and card_play_rates.PoolDepth (a pool's depth per colour pair). Searched: draft_openness, draft_lockin, pool_concentration, deck_value_multilane
(colour concentration and lock-in penalties, none asks what the pool itself warrants).

A pool's BEST PAIR: the colour pair whose 23 best castable spells (colours within the pair, colourless included) sum to
the most value, a slot the pool cannot fill counting a low playable's value (the 10th percentile of the table).

Per pick k, over every complete draft of a source (our draft corpus, or 17lands humans of a rank):

  warranted   the pool after k picks continued COLOUR-BLIND: each remaining pick takes the highest-value card of a pack
              drawn at random from the same source at that pick, and the share of --sims continuations whose final best
              pair is the pool's best pair now. The pool's own commitment: how hard it would be to leave its pair if
              colour played no part in the picks still to come.
  realized    the share of drafts whose final pool's best pair is the best pair after pick k: what the drafter did.
  excess      realized - warranted: commitment beyond what the pool held (positive = it stayed in its colours more
              than the pool alone explains; a drafter reading the packs would also move when its pair is cut).

    .venv\\Scripts\\python.exe -m tools.pool_commitment --corpus data/az/fdnloop/g030/d --human FDN --human-rank 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import PAIR_MASK, PoolDepth as Values    # noqa: E402
from tools.draft_state import load_columns, load_universe          # noqa: E402
KS = (3, 5, 8, 11, 14, 17, 21, 24, 28, 35)


def p(*a):
    print(*a, flush=True)


def measure(label: str, drafts: list[np.ndarray], bank: list[np.ndarray], vals: Values, sims: int, seed: int):
    """drafts: per draft its picked card ids in pick order (length n_picks). bank[j]: best-card ids of packs at pick j."""
    rng = np.random.default_rng(seed)
    n_picks = len(bank)
    D = np.array(drafts)                                     # (n, n_picks)
    final = vals.best_pair(D)
    p(f"\n{label}: {len(D)} drafts")
    p("  pick k   warranted   realized   excess")
    out = []
    for k in KS:
        if k >= n_picks:
            continue
        now = vals.best_pair(np.where(np.arange(n_picks)[None, :] < k, D, -1))
        realized = float(np.mean(final == now))
        keep = 0.0
        for s0 in range(0, len(D), 256):
            sl = slice(s0, s0 + 256)
            n = len(D[sl])
            pools = np.repeat(D[sl], sims, axis=0).copy()
            for j in range(k, n_picks):
                pools[:, j] = bank[j][rng.integers(0, len(bank[j]), size=n * sims)]
            fin = vals.best_pair(pools).reshape(n, sims)
            keep += float((fin == now[sl][:, None]).mean(1).sum())
        warranted = keep / len(D)
        out.append((k, warranted, realized))
        p(f"  {k:6d}   {warranted:9.3f}   {realized:8.3f}   {realized - warranted:+.3f}")
    return out


def offpair_ratio(drafts: list[np.ndarray], vals: Values, ks) -> dict:
    """Per pick k: how often a colour OUTSIDE the pool's deepest pair after k picks ends in the final pool's deepest pair,
    as a fraction of how often a colour inside it does. 1 = the pair after k picks says nothing about where the pool
    ends; near 0 = it is kept. What the drafter did, not what the pool forced (that is `warranted`)."""
    D = np.array(drafts)
    n_picks = D.shape[1]
    fin = PAIR_MASK[vals.best_pair(D)]
    out = {}
    for k in ks:
        now = PAIR_MASK[vals.best_pair(np.where(np.arange(n_picks)[None, :] < k, D, -1))]
        out[k] = float(fin[~now].mean() / max(fin[now].mean(), 1e-9))
    return out


def ours(corpus: Path, uni, table, max_drafts: int):
    d = load_columns(corpus)
    off = np.concatenate([[0], np.cumsum(d["n_cand"].astype(np.int64))])
    ppp = int(d["picks_per_pack"][0])
    n_picks = 3 * ppp
    vals = Values(list(uni.names[:uni.n_cards]), table)
    seq: dict = {}
    bank = [[] for _ in range(n_picks)]
    for r in range(len(d["pick_index"])):
        pi = int(d["pick_index"][r])
        cands = d["cand_card"][off[r]:off[r + 1]].astype(np.int64)
        seq.setdefault((int(d["pod"][r]), int(d["seat"][r])), {})[pi] = int(cands[int(d["chosen"][r])])
        if pi < n_picks:
            bank[pi].append(int(cands[np.argmax(vals.value[cands])]))
    # a forced pick (a pack holding only a basic) records no row: that pick is no card here, as a basic counts toward
    # no pair; a draft missing more than three picks is left out
    drafts = [np.array([s.get(i, -1) for i in range(n_picks)]) for s in seq.values() if len(s) >= n_picks - 3]
    return drafts[:max_drafts], [np.array(b) for b in bank], vals


def humans(store: Path, table, rank_min: int, max_drafts: int, seed: int):
    """17lands drafts of players at rank >= rank_min: (drafts, bank, values), all by array operations over the store."""
    z = np.load(store, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    vals = Values(names, table)
    pack_len = z["pack_len"].astype(np.int64)
    ppp = int(pack_len.max())
    n_picks = 3 * ppp
    off = np.concatenate([[0], np.cumsum(pack_len)])
    pick = z["pack_no"].astype(np.int64) * ppp + z["pick_no"].astype(np.int64)
    didx = z["draft_idx"].astype(np.int64)
    keep = (z["rank"] >= rank_min) & (pick < n_picks)
    rng = np.random.default_rng(seed)
    # complete drafts only: every pick 0..n_picks-1 present exactly once
    cnt = np.bincount(didx[keep], minlength=int(didx.max()) + 1)
    complete = np.flatnonzero(cnt == n_picks)
    chosen = rng.choice(complete, size=min(max_drafts, len(complete)), replace=False)
    sel = np.flatnonzero(keep & np.isin(didx, chosen))
    order = np.lexsort((pick[sel], didx[sel]))
    sel = sel[order]
    ids = z["chosen"].astype(np.int64)[sel].reshape(-1, n_picks)
    picks_ok = (pick[sel].reshape(-1, n_picks) == np.arange(n_picks)[None, :]).all(1)
    drafts = list(ids[picks_ok])
    # each pack's highest-value card: a segmented maximum over the flat pack array, then the first card that reaches it
    flat = z["pack_flat"].astype(np.int64)
    vflat = vals.value[flat].astype(np.float64)
    vmax = np.maximum.reduceat(vflat, off[:-1])
    row_of = np.repeat(np.arange(len(pack_len)), pack_len)
    hit = np.where(vflat == vmax[row_of], np.arange(len(flat)), len(flat))
    first = np.minimum.reduceat(hit, off[:-1])
    best_card = flat[first]
    bank = []
    for j in range(n_picks):
        rows = np.flatnonzero(keep & (pick == j))
        rows = rows if len(rows) <= 4000 else rng.choice(rows, size=4000, replace=False)
        bank.append(best_card[rows])
    return drafts, bank, vals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/fdnloop", help="its wwd_build.tsv values the cards")
    ap.add_argument("--universe-dir", type=Path, default=ROOT / "data/az/fdnloop_universe")
    ap.add_argument("--set", default="FDN")
    ap.add_argument("--corpus", type=Path, nargs="*", default=[], help="our draft corpora (<gen>/d)")
    ap.add_argument("--human", default=None, help="17lands set code (data/17lands/picks/...<SET>.PremierDraft.npz)")
    ap.add_argument("--human-rank", type=int, nargs="*", default=[0], help="minimum 17lands rank, one run each")
    ap.add_argument("--max-drafts", type=int, default=960)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    p("pool_commitment:", {k: str(v) for k, v in vars(a).items()})
    vt = a.work / ("wwd_build.tsv" if (a.work / "wwd_build.tsv").exists() else "wwd.tsv")
    table = {}
    for ln in vt.read_text(encoding="utf-8").splitlines():
        f = ln.split("\t")
        try:
            table[f[0].lower()] = float(f[1])
        except (ValueError, IndexError):
            pass
    p(f"values: {vt} ({len(table)} cards)")
    uni = load_universe(a.universe_dir / "draft_universe.bin", a.universe_dir / "card_matrix.bin")[a.set]
    for c in a.corpus:
        drafts, bank, vals = ours(c, uni, table, a.max_drafts)
        measure(f"ours {c}", drafts, bank, vals, a.sims, a.seed)
    if a.human:
        store = ROOT / "data/17lands/picks" / f"draft_data_public.{a.human}.PremierDraft.npz"
        for rk in a.human_rank:
            drafts, bank, vals = humans(store, table, rk, a.max_drafts, a.seed)
            measure(f"17lands {a.human} PremierDraft, rank >= {rk}", drafts, bank, vals, a.sims, a.seed)


if __name__ == "__main__":
    main()
