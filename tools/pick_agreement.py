"""How often does our drafter take the card a 17lands human took, by the human's own win rate -- and where it differs, whose
card had the better human win-when-drawn (GIH)?

Human picks (data/deckbuild/pickstore_fdn_v5) are written into the Java draft corpus's column layout and fed
through tools.draft_state.DraftBatcher, the trainer's own input assembly, so the drafter is served exactly as it
plays: the pool so far (a prefix of recorded picks), the seen counts (every earlier pack's in-universe cards except
the one taken), pick index and picks-per-pack, and the actor's own conditioning (skill/rank/is_traditional). Lands
are outside the drafter's universe: they add nothing to the pool or the seen set, and a pick of one is not scored.

Arms are matrices for the SAME drafter (e.g. zero residual vs a 17lands residual). Two references ride along:
"highest GIH in the pack" and Forge's fdn.rnk order. Results are printed per arm as they finish.

    .venv/Scripts/python.exe tools/pick_agreement.py --drafter data/az/p7d/drafter.pt \
        --arm zero=data/az/fdn_cold/card_matrix_stack.bin --arm 17l=data/az/fdn_17l/card_matrix_stack.bin
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.draft_rank_shift import load_drafter            # noqa: E402
from tools.draft_rnad_loop import attach_pips               # noqa: E402
from tools.draft_state import DraftBatcher, load_universe   # noqa: E402

FMT = {"skill": 1.0, "rank": 6.0, "is_traditional": 0.0}    # the actor's own conditioning (Java draft corpora)


# Players are grouped by their OWN overall game win rate on 17lands (user_game_win_rate_bucket), not by Arena rank:
# rank is a ladder position that resets and rewards volume, win rate is stable over time. 17lands marks a missing win
# rate as 0.0 or leaves it empty (NaN); both go to band 0, "unknown", and count only in the overall rate. Above 60% the
# players are too few to split further.
SKILL_BANDS = [(0.45, "<45%"), (0.50, "45-50%"), (0.55, "50-55%"), (0.60, "55-60%"), (9.0, ">=60%")]


def skill_band(w):
    # *** NaN MUST BE CAUGHT HERE. *** It fails every `w < hi` below, so it would fall through to the top band and
    # mix the players whose win rate is unknown into the strongest ones.
    if not w > 0.0:
        return 0
    for k, (hi, _) in enumerate(SKILL_BANDS):
        if w < hi:
            return k + 1
    return len(SKILL_BANDS)


def build_columns(z, uni_idx, max_drafts, seed, dump=None):
    """Human picks -> Java draft-corpus columns over the drafter's universe. Returns cols + per-row (rank, human
    card name, candidate names)."""
    vocab = [str(v) for v in z["vocab"]]
    v2u = np.array([uni_idx.get(v.lower(), -1) for v in vocab])
    pack_len = z["pack_len"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(pack_len)])
    dstart, chosen_v, rank = z["dstart"], z["chosen"].astype(np.int64), z["rank"]
    skill = z["skill"]                                             # the player's 17lands game win rate, 2-pt buckets
    starts = np.unique(dstart)
    rng = np.random.default_rng(seed)
    if max_drafts and len(starts) > max_drafts:
        starts = np.sort(rng.choice(starts, max_drafts, replace=False))
    ends = {}
    nxt = np.searchsorted(dstart, starts, side="right")
    cols = defaultdict(list)
    meta = []
    import time
    t0 = time.time()
    pack_flat = z["pack_flat"]                                     # NpzFile re-reads a member on EVERY access; read it once
    for d, (s, e) in enumerate(zip(starts, nxt)):
        if d and d % 250 == 0:
            print(f"  rebuilt {d:,} / {len(starts):,} drafts ({time.time() - t0:.0f} s)", flush=True)
        seen = defaultdict(float)
        pool = []                                                  # every human pick so far, lands included
        ppp = int(pack_len[s])                                     # the first pack's size: picks per pack
        for i in range(s, e):
            pack_v = pack_flat[off[i]:off[i + 1]].astype(np.int64)
            pack_u = v2u[pack_v]
            cand = [int(u) for u in pack_u if u >= 0]
            hu = int(v2u[chosen_v[i]])
            if dump is not None:
                dump.write("\t".join([str(d), str(i - s), vocab[chosen_v[i]], "|".join(vocab[v] for v in pack_v)]) + "\n")
            if cand and hu >= 0:
                k = cand.index(hu)
                cols["pod"].append(d); cols["seat"].append(0)
                cols["n_cand"].append(len(cand)); cols["cand_card"].extend(cand); cols["chosen"].append(k)
                cols["pick_index"].append(i - s); cols["picks_per_pack"].append(ppp)
                items = sorted(seen.items())
                cols["seen_nnz"].append(len(items))
                cols["seen_card"].extend(j for j, _ in items); cols["seen_count"].extend(c for _, c in items)
                meta.append((skill_band(float(skill[i])), vocab[chosen_v[i]], [vocab[v] for v, u in zip(pack_v, pack_u) if u >= 0],
                             d, i - s, [vocab[v] for v in pack_v], list(pool), float(skill[i]), int(rank[i])))
            pool.append(vocab[chosen_v[i]])
            # the pack, minus the card taken, has now been seen (lands are outside the universe and never counted)
            taken_done = False
            for u in pack_u:
                if u < 0:
                    continue
                if u == hu and not taken_done:
                    taken_done = True
                    continue
                seen[int(u)] += 1.0
    out = {k: np.asarray(v) for k, v in cols.items()}
    for k in ("pod", "seat", "n_cand", "cand_card", "chosen", "pick_index", "picks_per_pack", "seen_nnz", "seen_card"):
        out[k] = out[k].astype(np.int64)
    out["seen_count"] = out["seen_count"].astype(np.float32)
    return out, meta


_WORKER_BATCHER = None


def _init_worker(batcher):
    global _WORKER_BATCHER
    _WORKER_BATCHER = batcher


def _worker_arrays(rows):
    """Runs in a worker process: the per-row Python half of DraftBatcher.batch."""
    return rows, _WORKER_BATCHER.arrays(rows)


def draftsim_pick(pack, pool, rating, pips, pick_index, commit_pick=17):
    """DraftsimBot as published (Ward et al., arXiv 2009.00655, section C), with one substitution: its 0-5 strength
    ratings were annotated by a human expert, ours are 17lands GIH mapped onto 0-5 (see main).

    pull(c) = max(0, strength - 2.0); colorcommit[i] = summed pull of pool cards with a pip of colour i.
    SPECULATION (until two colours exceed 3.5 commitment, or pack 2 pick 4): a one-colour card gets
    min(0.257 * colorcommit[i], 0.9); a colourless card the best one-colour bonus; a 2-3 colour card the sum of its
    colours' bonuses minus the other colours' bonuses minus 0.6; 4+ colours 0.
    COMMITTED: with the two most-committed colours as primaries, a card inside them (or colourless) gets +2.0, any
    other loses 1.0 per off-colour pip beyond the first."""
    commit = defaultdict(float)
    for c in pool:
        pull = max(0.0, rating.get(c, 0.0) - 2.0)
        for col, n in pips.get(c, {}).items():
            if n > 0:
                commit[col] += pull
    committed = sum(1 for v in commit.values() if v > 3.5) >= 2 or pick_index >= commit_pick
    mono = {col: min(0.257 * commit.get(col, 0.0), 0.9) for col in "WUBRG"}
    primaries = set(sorted(commit, key=commit.get, reverse=True)[:2])

    def bonus(c):
        cols = [col for col, n in pips.get(c, {}).items() if n > 0]
        if committed:
            off = sum(n for col, n in pips.get(c, {}).items() if n > 0 and col not in primaries)
            return 2.0 if off == 0 else -1.0 * max(0, off - 1)
        if not cols:
            return max(mono.values())
        if len(cols) == 1:
            return mono[cols[0]]
        if len(cols) <= 3:
            return sum(mono[col] for col in cols) - sum(mono[col] for col in "WUBRG" if col not in cols) - 0.6
        return 0.0

    cands = [c for c in pack if c in rating]
    return max(cands, key=lambda c: rating[c] + bonus(c)) if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", type=Path, default=None)
    ap.add_argument("--arm", action="append", default=[], help="name=card_matrix.bin")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/fdn_cold/draft_universe.bin")
    ap.add_argument("--store", type=Path, default=ROOT / "data/deckbuild/pickstore_fdn_v5/FDN.npz")
    ap.add_argument("--set", default="FDN")
    ap.add_argument("--max-drafts", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skill", type=float, default=None,
                    help="the drafter's skill input (the 17lands win-rate scale it was trained on); default the actor's own")
    ap.add_argument("--pip-cols", default="669,670,671,672,673",
                    help="card-matrix columns of the W,U,B,R,G pips, for a drafter checkpoint that predates carrying them")
    ap.add_argument("--workers", type=int, default=8, help="processes assembling batches; the GPU waits on them")
    ap.add_argument("--cache", type=Path, default=None,
                    help="pickle of the rebuilt draft states; reused when present (default beside --store, keyed by size and seed)")
    ap.add_argument("--forge-input", type=Path, default=None,
                    help="write every pick of the sampled drafts for forge.azbridge.ForgeDraftReplay, then exit")
    ap.add_argument("--forge-picks", type=Path, default=None, help="ForgeDraftReplay's output, scored as a reference")
    ap.add_argument("--picks-out", type=Path, default=None,
                    help="write every drafter's pick for every scored human pick (long TSV, flushed per drafter)")
    ap.add_argument("--take-rate-out", type=Path, default=None,
                    help="per arm, each card's take rate when offered (mean pick probability and argmax share over the "
                         "packs holding it): <stem>.<arm><suffix>")
    ap.add_argument("--from-picks", type=Path, default=None,
                    help="regroup a --picks-out file instead of scoring: seconds, no nets, no draft states")
    a = ap.parse_args()
    if a.from_picks:
        regroup(a.from_picks, a.set)
        return
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    z = np.load(a.store, allow_pickle=True)
    stats = [r for r in map(json.loads, open(ROOT / "data/17lands/card_stats_all.jsonl", encoding="utf-8"))
             if r.get("expansion") == a.set and r.get("event_type") == "PremierDraft" and r.get("gih_wr") is not None]
    gih = {r["card"]: r["gih_wr"] for r in stats}
    colours = {r["card"]: (r.get("color") or "") for r in stats}
    g = np.array(list(gih.values())); mu, sd = g.mean(), g.std()
    # DraftsimBot's 0-5 strength, from 17lands GIH by percentile within the set: the weakest 20% fall below the 2.0
    # pull threshold, as Draftsim's expert ratings put M19's weakest 20% (the paper's own calibration), and the rest
    # spread linearly from 2.0 to 5.0.
    order = sorted(gih, key=gih.get)
    pct = {c: i / max(1, len(order) - 1) for i, c in enumerate(order)}
    rating = {c: (2.0 * q / 0.2 if q < 0.2 else 2.0 + 3.0 * (q - 0.2) / 0.8) for c, q in pct.items()}
    from tools.deck_health import Cards
    cards = Cards(ROOT / "data/catalog.json")
    cards.ensure(list(gih))
    pips = {c: {col: int(n) for col, n in (cards.d.get(c) or {}).get("pips", {}).items() if col in "WUBRG"}
            for c in gih}
    rnk = {}
    for line in open(r"C:\Users\Nadav\Documents\Forge-2.0.14\res\draft\rankings\fdn.rnk", encoding="utf-8"):
        if line.startswith("#"):
            p = line[1:].split("|")
            rnk.setdefault(p[1].strip(), int(p[0]))
    first = a.arm[0].split("=", 1)[1] if a.arm else str(ROOT / "data/az/fdn_cold/card_matrix_stack.bin")
    u0 = load_universe(a.universe, Path(first))[a.set]
    uni_idx = {n.lower(): i for i, n in enumerate(u0.names[:u0.n_cards])}
    if a.forge_input:
        with open(a.forge_input, "w", encoding="utf-8", newline="\n") as f:
            cols, meta = build_columns(z, uni_idx, a.max_drafts, a.seed, dump=f)
        print(f"wrote {a.forge_input}: {len(meta):,} scored picks", flush=True)
        return
    import pickle
    cache = a.cache or ROOT / "logs" / "holes" / f"{a.set.lower()}_states_{a.max_drafts}_{a.seed}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            cols, meta = pickle.load(f)
        print(f"{len(meta):,} scored picks from {a.max_drafts} drafts (cached states {cache.name})", flush=True)
    else:
        cols, meta = build_columns(z, uni_idx, a.max_drafts, a.seed)
        with open(cache, "wb") as f:
            pickle.dump((cols, meta), f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"{len(meta):,} scored picks from {a.max_drafts} drafts (states cached to {cache.name})", flush=True)
    refs = {"draftsim": [draftsim_pick(m[5], m[6], rating, pips, m[4]) for m in meta]}
    if a.forge_picks and a.forge_picks.exists():
        fp = {}
        for line in open(a.forge_picks, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) == 3:
                fp[(int(f[0]), int(f[1]))] = f[2]
        refs["forge-bot"] = [fp.get((m[3], m[4])) for m in meta]
    if a.skill is not None:
        FMT["skill"] = a.skill
    net = None
    if a.drafter:
        ck = torch.load(a.drafter, map_location="cpu", weights_only=False)
        if "pip_cols" not in ck["model_state_dict"]:
            # An older checkpoint: give it the matrix's real pip columns rather than leave the pool-colour features
            # reading whatever the default points at.
            from mtg_deckbuild.draft_net import DraftNet
            net = DraftNet(static_dim=ck["static_dim"], d_model=ck["d_model"],
                           pip_cols=[int(x) for x in a.pip_cols.split(",")])
            missing, unexpected = net.load_state_dict(ck["model_state_dict"], strict=False)
            assert set(missing) <= {"pip_cols"} and not unexpected, (missing, unexpected)
            net = net.to(dev).eval()
            print(f"loaded {a.drafter.name} without pip_cols; using {a.pip_cols}", flush=True)
        else:
            net = load_drafter(a.drafter, dev)
    for spec in a.arm:
        name, mpath = spec.split("=", 1)
        u = attach_pips(load_universe(a.universe, Path(mpath))[a.set], ROOT / "data" / "catalog.json")
        b = DraftBatcher(cols, FMT, u, dev)
        n = len(meta)
        absent = np.asarray(cols["seen_nnz"]) == 0
        ours = [None] * n
        # Batches never mix rows where the actor skipped seen/seq with rows where it applied them (DraftBatcher).
        chunks = [grp[s0:s0 + a.batch] for grp in (np.flatnonzero(absent), np.flatnonzero(~absent))
                  for s0 in range(0, len(grp), a.batch)]
        from multiprocessing import Pool
        offers, psum, taken = defaultdict(int), defaultdict(float), defaultdict(int)
        with torch.no_grad(), Pool(max(1, a.workers), initializer=_init_worker, initargs=(b,)) as pool:
            for rows, arr in pool.imap(_worker_arrays, chunks):
                state, legal, idx = b.tensors(arr, dev)
                logits, _ = net(**state)
                masked = logits.masked_fill(legal <= 0, float("-inf"))
                pick = masked.argmax(-1).cpu().numpy()
                prob = torch.softmax(masked, -1).cpu().numpy()
                ok = (legal > 0).cpu().numpy()
                for k, (r, p) in enumerate(zip(rows, pick)):
                    ours[r] = meta[r][2][int(p)]
                    if a.take_rate_out:
                        for j, c in enumerate(meta[r][2]):
                            if j < ok.shape[1] and ok[k, j]:
                                offers[c] += 1
                                psum[c] += float(prob[k, j])
                        taken[ours[r]] += 1
        refs[f"ours:{name}"] = ours
        if a.take_rate_out:
            # per card: how often the drafter takes it when it is in the pack (its mean pick probability over the packs
            # holding it, and the share of those packs its argmax took it from); one file per arm
            out = a.take_rate_out.with_name(f"{a.take_rate_out.stem}.{name}{a.take_rate_out.suffix}")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write("card\toffers\tmean_prob\ttake_rate\n")
                for c in sorted(offers):
                    f.write(f"{c}\t{offers[c]}\t{psum[c] / offers[c]:.6f}\t{taken[c] / offers[c]:.6f}\n")
            print(f"wrote {out}: {len(offers)} cards", flush=True)
    refs["pack max GIH"] = [max([c for c in m[2] if c in gih], key=gih.get, default=None) for m in meta]
    refs["forge.rnk only"] = [min([c for c in m[2] if c in rnk], key=rnk.get, default=None) for m in meta]
    if a.picks_out:
        write_picks(a.picks_out, meta, refs)
    report([m[0] for m in meta], [m[1] for m in meta], refs, gih)


PICK_COLS = ["drafter", "draft", "pick", "skill", "rank", "human", "picked"]


def write_picks(path, meta, refs):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(PICK_COLS) + "\n")
        for name, picks in refs.items():
            for m, pk in zip(meta, picks):
                f.write("\t".join([name, str(m[3]), str(m[4]), f"{m[7]:.2f}", str(m[8]), m[1], pk or ""]) + "\n")
            f.flush()
    print(f"wrote {path}", flush=True)


def regroup(path, set_code):
    gih = {r["card"]: r["gih_wr"] for r in map(json.loads, open(ROOT / "data/17lands/card_stats_all.jsonl", encoding="utf-8"))
           if r.get("expansion") == set_code and r.get("event_type") == "PremierDraft" and r.get("gih_wr") is not None}
    refs, keys = defaultdict(dict), {}
    for line in open(path, encoding="utf-8").read().splitlines()[1:]:
        f = line.split("\t")
        k = (int(f[1]), int(f[2]))
        keys[k] = (skill_band(float(f[3])), f[5])
        refs[f[0]][k] = f[6] or None
    order = sorted(keys)
    report([keys[k][0] for k in order], [keys[k][1] for k in order],
           {name: [d.get(k) for k in order] for name, d in refs.items()}, gih)


def report(bands, humans, refs, gih):
    """Per drafter: top-1 agreement with the human by the human's own 17lands win rate, and where it differs, its card's GIH minus the
    human's (mean; share where the drafter's card had the higher GIH). Two fixed references: the pack's highest-GIH
    card, and Forge's rank file alone (no colour or synergy)."""
    ranks = sorted(set(bands))
    print("\nTop-1 agreement with the human's pick, by the human's own 17lands game win rate", flush=True)
    names = ["unknown"] + [lab for _, lab in SKILL_BANDS]
    hdr = "  " + "drafter".ljust(14) + "".join(f"{names[r] if r < len(names) else r:>10}" for r in ranks) + f"{'all':>9}   GIH gap when differing (mean, %drafter higher)"
    print(hdr, flush=True)
    for name, picks in refs.items():
        by = defaultdict(lambda: [0, 0]); diffs = []
        for band, human, pk in zip(bands, humans, picks):
            if pk is None:
                continue
            ag = pk == human
            by[band][0] += ag; by[band][1] += 1
            if not ag and pk in gih and human in gih:
                diffs.append(gih[pk] - gih[human])
        tot = sum(v[0] for v in by.values()), sum(v[1] for v in by.values())
        dd = np.array(diffs) if diffs else np.zeros(1)
        print("  " + name.ljust(14) + "".join(f"{(by[r][0] / by[r][1] if by[r][1] else float('nan')):>10.3f}" for r in ranks)
              + f"{tot[0] / max(1, tot[1]):>9.3f}   {dd.mean():+.4f}  {100 * (dd > 0).mean():4.1f}%", flush=True)
    print("  picks per band: " + ", ".join(f"{names[r]}: {sum(1 for b in bands if b == r):,}" for r in ranks), flush=True)


if __name__ == "__main__":
    main()
