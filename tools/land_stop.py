"""Can the builder decide the land count AFTER the spells, by stopping the fill? An imitation experiment: the spell net
plus one STOP logit, fine-tuned on the format's real lists, then fills decoded around the top anchors, and the land
counts they end at against the real lists' per anchor.

The fill adds spells one at a time (the spell net re-queried after each, as NetBuilder.buildConstructed does), and
before each step it may stop; stopping after k spells means L = 60 - k. "Pick spells, then cut the lowest-mass ones
down to 60 - L" is the same decision seen from the end; deciding at each step lets the count read the curve placed.

  stop     a logistic head on the spell net's context (DeckBuilderNet.forward(return_ctx=True)) AND the number of
           spells placed. *** THE COUNT IS AN EXPLICIT INPUT BECAUSE THE CONTEXT CANNOT COUNT. *** The deck is
           attention-pooled, a weighted mean of card tokens: it carries the composition, not its size, and a stop
           decision is mostly about size. A small MLP, so the count at which to stop can depend on the composition.
           A state is a list's
           anchor plus a random part of the rest of its spells, k of its n spells in all, k uniform on 1..n; the target
           is 1 when k == n (the list stopped here). *** WEIGHTED BY n *** so every prefix size of every list counts
           once, which makes the head the HAZARD P(stop | k placed) rather than a rate tilted toward short lists.
  spell    the remaining spells as a multiset (tools/train_constructed_builder.py's spell loss), on the k < n states.

Decode (Python, batched): T=1, the spell drawn by share among the top --topk cards (Java's top (remaining + K) needs
a known spell count, which a stopping fill does not have), the stop drawn from the hazard, spells bounded to
[60 - --land-max, 60 - --land-min] so the bounds are visible when hit. Rows go to <out>/builds.tsv as they finish.

    .venv\\Scripts\\python.exe -m tools.land_stop --init data/constructed/std_frf_2015/builder/imit_v1 \\
        --out data/constructed/std_frf_2015/builder/stop_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import factored_build as FB  # noqa: E402
from tools.draft_state import FactoredBuildBatcher  # noqa: E402
from tools.train_constructed_builder import DECK, FMT, base_state, load_format, load_lists  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, required=True, help="holds builder_spell.pt (the imitation spell net)")
    ap.add_argument("--fmt", type=Path, default=FMT)
    ap.add_argument("--universe", type=Path, default=FMT / "builder" / "draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=FMT / "builder" / "card_matrix.bin")
    ap.add_argument("--set", default="STD_FRF")
    ap.add_argument("--probs", type=Path, default=ROOT / "checkpoints/anchor/anchor_v1.probs.tsv")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--stop-lr", type=float, default=1e-3)
    ap.add_argument("--count-centre", type=float, default=0.0, help="the stop head reads (spells - centre) / unit")
    ap.add_argument("--count-unit", type=float, default=60.0)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--anchors", type=int, default=10, help="decode around the anchor head's top N")
    ap.add_argument("--builds", type=int, default=20, help="fills per anchor")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--land-min", type=int, default=12)
    ap.add_argument("--land-max", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print("args: " + " ".join(f"{k}={v}" for k, v in sorted(vars(a).items())), flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    u, land = load_format(a.universe, a.matrix, a.set)
    slots = len(u.names)
    ids, deck, anchor = load_lists(a.fmt, u)
    sp = deck * ~land                                       # each list's spells
    n_sp = sp.sum(1).astype(np.int64)
    held = rng.random(len(ids)) < a.holdout
    tr, va = np.flatnonzero(~held), np.flatnonzero(held)
    T = lambda x: torch.as_tensor(x, device=dev)
    lim, land_t, sp_t = T(u.limits), T(land), T(sp)
    base = base_state(u, dev)
    role = FB.Role("spell", a.init / "builder_spell.pt", u.static_dim, dev)
    net = role.net

    def forward(counts):
        st = FactoredBuildBatcher.spell_state(base, lim, counts)
        fs = st.pop("format_static")
        logits, _, ctx = net(**st, format_ctx=net.encode_format(fs[:1]), return_ctx=True)
        return logits, st["cand_legal"], ctx

    with torch.no_grad():
        ctx_dim = forward(torch.zeros(1, slots, device=dev))[2].shape[-1]
    head = torch.nn.Sequential(torch.nn.Linear(ctx_dim + 1, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).to(dev)
    torch.nn.init.zeros_(head[2].weight)
    torch.nn.init.constant_(head[2].bias, float(np.log(1.0 / n_sp.mean())))   # the hazard of a list of average length

    def stop(ctx, counts):
        return head(torch.cat([ctx, (counts.sum(-1, keepdim=True) - a.count_centre) / a.count_unit], -1))
    opt = torch.optim.Adam([{"params": role._net_params() + role.pick(), "lr": a.lr},
                            {"params": head.parameters(), "lr": a.stop_lr}])

    def states(ix, g):
        """Per list: the anchor plus k-1 more of its spells, k uniform on 1..n; stop target k == n."""
        out = np.zeros((len(ix), slots), np.float32)
        k_ = np.zeros(len(ix), np.int64)
        for i, j in enumerate(ix):
            rest = sp[j].copy()
            rest[anchor[j]] -= 1
            copies = np.repeat(np.arange(slots), rest.astype(np.int64))
            k = int(g.integers(1, n_sp[j] + 1))
            out[i, anchor[j]] = 1
            np.add.at(out[i], g.choice(copies, k - 1, replace=False), 1)
            k_[i] = k
        return T(out), T((k_ == n_sp[ix]).astype(np.float32)), T(n_sp[ix].astype(np.float32))

    def losses(ix, g):
        counts, y, w = states(ix, g)
        logits, legal, ctx = forward(counts)
        h = stop(ctx, counts).squeeze(-1)
        l_stop = (torch.nn.functional.binary_cross_entropy_with_logits(h, y, reduction="none") * w).sum() / w.sum()
        grp = legal & ~land_t
        lp = torch.log_softmax(logits.masked_fill(~grp, float("-inf")), -1)
        q = (sp_t[T(ix)] - counts).clamp(min=0)
        go = q.sum(-1) > 0
        q = q / q.sum(-1, keepdim=True).clamp(min=1.0)
        l_spell = -(q * lp.clamp(min=-1e4)).sum(-1)[go].mean() if bool(go.any()) else torch.zeros((), device=dev)
        return l_stop, l_spell

    @torch.no_grad()
    def evaluate():
        net.eval()
        g = np.random.default_rng(12345)
        s = [tuple(float(x) for x in losses(va[i:i + 64], g)) for i in range(0, len(va), 64)]
        net.train()
        return float(np.mean([x[0] for x in s])), float(np.mean([x[1] for x in s]))

    e = evaluate()
    print(f"start: held-out stop BCE (weighted) {e[0]:.4f}  spell CE {e[1]:.3f}  {time.time() - t0:.0f}s", flush=True)
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(tr)
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            l1, l2 = losses(perm[s:s + a.batch], rng)
            opt.zero_grad()
            (l1 + l2).backward()
            opt.step()
        e = evaluate()
        print(f"epoch {ep}: held-out stop BCE (weighted) {e[0]:.4f}  spell CE {e[1]:.3f}  {time.time() - t0:.0f}s",
              flush=True)
    # ---- the hazard along held-out REAL lists, in a random order of their own spells: sharp here and flat on the
    # decoded fills means the fills drift off the lists' distribution; flat here too means the head is the problem ----
    net.eval()
    g = np.random.default_rng(999)
    early = exact = late = 0.0
    miss = []
    with torch.no_grad():
        for s in range(0, len(va), 64):
            ix = va[s:s + 64]
            order = []
            for j in ix:
                rest = sp[j].copy()
                rest[anchor[j]] -= 1
                order.append([anchor[j]] + list(g.permutation(np.repeat(np.arange(slots), rest.astype(np.int64)))))
            surv = torch.ones(len(ix), device=dev)
            counts = torch.zeros(len(ix), slots, device=dev)
            n_t = T(n_sp[ix])
            ev = torch.zeros(len(ix), device=dev)
            for k in range(1, int(n_sp[ix].max()) + 1):
                live = n_t >= k
                add = torch.tensor([o[k - 1] if k <= len(o) else 0 for o in order], device=dev)
                counts[torch.arange(len(ix), device=dev)[live], add[live]] += 1.0
                _, _, ctx = forward(counts)
                h = torch.sigmoid(stop(ctx, counts).squeeze(-1)) * live
                p_k = surv * h
                early += float(p_k[n_t > k].sum())
                exact += float(p_k[n_t == k].sum())
                ev += p_k * (n_t - k).clamp(min=0)
                surv = surv * (1 - h)
            late += float(surv.sum())
            miss += (ev / (1 - surv).clamp(min=1e-6)).tolist()
    net.train()
    print(f"held-out real lists, own spells in random order: P(stop exactly at the list's count) {exact / len(va):.3f}, "
          f"early {early / len(va):.3f}, never by then {late / len(va):.3f}; an early stop is "
          f"{np.mean(miss):.1f} spells short on average", flush=True)
    torch.save({"spell": net.state_dict(), "stop": head.state_dict(), "init": str(a.init), "args": vars(a)},
               a.out / "land_stop.pt")

    # ---- decode around the top anchors ----
    probs = list(csv.DictReader(open(a.probs, encoding="utf-8"), delimiter="\t"))[:a.anchors]
    sid = {n.lower(): i for i, n in enumerate(u.names)}
    anc = [sid[r["card"].lower()] for r in probs]
    B = len(anc) * a.builds
    a_of = np.repeat(np.arange(len(anc)), a.builds)
    counts = torch.zeros(B, slots, device=dev)
    counts[torch.arange(B, device=dev), T(np.array(anc)[a_of])] = 1.0
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    k_min, k_max = DECK - a.land_max, DECK - a.land_min
    hz = defaultdict(list)                                    # (anchor, k) -> hazards, for the curve
    net.eval()
    with torch.no_grad():
        for k in range(1, k_max + 1):
            logits, legal, ctx = forward(counts)
            h = torch.sigmoid(stop(ctx, counts).squeeze(-1))
            for b in range(B):
                if not bool(done[b]):
                    hz[(int(a_of[b]), k)].append(float(h[b]))
            st = (torch.rand(B, device=dev) < h) if k >= k_min else torch.zeros(B, dtype=torch.bool, device=dev)
            if k == k_max:
                st = torch.ones(B, dtype=torch.bool, device=dev)
            done = done | st
            if bool(done.all()):
                break
            share = torch.softmax(logits.masked_fill(~(legal & ~land_t), float("-inf")), -1)
            top = share.topk(a.topk, -1)
            pick = top.indices.gather(1, torch.multinomial(top.values, 1)).squeeze(1)
            counts[torch.arange(B, device=dev)[~done], pick[~done]] += 1.0
    k_built = counts.sum(-1).cpu().numpy().astype(np.int64)
    L_built = DECK - k_built
    L_real = (deck * land).sum(1)
    real_by = defaultdict(list)
    for j in range(len(ids)):
        real_by[int(anchor[j])].append(int(L_real[j]))
    with open(a.out / "builds.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("anchor\tbuild\tlands\tspells\n")
        cnt = counts.cpu().numpy()
        for b in range(B):
            nm = probs[a_of[b]]["card"]
            spells = "|".join(f"{int(cnt[b, j])} {u.names[j]}" for j in np.flatnonzero(cnt[b]))
            fh.write(f"{nm}\t{b % a.builds}\t{L_built[b]}\t{spells}\n")
            fh.flush()
    summary = []
    print(f"\nland counts, stop-decided fills (T=1, {a.builds} per anchor) vs the real lists with that anchor:")
    print(f"  {'anchor':28s} {'built mean':>10s} {'sd':>5s} {'range':>8s}  | {'real mean':>9s} {'sd':>5s} {'range':>8s}")
    for i, r in enumerate(probs):
        x = L_built[a_of == i]
        y = np.array(real_by[anc[i]] or [np.nan])
        summary.append(dict(anchor=r["card"], built=x.tolist(), real_mean=float(y.mean()), real_sd=float(y.std())))
        print(f"  {r['card'][:28]:28s} {x.mean():10.2f} {x.std():5.2f} {x.min():3d}-{x.max():<4d} | "
              f"{y.mean():9.2f} {y.std():5.2f} {int(np.nanmin(y)):3d}-{int(np.nanmax(y)):<4d}", flush=True)
    at_bound = int(((L_built == a.land_min) | (L_built == a.land_max)).sum())
    print(f"  {at_bound} of {B} fills ended at a bound ({a.land_min} or {a.land_max} lands)", flush=True)
    i0 = 0
    curve = [(k, float(np.mean(hz[(i0, k)]))) for k in range(k_min - 4, k_max + 1) if hz.get((i0, k))]
    print(f"  mean stop hazard by spells placed, {probs[i0]['card']}: "
          + " ".join(f"{k}:{p:.2f}" for k, p in curve), flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
