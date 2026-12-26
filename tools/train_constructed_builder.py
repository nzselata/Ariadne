"""Which 60 do real players build around an anchor? The imitation warm start of the constructed builder's land and
spell nets (tools/factored_build.Role) on a constructed format's real lists, at exactly the states
NetBuilder.buildConstructed queries them in. A constructed builder has NO mana net: its lands are one of the mana
teacher's options, picked by the option net (NetBuilder.chooseManaOption, trained by tools/mana_option_net.py), so
none is trained here.

Java builds a constructed 60 as: the anchor placed (one copy), then
  land   L ~ Gaussian(L_hat, sigma) over [CONSTRUCTED_LAND_MIN, CONSTRUCTED_LAND_MAX], L_hat = 60 x the land net's
         share on land slots + offset, queried with the anchor placed
  spell  60 - L - 1 spells, the spell net re-queried before every one with the spells placed so far
over the whole format as the pool (every card at its copy limit, basics at their cap). Each net imitates its own
decision on every real list (tools/cluster_archetypes.py's deck_anchors.tsv names each list's anchor):
  land   cross-entropy of the list's land count under the decode's own Gaussian
  spell  a random prefix of the list's spells (the anchor's copy always in it, so the fill is learned conditioned on
         it); the target is the REMAINING spells as a multiset -- a finished list has no order, so every remaining
         copy is an equally right next pick
The states are built by tools/draft_state.FactoredBuildBatcher.spell_state, the trainer's own mirror of Java's
BuilderNet.forward, so a net trained here is the function Java serves (the export carries parity cases).

Held out by LIST. Per epoch: each role's held-out loss, |L_hat - L|, and the share of the real list's spells a GREEDY
re-queried fill from the anchor rebuilds (the list's own land count given). Each role is saved at its best held-out
loss and exported (tools/export_builder_weights.py) as builder_<role>_cur.bin for land and spell. Resumes from <out>/train_state.pt.

    .venv\\Scripts\\python.exe -m tools.train_constructed_builder --init data/az/p7h \\
        --out data/constructed/std_frf_2015/builder/imit_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import factored_build as FB  # noqa: E402
from tools.cluster_archetypes import is_land, read_dck  # noqa: E402
from tools.draft_state import FactoredBuildBatcher, load_universe  # noqa: E402
from mtg_deckbuild.net import LAND_HEAD_MAX, LAND_HEAD_MIN  # noqa: E402

FMT = ROOT / "data" / "constructed" / "std_frf_2015"
DECK = 60                       # NetBuilder.CONSTRUCTED_DECK_SIZE
LAND_MIN, LAND_MAX = 16, 28     # NetBuilder.CONSTRUCTED_LAND_MIN / MAX defaults
TAB = chr(9)
ROLES = ("land", "spell")       # a constructed builder's nets; its lands come from the mana option net, not a mana net


def load_format(universe: Path, matrix: Path, code: str):
    """The format's universe and which of its slots are lands (the basics included)."""
    u = load_universe(universe, matrix)[code]
    land = is_land(u.names)
    land[u.n_cards:] = True                                  # the basics
    print(f"universe {code}: {u.n_cards} cards + {u.n_basics} basics, {int(land[:u.n_cards].sum())} non-basic "
          f"lands, static_dim {u.static_dim}", flush=True)
    return u, land


def load_lists(fmt: Path, u):
    """Every legal 60-card real list whose cards are all in the universe: ids, (lists, slots) copies, anchor slots."""
    sid = {n.lower(): i for i, n in enumerate(u.names)}
    legal_ids = {r["id"] for r in csv.DictReader(open(fmt / "decks.tsv", encoding="utf-8"), delimiter=TAB)
                 if not r["illegal"]}
    lists, skipped = [], []
    for r in csv.DictReader(open(fmt / "deck_anchors.tsv", encoding="utf-8"), delimiter=TAB):
        if r["id"] not in legal_ids:
            continue
        main = read_dck(fmt / "dck" / f"{r['id']}.dck")
        v = np.zeros(len(u.names), np.float32)
        bad = [c for c in main if c.lower() not in sid]
        if bad or sum(main.values()) != DECK or r["anchor"].lower() not in sid:
            skipped.append((r["id"], bad[:3], sum(main.values())))
            continue
        for c, q in main.items():
            v[sid[c.lower()]] += q
        lists.append((r["id"], v, sid[r["anchor"].lower()]))
    print(f"{len(lists)} lists; skipped {len(skipped)} (not 60 cards, or a card outside the universe): "
          f"{skipped[:5]}", flush=True)
    return [i for i, _, _ in lists], np.stack([v for _, v, _ in lists]), np.array([s for _, _, s in lists])


def base_state(u, dev) -> dict:
    """The parts of a builder state every constructed query shares: the format as the pool, self-play context."""
    stat = torch.from_numpy(u.statics).to(dev).unsqueeze(0)
    return dict(deck_static=stat, pool_static=stat, format_static=stat[:, :u.n_cards],
                skill=torch.ones(1, device=dev), is_traditional=torch.zeros(1, device=dev))


@torch.no_grad()
def land_readout(a, u, anchor, L_real, land_role, gauss, land_dist, anchor_counts) -> None:
    """Per top anchor: the land count each decode would draw at T=1 (mean, sd, its most likely count's probability),
    the categorical head's and the initial Gaussian's, against the real lists built around that anchor."""
    land_role.net.eval()
    rows = list(csv.DictReader(open(a.report_probs, encoding="utf-8"), delimiter=TAB))[:a.report_anchors]
    sid = {n.lower(): i for i, n in enumerate(u.names)}
    print(f"\nland count at T=1 after each anchor: {'this net':>22s} | {'initial Gaussian':>22s} | real lists", flush=True)
    for r in rows:
        if r["card"].lower() not in sid:
            continue                     # the ranking is another format's: its anchors outside this universe are skipped
        s0 = sid[r["card"].lower()]
        k = np.flatnonzero(anchor == s0)[:1]
        out = []
        for ro in (land_role, gauss):
            lp, _, sup = land_dist(ro, anchor_counts(k))
            p = lp[0].exp()
            m = float((p * sup).sum())
            sd = float(((p * (sup - m) ** 2).sum()).sqrt())
            out.append(f"{m:5.2f} sd {sd:4.2f} P(mode) {float(p.max()):.2f}")
        y = L_real[anchor == s0]
        print(f"  {r['card'][:32]:32s} {out[0]} | {out[1]} | {y.mean():5.2f} sd {y.std():4.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, required=True, help="holds builder_{land,spell}.pt")
    ap.add_argument("--fmt", type=Path, default=FMT)
    ap.add_argument("--universe", type=Path, default=FMT / "builder" / "draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=FMT / "builder" / "card_matrix.bin")
    ap.add_argument("--set", default="STD_FRF")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scalar-lr", type=float, default=1e-2, help="the land net's sigma and offset")
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--land-input", action="store_true",
                    help="the spell net reads the land count its spells are built for (DeckBuilderNet.land_proj), "
                         "trained on each list's own count")
    ap.add_argument("--land-head", action="store_true",
                    help="the land net decides the count with its categorical head (DeckBuilderNet.land_count_head), "
                         "trained by cross-entropy at each list's count")
    ap.add_argument("--report-probs", type=Path, default=ROOT / "checkpoints/anchor/anchor_v1.probs.tsv",
                    help="the anchor head's ranking: its top --report-anchors get a land-count readout at the end")
    ap.add_argument("--report-anchors", type=int, default=10)
    ap.add_argument("--also-fmt", action="append", default=[], metavar="DIR,UNIVERSE,CODE",
                    help="another format's real lists to train on too (all of them; held-out scores stay on --fmt's): "
                         "its folder, its universe file (read with --matrix) and its set code. Repeatable")
    ap.add_argument("--order", choices=("none", "coreness"), default="none",
                    help="coreness: train the spell net to decode a list IN ORDER, most core card first (each distinct "
                         "spell ranked by the share of its archetype's lists that play it, copies grouped): every "
                         "prefix is a list's first k copies and the target is the next one. A decode can then keep a "
                         "deck's first k cards and refill the rest around a forced card. none: the order-free target")
    ap.add_argument("--select-fmt", default="", metavar="DIR,UNIVERSE,CODE",
                    help="evaluate on this format's held-out lists every epoch and save every role at the epoch best "
                         "on half of them; the other half's score is reported (never trained on)")
    ap.add_argument("--link", action="store_true",
                    help="the spell net gets card-to-card link attention (mtg_deckbuild/link_attention.py): each candidate "
                         "attends over the deck so far and the finish-weighted field of its format-month, reading full "
                         "structural encodings plus the reference bias; zero-initialised, saved as link_spell.pt")
    ap.add_argument("--link-drop", default="",
                    help="reference kinds held out of the link bias AND the token features (comma-separated), to test "
                         "whether the attention learns that rule from data")
    ap.add_argument("--link-drop-is", default="",
                    help="IS-word prefixes held out of the link (comma-separated, e.g. fills:): with --link-drop, a rule "
                         "removed whole -- the references AND the words they match, from the bias and the features")
    ap.add_argument("--exclude-cards", default="",
                    help="leave out of every format every list that plays one of these cards (comma-separated names): "
                         "a zero-shot test of a pairing the training never saw")
    ap.add_argument("--link-d", type=int, default=64)
    ap.add_argument("--link-heads", type=int, default=4)
    ap.add_argument("--link-lr", type=float, default=1e-3, help="the link module's own learning rate (fresh weights)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print("args: " + " ".join(f"{k}={v}" for k, v in sorted(vars(a).items())), flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)

    excl = [c.strip().lower() for c in a.exclude_cards.split(",") if c.strip()]

    def lists(fmt_dir, u_):
        ids_, deck_, anchor_ = load_lists(fmt_dir, u_)
        if not excl:
            return ids_, deck_, anchor_
        cols = [i for i, n in enumerate(u_.names) if n.lower() in excl]
        keep = ~(deck_[:, cols] > 0).any(1) if cols else np.ones(len(ids_), bool)
        print(f"  {fmt_dir}: {int((~keep).sum())} lists play an excluded card and are left out", flush=True)
        return [i for i, k in zip(ids_, keep) if k], deck_[keep], anchor_[keep]

    u, land = load_format(a.universe, a.matrix, a.set)
    slots = len(u.names)
    ids, deck, anchor = lists(a.fmt, u)
    L_real = (deck * land).sum(1)
    held = rng.random(len(ids)) < a.holdout
    tr, va = np.flatnonzero(~held), np.flatnonzero(held)
    print(f"train {len(tr)}, held out {len(va)} lists; land counts {int(L_real.min())}..{int(L_real.max())}, "
          f"mean {L_real.mean():.2f}", flush=True)

    T = lambda x: torch.as_tensor(x, device=dev)
    lim = T(u.limits)
    land_t = T(land)
    deck_t = T(deck)
    base = base_state(u, dev)

    # *** EVERY FORMAT KEEPS ITS OWN UNIVERSE, POOL AND LISTS. *** A list is a choice among ITS format's legal cards, and
    # the net reads that pool as context, so a batch is drawn from one format and every loss reads that format's state
    # (use(fm) rebinds the names the losses read). Formats are weighted EQUALLY: the large formats are mostly near-
    # duplicate lists, so weighting by list count would mostly repeat a few archetypes.
    class Fmt:
        pass

    def core_order(fmt_dir, ids_, deck_, land_):
        """Each list's spell copies, most core first: distinct spells by the share of the list's archetype
        (deck_archetypes.tsv; the whole format for an outlier) that play them, then by copies, then by slot."""
        arch = {}
        p_ = Path(fmt_dir) / "deck_archetypes.tsv"
        if p_.exists():
            arch = {r["id"]: r["archetype"] for r in csv.DictReader(open(p_, encoding="utf-8"), delimiter=TAB)}
        has = deck_ > 0
        incl = {"*": has.mean(0)}
        groups = {}
        for i, d_id in enumerate(ids_):
            groups.setdefault(arch.get(d_id, "-1"), []).append(i)
        for a_, rows_ in groups.items():
            if a_ != "-1":
                incl[a_] = has[rows_].mean(0)
        seqs = []
        for i, d_id in enumerate(ids_):
            r_ = incl.get(arch.get(d_id, "-1"), incl["*"])
            sp_ = np.flatnonzero((deck_[i] > 0) & ~land_)
            order_ = sorted(sp_, key=lambda c: (-r_[c], -deck_[i, c], c))
            seqs.append(np.repeat(np.array(order_, np.int64), deck_[i, order_].astype(np.int64)))
        return seqs

    def bundle(name, u_, land_, ids_, deck_, anchor_, tr_, va_, fmt_dir=None):
        fm = Fmt()
        fm.seq = core_order(fmt_dir, ids_, deck_, land_) if a.order == "coreness" else None
        fm.name, fm.u, fm.land, fm.slots, fm.ids, fm.deck, fm.anchor = name, u_, land_, len(u_.names), ids_, deck_, anchor_
        fm.L_real = (deck_ * land_).sum(1)
        fm.tr, fm.va = tr_, va_
        fm.lim, fm.land_t, fm.deck_t, fm.base = T(u_.limits), T(land_), T(deck_), base_state(u_, dev)
        fm.queue = np.zeros(0, np.int64)
        fm.fmt_dir = Path(fmt_dir) if fmt_dir else None
        fm.link_data = fm.field_idx = fm.field_w = None
        return fm

    link = link_data = field_idx = field_w = None
    P = bundle(a.set, u, land, ids, deck, anchor, tr, va, a.fmt)
    seq = P.seq
    fmts = [P]
    for spec in a.also_fmt:
        d_, uni_, code_ = spec.split(",")
        u2, land2 = load_format(Path(uni_), a.matrix, code_)
        if u2.static_dim != u.static_dim:
            raise SystemExit(f"{code_}: static_dim {u2.static_dim} != {a.set}'s {u.static_dim}")
        ids2, deck2, anchor2 = lists(Path(d_), u2)
        fmts.append(bundle(code_, u2, land2, ids2, deck2, anchor2, np.arange(len(ids2)), np.zeros(0, np.int64), d_))
    if len(fmts) > 1:
        print("training formats (equal weight): " + ", ".join(f"{fm.name} {len(fm.tr)} lists" for fm in fmts),
              flush=True)

    def use(fm):
        nonlocal u, land, slots, ids, deck, anchor, L_real, lim, land_t, deck_t, base, seq, link_data, field_idx, field_w
        u, land, slots, ids, deck, anchor, seq = fm.u, fm.land, fm.slots, fm.ids, fm.deck, fm.anchor, fm.seq
        L_real, lim, land_t, deck_t, base = fm.L_real, fm.lim, fm.land_t, fm.deck_t, fm.base
        link_data, field_idx, field_w = fm.link_data, fm.field_idx, fm.field_w

    def take(fm, n):
        """The format's next n training lists, cycling through fresh permutations (a small format repeats)."""
        while len(fm.queue) < n:
            fm.queue = np.concatenate([fm.queue, rng.permutation(fm.tr)])
        ix, fm.queue = fm.queue[:n], fm.queue[n:]
        return ix
    roles = {r: FB.Role(r, a.init / f"builder_{r}.pt", u.static_dim, dev) for r in ROLES}
    if a.land_input:
        roles["spell"].net.enable_land_input()
    if a.land_head:
        roles["land"].net.enable_land_head()
    gauss = FB.Role("land", a.init / "builder_land.pt", u.static_dim, dev, trainable=False)   # the readout's baseline
    print(f"spell net reads the land count: {roles['spell'].net.land_input}", flush=True)
    # *** --select-fmt: THE EPOCH IS CHOSEN ON ANOTHER FORMAT'S LISTS, AND SCORED ON OTHERS OF THAT FORMAT. *** Its
    # held-out lists are the ones a run with it as --fmt holds out (same seed and share); every second one chooses the
    # epoch, the rest give the score that is reported, so the choice never sees the lists it is judged on.
    SEL = None
    if a.select_fmt:
        d3, uni3, code3 = a.select_fmt.split(",")
        u3, land3 = load_format(Path(uni3), a.matrix, code3)
        if u3.static_dim != u.static_dim:
            raise SystemExit(f"{code3}: static_dim {u3.static_dim} != {a.set}'s {u.static_dim}")
        ids3, deck3, anchor3 = lists(Path(d3), u3)
        held3 = np.flatnonzero(np.random.default_rng(a.seed).random(len(ids3)) < a.holdout)
        SEL = bundle(code3, u3, land3, ids3, deck3, anchor3, np.zeros(0, np.int64), held3, d3)
        SEL.pick, SEL.score = held3[0::2], held3[1::2]
        # *** A TRAINING FORMAT THAT ALSO CHOOSES THE EPOCH NEVER TRAINS ON THE LISTS THAT CHOOSE AND SCORE IT. ***
        for fm in fmts:
            if fm.name == code3:
                fm.tr = np.setdiff1d(fm.tr, held3)
                print(f"{code3} also trains: its {len(held3)} held-out lists left out, {len(fm.tr)} train", flush=True)
        print(f"epoch chosen on {code3}: {len(SEL.pick)} lists choose, {len(SEL.score)} score", flush=True)
    if a.link:
        from mtg_deckbuild import link_attention as LA
        drop = tuple(k for k in a.link_drop.split(",") if k)
        drop_is = tuple(k for k in a.link_drop_is.split(",") if k)
        # one token vocabulary and one kind axis over every training format's universe
        kinds = LA.kinds_of([list(fm.u.names) for fm in fmts], drop)
        linked = fmts + ([SEL] if SEL is not None else [])
        tokens_all = LA.token_df()
        keep = np.zeros(len(tokens_all), bool)
        for fm in linked:
            fm.link_data = LA.LinkData(list(fm.u.names), tokens_all, kinds, dev, drop, drop_is)
            if fm is not SEL:
                keep |= (fm.link_data.X != 0).any(0).cpu().numpy()
        tokens = [t for t, k in zip(tokens_all, keep) if k]
        for fm in linked:
            fm.link_data.X = fm.link_data.X[:, torch.as_tensor(keep, device=dev)]
        for fm in linked:
            fi, fw = LA.list_fields(fm.fmt_dir, fm.ids, fm.deck)
            fm.field_idx, fm.field_w = T(fi), T(fw)
            print(f"  link data {fm.name}: {len(fm.link_data.conjs)} conjunctions, "
                  f"{len(fm.link_data.missing)} slots not in the card dump {fm.link_data.missing[:3]}", flush=True)
        link = LA.LinkAttention(len(tokens), len(kinds), a.link_d, a.link_heads).to(dev)
        link_meta = {"tokens": tokens, "kinds": kinds, "d": a.link_d, "heads": a.link_heads, "drop": list(drop),
                     "drop_is": list(drop_is)}
        use(P)
        print(f"link attention: width {a.link_d}, heads {a.link_heads}, "
              f"{len(tokens)} tokens, {len(kinds)} reference kinds, dropped kinds {list(drop)}, "
              f"dropped IS words {list(drop_is)}", flush=True)
    opts = {}
    for r, ro in roles.items():
        groups = [{"params": ro._net_params() + ro.pick(), "lr": a.lr}]
        if ro.scalars():
            groups.append({"params": ro.scalars(), "lr": a.scalar_lr})
        if r == "spell" and link is not None:
            groups.append({"params": list(link.parameters()), "lr": a.link_lr})
        opts[r] = torch.optim.Adam(groups)
    state_path = a.out / "train_state.pt"
    ep0, best, sel_best = 0, {r: float("inf") for r in ROLES}, float("inf")
    if state_path.exists():
        s = torch.load(state_path, map_location=dev, weights_only=False)
        for r, ro in roles.items():
            ro.net.load_state_dict(s["nets"][r])
            if ro.log_sigma is not None:
                ro.log_sigma.data.fill_(s["sigma"])
                ro.land_offset.data.fill_(s["offset"])
            opts[r].load_state_dict(s["opts"][r])
        ep0, best = s["epoch"], s["best"]
        sel_best = s.get("sel_best", float("inf"))
        if link is not None:
            link.load_state_dict(s["link"])
        rng = np.random.default_rng(a.seed + 1000 * ep0)
        print(f"resumed {state_path} after epoch {ep0}", flush=True)
    land_ro = roles["land"]
    cand_l = T(np.arange(LAND_MIN, LAND_MAX + 1, dtype=np.float32))

    def forward(ro, counts, lm=None, ix=None, with_ctx=False):
        st = FactoredBuildBatcher.spell_state(base, lim if lm is None else lm, counts)
        fs = st.pop("format_static")
        extra = {"land_count": T(L_real[ix].astype(np.float32))} if ro.net.land_input else {}
        logits, _, ctx = ro.net(**st, format_ctx=ro.net.encode_format(fs[:1]), return_ctx=True, **extra)
        if link is not None and ro is roles["spell"]:
            if ix is None:
                raise ValueError("the spell net with link attention needs the lists (ix) to read their fields")
            ii = T(np.asarray(ix))
            logits = logits + link(link_data, counts, field_idx[ii], field_w[ii])
        return (logits, st["cand_legal"], ctx) if with_ctx else (logits, st["cand_legal"])

    head_counts = T(np.arange(LAND_HEAD_MIN, LAND_HEAD_MAX + 1, dtype=np.float32))

    def land_dist(ro, counts):
        """log P(L) over cand_l (the Gaussian decode) or over the head's counts (the categorical one), and E[L]."""
        logits, legal, ctx = forward(ro, counts, with_ctx=True)
        if ro.net.land_head:
            lp = torch.log_softmax(ro.net.land_count_head(ctx), -1)
            return lp, (lp.exp() * head_counts).sum(-1), head_counts
        p = torch.softmax(logits.masked_fill(~legal, float("-inf")), -1)
        lhat = (p * land_t).sum(-1) * DECK + ro.land_offset
        d = (cand_l.unsqueeze(0) - lhat.unsqueeze(1)) / torch.exp(ro.log_sigma)
        return torch.log_softmax(-0.5 * d * d, -1), lhat, cand_l

    def anchor_counts(ix):
        c = torch.zeros(len(ix), slots, device=dev)
        c[torch.arange(len(ix), device=dev), T(anchor[ix])] = 1.0
        return c

    def land_loss(ix):
        lp, lhat, support = land_dist(land_ro, anchor_counts(ix))
        lo, hi = int(support[0]), int(support[-1])
        tgt = T(np.clip(L_real[ix], lo, hi) - lo).long()
        return -lp.gather(1, tgt.unsqueeze(1)).mean(), (lhat - T(L_real[ix])).abs().mean()

    def spell_prefix(ix, g):
        """The state and its target distribution. Order-free: the anchor's copy plus a uniformly sized random part of
        the rest of each list's spells, the target every remaining copy. --order: the list's first k copies (k >= 1),
        the target the next copy in its order."""
        sp = deck[ix] * ~land
        out = np.zeros_like(sp)
        if seq is not None:
            tgt = np.zeros_like(sp)
            for i, k in enumerate(ix):
                s_ = seq[k]
                n = int(g.integers(1, len(s_)))
                np.add.at(out[i], s_[:n], 1)
                tgt[i, s_[n]] = 1
            return T(out), T(tgt)
        for i, k in enumerate(ix):
            rest = sp[i].copy()
            rest[anchor[k]] -= 1
            copies = np.repeat(np.arange(slots), rest.astype(np.int64))
            n = int(g.integers(0, len(copies)))              # at least one spell left to pick
            out[i, anchor[k]] = 1
            np.add.at(out[i], g.choice(copies, n, replace=False), 1)
        q = np.clip(sp - out, 0, None)
        return T(out), T(q)

    def spell_loss(ix, g):
        prefix, q = spell_prefix(ix, g)
        logits, legal = forward(roles["spell"], prefix, ix=ix)
        grp = legal & ~land_t
        lp = torch.log_softmax(logits.masked_fill(~grp, float("-inf")), -1)
        q = q / q.sum(-1, keepdim=True)
        return -(q * lp.clamp(min=-1e4)).sum(-1).mean()

    @torch.no_grad()
    def greedy_spells(ix):
        """NetBuilder.apportionRequery at T=0 from the anchor, for each list's own spell count: the share of its real
        spells rebuilt."""
        counts = anchor_counts(ix)
        sp = deck_t[T(ix)] * ~land_t
        need = sp.sum(-1) - 1
        for step in range(int(need.max())):
            logits, legal = forward(roles["spell"], counts, ix=ix)
            k = logits.masked_fill(~(legal & ~land_t), float("-inf")).argmax(-1)
            go = (step < need).float()
            counts[torch.arange(len(ix), device=dev), k] += go
        return float(torch.minimum(counts, sp).sum() / sp.sum())

    @torch.no_grad()
    def refill(ix, k0):
        """--order: keep each list's first k0 copies and refill greedily to its own spell count: the share of the REST
        of its spells the refill rebuilds."""
        counts = torch.zeros(len(ix), slots, device=dev)
        for i, k in enumerate(ix):
            for c in seq[k][:k0]:
                counts[i, int(c)] += 1
        start = counts.clone()
        sp = deck_t[T(ix)] * ~land_t
        need = sp.sum(-1) - start.sum(-1)
        for step in range(int(need.max())):
            logits, legal = forward(roles["spell"], counts, ix=ix)
            kk = logits.masked_fill(~(legal & ~land_t), float("-inf")).argmax(-1)
            counts[torch.arange(len(ix), device=dev), kk] += (step < need).float()
        rest = (sp - start).clamp(min=0)
        return float(torch.minimum(counts - start, rest).sum() / rest.sum())

    @torch.no_grad()
    def evaluate(fm=None, idx=None):
        """Held-out losses on fm's lists idx (default: --fmt's held-out lists)."""
        fm = P if fm is None else fm
        va_ = fm.va if idx is None else idx
        use(fm)
        for ro in roles.values():
            ro.net.eval()
        if link is not None:
            link.eval()
        g = np.random.default_rng(12345)
        out = {"land": [], "land_mae": [], "spell": []}
        for s in range(0, len(va_), 64):
            ix = va_[s:s + 64]
            l_, mae = land_loss(ix)
            out["land"].append(float(l_)); out["land_mae"].append(float(mae))
            out["spell"].append(float(spell_loss(ix, g)))
        res = {k: float(np.mean(v)) for k, v in out.items()}
        res["greedy_rebuild"] = float(np.mean([greedy_spells(va_[s:s + 64]) for s in range(0, len(va_), 64)]))
        if seq is not None:
            for k0 in (8, 16):
                res[f"refill{k0}"] = float(np.mean([refill(va_[s:s + 64], k0) for s in range(0, len(va_), 64)]))
        for ro in roles.values():
            ro.net.train()
        if link is not None:
            link.train()
        use(P)
        return res


    def report(ep, res, dt):
        print(f"epoch {ep}: held-out land CE {res['land']:.3f} (|L_hat - L| {res['land_mae']:.2f}, sigma "
              f"{float(torch.exp(land_ro.log_sigma)):.2f})  spell CE {res['spell']:.3f}  "
              f"greedy rebuilds {res['greedy_rebuild']:.3f} of the real spells"
              + (f"  refill from 8 / 16: {res['refill8']:.3f} / {res['refill16']:.3f}" if "refill8" in res else "")
              + f"  {dt:.0f}s", flush=True)

    if ep0 == 0:
        report(0, evaluate(), time.time() - t0)
    log = open(a.out / "epochs.jsonl", "a", encoding="utf-8")
    for ep in range(ep0 + 1, a.epochs + 1):
        t1 = time.time()
        if len(fmts) == 1:
            perm = rng.permutation(tr)
            batches = [(P, perm[s:s + a.batch]) for s in range(0, len(perm) - a.batch + 1, a.batch)]
        else:
            batches = []
            for _ in range(sum(len(fm.tr) for fm in fmts) // a.batch):
                fm = fmts[int(rng.integers(len(fmts)))]
                batches.append((fm, take(fm, a.batch)))
        for fm, ix in batches:
            use(fm)
            for r, fn in (("land", lambda: land_loss(ix)[0]), ("spell", lambda: spell_loss(ix, rng))):
                loss = fn()
                opts[r].zero_grad()
                loss.backward()
                opts[r].step()
        res = evaluate()
        report(ep, res, time.time() - t1)
        rec = {"epoch": ep, **res}
        if SEL is not None:
            rp, rs = evaluate(SEL, SEL.pick), evaluate(SEL, SEL.score)
            print(f"  {SEL.name}: choosing half spell CE {rp['spell']:.3f}; scoring half spell CE {rs['spell']:.3f}, "
                  f"greedy rebuilds {rs['greedy_rebuild']:.3f}", flush=True)
            rec.update({f"sel_pick_{k}": v for k, v in rp.items()})
            rec.update({f"sel_score_{k}": v for k, v in rs.items()})
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if SEL is not None:
            if rp["spell"] < sel_best:
                sel_best = rp["spell"]
                for r, ro in roles.items():
                    ro.save(FB.role_path(a.out, r), u.static_dim)
                if link is not None:
                    torch.save({**link_meta, "state": link.state_dict()}, a.out / "link_spell.pt")
                print(f"  saved all roles (best on {SEL.name}'s choosing half): scoring half spell CE "
                      f"{rs['spell']:.3f}, greedy rebuilds {rs['greedy_rebuild']:.3f}", flush=True)
        else:
            for r, ro in roles.items():
                if res[r] < best[r]:
                    best[r] = res[r]
                    ro.save(FB.role_path(a.out, r), u.static_dim)
                    if r == "spell" and link is not None:
                        torch.save({**link_meta, "state": link.state_dict()}, a.out / "link_spell.pt")
                    print(f"  saved {r} (best held-out)", flush=True)
        torch.save({"epoch": ep, "best": best, "sel_best": sel_best, "nets": {r: ro.net.state_dict() for r, ro in roles.items()},
                    "opts": {r: o.state_dict() for r, o in opts.items()},
                    "sigma": float(land_ro.log_sigma.detach()), "offset": float(land_ro.land_offset.detach()),
                    "link": None if link is None else link.state_dict()},
                   state_path)
    log.close()
    land_readout(a, u, anchor, L_real, roles["land"], gauss, land_dist, anchor_counts)
    for r in ROLES:
        subprocess.run([sys.executable, "-m", "tools.export_builder_weights", "--model", str(FB.role_path(a.out, r)),
                        "--out", str(a.out / f"builder_{r}_cur.bin")], check=True)
    print(f"exported builder_{{land,spell}}_cur.bin to {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
