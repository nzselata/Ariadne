"""Does a card encoder trained only on which cards real decks played (every pre-THS constructed format) rank cards it
never saw -- and FRF Standard's cards, a format it never saw -- the way their players did?

DATA: tools/build_history_corpus (data/decklists/history): each deck's main deck, format family and era (the legality
snapshot it was played under), and each era's legal pool. A card's input is its feature vector (card_values.
card_features: Forge's script parse plus the structured cost / colour / type / body vector), standardised; the
encoder never sees a card's identity, so it applies to any card with features.

OBJECTIVE, CARD VS CARD: an anchor card a of deck D (format family f) is pulled toward another card p of D, and away
from negatives of two kinds:
    played    cards played in OTHER decks of the same era: good enough for the format, no synergy with a
    unplayed  cards legal in the era that no deck of it played: not good enough
    affinity(a, x | f) = cos(z(a, f), z(x, f)) / temperature, z = the card's embedding through its format's
softmax cross-entropy over (p, negatives); a negative that is in D is masked. Never card vs deck: no deck summary
enters the loss.
LADDER (a readout, not trained): z_x . (mean z of the cards played in a format - mean z of its legal cards nothing
played).

HELD-OUT CARDS: a fifth of the cards (by name hash) are never a target, a negative, or in a context. Scored every
--eval-every steps, flushed to <out>/eval.tsv:
    auc_held / auc_train   per era, the ladder's AUC of played vs legal-unplayed cards, pooled over eras
    rank_held              in decks holding a held-out card, its percentile among the era's legal cards by mean
                           affinity to the deck's other cards
    frf_spearman           FRF Standard (a format the corpus ends before): the Standard ladder against each legal
                           card's share of the FRF decks on disk that play it
The net with the best auc_held + rank_held is kept (<out>/best.pt) and its FRF ladder written (<out>/frf_ladder.tsv).
The step is compiled through mtg_az/train_speed; every per-card read is F.embedding.

EXPORT (--export-z DIR): a trained run's card vectors for the builder, from its recorded config (DIR/run_config.json)
and DIR/best.pt, nothing trained: DIR/z_standard.npy (one unit row per card, its Standard-family z) and
DIR/z_names.txt (the rows' card names). The FRF ladder is recomputed from them and must equal DIR/frf_ladder.tsv: the
features are rebuilt exactly as in training (standardisation and the PCA over the same cards), and a mismatch means
they were not. (--export-z checkpoints/card_embedding/cc_pca512_fh_bal)

    .venv\\Scripts\\python.exe -m tools.train_card_embedding --out checkpoints/card_embedding/ce1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes", "snow-covered plains", "snow-covered island",
          "snow-covered swamp", "snow-covered mountain", "snow-covered forest", "unknown card"}
FAMILIES = ("Standard", "Block", "Extended", "Modern", "Legacy", "Vintage")
FRF_SNAPSHOT = "Standard (FRF)"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load(corpus: Path):
    decks = []
    for r in csv.DictReader(open(corpus / "decks.tsv", encoding="utf-8"), delimiter="\t"):
        main = {}
        for x in r["main"].split(";"):
            if x:
                n, q = x.rsplit(":", 1)
                if n.lower() not in BASICS:
                    main[n.lower()] = main.get(n.lower(), 0) + int(q)
        if main and r["family"] in FAMILIES:
            decks.append((r["family"], r["snapshot"] or f"{r['family']}?", main))
    pools = {}
    for r in csv.DictReader(open(corpus / "pools.tsv", encoding="utf-8"), delimiter="\t"):
        pools[r["snapshot"]] = {c.lower() for c in r["cards"].split(";") if c and c.lower() not in BASICS}
    return decks, pools


def frf_test() -> tuple[set[str], dict[str, float]]:
    """FRF Standard's legal pool (Forge's archived snapshot) and each card's share of the merged FRF decks on disk."""
    from tools.extract_decklists import card_sets, snapshots
    from tools.merge_constructed_decks import norm
    snap = next(r for r in snapshots()["Standard"] if r[1] == FRF_SNAPSHOT)
    sets, _ = card_sets()
    from tools.build_history_corpus import forge_names
    names = forge_names()
    pool = {names[k].lower() for k, ss in sets.items() if ss & snap[2] and k in names} - {b.lower() for b in snap[3]}
    pool -= BASICS
    n, cnt = 0, Counter()
    for p in (ROOT / "data/constructed/std_frf_2015/dck").glob("*.dck"):
        main, cur = set(), False
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("["):
                cur = line == "[Main]"
                continue
            if cur and line.strip():
                main.add(line.split(" ", 1)[1].strip().lower())
        n += 1
        cnt.update(main & pool)
    return pool, {c: cnt[c] / max(n, 1) for c in pool}


def main() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from mtg_az import train_speed
    from tools import card_values as cv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/decklists/history")
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts_fx.jsonl")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--export-z", type=Path, default=None,
                    help="write a trained run's Standard card vectors (see EXPORT) instead of training")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--neg-played", type=int, default=64)
    ap.add_argument("--neg-unplayed", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=0.1, help="the cosine affinity's temperature")
    ap.add_argument("--script-dropout", type=float, default=0.0,
                    help="dropout on the script block's input columns (each card's, each step), so no single script "
                         "token can identify a card; the structured columns (cost, colours, types, body) are untouched")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES),
                    help="train on these format families' decks only (their eras give the negatives)")
    ap.add_argument("--family-heads", action="store_true",
                    help="a separate projection per format family: each family judges a card in its own space")
    ap.add_argument("--balance-families", action="store_true",
                    help="sample decks so every format family contributes equally (else every deck equally)")
    ap.add_argument("--script-pca", type=int, default=0,
                    help="replace the script block by its top this-many principal components (fit on every card's "
                         "script vector, no deck data); 0 keeps the block whole")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=6, help="evals without a better held-out score before stopping")
    ap.add_argument("--held-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    train_speed.add_args(ap)
    a = ap.parse_args()
    export = a.export_z
    if export is not None:
        # the run's own recorded flags, never retyped ones
        cfg = json.loads((export / "run_config.json").read_text(encoding="utf-8"))
        argv = []
        for k, v in cfg.items():
            if k in ("export_z", "out"):
                continue
            act = next(x for x in ap._actions if x.dest == k)
            if act.nargs == 0:
                if v == "True":
                    argv.append(act.option_strings[0])
            elif v != "None":
                if act.nargs in ("+", "*"):           # a list flag is recorded as its Python repr
                    import ast as _ast
                    argv += [act.option_strings[0], *map(str, _ast.literal_eval(v))]
                else:
                    argv += [act.option_strings[0], v]
        a = ap.parse_args(argv)
        a.out, a.export_z = export, export
    elif a.out is None:
        raise SystemExit("--out is required to train")
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1),
                                               encoding="utf-8")
    log("train_card_embedding: " + json.dumps({k: str(v) for k, v in vars(a).items()}))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    decks, pools = load(a.corpus)
    decks = [d for d in decks if d[0] in a.families]
    frf_pool, frf_rate = frf_test()
    names = sorted({c for _, _, m in decks for c in m} | set().union(*pools.values()) | frf_pool)
    idx = {c: i for i, c in enumerate(names)}
    C = len(names)
    feats = cv.card_features(names, a.scripts)
    S = np.stack([feats[c] for c in names]).astype(np.float32)
    keep = S.std(0) > 1e-9
    S = (S[:, keep] - S[:, keep].mean(0)) / S[:, keep].std(0)
    from mtg_deckbuild.card_features import STRUCTURED_DIM
    d_script = int(keep[:len(keep) - STRUCTURED_DIM].sum())      # card_features puts the script vector first
    if a.script_pca > 0:
        # *** A FROZEN BOTTLENECK, FIT WITHOUT A SINGLE DECK. *** The script block is replaced by its top principal
        # components over every card's (standardised) script vector; no play data shapes them, so they cannot encode
        # which cards were played. A token on few cards carries little shared variance and may fall outside the
        # components: the logged share of each rare token's variance that survives says how much was squashed.
        X = S[:, :d_script].astype(np.float64)
        w, V = np.linalg.eigh(X.T @ X)
        V = V[:, ::-1][:, :a.script_pca]
        P = X @ V
        kept_var = (P ** 2).sum() / (X ** 2).sum()
        recon = P @ V.T
        nz = (np.abs(S[:, :d_script]) > 0).sum(0)
        on = np.abs(X) > 1e-9
        share = lambda cols: float(((recon[:, cols] * X[:, cols])[on[:, cols]]).sum()
                                   / max((X[:, cols] ** 2)[on[:, cols]].sum(), 1e-12))
        rare = np.flatnonzero(nz <= 10)
        common = np.flatnonzero(nz >= 100)
        log(f"script PCA {a.script_pca}: {kept_var:.1%} of the script block's variance kept; on the cards that hold "
            f"them, tokens on <=10 cards keep {share(rare):.1%}, tokens on >=100 cards keep {share(common):.1%}")
        P = (P - P.mean(0)) / np.maximum(P.std(0), 1e-9)
        S = np.concatenate([P, S[:, d_script:]], 1).astype(np.float32)
        d_script = a.script_pca
    held = np.array([zlib.crc32(c.encode()) % 1000 < a.held_frac * 1000 for c in names])
    log(f"{len(decks)} decks, {len(pools)} eras, {C} cards x {S.shape[1]} features; {held.sum()} held out")

    # ---- tensors: decks (held-out cards removed from every list), eras' played and unplayed pools ----
    era_ids = {e: i for i, e in enumerate(sorted({e for _, e, _ in decks}))}
    fam_ids = {f: i for i, f in enumerate(FAMILIES)}
    M = max(len(m) for _, _, m in decks)
    D_ids = np.full((len(decks), M), C, np.int64)
    D_q = np.zeros((len(decks), M), np.float32)
    D_fam = np.zeros(len(decks), np.int64)
    D_era = np.zeros(len(decks), np.int64)
    played = defaultdict(set)
    held_in = []                                    # (deck, held-out card) for rank_held
    for k, (fam, era, m) in enumerate(decks):
        D_fam[k], D_era[k] = fam_ids[fam], era_ids[era]
        j = 0
        for c, q in m.items():
            played[era].add(c)
            if held[idx[c]]:
                held_in.append((k, idx[c]))
                continue
            D_ids[k, j], D_q[k, j] = idx[c], q
            j += 1
    def padded(lists):
        L = max(1, max(len(x) for x in lists))
        out = np.full((len(lists), L), C, np.int64)
        n = np.zeros(len(lists), np.int64)
        for i, x in enumerate(lists):
            out[i, :len(x)] = x
            n[i] = len(x)
        return out, n
    eras = sorted(era_ids, key=era_ids.get)
    P_lists = [[idx[c] for c in sorted(played[e]) if not held[idx[c]]] for e in eras]
    U_lists = [[idx[c] for c in sorted(pools.get(e, set()) - played[e]) if c in idx and not held[idx[c]]] for e in eras]
    P_ids, P_n = padded(P_lists)
    U_ids, U_n = padded(U_lists)
    has_cards = (D_ids < C).sum(1) >= 2
    train_decks = np.flatnonzero(has_cards & (U_n[D_era] > 0))
    log(f"{len(train_decks)} decks train (>= 2 cards left, an era with unplayed cards); "
        f"{len(held_in)} (deck, held-out card) pairs scored")
    T = lambda x: torch.as_tensor(x, device=dev)
    St = T(np.concatenate([S, np.zeros((1, S.shape[1]), np.float32)]))     # row C: padding
    D_ids_t, D_q_t, D_fam_t, D_era_t = T(D_ids), T(D_q), T(D_fam), T(D_era)
    P_ids_t, P_n_t, U_ids_t, U_n_t = T(P_ids), T(P_n), T(U_ids), T(U_n)

    class Net(nn.Module):
        """A card's embedding from its features alone (script block under --script-dropout), then through its FORMAT:
        z(card, family) = normalise(MLP([enc(features), family])). Two cards' affinity in a family is the cosine of
        their z, over --temperature."""
        def __init__(self):
            super().__init__()
            h, d = a.hidden, a.dim
            self.enc = nn.Sequential(nn.Linear(S.shape[1], h), nn.GELU(), nn.Dropout(a.dropout), nn.Linear(h, h),
                                     nn.GELU(), nn.Linear(h, d))
            self.fam = nn.Embedding(len(FAMILIES), d)
            n_heads = len(FAMILIES) if a.family_heads else 1
            self.proj = nn.ModuleList(nn.Sequential(nn.Linear(2 * d, h), nn.GELU(), nn.Linear(h, d))
                                      for _ in range(n_heads))
            self.drop_script = nn.Dropout(a.script_dropout)

        def cards(self, S_):
            if a.script_dropout > 0:
                S_ = torch.cat([self.drop_script(S_[:, :d_script]), S_[:, d_script:]], 1)
            return self.enc(S_)

        def z(self, E, fam, ids):
            """fam broadcastable to ids' shape -> (*ids.shape, d) unit vectors.
            *** WITH --family-heads EACH FAMILY HAS ITS OWN SPACE. *** A card can sit among the played cards in
            Standard and far from them in Legacy: Legacy's "not good enough" lands on Legacy's projection, not on the
            card. Every head runs on every row and the row's own is picked by a one-hot sum (no data-dependent
            indexing, so the step still compiles)."""
            fam = fam.expand_as(ids)
            x = torch.cat([F.embedding(ids, E), F.embedding(fam, self.fam.weight)], -1)
            if len(self.proj) == 1:
                return F.normalize(self.proj[0](x), dim=-1)
            out = torch.stack([p(x) for p in self.proj], 0)
            pick = F.one_hot(fam, len(self.proj)).to(out.dtype).movedim(-1, 0).unsqueeze(-1)
            return F.normalize((out * pick).sum(0), dim=-1)

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def loss_fn(St_, fam, anchor, cand, bad):
        """CARD VS CARD: the anchor's affinity to a card of its own deck (column 0) against cards played in other
        decks of the era and cards legal in the era that nothing played; a candidate in the anchor's deck is masked."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            E = net.cards(St_)
            za = net.z(E, fam, anchor)                                   # (B, d)
            zc = net.z(E, fam[:, None], cand)                            # (B, K, d)
            s = ((zc * za[:, None]).sum(-1) / a.temperature).float()
        s = s.masked_fill(bad, -1e4)
        return F.cross_entropy(s, torch.zeros(len(s), dtype=torch.long, device=s.device))

    step_fn = train_speed.compiled(loss_fn, enabled=a.compile, name="card embedding step")
    B, K1, K2 = a.batch, a.neg_played, a.neg_unplayed
    tr_t = T(train_decks)
    fam_count = np.bincount(D_fam[train_decks], minlength=len(FAMILIES))
    w_np = 1.0 / fam_count[D_fam[train_decks]] if a.balance_families else np.ones(len(train_decks))
    tr_w = T((w_np / w_np.sum()).astype(np.float32))

    def batch():
        dk = tr_t[torch.multinomial(tr_w, B, replacement=True)]
        ids = D_ids_t[dk]
        valid = (ids < C).float()
        a_slot = torch.multinomial(valid, 1)
        p_slot = torch.multinomial(valid.scatter(1, a_slot, 0.0), 1)       # every train deck holds >= 2 cards
        anchor, pos = ids.gather(1, a_slot).squeeze(1), ids.gather(1, p_slot)
        er = D_era_t[dk]
        pn = P_ids_t[er].gather(1, (torch.rand(B, K1, device=dev) * P_n_t[er, None]).long())
        un = U_ids_t[er].gather(1, (torch.rand(B, K2, device=dev) * U_n_t[er, None]).long()
                                .clamp_max(U_n_t[er, None] - 1).clamp_min(0))
        cand = torch.cat([pos, pn, un], 1)
        bad = (cand[:, 1:, None] == ids[:, None, :]).any(-1)
        bad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), bad], 1)
        return D_fam_t[dk], anchor, cand, bad

    # ---- evaluation: readouts of the pairwise embedding; nothing here trains ----
    # LADDER(x, family or era) = z_x . (mean z of the cards played there - mean z of the legal cards nothing played
    # there): how much closer a card sits to what was played than to what was passed over.
    frf_cards = np.array([idx[c] for c in sorted(frf_pool)])
    frf_y = np.array([frf_rate[c] for c in sorted(frf_pool)])
    era_fam = {e: fam_ids[next(f for f, ee, _ in decks if ee == e)] for e in eras}
    trainable = ~held

    def auc(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return None, 0
        allv = np.concatenate([pos, neg])
        r = allv.argsort().argsort() + 1
        return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), len(pos) * len(neg)

    def rankdata(x):
        # tied values share their average rank (most FRF cards have share 0; position-broken ties bias the score)
        from scipy.stats import rankdata
        return rankdata(x)

    @torch.no_grad()
    def evaluate():
        net.eval()
        E = net.cards(St).float()
        allc = T(np.arange(C))
        Z = {f: net.z(E, T(np.array(i)), allc).cpu().numpy() for f, i in fam_ids.items()}
        out = {}
        for name, mask in (("held", held), ("train", ~held)):
            num = den = 0.0
            for e in eras:
                Zf = Z[FAMILIES[era_fam[e]]]
                pl_ids = [idx[c] for c in played[e] if trainable[idx[c]]]
                un_ids = [idx[c] for c in pools.get(e, set()) - played[e] if c in idx and trainable[idx[c]]]
                pool = [idx[c] for c in pools.get(e, set()) if c in idx and mask[idx[c]]]
                if not pool or not pl_ids or not un_ids:
                    continue
                lad = Zf[pool] @ (Zf[pl_ids].mean(0) - Zf[un_ids].mean(0))
                pl = np.array([names[i] in played[e] for i in pool])
                v, w = auc(lad[pl], lad[~pl])
                if v is not None:
                    num, den = num + v * w, den + w
            out[f"auc_{name}"] = num / den if den else float("nan")
        sel = rng.choice(len(held_in), size=min(2000, len(held_in)), replace=False) if held_in else []
        pct = []
        for j in sel:
            k, c = held_in[j]
            e = decks[k][1]
            Zf = Z[FAMILIES[D_fam[k]]]
            ctx = D_ids[k][D_ids[k] < C]
            pool = np.array(sorted({idx[x] for x in pools.get(e, set()) if x in idx} | {c}))
            s_ = Zf[pool] @ Zf[ctx].mean(0)
            pct.append((s_ < s_[np.searchsorted(pool, c)]).mean())
        out["rank_held"] = float(np.mean(pct)) if pct else float("nan")
        Zs = Z["Standard"]
        std_eras = [e for e in eras if FAMILIES[era_fam[e]] == "Standard"]
        pl_s = sorted({idx[c] for e in std_eras for c in played[e] if trainable[idx[c]]})
        un_s = sorted({idx[c] for e in std_eras for c in pools.get(e, set()) - played[e] if c in idx
                       and trainable[idx[c]]} - set(pl_s))
        lad = Zs[frf_cards] @ (Zs[pl_s].mean(0) - Zs[un_s].mean(0))
        out["frf_spearman"] = float(np.corrcoef(rankdata(lad), rankdata(frf_y))[0, 1])
        net.train()
        return out, lad

    if export is not None:
        ck = torch.load(export / "best.pt", map_location="cpu", weights_only=False)
        assert list(ck["names"]) == names, "the card list differs from the one the run trained on"
        assert np.array_equal(np.asarray(ck["keep"]), keep), "the feature columns differ from the run's"
        net.load_state_dict(ck["net"])
        _, lad = evaluate()
        want = {r["card"]: float(r["power"]) for r in csv.DictReader(open(export / "frf_ladder.tsv", encoding="utf-8"),
                                                                       delimiter="\t")}
        got = {names[frf_cards[j]]: float(lad[j]) for j in range(len(frf_cards))}
        worst = max(abs(got[c] - want[c]) for c in want)
        log(f"export: FRF ladder recomputed for {len(want)} cards, largest difference {worst:.2e}")
        if worst > 1e-3:
            raise SystemExit("export: the recomputed ladder does not match the run's: features were not rebuilt exactly")
        net.eval()
        with torch.no_grad():
            Zs = net.z(net.cards(St).float(), T(np.array(fam_ids["Standard"])), T(np.arange(C))).cpu().numpy()
        np.save(export / "z_standard.npy", Zs.astype(np.float32))
        # every family's space too: a card's standing across formats (Bolt in Standard, Modern and Legacy; Incinerate
        # in Standard only) is read from all of them
        with torch.no_grad():
            for fam, fi in fam_ids.items():
                Zf = net.z(net.cards(St).float(), T(np.array(fi)), T(np.arange(C))).cpu().numpy()
                np.save(export / f"z_{fam.lower()}.npy", Zf.astype(np.float32))
        # the encoder's input as well (the frozen PCA of the script block, then the structured columns): the same
        # features with nothing learned from decks, read by the builder as card_values.embedding_features(.., "x_input")
        np.save(export / "x_input.npy", S.astype(np.float32))
        (export / "z_names.txt").write_text("".join(n + "\n" for n in names), encoding="utf-8")
        log(f"export: {C} cards x {Zs.shape[1]} -> {export / 'z_standard.npy'}")
        return

    ev_path = a.out / "eval.tsv"
    ev = open(ev_path, "a", encoding="utf-8", newline="\n")
    if ev.tell() == 0:
        ev.write("step\tloss\tauc_held\tauc_train\trank_held\tfrf_spearman\tsec\n")
        ev.flush()
    best, since, run_loss, t0 = -1.0, 0, 0.0, time.time()
    net.train()
    for step in range(1, a.steps + 1):
        fam, anchor, cand, bad = batch()
        loss = step_fn(St, fam, anchor, cand, bad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run_loss += float(loss) if step % 50 == 0 else 0.0
        if step % a.eval_every:
            continue
        m, lad = evaluate()
        ev.write(f"{step}\t{run_loss / (a.eval_every / 50):.4f}\t{m['auc_held']:.4f}\t{m['auc_train']:.4f}\t"
                 f"{m['rank_held']:.4f}\t{m['frf_spearman']:.4f}\t{time.time() - t0:.0f}\n")
        ev.flush()
        log(f"step {step}: loss {run_loss / (a.eval_every / 50):.4f}  ladder AUC held {m['auc_held']:.4f} / train "
            f"{m['auc_train']:.4f}  held card rank {m['rank_held']:.4f}  FRF spearman {m['frf_spearman']:+.4f}")
        run_loss = 0.0
        score = m["auc_held"] + m["rank_held"]
        if score > best + 1e-4:
            best, since = score, 0
            torch.save({"net": net.state_dict(), "names": names, "keep": keep, "step": step, "metrics": m},
                       a.out / "best.pt")
            order = np.argsort(-lad)
            with open(a.out / "frf_ladder.tsv", "w", encoding="utf-8", newline="\n") as f:
                f.write("rank\tcard\tpower\tfrf_share\n")
                for r, j in enumerate(order, 1):
                    f.write(f"{r}\t{names[frf_cards[j]]}\t{lad[j]:.4f}\t{frf_y[j]:.4f}\n")
        else:
            since += 1
            if since >= a.patience:
                log(f"stopping: {since} evals without a better held-out score")
                break
    log(f"done; best held-out score {best:.4f}")


if __name__ == "__main__":
    main()
