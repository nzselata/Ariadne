"""How much mana is a card's effect worth, and how much does the card really cost? Learned from which cards exist, when
they were printed, and which formats played them.

Two numbers per card, both in mana:
    cost(c)  = mana value + a learned penalty read from the cost alone (pips per colour, hybrid pips, a second cost
               profile, an alternative cost). A cost with no pips and nothing else costs exactly its mana value: the
               penalty of the all-zero cost is subtracted, which pins the units to mana.
    worth(c) = a deep encoder of everything else -- the card's body, its types and every label and number of its Forge
               script parse -- to one number. ONE encoder over the whole card, never a sum over its effects: effects do
               not add, so the combining is learned.
    surplus(c) = worth(c) - cost(c): the card's oomph.

Three signals train them (lands are left out: a land's job is mana, which the mana solver owns):
  EXISTENCE + POWER CREEP. Designers price an effect at what it is worth, at the power level of its year: every printed
    card's surplus is drawn around creep(first-print year), with a learned spread. This is what puts worth in mana units.
  THE FORMAT LADDER. Each era of each format (tools/build_history_corpus: decks before THS, each era's legal pool) has
    its own bar theta_e, free per era. A legal card appears in each deck of the era with probability
    sigmoid((surplus - theta_e) / s), so the era's count of decks playing it is binomial. A card played in Standard and
    Modern sits above Modern's bar; a card legal in an era that no deck played sits below it. Giant Growth (G, +3/+3,
    played) and Titanic Growth (1G, +4/+4, never played) share every script label but their numbers and cost, so
    the ladder prices a +1/+1 against a mana.
  Synergy is deliberately absent from worth: a combo piece reads as high oomph.
  CO-PLAY (--coplay-weight > 0; tools/train_card_embedding's card-vs-card objective): worth is a linear readout of a
    SHARED TRUNK, and a second head reads the same trunk (with the card's colour columns and its format family) into a
    unit vector per family; an anchor card of a deck is pulled toward another card of the same deck and away from cards
    played in other decks of its era and legal cards nothing played. What a card is played WITH shapes the trunk that
    rate is read from. The trunk's width is the capacity bottleneck: it, not the one-number output, stops memorising.

HELD-OUT CARDS: a fifth of the cards, by name hash (train_card_embedding's split), never enter the ladder loss; they
still get existence (it reads no play data). Scored every --eval-every steps, flushed to <out>/eval.tsv:
    nll_held / nll_train   the ladder's binomial loss per (era, card), held-out and trained cards
    auc_held / auc_train   per era, surplus AUC of played vs legal-unplayed cards, pooled over eras
    frf_rate               FRF Spearman of the rate (surplus) alone, beside the whole playability
    frf_spearman, frf_auc  FRF Standard (after the corpus ends; its cards have no play data here): surplus against
                           each legal card's share of the FRF decks on disk, and played vs unplayed
    dup_acc, dup_held      NEAR-DUPLICATES: pairs of nonland cards with identical script labels and types that differ
                           in numbers or cost and whose play rates differ in eras where both were legal; the share
                           whose surplus orders them as their play rates do (all pairs; pairs with a held-out card)
    share_held             held-out cards: surplus against their mean share of decks over the eras they were legal in
The step with the highest share_held is kept (<out>/best.pt, <out>/cards.tsv: every card's cost, worth and surplus).
A killed run resumes from <out>/last.pt (saved at every eval, written whole then renamed).

    .venv\\Scripts\\python.exe -m tools.train_card_worth --out checkpoints/card_worth/w1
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

from tools.train_card_embedding import BASICS, frf_test, load  # noqa: E402

# Structured block (mtg_deckbuild.card_features layout). cmc/10 is column 0. The cost penalty reads the COLOUR
# REQUIREMENT only (pips per colour, the alternative-cost flag, the second face's pips, hybrid pips): generic mana is
# in the mana value already, and a penalty that could read it grew with worth and let the mana scale float.
COST_COLS = list(range(2, 8)) + [25] + list(range(28, 34)) + list(range(34, 40))
GENERIC_COLS = [1, 26, 27]                      # generic, cmc2, generic2: neither cost penalty nor worth reads them
LAND_COL = 15                                   # types[land]
SHOWN = ("siege rhino", "mantis rider", "goblin rabblemaster", "hero's downfall", "thoughtseize", "lightning strike",
         "giant growth", "titanic growth", "tormod's crypt", "witness of the ages", "scuttling doom engine",
         "master of the feast", "savage knuckleblade", "abzan charm", "anafenza, the foremost")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from mtg_az import train_speed
    from mtg_deckbuild.card_features import STRUCTURED_DIM
    from tools import card_values as cv
    from tools.merge_constructed_decks import first_printed, norm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/decklists/history")
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts_fx.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-cards", type=int, default=5,
                    help="a script label enters worth only if at least this many cards carry it: a label on a few cards is "
                         "a card's name, and lets worth memorise it")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3, help="hidden layers of the worth encoder")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-dropout", type=float, default=0.0,
                    help="each step, each card's worth input columns are dropped with this probability: worth cannot hang "
                         "on any one label and must spread value over what the card does")
    ap.add_argument("--coplay-weight", type=float, default=0.0,
                    help="weight of the card-vs-card co-play loss on the shared trunk (0 = rate only)")
    ap.add_argument("--coplay-dim", type=int, default=32, help="the co-play head's vector width")
    ap.add_argument("--batch", type=int, default=512, help="decks per co-play step")
    ap.add_argument("--neg-played", type=int, default=64)
    ap.add_argument("--neg-unplayed", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--ladder-fit", action="store_true",
                    help="co-play enters the ladder itself: an era's deck plays card c with probability "
                         "sigmoid((surplus + fit_e(c) - theta_e) / s), fit_e(c) = the card's co-play vector in the era's "
                         "family . a learned direction per format family; needs --coplay-weight > 0")
    ap.add_argument("--code", type=Path, default=None,
                    help="a frozen card code (tools/train_card_code's out dir): worth and fit read it linearly, nothing "
                         "learns a card's representation here (--hidden / --depth / --label-dropout unused)")
    ap.add_argument("--code-magnitudes", action="store_true",
                    help="with --code: worth reads the code AND four numbers (power, toughness, loyalty, the largest "
                         "effect number) through a --hidden x --depth network")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10, help="evals without a lower nll_held before stopping")
    ap.add_argument("--held-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", type=Path, default=None,
                    help="SCORE, NOT TRAIN: a file of card names (one per line) to score with --out's best.pt, under the "
                         "run's own recorded flags (--out/run_config.json); cards it never trained on are read in its "
                         "feature vocabulary and normalisation. Writes --score-out")
    ap.add_argument("--score-out", type=Path, default=None, help="with --score: TSV of card, mv, cost, worth, surplus")
    train_speed.add_args(ap)
    a = ap.parse_args()
    if a.score is not None:
        # the trained run's own flags, never retyped: rebuild the argv its run_config.json records
        rec = json.loads((a.out / "run_config.json").read_text(encoding="utf-8"))
        argv = []
        for act in ap._actions:
            if act.dest not in rec or act.dest in ("score", "score_out", "help") or not act.option_strings:
                continue
            v = rec[act.dest]
            if isinstance(act, argparse._StoreTrueAction):
                argv += [act.option_strings[0]] if v == "True" else []
            elif isinstance(act, argparse.BooleanOptionalAction):
                argv += [act.option_strings[0] if v == "True" else act.option_strings[1]]
            elif v != "None":
                argv += [act.option_strings[0], v]
        score, score_out = a.score, a.score_out
        a = ap.parse_args(argv)
        a.score, a.score_out = score, score_out
        if a.score_out is None:
            raise SystemExit("--score needs --score-out")
        if a.code is not None:
            raise SystemExit("--score reads raw card features; a run on a frozen --code is not supported")
    a.out.mkdir(parents=True, exist_ok=True)
    # the scoring flags are not part of a run's settings, so a run recorded before they existed still resumes
    cfg = {k: str(v) for k, v in vars(a).items() if k not in ("score", "score_out")}
    if (a.out / "run_config.json").exists():
        old = json.loads((a.out / "run_config.json").read_text(encoding="utf-8"))
        # scoring a run recorded before later flags existed: those flags sit at their defaults, which is how it trained
        if (old != {k: cfg.get(k) for k in old}) if a.score is not None else (old != cfg):
            raise SystemExit(f"{a.out}/run_config.json differs from these flags: a run resumes with its own settings")
    if a.score is None:
        (a.out / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    log("train_card_worth: " + json.dumps(cfg))
    torch.manual_seed(a.seed)
    # scoring is a forward pass over a few hundred cards: the CPU, leaving the GPU to whatever run owns it
    dev = torch.device("cuda" if torch.cuda.is_available() and a.score is None else "cpu")

    # ---- cards, features, years ----
    decks, pools = load(a.corpus)
    frf_pool, frf_rate = frf_test()
    names = sorted({c for _, _, m in decks for c in m} | set().union(*pools.values()) | frf_pool)
    all_names = list(names)                      # the list the script table was pruned to (card_features' layout)
    score_names = ([l.strip().lower() for l in a.score.read_text(encoding="utf-8").splitlines() if l.strip()]
                   if a.score is not None else [])
    feats = cv.card_features(names, a.scripts, a.min_cards, extra=score_names)
    X = np.stack([feats[c] for c in names]).astype(np.float64)
    st = X[:, X.shape[1] - STRUCTURED_DIM:]
    nonland = st[:, LAND_COL] < 0.5
    names = [c for c, k in zip(names, nonland) if k]
    X, st = X[nonland], st[nonland]
    C = len(names)
    idx = {c: i for i, c in enumerate(names)}
    mv = st[:, 0] * 10.0
    cost_x = st[:, COST_COLS]
    worth_cols = np.ones(X.shape[1], bool)
    worth_cols[[X.shape[1] - STRUCTURED_DIM + j for j in [0] + COST_COLS + GENERIC_COLS]] = False
    W = X[:, worth_cols]
    sd = W.std(0)
    keep = sd > 1e-6
    w_mean = W[:, keep].mean(0)
    W = (W[:, keep] - w_mean) / sd[keep]
    if score_names:
        # the scored cards through the training cards' own columns, mean and spread
        XS = np.stack([feats[c] for c in score_names]).astype(np.float64)
        st_s = XS[:, XS.shape[1] - STRUCTURED_DIM:]
        W_s = (XS[:, worth_cols][:, keep] - w_mean) / sd[keep]
        cost_s, mv_s, land_s = st_s[:, COST_COLS], st_s[:, 0] * 10.0, st_s[:, LAND_COL] >= 0.5
    if a.code is not None:
        # the frozen card code (tools/train_card_code) in place of the raw features
        code = np.load(a.code / "code.npy")
        crow = {n: i for i, n in enumerate((a.code / "code_names.txt").read_text(encoding="utf-8").splitlines()) if n}
        missing = [c for c in names if c not in crow]
        if missing:
            raise SystemExit(f"{len(missing)} cards have no code in {a.code}: {missing[:10]}")
        W = code[[crow[c] for c in names]].astype(np.float64)
        W = (W - W.mean(0)) / np.maximum(W.std(0), 1e-9)
        if a.code_magnitudes:
            # *** WHAT A CARD DOES FROM THE CODE, HOW MUCH FROM FOUR NUMBERS. *** The code puts Bolt beside Shock and Giant
            # Growth beside Titanic Growth (what lets scry stand for surveil) and flattens the numbers rate lives in. Four
            # quantities every card has on one scale carry them: power, toughness, loyalty, and the largest effect number
            # (the script parse's fx: values, log1p). A column per effect parameter would be hundreds of name-like
            # columns, room to memorise again.
            nums = {}
            for line in open(a.scripts, encoding="utf-8"):
                r = json.loads(line)
                nums[str(r["name"]).lower()] = r.get("nums", {}) or {}
            def num(v):
                try:
                    return abs(float(v))
                except (TypeError, ValueError):
                    return 0.0
            loyal = np.array([num(nums.get(c, {}).get("Loyalty", 0)) for c in names])
            fxmax = np.array([max([num(v) for k, v in nums.get(c, {}).items() if k.startswith("fx:")] or [0.0])
                              for c in names])
            mags = np.stack([st[:, 23] * 10.0, st[:, 24] * 10.0, loyal, np.log1p(fxmax)], 1)
            mags = (mags - mags.mean(0)) / np.maximum(mags.std(0), 1e-9)
            log(f"worth reads the {W.shape[1]}-number code and 4 magnitudes (power, toughness, loyalty, largest effect "
                f"number)")
            W = np.concatenate([W, mags], 1)
    fp = first_printed()
    years = np.array([fp[norm(c)].year if norm(c) in fp else -1 for c in names])
    if (years < 0).any():
        log(f"{int((years < 0).sum())} cards have no first-print date; they take the median year")
        years[years < 0] = int(np.median(years[years >= 0]))
    y0 = int(years.min())
    year_i = years - y0
    held = np.array([zlib.crc32(c.encode()) % 1000 < a.held_frac * 1000 for c in names])
    log(f"{C} nonland cards; worth reads {W.shape[1]} columns, cost {cost_x.shape[1]}; first printed {y0}-"
        f"{int(years.max())}; {int(held.sum())} held out")

    # ---- the ladder: per era, each legal card's count of decks playing it ----
    n_era = Counter(e for _, e, _ in decks)
    k_era = defaultdict(Counter)
    for _, e, m in decks:
        for c in m:
            k_era[e][c] += 1
    eras = sorted(e for e in n_era if e in pools)
    E_c, E_e, E_k, E_n = [], [], [], []
    for j, e in enumerate(eras):
        for c in pools[e] | set(k_era[e]):
            if c in idx:
                E_c.append(idx[c]), E_e.append(j), E_k.append(k_era[e][c]), E_n.append(n_era[e])
    E_c, E_e = np.array(E_c), np.array(E_e)
    E_k, E_n = np.array(E_k, np.float32), np.array(E_n, np.float32)
    tr_m = ~held[E_c]
    log(f"{len(eras)} eras, {len(E_c)} (era, legal card) rows, {int((E_k > 0).sum())} played")

    # ---- co-play: decks as card ids (held-out cards removed), each era's played and legal-unplayed cards ----
    FAMS = sorted({f for f, _, _ in decks})
    fam_i = {f: i for i, f in enumerate(FAMS)}
    era_i = {e: i for i, e in enumerate(eras)}
    fam_of_era = {e: f for f, e, _ in decks}
    era_fam = np.array([fam_i[fam_of_era[e]] for e in eras])
    dk = [(fam_i[f], era_i[e], [idx[c] for c in m if c in idx and not held[idx[c]]]) for f, e, m in decks if e in era_i]
    dk = [x for x in dk if len(x[2]) >= 2]
    M = max(len(x[2]) for x in dk)
    D_ids = np.full((len(dk), M), C, np.int64)
    for i, (_, _, ids) in enumerate(dk):
        D_ids[i, :len(ids)] = ids
    D_fam = np.array([x[0] for x in dk])
    D_era = np.array([x[1] for x in dk])
    played_e = [set() for _ in eras]
    for _, e, ids in dk:
        played_e[e] |= set(ids)

    def padded(lists):
        L = max(1, max(len(x) for x in lists))
        out = np.full((len(lists), L), C, np.int64)
        n = np.zeros(len(lists), np.int64)
        for i, x in enumerate(lists):
            out[i, :len(x)] = x
            n[i] = len(x)
        return out, n
    P_ids, P_n = padded([sorted(played_e[j]) for j in range(len(eras))])
    U_ids, U_n = padded([sorted(idx[c] for c in pools[e] if c in idx and not held[idx[c]] and idx[c] not in played_e[j])
                         for j, e in enumerate(eras)])
    co_decks = np.flatnonzero((P_n[D_era] > 1) & (U_n[D_era] > 0))
    log(f"co-play: {len(dk)} decks over {len(FAMS)} families, {len(co_decks)} with negatives of both kinds")

    # ---- near-duplicates: identical script labels and types, different numbers or cost ----
    lab = {}
    for line in open(a.scripts, encoding="utf-8"):
        r = json.loads(line)
        n = str(r["name"]).lower()
        if n in idx:
            lab[n] = tuple(tuple(sorted(r.get(f, []))) for f in ("verbs", "trigs", "kws", "dirs", "flags", "vars", "fx"))
    groups = defaultdict(list)
    for c, l in lab.items():
        if any(l):
            groups[(l, tuple(st[idx[c], 15:22].round().astype(int)))].append(c)
    rate = defaultdict(dict)
    for e in eras:
        for c in pools[e] | set(k_era[e]):
            if c in idx:
                rate[c][e] = k_era[e][c] / n_era[e]
    dups = []
    for g in groups.values():
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                p, q = g[i], g[j]
                if np.allclose(X[idx[p]], X[idx[q]]):
                    continue
                both = set(rate[p]) & set(rate[q])
                d = sum(rate[p][e] - rate[q][e] for e in both)
                if both and abs(d) > 1e-9:
                    dups.append((idx[p], idx[q], 1.0 if d > 0 else -1.0))
    dups = np.array(dups) if dups else np.zeros((0, 3))
    dup_held = held[dups[:, 0].astype(int)] | held[dups[:, 1].astype(int)] if len(dups) else np.zeros(0, bool)
    log(f"near-duplicate pairs with differing play: {len(dups)} ({int(dup_held.sum())} with a held-out card)")

    share_sum, share_n = np.zeros(C), np.zeros(C)
    np.add.at(share_sum, E_c, E_k / E_n)
    np.add.at(share_n, E_c, 1.0)
    share = np.where(share_n > 0, share_sum / np.maximum(share_n, 1), np.nan)
    sh_held = np.flatnonzero(held & (share_n > 0))
    frf_ids = np.array([idx[c] for c in sorted(frf_pool) if c in idx])
    frf_y = np.array([frf_rate[c] for c in sorted(frf_pool) if c in idx])

    # ---- the model ----
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)
    Wt, Ct, MVt, Yt = T(W), T(cost_x), T(mv), T(year_i, torch.long)
    Ec, Ee, Ek, En = T(E_c, torch.long), T(E_e, torch.long), T(E_k), T(E_n)
    TRm = T(tr_m, torch.bool)
    D_ids_t, D_fam_t, D_era_t = T(D_ids, torch.long), T(D_fam, torch.long), T(D_era, torch.long)
    P_ids_t, P_n_t, U_ids_t, U_n_t = T(P_ids, torch.long), T(P_n, torch.long), T(U_ids, torch.long), T(U_n, torch.long)
    co_t = T(co_decks, torch.long)
    EF = T(era_fam, torch.long)
    if a.ladder_fit and a.coplay_weight <= 0 and a.code is None:
        raise SystemExit("--ladder-fit needs --coplay-weight > 0 (the fit reads the co-play head) or --code")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            h = a.hidden
            layers, d = [], W.shape[1]
            if a.code is None or a.code_magnitudes:
                for _ in range(a.depth):
                    layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(a.dropout)]
                    d = h
            # *** WITH --code THE TRUNK IS THE FROZEN CODE ITSELF. *** Nothing here can move a card's representation, so
            # worth and fit are straight-line readouts of numbers every card shares
            self.trunk = nn.Sequential(nn.Dropout(a.label_dropout), *layers) if layers else nn.Identity()
            self.worth_head = nn.Linear(d, 1)
            if a.code is not None and a.ladder_fit and a.coplay_weight <= 0:
                self.u = nn.Parameter(torch.zeros(len(FAMS), d))       # fit_e(c) = code . u_(family of e)
            if a.coplay_weight > 0:
                k = a.coplay_dim
                self.fam = nn.Embedding(len(FAMS), k)
                # *** LINEAR, ON THE TRUNK. *** A hidden layer here gave every card a vector computed outside the trunk's
                # bottleneck and the co-play fit memorised through it; the colour columns are shared numbers that
                # cannot name a card, and they carry co-play's "decks are one or two colours" so worth need not
                self.co = nn.ModuleList(nn.Linear(d + cost_x.shape[1] + k, k) for _ in FAMS)
                if a.ladder_fit:
                    # *** ONE DIRECTION PER FORMAT FAMILY, NOT PER ERA. *** Read through a direction per era, the trunk
                    # stored each trained card's era-by-era play record; one per family can say only whether a card
                    # plays like that family's cards, a property it shares with others
                    self.u = nn.Parameter(torch.zeros(len(FAMS), k))
            self.pen = nn.Sequential(nn.Linear(cost_x.shape[1], 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                                     nn.Linear(64, 1))
            self.creep = nn.Parameter(torch.zeros(int(year_i.max()) + 1))
            self.theta = nn.Parameter(torch.zeros(len(eras)))
            self.log_s = nn.Parameter(torch.zeros(()))       # the ladder's slope, in mana
            self.log_sig = nn.Parameter(torch.zeros(()))     # existence: the spread of a printing's surplus

        def values(self, Wt_, Ct_, MV_):
            return self.values_from(self.trunk(Wt_), Ct_, MV_)

        def z_family(self, R, Ct_, f: int):
            """Every card's unit co-play vector under family f (R, Ct_: every card's trunk and colour columns)."""
            fe = self.fam.weight[f].expand(len(R), -1)
            return F.normalize(self.co[f](torch.cat([R, Ct_, fe], -1)), dim=-1)

        def fit_rows(self, R, Ct_, Ec_, Ee_):
            """fit_e(c) for each ladder row (era e, card c): the card's co-play vector in e's family . u_e (with a frozen
            code and no co-play head: the code itself . u_e)."""
            if a.coplay_weight <= 0:
                return (F.embedding(Ec_, R) * self.u[EF[Ee_]]).sum(-1)
            Zf = torch.stack([self.z_family(R, Ct_, f) for f in range(len(FAMS))]).reshape(-1, a.coplay_dim)
            rz = F.embedding(EF[Ee_] * len(R) + Ec_, Zf)
            return (rz * self.u[EF[Ee_]]).sum(-1)

        def coplay(self, R, Ct_, fam, ids):
            """Unit co-play vectors of cards `ids` under families `fam` (broadcast to ids' shape); R: the trunk of every
            card plus a padding row. Every family's head runs and the row's own is picked by a one-hot sum, so the step
            has no data-dependent indexing."""
            fam = fam.expand_as(ids)
            x = torch.cat([F.embedding(ids, R), F.embedding(ids, Ct_), F.embedding(fam, self.fam.weight)], -1)
            out = torch.stack([h(x) for h in self.co], 0)
            pick = F.one_hot(fam, len(self.co)).to(out.dtype).movedim(-1, 0).unsqueeze(-1)
            return F.normalize((out * pick).sum(0), dim=-1)

        def values_from(self, R, Ct_, MV_):
            worth = self.worth_head(R).squeeze(-1)
            # *** THE PENALTY ONLY ADDS. *** Left signed, it learned to cancel the mana value (the cost columns carry
            # generic and pips, which track it), worth and cost shrank toward zero together, and nothing tied either
            # to mana. A restriction makes a card harder to cast, never cheaper than its mana value.
            pen = F.softplus(self.pen(Ct_).squeeze(-1)) - F.softplus(self.pen(torch.zeros_like(Ct_[:1])).squeeze(-1))
            cost = MV_ + pen.clamp_min(0.0)
            return worth, cost

    net = Net().to(dev)
    if a.score is not None:
        sdict = torch.load(a.out / "best.pt", map_location=dev, weights_only=False)["net"]
        if "worth.1.weight" in sdict and a.depth == 1:
            # a run from before the worth encoder was split into trunk + head: worth = Sequential(label dropout, Linear,
            # GELU, Dropout, Linear) is the same function as trunk (label dropout, Linear, GELU, Dropout) + worth_head
            ren = {"worth.1.": "trunk.1.", "worth.4.": "worth_head."}
            sdict = {next((ren[p] + k[len(p):] for p in ren if k.startswith(p)), k): v for k, v in sdict.items()}
        net.load_state_dict(sdict)
        net.eval()
        with torch.no_grad():
            worth, cost = net.values(T(W_s), T(cost_s), T(mv_s))
        worth, cost = worth.cpu().numpy(), cost.cpu().numpy()
        tmp = a.score_out.with_suffix(a.score_out.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("card\tmv\tcost\tworth\tsurplus\tland\n")
            for i, c in enumerate(score_names):
                f.write(f"{c}\t{mv_s[i]:.0f}\t{cost[i]:.4f}\t{worth[i]:.4f}\t{worth[i] - cost[i]:.4f}\t{int(land_s[i])}\n")
        tmp.replace(a.score_out)
        log(f"scored {len(score_names)} cards ({int(land_s.sum())} lands, whose worth means nothing) -> {a.score_out}")
        return
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def loss_fn(Wt_, Ct_, MV_, Y_, Ec_, Ee_, Ek_, En_, M_, fam, anchor, cand, bad):
        R = net.trunk(Wt_)
        worth, cost = net.values_from(R, Ct_, MV_)
        sur = worth - cost
        r = sur - net.creep[Y_]
        sig = net.log_sig.exp()
        exist = (0.5 * (r / sig) ** 2 + net.log_sig).mean()
        play = sur[Ec_] + (net.fit_rows(R, Ct_, Ec_, Ee_) if a.ladder_fit else 0.0)
        z = (play - net.theta[Ee_]) / net.log_s.exp()
        nll = -(Ek_ * F.logsigmoid(z) + (En_ - Ek_) * F.logsigmoid(-z))
        lad = (nll * M_).sum() / M_.sum()
        if a.coplay_weight <= 0:
            return lad + exist
        Rp = torch.cat([R, torch.zeros_like(R[:1])])                  # row C: padding
        Cp = torch.cat([Ct_, torch.zeros_like(Ct_[:1])])
        za = net.coplay(Rp, Cp, fam, anchor)                           # (B, k)
        zc = net.coplay(Rp, Cp, fam[:, None], cand)                    # (B, K, k)
        sc = ((zc * za[:, None]).sum(-1) / a.temperature).masked_fill(bad, -1e4)
        co = F.cross_entropy(sc, torch.zeros(len(sc), dtype=torch.long, device=sc.device))
        return lad + exist + a.coplay_weight * co

    B_, K1, K2 = a.batch, a.neg_played, a.neg_unplayed

    def co_batch():
        """tools/train_card_embedding's card-vs-card sample: an anchor and a positive from one deck, K1 cards played in
        other decks of its era, K2 legal cards nothing in the era played; a candidate in the deck is masked."""
        d_ = co_t[torch.randint(len(co_t), (B_,), device=dev)]
        ids = D_ids_t[d_]
        valid = (ids < C).float()
        a_slot = torch.multinomial(valid, 1)
        p_slot = torch.multinomial(valid.scatter(1, a_slot, 0.0), 1)
        anchor, pos = ids.gather(1, a_slot).squeeze(1), ids.gather(1, p_slot)
        er = D_era_t[d_]
        pn = P_ids_t[er].gather(1, (torch.rand(B_, K1, device=dev) * P_n_t[er, None]).long())
        un = U_ids_t[er].gather(1, (torch.rand(B_, K2, device=dev) * U_n_t[er, None]).long()
                                .clamp_max(U_n_t[er, None] - 1).clamp_min(0))
        cand = torch.cat([pos, pn, un], 1)
        bad = (cand[:, 1:, None] == ids[:, None, :]).any(-1)
        bad = torch.cat([torch.zeros(B_, 1, dtype=torch.bool, device=dev), bad], 1)
        return D_fam_t[d_], anchor, cand, bad

    def no_batch():
        z1 = torch.zeros(1, dtype=torch.long, device=dev)
        return z1, z1, z1[:, None], torch.zeros(1, 1, dtype=torch.bool, device=dev)

    step_fn = train_speed.compiled(loss_fn, enabled=a.compile, name="card worth step")

    def auc(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return None, 0
        allv = np.concatenate([pos, neg])
        rk = allv.argsort().argsort() + 1
        return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), len(pos) * len(neg)

    @torch.no_grad()
    def evaluate():
        net.eval()
        worth, cost = (v.float().cpu().numpy() for v in net.values(Wt, Ct, MVt))
        sur = worth - cost
        if a.ladder_fit:
            # the whole playability: rate plus fit, per ladder row; per card, its mean over the eras it was legal in;
            # for FRF (no era of its own), Standard's z with Standard's direction
            R = net.trunk(Wt)
            fr = net.fit_rows(R, Ct, Ec, Ee).float().cpu().numpy()
            fsum = np.zeros(C)
            np.add.at(fsum, E_c, fr)
            fit_card = np.where(share_n > 0, fsum / np.maximum(share_n, 1), 0.0)
            zs = net.z_family(R, Ct, fam_i["Standard"]) if a.coplay_weight > 0 else R
            fit_std = (zs @ net.u[fam_i["Standard"]]).float().cpu().numpy()
        else:
            fr, fit_card, fit_std = 0.0, 0.0, 0.0
        row = sur[E_c] + fr
        card_score = sur + fit_card
        frf_score = sur + fit_std
        z = (row - net.theta.detach().cpu().numpy()[E_e]) / float(net.log_s.exp())
        ls = lambda x: -np.logaddexp(0, -x)
        nll = -(E_k * ls(z) + (E_n - E_k) * ls(-z)) / E_n
        out = {"nll_held": float(nll[~tr_m].mean()), "nll_train": float(nll[tr_m].mean())}
        for name, m in (("held", ~tr_m), ("train", tr_m)):
            num = den = 0.0
            for j in range(len(eras)):
                s = m & (E_e == j)
                v, w = auc(row[s & (E_k > 0)], row[s & (E_k == 0)])
                if v is not None:
                    num, den = num + v * w, den + w
            out[f"auc_{name}"] = num / den if den else float("nan")
        # tied values share their average rank: most held-out and FRF cards were never played (share 0), and
        # breaking those ties by list position biases the correlation by whatever order the list is in
        from scipy.stats import rankdata
        rk = lambda x: rankdata(x)
        out["share_held"] = float(np.corrcoef(rk(card_score[sh_held]), rk(share[sh_held]))[0, 1])
        out["frf_spearman"] = float(np.corrcoef(rk(frf_score[frf_ids]), rk(frf_y))[0, 1])
        out["frf_rate"] = float(np.corrcoef(rk(sur[frf_ids]), rk(frf_y))[0, 1])
        out["frf_auc"] = float(auc(frf_score[frf_ids][frf_y > 0], frf_score[frf_ids][frf_y == 0])[0])
        if len(dups):
            ok = np.sign(card_score[dups[:, 0].astype(int)] - card_score[dups[:, 1].astype(int)]) == dups[:, 2]
            out["dup_acc"] = float(ok.mean())
            out["dup_held"] = float(ok[dup_held].mean()) if dup_held.any() else float("nan")
        net.train()
        return out, worth, cost, np.broadcast_to(fit_std, worth.shape)

    # ---- resume ----
    step, best, since = 0, float("inf"), 0
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        step, best, since = ck["step"], ck["best"], ck["since"]
        log(f"resumed at step {step} (best share_held {-best:+.5f}, {since} evals since)")
    ev_path = a.out / "eval.tsv"
    fresh = not ev_path.exists() or ev_path.stat().st_size == 0
    ev = open(ev_path, "a", encoding="utf-8", newline="\n")
    keys = ("share_held", "nll_held", "nll_train", "auc_held", "auc_train", "frf_spearman", "frf_rate", "frf_auc",
            "dup_acc", "dup_held")
    if fresh:
        ev.write("step\t" + "\t".join(keys) + "\tsec\n")
        ev.flush()
    t0, run_loss = time.time(), 0.0
    while step < a.steps and since < a.patience:
        loss = step_fn(Wt, Ct, MVt, Yt, Ec, Ee, Ek, En, TRm.float(), *(co_batch() if a.coplay_weight > 0 else no_batch()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run_loss += float(loss)
        if step % a.eval_every:
            continue
        m, worth, cost, fit_std = evaluate()
        ev.write(f"{step}\t" + "\t".join(f"{m.get(k, float('nan')):.5f}" for k in keys) + f"\t{time.time() - t0:.0f}\n")
        ev.flush()
        log(f"step {step}: loss {run_loss / a.eval_every:.4f}  share held {m['share_held']:+.4f}  nll held {m['nll_held']:.5f} / train "
            f"{m['nll_train']:.5f}  AUC held {m['auc_held']:.4f} / train {m['auc_train']:.4f}  FRF spearman "
            f"{m['frf_spearman']:+.4f} auc {m['frf_auc']:.4f}  dup {m.get('dup_acc', float('nan')):.3f} "
            f"(held {m.get('dup_held', float('nan')):.3f})  slope {float(net.log_s.exp()):.3f} spread "
            f"{float(net.log_sig.exp()):.3f}")
        run_loss = 0.0
        if -m["share_held"] < best - 1e-6:
            best, since = -m["share_held"], 0
            torch.save({"net": net.state_dict(), "names": names, "step": step, "metrics": m}, a.out / "best.pt")
            with open(a.out / "cards.tsv.tmp", "w", encoding="utf-8", newline="\n") as f:
                # play_std: the whole Standard playability (rate + Standard fit), the score the builder's prior reads
                f.write("card\tmv\tcost\tworth\tsurplus\tfit_std\tplay_std\tyear\theld\tfrf_share\n")
                for i in np.argsort(-(worth - cost + fit_std)):
                    f.write(f"{names[i]}\t{mv[i]:.0f}\t{cost[i]:.3f}\t{worth[i]:.3f}\t{worth[i] - cost[i]:.3f}\t"
                            f"{fit_std[i]:.3f}\t{worth[i] - cost[i] + fit_std[i]:.3f}\t"
                            f"{years[i]}\t{int(held[i])}\t{frf_rate.get(names[i], float('nan')):.4f}\n")
            (a.out / "cards.tsv.tmp").replace(a.out / "cards.tsv")
            log("  " + "  ".join(f"{c}: {worth[idx[c]]:.2f}-{cost[idx[c]]:.2f}={worth[idx[c]] - cost[idx[c]]:+.2f}"
                                 for c in SHOWN if c in idx))
        else:
            since += 1
        tmp = a.out / "last.pt.tmp"
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "since": since}, tmp)
        tmp.replace(last)
    log(f"done at step {step}; best share_held {-best:+.5f}")


if __name__ == "__main__":
    main()
