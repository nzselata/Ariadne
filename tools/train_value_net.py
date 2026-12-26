"""Does a net on card features (and on the deck a card is in) predict the identity loop's evidence on cards and decks it
never saw, better than a linear map of the features or a free value per card?

EVIDENCE: the identity loop's rounds (identity_loop.round_evidence): every played variant pair -- its result difference
is v(each card swapped in, in the variant deck) - v(each card swapped out, in the base deck), over the swaps whose slot
was seen -- and every within-copy-count draw contrast (its cards' values in their deck, centred). Each observation is a
weighted sum over (deck, card) points; its weight is 1 / its variance, as in tools/card_values. An observation with a
term that is not a card of the pool (a land-count step, <land#k>) is left out.

ARMS (mtg_deckbuild.value_net): linear (the features' ridge, trained the same way), free (a value per card, no
features), card (a net on the card's features and colour structure), deck (the card net plus its deck: q_net's sum
form). Every arm trains on the same weighted squared error of the observations, the full batch per step, the step
compiled (mtg_az.train_speed), early-stopped on the observations of a held-out tenth of the training decks, its
weight decay picked from --weight-decays on that same tenth.

SCORES
    decks   5 folds of the base decks (a variant deck goes with its base): skill on the held-out decks' observations
            against predicting 0 (1 - weighted SSE / weighted sum of y^2). New decks of seen cards: what the deck
            context adds, and what the free per-card values carry.
    cards   5 folds of the cards. A held-out card is never valued by the features in training: its terms carry a FREE
            value of its own, so every observation still trains everything else. *** NOT "OBSERVATIONS THAT TOUCH NO
            HELD-OUT CARD". *** A cold-start variant swaps many playsets and a draw contrast spans its whole copy group,
            so nearly every observation touches some card of any fold, and that rule leaves a fold almost nothing to
            train on. Score: how well the net's feature-only value of each held-out card (averaged over the decks it
            was played in) matches its measured value -- the value model's global level on ALL the evidence
            (card_values), weighted by its precision -- after the best common offset (values are identified only up to
            one); and, pooled over the folds, the weighted correlation (scale-free: a net that ranks unseen cards right
            on a different scale is not punished for the scale).
One row per (scheme, arm, fold) in <out>/results.tsv, flushed; an arm's "all" row closes it, and a rerun skips arms with
one (a killed run resumes).

    .venv\\Scripts\\python.exe -m tools.train_value_net --rounds il2:0-1 ilaudit3:0-3 --out data/constructed/std_frf_2015/value_net
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def round_specs(specs: list[str]) -> list[tuple[str, int]]:
    out = []
    for s in specs:
        run, rr = s.split(":")
        a, b = (rr.split("-") + [rr])[:2]
        out += [(run, q) for q in range(int(a), int(b) + 1)]
    return out


def build_data(specs: list[tuple[str, int]], pool, F: dict, now: int | None = None, q_age: float = 0.0) -> dict:
    """Observations as (deck, card, weight) points from the rounds' evidence. Decks are keyed run/stem (stems repeat
    across runs); cards are the pool's cards with features. With `now`, an observation of round q is now - q rounds
    old and weighs 1 / (its variance + q_age * its age), as card_values ages evidence."""
    from tools import identity_loop as il
    cards = sorted(F)
    ci = {c: i for i, c in enumerate(cards)}
    lands = set(pool.facts)
    deck_key, copies, struct, base_of = {}, [], [], {}
    pts_o, pts_d, pts_c, pts_t, ys, var, kind, odeck, ages = [], [], [], [], [], [], [], [], []
    dropped = Counter()

    def deck_id(run, stem, meta):
        k = f"{run}/{stem}"
        if k not in deck_key:
            deck_key[k] = len(deck_key)
            v = np.zeros(len(cards), np.float32)
            for c, q in meta["cards"].items():
                if c in ci:
                    v[ci[c]] = q
            copies.append(v)
            s = meta.get("structure") or meta.get("colours") or ""
            struct.append([float(ch in s) for ch in "WUBRG"])
        return deck_key[k]

    pair_rows = []
    for run, q in specs:
        rd = ROOT / "checkpoints/identity_loop" / run / f"r{q:03d}"
        if not (rd / "decks.json").exists():
            continue
        decks = json.loads((rd / "decks.json").read_text(encoding="utf-8"))
        ev = il.round_evidence(rd, lands)
        for bd, vd, br, vr, sw, *_mana in ev["pairs"]:
            if bd not in decks or vd not in decks:
                continue
            b, v = deck_id(run, bd, decks[bd]), deck_id(run, vd, decks[vd])
            base_of[v] = b
            base_of.setdefault(b, b)
            pts = [(b, o, -1.0) for o, i, seen in sw if seen] + [(v, i, 1.0) for o, i, seen in sw if seen]
            if not pts:
                continue
            if any(c not in ci for _, c, _ in pts):
                dropped["pair: a term is not a pool card"] += 1
                continue
            pair_rows.append((b, pts, vr - br, q))
        for d, _age, terms, y, vv in ev["draws"]:
            if d not in decks:
                continue
            dk = deck_id(run, d, decks[d])
            base_of.setdefault(dk, dk)
            if any(c not in ci for c in terms):
                dropped["draw: a term is not a pool card"] += 1
                continue
            o = len(ys)
            for c, t in terms.items():
                pts_o.append(o), pts_d.append(dk), pts_c.append(ci[c]), pts_t.append(t)
            ys.append(y), var.append(vv), kind.append("draw"), odeck.append(dk), ages.append(q)
    # a pair's variance is its result difference's mean square over the informative pairs (card_values.pair_observations)
    vp = max(float(np.mean([y * y for _, _, y, _ in pair_rows])), 0.05) if pair_rows else 1.0
    for b, pts, y, q in pair_rows:
        o = len(ys)
        for dk, c, t in pts:
            pts_o.append(o), pts_d.append(dk), pts_c.append(ci[c]), pts_t.append(t)
        ys.append(y), var.append(vp), kind.append("pair"), odeck.append(b), ages.append(q)
    odeck = np.array(odeck)
    C = np.stack(copies)
    pd_, pc_ = np.array(pts_d), np.array(pts_c)
    return {"q": C[pd_, pc_].astype(np.float32), "cards": cards, "S": np.stack([F[c] for c in cards]).astype(np.float32),
            "C": C, "struct": np.array(struct, np.float32),
            "o": np.array(pts_o), "d": np.array(pts_d), "c": np.array(pts_c), "t": np.array(pts_t, np.float32),
            "y": np.array(ys, np.float32), "kind": np.array(kind), "deck_index": dict(deck_key),
            "w": (1.0 / (np.array(var) + q_age * (0 if now is None else now - np.array(ages)))).astype(np.float32),
            "base": np.array([base_of.get(int(d), int(d)) for d in odeck]), "dropped": dict(dropped)}


def standardise(S: np.ndarray) -> np.ndarray:
    """Each non-constant column to mean 0, sd 1. *** ONE STD, IN FLOAT64, DECIDES AND DIVIDES. *** A constant float
    column (a principal component flat over this pool) can read as a tiny nonzero sd in one float32 pass and exactly
    zero in another, and dividing by that zero fills the matrix with NaN."""
    S64 = S.astype(np.float64)
    sd = S64.std(0)
    keep = sd > 1e-6
    return ((S64[:, keep] - S64[:, keep].mean(0)) / sd[keep]).astype(np.float32)


def script_width(S: np.ndarray) -> int:
    """How many of standardise(S)'s columns are the script block's: card_values.card_features puts the script vector
    first and the structured vector (STRUCTURED_DIM) last, and standardise drops the constant columns of both."""
    from mtg_deckbuild.card_features import STRUCTURED_DIM
    return int((S[:, :S.shape[1] - STRUCTURED_DIM].astype(np.float64).std(0) > 1e-6).sum())


def fold_of(keys: np.ndarray, n: int, salt: str = "") -> np.ndarray:
    return np.array([zlib.crc32(f"{salt}{int(k)}".encode()) % n for k in keys])


class Trainer:
    """Full-batch training of one arm at a time. *** ONE NET AND ONE COMPILED STEP PER ARM, REUSED. *** Every fold and
    weight decay resets the same net to its initial weights in place, so the compiled step is compiled once per arm,
    not once per fit (a fresh net is a fresh module to the compiler, and each would compile again). The training step
    runs its forward under bf16 autocast (weights, gradients and optimiser state stay fp32); the held-out check is fp32
    and runs every --eval-every steps (each check reads the loss back to the CPU)."""

    def __init__(self, data: dict, Z: np.ndarray, a, dev, compiled):
        import torch
        self.torch, self.data, self.a, self.dev, self.compiled = torch, data, a, dev, compiled
        self.S = torch.as_tensor(Z, device=dev)
        self.C = torch.as_tensor(data["C"], device=dev)
        self.ST = torch.as_tensor(data["struct"], device=dev)
        self.kind = None

    def arm(self, kind: str) -> None:
        torch = self.torch
        from mtg_deckbuild.value_net import ValueNet
        if self.kind == kind:
            return
        torch.manual_seed(self.a.seed)
        self.kind = kind
        self.net = ValueNet(kind, self.S.shape[1], len(self.data["cards"]), h=self.a.hidden,
                            d_script=script_width(self.data["S"]),
                            bottleneck=getattr(self.a, "bottleneck", 0)).to(self.dev)
        self.init = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.free = torch.nn.Parameter(torch.zeros(len(self.data["cards"]), 1, device=self.dev))
        net, S, C, ST, free, bf16 = self.net, self.S, self.C, self.ST, self.free, self.a.bf16
        F_ = torch.nn.functional

        def values(d, c, q, held):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                v = net(S, C, ST, d, c, q)
            return torch.where(held, F_.embedding(c, free).squeeze(1), v.float())

        def loss(o, d, c, t, q, held, y, w):
            p = torch.zeros(len(y), device=y.device).index_add(0, o, t * values(d, c, q, held))
            return (w * (p - y) ** 2).sum() / w.sum()

        def values32(d, c, q, held):
            return torch.where(held, F_.embedding(c, free).squeeze(1), net(S, C, ST, d, c, q))

        def loss32(o, d, c, t, q, held, y, w):
            p = torch.zeros(len(y), device=y.device).index_add(0, o, t * values32(d, c, q, held))
            return (w * (p - y) ** 2).sum() / w.sum()

        self.step = self.compiled(loss)
        self.check = self.compiled(loss32)
        self.values32 = values32

    def tensors(self, obs: np.ndarray, held: np.ndarray | None):
        torch, d = self.torch, self.data
        m = np.isin(d["o"], obs)
        remap = -np.ones(len(d["y"]), np.int64)
        remap[obs] = np.arange(len(obs))
        hp = np.zeros(int(m.sum()), bool) if held is None else held[d["c"][m]]
        dv = self.dev
        return (torch.as_tensor(remap[d["o"][m]], device=dv), torch.as_tensor(d["d"][m], device=dv),
                torch.as_tensor(d["c"][m], device=dv), torch.as_tensor(d["t"][m], device=dv),
                torch.as_tensor(d["q"][m], device=dv), torch.as_tensor(hp, device=dv),
                torch.as_tensor(d["y"][obs], device=dv), torch.as_tensor(d["w"][obs], device=dv))

    def fit(self, kind: str, fit_obs: np.ndarray, val_obs: np.ndarray, held: np.ndarray | None):
        """The arm at the --weight-decays value whose early-stopped held-out loss is lowest, left loaded in self.net /
        self.free: (loss, wd, steps). held (cards,) bool: those cards' terms carry free values instead of the net's."""
        torch = self.torch
        self.arm(kind)
        T_fit, T_val = self.tensors(fit_obs, held), self.tensors(val_obs, held)
        params = list(self.net.parameters()) + ([self.free] if held is not None else [])
        best = None
        for wd in self.a.weight_decays:
            self.net.load_state_dict(self.init)
            with torch.no_grad():
                self.free.zero_()
            opt = torch.optim.AdamW(params, lr=self.a.lr, weight_decay=wd)
            b, state, since, ep = float("inf"), None, 0, 0
            for ep in range(1, self.a.epochs + 1):
                self.net.train()
                loss = self.step(*T_fit)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if ep % self.a.eval_every:
                    continue
                self.net.eval()
                with torch.no_grad():
                    vl = float(self.check(*T_val))
                if vl < b - 1e-9:
                    b, since = vl, 0
                    state = ({k: v.detach().clone() for k, v in self.net.state_dict().items()},
                             self.free.detach().clone())
                else:
                    since += self.a.eval_every
                    if since >= self.a.patience:
                        break
            if best is None or b < best[0]:
                best = (b, wd, ep, state)
        self.net.load_state_dict(best[3][0])
        with torch.no_grad():
            self.free.copy_(best[3][1])
        self.net.eval()
        return best[0], best[1], best[2]

    def predict(self, obs: np.ndarray, held: np.ndarray | None):
        torch = self.torch
        o, d, c, t, q, hp, y, w = self.tensors(obs, held)
        with torch.no_grad():
            p = torch.zeros(len(y), device=self.dev).index_add(0, o, t * self.values32(d, c, q, hp))
        return p, y, w

    def card_values(self, cards: np.ndarray) -> np.ndarray:
        """The net's feature-only value of each card, averaged over the (deck, card) points it was played at (nan for a
        card never played)."""
        torch, d = self.torch, self.data
        m = np.isin(d["c"], cards)
        pairs = np.unique(np.stack([d["d"][m], d["c"][m], d["q"][m]], 1), axis=0)
        if not len(pairs):
            return np.full(len(cards), np.nan)
        dv = self.dev
        with torch.no_grad():
            v = self.net(self.S, self.C, self.ST, torch.as_tensor(pairs[:, 0].astype(np.int64), device=dv),
                         torch.as_tensor(pairs[:, 1].astype(np.int64), device=dv),
                         torch.as_tensor(pairs[:, 2].astype(np.float32), device=dv)).cpu().numpy()
        pos = {int(c): j for j, c in enumerate(cards)}
        idx = np.array([pos[int(c)] for c in pairs[:, 1]])
        s = np.bincount(idx, weights=v, minlength=len(cards))
        n = np.bincount(idx, minlength=len(cards))
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def fit_round(specs: list[tuple[str, int]], now: int, q_age: float, pool, F: dict, cfg, dev, log_fn=log):
    """The loop's nets for one round: the deck and card forms trained on every observation of `specs` (aged to round
    `now`), each with the weight decay whose held-out loss on a tenth of the decks is lowest. Returns (trainer, nets,
    info): nets {arm: net}; info per arm its held-out skill against predicting 0, the weight decay and the steps."""
    from mtg_az import train_speed
    data = build_data(specs, pool, F, now, q_age)
    if len(data["y"]) == 0:
        return None, {}, {}
    Z = standardise(data["S"])
    tr = Trainer(data, Z, cfg, dev, lambda fn: train_speed.compiled(fn, enabled=cfg.compile, name="value net step"))
    fit_o, val_o = early_tenth(data, np.arange(len(data["y"])), cfg.seed)
    w, y = data["w"][val_o], data["y"][val_o]
    null = float((w * y * y).sum() / w.sum())
    nets, info = {}, {}
    for arm in ("deck", "card"):
        t0 = time.time()
        loss, wd, ep = tr.fit(arm, fit_o, val_o, None)
        nets[arm] = tr.net
        info[arm] = {"heldout_skill": round(1 - loss / null, 4), "wd": wd, "steps": ep, "sec": round(time.time() - t0, 1)}
        log_fn(f"value net {arm}: held-out skill {1 - loss / null:+.4f} (wd {wd}, {ep} steps, {time.time() - t0:.0f}s)")
    info["observations"] = int(len(data["y"]))
    return tr, nets, info


def offsets(tr, nets: dict, contexts: dict[str, str | None], structs: dict[str, str]) -> dict:
    """{(identity, card): value} for every card of the pool: the deck form's value of the card in the identity's
    context deck (data key run/stem; the card at its copies there, or a playset when it is not in it), or, with no
    context deck, the card form's under the identity's colour structure.
    *** CENTRED PER IDENTITY over the pool's cards. *** Every observation is a difference (a pair swaps card for card, a
    draw contrast is centred), so a constant added to every card's value predicts the same evidence and the net's
    common level is arbitrary. Left in, that constant does not touch card-against-card comparisons but does land on the
    terms the net does not value (a land-count step <land#k>, offset 0), and the fit absorbs it into their levels."""
    torch = tr.torch
    data, dev = tr.data, tr.dev
    cards = np.arange(len(data["cards"]))
    pc = torch.as_tensor(cards, device=dev)
    out = {}
    with torch.no_grad():
        for ident, key in contexts.items():
            di = data["deck_index"].get(key) if key else None
            if di is not None and "deck" in nets:
                q = data["C"][di]
                pq = torch.as_tensor(np.where(q > 0, q, 4.0).astype(np.float32), device=dev)
                pd = torch.full_like(pc, int(di))
                v = nets["deck"](tr.S, tr.C, tr.ST, pd, pc, pq)
            elif "card" in nets:
                row = torch.as_tensor([[float(ch in structs.get(ident, "")) for ch in "WUBRG"]], device=dev)
                v = nets["card"].card_values(tr.S, row, pc)
            else:
                continue
            v = v.float().cpu().numpy()
            for c, x in zip(data["cards"], (v - v.mean()).tolist()):
                out[(ident, c)] = x
    return out


def wcorr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    mx, my = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    return float((w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum()))


def card_targets(data: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Each card's measured value and its precision: the value model's global level (card_values: the method-of-
    moments prior width, then the ridge block over every observation), the observations read as card_values.Obs. A card
    with no evidence gets precision 0."""
    from tools import card_values as cv
    obs = []
    for o in range(len(data["y"])):
        obs.append(None)
    terms = [dict() for _ in range(len(data["y"]))]
    for o, c, t in zip(data["o"], data["c"], data["t"]):
        k = data["cards"][c]
        terms[o][k] = terms[o].get(k, 0.0) + float(t)
    obs = [cv.Obs("all", tm, float(y), 1.0 / float(w), 0, str(k))
           for tm, y, w, k in zip(terms, data["y"], data["w"], data["kind"])]
    w = np.array([1.0 / o.var for o in obs])
    T = cv.Terms(obs, {"all": "all"})
    zero = np.zeros(len(T.t_w))
    tau = cv.estimate_tau(T, "g", zero, w)
    codes, g = cv.blocks_by(T, "g", zero, w, tau)[0]
    target = np.zeros(len(data["cards"]))
    info = np.zeros(len(data["cards"]))
    at = {c: i for i, c in enumerate(data["cards"])}
    for j, k in enumerate(codes):
        i = at[T.cards[k]]
        target[i] = g.mean[j]
        info[i] = 1.0 / g.cov[j, j]
    return target, info, tau


def early_tenth(data: dict, obs: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(fit, val): val is the observations of a tenth of these observations' base decks."""
    base = data["base"][obs]
    rng = np.random.default_rng(seed)
    u = np.unique(base)
    hold = np.isin(base, rng.permutation(u)[:max(1, len(u) // 10)])
    return obs[~hold], obs[hold]


def main() -> None:
    from mtg_az import train_speed
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", nargs="+", required=True, help="run:first-last of checkpoints/identity_loop/<run>")
    ap.add_argument("--format-dir", type=Path, default=ROOT / "data/constructed/std_frf_2015")
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts_fx.jsonl")
    ap.add_argument("--card-embedding", type=Path, default=None,
                    help="card features from this cross-format embedding's Standard vectors (card_values."
                         "embedding_features) instead of the script features")
    ap.add_argument("--embedding-rows", default="z_standard", choices=["z_standard", "x_input", "ladder", "ladder_mv"],
                    help="z_standard: the embedding's Standard vectors; x_input: its input (the frozen PCA)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["linear", "free", "card", "deck"])
    ap.add_argument("--schemes", nargs="+", default=["decks", "cards"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--bottleneck", type=int, default=0,
                    help="the script block through a linear map to this many dimensions before the net reads it (0: "
                         "the script columns enter whole)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decays", type=float, nargs="+", default=[1e-2, 1e-1, 1.0, 10.0, 30.0, 100.0])
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--patience", type=int, default=200, help="steps without a better held-out loss before stopping")
    ap.add_argument("--eval-every", type=int, default=10, help="steps between held-out checks")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                    help="training forward under bf16 autocast (weights, gradients and optimiser state stay fp32); the "
                         "held-out checks and scores stay fp32")
    ap.add_argument("--seed", type=int, default=0)
    train_speed.add_args(ap)
    a = ap.parse_args()
    import torch
    from tools import card_values as cv
    from tools import identity_build as ib
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) for k, v in vars(a).items()}
    (a.out / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    log("train_value_net: " + json.dumps(cfg))
    pool = ib.load_pool(a.format_dir)
    F = (cv.embedding_features(sorted(pool.spells), a.card_embedding, a.embedding_rows) if a.card_embedding
         else cv.card_features(sorted(pool.spells), a.scripts))
    data = build_data(round_specs(a.rounds), pool, F)
    Z = standardise(data["S"])
    log(f"{len(data['y'])} observations ({int((data['kind'] == 'pair').sum())} pairs, "
        f"{int((data['kind'] == 'draw').sum())} draw contrasts), {len(data['o'])} points, {len(data['C'])} decks, "
        f"{len(data['cards'])} cards x {Z.shape[1]} features; dropped {data['dropped']}")
    tr = Trainer(data, Z, a, dev, lambda fn: train_speed.compiled(fn, enabled=a.compile, name="value net step"))
    res = a.out / "results.tsv"
    done = set()
    if res.exists():
        for line in res.read_text(encoding="utf-8").splitlines()[1:]:
            f = line.split("\t")
            if f[2] == "all":
                done.add((f[0], f[1]))
    fh = open(res, "a", encoding="utf-8")
    if res.stat().st_size == 0:
        fh.write("scheme\tarm\tfold\tn_test\tskill\twd\tsteps\n")
        fh.flush()
    all_obs = np.arange(len(data["y"]))
    target = info = None
    for scheme in a.schemes:
        if scheme == "cards" and target is None:
            target, info, tau = card_targets(data)
            log(f"card targets: the value model's global level on all the evidence (prior width {tau:.4f}); "
                f"{int((info > 0).sum())} cards with evidence")
        for arm in a.arms:
            if (scheme, arm) in done or (scheme == "cards" and arm == "free"):
                continue
            num = den = 0.0
            pooled = []                                  # (target, prediction, weight) of every held-out card
            for f in range(a.folds):
                t0 = time.time()
                if scheme == "decks":
                    g = fold_of(data["base"], a.folds)
                    tr_o, te_o = all_obs[g != f], all_obs[g == f]
                    fit_o, val_o = early_tenth(data, tr_o, a.seed + f)
                    _, wd, ep = tr.fit(arm, fit_o, val_o, None)
                    p, y, w = tr.predict(te_o, None)
                    e, n = float((w * (p - y) ** 2).sum()), float((w * y * y).sum())
                    num, den = num + e, den + n
                    skill, n_test = 1 - e / n, len(te_o)
                else:
                    held = fold_of(np.arange(len(data["cards"])), a.folds, "card") == f
                    fit_o, val_o = early_tenth(data, all_obs, a.seed + f)
                    _, wd, ep = tr.fit(arm, fit_o, val_o, held)
                    hc = np.flatnonzero(held & (info > 0))
                    pv = tr.card_values(hc)
                    ok = ~np.isnan(pv)
                    hc, pv = hc[ok], pv[ok]
                    yy, ww = target[hc], info[hc]
                    shift = float((ww * (yy - pv)).sum() / ww.sum())
                    ybar = float((ww * yy).sum() / ww.sum())
                    e, n = float((ww * (yy - pv - shift) ** 2).sum()), float((ww * (yy - ybar) ** 2).sum())
                    num, den = num + e, den + n
                    skill, n_test = 1 - e / n, len(hc)
                    pooled += list(zip(yy, pv, ww))
                fh.write(f"{scheme}\t{arm}\t{f}\t{n_test}\t{skill:.4f}\t{wd}\t{ep}\n")
                fh.flush()
                log(f"{scheme} {arm} fold {f}: skill {skill:+.4f} on {n_test} held-out "
                    f"{'observations' if scheme == 'decks' else 'cards'} (wd {wd}, {ep} steps, {time.time() - t0:.1f}s)")
            corr = ""
            if pooled:
                yy, pv, ww = (np.array(x) for x in zip(*pooled))
                corr = f"{wcorr(yy, pv, ww):.4f}"
                fh.write(f"{scheme}\t{arm}\tcorr\t{len(yy)}\t{corr}\t\t\n")
            fh.write(f"{scheme}\t{arm}\tall\t\t{1 - num / den:.4f}\t\t\n")
            fh.flush()
            log(f"{scheme} {arm}: skill {1 - num / den:+.4f} over all folds"
                + (f"; weighted correlation with the held-out cards' values {corr}" if corr else ""))


if __name__ == "__main__":
    main()
