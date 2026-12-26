"""Fit D(deck, skill) -> expected win rate on 17lands human builds. Part (a) of the deck-value
propagator; ``tools/deck_value_propagate.py`` is part (b) and imports this module.

WHAT IT DOES
    One example = one human 40-card limited build with its recorded (wins, games) and the
    builder's own ``user_game_win_rate_bucket``. The deck is a MULTISET of cards (basics included
    -- land count is a large part of deck quality), encoded as (distinct card, count) rows of
    [text embedding ++ structured features] and attention-pooled with the same ``SetPool`` the
    drafter/builder use, so D shares their card representation. Skill enters as a zero-init
    ADDITIVE conditioning offset (the ``draft_net.skill_proj`` pattern), never as a filter and
    never as a regressor whose residual gets called "deck quality".
    Loss is the binomial log-likelihood: BCE against wins/games, weighted by games, so a 9-game
    deck counts for 9/4 of a 4-game deck instead of being one equal row.

WHY IT EXISTS
    The drafter's outcome signal is ONE noisy scalar per 45-pick draft, and its value head explains
    little of it. Deck card-quality is worth several points of win rate with the player held fixed,
    at every skill bucket, so a model that maps deck -> win rate is a much denser place to hang
    credit. D is the scoring function;
    part (b) differences it along a pick sequence.

HOW IT IS SCORED -- EFFECT SIZE, NOT R^2
    With ~9 games per deck each observation is mostly binomial noise, so even a large real effect
    can only show up as a tiny R^2. The headline metric here is therefore the DECILE
    TABLE: sort held-out decks by predicted quality, report the pooled actual win rate of each
    decile, and quote top-minus-bottom in win-rate POINTS. R^2 is printed as a secondary
    diagnostic and always next to its binomial noise ceiling.
    ``bucket`` is the player's own win rate -- a lagged, better-sampled version of the target that
    already contains their drafting and building ability. It is CONDITIONED ON (an input) and the
    decile table is repeated STRATIFIED by it; it is never a covariate whose leftover variance
    gets attributed to the deck.

VALIDATION IS BY HELD-OUT SET (``--val-sets``)
    Same convention as train_draft.py / train_deckbuild_limited.py. Note the deckbuild stores are
    named ``<SET>.<EVENT>.npz`` and both events of a set share a card pool, so holding out "BLB"
    holds out BLB.PremierDraft AND BLB.TradDraft; a ``_trad`` suffix on the flag is accepted and
    stripped (base_set_code) rather than being treated as a separate set. With no --val-sets the
    tool falls back to a within-set split BY DRAFT GROUP (never by build: successive builds of one
    pool differ by a card or two, so a build-level split leaks) and says so loudly.

ASSUMPTIONS / KNOWN WEAKNESSES (do not solve here, just be honest)
  - D is fit on the same noisy outcomes it is meant to denoise. It creates no information; it
    imposes the structure "deck quality is a function of the deck's cards". Where that structure
    is wrong we have traded variance for bias, and nothing in the decile table can tell us which.
  - RANGE RESTRICTION. Every deck here is one a human actually registered from a real pool, so the
    measured spread is the achievable range among reasonable builds -- not good-deck-vs-nonsense.
    Do not read the top-vs-bottom spread as the value of deckbuilding in general.
  - Rows with no ``bucket`` are DROPPED, not pooled. Older sets (AFR) have no coverage. Pooling
    them would restore the player-skill confound for exactly the rows that cannot be corrected.
  - The target is the RAW win rate (wins/games). No play/draw or mulligan adjustment is applied,
    unlike DeckBuildStore's percentile return -- those are real noise-reducers, but they change
    what "expected win rate" means, and the decile table is only
    interpretable in pp against the actual, unadjusted rate.
  - Sets are pooled with no set-level intercept. Formats differ in average win rate only slightly
    (matchmaking pins everyone near 50%), but any real difference is absorbed into the cards.

    python -m tools.train_deck_value --sets BLB DSK --val-sets DSK --steps 2000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.net import SKILL_FEATS, SetPool, skill_features
from mtg_deckbuild.train_draft import base_set_code, parse_val_sets

BASIC_LAND_NAMES = ("Plains", "Island", "Swamp", "Mountain", "Forest")

# Per-card dynamic features appended to the static row before projection. A finished deck has no
# copy limit worth modelling (the pool cap is already spent), so unlike DeckBuilderNet.COUNT_DIM
# these describe QUANTITY: absolute copies, share of the deck, and a "multiple copies" flag.
COUNT_DIM = 3
# Deck-level scalars, concatenated-by-addition into ctx. Attention pooling averages, which blurs
# exactly the counting questions (how many cards, how many lands) that decide a limited deck.
DECK_SCALARS = 5


# --------------------------------------------------------------------------- data
class DeckValueStore:
    """The ``data/17lands/deckbuilds/<SET>.<EVENT>.npz`` corpus, kept as flat numpy.

    Deliberately NOT ``mtg_deckbuild.deckbuild_stream.DeckBuildStore``: that store's ``value`` is a
    luck-adjusted PERCENTILE within (shard, skill bucket), which is the right target for imitation
    weighting and the wrong one here -- D must predict a win rate in real units or the decile table
    cannot be read in pp. This keeps (wins, games, bucket) raw.
    """

    def __init__(self, cache_dir: Path, min_games: int = 3, sets: list[str] | None = None,
                 exclude: list[str] | None = None, max_decks: int = 0):
        self.dir = Path(cache_dir)
        self.shards: list[dict] = []
        want = {base_set_code(s.upper()) for s in (sets or [])}
        drop = {base_set_code(s.upper()) for s in (exclude or [])}
        for p in sorted(self.dir.glob("*.npz")):
            parts = p.stem.split(".")
            sc, evt = parts[0], parts[-1]
            if (want and sc not in want) or sc in drop:
                continue
            z = np.load(p, allow_pickle=True)
            # *** int64 OR THE OFFSETS SILENTLY BECOME FLOATS. *** entry_len is uint16; a naive
            # concatenate([[0], cumsum(...)]) promotes to float64 and every slice index after it
            # is a float, which numpy tolerates in some paths and rejects in others.
            elen = z["entry_len"].astype(np.int64)
            off = np.concatenate([np.zeros(1, np.int64), np.cumsum(elen)])
            games = z["games"].astype(np.float64)
            wins = z["wins"].astype(np.float64)
            bucket = z["bucket"].astype(np.float64)
            keep = np.nonzero((games >= max(1, min_games)) & np.isfinite(bucket)
                              & (wins <= games))[0]
            if len(keep) == 0:
                print(f"  skipping {p.stem}: no rows with games>={min_games} and a skill bucket "
                      f"(bucket coverage {100*np.isfinite(bucket).mean():.1f}%)", flush=True)
                continue
            if max_decks and len(keep) > max_decks:
                # Evenly spaced, not a head slice: rows are draft-ordered, so the head is a
                # handful of drafts' worth of near-identical sibling builds.
                keep = keep[np.linspace(0, len(keep) - 1, max_decks).astype(np.int64)]
            self.shards.append({
                "set": sc, "event": evt, "names": [str(x) for x in z["names"]],
                "entries": z["entries"], "deck_cnt": z["deck_cnt"], "off": off,
                "wins": wins, "games": games, "bucket": bucket, "keep": keep,
                "group": (z["group"] if "group" in z else np.arange(len(elen), dtype=np.int32)),
                "is_trad": 1.0 if evt.lower().startswith("trad") else 0.0,
            })
        if not self.shards:
            raise FileNotFoundError(f"no usable deckbuild shards in {cache_dir}")
        self.index = [(si, int(k)) for si, sh in enumerate(self.shards) for k in sh["keep"]]

    def __len__(self) -> int:
        return len(self.index)

    def group_of(self, gi: int) -> tuple:
        si, k = self.index[gi]
        return (si, int(self.shards[si]["group"][k]))

    def indices_by_set(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for gi, (si, _) in enumerate(self.index):
            out.setdefault(self.shards[si]["set"], []).append(gi)
        return out

    def universe_names(self) -> dict[str, list[str]]:
        out: dict[str, set] = {}
        for sh in self.shards:
            out.setdefault(sh["set"], set()).update(sh["names"])
        return {k: sorted(v) for k, v in out.items()}

    def __getitem__(self, gi: int) -> dict:
        si, k = self.index[gi]
        sh = self.shards[si]
        lo, hi = int(sh["off"][k]), int(sh["off"][k + 1])
        names = sh["names"]
        deck: dict[str, int] = {}
        for j, dc in zip(sh["entries"][lo:hi], sh["deck_cnt"][lo:hi]):
            c = int(dc)
            if c > 0:
                nm = names[int(j)]
                deck[nm] = deck.get(nm, 0) + c   # duplicate printings of one name merge
        return {"deck": deck, "wins": float(sh["wins"][k]), "games": float(sh["games"][k]),
                "bucket": float(sh["bucket"][k]), "set_code": sh["set"], "event": sh["event"],
                "is_traditional": sh["is_trad"]}


class CardRowCache:
    """name -> (static row, (is_land, is_creature, cmc)). Memoized; the same few hundred names
    recur across every deck in a set."""

    def __init__(self, embedder, features: CardFeatureTable):
        self.embedder = embedder
        self.features = features
        self.static_dim = embedder.dim + features.dim
        self._rows: dict[str, np.ndarray | None] = {}
        self._meta: dict[str, tuple] = {}

    def row(self, name: str):
        if name in self._rows:
            return self._rows[name]
        canonical = self.features.resolve_name(name)
        if canonical is None:
            self._rows[name] = None
            self._meta[name] = (0.0, 0.0, 0.0)
            return None
        emb = self.embedder.embed_name(canonical).detach().cpu().numpy().astype(np.float32)
        struct = np.asarray(self.features.vector(canonical), dtype=np.float32)
        row = np.concatenate([emb, struct])
        f = self.features.features(canonical)
        self._meta[name] = (float("land" in f.types), float("creature" in f.types), float(f.cmc))
        self._rows[name] = row
        return row

    def meta(self, name: str) -> tuple:
        if name not in self._meta:
            self.row(name)
        return self._meta[name]


def encode_decks(decks: list[dict[str, int]], cache: CardRowCache):
    """-> (static (B,N,D), counts (B,N), valid (B,N) bool, scalars (B,DECK_SCALARS)), numpy.

    One numpy scratch, one transfer -- building batches with per-card GPU ops is what left the
    builder CPU-bound.
    """
    rows_per, cnt_per, scal = [], [], []
    for deck in decks:
        rows, cnts = [], []
        n_cards = n_lands = n_creat = 0.0
        cmc_sum = cmc_n = 0.0
        for nm, c in deck.items():
            r = cache.row(nm)
            is_land, is_creat, cmc = cache.meta(nm)
            n_cards += c
            n_lands += c * is_land
            n_creat += c * is_creat
            if not is_land:
                cmc_sum += c * cmc
                cmc_n += c
            if r is None:
                continue          # unresolvable name: still counted in the scalars, no token
            rows.append(r)
            cnts.append(float(c))
        if not rows:              # degenerate deck (nothing resolved) -- one zero token
            rows = [np.zeros(cache.static_dim, dtype=np.float32)]
            cnts = [0.0]
        rows_per.append(np.stack(rows))
        cnt_per.append(np.asarray(cnts, dtype=np.float32))
        scal.append([n_cards / 40.0, n_lands / 17.0, n_creat / 15.0,
                     len(deck) / 23.0, (cmc_sum / cmc_n if cmc_n else 0.0) / 3.0])
    b = len(decks)
    n = max(r.shape[0] for r in rows_per)
    static = np.zeros((b, n, cache.static_dim), dtype=np.float32)
    counts = np.zeros((b, n), dtype=np.float32)
    valid = np.zeros((b, n), dtype=bool)
    for i, (r, c) in enumerate(zip(rows_per, cnt_per)):
        static[i, :r.shape[0]] = r
        counts[i, :len(c)] = c
        valid[i, :r.shape[0]] = True
    return static, counts, valid, np.asarray(scal, dtype=np.float32)


# --------------------------------------------------------------------------- model
class DeckValueNet(nn.Module):
    """deck multiset (+ skill, + event) -> logit of expected win rate.

    Same card representation and pooler as DeckBuilderNet/DraftNet so D can be read as "the
    builder's own view of a deck, scored against outcomes" rather than a separate world model.
    """

    def __init__(self, static_dim: int, d_model: int = 256, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.static_dim = static_dim
        self.card_proj = nn.Sequential(
            nn.Linear(static_dim + COUNT_DIM, d_model),
            nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.deck_pool = SetPool(d_model, n_heads)
        self.scalar_proj = nn.Sequential(
            nn.Linear(DECK_SCALARS, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # *** SKILL IS CONDITIONING, NOT A COVARIATE. ***
        # Additive with a ZERO-INITIALISED output layer, exactly as draft_net.skill_proj: the path
        # is an exact no-op before it is trained, so "no skill supplied" and "untrained skill path"
        # are the same model. Conditioning rather than filtering because weak and strong builders
        # differ SYSTEMATICALLY (card strength correlates strongly with high-minus-low maindeck
        # rate), so a filtered corpus throws away most of the data to remove a modelable bias.
        # And note what conditioning does NOT license: regressing win rate on bucket and calling
        # the residual "deck quality" would be wrong, because bucket IS the player's win rate --
        # a lagged, better-sampled copy of the target that already contains their building skill.
        self.skill_proj = nn.Sequential(
            nn.Linear(SKILL_FEATS, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        nn.init.zeros_(self.skill_proj[-1].weight)
        nn.init.zeros_(self.skill_proj[-1].bias)
        self.event_proj = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        nn.init.zeros_(self.event_proj[-1].weight)
        nn.init.zeros_(self.event_proj[-1].bias)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    @staticmethod
    def _count_features(counts: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        size = (counts * valid).sum(dim=1, keepdim=True).clamp(min=1.0)
        return torch.stack([counts / 4.0, counts / size, (counts >= 2).float()], dim=-1)

    def forward(self, static: torch.Tensor, counts: torch.Tensor, valid: torch.Tensor,
                scalars: torch.Tensor, skill: torch.Tensor | None = None,
                is_traditional: torch.Tensor | None = None) -> torch.Tensor:
        """-> (B,) LOGIT of the expected win rate (caller sigmoids)."""
        tokens = self.card_proj(torch.cat([static, self._count_features(counts, valid)], dim=-1))
        ctx = self.deck_pool(tokens, valid) + self.scalar_proj(scalars)
        if skill is not None:
            ctx = ctx + self.skill_proj(skill_features(skill))
        if is_traditional is not None:
            ctx = ctx + self.event_proj(is_traditional.unsqueeze(-1))
        return self.head(ctx).squeeze(-1)


def load_deck_value_net(path: Path, device: torch.device) -> tuple[DeckValueNet, dict]:
    """Load a checkpoint written by this trainer. Used by tools/deck_value_propagate.py."""
    payload = torch.load(path, map_location=device, weights_only=False)
    net = DeckValueNet(static_dim=int(payload["static_dim"]),
                       d_model=int(payload.get("d_model", 256))).to(device)
    net.load_state_dict(payload["model_state_dict"])
    net.eval()
    return net, payload


@torch.no_grad()
def score_decks(net: DeckValueNet, cache: CardRowCache, decks: list[dict[str, int]],
                skill: float | list[float] | None, is_traditional: float | None,
                device: torch.device, batch_size: int = 256) -> np.ndarray:
    """decks -> predicted win rates (B,). *** PASS EVERY CONDITIONING INPUT THE NET WAS TRAINED
    WITH. *** Additive conditioning modules are not identity once trained, so omitting skill or
    the event flag runs D outside its trained regime and returns a plausible wrong number."""
    out = np.zeros(len(decks), dtype=np.float64)
    sk = ([skill] * len(decks)) if (skill is None or isinstance(skill, (int, float))) else list(skill)
    for lo in range(0, len(decks), batch_size):
        chunk = decks[lo:lo + batch_size]
        st, cn, va, sc = encode_decks(chunk, cache)
        logit = net(torch.from_numpy(st).to(device), torch.from_numpy(cn).to(device),
                    torch.from_numpy(va).to(device), torch.from_numpy(sc).to(device),
                    skill=(None if sk[lo] is None else
                           torch.tensor(sk[lo:lo + batch_size], dtype=torch.float32, device=device)),
                    is_traditional=(None if is_traditional is None else
                                    torch.full((len(chunk),), float(is_traditional), device=device)))
        out[lo:lo + len(chunk)] = torch.sigmoid(logit).cpu().numpy()
    return out


# --------------------------------------------------------------------------- evaluation
def decile_table(pred: np.ndarray, wins: np.ndarray, games: np.ndarray, n_bins: int = 10):
    """Sort decks by predicted quality, pool the ACTUAL win rate inside each bin.

    This -- not R^2 -- is the headline. At ~9 games/deck the per-deck observation is mostly
    binomial noise, so a genuine effect appears as a tiny R^2; pooling ~n/10 decks per bin averages that noise
    down to something readable while keeping the answer in win-rate points.
    Returns (rows, spread_pp) where rows = [(i, n_decks, n_games, mean_pred, actual_wr, se)].
    """
    if len(pred) < n_bins:
        return [], float("nan")
    order = np.argsort(pred, kind="mergesort")
    bins = np.array_split(order, n_bins)
    rows = []
    for i, b in enumerate(bins):
        g = games[b].sum()
        a = wins[b].sum() / max(g, 1.0)
        rows.append((i, len(b), float(g), float(pred[b].mean()), float(a),
                     float(np.sqrt(max(a * (1 - a), 1e-9) / max(g, 1.0)))))
    return rows, 100.0 * (rows[-1][4] - rows[0][4])


def fmt_table(rows, title: str) -> str:
    out = [f"  {title}", "    bin   n_decks   n_games   pred_wr   actual_wr   +/-"]
    for i, n, g, p, a, se in rows:
        out.append(f"    {i:>3}   {n:>7}   {g:>7.0f}   {p:>7.3f}   {a:>9.3f}   {se:.3f}")
    return "\n".join(out)


def r2_and_ceiling(pred: np.ndarray, wins: np.ndarray, games: np.ndarray) -> tuple[float, float, float]:
    """(weighted R^2, binomial noise ceiling on R^2, weighted var of the observed win rate).

    SECONDARY DIAGNOSTIC ONLY. The ceiling is what R^2 an ORACLE could reach: observed variance is
    true-quality variance plus binomial sampling variance p(1-p)/games, and the latter is most of
    it at these sample sizes. An R^2 close to that ceiling is a good model, however small it is.
    """
    obs = wins / np.maximum(games, 1.0)
    w = games / games.sum()
    mu = float((w * obs).sum())
    var_obs = float((w * (obs - mu) ** 2).sum())
    noise = float((w * (mu * (1 - mu) / np.maximum(games, 1.0))).sum())
    sse = float((w * (obs - pred) ** 2).sum())
    r2 = 1.0 - sse / max(var_obs, 1e-12)
    return r2, 1.0 - noise / max(var_obs, 1e-12), var_obs


def report(name: str, pred, wins, games, bucket, n_bins: int = 10, strata: int = 3,
           show_r2: bool = True) -> float:
    """Print the decile table overall and stratified by skill bucket. -> overall spread in pp.

    ``show_r2=False`` for scores that are not on a win-rate scale (the card-strength control):
    squared error against an arbitrary scale is meaningless, while the decile table -- which only
    uses the score's ORDER -- stays comparable.
    """
    rows, spread = decile_table(pred, wins, games, n_bins)
    print(f"\n=== {name}: {len(pred)} decks, {games.sum():.0f} games ===")
    if rows:
        print(fmt_table(rows, "ALL SKILL LEVELS"))
        print(f"    top-minus-bottom decile: {spread:+.2f} pp")
    if show_r2:
        r2, ceiling, var_obs = r2_and_ceiling(pred, wins, games)
        # A ceiling <= 0 means observed variance came in at or below the binomial expectation --
        # normal on a few hundred decks, and a sign the sample is too small to read R^2 at all.
        print(f"    [secondary] weighted R^2 = {r2:.4f}   binomial noise ceiling = {ceiling:.4f}   "
              f"var(observed wr) = {var_obs:.4f}")
    # *** STRATIFY, DO NOT REGRESS OUT. *** bucket is the player's own win rate; the honest use is
    # to check the deck effect SURVIVES inside a narrow band of player ability.
    qs = np.quantile(bucket, np.linspace(0, 1, strata + 1))
    for s in range(strata):
        lo, hi = qs[s], qs[s + 1]
        m = (bucket >= lo) & (bucket <= hi if s == strata - 1 else bucket < hi)
        if m.sum() < n_bins * 5:
            continue
        srows, sspread = decile_table(pred[m], wins[m], games[m], n_bins)
        if srows:
            print(fmt_table(srows, f"SKILL BUCKET [{lo:.3f}, {hi:.3f}]  n={int(m.sum())}"))
            print(f"    top-minus-bottom decile: {sspread:+.2f} pp")
    return spread


def strength_baseline_scores(decks: list[dict[str, int]], strength: dict[str, float],
                             cache: CardRowCache) -> np.ndarray:
    """Mean cross-format card strength over the deck's NON-LAND cards -- the trivial control. If D
    cannot beat this decile spread it has learned nothing beyond 'good cards are good'."""
    out = np.zeros(len(decks))
    for i, d in enumerate(decks):
        tot = n = 0.0
        for nm, c in d.items():
            if cache.meta(nm)[0]:      # land
                continue
            s = strength.get(nm)
            if s is None:
                continue
            tot += c * s
            n += c
        out[i] = tot / n if n else 0.0
    return out


def load_card_strength(path: Path, target: str = "gih_wr") -> dict[str, float]:
    out: dict[str, float] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("target") != target:
                continue
            out[r["card"]] = float(r.get("strength_shrunk", r.get("strength", 0.0)))
    return out


# --------------------------------------------------------------------------- training
def make_batch(store: DeckValueStore, idx: list[int], cache: CardRowCache, device):
    ex = [store[i] for i in idx]
    st, cn, va, sc = encode_decks([e["deck"] for e in ex], cache)
    t = lambda a: torch.from_numpy(a).to(device)
    return (t(st), t(cn), t(va), t(sc),
            torch.tensor([e["bucket"] for e in ex], dtype=torch.float32, device=device),
            torch.tensor([e["is_traditional"] for e in ex], dtype=torch.float32, device=device),
            torch.tensor([e["wins"] for e in ex], dtype=torch.float32, device=device),
            torch.tensor([e["games"] for e in ex], dtype=torch.float32, device=device))


def binomial_loss(logit, wins, games):
    """Binomial NLL up to a constant: BCE against the empirical rate, weighted by games.

    Equivalent to summing per-GAME cross entropy, which is the point -- a 9-game deck should carry
    9/4 the gradient of a 4-game deck, not the same as one row.
    """
    rate = wins / games.clamp(min=1.0)
    per = F.binary_cross_entropy_with_logits(logit, rate, reduction="none")
    return (per * games).sum() / games.sum().clamp(min=1.0)


@torch.no_grad()
def predict_all(net, store, idx, cache, device, batch_size=256):
    net.eval()
    preds, wins, games, buckets = [], [], [], []
    for lo in range(0, len(idx), batch_size):
        chunk = idx[lo:lo + batch_size]
        st, cn, va, sc, bk, ev, w, g = make_batch(store, chunk, cache, device)
        preds.append(torch.sigmoid(net(st, cn, va, sc, skill=bk, is_traditional=ev)).cpu().numpy())
        wins.append(w.cpu().numpy()); games.append(g.cpu().numpy()); buckets.append(bk.cpu().numpy())
    net.train()
    return (np.concatenate(preds), np.concatenate(wins).astype(np.float64),
            np.concatenate(games).astype(np.float64), np.concatenate(buckets))


def train(args):
    device = torch.device(args.device)
    features = CardFeatureTable(args.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    embedder = MatrixEmbeddingTable(args.embed_matrix, device)
    cache = CardRowCache(embedder, features)

    store = DeckValueStore(args.deck_store, min_games=args.min_games, sets=args.sets,
                           exclude=args.exclude_sets, max_decks=args.max_decks)
    by_set = store.indices_by_set()
    print(f"deckbuild store: {len(store)} builds across {len(store.shards)} shards "
          f"(min_games={args.min_games}); per set: "
          f"{ {k: len(v) for k, v in sorted(by_set.items())} }")

    val_sets = {base_set_code(s) for s in parse_val_sets(args.val_sets)}
    train_idx: list[int] = []
    val_idx: list[int] = []
    if val_sets:
        missing = val_sets - set(by_set)
        if missing:
            print(f"WARNING: --val-sets {sorted(missing)} matched NO set in the corpus "
                  f"(available {sorted(by_set)})")
        if not (val_sets & set(by_set)):
            raise ValueError("--val-sets matched no loaded set; refusing to run, since selection "
                             "would silently fall back to the in-corpus split")
        for sc, idxs in by_set.items():
            (val_idx if sc in val_sets else train_idx).extend(idxs)
        print(f"HELD-OUT SETS (no gradient): {sorted(val_sets & set(by_set))} -> {len(val_idx)} decks")
    else:
        # Fallback: split BY DRAFT GROUP inside each set. A player's successive builds come from
        # ONE pool and differ by a card or two, so splitting on builds puts a near-duplicate of a
        # val deck in train and inflates exactly the number being read.
        print("WARNING: no --val-sets. Falling back to an IN-CORPUS split (held-out DRAFTS, same "
              "sets) -- this measures in-domain fit, not the cross-set generalisation D is for.")
        rng = random.Random(42)
        for sc, idxs in by_set.items():
            gids = sorted({store.group_of(i) for i in idxs})
            rng.shuffle(gids)
            vg = set(gids[:max(1, int(len(gids) * args.val_fraction))])
            for i in idxs:
                (val_idx if store.group_of(i) in vg else train_idx).append(i)
    if not train_idx or not val_idx:
        raise ValueError(f"empty split: {len(train_idx)} train / {len(val_idx)} val")
    print(f"split: {len(train_idx)} train, {len(val_idx)} val")
    if args.max_val and len(val_idx) > args.max_val:
        val_idx = val_idx[::max(1, len(val_idx) // args.max_val)][:args.max_val]
        print(f"  (val capped to {len(val_idx)} decks for eval speed)")

    net = DeckValueNet(static_dim=cache.static_dim, d_model=args.d_model).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = random.Random(0)
    best = -float("inf")
    stale = 0

    def _save(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": net.state_dict(), "static_dim": cache.static_dim,
                    "d_model": args.d_model, "embed_matrix": str(args.embed_matrix),
                    "val_sets": sorted(val_sets), "trained_sets": sorted(set(by_set) - val_sets),
                    "min_games": args.min_games, "steps": args.steps}, path)

    net.train()
    for step in range(args.steps):
        batch = [train_idx[rng.randrange(len(train_idx))] for _ in range(args.batch)]
        st, cn, va, sc, bk, ev, w, g = make_batch(store, batch, cache, device)
        loss = binomial_loss(net(st, cn, va, sc, skill=bk, is_traditional=ev), w, g)
        opt.zero_grad(); loss.backward(); opt.step()

        if step % args.eval_every == 0 or step == args.steps - 1:
            pred, vw, vg, vb = predict_all(net, store, val_idx, cache, device, args.batch)
            vloss = float(np.average(-(vw / np.maximum(vg, 1)) * np.log(np.clip(pred, 1e-6, 1)) -
                                     (1 - vw / np.maximum(vg, 1)) * np.log(np.clip(1 - pred, 1e-6, 1)),
                                     weights=vg))
            _, spread = decile_table(pred, vw, vg, args.bins)
            r2, ceiling, _ = r2_and_ceiling(pred, vw, vg)
            marker = ""
            # *** SELECT ON EFFECT SIZE, NOT LOSS OR R^2. *** The decile spread is the quantity the
            # propagator actually needs D to have (it differences V along a pool), and a binomial
            # loss can improve by getting the global mean righter while ranking no better.
            if spread > best:
                best, stale, marker = spread, 0, " *best*"
                _save(args.out)
            else:
                stale += 1
            print(f"step {step:5d}  train_loss={loss.item():.4f}  val_loss={vloss:.4f}  "
                  f"spread={spread:+.2f}pp  R2={r2:.4f}/{ceiling:.4f}{marker}", flush=True)
            if args.patience and stale >= args.patience:
                print(f"early stop: {stale} evals without a better spread (best {best:+.2f}pp)")
                break

    _save(args.out.with_name(args.out.stem + "_final" + args.out.suffix))
    # Report the checkpoint that was actually SELECTED, not whatever the last step produced --
    # otherwise the headline table describes a model nobody will load.
    if args.out.exists():
        net.load_state_dict(torch.load(args.out, map_location=device,
                                       weights_only=False)["model_state_dict"])
    pred, vw, vg, vb = predict_all(net, store, val_idx, cache, device, args.batch)
    label = f"HELD-OUT SETS {sorted(val_sets)}" if val_sets else "held-out DRAFTS (in-corpus)"
    report(f"D(deck, skill) on {label}", pred, vw, vg, vb, args.bins)
    if args.card_strength and Path(args.card_strength).exists():
        strength = load_card_strength(args.card_strength)
        decks = [store[i]["deck"] for i in val_idx]
        report("CONTROL: mean card strength (no model)",
               strength_baseline_scores(decks, strength, cache), vw, vg, vb, args.bins,
               show_r2=False)
    print(f"\nbest -> {args.out}  (decile spread {best:+.2f}pp)")
    return net


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deck-store", type=Path, default=ROOT / "data" / "17lands" / "deckbuilds")
    p.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    p.add_argument("--embed-matrix", type=Path, default=ROOT / "data" / "az" / "card_embeddings.bin")
    p.add_argument("--card-strength", type=Path,
                   default=ROOT / "data" / "17lands" / "card_strength.jsonl",
                   help="cross-format per-card strength, used ONLY as a no-model control decile "
                        "table at the end of the run")
    p.add_argument("--sets", nargs="*", default=None, help="restrict to these set codes")
    p.add_argument("--exclude-sets", nargs="*", default=[],
                   help="never load these sets (keeps them out-of-sample for downstream eval); "
                        "to hold a set out of TRAINING but still score it, use --val-sets")
    p.add_argument("--val-sets", default="",
                   help="comma/space separated set codes held out of TRAINING and used for the "
                        "decile report and checkpoint selection. Both events of a set are held "
                        "out together (Premier and Traditional share a card pool), and a _trad "
                        "suffix is stripped. Empty falls back to an in-corpus by-draft split.")
    p.add_argument("--min-games", type=int, default=3,
                   help="drop builds with fewer recorded games; below ~3 the win rate is almost "
                        "pure binomial noise even after games-weighting")
    p.add_argument("--max-decks", type=int, default=0,
                   help="cap kept builds PER SHARD (0 = no cap), evenly spaced. For smoke tests.")
    p.add_argument("--max-val", type=int, default=40000,
                   help="cap the val set for eval speed (0 = no cap)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=512,
                   help="larger batches can fall off a GPU-memory slowdown cliff on this box; "
                        "raise it only after checking throughput")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bins", type=int, default=10, help="quantile bins in the decile table")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--patience", type=int, default=0,
                   help="stop after N evals with no better decile spread (0 = never)")
    p.add_argument("--val-fraction", type=float, default=0.1,
                   help="only used by the no---val-sets fallback split")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "deckbuild" / "deck_value.pt")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
