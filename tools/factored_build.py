"""The FACTORED builder's two nets: load, score exactly as the Java actor did, check, and train.

Java: forge.azbridge.NetBuilder.buildFactored. Per seat, two decisions from two nets, each net
queried ONCE at the empty prefix on the seat's pool:

    land   how many lands (one row)   -- tools/draft_state.FactoredBuildBatcher.land_scores
    spell  which 40-L spells          -- ... group_scores(role="spell")

Which L lands is not a net's: the limited mana solve chooses them (NetBuilder.limitedManaSolve; the mana net that did
is retired, its corpus rows were kind 2).

*** WHY IT IS FACTORED. *** With one net deciding the whole deck, land count was a coarse summary
of 40 high-entropy steps, and the policy gradient's push on it barely correlated with reward x
(lands - mean); the update was indistinguishable from training on shuffled
rewards. As its own decision, the gradient on land count IS that statistic.

*** THE UPDATE: ONE STEP PER GENERATION, GATE OFF, ADAM STATE CARRIED ACROSS GENERATIONS. ***
- One full-batch step per net per generation. Several steps on one generation's decks add no
  information -- they take a bigger step in the same noisy direction (visiting order alone moved the
  land count +-1.7 per generation under the old per-deck steps).
- NeuRD's threshold gate is OFF for all three nets. It exists to stop unbounded LOGITS growing; these
  scores are bounded by construction (a composition times a deck size, minus counts; a Gaussian over
  land counts), and on card-unit scores the gate blocked only the UPWARD push on high-share cards --
  it made ~10-11 lands an attractor from both sides.
- The optimiser's state is saved in the checkpoint and restored. A single step from a FRESH Adam
  (beta1 = 0) moves every weight by exactly +-lr whatever its gradient's size -- the magnitude-blind
  noise the one-step design exists to remove.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch

from mtg_az import rnad, train_speed
from mtg_deckbuild.net import (PICK_HEAD_PREFIXES, DeckBuilderNet, has_board, has_field, has_land_head, has_land_input,
                               has_sb_wwd, has_mana_feat, has_fit_feat, pick_params)

ROLES = ("land", "spell")
INIT_LAND_SIGMA = 1.3          # the land-count spread the single-net decode sampled per pool
# *** WHY THE LAND COUNT STARTS ABOVE THE NET'S LAND SHARE. *** The warm-start builder imitated
# humans across many 17lands sets, who play about 15 BASICS and nearly 17 lands in all -- the rest
# are drafted duals. It learned the basics habit, not the total: on M10, whose pools carry few
# nonbasic lands, it built too few lands, where a human with such a pool plays nearly 17. The
# offset starts the land decision at the human total.
INIT_LAND_OFFSET = 1.3


def role_path(work: Path, role: str, suffix: str = ".pt") -> Path:
    return Path(work) / f"builder_{role}{suffix}"


class Role:
    """One of the three nets, plus the land net's sigma, plus its persisted optimiser."""

    def __init__(self, role: str, path: Path, static_dim: int, device, trainable: bool = True, speed=None):
        """`speed`: the trainer's parsed args, for train_speed.prepare_net (--static-table, --compile); None leaves
        the net eager and dense."""
        self.role = role
        self.path = Path(path)
        self.ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = DeckBuilderNet(static_dim=static_dim, d_model=self.ck["d_model"], use_meta=False,
                                  board=has_board(self.ck["model_state_dict"]),
                                  sb_wwd=has_sb_wwd(self.ck["model_state_dict"]),
                                  mana_feat=has_mana_feat(self.ck["model_state_dict"]),
                                  fit_feat=has_fit_feat(self.ck["model_state_dict"]),
                                  land_input=has_land_input(self.ck["model_state_dict"]),
                                  land_head=has_land_head(self.ck["model_state_dict"]),
                                  field=has_field(self.ck["model_state_dict"]))
        self.net.load_state_dict(self.ck["model_state_dict"])
        self.net.to(device)
        self.log_sigma = None
        self.land_offset = None
        self.offset_frozen = False
        if role == "land":
            if "land_log_sigma" not in self.ck:
                raise SystemExit(f"{path} is the LAND net but carries no land_log_sigma")
            self.log_sigma = torch.tensor(float(self.ck["land_log_sigma"]), device=device,
                                          requires_grad=trainable)
            # *** A FOLDED OFFSET IS FROZEN AT 0. *** tools/fold_land_offset.py distils the offset into the net's land
            # share (the land role's only output is L_hat) and sets this flag: with no signal left for it (gens 145-155,
            # exact PG z ~1.1) Adam at beta1=0 took full-size random steps on it, and it duplicated the net's level.
            self.offset_frozen = bool(self.ck.get("land_offset_frozen", False))
            self.land_offset = torch.tensor(float(self.ck.get("land_offset", 0.0)), device=device,
                                            requires_grad=trainable and not self.offset_frozen)
        if not trainable:
            self.net.eval()
            for p in self.net.parameters():
                p.requires_grad_(False)
        if speed is not None:
            train_speed.prepare_net(self.net, speed, "builder %s%s" % (role, "" if trainable else " (reference)"))

    def _net_params(self):
        """The net's parameters in the optimiser's FIRST group: everything but the sideboard path's value input
        (sb_wwd_proj: the build loss never reaches it, and the saved optimiser state predates it) and the pick head
        (its own group, see pick())."""
        return [p for n, p in self.net.named_parameters()
                if not n.startswith("sb_wwd_proj.") and not n.startswith(PICK_HEAD_PREFIXES)]

    def pick(self):
        """The residual pick scorer's parameters while the net has it switched on, else none: off, it is not part of
        the function and takes no step. Its own LAST optimiser group, so a state saved before it was switched on
        loads by gaining one group, with every other parameter's index unchanged."""
        return pick_params(self.net) if bool(self.net.pick_on) else []

    def params(self):
        """The parameters the build update trains."""
        return self._net_params() + self.scalars() + self.pick()

    def scalars(self):
        """The land role's TRAINED scalars: sigma, and the offset unless it has been folded into the net."""
        if self.log_sigma is None or self.net.land_head:
            return []                     # a categorical land head decides the count: sigma and offset are not used
        return [self.log_sigma] + ([] if self.offset_frozen else [self.land_offset])

    def optimizer(self, lr: float, beta1: float, scalar_lr: float | None = None, kind: str = "adam"):
        """Adam over the net, plus -- for the LAND net -- a SECOND group for sigma and the offset.

        *** kind="sgd": A STEP PROPORTIONAL TO THE GRADIENT. *** Adam divides each weight's gradient by that weight's
        recent gradient size, so a gradient that is only noise (a reward shrunk to ~0 because the games did not resolve
        it) still moves every weight a full step, fresh or carried state alike. Plain SGD moves as far as the gradient
        says: no evidence, no step. The constructed builder's loop (tools/build_loop.py) uses it; no state is kept.

        *** THE TWO SCALARS GET THEIR OWN LEARNING RATE. *** At the net's 1e-5, Adam moves a scalar
        by a negligible amount per generation: sigma was effectively frozen at its
        initial value over a whole run. `scalar_lr` None keeps the old single group (and the old behaviour).

        A checkpoint saved with ONE group is converted, not refused: the same parameter order, split
        at the net/scalar boundary, and the two scalars' moments DROPPED -- their gradient changes
        definition (see train_role), so the old second-moment estimate describes a different signal.
        """
        sc = self.scalars()
        if kind == "sgd":
            groups = [{"params": self._net_params() + self.pick(), "lr": lr}]
            if sc:
                groups.append({"params": sc, "lr": scalar_lr if scalar_lr is not None else lr})
            return torch.optim.SGD(groups, lr=lr)
        if kind != "adam":
            raise ValueError(f"unknown optimizer kind {kind!r}")
        if sc and scalar_lr is not None:
            groups = [{"params": self._net_params(), "lr": lr},
                      {"params": sc, "lr": scalar_lr}]
        else:
            groups = [{"params": self._net_params() + sc, "lr": lr}]
        lrs = [g["lr"] for g in groups]
        pk = self.pick()
        if pk:
            groups.append({"params": pk, "lr": lr})
            lrs.append(lr)
        opt = torch.optim.Adam(groups, lr=lr, betas=(beta1, 0.999))
        # *** A STATE SAVED BY SGD IS NOT RESTORED. *** It holds no moments and groups the parameters differently (the
        # pick head shares the net's group), so loading it would refuse the group sizes or graft SGD's settings onto
        # Adam. A run switched from SGD to Adam starts its moments fresh, which is all that state could have said.
        saved = self.ck.get("optim_state_dict")
        if saved is not None and not all("betas" in g for g in saved["param_groups"]):
            saved = None
        if saved is not None:
            sd = copy.deepcopy(saved)
            n_base = len(groups) - (1 if pk else 0)
            if len(sd["param_groups"]) == 1 and n_base == 2:
                ids = sd["param_groups"][0]["params"]
                n_net = len(groups[0]["params"])
                g0 = dict(sd["param_groups"][0])
                sd["param_groups"] = [dict(g0, params=ids[:n_net]), dict(g0, params=ids[n_net:])]
                for i in ids[n_net:]:
                    sd["state"].pop(i, None)
            if pk and len(sd["param_groups"]) == n_base:
                # Saved before the head was switched on: it gains its own group, with no moments yet.
                start = sum(len(g["params"]) for g in sd["param_groups"])
                sd["param_groups"] = list(sd["param_groups"]) + [
                    dict(sd["param_groups"][0], params=list(range(start, start + len(pk))))]
            opt.load_state_dict(sd)
        for g, want in zip(opt.param_groups, lrs):
            g["lr"] = want                      # the saved lr would otherwise override the flag
            g["betas"] = (beta1, 0.999)
        return opt

    def save(self, path: Path, static_dim: int, opt=None) -> None:
        out = {"model_state_dict": self.net.state_dict(), "static_dim": static_dim,
               "d_model": self.ck["d_model"], "role": self.role}
        if self.log_sigma is not None:
            out["land_log_sigma"] = float(self.log_sigma.detach())
            out["land_offset"] = float(self.land_offset.detach())
            out["land_offset_frozen"] = self.offset_frozen
        if opt is not None:
            out["optim_state_dict"] = opt.state_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)


def split_warm_start(src: Path, work: Path, sigma: float = INIT_LAND_SIGMA,
                     offset: float = INIT_LAND_OFFSET) -> None:
    """Copies of a single-net builder checkpoint -> builder_{land,spell}.pt.

    With the three nets equal and sigma at its initial value the factored actor builds what the
    single-net decode built: the same land share, the same land spread per pool, the same spells and lands.
    """
    ck = torch.load(src, map_location="cpu", weights_only=False)
    for role in ROLES:
        out = {"model_state_dict": ck["model_state_dict"], "static_dim": ck["static_dim"],
               "d_model": ck["d_model"], "role": role, "warm_start_from": str(src)}
        if role == "land":
            out["land_log_sigma"] = math.log(sigma)
            out["land_offset"] = float(offset)
        torch.save(out, role_path(work, role))


def role_state(role: Role, seat: dict) -> dict:
    """The state this role's net was queried at for one seat."""
    # the SPELL net may have been queried before every spell step (corpus "spell_query"); seat["state_s"] holds one
    # state per spell row, so its logits and value are one row per step.
    st = seat.get("state_s", seat["state"]) if role.role == "spell" else seat["state"]
    return with_fit(role, seat, st)


def with_fit(role: Role, seat: dict, st: dict) -> dict:
    """The state with the seat's colour-fit input added when this role's net reads it (DeckBuilderNet.fit_feat):
    one row per state row, the pool's fit being the same at every step of the seat."""
    if not getattr(role.net, "fit_feat", False):
        return st
    return dict(st, fit_feats=seat["fit_feats"].expand(st["deck_counts"].shape[0], -1, -1))


def _forward(role: Role, state: dict, **kw):
    """The role's net on a state: (logits, value, land-count logits or None). The categorical land head reads the
    context, so a net that has one is asked for it."""
    if role.net.land_head:
        logits, value, ctx = role.net(**state, return_ctx=True, **kw)
        return logits, value, role.net.land_count_head(ctx)
    logits, value = role.net(**state, **kw)
    return logits, value, None


def scores(role: Role, batcher, seat: dict):
    """(scores, logp, legal, chosen, value) for this role's rows of one seat, exactly as the actor."""
    logits, value, land_logits = _forward(role, role_state(role, seat))
    return finish_scores(role, batcher, seat, logits, value, land_logits)


# The static tables are one (1, slots, static_dim) table per set, expanded; every other key has one row per state.
_STATIC_KEYS = ("deck_static", "pool_static", "format_static")
# Every key of a builder net's state (DeckBuilderNet.forward's arguments).
STATE_KEYS = ("deck_static", "deck_counts", "deck_limits", "deck_valid", "pool_static", "pool_counts", "pool_limits",
              "pool_valid", "cand_legal", "format_static", "skill", "is_traditional")


def stack_states(states):
    """Several seats' states as one batch: the static tables (one per set) expanded, every other key concatenated."""
    out = {}
    for k in STATE_KEYS:
        xs = [s[k] for s in states]
        out[k] = xs[0].expand(len(xs), *xs[0].shape[1:]) if k in _STATIC_KEYS else torch.cat(xs, 0)
    return out


def scores_many(role: Role, batcher, seats: list) -> list:
    """[scores(role, batcher, s) for s in seats] from ONE net forward over all their states.

    *** WHY. *** One seat's state is one to forty rows, so a forward per seat is a few milliseconds of kernel
    launches around very little arithmetic, and the build update made several per seat per epoch. Stacking the
    seats' rows is the same per-row function: every row of DeckBuilderNet's forward depends only on its own inputs.
    The format context depends on nothing but the set's static table, so it is computed once for the stack and
    passed as `format_ctx` -- the forward's own short-circuit, the same function as pooling it per row.
    All seats must come from ONE batcher (one set: one universe, one static table)."""
    states = [role_state(role, s) for s in seats]
    sizes = [int(st["deck_counts"].shape[0]) for st in states]
    logits, value, land_logits = forward_states(role, states)
    out, o = [], 0
    for s, m in zip(seats, sizes):
        out.append(finish_scores(role, batcher, s, logits[o:o + m], value[o:o + m],
                                 None if land_logits is None else land_logits[o:o + m]))
        o += m
    return out


def forward_states(role: Role, states: list):
    """(logits, value, land-count logits or None) of the role's net over several states of ONE set, stacked into one
    forward: every row of DeckBuilderNet's forward depends only on its own inputs, the static tables are one table per
    set (expanded, never copied), and the format context is computed once and passed as `format_ctx`."""
    keys = set(states[0])
    if any(set(st) != keys for st in states):
        raise ValueError("states with different keys cannot share a forward")
    n = sum(int(st["deck_counts"].shape[0]) for st in states)
    cat = {}
    for k in keys:
        if k in _STATIC_KEYS:
            cat[k] = states[0][k][:1].expand(n, *states[0][k].shape[1:])
        else:
            cat[k] = torch.cat([st[k] for st in states], 0)
    fs = cat.pop("format_static")
    return _forward(role, cat, format_ctx=role.net.encode_format(fs[:1]))


def finish_scores(role: Role, batcher, seat: dict, logits, value, land_logits=None):
    """`scores` after the net: the decision's scores, legal set, log-policy and chosen index."""
    if role.role == "land":
        sc, _ = batcher.land_scores(logits, seat, role.log_sigma, role.land_offset, land_logits)
        legal = torch.ones_like(sc, dtype=torch.bool)
        chosen = torch.tensor([seat["i_l"]], device=sc.device)
    else:
        sc, legal = batcher.group_scores(logits, seat, role.role)
        chosen = seat["ch_s"]
    logp = torch.log_softmax(sc.masked_fill(~legal, float("-inf")), dim=-1)
    return sc, logp, legal, chosen, value


def _tab(args, batcher, key):
    """This BATCHER's per-card table. See train_draft_rnad._tab -- same hazard, same fix: a table
    built on M10's 229-card axis indexed with M15's 249 ids is a CUDA device-side assert."""
    t = getattr(args, "tables", None)
    if t is None:
        return getattr(args, key, None)
    return t.get(getattr(batcher.u, "code", None), {}).get(key)


def _protected_colours(mode, args, batcher, counts, col, w, pool):
    """(S, 5) the colours a step's discount leaves alone, for the pool- and order-based modes of deck_cond_value."""
    S = counts.shape[0]
    if mode == "top2":
        # the one pool rule (train_draft_rnad.draft_protected_colours over good-card counts): the builder at a fresh
        # slate has no deck to read colours from, only its pool
        if pool is None:
            raise ValueError("build discount top2 needs the seat's pool")
        from tools.train_draft_rnad import draft_protected_colours
        good = (pool.to(counts.device).float() @ _tab(args, batcher, "build_good").to(counts.device)).cpu().numpy()
        if good.ndim == 2:
            # one pool per row (the stacked build step): each row's own protected colours
            return torch.as_tensor(draft_protected_colours(good), device=counts.device)
        keep = torch.as_tensor(draft_protected_colours(good[None, :])[0], device=counts.device)
        return keep.unsqueeze(0).expand(S, -1)
    # sequential: nothing discounted until the deck has spells of two colours, then the two it has most of
    have = counts @ col.float()                                                                  # (S, 5)
    two = (have > 0).sum(dim=-1, keepdim=True) >= 2
    keep = torch.zeros_like(have, dtype=torch.bool)
    keep.scatter_(1, torch.topk(have, 2, dim=-1).indices, True)
    return torch.where(two, keep, torch.ones_like(keep))


def deck_cond_value(args, counts, batcher=None, pool=None):
    """(S, n) per-card win-when-drawn value for the SPELL role, discounted by the DECK's colour fit.

    *** THIS TERM LIVES HERE BECAUSE THIS IS THE BUILDER THAT ACTUALLY RUNS. *** It was written into
    `train_draft_rnad.run_build_head` -- the LEGACY single-net branch, which the loop never enters
    (it takes the factored path whenever builder_spell.pt exists). So `--wwd-weight` was passed,
    the table loaded and printed its "N/234 builder slots matched" line every generation, and
    nothing consumed it -- discovered only after the weight had been raised and the
    resulting gate drop had been (wrongly) blamed on it. Any future per-card term for the builder
    goes here, and the `wwd_in_loss` readout below is how you check it fired.

    *** THE DISCOUNT RAMPS IN WITH THE DECK. *** Unlike a draft, an empty prefix is not "off
    colour", it is "colours not yet determined" -- every card's fit is 0 at step 0, so a raw
    discount would zero the whole term. `build_cond_full` is the deck size at which it reaches full
    strength. Colourless cards take no discount: their playability is already in `onplay`.
    """
    col = _tab(args, batcher, "build_col").to(counts.device)                  # (n, 5) bool, basics included
    w = _tab(args, batcher, "wwd_table").to(counts.device)                    # (n,) normalised per-card value
    have = counts @ col.float()                             # (S, 5)
    share = have / have.sum(dim=-1, keepdim=True).clamp(min=1.0)
    S, n = counts.shape[0], col.shape[0]
    big = torch.full((S, n, 5), 2.0, device=counts.device)
    fit = torch.where(col.unsqueeze(0).expand(S, -1, -1),
                      share.unsqueeze(1).expand(-1, n, -1), big).min(dim=-1).values
    fi = torch.clamp(torch.bucketize(fit, _tab(args, batcher, "fit_edges").to(counts.device), right=True) - 1,
                     0, _tab(args, batcher, "build_lift").shape[0] - 1)
    lift = _tab(args, batcher, "build_lift").to(counts.device)[fi]
    # *** ONLY A SPLASH IS DISCOUNTED. *** The grid's low cells are "how often does a card of a colour this thin make
    # the deck", measured from this builder's own decks. Discounting a real second colour by them made every
    # second-colour card worth less than a main-colour one, so the term pushed it out; the thinner colour then sat in a
    # lower cell and was discounted harder, and the grid, re-measured from those decks, fell further -- a loop whose only
    # resting point is one colour. A card whose colour is at least --build-splash-share of the deck counts in full; below
    # it (a splash) the grid still prices the card as hard to cast, which is what stops five-colour piles.
    mode = getattr(args, "build_discount", "splash")
    if mode == "splash":
        lift = torch.where(fit >= float(getattr(args, "build_splash_share", 1.01)), torch.ones_like(lift), lift)
    elif mode != "grid":
        # *** ONLY A CARD OUTSIDE THE PROTECTED COLOURS IS DISCOUNTED *** (the pool's top two, or the deck's first two)
        keep = _protected_colours(mode, args, batcher, counts, col, w, pool)                  # (S, 5)
        outside = (col.unsqueeze(0) & ~keep.unsqueeze(1)).any(dim=-1)                          # (S, n)
        lift = torch.where(outside, lift, torch.ones_like(lift))
    conf = (counts.sum(dim=-1, keepdim=True) / float(args.build_cond_full)).clamp(0.0, 1.0)
    lift = 1.0 - conf * (1.0 - lift)
    lift = torch.where(col.any(dim=-1).unsqueeze(0), lift, torch.ones_like(lift))
    # *** AN UNCASTABLE CARD IS A DEAD CARD, NOT A NEUTRAL ONE. ***
    # This used to return `w * lift`, i.e. it pulled an off-colour card's value toward ZERO. For a
    # good card that is the intended penalty (don't splash it -- the five-colour pile the docstring
    # above warns about). For a BAD card zero is an IMPROVEMENT on its true value, so going
    # off-colour was how a bad card escaped its own wwd penalty: the term simultaneously discouraged
    # good splashes and subsidised bad ones.
    #
    # The property this enforces: an uncastable card must never be worth MORE by being splashed.
    # Correct play splashes bombs and premium removal, because only high impact justifies the mana;
    # a discount that let a weak card look better off-colour would reward splashing filler.
    #
    # The baseline is the table's OWN minimum, not a constant: the normalised spread differs by set
    # (the minimum differs by set), and what we need is the PROPERTY that no card can improve
    # its value by being splashed. At the minimum, an uncastable card is worth what the format's
    # worst card is worth, so splashing is never an escape.
    # Colourless cards are unaffected (lift is forced to 1 above), and so is the empty prefix, where
    # `conf` keeps lift at 1 because "colours not yet determined" is not "off colour".
    dead = w.min()
    return w.unsqueeze(0) * lift + (1.0 - lift) * dead


def rank_pairs_loss(args, batcher, seat: dict, sc, legal, chosen):
    """The SPELL role's per-card correction: at each spell step, a pairwise logistic loss pushing a BENCHED card above
    the card picked there whenever the value table says, with both well measured, that the benched card is the better
    one by at least --rank-margin. Returns (loss, pairs) or (None, 0).

    *** WHY THE VALUE TERM IS NOT ENOUGH. *** deck_cond_value is a soft bonus on policy mass spread over every candidate
    of every step, and the outcome reward is one number shared by a deck's 23 picks; neither tells the builder that THIS
    played card loses to THAT benched one. A builder warm-started from another engine's values kept playing cards the
    table rates well below cards it benched, for many generations, while the paired spell swaps measured each such
    card as a clear loss. This term states the comparison directly, on every deck the loop builds.

    *** IT SWITCHES ITSELF OFF. *** The loss of a pair is -log sigmoid(score_benched - score_picked): near zero once the
    builder ranks the benched card clearly above, so nothing here is a permanent anchor -- it acts only while the
    builder disagrees with well-measured evidence. A pair needs both cards at n_eff >= --rank-min-neff, the benched card
    never in the final deck, still in the pool at that step, and castable in the deck's two MAIN colours. Each pair is
    weighted by its value gap in units of the table's spread.

    *** A SPLASH IS NOT A MAIN COLOUR. *** A deck's colours are every colour it plays; its MAIN colours are all of them
    when it plays two or fewer, else its top two by spells in the final deck (ties to the lower colour), and the rest are
    its splash -- the Python twin of DraftRollout.deckMain. No minimum: a colour the deck plays one spell of is one of
    its colours. A benched card of the splash colour never forms a pair, or the term would push the splash's bench
    above the deck's own on-colour spells on every such deck, win or lose. The colours are read from the FINISHED deck,
    not the pool: the term judges the deck that was built.
    """
    val, ok, col, unit = (_tab(args, batcher, k) for k in ("rank_val", "rank_ok", "rank_col", "rank_unit"))
    if val is None or ok is None or col is None or not len(chosen):
        return None, 0
    dev = sc.device
    # an empty-prefix spell query scores the pool ONCE (one row) and each step's legal mask selects from it; the
    # policy loss broadcasts that row over the steps, and so must this
    if sc.shape[0] != legal.shape[0]:
        sc = sc.expand(legal.shape[0], -1)
    val, ok, col = val.to(dev), ok.to(dev), col.to(dev).float()
    D = final_deck(seat).to(dev).float()
    have = D @ col                                                                 # (5,) spells carrying each colour
    deck_cols = have > 0
    if int(deck_cols.sum()) > 2:
        # the top two by spells, ties to the lower colour index (W U B R G) so a run reproduces
        order = torch.argsort(have - 1e-3 * torch.arange(5, device=dev, dtype=have.dtype), descending=True)
        deck_cols = torch.zeros(5, dtype=torch.bool, device=dev)
        deck_cols[order[:2]] = True
    castable = ((col > 0) & ~deck_cols.unsqueeze(0)).sum(-1) == 0                  # (n,) every colour it needs
    benched = (D == 0) & ok & castable
    gap = val.unsqueeze(0) - val[chosen].unsqueeze(1)                              # (S, n): benched minus picked
    # *** THE POOL, NOT THE OFFERED SET. *** A rank decode's legal mask is the candidates the actor OFFERED at the step
    # (its top remaining + K by score), so a good card the builder scores low is never in it -- exactly the worst
    # mis-rankings. A benched card is compared wherever the pool still held a copy of it at that step.
    avail = seat["spell_group"].to(dev).unsqueeze(0) & (seat["lim"].to(dev).unsqueeze(0) - seat["cnt_s"].to(dev) > 0)
    mask = avail & benched.unsqueeze(0) & ok[chosen].unsqueeze(1) & (gap >= float(args.rank_margin))
    n = int(mask.sum())
    if n == 0:
        return None, 0
    diff = sc - sc.gather(1, chosen.unsqueeze(1))                                  # score_benched - score_picked
    # slots outside the pool can hold -inf scores: zero them before the softplus so the mask never multiplies an inf
    diff = torch.where(mask, diff, torch.zeros_like(diff))
    w = torch.where(mask, gap / float(unit), torch.zeros_like(gap))
    loss = (w * torch.nn.functional.softplus(-diff)).sum() / n
    return loss, n


def rows_of(role: str, seat: dict) -> np.ndarray:
    return np.array([seat["row_l"]]) if role == "land" else seat["rows_s"]


def pick_exact_loss(logp, legal, chosen, advantage, mu, logp_reg, eta: float, keep=None):
    """The SPELL and MANA roles' loss over a seat's picks: per pick -rho A log pi(pick) + eta KL(pi || pi_reg) (KL
    exact over the legal candidates), averaged over the picks, rho = min(pi(pick) / mu, 1).

    *** NOT NeuRD, WHOSE SAMPLED-ACTION TERM IS A / mu. *** The rarest picks own the update that way: a pick the policy
    gave almost no mass pushes its card by its reward over that tiny mu, so a handful of rare picks carry nearly all of
    a generation's gradient, the norm clip then shrinks the whole step, and the other picks -- the deck-building
    signal -- move nothing. The spell role's rare picks are the fill probes; the mana role's are the off lands its
    temperature-1 sampling takes now and then. Here each pick's push is bounded by |A|, and an off-policy pick counts
    by its importance weight clipped at 1. The land role made the same move for its own reason (land_exact_loss).

    `keep` (bool per pick, optional): picks outside it get no policy-gradient term -- a pick whose card did not play
    (the corpus's `censor` column), about which the deck's result says nothing. Their KL term stays: the state is real.
    """
    take = torch.gather(logp, 1, chosen.unsqueeze(1)).squeeze(1)
    pi = logp.exp() * legal
    kl = (pi * torch.where(legal, logp - logp_reg, torch.zeros_like(logp))).sum(-1)
    adv = torch.as_tensor(advantage, dtype=logp.dtype, device=logp.device)
    rho = torch.clamp(take.detach().exp() / torch.as_tensor(np.clip(mu, 1e-12, None), dtype=logp.dtype,
                                                              device=logp.device), max=1.0)
    pg = rho * adv * take
    if keep is not None:
        pg = pg * keep.to(pg.dtype)
    return (-pg + eta * kl).mean()


def build_eps(args) -> float:
    """The builder's PPO clip: --build-ppo-eps when given, else the shared --ppo-eps."""
    b = getattr(args, "build_ppo_eps", None)
    return float(args.ppo_eps if b is None else b)


def ppo_surrogate(logp_now: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, eps: float,
                  dual: float = 0.0) -> torch.Tensor:
    """PPO's clipped surrogate per action, to MAXIMISE: min(r A, clip(r, 1-eps, 1+eps) A), r = pi_now / pi_old.

    *** WHY PPO HERE, NOT R-NaD. *** Drafting and building against a fixed pilot have no strategic cycles for R-NaD's
    anchor KL to damp; what a multi-epoch step needs is a bound on how far it moves each action. A truncated importance
    weight min(r, 1) is not that bound: over several epochs an action pushed UP passes r = 1 and keeps full weight, while
    one pushed DOWN falls below 1 and fades -- winners keep being reinforced, losers stop being penalised. The clip is
    symmetric in the advantage's direction: once r has moved eps the way A points, that action's push stops.
    *** THE CLIP DOES NOT BOUND AN ACTION WITH A < 0 WHOSE RATIO GROWS. *** There min(r A, clip(r) A) is r A, so the
    push grows with r without limit: an action other updates made more likely keeps being pushed down harder and
    harder, and one generation's step can move picks hundreds of times their sampling probability. dual > 1 (dual-clip
    PPO) bounds the objective below by dual x A for A < 0: past r = dual the action gets no gradient. 0 = off."""
    r = torch.exp(torch.clamp(logp_now - logp_old, max=50.0))
    s = torch.minimum(r * adv, torch.clamp(r, 1.0 - eps, 1.0 + eps) * adv)
    if dual > 1.0:
        s = torch.where(adv < 0, torch.maximum(s, dual * adv), s)
    return s


def ppo_clipped(logp_now, logp_old, adv, eps: float, dual: float = 0.0) -> torch.Tensor:
    """Which actions sit on the clipped side (no gradient): r past 1+eps with A > 0, below 1-eps with A < 0, or (dual
    clip) past `dual` with A < 0."""
    r = torch.exp(torch.clamp(logp_now - logp_old, max=50.0))
    out = ((adv > 0) & (r > 1.0 + eps)) | ((adv < 0) & (r < 1.0 - eps))
    if dual > 1.0:
        out = out | ((adv < 0) & (r > dual))
    return out


def card_term_scales(parts: dict, k) -> dict:
    """The per-card terms' weights for one step: each term scaled so its spread across decks (or drafts) is k times the
    game result's (--card-term-share k). The result leads whatever scale the tables have; a structure that wins with
    lower-rated cards has to beat a card-quality bias of a FIXED size to show up. {term: factor}; result is 1."""
    out = {"result": 1.0}
    sd_r = float(np.std(parts["result"]))
    for name, v in parts.items():
        if name == "result":
            continue
        sd = float(np.std(v))
        out[name] = float(k) * sd_r / sd if sd > 0 else 0.0
    return out


def deck_advantage(reward: float, values) -> float:
    """--build-credit deck: the deck's advantage, the seat's result less the value at the deck's first query (its
    first pick row: the state before any card the policy chose). No importance ratio enters it."""
    return float(reward) - float(np.asarray(values, dtype=np.float64).reshape(-1)[0])


def final_deck(seat: dict) -> torch.Tensor:
    """The seat's deck as copies over the universe: the last recorded spell prefix plus that row's pick, and a constructed
    seat's chosen mana option. A limited seat's lands (the limited mana solve's) are not recorded: its readers count
    spells by colour, which lands do not carry."""
    D = seat["cnt_s"][-1].clone()
    D[seat["ch_s"][-1]] += 1
    if "opt_lands" in seat:
        # a constructed seat: its lands are the mana option the option net picked, recorded beside the corpus
        D = D + seat["opt_lands"]
    return D


def land_exact_loss(logp, chosen: int, advantage: float, logp_reg, eta: float):
    """The land-count role's loss: -A * log pi(L_played) + eta * KL(pi || pi_reg), KL exact over the offered counts.

    An unbiased estimate of the gradient of R-NaD's regularised objective for a PARAMETRIC decision (a Gaussian over
    counts, two numbers wide), where NeuRD's per-logit forces squeezed through the chain rule are biased: a constant
    advantage moves L_hat under NeuRD and does nothing here. See train_role_parts. `logp`/`logp_reg`: (n_offered,).
    """
    kl = (logp.exp() * (logp - logp_reg)).sum()
    return -advantage * logp[chosen] + eta * kl


def anchor_logp(anchors, batcher, seat, alpha):
    """log pi_reg = alpha log pi_prev + (1 - alpha) log pi_prev_prev, each from its own query."""
    prev, prev_prev = anchors
    with torch.no_grad():
        lp = scores(prev, batcher, seat)[1]
        if prev_prev is prev:
            return lp
        lp2 = scores(prev_prev, batcher, seat)[1]
    return alpha * lp + (1.0 - alpha) * lp2


def anchor_logp_many(anchors, batcher, seats, alpha) -> list:
    """[anchor_logp(anchors, batcher, s, alpha) for s in seats], one forward per anchor net (see scores_many)."""
    prev, prev_prev = anchors
    with torch.no_grad():
        lp = [r[1] for r in scores_many(prev, batcher, seats)]
        if prev_prev is prev:
            return lp
        lp2 = [r[1] for r in scores_many(prev_prev, batcher, seats)]
    return [alpha * a + (1.0 - alpha) * b for a, b in zip(lp, lp2)]


SEAT_ROWS = 256        # state rows per stacked forward in the build update (memory, not math)


def seat_chunks(flat: list, rows_of_seat, seat_rows: int = SEAT_ROWS) -> list:
    """Index runs of `flat` [(batcher, seat, ...)] that share a batcher, each up to SEAT_ROWS state rows."""
    out, cur, rows = [], [], 0
    for i, item in enumerate(flat):
        r = rows_of_seat(item[1])
        if cur and (item[0] is not flat[cur[0]][0] or rows + r > seat_rows):
            out.append(cur)
            cur, rows = [], 0
        cur.append(i)
        rows += r
    if cur:
        out.append(cur)
    return out


def check(roles: dict, batcher, cols, device, tol: float) -> bool:
    """pi/mu on every row of every kind, at the weights that generated the corpus."""
    mu = np.asarray(cols["mu"]).astype(np.float64)
    pi = np.full(len(mu), np.nan)
    with torch.no_grad():
        for t in range(len(batcher)):
            seat = batcher.seat(t, device)
            for name, role in roles.items():
                _, logp, _, chosen, _ = scores(role, batcher, seat)
                pi[rows_of(name, seat)] = torch.gather(logp, 1, chosen.unsqueeze(1)).squeeze(1) \
                    .double().cpu().numpy()
    kind = np.asarray(cols["kind"]).astype(np.int64)
    ok = True
    fixed = getattr(batcher, "fixed_lands", -1) > 0
    for name in ROLES:
        m = kind == {"land": 0, "spell": 1}[name]
        if name == "land" and fixed:
            # A FORCED count: the actor made no draw, so the contract is mu == 1 on every land row, not pi == mu.
            bad = int((np.abs(mu[m] - 1.0) > tol).sum())
            print(f"  build/land  rows {int(m.sum()):7d}   FIXED at {batcher.fixed_lands}: mu == 1 expected, "
                  f"off-by->{tol:g}: {bad}")
            ok &= bad == 0
            continue
        ratio = np.exp(pi[m]) / np.clip(mu[m], 1e-12, None)
        bad = int((np.abs(ratio - 1.0) > tol).sum()) + int(np.isnan(ratio).sum())
        print(f"  build/{name:5s} rows {int(m.sum()):7d}   pi/mu  min {np.nanmin(ratio):.6f}  "
              f"median {np.nanmedian(ratio):.6f}  max {np.nanmax(ratio):.6f}   off-by->{tol:g}: {bad}")
        ok &= bad == 0
    return ok


def train_role(role: Role, anchors, batcher, seats: list, rewards: np.ndarray, cols, opt, args,
               log: dict, vtrace_targets) -> None:
    """ONE full-batch NeuRD + value step for one of the three nets, on one corpus."""
    train_role_parts(role, anchors, [(batcher, seats, rewards, cols)], opt, args, log, vtrace_targets)


def _seat_loss(role: Role, args, batcher, seat: dict, per_s, sc, logp, legal, chosen, value, rlogp, T: int,
               land_exact: bool, scalar_pg: bool, pg_acc, wwd_acc: list, rank_acc: list):
    """One seat's term of the build update's loss (its share of the mean over T seats), with its policy and value
    losses as floats. Scalar policy-gradient pieces (land role) are added into pg_acc here, per seat."""
    mu, vals, v_t, d_r, n_vt, is_c, rew = per_s
    deck = role.role == "spell" and getattr(args, "build_credit", "pair") == "deck"
    q = -args.eta * torch.where(legal, logp - rlogp, torch.zeros_like(logp)).detach() * legal
    corr = torch.as_tensor((d_r + is_c * n_vt - vals) / np.clip(mu, 1e-9, None),
                           dtype=torch.float32, device=sc.device)
    q = q.scatter_add(1, chosen.unsqueeze(1), corr.unsqueeze(1))
    if scalar_pg:
        a_taken = float(d_r[0] + is_c[0] * n_vt[0] - vals[0])
        g = torch.autograd.grad(-a_taken * logp[0, chosen[0]] / T, role.scalars(), retain_graph=True)
        pg_acc[0] += g[0]
        if len(g) > 1:
            pg_acc[1] += g[1]
    if land_exact:
        pol = land_exact_loss(logp[0], int(chosen[0]), float(d_r[0] + is_c[0] * n_vt[0] - vals[0]),
                              rlogp[0], args.eta)
    elif deck:
        raise ValueError("deck credit runs only in the stacked single-pass PPO step (train_role_single)")
    elif role.role == "spell":
        adv = d_r + is_c * n_vt - vals
        pol = pick_exact_loss(logp, legal, chosen, adv, mu, rlogp, args.eta,
                              keep=~seat["censor_s"] if role.role == "spell" and "censor_s" in seat else None)
    else:
        sc_f = torch.where(legal, sc, torch.zeros_like(sc))
        pol = rnad.neurd_loss(sc_f, q, legal.float(), clip=args.neurd_clip, threshold=float("inf"))
    # *** PLAY MORE OF WHAT WINS WHEN DRAWN, CONDITIONED ON THE DECK'S COLOURS. ***
    # Spell role only: the mana and land roles decide the mana base, where a per-card
    # win-when-drawn value has no meaning. Off unless BOTH the table and the colour grid loaded
    # -- a flat (unconditional) version of this at any real weight pulls the builder toward
    # cards the deck cannot cast, which is the five-colour pile.
    # Without a colour grid (a constructed league: play rates are the drafter's, and there is no draft) the term is
    # FLAT, a per-card nudge only; which colours go together is learned from the match results, which the small
    # weight keeps in charge.
    if role.role == "spell" and _tab(args, batcher, "wwd_table") is not None and args.wwd_weight > 0:
        wv = (deck_cond_value(args, seat["cnt_s"], batcher, seat["lim"]) if _tab(args, batcher, "build_col") is not None
              else _tab(args, batcher, "wwd_table").to(sc.device).unsqueeze(0))
        aux = (logp.exp() * legal * wv).sum(dim=-1).mean()
        pol = pol - args.wwd_weight * aux
        wwd_acc.append(float(aux.detach()))
    if role.role == "spell" and getattr(args, "rank_weight", 0.0) > 0:
        rl, rn = rank_pairs_loss(args, batcher, seat, sc, legal, chosen)
        if rl is not None:
            pol = pol + args.rank_weight * rl
            rank_acc.append((float(rl.detach()), rn))
    # the value head's target: v-trace's, or under deck credit the seat's result itself (the same quantity the deck's
    # advantage subtracts it from; v-trace's targets carry the forced picks' ratios exactly as its advantages do)
    tgt = (torch.full((len(v_t),), rew, dtype=torch.float32, device=sc.device) if deck
           else torch.as_tensor(v_t, dtype=torch.float32, device=sc.device))
    v = value.reshape(-1)               # one per spell step under spell_query "each", else one per seat
    val = torch.nn.functional.smooth_l1_loss(v, tgt.mean().expand_as(v))
    return (pol + args.value_weight * val) / T, float(pol), float(val)


# ------------------------------------------------------------------ the stacked (fast) build step
#
# *** NO PYTHON LOOP OVER SEATS. *** The spell and mana roles' update used to finish each seat's scores, its anchor's
# scores and every loss term seat by seat: thousands of tiny GPU ops and a host sync per seat. Here a chunk of seats is
# ONE set of tensors -- every decision row stacked, each tagged with its seat (`sid`) -- and every per-seat quantity
# (a deck's log pi, its mean KL, the value term, the rank pairs, the value loss) is a reduction over rows by index_add.
# Each seat's terms are the same functions as _seat_loss's; tests/test_fast_build_step.py holds them equal.

def fast_supported(role: Role, batcher, args) -> str | None:
    """None when the stacked step computes this role's update exactly as _seat_loss does, else why it cannot."""
    if role.role != "spell":
        return f"role {role.role}"
    if role.role == "spell" and not batcher.spell_rank:
        return "a non-rank spell decode"
    return None


def stacked_scores(role: Role, batcher, seats: list) -> dict:
    """scores_many + finish_scores for the spell role, stacked: every decision row of every seat in one
    tensor, `sid` its seat. The same arithmetic as FactoredBuildBatcher.group_scores per seat."""
    states = [role_state(role, s) for s in seats]
    logits, value, _ = forward_states(role, states)
    dev = logits.device
    if role.role != "spell":
        raise ValueError(f"the stacked step scores the spell role only, not {role.role}")
    nstate = torch.tensor([int(st["deck_counts"].shape[0]) for st in states], device=dev)
    nrow = torch.tensor([int(s["ch_s"].shape[0]) for s in seats], device=dev)
    S = len(seats)
    sid = torch.repeat_interleave(torch.arange(S, device=dev), nrow)
    # decision row -> its state row: one state per row (a re-queried spell step) or one per seat, broadcast
    s0 = torch.cumsum(nstate, 0) - nstate
    per_row_state = (nstate == nrow)[sid]
    within = torch.arange(int(nrow.sum()), device=dev) - (torch.cumsum(nrow, 0) - nrow)[sid]
    srow = s0[sid] + torch.where(per_row_state, within, torch.zeros_like(within))
    if bool(((nstate != nrow) & (nstate != 1)).any()):
        raise ValueError("a seat's states are neither one per decision row nor one for all")
    lg = logits[srow]
    group = torch.stack([s["spell_group"] for s in seats])[sid]
    p = torch.softmax(lg.masked_fill(~group, float("-inf")), dim=-1)
    sc = torch.log(torch.clamp(p, min=1e-30)) / batcher.temperature
    legal = torch.cat([s["off_s"].bool() for s in seats])
    chosen = torch.cat([s["ch_s"] for s in seats])
    logp = torch.log_softmax(sc.masked_fill(~legal, float("-inf")), dim=-1)
    vsid = torch.repeat_interleave(torch.arange(S, device=dev), nstate)
    return dict(sc=sc, logp=logp, legal=legal, chosen=chosen, sid=sid, nrow=nrow, value=value.reshape(-1),
                vsid=vsid, nstate=nstate, S=S)


def stacked_anchor_logp(anchors, batcher, seats, alpha):
    """anchor_logp_many, stacked."""
    prev, prev_prev = anchors
    with torch.no_grad():
        lp = stacked_scores(prev, batcher, seats)["logp"]
        if prev_prev is prev:
            return lp
        lp2 = stacked_scores(prev_prev, batcher, seats)["logp"]
    return alpha * lp + (1.0 - alpha) * lp2


def seat_sum(x: torch.Tensor, sid: torch.Tensor, S: int) -> torch.Tensor:
    return torch.zeros(S, dtype=x.dtype, device=x.device).index_add(0, sid, x)


def deck_raw_parts(args, batcher, seats: list, chosen, pi, sid, S: int, ps: list, spell: bool, dt) -> dict:
    """Per seat, its deck's advantage parts before weighting: the result (deck_advantage) and, for the spell role, each
    per-card term as the deck's summed per-pick bonus against what the step's STARTING policy (`pi`) would have taken
    there on average -- the wwd value term (wv(taken) - E_pi[wv]) and the rank term (-(pen(taken) - E_pi[pen]),
    rank_penalty_rows). Folded into the deck's advantage, PPO's one clip bounds them with the outcome; left as separate
    expected-value terms they push toward the single best card with nothing to stop them."""
    dev = pi.device
    parts = {"result": torch.tensor([deck_advantage(p[6], p[1]) for p in ps], dtype=dt, device=dev)}
    if spell and _tab(args, batcher, "wwd_table") is not None and args.wwd_weight > 0:
        cnt = torch.cat([seat["cnt_s"] for seat in seats])
        pool = torch.stack([seat["lim"] for seat in seats])[sid]
        wv = (deck_cond_value(args, cnt, batcher, pool) if _tab(args, batcher, "build_col") is not None
              else _tab(args, batcher, "wwd_table").to(dev).unsqueeze(0).expand_as(pi))
        parts["wwd"] = seat_sum(wv.gather(1, chosen.unsqueeze(1)).squeeze(1) - (pi * wv).sum(-1), sid, S)
    if spell and getattr(args, "rank_weight", 0.0) > 0:
        pen = rank_penalty_rows(args, batcher, seats, sid)
        if pen is not None:
            parts["rank"] = -seat_sum(pen.gather(1, chosen.unsqueeze(1)).squeeze(1) - (pi * pen).sum(-1), sid, S)
    return parts


def rank_penalty_rows(args, batcher, seats: list, sid):
    """(R, n) per spell step and candidate a: the summed value gap, in the table's units, of every benched card b that
    beats a by at least --rank-margin (both measured; b castable in the finished deck's two main colours and still in
    the pool at that step) -- the rank term's pairs, read as a per-candidate penalty. None when the term has no tables."""
    val, ok, col, unit = (_tab(args, batcher, k) for k in ("rank_val", "rank_ok", "rank_col", "rank_unit"))
    if val is None or ok is None or col is None:
        return None
    dev = sid.device
    val, ok, col = val.to(dev), ok.to(dev), col.to(dev).float()
    D = torch.stack([final_deck(s).to(dev).float() for s in seats])
    have = D @ col
    deck_cols = have > 0
    order = torch.argsort(have - 1e-3 * torch.arange(5, device=dev, dtype=have.dtype), dim=-1, descending=True)
    top2 = torch.zeros_like(deck_cols).scatter_(1, order[:, :2], True)
    deck_cols = torch.where((deck_cols.sum(-1) > 2).unsqueeze(1), top2, deck_cols)
    castable = ((col > 0).unsqueeze(0) & ~deck_cols.unsqueeze(1)).sum(-1) == 0
    benched = (D == 0) & ok.unsqueeze(0) & castable                                    # (S, n)
    group = torch.stack([s["spell_group"].to(dev) for s in seats])[sid]
    lim = torch.stack([s["lim"].to(dev) for s in seats])[sid]
    cnt = torch.cat([s["cnt_s"].to(dev) for s in seats])
    q = (group & (lim - cnt > 0) & benched[sid]).float()                               # (R, n): b qualifies
    gap = val.unsqueeze(0) - val.unsqueeze(1)                                           # [a, b] = val_b - val_a
    M = torch.where(gap >= float(args.rank_margin), gap / float(unit), torch.zeros_like(gap))
    return (q @ M.T) * ok.float().unsqueeze(0)                                          # [r, a]


def rank_pairs_many(args, batcher, seats: list, sc, chosen, sid, S: int):
    """rank_pairs_loss for every seat of a chunk at once: (per-seat loss, per-seat pairs)."""
    val, ok, col, unit = (_tab(args, batcher, k) for k in ("rank_val", "rank_ok", "rank_col", "rank_unit"))
    dev = sc.device
    if val is None or ok is None or col is None:
        return torch.zeros(S, device=dev), torch.zeros(S, dtype=torch.long, device=dev)
    val, ok, col = val.to(dev), ok.to(dev), col.to(dev).float()
    D = torch.stack([final_deck(s).to(dev).float() for s in seats])                     # (S, n)
    have = D @ col                                                                     # (S, 5)
    deck_cols = have > 0
    order = torch.argsort(have - 1e-3 * torch.arange(5, device=dev, dtype=have.dtype), dim=-1, descending=True)
    top2 = torch.zeros_like(deck_cols).scatter_(1, order[:, :2], True)
    deck_cols = torch.where((deck_cols.sum(-1) > 2).unsqueeze(1), top2, deck_cols)
    castable = ((col > 0).unsqueeze(0) & ~deck_cols.unsqueeze(1)).sum(-1) == 0           # (S, n)
    benched = (D == 0) & ok.unsqueeze(0) & castable
    gap = val.unsqueeze(0) - val[chosen].unsqueeze(1)                                   # (R, n)
    group = torch.stack([s["spell_group"].to(dev) for s in seats])[sid]
    lim = torch.stack([s["lim"].to(dev) for s in seats])[sid]
    cnt = torch.cat([s["cnt_s"].to(dev) for s in seats])
    mask = (group & (lim - cnt > 0) & benched[sid] & ok[chosen].unsqueeze(1) & (gap >= float(args.rank_margin)))
    diff = torch.where(mask, sc - sc.gather(1, chosen.unsqueeze(1)), torch.zeros_like(sc))
    w = torch.where(mask, gap / float(unit), torch.zeros_like(gap))
    row_loss = (w * torch.nn.functional.softplus(-diff)).sum(-1)
    n = seat_sum(mask.sum(-1), sid, S)
    loss = seat_sum(row_loss, sid, S) / n.clamp(min=1)
    return loss, n


def fast_pass1(role: Role, args, flat: list, ch: list, anchors, name: str, vtrace_targets):
    """Pass 1 for one chunk: the anchor's log pi (kept for pass 2), each seat's ratios for the parity readout and, in
    per-pick credit, its v-trace targets. One host transfer per chunk."""
    batcher = flat[ch[0]][0]
    seats = [flat[i][1] for i in ch]
    with torch.no_grad():
        r = stacked_scores(role, batcher, seats)
        ref = stacked_anchor_logp(anchors, batcher, seats, args.alpha)
        legal, logp = r["legal"], r["logp"]
        pi = logp.exp() * legal
        kl = (pi * torch.where(legal, logp - ref, torch.zeros_like(logp))).sum(-1)
        take = logp.gather(1, r["chosen"].unsqueeze(1)).squeeze(1)
        take_np, kl_np = take.double().cpu().numpy(), kl.double().cpu().numpy()
        value_np = r["value"].double().cpu().numpy()
    nrow, nstate = r["nrow"].cpu().numpy(), r["nstate"].cpu().numpy()
    deck = name == "spell" and getattr(args, "build_credit", "pair") == "deck"
    per, ratios_all, o, ov = [], [], 0, 0
    for j, s in enumerate(ch):
        _, seat, rew_s, mu_all = flat[s]
        k, kv = int(nrow[j]), int(nstate[j])
        rows = rows_of(name, seat)
        mu = mu_all[rows]
        ratios = np.exp(take_np[o:o + k]) / np.clip(mu, 1e-9, None)
        ratios_all.append(ratios)
        vals = (np.zeros(len(rows)) if getattr(args, "baseline", "zero") == "zero"
                else np.broadcast_to(value_np[ov:ov + kv], (len(rows),)).copy())
        if deck:
            v_t = d_r = n_vt = is_c = np.zeros(len(rows))
        else:
            v_t, d_r, n_vt, is_c = vtrace_targets(vals, ratios, kl_np[o:o + k], rew_s, args.eta, args.gamma, args.lam,
                                                  args.c_bar, args.rho_bar, args.n_players)
        per.append((mu, vals, v_t, d_r, n_vt, is_c, float(rew_s)))
        o += k
        ov += kv
    return per, ratios_all, ref


def fast_chunk_loss(role: Role, args, flat: list, ch: list, per: list, ref, T: int, wwd_acc: list, rank_acc: list,
                    readout: dict | None = None, old: dict | None = None):
    """Pass 2 for one chunk: the sum over its seats of _seat_loss's terms, stacked. Returns (loss, policy sum, value
    sum) with the loss already divided by T, as _seat_loss's terms are."""
    batcher = flat[ch[0]][0]
    seats = [flat[i][1] for i in ch]
    r = stacked_scores(role, batcher, seats)
    sid, S, logp, legal, chosen = r["sid"], r["S"], r["logp"], r["legal"], r["chosen"]
    dev, dt = logp.device, logp.dtype
    nrow = r["nrow"].to(dt).clamp(min=1)
    take = logp.gather(1, chosen.unsqueeze(1)).squeeze(1)
    if readout is not None:
        readout["take"] = take.detach().double().cpu().numpy()
    pi = logp.exp() * legal
    if readout is not None:
        with torch.no_grad():
            ent = -(pi * torch.where(legal, logp, torch.zeros_like(logp))).sum(-1)
            readout["entropy"] = ent.double().cpu().numpy()
            readout["p_top"] = pi.max(-1).values.double().cpu().numpy()
    kl = None if ref is None else (pi * torch.where(legal, logp - ref, torch.zeros_like(logp))).sum(-1)
    ps = [per[i] for i in ch]
    spell = role.role == "spell"
    censor = [bool(seat["censor_s"].any()) if spell and "censor_s" in seat else False for seat in seats]
    if getattr(args, "build_credit", "pair") == "deck":
        # *** PPO ON THE DECK. *** The deck is one action; its ratio is to THIS net at the start of the step (`old`,
        # filled on the first epoch), so it is exactly 1 there and the actor/trainer parity spread never weights a deck.
        # No anchor KL: the clip bounds the step. Divided by the deck's picks, the per-pick scale of the other terms.
        L = seat_sum(take, sid, S)
        if old is None:
            raise ValueError("deck credit is PPO: the step's starting log pi per deck (`old`) is required")
        if old.get("_measure"):
            # the step's no-gradient measuring pass: each deck's starting log pi and its RAW advantage parts
            # (deck_raw_parts); train_role_single scales them (card_term_scales) before the first gradient
            with torch.no_grad():
                parts = deck_raw_parts(args, batcher, seats, chosen, pi, sid, S, ps, spell, dt)
            ra = [None] * len(ch)
            if spell and getattr(args, "build_critic", None):
                # *** PER-PICK CREDIT FROM THE DECK CRITIC (tools/deck_critic.CriticAdvantage). *** Each spell pick's
                # advantage is what it did to the critic's value of the deck, the result entering at the last pick.
                if getattr(args, "build_ppo_clip", "deck") != "step":
                    raise SystemExit("--build-critic gives every pick its own advantage: it needs --build-ppo-clip step")
                crit = getattr(args, "_critic_obj", None)
                if crit is None:
                    from tools.deck_critic import CriticAdvantage
                    crit = args._critic_obj = CriticAdvantage(Path(args.build_critic), Path(args.builder_work), dev)
                if getattr(args, "build_critic_credit", "split") == "split":
                    # (dV per pick, residual): combined after the position baseline, in train_role_single
                    ra = crit.split_parts(batcher.u, batcher.slots, seats, [p[6] for p in ps])
                else:
                    ra = crit.advantages(batcher.u, batcher.slots, seats, [p[6] for p in ps],
                                         float(getattr(args, "build_critic_lambda", 0.9)))
            for j, s_ in enumerate(ch):
                old[s_] = (float(L[j].detach()), None, {k: float(v[j]) for k, v in parts.items()},
                           take.detach()[sid == j].clone(),
                           None if ra[j] is None else (ra[j][0].to(dt), ra[j][1]) if isinstance(ra[j], tuple)
                           else ra[j].to(dt))
            return None, 0.0, 0.0
        if any(s_ not in old or old[s_][1] is None for s_ in ch):
            raise ValueError("deck credit: the step's measuring pass has not fixed these decks' advantages")
        L_old = torch.tensor([old[s_][0] for s_ in ch], dtype=L.dtype, device=dev)
        A = torch.tensor([old[s_][1] for s_ in ch], dtype=dt, device=dev)
        keep = torch.tensor([0.0 if c else 1.0 for c in censor], dtype=dt, device=dev)
        if getattr(args, "build_ppo_clip", "deck") == "step":
            # *** THE CLIP PER PICK, NOT PER DECK. *** A deck's ratio is the product of its picks' ratios, so it swings by
            # orders of magnitude and a deck-level clip drops most decks after the first small move, leaving the update to
            # whichever decks have not moved yet. Per pick, every pick of a deck carries the deck's advantage (the credit
            # stays deck-wise) and each pick stops once ITS ratio has moved eps.
            t_old = torch.cat([old[s_][3].to(dev) for s_ in ch])
            a_row = (torch.cat([old[s_][4].to(dev) for s_ in ch]) if old[ch[0]][4] is not None else A[sid])
            s_row = ppo_surrogate(take, t_old, a_row, build_eps(args))
            pol = -seat_sum(s_row, sid, S) / nrow * keep
            if readout is not None:
                cl = ppo_clipped(take.detach(), t_old, a_row, build_eps(args)).to(dt)
                readout["clipped"] = float((seat_sum(cl, sid, S) / nrow).sum())
        else:
            pol = -ppo_surrogate(L, L_old, A, build_eps(args)) / nrow * keep
        if readout is not None and getattr(args, "build_ppo_clip", "deck") != "step":
            readout["clipped"] = int(ppo_clipped(L.detach(), L_old, A, build_eps(args)).sum())
        if readout is not None:
            readout["ratio"] = torch.exp(L.detach() - L_old).double().cpu().numpy()
            readout["adv_parts"] = [old[s_][2] for s_ in ch]
    else:
        adv = torch.as_tensor(np.concatenate([p[3] + p[5] * p[4] - p[1] for p in ps]), dtype=dt, device=dev)
        mu = torch.as_tensor(np.clip(np.concatenate([p[0] for p in ps]), 1e-12, None), dtype=dt, device=dev)
        rho = torch.clamp(take.detach().exp() / mu, max=1.0)
        pg = rho * adv * take
        if spell and any("censor_s" in seat for seat in seats):
            pg = pg * (~torch.cat([seat["censor_s"].to(dev) for seat in seats])).to(dt)
        pol = seat_sum(-pg + args.eta * kl, sid, S) / nrow
    deck = getattr(args, "build_credit", "pair") == "deck"         # deck credit folds these into its advantage
    if spell and not deck and _tab(args, batcher, "wwd_table") is not None and args.wwd_weight > 0:
        cnt = torch.cat([seat["cnt_s"] for seat in seats])
        pool = torch.stack([seat["lim"] for seat in seats])[sid]
        wv = (deck_cond_value(args, cnt, batcher, pool) if _tab(args, batcher, "build_col") is not None
              else _tab(args, batcher, "wwd_table").to(dev).unsqueeze(0))
        aux = seat_sum((logp.exp() * legal * wv).sum(-1), sid, S) / nrow
        pol = pol - args.wwd_weight * aux
        wwd_acc.extend(aux.detach().cpu().tolist())
    if spell and not deck and getattr(args, "rank_weight", 0.0) > 0:
        rl, rn = rank_pairs_many(args, batcher, seats, r["sc"], chosen, sid, S)
        pol = pol + args.rank_weight * torch.where(rn > 0, rl, torch.zeros_like(rl))
        for a_, n_ in zip(rl.detach().cpu().tolist(), rn.cpu().tolist()):
            if n_ > 0:
                rank_acc.append((a_, int(n_)))
    vsid, nst = r["vsid"], r["nstate"].to(dt).clamp(min=1)
    if getattr(args, "build_credit", "pair") == "deck":
        tgt_s = torch.tensor([p[6] for p in ps], dtype=dt, device=dev)
    else:
        tgt_s = torch.tensor([float(np.mean(p[2])) for p in ps], dtype=dt, device=dev)
    vrow = torch.nn.functional.smooth_l1_loss(r["value"], tgt_s[vsid], reduction="none")
    val = seat_sum(vrow, vsid, S) / nst
    loss = (pol + args.value_weight * val).sum() / T
    return loss, float(pol.detach().sum()), float(val.detach().sum())


def train_role_single(role: Role, anchors, flat: list, chunks: list, per: list, opt, args, log: dict, epoch: int,
                      T: int, name: str) -> None:
    """The spell role's deck-credit update in ONE pass: per chunk, the anchor's log pi (no grad), the stacked
    loss (fast_chunk_loss) and its backward; the parity readout from the same forward. Then one clipped step."""
    role.net.train()
    opt.zero_grad(set_to_none=True)
    if epoch == 0 or not hasattr(role, "ppo_old"):
        # *** THE MEASURING PASS. *** Each deck's starting log pi (PPO's pi_old) and raw advantage parts, through the same
        # per-chunk code with no gradient; then the card terms are scaled to --card-term-share of the result's spread and
        # every deck's advantage is fixed for the step.
        role.ppo_old = {"_measure": True}
        with torch.no_grad():
            for ch in chunks:
                fast_chunk_loss(role, args, flat, ch, per, None, T, [], [], None, old=role.ppo_old)
        del role.ppo_old["_measure"]
        names = list(next(iter(role.ppo_old.values()))[2])
        raw = {n_: np.array([v[2][n_] for v in role.ppo_old.values()]) for n_ in names}
        k = getattr(args, "card_term_share", None)
        scale = (card_term_scales(raw, k) if k is not None else
                 {"result": 1.0, "wwd": float(args.wwd_weight), "rank": float(getattr(args, "rank_weight", 0.0))})
        for s_, (l0, _, p_, t0, ra) in list(role.ppo_old.items()):
            sp_ = {n_: scale.get(n_, 0.0) * v for n_, v in p_.items()}
            role.ppo_old[s_] = (l0, float(sum(sp_.values())), sp_, t0, ra)
        log["card_term_scale"] = scale
        keys_ = [s_ for s_, v in role.ppo_old.items() if v[4] is not None]
        if keys_:
            from tools.deck_critic import centre_by_position
            split = isinstance(role.ppo_old[keys_[0]][4], tuple)
            crit_rows = [role.ppo_old[s_][4][0] if split else role.ppo_old[s_][4] for s_ in keys_]
            pos_mean = None
            if getattr(args, "build_critic_centre", True):
                crit_rows, pos_mean = centre_by_position(crit_rows)
            for s_, v in zip(keys_, crit_rows):
                l0, a_, sp_, t0, ra = role.ppo_old[s_]
                # split: the pick's own (centred) change in V' plus the deck's unexplained remainder on every pick
                role.ppo_old[s_] = (l0, a_, sp_, t0, v + ra[1] if split else v)
            if pos_mean is not None:
                log["critic_position_mean"] = [round(x, 4) for x in pos_mean]
        ras = [v[4] for v in role.ppo_old.values() if v[4] is not None]
        if ras:
            # the per-pick advantages next to the deck's: their spread, and how much of it is the last pick's
            allr = torch.cat(ras).double()
            log["critic_adv"] = {"picks": int(allr.numel()), "sd": float(allr.std()),
                                 "last_pick_sd": float(torch.stack([r[-1] for r in ras]).double().std()),
                                 "first_pick_sd": float(torch.stack([r[0] for r in ras]).double().std()),
                                 "deck_result_sd": float(np.std([v[1] for v in role.ppo_old.values()]))}
    tot_p = tot_v = 0.0
    wwd_acc: list[float] = []
    rank_acc: list = []
    ratios, ents, ptops, dratio, parts = [], [], [], [], []
    clipped = 0
    # *** MINIBATCHES (--build-minibatch N > 0). *** One epoch was ONE optimiser step over every deck, so a generation
    # moved the builder by --og-epochs steps, whatever the clip. Here the chunks are shuffled and the net steps every ~N
    # decks, each step's gradient the MEAN over its own decks (the loss is divided by T; rescaled by T / decks). The PPO
    # ratios stay to the net at the start of the generation's step, so later minibatches stop once they have moved eps.
    # N = 0 is the one-step epoch, bit for bit.
    mb = int(getattr(args, "build_minibatch", 0) or 0)
    order = list(range(len(chunks)))
    if mb > 0:
        np.random.default_rng(1000 + epoch).shuffle(order)
    params = [p_ for p_ in role.params()]
    acc_seats, n_steps, gnorm = 0, 0, torch.tensor(0.0)

    def step(n_seats: int):
        nonlocal n_steps, gnorm
        if n_seats != T:
            for p_ in params:
                if p_.grad is not None:
                    p_.grad.mul_(T / n_seats)
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        n_steps += 1

    for ci in order:
        ch = chunks[ci]
        readout = {}
        loss, pol_f, val_f = fast_chunk_loss(role, args, flat, ch, per, None, T, wwd_acc, rank_acc, readout,
                                             old=role.ppo_old)
        loss.backward()
        acc_seats += len(ch)
        if mb > 0 and acc_seats >= mb:
            step(acc_seats)
            acc_seats = 0
        tot_p += pol_f
        tot_v += val_f
        mu = np.concatenate([per[i][0] for i in ch])
        ratios.append(np.exp(readout["take"]) / np.clip(mu, 1e-9, None))
        ents.append(readout["entropy"])
        ptops.append(readout["p_top"])
        dratio.append(readout["ratio"])
        parts.extend(readout["adv_parts"])
        clipped += readout["clipped"]
    r = np.concatenate(ratios)
    dr = np.concatenate(dratio)
    tag = "" if epoch == 0 else "_last_epoch"
    log["is_ratio" + tag] = [float(r.min()), float(np.median(r)), float(r.max())]
    log["deck_ratio" + tag] = [float(dr.min()), float(np.median(dr)), float(dr.max())]
    log["ppo_clipped" + tag] = clipped / max(1, T)
    log["entropy" + tag] = float(np.concatenate(ents).mean())
    log["p_top" + tag] = float(np.concatenate(ptops).mean())
    log["single_pass"] = True
    log["ppo_eps"] = build_eps(args)
    if epoch == 0 and parts:
        # each advantage part's spread across decks after scaling: the result's lead is visible here
        log["adv_parts_sd"] = {k: float(np.std([p_[k] for p_ in parts])) for k in parts[0]}
        log["adv_sd"] = float(np.std([sum(p_.values()) for p_ in parts]))
    if acc_seats > 0 or n_steps == 0:
        step(acc_seats if mb > 0 else T)
    log["opt_steps" + tag] = n_steps
    if wwd_acc:
        log["wwd_aux"] = float(np.mean(wwd_acc))
        log["wwd_in_loss"] = log["wwd_aux"] * float(args.wwd_weight)
    if rank_acc:
        log["rank_aux"] = float(np.mean([a for a, _ in rank_acc]))
        log["rank_pairs"] = int(sum(n for _, n in rank_acc))
        log["rank_seats"] = len(rank_acc)
        log["rank_in_loss"] = log["rank_aux"] * float(args.rank_weight)
    log["policy_loss"] = tot_p / max(1, T)
    log["value_loss"] = tot_v / max(1, T)
    log["grad_norm"] = float(gnorm)
    log["seats"] = T


def check_fast_build(role: Role, args, flat: list, chunks: list, per: list, fast_refs: dict, T: int, land_exact,
                     scalar_pg, pg_acc, chunk_results) -> None:
    """--check-fast-build (diagnostic): on real seats, the stacked step against the per-seat path -- the chunk's loss,
    policy and value sums, and every parameter's gradient. Prints the largest differences; the trainer then stops."""
    params = [p for p in role.net.parameters() if p.requires_grad]
    for ci, ch in enumerate(chunks):
        lf, pf, vf = fast_chunk_loss(role, args, flat, ch, per, fast_refs[ci], T, [], [])
        gf = torch.autograd.grad(lf, params, allow_unused=True)
        res, refs = chunk_results(ch)
        tot, po, vo = 0.0, 0.0, 0.0
        for s, (sc, logp, legal, chosen, value), rlogp in zip(ch, res, refs):
            term, pol_f, val_f = _seat_loss(role, args, flat[s][0], flat[s][1], per[s], sc, logp, legal, chosen, value,
                                            rlogp, T, land_exact, scalar_pg, pg_acc, [], [])
            tot, po, vo = tot + term, po + pol_f, vo + val_f
        go = torch.autograd.grad(tot, params, allow_unused=True)
        pairs = [(a, b) for a, b in zip(gf, go) if a is not None and b is not None]
        gd = max(float((a - b).abs().max()) for a, b in pairs)
        gm = max(float(b.abs().max()) for _, b in pairs)
        print(f"check-fast-build {role.role} chunk {ci} ({len(ch)} seats): loss fast {float(lf):.8g} per-seat "
              f"{float(tot):.8g}; policy {pf:.8g} vs {po:.8g}; value {vf:.8g} vs {vo:.8g}; max |grad diff| {gd:.3g} "
              f"of max |grad| {gm:.3g}", flush=True)


def train_role_parts(role: Role, anchors, parts: list, opt, args, log: dict, vtrace_targets,
                     epoch: int = 0) -> None:
    """ONE full-batch step over SEVERAL corpora (one per set): parts = [(batcher, seats, rewards, cols)].

    Every seat of every corpus is one term of the same mean, so a mixed-set generation takes one step
    that is a compromise across formats. One part is exactly the single-corpus step.

    *** CALL IT ONCE PER EPOCH -- IT USED TO BE CALLED EXACTLY ONCE, EVER. ***
    train_draft_rnad's `for ep in range(args.epochs)` wrapped the DRAFT head only; this function sat
    outside it, so --og-epochs gave the drafter that many optimizer steps and the builder 1. That is
    the same defect fixed for the drafter earlier (a hardcoded single step against the pilot's
    thousand-odd), with the builder half left undone; found because the builder's
    `is_ratio_last_epoch` was absent from every log, which can only happen if epoch 1 never runs.
    Combined with a builder lr far below the drafter's, the builder was training at a tiny fraction
    of the drafter's rate -- which is why it still played a strongly negative-residual card most of
    the time while the drafter had demoted it far down the order.
    """
    name = role.role
    if name == "land" and any(getattr(b, "fixed_lands", -1) > 0 for b, _, _, _ in parts):
        raise SystemExit("refusing to train the LAND net on a fixed-lands corpus (-Daz.buildfixedlands): the count was "
                         "forced, so the net made no decision and the reward says nothing about its choice")
    flat = [(b, seat, rw, np.asarray(c["mu"]).astype(np.float64))
            for b, ss, rws, c in parts for seat, rw in zip(ss, rws)]
    T = len(flat)

    # ---- pass 1: current and reference policy, no grad ----
    role.net.eval()
    per = []
    ratios_all = []
    # *** SEATS ARE STACKED INTO ONE FORWARD PER CHUNK (scores_many), except the LAND role. *** Each seat's terms
    # are what they were; a chunk sums them and takes one backward, whose gradient is the sum of the seats'. The land
    # role keeps one seat per forward: its scalar policy gradient (scalar_pg) asks autograd per seat.
    batched = role.role != "land" and getattr(args, "seat_batch", True)
    chunks = (seat_chunks(flat, lambda st: int(role_state(role, st)["deck_counts"].shape[0]),
                          int(getattr(args, "seat_rows", SEAT_ROWS))) if batched
              else [[i] for i in range(T)])

    def chunk_results(ch):
        batcher = flat[ch[0]][0]
        seats = [flat[i][1] for i in ch]
        res = scores_many(role, batcher, seats) if batched else [scores(role, batcher, seats[0])]
        with torch.no_grad():
            refs = (anchor_logp_many(anchors, batcher, seats, args.alpha) if batched
                    else [anchor_logp(anchors, batcher, seats[0], args.alpha)])
        return res, refs

    fast = batched and getattr(args, "fast_build_step", True)
    if fast:
        why = [fast_supported(role, b, args) for b in {id(b): b for b, _, _, _ in flat}.values()]
        if any(why):
            raise SystemExit(f"--fast-build-step cannot run the {name} role ({'; '.join(w for w in why if w)}): pass "
                             f"--no-fast-build-step for the per-seat path")
    fast_refs = {}
    # *** ONE PASS UNDER DECK CREDIT. *** Nothing before the update needs the whole corpus: a deck's ratio and advantage
    # come from its own chunk's forward (fast_chunk_loss), the anchor's log pi is that chunk's no-grad forward, and the
    # parity readout is the same forward's pick ratios.
    single = (fast and name == "spell" and getattr(args, "build_credit", "pair") == "deck"
              and getattr(args, "single_pass", True) and getattr(args, "baseline", "zero") == "zero")
    if single:
        for _, seat, rew_s, mu_all in flat:
            z = np.zeros(len(rows_of(name, seat)))
            per.append((mu_all[rows_of(name, seat)], z, z, z, z, z, float(rew_s)))
    with torch.no_grad():
        for ci, ch in enumerate(chunks if (fast and not single) else []):
            p1, rat, fast_refs[ci] = fast_pass1(role, args, flat, ch, anchors, name, vtrace_targets)
            per.extend(p1)
            ratios_all.extend(rat)
        for ch in ([] if fast else chunks):
            res, refs = chunk_results(ch)
            for s, (_, logp, legal, chosen, value), rlogp in zip(ch, res, refs):
                _, seat, rew_s, mu_all = flat[s]
                pi = logp.exp() * legal
                kl = (pi * torch.where(legal, logp - rlogp, torch.zeros_like(logp))).sum(-1)
                take = torch.gather(logp, 1, chosen.unsqueeze(1)).squeeze(1).double().cpu().numpy()
                rows = rows_of(name, seat)
                mu = mu_all[rows]
                ratios = np.exp(take) / np.clip(mu, 1e-9, None)
                ratios_all.append(ratios)
                vals = (np.zeros(len(rows)) if getattr(args, "baseline", "zero") == "zero"
                        else np.broadcast_to(value.double().cpu().numpy().reshape(-1), (len(rows),)).copy())
                if name == "spell" and getattr(args, "build_credit", "pair") == "deck":
                    # *** NO V-TRACE FOR A DECK. *** A build is ONE action with one result: nothing is earned between
                    # its picks and nothing is bootstrapped, so the deck credit reads the reward and the first value
                    # directly (deck_advantage) and its only off-policy weight is the deck ratio. v-trace here would only
                    # carry the forced picks' ratios into numbers nothing should read.
                    v_t = d_r = n_vt = is_c = np.zeros(len(rows))
                else:
                    v_t, d_r, n_vt, is_c = vtrace_targets(vals, ratios, kl.double().cpu().numpy(), rew_s,
                                                          args.eta, args.gamma, args.lam, args.c_bar,
                                                          args.rho_bar, args.n_players)
                per.append((mu, vals, v_t, d_r, n_vt, is_c, float(rew_s)))
    if single:
        return train_role_single(role, anchors, flat, chunks, per, opt, args, log, epoch, T, name)
    r = np.concatenate(ratios_all)
    # *** EPOCH 0 IS THE PARITY CHECK; LATER EPOCHS ARE DRIFT. DO NOT MERGE THEM. ***
    # At epoch 0 pi is still the actor's policy, so is_ratio must be ~[1,1,1] or Java and Python
    # disagree. After a step pi has
    # legitimately moved and the ratio is SUPPOSED to leave 1 -- reporting that under the same key
    # would turn the parity check into a readout of how much training happened. Same split as
    # run_head in train_draft_rnad, and the reason the builder's absence of an
    # `is_ratio_last_epoch` was the tell that it never ran a second epoch.
    stat = [float(r.min()), float(np.median(r)), float(r.max())]
    log["is_ratio" if epoch == 0 else "is_ratio_last_epoch"] = stat

    # ---- pass 2: accumulate over every seat, then ONE step ----
    #
    # *** SIGMA AND THE OFFSET TAKE THE EXACT POLICY GRADIENT, NOT NeuRD's. ***
    # NeuRD moves each LOGIT by its own advantage, centred over the OFFERED land counts. The two
    # scalars are not logits: sigma rescales every score at once. Only a few of the counts are
    # ever sampled, and the chain rule through the centring then reads "the explored tail is worse
    # than average" as "widen". Measured on one generation's decks: the reward penalises deviating
    # from the target, and the exact policy gradient agrees (log sigma DOWN, beating a shuffled
    # null), while NeuRD's chain-rule update pushed log sigma UP. The scalars therefore follow
    # grad E[A * log pi(L_chosen)], with A the same regularised v-trace advantage the land decision
    # already uses -- R-NaD's KL penalty stays in the return.
    #
    # *** AND THE LAND NET'S WEIGHTS TOO (land_update "exact", the default). ***
    # The same squeeze bit the net: its only output here is L_hat, the Gaussian's location. Under NeuRD
    # a CONSTANT advantage -- R-NaD's KL penalty, negative on every deck -- pushed L_hat strongly
    # (the exact PG barely moved), and NeuRD applies the per-count log-ratio regulariser uniformly
    # over all offered counts, most never sampled, so the pull back toward the anchor's L_hat is
    # huge. Result: on IDENTICAL pools the net's part of L_hat fell while the offset's exact PG rose
    # and both estimators' REWARD force pointed to MORE lands. The whole land role now minimises
    #     -A * log pi(L_played) + eta * KL(pi || pi_reg)        (the KL exact over the offered counts)
    # -- an unbiased gradient of R-NaD's regularised objective, one objective for net, offset and sigma.
    # This also REGULARISES the two scalars, which the scalar-only PG above had left unregularised.
    land_exact = role.log_sigma is not None and getattr(args, "land_update", "exact") == "exact"
    scalar_pg = (not land_exact) and getattr(args, "land_scalar_lr", None) is not None and role.log_sigma is not None
    pg_acc = [torch.zeros((), device=role.log_sigma.device) for _ in range(2)] if scalar_pg else None
    role.net.train()
    opt.zero_grad(set_to_none=True)
    tot_p = tot_v = 0.0
    wwd_acc: list[float] = []
    rank_acc: list = []
    if name == "spell" and getattr(args, "build_credit", "pair") == "deck" and not single:
        raise SystemExit("deck credit is PPO in the stacked single-pass step (--fast-build-step --single-pass, "
                         "--baseline zero); there is no per-seat or two-pass version of it")
    if fast and getattr(args, "check_fast_build", False):
        check_fast_build(role, args, flat, chunks[:3], per, fast_refs, T, land_exact, scalar_pg, pg_acc, chunk_results)
        return
    for ci, ch in enumerate(chunks if fast else []):
        loss, pol_f, val_f = fast_chunk_loss(role, args, flat, ch, per, fast_refs[ci], T, wwd_acc, rank_acc)
        loss.backward()
        tot_p += pol_f
        tot_v += val_f
    for ch in ([] if fast else chunks):
        res, refs = chunk_results(ch)
        total = 0.0
        for s, (sc, logp, legal, chosen, value), rlogp in zip(ch, res, refs):
            batcher, seat = flat[s][0], flat[s][1]
            term, pol_f, val_f = _seat_loss(role, args, batcher, seat, per[s], sc, logp, legal, chosen, value,
                                            rlogp, T, land_exact, scalar_pg, pg_acc, wwd_acc, rank_acc)
            total = total + term
            tot_p += pol_f
            tot_v += val_f
        total.backward()
    if scalar_pg:
        # OVERWRITE NeuRD's chain-rule gradient on the two scalars with the exact policy gradient,
        # and keep them OUT of the net's norm clip: a scalar's gradient should not rescale the net's.
        role.log_sigma.grad = pg_acc[0].detach().clone()
        if not role.offset_frozen:
            role.land_offset.grad = pg_acc[1].detach().clone()
        gnorm = torch.nn.utils.clip_grad_norm_(list(role.net.parameters()), args.grad_clip)
        log["land_pg_log_sigma"] = -float(pg_acc[0])       # ascent direction, for the journal
        log["land_pg_offset"] = -float(pg_acc[1])
    elif land_exact:
        # every land-role parameter already holds the exact gradient; clip the NET only, so a scalar's
        # gradient never rescales the net's, and read the scalars' ascent direction for the journal
        if role.log_sigma.grad is not None:              # a categorical land head has no scalars in its policy
            log["land_pg_log_sigma"] = -float(role.log_sigma.grad)
        if not role.offset_frozen and role.land_offset.grad is not None:
            log["land_pg_offset"] = -float(role.land_offset.grad)
        gnorm = torch.nn.utils.clip_grad_norm_(list(role.net.parameters()), args.grad_clip)
    else:
        gnorm = torch.nn.utils.clip_grad_norm_(role.params(), args.grad_clip)
    opt.step()
    if scalar_pg or land_exact:
        # A FLOOR ON SIGMA: the land count must keep being explored, or the land decision stops
        # producing the data that trains it (and the policy gradient on sigma itself goes silent).
        with torch.no_grad():
            role.log_sigma.clamp_(min=math.log(getattr(args, "land_sigma_min", 0.5)))
    if wwd_acc:
        # Proof the term entered THIS net's gradient, which is the check that was missing when the
        # whole thing sat in a dead code path for a day. Multiply by --wwd-weight for its size.
        log["wwd_aux"] = float(np.mean(wwd_acc))
        log["wwd_in_loss"] = log["wwd_aux"] * float(args.wwd_weight)
    if rank_acc:
        # the ranking term as the loss saw it: mean per seat with any pair, its pairs, and its size at the weight
        log["rank_aux"] = float(np.mean([a for a, _ in rank_acc]))
        log["rank_pairs"] = int(sum(n for _, n in rank_acc))
        log["rank_seats"] = len(rank_acc)
        log["rank_in_loss"] = log["rank_aux"] * float(args.rank_weight)
    log["policy_loss"] = tot_p / max(1, T)
    log["value_loss"] = tot_v / max(1, T)
    log["grad_norm"] = float(gnorm)
    log["seats"] = T
    if role.log_sigma is not None:
        log["land_sigma"] = float(role.log_sigma.detach().exp())
        log["land_offset"] = float(role.land_offset.detach())
