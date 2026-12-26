"""Train the light card encoder against 17lands CROSS-SET card strength -- the first trustworthy target.

WHY THIS IS NOT ANOTHER RETRY OF "rate into embedding". That idea has failed repeatedly, but always
against Forge-derived labels, which stacked two error sources: Forge drafts badly and plays complex
cards badly, so its labels put the Power Nine low with NEGATIVE value. The targets here come from
HUMAN games at scale, placed on one common scale by cross-format fixed effects, and they rank Time Walk / Ancestral / Black Lotus at the very
top. The label is finally right, so this is a genuinely new experiment.

Three tasks, all backpropagating into the encoder:
  strength  -- NEW. Regress [gih, iwd, ata] strength from (text embedding, structured features).
               Precision-weighted by 1/se^2: a card measured in one format with a wide error bar
               should not shout as loudly as a 10-format card.
  pickpass  -- listwise pick-vs-pass over real packs (dense)
  contrastive -- co-play clustering; a pure-regression run collapses the geometry that pointer
               scoring depends on, so this stays as a regularizer

*** THE VALIDATION SPLIT IS BY CARD, NOT BY OBSERVATION. *** Splitting rows would let the model
memorise a card seen in training and report a flattering number. Held-out CARDS answer the question
that actually matters: does a card's TEXT predict its strength for a card the model has never seen?
That is the only thing that could transfer to old/unseen cards, which is the entire point.

NOTE ON WHAT THE TEXT CAN SEE: the encoder consumes `oracle_text_only(segment)` -- cost, type line
and P/T are STRIPPED and arrive via the 34-d structured vector instead (see card_features.py). So
MV / P-T / type sweeps must vary the structured input, not the text; that is what
tools/sweep_strength.py does.

    python -m mtg_embed.train_light_strength --limited-decks data/deckbuild/*.jsonl \
        --pick-data data/deckbuild/draft_*.jsonl --out-dir checkpoints/light_strength
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable
from mtg_embed.light_encoder import _NUM_WORDS, LightCardEncoder, MtgTokenizer
from mtg_embed.model import RateHead
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_functional import (MixedDeckStream, build_name_to_oracle,
                                        load_limited_decks, load_pick_data)
from mtg_embed.train_light import contrastive_step, encode, pickpass_step
from mtg_embed.train_light_script import SET_FIELDS, ScriptHeads

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ("gih", "iwd", "ata")


_MANA_SYM = re.compile(r"\{([^}]+)\}")
_COLORS_C = "WUBRGC"
_WORD_TOK = re.compile(r"[a-z]+|\d+")

# structured slots that encode castability (see card_features.py:286): cmc, generic, pips[WUBRGC],
# power, toughness, hybrid_pips[WUBRGC]. The anchored head blanks these before the MLP -- if g()
# could still see cmc or the pip counts it would simply undo the pinned coefficients.
CASTABILITY_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 23, 24, 34, 35, 36, 37, 38, 39]
CAST_AXES = ("mv", "pip_density", "pips", "hybrid", "twobrid", "phyrexian", "mass", "defensive",
             "aggressive")

# *** THE AXES ARE NOT ALL LINEAR, AND THEY DO NOT ALL CURVE THE SAME WAY. ***
# Measured by tools/estimate_rate_axis.py --shape, which first fits one dummy per integer level
# (model free) and then sweeps the offset c in log(x + c) -- a family that NESTS both endpoints,
# since c -> 0 is fully logarithmic and c -> inf is linear. The fitted c reads out curvature
# directly instead of forcing a linear-vs-log coin flip.
#
#   mass       LINEAR -- and this one reversed once the estimator improved, so read the history.
#              On the VANILLA anchor log looked decisive and was briefly shipped. But a few dozen
#              vanillas is a thin, unrepresentative base and the
#              curvature was carried by a handful of huge creatures. Re-estimated on EXACT-TEXT
#              GROUPS -- same "text held constant" property, no embedding -- linear beats
#              log on both targets, and a bootstrap over groups rarely prefers log. The apparent
#              diminishing return on body
#              size was a small-sample artifact.
#   pip_density  HINGE at 0.5, on pips/mv -- NOT a function of pip COUNT, and not logarithmic.
#              Three findings force this shape:
#                * within a FIXED mv (so no mv curvature can masquerade as a colour effect) the
#                  penalty is strong at mv=2 and then vanishes at higher mana values. It is a
#                  two-drop phenomenon, which is a DENSITY statement: at mv=2,
#                  1 -> 2 pips moves density 0.5 -> 1.0, while at mv=4 it moves 0.25 -> 0.5.
#                * the nonparametric density profile is FLAT up to the 0.5 hinge
#                  and only then drops. Nothing happens below half.
#                * decisive: max(0, d-0.5) ABSORBS the 1/mv placebo, which collapses to noise.
#                  Smooth forms do not -- linear pips/mv leaves the placebo significant and is
#                  itself weaker. So the apparent "mana value curvature" in the raw mv
#                  level profile was this colour threshold all along, and a hinge is what separates
#                  them; it fits strongly on ata and on the take-rate replication.
#   pips       LINEAR, and expected to come out near ZERO now: on ata the hinge fully subsumes
#              count. Kept as its own axis because the take-rate outcome DISAGREES (count survives
#              strongly there), so pinning it to 0 by fiat would hide
#              a live disagreement between the two panels. Let the joint fit report it.
#   mv         LINEAR, and this one held up under every estimator tried: large best offsets
#              on both anchors -- essentially straight over the observed range, with R2 flat
#              across large offsets while the fully-log end is clearly worse. The two estimators
#              also agree on the LEVEL (exact-text at half the standard error), which is the main
#              reason to
#              believe it. Caveat carried: gih exists only for cards that were PLAYED, so bad
#              expensive cards are censored; on the selection-free take rate the mv profile does
#              look concave. That disagreement is about the OUTCOME, not the sample -- take rate
#              says concave even restricted to the identical gih cards -- and take rate is a
#              bounded proportion, so some of its curvature is a link artifact.
#   kinks      LINEAR. max(0,T-P) beat its log-ratio counterpart, and replacing mass+kinks with
#              log(P+1)+log(T+1) -- which peaks at square stats for free -- is far worse: the
#              product form under-penalises asymmetry.
#   hybrid/twobrid/phyrexian  LINEAR by default, not by measurement: they top out at a couple of symbols on
#              too few cards to identify curvature. A fuller treatment would fold hybrid into the
#              density NUMERATOR at partial weight rather than carrying it as a separate count.
#
# `log` is written as log(x+c) - log(c) so that x=0 maps to 0 and a noncreature contributes nothing
# on `mass`. That is an affine reparameterisation, so it leaves the fit identical.
CAST_TRANSFORM = {"mv": ("linear", 0.0), "pip_density": ("hinge", 0.5), "pips": ("linear", 0.0),
                  "hybrid": ("linear", 0.0), "twobrid": ("linear", 0.0),
                  "phyrexian": ("linear", 0.0), "mass": ("linear", 0.0),
                  "defensive": ("linear", 0.0), "aggressive": ("linear", 0.0)}


def apply_transform(x, spec):
    """Map a natural-unit axis value into the units its slope is measured in. Shared by the
    estimator and the head so the two CANNOT drift -- a slope fitted on max(0, d-0.5) and applied
    to raw d would misprice every card in the format."""
    kind, p = spec
    if kind == "linear":
        return float(x)
    if kind == "log":
        return float(np.log(x + p) - np.log(p))
    if kind == "pow":
        return float(x ** p)
    if kind == "hinge":
        return float(max(0.0, x - p))
    raise ValueError(f"unknown transform {kind!r}")


def strict_pips(cost: str) -> float:
    """Count mana symbols that impose a SPECIFIC colour requirement (one per symbol).

    Split out from hybrid because the two point in OPPOSITE directions and merging them cost a
    large share of the coefficient: the old union definition (hybrid -> 2 pips) gave a weak,
    marginal estimate whose take-rate replication failed, versus a clear one once hybrid is
    separated.
    """
    return float(sum(1 for s in _MANA_SYM.findall(cost) if s.upper() in _COLORS_C))


def _classify_symbol(sym: str) -> str | None:
    """Which KIND of colour commitment a single mana symbol imposes, or None for generic/X/snow."""
    s = sym.upper()
    parts = s.split("/")
    if len(parts) == 1:
        return "strict" if s in _COLORS_C else None
    if "P" in parts:                                   # {W/P} -- payable with 2 life
        return "phyrexian"
    if any(p.isdigit() for p in parts):                # {2/W} -- payable with generic
        return "twobrid"
    if sum(1 for p in parts if p in _COLORS_C) >= 2:   # {W/U} -- either of two colours
        return "hybrid"
    return None


def alt_pips(cost: str) -> tuple[float, float, float]:
    """-> (hybrid, twobrid, phyrexian) symbol counts. THREE axes, not one, because they are three
    different costs and only the first is a colour requirement at all:

        {W/U}  hybrid     must be in W or B... in W or U. A REAL but softer requirement.
        {2/W}  twobrid    payable with 2 generic -- castable in ANY deck, just costs more.
        {W/P}  phyrexian  payable with 2 life    -- castable in ANY deck, nearly free.

    Lumping them into one "hybrid" count understates {W/U} and overstates the other two, which is
    the same conflation that cost much of the coefficient when hybrid was merged into strict pips.
    Counted per SYMBOL (the unit the cost is paid in), unlike card_features' `hybrid_pips` slots,
    which credit every colour NAMED so `{W/U}` sums to 2 there.
    """
    h = t = p = 0
    for sym in _MANA_SYM.findall(cost):
        kind = _classify_symbol(sym)
        h += kind == "hybrid"
        t += kind == "twobrid"
        p += kind == "phyrexian"
    return float(h), float(t), float(p)


def castability_vector(segment: str, feat: np.ndarray) -> np.ndarray:
    """CAST_AXES in the units rate_axis.json's slopes are measured in -- natural values pushed
    through CAST_TRANSFORM (mass logged, pips squared, the rest linear; see that table for why).

    *** THE BODY IS (mass, defensive, aggressive), NOT (power, toughness). ***
    A linear power/toughness pair cannot say "square stats are best", so it approximates the shape
    by giving TOUGHNESS a negative coefficient -- which then reads as "toughness is bad" everywhere
    and smears the real effect across both slots. The kinks say it directly:

        mass       = power + toughness          how big the body is
        defensive  = max(0, toughness - power)  discount for a 2/5
        aggressive = max(0, power - toughness)  discount for a 5/2

    Note {power, toughness, defensive, aggressive} is RANK DEFICIENT -- defensive - aggressive =
    toughness - power exactly -- so the linear terms are dropped rather than added to; mass plus the
    two kinks spans the same space with no redundancy.

    On vanilla creatures (text literally constant, the cleanest identification available) this gives
    mass positive and both asymmetry terms negative, all strongly significant: bigger is better, and
    any deviation from square is discounted. Fitting the SAME cards in the linear basis instead
    reports a small power slope and no toughness slope and hides all of it -- and also attenuates the
    MANA VALUE slope, so the mis-specification was corrupting more than the body axes.
    """
    cost = segment.split(" | ")[0] if segment else ""
    h, t, p = alt_pips(cost)
    power, tough = feat[23] * 10.0, feat[24] * 10.0
    mv, pips = feat[0] * 10.0, strict_pips(cost)
    natural = {"mv": mv, "pips": pips, "pip_density": pips / max(mv, 1.0), "hybrid": h,
               "twobrid": t, "phyrexian": p, "mass": power + tough,
               "defensive": max(0.0, tough - power), "aggressive": max(0.0, power - tough)}
    return np.array([apply_transform(natural[a], CAST_TRANSFORM[a]) for a in CAST_AXES],
                    dtype=np.float32)


def numeric_targets(text: str) -> np.ndarray:
    """(count, sum, max) of the RULES quantities in a card's text, scaled for regression.

    Mana symbols are excluded: `{2}` in an activation cost is a different quantity from the 3 in
    "deals 3 damage", and lumping them teaches the encoder to conflate them.
    """
    # Fold number WORDS to digits first. Magic spells small rules quantities as words ("draw three
    # cards") and uses digits for damage ("deals 3 damage"), so a bare \d+ scan silently returns
    # all-zero targets for precisely the draw-N cards this loss exists to fix -- the head would
    # train on nothing and the encoder would stay blind.
    toks = [_NUM_WORDS.get(t, t) for t in _WORD_TOK.findall(text.lower())]
    vals = [float(t) for t in toks if t.isdigit()]
    if not vals:
        return np.zeros(3, np.float32)
    return np.array([len(vals) / 4.0, sum(vals) / 10.0, max(vals) / 10.0], np.float32)


class NumericHead(nn.Module):
    """Recover the text's quantities from the pooled embedding.

    *** WHY THIS EXISTS: THE ENCODER DISCARDS NUMBERS ENTIRELY. ***
    Cosine similarity between "Draw one cards." and "Draw seven cards." is nearly 1 (raw DistilBERT
    too). The magnitude channel added in `light_encoder` reaches the input and dies there, because
    NOTHING IN THE LOSS NEEDS IT: real draw-N cards are priced to similar strength and their N is
    confounded with the rest of their text, so the strength target is fit without ever learning
    seven > three.

    The damage is not confined to unseen cards. Divination "Draw two cards." and Harmonize "Draw
    three cards." BOTH have targets, differ in the encoder input only by the digit, and differ in
    true strength by a lot; the fitted g() barely differs between them, and the
    predicted ordering comes out BACKWARDS. Across the target-bearing "Draw N cards." cards the
    learned slope per card is a tiny fraction of the true one. The optimizer
    is not failing to learn this; once the representation collapses the digits there is no parameter
    that can express it.

    So this loss does not teach VALUE, it teaches the embedding to RETAIN magnitude, which is the
    precondition for the strength signal to price it at all.
    """

    def __init__(self, emb_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(emb_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, emb):
        return self.net(emb)


def numeric_step(encoder, tokenizer, head, texts, max_len, device):
    y = torch.tensor(np.stack([numeric_targets(t) for t in texts]), device=device)
    return F.mse_loss(head(encode(encoder, tokenizer, texts, max_len, device)), y)


class StrengthHead(nn.Module):
    """(text embedding, structured features) -> one strength scalar per target.

    Multi-target on a shared trunk: the three targets are correlated but not identical
    (gih and ata correlate moderately), so sharing the trunk lets the cleaner signal regularise the noisier
    one while each keeps its own output.

    *** WITH `beta` SUPPLIED THIS BECOMES THE ANCHORED HEAD (Phase 2). ***
        strength = g(text, non-castability features) + beta . cast
    where `cast` is CAST_AXES pushed through CAST_TRANSFORM (mass logged, pip density hinged at
    0.5, the rest linear) -- see that table for what each shape was measured against.

    Why pin beta instead of learning it: left free, the head learns the POPULATION partial, which is
    the wrong quantity. Across all cards mana value predicts ~nothing once P/T is held, and coloured
    pips come out POSITIVE -- i.e. harder to cast reads as STRONGER -- because pipped cards are
    simply better cards. The ceteris-paribus values, measured by tools/estimate_rate_axis.py, are
    negative for both. A learned coefficient cannot be both,
    so the one we want is supplied rather than fitted, and beta being a buffer (not a Parameter)
    also makes the sign constraint automatic.

    NOT double-counting: g() sees the TEXT, which already encodes the typical cost of an effect
    ("draw four cards" implies six mana), so g() approximates strength-at-typical-cost and beta
    prices the DEVIATION from it. "Draw four for {U}" scores as the draw-four effect plus five mana
    of discount.
    """

    def __init__(self, emb_dim: int, feature_dim: int = STRUCTURED_DIM, hidden: int = 256,
                 n_targets: int = len(TARGETS), beta: np.ndarray | None = None,
                 beta_se: np.ndarray | None = None, learnable: bool = False,
                 slope_flex: float = 0.0, colour_identity: bool = False):
        super().__init__()
        # *** COLOUR IDENTITY IS NOT A CASTABILITY MAGNITUDE. ***
        # CASTABILITY_SLOTS blanks the six per-colour pip slots, which removes the pip COUNT (the
        # thing beta prices) but also, as collateral, removes WHICH COLOURS the card needs -- so an
        # anchored g() cannot tell a red card from a blue one. Colour matters in limited for
        # reasons that have nothing to do with mana scaling (the colour's depth in a given format),
        # so this hands back a BINARY indicator per colour: identity restored, magnitude still gone.
        self.colour_identity = bool(colour_identity) and beta is not None
        ident = 2 * len(_COLORS_C) if self.colour_identity else 0
        self.net = nn.Sequential(
            nn.Linear(emb_dim + feature_dim + ident, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_targets),
        )
        self.anchored = beta is not None
        self.learnable = bool(learnable and self.anchored)
        self.slope_flex = float(slope_flex) if self.anchored else 0.0
        if self.anchored:
            b = torch.tensor(np.asarray(beta, np.float32))
            # Catch a checkpoint saved before CAST_AXES changed. Without this the mismatch only
            # surfaces as a matmul shape error deep in forward(), or -- worse, if the lengths ever
            # coincide again -- as silently misaligned axes.
            if b.numel() != len(CAST_AXES):
                raise ValueError(
                    f"beta has {b.numel()} entries but CAST_AXES has {len(CAST_AXES)} "
                    f"({', '.join(CAST_AXES)}). This checkpoint or rate_axis.json predates the "
                    f"current axis set; re-run tools/estimate_rate_axis.py and retrain.")
            if self.learnable:
                # SHRINK TOWARD the measurement instead of freezing at it. A hard pin asserts the
                # slope is exactly right; it is not -- the vanilla anchor is estimated where text is
                # EMPTY, and applying it to cards whose text carries most of the value cost real
                # held-out r. A prior lets the data move each axis and reports where it settles.
                self.beta = nn.Parameter(b.clone())
                self.register_buffer("beta_prior", b)
                # precision weights: axes we measured well are held tightly, axes we could not
                # identify (2-brid and phyrexian appear on only a handful of cards) float essentially free rather
                # than being frozen at an arbitrary 0
                se = np.asarray(beta_se if beta_se is not None else np.ones_like(beta), np.float32)
                self.register_buffer("beta_prec", torch.tensor(1.0 / np.maximum(se, 1e-3) ** 2))
            else:
                self.register_buffer("beta", b)
            mask = torch.ones(feature_dim)
            mask[CASTABILITY_SLOTS] = 0.0
            self.register_buffer("feat_mask", mask)
            # slots 2..7 = strict pips WUBRGC, 34..39 = hybrid pips WUBRGC (card_features.py:286).
            # persistent=False: this is a constant index list, not learned state. Putting it in the
            # state_dict makes every checkpoint saved before it existed fail to load with
            # "Missing key(s): ident_slots" -- a fake incompatibility over a hardcoded range().
            self.register_buffer("ident_slots",
                                 torch.tensor(list(range(2, 8)) + list(range(34, 40))),
                                 persistent=False)

            if self.slope_flex > 0:
                # *** TEXT-CONDITIONAL SLOPE. ***
                # A single beta says every card pays the same per-mana penalty, which is false --
                # "draw three cards" is a bomb at 2 mana and filler at 7, so the SLOPE itself
                # depends on the text. That missing interaction is not a small thing: an anchored
                # head with beta fully FREE still scores well below the free head, so most of that
                # held-out gap is the interaction, not the prior.
                #
                # slope(card) = beta + flex * |beta| * tanh(W . emb)   [bounded: sign can never flip]
                #
                # THE CENTERING IS THE WHOLE SAFETY PROPERTY. Left free, the head would just set
                # delta = (population partial - beta) for EVERY card and walk the anchor straight
                # back to the confounded slope. Subtracting a running mean makes that impossible:
                # any component common to all cards is absorbed into the buffer and cancelled, so
                # delta can only ever express how texts differ FROM EACH OTHER. The population-mean
                # slope stays pinned at beta by construction, not by penalty.
                self.delta = nn.Linear(emb_dim, len(CAST_AXES))
                nn.init.zeros_(self.delta.weight)
                nn.init.zeros_(self.delta.bias)
                self.register_buffer("delta_scale", self.slope_flex * b.abs())
                self.register_buffer("delta_mean", torch.zeros(len(CAST_AXES)))

    def slope(self, emb):
        """Per-card castability slope, centred so the population mean stays at beta.

        *** THE CENTRING MUST BE IN-GRAPH DURING TRAINING. *** Subtracting a DETACHED running mean
        looks equivalent -- the forward pass cancels any global shift either way -- but it is not,
        and the failure is violent. The head badly wants that global shift (it is the population
        partial, a real share of training loss), and with a detached mean the gradient still points
        straight at it: d(d - const)/dW = dd/dW. So the optimiser pushes |z| harder and harder
        chasing a shift that is cancelled every step: the pre-activation mean ran away, tanh
        saturated on noise, and the TRAINING strength loss got worse.
        Centring inside the graph makes the gradient along the blocked direction exactly zero, so
        there is nothing to chase and only genuine heterogeneity gets a signal.

        Eval uses the running mean, which is the standard BatchNorm arrangement and is here for the
        same reason: a single card has no batch to centre against.
        """
        d = self.delta_scale * torch.tanh(self.delta(emb))
        if self.training:
            m = d.mean(0, keepdim=True)
            with torch.no_grad():
                self.delta_mean.mul_(0.99).add_(0.01 * m.squeeze(0))
            d = d - m
        else:
            d = d - self.delta_mean
        return self.beta + d

    def prior_penalty(self):
        """Precision-weighted squared pull toward the measured slopes; 0 for a hard pin."""
        if not self.learnable:
            return torch.zeros((), device=next(self.parameters()).device)
        return (self.beta_prec * (self.beta - self.beta_prior) ** 2).sum()

    def forward(self, emb, feats, cast=None):
        if not self.anchored:
            return self.net(torch.cat([emb, feats], dim=-1))
        parts = [emb, feats * self.feat_mask]
        if self.colour_identity:
            # (x > 0) carries WHICH colours, never HOW MANY pips of each
            parts.append((feats[:, self.ident_slots] > 0).to(feats.dtype))
        g = self.net(torch.cat(parts, dim=-1))
        if self.slope_flex > 0:
            return g + (cast * self.slope(emb)).sum(-1, keepdim=True)
        return g + (cast @ self.beta).unsqueeze(-1)


def _script_step(encoder, tokenizer, heads, data, batch, max_len, device, rng):
    """One parse batch. Sampled from the FULL script corpus, not from the strength cards -- the
    ~20.9k cards with no 17lands label are the ones this objective exists to constrain."""
    ii = rng.choice(len(data["texts"]), size=min(batch, len(data["texts"])), replace=False)
    b = tokenizer.batch([data["texts"][i] for i in ii], max_len, device)
    emb = encoder(b)
    f = torch.tensor(data["SV"][ii], device=device)
    o = heads(emb, f)
    bce = nn.BCEWithLogitsLoss()
    loss = sum(bce(o[k], torch.tensor(data["Y"][k][ii], device=device))
               for k in SET_FIELDS if data["Y"][k].shape[1])
    if len(data["num_keys"]):
        npres = torch.tensor(data["NP"][ii], device=device)
        nval = torch.tensor(data["NV"][ii], device=device)
        loss = loss + bce(o["num_present"], npres)
        m = npres > 0
        if m.any():
            loss = loss + F.smooth_l1_loss(o["num_value"][m], nval[m])
    return loss


def _load_script_targets(path: Path, catalog: Path, feats_tbl, min_count: int = 20):
    """Forge card-script labels per card -- the PARSE objective, kept alive during strength training.

    *** THIS WAS INIT-ONLY, AND THAT IS PROBABLY WHY THE ENCODER MEMORISES. ***
    `--init-from` loads `encoder_state_dict` and nothing else, so flags2's heads were discarded and
    the parse objective vanished for the whole of strength training. What remained was ~one scalar
    per card, which is exactly what train_light_script's own docstring warns about: its dims carry
    far less information than their count because every objective it has ever had is ~ONE SCALAR
    PER CARD. Consequence: train R2 above the label-noise ceiling, held-out far below.

    Two properties make it the right regulariser rather than a generic one. It has hundreds of dimensions,
    so it cannot be satisfied per-card the way a scalar can; and it is OUTCOME-INDEPENDENT, so it
    cannot be satisfied by learning which words appear on cards that win. It also covers the many
    cards with no 17lands data at all -- the actual transfer population.
    """
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
    counts = {k: collections.Counter() for k in SET_FIELDS}
    numc: collections.Counter = collections.Counter()
    for r in rows:
        for k in SET_FIELDS:
            counts[k].update(r[k])
        numc.update(r["nums"].keys())
    labels = {k: sorted(t for t, n in counts[k].items() if n >= min_count) for k in SET_FIELDS}
    num_keys = sorted(t for t, n in numc.items() if n >= min_count)
    idx = {k: {t: i for i, t in enumerate(v)} for k, v in labels.items()}
    nidx = {t: i for i, t in enumerate(num_keys)}
    Y = {k: np.zeros((len(rows), len(labels[k])), np.float32) for k in SET_FIELDS}
    NP_ = np.zeros((len(rows), len(num_keys)), np.float32)
    NV = np.zeros((len(rows), len(num_keys)), np.float32)
    for i, r in enumerate(rows):
        for k in SET_FIELDS:
            for t in r[k]:
                if t in idx[k]:
                    Y[k][i, idx[k][t]] = 1.0
        for t, v in r["nums"].items():
            if t in nidx:
                NP_[i, nidx[t]] = 1.0
                NV[i, nidx[t]] = np.log1p(max(float(v), 0.0))
    # The heads see the structured vector as a CONTROL so the encoder is only rewarded for the
    # residual -- what cost and body cannot already explain. Same fixed-effects logic as the
    # rate-axis estimator; see ScriptHeads' docstring.
    SV = np.stack([feats_tbl.vector(r["name"]) if feats_tbl.resolve_name(r["name"]) is not None
                   else np.zeros(feats_tbl.dim, np.float32) for r in rows]).astype(np.float32)
    texts = [r["text"] for r in rows]
    dims = sum(len(v) for v in labels.values()) + len(num_keys)
    print(f"  parse targets: {len(rows)} cards, {dims} label dims "
          f"({', '.join(f'{k} {len(v)}' for k, v in labels.items())}, nums {len(num_keys)})",
          flush=True)
    return dict(texts=texts, Y=Y, NP=NP_, NV=NV, SV=SV, labels=labels, num_keys=num_keys)


def _lsv_pseudo_targets(lsv_path: Path, measured: dict, name_to_oracle, scale: float,
                        med_raw: dict):
    """LSV grades -> pseudo strength targets, but ONLY for cards 17lands never measured.

    *** NOT AS A CO-EQUAL LABEL, AND THE OVERLAP IS WHY. ***
    LSV grades and 17lands overlap on only a minority of cards. Where they DO overlap they agree only
    moderately -- and less once weighted by 17lands precision. That direction is the tell: on the cards
    17lands measures BEST, LSV agrees
    LEAST, so the disagreement is real divergence between a pre-release human grade and a measured
    outcome, not 17lands noise. Training both as equals would drag the well-measured cards toward
    a worse label.

    What the LSV-ONLY cards are good for is the opposite case: they are mostly old sets with
    no 17lands coverage at all, which is exactly the population a text->strength model has to
    extrapolate over. A weak label beats no label there.

    The map is fitted on the overlap and the RESIDUAL SPREAD becomes the pseudo-label's standard
    error, so its precision weight falls out of measured disagreement rather than a chosen
    constant -- a card whose grade predicts strength poorly is automatically quiet.
    """
    grades: dict[str, list[float]] = {}
    for line in lsv_path.open(encoding="utf-8"):
        r = json.loads(line)
        grades.setdefault(r["card"].lower(), []).append(float(r["grade"]))
    grades = {k: float(np.mean(v)) for k, v in grades.items()}
    out, fits = [], {}
    for i, t in enumerate(TARGETS):
        xs = [(grades[c], measured[c][0][i]) for c in grades
              if c in measured and measured[c][1][i] > 0]
        if len(xs) < 200:
            continue
        g = np.array([a for a, _ in xs]); y = np.array([b for _, b in xs])
        b1, b0 = np.polyfit(g, y, 1)
        resid = float(np.std(y - (b0 + b1 * g)))
        # *** PUT IT ON THE NORMALISED SCALE, OR IT SHOUTS FAR TOO LOUD. ***
        # The 17lands weights were divided by their own median, so a median-precision card sits at
        # exactly 1.0. A raw 1/resid^2 for LSV is also ~1.0, but in UNNORMALISED units -- which
        # would hand the pseudo-labels the same say as a well-measured real one, against only
        # moderate measured agreement. Dividing by the same median puts them where their
        # disagreement says they belong.
        w_norm = (scale / max(resid ** 2, 1e-3)) / max(med_raw.get(i, 1.0), 1e-9)
        fits[i] = (b0, b1, resid, w_norm)
        print(f"  LSV->{t}: n={len(xs)} slope={b1:+.3f} residual sd={resid:.3f} "
              f"-> normalised weight {w_norm:.4f} (a median 17lands card is 1.0)", flush=True)
    for c, gr in grades.items():
        if c in measured or c not in name_to_oracle:
            continue
        y = np.zeros(len(TARGETS), np.float32)
        w = np.zeros(len(TARGETS), np.float32)
        for i, (b0, b1, resid, w_norm) in fits.items():
            y[i] = b0 + b1 * gr
            w[i] = w_norm
        if w.any():
            out.append((c, y, w))
    print(f"  {len(out)} LSV-only cards added as pseudo-targets", flush=True)
    return out


def load_targets(path: Path, name_to_oracle, val_fraction: float, seed: int, segments=None,
                 lsv: Path | None = None, lsv_weight: float = 1.0):
    """-> (train, val) lists of (name, text, feat, cast, y[3], w[3]); split BY CARD via a stable hash."""
    segments = segments or {}
    rows = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        nm = r["card"]
        if nm.lower() not in name_to_oracle:   # build_name_to_oracle keys are LOWERCASED
            continue
        y = np.zeros(len(TARGETS), np.float32)
        w = np.zeros(len(TARGETS), np.float32)
        for i, t in enumerate(TARGETS):
            if t in r:
                y[i] = r[t]
                # precision weight, floored by the median se so a single lucky low-n card
                # cannot dominate the batch
                w[i] = 1.0 / max(r.get(f"{t}_se", 1.0) ** 2, 1e-3)
        if not w.any():
            continue
        text, feat = name_to_oracle[nm.lower()]
        # the strength file carries `segment`; fall back to the catalog map for older files
        cast = castability_vector(r.get("segment") or segments.get(nm, ""), feat)
        rows.append((nm, text, feat, cast, y, w))
    med_raw = {}
    for i in range(len(TARGETS)):
        ws = np.array([r[5][i] for r in rows if r[5][i] > 0])
        if len(ws):
            med = float(np.median(ws))
            med_raw[i] = med
            for r in rows:
                r[5][i] = min(r[5][i], 4 * med) / med   # cap at 4x median, then normalise
    val = [r for r in rows if (zlib.crc32(f"{seed}:{r[0]}".encode()) % 10000) / 10000.0 < val_fraction]
    vs = {r[0] for r in val}
    train = [r for r in rows if r[0] not in vs]
    # *** PSEUDO-LABELS GO TO TRAIN ONLY, NEVER TO VALIDATION. ***
    # Two reasons, and the second is the one that bites. (1) A pseudo-label is a deterministic
    # linear function of an LSV grade, so scoring against it measures "can text predict a grade",
    # a different and easier question than the real target -- and it would be SELECTING checkpoints
    # on that. (2) It silently changes the held-out POPULATION, so an LSV arm and a no-LSV arm stop
    # being comparable: the held-out set differs in size, a real share of the unweighted metric computed on a
    # different task. Splitting them in was a real error, caught by the arms disagreeing on n.
    if lsv is not None and Path(lsv).exists():
        measured = {r[0].lower(): (r[4], r[5]) for r in rows}
        for nm, y, w in _lsv_pseudo_targets(Path(lsv), measured, name_to_oracle, lsv_weight,
                                            med_raw):
            if nm in vs:          # a card the real split reserved for validation stays out
                continue
            text, feat = name_to_oracle[nm]
            train.append((nm, text, feat, castability_vector(segments.get(nm, ""), feat), y, w))
    return train, val


def strength_step(encoder, tokenizer, head, batch, max_len, device):
    texts = [b[1] for b in batch]
    feats = torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.float32, device=device)
    cast = torch.tensor(np.stack([b[3] for b in batch]), dtype=torch.float32, device=device)
    y = torch.tensor(np.stack([b[4] for b in batch]), device=device)
    w = torch.tensor(np.stack([b[5] for b in batch]), device=device)
    pred = head(encode(encoder, tokenizer, texts, max_len, device), feats, cast)
    return ((pred - y) ** 2 * w).sum() / w.sum().clamp(min=1e-6)


@torch.no_grad()
def strength_eval(encoder, tokenizer, head, rows, max_len, device, batch=512):
    encoder.eval(); head.eval()
    P, Y, W = [], [], []
    for i in range(0, len(rows), batch):
        b = rows[i:i + batch]
        feats = torch.tensor(np.stack([r[2] for r in b]), dtype=torch.float32, device=device)
        cast = torch.tensor(np.stack([r[3] for r in b]), dtype=torch.float32, device=device)
        P.append(head(encode(encoder, tokenizer, [r[1] for r in b], max_len, device),
                      feats, cast).cpu().numpy())
        Y.append(np.stack([r[4] for r in b])); W.append(np.stack([r[5] for r in b]))
    encoder.train(); head.train()
    P, Y, W = np.concatenate(P), np.concatenate(Y), np.concatenate(W)
    out = {}
    for i, t in enumerate(TARGETS):
        m = W[:, i] > 0
        if m.sum() < 20:
            continue
        p, y, w = P[m, i], Y[m, i], W[m, i]
        r = float(np.corrcoef(p, y)[0, 1])
        r2 = 1.0 - float(((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        # *** PRECISION-WEIGHTED, BECAUSE THE LOSS ALREADY IS. ***
        # The training loss weights each card by 1/se^2; the metric did not, so a checkpoint was
        # being SELECTED partly on how well it fit thinly-measured cards -- i.e. on noise. The gap
        # is not cosmetic: the label-noise ceiling over the whole target file is far lower than for
        # the well-measured half, so unweighted scoring buries most of the achievable
        # signal under cards that cannot be fit by anyone.
        sw = w / w.sum()
        pm, ym = float((sw * p).sum()), float((sw * y).sum())
        cov = float((sw * (p - pm) * (y - ym)).sum())
        vp = float((sw * (p - pm) ** 2).sum())
        vy = float((sw * (y - ym) ** 2).sum())
        rw = cov / max((vp * vy) ** 0.5, 1e-12)
        r2w = 1.0 - float((w * (p - y) ** 2).sum() / max((w * (y - ym) ** 2).sum(), 1e-12))
        out[t] = (r, r2, rw, r2w)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limited-decks", type=Path, nargs="+", required=True)
    ap.add_argument("--pick-data", type=Path, nargs="+", required=True)
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--constructed", type=Path, default=ROOT / "Decklists.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--index-cache", type=Path, default=ROOT / "data" / "deck_offsets.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "light_strength")
    ap.add_argument("--init-from", type=Path, default=None, help="warm-start encoder from a checkpoint")
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cards-per-deck", type=int, default=4)
    ap.add_argument("--limited-frac", type=float, default=0.5)
    ap.add_argument("--pick-batch", type=int, default=48)
    ap.add_argument("--strength-batch", type=int, default=128)
    ap.add_argument("--max-picks", type=int, default=400_000)
    ap.add_argument("--rate-axis", type=Path, default=None,
                    help="rate_axis.json from tools/estimate_rate_axis.py; enables the ANCHORED "
                         "head with beta pinned to the measured ceteris-paribus slopes. Omit for "
                         "the original free-coefficient head.")
    ap.add_argument("--beta-scale", type=float, default=1.0,
                    help="multiplier on the pinned beta, for the slope-vs-fit frontier. 0 = free "
                         "head (isolates every other difference), 1 = the measured slopes. The "
                         "vanilla-anchor slopes are estimated where text is EMPTY and the body is "
                         "the whole card, so applying them globally may over-price cards whose "
                         "text carries most of the value -- this is the knob that tests that.")
    ap.add_argument("--numeric-weight", type=float, default=0.0,
                    help="weight on the auxiliary loss that recovers rules quantities from the "
                         "embedding. Default 0 keeps the old behaviour; > 0 forces the encoder to "
                         "retain magnitude, which it otherwise discards ('two' and 'seven' embed "
                         "almost identically).")
    ap.add_argument("--pick-min-rank", default=None,
                    help="only for .npz pick stores: keep picks at or above this 17lands rank. "
                         "NOTE rank is absent from every TradDraft file and from AFR/MID/STX/VOW "
                         "Premier, so 'platinum' drops those 4 sets entirely.")
    ap.add_argument("--prior-weight", type=float, default=0.0,
                    help="if > 0, beta is LEARNABLE and shrunk toward the measured slopes with a "
                         "precision-weighted penalty (1/se^2 per axis) instead of frozen at them. "
                         "0 keeps the hard pin. Large values approach the pin; small values let "
                         "the data say where each slope wants to sit.")
    ap.add_argument("--slope-flex", type=float, default=0.0,
                    help="if > 0, the castability slope becomes TEXT-CONDITIONAL: "
                         "beta + flex*|beta|*tanh(W.emb), mean-centred by a running buffer so the "
                         "population-average slope stays pinned at beta while individual texts may "
                         "deviate. 0.5 lets a slope range over [0.5x, 1.5x] the measured value and "
                         "can never flip its sign. Recovers the text x cost interaction that costs "
                         "real held-out r; watch tools/eval_contrast_pairs to check it is not "
                         "laundering the population confound back in card-by-card.")
    ap.add_argument("--colour-identity", action="store_true",
                    help="hand g() a BINARY per-colour indicator alongside the blanked features. "
                         "Blanking the pip slots removes the pip count (which beta prices) but also "
                         "which colours the card needs, so an anchored g() cannot tell red from "
                         "blue -- a loss unrelated to mana scaling. Identity restored, magnitude "
                         "still withheld.")
    ap.add_argument("--numeric-text", action="store_true",
                    help="quantity-aware tokenization (number words folded to digits, magnitude "
                         "carried in a continuous channel). Required for monotonicity in N.")
    ap.add_argument("--strength-weight", type=float, default=1.0)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--contrastive-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--scripts", type=Path, default=None,
                    help="card_scripts.jsonl -- keeps the PARSE objective alive during strength "
                         "training instead of discarding it after --init-from. ~400 outcome-"
                         "INDEPENDENT label dims over ~20.9k cards with no 17lands data, which is "
                         "the transfer population. Init-only parse is the likeliest cause of the "
                         "memorising (train R2 above the noise ceiling, held-out far below).")
    ap.add_argument("--script-weight", type=float, default=1.0)
    ap.add_argument("--script-batch", type=int, default=128)
    ap.add_argument("--lsv", type=Path, default=None,
                    help="LSV grades jsonl. Used ONLY for cards 17lands never measured, mapped "
                         "onto the strength scale by a fit on the overlap, with the "
                         "residual spread as their standard error (see _lsv_pseudo_targets)")
    ap.add_argument("--lsv-weight", type=float, default=1.0,
                    help="global multiplier on the derived LSV precision")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="encoder dropout. Train R2 sat above the label-noise ceiling with held-out "
                         "far below -- it MEMORISES card labels, "
                         "so this is the lever, not width")
    ap.add_argument("--weight-decay", type=float, default=0.01,
                    help="AdamW weight decay (was hardcoded 0.01)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=20,
                    help="stop after this many evals with no improvement in held-out mean r "
                         "(0 = never).")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    features = CardFeatureTable(args.catalog)
    name_to_oracle = build_name_to_oracle(args.catalog, features)
    cat = json.load(open(args.catalog, encoding="utf-8"))
    tokenizer = MtgTokenizer.build([oracle_text_only(c.get("segment", "")) for c in cat],
                                   numeric=args.numeric_text)
    print(f"tokenizer vocab: {tokenizer.vocab_size}  numeric={tokenizer.numeric}", flush=True)

    segments = {c.get("name", ""): c.get("segment", "") for c in cat}
    tr_rows, va_rows = load_targets(args.strength, name_to_oracle, args.val_fraction, args.seed,
                                    segments, lsv=args.lsv, lsv_weight=args.lsv_weight)
    print(f"strength targets: {len(tr_rows)} train cards / {len(va_rows)} HELD-OUT cards", flush=True)

    beta = None
    if args.rate_axis and args.beta_scale != 0.0:
        ra = json.loads(args.rate_axis.read_text(encoding="utf-8"))["beta"]
        # A slope is only meaningful in the units it was fitted in. If the estimator measured
        # `mass` as log(mass+2) and this head fed it raw mass, the anchor would be wrong by a
        # factor that GROWS with the axis value -- and nothing downstream would look broken. Refuse
        # rather than warn: re-run tools/estimate_rate_axis.py to regenerate the file.
        missing = [a for a in CAST_AXES if a not in ra]
        if missing:
            raise SystemExit(
                f"{args.rate_axis} predates the current CAST_AXES and has no slope for {missing}. "
                f"Re-run `python -m tools.estimate_rate_axis`.")
        stale = {a: ra[a].get("transform") for a in CAST_AXES
                 if tuple(ra[a].get("transform", ("linear", 0.0))) != CAST_TRANSFORM[a]}
        if stale:
            raise SystemExit(
                f"{args.rate_axis} was measured under a different parameterisation than "
                f"CAST_TRANSFORM: {stale}. Re-run `python -m tools.estimate_rate_axis`.")
        beta = np.array([ra[a]["slope"] for a in CAST_AXES], np.float32) * args.beta_scale
        beta_se = np.array([ra[a]["se"] for a in CAST_AXES], np.float32)
        print(f"ANCHORED head; beta = {args.beta_scale} x measured ceteris-paribus slopes "
              f"({args.rate_axis.name}):", flush=True)
        for a, b in zip(CAST_AXES, beta):
            print(f"    {a:10s} {b:+.4f}   (measured {ra[a]['slope']:+.4f} +- {ra[a]['se']:.4f}"
                  f", panel {ra[a]['source']})", flush=True)
    elif args.rate_axis:
        print("--beta-scale 0: FREE head (isolates the numeric/deck-file differences)", flush=True)

    limited = load_limited_decks(args.limited_decks, name_to_oracle)
    stream = MixedDeckStream(limited, args.constructed, args.index_cache,
                             args.limited_frac, args.cards_per_deck, seed=args.seed)
    # .npz -> the 17lands HUMAN pick store; .jsonl -> Forge trajectories. Same tuple shape either
    # way, so the two sources are swappable as clean arms.
    npz = [p for p in args.pick_data if p.suffix == ".npz" or p.is_dir()]
    if npz:
        from tools.build_17lands_picks import load_pick_store
        files = sorted({q for p in npz for q in ([p] if p.suffix == ".npz" else p.glob("*.npz"))})
        pick_data = load_pick_store(files, name_to_oracle, args.max_picks,
                                    min_rank=args.pick_min_rank, seed=args.seed)
        print(f"pick source: 17lands HUMAN picks, {len(files)} stores, "
              f"min_rank={args.pick_min_rank}", flush=True)
    else:
        pick_data = load_pick_data(args.pick_data, name_to_oracle, args.max_picks)
        print("pick source: Forge draft trajectories", flush=True)
    print(f"{len(limited)} limited decks, {len(pick_data)} picks", flush=True)

    encoder = LightCardEncoder(tokenizer.vocab_size, embedding_dim=args.embedding_dim,
                               d_model=args.d_model, n_layers=args.n_layers,
                               max_len=args.max_len,
                               numeric_channel=tokenizer.numeric, dropout=args.dropout).to(device)
    if args.init_from and args.init_from.exists():
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        if ck.get("vocab") == tokenizer.vocab:
            encoder.load_state_dict(ck["encoder_state_dict"])
            print(f"warm-started encoder from {args.init_from}", flush=True)
        else:
            # *** REFUSE, DO NOT SILENTLY FALL BACK. ***
            # This printed a warning near the top of a long log and then carried on training from
            # scratch. Every encoder trained that day hit it and none was warm-started, so a result
            # reported as "flags2 + strength" was really "strength from scratch".
            # The cause is usually NOT a stale vocab: flags2 has numeric=True while --numeric-text
            # defaults to False, so the tokenizer is rebuilt differently and most catalog cards
            # tokenize differently (MtgTokenizer's docstring documents exactly this).
            raise SystemExit(
                f"REFUSING TO RUN: --init-from {args.init_from} carries a vocab of "
                f"{len(ck.get('vocab') or [])} which does not match the {len(tokenizer.vocab)} "
                f"rebuilt from the catalog, so the warm start would be SKIPPED and the run would "
                f"train from scratch while the command line says otherwise.\n"
                f"  checkpoint numeric={ck.get('numeric')}, this run numeric={tokenizer.numeric}"
                f"  -- if those differ, pass --numeric-text to match.\n"
                f"  To train from scratch deliberately, drop --init-from.")
    rate_head = RateHead(args.embedding_dim, feature_dim=STRUCTURED_DIM).to(device)
    n_head = NumericHead(args.embedding_dim).to(device)
    s_head = StrengthHead(args.embedding_dim, beta=beta,
                          beta_se=(beta_se if beta is not None else None),
                          learnable=args.prior_weight > 0,
                          slope_flex=args.slope_flex,
                          colour_identity=args.colour_identity).to(device)
    if s_head.learnable:
        print(f"  beta is LEARNABLE, shrunk toward the above with weight {args.prior_weight}",
              flush=True)
    if s_head.slope_flex > 0:
        print(f"  slope is TEXT-CONDITIONAL: beta +- {args.slope_flex:.2f}x|beta|, "
              f"running-mean centred so the population-average slope stays at beta", flush=True)
    # --- parse objective, live rather than init-only ---
    script = script_heads = None
    p_rng = np.random.default_rng(args.seed + 3)
    if args.scripts and Path(args.scripts).exists() and args.script_weight != 0.0:
        script = _load_script_targets(args.scripts, args.catalog, features)
        script_heads = ScriptHeads(args.embedding_dim,
                                   {k: len(v) for k, v in script["labels"].items()},
                                   len(script["num_keys"]),
                                   feature_dim=script["SV"].shape[1]).to(device)
        # Warm-start the heads from flags2 too, not just the encoder: freshly-initialised heads
        # would spend the first thousands of steps producing large gradients that say nothing
        # about the text, which is the opposite of a regulariser.
        if args.init_from and Path(args.init_from).exists():
            ck0 = torch.load(args.init_from, map_location=device, weights_only=False)
            hs = ck0.get("heads_state_dict")
            if hs:
                # flags2 trained its heads with feature_dim=0 while we give them the structured
                # vector as a control, so trunk.0 is [512, 256] there and [512, 256+49] here.
                # Copy the shared embedding columns and leave the feature columns at ZERO: the
                # control starts inert and the head grows into it, the house zero-init pattern.
                # Dropping the tensor instead would throw away the one warm-started layer that
                # matters, and widening flags2's would silently mean "features scaled by noise".
                hs = dict(hs)
                w = hs.get("trunk.0.weight")
                cur = script_heads.trunk[0].weight
                if w is not None and w.shape != cur.shape and w.shape[0] == cur.shape[0] \
                        and w.shape[1] < cur.shape[1]:
                    padded = torch.zeros_like(cur)
                    padded[:, :w.shape[1]] = w.to(cur.device)
                    hs["trunk.0.weight"] = padded
                    print(f"  parse-head trunk widened {tuple(w.shape)} -> {tuple(cur.shape)}; "
                          f"the {cur.shape[1] - w.shape[1]} structured-control columns are "
                          f"zero-init", flush=True)
                missing = script_heads.load_state_dict(hs, strict=False)
                skipped = list(missing.missing_keys) + list(missing.unexpected_keys)
                print(f"  parse heads warm-started from {args.init_from.name}"
                      + (f" (skipped {len(skipped)}: {skipped[:4]})" if skipped else ""),
                      flush=True)
            else:
                print("  NOTE: init checkpoint carries no heads_state_dict; parse heads are fresh",
                      flush=True)

    opt = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": args.lr},
        {"params": rate_head.parameters(), "lr": args.head_lr},
        {"params": s_head.parameters(), "lr": args.head_lr},
        {"params": n_head.parameters(), "lr": args.head_lr},
    ] + ([{"params": script_heads.parameters(), "lr": args.head_lr}]
         if script_heads is not None else []), weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    pick_rng = random.Random(args.seed + 1)
    s_rng = random.Random(args.seed + 2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out_dir / "tokenizer.json")
    run = np.zeros(3)
    best = -1e9
    stale = 0          # evals since `best` last improved; drives --patience
    t0 = time.time()
    encoder.train(); rate_head.train(); s_head.train(); n_head.train()
    for step in range(1, args.max_steps + 1):
        # Gated like the numeric/parse terms. Unconditional, this was most of the whole step, so
        # `--contrastive-weight 0` used to buy a zero gradient at full price.
        c_loss = (contrastive_step(encoder, tokenizer, stream, args.batch_size, args.max_len,
                                   args.temperature, device)
                  if args.contrastive_weight != 0 else torch.zeros((), device=device))
        batch_picks = [pick_data[pick_rng.randrange(len(pick_data))] for _ in range(args.pick_batch)]
        r_loss = pickpass_step(encoder, tokenizer, rate_head, batch_picks, name_to_oracle,
                               args.max_len, device)
        s_batch = [tr_rows[s_rng.randrange(len(tr_rows))] for _ in range(args.strength_batch)]
        s_loss = strength_step(encoder, tokenizer, s_head, s_batch, args.max_len, device)
        n_loss = (numeric_step(encoder, tokenizer, n_head, [b[1] for b in s_batch],
                               args.max_len, device) if args.numeric_weight > 0
                  else torch.zeros((), device=device))
        p_loss = (_script_step(encoder, tokenizer, script_heads, script, args.script_batch,
                               args.max_len, device, p_rng)
                  if script_heads is not None else torch.zeros((), device=device))
        loss = (args.contrastive_weight * c_loss + args.rate_weight * r_loss
                + args.strength_weight * s_loss
                + args.prior_weight * s_head.prior_penalty()
                + args.numeric_weight * n_loss
                + args.script_weight * p_loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step(); sched.step()

        run += [c_loss.item(), r_loss.item(), s_loss.item()]
        if step % args.log_every == 0:
            print(f"step {step:5d}  contrastive={run[0]/args.log_every:.4f}  "
                  f"pickpass={run[1]/args.log_every:.4f}  strength={run[2]/args.log_every:.4f}  "
                  f"{args.log_every/(time.time()-t0):.1f} it/s", flush=True)
            run[:] = 0; t0 = time.time()
        if step % args.eval_every == 0 or step == args.max_steps:
            ev = strength_eval(encoder, tokenizer, s_head, va_rows, args.max_len, device)
            if s_head.learnable:
                b = s_head.beta.detach().cpu().numpy()
                print("    beta now: " + "  ".join(f"{a}={v:+.3f}" for a, v in zip(CAST_AXES, b)),
                      flush=True)
            msg = "  ".join(f"{t}: r={ev[t][0]:+.3f}/{ev[t][2]:+.3f} R2={ev[t][1]:+.3f}/{ev[t][3]:+.3f}"
                            for t in TARGETS if t in ev)
            # SELECT on the precision-weighted mean r; report both (unweighted first) so the
            # number stays comparable with runs that logged only the unweighted one.
            score = float(np.mean([ev[t][2] for t in TARGETS if t in ev]))
            plain = float(np.mean([ev[t][0] for t in TARGETS if t in ev]))
            print(f"  [held-out CARDS, unweighted/precision-weighted] {msg}   "
                  f"mean r={plain:+.3f}/{score:+.3f}", flush=True)
            # validation-gated checkpointing: keep the best held-out fit, not the last step
            if score > best:
                best = score
                stale = 0
                torch.save({"step": step, "encoder_state_dict": encoder.state_dict(),
                            "rate_head_state_dict": rate_head.state_dict(),
                            "numeric_head_state_dict": n_head.state_dict(),
                            "numeric_weight": args.numeric_weight,
                            "strength_head_state_dict": s_head.state_dict(),
                            "vocab": tokenizer.vocab, "embedding_dim": args.embedding_dim,
                            "numeric": tokenizer.numeric,
                            "beta": (None if beta is None else
                                     (s_head.beta.detach().cpu().numpy().tolist()
                                      if s_head.learnable else beta.tolist())),
                            "beta_prior": (None if beta is None else beta.tolist()),
                            "prior_weight": args.prior_weight,
                            # MUST be saved: an evaluator that rebuilds the head without this
                            # silently drops the delta weights and scores a DIFFERENT model
                            "slope_flex": args.slope_flex,
                            # as with slope_flex: an evaluator rebuilding the head without this
                            # gets a different input width and fails loudly, which is the point
                            "colour_identity": args.colour_identity,
                            "d_model": args.d_model, "n_layers": args.n_layers,
                            "max_len": args.max_len, "light": True, "targets": list(TARGETS),
                            "val_mean_r": score, "val_detail": ev,
                            "args": {k: str(v) for k, v in vars(args).items()}},
                           args.out_dir / "checkpoint-best.pt")
                print(f"    saved best (mean r={score:+.3f})", flush=True)
            else:
                # *** THE RUN SAVED BEST BUT NEVER STOPPED. ***
                # Held-out mean r plateaued early and sat flat for many evals; the rest of the step
                # budget was pure wall clock -- the checkpoint could not improve, and nothing said
                # so. Best-checkpointing protects the ARTIFACT; it does not protect the schedule.
                stale += 1
                if args.patience and stale >= args.patience:
                    print(f"  early stop: {stale} evals without improving on {best:+.3f}",
                          flush=True)
                    break
    print(f"done. best held-out mean r = {best:+.3f}", flush=True)


if __name__ == "__main__":
    main()
