"""v2 mulligan model: f(cardset, n_to_bottom, num_mulligans) -> P(win).

Replaced mtg_az/mulligan_net.py (deleted 2026-08-03), which was disabled for three separate reasons:
train/serve feature skew, a decision rule that is ~50% by construction, and modelling Vancouver rather than London mulligans.

What is different here:

* **Names only.** Hand + deck + on-play is all the information available at mulligan time, so there
  is no game-state tensor and the v1 feature skew cannot recur -- there is no zone_feat block to
  zero at inference.
* **`n_to_bottom` is an input.** It makes the two 17lands opening-hand eras one function
  (the export changed what the opening hand means): a pre-bottom row is f(7 cards, k, k), a post-bottom row
  is f(7-k cards, 0, k). At n_to_bottom=0 it degenerates to plain hand value.
* **A format encoder.** Attention pooling over the set's unweighted card pool, so hand quality is
  judged relative to what the format offers rather than on an absolute scale. Deliberately
  low-capacity and driven only by POOLED CARD FEATURES: there are only a few dozen formats in the
  corpus, so anything format-level is fit on that few, and a per-set learned embedding would transfer to a held-out
  set as pure noise.
* **The format and deck vectors are the attention QUERY over the hand,** not just head inputs.
  Concatenating them at the head would let the model shift the intercept but not re-rank cards
  within a hand, and "is this two-drop good enough to keep" is inherently a relative question.

Every forward pass requires `skill_bucket`. Strong players mulligan materially less, so it genuinely conditions the answer -- and additive conditioning modules are NOT identity at zero,
so omitting one silently runs the model outside its trained regime and returns plausible wrong
numbers. Hence a required argument, not a default.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttnPool(nn.Module):
    """Masked attention pooling with an optional external query.

    With `query_dim=0` the query is a learned parameter (self-attentive pooling). With a query, the
    caller supplies a per-row vector -- used to make hand pooling conditional on deck and format.
    """

    def __init__(self, dim: int, query_dim: int = 0):
        super().__init__()
        self.dim = dim
        if query_dim:
            self.to_query = nn.Linear(query_dim, dim)
            self.query = None
        else:
            self.to_query = None
            self.query = nn.Parameter(torch.randn(dim) * 0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                query: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, L, dim); mask: (B, L) bool, True = real card."""
        if self.to_query is not None:
            if query is None:
                raise ValueError("AttnPool built with query_dim but called without a query")
            q = self.to_query(query)                      # (B, dim)
        else:
            q = self.query.unsqueeze(0).expand(x.size(0), -1)

        scores = torch.einsum("bld,bd->bl", x, q) / (self.dim ** 0.5)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        # A row with no cards at all softmaxes to NaN; zero it rather than poisoning the batch.
        attn = torch.nan_to_num(attn, nan=0.0)
        return torch.einsum("bl,bld->bd", attn, x)


class MulliganNetV2(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        struct_dim: int = 49,
        card_dim: int = 192,
        deck_dim: int = 128,
        fmt_dim: int = 32,
        head_dim: int = 256,
        n_deck_scalars: int = 0,
        n_scalars: int = 6,
        n_query_scalars: int = 0,
    ):
        super().__init__()
        self.card_dim = card_dim
        self.fmt_dim = fmt_dim
        self.n_query_scalars = n_query_scalars

        self.card_proj = nn.Sequential(
            nn.Linear(embed_dim + struct_dim, card_dim),
            nn.GELU(),
            nn.Linear(card_dim, card_dim),
            nn.GELU(),
        )

        # Format: pooled card features -> a deliberately narrow vector. fmt_dim is small because
        # this module is fit on 32 formats, not 21M rows.
        self.fmt_pool = AttnPool(card_dim)
        self.fmt_proj = nn.Sequential(nn.Linear(card_dim, fmt_dim), nn.GELU())

        self.deck_pool = AttnPool(card_dim)
        self.deck_proj = nn.Sequential(
            nn.Linear(card_dim + n_deck_scalars + fmt_dim, deck_dim), nn.GELU()
        )

        # The hand is pooled under a query built from deck + format (+ any query scalars), so a card
        # is scored relative to the deck it came from and the format it is competing in.
        #
        # Skill belongs in the QUERY, not only in the head. Fed to the head alone it is learned as an
        # (almost exactly) additive level shift on P(win) -- which cancels identically out of the
        # decision, since keep(h,k) and V(k) both move by it, so the mulligan rate came back FLAT
        # across skill while humans' rate falls. In the query it changes the pooling WEIGHTS over hand
        # cards, so its effect is hand-specific and survives the comparison.
        self.hand_pool = AttnPool(card_dim, query_dim=deck_dim + fmt_dim + n_query_scalars)

        self.head = nn.Sequential(
            nn.Linear(card_dim + deck_dim + fmt_dim + n_scalars, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, head_dim // 2),
            nn.GELU(),
            nn.Linear(head_dim // 2, 1),
        )

    def encode_format(self, pool_feats: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
        """pool_feats: (S, P, embed+struct) for S sets -> (S, fmt_dim).

        Computed per SET, not per row: the pool is fixed for a format, so a batch touching 32 sets
        pays for 32 pools rather than for every row.
        """
        return self.fmt_proj(self.fmt_pool(self.card_proj(pool_feats), pool_mask))

    def forward(
        self,
        hand_feats: torch.Tensor,      # (B, 7, embed+struct)
        hand_mask: torch.Tensor,       # (B, 7) bool
        deck_feats: torch.Tensor,      # (B, D, embed+struct)
        deck_mask: torch.Tensor,       # (B, D) bool
        fmt_vec: torch.Tensor,         # (B, fmt_dim) -- gather encode_format() by row's set_id
        scalars: torch.Tensor,         # (B, n_scalars)
        deck_scalars: torch.Tensor | None = None,
        query_scalars: torch.Tensor | None = None,   # (B, n_query_scalars), e.g. skill
    ) -> torch.Tensor:
        if fmt_vec is None or scalars is None:
            raise ValueError("fmt_vec and scalars are required on every forward pass")
        if self.n_query_scalars and query_scalars is None:
            raise ValueError(
                f"this net was built with n_query_scalars={self.n_query_scalars} and needs them on "
                f"every forward pass; omitting a conditioning input runs the model outside its "
                f"trained regime and returns plausible wrong numbers"
            )

        deck_cards = self.card_proj(deck_feats)
        deck_pooled = self.deck_pool(deck_cards, deck_mask)
        deck_in = [deck_pooled, fmt_vec]
        if deck_scalars is not None:
            deck_in.insert(1, deck_scalars)
        deck_vec = self.deck_proj(torch.cat(deck_in, dim=1))

        query = torch.cat([deck_vec, fmt_vec], dim=1)
        if self.n_query_scalars:
            query = torch.cat([query, query_scalars], dim=1)
        hand_vec = self.hand_pool(self.card_proj(hand_feats), hand_mask, query=query)

        x = torch.cat([hand_vec, deck_vec, fmt_vec, scalars], dim=1)
        return self.head(x).squeeze(-1)


class MulliganNetOpp(MulliganNetV2):
    """The mulligan head with a KNOWN OPPONENT (games 2 and 3): the hand's and the deck's cards cross-attend to the
    opponent's estimated list before they are pooled.

    The opponent arrives as tokens: each card of the estimated 60 through the same card_proj, plus a learned offset
    when it was revealed in the match, and its expected copies as an additive log-weight on the attention -- a
    4-of weighs four times a 1-of. Each cross-attention is a residual whose output layer starts at zero, so a fresh
    MulliganNetOpp IS its MulliganNetV2 (load the head-1 weights with strict=False): what training adds is what
    knowing the opponent is worth, never a re-fit of the rest.
    """

    def __init__(self, *args, opp_heads: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        d = self.card_dim
        self.opp_rev = nn.Linear(1, d)
        self.hand_x = nn.MultiheadAttention(d, opp_heads, batch_first=True)
        self.deck_x = nn.MultiheadAttention(d, opp_heads, batch_first=True)
        self.hand_out = nn.Linear(d, d)
        self.deck_out = nn.Linear(d, d)
        for lin in (self.hand_out, self.deck_out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.opp_heads = opp_heads

    def _cross(self, attn, out, x: torch.Tensor, opp: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """x (B, L, d) attends to opp (B, K, d) under the per-key log-weight bias (B, K)."""
        b, l, _ = x.shape
        m = bias.unsqueeze(1).expand(b, l, -1).repeat_interleave(self.opp_heads, dim=0)
        ctx, _ = attn(x, opp, opp, attn_mask=m, need_weights=False)
        return x + out(ctx)

    def forward(self, hand_feats, hand_mask, deck_feats, deck_mask, fmt_vec, scalars, deck_scalars=None,
                query_scalars=None, opp_feats=None, opp_w=None, opp_rev=None):
        if opp_feats is None or opp_w is None or opp_rev is None:
            raise ValueError("MulliganNetOpp needs the opponent's estimated list (opp_feats, opp_w, opp_rev) on every "
                             "forward pass; without it the head runs outside its trained regime")
        if self.n_query_scalars and query_scalars is None:
            raise ValueError("this net needs its query scalars on every forward pass")
        opp = self.card_proj(opp_feats) + self.opp_rev(opp_rev.unsqueeze(-1))
        # log expected copies as the attention bias; an empty slot (weight 0) is masked out
        bias = torch.where(opp_w > 0, torch.log(opp_w.clamp(min=1e-6)), torch.full_like(opp_w, -1e4))
        deck_cards = self._cross(self.deck_x, self.deck_out, self.card_proj(deck_feats), opp, bias)
        deck_pooled = self.deck_pool(deck_cards, deck_mask)
        deck_in = [deck_pooled, fmt_vec]
        if deck_scalars is not None:
            deck_in.insert(1, deck_scalars)
        deck_vec = self.deck_proj(torch.cat(deck_in, dim=1))
        query = torch.cat([deck_vec, fmt_vec], dim=1)
        if self.n_query_scalars:
            query = torch.cat([query, query_scalars], dim=1)
        hand_cards = self._cross(self.hand_x, self.hand_out, self.card_proj(hand_feats), opp, bias)
        hand_vec = self.hand_pool(hand_cards, hand_mask, query=query)
        x = torch.cat([hand_vec, deck_vec, fmt_vec, scalars], dim=1)
        return self.head(x).squeeze(-1)
