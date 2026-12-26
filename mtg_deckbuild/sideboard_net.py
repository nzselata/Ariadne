"""The constructed sideboarder: what is each of our non-land cards worth, per copy, against THIS opponent's list?

A set transformer over two sets of card tokens (docs/design_sideboard_2026-10-14.md):
  OURS   -- each distinct non-land card of our 75: its card vector, copies in the main, copies in the sideboard;
  THEIRS -- each card of the opponent's estimated 60: its card vector, expected copies, revealed-in-the-match flag;
plus the context (on the play, game number). Their tokens get one self-attention block; ours alternate self-attention
(synergy, redundancy) with cross-attention to theirs (what this card does against that list). Their expected copies
enter the cross-attention as an additive log-weight, so a 4-of weighs four times a 1-of. Pre-LayerNorm blocks.

The output is each of our cards' value for its NEXT copy (win probability per copy) given the deck placed so far.
*** THE BOARD IS A POLICY OVER 60s, NOT A SET OF SWAPS. *** The lands are pre-slotted; the spell slots are filled one
copy at a time, and before each step the net is run again with every card's placed copies and copies still available
as an input of its token (placed_in), so the value of a third Drown depends on the two already placed and on the rest of
the deck through self-attention. placed_in is zero-initialised: the warm start (a regression onto the matchup
win-when-drawn prior, which knows nothing of the deck so far) is the policy's start, and games teach the interactions.

Two heads on the one encoder. VALUE (out): the next copy's value against this opponent, from the matchup wwd prior.
POLICY (pol): the main-deck prior -- which copy a builder adds next, learned by rebuilding the format's real main 60s
from their 75s shown as a POOL (copies only, never which are main: shown the split, it would copy it and be certain),
against the format's average deck in game-1 context. The board's step logits are log pi_main(next) + v(next) / T.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Block(nn.Module):
    """Pre-LN attention (self or cross) + feed-forward, both residual."""

    def __init__(self, d: int, heads: int, ff: int = 4):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        self.heads = heads

    def forward(self, x: torch.Tensor, kv: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """x (B, L, d) attends to kv (B, K, d) under an additive per-key bias (B, K) (-1e4 masks a key)."""
        b, l, _ = x.shape
        m = bias.unsqueeze(1).expand(b, l, -1).repeat_interleave(self.heads, dim=0)
        q = self.ln_q(x)
        k = self.ln_kv(kv) if kv is not x else q
        a, _ = self.attn(q, k, k, attn_mask=m, need_weights=False)
        x = x + a
        return x + self.ff(self.ln_ff(x))


class SideboardNet(nn.Module):
    def __init__(self, feat_dim: int, d: int = 128, heads: int = 4, our_blocks: int = 2):
        super().__init__()
        self.cfg = dict(feat_dim=feat_dim, d=d, heads=heads, our_blocks=our_blocks)
        self.card_proj = nn.Sequential(nn.Linear(feat_dim, d), nn.GELU(), nn.Linear(d, d))
        self.ours_in = nn.Linear(4, d)          # main copies / 4, side copies / 4, in the main at all, sideboard-only
        self.theirs_in = nn.Linear(2, d)        # expected copies / 4, revealed in the match
        self.ctx_in = nn.Linear(2, d)           # on the play, game number - 2
        self.placed_in = nn.Linear(2, d)        # copies placed so far / 4, copies still available / 4
        nn.init.zeros_(self.placed_in.weight)
        nn.init.zeros_(self.placed_in.bias)
        self.theirs_self = Block(d, heads)
        self.ours_self = nn.ModuleList([Block(d, heads) for _ in range(our_blocks)])
        self.ours_cross = nn.ModuleList([Block(d, heads) for _ in range(our_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.pol = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        # every card starts at zero value per copy: without evidence a card keeps its main-deck count
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        # the matchup's baseline win logit (our list against this estimate, before any copy changes): fitted with the
        # per-card values when they are learned from game results (tools/train_sideboarder.py), not used by the board
        self.base = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, our_feat, our_counts, our_mask, their_feat, their_w, their_rev, ctx, with_base: bool = False,
                placed=None, head: str = "value"):
        """our_feat (B, L, F), our_counts (B, L, 4), our_mask (B, L) bool; their_feat (B, K, F), their_w (B, K)
        expected copies (0 = empty slot), their_rev (B, K); ctx (B, 2); placed (B, L, 2) or None (nothing placed yet,
        the warm start's input). Returns (B, L) value of each card's next copy, or with head="policy" the main-deck
        prior's logit of each card being the next copy."""
        ours = self.card_proj(our_feat) + self.ours_in(our_counts) + self.ctx_in(ctx).unsqueeze(1)
        if placed is not None:
            ours = ours + self.placed_in(placed)
        theirs = self.card_proj(their_feat) + self.theirs_in(torch.stack([their_w / 4.0, their_rev], dim=-1))
        tb = torch.where(their_w > 0, torch.log(their_w.clamp(min=1e-6)), torch.full_like(their_w, -1e4))
        ob = torch.where(our_mask, torch.zeros_like(our_mask, dtype=ours.dtype),
                         torch.full_like(our_mask, -1e4, dtype=ours.dtype))
        theirs = self.theirs_self(theirs, theirs, tb)
        for s, c in zip(self.ours_self, self.ours_cross):
            ours = s(ours, ours, ob)
            ours = c(ours, theirs, tb)
        if head == "policy":
            return self.pol(ours).squeeze(-1)
        m = self.out(ours).squeeze(-1)
        if not with_base:
            return m
        w = our_mask.float().unsqueeze(-1)
        pooled = (ours * w).sum(1) / w.sum(1).clamp(min=1.0)
        return m, self.base(pooled).squeeze(-1)
