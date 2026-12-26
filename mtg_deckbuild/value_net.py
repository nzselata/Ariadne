"""A card's value from what the card is, and optionally from the deck it is in: the net behind the value model's prior.

    ValueNet(kind="card")  v(card)        = head(phi(card features), colour structure)
    ValueNet(kind="deck")  v(card | deck) = head(deck, card token, deck * card token, phi(card), copies, structure)
    ValueNet(kind="linear") v(card)       = a linear map of the card features (the ridge, trained the same way)
    ValueNet(kind="free")   v(card)       = a free scalar per card (no features: what the per-card model can learn)

*** THE SCRIPT BLOCK CAN BE BOTTLENECKED *** (bottleneck=k, d_script = the leading script columns of S): the script
columns pass through one linear map to k dimensions before anything else reads them, while the structured columns (cost,
colours, types, power, toughness) enter whole. With thousands of sparse script columns and fewer played cards, the
script block alone is close to a unique fingerprint per card, so an unconstrained net fits the evidence as a per-card
lookup and never learns what makes a card good; k shared dimensions cannot name each card.

The deck form is tools/contextual_wwd's q_net "sum" arm: each card a token phi(features) plus a term of its copies, the
deck the copies-weighted sum of its tokens over the fixed 60 plus a linear map of its copies-weighted raw feature
totals, the head over (deck, card, deck * card, phi(card), copies). Copies-weighted on purpose: a deck's totals
(artifacts, devotion, cheap spells) are what critical mass is made of, and an average normalises them away.

*** EVERY (DECK, CARD) POINT OF A BATCH IN ONE PASS. *** forward takes the batch's scored points as index tensors --
deck, card, and the card's copies in that deck -- and computes every card's token once and every deck's embedding once
(the dense copies matrix times the token matrix), then reads each point. A per-deck loop issues the step as thousands of
small GPU operations; this is a few large ones, and compiles (mtg_az.train_speed).
*** EVERY PER-POINT READ IS F.embedding, NEVER x[idx]. *** An indexing backward scatter-adds every point onto a few
thousand rows with colliding atomics; F.embedding's backward sorts the ids first (mtg_az.network.CardSlots, same rule).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DECK = 60.0
KINDS = ("linear", "free", "card", "deck")


class ValueNet(nn.Module):
    def __init__(self, kind: str, d_in: int, n_cards: int, n_struct: int = 5, h: int = 128, d_script: int = 0,
                 bottleneck: int = 0):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind {kind} not in {KINDS}")
        self.kind = kind
        self.d_script = d_script if bottleneck > 0 and kind in ("card", "deck") else 0
        if self.d_script:
            self.proj = nn.Linear(self.d_script, bottleneck, bias=False)
            d_in = bottleneck + d_in - self.d_script
        if kind == "linear":
            self.lin = nn.Linear(d_in, 1)
            return
        if kind == "free":
            self.free = nn.Parameter(torch.zeros(n_cards, 1))
            return
        self.phi = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h))
        if kind == "card":
            self.head = nn.Sequential(nn.Linear(h + n_struct, h), nn.GELU(), nn.Linear(h, 1))
            return
        self.raw = nn.Linear(d_in, h)
        self.cnt = nn.Linear(3, h)
        self.head = nn.Sequential(nn.Linear(4 * h + 1 + n_struct, h), nn.GELU(), nn.Linear(h, 1))

    def enc(self, S: torch.Tensor) -> torch.Tensor:
        """The card features as the net reads them: the script block through the bottleneck, when there is one."""
        if not self.d_script:
            return S
        return torch.cat([self.proj(S[:, :self.d_script]), S[:, self.d_script:]], 1)

    def card_values(self, S: torch.Tensor, struct_row: torch.Tensor, pc: torch.Tensor) -> torch.Tensor:
        """The card form's values for cards pc under one colour structure (1, n_struct): no deck needed."""
        if self.kind != "card":
            raise ValueError("card_values is the card form's")
        ct = F.embedding(pc, self.phi(self.enc(S)))
        return self.head(torch.cat([ct, struct_row.expand(len(pc), -1)], 1)).squeeze(1)

    @staticmethod
    def _copies(q: torch.Tensor) -> torch.Tensor:
        return torch.stack([q / 4, (q > 1).to(q.dtype), (q >= 4).to(q.dtype)], -1)

    def forward(self, S: torch.Tensor, C: torch.Tensor, struct: torch.Tensor, pd: torch.Tensor, pc: torch.Tensor,
                pq: torch.Tensor) -> torch.Tensor:
        """One value per point: S (cards, d_in) the card features, C (decks, cards) each deck's copies, struct (decks,
        n_struct) each deck's colour structure, pd / pc (points,) each point's deck and card, pq (points,) the card's
        copies in that deck."""
        if self.kind == "linear":
            return F.embedding(pc, self.lin(S)).squeeze(1)
        if self.kind == "free":
            return F.embedding(pc, self.free).squeeze(1)
        S = self.enc(S)
        tok = self.phi(S)                                           # (cards, h)
        ct = F.embedding(pc, tok)
        st = F.embedding(pd, struct)
        if self.kind == "card":
            return self.head(torch.cat([ct, st], 1)).squeeze(1)
        # deck embedding: sum over its cards of copies * (token + cnt(copies)), over the fixed 60, plus raw totals
        q_cnt = (C.unsqueeze(-1) * self._copies(C)).sum(1)          # (decks, 3): sum_c q_c * f(q_c)
        deck = (C @ tok + q_cnt @ self.cnt.weight.T + C.sum(1, keepdim=True) * self.cnt.bias) / DECK \
            + self.raw(C @ S / DECK)                                # (decks, h)
        card = ct + self.cnt(self._copies(pq))
        dk = F.embedding(pd, deck)
        x = torch.cat([dk, card, dk * card, ct, (pq / 4).unsqueeze(1), st], 1)
        return self.head(x).squeeze(1)
