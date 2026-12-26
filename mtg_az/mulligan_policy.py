"""London-correct keep/mulligan decision rule on top of MulliganNetV2.

This is where two of the three v1 bugs die.

v1 compared P(win | hand) against the deck's own MEAN hand value. Its 7-vs-6 gap was tiny next to
the spread of hand quality, so the threshold sat mid-distribution and the rule reduced to "mulligan
any below-average hand" -- ~50% by construction, and fixing the feature skew barely moved it.
v1 also modelled Vancouver: under London you redraw a fresh SEVEN and bottom k, so hand_size
stays 7 and a hand-size-indexed threshold cannot represent the decision at all.

The fix is to price the mulligan DIRECTLY rather than infer it from the net's own hand-size gap:

    V(k)      = E_fresh7 [ max( keep(h, k+1), V(k+1) ) ]        value of mulliganing at k
    V(kmax)   = E_fresh7 [ keep(h, kmax) ]                      floor: no throwbacks left
    keep(h,k) = f(h, n_to_bottom=k, num_mulligans=k)            value of keeping this seven at k

    decision  = keep iff keep(h, k) >= V(k)

`keep(h, k)` is exactly the pre-bottom form the 17lands data supplies directly, so no assumption
about the bottoming policy enters the keep decision -- it marginalises over the human bottoming
policy, which is what you actually get if you keep.

Bottoming is a separate, free consequence: `best_bottom` brute-forces the argmax of f(subset, 0, k)
over all C(7,k) subsets (7 at k=1, 21 at k=2, 35 at k=3). No learned module.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

MAX_MULLIGANS = 4  # keeping 3 is never right in practice; the recursion needs a floor


class MulliganPolicy:
    """Wraps a trained net + one deck's card ids into keep/mulligan and bottoming decisions.

    Per-deck values are cached: the same deck recurs across many games, and V(k) is a property of
    the deck (plus skill and on-play), not of the hand in front of you.
    """

    def __init__(self, net, card_feats: torch.Tensor, pad_id: int, is_land: torch.Tensor,
                 cmc: torch.Tensor, fmt_vec: torch.Tensor, device, max_deck: int = 48,
                 struct_off: int = 256):
        self.net = net
        self.card_feats = card_feats
        self.pad_id = pad_id
        # A feature row is [embed ++ struct]; struct slot s is at struct_off + s. Reading it at s
        # alone silently returns an embedding dimension -- a plausible float that raises nothing.
        self.struct_off = struct_off
        self.is_land = is_land
        self.cmc = cmc
        self.fmt_vec = fmt_vec          # (fmt_dim,) for this deck's set
        self.device = device
        self.max_deck = max_deck
        self._v_cache: dict[tuple, np.ndarray] = {}

    # ---- scoring -------------------------------------------------------------------------

    @torch.no_grad()
    def score(self, hands: np.ndarray, deck_ids: np.ndarray, n_to_bottom: int,
              num_mulligans: int, on_play: float, skill: float, is_bo3: float) -> np.ndarray:
        """hands: (B, L) global card ids, -1 padded. Returns (B,) logits.

        `deck_ids` is either (D,) -- one deck shared by every hand, the common case -- or (B, D) for
        per-row decks, which the held-out scoring pass needs since every row has its own deck.

        `on_play` and `skill` likewise accept a scalar or a (B,) array.

        `skill` is required, not optional. Strong players mulligan materially less and the model is
        trained with skill as an input, so omitting it runs the net outside its trained regime and
        returns plausible wrong numbers.
        """
        if skill is None or is_bo3 is None:
            raise ValueError("skill and is_bo3 are required conditioning inputs -- neither gets a "
                             "default, because a default is how a conditioning input goes missing")
        b = len(hands)
        h = torch.from_numpy(hands).to(self.device).long()
        h = torch.where(h >= 0, h, torch.full_like(h, self.pad_id))
        hand_mask = h != self.pad_id

        d = torch.from_numpy(np.ascontiguousarray(deck_ids)).to(self.device).long()
        if d.dim() == 1:
            d = d[:self.max_deck].unsqueeze(0).expand(b, -1)
        else:
            d = d[:, :self.max_deck]
        d = torch.where(d >= 0, d, torch.full_like(d, self.pad_id))
        deck_mask = d != self.pad_id

        hand_feats = self.card_feats[h]
        deck_feats = self.card_feats[d]
        safe_h = h.clamp(max=self.pad_id - 1)
        safe_d = d.clamp(max=self.pad_id - 1)

        hand_lands = (self.is_land[safe_h] * hand_mask).sum(1)
        deck_lands = (self.is_land[safe_d] * deck_mask).sum(1)
        deck_cmc = (self.cmc[safe_d] * deck_mask).sum(1) / deck_mask.sum(1).clamp(min=1)

        def col(v):
            if np.isscalar(v):
                return torch.full((b,), float(v), device=self.device)
            return torch.as_tensor(np.asarray(v, dtype=np.float32)).to(self.device)

        scalars = torch.stack([
            hand_mask.sum(1).float() / 7.0,
            hand_lands / 7.0,
            col(n_to_bottom) / 3.0,
            col(num_mulligans) / 3.0,
            col(on_play),
            col(skill),
            col(is_bo3),
        ], dim=1)
        deck_scalars = torch.stack([
            deck_mask.sum(1).float() / 40.0,
            deck_lands / 17.0,
            deck_cmc,
            *[(deck_feats[:, :, self.struct_off + 2 + c] * deck_mask).sum(1) / 40.0
              for c in range(5)],
        ], dim=1)

        fmt = self.fmt_vec.unsqueeze(0).expand(b, -1)
        # Skill is a query scalar as well as a head scalar -- see MulliganNetV2's hand_pool comment.
        query_scalars = col(skill).unsqueeze(1) if self.net.n_query_scalars else None
        return self.net(hand_feats, hand_mask, deck_feats, deck_mask, fmt,
                        scalars, deck_scalars, query_scalars).cpu().numpy()

    # ---- the rule ------------------------------------------------------------------------

    def mulligan_values(self, deck_ids: np.ndarray, on_play: float, skill: float, is_bo3: float,
                        samples: int = 300, seed: int = 0) -> np.ndarray:
        """V(k) for k = 0..MAX_MULLIGANS, by backward recursion over Monte-Carlo fresh sevens."""
        key = (deck_ids.tobytes(), round(on_play, 3), round(skill, 4), float(is_bo3), samples, seed)
        hit = self._v_cache.get(key)
        if hit is not None:
            return hit

        rng = np.random.default_rng(seed)
        cards = deck_ids[deck_ids >= 0]
        draws = np.stack([rng.choice(cards, size=7, replace=False) for _ in range(samples)])

        v = np.zeros(MAX_MULLIGANS + 1, dtype=np.float64)
        # Floor: at the last allowed mulligan there is no throwback left, so you keep whatever comes.
        v[MAX_MULLIGANS] = self.score(draws, deck_ids, MAX_MULLIGANS, MAX_MULLIGANS,
                                      on_play, skill, is_bo3).mean()
        for k in range(MAX_MULLIGANS - 1, -1, -1):
            keep_next = self.score(draws, deck_ids, k + 1, k + 1, on_play, skill, is_bo3)
            v[k] = np.maximum(keep_next, v[k + 1]).mean()

        self._v_cache[key] = v
        return v

    def should_mulligan(self, hand: np.ndarray, deck_ids: np.ndarray, num_mulligans: int,
                        on_play: float, skill: float, is_bo3: float, samples: int = 300,
                        seed: int = 0) -> tuple[bool, float, float]:
        """-> (mulligan?, keep_value, mulligan_value), all in logits."""
        if num_mulligans >= MAX_MULLIGANS:
            return False, float("nan"), float("nan")
        v = self.mulligan_values(deck_ids, on_play, skill, is_bo3, samples, seed)
        keep = float(self.score(hand[None, :], deck_ids, num_mulligans, num_mulligans,
                                on_play, skill, is_bo3)[0])
        return keep < v[num_mulligans], keep, float(v[num_mulligans])

    def best_bottom(self, hand: np.ndarray, deck_ids: np.ndarray, k: int,
                    on_play: float, skill: float, is_bo3: float) -> tuple[np.ndarray, float]:
        """Which k cards to bottom: exhaustive argmax of f(subset, 0, k). -> (kept_ids, logit)."""
        cards = hand[hand >= 0]
        if k <= 0:
            return cards, float(self.score(cards[None, :], deck_ids, 0, 0, on_play, skill, is_bo3)[0])
        keeps = [np.array(c) for c in combinations(range(len(cards)), len(cards) - k)]
        subsets = np.stack([cards[idx] for idx in keeps])
        scores = self.score(subsets, deck_ids, 0, k, on_play, skill, is_bo3)
        best = int(np.argmax(scores))
        return subsets[best], float(scores[best])
