"""CardTextEncoder: DistilBERT + mean-pooling + a small projection head, L2-normalized so cosine
similarity is a dot product. Trained with deck_labeled_loss (supervised contrastive: every card
in the same sampled decklist is a mutual positive -- weaker signal than a fixed anchor/positive
pair, but usable straight from raw decklists with no hand-labeled pairs). info_nce_loss is an
alternative (anchor/positive pair) contrastive loss kept here but NOT currently called anywhere
(train.py only uses deck_labeled_loss) -- unclear if intentionally kept as a documented
alternative or leftover from an earlier approach."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class CardTextEncoder(nn.Module):
    """Maps card text to a unit-norm embedding vector."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        embedding_dim: int = 256,
        *,
        from_scratch: bool = False,
        max_length: int = 256,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if from_scratch:
            config = AutoModel.from_pretrained(model_name).config
            self.backbone = AutoModel.from_config(config)
        else:
            self.backbone = AutoModel.from_pretrained(model_name)

        hidden_size = self.backbone.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, embedding_dim),
        )

    def mean_pool(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(token_embeddings)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pool(outputs.last_hidden_state, attention_mask)
        projected = self.projection(pooled)
        return F.normalize(projected, p=2, dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.encode(input_ids, attention_mask)


class RateHead(nn.Module):
    """Predicts a card's win 'rate' (average win% of decks it appears in) from its text embedding
    CONCATENATED WITH its structured feature vector (cmc/pips/P-T/types/...). Feeding the features
    here is deliberate: they absorb stat-driven quality (a 5/5-for-3 is good because of its body),
    so the gradient into the text embedding isolates the RESIDUAL -- ability-driven quality, the
    part features can't explain -- which is exactly what we want the text embedding to specialize
    in. Without the features the head is blind to stats and, worse, every vanilla creature (shared
    '[vanilla]' text) would be forced to the same rate.

    Kept SEPARATE from CardTextEncoder so the encoder's state_dict/loading stays byte-compatible
    with embed.load_encoder -- this head is a training-time auxiliary, never needed to produce
    embeddings. Masked to cards with a real win-rate label (limited self-play decks)."""

    def __init__(self, embedding_dim: int = 256, feature_dim: int = 0, hidden: int = 128) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Linear(embedding_dim + feature_dim, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def score(self, embeddings: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        """Raw (pre-sigmoid) quality logit. Used for the pick-vs-pass listwise ranking loss, where
        squashing through sigmoid would compress the range and blunt the softmax over a pack."""
        if features is None:
            x = embeddings
        else:
            x = torch.cat([embeddings, features.to(embeddings.dtype)], dim=-1)
        return self.net(x).squeeze(-1)  # (N,)

    def forward(self, embeddings: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        return torch.sigmoid(self.score(embeddings, features))  # (N,) in (0,1)


def rate_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked MSE of predicted per-card rate against the containing deck's win rate."""
    if mask.sum() == 0:
        return torch.zeros((), device=pred.device)
    return F.mse_loss(pred[mask], target[mask])


def deck_labeled_loss(
    embeddings: torch.Tensor,
    deck_ids: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Supervised contrastive loss: every card in the same deck is a mutual positive.

    embeddings are (N, dim), L2-normalized. deck_ids are (N,) with one id per deck
    in the batch (e.g. four cards from deck 3 all carry deck_id=3).
    """
    sim = embeddings @ embeddings.T
    sim = sim / temperature

    deck_ids = deck_ids.view(-1, 1)
    positive_mask = (deck_ids == deck_ids.T).float()
    positive_mask.fill_diagonal_(0.0)

    n = embeddings.size(0)
    logits_mask = torch.ones(n, n, device=embeddings.device) - torch.eye(n, device=embeddings.device)
    log_denom = torch.log((torch.exp(sim) * logits_mask).sum(dim=1, keepdim=True).clamp(min=1e-9))
    log_prob = sim - log_denom

    positive_count = positive_mask.sum(dim=1)
    per_card = -(log_prob * positive_mask).sum(dim=1) / positive_count.clamp(min=1)
    return per_card[positive_count > 0].mean()


# STATUS (documentation audit, 2026-07-20): zero callers anywhere in the repo -- train.py only
# uses deck_labeled_loss above. Unclear if this is an intentionally-kept alternative loss (for a
# fixed anchor/positive pair, if that data shape ever becomes available) or a leftover from an
# earlier approach. Unconfirmed with the user.
def info_nce_loss(
    anchor_embeddings: torch.Tensor,
    positive_embeddings: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Symmetric InfoNCE loss for in-batch negatives.

    anchor_embeddings and positive_embeddings are (batch, dim), L2-normalized.
    """
    logits = anchor_embeddings @ positive_embeddings.T
    logits = logits / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.T, labels)
    return (loss_a + loss_b) / 2
