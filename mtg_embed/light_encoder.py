"""A small, from-scratch text encoder for Magic card oracle text -- a deliberate replacement for
the heavy DistilBERT setup.

Rationale: card oracle text is a terse, closed, templated language (a few thousand distinct tokens,
sequences well under ~64 tokens, with mana symbols like {G}/{T} as first-class units that
DistilBERT's English tokenizer actually fragments). DistilBERT (66M params) is both overkill and,
crucially, too heavy to keep in the training loop -- which is why the rate signal had to be trained
against a FROZEN encoder before. A ~1-3M-param model here is enough for this language AND light
enough to train END-TO-END with the pick-vs-pass rate loss + contrastive co-play, so the rate
gradient can flow all the way back into the text embedding (the whole point of the redesign).

MtgTokenizer: whitespace/symbol tokenizer with {..} mana symbols kept whole; vocab built from the
card corpus. LightCardEncoder: token+positional embeddings -> a couple of transformer layers ->
attention pooling (learned query) -> projection to the embedding dim.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# {mana/symbols} kept whole; then words, numbers, and single punctuation.
_TOKEN_RE = re.compile(r"\{[^}]+\}|[a-z]+|\d+|[^\w\s]")

# Magic spells small numbers as words in rules text ("draw three cards") but uses digits for damage
# ("deals 3 damage"), so the SAME quantity arrives as two unrelated tokens. Folding words to digits
# unifies them: it takes "3" from 3200 to 4681 occurrences and rescues "eleven" (2 uses) from UNK.
_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_GENERIC_MANA = re.compile(r"^\{(\d+)\}$")


def _token_value(tok: str) -> float:
    """Numeric magnitude carried by a token; 0 for everything non-numeric.

    Generic mana `{N}` counts too -- the regex keeps mana symbols whole, so `{2}` and `{3}` are as
    unordered as bare digits were, and ability costs are exactly where a wrong magnitude hurts.
    """
    if tok.isdigit():
        return float(tok)
    m = _GENERIC_MANA.match(tok)
    return float(m.group(1)) if m else 0.0


class MtgTokenizer:
    # VANILLA = shared token for cards with no oracle text; NUM = shared token for ALL bare numbers
    PAD, UNK, VANILLA, NUM = 0, 1, 2, 3

    def __init__(self, vocab: dict[str, int], numeric: bool = False) -> None:
        """`numeric` turns on quantity-aware tokenization. It defaults OFF so that loading an
        existing checkpoint reproduces the old ids exactly -- a silent tokenization change under an
        old vocab would misalign every id.

        *** DO NOT CALL THIS AS ``MtgTokenizer(ck["vocab"])``. Use `from_checkpoint`. ***
        That form silently takes numeric=False regardless of how the checkpoint was trained, and a
        checkpoint trained with numeric=True tokenizes most catalog cards DIFFERENTLY, so the
        mismatch feeds the encoder inputs it never saw in training and returns embeddings that are
        wrong without being obviously wrong. Most call sites once had this bug.
        """
        self.vocab = vocab
        self.numeric = numeric
        self.vocab_size = max((max(vocab.values()) + 1) if vocab else 0, 4)
        self._cache: dict[tuple[str, int], tuple[list, list]] = {}   # see _ids_vals

    def __getstate__(self):
        # Never ship the memo across a process boundary: it is pure derived state, it dwarfs the
        # vocab, and pickling it would make every DataLoader worker pay to copy it.
        return {**self.__dict__, "_cache": {}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = {}

    @classmethod
    def from_checkpoint(cls, ck: dict) -> "MtgTokenizer":
        """The tokenizer this checkpoint was TRAINED with -- vocab and `numeric` together.

        `numeric` is part of the checkpoint's identity, not a caller preference. Reading both from
        one place is what makes it impossible to reconstruct half of it.
        """
        return cls(ck["vocab"], numeric=bool(ck.get("numeric", False)))

    def _split(self, text: str) -> list[str]:
        toks = _TOKEN_RE.findall(text.lower())
        if self.numeric:
            toks = [_NUM_WORDS.get(t, t) for t in toks]
        return toks

    @classmethod
    def build(cls, texts, min_freq: int = 3, max_vocab: int = 8000,
              numeric: bool = False) -> "MtgTokenizer":
        probe = cls({}, numeric=numeric)
        c: Counter = Counter()
        for t in texts:
            c.update(probe._split(t))
        toks = [tok for tok, n in c.most_common(max_vocab) if n >= min_freq]
        if numeric:
            # bare numbers all collapse to the shared NUM id, so they must not also occupy vocab
            # slots -- keeping per-value ids would let the model memorise each magnitude separately
            # and ignore the continuous channel, which is the whole point of the change
            toks = [t for t in toks if not t.isdigit()]
        vocab = {tok: i + 4 for i, tok in enumerate(toks)}  # ids 0..3 reserved
        return cls(vocab, numeric=numeric)

    def _ids_vals(self, text: str, max_len: int):
        # MEMOISED, because unmemoised it is a large share of a training step. The texts come from a
        # FIXED catalog of oracle strings, so a long run re-splits every one of them thousands of
        # times while the GPU sits mostly idle. The function is
        # pure in (vocab, numeric, text, max_len), so the cache returns bit-identical ids and
        # cannot change what is trained -- which is the point, arms have to stay comparable.
        # Bounded by the number of distinct texts, and the lists are returned by reference, so
        # callers must not mutate them (batch() only reads).
        key = (text, max_len)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = self._ids_vals_uncached(text, max_len)
        self._cache[key] = out
        return out

    def _ids_vals_uncached(self, text: str, max_len: int):
        if not text or not text.strip():
            return [self.VANILLA], [0.0]
        toks = self._split(text)[:max_len]
        if not toks:
            return [self.VANILLA], [0.0]
        ids, vals = [], []
        for t in toks:
            if self.numeric and t.isdigit():
                ids.append(self.NUM)            # magnitude travels in the value channel instead
            else:
                ids.append(self.vocab.get(t, self.UNK))
            vals.append(_token_value(t) if self.numeric else 0.0)
        return ids, vals

    def encode(self, text: str, max_len: int = 64) -> list[int]:
        return self._ids_vals(text, max_len)[0]

    def batch(self, texts, max_len: int, device):
        """-> (B, L) ids, or ((B, L) ids, (B, L) values) when `numeric` is on.

        The tuple form is what `LightCardEncoder.forward` unpacks, so existing
        `encoder(tokenizer.batch(...))` call sites keep working unchanged."""
        pairs = [self._ids_vals(t, max_len) for t in texts]
        L = max(len(p[0]) for p in pairs)
        arr = np.zeros((len(pairs), L), dtype=np.int64)      # PAD=0
        val = np.zeros((len(pairs), L), dtype=np.float32)
        for i, (s, v) in enumerate(pairs):
            arr[i, :len(s)] = s
            val[i, :len(v)] = v
        ids = torch.from_numpy(arr).to(device)
        if not self.numeric:
            return ids
        return ids, torch.from_numpy(val).to(device)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.vocab, "numeric": self.numeric}),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "MtgTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "vocab" in payload and isinstance(payload.get("vocab"), dict):
            return cls(payload["vocab"], numeric=bool(payload.get("numeric", False)))
        return cls(payload)                                   # legacy: bare vocab dict


class LightCardEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 256, d_model: int = 192,
                 n_layers: int = 2, n_heads: int = 4, max_len: int = 64,
                 numeric_channel: bool = False, dropout: float = 0.0) -> None:
        """`numeric_channel` adds a continuous magnitude input alongside the token embedding, so
        quantity is represented STRUCTURALLY rather than learned per value.

        Without it nothing in the model represents 5 > 4: number tokens are independent vocabulary
        entries with steeply falling counts (large numbers are rare and the largest fall to UNK),
        which is why predicted strength across draw-1/2/3/4/5/7 came out non-monotonic and "Draw five
        cards." retrieved Unsummon and Repulse rather than draw spells.

        Defaults OFF so an existing checkpoint's state_dict still loads (the projection would
        otherwise be an unexpected key); the trainers opt in and record it in the checkpoint.
        """
        super().__init__()
        self.max_len = max_len
        self.numeric_channel = numeric_channel
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=MtgTokenizer.PAD)
        self.pos_emb = nn.Embedding(max_len, d_model)
        # (value/10, log1p(value)) -> d_model, ADDED to the token embedding. Two scales because a
        # linear term separates 2 from 3 while the log keeps 7-vs-12 from dominating the geometry.
        self.num_proj = nn.Linear(2, d_model) if numeric_channel else None
        # dropout defaults to 0.0 so every existing checkpoint reproduces exactly. It is a
        # meaningful knob rather than a default-on nicety: this encoder can fit TRAIN cards above
        # the label-noise ceiling while held-out sits far below it -- it memorises card labels, which capacity cannot fix and regularisation might.
        self.dropout = float(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           batch_first=True, activation="gelu",
                                           dropout=self.dropout)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)  # attention-pool seed
        self.pool = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        # *** DROPOUT IS APPLIED FUNCTIONALLY IN forward(), NOT AS A MODULE HERE. ***
        # Inserting anything into this Sequential -- even nn.Identity -- shifts the parameter
        # indices, so `proj.2.weight` becomes `proj.3.weight` and EVERY existing checkpoint stops
        # loading with a missing/unexpected-key error. That is the same size-mismatch class the
        # DraftNet conditioning modules are all shaped to avoid. Keeping the module list fixed
        # means dropout can be turned on and off without orphaning an artifact.
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, embedding_dim))

    def forward(self, ids, vals: torch.Tensor | None = None) -> torch.Tensor:
        """ids: (B, L) token ids (0 = PAD), or the (ids, values) tuple `MtgTokenizer.batch` returns
        when numeric tokenization is on. Returns (B, embedding_dim), NOT L2-normalized (callers
        normalize for the contrastive loss; the rate head wants the raw vector)."""
        if isinstance(ids, (tuple, list)):
            ids, vals = ids
        b, L = ids.shape
        pad = ids == MtgTokenizer.PAD
        pos = torch.arange(L, device=ids.device).clamp(max=self.max_len - 1)
        x = self.tok_emb(ids) + self.pos_emb(pos)[None]
        if self.num_proj is not None:
            if vals is None:
                raise ValueError("encoder was built with numeric_channel=True but got no values; "
                                 "the tokenizer must be built with numeric=True so batch() "
                                 "returns (ids, values)")
            v = vals.to(x.dtype).unsqueeze(-1)
            x = x + self.num_proj(torch.cat([v / 10.0, torch.log1p(v.clamp(min=0.0))], dim=-1))
        # a fully-padded row can't happen (encode() never returns empty), but guard the mask anyway
        x = self.encoder(x, src_key_padding_mask=pad)
        q = self.query.expand(b, -1, -1)
        pooled, _ = self.pool(q, x, x, key_padding_mask=pad)  # (B,1,d)
        h = pooled.squeeze(1)
        if self.dropout > 0:
            h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.proj(h)
