"""Forge's card scripts AS the card representation, instead of a text encoder trained to predict them.

*** WHY THIS EXISTS. ***
`mtg_embed/train_light_script.py` trains LightCardEncoder to PARSE oracle text into Forge's card
script -- 460 effect verbs, 398 trigger modes, 249 keywords, 241 directions, 380 boolean flags, 146
numeric parameters. That target was chosen because it is high-dimensional and outcome-independent,
and it worked: the resulting embedding beat the structured-only card vector on card strength.

But the labels it is trained to predict are AVAILABLE FOR EVERY CARD FORGE CAN PLAY. Learning a
lossy text -> script model, when the script is on disk, buys generalisation to cards that have no
script -- and the agent cannot play those cards, because Forge needs a script to play them. So the
learned approximation pays a fidelity cost for a generalisation we never spend. The same cost shows
from the other side: the encoder MEMORISES, and honest cross-set transfer is a small fraction of its
in-corpus ceiling.

This module builds the direct representation:

    [multi-hot over script labels] ++ [numeric params: presence + log1p magnitude]
    ++ [log1p(word count)] ++ [no_script]

`card_features.feature_vector` (the 49-d cost/type/body vector) is NOT included here -- it is
appended downstream by `mtg_az.embeddings.MatrixEmbeddingTable(structured=True)`, exactly as it is
for the learned embedding. Adding it here too would double it.

*** ONE DEFINITION. ***
`tools/eval_encoder_lsv.py` (does this representation carry more card-strength signal?) and
`tools/gen_script_matrix.py` (write it as a card_embeddings.bin the nets can consume) both import
this. They must not each build their own vector: a second copy of a feature layout is how the baked
`card_embeddings_struct.bin` silently drifted away from the live `card_features` definition.

WORD COUNT is the one feature here with no counterpart in the scripts. The script labels say WHICH
effects a card has, never HOW MUCH text it takes to say them -- and text length is the cheapest
available proxy for "this card does a lot". Reported in log1p space so the difference between a
5-word and a 20-word card is worth more than between 60 and 75.

COVERAGE: some catalog cards have no Forge script (Un-set/placeholder junk -- `_____`,
`"Rumors of My Death . . ."`). Those get an all-zero label block and `no_script = 1`, so a consumer
can tell "this card does nothing" apart from "we know nothing about this card". A silent zero row
would conflate them.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Multi-hot label groups, in the order they are laid out in the vector. Order is STABLE; append
# only, for the same reason card_features.STRUCTURED_DIM is append-only.
SET_FIELDS = ("verbs", "trigs", "kws", "dirs", "flags", "vars", "fx")   # fx: tools/script_structure

DEFAULT_SCRIPTS = ROOT / "data" / "card_scripts.jsonl"
DEFAULT_CATALOG = ROOT / "data" / "catalog.json"

# A label seen on fewer than this many cards cannot be fitted from this corpus and only adds
# variance. Sweep it; do not hardcode a different value in a caller.
DEFAULT_MIN_CARDS = 5


def load_scripts(path: Path | None = None) -> dict[str, dict]:
    """name (lowercased) -> parsed script record from tools/build_card_script_targets.py."""
    path = Path(path) if path is not None else DEFAULT_SCRIPTS
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out.setdefault(str(rec["name"]).lower(), rec)
    return out


class ScriptFeatureTable:
    """Fixed-width script vector per card name. Vocabulary is derived from the corpus, then frozen.

    The vocabulary is built from the FULL script corpus, never from the subset a caller happens to
    ask about -- otherwise the probe and the emitted matrix would carry different layouts and the
    same column index would mean two different things.
    """

    def __init__(self, scripts: dict[str, dict] | None = None, *,
                 min_cards: int = DEFAULT_MIN_CARDS,
                 prune_to: list[str] | None = None) -> None:
        self.scripts = scripts if scripts is not None else load_scripts()
        self.min_cards = int(min_cards)
        self.prune_to = list(prune_to) if prune_to else None

        counts: dict[str, collections.Counter] = {f: collections.Counter() for f in SET_FIELDS}
        num_counts: collections.Counter = collections.Counter()
        for rec in self.scripts.values():
            for f in SET_FIELDS:
                counts[f].update(set(rec.get(f) or ()))
            num_counts.update(set((rec.get("nums") or {}).keys()))

        # sorted() not most_common(): a count tie must not make the layout depend on dict order.
        self.set_vocab: dict[str, list[str]] = {
            f: sorted(k for k, c in counts[f].items() if c >= self.min_cards) for f in SET_FIELDS
        }

        # *** PRUNE TO THE CARDS WE ACTUALLY PLAY -- THE RIGHT WAY TO SPEND WIDTH. ***
        # The frequency floor is a blunt instrument for the same job: it cuts a label because it is
        # rare GLOBALLY, which throws away rare-but-present labels alongside absent ones. A high
        # floor cut `S:Continuous:control` from the M10-M15 pool -- so Mind Control lost its only
        # positive effect label and became a strict SUBSET of generic aura features, scoring below
        # Unholy Strength and sitting close to Telepathy -- and many more card pairs collapsed to
        # identical signatures. Pruning instead of raising the floor keeps every DISCRIMINATING
        # label at nearly the same width.
        #
        # This deliberately departs from "vocabulary from the FULL corpus" above, and the reason
        # that rule exists still binds: the pruned vocabulary must be written ONCE and read by
        # every consumer (gen_script_matrix emits it as a sidecar), never re-derived per caller,
        # or the probe and the matrix drift into two layouts sharing column indices.
        if self.prune_to is not None:
            live_set: set[str] = set()
            live_num: set[str] = set()
            for nm in self.prune_to:
                rec = self.scripts.get(str(nm).lower())
                if rec is None:
                    continue
                for f in SET_FIELDS:
                    live_set |= set(rec.get(f) or ())
                live_num |= set((rec.get("nums") or {}).keys())
            self.set_vocab = {f: [k for k in v if k in live_set] for f, v in self.set_vocab.items()}
            self._live_num = live_num
        self.num_vocab: list[str] = sorted(k for k, c in num_counts.items() if c >= self.min_cards)
        if self.prune_to is not None:
            self.num_vocab = [k for k in self.num_vocab if k in self._live_num]

        self._set_index: dict[str, dict[str, int]] = {}
        base = 0
        for f in SET_FIELDS:
            self._set_index[f] = {k: base + i for i, k in enumerate(self.set_vocab[f])}
            base += len(self.set_vocab[f])
        self._n_set = base
        self._num_index = {k: i for i, k in enumerate(self.num_vocab)}
        n_num = len(self.num_vocab)
        # layout: [set labels][num presence][num log1p magnitude][log1p words][no_script]
        self.i_num_present = self._n_set
        self.i_num_value = self._n_set + n_num
        self.i_words = self._n_set + 2 * n_num
        self.i_no_script = self.i_words + 1
        self.dim = self.i_no_script + 1

    def layout(self) -> str:
        parts = [f"{f}={len(self.set_vocab[f])}" for f in SET_FIELDS]
        parts += [f"nums={len(self.num_vocab)}x2", "words=1", "no_script=1"]
        pruned = "" if self.prune_to is None else f", pruned to {len(self.prune_to)} cards"
        return (f"dim={self.dim} [" + " ".join(parts)
                + f"] (min_cards={self.min_cards}{pruned})")

    def column_labels(self) -> list[str]:
        """One stable name per column, in layout order.

        *** THIS IS WHAT MAKES A REPRESENTATION CHANGE WARM-STARTABLE. *** A net's input projection
        is a row per column, so a matrix rebuilt with a different vocabulary is not comparable BY
        INDEX -- but it is by NAME. Emit these beside the matrix and a checkpoint can be remapped:
        copy the trained row for every label present in both layouts, zero-init the rest, and the
        net is the identical function on the old features while the new ones start neutral.
        Without this the only options are retrain from scratch or guess at the old order.
        """
        out: list[str] = []
        for f in SET_FIELDS:
            out += [f"{f}:{k}" for k in self.set_vocab[f]]
        out += [f"num_present:{k}" for k in self.num_vocab]
        out += [f"num_value:{k}" for k in self.num_vocab]
        out += ["words", "no_script"]
        if len(out) != self.dim:
            raise AssertionError(f"{len(out)} column labels for dim {self.dim}")
        return out

    def vector(self, name: str, text: str = "") -> np.ndarray:
        """Script vector for `name`. `text` supplies the word count; the script record's own text
        is used when it is not given, and a card with neither gets 0 words rather than a guess."""
        v = np.zeros(self.dim, dtype=np.float32)
        rec = self.scripts.get(str(name).lower())
        if rec is None:
            v[self.i_no_script] = 1.0
            if text:
                v[self.i_words] = math.log1p(len(text.split()))
            return v
        for f in SET_FIELDS:
            idx = self._set_index[f]
            for lab in rec.get(f) or ():
                j = idx.get(lab)
                if j is not None:
                    v[j] = 1.0
        for key, val in (rec.get("nums") or {}).items():
            j = self._num_index.get(key)
            if j is None:
                continue
            v[self.i_num_present + j] = 1.0
            try:
                # *** SIGNED. *** abs() made "+2/+1 to my creature" and "-2/-1 to theirs" the SAME
                # vector: Unholy Strength and Weakness came out byte-identical in the card space, a
                # pump aura and pseudo-removal indistinguishable. Magnitude stays log1p so a +7 is
                # not seven times a +1, and the sign rides on the outside. Narrow in this pool --
                # few cards carry a negative parameter -- but it is free and it is the same defect
                # as CandidateFeatures' unsigned pump bit.
                fv = float(val)
                v[self.i_num_value + j] = math.copysign(math.log1p(abs(fv)), fv)
            except (TypeError, ValueError):
                # A non-numeric parameter value (Forge uses SVar names like "X") is a real
                # occurrence of the parameter, so presence stays 1 and only magnitude is unknown.
                pass
        words = text if text else str(rec.get("text") or "")
        v[self.i_words] = math.log1p(len(words.split()))
        return v

    def matrix(self, names: list[str], texts: list[str] | None = None) -> np.ndarray:
        if texts is None:
            texts = [""] * len(names)
        if len(texts) != len(names):
            raise ValueError(f"{len(names)} names vs {len(texts)} texts")
        return np.stack([self.vector(n, t) for n, t in zip(names, texts)])
