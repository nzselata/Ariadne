"""Card-to-card LINK attention for the builder: each candidate card attends over the deck so far and over the field,
reading both cards' COMPLETE structural encodings (tools/card_structure: every parameter of every trait Forge builds),
so a link between two cards can be learned from data even where no rule of ours names it.

    logit(c, j) = q(c) . k(j) / sqrt(dh)                       learned, over the full token encodings
                + sum_k alpha[h, k] * match_k(c -> j)           c's references of kind k met by what j IS
                + sum_k beta[h, k]  * match_k(j -> c)           and j's references met by what c IS
                + log w_j                                       copies in the deck / finish-weighted field share
    over each set separately (deck, field), each with a learned NULL slot so an empty set is a defined input; the two
    attended values and the candidate's own vector go through an MLP to one number added to the candidate's logit.

*** THE HAND RULES ARE A BIAS, NEVER A MASK. *** A pair that no reference of ours matches still attends with full
strength through q.k: the rules (tools/card_structure's references, alpha and beta learned per kind and head, zero at
init) are a head start, so a rule we never wrote can be learned and a rule we wrote can be learned away.

*** ZERO-INITIALISED OUTPUT. *** The last layer starts at zero, so a builder with this module is EXACTLY the builder
without it until it learns something -- a comparison of the two reads what was learned, not an init difference.

*** UNIVERSE DATA IS NOT A PARAMETER. *** The token matrix and the reference tensors (LinkData) are built from the
card dump for one universe and passed in; the module holds only weights, so one module serves any universe whose
token vocabulary it was built with (`tokens`, saved alongside the weights).
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DF_CACHE = ROOT / "data" / "card_structure_df.json"


def token_df(min_cards: int = 5) -> list[str]:
    """Every structural token on at least `min_cards` cards in all of Magic (the card vector's own rule), cached by the
    dump's size and mtime -- the encoding of all cards takes a while and changes only with the encoder or the dump."""
    from tools import card_structure as CS
    sig = f"{CS.DUMP.stat().st_size}:{int(CS.DUMP.stat().st_mtime)}:{Path(CS.__file__).stat().st_mtime:.0f}"
    if DF_CACHE.exists():
        c = json.loads(DF_CACHE.read_text(encoding="utf-8"))
        if c.get("sig") == sig:
            return sorted(t for t, n in c["df"].items() if n >= min_cards)
    cards = CS.load()
    uni = CS.Universe(cards, CS.load_tokens())
    df = Counter()
    for card in cards:
        df.update(CS.encode(card, uni).keys())
    DF_CACHE.write_text(json.dumps({"sig": sig, "df": dict(df)}), encoding="utf-8")
    return sorted(t for t, n in df.items() if n >= min_cards)


class LinkData:
    """One universe's inputs to LinkAttention, as GPU tensors:
        X  (U, T)     each slot's structural tokens over `tokens` (sign * log1p of the count or number)
        R  (U, K, C)  each slot's references: kind x conjunction counts
        MC (C, U)     each conjunction's match on each slot (the product of the slot's IS values over its words)
    `drop_kinds`: reference kinds left out of BOTH the bias and the token features (a rule held out, to test whether
    the attention learns it from data); `drop_is`: IS-word prefixes (fills:) left out the same way, so a rule can be
    removed whole -- the references and the words they match."""

    def __init__(self, names: list[str], tokens: list[str], kinds: list[str], dev, drop_kinds=(), drop_is=()):
        from tools import card_structure as CS
        from tools.card_refs import _universe, split_encoding
        uni, by = _universe()
        drop = tuple(f"ref:{k}|" for k in drop_kinds) + tuple(f"is:{w}" for w in drop_is)
        ti = {t: i for i, t in enumerate(tokens)}
        ki = {k: i for i, k in enumerate(kinds)}
        X = np.zeros((len(names), len(ti)), np.float32)
        is_all, refs_all, missing = [], [], []
        for u, n in enumerate(names):
            c = by.get(n.lower())
            if c is None:
                missing.append(n)
                is_all.append({}), refs_all.append([])
                continue
            enc = CS.encode(c, uni)
            enc = {t: v for t, v in enc.items() if not t.startswith(drop)}
            for t, v in enc.items():
                if t in ti:
                    X[u, ti[t]] = math.copysign(math.log1p(abs(v)), v)
            is_, refs = split_encoding(enc)
            is_all.append(is_)
            refs_all.append([(k, cj) for k, cj in refs if k in ki])
        conjs = sorted({cj for r in refs_all for _, cj in r})
        ci = {cj: i for i, cj in enumerate(conjs)}
        R = np.zeros((len(names), len(kinds), max(len(conjs), 1)), np.float32)
        for u, r in enumerate(refs_all):
            for k, cj in r:
                R[u, ki[k], ci[cj]] += 1.0
        MC = np.zeros((max(len(conjs), 1), len(names)), np.float32)
        for c_, cj in enumerate(conjs):
            for u, is_ in enumerate(is_all):
                MC[c_, u] = np.prod([is_.get(w, 0.0) for w in cj])
        self.X, self.R, self.MC = (torch.as_tensor(a, device=dev) for a in (X, R, MC))
        self.conjs, self.missing, self.names = conjs, missing, names
        self.is_ = is_all
        self.refs = refs_all
        self.dev = dev


def kinds_of(names_lists: list[list[str]], drop_kinds=()) -> list[str]:
    """The reference kinds over every given universe (the module's K axis), dropped kinds left out."""
    from tools.card_refs import _universe, split_encoding
    from tools import card_structure as CS
    uni, by = _universe()
    ks = set()
    for names in names_lists:
        for n in names:
            c = by.get(n.lower())
            if c is not None:
                ks.update(k for k, _ in split_encoding(CS.encode(c, uni))[1])
    return sorted(ks - set(drop_kinds))


class LinkAttention(nn.Module):
    def __init__(self, n_tokens: int, n_kinds: int, d: int = 64, heads: int = 4, max_deck: int = 48):
        super().__init__()
        self.d, self.h, self.dh, self.max_deck = d, heads, d // heads, max_deck
        self.tok = nn.Linear(n_tokens, d, bias=False)
        self.card = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.side_k = nn.Parameter(torch.zeros(2, d))          # 0 deck, 1 field
        self.side_v = nn.Parameter(torch.zeros(2, d))
        self.null_logit = nn.Parameter(torch.zeros(2, heads))
        self.alpha = nn.Parameter(torch.zeros(heads, n_kinds))
        self.beta = nn.Parameter(torch.zeros(heads, n_kinds))
        self.out = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def card_vectors(self, data: LinkData) -> torch.Tensor:
        return self.card(self.tok(data.X))                       # (U, d)

    def _attend(self, h, idx, w, side, qh, A):
        """The candidates' attention over one set: idx (B,S) slots, w (B,S) weights (0 = absent)."""
        B, S = idx.shape
        U = h.shape[0]
        hs = h[idx]                                              # (B,S,d)
        k = (self.k(hs) + self.side_k[side]).view(B, S, self.h, self.dh)
        v = (self.v(hs) + self.side_v[side]).view(B, S, self.h, self.dh)
        lg = torch.einsum("uhd,bshd->bhus", qh, k) / math.sqrt(self.dh)
        lg = lg + A[:, :, idx].permute(2, 0, 1, 3)               # the reference bias, both directions
        present = w > 0
        lg = lg + torch.log(w.clamp(min=1e-6)).view(B, 1, 1, S)
        lg = lg.masked_fill(~present.view(B, 1, 1, S), float("-inf"))
        null = self.null_logit[side].view(1, self.h, 1, 1).expand(B, self.h, U, 1)
        att = torch.softmax(torch.cat([lg, null], -1), -1)[..., :S]   # the null slot's value is zero
        return torch.einsum("bhus,bshd->buhd", att, v).reshape(B, U, self.d)

    def forward(self, data: LinkData, counts: torch.Tensor, field_idx: torch.Tensor,
                field_w: torch.Tensor) -> torch.Tensor:
        """counts (B,U) the deck so far; field_idx/field_w (B,F) the field's slots and finish-weighted shares.
        Returns (B,U): the number added to each candidate's logit."""
        h = self.card_vectors(data)
        U = h.shape[0]
        qh = self.q(h).view(U, self.h, self.dh)
        # A[h, c, j]: c's references met by what j IS, plus j's references met by what c IS, each kind scaled per
        # head -- one (H, U, U) product per call, gathered per set
        Ra = torch.einsum("ukc,hk->huc", data.R, self.alpha)
        Rb = torch.einsum("ukc,hk->huc", data.R, self.beta)
        A = torch.einsum("huc,cv->huv", Ra, data.MC) + torch.einsum("hvc,cu->huv", Rb, data.MC)
        S = min(self.max_deck, U)
        dw, didx = torch.topk(counts, S, dim=-1)
        deck = self._attend(h, didx, dw, 0, qh, A)
        field = self._attend(h, field_idx, field_w, 1, qh, A)
        B = counts.shape[0]
        return self.out(torch.cat([deck, field, h.unsqueeze(0).expand(B, -1, -1)], -1)).squeeze(-1)


def finish_weight(place: str) -> float:
    """1 / (1 + ceil(log2 place)) for a finishing place ('5-8' reads as 5); 1 for a record ('3 - 1') or no place: a
    league record says the list did well enough to be published, not where it finished."""
    p = place.strip().split("-")[0].strip()
    if not p.isdigit() or " - " in place:
        return 1.0
    return 1.0 / (1.0 + math.ceil(math.log2(max(int(p), 1))))


def list_fields(fmt_dir: Path, ids: list[str], deck: np.ndarray, top: int = 150):
    """Each list's field: the other lists of its format-month, finish-weighted, as the mean copies per list of every
    card; the list itself left out, so it never sees its own answer. Returns (N, top) slots and weights."""
    import csv
    meta = {r["id"]: r for r in csv.DictReader(open(fmt_dir / "decks.tsv", encoding="utf-8"), delimiter="\t")}
    month = np.array([meta[i]["date"][:7] for i in ids])
    w = np.array([finish_weight(meta[i]["place"]) for i in ids], np.float64)
    idx = np.zeros((len(ids), top), np.int64)
    wt = np.zeros((len(ids), top), np.float32)
    for m in np.unique(month):
        rows = np.flatnonzero(month == m)
        tot = (deck[rows] * w[rows, None]).sum(0)
        W = w[rows].sum()
        for r in rows:
            f = (tot - deck[r] * w[r]) / max(W - w[r], 1e-9)
            o = np.argsort(-f)[:top]
            idx[r], wt[r] = o, f[o]
    return idx, wt


def load_link(path: Path, names: list[str], dev):
    """A saved link module (link_spell.pt) and its inputs built for the universe `names`: (module in eval mode, data)."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get("parts"):
        raise SystemExit(f"{path}: a parts-mode link module; parts mode was removed (a negative result)")
    data = LinkData(names, ck["tokens"], ck["kinds"], dev, ck["drop"], ck.get("drop_is", ()))
    link = LinkAttention(len(ck["tokens"]), len(ck["kinds"]), ck["d"], ck["heads"]).to(dev)
    link.load_state_dict(ck["state"])
    link.eval()
    return link, data
