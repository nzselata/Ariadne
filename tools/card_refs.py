"""What is each card, and what does it reference, by NAME -- so a card that wants Mountains and a card that is a Mountain
share the token "Mountain", and a card that wants non-Creature spells and an instant share "non:Creature"?

Read off the ONE card parse, tools/card_structure over tools/card_dump (cards as Forge builds them, keywords expanded):
this module has no parser of its own, so whatever that parse reads (and its audit, tools/audit_script_parse --parser
structure, checks) is what the reference model sees.

    IS          the card's types, supertypes and subtypes, its colours, for a permanent its devotion pips per colour
                ("Devotion:B"), and "non:X" for every type X it is NOT that some card's filter negates.
    REFERENCES  (kind, conjunction) pairs, one per filter alternative of any parameter that names a type, colour or
                negated type (the encoder's ref: tokens), plus devotion counts. A conjunction is the SET of words one
                filter names together: Chief of the Edge's "Creature.Warrior+Other+YouCtrl" is the one reference
                {Creature, Warrior}, never two. kind = <family>:<field>:<who> -- family trigger/static/replace/keyword/
                cost/count/ability (down an effect chain), field affects/targets/fetch/<keyword>/cost-<part>/
                count-<kind>/valid, who you/opp/any (a filter's own YouCtrl/OppCtrl, else its node's player key, so
                Monastery Mentor's trigger is "you cast a non:Creature spell").

The two sides share one vocabulary of names. A model that embeds each name ONCE and uses it on both sides gets the
match "Chained to the Rocks wants Mountain / this deck has Mountains" from the structure, and only has to learn how
much each KIND of reference is worth -- across every name at once.

*** A FILTER IS A CONJUNCTION. *** Splitting it into its words makes every tribal lord look like an anthem for all
creatures with a side reference to its tribe.

*** A NEGATION IS A WORD. *** non:Creature is matched against IS's non:Creature, never dropped and never read as
Creature.

Usage (prints the tokens of named cards):
    python -m tools.card_refs --show "Chained to the Rocks" "Monastery Mentor"
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import card_structure as CS  # noqa: E402


@lru_cache(maxsize=1)
def _universe():
    cards = CS.load()
    uni = CS.Universe(cards, CS.load_tokens())
    by = {}
    for c in cards:
        by.setdefault(c["name"].lower(), c)
        for st in c.get("states", []):
            by.setdefault(str(st.get("face", "")).lower(), c)
        if " // " in c["name"]:
            by.setdefault(c["name"].split(" // ")[0].lower(), c)
    return uni, by


def card_tokens(name: str) -> tuple[dict[str, float], list[tuple[str, tuple[str, ...]]]]:
    """(IS name -> value, [(kind, conjunction)]) of one card, from its encoding."""
    uni, by = _universe()
    c = by.get(name.lower())
    if c is None:
        raise KeyError(name)
    return split_encoding(CS.encode(c, uni))


def split_encoding(enc) -> tuple[dict[str, float], list[tuple[str, tuple[str, ...]]]]:
    """A card's encoding (tools/card_structure.encode) -> (IS name -> value, [(kind, conjunction)])."""
    is_, refs = {}, set()
    for t, v in enc.items():
        if t.startswith("is:") and not t.endswith("#"):
            # a name is had or not (two SpellCast triggers are one trig:SpellCast); devotion counts its pips, a
            # resource its amount (cards put into the graveyard, tokens made)
            is_[t[3:]] = float(v) if t.startswith(("is:Devotion:", "is:fills:", "is:makes:")) \
                and not t.endswith(":variable") else 1.0
        elif t.startswith("is-not:"):
            is_["non:" + t[7:]] = 1.0
        elif t.startswith("ref:"):
            kind, _, words = t[4:].partition("|")
            refs.add((kind, tuple(sorted(words.split("&")))))
    return is_, sorted(refs)


def build(names: list[str]) -> dict:
    """Arrays over `names` (a universe's card order):
        IS (n, V)     each card's value on each name (1 for a type word, colour or non:X; the pip count for devotion)
        CN, CM (C, L) each distinct conjunction's name indices, padded, with a mask
        RK, RC, RM    each card's references, padded to R: kind index, conjunction index, mask
    plus the vocabularies (words, conjs, kinds)."""
    toks, missing = [], []
    for n in names:
        try:
            toks.append(card_tokens(n))
        except KeyError:
            missing.append(n)
    if missing:
        raise SystemExit(f"card_refs: {len(missing)} cards not in the card dump, e.g. {missing[:5]}")
    is_ = [t[0] for t in toks]
    refs = [t[1] for t in toks]
    conjs = sorted({c for r in refs for _, c in r})
    words = sorted({w for c in is_ for w in c} | {w for c in conjs for w in c})
    kinds = sorted({k for r in refs for k, _ in r})
    wi, ci, ki = ({x: i for i, x in enumerate(v)} for v in (words, conjs, kinds))
    IS = np.zeros((len(names), len(words)), np.float32)
    for i, c in enumerate(is_):
        for w, v in c.items():
            IS[i, wi[w]] = v
    L = max([len(c) for c in conjs] or [1])
    CN, CM = np.zeros((len(conjs), L), np.int64), np.zeros((len(conjs), L), bool)
    for i, c in enumerate(conjs):
        for j, w in enumerate(c):
            CN[i, j], CM[i, j] = wi[w], True
    R = max(1, max(len(r) for r in refs))
    RK, RC = np.zeros((len(names), R), np.int64), np.zeros((len(names), R), np.int64)
    RM = np.zeros((len(names), R), bool)
    for i, r in enumerate(refs):
        for j, (k, c) in enumerate(r):
            RK[i, j], RC[i, j], RM[i, j] = ki[k], ci[c], True
    return {"IS": IS, "CN": CN, "CM": CM, "RK": RK, "RC": RC, "RM": RM,
            "words": words, "conjs": ["&".join(c) for c in conjs], "kinds": kinds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", nargs="+", required=True, help="card names to print")
    a = ap.parse_args()
    for n in a.show:
        try:
            is_, refs = card_tokens(n)
        except KeyError:
            print(f"{n}: not in the card dump")
            continue
        print(f"{n}\n  is:   {dict((k, v) for k, v in is_.items() if not k.startswith('non:'))}"
              f" (+{sum(k.startswith('non:') for k in is_)} non:X)\n  refs: {refs}")


if __name__ == "__main__":
    main()
