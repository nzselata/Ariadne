"""Structured per-card features for the deck-building network, parsed from ``data/catalog.json``.

The play net's card embeddings are text-derived (DistilBERT over oracle text), which encodes card
*meaning* but is poor at the discrete arithmetic deck-building needs -- counting colored pips,
knowing land-vs-spell, curve, and which colors a card *produces* (for mana-fixing decisions). This
module extracts those structured features so the builder can reason about mana bases and curves
explicitly, alongside (concatenated with) the text embedding.

Catalog ``segment`` format (pipe-delimited, em-dash may be mojibake):
    "{3}{B}{B} | Creature - Vampire | <oracle text> | 3/4"
    "{1}{B}{B} | Instant | Destroy target creature."
    "Basic Land - Forest"                      (no cost, no pipes)

Copy limit (how many of a card a deck may theoretically hold): basic lands -> 30 (configurable),
cards whose text grants "any number" -> 30, everything else -> 4 (constructed default). Draft/limited
further caps this by how many copies are actually in the pool, applied downstream.

Pips are split across TWO channels, because "which colours does this card involve" and "which
colours does this card FORCE you to have" are different quantities that point in opposite
directions -- see ``_parse_single_cost``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Mana colors in canonical WUBRG(+C colorless) order used throughout the feature vectors.
COLORS = ("W", "U", "B", "R", "G")
COLORS_C = ("W", "U", "B", "R", "G", "C")

BASIC_LAND_PRODUCES = {
    "plains": "W", "island": "U", "swamp": "B", "mountain": "R", "forest": "G",
    "wastes": "C",
    "snow-covered plains": "W", "snow-covered island": "U", "snow-covered swamp": "B",
    "snow-covered mountain": "R", "snow-covered forest": "G",
}

DEFAULT_COPY_LIMIT = 4
BASIC_LAND_COPY_LIMIT = 30
ANY_NUMBER_COPY_LIMIT = 30

# Forge's own card definitions (authoritative for cost data the catalog's `segment` field omits
# for double-faced/split/adventure cards -- see CardFeatureTable's docstring).
# Derived from FORGE_HOME, not hardcoded: this used to name the 2.0.02 install's cardsfolder.zip,
# which 2.0.14 does not ship at all (it has unzipped directories). cardsfolder_source() returns
# whichever form the resolved install has, or None. See tools/forge_paths.py.
def _default_cardsfolder():
    from tools.forge_paths import cardsfolder_source
    return cardsfolder_source()


DEFAULT_CARDSFOLDER_ZIP = _default_cardsfolder()

# Named for the warning below, so "how much is silently zero" is stated rather than recounted.
MULTIFACE_SLOT_NAMES = ("has_alt_cost", "cmc2", "generic2", "pips2[6]", "types2[7]")

CARD_TYPES = ("land", "creature", "instant", "sorcery", "enchantment", "artifact", "planeswalker")

_MANA_SYMBOL = re.compile(r"\{([^}]+)\}")
# "Add {W} or {U}" and "Add {B}, {R}, or {G}" name every colour a land can make; stopping at the first symbol read
# every dual land as mono-coloured.
_ADD_MANA = re.compile(r"[Aa]dd ((?:\{[WUBRGC]\}(?:,? or |, | )?)+)")


@dataclass
class CardFeatures:
    name: str
    cmc: float = 0.0
    generic: float = 0.0
    # STRICT colour requirement: bare {W}/{U}/... symbols only. "I cannot cast this without a W."
    pips: dict[str, int] = field(default_factory=lambda: {c: 0 for c in COLORS_C})
    # OPTIONAL colour involvement: symbols that NAME a colour but offer an alternative payment
    # (hybrid {W/U}, phyrexian {W/P}, monocoloured-hybrid {2/W}). Each such symbol credits every
    # colour it names. This is the colour-IDENTITY channel; it never restricts castability.
    hybrid_pips: dict[str, int] = field(default_factory=lambda: {c: 0 for c in COLORS_C})
    # Second cost profile, for cards genuinely castable either way from hand (split, modal DFC,
    # adventure): cmc2/generic2/pips2 hold the OTHER mode's cost, kept separate (never summed with
    # cmc/generic -- a 1-or-5-mana card is not a flat "3"). `pips` above is the UNION of both
    # modes' pip colors (committing to this card means being ready to pay either), while `pips2`
    # alone is mode 2's own pips, mirroring `pips`'s per-mode meaning for symmetry/debugging.
    # Aftermath and transform DFCs (only one face is ever castable from hand) leave this unset --
    # single cost profile only, same as any ordinary card. See CardFeatureTable for the how/why.
    has_alt_cost: bool = False
    cmc2: float = 0.0
    generic2: float = 0.0
    pips2: dict[str, int] = field(default_factory=lambda: {c: 0 for c in COLORS_C})
    produces: set[str] = field(default_factory=set)   # colors this card can add to a pool
    produces_any: bool = False                          # "any color" fixing
    types: set[str] = field(default_factory=set)        # subset of CARD_TYPES -- FRONT face only
    # Back face's types, for multi-face cards. Separate from `types` because a card is not both a
    # creature and an instant: Brazen Borrower is a creature you cast, with an instant attached.
    types2: set[str] = field(default_factory=set)
    # *** HOW MANY SPELLS IS THIS CARD, FROM HAND? *** Sourced from Scryfall `layout` via
    # tools/fix_multiface_catalog.py, because neither cost nor name reveals it:
    #   from_hand_both   adventure / split / modal DFC -- two options from hand, a flexible slot.
    #                    Note 60 modal DFCs are land-backed so the back face has NO mana cost yet is
    #                    still playable from hand, which is why cost presence cannot stand in.
    #   back_not_from_hand  transform / flip / meld / prepare / Aftermath -- one spell from hand.
    #                    `prepare` sits here despite looking like adventure: you cast the CREATURE
    #                    from hand and the spell half only unlocks once the permanent is in play
    #                    and prepared, the reverse of adventure's cast-the-spell-half-first.
    from_hand_both: bool = False
    back_not_from_hand: bool = False
    is_basic: bool = False
    power: float = 0.0
    toughness: float = 0.0
    copy_limit: int = DEFAULT_COPY_LIMIT

    @property
    def color_identity(self) -> set[str]:
        # Identity is the UNION of both pip channels: a {W/U} card is a WU card for colour-discipline
        # purposes even though it forces neither colour. Keeping `hybrid_pips` here is what lets
        # `pips` be strict without breaking draft_sim's off-colour penalty / color_restricted_pool.
        ci = {c for c in COLORS if self.pips.get(c, 0) > 0 or self.hybrid_pips.get(c, 0) > 0}
        ci |= {c for c in self.produces if c in COLORS}
        return ci


def _parse_single_cost(cost_field: str) -> tuple[float, float, dict[str, int], dict[str, int]]:
    """Return (cmc, generic, pips, hybrid_pips) from a mana-cost string like "{3}{B}{B}".

    ``pips`` counts ONLY bare coloured symbols -- symbols that impose a specific, unavoidable colour
    requirement. Hybrid ({W/U}), phyrexian ({W/P}) and monocoloured-hybrid ({2/W}) symbols all have
    an alternative payment, so none of them forces a colour; they go to ``hybrid_pips`` instead,
    crediting every colour they name.

    This used to be one channel (every colour named anywhere counted as a pip), which conflated
    "colour identity breadth" with "colour requirement intensity". Those point in OPPOSITE
    directions -- a hybrid card is EASIER to cast, not harder -- so the union acted as measurement
    error on the regressor: on a 17lands pick-order panel the union attenuated the castability
    penalty badly, and the strict count recovers it. Few costed cards differ between the two, but
    they are exactly the ones with unusual colour requirements.
    """
    pips = {c: 0 for c in COLORS_C}
    hybrid = {c: 0 for c in COLORS_C}
    generic = 0.0
    cmc = 0.0
    for sym in _MANA_SYMBOL.findall(cost_field):
        s = sym.upper()
        if s.isdigit():
            generic += int(s)
            cmc += int(s)
        elif s == "X":
            continue  # variable, contributes 0 to a static cmc
        elif s in COLORS_C:
            pips[s] += 1
            cmc += 1
        else:
            # hybrid / phyrexian / {2/W} / snow etc.: 1 cmc, and the colours named are OPTIONAL.
            cmc += 1
            for c in COLORS_C:
                if c in s:
                    hybrid[c] += 1
    return cmc, generic, pips, hybrid


def _looks_like_cost(fieldstr: str) -> bool:
    """True if the field is purely mana symbols/whitespace/"//" (so it's a cost, not a type line)
    -- split and adventure cards have a combined "{cost1} // {cost2}" cost field."""
    stripped = _MANA_SYMBOL.sub("", fieldstr).replace("//", "").strip()
    return stripped == "" and "{" in fieldstr


def _parse_mana_cost(cost_field: str, is_adventure: bool
                     ) -> tuple[float, float, dict[str, int], dict[str, int]]:
    """Return (cmc, generic, pips, hybrid_pips), handling split/adventure cards' combined
    "{c1} // {c2}" cost field.

    Per comprehensive rules 202.3: a split card's mana value everywhere except on the stack is the
    SUM of both halves' costs; an adventure card's is the creature (front) half's cost ALONE (the
    adventure spell's cost never counts once it's not the face on the stack).
    """
    halves = [h.strip() for h in cost_field.split("//")] if "//" in cost_field else [cost_field]
    if is_adventure:
        halves = halves[:1]
    cmc = generic = 0.0
    pips = {c: 0 for c in COLORS_C}
    hybrid = {c: 0 for c in COLORS_C}
    for half in halves:
        h_cmc, h_generic, h_pips, h_hybrid = _parse_single_cost(half)
        cmc += h_cmc
        generic += h_generic
        for c in COLORS_C:
            pips[c] += h_pips[c]
            hybrid[c] += h_hybrid[c]
    return cmc, generic, pips, hybrid


def _parse_forge_manacost(cost_str: str | None
                          ) -> tuple[float, float, dict[str, int], dict[str, int]]:
    """Parse Forge's raw ``ManaCost:`` field (space-separated tokens, e.g. "2 G", "1 U B R",
    "X W W", or the literal "no cost" for an uncastable face). Same strict-vs-hybrid pip split as
    ``_parse_single_cost`` -- see there for why."""
    pips = {c: 0 for c in COLORS_C}
    hybrid = {c: 0 for c in COLORS_C}
    generic = 0.0
    cmc = 0.0
    if not cost_str or cost_str.strip().lower() == "no cost":
        return cmc, generic, pips, hybrid
    for tok in cost_str.split():
        if tok.isdigit():
            generic += int(tok)
            cmc += int(tok)
        elif tok == "X":
            continue
        elif tok in COLORS_C:
            pips[tok] += 1
            cmc += 1
        else:
            # hybrid ("W/U") / Phyrexian ("B/P") tokens: 1 cmc, colours named are OPTIONAL.
            cmc += 1
            for c in COLORS_C:
                if c in tok:
                    hybrid[c] += 1
    return cmc, generic, pips, hybrid


_ALTERNATE_SPLIT = re.compile(r"\n\s*ALTERNATE\s*\n")


def _iter_card_scripts(source: Path):
    """Yield the text of every card script under `source`, which may be a ZIP or a DIRECTORY.

    Forge 2.0.02 ships res/cardsfolder as a single cardsfolder.zip; 2.0.14 ships ~30 unzipped
    directories and NO zip. This function reads either, so moving between installs cannot silently
    produce an empty multiface map -- which would zero 17 of the 49 structured slots while leaving
    STRUCTURED_DIM at 49, so nothing would fail a shape check.
    """
    if source.is_dir():
        for path in source.rglob("*.txt"):
            try:
                yield path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        return
    import zipfile
    with zipfile.ZipFile(source) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.endswith(".txt"):
                continue
            try:
                yield z.read(info.filename).decode("utf-8", errors="replace")
            except Exception:
                continue


def load_multiface_costs(cardsfolder_zip: Path) -> dict[str, list[dict]]:
    """Parse every double-faced/split/adventure card file out of Forge's cardsfolder, keyed by
    the combined "Front // Back" name (matching catalog.json's convention for these cards). Each
    value is the ordered list of per-face dicts: {name, mana_cost (raw Forge string or None),
    alternate_mode, is_aftermath}.

    catalog.json's `segment` field is generated without cost data for transform/modal/some split
    cards (a real gap, confirmed empirically -- not a parsing bug), and doesn't expose the
    Aftermath keyword at all, so this is the only reliable source for those three things.
    """
    result: dict[str, list[dict]] = {}
    for text in _iter_card_scripts(Path(cardsfolder_zip)):
        if "ALTERNATE" not in text:
            continue  # single-faced card
        faces = []
        for section in _ALTERNATE_SPLIT.split(text):
            face = {"name": None, "mana_cost": None, "alternate_mode": None, "is_aftermath": False}
            for line in section.splitlines():
                line = line.strip()
                if line.startswith("Name:"):
                    face["name"] = line[len("Name:"):].strip()
                elif line.startswith("ManaCost:"):
                    face["mana_cost"] = line[len("ManaCost:"):].strip()
                elif line.startswith("AlternateMode:"):
                    face["alternate_mode"] = line[len("AlternateMode:"):].strip()
                elif line.startswith("K:") and "aftermath" in line.lower():
                    face["is_aftermath"] = True
            if face["name"]:
                faces.append(face)
        if len(faces) >= 2:
            result[" // ".join(f["name"] for f in faces)] = faces
    return result


def _apply_multiface_cost(feat: CardFeatures, faces: list[dict]) -> None:
    """Fill in feat's cost fields from Forge's own per-face data (see load_multiface_costs).

    - Transform (AlternateMode:DoubleFaced) or Aftermath (K:Aftermath on the back face): only the
      front face is ever cast from hand -- single cost profile, has_alt_cost stays False.
    - Split, Modal (MDFC), and Adventure: both faces are real options when casting from hand --
      dual cost profile (has_alt_cost=True), pips becomes the per-colour MAX over both faces
      (an across-FACES union, orthogonal to the strict-vs-hybrid split within one face).

    There is deliberately no ``hybrid_pips2``: no card in Forge's cardsfolder has a hybrid/phyrexian
    symbol on either face of a multiface card, so mode 2's hybrid pips are folded
    into ``hybrid_pips`` by the same max as ``pips`` rather than getting their own dead vector slots.
    """
    if len(faces) < 2:
        return
    front, back = faces[0], faces[1]
    alt_mode = front.get("alternate_mode") or back.get("alternate_mode")
    is_aftermath = front.get("is_aftermath") or back.get("is_aftermath")

    front_cmc, front_generic, front_pips, front_hybrid = _parse_forge_manacost(front.get("mana_cost"))
    feat.cmc, feat.generic = front_cmc, front_generic
    feat.pips, feat.hybrid_pips = dict(front_pips), dict(front_hybrid)

    if alt_mode == "DoubleFaced" or is_aftermath:
        return  # single cost profile only; front face's parse above is already correct

    if alt_mode in ("Split", "Modal", "Adventure"):
        back_cmc, back_generic, back_pips, back_hybrid = _parse_forge_manacost(back.get("mana_cost"))
        feat.has_alt_cost = True
        feat.cmc2, feat.generic2, feat.pips2 = back_cmc, back_generic, back_pips
        feat.pips = {c: max(front_pips.get(c, 0), back_pips.get(c, 0)) for c in COLORS_C}
        feat.hybrid_pips = {c: max(front_hybrid.get(c, 0), back_hybrid.get(c, 0)) for c in COLORS_C}


def parse_segment(name: str, segment: str, basic_copy_limit: int = BASIC_LAND_COPY_LIMIT) -> CardFeatures:
    parts = [p.strip() for p in segment.split("|")]
    feat = CardFeatures(name=name)
    is_adventure = "adventure" in segment.lower()

    # 1) mana cost (only if the first field is purely mana symbols, incl. split-card "c1 // c2")
    idx = 0
    if parts and _looks_like_cost(parts[0]):
        feat.cmc, feat.generic, feat.pips, feat.hybrid_pips = _parse_mana_cost(parts[0], is_adventure)
        idx = 1

    type_line = parts[idx] if idx < len(parts) else (parts[0] if parts else "")

    # 2) types -- PER FACE. The type field of a multi-face card is "Type1 // Type2", so scanning the
    # whole string made Brazen Borrower both a creature AND an instant, and every adventure creature
    # register as a sorcery. Front face drives `types` (it is what you cast and what sits on the
    # battlefield); the back face gets its own `types2` slots.
    front_tl, _, back_tl = type_line.partition("//")
    tl, tl2 = front_tl.strip().lower(), back_tl.strip().lower()
    for t in CARD_TYPES:
        if t in tl:
            feat.types.add(t)
        if tl2 and t in tl2:
            feat.types2.add(t)
    feat.is_basic = "basic land" in tl

    # 3) power/toughness (last field of a creature, form "P/T")
    if "creature" in feat.types and parts:
        m = re.match(r"^\s*(-?\d+)\s*/\s*(-?\d+)\s*$", parts[-1])
        if m:
            feat.power, feat.toughness = float(m.group(1)), float(m.group(2))

    # 4) mana production (fixing signal): basics from subtype, others from "Add {..}" text
    if feat.is_basic:
        key = name.lower()
        if key in BASIC_LAND_PRODUCES:
            feat.produces.add(BASIC_LAND_PRODUCES[key])
    oracle = " ".join(parts[idx + 1:]) if len(parts) > idx + 1 else ""
    for grp in _ADD_MANA.findall(oracle):
        for sym in _MANA_SYMBOL.findall(grp):
            if sym.upper() in COLORS_C:
                feat.produces.add(sym.upper())
    if re.search(r"add .*any color", oracle, re.IGNORECASE):
        feat.produces_any = True
        feat.produces.update(COLORS)

    # 5) copy limit
    if feat.is_basic:
        feat.copy_limit = basic_copy_limit
    elif re.search(r"any number of cards named", segment, re.IGNORECASE):
        feat.copy_limit = ANY_NUMBER_COPY_LIMIT
    else:
        feat.copy_limit = DEFAULT_COPY_LIMIT

    return feat


# Structured feature-vector layout (order is stable; STRUCTURED_DIM must match).
#   cmc/10, generic/10, pips[WUBRGC] (6), produces[WUBRGC] (6), produces_any (1),
#   type flags[land,creature,instant,sorcery,enchantment,artifact,planeswalker] (7),
#   is_basic (1), power/10 (1), toughness/10 (1),
#   has_alt_cost (1), cmc2/10 (1), generic2/10 (1), pips2[WUBRGC] (6),
#   hybrid_pips[WUBRGC] (6),
#   types2[land,creature,instant,sorcery,enchantment,artifact,planeswalker] (7),
#   from_hand_both (1), back_not_from_hand (1)
#
# hybrid_pips is APPENDED, not inserted next to pips, so that every pre-existing slot index keeps
# its meaning -- tools/sweep_strength.py, tools/estimate_rate_axis.py, tools/rate_sensitivity_probe.py
# and tools/train_rate_head_pickpass.py all hardcode/derive slot offsets into the first 34 columns.
# Note that slots 2..7 (`pips`) CHANGED MEANING in the same commit (union -> strict), so 34-d
# checkpoints are invalid regardless of the dim change -- they will fail loudly on the shape
# mismatch in RateHead/StrengthHead/OpenerValueNet/MatchupSeqNet.
# types2 + the two castability flags are likewise APPENDED, keeping every earlier slot index
# stable. 40-d checkpoints are invalid against this and will fail loudly on the shape mismatch.
STRUCTURED_DIM = 2 + 6 + 6 + 1 + 7 + 1 + 2 + 1 + 2 + 6 + 6 + 7 + 2


def feature_vector(feat: CardFeatures) -> np.ndarray:
    v = np.zeros(STRUCTURED_DIM, dtype=np.float32)
    i = 0
    v[i] = feat.cmc / 10.0; i += 1
    v[i] = feat.generic / 10.0; i += 1
    for c in COLORS_C:
        v[i] = feat.pips.get(c, 0); i += 1
    for c in COLORS_C:
        v[i] = 1.0 if c in feat.produces else 0.0; i += 1
    v[i] = 1.0 if feat.produces_any else 0.0; i += 1
    for t in CARD_TYPES:
        v[i] = 1.0 if t in feat.types else 0.0; i += 1
    v[i] = 1.0 if feat.is_basic else 0.0; i += 1
    v[i] = feat.power / 10.0; i += 1
    v[i] = feat.toughness / 10.0; i += 1
    v[i] = 1.0 if feat.has_alt_cost else 0.0; i += 1
    v[i] = feat.cmc2 / 10.0; i += 1
    v[i] = feat.generic2 / 10.0; i += 1
    for c in COLORS_C:
        v[i] = feat.pips2.get(c, 0); i += 1
    for c in COLORS_C:
        v[i] = feat.hybrid_pips.get(c, 0); i += 1
    for t in CARD_TYPES:
        v[i] = 1.0 if t in feat.types2 else 0.0; i += 1
    v[i] = 1.0 if feat.from_hand_both else 0.0; i += 1
    v[i] = 1.0 if feat.back_not_from_hand else 0.0; i += 1
    assert i == STRUCTURED_DIM
    return v


class CardFeatureTable:
    """name -> CardFeatures / structured vector / copy limit, parsed once from the catalog.

    Double-faced, split, and adventure cards are keyed in the catalog as ``"Front // Back"``, but
    external card lists (Forge edition files, decklists) name only the front face. ``resolve_name``
    bridges that gap: it maps a bare front-face name to its full canonical catalog key, so lookups
    against those sources don't silently miss ~870+ cards in the catalog.

    Those same ~870+ cards' cost data is unreliable straight from ``catalog.json`` (missing
    entirely for transform/modal DFCs, and the Aftermath keyword isn't exposed at all), so this
    also loads Forge's own card files (``cardsfolder_zip``) once at construction to fill in
    accurate per-face costs -- see ``load_multiface_costs``/``_apply_multiface_cost``. Pass
    ``cardsfolder_zip=None`` to skip this (those cards fall back to cmc=0, has_alt_cost=False).
    """

    def __init__(
        self,
        catalog_path: Path,
        basic_copy_limit: int = BASIC_LAND_COPY_LIMIT,
        cardsfolder_zip: Path | None = DEFAULT_CARDSFOLDER_ZIP,
    ) -> None:
        cards = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        self._by_name: dict[str, CardFeatures] = {}
        self._vec_by_name: dict[str, np.ndarray] = {}
        self._front_face_alias: dict[str, str] = {}

        multiface: dict[str, list[dict]] = {}
        if cardsfolder_zip is not None:
            import zipfile
            try:
                multiface = load_multiface_costs(cardsfolder_zip)
            except (OSError, zipfile.BadZipFile) as exc:
                # WARN, do not swallow. An empty multiface map is not a degraded feature table, it is
                # a WRONG one: 17 of the 49 slots (has_alt_cost, cmc2, generic2, pips2[6], types2[7])
                # go to zero for every split/modal/adventure card while STRUCTURED_DIM stays 49, so
                # every shape check passes, every checkpoint loads, and the nets quietly train on
                # cost data that says an Adventure has no second face. Silence here is how a wrong
                # Forge path becomes a silently wrong model.
                print(f"[card_features] WARNING: could not read card scripts at {cardsfolder_zip} "
                      f"({exc}); {len(MULTIFACE_SLOT_NAMES)} multiface feature slots will be ZERO "
                      f"for every card. Check FORGE_HOME (see tools/forge_paths.py).", flush=True)
                multiface = {}
            else:
                if not multiface:
                    print(f"[card_features] WARNING: {cardsfolder_zip} yielded NO multiface cards. "
                          f"Expected ~700+; multiface feature slots will be zero.", flush=True)

        for c in cards:
            nm = c.get("name")
            seg = c.get("segment", "")
            if not nm:
                continue
            feat = parse_segment(nm, seg, basic_copy_limit=basic_copy_limit)
            feat.from_hand_both = bool(c.get("from_hand_both"))
            feat.back_not_from_hand = bool(c.get("back_not_from_hand"))
            faces = multiface.get(nm)
            if faces:
                _apply_multiface_cost(feat, faces)
            self._by_name[nm] = feat
            self._vec_by_name[nm] = feature_vector(feat)
            if " // " in nm:
                front = nm.split(" // ", 1)[0]
                self._front_face_alias.setdefault(front, nm)
        self.dim = STRUCTURED_DIM

    def resolve_name(self, name: str) -> str | None:
        """Canonical catalog key for ``name``, or None if it doesn't match anything (exact name,
        or the front face of a "Front // Back" double-faced/split/adventure card)."""
        if name in self._by_name:
            return name
        return self._front_face_alias.get(name)

    def features(self, name: str) -> CardFeatures | None:
        resolved = self.resolve_name(name)
        return self._by_name.get(resolved) if resolved else None

    def vector(self, name: str) -> np.ndarray:
        resolved = self.resolve_name(name)
        v = self._vec_by_name.get(resolved) if resolved else None
        return v if v is not None else np.zeros(STRUCTURED_DIM, dtype=np.float32)

    def copy_limit(self, name: str) -> int:
        feat = self.features(name)
        return feat.copy_limit if feat else DEFAULT_COPY_LIMIT
