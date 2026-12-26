"""The encoder layout, as data, and its hash — ONE definition, importable from the library.

Lives here rather than in `tools/` because both sides of the contract need it: the trainer stamps
`layout_hash` into every checkpoint it writes, and `net_io` REFUSES a checkpoint whose hash does not
match the encoder that is about to run. A tool cannot be a dependency of the library, and two copies
of the hash function would defeat the point of having one.

*** WHAT THIS PREVENTS, and it has already happened here. ***
On 2026-08-01 a Java encoder sat at 4 zones / 10 scalars while Python moved to 6 zones plus per-card
features, so every in-JVM evaluation silently computed a different function than the trained net.
Nothing raised: shapes matched and the values were plausible floats. The same class of failure is
available to any consumer that reads a checkpoint -- and the Java encoder
doubles the number of implementations that must agree.

THE HASH COVERS MEANING, NOT FORMATTING. It digests the ordered slot names, the packed codec's
flag/quantity assignment, the structural widths and the vocabularies. Renaming a slot or inserting
one changes it; reflowing a file or reordering JSON keys does not. That distinction is what makes it
safe to refuse a load on -- a hash that changes for cosmetic reasons trains everyone to bypass the
check, which is worse than not having one.
"""
from __future__ import annotations

import hashlib
import json

from mtg_az import encoding as E


def build() -> dict:
    """The layout as plain data. Every value is read from `encoding`; nothing is transcribed."""
    return {
        "scalars": {
            "dim": E.SCALAR_DIM,
            # The first 28 are the base prefix; the rest is two one-hots plus three format flags.
            # `encoding` asserts that decomposition, so this is a label, not a second claim.
            "base_prefix": 28,
            "slots": list(E.SCALAR_SLOT_NAMES),
        },
        "card_features": {
            "dim": E.CARD_FEAT_DIM,
            "keyword_slot_start": E.KEYWORD_SLOT_START,
            "slots": list(E.CARD_FEAT_SLOT_NAMES),
            # The packed codec is PART OF THE LAYOUT: a reader that unpacks with different flag or
            # quantity slots produces different numbers from identical bytes.
            "packed": {
                "packed_dim": E.CARD_FEAT_PACKED_DIM,
                "flag_slots": list(E.CARD_FEAT_FLAG_SLOTS),
                "quant_slots": list(E.CARD_FEAT_QUANT_SLOTS),
                "quant_denom": {str(k): v for k, v in sorted(E.CARD_FEAT_QUANT_DENOM.items())},
                "quant_bias": E.CARD_FEAT_QUANT_BIAS,
            },
        },
        "zones": {"num_zones": E.NUM_ZONES, "max_cards": E.MAX_CARDS},
        "card_edges": {"max_card_edges": E.MAX_CARD_EDGES},
        "library": {"max_lib_cards": E.MAX_LIB_CARDS},
        "candidates": {"max_candidates": E.MAX_CANDIDATES, "max_actions": E.MAX_ACTIONS},
        "format_pool": {"max_format_cards": E.MAX_FORMAT_CARDS},
        "vocabularies": {
            "phases": list(E.PHASE_NAMES),
            "decision_types": list(E.DECISION_TYPES),
            "mana_colors": list(E.MANA_COLORS),
            "floating_colors": list(E.FLOATING_COLORS),
        },
    }


def layout_hash(layout: dict | None = None) -> str:
    """A stable 16-hex digest of the layout's MEANING. See the module docstring."""
    layout = build() if layout is None else layout
    material = {
        "scalars": layout["scalars"]["slots"],
        "card_features": layout["card_features"]["slots"],
        "card_features_packed": [
            layout["card_features"]["packed"]["flag_slots"],
            layout["card_features"]["packed"]["quant_slots"],
            sorted(layout["card_features"]["packed"]["quant_denom"].items()),
            layout["card_features"]["packed"]["quant_bias"],
        ],
        "widths": [
            layout["zones"]["num_zones"], layout["zones"]["max_cards"],
            layout["card_edges"]["max_card_edges"], layout["library"]["max_lib_cards"],
            layout["candidates"]["max_candidates"], layout["candidates"]["max_actions"],
            layout["format_pool"]["max_format_cards"],
        ],
        "vocabularies": layout["vocabularies"],
    }
    blob = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


LAYOUT_HASH = layout_hash()


class LayoutMismatch(RuntimeError):
    """A stored artifact was built against a different encoder layout than the one running."""


def check(stored: str | None, *, what: str, path: str = "") -> None:
    """Refuse an artifact whose layout does not match the running encoder.

    `stored is None` means an artifact from before this check existed. That is WARNED, not refused:
    every checkpoint and corpus predating 2026-09-04 is in that state, and hard-failing them would
    make the check's first act to break the working tree -- which is how a guard gets deleted rather
    than fixed. A stored hash that DISAGREES is a hard error, because the artifact demonstrably
    describes a different function than the one about to run.
    """
    if stored is None:
        print(f"[layout] WARNING: {what}{' ' + path if path else ''} carries no layout_hash "
              f"(pre-2026-09-04). It cannot be checked against the running encoder "
              f"({LAYOUT_HASH}); if it was built at a different layout, every number it produces "
              f"is quietly wrong.")
        return
    if stored != LAYOUT_HASH:
        raise LayoutMismatch(
            f"{what}{' ' + path if path else ''} was built at encoder layout {stored}, but the "
            f"running encoder is {LAYOUT_HASH}. These are different functions: the slot meanings "
            f"moved, so the stored weights or rows address the wrong features. Rebuild the "
            f"artifact, or check out the code that produced it. "
            f"(`python -m tools.gen_encoder_layout` prints the current layout.)")


def spec_text(layout: dict | None = None) -> str:
    """The layout as a CANONICAL TEXT FILE, one fact per line.

    *** THIS IS THE PYTHON-TO-JAVA CONTRACT, and it is text on purpose. ***
    The JSON form is for humans and for Python. Java has no JSON parser available (`JsonUtil` is a
    regex extractor; the only gson on the Forge jar is Sentry's vendored copy), and hashing
    "canonical JSON" identically in two languages is a trap -- key order, separators and number
    formatting all have to agree, and a mismatch shows up as a spurious failure that teaches people
    to disable the check.

    A line-based file removes all of that: Java reads it with a BufferedReader and compares its own
    compiled-in constants line for line. Same bytes, same meaning, no serialiser in the loop.

    Format: `<section>	<index>	<name>` for slots, `<section>	<key>	<value>` for widths.
    """
    L = build() if layout is None else layout
    out: list[str] = []
    for i, n in enumerate(L["scalars"]["slots"]):
        out.append(f"scalar	{i}	{n}")
    for i, n in enumerate(L["card_features"]["slots"]):
        out.append(f"card_feat	{i}	{n}")
    for k in ("num_zones", "max_cards"):
        out.append(f"width	{k}	{L['zones'][k]}")
    out.append(f"width	max_card_edges	{L['card_edges']['max_card_edges']}")
    out.append(f"width	max_lib_cards	{L['library']['max_lib_cards']}")
    for k in ("max_candidates", "max_actions"):
        out.append(f"width	{k}	{L['candidates'][k]}")
    out.append(f"width	max_format_cards	{L['format_pool']['max_format_cards']}")
    out.append(f"width	card_feat_packed_dim	{L['card_features']['packed']['packed_dim']}")
    out.append(f"width	quant_bias	{L['card_features']['packed']['quant_bias']}")
    for i in L["card_features"]["packed"]["flag_slots"]:
        out.append(f"packed_flag	{i}	1")
    for i in L["card_features"]["packed"]["quant_slots"]:
        out.append(f"packed_quant	{i}	{L['card_features']['packed']['quant_denom'][str(i)]}")
    for name, vocab in sorted(L["vocabularies"].items()):
        for i, v in enumerate(vocab):
            out.append(f"vocab_{name}	{i}	{v}")
    out.append(f"layout_hash	0	{layout_hash(L)}")
    return "\n".join(out) + "\n"
