"""The encoder layout must be describable, and the description must not drift from the code.

This is what the Java encoder and `layout_hash` are held to. The failure it exists to prevent: a Java encoder sat
at 4 zones / 10 scalars while Python moved to 6 zones plus per-card features, so every in-JVM
evaluation was silently computing a different function than the trained net. There was no artifact
that could have caught it, because the layout was only ever written down in comments.

The tests are cheap and the failure they catch is not: a slot inserted rather than appended
redefines every slot after it, and nothing downstream errors -- shapes still match and the values
are still plausible floats.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.encoding import (CARD_FEAT_DIM, CARD_FEAT_FLAG_SLOTS, CARD_FEAT_SLOT_NAMES,  # noqa: E402
                             KEYWORD_SLOT_START, SCALAR_DIM, SCALAR_SLOT_NAMES)


def test_every_slot_has_a_name():
    assert len(SCALAR_SLOT_NAMES) == SCALAR_DIM
    assert len(CARD_FEAT_SLOT_NAMES) == CARD_FEAT_DIM


def test_names_are_unique():
    """A name is an identity: two slots sharing one makes the spec unable to address either."""
    assert len(set(SCALAR_SLOT_NAMES)) == len(SCALAR_SLOT_NAMES)
    assert len(set(CARD_FEAT_SLOT_NAMES)) == len(CARD_FEAT_SLOT_NAMES)


def test_keyword_block_starts_where_the_constant_says():
    """KEYWORD_SLOT_START is read elsewhere, so an inserted slot would shift the keyword block and
    silently redefine all eight flags. The layout is append-only precisely to stop that."""
    assert CARD_FEAT_SLOT_NAMES.index("kw_deathtouch") == KEYWORD_SLOT_START


def test_packed_flag_slots_are_actually_flags():
    """Cross-check the packed codec against the names, which are independent descriptions of the
    same slots. Every slot the codec stores as a BIT must be one the names call a boolean --
    rarity one-hots and keyword flags qualify; power and counters do not."""
    quantities = {"power", "toughness", "damage", "host_slot", "counters", "n_blockers",
                  "blockers_power", "blockers_toughness", "n_attached", "n_attached_hostile",
                  "exiled_by_slot", "exiled_by_zone"}
    for i in CARD_FEAT_FLAG_SLOTS:
        assert CARD_FEAT_SLOT_NAMES[i] not in quantities, (
            f"slot {i} ({CARD_FEAT_SLOT_NAMES[i]}) is packed as a BIT but its name says it carries "
            f"a quantity; one of the two is wrong and the packed corpus would be lossy")


def test_generated_layout_is_not_stale():
    """data/encoder_layout.json is the input to the Java port and to layout_hash. If it no longer
    matches encoding.py, every checkpoint and corpus built against the old hash is unreadable --
    so this fails loudly rather than letting the two drift apart quietly."""
    r = subprocess.run([sys.executable, "-m", "tools.gen_encoder_layout", "--check"],
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, (
        f"encoder layout spec is stale or missing:\n{r.stdout}\n{r.stderr}\n"
        f"regenerate with: .venv\\Scripts\\python.exe -m tools.gen_encoder_layout --write")


# ---------------------------------------------------------------------------
# layout_hash: stamped on save, REFUSED on load
# ---------------------------------------------------------------------------
# The guard has to be shown to BITE. A check that has never been observed failing is indisputable
# evidence of nothing, and this one protects against a failure whose signature is silence: correct
# shapes, plausible outputs, a different function.

def test_hash_is_stable_and_covers_meaning_not_formatting():
    from mtg_az.layout import build, layout_hash
    a = build()
    assert layout_hash(a) == layout_hash(build())          # deterministic
    b = build()
    b["scalars"]["base_prefix"] = 999                       # a LABEL, not a meaning
    assert layout_hash(b) == layout_hash(a), (
        "the hash moved for a cosmetic field; a hash that cries wolf gets bypassed")
    c = build()
    c["scalars"]["slots"][0] = "renamed_slot"               # a MEANING
    assert layout_hash(c) != layout_hash(a), "renaming a slot must move the hash"
    d = build()
    d["card_features"]["packed"]["quant_bias"] = 7          # the codec is part of the layout
    assert layout_hash(d) != layout_hash(a), "a codec change must move the hash"


def test_a_moved_slot_changes_the_hash():
    """The planted defect: an off-by-one in ONE slot. This is the August failure in miniature --
    the Java encoder had a shifted layout and nothing raised."""
    from mtg_az.layout import build, layout_hash
    base = build()
    shifted = build()
    s = shifted["card_features"]["slots"]
    s.insert(5, "inserted_slot")                            # shifts everything after it
    s.pop()
    assert layout_hash(shifted) != layout_hash(base)


def test_checkpoint_with_a_different_layout_is_refused(tmp_path):
    import torch
    from mtg_az.layout import LAYOUT_HASH, LayoutMismatch
    from mtg_az.net_io import load_payload

    bad = tmp_path / "bad.pt"
    torch.save({"layout_hash": "deadbeefdeadbeef", "model_state_dict": {}}, bad)
    try:
        load_payload(bad, "cpu")
    except LayoutMismatch:
        pass
    else:
        raise AssertionError("a checkpoint from a different encoder layout was ACCEPTED; the "
                             "weights address feature slots by position, so this loads a net that "
                             "silently computes a different function")

    ok = tmp_path / "ok.pt"
    torch.save({"layout_hash": LAYOUT_HASH, "model_state_dict": {}}, ok)
    load_payload(ok, "cpu")                                 # must not raise


def test_legacy_checkpoint_without_a_hash_still_loads(tmp_path):
    """Deliberate asymmetry: absent is WARNED, mismatched is REFUSED. Every checkpoint predating
    2026-09-04 is absent, and a guard whose first act is to break the working tree gets deleted
    rather than fixed."""
    import torch
    from mtg_az.net_io import load_payload
    old = tmp_path / "old.pt"
    torch.save({"model_state_dict": {}}, old)
    load_payload(old, "cpu")

