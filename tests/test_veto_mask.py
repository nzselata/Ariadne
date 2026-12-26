"""Does a masked option (cand_flags bit 2, NetAgent.resampleMasked) really leave every consumer's softmax?

The actor drew its pick from the policy renormalised without the vetoed options and recorded mu over that set; a reader
that kept them in cand_mask would hand the trainer a different distribution from the one mu is over, and the
importance ratio would be wrong on exactly the rows the mask exists for. Reads a real corpus (chosen by property) and
plants the flag in memory.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, ".")


def _corpus():
    import json
    from mtg_az.candidate_layout import cand_feat_dim
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.rnad_corpus import RnadCorpus
    for fmt in sorted(Path("data/az").glob("c_*_g000/format.json")):
        f = json.loads(fmt.read_text(encoding="utf8"))
        if f.get("layout_hash") == LAYOUT_HASH and f.get("cand_feat_dim") == cand_feat_dim():
            return RnadCorpus(fmt.parent, expect_layout_hash=LAYOUT_HASH)
    pytest.skip("no corpus on disk matches the current layout")


def test_bit2_masks_the_option_and_never_the_pick():
    c = _corpus()
    rows = np.flatnonzero(c.n_cand >= 3)[:64]
    if len(rows) < 2:
        pytest.skip("no row with three candidates")
    flags = np.array(c._raw["cand_flags"])
    off = c.cand_off[rows].astype(np.int64)
    chosen = c.chosen[rows].astype(np.int64)
    other = np.where(chosen == 0, 1, 0)
    if c.cand_ix is not None:
        pytest.skip("a collapsed corpus re-indexes candidates; the plant below addresses raw slots")
    flags[off + other] |= 4                       # a non-chosen option masked
    flags[off[0] + chosen[0]] |= 4                # and, on one row, the pick itself flagged (a writer bug)
    c._raw["cand_flags"] = flags
    b = next(c.iter_batches(rows, len(rows), shuffle=False))
    i = np.arange(len(rows))
    assert (b.cand_mask[i, other] == 0).all(), "a bit-2 option stayed in the softmax"
    assert (b.cand_mask[i, chosen] == 1).all(), "the recorded pick was masked"
    # bits 0 and 1 still read as before: the flag is invisible to the features
    assert np.array_equal(b.cand_owned[i, other], (flags[off + other] & 1).astype(np.float32))
    assert np.array_equal(b.cand_is_player[i, other], ((flags[off + other] >> 1) & 1).astype(np.float32))
