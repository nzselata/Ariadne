"""Turn a corpus batch into the tensors `PolicyValueNet` actually takes.

The corpus stores card INDICES; the net takes EMBEDDED zones. This does the lookup and the concat,
on the device, so nothing dense crosses PCIe.

*** THE MATRIX MUST BE THE ONE THE CORPUS WAS GENERATED WITH. ***
`format.json` records `card_matrix` and `card_table.txt` repeats it. Training against a different
matrix silently changes what every card means -- the net would fit embeddings the actor never saw,
and nothing downstream would raise. That is the same class of failure as a layout drift, so it is
checked the same way: refused at load.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def load_card_matrix(path: str | Path) -> tuple[np.ndarray, str]:
    """Read an AZM1 matrix written by tools/export_card_matrix.py. Returns (rows x dim, sig)."""
    b = Path(path).read_bytes()
    if b[:4] != b"AZM1":
        raise ValueError("%s is not an AZM1 card matrix" % path)
    off = 4
    fields = []
    for _ in range(2):                      # matrix_sig, source label
        (n,) = struct.unpack_from("<i", b, off)
        off += 4
        fields.append(b[off:off + n].decode())
        off += n
    rows, dim = struct.unpack_from("<ii", b, off)
    off += 8
    arr = np.frombuffer(b, dtype="<f4", count=rows * dim, offset=off).reshape(rows, dim)
    # copy(): frombuffer is read-only and torch.as_tensor on it warns about undefined writes
    return np.array(arr, dtype=np.float32, copy=True), fields[0]


def load_local_to_global(card_table: str | Path) -> np.ndarray:
    """local card index -> global embedding row, from the corpus's own card_table.txt.

    The table is written per corpus because the LOCAL index space is per corpus: a run sees only
    the cards its decks contain (49 here against a 33k catalog), and the packed columns store the
    local index so they fit in int16.
    """
    rows = []
    for line in Path(card_table).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append(int(parts[1]))
    return np.asarray(rows, dtype=np.int64)


class NetFeed:
    """Holds the embedding matrix on device and assembles net inputs from a Batch."""

    def __init__(self, torch, device, corpus, matrix_path, card_table_path=None, same_index_path=None):
        """`same_index_path`: a SCORER reading a net through the matrix it was trained on, when that differs from the
        corpus's (another column layout over the same cards). Accepted only if that matrix's card index names every
        card of the corpus's card table at the same global id, so an id means the same card to both; never for
        training, where the matrix must be the one the actor played with."""
        # *** THE ALLOCATOR CAP IS APPLIED HERE, AT THE CHOKE POINT. *** Every GPU consumer of a corpus builds a feed
        # before its first batch; not every one reaches train_speed's compiled step first (a scorer never does, and a
        # trainer may score every row with another net before it compiles anything). A spill into system RAM there
        # crawls just as silently, so the cap cannot wait for the compile. Idempotent, and a no-op off CUDA.
        from mtg_az import train_speed
        train_speed.cap_gpu(device)
        mat, sig = load_card_matrix(matrix_path)
        want = corpus.fmt.get("card_matrix")
        table_path = Path(card_table_path or getattr(corpus, "card_table", corpus.dir / "card_table.txt"))
        if want and sig != want and same_index_path is not None:
            index = {}
            for line in Path(same_index_path).read_text(encoding="utf-8", errors="replace").splitlines():
                if line and not line.startswith("#"):
                    i, name = line.split("\t", 1)
                    index[int(i)] = name.strip().strip('"').lower()
            for line in table_path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split("\t")
                if line.startswith("#") or len(parts) < 3 or not parts[2].strip():
                    continue
                if index.get(int(parts[1])) != parts[2].strip().lower():
                    raise ValueError("card index %s names global id %s %r, the corpus's card table %r: the two "
                                     "matrices do not share an index" % (same_index_path, parts[1],
                                                                         index.get(int(parts[1])), parts[2].strip()))
            want = sig
        if want and sig != want:
            raise ValueError(
                "card matrix %s != the one this corpus was generated with (%s). Training against a "
                "different matrix silently changes what every card MEANS: the net would fit "
                "embeddings the actor never saw and nothing downstream would raise."
                % (sig, want))
        table = Path(card_table_path or getattr(corpus, "card_table", corpus.dir / "card_table.txt"))
        self.local_to_global = torch.as_tensor(load_local_to_global(table), device=device)
        self.matrix = torch.as_tensor(mat, device=device)
        self.card_dim = self.matrix.shape[1]
        self.corpus = corpus
        self.torch = torch
        self.device = device

    def embed(self, local_idx):
        """(..., ) local indices -> (..., card_dim). Out-of-range folds to the pad row 0."""
        g = self.local_to_global[local_idx.clamp(min=0, max=len(self.local_to_global) - 1)]
        return self.matrix[g.clamp(min=0, max=self.matrix.shape[0] - 1)]

    def zones(self, d: dict):
        """(B, num_zones, max_cards, card_dim + card_feat_dim + 1), assembled on device: the last channel is each slot's
        weight (1 + zone_h; PolicyValueNet strips it), as the library block carries its own."""
        c = self.corpus
        b = d["zone_slot"].shape[0]
        emb = self.embed(d["zone_slot"])                       # (B, slots, card_dim)
        h = d["zone_h"] if "zone_h" in d else self.torch.zeros(d["zone_slot"].shape, device=emb.device)
        z = self.torch.cat([emb, d["zone_feat"], (1.0 + h).unsqueeze(-1)], dim=-1)      # (B, slots, dim+feat+1)
        return z.view(b, int(c.fmt["num_zones"]), int(c.fmt["max_cards"]), -1)

    def lib_zones(self, d: dict):
        """The library block. Its features are all zero BY DEFINITION -- a card nobody can see has
        no observable state -- so only identity is embedded and the feature half stays zeros."""
        c = self.corpus
        b = d["lib_card"].shape[0]
        emb = self.embed(d["lib_card"])
        # A TAIL slot (its zone's last): the probability-weighted mean of the tail cards' vectors, exactly the input
        # the Java actor projected (Net.applyLibTail). Rows without a tail keep their card. The opponent's unseen pool
        # is library zone 1 in every view; the estimate_hand view's hand zone is zone 2.
        L = int(c.fmt["max_lib_cards"])
        for key, zone in (("lib_tail", 1), ("hand_tail", 2)):
            if key + "_idx" not in d:
                continue
            ti, tp = d[key + "_idx"], d[key + "_p"]
            has = ti[:, 0] >= 0
            if bool(has.any()):
                te = self.embed(ti.clamp(min=0)) * (tp * (ti >= 0)).unsqueeze(-1)     # (B, T, dim)
                emb = emb.clone()
                emb[has, zone * L + L - 1] = te.sum(dim=1)[has]
        pad = self.torch.zeros(emb.shape[:-1] + (c.card_feat_dim,), device=emb.device)
        # *** THE SLOT WEIGHT RIDES AS ONE TRAILING CHANNEL, WHICH PolicyValueNet STRIPS. *** Every consumer that
        # builds library zones here then gets the weights with no argument to forget -- a missing conditioning
        # input would pool unweighted and give plausible, wrong numbers. Weight = 1 + h (the corpus's lib_w).
        h = d["lib_h"] if "lib_h" in d else self.torch.zeros(emb.shape[:-1], device=emb.device)
        z = self.torch.cat([emb, pad, (1.0 + h).unsqueeze(-1)], dim=-1)
        return z.view(b, int(c.fmt["num_lib_zones"]), int(c.fmt["max_lib_cards"]), -1)

    def _table(self):
        """The embedding row of every local card id, resolved exactly as embed() resolves one."""
        t = getattr(self, "_card_rows", None)
        if t is None:
            t = self.matrix[self.local_to_global.clamp(min=0, max=self.matrix.shape[0] - 1)]
            self._card_rows = t
        return t

    def zone_slots(self, d: dict):
        """The zone block as card ids (network.CardSlots): what zones(d) encodes, without the dense tensor."""
        from mtg_az.network import CardSlots
        c = self.corpus
        b = d["zone_slot"].shape[0]
        z, m = int(c.fmt["num_zones"]), int(c.fmt["max_cards"])
        h = d["zone_h"] if "zone_h" in d else self.torch.zeros(d["zone_slot"].shape, device=d["zone_slot"].device)
        return CardSlots(idx=d["zone_slot"].view(b, z, m), table=self._table(),
                         feat=d["zone_feat"].view(b, z, m, -1), weight=(1.0 + h).view(b, z, m))

    def lib_slots(self, d: dict):
        """The library block as card ids (network.CardSlots): what lib_zones(d) encodes, without the dense tensor --
        the same slots, tails and weights."""
        from mtg_az.network import CardSlots
        c = self.corpus
        b = d["lib_card"].shape[0]
        nz, L = int(c.fmt["num_lib_zones"]), int(c.fmt["max_lib_cards"])
        vecs, pos, has = [], [], []
        for key, zone in (("lib_tail", 1), ("hand_tail", 2)):
            if key + "_idx" not in d:
                continue
            ti, tp = d[key + "_idx"], d[key + "_p"]
            vecs.append((self.embed(ti.clamp(min=0)) * (tp * (ti >= 0)).unsqueeze(-1)).sum(dim=1))
            pos.append(zone * L + L - 1)
            has.append(ti[:, 0] >= 0)
        h = d["lib_h"] if "lib_h" in d else self.torch.zeros(d["lib_card"].shape, device=self.device)
        tails = {}
        if vecs:
            tails = dict(tail_vec=self.torch.stack(vecs, 1),
                         tail_pos=self.torch.as_tensor(pos, device=d["lib_card"].device),
                         tail_has=self.torch.stack(has, 1))
        return CardSlots(idx=d["lib_card"].view(b, nz, L), table=self._table(),
                         weight=(1.0 + h).view(b, nz, L), **tails)

    def card_edges(self, d: dict):
        """(B, max_card_edges, cols) attachment/exile edges for encode_state, padding rows set to -1.

        *** A PADDING ROW IS NOT AN EDGE. *** The corpus pads each row's edge list with zeros, and (0, 0, 0, 0, 0) is an
        in-range edge from zone 0 slot 0 to itself: fed as-is it would deliver a real message every row. -1 fails the
        net's range check, so the row is dropped, as the Java actor never sees it at all (it receives numEdges rows)."""
        e = d["edges"].clone()
        idx = self.torch.arange(e.shape[1], device=e.device).unsqueeze(0)
        e[idx >= d["n_edges"].unsqueeze(1)] = -1
        return e

    # ---- the VALUE-ONLY path. One definition, so every pass that reads V and never a logit (a value fit, a label
    # pass over every row, a trunk cache) ships the same inputs the policy path does minus the candidate blocks.

    def value_batch(self, b) -> dict:
        """Batch `b` on this feed's device for a pass that reads no candidate: the three dense candidate feature
        blocks are the batch's biggest tensors (batch x widest row x feature width) and the trunk never reads them, so
        they are never built (`Batch.to_torch(candidates=False)`). Exact: nothing the trunk or value head reads
        changes."""
        return b.to_torch(self.torch, self.device, candidates=False)

    def trunk(self, net, d: dict):
        """(B, hidden) state encoding of a device batch, through the dense zones: the input the value head reads.
        Every conditioning input the policy path passes (scalars, library zones with their weights, card edges) is
        passed here too; leaving one out gives plausible, wrong values, not an error."""
        return net.encode_state(self.zones(d), d["scalars"], lib_zones=self.lib_zones(d), card_edges=self.card_edges(d))

    def values(self, net, b):
        """(B,) V of every row of Batch `b` under `net`'s value head, without the candidate blocks. Identical to the
        value `train_rnad.heads` returns for the same rows, bit for bit; a test holds it to that."""
        return net.value_head(self.trunk(net, self.value_batch(b))).squeeze(-1)

    def candidate_args(self, d: dict) -> dict:
        """The keyword arguments `PolicyValueNet.score_candidates` takes for this batch."""
        return {
            "embedding_matrix": self.matrix,
            "primary_idx": self.local_to_global[d["cand_primary"].clamp(min=0)],
            "primary_feat": d["cand_pfeat"],
            "secondary_idx": self.local_to_global[d["cand_secondary"].clamp(min=0)],
            "secondary_is_player": d["cand_is_player"],
            "secondary_owned": d["cand_owned"],
            "secondary_feat": d["cand_sfeat"],
            "candidate_mask": d["cand_mask"],
            "cand_feat": d["cand_feat"],
        }
