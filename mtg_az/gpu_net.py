"""The Java actor's gameplay net (forge.azbridge.Net), evaluated on the GPU for a batch of boards.

Built from the SAME exported weights file (AZW1) and card matrix (AZM1) the JVM loads, and computing the same
function Net.encodeTrunkInput -> runTrunk -> value head computes: per-slot card projection with the embedding half
precomputed per card row, mean-draw slots, the opponent library's tail slot, one round of typed message passing,
attention + sum pooling (library slots weighted), the trunk, and the value head's logit.

*** A BOARD'S RESULT MUST NOT DEPEND ON WHICH OTHER BOARDS SHARE ITS BATCH. ***
Rollout replays reproduce their base game bit for bit up to the deviation, and a fixed-seed run must repeat exactly.
A GPU kernel's summation order can change with the shape of the call, so every op a board passes through has a shape
fixed either by a global constant (CHUNK boards, ROWS projected slots per call, the edge/tail caps) or by that board's
own data alone (its mean-draw candidates). Nothing is reduced with atomics: edge aggregation and the tail mean are
batched matrix products over per-board padded tensors. torch.use_deterministic_algorithms is on as well. The
invariance is asserted by tests/test_gpu_net.py; any new op must keep it.

The value head's tanh / rank-logit choice and the solver delta head stay in Java; this returns the logit and, on
request, the trunk output they read.
"""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# Encoder constants (ZoneEncode): 8 zones x 20 slots, 2 library zones x 60 slots, the tail in the last library slot.
MAX_CARDS = 20
NUM_LIB_ZONES = 2
MAX_LIB_CARDS = 60
TAIL_SLOT = (NUM_LIB_ZONES - 1) * MAX_LIB_CARDS + MAX_LIB_CARDS - 1
EDGE_COLS = 5

# Fixed shapes. CHUNK boards per forward; ROWS projected card slots per projection call.
CHUNK = 16
ROWS = 1024
MAX_EDGES = 64          # per board; a board with more is refused rather than truncated
MAX_TAIL = 512          # tail cards per board; likewise refused past it
MAX_MEAN_DRAWS = 16     # mean-draw slots per board; likewise refused past it
INPUTS = ("zi", "zf", "zw", "li", "lw", "sc", "ed", "ev", "tr", "tp", "ht", "ms", "mv", "ml")


def read_weights(path: str | Path) -> tuple[dict[str, np.ndarray], str, str]:
    """An AZW1 file (tools/export_weights.py): ({name: array}, layout_hash, matrix_sig)."""
    b = Path(path).read_bytes()
    if b[:4] != b"AZW1":
        raise ValueError(f"{path} is not an AZW1 weights file")
    off = 4

    def pstr():
        nonlocal off
        (n,) = struct.unpack_from("<i", b, off)
        off += 4
        s = b[off:off + n].decode("utf-8")
        off += n
        return s

    layout, msig = pstr(), pstr()
    (nt,) = struct.unpack_from("<i", b, off)
    off += 4
    out = {}
    for _ in range(nt):
        name = pstr()
        (nd,) = struct.unpack_from("<i", b, off)
        off += 4
        dims = struct.unpack_from("<" + "i" * nd, b, off)
        off += 4 * nd
        cnt = int(np.prod(dims)) if nd else 1
        out[name] = np.frombuffer(b, dtype="<f4", count=cnt, offset=off).reshape(dims).copy()
        off += 4 * cnt
    if off != len(b):
        raise ValueError(f"{path}: {len(b) - off} trailing bytes after {nt} tensors")
    return out, layout, msig


def read_matrix(path: str | Path) -> tuple[np.ndarray, str]:
    """An AZM1 card matrix: (rows x dim float32, matrix_sig)."""
    b = Path(path).read_bytes()
    if b[:4] != b"AZM1":
        raise ValueError(f"{path} is not an AZM1 card matrix")
    off = 4
    fields = []
    for _ in range(2):
        (n,) = struct.unpack_from("<i", b, off)
        off += 4
        fields.append(b[off:off + n].decode("utf-8"))
        off += n
    rows, dim = struct.unpack_from("<ii", b, off)
    off += 8
    return np.frombuffer(b, dtype="<f4", count=rows * dim, offset=off).reshape(rows, dim).copy(), fields[0]


def file_digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Boards:
    """A batch of boards exactly as Java's encoder hands them to Net.

    zone_idx (n, Z*20) card-matrix rows, negative = no card; zone_feat (n, Z*20, F); zone_w (n, Z*20) or None;
    lib_idx (n, 2*60); lib_w
    (n, 2*60) slot weights (1 = one copy); scalars (n, S); edges: per board an (e, 5) int array
    [dst_zone, dst_slot, src_zone, src_slot, relation]; tails: per board None or (rows, p); mean_draws: per board a
    list of (flat zone slot, rows, p, feat (k, F)).
    """
    zone_idx: np.ndarray
    zone_feat: np.ndarray
    lib_idx: np.ndarray
    lib_w: np.ndarray
    scalars: np.ndarray
    edges: list = field(default_factory=list)
    tails: list = field(default_factory=list)
    mean_draws: list = field(default_factory=list)
    zone_w: np.ndarray | None = None     # (n, Z*20) zone slot weights (a collapsed zone's shared slots); None: all 1

    def __len__(self):
        return self.zone_idx.shape[0]


class GpuGameNet:
    """One exported gameplay net (policy pilot or solver value net) on the GPU."""

    def __init__(self, weights_path, matrix_path, device=None):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        w, self.layout_hash, wsig = read_weights(weights_path)
        mat, msig = read_matrix(matrix_path)
        if wsig != msig:
            raise ValueError(f"weights were exported against card matrix {wsig!r}, {matrix_path} is {msig!r}")
        self.weights_digest = file_digest(weights_path)
        self.matrix_digest = file_digest(matrix_path)
        d = self.device
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=d)
        self.card_dim = mat.shape[1]
        w0 = w["card_proj.0.weight"]
        self.pool = w0.shape[0]
        self.card_feat = w0.shape[1] - self.card_dim
        self.num_zones = w["zone_query"].shape[0]
        if w["lib_query"].shape[0] != NUM_LIB_ZONES:
            raise ValueError("library zone count differs from the encoder's")
        self.cp_w0f = T(w0[:, self.card_dim:])                          # feature half
        self.cp_b0 = T(w["card_proj.0.bias"])
        self.cp_w2 = T(w["card_proj.2.weight"])
        self.cp_b2 = T(w["card_proj.2.bias"])
        # The embedding half of layer 0, once per card row (Net.cardProjStatic): no bias, it belongs to the layer.
        mat_t = T(mat)
        self.static = mat_t @ T(w0[:, :self.card_dim]).t()              # (rows, pool)
        self.emb_l1 = mat_t.abs().sum(dim=1)                             # (rows,)
        self.n_rows = mat.shape[0]
        self.has_edges = "edge_proj.weight" in w
        if self.has_edges:
            self.edge_w = T(w["edge_proj.weight"])
            self.edge_rel = T(w["edge_rel_embed.weight"])
        self.zone_q = T(w["zone_query"])
        self.lib_q = T(w["lib_query"])
        self.query_ctx = T(w["query_ctx.weight"]) if "query_ctx.weight" in w else None
        # the library query's context (PolicyValueNet.lib_ctx): from [scalars, board attention blocks], per library zone
        self.lib_ctx = T(w["lib_ctx.weight"]) if "lib_ctx.weight" in w else None
        self.trunk = []
        li = 0
        while f"trunk.{2 * li}.weight" in w:
            self.trunk.append((T(w[f"trunk.{2 * li}.weight"]), T(w[f"trunk.{2 * li}.bias"])))
            li += 1
        self.hidden = self.trunk[0][0].shape[0]
        self.trunk_in = self.trunk[0][0].shape[1]
        self.scalar_dim = self.trunk_in - self.pool * (self.num_zones + NUM_LIB_ZONES) * 2
        self.val_w0, self.val_b0 = T(w["value_head.0.weight"]), T(w["value_head.0.bias"])
        self.val_w2, self.val_b2 = T(w["value_head.2.weight"]), T(w["value_head.2.bias"])
        # A library slot's features are zero by definition, so its projection is a function of the card row alone.
        self.lib_proj = self._project_rows(torch.arange(self.n_rows, device=d),
                                           torch.zeros(self.n_rows, self.card_feat, device=d))
        self.empty_card = self._finish(self.cp_b0.unsqueeze(0))[0]        # Net.emptyCard: projection of zeros

    # ------------------------------------------------------------------ card projection
    def _finish(self, mid):
        """Layer 0's pre-activation (bias included) -> the projected card."""
        return F.gelu(F.gelu(mid) @ self.cp_w2.t() + self.cp_b2)

    def _project_rows(self, rows, feat):
        """Projection of (row, features) pairs, in fixed ROWS-sized calls so a row's bits never depend on the others.
        rows < 0 or past the matrix is the unknown card: its embedding half is zero."""
        n = rows.shape[0]
        out = torch.empty(n, self.pool, device=self.device)
        ok = (rows >= 0) & (rows < self.n_rows)
        for s in range(0, n, ROWS):
            e = min(n, s + ROWS)
            r = torch.zeros(ROWS, dtype=torch.long, device=self.device)
            f = torch.zeros(ROWS, self.card_feat, device=self.device)
            m = torch.zeros(ROWS, dtype=torch.bool, device=self.device)
            r[:e - s] = rows[s:e].clamp(0, self.n_rows - 1)
            f[:e - s] = feat[s:e]
            m[:e - s] = ok[s:e]
            mid = f @ self.cp_w0f.t() + self.cp_b0 + self.static[r] * m.unsqueeze(1)
            out[s:e] = self._finish(mid)[:e - s]
        return out

    def _slot_mask(self, rows, feat):
        """Net.projectSlots' mask: L1 of the concatenated (embedding, features) row > 1e-6."""
        ok = (rows >= 0) & (rows < self.n_rows)
        l1 = feat.abs().sum(dim=-1) + torch.where(ok, self.emb_l1[rows.clamp(0, self.n_rows - 1)],
                                                  torch.zeros((), device=self.device))
        return l1 > 1e-6

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, b: Boards, want_hidden: bool = False):
        """(value_logit (n,), hidden (n, H) or None) for every board, in CHUNK-sized forwards.

        The whole request is packed on the host in one vectorised pass, moved to the device once, and synchronised
        once at the end: per-board Python work and per-chunk syncs would cost more than the arithmetic.
        """
        n = len(b)
        if b.scalars.shape[1] != self.scalar_dim:
            raise ValueError(f"got {b.scalars.shape[1]} scalars, the trunk expects {self.scalar_dim}")
        t = self._pack(b)
        N = t["zi"].shape[0]
        t.update(self._mean_draws(b, N))
        vals = torch.empty(N, device=self.device)
        hid = torch.empty(N, self.hidden, device=self.device) if want_hidden else None
        graph = self._graph() if self.device.type == "cuda" else None
        for s in range(0, N, CHUNK):
            sl = slice(s, s + CHUNK)
            if graph is None:
                v, h = self._core(*(t[k][sl] for k in INPUTS))
            else:
                g, ins, (v, h) = graph
                for k in INPUTS:
                    ins[k].copy_(t[k][sl])
                g.replay()
            vals[sl] = v
            if want_hidden:
                hid[sl] = h
        out_v = vals[:n].cpu().numpy()
        return out_v, (hid[:n].cpu().numpy() if want_hidden else None)

    def _pack(self, b: Boards) -> dict:
        """Every board's inputs as fixed-shape arrays, padded to a whole number of CHUNKs, on the device."""
        n = len(b)
        N = -(-n // CHUNK) * CHUNK
        ZS, LS, S, F = self.num_zones * MAX_CARDS, NUM_LIB_ZONES * MAX_LIB_CARDS, self.scalar_dim, self.card_feat

        def padded(a, fill, dtype):
            out = np.full((N,) + a.shape[1:], fill, dtype=dtype)
            out[:n] = a
            return out

        zi = padded(b.zone_idx, -1, np.int64)
        zf = padded(b.zone_feat, 0, np.float32)
        zw = padded(b.zone_w if b.zone_w is not None else np.ones(b.zone_idx.shape, np.float32), 1, np.float32)
        li = padded(b.lib_idx, -1, np.int64)
        lw = padded(b.lib_w, 1, np.float32)
        sc = padded(b.scalars, 0, np.float32)
        # ragged per-board lists -> (N, cap, ...) with a validity mask, without a Python loop over boards
        ed = np.zeros((N, MAX_EDGES, EDGE_COLS), dtype=np.int64)
        ev = np.zeros((N, MAX_EDGES), dtype=bool)
        if b.edges:
            cnt = np.array([0 if e is None else len(e) for e in b.edges], dtype=np.int64)
            if cnt.max(initial=0) > MAX_EDGES:
                raise ValueError(f"{cnt.max()} edges exceeds MAX_EDGES={MAX_EDGES}")
            if cnt.sum():
                flat = np.concatenate([np.asarray(e, dtype=np.int64).reshape(-1, EDGE_COLS) for e in b.edges
                                       if e is not None and len(e)])
                owner = np.repeat(np.arange(n), cnt)
                pos = np.arange(len(flat)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                ed[owner, pos] = flat
                Z, C = self.num_zones, MAX_CARDS
                ev[owner, pos] = ((flat[:, 0] >= 0) & (flat[:, 0] < Z) & (flat[:, 2] >= 0) & (flat[:, 2] < Z)
                                  & (flat[:, 1] >= 0) & (flat[:, 1] < C) & (flat[:, 3] >= 0) & (flat[:, 3] < C))
        tr = np.full((N, MAX_TAIL), -1, dtype=np.int64)
        tp = np.zeros((N, MAX_TAIL), dtype=np.float32)
        ht = np.zeros(N, dtype=bool)
        if b.tails:
            cnt = np.array([0 if t is None else len(t[0]) for t in b.tails], dtype=np.int64)
            if cnt.max(initial=0) > MAX_TAIL:
                raise ValueError(f"a tail of {cnt.max()} cards exceeds MAX_TAIL={MAX_TAIL}")
            ht[:n] = [t is not None for t in b.tails]
            if cnt.sum():
                rows = np.concatenate([np.asarray(t[0], dtype=np.int64) for t in b.tails if t is not None and len(t[0])])
                ps = np.concatenate([np.asarray(t[1], dtype=np.float32) for t in b.tails if t is not None and len(t[0])])
                owner = np.repeat(np.arange(n), cnt)
                pos = np.arange(len(rows)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                tr[owner, pos] = rows
                tp[owner, pos] = ps
        # Two host-to-device copies (one int64 buffer, one float32), then views: each copy has a fixed cost.
        ints = {"zi": zi, "li": li, "ed": ed, "ev": ev, "tr": tr, "ht": ht}
        flts = {"zf": zf, "zw": zw, "lw": lw, "sc": sc, "tp": tp}
        ib = torch.from_numpy(np.concatenate([a.astype(np.int64, copy=False).ravel() for a in ints.values()]))
        fb = torch.from_numpy(np.concatenate([a.ravel() for a in flts.values()]))
        ib, fb = ib.to(self.device), fb.to(self.device)
        out, o = {}, 0
        for k, a in ints.items():
            v = ib[o:o + a.size].view(a.shape)
            out[k] = v.bool() if a.dtype == bool else v
            o += a.size
        o = 0
        for k, a in flts.items():
            out[k] = fb[o:o + a.size].view(a.shape)
            o += a.size
        return out

    def _graph(self):
        """The CHUNK forward captured as a CUDA graph: (graph, static inputs, static outputs). Replaying it launches
        the same kernels on the same shapes with no per-kernel host cost."""
        if getattr(self, "_g", None) is None:
            d, P, ZS = self.device, self.pool, self.num_zones * MAX_CARDS
            LS = NUM_LIB_ZONES * MAX_LIB_CARDS
            ins = {"zi": torch.full((CHUNK, ZS), -1, dtype=torch.long, device=d),
                   "zf": torch.zeros(CHUNK, ZS, self.card_feat, device=d),
                   "zw": torch.ones(CHUNK, ZS, device=d),
                   "li": torch.full((CHUNK, LS), -1, dtype=torch.long, device=d),
                   "lw": torch.ones(CHUNK, LS, device=d),
                   "sc": torch.zeros(CHUNK, self.scalar_dim, device=d),
                   "ed": torch.zeros(CHUNK, MAX_EDGES, EDGE_COLS, dtype=torch.long, device=d),
                   "ev": torch.zeros(CHUNK, MAX_EDGES, dtype=torch.bool, device=d),
                   "tr": torch.full((CHUNK, MAX_TAIL), -1, dtype=torch.long, device=d),
                   "tp": torch.zeros(CHUNK, MAX_TAIL, device=d),
                   "ht": torch.zeros(CHUNK, dtype=torch.bool, device=d),
                   "ms": torch.zeros(CHUNK, MAX_MEAN_DRAWS, dtype=torch.long, device=d),
                   "mv": torch.zeros(CHUNK, MAX_MEAN_DRAWS, self.pool, device=d),
                   "ml": torch.zeros(CHUNK, MAX_MEAN_DRAWS, dtype=torch.bool, device=d)}
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._core(*(ins[k] for k in INPUTS))
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._core(*(ins[k] for k in INPUTS))
            self._g = (g, ins, out)
        return self._g

    def _mean_draws(self, b: Boards, N: int) -> dict:
        """Mean-draw slots as fixed-shape tensors: per board up to MAX_MEAN_DRAWS (flat slot, projected mean vector,
        live). Each vector is computed with shapes set by its own candidates alone."""
        d = self.device
        ms = torch.zeros(N, MAX_MEAN_DRAWS, dtype=torch.long, device=d)
        mv = torch.zeros(N, MAX_MEAN_DRAWS, self.pool, device=d)
        ml = torch.zeros(N, MAX_MEAN_DRAWS, dtype=torch.bool, device=d)
        out = {"ms": ms, "mv": mv, "ml": ml}
        if not b.mean_draws:
            return out
        for j, lst in enumerate(b.mean_draws):
            if lst and len(lst) > MAX_MEAN_DRAWS:
                raise ValueError(f"{len(lst)} mean-draw slots exceeds MAX_MEAN_DRAWS={MAX_MEAN_DRAWS}")
            for i, (slot, rows, p, feat) in enumerate(lst or ()):
                rt = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=d)
                ft = torch.as_tensor(np.asarray(feat, dtype=np.float32).reshape(len(rows), -1), device=d)
                pt = torch.as_tensor(np.asarray(p, dtype=np.float32), device=d)
                m = self._slot_mask(rt, ft)
                wsum = (pt * m).sum()
                proj = self._project_rows(rt, ft)
                vec = ((pt * m / wsum.clamp(min=1e-30)).unsqueeze(1) * proj).sum(dim=0)
                ms[j, i] = int(slot)
                mv[j, i] = vec
                ml[j, i] = wsum > 0                           # applied only when some candidate is a real card
        return out

    def _core(self, zi, zf, zw, li, lw, sc, ed, ev, tr, tp, ht, ms, mv, ml):
        """One CHUNK of boards, every tensor a fixed shape: the function the CUDA graph captures."""
        d, P, Z, C = self.device, self.pool, self.num_zones, MAX_CARDS
        LS = NUM_LIB_ZONES * MAX_LIB_CARDS
        slots = torch.arange(Z * C, device=d)

        # --- zone slots: project the occupied ones, the rest are the empty card (Net.projectSlots)
        mask = self._slot_mask(zi, zf)                            # (CHUNK, Z*C)
        # Every slot is projected (one fixed-shape product), then the empty ones take the empty card: cheaper than
        # gathering the occupied ones, which needs a device sync and a scatter.
        okz = (zi >= 0) & (zi < self.n_rows)
        mid = zf @ self.cp_w0f.t() + self.cp_b0 + self.static[zi.clamp(0, self.n_rows - 1)] * okz.unsqueeze(-1)
        per = torch.where(mask.unsqueeze(-1), self._finish(mid), self.empty_card)

        # --- mean-draw slots (Net.applyMeanDraws), computed per board beforehand; placed by a one-hot product,
        # which is exact: each slot receives one vector times 1 plus the others times 0
        mo = (ms.unsqueeze(-1) == slots).float() * ml.unsqueeze(-1).float()      # (CHUNK, MD, Z*C)
        om = mo.sum(dim=1) > 0
        per = torch.where(om.unsqueeze(-1), torch.bmm(mo.transpose(1, 2), mv), per)
        mask = mask | om

        # --- library slots: the per-row table; the tail slot is the projection of the p-weighted embedding mean
        ok = (li >= 0) & (li < self.n_rows)
        lmask = ok & (self.emb_l1[li.clamp(0, self.n_rows - 1)] > 1e-6)
        lib = torch.where(lmask.unsqueeze(-1), self.lib_proj[li.clamp(0, self.n_rows - 1)],
                          self.empty_card.expand(CHUNK, LS, P))
        tp = tp * ((tr >= 0) & (tr < self.n_rows))
        st = self.static[tr.clamp(0, self.n_rows - 1)]                            # (CHUNK, MAX_TAIL, P)
        tail_vec = self._finish(torch.bmm(tp.unsqueeze(1), st).squeeze(1) + self.cp_b0)
        is_tail = (torch.arange(LS, device=d) == TAIL_SLOT).unsqueeze(0) & ht.unsqueeze(1)   # (CHUNK, LS)
        lib = torch.where(is_tail.unsqueeze(-1), tail_vec.unsqueeze(1), lib)
        lmask = lmask | is_tail

        # --- message passing over the zone grid (Net.passMessages): sources read before any update
        if self.has_edges:
            et, vt = ed, ev.float()
            dst = (et[..., 0].clamp(0, Z - 1) * C + et[..., 1].clamp(0, C - 1))
            src = (et[..., 2].clamp(0, Z - 1) * C + et[..., 3].clamp(0, C - 1))
            rel = et[..., 4].clamp(0, self.edge_rel.shape[0] - 1)
            msg = torch.gather(per, 1, src.unsqueeze(-1).expand(-1, -1, P)) + self.edge_rel[rel]
            onehot = (dst.unsqueeze(-1) == slots).float() * vt.unsqueeze(-1)       # (CHUNK, E, Z*C)
            agg = torch.bmm(onehot.transpose(1, 2), msg)                           # (CHUNK, Z*C, P)
            cnt = onehot.sum(dim=1)                                                # (CHUNK, Z*C)
            meanm = agg / cnt.clamp(min=1).unsqueeze(-1)
            delta = (meanm.reshape(-1, P) @ self.edge_w.t()).view(CHUNK, Z * C, P)
            per = per + delta * (cnt > 0).unsqueeze(-1)

        # --- pooling: attention then sum, board zones (query + scalar ctx) then library (weighted, its query offset by
        # lib_ctx of the scalars and the board attention blocks)
        scale = 1.0 / (P ** 0.5)
        ctx = sc @ self.query_ctx.t() if self.query_ctx is not None else None
        cards = per.view(CHUNK, Z, C, P)
        zm = mask.view(CHUNK, Z, C)
        q = self.zone_q.unsqueeze(0) + (ctx.unsqueeze(1) if ctx is not None else 0)
        zwt = zw.view(CHUNK, Z, C)
        scores = (cards * q.unsqueeze(2)).sum(-1) * scale + torch.log(zwt.clamp(min=1e-30))
        scores = scores.masked_fill(~zm, float("-inf"))
        att = torch.nan_to_num(torch.softmax(scores, dim=2), nan=0.0)
        z_att = (att.unsqueeze(-1) * cards).sum(dim=2)
        z_sum = (cards * (zm.float() * zwt * scale).unsqueeze(-1)).sum(dim=2)
        lc = lib.view(CHUNK, NUM_LIB_ZONES, MAX_LIB_CARDS, P)
        lm = lmask.view(CHUNK, NUM_LIB_ZONES, MAX_LIB_CARDS)
        lwt = lw.view(CHUNK, NUM_LIB_ZONES, MAX_LIB_CARDS)
        lq = self.lib_q.view(1, NUM_LIB_ZONES, 1, P)
        if self.lib_ctx is not None:
            lctx = torch.cat([sc, z_att.reshape(CHUNK, -1)], dim=1) @ self.lib_ctx.t()
            lq = lq + lctx.view(CHUNK, NUM_LIB_ZONES, 1, P)
        lscores = (lc * lq).sum(-1) * scale + torch.log(lwt.clamp(min=1e-30))
        lscores = lscores.masked_fill(~lm, float("-inf"))
        latt = torch.nan_to_num(torch.softmax(lscores, dim=2), nan=0.0)
        l_att = (latt.unsqueeze(-1) * lc).sum(dim=2)
        l_sum = (lc * (lm.float() * lwt * scale).unsqueeze(-1)).sum(dim=2)
        x = torch.cat([z_att.reshape(CHUNK, -1), z_sum.reshape(CHUNK, -1),
                       l_att.reshape(CHUNK, -1), l_sum.reshape(CHUNK, -1), sc], dim=1)
        if x.shape[1] != self.trunk_in:
            raise ValueError(f"built a {x.shape[1]}-wide trunk input, the trunk takes {self.trunk_in}")
        h = x
        for W, B in self.trunk:
            h = F.gelu(h @ W.t() + B)
        v = (F.gelu(h @ self.val_w0.t() + self.val_b0) @ self.val_w2.t() + self.val_b2).squeeze(-1)
        return v, h
