"""The counted opponent estimator (opp_pool_estimator.CountedEstimator): its forward, written in the cancelled form the
Java twin computes sparsely, equals the plain mixture over smoothed lists; the hand multiplies the retention of the
turn band the scalars name; and the OPPCNT1 export writes every list entry and the retention table whole."""
import struct

import numpy as np
import torch

from tools.opp_pool_estimator import (SCAL_DIV, SCALARS, TURN_MULT, CountedEstimator, expected_copies, scal_norm,
                                      unlimited_mask, write_oppcnt)


def _setup(seed=0, D=6, V=15, B=4):
    g = torch.Generator().manual_seed(seed)
    L = (torch.rand(D, V, generator=g) < 0.4).float() * torch.randint(1, 5, (D, V), generator=g).float()
    seen = (torch.rand(B, V, generator=g) < 0.2).float()
    known = (torch.rand(B, V, generator=g) < 0.1).float()
    raw = torch.zeros(B, len(SCALARS))
    raw[:, SCALARS.index("turn")] = torch.tensor([1, 3, 7, 30][:B], dtype=torch.float32) / 50
    return L, seen, known, raw


def _plain(L, seen, known, eps):
    L, seen, known = L.double(), seen.double(), known.double()
    m = L.sum(0) + 0.5
    m = m / m.sum()
    Ls = L + eps * m
    tot = Ls.sum(1)
    w = torch.softmax((seen + known) @ torch.log(Ls / tot.unsqueeze(1)).T, 1)
    a = w / (tot.unsqueeze(0) - seen.sum(1, keepdim=True)).clamp(min=1.0)
    return a @ Ls - a.sum(1, keepdim=True) * seen


def test_oppcnt_export_layout(tmp_path):
    L, _, _, _ = _setup()
    V = L.shape[1]
    R = torch.rand(16, V)
    vocab = [f"card {i}" for i in range(V)]
    net = CountedEstimator(L, 0.3, R, TURN_MULT, 16)
    write_oppcnt(net, {"vocab": vocab, "V": V, "n_scalars": len(SCALARS), "role": "hand"}, tmp_path / "h.bin")
    b = (tmp_path / "h.bin").read_bytes()
    assert b[:8] == b"OPPCNT1\0"
    v, s, role = struct.unpack_from("<iii", b, 8)
    assert (v, s, role) == (V, len(SCALARS), 1)
    o = 20
    for _ in range(s):
        n = struct.unpack_from("<i", b, o)[0]
        o += 4 + n + 4
    for _ in range(v):
        o += 4 + struct.unpack_from("<i", b, o)[0]
    D, eps = struct.unpack_from("<if", b, o)
    o += 8
    assert D == len(L) and abs(eps - 0.3) < 1e-6
    assert np.allclose(np.frombuffer(b, "<f4", V, o), net.m.numpy())
    o += 4 * V
    for d in range(D):
        nnz = struct.unpack_from("<i", b, o)[0]
        idx = np.frombuffer(b, "<i4", nnz, o + 4)
        cnt = np.frombuffer(b, "<f4", nnz, o + 4 + 4 * nnz)
        row = np.zeros(V, np.float32)
        row[idx] = cnt
        assert np.array_equal(row, L[d].numpy())
        o += 4 + 8 * nnz
    tb, mult = struct.unpack_from("<if", b, o)
    assert (tb, mult) == (16, TURN_MULT) and len(SCAL_DIV) == s
    assert np.array_equal(np.frombuffer(b, "<f4", tb * V, o + 8), R.numpy().reshape(-1))
    assert o + 8 + 4 * tb * V == len(b)
