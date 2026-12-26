"""Which tracks a decision's effect on WINNING better, replay labels or a critic's one-step credit, one at a time and averaged?

Reads horizon_check.py's file. Luck is independent between deals, so products across deals give each score's correlation
with the true effect on the result; the target is the result itself, so neither score is graded by its own average.
"""
import numpy as np
z = np.load('data/horizon_c_rdfull_s1.npz'); ok = np.isfinite(z['outcome']).all(1) & np.isfinite(z['credit']).all(1)
l, o, c, d = (z[k][ok] for k in ('label', 'outcome', 'credit', 'deal')); P = [(0, 1), (0, 2), (1, 2)]


def st(l, o, c):
    l, o, c = (x - x.mean() for x in (l, o, c)); v = lambda x: max(np.mean([(x[:, a] * x[:, b]).mean() for a, b in P]), 1e-9)
    X = lambda x: np.mean([(x[:, a] * o[:, b]).mean() for a in range(3) for b in range(3) if a != b])
    r = lambda x, n: X(x) / np.sqrt((v(x) + ((x ** 2).mean() - v(x)) / n) * v(o))
    q = [r(x, n) for n in (1, 10, 1e12) for x in (l, c)]
    # The effect's own size is common to both, so the RATIO is measured far better than either correlation.
    return np.array(q + [q[0] / q[1], q[2] / q[3], q[4] / q[5]])


u, inv = np.unique(d, return_inverse=True); rows = [np.flatnonzero(inv == i) for i in range(len(u))]; g = np.random.default_rng(1)
B = np.array([st(l[i], o[i], c[i]) for i in (np.concatenate([rows[j] for j in g.integers(0, len(u), len(u))]) for _ in range(4000))])
print('decisions', len(d), 'deals', len(u))
for n, v, q in zip(('replay x1', 'credit x1', 'replay x10', 'credit x10', 'replay forever', 'credit forever', 'ratio x1', 'ratio x10', 'ratio forever'),
                   st(l, o, c), np.nanpercentile(B, [2.5, 97.5], axis=0).T): print(f'{n:15} {v:.3f}  {q[0]:.3f} to {q[1]:.3f}', flush=True)
for k, n in ((0, 1), (2, 10), (4, 'forever')): print('replay ahead of credit, average of', n, f'{(B[:, k] > B[:, k + 1]).mean():.3f}')
