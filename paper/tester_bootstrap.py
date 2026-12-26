"""Do the match-share intervals against testers survive resampling whole testers instead of treating pods as independent?"""
import collections, csv, os, sys
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'human_pods.tsv')
rank = lambda r: r['tester'].rsplit(' ', 1)[0]
rows = list(csv.DictReader(open(P, encoding='utf8'), delimiter='\t'))
rng = np.random.default_rng(0)
for name, keep in (('Below Mythic', lambda k: k not in ('Mythic', 'Declined')), ('Mythic', lambda k: k == 'Mythic'), ('All', lambda k: True)):
    t = collections.defaultdict(lambda: np.zeros(2))
    for r in rows:
        if keep(rank(r)): t[r['tester']] += (int(r['rounds_agent']), int(r['rounds_tester']))
    x = np.array(list(t.values())); b = x[rng.integers(0, len(x), (20000, len(x)))].sum(1)
    lo, hi = np.percentile(100 * b[:, 0] / b.sum(1), [2.5, 97.5])
    print(f'{name:13s} testers {len(x):3d}  matches {int(x[:,0].sum())}-{int(x[:,1].sum())}  share {100*x[:,0].sum()/x.sum():.1f}  95% {lo:.1f}-{hi:.1f}', flush=True)
