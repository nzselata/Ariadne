"""What is each full-stack row's match share against Forge, with its standard error clustered by pod?

Reads every <step>_dump/<SET>_<table>_T0/games.tsv under the remeasure's log folder. The share counts decided matches
only (a level match is left out, as DraftPlay's own report does), and the se is the ratio estimator's, clustered by
pod: in 1v7 a pod holds the one agent seat, whose seven matches share its deck; in 7v1 a pod's seven agents share one
opponent deck. Our seats are found as in deck_pilot_paired.py.

    .venv\\Scripts\\python.exe paper\\fullstack_se.py [--root logs/paper_b3bda53] [--out TSV]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_pilot_paired import matches  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def share_se(m):
    w, n = defaultdict(float), defaultdict(float)
    for k, x in m.items():
        if x == 0.5:
            continue
        w[k[0]] += x
        n[k[0]] += 1
    pods = sorted(n)
    W = np.array([w[p] for p in pods])
    N = np.array([n[p] for p in pods])
    r = W.sum() / N.sum()
    g = len(pods)
    se = np.sqrt(g / (g - 1) * ((W - r * N) ** 2).sum()) / N.sum()
    return r, se, int(N.sum()), len(m) - int(N.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT / "logs/paper_b3bda53"))
    ap.add_argument("--out", default=str(ROOT / "logs/paper_b3bda53/fullstack_se.tsv"))
    args = ap.parse_args()
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        out.write("step\ttable\tshare\tse\tdecided\tlevel\n")
        out.flush()
        for d in sorted(Path(args.root).glob("*_dump")):
            for t in sorted(d.glob("*_T0")):
                if not (t / "games.tsv").exists():
                    continue
                r, se, nd, nl = share_se(matches(t))
                line = f"{d.name[:-5]}\t{t.name.split('_')[1]}\t{r:.4f}\t{se:.4f}\t{nd}\t{nl}"
                out.write(line + "\n")
                out.flush()
                print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
