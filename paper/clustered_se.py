r"""What are the pod-clustered standard errors of the 7v1 full-stack and deck-only match shares?

Reads the per-game dumps of tools/draft_eval_vs_forge.py (DraftPlay's games.tsv: in a 7v1 pod the
agent seats are 0..6 and the lone Forge seat is 7, so seat_a is always the agent). A match is
best-of-3: game 1's player on the play alternates by match index g, later games put the previous
loser on the play, and `winner` indexes the game's seats (0 = on the play), exactly as DraftPlay
assigns them. The seven agents of a pod share one opponent deck, so their matches are not
independent; the clustered SE treats the pod as the unit.

Run from the repo root:  .venv\Scripts\python.exe paper\clustered_se.py
"""
import collections
import csv
import glob
import math
import os
import sys

# Dump directories named on the command line, else the paper's own evaluations.
DIRS = sys.argv[1:] or (sorted(glob.glob("logs/holes/*_dump"))
                        + [f"data/az/{s}/eval_dump" for s in ("fdn_cold", "ori_cold", "eoe_cold", "fdn_17l")])
for d in DIRS:
    f = os.path.join(d, "games.tsv")
    if not os.path.exists(f):
        continue
    by_match = collections.defaultdict(list)
    for r in csv.DictReader(open(f), delimiter="\t"):
        by_match[(int(r["pod"]), int(r["seat_a"]), int(r["seat_b"]), int(r["g"]))].append(
            (int(r["game_seed"]), int(r["result"].split()[0].split("=")[1])))
    pod = collections.defaultdict(list)
    for (p, a, b, g), games in by_match.items():
        wins = {a: 0, b: 0}
        prev_loser = -1
        for k, (_, w) in enumerate(sorted(games)):
            a_on_play = (g + k) % 2 == 0 if k == 0 or prev_loser < 0 else prev_loser == a
            p0, p1 = (a, b) if a_on_play else (b, a)
            if w < 0:
                prev_loser = -1
                continue
            winner = p0 if w == 0 else p1
            wins[winner] += 1
            prev_loser = p1 if winner == p0 else p0
        if wins[a] == wins[b]:
            continue  # undecided match
        pod[p].append(1.0 if wins[a] > wins[b] else 0.0)
    xs = [x for v in pod.values() for x in v]
    n = len(xs)
    m = sum(xs) / n
    naive = math.sqrt(m * (1 - m) / n)
    cr = math.sqrt(sum(sum(x - m for x in v) ** 2 for v in pod.values())) / n
    print(f"{d:32s} 7v1 matches={n} share={m:.4f} se_naive={naive:.4f} "
          f"se_clustered={cr:.4f} x{cr / naive:.2f}", flush=True)
