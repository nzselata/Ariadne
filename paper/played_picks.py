r"""Are the picks imitation drafters match mostly cards that never make the deck?

17lands' Foundations Premier Draft data records, for every human pick, `pick_maindeck_rate`: how often the picked card
was in that player's main deck. From it this script estimates how likely a pick is to be played, by position in the
pack and by (card, position), and then weights each drafter's agreement with the human (the saved per-pick records of
tools/pick_agreement.py) by how likely the human's pick was to be played. Agreement on picks that never reach a deck
cannot change a game, so the weighted figure is closer to what agreement is worth in play.

Reads the full draft file once, printing progress as it goes, and writes paper/data/played_by_position.csv.
Run from the repo root:  .venv\Scripts\python.exe paper\played_picks.py
"""
import collections
import csv
import gzip
import sys
import time

DRAFTS = "data/17lands/draft_data/draft_data_public.FDN.PremierDraft.csv.gz"
PICKS = {"": "logs/holes/fdn_picks.tsv", "warm:": "logs/holes/fdn_picks_warm.tsv"}
PACK = 14
csv.field_size_limit(sys.maxsize // 2 ** 32)

by_pos = collections.defaultdict(lambda: [0.0, 0])
by_card_pos = collections.defaultdict(lambda: [0.0, 0])
t0 = time.time()
with gzip.open(DRAFTS, "rt", encoding="utf8", newline="") as fh:
    rd = csv.reader(fh)
    head = next(rd)
    i_pack, i_pick, i_card, i_md = (head.index(c) for c in ("pack_number", "pick_number", "pick", "pick_maindeck_rate"))
    for n, row in enumerate(rd, 1):
        md = row[i_md]
        if md == "":
            continue
        pos, rate = int(row[i_pick]), float(md)
        by_pos[pos][0] += rate; by_pos[pos][1] += 1
        k = (row[i_card], pos)
        by_card_pos[k][0] += rate; by_card_pos[k][1] += 1
        if n % 500_000 == 0:
            print(f"  {n:,} picks read, {time.time() - t0:.0f} s", flush=True)

print("\nShare of human picks that were main-decked, by pick within the pack (17lands FDN Premier Draft)", flush=True)
with open("paper/data/played_by_position.csv", "w") as f:
    f.write("# written by paper/played_picks.py from 17lands pick_maindeck_rate\npick,maindeck_rate,picks\n")
    for pos in sorted(by_pos):
        s, c = by_pos[pos]
        print(f"  pick {pos + 1:2d}: {s / c:.3f}  ({c:,} picks)", flush=True)
        f.write(f"{pos + 1},{s / c:.4f},{c}\n")


def weight(card, pos):
    s, c = by_card_pos.get((card, pos), (0.0, 0))
    if c >= 20:
        return s / c
    s, c = by_pos[pos]
    return s / c


print("\nAgreement with the human, unweighted and weighted by how likely the human's pick was to be played", flush=True)
for prefix, path in PICKS.items():
    acc = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
    with open(path, encoding="utf8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            pos = int(r["pick"]) % PACK
            w = weight(r["human"], pos)
            a = acc[prefix + r["drafter"]]
            hit = r["human"] == r["picked"]
            a[0] += hit; a[1] += 1; a[2] += w * hit; a[3] += w
    for name, (h, n, wh, wn) in acc.items():
        print(f"  {name:22s} unweighted {h / n:.3f}   played-weighted {wh / wn:.3f}", flush=True)
print(f"\ntotal {time.time() - t0:.0f} s", flush=True)
