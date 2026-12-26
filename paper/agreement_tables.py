r"""How often does each drafter take the card the human took, by the human's skill and by pick position?

Reads the per-pick records tools/pick_agreement.py saved (logs/holes/fdn_picks.tsv for the p7d drafter,
logs/holes/fdn_picks_warm.tsv for its imitation warm start: 3,000 17lands Foundations drafts). Every
table and figure of the paper's human-agreement section is written from here, so they can be
regenerated without re-scoring a pick. "Pack max GIH" is the drafter that takes the pack's highest
17lands GIH card, so its agreement is also the share of humans who took the best card.

Run from the repo root:  .venv\Scripts\python.exe paper\agreement_tables.py
"""
import collections
import csv
import math

PACK = 14  # Foundations play boosters
BANDS5 = [0.45, 0.50, 0.55, 0.60]
BANDS3 = [0.50, 0.60]
POS = [("P1", [0]), ("P2-3", [1, 2]), ("P4-6", [3, 4, 5]), ("P7-9", [6, 7, 8]), ("P10-13", [9, 10, 11, 12])]


def known(s):
    """17lands records an unknown win rate as missing or 0.00; such players belong in no skill band."""
    return s == s and s > 0.0


def band(s, cuts):
    return sum(s >= c for c in cuts) if known(s) else -1


def load(path, rename):
    out = collections.defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf8"), delimiter="\t"):
        out[rename.get(r["drafter"], r["drafter"])].append(
            (int(r["pick"]) % PACK, float(r["skill"]), r["human"] == r["picked"], int(r["draft"]), int(r["pick"])))
    return out


def rate(rows):
    return sum(x[2] for x in rows) / len(rows) if rows else float("nan")


def lev(pos):
    return (1 - pos / (PACK - 1)) ** 0.52


picks = load("logs/holes/fdn_picks.tsv", {"ours:17l": "ours17", "ours:zero": "cold", "draftsim": "draftsim",
                                          "forge-bot": "forge", "pack max GIH": "gihmax"})
warm = load("logs/holes/fdn_picks_warm.tsv", {"ours:warm_17l": "warm"})
picks["warm"] = warm["warm"]
order = ["ours17", "warm", "draftsim", "cold", "forge", "gihmax"]

print("# Table: agreement by the human's win rate (bands <45 .. >=60), all, non-forced, leverage-weighted")
for k in order:
    v = picks[k]
    bands = [rate([x for x in v if band(x[1], BANDS5) == i]) for i in range(5)]
    nf = rate([x for x in v if x[0] != PACK - 1])
    lw = sum(lev(x[0]) * x[2] for x in v) / sum(lev(x[0]) for x in v)
    print(k, " ".join(f"{b:.3f}" for b in bands), f"all {rate(v):.3f} nonforced {nf:.3f} leverage {lw:.3f}", flush=True)
v = picks["ours17"]
print("picks per band:", [sum(band(x[1], BANDS5) == i for x in v) for i in range(5)],
      "unknown skill:", sum(not known(x[1]) for x in v))
print("drafts per band:", [len({x[3] for x in v if band(x[1], BANDS5) == i}) for i in range(5)])

print("\n# Table: agreement by position x win rate (<50 / 50-60 / >=60)")
for k in ["ours17", "warm", "draftsim", "cold", "gihmax"]:
    cells = []
    for name, ps in POS[:4]:
        cells.append(name + " " + " / ".join(
            f"{rate([x for x in picks[k] if x[0] in ps and band(x[1], BANDS3) == i]):.3f}" for i in range(3)))
    print(k, " | ".join(cells), flush=True)

print("\n# Table: agreement by position, leverage-weighted, strong players' picks 1-9")
for k in ["ours17", "warm", "cold", "draftsim"]:
    v = picks[k]
    by = [rate([x for x in v if x[0] in ps]) for _, ps in POS]
    lw = sum(lev(x[0]) * x[2] for x in v) / sum(lev(x[0]) for x in v)
    strong = rate([x for x in v if band(x[1], BANDS3) == 2 and x[0] < 9])
    print(k, " ".join(f"{b:.3f}" for b in by), f"lev {lw:.3f} strong {strong:.3f}", flush=True)

with open("paper/data/agree_by_pick.csv", "w") as f:
    f.write("# written by paper/agreement_tables.py from logs/holes/fdn_picks*.tsv\npick,ours17,draftsim,cold,forge\n")
    for p in range(9):
        f.write(f"{p + 1}," + ",".join(f"{rate([x for x in picks[k] if x[0] == p]):.4f}"
                                       for k in ["ours17", "draftsim", "cold", "forge"]) + "\n")
with open("paper/data/best_card_share.csv", "w") as f:
    f.write("# written by paper/agreement_tables.py: share of human picks that took the pack's highest-GIH card\n"
            "pos,lt50,b50_60,ge60\n")
    for name, ps in POS[:4]:
        f.write(name + "," + ",".join(
            f"{rate([x for x in picks['gihmax'] if x[0] in ps and band(x[1], BANDS3) == i]):.4f}" for i in range(3)) + "\n")
print("\nwrote paper/data/agree_by_pick.csv, paper/data/best_card_share.csv")


def paired(a, b, keep):
    """Agreement of drafter a minus drafter b, in points, on the picks both scored that pass `keep`, with a
    standard error clustered by draft: a draft's picks share one human and one pool, so they are not independent."""
    pa = {(x[3], x[4]): x for x in picks[a] if keep(x)}
    pb = {(x[3], x[4]): x[2] for x in picks[b] if keep(x)}
    by_draft = collections.defaultdict(list)
    for k, x in pa.items():
        if k in pb:
            by_draft[k[0]].append(float(x[2]) - float(pb[k]))
    n = sum(len(v) for v in by_draft.values())
    m = sum(sum(v) for v in by_draft.values()) / n
    se = math.sqrt(sum(sum(d - m for d in v) ** 2 for v in by_draft.values())) / n
    return 100 * m, 100 * se


print("\n# Paired differences in points, standard errors clustered by draft")
for other in ["warm", "draftsim"]:
    cells = [f"{name} {m:+.1f} +- {s:.1f}" for name, ps in POS
             for m, s in [paired("ours17", other, lambda x, ps=ps: x[0] in ps)]]
    m, s = paired("ours17", other, lambda x: band(x[1], BANDS3) == 2 and x[0] < 9)
    print(f"ours17 - {other}: " + " | ".join(cells) + f" | strong P1-9 {m:+.1f} +- {s:.1f}", flush=True)
