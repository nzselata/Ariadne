"""Do several arms' gains add up when they are played together? Per-deal interaction of a combined arm over its parts.

Every arm is an eval on the same deals as BASE (eval_vs_forge, same --gen/--seed). Per deal, with the paired score of
eval_paired_diff (+1 won both legs / 0 split / -1 lost both):

    interaction = (ALL - BASE) - sum over parts of (PART - BASE)

Zero in expectation when the parts add: each part's gain carries over unchanged with the others on. Its mean is the
combined arm's gain beyond the sum of its parts, with its se and z over deals (the deal luck cancels, as in every paired
difference). A part that replayed only its window deals takes the base's games elsewhere (eval_paired_diff.arm_scores).
Reported overall and per set, never pooled across sets only.

    python tools/eval_additivity.py logs g27jc1_eval101 g27all_eval101 g27pcj4_eval101 g27oppr_eval101 g27tt2_eval101
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.eval_paired_diff import arm_scores, deal_scores, deal_sets  # noqa: E402


def mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def report(label: str, keys, base: dict, combined: dict, parts: list[dict]) -> str:
    d_all = np.array([combined[g] - base[g] for g in keys], dtype=float)
    d_parts = [np.array([p[g] - base[g] for g in keys], dtype=float) for p in parts]
    total = np.sum(d_parts, axis=0)
    inter = d_all - total
    a, sa = mean_se(d_all)
    t, st = mean_se(total)
    i, si = mean_se(inter)
    parts_txt = "  ".join("%+.4f" % x.mean() for x in d_parts)
    return ("%-12s deals %4d | parts %s | sum %+.4f (se %.4f) | together %+.4f (se %.4f) | interaction %+.4f"
            " (se %.4f, z %+.2f)" % (label, len(keys), parts_txt, t, st, a, sa, i, si, i / si if si > 0 else 0.0))


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    logs, base_tag, all_tag, part_tags = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
    base = deal_scores(logs, base_tag)
    combined, _ = arm_scores(logs, all_tag, base_tag, base)
    parts = [arm_scores(logs, t, base_tag, base)[0] for t in part_tags]
    keys = sorted(set(base) & set(combined).intersection(*[set(p) for p in parts]))
    print("base %s, together %s, parts %s" % (base_tag, all_tag, " ".join(part_tags)), flush=True)
    print(report("ALL", keys, base, combined, parts), flush=True)
    sets = deal_sets(logs, base_tag)
    for name in sorted(set(sets.get(g) for g in keys if g in sets)):
        print(report(name, [g for g in keys if sets.get(g) == name], base, combined, parts), flush=True)


if __name__ == "__main__":
    main()
