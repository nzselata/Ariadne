"""Where did a profiled run's CPU go? Reads the folded stacks tools/FoldStacks.java writes from a JFR recording and
prints the thread groups' shares, then one group's top-down call tree (direct recursion collapsed), every node at or
above a share of that group's samples; --callers X lists the paths that reach X instead.

    java tools/FoldStacks.java logs/run.jfr logs/run.folded          (seconds)
    python tools/profile_tree.py logs/run.folded --min 0.003 > logs/run_tree.txt
    python tools/profile_tree.py logs/run.folded --callers CombatRollout.roll
"""
import argparse
import collections


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folded")
    ap.add_argument("--group", default="", help="thread group (FoldStacks' name prefix); default the busiest Java one")
    ap.add_argument("--min", type=float, default=0.005, help="smallest node share printed")
    ap.add_argument("--depth", type=int, default=40)
    ap.add_argument("--callers", default="", help="Class.method: the call paths into it, by share")
    a = ap.parse_args()

    groups = collections.Counter()
    rows = []
    for line in open(a.folded, encoding="utf8"):
        st, _, c = line.rstrip("\n").rpartition(" ")
        frames = st.split(";")
        groups[frames[0]] += int(c)
        rows.append((frames, int(c)))
    if not a.group:
        a.group = next(g for g, _ in groups.most_common() if not g.startswith("native:"))
    stacks = []
    for frames, c in rows:
        if frames[0] != a.group:
            continue
        path = []
        for f in frames[1:]:
            if path and path[-1] == f:
                continue
            path.append(f)
        stacks.append((path, c))
    tot = sum(groups.values())
    n = sum(c for _, c in stacks)
    print(f"{tot:,} samples; by thread group: " + ", ".join(f"{g} {v / tot:.1%}" for g, v in groups.most_common(8)))
    print(f"{a.group}: {n:,} samples")
    if a.callers:
        paths = collections.Counter()
        for path, c in stacks:
            if a.callers in path:
                i = path.index(a.callers)
                paths[" < ".join(reversed(path[max(0, i - 4):i]))] += c
        print(f"{a.callers}: {sum(paths.values()) / n:.1%} of {a.group}; reached from")
        for k, v in paths.most_common(15):
            print(f"  {v / n:6.1%}  {k}")
        return
    tree = {}
    for path, c in stacks:
        node = tree
        for f in path[:a.depth]:
            node = node.setdefault(f, [0, {}])
            node[0] += c
            node = node[1]

    def walk(node, depth):
        for k, (v, kids) in sorted(node.items(), key=lambda kv: -kv[1][0]):
            if v / n < a.min:
                continue
            print(f"{'  ' * depth}{v / n:6.1%}  {k}")
            walk(kids, depth + 1)

    walk(tree, 0)


if __name__ == "__main__":
    main()
