"""Which tests can a change affect, so only those are run after an edit?

Builds on: nothing fits (searched the tools list by question: no tool maps a test to the code it depends on).

Each test file depends on the project modules it imports, followed through their imports (and the modules they start
by `-m tools.x` or `tools/x.py`); on the Java sources, when it reads them (it names forge-bridge or azbridge); and on any
file it names (a fixture, a data table). A changed file affects the tests that depend on it; a changed test affects
itself; a changed conftest.py affects every test. The changed files are git's (modified, staged and untracked) unless
named on the command line.

    .venv/Scripts/python.exe -m tools.impacted_tests              # the tests to run, and the pytest line
    .venv/Scripts/python.exe -m tools.impacted_tests tools/x.py   # for these files

The full suite stays the gate before a launch or a commit; this is what to run after an edit.
"""
import argparse
import ast
import re
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("tools", "mtg_az", "mtg_deckbuild", "mtg_embed")


def modules() -> dict:
    """{dotted module name: path} of the project's Python packages."""
    out = {}
    for pkg in PACKAGES:
        for f in (ROOT / pkg).glob("*.py"):
            out[f"{pkg}.{f.stem}"] = f
    return out


def direct_deps(path: Path, mods: dict) -> set:
    """The project modules {path} imports or starts as a process."""
    src = path.read_text(encoding="utf-8", errors="replace")
    out = set()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except SyntaxError:
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            if n.module in mods:
                out.add(n.module)
            for a in n.names:
                if f"{n.module}.{a.name}" in mods:
                    out.add(f"{n.module}.{a.name}")
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name in mods:
                    out.add(a.name)
    # a module started as a process (`-m tools.x`, `tools/x.py`) is named in a string literal; a comment naming one is
    # not a dependency
    strings = " ".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    for m in re.findall(r"((?:%s)\.[a-z_0-9]+)" % "|".join(PACKAGES), strings):
        if m in mods:
            out.add(m)
    for pkg, m in re.findall(r"(%s)[/\\]([a-z_0-9]+)\.py" % "|".join(PACKAGES), strings):
        if f"{pkg}.{m}" in mods:
            out.add(f"{pkg}.{m}")
    return out


def closure(start: set, mods: dict, cache: dict) -> set:
    seen, stack = set(), list(start)
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        if m not in cache:
            cache[m] = direct_deps(mods[m], mods)
        stack.extend(cache[m] - seen)
    return seen


def changed_files() -> list:
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8")
    out = []
    for line in r.stdout.splitlines():
        p = line[3:].strip().strip('"')
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        out.append(p.replace("\\", "/"))
    return out


def impacted(changed: list) -> dict:
    """{test file: the changed files that reach it}."""
    mods = modules()
    by_path = {str(p.relative_to(ROOT)).replace("\\", "/"): m for m, p in mods.items()}
    cache = {}
    out = {}
    for t in sorted((ROOT / "tests").glob("test_*.py")):
        rel = str(t.relative_to(ROOT)).replace("\\", "/")
        src = t.read_text(encoding="utf-8", errors="replace")
        deps = closure(direct_deps(t, mods), mods, cache)
        reads_java = "forge-bridge" in src or "azbridge" in src
        hits = []
        for c in changed:
            if c == rel or c.endswith("conftest.py"):
                hits.append(c)
            elif c in by_path and by_path[c] in deps:
                hits.append(c)
            elif reads_java and c.startswith("forge-bridge/") and (c.endswith(".java") or "patch-src" in c):
                hits.append(c)
            elif not c.endswith(".py") and Path(c).name in src:
                hits.append(c)                              # a fixture or table it names
        if hits:
            out[rel] = hits
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="changed files (default: git's modified, staged and untracked)")
    a = ap.parse_args()
    changed = [f.replace("\\", "/") for f in a.files] or changed_files()
    hit = impacted(changed)
    for t, why in hit.items():
        w = sorted(set(why))
        print(f"{t}  <- {', '.join(w[:4])}{' ...' if len(w) > 4 else ''}", flush=True)
    if hit:
        print("\n.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider " + " ".join(hit), flush=True)
    else:
        print("no test can be affected by these changes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
