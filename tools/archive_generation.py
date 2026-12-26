"""What must be saved so a phase-4 generation's whole stack can be run again -- and the loop resumed from it -- exactly?

`archive` copies every artifact the evaluated stack reads into one bundle, <work>/archive/g<NNN>/:

  work/    every top-level file of the loop's work dir (drafter, builders, their exports, the value filter,
           the wwd / play-rate tables, the journal as of this generation) plus anchor/, warm/ and terminal/
  repr/    the card representation: card_matrix.bin, draft_universe.bin, card_index.txt and the embedding
           matrix they were built from
  pilot/   the pilot checkpoint AND export the eval played with, the pilot run's journal and pilot_config.json
  solver/  the solver value head (.pt and .bin)
  mull/    the mulligan head (.mull.txt and .pt) and the pilot's openers
  code/    HEAD, the uncommitted diff, every untracked source file, and the compiled Java classes (out.zip)
  logs/    this generation's eval logs

`restore` puts every file back at the path it came from, after checking each file's sha256 against the manifest.
Anything the loop would pick up that is NEWER than the bundle -- later pilot exports (the loop plays the newest),
later mulligan refreshes (it loads the newest), later generation corpora (it would resume them), later net
snapshots -- is moved aside into <work>/_rolled_back_<time>/, never deleted. Code is not changed unless asked:
restore reports whether the tree matches the bundle's code, and --with-classes restores the compiled classes.

    .venv\\Scripts\\python.exe -m tools.archive_generation list    --work data/az/p5r
    .venv\\Scripts\\python.exe -m tools.archive_generation restore --work data/az/p5r --gen 44 --yes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORK_SUBDIRS = ("anchor", "warm", "terminal")
SOURCE_SUFFIXES = (".py", ".java", ".cmd", ".ps1", ".bat", ".json", ".txt", ".toml", ".cfg", ".ini")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    """A path as the manifest records it: relative to the repo when inside it, so a restore on a moved checkout
    still lands in the right place; absolute otherwise."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def unrel(s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True)


def archive(work: Path, gen: int, pilot_run: str, pilot_bin: Path, solver_value: Path, mull_head: Path | None,
            eval_flags: dict | None = None, sets: list[str] | None = None, bundle: str | None = None,
            eval_tag: str | None = None, repr_files: list | None = None) -> Path:
    """`bundle` names a bundle other than the generation's own (a stack saved between generations, e.g. after a
    distillation), and `eval_tag` the eval logs it carries (logs/p4_eval_<tag>_*.log); both default to gNNN."""
    work = Path(work).resolve()
    dst = work / "archive" / (bundle or f"g{gen:03d}")
    if (dst / "manifest.json").exists():
        # The bundle's state is final; only the eval (which may have finished after the bundle was taken) is
        # brought up to date.
        m = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
        m["eval"], logs = eval_results(gen, eval_tag)
        (dst / "logs").mkdir(exist_ok=True)
        for log in logs:
            shutil.copy2(log, dst / "logs" / log.name)
        (dst / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        print(f"archive: {dst} already complete; eval results refreshed ({len(logs)} logs)", flush=True)
        return dst
    if dst.exists():                      # a partial bundle from an interrupted archive: start it again
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    t0 = time.time()
    # One line per file as it is copied, flushed: an archive that dies part-way leaves a readable list of what
    # it did copy, and manifest.json (written last) is what marks the bundle complete.
    files_tsv = open(dst / "files.tsv", "w", encoding="utf-8", newline="\n")
    files_tsv.write("bundle_path\torigin\tsha256\tbytes\n")
    files_tsv.flush()
    entries = []

    def put(src: Path, bundle_path: str) -> None:
        src = Path(src)
        if not src.is_file():
            print(f"archive: missing {src}; not in the bundle", flush=True)
            return
        out = dst / bundle_path
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        e = {"bundle": bundle_path, "origin": rel(src), "sha256": sha256(out), "bytes": out.stat().st_size}
        entries.append(e)
        files_tsv.write(f"{e['bundle']}\t{e['origin']}\t{e['sha256']}\t{e['bytes']}\n")
        files_tsv.flush()

    def put_tree(src: Path, bundle_dir: str) -> None:
        if src.is_dir():
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    put(f, f"{bundle_dir}/{f.relative_to(src).as_posix()}")

    # the loop's state
    for f in sorted(work.iterdir()):
        if f.is_file():
            put(f, f"work/{f.name}")
    for d in WORK_SUBDIRS:
        put_tree(work / d, f"work/{d}")
    # the card representation every net here was fitted against
    from mtg_az.embeddings import ACTIVE_EMBED_MATRIX
    # (repr_files: a run with its own universe directory names its own matrix, universe and index)
    for f in [*(repr_files or (ROOT / "data/az/card_matrix.bin", ROOT / "data/az/draft_universe.bin",
                               ROOT / "data/card_index.txt")), Path(ACTIVE_EMBED_MATRIX)]:
        put(f, f"repr/{f.name}")
    # the stack the eval drafted and built with (-Daz.stack in its flags): every net and table, under its fixed names
    m = re.search(r"-Daz\.stack=(\S+)", (eval_flags or {}).get("jvm_flags") or "")
    if m:
        put_tree(Path(m.group(1)), "stack")
    # the pilot: its checkpoint (what the next pilot generation trains from) and the export the eval played
    pilot_bin = Path(pilot_bin).resolve()
    put(pilot_bin.with_suffix(".pt"), f"pilot/{pilot_bin.stem}.pt")
    put(pilot_bin, f"pilot/{pilot_bin.name}")
    ck = ROOT / "checkpoints" / pilot_run
    for name in ("journal.jsonl", "pilot_config.json"):
        put(ck / name, f"pilot/{name}")
    # the solver value head (its export is re-stamped whenever the card representation is rebuilt)
    sv = Path(solver_value)
    sv = sv if sv.is_absolute() else ROOT / sv
    put(sv.with_suffix(".pt"), f"solver/{sv.stem}.pt")
    put(sv, f"solver/{sv.name}")
    # A solver read through its OWN matrix (SelfPlay.loadSolverValueNet): the <bin>.matrix sidecar and the matrix and
    # card index it names are part of what that solver computes, and restore puts them back at their origin paths.
    side = Path(str(sv) + ".matrix")
    if side.is_file():
        put(side, f"solver/{side.name}")
        for i, line in enumerate(l.strip() for l in side.read_text(encoding="utf-8").splitlines()):
            if line:
                put(Path(line), f"solver/sidecar_{i}_{Path(line).name}")
    # the mulligan head and the openers its refresh trains on
    if mull_head:
        mh = Path(mull_head)
        mh = mh if mh.is_absolute() else ROOT / mh
        put(mh, f"mull/{mh.name}")
        put(Path(str(mh).replace(".mull.txt", ".pt")), f"mull/{mh.name.replace('.mull.txt', '.pt')}")
        # the head's sidecars beside it (<name>.allcards.bin: the vectors of every card outside its training vocabulary;
        # <name>.vcache.tsv): without them a bundle's head stops the JVM on the first such card in an opening hand
        for side in sorted(mh.parent.glob(mh.name + ".*")):
            put(side, f"mull/{side.name}")
    put_tree(ROOT / "data/az/openers" / pilot_run, f"mull/openers")
    # the code: HEAD, what differs from it, what git does not track, and the classes the JVMs actually load
    code = dst / "code"
    code.mkdir()
    head = git("rev-parse", "HEAD").stdout.decode().strip()
    (code / "uncommitted.diff").write_bytes(git("diff", "HEAD", "--binary").stdout)
    (code / "status.txt").write_bytes(git("status", "--porcelain").stdout)
    untracked = [u for u in git("ls-files", "--others", "--exclude-standard").stdout.decode().splitlines()
                 if u.endswith(SOURCE_SUFFIXES) and not u.startswith(("scratchpad/", "data/", "logs/",
                                                                          "checkpoints/"))]
    for u in untracked:
        put(ROOT / u, f"code/untracked/{u}")
    out_dir = ROOT / "forge-bridge" / "out"
    with zipfile.ZipFile(code / "out.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out_dir).as_posix())
    for f in ("uncommitted.diff", "status.txt", "out.zip"):
        entries.append({"bundle": f"code/{f}", "origin": None, "sha256": sha256(code / f),
                        "bytes": (code / f).stat().st_size})
    # this generation's eval, if it has run
    evals, logs = eval_results(gen, eval_tag)
    for log in logs:
        put(log, f"logs/{log.name}")
    files_tsv.close()
    manifest = {
        "gen": gen, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "work": rel(work), "pilot_run": pilot_run,
        "pilot_bin": rel(pilot_bin), "solver_value": rel(sv), "mull_head": rel(Path(mull_head)) if mull_head else None,
        "sets": sets, "eval_flags": eval_flags or {}, "eval": evals,
        "code": {"head": head, "branch": git("rev-parse", "--abbrev-ref", "HEAD").stdout.decode().strip(),
                 "uncommitted_diff": "code/uncommitted.diff", "untracked": untracked, "classes": "code/out.zip"},
        "files": entries, "seconds": round(time.time() - t0, 1),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    gb = sum(e["bytes"] for e in entries) / 1e9
    print(f"archive: gen {gen} -> {dst} ({len(entries)} files, {gb:.2f} GB, {manifest['seconds']:.0f} s)", flush=True)
    return dst


def eval_results(gen: int, tag: str | None = None) -> tuple[dict, list[Path]]:
    """This generation's eval lines per set, and the logs they came from."""
    tag = tag or f"g{gen:03d}"
    evals, logs = {}, sorted((ROOT / "logs").glob(f"p4_eval_{tag}_*.log"))
    for log in logs:
        m = re.match(rf"p4_eval_{re.escape(tag)}_?(\w*)\.log", log.name)
        evals[(m.group(1) if m else "") or "all"] = [ln.strip() for ln in log.read_text(errors="replace").splitlines()
                                                    if "@T" in ln]
    return evals, logs


def live_processes() -> list[str]:
    """Anything that would read or rewrite the state a restore is about to replace."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(java|python)' } | "
          "ForEach-Object { $_.CommandLine }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    pat = re.compile(r"phase4_loop|rnad_loop|draft_eval_vs_forge|eval_vs_forge|forge\.azbridge|SelfPlay")
    return [ln.strip()[:160] for ln in r.stdout.splitlines() if pat.search(ln)]


def gen_of(name: str) -> int | None:
    m = re.search(r"g(?:en)?(\d{3})", name)
    return int(m.group(1)) if m else None


def restore(work: Path, gen: int, yes: bool, with_classes: bool, bundle: str | None = None) -> None:
    work = Path(work).resolve()
    src = work / "archive" / (bundle or f"g{gen:03d}")
    mf = src / "manifest.json"
    if not mf.exists():
        raise SystemExit(f"{src} has no manifest.json: it does not exist or its archive never finished")
    m = json.loads(mf.read_text(encoding="utf-8"))
    live = live_processes()
    for ln in live:
        print(f"  running now (a real restore refuses while it does): {ln}")
    if live and yes:
        raise SystemExit("refusing to restore while these run (stop them first):\n  " + "\n  ".join(live))
    bad = [e["bundle"] for e in m["files"] if sha256(src / e["bundle"]) != e["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} bundled files do not match their sha256, e.g. {bad[:3]}")
    pilot_gen = gen_of(Path(m["pilot_bin"]).name)
    ck = ROOT / "checkpoints" / m["pilot_run"]
    aside = []
    # what the loop would otherwise pick up in place of the bundle's state
    for f in ck.glob("gen[0-9][0-9][0-9]*"):
        if pilot_gen is not None and gen_of(f.name) is not None and gen_of(f.name) > pilot_gen:
            aside.append(f)
    for f in (ROOT / "data" / "az").glob(f"mulligan_{m['pilot_run']}_g[0-9][0-9][0-9].*"):
        if gen_of(f.name.split(".")[0].rsplit("_", 1)[-1]) > gen:   # a refresh made after this generation
            aside.append(f)
    for d in list(work.glob("g[0-9][0-9][0-9]*")) + list((work / "nets").glob("g[0-9][0-9][0-9]")):
        if gen_of(d.name) is not None and gen_of(d.name) > gen:
            aside.append(d)
    for d in (ROOT / "data" / "az" / "limited").glob("p4_g[0-9][0-9][0-9]"):
        if gen_of(d.name) > gen:
            aside.append(d)
    print(f"restore gen {gen} from {src}")
    print(f"  {len(m['files'])} files back to where they came from; {len(aside)} newer items moved aside")
    for a in aside:
        print(f"    aside: {rel(a)}")
    head = git("rev-parse", "HEAD").stdout.decode().strip()
    same_code = head == m["code"]["head"] and git("diff", "HEAD", "--binary").stdout == \
        (src / "code" / "uncommitted.diff").read_bytes() and all(
            (ROOT / e["origin"]).is_file() and sha256(ROOT / e["origin"]) == e["sha256"]
            for e in m["files"] if e["bundle"].startswith("code/untracked/"))
    print(f"  code: {'MATCHES the bundle' if same_code else 'DIFFERS from the bundle'} "
          f"(bundle HEAD {m['code']['head'][:10]}, tree HEAD {head[:10]})")
    if not yes:
        print("dry run: nothing changed (--yes to restore)")
        return
    stash = work / f"_rolled_back_{time.strftime('%Y%m%d_%H%M%S')}"
    for a in aside:
        to = stash / rel(a).replace(":", "")
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(a), str(to))
    # the loop's work dir is replaced whole: a top-level file the bundle does not have did not exist then
    for f in work.iterdir():
        if f.is_file() and not (src / "work" / f.name).exists():
            to = stash / "work_extra" / f.name
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(to))
    for d in WORK_SUBDIRS:
        if (work / d).exists():
            shutil.move(str(work / d), str(stash / "work_dirs" / d))
    for e in m["files"]:
        if e["origin"] is None or e["bundle"].startswith(("code/", "logs/")):
            continue
        dst = unrel(e["origin"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / e["bundle"], dst)
    if with_classes:
        out_dir = ROOT / "forge-bridge" / "out"
        if out_dir.exists():
            shutil.move(str(out_dir), str(stash / "forge-bridge-out"))
        with zipfile.ZipFile(src / "code" / "out.zip") as z:
            z.extractall(out_dir)
    print(f"restored gen {gen}; everything replaced or moved aside is under {stash}")
    if not same_code:
        print("  the code differs: to run the bundle's code exactly, use a worktree at its HEAD with its diff applied\n"
              f"    git worktree add .claude/worktrees/g{gen:03d} {m['code']['head']}\n"
              f"    git -C .claude/worktrees/g{gen:03d} apply {src / 'code' / 'uncommitted.diff'}\n"
              f"    (then copy {src / 'code' / 'untracked'} over it), or --with-classes for the compiled Java alone")


def cmd_list(work: Path) -> None:
    for mf in sorted((Path(work) / "archive").glob("g[0-9][0-9][0-9]/manifest.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        gb = sum(e["bytes"] for e in m["files"]) / 1e9
        print(f"g{m['gen']:03d}  {m['created']}  {gb:.2f} GB  pilot {Path(m['pilot_bin']).name}  "
              f"code {m['code']['head'][:10]}")
        for st, lines in m.get("eval", {}).items():
            for ln in lines:
                print(f"    {st:4s} {ln}")


def running_eval_args() -> dict:
    """The pilot, solver and mulligan head the running full-stack eval was launched with, read off its command line:
    the files the eval actually reads, rather than a re-derivation of how the loop would pick them."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'draft_eval_vs_forge' } | "
          "ForEach-Object { $_.CommandLine }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    out = {}
    for ln in r.stdout.splitlines():
        for key, flag in (("pilot_bin", "--pilot-weights"), ("solver_value", "--pilot-solver-value"),
                          ("mull_head", "--pilot-mull-head")):
            m = re.search(re.escape(flag) + r'\s+("([^"]+)"|(\S+))', ln)
            if m:
                out[key] = Path(m.group(2) or m.group(3))
        m = re.search(r'"?--jvm-flags=([^"]*)"?', ln)
        if m:
            out["jvm_flags"] = m.group(1).strip()
    return out


def watch(work: Path, pilot_run: str, poll: float) -> None:
    """Archive every evaluated generation of a RUNNING loop from outside it, while its eval runs.

    Between the generation's journal line and its readout line the loop only evaluates: nothing it reads is rewritten
    until the readout is journalled and the next generation starts. So a bundle taken inside that window is the
    evaluated stack exactly. A bundle already taken is only brought up to date with the eval's results."""
    work = Path(work).resolve()
    j = work / "journal.jsonl"
    print(f"archive watch: {work}, every {poll:.0f} s", flush=True)
    while True:
        try:
            recs = [json.loads(ln) for ln in j.read_text(encoding="utf-8").splitlines() if ln.strip()]
            gens = [r["p4"]["gen"] for r in recs if "gen" in r.get("p4", {})]
            readouts = {r["p4_readout"]["gen"] for r in recs if "p4_readout" in r}
            g = gens[-1] if gens else None
            if g is not None and g not in readouts and sorted((ROOT / "logs").glob(f"p4_eval_{work.name}_g{g:03d}*.log")) \
                    and not (work / "archive" / f"g{g:03d}" / "manifest.json").exists():
                ev = running_eval_args()
                if "pilot_bin" in ev:
                    sets = sorted({p.stem.rsplit("_", 1)[-1]
                                   for p in (ROOT / "logs").glob(f"p4_eval_{work.name}_g{g:03d}_M*.log")})
                    archive(work, g, pilot_run, ev["pilot_bin"], ev["solver_value"], ev.get("mull_head"),
                            {"jvm_flags": ev.get("jvm_flags"), "source": "watch: the running eval's command line"},
                            sets, eval_tag=f"{work.name}_g{g:03d}")
            for mf in (work / "archive").glob("g[0-9][0-9][0-9]/manifest.json"):
                m = json.loads(mf.read_text(encoding="utf-8"))
                if m["gen"] in readouts and not m.get("eval_final"):
                    archive(work, m["gen"], pilot_run, Path(m["pilot_bin"]), Path(m["solver_value"]), None,
                            eval_tag=f"{work.name}_g{m['gen']:03d}")
                    m = json.loads(mf.read_text(encoding="utf-8"))
                    m["eval_final"] = True
                    mf.write_text(json.dumps(m, indent=1), encoding="utf-8")
        except Exception as e:                      # a watcher that dies silently is worse than one that complains
            print(f"archive watch: {e!r}", flush=True)
        time.sleep(poll)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("archive")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--pilot-run", required=True)
    p.add_argument("--pilot-bin", type=Path, required=True, help="the pilot export the eval played with")
    p.add_argument("--solver-value", type=Path, required=True)
    p.add_argument("--mull-head", type=Path, default=None)
    p.add_argument("--eval-flags", default="{}", help="JSON: the eval's own settings, recorded in the manifest")
    p.add_argument("--sets", default="")
    p.add_argument("--bundle", default=None, help="bundle name other than gNNN")
    p.add_argument("--eval-tag", default=None, help="eval logs logs/p4_eval_<tag>_*.log (default gNNN)")
    p = sub.add_parser("restore")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--bundle", default=None, help="restore this named bundle instead of gNNN")
    p.add_argument("--yes", action="store_true", help="without it, only report what would change")
    p.add_argument("--with-classes", action="store_true", help="also put back the bundle's compiled Java classes")
    p = sub.add_parser("list")
    p.add_argument("--work", type=Path, required=True)
    p = sub.add_parser("watch", help="archive a running loop's eval generations from outside it")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pilot-run", required=True)
    p.add_argument("--poll", type=float, default=60.0)
    a = ap.parse_args()
    if a.cmd == "watch":
        return watch(a.work, a.pilot_run, a.poll)
    if a.cmd == "archive":
        archive(a.work, a.gen, a.pilot_run, a.pilot_bin, a.solver_value, a.mull_head, json.loads(a.eval_flags),
                [s for s in a.sets.split(",") if s], bundle=a.bundle, eval_tag=a.eval_tag)
    elif a.cmd == "restore":
        restore(a.work, a.gen, a.yes, a.with_classes, bundle=a.bundle)
    else:
        cmd_list(a.work)


if __name__ == "__main__":
    main()
