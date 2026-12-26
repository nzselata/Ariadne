"""Which decks do the SERVED bots build from a run's saved pools, and with one card forced into the decks of the pools
that drafted it? Or a RUN's stack, with files added (--stack-sources, --add)?

Builds on: tools/phase4_loop's frozen_bundle_flags (a served bundle's own build stack, read from its azagent.properties:
its nets, the forced shape pass and its value table, the limited mana SOLVER and its land facts, built at the bundle's
own temperature -- the decks the bots on the playtest server build) and run_draft_only, DraftPlay's build-only mode on saved pools (-Daz.loadpools, -Daz.gpp=0)
and NetBuilder's -Daz.buildforce. No run's launch arguments are read: the bundle is the whole build configuration.

Each saved dump (a generation's pod<P>_seat<S>.deck.txt files, whose "# POOL" listing is the drafted pool; multi-set, pod
i plays set i % 6) is rebuilt in two arms: "field" (as the bundle builds it) and, with --force CARD, "forced" (the card
in the deck of every pool that holds it, when the deck's colours can cast it). Both arms use the dump's own seed. Output:
<out>/<arm>/<generation>/dump, DraftPlay's log beside it. A finished rebuild (every deck file written) is kept.

    .venv/Scripts/python.exe -m tools.rebuild_pools --out data/az/limited/wwd13_lili/rebuild \
        --force "Liliana of the Dark Realms" data/az/wwdswaprank/g022/s0/dump data/az/wwdswaprank/g023/s0/dump

--stack-sources STACK (with --sets): instead of a bundle, a stack made fresh from the sources and settings STACK's
stack.json records (a run's generation stack, its files as they stand now), plus --add ROLE=PATH files (or ROLE= to
leave one out); the arm is named --arm. For comparing a stack with and without a file on the same pools and seeds.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import jvm   # noqa: E402
from tools import phase4_loop as p4   # noqa: E402
from tools.jvm import repo_path   # noqa: E402

SERVED = ROOT / "data/az/agent_bundles/m10m15_rule_an46dg027_f70_jc4nc_cen"
SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]


def dump_seed(dump: Path) -> int:
    """The seed the dump's own DraftPlay ran with (its draftplay.log beside the dump)."""
    m = re.search(r"seed (\d+)", (dump.parent / "draftplay.log").read_text(encoding="utf-8", errors="replace"))
    if not m:
        raise SystemExit(f"{dump}: no seed in {dump.parent / 'draftplay.log'}")
    return int(m.group(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", type=Path, nargs="+", help="saved dump directories (pod<P>_seat<S>.deck.txt with # POOL)")
    ap.add_argument("--bundle", type=Path, default=SERVED, help="the served bundle whose build stack rebuilds the pools")
    ap.add_argument("--out", type=Path, required=True, help="<out>/<arm>/<generation>/dump")
    ap.add_argument("--force", default="", help="also the forced arm: this card in the deck of every pool that holds it")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--xmx", default="12g")
    ap.add_argument("--stack-sources", type=Path, default=None,
                    help="a stack whose recorded sources and settings make this rebuild's stack (instead of --bundle)")
    ap.add_argument("--add", action="append", default=[], help="--stack-sources: ROLE=PATH added (ROLE= leaves it out)")
    ap.add_argument("--sets", default=",".join(SETS), help="the pools' sets, as DraftPlay names them")
    ap.add_argument("--drafttemp", default=None, help="--stack-sources: the build temperature (the run's)")
    ap.add_argument("--arm", default="field", help="--stack-sources: this arm's name")
    ap.add_argument("--jvm-flag", action="append", default=[],
                    help="a diagnostic for every arm's JVM, e.g. -Daz.trace=jointtrace (repeatable)")
    a = ap.parse_args()
    print("rebuild_pools: " + str({k: str(v) for k, v in vars(a).items()}), flush=True)
    sets = a.sets.split(",")

    if a.stack_sources is not None:
        import json
        from tools import agent_bundle as ab
        man = json.loads((a.stack_sources / ab.STACK_MANIFEST).read_text(encoding="utf-8"))
        role_of = {v: k for k, v in ab.STACK_NAMES.items()}
        src = {role_of[f]: p for f, p in man["sources"].items() if f in role_of}
        for kv in a.add:
            r, _, pth = kv.partition("=")
            src[r] = pth or None
        stack = ab.make_stack(a.out.resolve() / a.arm / "stack", man.get("settings", {}), **src)
        flags = [f"-Daz.stack={repo_path(stack)}"]
        if a.drafttemp is not None:
            flags.append(f"-Daz.drafttemp={a.drafttemp}")
    else:
        flags = p4.frozen_bundle_flags(SimpleNamespace(frozen_draft=a.bundle.resolve(), fixed_lands=17),
                                       a.out.resolve() / "stack")
        # *** THE SERVED BOTS BUILD AT THE BUNDLE'S TEMPERATURE. *** AppDraft builds at az.drafttemp (its default 0,
        # greedy); DraftPlay's own default is 1, which samples every spell step: a rebuild without this is not the
        # served decks.
        flags.append(f"-Daz.drafttemp={p4.bundle_prop(a.bundle.resolve(), 'az.drafttemp') or '0'}")
    flags += a.jvm_flag
    print("build flags:", flush=True)
    for f in flags:
        print(f"  {f}", flush=True)
    arms = ([(a.arm, [])] if a.stack_sources is not None else [("field", [])]) \
        + ([("forced", [f"-Daz.buildforce={a.force}"])] if a.force else [])
    for dump in a.dumps:
        dump = dump.resolve()
        files = sorted(dump.glob("pod*_seat*.deck.txt"))
        pods = len({int(re.match(r"pod(\d+)_", f.name).group(1)) for f in files})
        gen = dump.parent.parent.name if dump.parent.name.startswith("s") else dump.parent.name
        seed = dump_seed(dump)
        for arm, extra in arms:
            sdir = (a.out / arm / gen).resolve()
            out = sdir / "dump"
            if out.exists() and len(list(out.glob("pod*_seat*.deck.txt"))) >= pods * 8:
                print(f"{arm} {gen}: rebuilt already ({out})", flush=True)
                continue
            sdir.mkdir(parents=True, exist_ok=True)
            cmd = jvm.java_cmd("forge.azbridge.DraftPlay", [
                f"-Daz.repo={repo_path(ROOT)}", f"-Daz.pods={pods}", "-Daz.gpp=0",
                "-Daz.draftrollout=false", "-Daz.rolloutpods=0", f"-Daz.threads={a.threads}",
                f"-Daz.sets={','.join(sets)}", f"-Daz.blocks={','.join(p4.BLOCK_OF[s] for s in sets)}",
                f"-Daz.seed={seed}", *flags,
                f"-Daz.loadpools={repo_path(dump)}", f"-Daz.dumpdir={repo_path(out)}", *extra],
                xmx=a.xmx, home=p4.FORGE)
            print(f"{arm} {gen}: {pods} pods from {dump}, seed {seed}", flush=True)
            rc = p4.run_draft_only(cmd, sdir, f"{arm} {gen}")
            n = len(list(out.glob("pod*_seat*.deck.txt"))) if out.exists() else 0
            if rc != 0 or n < pods * 8:
                raise SystemExit(f"{arm} {gen}: DraftPlay failed (exit {rc}, {n} of {pods * 8} decks); see "
                                 f"{sdir / 'draftplay.log'}")
            force_line = next((ln for ln in (sdir / "draftplay.log").read_text(errors="replace").splitlines()
                               if ln.startswith("BUILD FORCE")), "")
            print(f"{arm} {gen}: {n} decks -> {out}" + (f" | {force_line}" if force_line else ""), flush=True)


if __name__ == "__main__":
    main()
