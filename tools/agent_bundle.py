"""Which files, and which settings, does our agent need to play inside Forge's own app -- packed as one folder?

Builds a self-contained agent bundle from an archived generation (tools/archive_generation.py): the pilot net, the
combat solver's value net with its own card matrix and index, the mulligan head, the card index and matrix, the
opponent-estimate prior and the encoder layout spec; the bot seats' drafter and factored builder with their universe
and matrix, from an archived draft generation (--draft-archive); plus `azagent.properties`, which AgentConfig loads on a platform
with no JVM command line (Forge's Android app) and `-Daz.propsfile` loads on the desktop. Every path in it is
`${bundle}/...`, so the folder can be copied anywhere as a unit; `manifest.json` records each file's origin and sha256.

The settings are the archive's: its eval flags, the sets it drafted (-Daz.cardsets, so only those cards' rows are held
in memory), and app mode -- the CPU path, fp32 copies dropped behind exact bf16 twins, small exact memos and no
thread-local copy cache -- none of which changes a decision.

    .venv/Scripts/python.exe -m tools.agent_bundle --archive data/az/p5r/archive/g056 --out <dir>

A stack being evaluated is not archived yet: name its files exactly as its eval was launched, with the eval's extra
-D flags. A flag whose value is a file path (a rule table, a solver's worth table) is carried: the file is copied into
the bundle and the flag rewritten to ${bundle}/<its name>. A flag naming one of the pilot's files (-Daz.pilotmatrix,
-Daz.cardindex, ...) must be the bundle's own copy, by content, and is dropped (the bundle is its own pilot, -Daz.pilot);
a pilot setting (-Daz.xexpand, -Daz.handzone, ...) goes into its pilot.json.

    .venv/Scripts/python.exe -m tools.agent_bundle --pilot-weights checkpoints/<run>/genNNN.bin \\
        --solver-value checkpoints/value/<solver>.bin --mull-head data/az/<head>.mull.txt \\
        --repr <archive>/repr --jvm-flags "-Daz.bo3=1 -Daz.xexpand=1" --out <dir>

--pilot-config names the same three files by the pilot's recorded config (tools/pilot_config.py) instead.

The bot seats' drafter and builders come from an archived draft generation (--draft-archive), or, for a draft stack
not archived yet, file by file: --drafter, --builder-spell, --builder-land, --draft-universe,
--draft-matrix and --draft-card-index (the card index that universe and matrix were built over, which must be the
pilot's). A spell net's <net>.wwd.tsv beside it travels with it. --opp-prior names the opponent-estimate prior the
stack was evaluated with.

A CONSTRUCTED bundle (--app-mode constructed) has no draft agent. It carries what the constructed pilot reads
besides its nets: the opponent-estimator nets (--oppnet), the sideboarding net with its sidecars (--sideboarder),
and the format's lists the app offers as the user's decks (--decks, renamed by --deck-names), with the mulligan
head's cached V tables for those lists' mains.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """data/ is gitignored, so a worktree has none: fall back to the main checkout's, as conftest.py does."""
    if (ROOT / "data" / "az").is_dir():
        return ROOT
    import subprocess
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# *** THE DRAFT/BUILD STACK: one directory, fixed names, one parameter (-Daz.stack). *** A bundle's draft side is a
# stack, and so is a loop generation's or an eval arm's: every net and table a draft and build reads under the name
# forge.azbridge.Stack expects (tests/test_stack_names.py keeps the two tables equal), with stack.json recording each
# file's sha256 so the JVM refuses a stack whose file changed after it was made (its files are hard links where they
# can be, and a writer may rewrite a source in place).
STACK_NAMES = {
    "drafter": "drafter.bin",
    "builder_spell": "builder_spell.bin",
    "builder_spell_wwd": "builder_spell.bin.wwd.tsv",
    "builder_land": "builder_land.bin",
    "draft_matrix": "draft_matrix.bin",
    "draft_universe": "draft_universe.bin",
    "build_values": "build_values.tsv",
    "mana_worth": "mana_worth.tsv",
    "goldfish_facts": "goldfish_facts.tsv",
    "draft_colour_terms": "draft_colour_terms.tsv",
    "build_colour_terms": "build_colour_terms.tsv",
    "residual": "residual.tsv",
    "residual_scale": "residual.tsv.scale",
    "land_facts": "land_facts.tsv",
    "mana_option": "mana_option.bin",
    "pair_values": "pair_values.tsv",
    "pair_rates": "pair_rates.tsv",
    "pair_colours": "pair_colours.tsv",
    "play_oncolour": "play_oncolour.tsv",
    "play_depth": "play_depth.tsv",
    "joint_weights": "joint_weights.tsv",
    "cast_value": "cast_value.tsv",
    "draft_castability": "draft_castability.tsv",
    "draft_position": "card_draft_position.tsv",
    "build_partners": "build_partners.tsv",
}
STACK_MANIFEST = "stack.json"
# a bundle's azagent.properties key -> the stack role it names (bundles written before the stack layout)
STACK_BUNDLE_KEYS = {
    "az.draftnet": "drafter", "az.buildernet": "builder_spell", "az.buildlandnet": "builder_land",
    "az.matrix": "draft_matrix", "az.universe": "draft_universe", "az.buildwwdtable": "build_values",
    "az.limitedmanasolve": "mana_worth", "az.goldfishfacts": "goldfish_facts",
    "az.draftcolourterms": "draft_colour_terms", "az.buildpairtable": "build_colour_terms", "az.draftresidual": "residual",
}


def replace_retry(src: Path, dst: Path) -> None:
    """*** WAIT OUT WINDOWS' HOLD ON FRESH FILES. *** src.replace(dst), retried: renaming files or a directory of files
    just written is refused for a moment (WinError 5) while something on the machine still has one open; unretried,
    that refusal killed a loop at the start of a generation. Every publish by rename goes through here. Retries
    briefly, then fails loudly."""
    for attempt in range(60):
        try:
            Path(src).replace(dst)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.5)


def make_stack(dst: Path, settings: dict | None = None, **sources) -> Path:
    """The stack at `dst` from {role: source path} (None leaves a role out), with the builder's `settings`
    (forge.azbridge.Stack.SETTINGS) in its stack.json; a companion file (the spell net's .wwd.tsv, the residual's .scale)
    comes with its file when it exists. Kept as it is when its manifest already matches the sources and settings;
    otherwise rebuilt whole. Returns `dst`."""
    unknown = set(sources) - set(STACK_NAMES)
    if unknown:
        raise ValueError(f"no stack role {sorted(unknown)} (roles: {sorted(STACK_NAMES)})")
    src = {r: Path(p).resolve() for r, p in sources.items() if p is not None}
    for r, comp, suffix in (("builder_spell", "builder_spell_wwd", ".wwd.tsv"), ("residual", "residual_scale", ".scale")):
        if r in src and comp not in src and src[r].with_name(src[r].name + suffix).is_file():
            src[comp] = src[r].with_name(src[r].name + suffix)
    missing = [str(p) for p in src.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"stack sources missing: {missing}")
    digests = {STACK_NAMES[r]: sha256(p) for r, p in src.items()}
    sset = {k: str(v) for k, v in (settings or {}).items()}
    dst = Path(dst)
    man = dst / STACK_MANIFEST
    if man.exists():
        have = json.loads(man.read_text(encoding="utf-8"))
        if have.get("files", {}) == digests and have.get("settings", {}) == sset \
                and all((dst / n).is_file() for n in digests):
            return dst
        shutil.rmtree(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for r, p in src.items():
        try:
            os.link(p, tmp / STACK_NAMES[r])
        except OSError:
            shutil.copyfile(p, tmp / STACK_NAMES[r])
    files = {STACK_NAMES[r]: sha256(tmp / STACK_NAMES[r]) for r in src}
    if files != digests:
        shutil.rmtree(tmp)
        raise RuntimeError(f"a stack source changed while {dst} was being made")
    (tmp / STACK_MANIFEST).write_text(json.dumps({"files": files, "settings": sset,
                                                  "sources": {STACK_NAMES[r]: str(p) for r, p in src.items()}},
                                                 indent=1) + "\n", encoding="utf-8")
    replace_retry(tmp, dst)
    return dst


# *** THE PILOT: one directory, fixed names, one parameter (-Daz.pilot). *** Everything the gameplay agent plays with --
# its net, card matrix and index, encoder layout, combat solver's value net (with its own matrix and index when it has
# them), mulligan head, opponent prior and estimator nets, sideboarder -- under the name forge.azbridge.Pilot expects
# (tests/test_stack_names.py keeps the tables equal), and pilot.json recording each file's sha256 and the pilot's
# settings. A bundle is its own pilot, and so is a loop generation's or an eval arm's.
PILOT_NAMES = {
    "net": "pilot.bin",
    "card_matrix": "card_matrix.bin",
    "card_index": "card_index.txt",
    "layout": "encoder_layout.txt",
    "solver_value": "solver_value.bin",
    "solver_matrix": "solver_matrix.bin",
    "solver_card_index": "solver_card_index.txt",
    "mull_head": "mull_head.txt",
    "opp_prior": "opp_prior.tsv",
    "solver_censor": "solver_censor.bin",
}
# directories: every file under them is part of the pilot
PILOT_DIRS = {"oppnet": "oppnet", "sideboarder": "sideboarder"}
# *** A ROLE'S SIDECAR TRAVELS WITH IT. *** A file its reader opens BESIDE the role's file, by suffix: the mulligan
# head reads <export>.allcards.bin for every catalog card (MulliganHead), and a pilot directory that held mull_head.txt
# alone gave it only the cards its openers held -- every card of a new set (FDN) fell back to the policy's mulligan,
# with no error. Linked as <fixed name><suffix>, listed in pilot.json and in the role's content identity. The head's
# .vcache.tsv is not one: a cache the JVM appends to has no place in a content-addressed directory.
PILOT_SIDECARS = {"mull_head": (".allcards.bin",)}
PILOT_MANIFEST = "pilot.json"
# the per-file -D keys a pilot directory replaced -> its file: an old eval's flags naming one are checked against the
# pilot's own file by content, never carried as a property (the JVM no longer reads them)
PILOT_KEYS = {
    "az.pilotweights": "pilot.bin", "az.weights": "pilot.bin", "az.pilotmatrix": "card_matrix.bin",
    "az.cardindex": "card_index.txt", "az.layoutspec": "encoder_layout.txt", "az.pilotsolvervalue": "solver_value.bin",
    "az.solvervalue": "solver_value.bin", "az.solvermatrix": "solver_matrix.bin",
    "az.solvercardindex": "solver_card_index.txt", "az.pilotmullhead": "mull_head.txt", "az.oppprior": "opp_prior.tsv",
    "az.censorrows": "solver_censor.bin",
}


def pilot_files(d: Path) -> dict:
    """{relative path: sha256} of the pilot files present in `d`: the fixed names, and every file under the directories."""
    d = Path(d)
    out = {n: sha256(d / n) for n in PILOT_NAMES.values() if (d / n).is_file()}
    for r, sufs in PILOT_SIDECARS.items():
        for s in sufs:
            if (d / (PILOT_NAMES[r] + s)).is_file():
                out[PILOT_NAMES[r] + s] = sha256(d / (PILOT_NAMES[r] + s))
    for sub in PILOT_DIRS.values():
        if (d / sub).is_dir():
            for f in sorted((d / sub).rglob("*")):
                if f.is_file():
                    out[f.relative_to(d).as_posix()] = sha256(f)
    return out


def write_pilot_manifest(d: Path, settings: dict | None = None, sources: dict | None = None) -> Path:
    """pilot.json for the pilot files already in `d` (a bundle is its own pilot). Settings are strings."""
    d = Path(d)
    body = {"files": pilot_files(d), "settings": {k: str(v) for k, v in (settings or {}).items()}}
    if sources:
        body["sources"] = {k: str(v) for k, v in sources.items()}
    (d / PILOT_MANIFEST).write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    return d


def make_pilot(dst: Path, settings: dict | None = None, **sources) -> Path:
    """The pilot at `dst` from {role: source} (a file for PILOT_NAMES roles, a directory for PILOT_DIRS roles; None
    leaves a role out), files hard-linked where they can be. Kept as it is when its manifest already matches the sources
    and settings; otherwise rebuilt whole. Returns `dst`."""
    unknown = set(sources) - set(PILOT_NAMES) - set(PILOT_DIRS)
    if unknown:
        raise ValueError(f"no pilot role {sorted(unknown)} (roles: {sorted(PILOT_NAMES) + sorted(PILOT_DIRS)})")
    src = {r: Path(p).resolve() for r, p in sources.items() if p is not None}
    missing = [str(p) for r, p in src.items() if not (p.is_dir() if r in PILOT_DIRS else p.is_file())]
    if missing:
        raise FileNotFoundError(f"pilot sources missing: {missing}")
    want = {}
    for r, p in src.items():
        if r in PILOT_DIRS:
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    want[f"{PILOT_DIRS[r]}/{f.relative_to(p).as_posix()}"] = sha256(f)
        else:
            want[PILOT_NAMES[r]] = sha256(p)
            for s in PILOT_SIDECARS.get(r, ()):
                if Path(str(p) + s).is_file():
                    want[PILOT_NAMES[r] + s] = sha256(Path(str(p) + s))
    sset = {k: str(v) for k, v in (settings or {}).items()}
    dst = Path(dst)
    man = dst / PILOT_MANIFEST
    if man.exists():
        have = json.loads(man.read_text(encoding="utf-8"))
        if have.get("files") == want and have.get("settings", {}) == sset and pilot_files(dst) == want:
            return dst
        shutil.rmtree(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    def link(a: Path, b: Path) -> None:
        b.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(a, b)
        except OSError:
            shutil.copyfile(a, b)
    for r, p in src.items():
        if r in PILOT_DIRS:
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    link(f, tmp / PILOT_DIRS[r] / f.relative_to(p))
        else:
            link(p, tmp / PILOT_NAMES[r])
            for s in PILOT_SIDECARS.get(r, ()):
                if Path(str(p) + s).is_file():
                    link(Path(str(p) + s), tmp / (PILOT_NAMES[r] + s))
    if pilot_files(tmp) != want:
        shutil.rmtree(tmp)
        raise RuntimeError(f"a pilot source changed while {dst} was being made")
    write_pilot_manifest(tmp, sset, {r: p for r, p in src.items()})
    replace_retry(tmp, dst)
    return dst


# The per-file -D keys a launch line may still name (recorded resume lines, --jvm-flags passthroughs) -> the pilot role.
# SelfPlay read az.weights / az.matrix; DraftPilot (DraftPlay, the app, the state probe) read the az.pilot* pair: a
# launch naming both kept one reader per JVM, so the role is filled by the key its entry point read.
FLAG_ROLES = {
    "az.weights": "net", "az.pilotweights": "net", "az.matrix": "card_matrix", "az.pilotmatrix": "card_matrix",
    "az.cardindex": "card_index", "az.layoutspec": "layout", "az.pilotsolvervalue": "solver_value",
    "az.solvermatrix": "solver_matrix", "az.solvercardindex": "solver_card_index", "az.pilotmullhead": "mull_head",
    "az.oppprior": "opp_prior", "az.oppnet": "oppnet", "az.sideboarder": "sideboarder",
    "az.censorrows": "solver_censor",
}
SELFPLAY_KEYS = {"az.weights", "az.matrix"}
# The pilot's settings a launch line may still name: they go into pilot.json (forge.azbridge.Pilot.SETTINGS).
# The builder's settings a launch line may still name: they go into the stack's stack.json (forge.azbridge.Stack).
STACK_SETTING_KEYS = {"az.buildfixedlands": "buildfixedlands", "az.buildshape": "buildshape",
                      "az.buildspellrequery": "buildspellrequery", "az.buildergpu": "buildergpu"}
SETTING_KEYS = {"az.handzone": "handzone", "az.topzones": "topzones", "az.oppview": "oppview",
                "az.confirmsource": "confirmsource", "az.xexpand": "xexpand", "az.mullmargin": "mullmargin",
                "az.sacincombat": "sacincombat", "az.trickread": "trickread", "az.landrule": "landrule",
                "az.bluff": "bluff", "az.attackread": "attackread"}


def pilot_from_flags(flags: list, main: str = "forge.azbridge.SelfPlay", root: Path | None = None) -> list:
    """`flags` (-D strings, quoted or not) with every per-file pilot key and pilot setting replaced by ONE -Daz.pilot:
    the pilot directory they make, content-addressed under <root>/data/az/pilots/ (so the same files and settings are
    the same directory, and a run's format.json names it). Flags naming none of them come back unchanged. The last
    occurrence of a key wins, as in the JVM."""
    root = Path(root) if root is not None else data_root()
    vals, settings, keep = {}, {}, []
    for f in flags:
        s = str(f)
        k = s[2:].split("=", 1)[0] if s.startswith("-Daz.") and "=" in s else ""
        if k in FLAG_ROLES:
            vals[k] = s.split("=", 1)[1].strip().strip('"')
            continue
        if k in SETTING_KEYS:
            settings[SETTING_KEYS[k]] = s.split("=", 1)[1].strip().strip('"')
            continue
        keep.append(f)
    if not vals and not settings:
        return list(flags)
    if any(str(f).startswith("-Daz.pilot=") for f in keep):
        raise SystemExit(f"a launch names -Daz.pilot and pilot keys {sorted(vals) + sorted(settings)}: the pilot "
                         f"directory holds its files and settings")
    selfplay = main.endswith(".SelfPlay")
    roles = {}
    for k, v in vals.items():
        r = FLAG_ROLES[k]
        if r in roles and roles[r][0] != k:
            mine = (k in SELFPLAY_KEYS) == selfplay
            if not mine:
                continue
        roles[r] = (k, v)
    src = {r: Path(v) for r, (k, v) in roles.items()}
    if "opp_prior" in src and "," in str(src["opp_prior"]):
        raise SystemExit(f"-Daz.oppprior={src['opp_prior']}: a pilot holds one prior file")
    stage = root / "data" / "az" / "pilots" / ".staging"
    if "oppnet" in src and ("=" in str(src["oppnet"]) or ";" in str(src["oppnet"])):
        d = stage / ("oppnet_" + hashlib.sha256(str(src["oppnet"]).encode()).hexdigest()[:16])
        d.mkdir(parents=True, exist_ok=True)
        for entry in str(src["oppnet"]).split(";"):
            if entry.strip():
                fmt, path = entry.split("=", 1)
                (d / fmt.strip()).mkdir(exist_ok=True)
                for f in Path(path.strip()).iterdir():
                    if f.is_file():
                        shutil.copyfile(f, d / fmt.strip() / f.name)
        src["oppnet"] = d
    if "sideboarder" in src:
        net = src["sideboarder"]
        d = stage / ("sideboarder_" + hashlib.sha256(str(net).encode()).hexdigest()[:16])
        d.mkdir(parents=True, exist_ok=True)
        for f in sorted(net.parent.glob(net.name + "*")):
            shutil.copyfile(f, d / ("board.sbnet" + f.name[len(net.name):]))
        src["sideboarder"] = d
    key = hashlib.sha256(json.dumps({"files": {r: (pilot_files_of(r, p)) for r, p in sorted(src.items())},
                                     "settings": settings}, sort_keys=True).encode()).hexdigest()[:16]
    dst = make_pilot(root / "data" / "az" / "pilots" / key, settings, **src)
    return keep + [f"-Daz.pilot={dst.as_posix()}"]


# A bundle's properties no build reads any more (the four UI-view switches the JVM now derives from -Daz.agent).
RETIRED_BUNDLE_KEYS = {"az.nocombatview", "az.noviewkw", "az.nozoneview", "az.noviewlookup"}


def props_flags(props_file: Path) -> list:
    """A bundle's azagent.properties as -D flags, ${bundle} resolved and its retired keys dropped. Read-only: the bundle
    is left as it is, for a build that still reads it."""
    props_file = Path(props_file).resolve()
    base = props_file.parent.as_posix()
    flags = []
    for line in props_file.read_text(encoding="utf-8").splitlines():
        k, _, v = line.strip().partition("=")
        if not k or k.startswith("#") or k in RETIRED_BUNDLE_KEYS:
            continue
        flags.append(f"-D{k}={v.replace('${bundle}', base)}")
    return flags


def expand_props(flags: list) -> list:
    """`flags` with a -Daz.propsfile=<bundle's azagent.properties> replaced by that file's settings (props_flags),
    placed first so a flag on the launch line still wins over the file."""
    files = [str(f).split("=", 1)[1].strip().strip('"') for f in flags if str(f).startswith("-Daz.propsfile=")]
    if not files:
        return list(flags)
    rest = [f for f in flags if not str(f).startswith("-Daz.propsfile=")]
    return [x for pf in files for x in props_flags(Path(pf))] + rest


def bundle_flags(bundle: Path, main: str = "forge.azbridge.ForgeHost") -> list:
    """A bundle's azagent.properties as launch flags (props_flags): its pilot files and settings as one pilot directory,
    its build settings in its stack. Read-only: the bundle itself is left as it is."""
    return stack_from_flags(pilot_from_flags(props_flags(Path(bundle) / "azagent.properties"), main))


def stack_from_flags(flags: list, root: Path | None = None) -> list:
    """`flags` with the builder's settings (STACK_SETTING_KEYS) folded into the stack -Daz.stack names: a stack with
    the same files and those settings, content-addressed under <root>/data/az/stacks/ (files hard-linked). Refused when
    settings are named and no stack is (they act only in the net builder, which reads a stack)."""
    root = Path(root) if root is not None else data_root()
    settings, keep, stack_at = {}, [], None
    for f in flags:
        s = str(f)
        k = s[2:].split("=", 1)[0] if s.startswith("-Daz.") and "=" in s else ""
        if k in STACK_SETTING_KEYS:
            settings[STACK_SETTING_KEYS[k]] = s.split("=", 1)[1].strip().strip('"')
            continue
        if k == "az.stack":
            stack_at = len(keep)
        keep.append(f)
    if not settings:
        return list(flags)
    if stack_at is None:
        raise SystemExit(f"a launch names the builder settings {sorted(settings)} and no stack (-Daz.stack): they act "
                         f"only in the net builder, which reads one")
    base = Path(str(keep[stack_at]).split("=", 1)[1].strip().strip('"'))
    man = json.loads((base / STACK_MANIFEST).read_text(encoding="utf-8"))
    merged = dict(man.get("settings", {}), **settings)
    role_of = {n: r for r, n in STACK_NAMES.items()}
    sources = {role_of[n]: base / n for n in man["files"]}
    key = hashlib.sha256(json.dumps({"files": man["files"], "settings": merged}, sort_keys=True).encode()).hexdigest()[:16]
    dst = make_stack(root / "data" / "az" / "stacks" / key, merged, **sources)
    keep[stack_at] = f"-Daz.stack={dst.as_posix()}"
    return keep


def job_names() -> set:
    """Every job setting the bridge reads (forge-bridge/.../JobKnown.java, generated by tools/gen_az_registry.py)."""
    src = (ROOT / "forge-bridge" / "src" / "forge" / "azbridge" / "JobKnown.java").read_text(encoding="utf-8")
    return set(re.findall(r'"([a-z0-9_]+)"', src.split("Set.of(", 1)[1]))


# Run settings renamed or folded since launch lines were recorded: old name -> (new name, value conversion).
RENAMED_RUN_SETTINGS = {
    "rrthreads": ("threads", str),
    "gametimeout": ("gamecapsec", lambda ms: str(int(ms) // 1000)),
}
# Settings that only recorded what the JVM now records itself (SelfPlay's positional decks).
RECORDED_ONLY_RUN_SETTINGS = {"deck0", "deck1"}


def run_from_flags(flags: list, root: Path | None = None) -> list:
    """`flags` with every job setting (-Daz.<name> for a name in JobKnown) moved into ONE run file, named by -Daz.run:
    a properties file content-addressed under <root>/data/az/runs/ (the same settings are the same file, and a corpus's
    run conditions record each setting under its az.<name> spelling). The last occurrence of a setting wins, as in the
    JVM. Flags naming none come back unchanged; a launch naming -Daz.run and job settings is refused."""
    root = Path(root) if root is not None else data_root()
    jobs = job_names()
    vals, keep = {}, []
    for f in flags:
        s = str(f)
        k = s[5:].split("=", 1)[0] if s.startswith("-Daz.") and "=" in s else ""
        if k in RENAMED_RUN_SETTINGS:          # a recorded launch line's old spelling
            new, conv = RENAMED_RUN_SETTINGS[k]
            s, k = f"-Daz.{new}={conv(s.split('=', 1)[1].strip().strip(chr(34)))}", new
        elif k in RECORDED_ONLY_RUN_SETTINGS:  # a record the JVM now writes itself
            continue
        if k in jobs:
            vals[k] = s.split("=", 1)[1].strip().strip('"')
            continue
        keep.append(f)
    if not vals:
        return list(flags)
    if any(str(f).startswith("-Daz.run=") for f in keep):
        raise SystemExit(f"a launch names -Daz.run and job settings {sorted(vals)}: the run file holds them")
    body = "".join(f"{k}={v.replace(chr(92), '/')}\n" for k, v in sorted(vals.items()))
    d = root / "data" / "az" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    f = d / (hashlib.sha256(body.encode("utf-8")).hexdigest()[:16] + ".properties")
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf-8", newline="\n")
        replace_retry(tmp, f)
    return keep + [f"-Daz.run={f.as_posix()}"]


def recorded_pilot_file(run_conditions, role: str, default=None):
    """The file a recorded run read for a pilot role (a corpus's format.json run_conditions, as "k=v" strings or a
    dict): its -Daz.pilot directory's, for runs since the pilot directory; else the per-file key older runs named
    (az.matrix for the card matrix, ...); else `default`."""
    rc = run_conditions if isinstance(run_conditions, dict) else dict(
        x.split("=", 1) for x in run_conditions if isinstance(x, str) and "=" in x)
    if rc.get("az.pilot"):
        name = PILOT_NAMES.get(role) or PILOT_DIRS[role]
        p = Path(rc["az.pilot"]) / name
        return str(p) if p.exists() else default
    for k, r in FLAG_ROLES.items():
        if r == role and rc.get(k) and k not in ("az.pilotweights", "az.pilotmatrix"):
            return rc[k]
    for k, r in FLAG_ROLES.items():
        if r == role and rc.get(k):
            return rc[k]
    return default


def pilot_files_of(role: str, p: Path):
    """A role's content identity: its file's sha256, or {relative path: sha256} of a directory role's files; a role with
    a sidecar present beside it (PILOT_SIDECARS) is {suffix: sha256} of the file ("") and the sidecars."""
    p = Path(p)
    if role in PILOT_DIRS:
        return {f.relative_to(p).as_posix(): sha256(f) for f in sorted(p.rglob("*")) if f.is_file()}
    side = {s: sha256(Path(str(p) + s)) for s in PILOT_SIDECARS.get(role, ()) if Path(str(p) + s).is_file()}
    return {"": sha256(p), **side} if side else sha256(p)


def bundle_stack_sources(bundle: Path) -> dict:
    """{role: path} of a bundle's draft/build files: from its azagent.properties' per-file keys (a bundle written before
    the stack layout), else from the fixed names."""
    bundle = Path(bundle).resolve()
    out = {}
    props = bundle / "azagent.properties"
    if props.exists():
        for line in props.read_text(encoding="utf-8").splitlines():
            k, _, v = line.strip().partition("=")
            if k in STACK_BUNDLE_KEYS and v:
                out[STACK_BUNDLE_KEYS[k]] = Path(v.replace("${bundle}", str(bundle)))
    for r, n in STACK_NAMES.items():
        if r not in out and (bundle / n).is_file():
            out[r] = bundle / n
    return out


def stack_from_bundle(bundle: Path, dst: Path, **override) -> Path:
    """A bundle's stack at `dst`, with `override` roles (a run's own nets or value table) in place of the bundle's; a
    role overridden with None is left out."""
    s = bundle_stack_sources(bundle)
    for r in override:
        # a file's companion belongs to that file: the run's spell net with the bundle's .wwd.tsv would be a pairing
        # nobody made
        s.pop({"builder_spell": "builder_spell_wwd", "residual": "residual_scale"}.get(r, ""), None)
    s.update(override)
    man = Path(bundle) / STACK_MANIFEST
    settings = json.loads(man.read_text(encoding="utf-8")).get("settings", {}) if man.exists() else {}
    return make_stack(dst, settings, **s)


def bundle_to_stack(bundle: Path, settings: dict | None = None) -> bool:
    """Make a bundle its own stack, in place: each draft/build file its azagent.properties names by a per-file key is
    hard-linked under the stack's fixed name inside the bundle (a link costs no space; card_matrix.bin serves as
    draft_matrix.bin where the two are one file), stack.json records the digests, and the per-file keys give way to
    az.stack=${bundle}. The app (AppDraft, through AgentConfig) then reads the bundle as -Daz.stack. True when it
    changed anything; a bundle already in the layout is left as it is."""
    bundle = Path(bundle).resolve()
    props_p = bundle / "azagent.properties"
    lines = props_p.read_text(encoding="utf-8").splitlines()
    src = {}
    keep = []
    for line in lines:
        k, _, v = line.strip().partition("=")
        if k in STACK_BUNDLE_KEYS and v:
            src[STACK_BUNDLE_KEYS[k]] = Path(v.replace("${bundle}", str(bundle)))
        else:
            keep.append(line)
    if not src:
        return False
    for r, comp, suffix in (("builder_spell", "builder_spell_wwd", ".wwd.tsv"), ("residual", "residual_scale", ".scale")):
        if r in src and src[r].with_name(src[r].name + suffix).is_file():
            src[comp] = src[r].with_name(src[r].name + suffix)
    files = {}
    for r, p in src.items():
        out = bundle / STACK_NAMES[r]
        if p.resolve() != out.resolve():
            if out.exists():
                if sha256(out) != sha256(p):
                    raise SystemExit(f"{bundle}: {out.name} exists and is not {p.name}")
            else:
                try:
                    os.link(p, out)
                except OSError:
                    shutil.copyfile(p, out)
        files[STACK_NAMES[r]] = sha256(out)
    # a table the bundle carries under its stack name with no per-file key (a stack's pair, play, joint and position
    # tables, carried by --stack) is the stack's too: the JVM refuses a stack file its manifest does not list
    for name in STACK_NAMES.values():
        if name not in files and (bundle / name).is_file():
            files[name] = sha256(bundle / name)
    (bundle / STACK_MANIFEST).write_text(json.dumps({"files": files, "settings": {k: str(v) for k, v in
                                                                                 (settings or {}).items()},
                                                     "sources": {STACK_NAMES[r]: str(p) for r, p in
                                                                                src.items()}}, indent=1) + "\n",
                                         encoding="utf-8")
    keep.append("az.stack=${bundle}")
    props_p.write_text("\n".join(keep) + "\n", encoding="utf-8")
    return True


SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]


def from_archive(arc: Path) -> tuple[dict, dict]:
    """The pilot stack an archived generation recorded: (bundle name -> source, what it is)."""
    man = json.loads((arc / "manifest.json").read_text(encoding="utf-8"))
    side = sorted((arc / "solver").glob("sidecar_*"))
    matrix_side = [p for p in side if p.name.startswith("sidecar_0_")]
    index_side = [p for p in side if p.name.startswith("sidecar_1_")]
    assert len(matrix_side) == 1 and len(index_side) == 1, "the archive's solver needs its matrix and index sidecars"
    files = {
        "pilot.bin": arc / "pilot" / Path(man["pilot_bin"]).name,
        "solver_value.bin": arc / "solver" / Path(man["solver_value"]).name,
        "solver_matrix.bin": matrix_side[0],
        "solver_card_index.txt": index_side[0],
        "mull_head.txt": arc / "mull" / Path(man["mull_head"]).name,
        "card_index.txt": arc / "repr" / "card_index.txt",
        "card_matrix.bin": arc / "repr" / "card_matrix.bin",
    }
    what = {"archive": str(arc), "gen": man["gen"], "pilot_run": man.get("pilot_run"), "sets": man["sets"],
            "jvm_flags": (man["eval_flags"].get("jvm_flags") or "")}
    return files, what


def from_stack(a: argparse.Namespace, droot: Path) -> tuple[dict, dict]:
    """A pilot stack named file by file (one being evaluated, not yet archived), exactly as its eval was launched.
    The solver value net is read through its own matrix and card index when its <bin>.matrix sidecar names them;
    without one it reads the pilot's, as its eval did."""
    res = lambda p: p if p.is_absolute() else droot / p
    sv = res(a.solver_value)
    index = res(a.card_index) if a.card_index else res(a.repr) / "card_index.txt"
    matrix = res(a.card_matrix) if a.card_matrix else res(a.repr) / "card_matrix.bin"
    side = Path(str(sv) + ".matrix")
    if side.is_file():
        lines = [l.strip() for l in side.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 2, f"{side}: expected two lines (matrix, card index), got {len(lines)}"
    else:
        lines = [str(matrix), str(index)]
    files = {
        "pilot.bin": res(a.pilot_weights),
        "solver_value.bin": sv,
        "solver_matrix.bin": Path(lines[0]),
        "solver_card_index.txt": Path(lines[1]),
        "mull_head.txt": res(a.mull_head),
        "card_index.txt": index,
        "card_matrix.bin": matrix,
    }
    # a head exported with every catalog card's vector reads it from beside the export
    allcards = Path(str(files["mull_head.txt"]) + ".allcards.bin")
    if allcards.is_file():
        files["mull_head.txt.allcards.bin"] = allcards
    what = {"stack": {k: str(v) for k, v in files.items()}, "sets": a.sets, "jvm_flags": a.jvm_flags}
    if a.pilot_config is not None:
        what["pilot_config"] = str(a.pilot_config)
    return files, what


def read_dck(path: Path) -> tuple[str, list[str]]:
    """A .dck's text and its sorted main-deck card names, one per copy (MulliganHead's V-table key order)."""
    text = path.read_text(encoding="utf-8")
    main, section = [], None
    for line in text.splitlines():
        t = line.strip()
        if t.startswith("[") and t.endswith("]"):
            section = t[1:-1].lower()
        elif section == "main" and t and t[0].isdigit():
            n, name = t.split(" ", 1)
            main += [name.split("|")[0].strip()] * int(n)
    return text, sorted(main)


def constructed_files(a: argparse.Namespace, out: Path, droot: Path, mull_head: Path) -> dict:
    """The constructed pilot's other inputs, written into the bundle; returns the properties that name them."""
    res = lambda p: p if p.is_absolute() else droot / p
    props = {}
    if a.oppnet is not None:
        d = out / "oppnet"
        d.mkdir(exist_ok=True)
        for f in sorted(res(a.oppnet).iterdir()):
            if f.is_file():
                shutil.copyfile(f, d / f.name)
    if a.sideboarder is not None:
        src = res(a.sideboarder)
        d = out / "sideboarder"
        d.mkdir(exist_ok=True)
        # the net and every <net>.<suffix> sidecar it reads (cards, prior, temp, usual, field, fixtures), renamed alike
        for f in sorted(src.parent.glob(src.name + "*")):
            shutil.copyfile(f, d / ("board.sbnet" + f.name[len(src.name):]))
    if a.decks is not None:
        names = {}
        if a.deck_names is not None:
            for line in res(a.deck_names).read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    k, v = line.split("\t", 1)
                    names[k.strip()] = v.strip()
        d = out / "decks"
        if d.is_dir():
            shutil.rmtree(d)
        d.mkdir()
        mains = set()
        for line in res(a.decks).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            src = res(Path(line.strip()))
            text, main = read_dck(src)
            name = names.get(src.stem, src.stem)
            if re.search(r"(?m)^Name=", text) is None:
                raise SystemExit(f"{src}: no Name= line to rename")
            text = re.sub(r"(?m)^Name=.*$", lambda _: "Name=" + name, text, count=1)
            (d / (re.sub(r"[^\w .()-]", "_", name) + ".dck")).write_text(text, encoding="utf-8")
            mains.add("|".join(main))
        props["az.appdecks"] = "${bundle}/decks"
        # The V tables of these lists' mains, from the head's own cache: exact (each row is keyed by the head's
        # digest), and it spares the app building them at its first mulligan. Boarded mains are built when met.
        cache = Path(str(mull_head) + ".vcache.tsv")
        if cache.is_file():
            kept = 0
            with open(cache, encoding="utf-8") as fin, \
                    open(out / "mull_head.txt.vcache.tsv", "w", encoding="utf-8", newline="\n") as fout:
                for row in fin:
                    f = row.split("\t", 4)
                    if len(f) > 3 and f[3].rsplit("#", 1)[0] in mains:
                        fout.write(row)
                        kept += 1
            print(f"  mulligan V tables for the lists' mains: {kept} rows", flush=True)
    return props


# The draft agent of an archived generation: bundle name -> path inside the archive. The sideboard head reads its
# win-when-drawn table from beside the spell net (<spell net>.wwd.tsv), so the two keep that pairing of names.
DRAFT_FILES = {
    "drafter.bin": "work/drafter_cur.bin",
    "builder_spell.bin": "work/builder_spell_cur.bin",
    "builder_spell.bin.wwd.tsv": "work/builder_spell_cur.bin.wwd.tsv",
    "builder_land.bin": "work/builder_land_cur.bin",
    "draft_universe.bin": "repr/draft_universe.bin",
    "draft_matrix.bin": "repr/card_matrix.bin",
}


def draft_stack(arc: Path) -> tuple[dict, dict]:
    """The drafter and factored builder an archived generation was evaluated with, over its own universe and matrix:
    (bundle name -> source, what it is). Its card index is returned too, for the check that it is the pilot's."""
    man = json.loads((arc / "manifest.json").read_text(encoding="utf-8"))
    files = {name: arc / rel for name, rel in DRAFT_FILES.items()}
    what = {"draft_archive": str(arc), "draft_gen": man["gen"], "draft_eval": man.get("eval"),
            "draft_jvm_flags": man["eval_flags"].get("jvm_flags") or "",
            "draft_temperature": str(man["eval_flags"].get("temps", "0"))}
    return files, dict(what, draft_card_index=arc / "repr" / "card_index.txt")


def draft_named(a: argparse.Namespace, droot: Path) -> tuple[dict, dict]:
    """The drafter and factored builder named file by file (a draft stack not archived yet), as draft_stack returns
    an archive's: (bundle name -> source, what it is, with the card index the draft nets were built over)."""
    res = lambda p: p if p.is_absolute() else droot / p
    named = {"drafter.bin": a.drafter, "builder_spell.bin": a.builder_spell, "builder_land.bin": a.builder_land,
             "draft_universe.bin": a.draft_universe,
             "draft_matrix.bin": a.draft_matrix}
    missing = [k for k, v in named.items() if v is None] + ([] if a.draft_card_index else ["draft card index"])
    if missing:
        raise SystemExit(f"a draft stack named file by file needs every one of its files; missing: {missing}")
    files = {k: res(v) for k, v in named.items()}
    files["builder_spell.bin.wwd.tsv"] = Path(str(files["builder_spell.bin"]) + ".wwd.tsv")
    what = {"draft_stack": {k: str(v) for k, v in files.items()}, "draft_jvm_flags": "",
            "draft_temperature": a.draft_temperature}
    return files, dict(what, draft_card_index=res(a.draft_card_index))


def draft_from_stack(a: argparse.Namespace, droot: Path) -> tuple[dict, dict]:
    """A draft/build stack directory (a loop generation's, as phase4_loop.run_stack writes it) as the bundle's draft
    side: every file its stack.json lists, under its own name and checked against its digest, and its settings, as
    draft_stack returns an archive's. A stack holds no card index, so the one its universe and matrix were built over
    is named (--draft-card-index)."""
    st = a.stack if a.stack.is_absolute() else droot / a.stack
    man = json.loads((st / STACK_MANIFEST).read_text(encoding="utf-8"))
    files = {}
    for name, digest in man["files"].items():
        if sha256(st / name) != digest:
            raise SystemExit(f"{st / name}: changed after the stack was made")
        files[name] = st / name
    missing = [n for n in ("drafter.bin", "builder_spell.bin", "builder_land.bin", "draft_universe.bin",
                           "draft_matrix.bin") if n not in files]
    if missing or a.draft_card_index is None:
        raise SystemExit(f"--stack {st}: a bundle's draft side needs {missing or 'the stack'}"
                         + ("" if a.draft_card_index else " and --draft-card-index"))
    files.setdefault("builder_spell.bin.wwd.tsv", st / "builder_spell.bin.wwd.tsv")
    what = {"draft_stack": str(st), "draft_stack_sources": man.get("sources", {}), "draft_jvm_flags": "",
            "draft_temperature": a.draft_temperature, "draft_stack_settings": man.get("settings", {})}
    idx = a.draft_card_index if a.draft_card_index.is_absolute() else droot / a.draft_card_index
    return files, dict(what, draft_card_index=idx)


def index_rows(p: Path) -> list[str]:
    """A card index's rows without its comment lines: the '# matrix <sig>' header names the matrix the index was paired
    with, so two indexes over the same cards for two matrices differ only there."""
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, help="an archived generation, e.g. data/az/p5r/archive/g056")
    ap.add_argument("--pilot-weights", type=Path, help="instead of --archive: the pilot net (.bin)")
    ap.add_argument("--solver-value", type=Path, help="with --pilot-weights: the combat solver's value net (.bin)")
    ap.add_argument("--mull-head", type=Path, help="with --pilot-weights: the mulligan head (.mull.txt)")
    ap.add_argument("--repr", type=Path, help="with --pilot-weights: the card representation the pilot reads "
                                              "(a folder holding card_index.txt and card_matrix.bin)")
    ap.add_argument("--card-index", type=Path, help="instead of --repr: the card index (with --card-matrix)")
    ap.add_argument("--card-matrix", type=Path, help="instead of --repr: the card matrix (with --card-index)")
    ap.add_argument("--sets", nargs="*", default=SETS,
                    help="with --pilot-weights: the sets the agent plays, whose cards' matrix rows alone are held and "
                         "whose drafts alone are offered; give none to hold every card")
    ap.add_argument("--jvm-flags", default="", help="with --pilot-weights: the eval's extra -D flags, e.g. "
                                                    "'-Daz.bo3=1 -Daz.xexpand=1' (path flags are the bundle's own)")
    ap.add_argument("--pilot-config", type=Path,
                    help="instead of --pilot-weights/--solver-value/--mull-head: the pilot's recorded config "
                         "(checkpoints/<run>/pilot_config.json), whose paths name all three")
    ap.add_argument("--app-mode", choices=("draft", "constructed"), default="draft",
                    help="what the app offers with this bundle (ForgeHost -Daz.appmode)")
    ap.add_argument("--app-title", default="", help="the mode's name in the desktop launcher's chooser")
    ap.add_argument("--app-desc", default="", help="one line under it")
    ap.add_argument("--oppnet", type=Path, help="constructed: the opponent-estimator nets' folder (-Daz.oppnet)")
    ap.add_argument("--sideboarder", type=Path, help="constructed: the sideboarding net export (-Daz.sideboarder)")
    ap.add_argument("--decks", type=Path, help="constructed: a list of .dck paths, the lists the app offers")
    ap.add_argument("--deck-names", type=Path, help="with --decks: a TSV of .dck stem -> the name the app shows")
    ap.add_argument("--draft-archive", type=Path,
                    help="the archived generation whose drafter and builders draft and build for the bot seats "
                         "(default with --archive: the same archive; required with --pilot-weights)")
    ap.add_argument("--drafter", type=Path,
                    help="with --draft-archive: that generation's drafter re-exported (e.g. stamped with the pip "
                         "columns the current loader requires, tools/stamp_pip_columns.py) in place of the archived one")
    ap.add_argument("--builder-spell", type=Path, help="instead of --draft-archive: the spell net")
    ap.add_argument("--builder-land", type=Path, help="instead of --draft-archive: the land-count net")
    ap.add_argument("--draft-universe", type=Path, help="instead of --draft-archive: the draft universe")
    ap.add_argument("--draft-matrix", type=Path, help="instead of --draft-archive: the draft nets' card matrix")
    ap.add_argument("--draft-card-index", type=Path,
                    help="instead of --draft-archive: the card index the draft universe and matrix were built over")
    ap.add_argument("--draft-temperature", default="0", help="instead of --draft-archive: the drafter's temperature")
    ap.add_argument("--stack", type=Path,
                    help="instead of --draft-archive or the draft files: a draft/build stack directory (stack.json and "
                         "its files, e.g. phase4_loop.run_stack's): the bot seats draft and build with every file and "
                         "setting it holds; needs --draft-card-index")
    ap.add_argument("--opp-prior", type=Path,
                    help="the opponent-estimate prior the stack was evaluated with (default: the current "
                         "data/az/opp_prior.tsv)")
    ap.add_argument("--solver-censor", type=Path,
                    help="the judge's censored card rows (tools/censor_card_rows.py), which extend the solver's matrix: "
                         "the pilot's optional solver_censor.bin")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    droot = data_root()
    if a.pilot_config is not None:
        from tools import pilot_config
        if not a.pilot_config.is_absolute():
            a.pilot_config = droot / a.pilot_config        # checkpoints/ is gitignored: the main checkout's
        paths = pilot_config.read(a.pilot_config)["paths"]
        a.pilot_weights = a.pilot_weights or Path(paths["weights"])
        a.solver_value = a.solver_value or Path(paths["solver_value"])
        a.mull_head = a.mull_head or Path(paths["mull_head"])
    if (a.archive is None) == (a.pilot_weights is None):
        raise SystemExit("name the pilot stack either by --archive or by --pilot-weights (with --solver-value, "
                         "--mull-head and --repr)")
    if a.archive is not None:
        files, what = from_archive(a.archive if a.archive.is_absolute() else droot / a.archive)
    else:
        if a.repr is None and (a.card_index is None or a.card_matrix is None):
            raise SystemExit("--pilot-weights needs the card representation the pilot reads: --repr, or "
                             "--card-index with --card-matrix")
        if a.solver_value is None or a.mull_head is None:
            raise SystemExit("--pilot-weights needs --solver-value, --mull-head and --repr: a pilot without the "
                             "solver or mulligan head it was evaluated with is a different agent")
        files, what = from_stack(a, droot)
    named_draft = a.builder_spell is not None
    if named_draft and a.stack is not None:
        raise SystemExit("name the draft side once: --stack or the draft files")
    darc = None if (named_draft or a.stack is not None) else (a.draft_archive or a.archive)
    drafting = a.app_mode == "draft"
    if drafting and darc is None and not named_draft and a.stack is None:
        raise SystemExit("--pilot-weights needs --draft-archive (or the draft stack's files): the bot seats draft "
                         "and build with that generation's drafter and builders")
    if drafting:
        if a.stack is not None:
            dfiles, dwhat = draft_from_stack(a, droot)
        elif named_draft:
            dfiles, dwhat = draft_named(a, droot)
        else:
            dfiles, dwhat = draft_stack(darc if darc.is_absolute() else droot / darc)
        draft_index = dwhat.pop("draft_card_index")
        if a.drafter is not None and not named_draft:
            dfiles["drafter.bin"] = a.drafter if a.drafter.is_absolute() else droot / a.drafter
            dwhat["drafter"] = str(dfiles["drafter.bin"])
        if not dfiles["builder_spell.bin.wwd.tsv"].is_file():
            del dfiles["builder_spell.bin.wwd.tsv"]      # a spell net trained without the win-when-drawn input
        # One card index serves every net (DraftPilot.prepareCardIndex keeps one set of matrix rows for all of them).
        if index_rows(draft_index) != index_rows(files["card_index.txt"]):
            raise SystemExit(f"the draft generation's card index ({draft_index}) is not the pilot's: its matrix rows "
                             f"would name other cards")
        files.update(dfiles)
        what.update(dwhat)
    # An archive keeps the prior's log, not the prior: this is the CURRENT one, recorded as such in the manifest.
    if a.opp_prior is not None:
        files["opp_prior.tsv"] = a.opp_prior if a.opp_prior.is_absolute() else droot / a.opp_prior
        what["opp_prior"] = str(files["opp_prior.tsv"])
    else:
        files["opp_prior.tsv"] = droot / "data" / "az" / "opp_prior.tsv"
    if a.solver_censor is not None:
        files["solver_censor.bin"] = a.solver_censor if a.solver_censor.is_absolute() else droot / a.solver_censor
        what["solver_censor"] = str(files["solver_censor.bin"])
    # The layout spec belongs to the classes the app runs, which are built from this checkout.
    files["encoder_layout.txt"] = ROOT / "data" / "encoder_layout.txt"
    for name, src in files.items():
        if not src.is_file():
            raise SystemExit(f"missing {src} (for {name})")
    # A solver trained through the pilot's own matrix and index names them again: one copy serves both, and the
    # properties point the solver at it. Compared by content, so a different file under the same name never merges.
    solver_files = {"solver_matrix.bin": "card_matrix.bin", "solver_card_index.txt": "card_index.txt"}
    shared = all(sha256(files[s]) == sha256(files[p]) for s, p in solver_files.items())
    if shared:
        for s in solver_files:
            del files[s]
    # Likewise the draft nets' matrix, when the draft generation's is the pilot's.
    draft_shared = drafting and sha256(files["draft_matrix.bin"]) == sha256(files["card_matrix.bin"])
    if draft_shared:
        del files["draft_matrix.bin"]
    a.out.mkdir(parents=True, exist_ok=True)
    for s in list(solver_files) + ["draft_matrix.bin"]:
        (a.out / s).unlink(missing_ok=True)          # a previous bundle's copy in a reused folder
    record = dict(what, files={}, solver_reads_pilot_matrix=shared, draft_reads_pilot_matrix=draft_shared)
    for name, src in files.items():
        dst = a.out / name
        shutil.copyfile(src, dst)
        record["files"][name] = {"origin": str(src), "sha256": sha256(dst), "bytes": dst.stat().st_size}
        print(f"  {name:<24} {dst.stat().st_size / 1e6:8.1f} MB  <- {src}", flush=True)
    props = {
        "az.agent": "1",
        "az.gpu": "0",
        "az.twinonly": "1",
        "az.memocap": "1024",
        "az.lkicache": "0",
        "az.cardsets": ",".join(what["sets"]),
        "az.repo": "${bundle}",
        # the bundle is its own pilot: pilot.json (written below) records its pilot files and settings
        "az.pilot": "${bundle}",
        "az.appmode": a.app_mode,
        "az.apptitle": a.app_title or a.app_mode,
        "az.appdesc": a.app_desc,
    }
    if drafting:
        props.update({
            # the bot seats' drafter and builders (forge.azbridge.AppDraft), at the draft eval's temperature
            "az.draftnet": "${bundle}/drafter.bin",
            "az.buildernet": "${bundle}/builder_spell.bin",
            "az.buildlandnet": "${bundle}/builder_land.bin",
            "az.universe": "${bundle}/draft_universe.bin",
            "az.matrix": "${bundle}/" + ("card_matrix.bin" if draft_shared else "draft_matrix.bin"),
            "az.drafttemp": what["draft_temperature"],
        })
    else:
        props.update(constructed_files(a, a.out, droot, files["mull_head.txt"]))
    pilot_settings, stack_settings = {}, {}
    for flag in (what["jvm_flags"] + " " + what.get("draft_jvm_flags", "")).split():
        if flag.startswith("-D") and "=" in flag:
            k, v = flag[2:].split("=", 1)
            if k in SETTING_KEYS:
                pilot_settings[SETTING_KEYS[k]] = v
                continue
            if k in STACK_SETTING_KEYS:
                stack_settings[STACK_SETTING_KEYS[k]] = v
                continue
            if k in PILOT_KEYS:
                mine = a.out / PILOT_KEYS[k]
                if not mine.is_file() and k in ("az.solvermatrix", "az.solvercardindex"):
                    mine = a.out / {"az.solvermatrix": "card_matrix.bin", "az.solvercardindex": "card_index.txt"}[k]
                if not mine.is_file() or sha256(mine) != sha256(Path(v)):
                    raise SystemExit(f"-D{k}={v} is not the bundle's own {mine.name}: the pilot would differ")
                continue
            if re.match(r"^([A-Za-z]:)?[\\/]", v):
                carry_path_flag(k, Path(v), props, a.out, record)
                continue
            props.setdefault(k, v)
    for k, v in what.get("draft_stack_settings", {}).items():
        if stack_settings.get(k, v) != v:
            raise SystemExit(f"--stack sets {k}={v} and a flag sets {k}={stack_settings[k]}: two different builders")
        stack_settings[k] = v
    src = f"archived generation {what['gen']} ({what['archive']})" if "archive" in what else "a named pilot stack"
    lines = [f"# Our agent in Forge's app, from {src}.",
             "# Written by tools/agent_bundle.py; ${bundle} is this file's folder (forge.azbridge.AgentConfig)."]
    lines += [f"{k}={v}" for k, v in props.items()]
    (a.out / "azagent.properties").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if drafting:
        # what drafts and builds is the bundle itself, read as one stack (-Daz.stack)
        bundle_to_stack(a.out, stack_settings)
        props = {k: v for k, v in (ln.split("=", 1) for ln in (a.out / "azagent.properties").read_text(
            encoding="utf-8").splitlines() if "=" in ln and not ln.startswith("#"))}
    write_pilot_manifest(a.out, pilot_settings)
    record["properties"] = props
    (a.out / "manifest.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    total = sum(f["bytes"] for f in record["files"].values())
    print(f"bundle {a.out}: {len(files)} files, {total / 1e6:.0f} MB, azagent.properties + manifest.json", flush=True)


def carry_path_flag(key: str, src: Path, props: dict, out: Path, record: dict) -> None:
    """A -D flag naming a file on the machine that ran the eval: the bundle carries the file and the flag names its
    copy. A property the bundle already sets from its own files keeps the bundle's file, which must be this one by
    content: two files under one property would be two different agents.

    Two flags may name one file (the drafter's and the builder's colour terms are one table): the second shares the
    copy the first carried, by content. A FILE.scale beside the file travels with it, because its reader opens
    FILE + ".scale" (-Daz.draftresidual's pinned scale); without it the agent would refuse to start, or worse, a
    reader with a default would run on a different scale than the eval did."""
    if not src.is_file():
        raise SystemExit(f"-D{key}={src}: no such file; the bundle cannot carry it")
    own = props.get(key, "")
    if own.startswith("${bundle}/"):
        mine = out / own[len("${bundle}/"):]
        if sha256(mine) != sha256(src):
            raise SystemExit(f"-D{key}={src} is not the bundle's own {mine.name} for that property")
        print(f"  -D{key}: the bundle's own {mine.name} (same content)", flush=True)
        return
    if key in props:
        raise SystemExit(f"-D{key}={src}: the bundle already sets {key}={props[key]}")
    if src.name in record["files"]:
        if record["files"][src.name]["sha256"] != sha256(src):
            raise SystemExit(f"-D{key}={src}: the bundle already carries another file named {src.name}")
        props[key] = "${bundle}/" + src.name
        print(f"  -D{key}: shares the bundle's {src.name} (same content)", flush=True)
        return
    for f in (src, src.with_name(src.name + ".scale")):
        if f is not src and not f.is_file():
            continue
        if f is not src and f.name in record["files"]:
            raise SystemExit(f"{f}: the bundle already carries another file named {f.name}")
        dst = out / f.name
        shutil.copyfile(f, dst)
        record["files"][f.name] = {"origin": str(f), "sha256": sha256(dst), "bytes": dst.stat().st_size}
        print(f"  {f.name:<24} {dst.stat().st_size / 1e6:8.1f} MB  <- {f}  (-D{key})", flush=True)
    props[key] = "${bundle}/" + src.name


if __name__ == "__main__":
    sys.exit(main())
