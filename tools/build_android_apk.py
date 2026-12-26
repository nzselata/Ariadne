"""How do we build Forge's Android app with our agent inside it?

Forge's Android build compiles its modules one at a time (core -> game -> ai -> gui), but our patched Forge classes
in the lower modules call into forge.azbridge, which itself needs forge-gui: a cycle no per-module compile can
satisfy. The desktop build avoids it by compiling everything in one javac run; this does the same and then merges at
the BYTECODE level, where Android's single class loader makes the cycle irrelevant:

  1. generate the Vector-API-free Linalg (tools/gen_android_linalg.py);
  2. compile, in ONE javac --release 17 run against Forge's own Android-side module jars, every patch-src class that
     build.cmd lists plus forge.azbridge with the forge-bridge/android-src stand-ins laid over it -- so a desktop-only
     dependency fails HERE, not on the device;
  3. rebuild each module jar from a pristine copy with its patched classes swapped in (inner classes included) and
     forge.azbridge added to forge-gui;
  4. run Forge's own APK packaging (android-debug profile) offline against those jars, from a derived POM that gives
     the app its own application id and forge-bridge/android-res as an overlay on Forge's res/ (launcher icon and name), so
     it installs beside Forge's app instead of replacing it.

It expects a Forge worktree whose modules are already installed at their own version (so nothing a desktop build
resolves is ever touched), reached through short paths because the Android plugin launches D8 through cmd.exe and its
8191-character command line: --forge-tree C:\\fa and --repo C:\\m2 (directory junctions).

    .venv/Scripts/python.exe -m tools.build_android_apk --out <dir>
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FB = ROOT / "forge-bridge"
VERSION = "2.0.14-azagent-SNAPSHOT"
MODULES = ("forge-core", "forge-game", "forge-ai", "forge-gui", "forge-gui-mobile")
JDK17 = Path(r"C:\Program Files\BellSoft\LibericaJDK-17")
JAVAC25 = Path(r"C:\Users\nadav\Documents\jdk-25\bin\javac.exe")
MVN = Path(r"C:\Users\nadav\tools\apache-maven-3.9.16\bin\mvn.cmd")
# The old jar signer in the Android plugin reaches into these JDK internals.
MAVEN_OPTS = ("--add-exports java.base/sun.security.pkcs=ALL-UNNAMED --add-exports java.base/sun.security.x509=ALL-UNNAMED "
              "--add-exports java.base/sun.security.util=ALL-UNNAMED --add-opens java.base/java.lang=ALL-UNNAMED")
BUILD_TOOLS = "35.0.0"
PLATFORM = 35
# The SDK's standard debug key (alias androiddebugkey, password android): one key for every build, so a rebuilt APK
# installs over the last one without uninstalling it and losing the app's data.
DEBUG_KEYSTORE = Path.home() / ".android" / "debug.keystore"
# Desktop-only diagnostics that never run on a device.
EXCLUDE = {"ForgeHostSmoke.java"}
# Library calls Android's runtime lacks that the app never makes, each reviewed (tools/android_api_check.py): a
# missing reference passes only if every method making it matches one of these, so a new caller on the app's path
# fails the build instead of crashing a game on the phone.
ANDROID_API_ALLOW_USERS = [
    r"^forge\.azbridge\.DraftPlay[.$]",                   # the desktop draft harness
    r"^forge\.azbridge\.GameSession\.lambda\$startMatch",  # a game thread our harnesses create; the app attaches
    r"^forge\.azbridge\.CorpusWriter[.$]",                # training corpora, never written by the app
    r"^forge\.azbridge\.DraftRollout[.$]",                # training rollouts
    r"^forge\.azbridge\.SelfPlay[.$]",                    # the desktop self-play harness
    r"^forge\.azbridge\.GameTimes\.write",                # per-game timing tables, written by the harnesses only
    r"^forge\.azbridge\.CombatSolver\.deathProbeReadout",  # -Daz.deathprobe diagnostics, off unless asked for
    r"^forge\.azbridge\.CopyStats[.$]",                   # behind CopyStats.HAS_ALLOC, a runtime check
    r"\.\$deserializeLambda\$$",                          # Java serialization of lambdas, which play never does
]
# Calls the dexer rewrites: JDK 9's covariant Buffer overrides become the base method and a cast for Android.
ANDROID_API_ALLOW_REFS = [r"^java/nio/\w*Buffer\.\w+\("]
# Our app's id. Forge's app is forge.app; a different id installs beside it, and its data lives under
# Android/obb/<APP_ID>/Forge/ (Forge's ASSETS_DIR follows getObbDir()), which is where the device setup pushes res/
# and the agent bundle.
APP_ID = "forge.azagent"
# Android 14: the first release whose core library has the JDK 17 APIs our agent code calls (Stream.toList among them).
MIN_SDK = 34


def run(cmd, log: Path, env=None, cwd=None) -> None:
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    if p.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(map(str, cmd))[:200]}\n" + "\n".join(tail))


def patch_sources() -> list[Path]:
    """The patch-src files build.cmd lists: a patch file it does not list is not compiled on the desktop either."""
    text = (FB / "build.cmd").read_text(encoding="utf-8")
    rels = re.findall(r'patch-src\\([^"]+\.java)', text)
    desktop = [FB / "patch-src" / Path(r.replace("\\", "/")) for r in rels]
    # Patches of classes only the Android app has (forge-gui-mobile): the desktop build never sees them.
    mobile = sorted((FB / "android-patch-src").rglob("*.java"))
    return desktop + mobile


def azbridge_sources(build: Path) -> list[Path]:
    overlay = {p.name: p for p in (FB / "android-src" / "forge" / "azbridge").glob("*.java")}
    gen = build / "gen" / "Linalg.java"
    subprocess.run([sys.executable, "-m", "tools.gen_android_linalg", "--out", str(gen)], cwd=ROOT, check=True)
    overlay["Linalg.java"] = gen
    out = []
    for p in sorted((FB / "src" / "forge" / "azbridge").glob("*.java")):
        if p.name in EXCLUDE:
            continue
        out.append(overlay.pop(p.name, p))
    out += overlay.values()           # a stand-in with no desktop counterpart
    return out


def android_pom(forge_tree: Path, overlay: Path) -> Path:
    """A copy of forge-gui-android's POM whose android-debug profile builds OUR app, written beside the original so
    ${project.basedir} is unchanged. It is Forge's own dev-build recipe: rename the manifest package and give every
    provider an authority under the new id (two installed apps may not share an authority, and Forge's are literal
    strings: '.SentryInitProvider', 'com.mydomain.publicfileprovider'). Forge's app hands the public-file authority to
    ACTION_INSTALL_PACKAGE only, from its self-updater, which our build disables (android-patch-src AssetsDownloader).
    Our resources are laid over Forge's from the overlay android_res() writes."""
    mod = forge_tree / "forge-gui-android"
    text = (mod / "pom.xml").read_text(encoding="utf-8")
    start = text.index("<id>android-debug</id>")
    end = text.index("</profile>", start)
    prof = text[start:end]

    def after(pattern: str, insert: str, replace: str | None = None) -> None:
        """Insert after (or replace) the one match of pattern in the profile: a POM that no longer matches fails
        here rather than building Forge's app under Forge's id."""
        nonlocal prof
        found = list(re.finditer(pattern, prof, re.S))
        assert len(found) == 1, (pattern, len(found))
        m = found[0]
        prof = prof[:m.start()] + (m.group(0) if replace is None else replace) + insert + prof[m.end():]

    ind = " " * 28
    after(r"<resourceDirectory>\$\{project\.basedir\}/res</resourceDirectory>",
          f"\n{ind}<resourceOverlayDirectories>"
          f"\n{ind}    <resourceOverlayDirectory>{overlay.as_posix()}</resourceOverlayDirectory>"
          f"\n{ind}</resourceOverlayDirectories>")
    after(r"<sign>\s*<debug>true</debug>\s*</sign>", f"\n{ind}<renameManifestPackage>{APP_ID}</renameManifestPackage>"
          f"\n{ind}<androidManifestFile>{android_manifest(forge_tree).as_posix()}</androidManifestFile>")
    auth = "".join(f"\n{ind}            <{cls}>{APP_ID}.{suffix}</{cls}>" for cls, suffix in (
        ("io.sentry.android.core.SentryInitProvider", "SentryInitProvider"),
        ("io.sentry.android.core.SentryPerformanceProvider", "SentryPerformanceProvider"),
        ("de.cketti.fileprovider.PublicFileProvider", "publicfileprovider")))
    after(r"<id>update-manifest</id>.*?</execution>",
          f"\n{ind}<execution>"
          f"\n{ind}    <id>azagent-provider-authorities</id>"
          f"\n{ind}    <phase>process-resources</phase>"
          f"\n{ind}    <goals><goal>manifest-update</goal></goals>"
          f"\n{ind}    <configuration>"
          f"\n{ind}        <manifestProviderAuthorities>{auth}"
          f"\n{ind}        </manifestProviderAuthorities>"
          f"\n{ind}    </configuration>"
          f"\n{ind}</execution>")
    out = mod / "pom-azagent.xml"
    out.write_text(text[:start] + prof + text[end:], encoding="utf-8")
    return out


def android_manifest(forge_tree: Path) -> Path:
    """Forge's manifest with the minimum Android raised to MIN_SDK, where the derived POM reads it. Our agent code uses
    the Java library as JDK 17 has it (List.of, Stream.toList, Path.of, ...), which Android ships only from MIN_SDK on:
    on an older device the app would install and then die mid-game on the first such call, so it must refuse to
    install instead. Forge's own app keeps its lower minimum, since its code does not make those calls."""
    mod = forge_tree / "forge-gui-android"
    raw = (mod / "src" / "main" / "AndroidManifest.xml").read_bytes().decode("utf-8")
    old = 'android:minSdkVersion="26"'
    assert raw.count(old) == 1, f"Forge's manifest no longer declares {old}: re-check the minimum it sets"
    dst = mod / "target" / "azagent-manifest" / "AndroidManifest.xml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw.replace(old, f'android:minSdkVersion="{MIN_SDK}"').encode("utf-8"))
    return dst


def android_res(forge_tree: Path) -> Path:
    """forge-bridge/android-res, copied where aapt reads it as an OVERLAY on Forge's res/: a resource of ours replaces
    Forge's of the same name and configuration (the adaptive launcher icon in mipmap-anydpi-v26, which the app's
    minimum SDK makes the icon on every device, and app_name). The copy sits under the Forge tree because the plugin
    hands aapt its paths on a command line, and our tree's path has a space in it."""
    dst = forge_tree / "forge-gui-android" / "target" / "azagent-res"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(FB / "android-res", dst)
    return dst


def module_jar(repo: Path, m: str) -> Path:
    return repo / "forge" / m / VERSION / f"{m}-{VERSION}.jar"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forge-tree", type=Path, default=Path(r"C:\fa"))
    ap.add_argument("--repo", type=Path, default=Path(r"C:\m2"))
    ap.add_argument("--android-home", default=r"C:\Android")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    build = a.out / "build"
    build.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, JAVA_HOME=str(JDK17), ANDROID_HOME=a.android_home, MAVEN_OPTS=MAVEN_OPTS,
               PATH=str(JDK17 / "bin") + os.pathsep + os.environ["PATH"])
    mvn = [str(MVN), "-B", "-o", f"-Dmaven.repo.local={a.repo}"]

    # 1-2: one javac run over patched Forge classes + our package, against the Android-side module jars.
    pristine = build / "pristine"
    pristine.mkdir(exist_ok=True)
    for m in MODULES:
        src, keep = module_jar(a.repo, m), pristine / f"{m}.jar"
        if not keep.exists():
            if not src.exists():
                raise SystemExit(f"{src} is missing: install the Forge modules at {VERSION} first")
            # The repo jar is overwritten with the swapped one below, so only a jar Forge's build produced may seed
            # the pristine copy: one that already holds our package is a previous run's output.
            with zipfile.ZipFile(src) as z:
                if any(n.startswith("forge/azbridge/") for n in z.namelist()):
                    raise SystemExit(f"{src} already holds forge.azbridge (a previous run's output): reinstall the "
                                     f"Forge modules from source, then rerun")
            shutil.copyfile(src, keep)
    cpfile = build / "cp.txt"
    # Online for this step only: the dependency plugin may not be in the local repository yet (Maven Central).
    run([m for m in mvn if m != "-o"] + ["-f", str(a.forge_tree / "forge-gui-mobile" / "pom.xml"), "dependency:build-classpath",
               f"-Dmdep.outputFile={cpfile}"], build / "classpath.log", env=env, cwd=a.forge_tree)
    cp = [str(pristine / f"{m}.jar") for m in MODULES] + cpfile.read_text(encoding="utf-8").strip().split(os.pathsep)
    patched = patch_sources()
    ours = azbridge_sources(build)
    classes = build / "classes"
    shutil.rmtree(classes, ignore_errors=True)
    classes.mkdir()
    argfile = build / "sources.txt"
    argfile.write_text("\n".join('"' + str(p).replace("\\", "/") + '"' for p in patched + ours), encoding="utf-8")
    run([str(JAVAC25), "--release", "17", "-nowarn", "-encoding", "UTF-8", "-cp", os.pathsep.join(cp),
         "-d", str(classes), f"@{argfile}"], build / "javac.log")
    print(f"compiled {len(patched)} patched Forge classes + {len(ours)} forge.azbridge sources", flush=True)
    # javac checked the API against the JDK; this checks it against Android's library, which lacks parts of it.
    from tools.android_api_check import check
    bad = check(classes, Path(a.android_home) / "platforms" / f"android-{PLATFORM}",
                ANDROID_API_ALLOW_REFS, ANDROID_API_ALLOW_USERS)
    if bad:
        raise SystemExit("calls into library code Android does not have, on paths not reviewed as desktop-only:\n"
                         + "\n".join(bad))

    # 3: swap patched classes into pristine module jars; forge.azbridge goes into forge-gui.
    def class_name(p: Path) -> str:
        root = FB / "android-patch-src" if FB / "android-patch-src" in p.parents else FB / "patch-src"
        return str(p.relative_to(root)).replace("\\", "/")[:-5]

    patched_names = {class_name(p) for p in patched}
    compiled = {str(p.relative_to(classes)).replace("\\", "/"): p for p in classes.rglob("*.class")}

    def owner(entry: str) -> str:
        return entry[:-6].split("$", 1)[0]

    placed = set()
    for m in MODULES:
        with zipfile.ZipFile(pristine / f"{m}.jar") as zin:
            names = zin.namelist()
            mine = {owner(n) for n in names if n.endswith(".class")} & patched_names
            out = build / f"{m}.jar"
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
                for n in names:
                    if (n.endswith(".class") and owner(n) in mine) or n.startswith("forge/azbridge/"):
                        continue                              # replaced below, inner classes included
                    zout.writestr(zin.getinfo(n), zin.read(n))
                for e, p in compiled.items():
                    if owner(e) in mine or (m == "forge-gui" and e.startswith("forge/azbridge/")):
                        zout.write(p, e)
                        placed.add(e)
            print(f"  {m}: {len(mine)} patched classes swapped in"
                  + (f", forge.azbridge added" if m == "forge-gui" else ""), flush=True)
        shutil.copyfile(out, module_jar(a.repo, m))
    missing = sorted(owner(e) for e in compiled if e not in placed)
    if missing:
        raise SystemExit("compiled classes with no module to go into: " + ", ".join(sorted(set(missing))[:10]))

    # 4: Forge's own APK packaging, offline, against the swapped jars, as our app (id, icon, name).
    run(mvn + ["-f", str(android_pom(a.forge_tree, android_res(a.forge_tree))), "package", "-P", "android-debug",
               "-DskipTests"], build / "apk.log", env=env, cwd=a.forge_tree)
    apks = sorted((a.forge_tree / "forge-gui-android" / "target").glob("*.apk"), key=lambda p: p.stat().st_mtime)
    dst = a.out / "forge-azagent-debug.apk"
    # 5: Android refuses an APK signed only with the v1 (jar) scheme, which is all the plugin's signer writes, so the
    # package is aligned and re-signed with apksigner (v2/v3) under the SDK's debug key, as Forge's own dev build does.
    tools = Path(a.android_home) / "build-tools" / BUILD_TOOLS
    aligned = build / "aligned.apk"
    run([str(tools / "zipalign.exe"), "-p", "-f", "4", str(apks[-1]), str(aligned)], build / "zipalign.log")
    run([str(tools / "apksigner.bat"), "sign", "--ks", str(DEBUG_KEYSTORE), "--ks-pass", "pass:android",
         "--key-pass", "pass:android", "--out", str(dst), str(aligned)], build / "apksigner.log", env=env)
    run([str(tools / "apksigner.bat"), "verify", "--verbose", str(dst)], build / "apkverify.log", env=env)
    schemes = [ln for ln in (build / "apkverify.log").read_text(encoding="utf-8").splitlines() if "scheme" in ln]
    print(f"APK {dst} ({dst.stat().st_size / 1e6:.1f} MB); " + "; ".join(schemes), flush=True)


if __name__ == "__main__":
    sys.exit(main())
