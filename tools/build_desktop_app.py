"""How is our agent packed into a desktop app that runs on someone else's Windows PC -- one portable folder, one exe?

Builds "Forge AZ": Forge's own desktop UI with our pilot in every AI seat of a two-player game (forge.azbridge.ForgeHost),
its home menu cut down to the modes the agent bundles name, started by forge.azbridge.DesktopLauncher, which registers
each bundle as a profile (forge.azbridge.AppProfile): every game is played by the pilot of its format, switched between
games. Nothing is installed on the
target: the folder carries its own Java runtime, Forge's res/, the bundles and a native launcher (jpackage app-image),
and keeps Forge's user data in %APPDATA%\\ForgeAZ, apart from any Forge already there.

    .venv/Scripts/python.exe -m tools.build_desktop_app --agents <dir> --out <dir> [--zip]

--agents holds one agent bundle per mode (tools/agent_bundle.py, each with --app-mode/--app-title/--app-desc): at most
one draft and one constructed. The classes are this checkout's: build.cmd's forge-bridge/out plus
the desktop-only patches in forge-bridge/desktop-patch-src, one jar ahead of Forge's on the class path, because the
patched Forge classes must shadow Forge's own.

Every net runs on the CPU (the bundles' -Daz.gpu=0): one game at a time against a person needs no GPU, and the target
may have none. A file two bundles hold byte for byte is kept once, under agents/shared/: once smaller, and, for a
setting both name (the card index, the layout spec), one path, which a setting outside a pilot's profile must be.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FB = ROOT / "forge-bridge"
NAME = "ForgeAZ"
# Everything Forge's desktop UI and our package touch, and nothing that only develops Java (compiler, jlink, jdb).
MODULES = ["java.se", "jdk.incubator.vector", "jdk.unsupported", "jdk.unsupported.desktop", "jdk.zipfs",
           "jdk.charsets", "jdk.localedata", "jdk.crypto.ec", "jdk.crypto.mscapi", "jdk.crypto.cryptoki",
           "jdk.accessibility", "jdk.management", "jdk.net", "jdk.naming.dns", "jdk.security.auth", "jdk.xml.dom",
           "jdk.dynalink", "jdk.httpserver"]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def run(cmd: list[str], **kw) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rmtree(p: Path) -> None:
    """shutil.rmtree that also removes read-only files: jpackage marks the launcher exe read-only, and Windows refuses
    to delete a read-only file."""
    import stat

    def clear(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    shutil.rmtree(p, onexc=clear)


def forge_jar(forge_home: Path) -> Path:
    jars = sorted(forge_home.glob("forge-gui-desktop-*-jar-with-dependencies.jar"))
    if len(jars) != 1:
        raise SystemExit(f"expected one forge-gui-desktop-*-jar-with-dependencies.jar in {forge_home}, got {jars}")
    return jars[0]


def build_classes(work: Path, forge_home: Path, jdk: Path) -> Path:
    """build.cmd's classes, then the desktop patches compiled against them and Forge's jar; returns the app jar."""
    env = dict(os.environ, FORGE_HOME=str(forge_home))
    run(["cmd.exe", "/c", str(FB / "build.cmd")], env=env, cwd=FB)
    out = FB / "out"
    if not (out / "forge" / "azbridge" / "ForgeHost.class").is_file():
        raise SystemExit(f"{out} has no ForgeHost.class: build.cmd did not build")
    desk = work / "desktop_classes"
    if desk.exists():
        rmtree(desk)
    desk.mkdir(parents=True)
    srcs = sorted(str(p) for p in (FB / "desktop-patch-src").rglob("*.java"))
    run([jdk / "bin" / "javac.exe", "-nowarn", "-encoding", "UTF-8", "-d", desk,
         "-cp", f"{out};{forge_jar(forge_home)}", *srcs])
    # build.cmd exits 0 even when javac is missing, leaving stale classes: every class must be newer than this build
    jar = work / "input" / "azagent.jar"
    jar.parent.mkdir(parents=True, exist_ok=True)
    jar.unlink(missing_ok=True)
    names = set()
    with zipfile.ZipFile(jar, "w", zipfile.ZIP_DEFLATED) as z:
        for base in (desk, out):                        # the desktop patches first: a name in both is an error
            for f in sorted(base.rglob("*")):
                if f.is_file():
                    n = f.relative_to(base).as_posix()
                    if n in names:
                        raise SystemExit(f"{n} is in both {desk} and {out}: one class, one source")
                    names.add(n)
                    z.write(f, n)
    log(f"app jar {jar}: {len(names)} entries")
    return jar


def runtime(work: Path, jdk: Path) -> Path:
    rt = work / "runtime"
    if rt.exists():
        rmtree(rt)
    run([jdk / "bin" / "jlink.exe", "--module-path", jdk / "jmods", "--add-modules", ",".join(MODULES),
         "--strip-debug", "--no-header-files", "--no-man-pages", "--compress", "zip-6", "--generate-cds-archive",
         "--output", rt])
    return rt


def icon(path: Path) -> None:
    """The Android launcher icon's design (two cards, a small net drawn on the front one), as a 256-px .ico."""
    import numpy as np
    s, ss = 256, 4                                       # supersampled, then averaged: smooth edges
    n = s * ss
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / ss * (108.0 / s)   # in the vector's 108-unit viewport
    img = np.zeros((n, n, 4), np.float32)

    def paint(mask, rgb):
        c = np.array([int(rgb[i:i + 2], 16) / 255.0 for i in (1, 3, 5)] + [1.0], np.float32)
        img[mask] = c

    def rot(deg):
        a = np.deg2rad(-deg)
        dx, dy = xx - 54, yy - 54
        return dx * np.cos(a) - dy * np.sin(a) + 54, dx * np.sin(a) + dy * np.cos(a) + 54

    def rrect(x, y, x0, y0, x1, y1, r):
        qx = np.maximum(np.maximum(x0 + r - x, x - (x1 - r)), 0)
        qy = np.maximum(np.maximum(y0 + r - y, y - (y1 - r)), 0)
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (qx * qx + qy * qy <= r * r)

    bg = rrect(xx, yy, 4, 4, 104, 104, 22)
    paint(bg, "#1B1F3B")
    x, y = rot(14)
    paint(bg & rrect(x, y, 37, 30, 71, 78, 4), "#7A5C24")
    x, y = rot(-10)
    paint(bg & rrect(x, y, 37, 30, 71, 78, 4), "#E8B04A")
    paint(bg & rrect(x, y, 40, 33.5, 68, 74.5, 2), "#20264A")
    nodes = [(46, 42), (54, 42), (62, 42), (50, 54), (58, 54), (54, 66)]
    for a, b in [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 5), (4, 5)]:
        (ax, ay), (bx, by) = nodes[a], nodes[b]
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        d2 = (x - ax - t * (bx - ax)) ** 2 + (y - ay - t * (by - ay)) ** 2
        paint(bg & (d2 <= 0.75 ** 2), "#5EEAD4")
    for cx, cy in nodes:
        paint(bg & ((x - cx) ** 2 + (y - cy) ** 2 <= 9), "#F5F3EA")
    px = (img.reshape(s, ss, s, ss, 4).mean(axis=(1, 3)) * 255 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + px[r].tobytes() for r in range(s))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", s, s, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    # one PNG-compressed 256x256 image (width/height bytes 0 mean 256)
    path.write_bytes(struct.pack("<HHH", 0, 1, 1) + struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 22) + png)


def copy_tree(src: Path, dst: Path, exclude_dirs: list[str]) -> None:
    """robocopy: Windows Defender scans every file copied, and Forge's res/ is tens of thousands of small ones."""
    cmd = ["robocopy", str(src), str(dst), "/MIR", "/MT:16", "/NFL", "/NDL", "/NJH", "/NJS", "/NP"]
    if exclude_dirs:
        cmd += ["/XD", *exclude_dirs]
    log("$ " + " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode >= 8:                               # robocopy: below 8 is success (1 = files copied)
        raise SystemExit(f"robocopy {src} -> {dst} failed ({r.returncode})")


def share_duplicates(agents: Path) -> None:
    """A file two bundles hold byte for byte is kept once under agents/shared/, and each bundle's properties name it."""
    by_sha: dict[str, list[Path]] = {}
    for f in sorted(agents.glob("*/*")):
        if f.is_file() and f.parent.name != "shared" and f.name not in ("azagent.properties", "manifest.json"):
            by_sha.setdefault(sha256(f), []).append(f)
    shared = agents / "shared"
    for sha, fs in by_sha.items():
        if len({f.parent for f in fs}) < 2:
            continue
        shared.mkdir(exist_ok=True)
        dst = shared / f"{sha[:12]}_{fs[0].name}"
        shutil.move(str(fs[0]), dst)
        for f in fs[1:]:
            f.unlink()
        for f in fs:
            props = f.parent / "azagent.properties"
            text = props.read_text(encoding="utf-8")
            new, k = re.subn(r"(?m)=\$\{bundle\}/" + re.escape(f.name) + "$", "=${bundle}/../shared/" + dst.name, text)
            if k == 0:
                raise SystemExit(f"{props} does not name {f.name}: cannot share it")
            props.write_text(new, encoding="utf-8")
        log(f"shared {dst.name} ({dst.stat().st_size / 1e6:.0f} MB) between {', '.join(f.parent.name for f in fs)}")


README = """Forge AZ
========

Forge (the open-source Magic: The Gathering engine) with a neural-net opponent in place of Forge's AI.

To play: unzip the whole folder anywhere you can write to, then double-click {name}.exe. Windows may warn that the
app is from an unknown publisher (it is not signed): choose "More info", then "Run anyway". It needs 64-bit
Windows 10 or 11 and about 6 GB of free memory; nothing else has to be installed.

Forge's home menu offers:
{modes}
Each game is played by the agent trained for its format.
Agent hints: the Forge button (top left) -> Agent hints has three switches, all off at first. They show what the
agent thinks of YOUR choices, from your seat (it never sees your opponent's hidden cards either):
  * Draft pick scores: each card's rank badge in the draft pack (and its Ranking column in the list view),
    0-100 within the pack (100 = its pick).
  * Mulligan advice: its win estimate if you keep this hand and if you mulligan, under the keep/mulligan prompt.
  * Play suggestions: under the priority prompt, the plays open to you (lands, spells, abilities, passing), scored
    0-100 against each other (100 = the one it rates best; the scale says nothing about how good that is).

Card images are downloaded from the internet the first time each card is shown, so the first games look sparse.
The first game of a session takes a little longer while the agent loads. Every opponent decision is made on your
CPU; a big combat can take a few seconds to think.

Your settings and saved decks live in %APPDATA%\\ForgeAZ, the image cache in %LOCALAPPDATA%\\ForgeAZ\\Cache, and a log
of every session in %LOCALAPPDATA%\\ForgeAZ\\logs -- send that log along if something goes wrong.

Built {date}.
"""


def main() -> None:
    from tools import jvm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", type=Path, required=True, help="a folder holding one agent bundle per mode")
    ap.add_argument("--out", type=Path, required=True, help="where the app folder (and its zip) is written")
    ap.add_argument("--work", type=Path, help="scratch folder for classes and the runtime (default <out>/_work)")
    ap.add_argument("--forge-home", type=Path, default=Path(os.environ.get(
        "FORGE_HOME", r"C:\Users\Nadav\Documents\Forge-2.0.14")), help="the Forge install whose jar and res/ ship")
    ap.add_argument("--jdk", type=Path, default=jvm.SOURCE_JDK, help="a full JDK (jmods, jlink, jpackage)")
    ap.add_argument("--xmx", default="4g", help="the app JVM's heap ceiling")
    ap.add_argument("--version", default=time.strftime("1.%y%m.%d"), help="the app version jpackage stamps")
    ap.add_argument("--zip", action="store_true", help="also write <out>/ForgeAZ-<date>.zip of the app folder")
    ap.add_argument("--installer", action="store_true",
                    help="also write <out>/ForgeAZ-Setup.exe, a self-extracting installer of that zip (implies --zip)")
    a = ap.parse_args()
    a.zip = a.zip or a.installer
    work = a.work or a.out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    modes = sorted(d for d in a.agents.iterdir() if (d / "azagent.properties").is_file())
    if not modes:
        raise SystemExit(f"no agent bundles (folders with azagent.properties) in {a.agents}")
    for d in modes:
        props = (d / "azagent.properties").read_text(encoding="utf-8")
        if not re.search(r"(?m)^az\.appmode=(draft|constructed)$", props) or "az.gpu=0" not in props:
            raise SystemExit(f"{d}: not an app bundle (needs az.appmode and az.gpu=0; tools/agent_bundle.py)")

    jar = build_classes(work, a.forge_home, a.jdk)
    fj = forge_jar(a.forge_home)
    shutil.copyfile(fj, work / "input" / fj.name)
    rt = runtime(work, a.jdk)
    ico = work / "forgeaz.ico"
    icon(ico)

    # Forge's manifest opens these packages to its code; launched by class path, not -jar, it must be told here.
    opens = []
    with zipfile.ZipFile(fj) as z:
        mf = z.read("META-INF/MANIFEST.MF").decode("utf-8").replace("\r\n ", "").replace("\n ", "")
    for line in mf.splitlines():
        if line.startswith("Add-Opens:"):
            opens = [f"--add-opens={p}=ALL-UNNAMED" for p in line.split(":", 1)[1].split()]
    options = [f"-Xmx{a.xmx}", "-XX:+UseCompactObjectHeaders", "--add-modules=jdk.incubator.vector",
               "--enable-native-access=ALL-UNNAMED", "-Dfile.encoding=UTF-8", "-Daz.appdir=$APPDIR",
               "-Daz.forgehome=$APPDIR\\forge", *opens]
    image = a.out / NAME
    if image.exists():
        rmtree(image)
    cmd = [a.jdk / "bin" / "jpackage.exe", "--type", "app-image", "--name", NAME, "--dest", a.out,
           "--input", work / "input", "--main-jar", jar.name, "--main-class", "forge.azbridge.DesktopLauncher",
           "--runtime-image", rt, "--icon", ico, "--app-version", a.version, "--vendor", "Forge AZ",
           "--description", "Forge with our neural-net opponent"]
    for o in options:
        cmd += ["--java-options", o]
    run(cmd)

    # *** OUR JAR FIRST ON THE CLASS PATH. *** Its patched Forge classes shadow the same names in Forge's jar; jpackage
    # orders the input jars itself, so the order is written here and checked.
    cfg = image / "app" / f"{NAME}.cfg"
    text = cfg.read_text(encoding="utf-8")
    cp = [l for l in text.splitlines() if l.startswith("app.classpath=")]
    want = [f"app.classpath=$APPDIR\\{jar.name}", f"app.classpath=$APPDIR\\{fj.name}"]
    if sorted(cp) != sorted(want):
        raise SystemExit(f"{cfg}: unexpected class path {cp}")
    rest = [l for l in text.splitlines() if not l.startswith("app.classpath=")]
    at = rest.index("[Application]") + 1
    cfg.write_text("\n".join(rest[:at] + want + rest[at:]) + "\n", encoding="utf-8")

    app = image / "app"
    copy_tree(a.forge_home / "res", app / "forge" / "res", ["adventure"])
    for d in modes:
        copy_tree(d, app / "agents" / d.name, [])
    share_duplicates(app / "agents")
    lines = []
    for d in modes:
        props = (app / "agents" / d.name / "azagent.properties").read_text(encoding="utf-8")
        title = re.search(r"(?m)^az\.apptitle=(.*)$", props)
        desc = re.search(r"(?m)^az\.appdesc=(.*)$", props)
        lines.append(f"  * {title.group(1) if title else d.name}: {desc.group(1) if desc else ''}")
    (image / "README.txt").write_text(README.format(name=NAME, modes="\n".join(lines) + "\n",
                                                    date=time.strftime("%Y-%m-%d")), encoding="utf-8")
    size = sum(f.stat().st_size for f in image.rglob("*") if f.is_file())
    log(f"app {image}: {size / 1e9:.2f} GB; start {image / (NAME + '.exe')}")
    if a.zip:
        zp = a.out / f"{NAME}-{time.strftime('%Y%m%d')}.zip"
        zp.unlink(missing_ok=True)
        files = sorted(f for f in image.rglob("*") if f.is_file())
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for i, f in enumerate(files):
                z.write(f, Path(NAME) / f.relative_to(image))
                if i % 5000 == 0:
                    log(f"zip {i:,} / {len(files):,} files")
        log(f"zip {zp}: {zp.stat().st_size / 1e9:.2f} GB")
        if a.installer:
            installer(zp, a.out, work)


# The installer's script, run by IExpress from the folder it unpacked into. Per user (no administrator), into
# %LOCALAPPDATA%\Programs; the user's settings and decks live elsewhere (%APPDATA%\ForgeAZ) and survive a reinstall.
INSTALL_PS1 = r'''param([string]$Zip = (Join-Path $PSScriptRoot 'ForgeAZ.zip'),
      [string]$Target = (Join-Path $env:LOCALAPPDATA 'Programs'), [switch]$NoShortcuts, [switch]$NoLaunch)
$ErrorActionPreference = 'Stop'
$dest = Join-Path $Target 'ForgeAZ'
Write-Host 'Installing Forge AZ into' $dest
if (Get-Process ForgeAZ -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$dest*" }) {
    throw 'Forge AZ is running: close it, then run the installer again.'
}
if (Test-Path $dest) {
    Write-Host 'Removing the previous version (your settings and decks are kept)...'
    Get-ChildItem $dest -Recurse -Force | ForEach-Object { $_.Attributes = 'Normal' }
    Remove-Item $dest -Recurse -Force
}
New-Item -ItemType Directory -Force $Target | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
Write-Host 'Unpacking, this takes a minute or two...'
[System.IO.Compression.ZipFile]::ExtractToDirectory($Zip, $Target)
$exe = Join-Path $dest 'ForgeAZ.exe'
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'Forge AZ'
$desk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Forge AZ.lnk'
$uninstall = @"
`$ErrorActionPreference = 'Continue'
Get-ChildItem '$dest' -Recurse -Force | ForEach-Object { `$_.Attributes = 'Normal' }
Remove-Item '$dest' -Recurse -Force
Remove-Item '$menu' -Recurse -Force
Remove-Item '$desk' -Force
Write-Host 'Forge AZ removed. Your settings, decks and card images are in %APPDATA%\ForgeAZ and %LOCALAPPDATA%\ForgeAZ.'
Start-Sleep 4
"@
Set-Content -Path (Join-Path $dest 'Uninstall.ps1') -Value $uninstall -Encoding UTF8
if (-not $NoShortcuts) {
    $sh = New-Object -ComObject WScript.Shell
    New-Item -ItemType Directory -Force $menu | Out-Null
    foreach ($p in @((Join-Path $menu 'Forge AZ.lnk'), $desk)) {
        $l = $sh.CreateShortcut($p); $l.TargetPath = $exe; $l.WorkingDirectory = $dest; $l.Save()
    }
    $u = $sh.CreateShortcut((Join-Path $menu 'Uninstall Forge AZ.lnk'))
    $u.TargetPath = 'powershell.exe'
    $u.Arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $dest 'Uninstall.ps1') + '"'
    $u.Save()
}
Write-Host 'Done. Forge AZ is in the Start menu and on the desktop.'
if (-not $NoLaunch) { Start-Process $exe -WorkingDirectory $dest }
'''

INSTALL_CMD = r'''@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Zip "%~dp0ForgeAZ.zip"
if errorlevel 1 (
  echo.
  echo The installation failed; the message above says why.
  pause
)
'''


def installer(zp: Path, out: Path, work: Path) -> Path:
    """ForgeAZ-Setup.exe: Windows's own IExpress packs the zip and the install script into one self-extracting exe
    (no installer toolkit to install). It unpacks to a temporary folder and runs install.cmd."""
    stage = work / "installer"
    if stage.exists():
        rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copyfile(zp, stage / "ForgeAZ.zip")
    (stage / "install.ps1").write_text(INSTALL_PS1, encoding="utf-8")
    (stage / "install.cmd").write_text(INSTALL_CMD, encoding="ascii")
    setup = out / f"{NAME}-Setup.exe"
    setup.unlink(missing_ok=True)
    files = ["ForgeAZ.zip", "install.cmd", "install.ps1"]
    sed = "\r\n".join([
        "[Version]", "Class=IEXPRESS", "SEDVersion=3",
        "[Options]", "PackagePurpose=InstallApp", "ShowInstallProgramWindow=0", "HideExtractAnimation=0",
        "UseLongFileName=1", "InsideCompressed=0", "CAB_FixedSize=0", "CAB_ResvCodeSigning=0", "RebootMode=N",
        "InstallPrompt=%InstallPrompt%", "DisplayLicense=%DisplayLicense%", "FinishMessage=%FinishMessage%",
        "TargetName=%TargetName%", "FriendlyName=%FriendlyName%", "AppLaunched=%AppLaunched%",
        "PostInstallCmd=%PostInstallCmd%", "AdminQuietInstCmd=%AdminQuietInstCmd%",
        "UserQuietInstCmd=%UserQuietInstCmd%", "SourceFiles=SourceFiles",
        "[Strings]", "InstallPrompt=Install Forge AZ (Forge with our neural-net opponent)?", "DisplayLicense=",
        "FinishMessage=", f"TargetName={setup}", "FriendlyName=Forge AZ", "AppLaunched=cmd /c install.cmd",
        "PostInstallCmd=<None>", "AdminQuietInstCmd=", "UserQuietInstCmd=",
        *[f'FILE{i}="{f}"' for i, f in enumerate(files)],
        "[SourceFiles]", f"SourceFiles0={stage}\\",
        "[SourceFiles0]", *[f"%FILE{i}%=" for i in range(len(files))], ""])
    sp = stage / "ForgeAZ.sed"
    sp.write_text(sed, encoding="ascii")
    run([Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "iexpress.exe", "/N", "/Q", sp])
    if not setup.is_file():
        raise SystemExit(f"IExpress wrote no {setup}")
    log(f"installer {setup}: {setup.stat().st_size / 1e9:.2f} GB")
    return setup


if __name__ == "__main__":
    main()
