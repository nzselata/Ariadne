"""What goes onto a Linux server that hosts the playtest web app, packed as one folder?

The play server (forge.azbridge.web.PlayServer, `tools/play_vs_agent.ps1 -Web` here) on a rented Linux VM: invited
testers draft and play our agent from a browser, and the weights stay on a machine we control. This packs everything
the VM needs except the Java runtime, which setup.sh builds on the VM itself (a jlink image of the same Liberica JDK,
with the same baked options as tools/jvm.py, for the VM's CPU):

    app/playtest.jar      this checkout's compiled classes (build.cmd's forge-bridge/out); no desktop patches
    forge/                Forge's jar and res/ (its card scripts, editions, formats), without the parts a server
                          never reads (the adventure mode, music)
    agent/                one agent bundle (tools/agent_bundle.py): the drafter, builders, pilot and their settings
    webui/                the page
    run.sh                starts the server as play_vs_agent.ps1 -Web does, with paths on the VM
    setup.sh              run once as root: the runtime, a service user, Caddy for HTTPS, the firewall, systemd
    manifest.json         what was packed: git HEAD, every file's origin, the runtime options

    .venv/Scripts/python.exe -m tools.package_playtest_server --agent data/az/agent_bundles/m10m15_p46c603 --out dist/playtest

and the VM side, after copying playtest.tar.gz over:

    tar xzf playtest.tar.gz -C /opt && sudo /opt/playtest/setup.sh <hostname>

The sessions, logs and invite list live in /var/lib/playtest, outside the package, so a redeploy keeps them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.build_desktop_app import copy_tree, forge_jar, log  # noqa: E402
from tools.jvm import OPTIONS, SOURCE_JDK  # noqa: E402

FB = ROOT / "forge-bridge"
# Forge's res/ folders a play server never reads
RES_SKIP = ["adventure", "music"]


def jdk_version(jdk: Path) -> str:
    """The JDK's full version (e.g. 25.0.4.1+1) from its release file, so the VM links the same build."""
    for line in (jdk / "release").read_text(encoding="utf-8").splitlines():
        if line.startswith("JAVA_RUNTIME_VERSION="):
            v = line.split("=", 1)[1].strip().strip('"')
            return v.removesuffix("-LTS")
    raise SystemExit(f"{jdk / 'release'} names no JAVA_RUNTIME_VERSION")


def server_jar(out: Path, jar: Path) -> int:
    """build.cmd's classes as one jar. Every class must be newer than the newest source: build.cmd exits 0 even when
    javac is missing and leaves stale classes, and a stale class on a server is a bug nobody can see from here."""
    newest_src = max(p.stat().st_mtime for d in ("src", "patch-src") for p in (FB / d).rglob("*.java"))
    host = out / "forge" / "azbridge" / "web" / "PlayServer.class"
    if not host.is_file() or host.stat().st_mtime < newest_src:
        raise SystemExit(f"{out} is older than the sources (or has no PlayServer.class): run build.cmd first")
    jar.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(jar, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out).as_posix())
                n += 1
    return n


def write_lf(path: Path, text: str) -> None:
    """A shell script with Unix line endings (a CRLF script fails on Linux with '/bin/bash^M')."""
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


RUN_SH = r"""#!/bin/bash
# Starts the play server (forge.azbridge.web.PlayServer) as tools/play_vs_agent.ps1 -Web does on Windows.
# systemd runs this (playtest.service); every setting is here or in the agent bundle, none in the service.
set -euo pipefail
APP="$(cd "$(dirname "$0")" && pwd)"
DATA="${PLAYTEST_DATA:-/var/lib/playtest}"
mkdir -p "$DATA"
[ -f "$DATA/invites.txt" ] || { echo "no invite file at $DATA/invites.txt (one code per line)"; exit 1; }
export FORGE_HOME="$APP/forge"
cd "$FORGE_HOME"                     # Forge resolves res/ against the working directory
# *** ONE RUN FILE, NOT ONE -D PER SETTING. *** The JVM takes its job settings from -Daz.run (forge.azbridge.Job) and
# refuses any other -Daz property. The file is the agent bundle's azagent.properties with ${bundle} spelled out (Job
# would resolve it against the run file's own folder, which is not the bundle's) plus this server's settings, rewritten
# at every start so it always matches the bundle installed beside it.
RUN="$DATA/run.properties"
{
  sed "s#\${bundle}#$APP/agent#g" "$APP/agent/azagent.properties"
  echo "az.buildmanifest=$APP/manifest.json"
  echo "az.port=${PLAYTEST_PORT:-8765}"
  echo "az.maxsessions=${PLAYTEST_MAX_SESSIONS:-4}"
  echo "az.webroot=$APP/webui"
  echo "az.playdir=$DATA"
  echo "az.invites=$DATA/invites.txt"
  echo "az.forgeuserdir=$DATA/forge_user"
  echo "az.forgecachedir=$DATA/forge_cache"
} > "$RUN.tmp"
mv "$RUN.tmp" "$RUN"
# A virtual display (Xvfb), not java.awt.headless: Forge's desktop GUI layer, which hosts the match and draft flow,
# asks for the screen's scale when its class loads and throws HeadlessException in a headless JVM.
exec xvfb-run -a -s "-screen 0 1280x1024x24" "$APP/runtime/bin/java" -Xmx"${PLAYTEST_XMX:-6g}" \
  -cp "$APP/app/playtest.jar:$APP/forge/__FORGE_JAR__" -Daz.run="$RUN" forge.azbridge.web.PlayServer
"""

SETUP_SH = r"""#!/bin/bash
# Setup of a playtest server, as root:  sudo ./setup.sh [<hostname> [<old hostname> ...]]
# <hostname> is the name testers open (it needs a DNS record pointing here); with none given, the VM's public IP as
# an sslip.io name (1-2-3-4.sslip.io resolves to 1.2.3.4), which needs no domain and still gets a real certificate.
# Every <old hostname> after it is redirected to <hostname>, so links testers already have keep working.
# Safe to run again (a new hostname, a redeploy): every step checks what is already done.
set -euo pipefail
APP="$(cd "$(dirname "$0")" && pwd)"
DATA=/var/lib/playtest
HOST="${1:-}"
if [ -z "$HOST" ]; then
  IP="$(curl -fsS https://api.ipify.org)"
  HOST="${IP//./-}.sslip.io"
fi
OLD_HOSTS=("${@:2}")
echo "== host: $HOST${OLD_HOSTS:+ (redirected from: ${OLD_HOSTS[*]})}"

case "$(uname -m)" in
  aarch64) ARCH=aarch64 ;;
  x86_64)  ARCH=amd64 ;;
  *) echo "unsupported CPU $(uname -m)"; exit 1 ;;
esac

export DEBIAN_FRONTEND=noninteractive        # iptables-persistent otherwise stops to ask about saving rules
apt-get update -y
# xvfb: the virtual display run.sh starts the server in; the X11 client libraries and a font are what Java's AWT loads
# on it (a minimal server image has none of them)
apt-get install -y curl ca-certificates caddy iptables-persistent xvfb xauth \
  libxi6 libxrender1 libxtst6 libxrandr2 libxext6 libx11-6 libfontconfig1 fonts-dejavu-core

# 1. The project runtime: the same Liberica JDK build as tools/jvm.py's, linked with the same baked options, so every
#    JVM here starts as every JVM at home does (JvmCheck refuses anything else).
JDK_VER="__JDK_VER__"
JDK_DIR="/opt/liberica-jdk-$JDK_VER"
if [ ! -d "$JDK_DIR/jmods" ]; then
  # the standard package, or the full one if the standard one ships without jmods/ (jlink links from them)
  for FLAVOUR in "" "-full"; do
    TGZ="/tmp/liberica-$JDK_VER$FLAVOUR.tar.gz"
    curl -fL "https://download.bell-sw.com/java/$JDK_VER/bellsoft-jdk$JDK_VER-linux-$ARCH$FLAVOUR.tar.gz" -o "$TGZ" || continue
    rm -rf "$JDK_DIR"; mkdir -p "$JDK_DIR"
    tar xzf "$TGZ" -C "$JDK_DIR" --strip-components=1
    [ -d "$JDK_DIR/jmods" ] && break
  done
  [ -d "$JDK_DIR/jmods" ] || { echo "no Liberica JDK $JDK_VER with jmods/ for $ARCH"; exit 1; }
fi
if [ ! -x "$APP/runtime/bin/java" ]; then
  MODS="$(ls "$JDK_DIR/jmods" | sed 's/\.jmod$//' | paste -sd, -)"
  "$JDK_DIR/bin/jlink" --module-path "$JDK_DIR/jmods" --add-modules "$MODS" \
    --add-options="__OPTIONS__" --generate-cds-archive --output "$APP/runtime"
fi
"$APP/runtime/bin/java" -XX:+PrintFlagsFinal -version | grep -E ' (UseParallelGC|UseCompactObjectHeaders) '

# 2. A service user that owns only the session data.
id -u playtest >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --shell /usr/sbin/nologin playtest
mkdir -p "$DATA"
[ -f "$DATA/invites.txt" ] || printf '# one invite code per line, optionally followed by the tester name\n' > "$DATA/invites.txt"
chown -R playtest:playtest "$DATA"
chmod 755 "$APP/run.sh"

# 3. The server, restarted whenever it stops (sessions resume from their logs).
cat > /etc/systemd/system/playtest.service <<EOF
[Unit]
Description=Draft playtest server (forge.azbridge.web.PlayServer)
After=network-online.target

[Service]
User=playtest
Environment=PLAYTEST_DATA=$DATA
ExecStart=$APP/run.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

# 4. HTTPS in front of it: Caddy gets the certificate itself; the server listens on 127.0.0.1 only.
cat > /etc/caddy/Caddyfile <<EOF
$HOST {
    encode gzip
    reverse_proxy 127.0.0.1:8765
}
EOF
for OLD in "${OLD_HOSTS[@]}"; do
cat >> /etc/caddy/Caddyfile <<EOF

$OLD {
    redir https://$HOST{uri} permanent
}
EOF
done

# 5. Oracle's images ship iptables rules that reject everything but SSH: open 80 (certificate challenge) and 443.
for p in 80 443; do
  iptables -C INPUT -p tcp --dport $p -m state --state NEW -j ACCEPT 2>/dev/null \
    || iptables -I INPUT 5 -p tcp --dport $p -m state --state NEW -j ACCEPT
done
netfilter-persistent save

systemctl daemon-reload
systemctl enable --now playtest
systemctl restart caddy
echo "== done: https://$HOST/  (invite codes: $DATA/invites.txt; log: journalctl -u playtest -f)"
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", type=Path, required=True, help="an agent bundle folder (tools/agent_bundle.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--forge-home", type=Path, default=Path(r"C:\Users\Nadav\Documents\Forge-2.0.14"))
    a = ap.parse_args()

    if not (a.agent / "azagent.properties").is_file():
        raise SystemExit(f"{a.agent} holds no azagent.properties: not an agent bundle")
    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out (a package is never rebuilt over an old one)")
    pkg = out / "playtest"
    t0 = time.time()

    n = server_jar(FB / "out", pkg / "app" / "playtest.jar")
    log(f"app jar: {n} classes")
    fj = forge_jar(a.forge_home)
    (pkg / "forge").mkdir(parents=True)
    shutil.copyfile(fj, pkg / "forge" / fj.name)
    copy_tree(a.forge_home / "res", pkg / "forge" / "res", RES_SKIP)
    copy_tree(a.agent, pkg / "agent", [])
    copy_tree(ROOT / "webui", pkg / "webui", [])
    write_lf(pkg / "run.sh", RUN_SH.replace("__FORGE_JAR__", fj.name))
    jdk = jdk_version(SOURCE_JDK)
    write_lf(pkg / "setup.sh", SETUP_SH.replace("__JDK_VER__", jdk).replace("__OPTIONS__", " ".join(OPTIONS)))

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "forge-bridge", "webui", "tools"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    jar_sha = hashlib.sha256((pkg / "app" / "playtest.jar").read_bytes()).hexdigest()
    manifest = {
        "packed": time.strftime("%Y-%m-%d %H:%M:%S"), "git_head": head, "uncommitted": dirty.splitlines(),
        "app_jar_sha256": jar_sha, "forge_jar": fj.name, "forge_res_skipped": RES_SKIP,
        "agent": str(a.agent.resolve()), "agent_manifest": json.loads((a.agent / "manifest.json").read_text())
        if (a.agent / "manifest.json").is_file() else None,
        "jdk": jdk, "runtime_options": OPTIONS,
    }
    (pkg / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    tgz = out / "playtest.tar.gz"
    files = sorted(f for f in pkg.rglob("*") if f.is_file())
    with tarfile.open(tgz, "w:gz", compresslevel=6) as t:
        for i, f in enumerate(files):
            info = t.gettarinfo(str(f), arcname=(Path("playtest") / f.relative_to(pkg)).as_posix())
            if f.suffix == ".sh":
                info.mode = 0o755
            with open(f, "rb") as fh:
                t.addfile(info, fh)
            if i % 5000 == 0:
                log(f"tar {i:,} / {len(files):,} files")
    log(f"package {pkg} ({len(files):,} files) and {tgz} ({tgz.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s")
    if dirty:
        log(f"NOTE: {len(dirty.splitlines())} uncommitted path(s) under forge-bridge/webui/tools are in this package "
            f"(recorded in manifest.json)")


if __name__ == "__main__":
    main()
