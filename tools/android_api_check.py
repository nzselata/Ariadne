"""Which Java library classes, methods and fields does our Android build call that Android's runtime does not have?

The APK's classes compile with javac --release 17, which checks them against the JDK's API -- not Android's. Android
ships most of JDK 17's library but not all of it (java.lang.management, com.sun.*, jdk.*), and a call into a missing
part installs fine and then dies on the device the first time that line runs. This reads every class file the Android
build compiled (tools/build_android_apk.py's build/classes), collects each reference to a java.*, javax.*, jdk.*,
sun.* or com.sun.* class, method or field, and resolves it against an Android platform's android.jar, walking
superclasses and interfaces as the runtime would. It prints one line per missing reference with the class and method
that makes it, so each can be judged: a desktop-only harness path the app never runs, or a crash waiting on the phone.

    .venv/Scripts/python.exe -m tools.android_api_check --classes <out>/build/classes [--platform C:/Android/platforms/android-35]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import struct
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

JAVAP = Path(r"C:\Users\nadav\Documents\jdk-25\bin\javap.exe")
LIB_PREFIXES = ("java/", "javax/", "jdk/", "sun/", "com/sun/")
# javap -c comment forms: "// Method java/util/List.of:(...)...", "// InterfaceMethod ...", "// Field ...",
# "// class java/lang/management/ManagementFactory"
REF = re.compile(r"//\s+(Method|InterfaceMethod|Field|class)\s+(\"?\[*L?)?([\w/$]+)(?:\.([\w$<>]+):(\S+))?")
METHOD_HDR = re.compile(r"^\s+(?:[\w$<>\[\],.? ]+ )?([\w$<>]+)\(.*\)(?: throws [\w.$, ]+)?;$")


def javap(args: list[str]) -> str:
    return subprocess.run([str(JAVAP), *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def collect(classes: Path) -> dict[tuple, set]:
    """(owner, member, descriptor or None) -> {referencing class.method}, for library owners only."""
    # Class NAMES on a classpath, not file paths: Windows caps a command line, and paths under a temp folder are long.
    names = sorted(p.relative_to(classes).as_posix()[:-6].replace("/", ".") for p in classes.rglob("*.class"))
    refs: dict[tuple, set] = defaultdict(set)
    for i in range(0, len(names), 150):
        out = javap(["-c", "-p", "-cp", str(classes), *names[i:i + 150]])
        cls = meth = "?"
        for line in out.splitlines():
            if line.startswith(("public ", "final ", "class ", "abstract ", "interface ", "enum ", "private ",
                                "protected ", "static ")) and ("class " in line or "interface " in line
                                                                or "enum " in line):
                m = re.search(r"(?:class|interface|enum)\s+([\w.$]+)", line)
                cls = m.group(1) if m else "?"
                continue
            mh = METHOD_HDR.match(line)
            if mh and not line.strip().startswith("//"):
                meth = mh.group(1)
                continue
            for m in REF.finditer(line):
                kind, _, owner, member, desc = m.groups()
                if not owner.startswith(LIB_PREFIXES):
                    continue
                refs[(owner, member if kind != "class" else None, desc if kind != "class" else None)].add(
                    f"{cls}.{meth}")
    return refs


def parse_class(data: bytes) -> tuple[list[str], set[tuple[str, str]]]:
    """A class file's supertypes (superclass, then interfaces) and its (name, descriptor) members."""
    pos = 8
    (n,) = struct.unpack_from(">H", data, pos)
    pos += 2
    utf8: dict[int, str] = {}
    cls: dict[int, int] = {}
    i = 1
    while i < n:
        tag = data[pos]
        pos += 1
        if tag == 1:
            (ln,) = struct.unpack_from(">H", data, pos)
            utf8[i] = data[pos + 2:pos + 2 + ln].decode("utf-8", "replace")
            pos += 2 + ln
        elif tag == 7:
            (cls[i],) = struct.unpack_from(">H", data, pos)
            pos += 2
        elif tag in (5, 6):
            pos += 8
            i += 1                          # longs and doubles take two constant-pool slots
        elif tag in (3, 4, 9, 10, 11, 12, 17, 18):
            pos += 4
        elif tag == 15:
            pos += 3
        elif tag in (8, 16, 19, 20):
            pos += 2
        else:
            raise ValueError(f"constant-pool tag {tag}")
        i += 1
    _, _, sup = struct.unpack_from(">HHH", data, pos)
    pos += 6
    supers = [utf8[cls[sup]]] if sup else []
    (ni,) = struct.unpack_from(">H", data, pos)
    pos += 2
    for k in range(ni):
        (ix,) = struct.unpack_from(">H", data, pos + 2 * k)
        supers.append(utf8[cls[ix]])
    pos += 2 * ni
    members = set()
    for _ in range(2):                      # fields, then methods
        (cnt,) = struct.unpack_from(">H", data, pos)
        pos += 2
        for _ in range(cnt):
            _, name, desc, na = struct.unpack_from(">HHHH", data, pos)
            pos += 8
            members.add((utf8[name], utf8[desc]))
            for _ in range(na):
                (alen,) = struct.unpack_from(">I", data, pos + 2)
                pos += 6 + alen
    return supers, members


class Android:
    """android.jar's classes, read from the jar itself: javap would answer a java.* question from the JDK it runs on,
    which is exactly the library this check exists to look past."""

    def __init__(self, jar: Path):
        self.zip = zipfile.ZipFile(jar)
        self.names = set(self.zip.namelist())
        self.cache: dict[str, tuple | None] = {}

    def info(self, owner: str):
        if owner not in self.cache:
            entry = owner + ".class"
            self.cache[owner] = parse_class(self.zip.read(entry)) if entry in self.names else None
        return self.cache[owner]

    def has_class(self, owner: str) -> bool:
        return self.info(owner) is not None

    def has_member(self, owner: str, member: str, desc: str, seen=None) -> bool:
        seen = seen if seen is not None else set()
        if owner in seen:
            return False
        seen.add(owner)
        inf = self.info(owner)
        if inf is None:
            return False
        supers, members = inf
        if (member, desc) in members:
            return True
        if member == "<clinit>":
            return True
        for s in supers + (["java/lang/Object"] if owner != "java/lang/Object" else []):
            if self.has_member(s, member, desc, seen):
                return True
        return False


def check(classes: Path, platform: Path, allow_refs=(), allow_users=()) -> list[str]:
    """Every missing reference not allowed, one line each. A reference is allowed when it matches an allow_refs
    pattern (a library call the dexer rewrites), or when EVERY method making it matches an allow_users pattern (code
    the app never runs, reviewed): one unreviewed caller makes it a failure."""
    refs = collect(classes)
    android = Android(platform / "android.jar")
    bad = []
    n_missing = 0
    for (owner, member, desc), users in sorted(refs.items(), key=lambda kv: tuple(x or "" for x in kv[0])):
        ok = android.has_class(owner) if member is None else (android.has_class(owner)
                                                                and android.has_member(owner, member, desc))
        if ok:
            continue
        n_missing += 1
        what = owner if member is None else f"{owner}.{member}{desc}"
        if any(re.search(p, what) for p in allow_refs):
            continue
        rest = sorted(u for u in users if not any(re.search(p, u) for p in allow_users))
        if rest:
            bad.append(f"MISSING {what}  <- {', '.join(rest[:4])}{' ...' if len(rest) > 4 else ''}")
    print(f"android api check: {len(refs)} library references, {n_missing} absent from {platform.name}, "
          f"{len(bad)} on paths not reviewed as desktop-only", flush=True)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--platform", type=Path, default=Path(r"C:\Android\platforms\android-35"))
    a = ap.parse_args()
    bad = check(a.classes, a.platform)
    for line in bad:
        print(line, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
