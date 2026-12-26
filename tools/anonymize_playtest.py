"""Which playtest logs and invite codes still name a person, and can they be rewritten to random codes in place?

The playtest server (forge.azbridge.web.PlayServer) holds no names: a code is random, the tester is "You" in every
game, and a login records only the browser's family. Logs written before that carry the tester's name (the header,
every prompt and game log line, every winner) and codes that spell it. This rewrites them, standard library only, so
it runs on the server itself:

  - every invite line that carries a name gets a new random code; the old code stays usable through an
    "alias SHA256 NEWCODE" line (only its hash is kept, since it spells the name);
  - each of its event folders is copied to the new code's folder with the old code replaced by the new one, every
    whole-word occurrence of the name (any case) replaced by "You", the header's "tester" field dropped, and each
    login's full User-Agent cut to its browser family; then the old folder is removed;
  - the name -> code list is printed on stdout as MAP lines, for whoever sent the codes to keep OFF the server.

Every rewritten line must still parse as JSON, the line count must not change, and neither the name nor the old code
may remain anywhere in the new folder, or nothing is written for that code. The name is replaced as a whole word and
the codes first, because a code ("name-hex") contains the name as a word. It replaces with the same "You" the server
now writes, so a match cut off before the rewrite resumes with its finished games read back as the tester's.

STOP THE SERVER FIRST: an event's log is held open for appending while the server runs. Without --apply it only
reports what it would change.

    sudo systemctl stop playtest
    sudo python3 anonymize_playtest.py --playdir /var/lib/playtest --apply > map.tsv
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
from pathlib import Path

TESTER = "You"


def browser_family(ua):
    """The twin of PlayServer.browserFamily: the same order, because Edge and Opera also say Chrome."""
    if not ua or not ua.strip():
        return "unknown"
    fam = ("Edge" if "Edg/" in ua else "Opera" if "OPR/" in ua else "Firefox" if "Firefox/" in ua
           else "Chrome" if ("Chrome/" in ua or "CriOS/" in ua) else "Safari" if "Safari/" in ua else "other")
    return fam + " (mobile)" if "Mobile" in ua else fam


def folder_for(code):
    return re.sub(r"[^A-Za-z0-9_-]", "_", code)


def event_folders(playdir, code):
    """The code's event folders: its own folder, then <folder>.eN (PlayServer.eventFolder)."""
    base = folder_for(code)
    out = []
    for d in sorted(playdir.iterdir()):
        if d.is_dir() and (d.name == base or re.fullmatch(re.escape(base) + r"\.e\d+", d.name)):
            out.append(d)
    return out


def rewrite_line(line, old, new, name_re):
    """One log line, rewritten on its DECODED strings: in the raw JSON a name after an escaped newline ("\\nBjorn")
    has no word boundary before it. Key order is kept; the server reads its logs as generic JSON."""
    if not line.strip():
        return line
    obj = json.loads(line)

    def walk(x):
        if isinstance(x, str):
            return name_re.sub(TESTER, x.replace(old, new))
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {walk(k): walk(v) for k, v in x.items()}
        return x

    if obj.get("type") == "header":
        obj.pop("tester", None)
    if obj.get("type") == "login" and "agent" in obj:
        obj = {("browser" if k == "agent" else k): (browser_family(v) if k == "agent" else v) for k, v in obj.items()}
    return json.dumps(walk(obj), ensure_ascii=False, separators=(",", ":"))


def rewrite_code(playdir, old, new, name, apply):
    name_re = re.compile(r"(?i)\b" + re.escape(name) + r"\b")
    folders = event_folders(playdir, old)
    staged = []
    for d in folders:
        nd = playdir / (folder_for(new) + d.name[len(folder_for(old)):])
        files = {}
        for f in sorted(d.iterdir()):
            if not f.is_file():
                raise SystemExit(f"{d}: unexpected entry {f.name}; nothing written")
            text = f.read_text(encoding="utf8")
            lines = text.split("\n")
            outl = [rewrite_line(x, old, new, name_re) for x in lines]
            body = "\n".join(outl)
            if len(outl) != len(lines):
                raise SystemExit(f"{f}: line count changed; nothing written")
            low = body.lower()
            if name.lower() in low or old.lower() in low:
                at = low.find(name.lower()) if name.lower() in low else low.find(old.lower())
                raise SystemExit(f"{f}: still names the tester near ...{body[max(0, at - 60):at + 60]!r}...; "
                                 "nothing written")
            files[f.name] = body
        staged.append((d, nd, files))
        print(f"# {d.name} -> {nd.name}: {sum(b.count(chr(10)) for b in files.values())} lines in "
              f"{len(files)} file(s)", file=sys.stderr, flush=True)
    if not apply:
        return len(folders)
    for d, nd, files in staged:
        if nd.exists():
            raise SystemExit(f"{nd} already exists; nothing more written")
        tmp = playdir / (nd.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        for fn, body in files.items():
            with open(tmp / fn, "w", encoding="utf8", newline="") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
        shutil.copymode(d, tmp)
        st = d.stat()
        os.rename(tmp, nd)
        try:
            os.chown(nd, st.st_uid, st.st_gid)
            for fn in files:
                os.chown(nd / fn, st.st_uid, st.st_gid)
        except (AttributeError, PermissionError):
            pass
        shutil.rmtree(d)
    return len(folders)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--playdir", required=True, type=Path)
    ap.add_argument("--invites", type=Path, help="default: <playdir>/invites.txt")
    ap.add_argument("--apply", action="store_true", help="write the changes (default: report only)")
    a = ap.parse_args()
    invites = a.invites or a.playdir / "invites.txt"
    print(f"# playdir {a.playdir} invites {invites} apply {a.apply}", file=sys.stderr, flush=True)
    lines = invites.read_text(encoding="utf8").splitlines()
    out_lines = ["# one invite code per line, and nothing else: the server holds no names. Who got which code is kept",
                 "# off the server. \"alias SHA256 CODE\": a retired code (by its sha256) logs in as CODE."]
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        f = s.split()
        if f[0] == "alias" or len(f) < 2:
            out_lines.append(s)
            continue
        old, name = f[0], " ".join(f[1:])
        new = secrets.token_hex(6)
        n = rewrite_code(a.playdir, old, new, name, a.apply)
        out_lines.append(new)
        out_lines.append(f"alias {hashlib.sha256(old.encode()).hexdigest()} {new}")
        print(f"MAP\t{name}\t{old}\t{new}\t{n} event(s)", flush=True)
    if a.apply:
        st = invites.stat()
        tmp = invites.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf8") as fh:
            fh.write("\n".join(out_lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, invites)
        try:
            os.chown(invites, st.st_uid, st.st_gid)
        except (AttributeError, PermissionError):
            pass
        print(f"# wrote {invites}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
