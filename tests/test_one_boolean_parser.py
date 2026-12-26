"""Every boolean -Daz.* switch is read through AzFlags.on, so it has one spelling: unset = its default, 0/false/off/no =
off, anything else (empty included) = on. A raw read gives the same switch another meaning: getProperty(..) != null
turns -Daz.x=0 ON, Boolean.getBoolean turns -Daz.x=1 OFF, "1".equals turns -Daz.x=true OFF. None is allowed; a valued
property (a path, a number, a mode) whose presence is tested before its value is read is listed in VALUED."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "forge-bridge"
AZFLAGS = BRIDGE / "src" / "forge" / "azbridge" / "AzFlags.java"

# Valued properties read raw: a null test guards the read of their VALUE, which is parsed where it acts.
VALUED: set = set()

_PROP = r'System\.getProperty\(\s*"az\.([a-z0-9_.]+)"\s*(?:,\s*"[^"]*"\s*)?\)'
RAW_FORMS = [
    ("presence (-Daz.x=0 reads ON)", re.compile(r'System\.getProperty\(\s*"az\.([a-z0-9_.]+)"\s*\)\s*[!=]=\s*null')),
    ("Boolean.getBoolean (-Daz.x=1 reads OFF)", re.compile(r'Boolean\.getBoolean\(\s*"az\.([a-z0-9_.]+)"')),
    ("literal equals (-Daz.x=true reads OFF)", re.compile(r'"[^"]*"\.equals(?:IgnoreCase)?\(\s*' + _PROP)),
    ("parseBoolean (-Daz.x=1 reads OFF)", re.compile(r'Boolean\.(?:parseBoolean|valueOf)\(\s*' + _PROP)),
]
# A private helper that reads a property by name into a boolean hides the read from every form above.
HELPER = re.compile(r'\bboolean\s+\w+\(\s*(?:final\s+)?String\s+\w+\s*\)\s*\{[^{}]*System\.getProperty\(', re.S)
# Modes and levels compared against a literal are valued, not boolean: "solver".equals(getProperty("az.aimvalue")).
NOT_BOOLEAN_LITERALS = re.compile(r'"(?:1|0|true|false|yes|no|on|off|)"\.equals')


def _sources():
    for f in sorted(list((BRIDGE / "src").rglob("*.java")) + list((BRIDGE / "patch-src").rglob("*.java"))):
        if f == AZFLAGS:
            continue
        s = f.read_text(encoding="utf8", errors="replace")
        code = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)
        yield f, code


def test_no_raw_boolean_read_of_an_az_property():
    bad = []
    for f, code in _sources():
        for what, rx in RAW_FORMS:
            for m in rx.finditer(code):
                name = m.group(1)
                if what.startswith(("presence", "literal")) and name in VALUED:
                    continue
                if what.startswith("literal") and not NOT_BOOLEAN_LITERALS.match(m.group(0)):
                    continue
                line = code[:m.start()].count("\n") + 1
                bad.append(f"{f.relative_to(ROOT)}:{line}: az.{name}: {what} -- use AzFlags.on(\"{name}\")")
        for m in HELPER.finditer(code):
            line = code[:m.start()].count("\n") + 1
            bad.append(f"{f.relative_to(ROOT)}:{line}: a boolean helper reading a property by name -- use AzFlags.on")
    assert not bad, "raw boolean reads of -Daz properties:\n" + "\n".join(bad)


def test_valued_exceptions_are_read_for_their_value():
    """Every VALUED name must still be read for its value somewhere; one that is only null-tested is a boolean."""
    valued_read = set()
    for _, code in _sources():
        for m in re.finditer(_PROP + r'(?!\s*[!=]=\s*null)', code):
            valued_read.add(m.group(1))
    assert VALUED <= valued_read, f"listed as valued but only null-tested: {sorted(VALUED - valued_read)}"


def test_each_switch_is_declared_in_one_table():
    s = AZFLAGS.read_text(encoding="utf8")
    seen = {}
    dup = []
    # every switch left in AzFlags is a diagnostic; a run setting is the run file's (Job)
    for table, body in re.findall(r'(DIAGNOSTIC) = \{(.*?)\};', s, re.S):
        for name in re.findall(r'"([a-z0-9_]+)"', re.sub(r"//[^\n]*", "", body)):
            if name in seen:
                dup.append(f"{name}: {seen[name]} and {table}")
            seen[name] = table
    assert set(seen.values()) == {"DIAGNOSTIC"}
    assert not re.search(r"DEFAULT_(ON|OFF) = \{", s), "a run setting is read through Job, not an AzFlags table"
    assert not dup, "declared twice: " + "; ".join(dup)


def test_on_is_asked_only_for_diagnostics():
    """AzFlags.on refuses any name that is no diagnostic (a run setting is Job's), so a call left on another name dies at
    class load: caught here, without a JVM."""
    src = AZFLAGS.read_text(encoding="utf8")
    diag = set(re.findall(r'"([a-z0-9_]+)"', re.sub(r"//[^\n]*", "", re.search(r"DIAGNOSTIC = \{(.*?)\};", src, re.S).group(1))))
    bad = []
    for f in sorted(AZFLAGS.parents[3].rglob("*.java")):      # forge-bridge: src and patch-src
        s = re.sub(r"//[^\n]*", "", f.read_text(encoding="utf8", errors="replace"))
        pat = r'(?<![\w.])on\("([a-z0-9_]+)"\)' if f.name == "AzFlags.java" else r'AzFlags\.on\("([a-z0-9_]+)"\)'
        bad += [f"{f.name}: {n}" for n in re.findall(pat, s) if n not in diag]
    assert not bad, bad
