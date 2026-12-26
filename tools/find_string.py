"""Search a .jar's compiled .class files for a literal byte string. Ad-hoc grep for the
forge-bridge JAR when hunting for where a string/constant is baked in (e.g. confirming a
rebuild picked up a change, or locating which class references a given literal).

Usage: python -m tools.find_string <jar> <needle>
"""
import zipfile
import sys

jar = sys.argv[1]
needle = sys.argv[2].encode()
with zipfile.ZipFile(jar) as z:
    for name in z.namelist():
        if not name.endswith(".class"):
            continue
        data = z.read(name)
        if needle in data:
            print(name)
