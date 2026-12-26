"""Regenerate patch-src Card.java from stock with lazy collection fields. Idempotent: always
starts from the stock file, so it can be re-run after a Forge upgrade."""
import io, re, sys

STOCK = "C:/Users/Nadav/Documents/forge-src/forge-game/src/main/java/forge/game/card/Card.java"
OUT = "forge-bridge/patch-src/forge/game/card/Card.java"
SKIP_NAMES = {"states"}          # every card has states; lazifying it saves nothing

s = io.open(STOCK, encoding="utf-8").read()
methods = set(re.findall(r'\b(?:public|protected|private)[\w<>,.\[\] ]*?\b(\w+)\s*\(', s))

pat = re.compile(r'^(?P<ind>[ \t]+)private final (?P<type>[A-Za-z][\w.]*(?:<[^;=]*>)?) (?P<name>\w+) = (?P<init>[^;]+);', re.M)
targets, skipped = [], []
for m in pat.finditer(s):
    name, init = m.group('name'), m.group('init')
    if name in SKIP_NAMES or not re.match(r'(Lists|Maps|Sets|MultimapBuilder|TreeBasedTable|HashBasedTable)\b', init):
        continue
    if name in methods:
        skipped.append(name)
    else:
        targets.append((name, m.group('type'), init))

# Rename every use. The lookbehind allows a preceding DOT on purpose: copyFrom reads
# `other.counterTypeKeywordStatic` on ANOTHER instance, and excluding the dot left those as raw
# field reads that NPE'd at the first draw. These fields are private, so a dotted use inside this
# file is always a Card -- and javac catches it if it is not.
for name, typ, init in targets:
    s = re.sub(r'(?<![\w$])' + name + r'(?![\w(])', name + '()', s)
for name, typ, init in targets:
    s = re.sub(r'^([ \t]+)private final ' + re.escape(typ) + r' ' + name + r'\(\) = ' + re.escape(init) + r';',
               lambda m: "%sprivate %s %s;" % (m.group(1), typ, name), s, count=1, flags=re.M)

# A PARAMETER that shadows a lazified field was renamed too; give it its own name and point the
# method's reads at the argument.
for m in reversed(list(re.compile(r'^(?P<head>\s+public void set\w+\()(?P<ptype>Table<[^>]*(?:<[^>]*>)?[^>]*>) (?P<name>\w+)\(\)\) \{$', re.M).finditer(s))):
    j = s.index("{", m.end() - 2); depth, i = 0, j
    while True:
        if s[i] == '{': depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0: break
        i += 1
    body = re.sub(r'(?<!this\.)' + m.group('name') + r'\(\)(?=\.cellSet\(\))', 'azSrc', s[j:i])
    s = s[:m.start()] + m.group('head') + m.group('ptype') + ' azSrc) ' + body + s[i:]

hdr = '''
    /*
     * *** AZ BRIDGE PATCH: LAZY COLLECTION FIELDS -- GENERATED, see tools/lazify_card.py. ***
     *
     * Stock builds all of these at construction. CardCopyService.getLKICopy is a large share of
     * all allocation and a real share of CPU here, most of it from Game.copyLastState(), which
     * rebuilds a full LKI Card for every card on every battlefield and in every graveyard -- each
     * running dozens of eager collection initialisers that stay EMPTY forever in this format.
     *
     * Behaviourally inert: nothing changes about WHEN a copy happens or what it ends up holding,
     * only whether an empty container is materialised. No invalidation logic, so unlike a snapshot
     * change-detector (dozens of recursive fingerprint inputs, rejected as a harder version of what
     * made pinstatics corrupt combat legality) this cannot be silently wrong.
     *
     * Two traps the generator handles, both of which compile-and-are-wrong if hand-edited:
     *   - a field whose name is ALSO a method (canBlockAdditional, canBlockAny): a same-named
     *     accessor rebinds every use site to that method. Skipped, left eager.
     *   - cross-instance reads: copyFrom reads `other.<field>` on ANOTHER Card, so the rename must
     *     follow a dot. Missing that NPE'd at the first draw.
     *
     * %d fields lazified, %d skipped for a name collision: %s
     */
''' % (len(targets), len(skipped), ", ".join(skipped) or "none")
acc = [hdr] + ['''    private %s %s() {
        if (%s == null) {
            %s = %s;
        }
        return %s;
    }
''' % (t, n, n, n, i, n) for n, t, i in targets]
k = s.index("\n    public Card(")
io.open(OUT, "w", encoding="utf-8", newline="\n").write(s[:k] + "\n" + "\n".join(acc) + s[k:])
print("lazified %d, skipped %d: %s" % (len(targets), len(skipped), ", ".join(skipped)))
