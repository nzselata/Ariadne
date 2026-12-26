"""The encoder reads every keyword through CombatOverlay, so a combat hypothetical can take one away.

A dead lord's survivors lose the keywords it granted (CombatSolver.lordLoss -> CombatOverlay.lostKw). The encoder sees
that loss only where it asks CombatOverlay.hasKeyword / lostKeyword; a direct card.hasKeyword(Keyword.X) in the encoder
would still read the granted keyword on the post-combat board, silently, with plausible values. This fails on one.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "forge-bridge" / "src" / "forge" / "azbridge"
ENCODER_FILES = ["ZoneEncode.java", "RaceFeatures.java"]

DIRECT = re.compile(r"\b(\w+)\.hasKeyword\((?:forge\.game\.keyword\.)?Keyword\.\w+\)")
STRIKE = re.compile(r"\.has(?:First|Double)Strike\(\)")
ITERATE = re.compile(r"for \(forge\.game\.keyword\.KeywordInterface \w+ : \w+\.getKeywords\(\)\)")


def _code_lines(text):
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("//") or s.startswith("*") or s.startswith("/*"):
            continue
        yield n, line


def test_no_direct_enum_keyword_read_in_the_encoder():
    bad = []
    for f in ENCODER_FILES:
        for n, line in _code_lines((SRC / f).read_text(encoding="utf8")):
            for m in DIRECT.finditer(line):
                if m.group(1) != "CombatOverlay":
                    bad.append(f"{f}:{n}: {line.strip()}")
            if STRIKE.search(line):
                bad.append(f"{f}:{n}: {line.strip()}")
    assert not bad, "encoder keyword reads bypass CombatOverlay.hasKeyword:\n" + "\n".join(bad)


def test_every_keyword_walk_in_the_encoder_is_accounted_for():
    # a walk over a card's keyword list reads keywords too: each must consult the overlay's lost keywords, or read
    # only what no lord grants (hidden "doesn't untap" text, which lordLoss sends to the engine as AddHiddenKeyword)
    text = (SRC / "ZoneEncode.java").read_text(encoding="utf8")
    lines = text.splitlines()
    unaccounted = []
    for n, line in _code_lines(text):
        if ITERATE.search(line):
            window = "\n".join(lines[n - 1:n + 6])
            if "CombatOverlay.lostKeyword" not in window and "untap during your next untap step" not in window:
                unaccounted.append(f"ZoneEncode.java:{n}")
    assert not unaccounted, "keyword walks that ignore the overlay's lost keywords: " + ", ".join(unaccounted)
