"""Does any Java class add a weak-keyed map we have not checked for the value-reaches-key leak?

A weak key is collected only when nothing else reaches it. In Forge every card, ability and player reaches its game and
the game reaches them all, so a static weak map whose VALUES hold any game object keeps its key, and the whole game,
alive forever: a serve JVM keeps every game it played. That has happened more than once. Per-game state belongs on the
game's own controller (or another per-game object), where it dies with the game.

ALLOWED lists every weak map that exists, per file. Adding one fails here: either keep the state per game instead, or
check that its values are plain data (ids, numbers, strings, arrays of them) and raise the file's count.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"weakKeys\(\)|new\s+(?:java\.util\.)?WeakHashMap")

ALLOWED = {
    "AltCostGate.java": 1, "BlockLegal.java": 1, "BlockMemo.java": 1, "CloneMarks.java": 2,
    "Determinization.java": 1, "EnumScope.java": 2, "ExternalController.java": 3, "GameSession.java": 2,
    # ForgeHost: per registered player, its list's Deck (paper cards) and what it knew (name -> count maps): plain data
    "ForgeHost.java": 2,
    "HiddenZoneGate.java": 1, "IncStatics.java": 1, "MutationEpoch.java": 2, "NetBuilder.java": 1,
    "OppEstimate.java": 2, "PairMemo.java": 1, "StaticDeps.java": 1, "StaticRegistry.java": 1,
    "UntapRamp.java": 1, "ZoneEncode.java": 5,
}


def test_no_new_weak_maps():
    found = {}
    for f in (ROOT / "forge-bridge" / "src").rglob("*.java"):
        n = len(PATTERN.findall(f.read_text(encoding="utf-8", errors="replace")))
        if n:
            found[f.name] = n
    grown = {k: (ALLOWED.get(k, 0), v) for k, v in found.items() if v > ALLOWED.get(k, 0)}
    assert not grown, ("new weak-keyed maps (allowed, found): %s -- a value that reaches a game object keeps the key's "
                       "game alive; keep per-game state on the game's controller, or confirm the values are plain "
                       "data and raise ALLOWED" % grown)
