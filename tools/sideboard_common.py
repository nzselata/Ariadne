"""How do the sideboard trainers read the card index, resolve 17lands names and score win-when-drawn?

The helpers tools/train_builder_sideboard.py, tools/train_sideboard_from_devs.py and tools/export_sideboard_wwd.py
share: the card index, 17lands name resolution, within-set win-when-drawn z, the land rows, the builder's serving
settings, and the check for another trainer holding the GPU.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

BASICS = ("plains", "island", "swamp", "mountain", "forest")
BASIC_LIMIT = 30.0          # DraftUniverse's cap on a basic slot: a limited builder takes as many as it needs
SELFPLAY_SKILL = 1.0        # NetBuilder.SELFPLAY_SKILL
SELFPLAY_IS_TRADITIONAL = 0.0


def load_index(path: Path) -> dict[str, int]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        i, n = line.split("\t", 1)
        out[n.strip().lower()] = int(i)
    return out


def resolve(name: str, index: dict[str, int], by_pattern: list[str]) -> int | None:
    """17lands name -> matrix row. Handles split/DFC names, Alchemy 'A-' rebalances and mis-decoded accents."""
    n = name.strip().lower()
    for cand in (n, n.split(" // ")[0], n[2:] if n.startswith("a-") else None):
        if cand and cand in index:
            return index[cand]
    if "�" in n:
        pat = re.compile("^" + ".{1,2}".join(re.escape(p) for p in n.split("�")) + "$")
        hits = [k for k in by_pattern if pat.match(k)]
        if len(hits) == 1:
            return index[hits[0]]
    return None


def wwd_z(values: dict[str, float]) -> dict[str, float]:
    """Within-set standardised win-when-drawn. 17lands' GIH WR is absolute and ours is relative to a biased zero, so
    only a card's position within its own set's distribution means the same thing on both sides."""
    v = np.array(list(values.values()), dtype=np.float64)
    med, sd = float(np.median(v)), float(v.std()) or 1.0
    return {n: (x - med) / sd for n, x in values.items()}


def load_17lands_wwd(path: Path, event: str = "PremierDraft", min_n: int = 500) -> dict[str, dict[str, float]]:
    """set -> lower-cased card name -> within-set z of GIH WR. Premier Draft is best-of-one, so every game is a game 1:
    the maindeck value, unbiased by sideboarding, which is the quantity our own wwd feature carries."""
    raw: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("event_type") != event or r.get("gih_wr") is None or (r.get("n_gih") or 0) < min_n:
            continue
        raw.setdefault(r["expansion"], {})[r["card"].strip().lower()] = float(r["gih_wr"])
    return {s: wwd_z(d) for s, d in raw.items()}


def other_gpu_users() -> list[int]:
    """Other Python processes holding a GPU context. Under WDDM nvidia-smi also lists every desktop app with a
    graphics context (explorer, browsers, the JVM), so matching on any pid would wait forever; the loop's trainers
    are python.exe."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except Exception:
        return []
    out = []
    for line in r.stdout.splitlines():
        pid, _, name = line.partition(",")
        if pid.strip().isdigit() and int(pid) != os.getpid() and "python" in name.lower():
            out.append(int(pid))
    return out


def land_rows(index: dict[str, int], catalog: Path) -> np.ndarray:
    """(matrix rows,) bool: the card's type line says Land -- NetBuilder.landSlots' rule, from the catalog."""
    types = {}
    for c in json.loads(catalog.read_text(encoding="utf-8")):
        parts = (c.get("segment") or "").split(" | ")
        # "cost | type | text | P/T", but a card with no mana cost (every land) has no cost field at all
        tline = parts[1] if parts[0].startswith("{") and len(parts) > 1 else parts[0]
        types.setdefault(c["name"].strip().lower(), "Land" in tline)
    out = np.zeros(max(index.values()) + 1, dtype=bool)
    for n, r in index.items():
        out[r] = types.get(n, types.get(n.split(" // ")[0], False))
    return out
