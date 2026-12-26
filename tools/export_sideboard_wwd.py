"""What per-card value does the builder's sideboard head read for each of our cards when it is served?

Writes `<spell blob>.wwd.tsv` (set, card, z), the sidecar NetBuilder.board loads with a spell net whose sideboard head
carries sb_wwd_proj. z is the card's published win-when-drawn (value_filter.json `pw`) standardised WITHIN ITS SET --
median-centred, divided by the set's standard deviation -- because the head was trained on 17lands GIH WR z computed
the same way, and only a card's standing inside its own set means the same thing on both sides. A card with no draws
yet is left out and served as missing, as a 17lands card without a GIH WR was in training.

    .venv\\Scripts\\python.exe -m tools.export_sideboard_wwd --blob checkpoints/builder_sideboard_wwd/builder_spell_sb.bin
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.draft_state import load_universe  # noqa: E402
from tools.sideboard_common import wwd_z  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blob", type=Path, required=True, help="the spell net's exported .bin; the sidecar goes beside it")
    ap.add_argument("--value-filter", type=Path, default=ROOT / "data/az/p5r/value_filter.json")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    a = ap.parse_args()
    cards = json.loads(a.value_filter.read_text())["cards"]
    val = {n.lower(): cd["pw"] for n, cd in cards.items() if cd["n"] > 0}
    out = a.blob.parent / (a.blob.name + ".wwd.tsv")
    rows = [f"# within-set z of published win-when-drawn, from {a.value_filter}"]
    for code, u in sorted(load_universe(a.universe, a.matrix).items()):
        have = {n.lower(): val[n.lower()] for n in u.names[:u.n_cards] if n.lower() in val}
        z = wwd_z(have)
        rows += [f"{code}\t{n}\t{v:.5f}" for n, v in sorted(z.items())]
        print(f"  {code}: {len(z)}/{u.n_cards} cards with a value", flush=True)
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
