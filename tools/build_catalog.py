"""How is data/catalog.json (every card's name, cost, type, oracle text and P/T) rebuilt from Scryfall's bulk data?

The catalog is not tracked: it is a copy of the cards' rules text, so it is built locally instead of redistributed.
Two steps, the same two that produced it originally:

  1. Scryfall's oracle-cards bulk file -> one row per oracle_id, with the pipe-delimited `segment`
     (cost | type | text | P/T) that mtg_deckbuild/card_features.py and mtg_embed/parse.py both parse.
  2. tools/fix_multiface_catalog.py fills in per-face text for multi-face cards (split, adventure, DFC, ...),
     which step 1 leaves without oracle text because Scryfall keeps it on the faces.

    .venv\\Scripts\\python.exe -m tools.build_catalog                     # download if absent, build, fix faces
    .venv\\Scripts\\python.exe -m tools.build_catalog --out x.json        # build elsewhere (e.g. to diff)

A rebuild reproduces the existing catalog only from the same Scryfall snapshot: Scryfall's text changes with errata
and new sets, so a fresh download gives a newer catalog, and card_index / card matrices built on the old one stay
keyed to the old one.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtg_embed.parse import card_text_to_model_input, strip_parenthetical_text  # noqa: E402

SCRYFALL_BULK_META = "https://api.scryfall.com/bulk-data/oracle-cards"
USER_AGENT = "MagicAIEmbed/1.0"
# Not cards a player can hold in a deck.
SKIP_LAYOUTS = {"token", "double_faced_token", "art_series", "emblem"}


def _scryfall_request(url: str, timeout: int = 60):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    return urllib.request.urlopen(request, timeout=timeout)


def download_oracle_cards(dest: Path) -> Path:
    """Download Scryfall's oracle-cards bulk JSON unless it is already present."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _scryfall_request(SCRYFALL_BULK_META) as response:
        uri = json.load(response)["download_uri"]
    print(f"downloading {uri}", flush=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with _scryfall_request(uri, timeout=300) as response, part.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    part.replace(dest)  # a killed download never leaves a truncated file under the real name
    return dest


def scryfall_card_to_segment(card: dict) -> str:
    """A Scryfall card object as the pipe-delimited segment: cost | type | text | P/T, empty fields dropped."""
    parts = [card.get("mana_cost") or "", card.get("type_line") or "",
             strip_parenthetical_text(card.get("oracle_text") or "")]
    if card.get("power") is not None and card.get("toughness") is not None:
        parts.append(f"{card['power']}/{card['toughness']}")
    return " | ".join(p.strip() for p in parts if p.strip())


def load_oracle_catalog(raw_json_path: Path) -> list[dict]:
    """One row per oracle_id (name, segment, model_input, scryfall_id), sorted by lowercased name.

    When several printings share an oracle_id, the shortest name wins, so a double-faced card is keyed by its
    shorter form."""
    with raw_json_path.open("r", encoding="utf-8") as handle:
        cards = json.load(handle)
    by_oracle: dict[str, dict] = {}
    for card in cards:
        if card.get("layout") in SKIP_LAYOUTS or not card.get("oracle_id"):
            continue
        segment = scryfall_card_to_segment(card)
        model_input = card_text_to_model_input(segment) if segment else ""
        if not model_input:
            continue
        entry = {"name": card["name"], "segment": segment, "model_input": model_input,
                 "scryfall_id": card.get("id", "")}
        existing = by_oracle.get(card["oracle_id"])
        if existing is None or len(entry["name"]) < len(existing["name"]):
            by_oracle[card["oracle_id"]] = entry
    return sorted(by_oracle.values(), key=lambda item: item["name"].lower())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scryfall", type=Path, default=ROOT / "data/oracle-cards.json",
                    help="Scryfall oracle-cards bulk file; downloaded here if absent")
    ap.add_argument("--out", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = ap.parse_args()
    print(f"scryfall={args.scryfall} out={args.out} force={args.force}", flush=True)
    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} exists; pass --force to rebuild it (card_index and card matrices are keyed to it)")

    download_oracle_cards(args.scryfall)
    catalog = load_oracle_catalog(args.scryfall)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(catalog, handle, ensure_ascii=False)
    print(f"wrote {len(catalog)} cards to {args.out}; filling multi-face text", flush=True)
    subprocess.run([sys.executable, "-m", "tools.fix_multiface_catalog", "--catalog", str(args.out),
                    "--scryfall", str(args.scryfall), "--write"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
