"""Write built decks to Forge .dck files and score them against a field (the reward signal).

``evaluate_deck`` is the bridge between the builder and Forge: write the deck, play it N times
against each field deck, return win%. The actual game-playing is injected as ``play_game`` so this
module has no hard dependency on the play net / bridge -- the league loop passes in a closure over
the existing round-robin single-game player, and tests can pass a stub.
"""
from __future__ import annotations

import re

import tempfile
from pathlib import Path
from typing import Callable

# play_game(deck_a_path, deck_b_path, seed) -> winner seat (0/1) or None for a draw/undecided.
PlayGameFn = Callable[[Path, Path, int], int | None]


# Forge edition names ("Magic 20XX" / "Magic Origins") -> the edition Code used as the |SET
# printing hint in .dck files. The obvious "Magic 20XX" -> "M" + last two digits works for every
# numbered core set (2010->M10, 2020->M20, 2021->M21); only the named sets need an explicit entry.
# (Earlier collection code used "M1" + block[-1], which silently produced M10 for "Magic 2020",
# M11 for "Magic 2021", and "M1s" for "Magic Origins" -- writing cards with a wrong/nonexistent
# printing so set-unique cards failed to resolve.)
# Blocks whose set code is NOT "M" + the last two digits of the name. The digit fallback below
# covers Magic 2010-2015; anything else has to be listed here, read off `Code=` in the Forge
# edition file (res/editions/<block>.txt).
_BLOCK_SET_CODES = {"Magic Origins": "ORI", "Foundations": "FDN", "Edge of Eternities": "EOE"}


_SET_CODE_EDITIONS = {v: k for k, v in _BLOCK_SET_CODES.items()}  # "ORI" -> "Magic Origins"


def block_to_set_code(block: str) -> str:
    """Map a Forge edition/block name to its .dck set code (Code= in the edition file)."""
    block = block.strip()
    if block in _BLOCK_SET_CODES:
        return _BLOCK_SET_CODES[block]
    digits = block[-2:]
    if digits.isdigit():
        return "M" + digits
    raise ValueError(f"Cannot derive a Forge set code from block name {block!r}; "
                     f"add it to mtg_deckbuild.deck_io._BLOCK_SET_CODES")


# Forge edition FILENAME (what --block has always meant everywhere in this codebase: the
# "Magic 20XX"/"Magic Origins" name used to locate the edition .txt, draft rankings, and .dck set
# code) -> the DIFFERENT name Forge's /api/drafts endpoint expects for its block registry. These
# happen to coincide for M10-M15 and Origins (edition Name= matches the filename), but Wizards
# rebranded core sets "Core Set 20XX" starting with M19, and Forge's edition metadata reflects that
# (Magic 2019.txt's Name=Core Set 2019, etc) while the FILENAME stayed "Magic 20XX.txt" -- so
# forge.new_draft(block="Magic 2019") raises "Unknown block: Magic 2019" even though the edition
# file, rankings, and set code all resolve fine under that same name. Confirmed via a live bridge:
# "Magic 2020" -> 500 IllegalArgumentException; "Core Set 2020" -> drafts, builds, and plays a full
# game successfully.
_DRAFT_BLOCK_NAMES = {
    "Magic 2019": "Core Set 2019",
    "Magic 2020": "Core Set 2020",
    "Magic 2021": "Core Set 2021",
}


def edition_name_to_draft_block(edition_name: str) -> str:
    """Map an edition filename-style block ("Magic 20XX"/"Magic Origins") to the name Forge's
    /api/drafts endpoint actually recognizes. Identity for every set where they coincide.

    *** A WINDOWS FILENAME CANNOT CONTAIN A COLON, AND 24 FORGE BLOCKS DO. ***
    Callers derive --block from the edition FILENAME ("Duskmourn House of Horror.txt"), but Forge
    drafts by BLOCK NAME, which is "Duskmourn: House of Horror". The two coincide for Foundations
    and Dominaria United, so this went unnoticed until DSK -- where every pod died in new_draft
    with a 500 and the shard reported "Every pod failed". Also affects Theros: Beyond Death,
    Ikoria, Strixhaven, both Innistrads, Kamigawa: Neon Dynasty and 18 more.

    The hardcoded table below cannot keep up with that, so fall back to the edition file's own
    `Name=` field, which IS the block name Forge registers. Import is local to avoid a package
    cycle (tools.forge_paths is a leaf, but deck_io is imported by tools).
    """
    name = edition_name.strip()
    if name in _DRAFT_BLOCK_NAMES:
        return _DRAFT_BLOCK_NAMES[name]
    try:
        from tools import forge_paths
        p = forge_paths.EDITIONS_DIR / f"{name}.txt"
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]:
                if line.startswith("Name="):
                    return line[5:].strip() or name
    except Exception:
        pass          # no Forge install resolvable -- identity is the old behaviour
    return name


def set_code_to_edition_name(set_code: str) -> str:
    """Inverse of block_to_set_code: set code -> Forge edition/block name (for locating the
    edition .txt when only the tag is known, e.g. multi-set training). 'M10'->'Magic 2010',
    'M21'->'Magic 2021', 'ORI'->'Magic Origins'."""
    set_code = set_code.strip().upper()
    if set_code in _SET_CODE_EDITIONS:
        return _SET_CODE_EDITIONS[set_code]
    if set_code.startswith("M") and set_code[1:].isdigit():
        return f"Magic 20{set_code[1:]}"
    raise ValueError(f"Cannot derive an edition name from set code {set_code!r}; "
                     f"add it to mtg_deckbuild.deck_io._BLOCK_SET_CODES")


def merge_card_counts(entries) -> dict[str, int]:
    """Collapse a bridge card list ``[{name, count}, ...]`` to ``{name: total_count}`` by SUMMING.

    Never write ``{c["name"]: c["count"] for c in entries}`` instead: the bridge iterates Forge's
    ``CardPool`` as ``Map.Entry<PaperCard, Integer>`` and a PaperCard is per-PRINTING, so one card
    name legitimately arrives as several entries (e.g. Forest x7 entries summing to 11). A dict
    comprehension keyed on name keeps only the LAST and silently discards the rest -- which gutted
    every cube deck of most of its lands (basics split across the most printings, so lands took
    nearly all the loss). Cube decks were hit worst because cube cards span all of Magic's history;
    single-set drafts lose far less.
    """
    out: dict[str, int] = {}
    for c in entries:
        out[c["name"]] = out.get(c["name"], 0) + c["count"]
    return out


def write_dck(deck: dict[str, int], path: Path, name: str = "Built Deck", set_code: str = "M19") -> Path:
    """Write a {card: count} deck to Forge .dck format (matches the Welcome-deck files). An empty
    ``set_code`` writes bare card names (no ``|SET`` printing hint) so Forge resolves each by name to
    any available printing -- needed for cube decks whose cards span all of Magic's history and have
    no single common set."""
    lines = ["[metadata]", f"Name={name}", "Deck Type=constructed"]
    if set_code:
        lines.append(f"Set={set_code}")
    lines.append("[Main]")
    suffix = f"|{set_code}" if set_code else ""
    for card, n in sorted(deck.items()):
        if n > 0:
            lines.append(f"{n} {card}{suffix}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)


def deck_size(deck: dict[str, int]) -> int:
    return sum(deck.values())


def evaluate_deck(
    deck: dict[str, int],
    field: list[Path],
    play_game: PlayGameFn,
    games_per_opponent: int = 4,
    base_seed: int = 0,
    tmp_dir: Path | None = None,
    deck_name: str = "candidate",
    deck_set_code: str = "M19",
) -> dict:
    """Play ``deck`` vs each field deck ``games_per_opponent`` times (alternating seats for parity).

    Returns {win_rate, wins, games, per_opponent:{path->win_rate}}. ``play_game`` runs one game and
    returns the winning seat. The candidate always occupies the seat we track, but we alternate which
    physical seat that is across paired games so play/draw is balanced (same trick as compare_agents).
    """
    tmp_dir = Path(tmp_dir or tempfile.gettempdir())
    cand_path = write_dck(deck, tmp_dir / f"{deck_name}.dck", name=deck_name, set_code=deck_set_code)
    wins = games = 0
    per_opp: dict[str, dict] = {}
    for opp in field:
        ow = og = 0
        for g in range(games_per_opponent):
            seed = base_seed + g
            cand_seat = g % 2  # alternate seats for play/draw parity
            if cand_seat == 0:
                winner = play_game(cand_path, opp, seed)
                cand_won = winner == 0
            else:
                winner = play_game(opp, cand_path, seed)
                cand_won = winner == 1
            if winner is not None:
                og += 1; ow += int(cand_won)
                games += 1; wins += int(cand_won)
        per_opp[str(opp)] = {"win_rate": ow / og if og else 0.0, "games": og}
    return {
        "win_rate": wins / games if games else 0.0,
        "wins": wins, "games": games, "per_opponent": per_opp,
        "deck_path": str(cand_path),
    }


# Cached: an edition file does not change under a running process, and the format pool asks for it
# once per set per training run.
_EDITION_CARDS: dict[str, list[str]] = {}
_EDITION_RARITY: dict[str, dict[str, str]] = {}


def _edition_file_stems(set_code: str) -> list[str]:
    """Candidate edition FILENAMES for a set code, most likely first.

    Forge's edition files follow the printed set name, and Wizards renamed core sets from "Magic
    2018" to "Core Set 2019" partway through the range this repo trains on -- so M11-M15 live in
    "Magic 20XX.txt" and M19+ live in "Core Set 20XX.txt". Returning both and taking whichever
    exists beats encoding the cutover year, which is the kind of constant that goes stale silently.
    """
    stems = []
    try:
        stems.append(set_code_to_edition_name(set_code))
    except ValueError:
        pass
    code = set_code.strip().upper()
    if code.startswith("M") and code[1:].isdigit():
        stems.append(f"Core Set 20{code[1:]}")
    return stems


def format_card_names(set_code: str) -> list[str]:
    """Every card name printed in a set, from Forge's own edition file -- the format's card pool.

    This is the universe the deck head predicts over and the "what could they be holding" context
    for belief, so it must be the set Forge actually drafted from, not a catalog slice that happens
    to carry the same tag. Read from res/editions/<name>.txt via forge_paths (the single owner of
    every path into the Forge tree), whose [cards] lines look like:

        1 M Ajani Goldmane @Aleksi Briclot

    i.e. `<number> <rarity> <name>` with an optional ` @artist`. Basic lands are included: they are
    genuinely in the pool, and the deck head has to predict their counts.

    Returns [] rather than raising when the edition file is missing, because the format pool is an
    optional conditioning input -- a set we cannot resolve should degrade to "no pool" instead of
    killing a training run over a set code typo. The CALLER is expected to notice and say so.
    """
    key = set_code.strip().upper()
    if key in _EDITION_CARDS:
        return _EDITION_CARDS[key]
    from tools import forge_paths

    # TWO naming conventions, and which one applies depends on the year. Wizards rebranded core
    # sets "Core Set 20XX" from M19 on, and this Forge install names the FILE that way too -- so
    # "Magic 2019.txt" does not exist and M19 resolved to an empty pool, silently. Try both.
    lines = None
    for stem in _edition_file_stems(key):
        try:
            lines = (forge_paths.EDITIONS_DIR / f"{stem}.txt").read_text(
                encoding="utf-8", errors="replace").splitlines()
            break
        except OSError:
            continue
    if lines is None:
        _EDITION_CARDS[key] = []
        _EDITION_RARITY[key] = {}
        return []
    out, in_cards = [], False
    seen_names: set[str] = set()
    rar: dict[str, str] = {}
    for raw in lines:
        line = raw.strip()
        if line.startswith("["):
            # Editions also carry [tokens] and other sections; only [cards] is the printed set.
            in_cards = line.lower() == "[cards]"
            continue
        if not in_cards or not line:
            continue
        parts = line.split(" ", 2)
        if len(parts) < 3:
            continue
        name = parts[2].split(" @", 1)[0].strip()
        if name:
            # *** POOL PRINTINGS INTO ONE CARD IDENTITY. ***
            # Not "drop duplicates" -- nothing is discarded. An edition file lists one line per
            # PRINTING, so each basic appears 4 times (four arts): 20 slots for 5 distinct basics in
            # M11. But which art of Mountain the opponent owns is not a thing to predict. One slot
            # per card identity, carrying that card's FULL count, is the whole question.
            #
            # Splitting them was actively harmful, not merely wasteful. The deck head's candidates
            # come from here (dataset.format_deck_candidates) and the target scatter maps a card
            # NAME to a single slot -- so a deck's 9 Mountains landed on one of the four Mountain
            # slots and the other three were labelled "0 copies". The head was trained on the claim
            # that basics are usually ABSENT: the land-count estimator, summing P(present) * copies
            # across the mana base, came out far below the true count, and pooling fixed it.
            #
            # Verified nothing goes missing: on M11 decklists, every deck places exactly 40
            # copies into the pooled candidate space, no card unmapped, and every Mountain count
            # lands on the single pooled slot. Same family as the cube-deck collapse, where a
            # name-keyed dict kept only the LAST printing and 40-card decks read far short.
            if name in seen_names:
                continue
            seen_names.add(name)
            out.append(name)
            rar[name] = parts[1].strip().upper()[:1]
    _EDITION_CARDS[key] = out
    _EDITION_RARITY[key] = rar
    return out


def format_card_rarity(set_code: str) -> dict[str, str]:
    """card name -> rarity letter (C/U/R/M/L/S) for a set, from the same edition file.

    The rarity is the SECOND field of every [cards] line and was being parsed and thrown away. It
    is a strong prior on the one thing the deck head is worst at -- how many copies. In limited you
    open one mythic and can have four commons, so rarity predicts quantity almost directly, and it
    costs nothing to read.
    """
    key = set_code.strip().upper()
    if key not in _EDITION_RARITY:
        format_card_names(key)
    return _EDITION_RARITY.get(key, {})


_LAND_NAMES: set[str] | None = None

# A catalog segment is `cost | type | text [| P/T]`, and BOTH cost and type may carry two faces
# separated by " // " ("{1}{U} | Creature - Spirit // Enchantment - Aura | ...").
_FACE_SPLIT = re.compile(r"\s*//\s*")
# Everything before the type/subtype dash. Forge's em-dash arrives mangled through the catalog
# encoding, so match any dash-like or non-ASCII separator rather than one specific codepoint.
_SUBTYPE_SPLIT = re.compile(r"[—–\-�]")
# WORD-boundaried on purpose: "land" is a substring of "island", so a plain substring test
# would call every card carrying an Island subtype a land.
_LAND_WORD = re.compile(r"\bland\b")


def _type_field(segment: str) -> str:
    """The type line of a catalog segment, both faces included.

    Lands have NO mana cost, so their type is the FIRST field ("Basic Land - Mountain",
    "Land | {T}: Add {C}."), while a spell's first field is its cost. A costless SPELL exists too
    (Ancestral Vision -> "Sorcery | Suspend 4..."), which is why this tests whether the first field
    looks like a cost rather than assuming position.
    """
    fields = [f.strip() for f in (segment or "").split("|")]
    if not fields:
        return ""
    if fields[0].startswith("{") or fields[0] == "":
        return fields[1] if len(fields) > 1 else ""
    return fields[0]


def is_land_segment(segment: str) -> bool:
    """True if EITHER FACE has Land in its type line.

    Checked as a TYPE WORD in the supertype portion, not as a substring of the whole line, because
    "land" is a substring of "island" -- a subtype-only match would call any card mentioning an
    Island type a land. So: split the faces, cut each at the subtype dash, and look for the word.

    Either face counts. 102 cards in the catalog are modal/transform cards with a land back
    (Agadeem's Awakening // Agadeem the Undercrypt, Akoum Warrior // Akoum Teeth), and those occupy
    a land slot in a deck exactly as a plain land does.
    """
    for face in _FACE_SPLIT.split(_type_field(segment)):
        if _LAND_WORD.search(_SUBTYPE_SPLIT.split(face)[0].lower()):
            return True
    return False


def land_card_names(catalog_path=None) -> set[str]:
    """Lowercased names of every LAND in the catalog -- basic and nonbasic alike.

    A deck's mana base is lands, not basics. Evolving Wilds and Rogue's Passage occupy land slots
    and DISPLACE basics one-for-one, so any "how many lands does this deck run" estimate that counts
    only basics under-reports the mana base for exactly the decks that play a nonbasic.

    Membership is `type line contains Land, on either face` -- see is_land_segment.
    """
    global _LAND_NAMES
    if _LAND_NAMES is not None:
        return _LAND_NAMES
    import json
    from pathlib import Path as _P

    path = _P(catalog_path) if catalog_path else _P(__file__).resolve().parent.parent / "data/catalog.json"
    out: set[str] = set()
    try:
        for e in json.loads(path.read_text(encoding="utf-8")):
            if is_land_segment(e.get("segment", "")):
                out.add(str(e.get("name", "")).lower())
    except OSError:
        pass
    _LAND_NAMES = out
    return out
