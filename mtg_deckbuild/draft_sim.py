"""Synthetic M10 draft-pod simulation for building a draft warm-start dataset.

Generates realistic M10 packs in pure Python (10 Common, 3 Uncommon, 1 Rare/Mythic, 1 Basic Land
-- Magic 2010's real booster composition, from its own edition file) and drafts them with a
rank-file-based oracle instead of Forge's engine, so a large dataset can be built fast and with
zero JVM/bridge dependency. The bridge/live BoosterDraft remains the right tool for the actual
EVAL (a real draft against real Forge bots) -- this module is for generating (pool, pack, pick)
imitation examples to warm-start the net's POLICY before that eval, mirroring train_warmstart.py's
existing precon-imitation approach but for the draft regime instead of constructed.

Oracle design: m10.rnk (Forge's own M10 limited pick-order ranking, presumably sourced from a real
tier list) gives raw card-quality order but is entirely color-blind. Two things on top of the raw
ranking produce the "good drafter" behavior:
  - Basic lands are filtered out of the candidate pool entirely before scoring (see
    mtg_deckbuild.draft_net.filter_lands) -- a real drafter never meaningfully "picks" a land, so
    this is a structural exclusion, not something learned via a penalty. The oracle only ever
    takes a land when literally nothing else remains in the pack (the forced last card).
  - Once the drafter has committed to 2 colors (a simple running-count heuristic), off-color
    cards are penalized -- before that (~first several picks), stay open and take the best card.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

from mtg_deckbuild.card_features import COLORS, CardFeatureTable
from mtg_deckbuild.draft_net import filter_lands

RARITIES = ("C", "U", "R", "M")


def parse_rankings(rnk_path: Path) -> dict[str, int]:
    """name (lowercased) -> rank, 1 = best. Cards absent from the file (basic lands, and a
    handful of unranked oddities) are simply not in the returned dict."""
    ranks: dict[str, int] = {}
    for line in Path(rnk_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        m = re.match(r"^#(\d+)\|([^|]+)\|", line)
        if m:
            ranks[m.group(2).strip().lower()] = int(m.group(1))
    return ranks


def parse_edition_by_rarity(edition_path: Path) -> dict[str, list[str]]:
    """rarity letter (C/U/R/M) -> list of card names, from a Forge edition file's [cards] section
    ("<number> <rarity> <name> @<artist>"). Basic lands appear here too (rarity 'L' in Forge's own
    convention) but are handled separately by the caller, not returned in this rarity map."""
    lines = Path(edition_path).read_text(encoding="utf-8", errors="replace").splitlines()
    by_rarity: dict[str, list[str]] = {r: [] for r in RARITIES}
    in_cards = False
    for line in lines:
        if line.strip() == "[cards]":
            in_cards = True
            continue
        if line.startswith("[") and in_cards:
            break
        if not in_cards or not line.strip():
            continue
        m = re.match(r"^\d+\s+([A-Z])\s+(.+?)\s+@", line)
        if not m:
            continue
        rarity, name = m.group(1), m.group(2).strip()
        if rarity in by_rarity:
            by_rarity[rarity].append(name)
    return by_rarity


BASIC_LAND_NAMES = ("Plains", "Island", "Swamp", "Mountain", "Forest")


def make_boosters(by_rarity: dict[str, list[str]], rng: random.Random, count: int) -> list[list[str]]:
    """`count` real M10-composition boosters: 10 Common, 3 Uncommon, 1 Rare-or-Mythic, 1 random
    basic land (Magic 2010.txt: "Booster=10 Common, 3 Uncommon, 1 RareMythic, 1 BasicLand"). Rare
    vs mythic mix isn't modeled precisely (real print ratio is ~1-in-8 mythic); a simple uniform
    draw from the combined rare+mythic pool is a fine approximation for training-data purposes."""
    rare_or_mythic = by_rarity["R"] + by_rarity["M"]
    boosters = []
    for _ in range(count):
        pack = (
            rng.sample(by_rarity["C"], 10)
            + rng.sample(by_rarity["U"], 3)
            + rng.sample(rare_or_mythic, 1)
            + [rng.choice(BASIC_LAND_NAMES)]
        )
        rng.shuffle(pack)
        boosters.append(pack)
    return boosters


class DraftOracle:
    """Rank-file + color-discipline pick policy -- the "good drafter" imitation target."""

    def __init__(self, features: CardFeatureTable, ranks: dict[str, int],
                open_picks: int = 5, off_color_penalty: float = 400.0) -> None:
        self.features = features
        self.ranks = ranks
        self.open_picks = open_picks
        self.off_color_penalty = off_color_penalty

    def _card_score(self, name: str, dominant_colors: set[str] | None) -> float:
        rank = self.ranks.get(name.lower())
        base = -(rank if rank is not None else 10000)  # defensive: unranked non-land oddity, not a real case
        if dominant_colors is None or rank is None:
            return base
        feat = self.features.features(name)
        ci = feat.color_identity if feat else set()
        if ci and not ci.issubset(dominant_colors):
            base -= self.off_color_penalty
        return base

    def _dominant_colors(self, pool_counter: Counter) -> set[str] | None:
        """The drafter's current 2 colors, once enough picks have committed to them; None while
        still in the "stay open" window."""
        total_picks = sum(pool_counter.values())
        if total_picks < self.open_picks:
            return None
        color_counts = Counter()
        for name, n in pool_counter.items():
            feat = self.features.features(name)
            if feat:
                for c in feat.color_identity:
                    color_counts[c] += n
        if not color_counts:
            return None
        top2 = [c for c, _ in color_counts.most_common(2)]
        return set(top2) if top2 else None

    def pick(self, pool_counter: Counter, pack: list[str]) -> str:
        candidates = filter_lands(pack)
        if not candidates:
            return pack[0]  # nothing but land(s) left -- forced pick, no scoring needed
        dominant = self._dominant_colors(pool_counter)
        scored = [(self._card_score(c, dominant), i, c) for i, c in enumerate(candidates)]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored[0][2]


def simulate_pod(oracle: DraftOracle, by_rarity: dict[str, list[str]], rng: random.Random,
                 n_players: int = 8, n_rounds: int = 3) -> list[list[dict]]:
    """One full n_players-seat, n_rounds-round draft pod, oracle-drafted on every seat. Returns
    one trajectory per seat: [{"pool_before": {name: count}, "pack": [name, ...], "chosen": name}, ...]
    in pick order (45 entries per seat for the standard 8-player/3-round/15-card M10 case)."""
    # `oracle` may be ONE oracle (every seat drafts with it) or a LIST of n_players oracles.
    # The list form is what self-play collection needs: 8 independently-sampled copies of the same
    # net, so the seats make DIFFERENT picks from the same packs and the pod carries decision
    # variation rather than only pack variation.
    oracles = list(oracle) if isinstance(oracle, (list, tuple)) else [oracle] * n_players
    if len(oracles) != n_players:
        raise ValueError(f"got {len(oracles)} oracles for {n_players} seats")
    trajectories: list[list[dict]] = [[] for _ in range(n_players)]
    pools = [Counter() for _ in range(n_players)]

    for _round in range(n_rounds):
        packs = make_boosters(by_rarity, rng, n_players)
        pass_left = _round % 2 == 0  # alternate pass direction each round (standard convention)
        for _pick_num in range(15):
            for seat in range(n_players):
                pack = packs[seat]
                if not pack:
                    continue
                chosen = oracles[seat].pick(pools[seat], pack)
                trajectories[seat].append({
                    "pool_before": dict(pools[seat]), "pack": list(pack), "chosen": chosen,
                })
                pools[seat][chosen] += 1
                pack.remove(chosen)
            # Rotate: pass_left moves each seat's pack to seat+1 (packs[i] becomes old packs[i-1]);
            # the other direction moves it to seat-1 (packs[i] becomes old packs[i+1]).
            packs = [packs[-1]] + packs[:-1] if pass_left else packs[1:] + [packs[0]]
    return trajectories
