"""Embedding generalization diagnostic (multi-set-generalization plan, Phase 0-embeddings step 1).

Answers three questions about the frozen card_embeddings.bin BEFORE deciding whether an embedding
redesign is worth it:

  1. FUNCTION CAPTURE: does the embedding cluster cards by what they DO? Objective function buckets
     (removal / counter / burn / draw / lifegain / flier / vanilla-creature / ...) assigned from
     structured features + oracle-text keywords; report mean intra-bucket vs inter-bucket cosine.
     If intra >> inter, the space encodes function.

  2. CROSS-SET TRANSFER (qualitative): for a handful of limited-relevant probe cards, print the
     top-k nearest neighbors with their type/cmc/P-T and which core sets they appear in. Eyeball
     whether neighbors are functional analogs and whether they span sets.

  3. UNDERSAMPLING (the hypothesis): split core-set cards into those whose text appears in
     Decklists.txt (constructed corpus -> got contrastive positives) vs those that never appear
     (limited-only filler -> no positive signal). Compare how functionally-coherent each group's
     nearest neighbors are. If never-played cards have much noisier neighborhoods, the constructed-
     only training is degrading exactly the cards limited drafting leans on.

Scope: the union of the 10 core sets we care about (M10-M15, ORI, M19-M21), deduped by name.
Embedding is name-keyed and L2-normalized, so cosine == dot product and reprints share one vector.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "C:/Users/Nadav/Documents/Magic AI")
from mtg_az.embeddings import MatrixEmbeddingTable
from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.deck_io import set_code_to_edition_name
from mtg_embed.parse import card_text_to_model_input
from tools import forge_paths  # Forge resource tree, derived from FORGE_HOME

ROOT = Path("C:/Users/Nadav/Documents/Magic AI")
EDITIONS = forge_paths.EDITIONS_DIR
SETS = ["M10", "M11", "M12", "M13", "M14", "M15", "ORI", "M19", "M20", "M21"]
BASICS = {"plains", "island", "swamp", "mountain", "forest"}

device = torch.device("cpu")
EMB_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "data/az/card_embeddings.bin")
print(f"embedding matrix: {EMB_PATH}")
embedder = MatrixEmbeddingTable(EMB_PATH, device)
features = CardFeatureTable(ROOT / "data/catalog.json")

# catalog: name -> oracle-ish text (for keyword bucketing) + model_input (for Decklists match)
import json
catalog = {c["name"]: c for c in json.load(open(ROOT / "data/catalog.json", encoding="utf-8"))}


# ---------------------------------------------------------------------------
# Build the core-set card universe: name -> {sets, rarity}
# ---------------------------------------------------------------------------
def parse_edition(set_code):
    path = EDITIONS / f"{set_code_to_edition_name(set_code)}.txt"
    out = []
    in_cards = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "[cards]":
            in_cards = True; continue
        if line.startswith("[") and in_cards:
            break
        if not in_cards or not line.strip():
            continue
        m = re.match(r"^\d+\s+([A-Z])\s+(.+?)\s+@", line)
        if m:
            out.append((m.group(2).strip(), m.group(1)))  # (name, rarity letter)
    return out


card_sets = defaultdict(set)
card_rarity = {}
for sc in SETS:
    for name, rar in parse_edition(sc):
        if name.lower() in BASICS:
            continue
        card_sets[name].add(sc)
        card_rarity[name] = rar

names = [n for n in card_sets if float(embedder.embed_name(features.resolve_name(n) or n).abs().sum()) > 0]
emb = np.stack([embedder.embed_name(features.resolve_name(n) or n).numpy() for n in names])
emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
name_idx = {n: i for i, n in enumerate(names)}
print(f"universe: {len(names)} unique non-land cards across {len(SETS)} core sets, dim={emb.shape[1]}")


# ---------------------------------------------------------------------------
# Objective function buckets (priority-ordered, single label per card)
# ---------------------------------------------------------------------------
def oracle_of(name):
    seg = catalog.get(name, {}).get("segment", "")
    # oracle text is the part after the type line; cheap: take everything, lowercase
    return seg.lower()


def bucket(name):
    feat = features.features(name)
    txt = oracle_of(name)
    types = feat.types if feat else set()
    is_creature = "creature" in types
    if "counter target" in txt:
        return "counter"
    if any(k in txt for k in ["destroy target creature", "exile target creature",
                              "destroy all creatures", "destroy target permanent"]) or \
       (not is_creature and re.search(r"-\d+/-\d+", txt)) or \
       (not is_creature and "can't attack or block" in txt):
        return "removal_creature"
    if not is_creature and re.search(r"damage to (any target|target creature or player|target player|each)", txt):
        return "burn"
    if not is_creature and re.search(r"\bdraw\b", txt):
        return "card_draw"
    if not is_creature and re.search(r"gain \d+ life|gain that much life", txt):
        return "lifegain"
    if is_creature and "flying" in txt:
        return "creature_flier"
    if is_creature:
        # vanilla-ish = short text beyond the type/cost line
        oracle_only = txt.split("|")[-1] if "|" in txt else txt
        return "creature_vanilla" if len(oracle_only) < 40 else "creature_other"
    return "other_noncreature"


buckets = defaultdict(list)
for n in names:
    buckets[bucket(n)].append(name_idx[n])
print("\nfunction buckets:", {b: len(v) for b, v in sorted(buckets.items())})


# ---------------------------------------------------------------------------
# 1. Function capture: intra- vs inter-bucket cosine
# ---------------------------------------------------------------------------
def mean_pairwise(idxs_a, idxs_b, same):
    a = emb[idxs_a]; b = emb[idxs_b]
    sims = a @ b.T
    if same:
        n = len(idxs_a)
        return (sims.sum() - np.trace(sims)) / max(1, n * n - n)
    return sims.mean()


print("\n=== 1. FUNCTION CAPTURE (mean cosine) ===")
overall_intra = []
for b, idxs in sorted(buckets.items()):
    if len(idxs) < 3:
        continue
    intra = mean_pairwise(idxs, idxs, same=True)
    others = [i for bb, v in buckets.items() if bb != b for i in v]
    inter = mean_pairwise(idxs, others, same=False)
    overall_intra.append(intra)
    print(f"  {b:18s} n={len(idxs):3d}  intra={intra:+.3f}  inter={inter:+.3f}  gap={intra-inter:+.3f}")
glob_inter = mean_pairwise(list(range(len(names))), list(range(len(names))), same=True)
print(f"  {'ALL-PAIRS baseline':18s}          mean cosine over whole universe = {glob_inter:+.3f}")


# ---------------------------------------------------------------------------
# 2. Cross-set neighbor probes (qualitative)
# ---------------------------------------------------------------------------
def neighbors(name, k=8):
    i = name_idx[name]
    sims = emb @ emb[i]
    order = np.argsort(-sims)
    out = []
    for j in order:
        if j == i:
            continue
        out.append((names[j], sims[j]))
        if len(out) >= k:
            break
    return out


def describe(name):
    feat = features.features(name)
    t = "/".join(sorted(feat.types)) if feat and feat.types else "?"
    pt = f" {int(feat.power)}/{int(feat.toughness)}" if feat and "creature" in (feat.types or set()) else ""
    cmc = int(feat.cmc) if feat else 0
    sets = ",".join(sorted(card_sets[name], key=lambda s: SETS.index(s)))
    return f"{t}{pt} cmc{cmc} [{sets}] {{{bucket(name)}}}"


PROBES = [n for n in [
    "Pacifism", "Divination", "Cancel", "Fire Elemental", "Serra Angel",
    "Giant Growth", "Fortress Crab", "Kitesail Freebooter", "Reduce to Ashes",
] if n in name_idx]
print("\n=== 2. CROSS-SET NEIGHBOR PROBES (limited-relevant cards) ===")
for p in PROBES:
    print(f"\n  {p}  |  {describe(p)}")
    for nb, s in neighbors(p, 6):
        cross = "*" if not (card_sets[p] & card_sets[nb]) else " "
        print(f"    {cross}{s:.3f}  {nb:28s} {describe(nb)}")
print("\n  ('*' = neighbor shares NO set with the probe -> pure cross-set match)")


# ---------------------------------------------------------------------------
# 3. Undersampling: played (in Decklists.txt) vs never-played cards
# ---------------------------------------------------------------------------
print("\n=== 3. UNDERSAMPLING: scanning Decklists.txt for played card texts... ===")
played_texts = set()
dl = ROOT / "Decklists.txt"
with dl.open("r", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        for seg in line.split("[~]"):
            mi = card_text_to_model_input(seg)
            if mi:
                played_texts.add(mi)
print(f"  {len(played_texts)} unique card texts in the constructed corpus")

played_idx, unplayed_idx = [], []
for n in names:
    mi = catalog.get(features.resolve_name(n) or n, {}).get("model_input", "")
    (played_idx if mi in played_texts else unplayed_idx).append(name_idx[n])
print(f"  core-set cards: {len(played_idx)} played in constructed, {len(unplayed_idx)} never played")


def neighbor_coherence(idxs, k=5):
    """For each card, fraction of its top-k neighbors sharing its function bucket, and mean top-k
    cosine. Averaged over the group."""
    idx_bucket = {}
    for b, v in buckets.items():
        for i in v:
            idx_bucket[i] = b
    agrees, tightness = [], []
    allsims = emb @ emb.T
    for i in idxs:
        order = np.argsort(-allsims[i])
        nbrs = [j for j in order if j != i][:k]
        agrees.append(np.mean([idx_bucket.get(j) == idx_bucket.get(i) for j in nbrs]))
        tightness.append(np.mean([allsims[i, j] for j in nbrs]))
    return np.mean(agrees), np.mean(tightness)


pa, pt = neighbor_coherence(played_idx)
ua, ut = neighbor_coherence(unplayed_idx)
print(f"\n  PLAYED   (n={len(played_idx):3d}):  top-5 same-function frac={pa:.3f}   mean top-5 cosine={pt:.3f}")
print(f"  UNPLAYED (n={len(unplayed_idx):3d}):  top-5 same-function frac={ua:.3f}   mean top-5 cosine={ut:.3f}")
print(f"  -> function-coherence gap (played - unplayed) = {pa-ua:+.3f}")
print(f"     (large positive gap = never-played/limited-filler cards have functionally noisier "
      "neighborhoods => undersampling is real)")
