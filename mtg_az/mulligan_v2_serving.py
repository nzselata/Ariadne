"""Serve the v2 (17lands) mulligan model at play time.

Kept out of self_play so the model/policy construction lives in one place; self_play only calls
decide(). See mulligan_policy.py for the London V(k) rule.

TWO THINGS THAT BIT ONCE AND ARE ENCODED HERE:
  * the deck MUST be passed with multiplicity. MulliganPolicy.mulligan_values draws its Monte-Carlo
    fresh sevens from deck_ids, so deduplicating a Welcome Deck collapses its lands into a couple
    of distinct names -- V(k) is then computed against a nearly landless deck and correctly
    concludes that mulliganing is never worth it.
  * MAX_DECK is 60, not the corpus default 48: 17lands decks are 40-card limited lists. Truncating
    a 60-card deck would distort the land ratio the same way.
  * the struct slot indices are IMPORTED, never written down here. This file used to define
    LAND_SLOT, CMC_SLOT = 0, 1 while training used 15, 0, so at inference `is_land` meant "cmc > 5"
    -- Colossal Dreadmaw counted as a land and Mountain did not. See mulligan_features.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from mtg_az.mulligan_features import CMC_SLOT, LAND_SLOT, MAX_DECK  # noqa: F401 (re-exported)


class MulliganScreenSkip(Exception):
    """Raised to abandon a game the mulligan head would not have altered.

    In an eval against a never-mulliganing baseline, a deal where the head KEEPS its opening seven
    is a deterministic rerun of that baseline -- same decks, same game_seed, same first decision --
    so playing it out buys nothing.

    Only games where the head actually mulligans carry information, and at a low mulligan rate
    that is a small minority of deals. Screening turns most of a run into cheap deals and plays
    only the few real games.
    Raised from SelfPlayAgent.select_move, caught in tools/collect_forge_rr; play_game's finally
    still deletes the bridge session on the way out.
    """


def build_policy(ckpt, catalog, embed, pool_json, extra_names=(), device=None):
    from mtg_az.mulligan_features import MulliganCardTable
    from mtg_az.mulligan_policy import MulliganPolicy
    from mtg_az.mulligan_v2 import MulliganNetV2
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    pool_names = json.loads(Path(pool_json).read_text(encoding="utf-8"))["cards"]
    names = sorted(set(pool_names) | set(extra_names))
    table = MulliganCardTable(names, catalog, embed)
    if table.embed_md5 != ck.get("embed_md5"):
        raise SystemExit(f"embedding mismatch: ckpt md5 {ck.get('embed_md5')} vs {table.embed_md5}")
    net = MulliganNetV2(embed_dim=ck["embed_dim"], struct_dim=ck["struct_dim"],
                        n_deck_scalars=ck["n_deck_scalars"], n_scalars=ck["n_scalars"],
                        n_query_scalars=ck.get("n_query_scalars", 0)).to(device)
    net.load_state_dict(ck["model_state_dict"]); net.eval()
    feats = np.concatenate([table.embed, table.struct], axis=1).astype(np.float32)
    cf = torch.from_numpy(np.concatenate([feats, np.zeros((1, feats.shape[1]), np.float32)])).to(device)
    il = torch.from_numpy((table.struct[:, LAND_SLOT] > 0.5).astype(np.float32)).to(device)
    cm = torch.from_numpy(table.struct[:, CMC_SLOT].astype(np.float32)).to(device)
    pid = torch.tensor([[table.name_to_id[n] for n in pool_names]], device=device)
    with torch.no_grad():
        fmt = net.encode_format(cf[pid], torch.ones_like(pid, dtype=torch.bool))[0]
    pol = MulliganPolicy(net, cf, len(table.names), il, cm, fmt, device,
                         max_deck=MAX_DECK, struct_off=table.embed.shape[1])
    return pol, table


def decide(pol, table, hand_names, deck_names, on_play, skill, num_mulligans=0):
    """-> True to MULLIGAN. deck_names must carry multiplicity."""
    out = decide_scored(pol, table, hand_names, deck_names, on_play, skill, num_mulligans)
    return None if out is None else out[0]


def decide_scored(pol, table, hand_names, deck_names, on_play, skill, num_mulligans=0):
    """-> (mulligan?, keep_logit, mulligan_logit, hand_lands) or None if a name is unknown.

    Same decision as decide(), with the numbers behind it. Screening runs abandon the game before
    any step is recorded, so this is the ONLY place the hand a screen saw can be observed -- the
    interrupted replay carries no mulligan step to reconstruct it from.
    """
    try:
        hid = np.array([table.name_to_id[c] for c in hand_names], dtype=np.int64)
        did = np.array([table.name_to_id[c] for c in deck_names], dtype=np.int64)
    except KeyError:
        return None                      # unknown card -> caller falls back
    m, keep, mullv = pol.should_mulligan(hid, did, int(num_mulligans), float(on_play),
                                         float(skill), 0.0)
    lands = int((table.struct[hid, LAND_SLOT] > 0.5).sum())
    return bool(m), float(keep), float(mullv), lands


def choose_bottom(pol, table, hand_names, deck_names, k, on_play, skill):
    """Which ONE card to put on the bottom, as a name. -> (name, kept_names) or None.

    Forge asks for bottoming one card at a time (7 options, then 6, ...), while MulliganPolicy
    reasons about the whole kept SUBSET, so this calls best_bottom for the k still owed and returns
    any one card the argmax subset does not keep. Called again for the next card, it re-solves on
    the smaller hand -- exhaustive at each step rather than greedy across steps.

    Without it the BOTTOMING falls to the bridge's autoPickMoveId, i.e. untrained: mulligan_bottom
    is in SEARCH_EXCLUDE and the recorded corpus is always "first option". From Dwarven Priest /
    3x Plains / 2x Swamp / Tattered Mummy that default bottoms a SWAMP, leaving one black source
    for a {1}{B} spell, where Forge bottoms a Plains.
    """
    try:
        hid = np.array([table.name_to_id[c] for c in hand_names], dtype=np.int64)
        did = np.array([table.name_to_id[c] for c in deck_names], dtype=np.int64)
    except KeyError:
        return None
    if k <= 0 or len(hid) == 0:
        return None
    kept_ids, _logit = pol.best_bottom(hid, did, int(k), float(on_play), float(skill), 0.0)
    # Multiset difference: a hand routinely holds duplicates (3x Plains), so removing by identity
    # would drop every copy and pick the wrong card to bottom.
    kept = list(kept_ids)
    remaining = []
    for cid in hid:
        if cid in kept:
            kept.remove(cid)
        else:
            remaining.append(cid)
    if not remaining:
        return None
    drop = int(remaining[0])
    id_to_name = {table.name_to_id[n]: n for n in set(hand_names)}
    return id_to_name.get(drop), [id_to_name.get(int(c)) for c in kept_ids]


def read_deck_with_multiplicity(path) -> list[str]:
    """Full deck list WITH duplicates -- see the module docstring for why this matters."""
    cards, in_main = [], False
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if t.startswith("["):
            in_main = t.lower() == "[main]"
            continue
        if not in_main or not t:
            continue
        parts = t.split(" ", 1)
        if len(parts) == 2 and parts[0].isdigit():
            cards += [parts[1].split("|")[0].strip()] * int(parts[0])
    return cards
