"""What opening hands did a corpus's seats keep, and did they win -- as a mulligan-v2 training corpus?

log_openers (rnad_loop --log-openers, before a corpus is deleted) reads a corpus's mulligan rows and writes the
per-set npz + pool.json that mtg_az.mulligan_data.load_corpus reads. A net seat's row shows the full seven with k to
bottom (pre-bottom: n_to_bottom = k, num_mulligans = k). The event is "Forge" because Forge's engine dealt the hands:
it shuffles hypergeometrically, so the loader marks it is_bo3 = 1, like TradDraft.

Extras the loader ignores, for the gates: `forge_keep` (the seat's recorded keep at that row; the name predates the
retirement of Forge-vs-Forge corpora), `game`, `seat`, `batch`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.rnad_corpus import RnadCorpus   # noqa: E402

MULL_ON_PLAY = "mull_on_play"
DECK_SLOTS = 64


def card_names(cdir: Path) -> dict[int, str]:
    out = {}
    for line in (cdir / "card_table.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        a = line.split("\t")
        if len(a) >= 3 and a[2]:
            out[int(a[0])] = a[2]
    return out


def proper_names(catalog: Path) -> dict[str, str]:
    """lower/any-case card name -> the catalog's proper name (what MulliganCardTable keys on)."""
    cat = json.loads(catalog.read_text(encoding="utf-8"))
    keys = cat.keys() if isinstance(cat, dict) else [x.get("name") for x in cat]
    out = {}
    for k in keys:
        if k:
            out[k] = k
            out.setdefault(k.lower(), k)
    return out


def extract(cdir: Path, proper: dict[str, str], batch: int, only_games: set | None = None):
    c = RnadCorpus(cdir)
    names = c.fmt["decision_types"]
    mt = names.index("mulligan")
    onplay_idx = c.fmt["cand_feat"].index(MULL_ON_PLAY)
    local = card_names(cdir)
    max_cards = int(c.fmt["max_cards"])
    max_lib = int(c.fmt["max_lib_cards"])
    zn, zs, zc = c._raw["zone_nnz"], c._raw["zone_slot"], c._raw["zone_card"]
    lib = c._raw["lib_card"].reshape(-1, c.lib_slots)
    fnnz, fidx, fval = c._raw["cand_feat_nnz"], c._raw["cand_feat_idx"], c._raw["cand_feat_val"]
    fstart = np.cumsum(fnnz) - fnnz

    def nm(i):
        n = local.get(int(i))
        return None if n is None else proper.get(n, proper.get(n.lower()))

    rows = np.flatnonzero(c.decision_type == mt)
    out = []
    bad = 0
    for b in c.game_blocks:
        if only_games is not None and int(c.game[b[0]]) not in only_games:
            continue
        mrows = b[c.decision_type[b] == mt]
        for s in (0, 1):
            sr = mrows[c.seat[mrows] == s]
            sr = sr[np.argsort(c.decision_index[sr])]
            for k, r in enumerate(sr):
                z0 = c.zone_start[r]
                slots, cards = zs[z0:z0 + zn[r]], zc[z0:z0 + zn[r]]
                hand = [nm(x) for sl, x in zip(slots, cards) if int(sl) // max_cards == 0]
                libn = [nm(x) for x in lib[r, :max_lib] if int(x) != 0]
                # k = 0: the seven dealt. k >= 1: a net seat's row shows the full seven with k to bottom
                # (pre-bottom: n_to_bottom k); a row already bottomed (7-k cards) is read post-bottom.
                if len(hand) == 7:
                    bottom = k
                elif len(hand) == 7 - k:
                    bottom = 0
                else:
                    bad += 1
                    continue
                if any(h is None for h in hand) or any(x is None for x in libn) \
                        or len(hand) + len(libn) > DECK_SLOTS:
                    bad += 1
                    continue
                c0 = c.cand_off[r]
                st, nn = fstart[c0], fnnz[c0]
                on_play = int(any(int(i) == onplay_idx and float(v) > 0.5
                                  for i, v in zip(fidx[st:st + nn], fval[st:st + nn])))
                out.append(dict(hand=hand, deck=sorted(hand + libn), k=k, bottom=bottom, on_play=on_play,
                                won=int(c.result[r] > 0), keep=int(c.chosen[r] == 1),
                                game=int(c.game[r]), seat=s, batch=batch))
    return out, len(rows), bad


def log_openers(cdir: Path, out_dir: Path, tag: str, catalog: Path, rollouts: bool = False) -> int:
    """Append one corpus's openers as its own per-set file (`<tag>.Forge.npz`) for the mulligan head.

    Called by rnad_loop each generation before a corpus is deleted -- free data. With `rollouts`, only
    the BASE games count: a replay repeats its base game's opener exactly. Tags must be dot-free (the
    loader splits file names on '.'). Returns the number of rows written.
    """
    only = None
    if rollouts and (cdir / "rollouts.tsv").exists():
        import csv
        with (cdir / "rollouts.tsv").open(newline="") as f:
            only = {int(r["game"]) for r in csv.DictReader(f, delimiter="\t") if r["role"] == "0"}
    recs, _, _ = extract(cdir, proper_names(catalog), 0, only_games=only)
    if recs:
        write(recs, out_dir, tag=tag)
    return len(recs)


def opponent_depth(recs) -> np.ndarray:
    """Each row's OPPONENT's final mulligan depth, or 255 when it was not recorded.

    *** A SIX THAT BEAT A FOUR IS NOT EVIDENCE THAT SIXES ARE GOOD. ***
    P(win | keep this hand at k) is confounded by how deep the OTHER seat had to dig, and once
    mulligan depth is FORCED for training that confounder stops averaging out -- forcing makes the
    opponent's depth vary a lot, by construction. So it has to be recorded and conditioned on.

    No new JVM field is needed: the corpus already carries `game` and `seat`, so the opponent's row
    is a join away. A seat's final depth is the k of its keep==1 row (its rows are one per mulligan
    decision, k = 0, 1, 2 ... and the last one is the keep).

    255 = unknown, and it is COMMON rather than rare: many games lack one seat's rows, because a mulligan the head decides returns early in ExternalController and never reaches
    waitForChoiceSafe, so no row is written for it. Consumers must mask 255, never impute it.
    """
    final: dict[tuple, int] = {}
    for r in recs:
        if r["keep"]:
            final[(r["game"], r["seat"])] = r["k"]
    out = np.full(len(recs), 255, dtype=np.uint8)
    for i, r in enumerate(recs):
        d = final.get((r["game"], 1 - int(r["seat"])))
        if d is not None:
            out[i] = min(int(d), 254)
    return out


def write(recs, out_dir: Path, tag="M19W", event="Forge"):
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = sorted({n for r in recs for n in r["deck"]})
    lid = {n: i for i, n in enumerate(pool)}
    deck_key = {}
    deck_rows = []
    for r in recs:
        key = tuple(r["deck"])
        if key not in deck_key:
            deck_key[key] = len(deck_rows)
            row = np.full(DECK_SLOTS, -1, dtype=np.int32)
            ids = [lid[n] for n in r["deck"]][:DECK_SLOTS]
            row[:len(ids)] = ids
            deck_rows.append(row)
    n = len(recs)
    np.savez_compressed(
        out_dir / f"{tag}.{event}.npz",
        hand=np.array([[lid[x] for x in r["hand"]] + [-1] * (7 - len(r["hand"])) for r in recs], dtype=np.int32),
        deck_cards=np.stack(deck_rows), deck_ref=np.array([deck_key[tuple(r["deck"])] for r in recs], dtype=np.int32),
        deck_size=np.array([int((d >= 0).sum()) for d in deck_rows], dtype=np.int16),
        on_play=np.array([r["on_play"] for r in recs], dtype=np.uint8),
        num_mulligans=np.array([r["k"] for r in recs], dtype=np.uint8),
        n_to_bottom=np.array([r.get("bottom", 0) for r in recs], dtype=np.uint8),
        won=np.array([r["won"] for r in recs], dtype=np.uint8),
        skill_bucket=np.full(n, np.nan, dtype=np.float32),
        # *** ONLY KEPT HANDS ARE VALID ROWS. *** v2 models P(win | KEEP this hand at k) -- 17lands
        # rows are the hand each player kept. A hand Forge threw back is labelled with the result of
        # the game that FOLLOWED the mulligan, not of keeping it, so 0-land hands would appear to
        # win often. load_corpus(valid_only=True) drops them; they stay for the agreement gates.
        valid=np.array([r["keep"] for r in recs], dtype=np.uint8),
        forge_keep=np.array([r["keep"] for r in recs], dtype=np.uint8),
        # The other seat's final depth (255 = not recorded). See opponent_depth().
        opp_mulligans=opponent_depth(recs),
        game=np.array([r["game"] for r in recs], dtype=np.int64),
        seat=np.array([r["seat"] for r in recs], dtype=np.uint8),
        batch=np.array([r["batch"] for r in recs], dtype=np.int16),
    )
    (out_dir / f"{tag}.{event}.pool.json").write_text(json.dumps({"cards": pool}), encoding="utf-8")
    return n, len(deck_rows), len(pool)



def kept_openers(cdir: Path, proper: dict[str, str], batch: int) -> tuple[list[dict], dict]:
    """Both seats' KEPT opening hands of every game of a corpus whose mulligans wrote no rows (a head or a rule decided
    them), with each game's result.

    *** READ AT THE GAME'S FIRST TURN-1 DECISION BY THE PLAYER WHOSE TURN IT IS. *** That player is on the play and has
    neither drawn nor played anything, so its hand zone is its kept hand; the other player has not drawn either, and the
    row's opp_hand column is that player's true hand, so it is the other kept hand. A game with no such row, a drawn
    game, or a hand not drawn from its seat's deck is skipped and counted. k = 7 - kept size; the hand is post-bottom.
    """
    import csv
    from collections import Counter
    from tools.cluster_archetypes import read_dck
    c = RnadCorpus(cdir)
    names = c.fmt["scalars"]
    iturn = names.index("is_my_turn")
    max_cards = int(c.fmt["max_cards"])
    local = card_names(cdir)
    zn, zs, zc = c._raw["zone_nnz"], c._raw["zone_slot"], c._raw["zone_card"]
    snnz, sidx, sval = c._raw["scalars_nnz"], c._raw["scalars_idx"], c._raw["scalars_val"]
    sstart = np.cumsum(snnz.astype(np.int64)) - snnz
    # the opponent's true hand per row (CorpusWriter "opp_hand"): not among the columns the reader loads
    onnz, ocard = (np.load(cdir / f"{n}.npy", mmap_mode="r") for n in ("opp_hand_nnz", "opp_hand"))
    ostart = np.cumsum(onnz.astype(np.int64)) - onnz
    with open(cdir / "games.tsv", encoding="utf-8") as fh:
        decks_of = {int(r["corpus_game"]): r["decks"].split(";") for r in csv.DictReader(fh, delimiter="\t")}
    dck_cache: dict[str, dict[str, int]] = {}

    def deck(path: str) -> dict[str, int]:
        if path not in dck_cache:
            dck_cache[path] = read_dck(Path(path))
        return dck_cache[path]

    def nm(i):
        n = local.get(int(i))
        return None if n is None else proper.get(n, proper.get(n.lower()))

    skip = Counter()
    out = []
    for b in c.game_blocks:
        g = int(c.game[b[0]])
        r1 = b[c.turn[b] == 1]
        r1 = r1[np.argsort(c.decision_index[r1], kind="stable")]
        row = None
        for x in r1:
            a, n = sstart[x], snnz[x]
            if any(int(i) == iturn and float(v) > 0.5 for i, v in zip(sidx[a:a + n], sval[a:a + n])):
                row = x
                break
        if row is None:
            skip["no turn-1 row"] += 1
            continue
        if c.result[row] == 0 or not np.isfinite(c.result[row]):
            skip["drawn or unfinished"] += 1
            continue
        if g not in decks_of or len(decks_of[g]) != 2:
            skip["no decks"] += 1
            continue
        s = int(c.seat[row])
        z0 = c.zone_start[row]
        mine = [nm(x) for sl, x in zip(zs[z0:z0 + zn[row]], zc[z0:z0 + zn[row]]) if int(sl) // max_cards == 0]
        theirs = [nm(x) for x in ocard[ostart[row]:ostart[row] + onnz[row]]]
        hands = {s: mine, 1 - s: theirs}
        decks = {q: deck(decks_of[g][q]) for q in (0, 1)}
        ok = True
        for q in (0, 1):
            h = hands[q]
            if any(x is None for x in h) or not 4 <= len(h) <= 7 \
                    or any(Counter(h)[x] > decks[q].get(x, 0) for x in set(h)):
                ok = False
        if not ok:
            skip["hand not from its seat's deck"] += 1
            continue
        won_s = int(c.result[row] > 0)
        for q in (0, 1):
            dl = sorted(x for x, k in decks[q].items() for _ in range(k))
            out.append(dict(hand=hands[q], deck=dl, k=7 - len(hands[q]), bottom=0, on_play=int(q == s),
                            won=won_s if q == s else 1 - won_s, keep=1, game=g, seat=q, batch=batch))
    return out, dict(skip)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True, help="one <TAG>.Forge.npz per corpus is written here")
    ap.add_argument("--tag-prefix", default="C", help="a corpus's tag is the prefix + its trailing digits (dot-free)")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    a = ap.parse_args()
    import re
    proper = proper_names(a.catalog)
    for bi, d in enumerate(a.corpora):
        tag = a.tag_prefix + (re.findall(r"\d+", d.name) or [str(bi)])[-1]
        if (a.out / f"{tag}.Forge.npz").exists():
            print(f"{d.name}: {tag} exists, kept", flush=True)        # resumable: one finished file per corpus
            continue
        recs, skip = kept_openers(d, proper, bi)
        n, nd, npool = write(recs, a.out, tag=tag)
        k = np.array([r["k"] for r in recs])
        print(f"{d.name} -> {tag}: {n} kept hands (7 {(k == 0).sum()}, 6 {(k == 1).sum()}, 5 {(k == 2).sum()}, "
              f"4 {(k == 3).sum()}), {nd} decks, {npool} cards, win {np.mean([r['won'] for r in recs]):.4f}, "
              f"skipped {skip}", flush=True)


if __name__ == "__main__":
    main()
