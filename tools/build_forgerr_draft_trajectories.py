"""What win rate did each M11-M15 draft's deck actually achieve, and which picks earned it?

Joins the forgerr_multiset draft PICKS to the game OUTCOMES and emits the trajectory format
train_draft_rl consumes: {"set_code", "picks": [{pool_before, pack, chosen}], "winrate"}.

*** WHY THIS CORPUS AND NOT JUST 17LANDS. ***
17lands covers modern sets only. M11-M15 is pre-FIRE design -- slower, fewer free spells, far less
pushed rare density -- so a drafter tuned on BLB/LTR/OTJ is not tuned for the format the agent
actually plays. The 17lands corpus is also the only one with card-strength labels, covering only
a small fraction of M11-M15 cards, which is why leverage here has to come from the POSITIONAL curve
(draft_net.positional_leverage) rather than per-pick strength spread.

*** THE JOIN. ***
Picks carry (set_code, pod, seat); replays carry training_job_id="<SET>:pod<N>", deck_names like
["seat0","seat6"], and winner in {0,1} indexing deck_names. So a deck's key is
(set_code, pod, "seat<k>") on both sides. Validated over the whole corpus: no replay
unusable, and the 560 deck-slots (5 sets x 14 pods x 8 seats) match the 560 pick rows exactly.

*** WHAT THE LABEL IS AND IS NOT. ***
`winrate` is the DECK's, shared by all ~45 of its picks -- a draft-level outcome, not a pick-level
one. AWR's advantage would therefore credit the pick that won the deck and the 44 that came along
identically. That is what the leverage curve is for at training time; this tool does not bake it
in, so the same file can be read with or without leverage and the two compared.

Bot picks are USABLE here: all 8 seats verified chosen-in-pack on every pick, so the
bot-draft off-by-one-cycle bug does not touch this corpus and the
drafter gets 560 drafts rather than seat 0's 70.

    python -m tools.build_forgerr_draft_trajectories --out data/deckbuild/forgerr_draft_awr.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def deck_winrates(replay_dirs: list[Path]) -> dict[tuple[str, int, str], tuple[int, int]]:
    """(set_code, pod, deck_label) -> (wins, games), read from replay headers."""
    rec: dict[tuple[str, int, str], list[int]] = collections.defaultdict(lambda: [0, 0])
    bad = 0
    for d in replay_dirs:
        for p in sorted(d.glob("*.json")):
            try:
                with p.open(encoding="utf-8") as fh:
                    r = json.load(fh)
            except Exception:
                bad += 1
                continue
            job = r.get("training_job_id") or ""
            names = r.get("deck_names") or []
            w = r.get("winner")
            # Refuse to guess: a malformed row is skipped and COUNTED, never defaulted to seat 0.
            # That defaulting is exactly what produced combat-rows-filed-under-seat-0.
            if ":pod" not in job or len(names) != 2 or w not in (0, 1):
                bad += 1
                continue
            sc, pod = job.split(":pod", 1)
            try:
                pod_i = int(pod)
            except ValueError:
                bad += 1
                continue
            for i, nm in enumerate(names):
                key = (sc.upper(), pod_i, str(nm))
                rec[key][1] += 1
                if i == w:
                    rec[key][0] += 1
    if bad:
        print(f"  skipped {bad} unusable replay(s)", flush=True)
    return {k: (v[0], v[1]) for k, v in rec.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks-dir", type=Path,
                    default=ROOT / "data/deckbuild/forgerr_multiset")
    ap.add_argument("--replay-root", type=Path,
                    default=ROOT / "data/deckbuild/forgerr_multiset/replays")
    ap.add_argument("--sets", nargs="*", default=["m11", "m12", "m13", "m14", "m15"])
    ap.add_argument("--min-games", type=int, default=20,
                    help="drop decks with fewer games than this -- a win rate off a handful of "
                         "games is noise, and AWR would weight it as if it were signal")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--decks-out", type=Path, default=None,
                    help="Also emit the (pool, deck, winrate) rows the DECKBUILDER trains on. "
                         "Those files already carry winrate/wins/games -- no join needed -- but "
                         "they share the picks corpus's duplicated pod ids, so they need the same "
                         "ambiguity guard or 88 rows carry another draft's win rate.")
    args = ap.parse_args()

    dirs = [args.replay_root / s for s in args.sets if (args.replay_root / s).is_dir()]
    print(f"reading outcomes from {len(dirs)} replay dir(s)...", flush=True)
    wr = deck_winrates(dirs)
    print(f"  {len(wr)} deck-slots with outcomes", flush=True)

    # *** THE POD ID IS NOT UNIQUE, AND THE COLLISION IS SILENT. ***
    # Some keys carry several pick rows that are DIFFERENT drafts (verified: no identical
    # duplicates -- distinct pack/chosen sequences under one (set, pod, seat)). A whole pod was
    # collected more than once and reused the id. Nothing in the replay lets us say which draft a
    # given deck's record belongs to, so the outcome is UNATTRIBUTABLE and the rows are dropped
    # rather than labelled with a coin flip -- the alternative is part of the corpus carrying another
    # draft's win rate.
    seen_keys: dict[tuple, int] = collections.Counter()
    for s in args.sets:
        for p in sorted(args.picks_dir.glob(f"{s}_picks.shard*.jsonl")):
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                seen_keys[(str(r["set_code"]).upper(), int(r["pod"]),
                           f"seat{int(r['seat'])}")] += 1
    ambiguous = {k for k, v in seen_keys.items() if v > 1}
    if ambiguous:
        print(f"  {len(ambiguous)} deck-slot(s) have MULTIPLE distinct drafts under one pod id -- "
              f"outcome unattributable, dropping them", flush=True)

    n_out = n_missing = n_thin = n_ambig = 0
    per_set: dict[str, int] = collections.Counter()
    with args.out.open("w", encoding="utf-8") as out:
        for s in args.sets:
            for p in sorted(args.picks_dir.glob(f"{s}_picks.shard*.jsonl")):
                for line in p.open(encoding="utf-8"):
                    r = json.loads(line)
                    key = (str(r["set_code"]).upper(), int(r["pod"]), f"seat{int(r['seat'])}")
                    if key in ambiguous:
                        n_ambig += 1
                        continue
                    got = wr.get(key)
                    if got is None:
                        n_missing += 1
                        continue
                    wins, games = got
                    if games < args.min_games:
                        n_thin += 1
                        continue
                    out.write(json.dumps({
                        "set_code": r["set_code"],
                        "picks": r["picks"],
                        "winrate": wins / games,
                        # Kept so a consumer can weight by confidence or re-derive the label; AWR
                        # standardises advantages per batch and would otherwise treat a 20-game and
                        # a 70-game win rate as equally certain.
                        "games": games,
                        "pod": r["pod"],
                        "seat": r["seat"],
                    }) + "\n")
                    n_out += 1
                    per_set[r["set_code"]] += 1

    if args.decks_out:
        # Same guard, computed from the DECKS files themselves rather than assuming the picks
        # corpus's ambiguous set carries over -- they are separate collections, and a pod id
        # duplicated in one is not automatically duplicated in the other.
        dk_keys: dict[tuple, int] = collections.Counter()
        for sset in args.sets:
            for dp in sorted(args.picks_dir.glob(f"{sset}_decks.shard*.jsonl")):
                for line in dp.open(encoding="utf-8"):
                    r = json.loads(line)
                    dk_keys[(str(r["set_code"]).upper(), int(r["pod"]), int(r["seat"]))] += 1
        dk_ambig = {k for k, v in dk_keys.items() if v > 1}
        n_dk = n_dk_drop = 0
        with args.decks_out.open("w", encoding="utf-8") as out:
            for sset in args.sets:
                for dp in sorted(args.picks_dir.glob(f"{sset}_decks.shard*.jsonl")):
                    for line in dp.open(encoding="utf-8"):
                        r = json.loads(line)
                        k = (str(r["set_code"]).upper(), int(r["pod"]), int(r["seat"]))
                        if (k in dk_ambig or r.get("winrate") is None
                                or int(r.get("games") or 0) < args.min_games):
                            n_dk_drop += 1
                            continue
                        out.write(json.dumps(r) + chr(10))
                        n_dk += 1
        print(f"wrote {n_dk} deckbuild rows -> {args.decks_out} "
              f"({len(dk_ambig)} ambiguous key(s), {n_dk_drop} dropped)")

    print(f"\nwrote {n_out} trajectories -> {args.out}")
    print("  by set: " + ", ".join(f"{k}={v}" for k, v in sorted(per_set.items())))
    if n_missing:
        print(f"  {n_missing} pick row(s) had NO matching outcome (not written)")
    if n_thin:
        print(f"  {n_thin} deck(s) dropped for <{args.min_games} games")
    if n_ambig:
        print(f"  {n_ambig} row(s) dropped: pod id shared by multiple distinct drafts")
    return 0 if n_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
