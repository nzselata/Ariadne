"""Score a screened round robin against the never-mulligan baseline.

    .venv\\Scripts\\python.exe -m tools.rr_merge_screened \\
        --screened data/replays/rr_v7_screen --baseline data/replays/rr_v4

`collect_forge_rr --screen-mulligans` plays only the games where the mulligan head actually
mulligans and abandons the rest. A skipped game is not missing data: the head KEPT its opening
seven, so that game is a deterministic rerun of the baseline -- same decks, same game_seed, same
first decision -- and its outcome is the baseline's outcome. This merges the two into a full
90-pair score, and reports the only comparison that carries information: on the pairs the head
actually touched, did the outcome change?

TWO PROPERTIES THIS RELIES ON, BOTH CHECKED HERE RATHER THAN ASSUMED:
  * determinism -- a kept deal really does reproduce the baseline. Any game present in BOTH runs
    where the head did not intervene must have the same winner; disagreements are reported as
    DETERMINISM VIOLATIONS and invalidate the import.
  * pair integrity -- the trinomial score needs both halves of a deal at the same seed. A pair
    missing a half, or whose halves ran at different seeds (a retry silently bumps the seed), is
    excluded and counted, never quietly scored as a split.

Read the result as the paired design demands: +1 agent wins both,
0 split, -1 Forge wins both, mean over ALL pairs. Do NOT compare the headline against the
baseline's headline without restricting to shared deals -- the untouched pairs are identical by
construction, so an unrestricted comparison mostly measures which deals happened to be drawn.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def scan(replay_dir: str) -> tuple[dict, dict]:
    """-> (games keyed by (deal, agent_seat), agent-mulligan flag per that key)."""
    games, mulled = {}, {}
    for f in glob.glob(str(Path(replay_dir) / "*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception:
            continue
        if r.get("winner") is None:
            continue                      # screened-out or interrupted; carries no outcome
        seat = int(r.get("agent_seat", 0))
        deal = (str(r.get("on_play_deck")), str(r.get("on_draw_deck")), r.get("game_seed"))
        games[(deal, seat)] = int(r["winner"])
        seen = False
        m = False
        for st in r.get("steps", []):
            mv = st.get("move") or {}
            if mv.get("decision_type") != "mulligan" or int(st.get("player_index", -1)) != seat:
                continue
            if seen:
                continue
            seen, m = True, mv.get("move_id") == 0
        mulled[(deal, seat)] = m
    return games, mulled


def classify(pair: dict) -> int:
    """+1 agent won both halves, -1 Forge won both, 0 split."""
    agent_on_play = pair[0] == 0        # agent held seat 0, the on-play deck
    agent_on_draw = pair[1] == 1
    if agent_on_play and agent_on_draw:
        return 1
    if not agent_on_play and not agent_on_draw:
        return -1
    return 0


def score(labels) -> tuple[int, int, int, int, float, float | None]:
    t = collections.Counter(labels)
    n = len(list(labels)) if not isinstance(labels, list) else len(labels)
    n = t[1] + t[0] + t[-1]
    if n == 0:
        return 0, 0, 0, 0, float("nan"), None
    s = (t[1] - t[-1]) / n
    dec = t[1] + t[-1]
    if dec == 0:
        return n, t[1], t[0], t[-1], s, None
    se = math.sqrt(2 * (dec / (2 * n)) / n)
    p = math.erfc(abs(s / se) / math.sqrt(2)) if se else None
    return n, t[1], t[0], t[-1], s, p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screened", default="data/replays/rr_v7_screen")
    ap.add_argument("--baseline", default="data/replays/rr_v4")
    args = ap.parse_args()

    sg, sm = scan(args.screened)
    bg, bm = scan(args.baseline)

    # Determinism check on the overlap where the head did NOT intervene.
    both = [k for k in sg if k in bg and not sm.get(k)]
    bad = [k for k in both if sg[k] != bg[k]]
    print(f"determinism check: {len(both)} games played in both runs with no intervention")
    if bad:
        print(f"  ** {len(bad)} DETERMINISM VIOLATIONS -- imported outcomes are NOT trustworthy:")
        for k in bad[:5]:
            print(f"     {k}: screened winner {sg[k]}, baseline winner {bg[k]}")
    else:
        print("  all agree -- importing baseline outcomes for screened-out games is sound")

    deals = {d for (d, _s) in sg} | {d for (d, _s) in bg}
    merged, touched, incomplete = {}, set(), 0
    for d in deals:
        half = {}
        for seat in (0, 1):
            k = (d, seat)
            if k in sg:
                half[seat] = sg[k]
                if sm.get(k):
                    touched.add(d)
            elif k in bg:
                half[seat] = bg[k]        # head kept -> deterministic rerun of the baseline
        if len(half) != 2:
            incomplete += 1
            continue
        merged[d] = half

    base = {d: {s: bg[(d, s)] for s in (0, 1) if (d, s) in bg} for d in merged}
    base = {d: h for d, h in base.items() if len(h) == 2}

    print(f"\npairs: {len(merged)} complete, {incomplete} incomplete (excluded, not scored as splits)")
    print(f"pairs the head actually touched: {len(touched)}")

    n, a, s, f, sc, p = score([classify(h) for h in merged.values()])
    ps = f"p={p:.3f}" if p is not None else "p=n/a"
    print(f"\nMERGED (screened + imported)  pairs {n}  score {sc:+.3f} {ps}"
          f"  [agent {a} / split {s} / forge {f}]")
    n, a, s, f, sc, p = score([classify(h) for h in base.values()])
    ps = f"p={p:.3f}" if p is not None else "p=n/a"
    print(f"BASELINE on the same deals    pairs {n}  score {sc:+.3f} {ps}"
          f"  [agent {a} / split {s} / forge {f}]")

    tou = sorted(d for d in touched if d in merged and d in base)
    print(f"\n--- the informative subset: {len(tou)} touched pairs ---")
    if not tou:
        print("  none yet; nothing here is evidence about the mulligan head")
        return 0
    n, a, s, f, sc, p = score([classify(merged[d]) for d in tou])
    print(f"  with head    score {sc:+.3f}  [agent {a} / split {s} / forge {f}]")
    n, a, s, f, scb, p = score([classify(base[d]) for d in tou])
    print(f"  baseline     score {scb:+.3f}  [agent {a} / split {s} / forge {f}]")
    print(f"  difference   {sc - scb:+.3f} over {len(tou)} pairs")

    tab = collections.Counter((classify(base[d]), classify(merged[d])) for d in tou)
    print(f"\n  {'base \\\\ head':>12}{'-1':>5}{'0':>5}{'+1':>5}")
    for b in (1, 0, -1):
        print(f"  {b:>12}" + "".join(f"{tab[(b, h)]:>5}" for h in (-1, 0, 1)))
    better = sum(v for (b, h), v in tab.items() if h > b)
    worse = sum(v for (b, h), v in tab.items() if h < b)
    print(f"\n  head better on {better}, worse on {worse}, unchanged on "
          f"{len(tou) - better - worse} of {len(tou)} touched pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
