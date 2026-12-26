"""How does one calibration rung (Forge's heuristic AI, random play) score against another on the calibration deals, paired and mirrored?

Builds on: tools/rnad_loop.selfplay (one batch on the shared JVM, with `stockseats`), its winners/pair_score
(rnad_loop.evaluate's paired scoring), mtg_az.selfplay_server.SelfPlayServer, tools/pilot_config (the recorded jvm
flags every eval launches with) and the deals tools/calibration_deals drew (deals.tsv).

The Forge-engine rungs of the calibration (docs/design_calibration_2026-12-09.md). A rung is one of:
  forge      Forge's heuristic AI, Forge's own controller (the forgeai seat)
  random     uniform random play (RandomController; a stock seat)
--player is scored against --opponent. Each deal is played twice: leg a the player on seat 0 (the deck on the play) and
the opponent on seat 1, leg b the seats swapped, same deal. The deck list holds
exactly the deals, in order, as `pair` lines, so game i of both legs is deal i. No seat is the net's, so no weights are
loaded (SelfPlay loads a net only for a batch with a net seat); the pilot config supplies only the launch flags.

The bridge is run from --classes (default forge-bridge/out_calib, built with AZ_BUILD_OUT) so a live run's out/ is never
touched. Writes <out>/<name>/decklist.txt and result.json; the legs' logs and corpora are rnad_loop's (logs/<tag>_a.log).

    .venv/Scripts/python.exe -m tools.calibration_forge --deals data/az/calibration/deals/deals.tsv --name cal_forge_rand
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import pilot_config, rnad_loop   # noqa: E402


RUNGS = ("forge", "random")


def seat_spec(seats: tuple[str, str]) -> tuple[int | None, str]:
    """(the forgeai seat or None, the stockseats spec) for the rungs on seats 0 and 1."""
    forge = [i for i, r in enumerate(seats) if r == "forge"]
    stock = ",".join("%d:%s" % (i, r) for i, r in enumerate(seats) if r != "forge")
    return (forge[0] if forge else None), stock


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deals", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--player", default="forge", choices=RUNGS)
    ap.add_argument("--opponent", default="random", choices=RUNGS)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "az" / "calibration" / "forge")
    ap.add_argument("--pilot-config", type=Path, default=pilot_config.PRODUCTION)
    ap.add_argument("--classes", type=Path, default=ROOT / "forge-bridge" / "out_calib")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--xmx", default="12g")
    a = ap.parse_args()

    os.environ["AZ_BRIDGE_OUT"] = str(a.classes.resolve())
    from mtg_az.selfplay_server import SelfPlayServer   # noqa: E402  (after AZ_BRIDGE_OUT: it resolves the classes)
    cfg = pilot_config.read(a.pilot_config)
    paths = cfg["paths"]
    jvm_flags = pilot_config.with_recorded_paths(paths, "")

    deals = list(csv.DictReader(a.deals.open(encoding="utf-8"), delimiter="\t"))
    work = a.out / a.name
    work.mkdir(parents=True, exist_ok=True)
    decks, index = [], {}
    for d in deals:
        for k in ("on_play", "on_draw"):
            if d[k] not in index:
                index[d[k]] = len(decks)
                decks.append(d[k])
    dl = work / "decklist.txt"
    dl.write_text("# calibration deals from %s: %d deals, in order (pair i j = deal, i on the play)\n" % (a.deals, len(deals))
                  + "".join(p + "\n" for p in decks)
                  + "".join("pair %d %d\n" % (index[d["on_play"]], index[d["on_draw"]]) for d in deals),
                  encoding="utf-8")
    if a.player == a.opponent:
        raise SystemExit("--player and --opponent are the same rung")
    print("resolved: deals=%s (%d) name=%s player=%s opponent=%s classes=%s weights=none seed=%d threads=%d jvm_flags=%s "
          "decklist=%s" % (a.deals, len(deals), a.name, a.player, a.opponent, a.classes.resolve(), a.seed, a.threads,
                           jvm_flags, dl), flush=True)

    tag = a.name
    server = SelfPlayServer(ROOT, "%s_serve" % tag, ROOT / "data" / "az" / ("serve_%s" % tag), dl, a.threads, a.xmx,
                            jvm_flags)
    server.start()
    try:
        # leg a: the player on seat 0, the opponent on seat 1; leg b: the seats swapped (rnad_loop.evaluate's
        # convention: the player scored sits on seat 0 in leg a and seat 1 in leg b, so pair_score reads it directly)
        for leg, seats in (("_a", (a.player, a.opponent)), ("_b", (a.opponent, a.player))):
            forge_seat, stock = seat_spec(seats)
            rnad_loop.selfplay(server, tag + leg, len(deals), a.seed, forge_seat, None, temp=0.0, stockseats=stock)
    finally:
        server.stop()
    wa, wb = rnad_loop.winners(tag + "_a"), rnad_loop.winners(tag + "_b")
    both = sorted(set(wa) & set(wb))
    ps = [rnad_loop.pair_score(wa[g], wb[g]) for g in both]
    games_won = sum(1 for g in both if wa[g] == 0) + sum(1 for g in both if wb[g] == 1)
    res = {"player": a.player, "opponent": a.opponent, "pairs": len(both), "paired_score": sum(ps) / len(ps) if ps else 0.0,
           "player_wins_both": sum(1 for p in ps if p == 1.0), "opponent_wins_both": sum(1 for p in ps if p == -1.0),
           "player_game_share": games_won / (2 * len(both)) if both else 0.0,
           "turns_mean": (lambda t: sum(t) / len(t) if t else 0.0)(rnad_loop.game_turns(tag + "_a")
                                                                    + rnad_loop.game_turns(tag + "_b")),
           "deals": str(a.deals), "seed": a.seed, "classes": str(a.classes.resolve())}
    (work / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
