"""Is the run actually getting STRONGER? Play generation against generation, head to head.

*** NOTHING IN THE TRAINING JOURNAL ANSWERS THIS. *** Value loss falling means the critic fits its
own target -- a critic can fit a bad policy's returns perfectly. Entropy falling means the policy
sharpened; a confidently wrong policy has low entropy. |adv| falling means the policy is near the
v-trace fixed point FOR THE CURRENT ANCHOR. All three are convergence, not strength. A net can beat its seed on
train AND held-out agreement and still lose to it head to head, and a retrain's metrics can look
fine while it loses badly to its own seed.

*** AND A FIXED OPPONENT CANNOT DETECT A CYCLE. *** In a zero-sum game self-play can rotate:
generation 12 beats generation 7, generation 7 beats generation 2, and generation 2 beats
generation 12. Every local comparison improves while nothing improves absolutely. Scores against
Forge are blind to this because Forge never moves. A LADDER of generation-vs-generation matches is
what shows it -- which is why the default runs both a chain and the long-range pairs that would
close a cycle.

THE SCORING IS THE PAIRED MIRRORED DESIGN, unchanged from evaluation against Forge, because the
question has the same shape: each deal is played twice with the pilots swapped on the same shuffle,
and the pair scores +1 (A wins both) / 0 (split) / -1 (B wins both). Most deals are decided by
the deal rather than the pilot, so a raw win rate sits near 50% however large the skill gap is. A
split is an OBSERVATION -- it says skill did not overcome the deal -- not a discarded row.

    tools\\arena.py --run m19_rnad --ladder 0,4,8,12,16,19 --games 360
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.pair_score import game_decks, pair_score, winners_in as winners   # noqa: E402
from mtg_az.selfplay_server import SelfPlayServer      # noqa: E402


def formats(corpus: Path) -> dict[int, str]:
    """game INDEX -> the format directory of its decks (std_frf_2015, ...), from the corpus's games.tsv; empty when
    the decks are not filed by format. A multi-format deck list mixes formats, and they are read separately."""
    out = {}
    for gi, decks in game_decks(corpus / "games.tsv").items():
        fm = re.search(r"/(std_[a-z0-9]+_\d+)/", decks.replace("\\", "/"))
        if fm:
            out[gi] = fm.group(1)
    return out


def score_of(ps: list[float]) -> dict:
    """The trinomial paired score of a list of pair scores, with its standard error."""
    n = len(ps)
    score = sum(ps) / n if n else 0.0
    var = (sum(p * p for p in ps) / n - score * score) if n else 0.0
    se = math.sqrt(max(var, 0.0) / n) if n else 0.0
    return {"pairs": n, "score": round(score, 4), "se": round(se, 4)}


GRAFTS = ("forgespells", "forgecombat")          # Forge's AI answers this half of the seat's decisions
PARTS = ("ownvalue", "searches", "crackback", "throwprune", "fizzle")     # Ablation.Part, read by the JVM


def ablation(name: str, seat: int) -> dict:
    """The batch arguments that take one part of the pilot from `seat` alone."""
    if not name:
        return {}
    if name in GRAFTS:
        return {name: seat}
    return {"extra_spec": {"ablate": name, "ablateseat": seat}}


def match(server, a: Path, b: Path, games: int, seed: int, tag: str,
          temp: float = 0.0, stack: dict | None = None, ablate: str = "") -> dict:
    """One paired mirrored match. Returns the trinomial score for A against B, and per format when the decks span
    several."""
    corpora = []
    fmt = {}
    readout = []
    try:
        for leg, (s0, s1) in enumerate(((a, b), (b, a))):
            c = ROOT / "data" / "az" / ("c_arena_%s_%d" % (tag, leg))
            shutil.rmtree(c, ignore_errors=True)
            corpora.append(c)
            _, text = server.batch(games, seed=seed, corpus=c, weights=s0, weights_b=None if s1 == s0 else s1,
                                   temp=temp, **(stack or {}), **ablation(ablate, leg))
            if ablate:
                # A switch that never reached the JVM would score as "the part is worth nothing".
                want = {"forgespells": "SPELL GRAFT:", "forgecombat": "COMBAT GRAFT:"}.get(ablate, "ABLATION: seat %d " % leg)
                if want not in text:
                    raise SystemExit("leg %d: the server never printed %r, so %s was not switched off" % (leg, want, ablate))
                readout += re.findall(r"ABLATION READOUT: *(.*)", text)
            fmt.update(formats(c))
            if leg == 0:
                wa = winners(text)
            else:
                wb = winners(text)
    finally:
        for c in corpora:
            shutil.rmtree(c, ignore_errors=True)

    # leg 0: A on seat 0. leg 1: A on seat 1. Same game indices, so the same pairings and shuffles.
    both = sorted(set(wa) & set(wb))
    n = len(both)
    ps = [pair_score(wa[g], wb[g]) for g in both]
    plus = sum(1 for p in ps if p == 1.0)                         # A won from either chair
    minus = sum(1 for p in ps if p == -1.0)                       # B did
    split = n - plus - minus                                      # includes every deal with a drawn leg
    score = sum(ps) / n if n else 0.0
    # Trinomial standard error: the split rate is what bounds the effect size, so it belongs in the
    # interval rather than being dropped. z is reported because a raw score invites over-reading.
    var = (sum(p * p for p in ps) / n - score * score) if n else 0.0
    se = math.sqrt(max(var, 0.0) / n) if n else 0.0
    by_format = {}
    if len(set(fmt.values())) > 1:
        for f in sorted(set(fmt.values())):
            by_format[f] = score_of([pair_score(wa[g], wb[g]) for g in both if fmt.get(g) == f])
    return {"a": a.name, "b": b.name, "pairs": n, "a_wins_both": plus, "split": split,
            "b_wins_both": minus, "unpaired": (len(wa) - n) + (len(wb) - n),
            "score": round(score, 4), "se": round(se, 4),
            "z": round(score / se, 2) if se > 0 else 0.0, "by_format": by_format,
            **({"ablate": ablate, "readout": readout} if ablate else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="m19_rnad")
    ap.add_argument("--nets", nargs="+", default=None,
                    help="explicit checkpoints as run:gen, e.g. --nets m19_rnad:7 m19_rnad_a2:4. "
                         "CROSS-RUN comparison is the point: two runs matched on ANCHOR UPDATES "
                         "rather than generations are the A/B for the anchor period, and the only "
                         "way to ask whether a shorter reference cycle earns its keep on less "
                         "data. Overrides --ladder")
    ap.add_argument("--ladder", default="0,4,8,12,16,19",
                    help="generations to compare, oldest first")
    ap.add_argument("--games", type=int, default=360,
                    help="games PER LEG; a multiple of 90 keeps every M19 pairing equal")
    ap.add_argument("--refs", nargs="+", default=None,
                    help="reference nets, as run:gen. Every --nets entry plays every ref, plus the "
                         "refs against each other as a CONTROL. That control is what makes the rest "
                         "readable: it fixes the scale, and measuring each probe against two refs "
                         "gives two independent placements whose agreement tests transitivity -- a "
                         "cycling set of policies cannot place consistently")
    ap.add_argument("--chain-only", action="store_true",
                    help="adjacent pairs only. The default also plays the long-range pairs, which "
                         "are the ones that reveal a cycle: a chain alone cannot distinguish "
                         "monotone improvement from rotation")
    ap.add_argument("--decks", default=None, help="deck list; defaults to the run's own")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--xmx", default="4g")
    ap.add_argument("--temp", type=float, default=0.0,
                    help="0 is argmax. A ladder asks which policy is STRONGER, and sampling blurs "
                         "both sides with their own exploration")
    ap.add_argument("--seed", type=int, default=90210)
    # *** THE AGENT, NOT THE BARE NET. *** A run's evaluations play the net under its solvers and heads; a match
    # without them compares a different agent. These mirror rnad_loop's evaluation settings.
    ap.add_argument("--solver-value", type=Path, default=None, help="value net the combat solver ranks with")
    ap.add_argument("--mull-head", type=Path, default=None, help="mulligan head for both seats")
    ap.add_argument("--solver-discard", action="store_true", help="hand solver makes discards for both seats")
    ap.add_argument("--jvm-flags", default="", help="extra -D flags for the server JVM (the run's own)")
    ap.add_argument("--ablate", nargs="+", default=None, choices=GRAFTS + PARTS,
                    help="ONE net (--nets or --ladder) against itself, A without the named part and B with it, one match "
                         "per name: what the part is worth against a player that has it. The parts of Ablation.java need "
                         "a bridge build that has them (AZ_BRIDGE_OUT)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ck = ROOT / "checkpoints" / args.run
    if args.nets:
        keys, nets = [], {}
        for spec in args.nets:
            run, _, g = spec.rpartition(":")
            if not run:
                raise SystemExit("--nets wants run:gen, got %r" % spec)
            f = ROOT / "checkpoints" / run / ("gen%03d.bin" % int(g))
            if not f.exists():
                raise SystemExit("no exported net at %s" % f)
            keys.append(spec)
            nets[spec] = f
        gens = keys
    else:
        gens = [int(g) for g in args.ladder.split(",")]
        nets = {}
        for g in gens:
            f = ck / ("gen%03d.bin" % g)
            if not f.exists():
                raise SystemExit("no exported net for generation %d at %s" % (g, f))
            nets[g] = f

    if args.refs:
        for spec in args.refs:
            run, _, g = spec.rpartition(":")
            f = ROOT / "checkpoints" / run / ("gen%03d.bin" % int(g))
            if not f.exists():
                raise SystemExit("no exported net at %s" % f)
            nets[spec] = f
        # (ref, probe) so the PROBE is A and a positive score means the probe is stronger.
        pairs = list(itertools.combinations(args.refs, 2))
        pairs += [(r, p) for p in gens for r in args.refs]
    elif args.chain_only:
        pairs = [(gens[i], gens[i + 1]) for i in range(len(gens) - 1)]
    else:
        pairs = list(itertools.combinations(gens, 2))
    if args.ablate:
        if len(gens) != 1 or args.refs:
            raise SystemExit("--ablate wants exactly one net and no --refs")
        pairs = [(gens[0], gens[0])] * len(args.ablate)

    # The deck list must be the SAME for both sides -- a cross-run match on different decks is not
    # a comparison of policies. Both runs here were built from the same M19 list, so either serves.
    deck_list = Path(args.decks) if args.decks else ROOT / "data" / "az" / ("decklist_%s.txt" % args.run)
    if not deck_list.exists():
        raise SystemExit("no deck list at %s" % deck_list)

    server = SelfPlayServer(ROOT, "arena_%s" % args.run,
                            ROOT / "data" / "az" / ("serve_arena_%s" % args.run),
                            deck_list, args.threads, args.xmx, args.jvm_flags)
    server.start()
    stack = {}
    if args.solver_value:
        # The combat solver for both seats must be asked for explicitly: a loop's evaluations inherit it from the
        # training batches that ran first on the same server, a fresh arena server never sets it.
        stack.update(solvervalue=args.solver_value, solvercombat=2)
    if args.mull_head:
        stack.update(mullhead=args.mull_head, mullheadseat=2)
    if args.solver_discard:
        stack["solverdiscard"] = 2
    results = []
    try:
        for i, (lo, hi) in enumerate(pairs):
            # HIGHER generation is A, so a positive score means "the later net is stronger" and the
            # sign never has to be reasoned about at the reading end.
            tag = ("%s_%s_%s" % (args.run, hi, lo)).replace(":", "-")
            part = args.ablate[i] if args.ablate else ""
            # every part is priced on the SAME deals; a ladder's pairs each get their own
            r = match(server, nets[hi], nets[lo], args.games, args.seed if part else args.seed + 7919 * i,
                      tag + ("_" + part if part else ""), temp=args.temp, stack=stack, ablate=part)
            r["newer"], r["older"] = hi, lo
            results.append(r)
            print(json.dumps(r), flush=True)
    finally:
        server.stop()

    out = Path(args.out) if args.out else ck / "arena.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in results))

    print("\n=== %s: newer vs older, paired score (+1 newer wins both, -1 older does) ===" % args.run)
    print("%-14s %-14s %7s %7s %7s %8s %7s %6s"
          % ("A", "B", "wins", "split", "loses", "score", "se", "z"))
    for r in results:
        print("%-14s %-14s %7d %7d %7d %8.3f %7.3f %6.2f"
              % (r["newer"], r["older"], r["a_wins_both"], r["split"], r["b_wins_both"],
                 r["score"], r["se"], r["z"]))
        for f, v in r.get("by_format", {}).items():
            print("    %-24s %5d pairs %8.3f %7.3f" % (f, v["pairs"], v["score"], v["se"]))
    # ONLY WITHIN ONE RUN. "A later generation lost to an earlier one" is evidence of cycling only
    # when both come from the same training trajectory. Across runs there is no "later": the last
    # comparison fired this banner on an anchor-2 net losing to an anchor-5 net, which says nothing
    # about rotation and everything about two different runs.
    def _same_run(r):
        return not (isinstance(r["newer"], str) and isinstance(r["older"], str)
                    and r["newer"].rpartition(":")[0] != r["older"].rpartition(":")[0])
    neg = [r for r in results if r["score"] < 0 and abs(r["z"]) > 2 and _same_run(r)]
    if neg:
        print("\nA LATER GENERATION LOST TO AN EARLIER ONE, significantly:")
        for r in neg:
            print("  %s lost to %s at %.3f (z %.2f)"
                  % (r["newer"], r["older"], r["score"], r["z"]))
        print("Monotone improvement is falsified. If the adjacent pairs are positive while a "
              "long-range pair is negative, the policy is CYCLING rather than improving.")


if __name__ == "__main__":
    main()
