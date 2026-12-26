"""The R-NaD generation loop: self-play, train, export, repeat -- with anchors and evaluation.

One generation is:

    1. SELF-PLAY. N games over a ROUND ROBIN of decks, net vs net, both seats the CURRENT exported
       weights. Ten M19 welcome decks give 90 ORDERED pairings -- every deck meets every opponent
       once on the play and once on the draw -- and one JVM plays all of them, because ninety
       launches would pay Forge's card-database load ninety times. Never Forge AI:
       a heuristic seat has no behaviour distribution, so `mu` for its decisions does not exist
       and pi/mu is undefined rather than merely off-policy (plan item M1).
    2. TRAIN. One R-NaD pass over that corpus (tools/train_rnad.py).
    3. EXPORT. The trained net back to the flat binary the Java actor loads.

THE FIRST `--warmup-iters` GENERATIONS FIT THE CRITIC ONLY. R-NaD's policy update is driven by a
v-trace target that is meaningless while V is arbitrary, so the actor is held still until the value
head has seen something. The sibling does the same.

THE ANCHOR MOVES EVERY `--anchor-every` GENERATIONS, and the reference is a ramped interpolation
between the TWO previous anchors rather than a hard swap -- a swap makes log(pi/pi_reg) snap to
zero at each boundary and grow until the next, so the regularised return sawtooths and a value head
fitted on earlier batches over-predicts.

EVALUATION IS A PAIRED, MIRRORED DESIGN AND ITS HEADLINE IS NOT A WIN RATE. Each deal is played
twice with the pilots swapped on the same shuffle, and the pair is scored +1 (net wins both) / 0
(split) / -1 (Forge wins both). Most deals are decided by the deal rather than the pilot, and in
those the agent banks exactly one win and one loss, so a raw win rate sits at ~50% however strong
the policy is. A split is an observation, not a discarded row.

WEIGHTS GO TO THE DEFAULT PATH, not a per-generation one passed on the command line. The repo lives
under "Magic AI" and the launcher splits ExtraFlags on whitespace, so a `-Daz.weights=<path with a
space>` reaches Java as two arguments and it tries to load a CLASS named after the fragment. Every
generation's weights are archived beside the checkpoint and copied into place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az import pair_score as eval_log                  # noqa: E402
from mtg_az.pair_score import DRAW, pair_score            # noqa: E402
from mtg_az.selfplay_server import SelfPlayServer          # noqa: E402
from tools import pilot_registry                           # noqa: E402
from tools import pilot_config                             # noqa: E402
WEIGHTS = ROOT / "data" / "az" / "weights.bin"
# A real game ends far short of this; a stalled one runs to the 108-turn cap. 60 separates
# them with room to spare.
STALL_TURNS = 60
# Fraction of a generation allowed to be unfinished before the run stops. A game can
# time out for ordinary reasons; a crash takes out a large share at once.
TRUNCATION_TOLERANCE = 0.01
FORGE_HOME = Path(os.environ.get("FORGE_HOME")
                  or "C:/Users/Nadav/Documents/Forge-2.0.14")


def run(cmd: list[str], what: str, log: Path | None = None) -> str:
    """Run a tool, returning its stdout. With `log`, its stderr goes to that file AS IT IS WRITTEN (a trainer's progress
    lines), so a slow or stuck step can be read while it runs and survives a kill; otherwise it is kept for a failure."""
    if log is None:
        p = subprocess.run(cmd, capture_output=True, text=True)
        err = p.stderr
    else:
        with open(log, "w", encoding="utf-8") as fh:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=fh, text=True)
        err = Path(log).read_text(encoding="utf-8", errors="replace")
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:] + "\n" + err[-4000:] + "\n")
        raise SystemExit("%s failed (exit %d)" % (what, p.returncode))
    return p.stdout


# *** A GENERATION'S BATCH HAS NO WALL-CLOCK LIMIT. *** A crashed JVM is caught by the server's liveness check and a stuck
# game by its per-game cap. A limit only fired on honest generations that ran long (redealt samples, a raised aim cap),
# and firing stops the loop, so it bought nothing a stall would not also cost. A live-but-wedged JVM needs a no-progress
# watchdog that restarts it, not a clock.
BATCH_TIMEOUT_S = None


FRESH_JVM = True       # --fresh-jvm / --no-fresh-jvm (main sets it)


def selfplay(server, name: str, games: int, seed: int, forge_ai_seat: int | None,
             weights: Path, temp: float = 1.0, dealrepeat: int = 1,
             forgecombat: int | None = None,
             forgespells: int | None = None,
             graftp: float = 1.0,
             solvercombat: int | None = None,
             solvervalue: Path | None = None,
             rollout: int = 0, rolltopk: int = 3,
             rollminp: float = 0.02, rollskip: str = "mulligan", rolltrunc: int = 0, rollaim: float = 0.0,
             solvermull: int | None = None, solverdiscard: int | None = None,
             mullhead: Path | None = None, mullheadseat: int | None = None,
             rolldecided: tuple | None = None, pairoffset: int = 0, rollforce: str = "",
             dealindices: str = "", stockseats: str = "") -> tuple[Path, dict]:
    """One batch on the shared JVM. Returns (corpus dir, the batch's done properties).

    THE PER-GENERATION LOG IS STILL WRITTEN. One long-lived JVM means one log file, so each
    batch's slice is split back out to logs/<name>.log -- a run whose generations cannot be
    interrogated afterwards can only be re-run, which costs hours.
    """
    corpus = ROOT / "data" / "az" / ("c_" + name)
    # *** A FINISHED BATCH IS NEVER PLAYED TWICE. *** A generation's corpus takes most of the pilot step to
    # play; a stop during training (or anything after it) used to delete it and play it again on the restart.
    # The stamp is written LAST, after the batch completed and passed the truncation check, and names
    # everything that decides what the batch contains: the request, the exact weights and the Java build.
    # A corpus whose stamp matches is reused; anything else is deleted and played, as before.
    key = collect_key(name, games, seed, forge_ai_seat, weights, dict(
        temp=temp, dealrepeat=dealrepeat, forgecombat=forgecombat, forgespells=forgespells,
        graftp=graftp, solvercombat=solvercombat, solvervalue=solvervalue, rollout=rollout, rolltopk=rolltopk,
        rollminp=rollminp, rollskip=rollskip, solvermull=solvermull, solverdiscard=solverdiscard,
        mullhead=mullhead, mullheadseat=mullheadseat, rolldecided=rolldecided, pairoffset=pairoffset,
        rollforce=rollforce, dealindices=dealindices, **({"rolltrunc": rolltrunc} if rolltrunc else {}),
        **({"rollaim": rollaim} if rollaim else {}),
        # the stock players' seats (seat:kind: random play, the calibration's floor); in the key only when
        # set, so every stamp written before it existed still matches
        **({"stockseats": stockseats} if stockseats else {})))
    # *** A CORPUS IS NEVER DELETED AUTOMATICALLY; PURGING ONE IS THE USER'S DECISION. *** A batch whose request,
    # weights or Java build changed used to be deleted and played again, and a rebuild between a pause and a resume
    # wiped most of a generation's collection that way. Now a finished corpus is reused and an unfinished one resumes
    # from its checkpoint across a Java rebuild, and a different request stops the call (below); nothing is ever
    # deleted here. To play a batch again, delete its directory by hand.
    def _diff(a, b):
        return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

    # *** A REBUILD IS THE SAME REQUEST; A DIFFERENT REQUEST IS NOT. *** Only the Java build may differ between the corpus
    # on disk and this call (a pause, a rebuild, a resume): anything else (games, seed, deals, weights, settings) means
    # the corpus answers another question, so the call stops. Nothing is deleted: the user removes or renames it.
    def _refuse_if_other_request(prev_key, what):
        other = [k for k in _diff(key, prev_key) if k != "java_build"]
        if other:
            raise SystemExit("%s: %s exists for a DIFFERENT request (differs in %s); it is not reused or resumed. "
                             "Delete %s by hand to play this request there, or use another name."
                             % (name, what, ", ".join(other), corpus))

    stamp = corpus / "collected.json"
    if stamp.exists():
        try:
            prev = json.loads(stamp.read_text(encoding="utf-8"))
        except ValueError:
            prev = {}
        if prev.get("key") != key:
            _refuse_if_other_request(prev.get("key", {}), "a finished corpus")
            print("%s: REUSING its finished corpus, played under another Java build (the request and weights match)"
                  % name, file=sys.stderr, flush=True)
        else:
            print("%s: REUSING its finished corpus (%s games; stamp matches the request, weights and Java build)"
                  % (name, prev.get("done", {}).get("games_completed")), file=sys.stderr, flush=True)
        return corpus, prev.get("done", {})
    req = corpus / "request.json"
    if corpus.exists() and any(corpus.iterdir()):
        try:
            prev_req = json.loads(req.read_text(encoding="utf-8")) if req.exists() else {}
        except ValueError:
            prev_req = {}
        if prev_req != key:
            if prev_req:
                _refuse_if_other_request(prev_req, "an unfinished batch")
            print("%s: RESUMING the unfinished batch %s (appended to requests_resumed.jsonl)"
                  % (name, "under another Java build (the request is the same)" if prev_req else
                     "although it has no readable request.json, so what it was asked for cannot be compared"),
                  file=sys.stderr, flush=True)
            with open(corpus / "requests_resumed.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "request": key}) + "\n")
        else:
            print("%s: RESUMING the unfinished batch from its corpus checkpoint" % name, file=sys.stderr, flush=True)
    else:
        # every batch resumes (rollouts from their queue, the rest by match), so every batch stamps its request
        corpus.mkdir(parents=True, exist_ok=True)
        req.write_text(json.dumps(key, indent=1), encoding="utf-8")
    if FRESH_JVM and hasattr(server, "stop") and hasattr(server, "start"):
        # *** A FRESH JVM PER BATCH (--fresh-jvm). *** Finished games stayed reachable across batches (LeakProbe:
        # live games after clearing every known cache), the heap filled, and collection crowded out play until a
        # batch ran many times slower than the one before. A restart costs one JVM start per batch and bounds
        # whatever holds them to a single batch; the server re-verifies the weights it loads either way.
        server.stop()
        server.start()
    done, text = server.batch(games, seed=seed, corpus=corpus, weights=weights, timeout=BATCH_TIMEOUT_S,
                              forgeai=forge_ai_seat, temp=temp, dealrepeat=dealrepeat,
                              forgecombat=forgecombat,
                              forgespells=forgespells, graftp=graftp,
                              solvercombat=solvercombat, solvervalue=solvervalue,
                              rollout=rollout, rolltopk=rolltopk, rollminp=rollminp, rollskip=rollskip,
                              rolltrunc=rolltrunc, rollaim=rollaim,
                              solvermull=solvermull, solverdiscard=solverdiscard,
                              mullhead=mullhead, mullheadseat=mullheadseat, rolldecided=rolldecided,
                              pairoffset=pairoffset, rollforce=rollforce, dealindices=dealindices,
                              resume=True, extra_spec={"stockseats": stockseats} if stockseats else None)
    if FRESH_JVM and hasattr(server, "stop") and hasattr(server, "start"):
        # *** AND STOPPED AS SOON AS ITS BATCH IS DONE. *** The next batch starts a new one anyway, and a JVM left idle
        # beside the trainer still holds its GPU memory and contexts: on this 12 GB card the trainer, capped at a share
        # of the whole device, then shares it with the idle JVM and runs several times slower.
        server.stop()
    (ROOT / "logs" / (name + ".log")).write_text(text, errors="replace")
    # Per-game wall times (GameTimes) outlive the corpus, which is deleted after training: stragglers stay readable.
    if (corpus / "games.tsv").exists():
        shutil.copyfile(corpus / "games.tsv", ROOT / "logs" / (name + ".games.tsv"))
    # *** A FEW UNFINISHED GAMES ARE NORMAL; MANY MEAN SOMETHING BROKE. ***
    # This used to refuse ANY shortfall, and it killed a multi-hour run over ONE game in thousands.
    # The reason for the strictness was that an unfinished game had no
    # outcome yet was written as a DRAW; Java now discards those rows instead, so a shortfall costs
    # data rather than corrupting it. What still has to fail loudly is a shortfall large enough to
    # mean a crash: a stock Forge bug once killed a large share of games, and reading throughput off the
    # survivors turned a regression into an apparent speedup.
    # A replay retired at its label horizon (--roll-trunc) has no winner by design; it is not a shortfall.
    # A non-rollout batch is asked for MATCHES (Java reports matches_completed): replays and later games of a match add
    # games, which would otherwise cover for matches that never finished.
    # A base game stopped before it played (-Daz.rollneedabil: its deal could not offer the curriculum a label) is
    # skipped by design, not a shortfall either.
    done_n = (int(done["matches_completed"]) if "matches_completed" in done
              else int(done["games_completed"]) + int(done.get("rollout_truncated", 0))
              + int(done.get("rollout_skipped", 0)))
    want_n = int(done["games_requested"])
    missing = want_n - done_n
    if missing > max(1, int(TRUNCATION_TOLERANCE * want_n)):
        raise SystemExit(
            "%s completed %d of %d games (%.1f%% unfinished) -- refusing to train. A handful of "
            "timeouts is normal and their rows are discarded by the writer; this many means "
            "something broke." % (name, done_n, want_n, 100.0 * missing / want_n))
    if missing:
        print("%s: %d of %d games unfinished (%.2f%%); their rows were discarded, not labelled"
              % (name, missing, want_n, 100.0 * missing / want_n), file=sys.stderr)
    tmp = stamp.with_suffix(".tmp")
    tmp.write_text(json.dumps({"key": key, "done": dict(done)}, indent=1), encoding="utf-8")
    tmp.replace(stamp)
    return corpus, done


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def java_build_digest() -> str:
    """Digest of the compiled Java the server runs (every .class under the bridge's out dir, by path and bytes). A
    corpus played by other code is not the corpus this code would play."""
    out = Path(os.environ.get("AZ_BRIDGE_OUT") or (ROOT / "forge-bridge" / "out"))
    h = hashlib.sha256()
    for p in sorted(out.rglob("*.class")):
        h.update(str(p.relative_to(out)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def collect_key(name, games, seed, forge_ai_seat, weights, opts) -> dict:
    """Everything that decides what a self-play batch contains, as strings, for the reuse stamp."""
    k = {"name": name, "games": str(games), "seed": str(seed), "forge_ai_seat": str(forge_ai_seat),
         "weights_sha256": "none" if weights is None else _sha256(Path(weights)), "java_build": java_build_digest()}
    for o, v in opts.items():
        if isinstance(v, Path) or (isinstance(v, str) and v and Path(v).is_file()):
            k[o] = "sha256:" + _sha256(Path(v))
        else:
            k[o] = str(v)
    return k


def _int_or_none(v):
    """done.properties fields from a JVM built before the field existed are simply absent."""
    return None if v is None else int(v)


def game_turns(name: str) -> list[int]:
    """Turn count per game, for the stall check below."""
    log = (ROOT / "logs" / (name + ".log")).read_text(errors="replace")
    return [int(m) for m in re.findall(r"turns=(\d+)", log)]


def winners(name: str) -> dict[int, int]:
    """game INDEX -> winner seat, from logs/<name>.log (mtg_az.pair_score reads it, keyed by index)."""
    return eval_log.winners(ROOT / "logs" / (name + ".log"))


def log_openers_safe(cdir: Path, run_name: str, tag: str, rollouts: bool = False) -> int:
    """--log-openers: save a corpus's opening hands + results for the mulligan head (free data).
    Never allowed to fail a run -- a logging error is printed and the generation carries on."""
    try:
        from tools.extract_forge_mulligan import log_openers
        return log_openers(cdir, ROOT / "data" / "az" / "openers" / run_name, tag.replace(".", "_"),
                           ROOT / "data" / "catalog.json", rollouts=rollouts)
    except Exception as e:                                   # noqa: BLE001 -- logging only
        print("opener logging failed for %s: %r" % (cdir, e), file=sys.stderr)
        return 0


def deal_formats(decks: str) -> list[str] | None:
    """Per pairing index of a pair list, the format its decks belong to (the folder under data/constructed/), when the
    list spans more than one format; None otherwise. Game i of a batch plays pairing i % len(pairings)."""
    p = Path(decks)
    if not p.is_file():
        return None
    paths, pairs = [], []
    for line in p.read_text(encoding="utf8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("pair "):
            pairs.append(int(s.split()[1]))
        else:
            paths.append(s.replace("\\", "/"))
    fmt = [m.group(1) if (m := re.search(r"/constructed/([^/]+)/", d)) else "" for d in paths]
    if not pairs or len(set(fmt)) < 2:
        return None
    return [fmt[i] for i in pairs]


def evaluate(server, gen: int, args, seed: int, weights: Path) -> dict:
    """Paired, mirrored: the same deals played with the net on each seat in turn."""
    # *** EVALUATION IS GREEDY. *** Sampling at temperature 1 is what the ACTOR must do -- mu has
    # to be the distribution actually played -- but it is not how to ask how strong a policy is. At
    # high normalised entropy a sampled seat discards a large share of its own preference on every
    # decision, so a temperature-1 score measures the policy blurred by its own exploration. The
    # corpora these write are deleted; they are never training data (mu is 1 by construction).
    # Named per RUN as well as per generation: two runs evaluating the same generation index would
    # otherwise write the same logs/eval<N>_a.log and c_eval<N>_a corpus and read each other's winners.
    tag = "%s_eval%d" % (args.run, gen)
    # --graft-combat (eval_vs_forge): Forge also declares combat for the NET's seat, so the score
    # is "net spells + Forge combat" vs Forge -- the combat share of the gap, measured directly.
    graft = getattr(args, "graft_combat", False)
    gspell = getattr(args, "graft_spells", False)
    smull = getattr(args, "solver_mull", False)
    sdisc = getattr(args, "solver_discard", False)
    mhead = getattr(args, "mull_head", None)
    # *** THE NET'S SEAT SETTINGS ARE "BOTH SEATS" (2), NEVER THE NET'S SEAT NUMBER. *** A Forge seat returns to
    # Forge's own AI before any of them is read, so 2 changes nothing for Forge; and in a best-of-3 (-Daz.bo3) the
    # net changes seat after a loss, so a setting bound to its game-1 seat would leave it in games 2 and 3.
    # --deal-indices (eval_vs_forge): replay only these deals of the full deal set, each exactly as it was dealt.
    dix = getattr(args, "deal_indices", "") or ""
    selfplay(server, tag + "_a", args.eval_games, seed, 1, weights, temp=args.eval_temp,
             forgecombat=0 if graft else None, forgespells=0 if gspell else None,
             graftp=getattr(args, "graft_p", 1.0),
             solvercombat=2 if getattr(args, "graft_solver", False) else None,
             solvervalue=getattr(args, "solver_value", None),
             solvermull=2 if smull else None, solverdiscard=2 if sdisc else None,
             mullhead=mhead, mullheadseat=2 if mhead else None, dealindices=dix)
    selfplay(server, tag + "_b", args.eval_games, seed, 0, weights, temp=args.eval_temp,
             forgecombat=1 if graft else None, forgespells=1 if gspell else None,
             graftp=getattr(args, "graft_p", 1.0),
             solvercombat=2 if getattr(args, "graft_solver", False) else None,
             solvervalue=getattr(args, "solver_value", None),
             solvermull=2 if smull else None, solverdiscard=2 if sdisc else None,
             mullhead=mhead, mullheadseat=2 if mhead else None, dealindices=dix)
    wa, wb = winners(tag + "_a"), winners(tag + "_b")
    # Only deals BOTH legs decided. A game that finished on one side and not the other has no
    # mirror, so it is not a pair; counting it as one would score half a deal.
    # *** READ THE HEALTH METRIC BEFORE THE SCORE. ***
    # A DEGENERATE POLICY STALLS THE GAME AND SCORES EXACTLY 0.0. Greedy play takes the argmax, and
    # an untrained net's argmax is an arbitrary CONSTANT -- so it does effectively nothing, the game
    # runs to the turn cap, and the winner falls out of a deal-determined tiebreak that is identical
    # whichever seat Forge sits in. Every pair then splits and the run reports +0.0000, which reads
    # as "evenly matched" rather than "nobody played": generation 0 at temperature 0 ran every game
    # to the turn cap, while a real policy's games are several times shorter.
    turns = game_turns(tag + "_a") + game_turns(tag + "_b")
    stalled = sum(1 for t in turns if t > STALL_TURNS) / len(turns) if turns else 0.0
    both = sorted(set(wa) & set(wb))
    n = len(both)
    ps = [pair_score(wa[g], wb[g]) for g in both]
    plus = sum(1 for p in ps if p == 1.0)                         # the net won on each seat
    minus = sum(1 for p in ps if p == -1.0)                       # Forge won on each seat
    split = n - plus - minus                                      # includes every deal with a drawn leg
    drawn = sum(1 for g in both if wa[g] == DRAW or wb[g] == DRAW)
    score = sum(ps) / n if n else 0.0
    for leg in ("a", "b"):
        if getattr(args, "log_openers", False):
            log_openers_safe(ROOT / "data" / "az" / ("c_%s_%s" % (tag, leg)), args.run, "%s%s" % (tag, leg))
        if not getattr(args, "keep_eval_corpus", False):
            shutil.rmtree(ROOT / "data" / "az" / ("c_%s_%s" % (tag, leg)), ignore_errors=True)
    if stalled > 0.5:
        print("EVAL STALLED: %.0f%% of games ran past %d turns (mean %.1f). The policy is not "
              "playing -- a greedy argmax over a near-uniform net is a constant action. This score "
              "is an artifact of the turn cap, not a measurement."
              % (100 * stalled, STALL_TURNS, sum(turns) / len(turns)), file=sys.stderr)
    # *** EACH FORMAT ITS OWN SCORE. *** A pilot learning several formats is read per format, never pooled: a pooled
    # score hides a format it is losing (the deals of a multi-format list are its formats interleaved).
    by_format = None
    fm = deal_formats(getattr(args, "decks", "") or "") if not dix else None
    if fm:
        by_format = {}
        for g, s in zip(both, ps):
            by_format.setdefault(fm[g % len(fm)], []).append(s)
        by_format = {f: {"pairs": len(v), "paired_score": round(sum(v) / len(v), 4)} for f, v in sorted(by_format.items())}
        for f, v in by_format.items():
            print("eval gen %d %s: paired %+.4f over %d deals" % (gen, f, v["paired_score"], v["pairs"]), flush=True)
    return {"pairs": n, "unpaired": (len(wa) - n) + (len(wb) - n), "by_format": by_format,
            "mean_turns": round(sum(turns) / len(turns), 1) if turns else 0.0,
            "stalled_frac": round(stalled, 3),
            "net_wins_both": plus, "split": split, "forge_wins_both": minus, "drawn_pairs": drawn,
            # NOT A WIN RATE. +1 the net wins both legs of a deal, -1 Forge does, 0 a split, a drawn leg 0 --
            # and a split is an OBSERVATION, not a discarded row. Most deals are decided by the
            # deal rather than the pilot, so a raw win rate sits near 50% at any strength.
            "paired_score": round(score, 4)}


def mint_gen0(server, args, out: Path) -> Path:
    """Mint the generation-0 actor and install it, so `mu` at generation 0 IS the initial `pi`.

    v-trace corrects by pi/mu, and `mu` is what the JAVA actor recorded. If generation 0 plays from
    whatever weights.bin happens to hold and the trainer then builds a fresh random net, the two
    are unrelated random initialisations -- the ratio is meaningless rather than merely off-policy,
    and nothing raises because each net is individually well formed.

    The two-game bootstrap exists only to obtain a `format.json`: every shape the net takes is
    written by the JAVA encoder, and re-deriving those numbers from Python constants is the exact
    two-sided drift the port exists to remove. Thirty seconds is cheaper than that risk.
    """
    ck = out / "gen000_init.pt"
    # *** --init-from ALWAYS INSTALLS, AND AN EXISTING gen-0 NET IS ALWAYS RE-INSTALLED. ***
    # The early return below used to leave WEIGHTS alone. A --fresh relaunch after an attempt that
    # had already trained and exported generation 0 then PLAYED that attempt's trained gen000.bin
    # while the trainer started from gen000_init.pt: the on-policy guard stopped it with a large share
    # of rows off. The generation-0 actor must BE the generation-0 net; a
    # resume restores its latest generation into WEIGHTS afterwards (resume_state), so this is safe.
    # *** BUT ONLY WHEN GENERATION 0 WILL BE PLAYED. *** A resume past generation 0 never plays this
    # net, so it keeps the gen-0 net it minted and does not re-read --init-from: that file belongs
    # to another run and may since have gone stale (an encoder layout port updates this run's
    # checkpoints, not its source), and re-installing it would refuse, or delete, a net already ported.
    journal = out / "journal.jsonl"
    past_gen0 = (not args.fresh and journal.exists()
                 and any(l.strip() for l in journal.read_text().splitlines()))
    if past_gen0 and ck.exists():
        print("resuming past generation 0: keeping the minted %s (--init-from not re-read)" % ck.name,
              file=sys.stderr)
        return ck
    if getattr(args, "init_from", None):
        return install_init(args.init_from, out)
    if ck.exists():
        print("generation-0 net already minted: %s" % ck, file=sys.stderr)
        b = out / "gen000_init.bin"
        if not b.exists():
            run([sys.executable, str(ROOT / "tools" / "export_weights.py"),
                 "--model", str(ck), "--out", str(b)] + export_matrix_args(), "export gen-0 net")
        shutil.copyfile(b, WEIGHTS)
        return ck
    if not WEIGHTS.exists():
        raise SystemExit(
            "%s does not exist, so the bootstrap run has no actor to load. Export any net there "
            "once (tools/export_weights.py) -- its WEIGHTS are irrelevant, it is discarded after "
            "two games, but the Java harness cannot start without a file." % WEIGHTS)
    boot, _ = selfplay(server, "%s_boot" % args.run, 2, args.seed, None, WEIGHTS)
    try:
        run([sys.executable, str(ROOT / "tools" / "mint_rnad_net.py"),
             "--corpus", str(boot), "--out", str(ck), "--seed", str(args.seed),
             "--trunk-depth", str(args.trunk_depth), "--hidden-dim", str(args.hidden_dim)],
            "mint gen 0")
    finally:
        shutil.rmtree(boot, ignore_errors=True)
    run([sys.executable, str(ROOT / "tools" / "export_weights.py"),
         "--model", str(ck), "--out", str(out / "gen000_init.bin")] + export_matrix_args(), "export gen-0 net")
    shutil.copyfile(out / "gen000_init.bin", WEIGHTS)
    return ck


# --card-matrix / --card-index for every export_weights call: the matrix sets the exported net's card width and the
# index stamps the matrix signature the JVM checks against its own index. Set once in main().
EXPORT_MATRIX: list[str] = []


def export_matrix_args(_args=None) -> list[str]:
    return list(EXPORT_MATRIX)


def install_init(src: Path, out: Path) -> Path:
    """Generation 0 = an EXISTING checkpoint (a warm start), installed exactly as a mint is.

    *** COPYING THE .pt IS NOT ENOUGH. *** mint_gen0 returns early when gen000_init.pt exists, and
    that early return never touches weights.bin -- so a hand-copied checkpoint would train from one
    net while generation 0 played whatever weights.bin held. The on-policy guard would catch it
    (every row off by ~1e-1), but only after a full self-play batch. So the export and the install
    happen here, together, and the checkpoint's layout is checked BEFORE anything is played:
    export_weights refuses a stale layout_hash through net_io.

    The optimiser moments come along in the .pt and are restored by train_rnad, which is what a
    continuation wants; nothing else from the source run (anchors, journal) is carried.
    """
    src = Path(src)
    if not src.exists():
        raise SystemExit("--init-from %s does not exist" % src)
    ck = out / "gen000_init.pt"
    shutil.copyfile(src, ck)
    try:
        run([sys.executable, str(ROOT / "tools" / "export_weights.py"),
             "--model", str(ck), "--out", str(out / "gen000_init.bin")] + export_matrix_args(),
            "export --init-from net")
    except SystemExit:
        ck.unlink(missing_ok=True)       # a refused checkpoint must not look minted on resume
        raise
    shutil.copyfile(out / "gen000_init.bin", WEIGHTS)
    print("generation-0 net installed from %s" % src, file=sys.stderr)
    return ck


def resolve_decks(args) -> Path | None:
    """Write the deck list the Java round robin reads, and return its path (None for one pair).

    *** THE PAIRINGS ARE ORDERED, SO D DECKS GIVE D*(D-1), NOT D*(D-1)/2. *** Every deck meets every
    opponent once ON THE PLAY and once ON THE DRAW. Unordered pairs would bake the seat asymmetry
    into the corpus, and it is not small -- on the draw wins more often engine-vs-engine in this
    format.

    ONE JVM PLAYS ALL OF THEM. Separate launches would pay Forge's card-database load once per
    pairing, which is most of a generation's budget spent on startup.
    """
    if args.decks == "pair":
        return None
    src = Path(args.decks)
    if src.is_file():
        # A limited decklist (tools/limited_decklist.py) carries explicit "pair i j" lines --
        # within-pod matchups -- which replace the full round robin in SelfPlay.
        lines = [l.strip() for l in src.read_text().splitlines()]
        pairs = [l for l in lines if l.startswith("pair ")]
        if pairs:
            paths = [l for l in lines if l and not l.startswith("#") and not l.startswith("pair ")]
            missing = [p for p in paths if not Path(p).exists()]
            if missing:
                raise SystemExit("deck not found: %s" % missing[0])
            print("round robin: %d decks, %d EXPLICIT pairings, %d games per pairing per generation"
                  % (len(paths), len(pairs), args.games // len(pairs)), file=sys.stderr)
            return src
    if args.decks == "m19":
        paths = sorted(str(p) for p in
                       (FORGE_HOME / "res" / "quest" / "precons")
                       .glob("Core Set 2019 Welcome Deck *.dck"))
    elif src.is_dir():
        paths = sorted(str(p) for p in src.glob("*.dck"))
    elif src.is_file():
        paths = [l.strip() for l in src.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    else:
        raise SystemExit("--decks %s is neither 'm19', 'pair', a directory, nor a file"
                         % args.decks)
    if len(paths) < 2:
        raise SystemExit("--decks %s resolved to %d deck(s); a round robin needs at least 2"
                         % (args.decks, len(paths)))
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit("deck not found: %s" % missing[0])
    out = ROOT / "data" / "az" / ("decklist_%s.txt" % args.run)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(paths) + "\n")
    n = len(paths) * (len(paths) - 1)
    print("round robin: %d decks, %d ordered pairings, %d games per pairing per generation"
          % (len(paths), n, args.games // n), file=sys.stderr)
    return out


def label_net_for(args) -> Path:
    """The net that grades the rollout labels: the judge the solvers play with, as its checkpoint beside --solver-value.

    *** THE GRADER IS THE JUDGE, BY CONSTRUCTION. *** A separate --label-net once defaulted to a fixed older value net, so
    a run whose judge was refit for a new set (FDN's judge_fdn05) would have graded every rollout with the old one, and
    nothing compared the two. Derived here at each use, so a run that refits its judge (--solver-value-refit) grades with
    the new one too; a --label-net naming another file, or a judge with no checkpoint beside it, stops the run."""
    if args.solver_value is None:
        raise SystemExit("rollout labels are graded by the solvers' judge, and this run has no --solver-value")
    pt = Path(args.solver_value).with_suffix(".pt")
    if not pt.is_file():
        raise SystemExit(f"rollout labels are graded by the judge {args.solver_value}, and its checkpoint {pt} is missing")
    if args.label_net is not None and Path(args.label_net).resolve() != pt.resolve():
        raise SystemExit(f"--label-net {args.label_net} is not the solvers' judge {pt}: the rollouts are graded by the "
                         f"judge the run plays with")
    return pt


def _opt_path(v: str) -> Path | None:
    """A path option that 'none' / 'off' / '' switches off."""
    return None if v.strip().lower() in ("", "none", "off") else Path(v)


# *** THE DEFAULTS ARE THE PILOT AS IT IS ACTUALLY RUN. ***
# They used to be the original temperature R-NaD configuration -- no rollouts, no combat solver, no
# clone anchor -- a system nobody runs any more: the current net has never been trained or evaluated
# without the solver, so a run that forgot one of many flags silently trained something else. A new run
# (a Limited decklist, a clone refresh) now changes only what is actually different about it:
# --decks, --init-from, --run, --generations. Every piece that has an off-switch keeps one
# (--no-train-solver-combat, --no-solver-discard, --mull-head none, --roll-extra '', ...).
# the combat solver's judge: a value net refit with its trunk on a value collection, shipped as a .bin with NO .pt
# beside it (so no re-export can re-stamp it with a moved matrix), reading its own matrix via the <bin>.matrix sidecar
SOLVER_VALUE = ROOT / "checkpoints" / "value" / "solverfit_judge_p6e006_trunk2.bin"
MULL_HEAD = ROOT / "data" / "az" / "mulligan_v2_forge_emp.mull.txt"
# *** NO FORGE-CLONE ANCHOR (user decision): play well, not like Forge; removed from the trainer, not left as an option.
# Only optional triggers stay in the keep set, held to the pilot's OWN previous choices; every other decision type --
# Thoughtseize's pick from the opponent's hand included -- learns from the rollouts.
ROLL_EXTRA = "--keep-kl=1.0;--keep-types=confirm_trigger"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--forge-games", type=int, default=0,
                    help="games per generation against FORGE rather than self-play, split "
                         "evenly across both seats. 0 keeps pure self-play. These rows "
                         "train with the reward transform off; see train_rnad.")
    ap.add_argument("--forge-only", action="store_true",
                    help="NO self-play: all --games are played against FORGE, half from each seat, with "
                         "the self-play settings (--selfplay-temp, --deal-repeat, solver combat on the "
                         "NET's seat). A best response to Forge rather than an equilibrium: the opponent "
                         "no longer samples at the exploration temperature, so an outcome reflects the "
                         "learner's own decisions. The reward transform is off (--eta-transform 0): "
                         "Forge's seat records nothing and can never pay the KL back")
    ap.add_argument("--rollouts", type=int, default=5,
                    help="ROLLOUT POLICY IMPROVEMENT instead of R-NaD: each deal is played once GREEDY and "
                         "replayed K times from the same seed, each replay deviating at ONE plausible "
                         "decision (--roll-topk, --roll-minp); tools/train_rollout.py trains on "
                         "outcome(replay) - outcome(base). --games counts all games (deals = games/(K+1)); "
                         "self-play is greedy (temp 0) whatever --selfplay-temp says")
    ap.add_argument("--roll-topk", type=int, default=3)
    ap.add_argument("--roll-minp", type=float, default=0.02)
    ap.add_argument("--roll-epochs", type=int, default=2)
    ap.add_argument("--roll-extra", default=ROLL_EXTRA,
                    help="extra flags for every train_rollout call, separated by ';' or spaces (NOT commas: "
                         "--keep-types takes a comma list). Default: optional-trigger rows kept near the pilot's "
                         "own previous choices (keep-KL 1.0, no Forge-clone reference); '' for none")
    ap.add_argument("--log-openers", action=argparse.BooleanOptionalAction, default=True,
                    help="save every generation's opening hands + results (base games only with --rollouts) "
                         "and every Forge eval's, to data/az/openers/<run>/, in the mulligan-v2 corpus format "
                         "-- free data for the mulligan head's later calibration session")
    ap.add_argument("--roll-decided-w", type=float, default=0.4,
                    help="rollout deviation-sampling WEIGHT for decisions in a DECIDED position (|V| > "
                         "--roll-decided-v, or past --roll-decided-pos of the game); 1.0 = uniform. A "
                         "deviation late in a decided game carries markedly less signal per replay")
    ap.add_argument("--roll-decided-v", type=float, default=0.8)
    ap.add_argument("--roll-force", default="target:20",
                    help="FORCED deviation types, 'type:weight,...': deviated at even when the policy is confident "
                         "(any top --roll-topk alternative, no --roll-minp floor) and sampled with that weight. A "
                         "separate target choice is rare against the many spells in a game, so uniform sampling almost "
                         "never tested one; train_rollout's by_type alt_better/alt_worse says whether they are "
                         "consistently poor. '' for none")
    ap.add_argument("--roll-decided-pos", type=float, default=0.8)
    # *** 6, NOT 2 (user decision). *** Two turns after a deviation is too early for its effect to
    # exist. A longer horizon also loses late-game deviations to the shared-outcome fallback, which is
    # why train_rollout's --tail-v is on with it. To compare horizons, use tools/deviation_label_holdout.py
    # on a FIXED sample that reads a real V at every H: the outcome fallback is right by construction on
    # a decisive deviation, so a headline agreement number inflates with H.
    ap.add_argument("--roll-horizon", type=int, default=6,
                    help="train_rollout --value-horizon: 0 = outcome difference; H = the deviating seat's "
                         "value-head estimate H turns later, replay minus base. Default 6 (was 2; see the "
                         "comment above). Adds a per-gen value-head-only fit on the base "
                         "games so the head tracks the moving trunk")
    ap.add_argument("--roll-trunc", type=int, default=None,
                    help="replays stop this many turns after their deviation (once the base game got that far): the "
                         "graded label is fixed there, and the rest of the replay is never read. Default = "
                         "--roll-horizon; 0 plays every replay to the end (needed for an outcome label)")
    ap.add_argument("--roll-aim", type=float, default=0.0,
                    help="base games value every spell candidate one ply ahead with the judge; a main-phase spell pick "
                         "that another spell beats by at least this much gets a replay deviating to that spell before "
                         "the rest of the rollouts are drawn. 0 = off (the default): aiming is turned on deliberately, "
                         "because aimed pairs change what a generation trains on")
    ap.add_argument("--roll-skip", default="mulligan,mulligan_bottom,discard,confirm_trigger,solver",
                    help="decision types never deviated at. mulligan: the reshuffle makes the replay an "
                         "independent game (mulligan deviations visibly moved the policy's mulligans); discard and "
                         "confirm_trigger: deviating at them essentially never changes a winner; "
                         "mulligan_bottom: the opening-hand head's job (bestBottom, fitted on logged openers "
                         "for free), not rollout gradient (user decision). Pin every skipped type "
                         "with train_rollout --keep-types or it drifts collaterally. solver (not a type): every "
                         "decision a solver picked instead of the policy (lethal, the combat-trick plan, a committed "
                         "crack-back plan, the pre-combat search, aim-play), whose policy pick is never played "
                         "(user decision)")
    ap.add_argument("--games", type=int, default=7200, help="self-play games per generation")
    ap.add_argument("--warmup-iters", type=int, default=0,
                    help="leading generations that fit the VALUE head only")
    ap.add_argument("--anchor-every", type=int, default=5)
    ap.add_argument("--eval-on-anchor", dest="eval_on_anchor", action="store_true", default=False,
                    help="evaluate at generation 0 and at every ANCHOR UPDATE (the R-NaD default). The "
                         "anchor generation is the one whose checkpoint becomes the reference "
                         "policy, so it is the natural place to ask what the run has bought; a "
                         "fixed --eval-every drifts out of step with it (with warmup 2 and anchor "
                         "5, anchors land on 2/7/12/17 and every-5 evaluates 0/5/10/15 -- never "
                         "the same generation twice)")
    ap.add_argument("--eval-every", type=int, default=5,
                    help="evaluate every N generations instead; implies --no-eval-on-anchor")
    ap.add_argument("--no-eval-on-anchor", dest="eval_on_anchor", action="store_false")
    ap.add_argument("--eval-temp", type=float, default=0.0,
                    help="sampling temperature for EVALUATION only; 0 is argmax. Self-play always "
                         "runs at 1.0, because mu must be the distribution the actor played")
    ap.add_argument("--eval-games", type=int, default=1080,
                    help="a multiple of the pairing count keeps every deck matchup "
                         "equally represented; 180 is two laps of the M19 robin")
    ap.add_argument("--decks", default="data/az/decklist_m19_rnad_big.txt",
                    help="'m19' for the ten M19 welcome decks (90 ORDERED pairings), a directory "
                         "of .dck, a file of deck paths, or 'pair' to use --deck0/--deck1 alone")
    ap.add_argument("--deck0", default="GW", help="used only with --decks pair")
    ap.add_argument("--deck1", default="RG", help="used only with --decks pair")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--xmx", default="12g",
                    help="one JVM now lives for the whole run, so give the heap headroom; larger "
                         "heaps measured no throughput difference once the forced per-game GC was "
                         "removed, and retention here costs collector time, not correctness")
    ap.add_argument("--trunk-depth", type=int, default=3)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--gate", choices=("floor", "centred"), default="floor",
                    help="NeuRD's gate, passed to train_rnad. 'floor' is the default since "
                         "2026-09-12; 'centred' is the reference's +-2 band that every run before "
                         "then used (see train_rnad --gate)")
    ap.add_argument("--gate-floor", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=3.0,
                    help="global-norm clip per optimiser step, passed to train_rnad. 1.0 is the "
                         "trainer's default. The journal's grad_norm_preclip says whether it binds: "
                         "it should trim a heavy tail (rare-action 1/mu spikes), "
                         "not the typical step -- raise it when p50 nears the clip")
    ap.add_argument("--exact-types", nargs="*", default=None,
                    help="decision types on the exact policy gradient; omit for train_rnad's "
                         "default, pass the flag with no values to disable")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="WARM START: install this checkpoint as generation 0's net (default: the closest "
                         "served pilot, tools/pilot_registry.SERVED, limited or constructed by --decks; "
                         "'none' mints a random net). It must be on the CURRENT layout (refused "
                         "otherwise). Its .pt is copied to gen000_init.pt and exported, and the "
                         "export becomes weights.bin, so mu at generation 0 IS this net's pi.")
    ap.add_argument("--own-weights", action=argparse.BooleanOptionalAction, default=True,
                    help="play from data/az/weights_<run>.bin instead of the shared weights.bin, so "
                         "two runs can share the machine. Safe in serve mode: the path travels in "
                         "cmd.properties, never through the whitespace-split -D flags")
    ap.add_argument("--train-extra", default="",
                    help="extra flags appended to every train_rnad call, e.g. '--lam 0.9' or, through a launcher that splits on spaces, '--lam=0.9,--eta=0.1'. Values "
                         "must not contain spaces")
    ap.add_argument("--train-solver-combat", action=argparse.BooleanOptionalAction, default=True,
                    help="COMBAT SOLVER in training self-play: enumerate attacks/blocks, rank the "
                         "post-combat states with the value net, for BOTH seats (combat becomes "
                         "environment). Pair with --graft-solver so evaluations score the same agent")
    ap.add_argument("--solver-discard", action=argparse.BooleanOptionalAction, default=True,
                    help="DISCARD SOLVER (HandSolver.chooseDiscard) in training self-play AND evaluations: "
                         "value every legal discard's post-discard state with the solver value net, take the "
                         "best, so the policy does not decide them")
    ap.add_argument("--label-net", type=Path, default=None,
                    help="only to restate the grader: the rollout labels are graded by the judge the solvers play with, "
                         "the .pt beside --solver-value (label_net_for); a path naming any other file is refused")
    ap.add_argument("--solver-value", type=_opt_path, default=SOLVER_VALUE,
                    help="value net the combat solver ranks with, in training self-play AND "
                         "evaluations (tools/train_value.py). Default: a value-HEAD-only refit of "
                         "forgevf_m10m15 on duplicate-free M10-M15 self-play of the current pilot -- a "
                         "better predictor of outcomes on unseen games, and no worse in paired play, so "
                         "the better-founded choice. 'none' = the seat's own net")
    ap.add_argument("--mull-head", type=_opt_path, default=MULL_HEAD,
                    help="MulliganHead export (tools/export_mulligan_v2.py) deciding the net's mulligans "
                         "(0-1 / 6-7-land sevens mulligan, the head decides the rest) AND every London BOTTOMING, in "
                         "training self-play (both seats) and in evaluations (the net's seat). 'none' "
                         "leaves both to the policy")
    ap.add_argument("--selfplay-temp", type=float, default=1.0,
                    help="EXPLORATION: training self-play samples from softmax(logits / T); the trainer "
                         "gets --actor-temp T (parity guard on the tempered policy, real pi/mu ratios). "
                         "A sharp policy at T=1 tries almost no alternatives and its update carries no "
                         "reward signal. Evaluations stay greedy")
    ap.add_argument("--solver-value-refit", action=argparse.BooleanOptionalAction, default=False,
                    help="after each generation, regress the solver's value net on that generation's "
                         "games (+ --solver-value-forge batches) and use it from then on. Without it the "
                         "solver ranks combat with a frozen head while the decks and the policy both move. "
                         "*** A COLD SWAP IS WORSE: *** a refit can appear to fit the data better (on a "
                         "game-level holdout, which leaks through replay siblings) while the PILOT LOSES badly "
                         "paired on the same deals and decks -- a policy trained many generations AGAINST a "
                         "frozen head is off-distribution when the head is swapped under it. Training WITH the "
                         "refit for several generations is the real test. A refit with NO "
                         "Forge batches is skipped rather than run at all")
    ap.add_argument("--solver-value-selfplay", action="store_true",
                    help="with --solver-value-refit: refit on the generation's own self-play games even when no Forge "
                         "batch is mixed in (otherwise such a refit is skipped). train_value keeps the starting net "
                         "when no epoch beats it on the held-out games, so a worse refit is never shipped")
    ap.add_argument("--critic-from-solver", action="store_true",
                    help="train_rnad --critic = the solver's current value net (its .pt): one judge both ranks combat "
                         "and supplies v-trace's V, and it moves with every refit")
    ap.add_argument("--solver-value-forge", default="data/az/c_forgevf_m10_c*_b*",
                    help="glob (repo-relative) of Forge-vs-Forge corpus dirs mixed into each refit")
    ap.add_argument("--jvm-flags", default="",
                    help="extra -D flags for the self-play JVM (e.g. '-Daz.drawsec=0')")
    ap.add_argument("--solver-value-forge-batches", type=int, default=1,
                    help="Forge batches per refit, rotating through the glob; 0 = self-play only")
    ap.add_argument("--graft-solver", action=argparse.BooleanOptionalAction, default=True,
                    help="evaluations: the combat solver declares combat for the NET's seat")
    ap.add_argument("--train-forge-combat", action="store_true",
                    help="STAND-IN COMBAT SOLVER: in training self-play Forge's AI declares attacks "
                         "and blocks for BOTH seats, so combat is part of the environment and the net "
                         "learns everything around it. Pair with --graft-combat so evaluations score the "
                         "same agent (net + Forge combat) vs Forge")
    ap.add_argument("--graft-combat", action="store_true",
                    help="evaluations: Forge declares combat for the NET's seat too (eval_vs_forge "
                         "--graft-combat), i.e. score the agent net + Forge combat")
    ap.add_argument("--deal-repeat", type=int, default=1,
                    help="play every SELF-PLAY deal K times (same shuffle, same policy, only the T=1 "
                         "sampling differs) and train with --deal-baseline: each game's outcome is "
                         "baselined by its twins', which cancels deal luck. Evaluations are unaffected")
    ap.add_argument("--eval-deals-gen", type=int, default=5,
                    help="evaluate EVERY generation on the deals of this one generation index "
                         "(seed + 7919*N) instead of fresh deals each time, so successive evals -- and "
                         "any other net scored by tools/eval_vs_forge.py --gen N -- are paired on "
                         "identical deals and their difference has a fraction of the noise")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", default="rnad", help="run name; checkpoints land under checkpoints/<run>")
    ap.add_argument("--keep-corpora", action="store_true")
    ap.add_argument("--fresh-jvm", action=argparse.BooleanOptionalAction, default=True,
                    help="restart the serve JVM before every batch, which bounds anything it retains to one batch "
                         "(see FRESH_JVM)")
    ap.add_argument("--keep-every", type=int, default=10,
                    help="keep the self-play corpus of every N-th generation (0 = none) so "
                         "tools/grad_snr.py and tools/pass_cap_probe.py have something to read: "
                         "each needs ONE corpus plus the checkpoint that played it (gen N-1). "
                         "Keeping all of them costs a lot of disk; one in ten is enough "
                         "to follow the signal share through a run")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore an existing journal and start at generation 0 (the default is to "
                         "RESUME, so raising --generations extends a run instead of discarding it)")
    ap.add_argument("--ppo-clip", type=float, default=0.0,
                    help="PPO: train every generation with train_rnad --ppo-clip EPS (clipped surrogate, GAE from a "
                         "critic trained alongside, no reference policy) on on-policy self-play (--rollouts 0). "
                         "0 = off. Needs --ppo-critic-init and --eta 0")
    ap.add_argument("--ppo-ent", type=float, default=0.0, help="--ppo-clip: entropy bonus coefficient")
    ap.add_argument("--eval-init", action="store_true",
                    help="before generation 0, score the starting net on the eval deals once (checkpoints/<run>/"
                         "init_eval.json), the same-deals baseline every generation's eval is read against")
    ap.add_argument("--ppo-lam", type=float, default=0.95, help="--ppo-clip: GAE lambda")
    ap.add_argument("--ppo-critic-init", type=Path, default=None,
                    help="--ppo-clip: the critic's starting checkpoint (.pt). Generation N trains the critic "
                         "generation N-1 wrote (checkpoints/<run>/criticNNN.pt), so a resume continues it")
    ap.add_argument("--card-matrix", type=Path, default=None,
                    help="the card matrix the pilot was trained through, when it is not data/az/card_matrix.bin: "
                         "the JVM (-Daz.matrix), the trainer (--matrix) and every export read it")
    ap.add_argument("--card-index", type=Path, default=None,
                    help="with --card-matrix: the card index generated from that matrix (-Daz.cardindex, and the "
                         "signature every export stamps)")
    args = ap.parse_args()
    if args.init_from is None:
        args.init_from = pilot_registry.served_pilot(args.decks)
    elif str(args.init_from).lower() == "none":
        args.init_from = None
    if (args.card_matrix is None) != (args.card_index is None):
        raise SystemExit("--card-matrix and --card-index go together: a matrix read through another matrix's index "
                         "addresses the wrong rows")
    if args.card_matrix is not None:
        global EXPORT_MATRIX
        EXPORT_MATRIX = ["--card-matrix", str(args.card_matrix), "--card-index", str(args.card_index)]
        # The JVM gets these inside one space-separated flag string, so a path with a space splits in two. Not
        # resolved: resolving the space-free junction to the repo would put the space back.
        for p in (args.card_matrix, args.card_index):
            if " " in str(p) or not p.is_absolute() or not p.exists():
                raise SystemExit("%s: give an absolute, existing path with no space (the repo junction)" % p)
        args.jvm_flags = ("%s -Daz.matrix=%s -Daz.cardindex=%s" % (
            args.jvm_flags, args.card_matrix.as_posix(), args.card_index.as_posix())).strip()
    if args.ppo_clip > 0:
        bad = [n for n, on in (("--rollouts 0", args.rollouts != 0), ("--eta 0", args.eta != 0.0),
                               ("--ppo-critic-init", args.ppo_critic_init is None),
                               ("--selfplay-temp 1", args.selfplay_temp != 1.0),
                               ("--forge-games 0", args.forge_games != 0 or args.forge_only),
                               ("--deal-repeat 1", args.deal_repeat != 1),
                               ("--warmup-iters 0", args.warmup_iters != 0),
                               ("no --solver-value-refit", args.solver_value_refit),
                               ("no --critic-from-solver", args.critic_from_solver))
               if on]
        if bad:
            raise SystemExit("--ppo-clip is plain PPO and needs: " + ", ".join(bad))
    global FRESH_JVM
    FRESH_JVM = args.fresh_jvm
    if args.roll_trunc is None:
        args.roll_trunc = args.roll_horizon
    if args.roll_trunc and (args.roll_horizon == 0 or args.roll_trunc < args.roll_horizon):
        # a replay stopped before the horizon has no V there, and an outcome label needs the whole game
        raise SystemExit("--roll-trunc %d cannot serve --roll-horizon %d" % (args.roll_trunc, args.roll_horizon))
    if args.own_weights:
        global WEIGHTS
        WEIGHTS = ROOT / "data" / "az" / ("weights_%s.bin" % args.run)

    out = ROOT / "checkpoints" / args.run
    out.mkdir(parents=True, exist_ok=True)
    deck_list = resolve_decks(args)
    journal = out / "journal.jsonl"
    # *** EVERY RESOLVED ARGUMENT, PRINTED AND KEPT, ONE FILE PER LAUNCH. *** A flag that defaults off is invisible in
    # a diff of launch commands, and a resumed run may have been relaunched with different ones.
    resolved = {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(vars(args).items())}
    with (out / "loop_args.jsonl").open("a") as f:
        f.write(json.dumps(dict(resolved, launched=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print("LOOP ARGS " + json.dumps(resolved), file=sys.stderr, flush=True)

    # ONE JVM FOR THE WHOLE RUN. A launch pays for Forge's card database, class loading and JIT,
    # and this run would otherwise pay it many times over. The one-shot launcher stays
    # the one for MEASUREMENT runs, where a JVM that remembers its history is the whole problem.
    server = SelfPlayServer(ROOT, "%s_serve" % args.run,
                            ROOT / "data" / "az" / ("serve_%s" % args.run),
                            deck_list, args.threads, args.xmx, args.jvm_flags)
    server.start()
    try:
        run_generations(server, args, out, journal)
    finally:
        server.stop()


def resume_state(out: Path, journal: Path, init_ck: Path, args):
    """Replay a run's state from its journal so `--generations N` EXTENDS it instead of restarting.

    *** A PLATEAU TAKES FAR MORE GENERATIONS THAN ONE SITTING. *** The sibling's comparable result
    came from about a day of compute. Twenty generations here is a tiny fraction of the games a day
    buys at their generation rate -- nowhere near enough to
    tell an early slope from a plateau. Without resume, extending a run means discarding it.

    *** THE REPLAYED ANCHOR IS CHECKED AGAINST THE JOURNAL, NOT ASSUMED. *** The anchor chain is
    the two-timescale reference; getting it wrong on resume would silently continue the run against
    the wrong regulariser, and every downstream number would stay plausible. Each generation
    recorded which anchor it used, so the replay is compared against that record and refuses on
    disagreement.

    Nothing about the alpha ramp needs to be carried across a resume any more. It used to, as a
    global `step0` read back from each checkpoint; that was the bug -- a monotone step axis with a
    fixed origin saturates alpha at 1.0 forever after ~500 steps. The ramp is now a function of
    (generation within phase), which the loop derives from `gen` on every iteration, so a resume
    reconstructs it exactly without carrying state.
    """
    prev_ck, anchor, anchor_prev, history = init_ck, init_ck, None, []
    if not journal.exists() or args.fresh:
        return 0, prev_ck, anchor, anchor_prev, history

    history = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()]
    if not history:
        return 0, prev_ck, anchor, anchor_prev, history

    for r in history:
        ck_r = out / ("gen%03d.pt" % r["gen"])
        if not ck_r.exists():
            raise SystemExit("the journal records generation %d but %s is missing; refusing to "
                             "resume onto an incomplete run" % (r["gen"], ck_r))
        prev_ck = ck_r
        if r.get("anchor_update"):
            anchor_prev, anchor = anchor, ck_r
        recorded = r.get("anchor")
        if recorded is not None and anchor is not None and recorded != anchor.name:
            raise SystemExit(
                "resume replayed the anchor chain to %s at generation %d, but that generation "
                "recorded %s. Continuing would train against a different regulariser than the run "
                "used, and every number downstream would still look plausible."
                % (anchor.name, r["gen"], recorded))

    start_gen = history[-1]["gen"] + 1
    print("resuming %s at generation %d (anchor %s)"
          % (args.run, start_gen, anchor.name if anchor else None), file=sys.stderr)
    # A refitted solver value net is run state: resume from the latest, never the original.
    if getattr(args, "solver_value_refit", False):
        fits = sorted(out.glob("solver_value_g*.bin"))
        if fits:
            args.solver_value = fits[-1]
            print("resume: solver value net %s" % fits[-1].name, file=sys.stderr)
    if start_gen >= args.generations:
        # Nothing to do is SUCCESS (exit 0): phase4_loop re-runs a generation's pilot step after a crash later in
        # that generation, and an error here would crash it again.
        print("%s already has %d generations (asked for %d): nothing to do" % (args.run, start_gen, args.generations),
              file=sys.stderr)
        raise SystemExit(0)
    return start_gen, prev_ck, anchor, anchor_prev, history


def phase_index_for(gen: int, warmup_iters: int, anchor_every: int) -> int:
    """Where generation `gen` sits inside the current reference phase, 0-based.

    The anchor updates at the END of generation `warmup + k*anchor_every`, so the generation
    AFTER an update is position 0 of the next phase -- hence the -1. Generations inside the
    value-only warm-up never move the policy and their anchor_prev is None, so the blend is
    inert there and 0 is as good as anything.

    *** THIS MUST RESET. *** It is the whole of the fix to the two-timescale reference: the
    first version fed anchor_alpha a MONOTONE global step count, which saturated alpha at 1.0
    two generations into a forty-generation run and left the reference hard-swapping at every
    anchor for the other thirty-eight. tests/test_anchor_ramp.py plants that exact regression.
    """
    return max(0, gen - warmup_iters - 1) % anchor_every


def run_generations(server, args, out: Path, journal: Path) -> None:
    init_ck = mint_gen0(server, args, out)

    prev_ck = init_ck
    # THE FIRST REFERENCE IS THE INITIAL POLICY, NOT UNIFORM. log(pi/pi_reg) is then exactly zero
    # at the first step, which is what "the regulariser starts from where the policy is" means. A
    # uniform reference would charge KL against a policy nothing ever played -- small here, since a
    # freshly initialised net is near-uniform, but it is a bias with no reason to exist now that
    # generation 0's actor is a checkpoint we hold.
    anchor = init_ck       # pi_prev
    anchor_prev = None     # pi_prev_prev
    history = []

    start_gen, prev_ck, anchor, anchor_prev, history = resume_state(
        out, journal, init_ck, args)

    # *** THE WEIGHTS FILE CAN BE AHEAD OF THE JOURNAL, AND A RESUME MUST UNDO THAT. ***
    # A generation writes its checkpoint, exports gen<N>.bin, copies it over WEIGHTS, and only then
    # evaluates and journals. Dying anywhere in between leaves WEIGHTS holding generation N while
    # the journal's last line is N-1. The resume then re-runs generation N: the Java actor plays
    # the N weights while the trainer initialises from the N-1 checkpoint, so mu and pi come from
    # different nets and EVERY row is off-policy: when this happened, most rows were past
    # tolerance. The on-policy guard caught it -- this restores the state that makes it pass.
    if start_gen > 0:
        last_bin = out / ("gen%03d.bin" % (start_gen - 1))
        if last_bin.exists():
            shutil.copyfile(last_bin, WEIGHTS)
            print("resume: restored %s -> weights.bin" % last_bin.name, file=sys.stderr)

    # --eval-init: the starting net scored once on the run's fixed eval deals, so every generation's score has a
    # same-deals baseline. Its own file, not a journal line: the journal's generations are what a resume replays.
    init_eval = out / "init_eval.json"
    if getattr(args, "eval_init", False) and not init_eval.exists():
        shutil.copyfile(out / "gen000_init.bin", WEIGHTS)
        dg = 0 if args.eval_deals_gen is None else args.eval_deals_gen
        res = evaluate(server, -1, args, seed=args.seed + 7919 * dg, weights=WEIGHTS)
        init_eval.write_text(json.dumps(dict(res, net="gen000_init.bin")) + "\n")
        print("INIT EVAL " + json.dumps(res), flush=True)
        # the actor must be the net generation start_gen trains from again
        shutil.copyfile(out / ("gen%03d.bin" % (start_gen - 1)) if start_gen > 0 else out / "gen000_init.bin", WEIGHTS)

    for gen in range(start_gen, args.generations):
        t0 = time.perf_counter()
        name = "%s_g%03d" % (args.run, gen)
        seed = args.seed + gen * 100003

        corpus, done_props, done = None, {}, 0
        # *** EACH GENERATION PLAYS THE NEXT STRETCH OF THE PAIRING LIST. *** SelfPlay starts every batch at
        # pairing 0 unless told otherwise, so without this a Limited decklist's first games/gen pairings were
        # the only ones ever trained on. Evaluations keep offset 0 (a fixed deal set).
        deals_per_gen = args.games // (args.rollouts + 1) if args.rollouts > 0 else args.games // max(1, args.deal_repeat)
        pair_off = gen * deals_per_gen
        if args.rollouts > 0:
            corpus, done_props = selfplay(server, name, args.games, seed, None, WEIGHTS,
                                          solvercombat=2 if args.train_solver_combat else None,
                                          solvervalue=args.solver_value if args.train_solver_combat else None,
                                          solverdiscard=2 if args.solver_discard else None,
                                          mullhead=args.mull_head, mullheadseat=2 if args.mull_head else None,
                                          temp=0.0, rollout=args.rollouts, rolltopk=args.roll_topk,
                                          pairoffset=pair_off, rollforce=args.roll_force,
                                          rollminp=args.roll_minp, rollskip=args.roll_skip,
                                          rolltrunc=args.roll_trunc, rollaim=args.roll_aim,
                                          rolldecided=(args.roll_decided_w, args.roll_decided_v,
                                                       args.roll_decided_pos)
                                          if args.roll_decided_w != 1.0 else None)
            done = int(done_props["games_completed"])
        elif not args.forge_only:
            corpus, done_props = selfplay(server, name, args.games, seed, None, WEIGHTS,
                                          dealrepeat=args.deal_repeat,
                                          forgecombat=2 if args.train_forge_combat else None,
                                          solvercombat=2 if args.train_solver_combat else None,
                                          solvervalue=args.solver_value if args.train_solver_combat else None,
                                          solverdiscard=2 if args.solver_discard else None,
                                          mullhead=args.mull_head, mullheadseat=2 if args.mull_head else None,
                                          temp=args.selfplay_temp, pairoffset=pair_off)
            done = int(done_props["games_completed"])

        # *** HALF THE GENERATION AGAINST FORGE, IF ASKED. ***
        # Self-play only ever supplies an opponent that makes the SAME mistakes as the learner, so
        # a systematic error is never punished and the returns carry no signal that it was wrong.
        # That is a concrete mechanism for converging to a fixed point that is not a Nash
        # equilibrium -- and this run demonstrably did: it loses to Forge, which a Nash strategy in a
        # symmetric zero-sum game cannot do.
        #
        # BOTH SEATS, in two batches. A batch pins Forge to one seat, so a single batch would train
        # the net only from one chair; the paired evaluation mirrors for exactly this reason.
        # Their rows are VALID: a Forge seat writes nothing, so the corpus
        # holds only the net's own decisions with real mu (verified: pi/mu ~1, one seat
        # only, ordering assertions pass). What is NOT valid is the reward transform -- see
        # train_rnad's --forge-corpus.
        forge_corpora = []
        n_forge = 0 if args.rollouts > 0 else (args.games if args.forge_only else args.forge_games)
        if n_forge > 0:
            half = n_forge // 2
            for leg, fseat in enumerate((0, 1)):
                if half <= 0:
                    continue
                # The self-play settings carry over (they once did not: a Forge leg ran at T=1, no
                # twins, the net declaring its own combat). Solver combat on the NET's seat only.
                fc, fprops = selfplay(server, "%s_f%d" % (name, leg), half,
                                      seed + 7919 * (leg + 1), fseat, WEIGHTS,
                                      temp=args.selfplay_temp, dealrepeat=args.deal_repeat,
                                      solvercombat=(1 - fseat) if args.train_solver_combat else None,
                                      solvervalue=args.solver_value if args.train_solver_combat else None,
                                      solverdiscard=(1 - fseat) if args.solver_discard else None,
                                      mullhead=args.mull_head,
                                      mullheadseat=(1 - fseat) if args.mull_head else None,
                                      pairoffset=pair_off + leg * half)
                forge_corpora.append(fc)
                if args.forge_only:
                    done += int(fprops["games_completed"])
                    done_props = done_props or fprops
        if args.forge_only:
            corpus = forge_corpora.pop(0)   # leg 0 is the main pass, leg 1 the --forge-corpus pass
        t_play = time.perf_counter() - t0

        ck = out / ("gen%03d.pt" % gen)
        cmd = [sys.executable, str(ROOT / "tools" / "train_rnad.py"),
               "--corpus", str(corpus), "--out", str(ck),
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--lr", str(args.lr), "--eta", str(args.eta),
               "--gate", args.gate, "--gate-floor", str(args.gate_floor),
               "--grad-clip", str(args.grad_clip),
               "--phase-index", str(phase_index_for(gen, args.warmup_iters, args.anchor_every)),
               "--phase-len", str(args.anchor_every),
               "--trunk-depth", str(args.trunk_depth), "--hidden-dim", str(args.hidden_dim)]
        if prev_ck:
            cmd += ["--init", str(prev_ck)]
        if gen < args.warmup_iters:
            cmd += ["--value-only"]
        if args.card_matrix is not None:
            cmd += ["--matrix", str(args.card_matrix)]
        if args.ppo_clip > 0:
            # PPO has no reference policy, so no anchors: with eta 0 they would cost two forward passes over the
            # corpus and change nothing. The critic is run state: generation N continues generation N-1's.
            prev_critic = out / ("critic%03d.pt" % (gen - 1))
            critic_in = prev_critic if gen > 0 else args.ppo_critic_init
            if not Path(critic_in).exists():
                raise SystemExit("PPO generation %d: its critic %s is missing; refusing to restart the critic "
                                 "from scratch mid-run" % (gen, critic_in))
            cmd += ["--ppo-clip", str(args.ppo_clip), "--ppo-ent", str(args.ppo_ent), "--lam", str(args.ppo_lam),
                    "--critic", str(critic_in), "--critic-train",
                    "--critic-out", str(out / ("critic%03d.pt" % gen)),
                    # the policy net's own value head plays no part in PPO's update: the critic is a separate net
                    "--value-weight", "0"]
        else:
            if anchor:
                cmd += ["--anchor", str(anchor)]
            if anchor_prev:
                cmd += ["--anchor-prev", str(anchor_prev)]
        if forge_corpora:
            cmd += ["--forge-corpus"] + [str(x) for x in forge_corpora]
        if args.forge_only:
            cmd += ["--eta-transform", "0"]
        if args.exact_types is not None:
            cmd += ["--exact-types"] + list(args.exact_types)
        if args.deal_repeat > 1:
            cmd += ["--deal-baseline"]
        if args.selfplay_temp != 1.0:
            cmd += ["--actor-temp", str(args.selfplay_temp)]
        if args.critic_from_solver and args.solver_value is not None:
            cmd += ["--critic", str(Path(args.solver_value).with_suffix(".pt"))]
        if args.train_extra:
            cmd += [x for x in re.split(r"[\s,]+", args.train_extra) if x]
        if args.rollouts > 0:
            # The pick each game effectively played (a plain pass that played out as a hold candidate), which
            # train_rollout credits to the hold: written beside the corpus. A no-op for a corpus without the holds.
            subprocess.run([sys.executable, "-m", "tools.hold_relabel", "--corpora", str(corpus)], cwd=ROOT,
                           check=True)
            # The rollout trainer replaces train_rnad outright: one loss on the deviation rows.
            cmd = [sys.executable, str(ROOT / "tools" / "train_rollout.py"),
                   "--corpus", str(corpus), "--out", str(ck), "--init", str(prev_ck),
                   "--lr", str(args.lr), "--eta", str(args.eta), "--epochs", str(args.roll_epochs),
                   "--value-horizon", str(args.roll_horizon),
                   "--grad-clip", str(args.grad_clip),
                   "--trunk-depth", str(args.trunk_depth), "--hidden-dim", str(args.hidden_dim)]
            if anchor:
                cmd += ["--anchor", str(anchor)]
            if args.card_matrix is not None:
                cmd += ["--matrix", str(args.card_matrix)]
            cmd += ["--label-net", str(label_net_for(args))]
            if args.roll_extra:
                cmd += [x for x in re.split(r"[\s;]+", args.roll_extra) if x]
        stats = json.loads(run(cmd, "train gen %d" % gen, log=ROOT / "logs" / ("%s_train_g%03d.log" % (args.run, gen))))

        run([sys.executable, str(ROOT / "tools" / "export_weights.py"),
             "--model", str(ck), "--out", str(out / ("gen%03d.bin" % gen))] + export_matrix_args(args),
            "export gen %d" % gen)
        shutil.copyfile(out / ("gen%03d.bin" % gen), WEIGHTS)
        # one pilot number across every run (generation numbers restart per run); the parent is the net this one was
        # trained from: the previous generation, or the installed generation-0 net
        parent_bin = out / ("gen%03d.bin" % (gen - 1)) if gen > 0 else out / "gen000_init.bin"
        if gen == 0 and parent_bin.exists():
            pilot_registry.register(parent_bin, args.run, "init")
        pilot_num = pilot_registry.register(out / ("gen%03d.bin" % gen), args.run, gen,
                                            parent=parent_bin if parent_bin.exists() else None)
        print("PILOT %d = %s gen %d" % (pilot_num, args.run, gen), file=sys.stderr, flush=True)
        # *** WRITE DOWN WHAT THE PILOT ACTUALLY RAN WITH. *** As phase4_loop does: the settings this generation's JVM
        # printed in its log plus the paths passed here, in checkpoints/<run>/pilot_config.json. Collectors and evals
        # that reproduce the pilot read it, and their guard refuses a run whose printed settings differ. Without it a
        # gameplay-only run leaves no record, and a tool reproducing its pilot falls back to another run's config,
        # which names other nets.
        try:
            gl = ROOT / "logs" / ("%s_g%03d.log" % (args.run, gen))
            if gl.exists():
                fmt = ROOT / "data" / "az" / ("c_%s_g%03d" % (args.run, gen)) / "format.json"
                pc = pilot_config.write(out, gl, {"mull_head": args.mull_head or "none",
                                                  "solver_value": args.solver_value or "none",
                                                  "decklist": args.decks, "weights": out / ("gen%03d.bin" % gen)},
                                        rc_source=fmt if fmt.exists() else None)
                print("gen %d: pilot config -> %s" % (gen, pc), file=sys.stderr, flush=True)
            else:
                print("gen %d: pilot config NOT written (no log %s)" % (gen, gl), file=sys.stderr, flush=True)
        except Exception as e:                  # a record-keeping aid must never take the loop down
            print("gen %d: pilot config NOT written (%r)" % (gen, e), file=sys.stderr, flush=True)

        # *** THE SOLVER'S VALUE NET FOLLOWS THE POLICY. *** It ranks combat by "who wins from this
        # board", and the answer changes as the policy it serves changes -- a frozen judge ranks
        # combat for a player that no longer exists. So after each generation it is regressed on
        # outcomes of THIS generation's games (solver-played: exactly the boards it steers into)
        # plus a rotating Forge batch (competent play, and enough volume; the learning curve said
        # volume matters). --solver-value-forge-batches 0 drops Forge once it stops describing play.
        sv_fit = None
        if args.solver_value_refit and args.solver_value is not None:
            pool = sorted(p for p in ROOT.glob(args.solver_value_forge or "__none__") if p.is_dir())
            k = args.solver_value_forge_batches if pool else 0
        else:
            pool, k = [], 0
        if args.solver_value_refit and args.solver_value is not None and k == 0 and not args.solver_value_selfplay:
            # Self-play-only refits were MEASURED WORSE than the frozen Forge-regressed head: skip loudly rather
            # than quietly ship the bad arm (e.g. a set with no Forge-vs-Forge corpus on disk).
            print("solver value refit SKIPPED gen %d: no Forge corpus matched %r"
                  % (gen, args.solver_value_forge), file=sys.stderr)
        elif args.solver_value_refit and args.solver_value is not None:
            picks = [pool[(gen * k + j) % len(pool)] for j in range(k)] if k else []
            new_pt = out / ("solver_value_g%03d.pt" % gen)
            txt = run([sys.executable, str(ROOT / "tools" / "train_value.py"),
                       "--corpus", str(corpus)] + [str(p) for p in picks]
                      + ["--init", str(Path(args.solver_value).with_suffix(".pt")),
                         "--out", str(new_pt), "--epochs", "1"], "refit solver value gen %d" % gen)
            for line in txt.splitlines():
                if line.startswith("EPOCH"):
                    sv_fit = json.loads(line.split("held-out ", 1)[1])
            args.solver_value = new_pt.with_suffix(".bin")

        # THE ANCHOR MOVES ON A SLOWER CLOCK than the policy -- that is the two-timescale part.
        is_anchor_gen = (gen >= args.warmup_iters
                         and (gen - args.warmup_iters) % args.anchor_every == 0)
        if is_anchor_gen:
            anchor_prev, anchor = anchor, ck

        rec = {"gen": gen, "pilot": pilot_num, "games": done, "play_s": round(t_play, 1),
               "mode": stats["mode"], "entropy_norm": stats["entropy_norm"],
               "mean_abs_adv": stats["mean_abs_adv"], "value_loss": stats["value_loss"],
               "is_ratio": stats["is_ratio"], "anchor": anchor.name if anchor else None,
               # Mean |pi/mu - 1|: the Java/Python forward-pass divergence. is_ratio rounds to 3
               # decimals and cannot show this trend until it is already three orders along.
               "onpolicy_dev": stats.get("onpolicy_dev"),
               # *** DOES THE GATE BIND, AND IS THE ACTOR SHARPENING? *** A stall once had one
               # symptom in this journal -- entropy_norm flat for many generations -- and that was a
               # training-step average. These are the ACTOR's own policy on its own corpus, plus
               # the share of forced logits the gate zeroed. A gate that binds shows here before it
               # shows as a plateau.
               "gate": stats.get("gate"), "gate_blocked": stats.get("gate_blocked"),
               "gate_blocked_by_type": stats.get("gate_blocked_by_type"),
               "exact_rows": stats.get("exact_rows"),
               # --deal-repeat: share of games that found a twin, and corr(own outcome, twins'),
               # the share of outcome variance the deal explains -- i.e. what the baseline removes.
               "deal_twin_frac": stats.get("deal_twin_frac"),
               "deal_outcome_corr": stats.get("deal_outcome_corr"),
               "actor_entropy_norm": stats.get("actor_entropy_norm"),
               "actor_p_top": stats.get("actor_p_top"),
               "actor_by_type": stats.get("actor_by_type"),
               # PRE-CLIP gradient norm per optimiser step (mean/p50/p90/max, share clipped). The
               # draft land net ran far over its clip EVERY generation and its log never said so;
               # the update direction was noise from rare 1/mu terms.
               "grad_norm_preclip": stats.get("grad_norm_preclip"),
               # *** THE SERVE JVM'S LEAK GUARD (LeakProbe). *** Games still reachable after a GC
               # with none running, before and after clearing every known cache, the game/eval
               # threads still alive, and post-GC heap. A serve JVM once filled its heap over a
               # long run with none of these visible; here a nonzero AFTER is a holder
               # outside every listed cache and must be found before trusting a long run.
               "live_games": _int_or_none(done_props.get("live_games")),
               "live_games_after_clear": _int_or_none(done_props.get("live_games_after_clear")),
               "live_threads": _int_or_none(done_props.get("live_threads")),
               "heap_mb": int(done_props.get("heap_used_mb", 0)),
               # An optimiser that silently failed to restore looks exactly like one that
               # restored: the losses stay plausible either way. So it is reported, not assumed.
               "optimizer": stats.get("optimizer", "?"),
               # --ppo-clip: clip fraction, approximate KL and |A| on the policy's own rows; the critic's fit
               "ppo": stats.get("ppo"),
               "critic_fit": stats.get("critic_fit"),
               # The Forge half, journalled so a silently-skipped second pass is visible. A missing
               # --forge-corpus, a path that does not exist, or a batch that wrote nothing all look
               # identical in every other field on this line.
               # --rollouts: what the deviations did (share that changed the winner, alt better/worse,
               # per type), and whether the update now points the decisive pairs the right way.
               "rollout": stats.get("rollout"),
               "rollout_pointing_right": stats.get("decisive_rows_pointing_right"),
               "rollout_value_fit": stats.get("value_fit"),
               "forge_rows": stats.get("forge_rows", 0),
               "forge_steps": stats.get("forge_steps", 0),
               "forge_abs_adv": stats.get("forge_abs_adv"),
               # *** THE OUTER LOOP'S PROGRESS, which this journal has never recorded. ***
               # entropy, value_loss and |adv| are all INNER-loop diagnostics: they look the same
               # at a converged fixed point as they do mid-run. Distance to the anchor is what says
               # whether the two-timescale process is still going anywhere, and its absence is why
               # "stalled or converged?" stayed open for 46 generations.
               "kl_to_anchor": stats.get("mean_KL_paid"),
               # *** alpha AT THE END OF THIS GENERATION. *** A run whose every generation
               # reads 1.0 has an inert two-timescale reference that hard-swaps at each
               # anchor -- which is what m19_v2 did for nine generations before anyone looked.
               "phase": stats.get("phase"), "alpha": stats.get("alpha"),
               # The solver's value net after this generation's refit: held-out MSE overall and
               # by source (this generation's games vs the Forge batch) -- drift shows here.
               "solver_value": (Path(args.solver_value).name if args.solver_value else None),
               "solver_value_fit": sv_fit,
               "total_s": round(time.perf_counter() - t0, 1)}

        # EVALUATE THE NET THAT JUST BECAME THE REFERENCE, plus generation 0 as the baseline.
        # NEVER DURING THE VALUE-ONLY WARM-UP. The policy has had no gradient at all, so its argmax
        # is an arbitrary CONSTANT: greedy play does nothing, every game runs to the turn cap
        # (several times a trained policy's game length), and the score is +0.0000 by
        # construction. It is not a baseline, and it is the most expensive eval in
        # the run.
        do_eval = ((is_anchor_gen or (gen == 0 and args.warmup_iters == 0)) if args.eval_on_anchor
                   else bool(args.eval_every) and gen % args.eval_every == 0)
        if gen < args.warmup_iters:
            do_eval = False
        rec["anchor_update"] = is_anchor_gen
        if do_eval:
            dg = gen if args.eval_deals_gen is None else args.eval_deals_gen
            rec["eval"] = evaluate(server, gen, args, seed=args.seed + 7919 * dg,
                                   weights=WEIGHTS)

        if args.log_openers:
            rec["openers_logged"] = log_openers_safe(corpus, args.run, "%sg%03dsp" % (args.run, gen),
                                                     rollouts=args.rollouts > 0)
        history.append(rec)
        with journal.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)   # or a redirect block-buffers the run

        # *** THE NEWEST CORPUS SURVIVES UNTIL THE NEXT GENERATION REPLACES IT (user decision). ***
        # This used to delete the corpus the moment its generation finished training, which is why a
        # generation run specifically to COLLECT combat pairs threw all of them away: the pairs live in
        # <corpus>/rollouts.tsv. Deleting the PREVIOUS one instead bounds the disk at two corpora just the
        # same, while leaving the latest generation's rows there to train the solver's ranker on, diagnose a
        # bad number with, or re-read after the fact -- none of which can be done from a deleted directory.
        prev = ROOT / "data" / "az" / ("c_%s_g%03d" % (args.run, gen - 1))
        keep_prev = args.keep_corpora or (args.keep_every > 0 and (gen - 1) % args.keep_every == 0)
        if gen > 0 and not keep_prev:
            shutil.rmtree(prev, ignore_errors=True)
            for fc in forge_corpora:
                shutil.rmtree(fc, ignore_errors=True)
        prev_ck = ck

    print("\n=== run %s ===" % args.run)
    print("%-5s %-13s %-9s %-9s %-9s %-7s %s"
          % ("gen", "mode", "entropy", "|adv|", "value", "anchor?", "paired"))
    def num(x):
        # rollout mode journals None for entropy / value loss (it trains neither); this table used to
        # crash the run's last line on them, after every generation had already finished.
        return "%-9.4f" % x if isinstance(x, (int, float)) else "%-9s" % "-"

    for r in history:
        ev = r.get("eval", {})
        print("%-5d %-13s %s %s %s %-7s %s"
              % (r["gen"], r["mode"], num(r.get("entropy_norm")), num(r.get("mean_abs_adv")),
                 num(r.get("value_loss")), "ANCHOR" if r.get("anchor_update") else "",
                 ev.get("paired_score", "")))


if __name__ == "__main__":
    main()
