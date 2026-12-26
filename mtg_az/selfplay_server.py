"""Drive ONE long-lived self-play JVM, batch after batch.

*** WHY: A LAUNCH IS EXPENSIVE NEXT TO THE PLAY A BATCH BUYS. ***
Forge's card database plus class loading and JIT are paid again on every launch, and a tiny run is
almost all launch. A training run with periodic mirrored evaluations launches dozens of times, and
for a short eval leg the launch is a large share of the leg.

*** THE ONE-SHOT LAUNCHER IS STILL THE ONE FOR MEASUREMENT. *** MyRandom is JVM-global, so a
reused JVM makes each batch depend on the ones before it. That dependence is exactly what a
measurement run must not have: a clean one-shot run is bit-reproducible, which is what lets a
corpus diff replace an A/B. A training loop does not need reproducibility across generations and
should not pay 5.6 minutes for it.

*** THE WEIGHT RELOAD IS VERIFIED, NOT ASSUMED. *** A reload that silently no-ops is the worst
failure available here: the actor keeps playing an old policy while training losses improve, and
nothing raises. Java digests the bytes it actually read and returns them; `batch()` refuses any
result whose digest is not the file it was told to load.

The handshake is two files and an atomic rename, because a polling reader must never see a
half-written command.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import time
from pathlib import Path

from tools import jvm


class SelfPlayServer:
    """A persistent SelfPlay JVM. One log file for the run; each batch reads its own slice."""

    def __init__(self, repo: Path, name: str, serve_dir: Path, deck_list: Path | None,
                 threads: int, xmx: str, extra_flags: str = ""):
        self.repo = Path(repo)
        self.name = name
        self.dir = Path(serve_dir)
        self.deck_list = deck_list
        self.threads = threads
        self.xmx = xmx
        self.extra_flags = extra_flags
        self.log = self.repo / "logs" / (name + ".log")
        self.proc_pid: int | None = None
        self._offset = 0            # bytes of the shared log already consumed

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        for stale in ("cmd.properties", "done.properties"):
            (self.dir / stale).unlink(missing_ok=True)
        # *** WAIT FOR THE LOG'S LAST HOLDER. *** A fresh JVM per batch means stop() then start(); on Windows the
        # previous server's log can still be held open for a moment after its process is gone, and an unlink then
        # fails with WinError 32 and kills the loop between generations. Retry briefly, then fail loudly.
        for attempt in range(60):
            try:
                self.log.unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt == 59:
                    raise
                time.sleep(0.5)
        # *** -Daz.autopilot=1 IS WHAT MAKES A FORGE SEAT ACTUALLY FORGE. ***
        # -Daz.forgeai alone delegates COMBAT ONLY; the spell path falls through to the
        # in-process decider, so the NET plays spells for the "Forge" seat and an evaluation
        # becomes the same policy on both sides differing only on combat -- a "vs Forge"
        # number that is really an ablation. AUTOPILOT is a static final read once at
        # class load, so it must be set at JVM START, not per batch -- and it is safe to set
        # unconditionally because the gate also requires isForgeAiSession(), which is false
        # for every seat during ordinary self-play.
        # tools.jvm owns the launch (runtime, Forge home as the cwd, classpath, argfile); the JVM is detached and its
        # output goes to logs/<name>.log and .err, never through a pipe this process would have to drain.
        self.proc_pid = jvm.launch_selfplay(
            self.name, repo=self.repo, games=1, seed=1, xmx=self.xmx, serve=str(self.dir), detach=True,
            extra_flags="-Daz.threads=%d -Daz.autopilot=1 %s" % (self.threads, self.extra_flags),
            deck_list=str(self.deck_list) if self.deck_list is not None else "")
        self._await_line("SERVE MODE", what="server startup", timeout=180)
        self._offset = self.log.stat().st_size

    def stop(self) -> None:
        if self.proc_pid is None:
            return
        try:
            self._write_cmd({"quit": "true"})
            deadline = time.time() + 30
            while time.time() < deadline and self._alive():
                time.sleep(0.2)
        finally:
            if self._alive():
                subprocess.run(["powershell", "-Command",
                                "Stop-Process -Id %d -Force" % self.proc_pid],
                               capture_output=True)
            self.proc_pid = None

    def _alive(self) -> bool:
        r = subprocess.run(
            ["powershell", "-Command",
             "if (Get-Process -Id %d -ErrorAction SilentlyContinue) {'y'} else {'n'}"
             % self.proc_pid], capture_output=True, text=True)
        return "y" in (r.stdout or "")

    # ------------------------------------------------------------------ one batch

    def batch(self, games: int, seed: int, corpus: Path, weights: Path | None,
              forgeai: int | None = None, weights_b: Path | None = None,
              temp: float = 1.0, timeout: float | None = 3600,
              dealrepeat: int = 1,
              forgecombat: int | None = None,
              forgespells: int | None = None,
              graftp: float = 1.0,
              solvercombat: int | None = None,
              solvervalue: Path | None = None,
              rollout: int = 0, rolltopk: int = 3,
              rollminp: float = 0.02, rollskip: str = "mulligan", rolltrunc: int = 0, rollaim: float = 0.0,
              solvermull: int | None = None, solverdiscard: int | None = None,
              mullgate: bool = False, mullhead: Path | None = None,
              mullheadseat: int | None = None, rolldecided: tuple | None = None, rollforce: str = "",
              pairoffset: int = 0, dealindices: str = "",
              mullheadb: Path | None = None, resume: bool = False,
              extra_spec: dict | None = None) -> tuple[dict, str]:
        """Play one batch. Returns (done properties, the log text this batch produced).

        `resume` (rollout batches): the corpus directory may already hold this batch's checkpointed games, and the
        JVM continues from them (SelfPlay.ResumeState) instead of starting empty. The caller owns deciding that
        the directory really is THIS batch's (tools/rnad_loop.py stamps each request).

        `weights_b` puts a DIFFERENT net on seat 1 -- an arena match. Its digest is verified the
        same way as seat 0's, because a match between two checkpoints is worthless if one of them
        silently failed to load, and the symptom would be a plausible score rather than an error.
        """
        # *** EVERY PATH HANDED TO THE JVM MUST BE ABSOLUTE. *** Its working directory is Forge
        # home, not the repo, because FModel resolves res/ against the process cwd. A relative
        # weights path therefore fails inside Net.load with NoSuchFileException on the MAIN thread,
        # which kills the server rather than failing the batch -- the caller then sees "the server
        # died", three layers from the cause.
        corpus = Path(corpus).resolve()
        if weights is not None:
            weights = Path(weights).resolve()
        if weights_b is not None:
            weights_b = Path(weights_b).resolve()
        for label, f in (("weights", weights), ("weights_b", weights_b)):
            if f is not None and not f.exists():
                raise SystemExit("%s does not exist: %s" % (label, f))
        if resume:
            corpus.mkdir(parents=True, exist_ok=True)
        else:
            if corpus.exists():
                raise SystemExit("corpus %s already exists; refusing to append to a previous "
                                 "generation's rows" % corpus)
            corpus.mkdir(parents=True)
        # weights None: no seat is the net's (every seat Forge's AI or random play); the JVM then loads no net and
        # reports the digest "none", which is what is checked
        want_sha = "none" if weights is None else _sha256(weights)
        spec = {"games": str(games), "seed": str(seed),
                **({"resume": "true"} if resume else {}),
                "corpus": str(corpus).replace("\\", "/"),
                "weights": "none" if weights is None else str(weights).replace("\\", "/")}
        if forgeai is not None:
            spec["forgeai"] = str(forgeai)
        spec["temp"] = repr(float(temp))
        if dealrepeat > 1:
            spec["dealrepeat"] = str(int(dealrepeat))
        if pairoffset:
            spec["pairoffset"] = str(int(pairoffset))   # game gi plays pairing (offset + gi) % n (SelfPlay)
        if forgecombat is not None:
            spec["forgecombat"] = str(int(forgecombat))   # Forge declares combat for this NET seat
        if forgespells is not None:
            spec["forgespells"] = str(int(forgespells))   # Forge answers this NET seat's spells
        if solvercombat is not None:
            spec["solvercombat"] = str(int(solvercombat))   # the combat SOLVER declares for this net seat (2 = both)
        if solvervalue is not None:
            sv = Path(solvervalue).resolve()                # absolute: the JVM's cwd is Forge home
            if not sv.exists():
                raise SystemExit("solvervalue does not exist: %s" % sv)
            spec["solvervalue"] = str(sv).replace("\\", "/")   # the solver ranks with this value net
        if graftp < 1.0:
            spec["graftp"] = repr(float(graftp))   # each grafted decision to Forge w.p. graftp
        if solvermull is not None:
            spec["solvermull"] = str(int(solvermull))       # HandSolver mulligans for this net seat (2 = both)
        if mullgate:
            spec["mullgate"] = "true"   # HandSolver prints the mulligan gates and defers every decision
        if mullhead is not None and mullheadseat is not None:
            mh = Path(mullhead).resolve()
            if not mh.exists():
                raise SystemExit("mullhead does not exist: %s" % mh)
            spec["mullhead"] = str(mh).replace("\\", "/")   # MulliganHead export (tools/export_mulligan_v2.py)
            spec["mullheadseat"] = str(int(mullheadseat))
            if mullheadb is not None:
                # seat 1's own head, for a match between two generations' pilots (SelfPlay "mullheadb")
                mb = Path(mullheadb).resolve()
                if not mb.exists():
                    raise SystemExit("mullheadb does not exist: %s" % mb)
                spec["mullheadb"] = str(mb).replace("\\", "/")
        if solverdiscard is not None:
            spec["solverdiscard"] = str(int(solverdiscard))  # HandSolver discards for this net seat
        if dealindices:
            spec["dealindices"] = dealindices   # game gi replays deal dealindices[gi] of a full batch (SelfPlay)
        if rollout > 0:
            # K single-deviation replays per greedy base game; the JVM writes <corpus>/rollouts.tsv
            spec["rollout"] = str(int(rollout))
            spec["rolltopk"] = str(int(rolltopk))
            if rolltrunc:
                spec["rolltrunc"] = str(int(rolltrunc))   # replays stop at the label horizon (SelfPlay)
            if rollaim:
                spec["rollaim"] = repr(float(rollaim))    # replays aimed at one-ply spell disagreements (SelfPlay)
            spec["rollminp"] = repr(float(rollminp))
            spec["rollskip"] = rollskip
            if rollforce:
                spec["rollforce"] = rollforce
            if rolldecided is not None:
                # (weight, |V| threshold, game-position threshold): down-weight decided positions
                spec["rolldecidedw"], spec["rolldecidedv"], spec["rolldecidedpos"] = (repr(float(x)) for x in rolldecided)
        # Mode keys the JVM reads by name that this signature does not spell out (e.g. branch pairs: branchsrc,
        # branchplan -- tools/branch_pairs.py). Paths must already be absolute, as everywhere above.
        for k, v in (extra_spec or {}).items():
            spec[str(k)] = str(v).replace("\\", "/")
        want_sha_b = want_sha
        if weights_b is not None:
            spec["weights_b"] = str(weights_b).replace("\\", "/")
            want_sha_b = _sha256(weights_b)
        done_file = self.dir / "done.properties"
        done_file.unlink(missing_ok=True)
        start_offset = self.log.stat().st_size if self.log.exists() else self._offset
        self._write_cmd(spec)

        # timeout None = no limit: a dead JVM is caught by _alive() below, a stuck game by its own cap in the JVM.
        deadline = time.time() + timeout if timeout else float("inf")
        while not done_file.exists():
            if time.time() > deadline:
                raise SystemExit("self-play batch timed out after %.0f s; see %s"
                                 % (timeout, self.log))
            if not self._alive():
                raise SystemExit("the self-play server died mid-batch; see %s and %s"
                                 % (self.log, self.log.with_suffix(".err")))
            time.sleep(0.2)
        done = _read_properties(done_file)
        done_file.unlink(missing_ok=True)

        got_b = done.get("weights_b_sha256", "")
        if weights_b is not None and got_b != want_sha_b:
            raise SystemExit(
                "SEAT 1 DID NOT LOAD THE WEIGHTS IT WAS GIVEN.\n"
                "  asked for %s (sha256 %s)\n  it reports  sha256 %s\n"
                "An arena match between two checkpoints is worthless if one of them silently "
                "failed to load: the score would look plausible rather than raise."
                % (weights_b, want_sha_b[:16], got_b[:16]))
        got = done.get("weights_sha256", "")
        if got != want_sha:
            raise SystemExit(
                "THE ACTOR DID NOT LOAD THE WEIGHTS IT WAS GIVEN.\n"
                "  asked for %s (sha256 %s)\n  it reports  sha256 %s\n"
                "A stale reload is silent: the actor keeps playing an old policy while training "
                "losses improve, and pi/mu then measures two different nets."
                % (weights, want_sha[:16], got[:16]))

        with self.log.open("r", errors="replace") as f:
            f.seek(start_offset)
            text = f.read()
        self._offset = self.log.stat().st_size
        return done, text

    # ------------------------------------------------------------------ plumbing

    def _write_cmd(self, spec: dict) -> None:
        tmp = self.dir / "cmd.properties.tmp"
        tmp.write_text("".join("%s=%s\n" % (k, v) for k, v in spec.items()))
        tmp.replace(self.dir / "cmd.properties")    # atomic; a poller never sees a partial file

    def _await_line(self, needle: str, what: str, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.log.exists() and needle in self.log.read_text(errors="replace"):
                return
            if not self._alive():
                err = self.log.with_suffix(".err")
                raise SystemExit("%s failed:\n%s" % (
                    what,
                    err.read_text(errors="replace")[-3000:] if err.exists() else "(no stderr)"))
            time.sleep(0.3)
        raise SystemExit("%s did not report %r within %.0f s" % (what, needle, timeout))


def _sha256(f: Path) -> str:
    h = hashlib.sha256()
    with Path(f).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_properties(f: Path) -> dict:
    """java.util.Properties.store escapes ':' and '\\' -- undo that for the paths it writes."""
    out = {}
    for line in Path(f).read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().replace("\\:", ":").replace("\\\\", "\\")
    return out
