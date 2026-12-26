package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * *** EVERY GAME IS RECORDED AS IT FINISHES, SO A KILLED DRAFT STEP RESUMES. ***
 *
 * <p>The draft step is long, and an all-or-nothing step means killing it (say, to install a faster JVM) throws away
 * every game played, so an optimisation has to wait for a generation boundary. The DECKS are never the expensive
 * part -- drafting and building every pod is quick, is a pure function of the pod seed, and DraftPlay already writes
 * every pool and decklist out before the first game (DraftPlay.dumpPods). The GAMES are the cost, so the games
 * are what this records: one line each, appended and flushed as they come in.
 *
 * <p>Two kinds of line, because a rollout pod's work is a base game AND the replays paired against it:
 * <pre>
 *   b  pod  gi  winner  decks                     one base game, winner in GAME seats (-1 undecided)
 *   p  pod  gi  seat  idx  how  adv  advOut  pairs  ident  undec  decks    one (deviation, base game) DECISION
 * </pre>
 * {@code decks} is the pod's DECK FINGERPRINT (DraftRollout.podFingerprint), also stored in every sidecar record.
 * *** A RECORD COUNTS ONLY FOR THE DECKS IT WAS PLAYED WITH. *** A resumed step re-drafts and re-builds every pod,
 * and a pod can come out with different decks; restoring its games and decisions by (pod, gi) alone then pairs one
 * set of decks' results with another set's decklists, corpora and deviations -- wrong training labels that look
 * like normal ones. So a record whose fingerprint differs from its rebuilt pod's (or that has none) is dropped and
 * that game is played again.
 * The pair line records the decision even when no replay was played ("unseen": the changed card could not be seen
 * in that game; "undecided": the base game never finished), because that is what makes a base game's work
 * COUNTABLE. On restart the deviations are rebuilt -- deterministic from the pod seed -- and a base game may be
 * skipped exactly when its winner is recorded and its recorded decisions equal the number of deviations that
 * involve it, which is pure (pod, seat) arithmetic (DraftRollout's {@code involves}). Everything already scored is
 * added straight back into its deviation, so only genuinely missing games are replayed.
 *
 * <p>A deviation's id is its index in construction order within (pod, seat): {@code deviationsFor} is
 * deterministic, so the same index names the same deviation in the resumed run. A torn final line -- the kill can
 * land mid-write -- is dropped on load, which costs one replayed game and never a wrong one.
 */
final class ResumeLog {

    private static final Object LOCK = new Object();

    /** Opened at the first record, continued across relaunches (no header), flushed on every write. */
    private static AppendLog out;

    /** The binary sidecar holding each base game's fingerprint, decision trace and exposure mask. */
    private static java.io.DataOutputStream bin;

    private ResumeLog() {
    }

    /** Beside the deviations (-Daz.rolloutout), so it is on wherever rollouts write. */
    static Path path() {
        final String o = Job.str("rolloutout", "");
        return o.isEmpty() ? null : Paths.get(o + ".resume.tsv");
    }

    /** One base game's outcome. */
    static final class Base {
        final int winner;
        final long decks;           // the pod's deck fingerprint when it was played; 0 = not recorded
        int decisions;              // pair decisions recorded against this game

        Base(int winner, long decks) {
            this.winner = winner;
            this.decks = decks;
        }
    }

    /**
     * *** A BASE GAME'S FULL RESULT, SO IT IS NEVER RE-RUN. *** Scoring a replay needs its base game's FINGERPRINT
     * (where the two games diverged), EXPOSURE mask (could the changed card be seen) and DECISION TRACE (the graded
     * value advantage) -- which live only in memory, so without this a base game that still owed even one pair would
     * be replayed in full. These three arrays are small per game and are appended to a binary sidecar as each game
     * finishes; restoring them makes a recorded base game free, and the resume costs only the games actually in
     * flight when the kill landed.
     */
    static final class Full {
        int winner;
        int turns;
        long[] fp;
        float[][] dec;
        boolean[][] seen;
        /** -Daz.rolloutboard: each game seat's shown colours and the match evidence game 1 left (OppEstimate), so a
         *  restored base game's match can still be played. Null on a record written without them. */
        int[] shown;
        String matchEvidence;
        /** The pod's deck fingerprint when it was played; 0 on a record written without one. */
        long decks;
    }

    /** One (deviation, base game) decision: what happened, and what it added to the deviation. */
    static final class Pair {
        int pod;
        int gi;
        int seat;
        int idx;
        String how = "";            // s scored | i identical | u unseen | d undecided
        double adv;
        double advOut;
        int pairs;
        int identical;
        int undecided;
        long decks;                 // the pod's deck fingerprint; 0 = not recorded
    }

    static final class Log {
        final Map<Long, Base> bases = new HashMap<>();
        final Map<Long, Full> fulls = new HashMap<>();
        final List<Pair> pairs = new ArrayList<>();

        boolean isEmpty() {
            return bases.isEmpty() && pairs.isEmpty() && fulls.isEmpty();
        }

        static long key(int pod, int gi) {
            return ((long) pod << 32) | (gi & 0xFFFFFFFFL);
        }
    }

    static Log load() {
        final Log log = new Log();
        final Path p = path();
        if (p == null || !Files.exists(p)) {
            return log;
        }
        final List<String> lines;
        try {
            lines = Files.readAllLines(p, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new RuntimeException("resume log " + p + " is unreadable", e);
        }
        for (final String ln : lines) {
            final String[] f = ln.split("\t", -1);
            try {
                if ((f.length == 4 || f.length == 5) && "b".equals(f[0])) {
                    log.bases.put(Log.key(Integer.parseInt(f[1]), Integer.parseInt(f[2])),
                            new Base(Integer.parseInt(f[3]), f.length == 5 ? Long.parseLong(f[4]) : 0L));
                } else if ((f.length == 11 || f.length == 12) && "p".equals(f[0])) {
                    final Pair q = new Pair();
                    q.pod = Integer.parseInt(f[1]);
                    q.gi = Integer.parseInt(f[2]);
                    q.seat = Integer.parseInt(f[3]);
                    q.idx = Integer.parseInt(f[4]);
                    q.how = f[5];
                    q.adv = Double.parseDouble(f[6]);
                    q.advOut = Double.parseDouble(f[7]);
                    q.pairs = Integer.parseInt(f[8]);
                    q.identical = Integer.parseInt(f[9]);
                    q.undecided = Integer.parseInt(f[10]);
                    q.decks = f.length == 12 ? Long.parseLong(f[11]) : 0L;
                    log.pairs.add(q);
                }
            } catch (RuntimeException e) {
                // expected: the torn last line a kill leaves: that game replays
                Failures.expected("ResumeLog.load.tornLine", e);
                continue;                 // a torn line: that game replays
            }
        }
        for (final Pair q : log.pairs) {
            final Base b = log.bases.get(Log.key(q.pod, q.gi));
            if (b != null) {
                b.decisions++;
            }
        }
        log.fulls.putAll(loadFulls());
        return log;
    }

    static void base(int pod, int gi, int winner, long decks) {
        write("b\t" + pod + "\t" + gi + "\t" + winner + "\t" + decks + "\n");
    }

    private static Path binPath() {
        final Path p = path();
        if (p == null) {
            return null;
        }
        // Strip only the TRAILING .tsv. String.replace(".tsv", ".bin") replaces EVERY occurrence, which turns
        // "deviations.tsv.resume.tsv" into "deviations.bin.resume.bin" -- a name the loop's own preservation glob
        // (deviations.tsv.resume.*) does not match, so the sidecar is silently dropped on every restart and the
        // restore finds nothing.
        final String n = p.getFileName().toString();
        return p.resolveSibling((n.endsWith(".tsv") ? n.substring(0, n.length() - 4) : n) + ".bin");
    }

    /** The binary sidecar: one base game's whole Result, appended and flushed as the game finishes. */
    static void baseFull(int pod, int gi, int winner, int turns, long[] fp, float[][] dec, boolean[][] seen,
                         int[] shown, String matchEvidence, long decks) {
        final Path p = binPath();
        if (p == null) {
            return;
        }
        synchronized (LOCK) {
            try {
                if (bin == null) {
                    if (p.getParent() != null) {
                        Files.createDirectories(p.getParent());
                    }
                    bin = new java.io.DataOutputStream(new java.io.BufferedOutputStream(
                            Files.newOutputStream(p, StandardOpenOption.CREATE, StandardOpenOption.APPEND), 1 << 16));
                }
                bin.writeInt(pod);
                bin.writeInt(gi);
                bin.writeInt(winner);
                bin.writeInt(turns);
                bin.writeInt(fp == null ? -1 : fp.length);
                for (int i = 0; fp != null && i < fp.length; i++) {
                    bin.writeLong(fp[i]);
                }
                // *** A ROW CAN BE NULL, NOT JUST THE ARRAY. *** These are ragged per-decision arrays and a
                // decision with nothing recorded leaves a null row, so null-checking only the outer array
                // throws inside the write. An NPE here kills the rollout task, and if the pool is not shut
                // down on that path its non-daemon workers keep the JVM alive -- it presents as a hang.
                // A row length of -1 means null, which loadFulls mirrors; no existing file can contain one.
                bin.writeInt(dec == null ? -1 : dec.length);
                for (int i = 0; dec != null && i < dec.length; i++) {
                    bin.writeInt(dec[i] == null ? -1 : dec[i].length);
                    for (int k = 0; dec[i] != null && k < dec[i].length; k++) {
                        bin.writeFloat(dec[i][k]);
                    }
                }
                bin.writeInt(seen == null ? -1 : seen.length);
                for (int i = 0; seen != null && i < seen.length; i++) {
                    bin.writeInt(seen[i] == null ? -1 : seen[i].length);
                    for (int k = 0; seen[i] != null && k < seen[i].length; k++) {
                        bin.writeBoolean(seen[i][k]);
                    }
                }
                if (shown != null) {
                    bin.writeInt(MATCH);    // optional block, tagged, so records written without it still load
                    bin.writeInt(shown[0]);
                    bin.writeInt(shown[1]);
                    bin.writeUTF(matchEvidence == null ? "" : matchEvidence);
                }
                bin.writeInt(DECKS);        // optional block, tagged, like MATCH
                bin.writeLong(decks);
                bin.writeInt(END);          // a record ends with a sentinel, so a TORN tail is detectable on load
                bin.flush();
            } catch (IOException e) {
                throw new RuntimeException("cannot append to the resume sidecar " + p, e);
            }
        }
    }

    private static final int END = 0x5A5AF00D;
    private static final int MATCH = 0x5A5AB003;
    private static final int DECKS = 0x5A5AD3C5;

    private static Map<Long, Full> loadFulls() {
        final Map<Long, Full> out = new HashMap<>();
        final Path p = binPath();
        if (p == null || !Files.exists(p)) {
            return out;
        }
        try (java.io.DataInputStream in = new java.io.DataInputStream(
                new java.io.BufferedInputStream(Files.newInputStream(p), 1 << 16))) {
            while (true) {
                final int pod;
                try {
                    pod = in.readInt();
                } catch (java.io.EOFException done) {
                    break;
                }
                final int gi = in.readInt();
                final Full f = new Full();
                f.winner = in.readInt();
                f.turns = in.readInt();
                final int fpn = in.readInt();
                if (fpn >= 0) {
                    f.fp = new long[fpn];
                    for (int i = 0; i < fpn; i++) {
                        f.fp[i] = in.readLong();
                    }
                }
                final int dn = in.readInt();
                if (dn >= 0) {
                    f.dec = new float[dn][];
                    for (int i = 0; i < dn; i++) {
                        final int rn = in.readInt();    // -1 == the row was null when written
                        if (rn < 0) {
                            continue;
                        }
                        final float[] row = new float[rn];
                        for (int k = 0; k < rn; k++) {
                            row[k] = in.readFloat();
                        }
                        f.dec[i] = row;
                    }
                }
                final int sn = in.readInt();
                if (sn >= 0) {
                    f.seen = new boolean[sn][];
                    for (int i = 0; i < sn; i++) {
                        final int rn = in.readInt();    // -1 == the row was null when written
                        if (rn < 0) {
                            continue;
                        }
                        final boolean[] row = new boolean[rn];
                        for (int k = 0; k < rn; k++) {
                            row[k] = in.readBoolean();
                        }
                        f.seen[i] = row;
                    }
                }
                int tag = in.readInt();
                if (tag == MATCH) {
                    f.shown = new int[]{in.readInt(), in.readInt()};
                    f.matchEvidence = in.readUTF();
                    tag = in.readInt();
                }
                if (tag == DECKS) {
                    f.decks = in.readLong();
                    tag = in.readInt();
                }
                if (tag != END) {
                    break;                  // torn or corrupt from here on: those games simply replay
                }
                out.put(Log.key(pod, gi), f);
            }
        } catch (IOException e) {
            // expected: the truncated tail a kill leaves mid-write: the results that parsed are kept
            Failures.expected("ResumeLog.loadFulls.tornTail", e);
            // a truncated tail is expected -- the kill can land mid-write. Keep whatever parsed cleanly.
            System.out.println("resume sidecar ends early (" + e + "); keeping " + out.size() + " full results");
        }
        return out;
    }

    static void pair(int pod, int gi, int seat, int idx, String how,
                     double adv, double advOut, int pairs, int identical, int undecided, long decks) {
        write("p\t" + pod + "\t" + gi + "\t" + seat + "\t" + idx + "\t" + how + "\t"
                + String.format("%.6f\t%.6f", adv, advOut) + "\t" + pairs + "\t" + identical + "\t"
                + undecided + "\t" + decks + "\n");
    }

    private static void write(String line) {
        final Path p = path();
        if (p == null) {
            return;
        }
        synchronized (LOCK) {
            if (out == null) {
                out = AppendLog.at(p).createParent().onFail(e -> {
                    throw new RuntimeException("cannot append to the resume log " + p, e);
                }).lazy();
            }
            out.raw(line);            // flushed: a buffered record is a game replayed for nothing
        }
    }

    /** Drop the log once the generation's corpus is written: a stale log would skip the NEXT generation's games. */
    static void clear() {
        final Path p = path();
        if (p == null) {
            return;
        }
        synchronized (LOCK) {
            try {
                if (out != null) {
                    out.close();
                    out = null;
                }
                if (bin != null) {
                    bin.close();
                    bin = null;
                }
                Files.deleteIfExists(p);
                final Path b = binPath();
                if (b != null) {
                    Files.deleteIfExists(b);
                }
            } catch (IOException e) {
                throw new RuntimeException("cannot clear the resume log " + p, e);
            }
        }
    }
}
