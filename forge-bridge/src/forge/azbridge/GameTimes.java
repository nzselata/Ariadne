package forge.azbridge;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * *** PER-GAME WALL TIMES, SO STRAGGLERS CAN BE SEEN. *** A generation's wall is set by its phase TAILS -- the last
 * slow games of a phase run on a few threads while the rest idle at the barrier -- and nothing recorded a game's own
 * duration: a 300 s game and its idle threads were visible only as a lower games/s. Every harness game appends one
 * line (phase, label, thread, start/end seconds from {@link #reset}, turns, decisions, winner); {@link #write} drains
 * them to a TSV beside the run's output (SelfPlay: corpus/games.tsv; DraftRollout: deviations.tsv.games.tsv).
 *
 * <p>A game still running at SLOW_MS (far longer than a normal game) prints its turn/phase, battlefield and
 * sampled stacks ({@link #dumpSlow}), at most 30 per JVM.
 */
final class GameTimes {

    static final long SLOW_MS = 30_000L;
    private static final AtomicInteger DUMPS_LEFT = new AtomicInteger(30);
    private static volatile long origin = System.nanoTime();
    private static final ConcurrentLinkedQueue<String> LINES = new ConcurrentLinkedQueue<>();

    private GameTimes() {
    }

    /** Start a new timeline (a batch of a long-lived serve JVM); drops anything not yet written. */
    static void reset() {
        LINES.clear();
        closeStream();
        origin = System.nanoTime();
    }

    private static final String HEADER =
            "phase\tlabel\tthread\tstart_s\tend_s\tturns\tdecisions\twinner\tseed\tdecks\tcorpus_game\n";
    private static AppendLog stream;

    /**
     * *** ONE LINE PER GAME, ON DISK AS THE GAME ENDS (CLAUDE.md: everything dumps results as they arrive). ***
     * The table used to be drained to a file only at the end of the batch, so a killed batch left none of its games'
     * timings. {@code append} continues a resumed batch's file (its header is already there).
     */
    static synchronized void stream(Path p, boolean append) {
        closeStream();
        try {
            // an existing file is continued even when empty (only a missing one gets the header); a failed line is
            // counted and kept in memory for write() (streamLine)
            stream = AppendLog.at(p).header(HEADER).resume(append).headerIntoEmpty(false).onFail(e -> {
                Failures.fail("GameTimes.streamLine", e);
                System.out.println("[gametimes] write failed: " + e);
            }).open();
        } catch (java.io.IOException e) {
            Failures.fail("GameTimes.stream", e);
            System.out.println("[gametimes] could not open " + p + ": " + e);
            stream = null;
        }
    }

    private static synchronized void closeStream() {
        if (stream != null) {
            try {
                stream.close();
            } catch (java.io.IOException ignored) {
                Failures.fail("GameTimes.closeStream", ignored);
                // every line already written was flushed as it was written
            }
            stream = null;
        }
    }

    private static synchronized boolean streamLine(String ln) {
        return stream != null && stream.line(ln);
    }

    /**
     * One game. {@code seed} and {@code decks} make it REPLAYABLE ALONE (the user: "record the game seed!"): the
     * game seed plus the two decks as passed to GameSession (deck files, or the dump written by {@link #saveDecks}).
     */
    static void record(String phase, String label, long t0, long t1, int turns, int decisions, int winner,
                       long seed, String decks) {
        record(phase, label, t0, t1, turns, decisions, winner, seed, decks, -1);
    }

    /**
     * @param corpusGame the game's id in the corpus (the `game` column), or -1 when it wrote no rows. It is NOT the
     *                   label's index: the corpus numbers games in the order they START across threads, so this is
     *                   the only link from a corpus row to its decks and seed.
     */
    static void record(String phase, String label, long t0, long t1, int turns, int decisions, int winner,
                       long seed, String decks, int corpusGame) {
        final String ln = phase + '\t' + label + '\t' + Thread.currentThread().getName() + '\t'
                + String.format("%.3f\t%.3f", (t0 - origin) / 1e9, (t1 - origin) / 1e9) + '\t'
                + turns + '\t' + decisions + '\t' + winner + '\t' + seed + '\t' + decks + '\t'
                + (corpusGame >= 0 ? Integer.toString(corpusGame) : "");
        if (!streamLine(ln)) {
            LINES.add(ln);
        }
    }

    /** Write a slow game's two decks beside the dumps (seat 0 = on the play), for a standalone replay. */
    static String saveDecks(String label, forge.deck.Deck d0, forge.deck.Deck d1) {
        try {
            final java.nio.file.Path dir = DraftPlay.dumpDir();
            final String safe = label.replaceAll("[^A-Za-z0-9._-]", "_");
            final java.io.File f0 = dir.resolve("slow_" + safe + "_p0.dck").toFile();
            final java.io.File f1 = dir.resolve("slow_" + safe + "_p1.dck").toFile();
            forge.deck.io.DeckSerializer.writeDeck(d0, f0);
            forge.deck.io.DeckSerializer.writeDeck(d1, f1);
            return f0 + ";" + f1;
        } catch (Exception e) {
            Failures.fail("GameTimes.saveDecks", e);
            return "(decks not saved: " + e + ")";
        }
    }

    /** End of a batch: a streamed table is closed (already complete on disk); otherwise the lines are drained. */
    static void write(Path p) {
        synchronized (GameTimes.class) {
            if (stream != null) {
                closeStream();
                return;
            }
        }
        final StringBuilder sb = new StringBuilder(HEADER);
        String ln;
        while ((ln = LINES.poll()) != null) {
            sb.append(ln).append('\n');
        }
        try {
            Files.writeString(p, sb.toString(), StandardCharsets.UTF_8);
        } catch (java.io.IOException e) {
            Failures.fail("GameTimes.write", e);
            System.out.println("[gametimes] could not write " + p + ": " + e);
        }
    }

    /** The slow-game dump, if any are left: summary, battlefield, four stack samples 200 ms apart. */
    static void dumpSlow(GameSession s, String label, long atMs, int decisions, long seed, String decks) {
        if (DUMPS_LEFT.getAndDecrement() <= 0) {
            return;
        }
        System.out.printf("SLOW %s at %d s: %s, %d decisions so far | seed %d | decks %s%nBATTLEFIELD%n%s%nSTACKS%n%s%n",
                label, atMs / 1000, s.stuckSummary(), decisions, seed, decks, s.battlefieldSummary(),
                s.sampledStacks(4, 30, 200));
        System.out.flush();
    }
}
