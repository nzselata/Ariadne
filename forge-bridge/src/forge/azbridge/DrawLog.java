package forge.azbridge;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * WIN WHEN DRAWN: one line per (game, seat) with the result and every card that reached hand.
 *
 * <p>*** THE TWO PER-CARD SIGNALS FAIL IN OPPOSITE WAYS, WHICH IS WHY THIS IS WORTH RECORDING. ***
 * A rollout deviation is an unbiased causal contrast and is hopelessly noisy: only a couple per card
 * per generation, and with the running table's decay the effective sample saturates, leaving a floor
 * SE larger than the true between-card spread. It is BOUNDED below usefulness -- no amount of running
 * fixes it. Win-when-drawn is the mirror image: a common reaches hand in a great many games a
 * generation, so its standard error is tiny within a few generations, and its problem is BIAS
 * (better decks draw better cards) rather than variance.
 *
 * <p>So it is a PRIOR, not a truth: it supplies the mean that the deviations then correct, and the
 * size of its bias is itself measurable -- regress the deviation estimates on this across cards
 * where deviations carry signal, and the slope says how much of the correlational number is real.
 * A slope near zero would mean it is confounded junk, which is worth learning cheaply.
 *
 * <p>DRAWN, not in-deck: a card that sat in the library all game contributes noise to a win rate and
 * nothing else. An in-deck metric cannot even detect Doom Blade, which is how you know the metric is
 * wrong rather than the card.
 *
 * <p>The tracker is keyed by SEAT, so this still works after the loser has been removed from the
 * game's player list -- see GameSession.DrawTracker.
 *
 * <p>{@code -Daz.drawlog=<path>}; unset = off.
 */
final class DrawLog {

    static final String PATH = Job.str("drawlog", "");
    /**
     * The draw log's one header, written by a fresh file and by {@link #retain}'s rewrite alike: a second literal once
     * left the rewrite writing the old five columns over eight-column rows. drawn: the comma-joined names (kept for its
     * readers); drawn_t / cast / activated: "name@turn" joined by '|', which no card name contains; mulligans and
     * shuffles: GameSession.shuffleColumns (every library a hand was drawn from, as size:hex land mask).
     */
    static final String HEADER = "game\tseat\twon\tdeck\tdrawn\tdrawn_t\tcast\tactivated\tmulligans\tshuffles\n";
    static final AtomicLong ROWS = new AtomicLong();
    private static AppendLog out;
    /**
     * POSTBOARD games (games after sideboarding) go to their own file, never into {@link #PATH}: the maindeck
     * win-when-drawn is game-1 draws only, because a later game is selected -- boarding follows losses and a boarded
     * card plays only the matchups it was brought in for. Default: the draw log's path + ".post".
     */
    static final String POST_PATH = PATH.isEmpty() ? "" : PATH + ".post";
    static final AtomicLong POST_ROWS = new AtomicLong();
    private static AppendLog postOut;

    /** A postboard game: as {@link #record}, plus whether each seat's deck was boarded and the swaps it made. */
    static void recordPost(GameSession session, String gameId, int winnerSeat, String deckA, String deckB,
                           boolean[] boarded, String[] swaps, String[] searched) {
        if (POST_PATH.isEmpty() || session == null || winnerSeat < 0) {
            return;
        }
        try {
            for (int seat = 0; seat < 2; seat++) {
                final List<String> drawn = session.everDrawn(seat);
                if (drawn.isEmpty()) {
                    continue;
                }
                postLine(String.format("%s\t%d\t%d\t%s\t%s\t%d\t%s\t%s", gameId, seat, seat == winnerSeat ? 1 : 0,
                        deckName(seat == 0 ? deckA : deckB), String.join(",", drawn), boarded[seat] ? 1 : 0,
                        swaps[seat], searched == null || searched[seat] == null ? "-" : searched[seat]));
                POST_ROWS.incrementAndGet();
            }
        } catch (RuntimeException ignored) {
            Failures.fail("DrawLog.recordPost", ignored);
            // A statistic is never worth failing a finished game for.
        }
    }

    private static synchronized void postLine(String s) {
        try {
            if (postOut == null) {
                // The header only into an empty file, as line() does: a later JVM appending to the same file (a
                // resumed or chunked step) wrote a second header in the middle of the rows.
                // searched: cards this seat's deal was CHOSEN to draw early (a sideboard pair's search), comma-
                // separated, "-" if none. Their draws are not a natural sample: drop them from a per-card statistic.
                postOut = open(POST_PATH, "game\tseat\twon\tdeck\tdrawn\tboarded\tswaps\tsearched\n", "DrawLog.postLine");
            }
            postOut.line(s);
        } catch (RuntimeException ignored) {
            Failures.fail("DrawLog.postLine", ignored);
        }
    }

    /**
     * One of the two draw logs: continued by every JVM that writes it (a chunked or resumed step appends), its header
     * only into a missing or empty file, rows ended by the platform line separator (its readers take both), opened at
     * the first row. A failed write is counted (Failures) and the game goes on: a statistic is never worth failing a
     * finished game for.
     */
    private static AppendLog open(String path, String header, String site) {
        return AppendLog.at(Paths.get(path)).header(header).eol(System.lineSeparator())
                .onFail(e -> Failures.fail(site, e)).lazy();
    }

    private DrawLog() {
    }

    static void record(GameSession session, String gameId, int winnerSeat, String deckA, String deckB) {
        if (PATH.isEmpty() || session == null || winnerSeat < 0) {
            return;     // an unfinished game has no result to attribute; drop it rather than call it a draw
        }
        try {
            for (int seat = 0; seat < 2; seat++) {
                final List<String> drawn = session.everDrawn(seat);
                if (drawn.isEmpty()) {
                    continue;
                }
                final String[] dc = session.drawCastColumns(seat);
                final String[] sc = session.shuffleColumns(seat);
                line(String.format("%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s", gameId, seat, seat == winnerSeat ? 1 : 0,
                        deckName(seat == 0 ? deckA : deckB), String.join(",", drawn), dc[0], dc[1], dc[2], sc[0],
                        sc[1]));
                ROWS.incrementAndGet();
            }
        } catch (RuntimeException ignored) {
            Failures.fail("DrawLog.record", ignored);
            // A statistic is never worth failing a finished game for.
        }
    }

    /** The deck's file stem: the per-seat baseline this card's win rate is scored against. */
    private static String deckName(String path) {
        if (path == null) {
            return "?";
        }
        final int slash = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
        final String base = slash >= 0 ? path.substring(slash + 1) : path;
        return base.endsWith(".dck") ? base.substring(0, base.length() - 4) : base;
    }

    private static synchronized void line(String s) {
        try {
            if (out == null) {
                out = open(PATH, HEADER, "DrawLog.line");
            }
            // Per line: this file is the whole point of the run that produced it, and an 83-minute
            // farm was lost once to a buffer that never flushed.
            out.line(s);
        } catch (RuntimeException ignored) {
            Failures.fail("DrawLog.line", ignored);
        }
    }

    /**
     * *** A RESUMED STEP KEEPS ONLY THE ROWS OF THE GAMES IT DOES NOT PLAY AGAIN. *** The killed run's rows are
     * carried over because a restored game is never replayed, so its draws exist only here. Every other row
     * belongs to a game this step plays again -- one whose record was torn, or whose pod was rebuilt with different
     * decks -- and keeping it would count that game twice, the second time against decks it was not played with.
     * Rewritten through a temporary file, so a kill mid-rewrite leaves the old file whole. Returns {kept, dropped}.
     */
    static synchronized long[] retain(java.util.function.Predicate<String> keepGame) {
        final long[] n = {0, 0};
        if (PATH.isEmpty()) {
            return n;
        }
        final java.nio.file.Path p = Paths.get(PATH);
        try {
            if (out != null) {
                out.close();
                out = null;
            }
            if (!Files.exists(p)) {
                return n;
            }
            final java.nio.file.Path tmp = Paths.get(PATH + ".retain.tmp");
            try (BufferedWriter w = Files.newBufferedWriter(tmp, StandardCharsets.UTF_8)) {
                w.write(HEADER);
                for (final String ln : Files.readAllLines(p, StandardCharsets.UTF_8)) {
                    if (ln.isEmpty() || ln.startsWith("game\t")) {
                        continue;                   // a header, repeated where an earlier resume reopened the file
                    }
                    final int tab = ln.indexOf('\t');
                    if (keepGame.test(tab < 0 ? ln : ln.substring(0, tab))) {
                        w.write(ln);
                        w.write(System.lineSeparator());
                        n[0]++;
                    } else {
                        n[1]++;
                    }
                }
            }
            Files.move(tmp, p, java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            throw new RuntimeException("cannot rewrite the draw log " + p + " for the resume", e);
        }
        return n;
    }

    static String report() {
        return (ROWS.get() == 0 ? ""
                : String.format("  DRAW LOG: %,d (game, seat) rows -> %s%n", ROWS.get(), PATH))
                + (POST_ROWS.get() == 0 ? ""
                : String.format("  DRAW LOG (postboard): %,d (game, seat) rows -> %s%n", POST_ROWS.get(), POST_PATH));
    }
}
