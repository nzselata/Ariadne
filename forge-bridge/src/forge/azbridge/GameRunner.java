package forge.azbridge;

import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** ONE SELFPLAY GAME'S LIFECYCLE, SHARED BY THE ROLLOUT, MATCH AND VARIANT PATHS. ***
 *
 * <p>A game is: the agent begins it ({@link #start}), the worker waits for its end and classifies it ({@link
 * Game#await}: over, drawn, truncated at a replay's label horizon), the batch's counters take it, its GameTimes line
 * and its corpus footer are written ({@link Game#record}), and the session is closed ({@link Game#close}). The three
 * paths of SelfPlay used to carry three hand-made copies of this, and one of them once lost every draw-log row because
 * only another copy was instrumented. What differs between the paths stays with the caller: how the session is
 * created, what is printed and logged in between, and what the result feeds (the rollout queue, the match, the
 * variant pairs).
 *
 * <p>*** THE WAIT POLICY IS THE CALLER'S, AS IT WAS. *** A replay with a {@link NetAgent.Rollout} waits on its
 * truncation flag ({@link SelfPlay#awaitOrTruncate}): a vetoed deviation stops its game thread through that flag, and a
 * wait that watched only for game over sat on the dead game until the cap. Every other game waits with {@link
 * SelfPlay#awaitReporting} (slow-game dump, time draw). The two are not unified here.
 *
 * <p>Order, which an exact rerun depends on: the decider and the game label are bound on the worker before the
 * session is created (its game thread inherits them); {@link GameSession#retire} comes before anything is read that
 * a still-running game thread could change, and the truncation flag is read before it; the GameTimes line precedes the
 * corpus footer.
 */
final class GameRunner {
    private final CorpusWriter writer;
    private final AtomicInteger completed;
    private final AtomicInteger drawnGames;
    private final AtomicLong decisions;
    private final AtomicLong wall;
    private final AtomicLong enc;
    private final AtomicLong net;
    private final AtomicLong score;

    /** The batch's corpus and the counters every game adds to. */
    GameRunner(CorpusWriter writer, AtomicInteger completed, AtomicInteger drawnGames, AtomicLong decisions,
               AtomicLong wall, AtomicLong enc, AtomicLong net, AtomicLong score) {
        this.writer = writer;
        this.completed = completed;
        this.drawnGames = drawnGames;
        this.decisions = decisions;
        this.wall = wall;
        this.enc = enc;
        this.net = net;
        this.score = score;
    }

    /**
     * The agent begins {@code session}, created by the caller after it bound the label and the agent's pools.
     * {@code t0} is where the game's wall time starts; {@code timersSeen} the worker's addTimers state.
     */
    Game start(NetAgent agent, long[] timersSeen, GameSession session, long t0) {
        agent.beginGame(session);
        return new Game(agent, timersSeen, session, t0, agent.gameId());
    }

    /** One game in play; closing it closes its session. */
    final class Game implements AutoCloseable {
        final NetAgent agent;
        final GameSession session;
        final long t0;
        final int gid;
        private final long[] timersSeen;
        boolean over;
        boolean drawn;
        boolean truncated;
        /** Nanoseconds from t0 to the end of the wait, as the batch's wall counter took it. */
        long wallNanos;

        private Game(NetAgent agent, long[] timersSeen, GameSession session, long t0, int gid) {
            this.agent = agent;
            this.timersSeen = timersSeen;
            this.session = session;
            this.t0 = t0;
            this.gid = gid;
        }

        /**
         * Wait for the end (a replay with {@code ro} waits on its truncation flag; anything else reports a slow game),
         * retire the session, classify it, and add it to the batch's counters.
         */
        void await(NetAgent.Rollout ro, String label, long seedForLog, String decksForLog)
                throws InterruptedException {
            over = ro != null
                    ? SelfPlay.awaitOrTruncate(session, ro, label, gid)
                    : SelfPlay.awaitReporting(session, agent, label, gid, seedForLog, decksForLog);
            truncated = !over && ro != null && ro.truncReached;
            session.retire();              // a timed-out game may run on: it records nothing more
            drawn = !truncated && !agent.dealSkipped && ((!over && session.declareStalemate()) || session.isDrawn());
            wallNanos = System.nanoTime() - t0;
            wall.addAndGet(wallNanos);
            decisions.addAndGet(agent.decisions().size());
            SelfPlay.addTimers(agent, timersSeen, enc, net, score);
            if ((over || drawn) && !agent.dealSkipped) {
                completed.incrementAndGet();
            }
            if (drawn) {
                drawnGames.incrementAndGet();
            }
        }

        /**
         * The game's GameTimes line, then its corpus footer: every row of the game is stamped with the result and
         * appended together, so a game's rows land contiguously; a game with no winner is discarded there unless it is
         * a draw, and a truncated replay is kept as truncated.
         */
        void record(String phase, String label, long seed, String decks) throws java.io.IOException {
            GameTimes.record(phase, label, t0, System.nanoTime(), session.turnNumber(), agent.decisions().size(),
                    session.winnerSeat(), seed, decks, gid);
            if (agent.dealSkipped) {
                writer.skipGame(gid);          // -Daz.rollneedabil: stopped before it played; its forced draw is no result
                return;
            }
            writer.endGame(gid, agent.decisions().size(), session.winnerSeat(), agent.seats(),
                    truncated ? CorpusWriter.TERMINAL_TRUNCATED : drawn ? CorpusWriter.TERMINAL_DRAW : 0);
        }

        @Override
        public void close() {
            session.close();
        }
    }
}
