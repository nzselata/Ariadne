package forge.azbridge;

import forge.game.Game;

import java.util.ArrayList;
import java.util.List;

/**
 * *** EVERY DECISION OUR SEAT MAKES AGAINST A PERSON IS RECORDED WHERE IT IS MADE. *** A tester's game is played once,
 * and a question about it ("why did it block there?") is asked after it ended. Rebuilding the board from the public log,
 * or replaying the whole event to reach one decision, is slower and less exact than keeping it: so the seat that is
 * given a record (the playtest server's, through its deal recorder, {@link Deal.Recorder#decisions}) hands it, at each
 * decision with a choice in it, the whole game as it stood before deciding (Forge's game-state format, what
 * tools/state_probe applies), the options, the pick, and what the searches said while deciding ({@link Notes}).
 *
 * <p>Nothing a record does reaches a decision: the notes are what the searches already computed, written beside it.
 */
public interface DecisionRecord {

    /**
     * One decision of our seat, on the game's thread.
     *
     * @param kind        the decision type ("spell", "target", "mode", ...), or "attack" / "block" for a declaration
     * @param options     the options' texts (empty for a declaration, which is not a pick among listed options)
     * @param pick        the chosen option's text, or the declaration made
     * @param notes       the searches' lines for this decision, in the order written
     * @param stateBefore the whole game before the decision, or null when it could not be read
     */
    void decided(Game game, String kind, String prompt, List<String> options, String pick, List<String> notes,
                 String stateBefore);

    /**
     * The lines the searches write about the decision being made on this thread: open only while a recorded decision
     * is being made ({@link #begin} .. {@link #end}), so a search that is not being recorded neither builds nor keeps
     * them. A search writes a line where it already prints its diagnostic, when {@link #on}.
     */
    final class Notes {
        private Notes() {
        }

        private static final ThreadLocal<List<String>> OPEN = new ThreadLocal<>();

        /** Whether a recorded decision is being made on this thread. */
        public static boolean on() {
            return OPEN.get() != null;
        }

        /** A line about the decision being made, kept when one is being recorded. */
        public static void add(String line) {
            final List<String> l = OPEN.get();
            if (l != null) {
                l.add(line);
            }
        }

        /** Opens the notes of a recorded decision; returns those of an enclosing one, which {@link #end} restores. */
        static List<String> begin() {
            final List<String> outer = OPEN.get();
            OPEN.set(new ArrayList<>());
            return outer;
        }

        /** The notes written since {@link #begin}, closed; the enclosing decision's notes, if any, are open again. */
        static List<String> end(List<String> outer) {
            final List<String> l = OPEN.get();
            OPEN.set(outer);
            return l == null ? List.of() : l;
        }
    }
}
