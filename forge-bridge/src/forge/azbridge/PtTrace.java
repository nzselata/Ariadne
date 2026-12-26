package forge.azbridge;

import forge.game.card.Card;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Under -Daz.epochaudit: the last few calls that changed each card's P/T, with where they came from. When the epoch
 * audit finds a card whose P/T moved while no event fired, its trace names the code that moved it.
 */
public final class PtTrace {

    public static final boolean ON = MutationEpoch.AUDIT;
    private static final int KEEP = 4;
    private static final int MAX_CARDS = 50_000;
    private static final Map<Integer, Deque<String>> LAST = new ConcurrentHashMap<>();
    private static final StackWalker WALKER = StackWalker.getInstance();

    private PtTrace() {
    }

    /** Records one P/T change of {@code c}; call only under {@link #ON}. */
    public static void record(Card c, String what) {
        if (LAST.size() > MAX_CARDS) {
            LAST.clear();
        }
        final String site = WALKER.walk(s -> s
                .map(f -> f.getClassName().substring(f.getClassName().lastIndexOf('.') + 1) + "." + f.getMethodName()
                        + ":" + f.getLineNumber())
                .filter(f -> !f.startsWith("PtTrace.") && !f.startsWith("Card."))
                .limit(6).reduce((a, b) -> a + " < " + b).orElse("?"));
        final Deque<String> d = LAST.computeIfAbsent(c.getId(), k -> new ArrayDeque<>());
        synchronized (d) {
            d.addLast(what + " -> " + c.getNetPower() + "/" + c.getNetToughness() + " at " + site);
            while (d.size() > KEEP) {
                d.removeFirst();
            }
        }
    }

    /** The recorded changes of the card with this id, oldest first. */
    public static String last(int id) {
        final Deque<String> d = LAST.get(id);
        if (d == null) {
            return "(no recorded P/T change)";
        }
        synchronized (d) {
            return String.join("\n        ", d);
        }
    }
}
