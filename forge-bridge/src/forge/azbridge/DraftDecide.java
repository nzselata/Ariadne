package forge.azbridge;

import forge.deck.CardPool;
import forge.gamemodes.limited.DraftPack;
import forge.item.PaperCard;

/**
 * Who answers a draft pick, for EVERY seat.
 *
 * <p>*** WHY THIS EXISTS. *** Stock Forge runs {@code CardRanker} on all eight seats, and
 * {@link DraftSession} drives only seat 0 externally. That is right for collecting imitation data
 * and wrong for R-NaD: with seven fixed heuristic opponents the pod's win share is not zero-sum
 * over a common policy, so the reward transform has nothing to be zero-sum over and the
 * convergence argument does not apply. Self-play means all eight seats are the net.
 *
 * <p>The hook is a single call in {@code LimitedPlayerAI.chooseCard} (patch-src). Returning
 * {@code null} falls through to Forge's own ranking, so an ordinary draft is byte-identical to
 * stock and this costs nothing when no decider is installed.
 *
 * <p>*** THE DECIDER IS THREAD-LOCAL FIRST. *** DraftPlay runs pods on N threads in one JVM, as
 * SelfPlay does for games; a single static decider would have every thread's picks answered by
 * whichever pod installed last.
 */
public final class DraftDecide {
    private DraftDecide() {}

    /** Answers one pick. `pack` is the cards still in the booster; `pool` is what this seat owns.
     *  FLAT LISTS, not DraftPack/CardPool: the patched LimitedPlayerAI has a DraftPack while
     *  DraftPlay's externally-driven seat 0 has a CardPool, and both must reach the SAME policy or
     *  the pod is not self-play. Flattening at the boundary is the only thing that makes seat 0
     *  and seats 1-7 the same decider. */
    public interface Decider {
        /** @return the card to take, or null to defer to Forge's own ranking. */
        PaperCard choose(int seat, java.util.List<PaperCard> pack, java.util.List<PaperCard> pool);
    }

    /** The decider for a draft Forge's own app hosts (ForgeHost): every thread's, unless the thread installed one. */
    private static volatile Decider global;
    private static final ThreadLocal<Decider> LOCAL = new ThreadLocal<>();

    public static void installGlobal(Decider d) {
        global = d;
    }

    public static void install(Decider d) {
        if (d == null) {
            LOCAL.remove();
        } else {
            LOCAL.set(d);
        }
    }

    public static void clear() {
        LOCAL.remove();
    }

    /** Called from the patched LimitedPlayerAI. Null means "Forge decides", which is the default. */
    public static PaperCard choose(int seat, DraftPack pack, CardPool pool) {
        Decider d = LOCAL.get();
        if (d == null) {
            d = global;
        }
        if (d == null || pack == null || pack.isEmpty()) {
            return null;
        }
        // DraftPack extends ForwardingList<PaperCard>, so it already IS the card list.
        final java.util.List<PaperCard> flatPack = new java.util.ArrayList<>(pack);
        final java.util.List<PaperCard> flatPool = pool == null
                ? java.util.Collections.emptyList()
                : new java.util.ArrayList<>(pool.toFlatList());
        final PaperCard pick = d.choose(seat, flatPack, flatPool);
        // A decider that returns a card NOT IN THE PACK would be silently dropped by
        // DraftPack.remove and the seat would draft nothing, so it is refused loudly instead.
        if (pick != null && !flatPack.contains(pick)) {
            throw new IllegalStateException("draft decider for seat " + seat + " returned "
                    + pick + ", which is not in the pack of " + pack.size());
        }
        return pick;
    }

    /**
     * Builds a bot seat's deck from its drafted pool when FORGE asks for it ({@code LimitedPlayerAI.buildDeck},
     * patch-src): the draft Forge's own app hosts, where it, not DraftPlay, asks each bot for a deck.
     */
    public interface Builder {
        /** @return the seat's deck, or null to defer to Forge's own deckbuilder. */
        forge.deck.Deck build(int seat, java.util.List<PaperCard> pool);
    }

    private static volatile Builder globalBuilder;

    public static void installGlobalBuilder(Builder b) {
        globalBuilder = b;
    }

    // Declared after every field above, whose initialisers must have run before ForgeHost's setup installs into them
    // (it may run inside this class's own initialisation, when a draft is the first thing to touch either class).
    static {
        ForgeHost.ensureLoaded();
    }

    /** Called from the patched LimitedPlayerAI. Null means "Forge builds", which is the default. */
    public static forge.deck.Deck build(int seat, CardPool pool) {
        final Builder b = globalBuilder;
        if (b == null || pool == null || pool.isEmpty()) {
            return null;
        }
        return b.build(seat, new java.util.ArrayList<>(pool.toFlatList()));
    }
}
