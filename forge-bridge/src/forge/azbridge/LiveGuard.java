package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;

/**
 * -Daz.liveguard: a lookahead must never change the live game. While a probe runs with the live game guarded, any card
 * leaving a zone of that game prints the stack that moved it (a diagnostic: off, it costs one ThreadLocal read).
 */
public final class LiveGuard {
    private LiveGuard() {
    }

    public static final boolean ON = AzFlags.on("liveguard");
    static final ThreadLocal<Game> GUARDED = new ThreadLocal<>();
    private static final java.util.concurrent.atomic.AtomicInteger PRINTED = new java.util.concurrent.atomic.AtomicInteger();

    public static void check(Game zoneGame, Card c) {
        if (ON && zoneGame != null && zoneGame == GUARDED.get() && PRINTED.incrementAndGet() <= 5) {
            new Throwable("LIVEGUARD: a probe moved " + c + " out of a zone of the LIVE game").printStackTrace(System.out);
        }
    }
}
