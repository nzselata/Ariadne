package forge.azbridge;

import forge.game.Game;
import forge.game.replacement.ReplacementEffect;
import forge.game.spellability.SpellAbility;
import forge.game.staticability.StaticAbility;
import forge.game.trigger.Trigger;

import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;

/**
 * *** WHAT THE SEARCH MAKES FOR ITSELF TAKES NO NUMBER FROM THE GAME. *** A token prototype (TokenInfo.getProtoType: the
 * blockers the attack search gives the defender, TapEngine's tokens) is a card, and building it draws a card id from
 * the game's counter and ability, static, replacement and trigger ids from the game's per-thread counters. Every card
 * and ability the game makes afterwards would then be numbered differently, and ids reach play (hash orders, id
 * equality), so a search that only LOOKED at a hypothetical token changed the game that followed. {@link #mint} runs
 * the build on counters of its own, far above any number a game reaches, and puts the game's back.
 *
 * <p>Own counters are per thread and never reset, so two objects minted on one thread never share an id; an id the game
 * mints never reaches this range. Ids stay below Integer.MAX_VALUE: every key packing ids does so in 32 bits.
 */
final class OwnIds {
    private OwnIds() {
    }

    private static final int BASE = 1_900_000_000;

    private static final class Own {
        int card = BASE;
        final AtomicInteger sa = new AtomicInteger(BASE);
        final AtomicInteger st = new AtomicInteger(BASE);
        final AtomicInteger re = new AtomicInteger(BASE);
        final AtomicInteger tr = new AtomicInteger(BASE);
    }

    private static final ThreadLocal<Own> OWN = ThreadLocal.withInitial(Own::new);

    /** {@code body}, which builds objects for the search on {@code g}, numbered from this thread's own counters. */
    static <T> T mint(Game g, Supplier<T> body) {
        final Own own = OWN.get();
        final int card = g.azCardIdCounter();
        final AtomicInteger sa = SpellAbility.azIdCounter();
        final AtomicInteger st = StaticAbility.azIdCounter();
        final AtomicInteger re = ReplacementEffect.azIdCounter();
        final AtomicInteger tr = Trigger.azIdCounter();
        g.azSetCardIdCounter(own.card);
        SpellAbility.azSetIdCounter(own.sa);
        StaticAbility.azSetIdCounter(own.st);
        ReplacementEffect.azSetIdCounter(own.re);
        Trigger.azSetIdCounter(own.tr);
        try {
            return body.get();
        } finally {
            own.card = g.azCardIdCounter();
            g.azSetCardIdCounter(card);
            SpellAbility.azSetIdCounter(sa);
            StaticAbility.azSetIdCounter(st);
            ReplacementEffect.azSetIdCounter(re);
            Trigger.azSetIdCounter(tr);
        }
    }
}
