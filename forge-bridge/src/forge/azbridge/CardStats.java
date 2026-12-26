package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.keyword.Keyword;

import java.util.IdentityHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * A creature's combat numbers -- the damage it deals (Card.getNetCombatDamage), its toughness, menace and
 * trample -- read ONCE PER STATE of its game and kept until the state moves. Each is a computed getter that re-runs the
 * card's layers; the crack-back check, the race boards and the fight predictions asked them per pair, per sort
 * comparison, per candidate attack, of cards that had not changed.
 *
 * <p>The table hangs on the game ({@code Game.azCardStats}), so a lookahead copy has its own and nothing outlives its
 * game. It is valid while the game's mutation epoch, sweep and silent-change generations are those it was filled at:
 * every change to a live card moves one of them (a trick leaf's pump included), and then the table is dropped. A game
 * no epoch tracks is asked directly. -Daz.cardstatsaudit recomputes every reused value and compares.
 */
public final class CardStats {
    public static final boolean AUDIT = AzFlags.on("cardstatsaudit");
    public static final LongAdder HITS = new LongAdder(), MISSES = new LongAdder(), STATES = new LongAdder(),
            AUDITED = new LongAdder(), MISMATCH = new LongAdder();

    private static final int DAMAGE = 0, TOUGHNESS = 1, MENACE = 2, TRAMPLE = 3, SLOTS = 4;

    /** One state of one game: per card, its values and which of them are known. */
    private static final class Holder {
        final long epoch, sweep, silent;
        final IdentityHashMap<Card, int[]> cards = new IdentityHashMap<>();

        Holder(Game g) {
            epoch = g.azEpoch;
            sweep = g.azSweepGen;
            silent = g.azSilentGen;
        }
    }

    private CardStats() {
    }

    /** Card.getNetCombatDamage(). */
    public static int damage(Card c) {
        return get(c, DAMAGE);
    }

    /** Card.getNetToughness(). */
    public static int toughness(Card c) {
        return get(c, TOUGHNESS);
    }

    /** Card.hasKeyword(Keyword.MENACE). */
    public static boolean menace(Card c) {
        return get(c, MENACE) == 1;
    }

    /** Card.hasKeyword(Keyword.TRAMPLE). */
    public static boolean trample(Card c) {
        return get(c, TRAMPLE) == 1;
    }

    private static int fresh(Card c, int slot) {
        switch (slot) {
            case DAMAGE:
                return c.getNetCombatDamage();
            case TOUGHNESS:
                return c.getNetToughness();
            case MENACE:
                return c.hasKeyword(Keyword.MENACE) ? 1 : 0;
            default:
                return c.hasKeyword(Keyword.TRAMPLE) ? 1 : 0;
        }
    }

    private static int get(Card c, int slot) {
        final Game g = c.getGame();
        if (g == null || !MutationEpoch.isTracked(g)) {
            return fresh(c, slot);
        }
        Holder h = (Holder) g.azCardStats;
        if (h == null || h.epoch != g.azEpoch || h.sweep != g.azSweepGen || h.silent != g.azSilentGen) {
            h = new Holder(g);
            g.azCardStats = h;
            STATES.increment();
        }
        int[] e = h.cards.get(c);
        if (e == null) {
            e = new int[SLOTS + 1];                       // the last slot: which values are known, one bit each
            h.cards.put(c, e);
        }
        if ((e[SLOTS] & 1 << slot) != 0) {
            HITS.increment();
            if (AUDIT) {
                final int v = fresh(c, slot);
                AUDITED.increment();
                if (v != e[slot]) {
                    MISMATCH.increment();
                    if (MISMATCH.sum() <= 20) {
                        System.out.println("[cardstats] MISMATCH " + c + " slot " + slot + " kept " + e[slot] + " fresh " + v
                                + " turn " + g.getPhaseHandler().getTurn() + " phase " + g.getPhaseHandler().getPhase());
                        System.out.flush();
                    }
                }
                return v;
            }
            return e[slot];
        }
        MISSES.increment();
        final int v = fresh(c, slot);
        e[slot] = v;
        e[SLOTS] |= 1 << slot;
        return v;
    }

    public static String report() {
        return String.format("CARD STATS (per game state): %,d reused, %,d computed, %,d states%s",
                HITS.sum(), MISSES.sum(), STATES.sum(),
                AUDIT ? String.format(" | AUDIT: %,d compared, %,d MISMATCHED", AUDITED.sum(), MISMATCH.sum()) : "");
    }
}
