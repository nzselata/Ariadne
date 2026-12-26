package forge.azbridge;

import forge.game.Game;

/**
 * Forge's replacement sweep (ReplacementHandler.getReplacementList) walks only the cards that carry a
 * replacement effect of the event's type, from a per-game index, instead of every card in every zone.
 *
 * <h2>Why it is exact</h2>
 * The sweep runs one per-card body over every card azForEachCardInGame visits. For any event but Moved that body reads
 * the visited card's own effects (no preList or last-state substitution, both of which are Moved-only), and an effect
 * passes ReplacementEffect.modeCheck only when its mode IS the event (the one override, ReplaceAddCounter, adds Moved
 * only). So a card with no effect of the event's mode adds nothing, and the index lists, for each type, the visited
 * cards that have one, in the walk's order (repeats included); the same body runs on each. Moved is never indexed.
 *
 * <h2>Freshness</h2>
 * The index is the answer for one Game.azRepGen and is rebuilt when it moves. azRepGen counts every mutation that can change a card's replacement list or the walk itself,
 * bumped at the mutation, including the ones that fire no event: a card's trait, keyword, type and CDA tables, its
 * counters, its state and zone, its state's own replacement list, intrinsic keywords and base type, every change to a
 * zone's card list or order (reorder, shuffle, lazy slots), inbound tokens, and every static sweep that runs. A
 * regeneration shield is an Effect card given its replacement and then moved to the command zone: the zone add bumps.
 * Keyed on azRepGen alone, the index also serves untracked games.
 *
 * <p>-Daz.repindexaudit runs the stock walk beside every indexed call and compares the two lists, element identity
 * and order; it must report zero mismatches before this is trusted, and a corpus diff is the backstop.
 *
 * <p>Per-game state lives on the game (Game.azRepGen) and its ReplacementHandler (the index), never in a static map.
 */
public final class RepIndex {

    public static final boolean AUDIT = AzFlags.on("repindexaudit");
    /** The indexed sweep reads the zones' maintained per-mode carrier lists (ZoneCarriers), never a rebuilt index.
     *  -Daz.repindexaudit compares with the stock walk. */
    public static final java.util.concurrent.atomic.AtomicLong MODE_READS = new java.util.concurrent.atomic.AtomicLong();

    public static final java.util.concurrent.atomic.AtomicLong HITS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong BUILDS = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AUDITED = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong MISMATCHES = new java.util.concurrent.atomic.AtomicLong();

    private RepIndex() {
    }

    /**
     * Something {@code c}'s replacement or trigger list is built from changed (its state, trait or keyword tables,
     * intrinsic keywords, its own lists, its keyword cache): the card change channel's trait note (Deltas.noteTraits:
     * a new trait version, every carrier kind of its zone re-tested, the replacement walk's generation moved).
     */
    public static void touchCard(final forge.game.card.Card c) {
        Deltas.noteTraits(c);
    }

    /**
     * A replacement list or the sweep's walk may have changed in {@code g}: its index must be rebuilt. The change
     * channel's walk notes (Deltas.N_WALK, Deltas.G_WALK) call this.
     */
    public static void touch(final Game g) {
        if (g != null) {
            g.azRepGen++;
        }
    }

    /** One indexed sweep disagreed with the stock walk. The first 20 are printed with their lists. */
    public static void mismatch(final String event, final Object indexed, final Object stock) {
        final long n = MISMATCHES.incrementAndGet();
        if (n <= 20) {
            System.out.println("[repindexaudit] MISMATCH #" + n + " event=" + event + " indexed=" + indexed
                    + " stock=" + stock);
            System.out.flush();
        }
    }

    public static String report() {
        final StringBuilder sb = new StringBuilder(String.format(
                "[repindex] indexed sweeps %,d (index builds %,d); repmode %,d reads of the maintained per-mode lists",
                HITS.get(), BUILDS.get(), MODE_READS.get()));
        if (AUDIT) {
            sb.append(String.format(" | AUDIT: %,d compared, %,d mismatches", AUDITED.get(), MISMATCHES.get()));
        }
        return sb.toString();
    }
}
