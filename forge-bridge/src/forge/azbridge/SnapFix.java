package forge.azbridge;

import forge.game.spellability.SpellAbility;

/**
 * -Daz.snapfixaudit: does {@code GameSnapshot.assignGameState}'s activating-player fixup loop ever
 * actually fix anything?
 *
 * <p>That loop calls {@code c.getSpellAbilities()} per card per game copy, which REBUILDS the whole
 * ability collection (fresh FCollection, land-trait and keyword-derived abilities constructed from
 * scratch). JFR puts a large share of game CPU here under search. It exists to repair
 * {@code sa.getActivatingPlayer()} references that point at the old Game, and upstream's own comment
 * reads "I think this is still wrong, but might be needed for within cost payment?".
 *
 * <p>So: measure before changing. {@code scanned} counts abilities examined, {@code fixed} counts
 * the times the inner condition actually fired. A large scanned with zero fixed means the loop is
 * pure cost on this workload; a non-zero fixed names the cards that need it and tells us the loop
 * must stay (or be narrowed to persistent abilities only — the derived ones are throwaway objects,
 * so writing to them does nothing anyway).
 *
 * <p>This class changes no behaviour. It only counts.
 */
public final class SnapFix {

    /**
     * -Daz.snapfixaudit: count scanned/fixed. The fixup loop iterates only the PERSISTENT abilities (GameSnapshot),
     * skipping the rebuild: the derived ones are throwaway objects.
     */
    public static final boolean AUDIT = AzFlags.on("snapfixaudit");

    private static final java.util.concurrent.atomic.AtomicLong SCANNED =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong FIXED =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Set<String> FIXED_NAMES =
            java.util.concurrent.ConcurrentHashMap.newKeySet();

    private SnapFix() {
    }

    public static void countScanned() {
        // Reported from the hot path at n==1 and periodically, never shutdown-only: bridge JVMs are
        // force-killed, and a zero from a reporter that never ran is not evidence.
        final long n = SCANNED.incrementAndGet();
        if (n == 1 || n % 250000 == 0) {
            rollup("rollup");
        }
    }

    public static void countFixed(SpellAbility sa) {
        // Rolled up on FIXED as well as on scanned: the whole point of the comparison is that the
        // two arms scan very different numbers (full rebuild vs persistent only), so a
        // scanned-triggered rollup cannot be lined up between them. FIXED is the invariant.
        final long f = FIXED.incrementAndGet();
        if (f % 5000 == 0) {
            rollup("fixed-rollup");
        }
        if (sa != null && sa.getHostCard() != null) {
            if (FIXED_NAMES.add(sa.getHostCard().getName()) && FIXED_NAMES.size() <= 25) {
                System.out.println("[snapfix] loop DID fix an activating player: host="
                        + sa.getHostCard().getName() + " sa=" + sa);
                System.out.flush();
            }
        }
    }

    public static void rollup(String why) {
        System.out.println("[snapfix/" + why + "] scanned=" + SCANNED.get()
                + " FIXED=" + FIXED.get() + " distinctHosts=" + FIXED_NAMES.size());
        System.out.flush();
    }

    static {
        if (AUDIT) {
            Runtime.getRuntime().addShutdownHook(new Thread(() -> rollup("shutdown")));
        }
    }
}
