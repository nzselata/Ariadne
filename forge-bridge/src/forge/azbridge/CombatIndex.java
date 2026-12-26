package forge.azbridge;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Forge's Combat answers "which band is this attacker in", "whom does this band attack" and "is this card
 * attacking" from an index (patch-src forge/game/combat/Combat.java) rebuilt only when the bands change, instead of
 * scanning every band of its synchronized attack multimap on every call.
 *
 * <h2>Why</h2>
 * Combat.fireTriggersForUnblockedAttackers asks both questions several times per unblocked attacker, each a linear
 * scan, so declaring blockers on a board of many attackers is quadratic in them -- and the combat roll-forward
 * resolves combat on a game copy for every gated outcome it values.
 *
 * <h2>Exactness</h2>
 * The index is built in the multimap's entry order keeping the first match, which is the band or defender the scan
 * returns; a lookup that misses falls through to upstream's LKI branch exactly as a scan that found nothing does.
 * -Daz.combatindexaudit runs the scan beside every lookup and counts disagreements; the scans are kept for it alone.
 */
public final class CombatIndex {
    public static final boolean AUDIT = AzFlags.on("combatindexaudit");
    public static final AtomicLong BUILDS = new AtomicLong();
    public static final AtomicLong AUDITED = new AtomicLong();
    public static final AtomicLong STALE = new AtomicLong();

    private CombatIndex() {
    }

    public static void audit(boolean agrees, String what) {
        AUDITED.incrementAndGet();
        if (!agrees && STALE.incrementAndGet() <= 20) {
            System.out.println("[combatindexaudit] STALE " + what);
        }
    }

    public static String report() {
        return String.format("combatindex: %,d index builds%s", BUILDS.get(), !AUDIT ? ""
                : String.format(" | audit: %,d lookups re-scanned, %,d STALE", AUDITED.get(), STALE.get()));
    }
}
