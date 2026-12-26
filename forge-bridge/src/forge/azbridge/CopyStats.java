package forge.azbridge;

import forge.game.zone.ZoneType;

import java.util.concurrent.atomic.AtomicLongArray;

/**
 * What a GameCopier copy spends per zone: cards copied and time spent adding them. Counted always (two clock reads
 * per zone per copy); read by the combat roll-forward's readout.
 */
public final class CopyStats {

    private static final ZoneType[] Z = ZoneType.values();
    private static final AtomicLongArray CARDS = new AtomicLongArray(Z.length);
    private static final AtomicLongArray NANOS = new AtomicLongArray(Z.length);
    private static final AtomicLongArray BYTES = new AtomicLongArray(Z.length);
    private static final java.util.concurrent.atomic.AtomicLong COPY_BYTES = new java.util.concurrent.atomic.AtomicLong();
    /**
     * The JVM's per-thread allocation counter, behind a holder class: Android's runtime has no java.lang.management,
     * and a static field of that type here would fail CopyStats' own initialisation, which every game copy runs.
     */
    private static final class Alloc {
        static final com.sun.management.ThreadMXBean TMX =
                (com.sun.management.ThreadMXBean) java.lang.management.ManagementFactory.getThreadMXBean();
    }

    private static final boolean HAS_ALLOC = hasManagement();

    private static boolean hasManagement() {
        try {
            Class.forName("java.lang.management.ManagementFactory");
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    /** Bytes this thread has allocated so far, read before and after a stretch of copying; 0 where the runtime cannot
     *  say (Android), which loses only this readout. */
    public static long allocated() {
        return HAS_ALLOC ? Alloc.TMX.getCurrentThreadAllocatedBytes() : 0L;
    }

    public static void zoneBytes(ZoneType z, long bytes) {
        BYTES.addAndGet(z.ordinal(), bytes);
    }

    public static void copyBytes(long bytes) {
        COPY_BYTES.addAndGet(bytes);
    }
    private static final java.util.concurrent.atomic.AtomicLong COPIES = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong COPY_NANOS = new java.util.concurrent.atomic.AtomicLong();

    private CopyStats() {
    }

    public static void zone(ZoneType z, int cards, long nanos) {
        CARDS.addAndGet(z.ordinal(), cards);
        NANOS.addAndGet(z.ordinal(), nanos);
    }

    private static final java.util.concurrent.atomic.AtomicLong PLACED = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong PLACED_NANOS = new java.util.concurrent.atomic.AtomicLong();

    /** GameSnapshot's second pass: cards at a non-zero position in an ordered zone, placed after the rest. */
    public static void placed(int cards, long nanos) {
        PLACED.addAndGet(cards);
        PLACED_NANOS.addAndGet(nanos);
    }

    private static final java.util.concurrent.atomic.AtomicLong TS = new java.util.concurrent.atomic.AtomicLong();

    /** How far building a copy's cards moved its timestamp counter: nonzero means a card built later gets
     *  different timestamps than one built with the copy. */
    public static void timestamps(long advanced) {
        TS.addAndGet(advanced);
    }

    public static void copy(long nanos) {
        COPIES.incrementAndGet();
        COPY_NANOS.addAndGet(nanos);
    }

    /** One line: per copy, the whole copy's time, then each zone's cards and time. */
    public static String readout() {
        final long n = COPIES.get();
        if (n == 0) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(String.format("GAME COPIES: %,d, %.0f us and %.0f KB each;", n,
                COPY_NANOS.get() / 1e3 / n, COPY_BYTES.get() / 1024.0 / n));
        for (int i = 0; i < Z.length; i++) {
            if (CARDS.get(i) > 0) {
                sb.append(String.format(" %s %.1f cards %.0f us %.0f KB", Z[i], CARDS.get(i) / (double) n,
                        NANOS.get(i) / 1e3 / n, BYTES.get(i) / 1024.0 / n));
            }
        }
        sb.append(String.format("; ordered-zone placement %.1f cards %.0f us; timestamps taken while building %,d", PLACED.get() / (double) n,
                PLACED_NANOS.get() / 1e3 / n, TS.get()));
        return sb.toString();
    }
}
