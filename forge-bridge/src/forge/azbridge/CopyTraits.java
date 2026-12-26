package forge.azbridge;

import java.util.IdentityHashMap;

/**
 * While a game copy is assembled (GameSnapshot), every trait object copied for it -- spell ability,
 * trigger, replacement effect, static ability, keyword -- is recorded source -> copy, so a cache that holds the source
 * game's objects can be carried into the copy translated element by element instead of rebuilt there. A cache with an
 * element the map does not hold is not carried (the copy computes it, as before).
 *
 * <p>Per thread: a copy is assembled on the thread that uses it. Null outside an assembly, so recording costs a
 * thread-local read.
 */
public final class CopyTraits {
    private static final ThreadLocal<IdentityHashMap<Object, Object>> MAP = new ThreadLocal<>();

    private CopyTraits() {
    }

    /** Begin recording for one copy; returns the map, or null when already recording (an outer copy owns it). */
    public static IdentityHashMap<Object, Object> open() {
        if (MAP.get() != null) {
            return null;
        }
        final IdentityHashMap<Object, Object> m = new IdentityHashMap<>();
        MAP.set(m);
        return m;
    }

    public static void close(final IdentityHashMap<Object, Object> m) {
        if (m != null && MAP.get() == m) {
            MAP.remove();
        }
    }

    /** The map being recorded on this thread, or null. */
    public static IdentityHashMap<Object, Object> current() {
        return MAP.get();
    }

    public static final java.util.concurrent.atomic.LongAdder PULLED = new java.util.concurrent.atomic.LongAdder(),
            UNMAPPED = new java.util.concurrent.atomic.LongAdder(), KW_DIFFER = new java.util.concurrent.atomic.LongAdder();

    public static String report() {
        return String.format("copypull: %,d caches carried, %,d not (an element unmapped), %,d states not carried"
                        + " (cached keywords differ)", PULLED.sum(), UNMAPPED.sum(), KW_DIFFER.sum());
    }

    /**
     * While a game copy is assembled, every trait copied for it (spell ability, trigger, static,
     * replacement, and through them a keyword's) keeps its original's id, as the copy's cards keep theirs. A layer entry
     * keyed by a static's id then names the copy's static as it is, and a copied trait is found by its id. Only the id:
     * everything else a game copy's trait resets (its replacing map, view, run state) is reset as before.
     */
    private static final ThreadLocal<int[]> KEEPING = ThreadLocal.withInitial(() -> new int[1]);

    /** Whether the trait being copied keeps its id (a game copy is being assembled on this thread). */
    public static boolean keepIds() {
        return KEEPING.get()[0] != 0;
    }

    public static void beginKeep() {
        KEEPING.get()[0]++;
    }

    public static void endKeep() {
        KEEPING.get()[0]--;
    }

    /** {@code copy} was made from {@code src} for the copy being assembled. */
    public static void note(final Object src, final Object copy) {
        final IdentityHashMap<Object, Object> m = MAP.get();
        if (m != null && src != null && copy != null) {
            m.put(src, copy);
        }
    }
}
