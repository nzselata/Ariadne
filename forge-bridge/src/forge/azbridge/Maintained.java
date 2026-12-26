package forge.azbridge;

/**
 * *** THE ONE SHAPE A MAINTAINED STRUCTURE TAKES. *** Deltas MARK the items they affect, through the structure's own
 * index (input -> the items that read it); a question DRAINS the marked items, recomputes each alone, and reads the
 * live result. There is no operation that visits every item and no key to compare: an item no delta marked is never
 * touched. A piece that cannot be written as "which items does this change mark" is a design question, not a cache.
 *
 * <p>The structure counts its own work -- items marked, items recomputed, questions, result size -- and the census
 * prints them per structure: a "mark everything" index shows up there as marks per question near the item count.
 * Recomputed never exceeds marked, by construction.
 *
 * @param <K> an item (a candidate ability, a card id ...)
 * @param <V> its value; null means "not in the result"
 */
public final class Maintained<K, V> {
    private final String name;
    private final java.util.function.Function<K, V> compute;
    private final java.util.Map<K, V> result;
    private final java.util.Set<K> dirty;
    private final java.util.Map<K, V> view;

    private static final java.util.Map<String, long[]> TOTALS = new java.util.concurrent.ConcurrentHashMap<>();
    private final long[] totals;

    public Maintained(String name, java.util.function.Function<K, V> compute) {
        this(name, compute, false);
    }

    /** {@code identity}: items are distinct objects even when equal (abilities are equal by id, and a clone keeps it). */
    public Maintained(String name, java.util.function.Function<K, V> compute, boolean identity) {
        this.name = name;
        this.compute = compute;
        this.result = identity ? new java.util.IdentityHashMap<>() : new java.util.LinkedHashMap<>();
        this.dirty = identity ? java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>()) : new java.util.LinkedHashSet<>();
        this.view = java.util.Collections.unmodifiableMap(result);
        this.totals = TOTALS.computeIfAbsent(name, k -> new long[4]);   // marked, recomputed, questions, result items read
    }

    /** A delta affected {@code k}: it is recomputed at the next question (once, however often it is marked). */
    public void mark(K k) {
        if (dirty.add(k)) {
            synchronized (totals) {
                totals[0]++;
            }
        }
    }

    /** {@code k} is gone: no longer an item (its value leaves the result). */
    public void drop(K k) {
        dirty.remove(k);
        result.remove(k);
    }

    /** The live result after recomputing exactly the marked items. */
    public java.util.Map<K, V> read() {
        long n = 0;
        if (!dirty.isEmpty()) {
            final java.util.List<K> ks = new java.util.ArrayList<>(dirty);
            dirty.clear();
            for (final K k : ks) {
                final V v = compute.apply(k);
                if (v == null) {
                    result.remove(k);
                } else {
                    result.put(k, v);
                }
                n++;
            }
        }
        synchronized (totals) {
            totals[1] += n;
            totals[2]++;
            totals[3] += result.size();
        }
        return view;
    }

    public String name() {
        return name;
    }

    /** Per structure: marked, recomputed, questions, and the result's mean size per question. */
    public static String report() {
        final StringBuilder sb = new StringBuilder("MAINTAINED (marked -> recomputed per question, against the result's size):");
        TOTALS.forEach((k, t) -> sb.append(String.format("%n  %-28s %,d questions: %,d marked, %,d recomputed = %.2f per question; "
                        + "result %.1f items", k, t[2], t[0], t[1], t[2] == 0 ? 0.0 : t[1] / (double) t[2],
                t[2] == 0 ? 0.0 : t[3] / (double) t[2])));
        return sb.toString();
    }
}
