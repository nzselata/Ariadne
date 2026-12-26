package forge.azbridge;

import java.util.Arrays;

/**
 * An int-keyed map with no boxing and no allocation per lookup: open addressing, linear probing. For the solver's hot
 * per-declaration memos, where a HashMap&lt;Integer, V&gt; with computeIfAbsent allocated a boxed key (card ids sit well
 * above Integer's cache) and a capturing lambda on every call. Not thread-safe; values may not be null (callers store a
 * sentinel for "computed, nothing").
 */
final class IntObjMap<V> {
    private int[] keys;
    private Object[] vals;
    private boolean[] used;
    private int size;
    private int mask;

    IntObjMap() {
        this(32);
    }

    IntObjMap(int capacity) {
        final int c = Integer.highestOneBit(Math.max(8, capacity) * 2 - 1);
        keys = new int[c];
        vals = new Object[c];
        used = new boolean[c];
        mask = c - 1;
    }

    private static int slot(int k) {
        final int h = k * 0x9E3779B9;
        return h ^ (h >>> 16);
    }

    @SuppressWarnings("unchecked")
    V get(int k) {
        int i = slot(k) & mask;
        while (used[i]) {
            if (keys[i] == k) {
                return (V) vals[i];
            }
            i = (i + 1) & mask;
        }
        return null;
    }

    void put(int k, V v) {
        if ((size + 1) * 2 > keys.length) {
            grow();
        }
        int i = slot(k) & mask;
        while (used[i]) {
            if (keys[i] == k) {
                vals[i] = v;
                return;
            }
            i = (i + 1) & mask;
        }
        used[i] = true;
        keys[i] = k;
        vals[i] = v;
        size++;
    }

    interface EntryVisitor<V> {
        void visit(int k, V v);
    }

    /** Every key put (a removed key keeps its slot with a null value). */
    @SuppressWarnings("unchecked")
    void forEachEntry(EntryVisitor<V> v) {
        for (int i = 0; i < keys.length; i++) {
            if (used[i]) {
                v.visit(keys[i], (V) vals[i]);
            }
        }
    }

    void clear() {
        if (size == 0) {
            return;
        }
        Arrays.fill(used, false);
        Arrays.fill(vals, null);
        size = 0;
    }

    private void grow() {
        final int[] ok = keys;
        final Object[] ov = vals;
        final boolean[] ou = used;
        final int c = ok.length * 2;
        keys = new int[c];
        vals = new Object[c];
        used = new boolean[c];
        mask = c - 1;
        size = 0;
        for (int i = 0; i < ok.length; i++) {
            if (ou[i]) {
                @SuppressWarnings("unchecked") final V v = (V) ov[i];
                put(ok[i], v);
            }
        }
    }
}
