package forge.azbridge;

import java.util.Arrays;

/**
 * A long-keyed map with no boxing and no allocation per lookup: open addressing, linear probing. For the solver's band
 * memo, whose String key (built on every lookup, hit or miss) was a large share of all allocation. Not thread-safe;
 * values may not be null.
 */
final class LongObjMap<V> {
    private long[] keys;
    private Object[] vals;
    private boolean[] used;
    private int size;
    private int mask;

    LongObjMap() {
        this(64);
    }

    LongObjMap(int capacity) {
        final int c = Integer.highestOneBit(Math.max(8, capacity) * 2 - 1);
        keys = new long[c];
        vals = new Object[c];
        used = new boolean[c];
        mask = c - 1;
    }

    private static int slot(long k) {
        final long h = k * 0x9E3779B97F4A7C15L;
        return (int) (h ^ (h >>> 32));
    }

    @SuppressWarnings("unchecked")
    V get(long k) {
        int i = slot(k) & mask;
        while (used[i]) {
            if (keys[i] == k) {
                return (V) vals[i];
            }
            i = (i + 1) & mask;
        }
        return null;
    }

    void put(long k, V v) {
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

    int size() {
        return size;
    }

    void clear() {
        if (size == 0) {
            return;
        }
        Arrays.fill(used, false);
        Arrays.fill(vals, null);
        size = 0;
    }

    /** The map's whole state, for {@link #restore}: a side computation's additions are then undone. */
    Object[] snapshot() {
        return new Object[]{keys.clone(), vals.clone(), used.clone(), size, mask};
    }

    void restore(Object[] s) {
        keys = (long[]) s[0];
        vals = (Object[]) s[1];
        used = (boolean[]) s[2];
        size = (Integer) s[3];
        mask = (Integer) s[4];
    }

    private void grow() {
        final long[] ok = keys;
        final Object[] ov = vals;
        final boolean[] ou = used;
        final int c = ok.length * 2;
        keys = new long[c];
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
