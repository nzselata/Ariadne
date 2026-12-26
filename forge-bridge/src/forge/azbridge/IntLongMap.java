package forge.azbridge;

/**
 * An open-addressing map from int keys to long values, with OR-merge, for the delta sinks: an emission must not box or
 * allocate. Keys are card or player ids (never Integer.MIN_VALUE, the empty marker). The occupied slots are listed as
 * they fill, so visiting, moving out and clearing cost the entries held, never the table's capacity (which only grows).
 * A consumer of a sink drains whole and treats its entries as a set; they are visited in the order they were added.
 */
public final class IntLongMap {
    private static final int EMPTY = Integer.MIN_VALUE;
    private int[] keys;
    private long[] vals;
    /** The occupied slots, in the order they filled; the first {@code size} are live. */
    private int[] used;
    private int size;

    public IntLongMap() {
        this(16);
    }

    private IntLongMap(int cap) {
        keys = new int[cap];
        vals = new long[cap];
        used = new int[cap];
        java.util.Arrays.fill(keys, EMPTY);
    }

    public int size() {
        return size;
    }

    private static int slot(int key, int mask) {
        int h = key * 0x9E3779B9;
        return (h ^ (h >>> 16)) & mask;
    }

    /** value(key) |= v. */
    public void or(int key, long v) {
        if ((size + 1) * 4 >= keys.length * 3) {
            grow();
        }
        final int mask = keys.length - 1;
        int i = slot(key, mask);
        while (true) {
            final int k = keys[i];
            if (k == key) {
                vals[i] |= v;
                return;
            }
            if (k == EMPTY) {
                keys[i] = key;
                vals[i] = v;
                used[size++] = i;
                return;
            }
            i = (i + 1) & mask;
        }
    }

    public long get(int key) {
        final int mask = keys.length - 1;
        int i = slot(key, mask);
        while (true) {
            final int k = keys[i];
            if (k == key) {
                return vals[i];
            }
            if (k == EMPTY) {
                return 0L;
            }
            i = (i + 1) & mask;
        }
    }

    private void grow() {
        final int[] ok = keys;
        final long[] ov = vals;
        final int[] ou = used;
        final int n = size;
        keys = new int[ok.length * 2];
        vals = new long[ok.length * 2];
        used = new int[ok.length * 2];
        java.util.Arrays.fill(keys, EMPTY);
        size = 0;
        for (int j = 0; j < n; j++) {
            or(ok[ou[j]], ov[ou[j]]);
        }
    }

    public void putAll(IntLongMap o) {
        for (int j = 0; j < o.size; j++) {
            final int i = o.used[j];
            or(o.keys[i], o.vals[i]);
        }
    }

    /** The entries, moved into a new map sized to them; this one is left empty (its capacity kept, its slots cleared). */
    public IntLongMap takeAll() {
        int cap = 16;
        while (size * 4 >= cap * 3) {
            cap <<= 1;
        }
        final IntLongMap out = new IntLongMap(cap);
        for (int j = 0; j < size; j++) {
            final int i = used[j];
            out.or(keys[i], vals[i]);
            keys[i] = EMPTY;
            vals[i] = 0L;
        }
        size = 0;
        return out;
    }

    public interface Visitor {
        void visit(int key, long value);
    }

    public void forEach(Visitor v) {
        for (int j = 0; j < size; j++) {
            final int i = used[j];
            v.visit(keys[i], vals[i]);
        }
    }
}
