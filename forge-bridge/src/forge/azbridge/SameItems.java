package forge.azbridge;

import java.util.IdentityHashMap;
import java.util.List;

/**
 * Do two lists hold the same objects, each as many times, in any order? The carrier audits compare this way: the
 * carriers are kept in membership order, not zone order (ZoneCarriers), and the order is the player's choice wherever
 * it shows.
 */
public final class SameItems {
    private SameItems() {
    }

    public static boolean of(final List<?> a, final List<?> b) {
        if (a.size() != b.size()) {
            return false;
        }
        final IdentityHashMap<Object, int[]> n = new IdentityHashMap<>();
        for (final Object x : a) {
            n.computeIfAbsent(x, k -> new int[1])[0]++;
        }
        for (final Object x : b) {
            final int[] c = n.get(x);
            if (c == null || --c[0] < 0) {
                return false;
            }
        }
        return true;
    }
}
