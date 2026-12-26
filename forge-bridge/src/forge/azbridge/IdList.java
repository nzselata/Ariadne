package forge.azbridge;

/**
 * An ordered list of card ids, shared between a game and its copies until one of them writes it: the zone index's carrier
 * lists (ZoneCarriers). A list is written in place only by the index whose token owns it; any other writer takes its
 * own copy first ({@link #own}), so a copy's lists cost one reference each until written, and a write costs the length
 * of the one list it touches.
 */
final class IdList {
    int[] a;
    int n;
    Object owner;

    IdList(Object owner) {
        this.a = new int[4];
        this.owner = owner;
    }

    private IdList(IdList o, Object owner) {
        this.a = java.util.Arrays.copyOf(o.a, Math.max(4, o.n));
        this.n = o.n;
        this.owner = owner;
    }

    /** This list if {@code token} owns it, else a copy that it owns. The caller stores the result where it read this. */
    IdList own(Object token) {
        if (owner == token) {
            return this;
        }
        WalkCensus.table("zone index: a shared list copied on its first write", n);
        return new IdList(this, token);
    }

    int size() {
        return n;
    }

    int get(int i) {
        return a[i];
    }

    void add(int i, int id) {
        if (n == a.length) {
            a = java.util.Arrays.copyOf(a, n * 2);
        }
        System.arraycopy(a, i, a, i + 1, n - i);
        a[i] = id;
        n++;
    }

    void add(int id) {
        add(n, id);
    }

    void remove(int i) {
        System.arraycopy(a, i + 1, a, i, n - i - 1);
        n--;
    }

    int indexOf(int id) {
        for (int i = 0; i < n; i++) {
            if (a[i] == id) {
                return i;
            }
        }
        return -1;
    }

    void clear() {
        n = 0;
    }
}
