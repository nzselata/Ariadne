package forge.azbridge;

/**
 * A persistent int-keyed map (a 32-way radix trie on the key's bits) shared between a game's index and its copies'. A copy
 * takes the root; nothing is copied. A write by a holder whose token does not own a node on the key's path copies that
 * path (a few 32-slot nodes) and owns the copies, so later writes there are in place; a node the holder owns is written
 * in place. Two holders never write one node: each starts sharing with a token the other does not hold. Keys are card
 * ids: small, dense, non-negative.
 */
final class PIntMap<V> {
    private static final class Node {
        final Object owner;
        final Object[] a;

        Node(Object owner) {
            this.owner = owner;
            this.a = new Object[32];
        }

        Node(Node o, Object owner) {
            this.owner = owner;
            this.a = o.a.clone();
        }
    }

    private Node root;
    /** Levels below the root: the trie holds keys below 1 << (5 * (height + 1)). */
    private int height;

    PIntMap() {
    }

    /** A map sharing this one's contents: O(1). Neither side may write a node it does not own (the tokens see to it). */
    PIntMap<V> share() {
        final PIntMap<V> m = new PIntMap<>();
        m.root = root;
        m.height = height;
        return m;
    }

    @SuppressWarnings("unchecked")
    V get(int k) {
        Node n = root;
        if (n == null || k < 0 || (k >>> (5 * (height + 1))) != 0) {
            return null;
        }
        for (int level = height; level > 0; level--) {
            n = (Node) n.a[(k >>> (5 * level)) & 31];
            if (n == null) {
                return null;
            }
        }
        return (V) n.a[k & 31];
    }

    void put(Object token, int k, V v) {
        if (k < 0) {
            throw new IllegalArgumentException("PIntMap: negative key " + k);
        }
        if (root == null) {
            if (v == null) {
                return;
            }
            root = new Node(token);
            height = 0;
        }
        while ((k >>> (5 * (height + 1))) != 0) {
            if (v == null) {
                return;   // removing a key beyond the trie: nothing there
            }
            final Node r = new Node(token);
            r.a[0] = root;
            root = r;
            height++;
        }
        Node n = root.owner == token ? root : new Node(root, token);
        root = n;
        for (int level = height; level > 0; level--) {
            final int i = (k >>> (5 * level)) & 31;
            Node c = (Node) n.a[i];
            if (c == null) {
                if (v == null) {
                    return;
                }
                c = new Node(token);
            } else if (c.owner != token) {
                c = new Node(c, token);
            }
            n.a[i] = c;
            n = c;
        }
        n.a[k & 31] = v;
    }

    void clear() {
        root = null;
        height = 0;
    }
}
