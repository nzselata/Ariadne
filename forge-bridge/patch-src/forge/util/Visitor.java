package forge.util;

public interface Visitor<T> {
    /**
     * visit the object
     * the Visitor should return true it can be visit again
     * returning false means the outer function can stop
     *
     * @param object
     * @return boolean
     */
    boolean visit(T object);

    default boolean visitAll(Iterable<? extends T> objects) {
        // AZ BRIDGE PATCH: Forge's zone collections are indexable, and visiting them by index is the same
        // elements in the same order without an iterator per zone per sweep. No visitor mutates what it visits (an
        // iterator would have thrown if one did), so the index walk sees exactly what the iterator saw.
        if (objects instanceof forge.util.collect.FCollectionView<?> fc) {
            final int n = fc.size();
            for (int i = 0; i < n; i++) {
                @SuppressWarnings("unchecked")
                final T obj = (T) fc.get(i);
                if (!visit(obj)) {
                    return false;
                }
            }
            return true;
        }
        for (T obj : objects) {
            if (!visit(obj)) {
                return false;
            }
        }
        return true;
    }
}
