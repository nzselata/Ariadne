package forge.game.card;

import com.google.common.collect.ForwardingMap;
import com.google.common.collect.Maps;
import com.google.common.collect.Table;
import com.google.common.collect.TreeBasedTable;

import java.util.Map;

public final class CardChangedWords extends ForwardingMap<String, String> {

    class WordHolder {
        public String oldWord;
        public String newWord;

        public boolean clear = false;

        WordHolder() {
            this.clear = true;
        }
        WordHolder(String oldWord, String newWord) {
            this.oldWord = oldWord;
            this.newWord = newWord;
        }
    }

    // AZ BRIDGE PATCH: created on the first change. Every Card carries two of these and nearly all stay empty, while
    // game copies and LKI snapshots construct Cards by the thousand. A missing table reads as an empty one.
    private Table<Long, Long, WordHolder> map;

    private Table<Long, Long, WordHolder> table() {
        if (map == null) {
            map = TreeBasedTable.create();
        }
        return map;
    }

    private boolean isDirty = false;
    private Map<String, String> resultCache = Maps.newHashMap();

    public CardChangedWords() {
    }

    public Long addEmpty(final long timestamp, final long staticId) {
        final Long stamp = timestamp;
        table().put(stamp, staticId, new WordHolder()); // Table doesn't allow null value
        isDirty = true;
        return stamp;
    }

    public Long add(final long timestamp, final long staticId, final String originalWord, final String newWord) {
        final Long stamp = timestamp;
        table().put(stamp, staticId, new WordHolder(originalWord, newWord));
        isDirty = true;
        return stamp;
    }

    public boolean remove(final Long timestamp, final long staticId) {
        isDirty = true;
        return map != null && map.remove(timestamp, staticId) != null;
    }

    @Override
    public void clear() {
        super.clear();
        if (map != null) {
            map.clear();
        }
        isDirty = true;
    }

    void copyFrom(final CardChangedWords other) {
        if (map != null) {
            map.clear();
        }
        if (other.map != null && !other.map.isEmpty()) {
            table().putAll(other.map);
        }
        isDirty = true;
    }

    /**
     * Converts this object to a {@link Map}.
     *
     * @return a map of strings to strings, where each changed word in this
     * object is mapped to its corresponding replacement word.
     */
    @Override
    protected Map<String, String> delegate() {
        refreshCache();
        return resultCache;
    }

    private void refreshCache() {
        if (isDirty) {
            resultCache.clear();
            for (final WordHolder ccw : this.map == null ? java.util.List.<WordHolder>of() : this.map.values()) {
                // is empty pair is for resetting the data, it is done for Volrath’s Shapeshifter
                if (ccw.clear) {
                    resultCache.clear();
                    continue;
                }

                // changes because a->b and b->c (resulting in a->c)
                final Map<String, String> toBeChanged = Maps.newHashMap();
                for (final Entry<String, String> e : resultCache.entrySet()) {
                    if (e.getValue().equals(ccw.oldWord)) {
                        toBeChanged.put(e.getKey(), ccw.newWord);
                    }
                }
                resultCache.putAll(toBeChanged);

                // the actual change (b->c)
                resultCache.put(ccw.oldWord, ccw.newWord);
            }

            isDirty = false;
        }
    }
}
