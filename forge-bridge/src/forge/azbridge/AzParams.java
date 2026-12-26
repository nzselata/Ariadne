package forge.azbridge;

import java.util.Collection;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.BiConsumer;
import java.util.function.BiFunction;
import java.util.function.Function;

/**
 * A card trait's parameter map, shared with the trait it was copied from until either side changes it.
 *
 * <p>Forge copies every trait's two parameter maps (CardTraitBase.copyHelper: {@code Maps.newHashMap(source)}) on every
 * card copy, and a game copy copies every card. A copy here is a view of its source: reads go straight to the source's
 * contents. Anything that could write it or depends on its iteration order -- a write, a view, iteration, equality --
 * first gives it a private map built exactly as the stock copy is (an empty HashMap filled with putAll from the source,
 * which sizes its table as {@code new HashMap<>(source)} does), so its contents and iteration order are the stock copy's.
 *
 * <p>The source stays an ordinary owner: its own reads and writes are HashMap's. When it is about to change while a
 * copy shares its current contents, it first saves those contents (again as {@code new HashMap<>(this)} builds them);
 * copies made before the change read that snapshot. Sources rarely change after being copied, so snapshots are rare.
 *
 * <p>Single-threaded per game: a game's copies are made and read on that game's thread.
 */
public final class AzParams extends HashMap<String, String> {
    private static final long serialVersionUID = 1L;

    /** Non-null: this map is a copy of {@code src} as it was at {@code srcVer}, not yet given its own contents. */
    private AzParams src;
    private int srcVer;
    /** Owner side: the version of its contents, whether a copy shares the current version, saved older versions. */
    private int ver;
    private boolean sharedNow;
    private HashMap<Integer, HashMap<String, String>> snaps;

    public AzParams() {
        super();
    }

    private AzParams(Map<String, String> m) {
        super(m);
    }

    /** What Maps.newHashMap(m) gave: a copy of {@code m} -- shared until it changes. */
    public static Map<String, String> copyOf(Map<String, String> m) {
        if (m instanceof AzParams p) {
            final AzParams owner = p.src != null ? p.src : p;
            final int v = p.src != null ? p.srcVer : p.ver;
            if (p.src == null) {
                p.sharedNow = true;
            }
            final AzParams c = new AzParams();
            c.src = owner;
            c.srcVer = v;
            return c;
        }
        return new AzParams(m);
    }

    /** A copy's source contents as they were when it was made (iteration only: reads use the raw paths below). */
    private Map<String, String> shared() {
        if (src.ver == srcVer) {
            return src.own();
        }
        return src.snaps.get(srcVer);
    }

    /** True while the source still holds the contents this copy was made from (its saved snapshot otherwise). */
    private boolean live() {
        return src.ver == srcVer;
    }

    private String rawGet(Object k) {
        return super.get(k);
    }

    private boolean rawContainsKey(Object k) {
        return super.containsKey(k);
    }

    private boolean rawContainsValue(Object v) {
        return super.containsValue(v);
    }

    private int rawSize() {
        return super.size();
    }

    /** The owner's own contents, read as a plain HashMap. */
    private Map<String, String> own() {
        return new java.util.AbstractMap<String, String>() {
            @Override
            public Set<Entry<String, String>> entrySet() {
                return AzParams.super.entrySet();
            }

            @Override
            public int size() {
                return AzParams.super.size();
            }

            @Override
            public String get(Object k) {
                return AzParams.super.get(k);
            }

            @Override
            public boolean containsKey(Object k) {
                return AzParams.super.containsKey(k);
            }
        };
    }

    /** A copy about to be written or iterated: its own contents, exactly as the stock copy would hold them. */
    private void materialize() {
        if (src != null) {
            final Map<String, String> d = shared();
            src = null;
            super.putAll(d);
        }
    }

    /** About to change (or hand out a view that could): a copy is given its own contents; an owner saves the shared ones. */
    private void beforeChange() {
        if (src != null) {
            materialize();
            ver++;   // its contents may now change: its version moves (forge.game.CardTraitBase's hot-key masks)
            return;
        }
        if (sharedNow) {
            if (snaps == null) {
                snaps = new HashMap<>();
            }
            final HashMap<String, String> snap = new HashMap<>();   // filled as new HashMap<>(this) fills itself
            snap.putAll(own());
            snaps.put(ver, snap);
            sharedNow = false;
        }
        ver++;
    }

    /** Changes whenever this map's contents may have changed. */
    public int azVersion() {
        return ver;
    }

    private record HotMask(int ver, long bits) {
    }

    /** Owner side: the presence bits of the hot keys for one version of its contents (published as one object). */
    private volatile HotMask hot;

    /**
     * Which of {@code keys} (at most 64) are present, as bits -- kept with the CONTENTS: an owner computes it once per
     * version, and every copy sharing that version reads the owner's, so copies never recompute it.
     */
    public long azHotMask(final String[] keys) {
        if (src != null) {
            if (live()) {
                return src.azHotMask(keys);
            }
            final Map<String, String> snap = src.snaps.get(srcVer);
            long b = 0L;
            for (int i = 0; i < keys.length; i++) {
                if (snap.containsKey(keys[i])) {
                    b |= 1L << i;
                }
            }
            return b;
        }
        HotMask h = hot;
        if (h == null || h.ver() != ver) {
            long b = 0L;
            for (int i = 0; i < keys.length; i++) {
                if (super.containsKey(keys[i])) {
                    b |= 1L << i;
                }
            }
            h = new HotMask(ver, b);
            hot = h;
        }
        return h.bits();
    }

    // ---- reads ----
    @Override
    public String get(Object key) {
        if (src == null) {
            return super.get(key);
        }
        return live() ? src.rawGet(key) : src.snaps.get(srcVer).get(key);
    }

    @Override
    public String getOrDefault(Object key, String dflt) {
        if (src == null) {
            return super.getOrDefault(key, dflt);
        }
        if (live()) {
            return src.rawContainsKey(key) ? src.rawGet(key) : dflt;
        }
        return src.snaps.get(srcVer).getOrDefault(key, dflt);
    }

    @Override
    public boolean containsKey(Object key) {
        if (src == null) {
            return super.containsKey(key);
        }
        return live() ? src.rawContainsKey(key) : src.snaps.get(srcVer).containsKey(key);
    }

    @Override
    public boolean containsValue(Object value) {
        if (src == null) {
            return super.containsValue(value);
        }
        return live() ? src.rawContainsValue(value) : src.snaps.get(srcVer).containsValue(value);
    }

    @Override
    public int size() {
        if (src == null) {
            return super.size();
        }
        return live() ? src.rawSize() : src.snaps.get(srcVer).size();
    }

    @Override
    public boolean isEmpty() {
        return size() == 0;
    }

    // ---- anything that writes, or hands out the map's own iteration ----
    @Override
    public Set<String> keySet() {
        beforeChange();
        return super.keySet();
    }

    @Override
    public Collection<String> values() {
        beforeChange();
        return super.values();
    }

    @Override
    public Set<Entry<String, String>> entrySet() {
        beforeChange();
        return super.entrySet();
    }

    @Override
    public void forEach(BiConsumer<? super String, ? super String> action) {
        materialize();
        super.forEach(action);
    }

    @Override
    public String put(String key, String value) {
        beforeChange();
        return super.put(key, value);
    }

    @Override
    public void putAll(Map<? extends String, ? extends String> m) {
        beforeChange();
        super.putAll(m);
    }

    @Override
    public String remove(Object key) {
        beforeChange();
        return super.remove(key);
    }

    @Override
    public boolean remove(Object key, Object value) {
        beforeChange();
        return super.remove(key, value);
    }

    @Override
    public void clear() {
        beforeChange();
        super.clear();
    }

    @Override
    public String putIfAbsent(String key, String value) {
        beforeChange();
        return super.putIfAbsent(key, value);
    }

    @Override
    public boolean replace(String key, String oldValue, String newValue) {
        beforeChange();
        return super.replace(key, oldValue, newValue);
    }

    @Override
    public String replace(String key, String value) {
        beforeChange();
        return super.replace(key, value);
    }

    @Override
    public void replaceAll(BiFunction<? super String, ? super String, ? extends String> function) {
        beforeChange();
        super.replaceAll(function);
    }

    @Override
    public String computeIfAbsent(String key, Function<? super String, ? extends String> f) {
        beforeChange();
        return super.computeIfAbsent(key, f);
    }

    @Override
    public String computeIfPresent(String key, BiFunction<? super String, ? super String, ? extends String> f) {
        beforeChange();
        return super.computeIfPresent(key, f);
    }

    @Override
    public String compute(String key, BiFunction<? super String, ? super String, ? extends String> f) {
        beforeChange();
        return super.compute(key, f);
    }

    @Override
    public String merge(String key, String value, BiFunction<? super String, ? super String, ? extends String> f) {
        beforeChange();
        return super.merge(key, value, f);
    }

    @Override
    public boolean equals(Object o) {
        materialize();
        return super.equals(o);
    }

    @Override
    public int hashCode() {
        materialize();
        return super.hashCode();
    }

    @Override
    public String toString() {
        materialize();
        return super.toString();
    }

    @Override
    public Object clone() {
        materialize();
        return new HashMap<>(this);
    }
}
