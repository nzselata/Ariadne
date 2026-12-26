package forge.azbridge;

import java.util.concurrent.ConcurrentHashMap;

/**
 * Card.isValid's parse of a restriction string ("!Creature.YouCtrl+Other"), done once
 * per distinct string instead of on every call. The parse is exactly the two String.split calls isValid made, so the
 * pieces are the same strings; the arrays are shared and must never be written.
 */
public final class ValidParse {

    private static final int MAX = 100_000;
    private static final ConcurrentHashMap<String, Parsed> CACHE = new ConcurrentHashMap<>();

    /** negated: the type began with '!'; type: the part before the first '.', '!' removed; props: the '+'-separated
     *  properties after it, or null when there is no '.'. */
    public record Parsed(boolean negated, String type, String[] props) {
    }

    private ValidParse() {
    }

    public static Parsed of(String restriction) {
        Parsed p = CACHE.get(restriction);
        if (p == null) {
            p = parse(restriction);
            if (CACHE.size() >= MAX) {
                CACHE.clear();
            }
            CACHE.put(restriction, p);
        }
        return p;
    }

    private static Parsed parse(String restriction) {
        final String[] incR = restriction.split("\\.", 2);
        boolean negated = false;
        String type = incR[0];
        if (type.startsWith("!")) {
            negated = true;
            type = type.substring(1);
        }
        return new Parsed(negated, type, incR.length > 1 ? incR[1].split("\\+") : null);
    }
}
