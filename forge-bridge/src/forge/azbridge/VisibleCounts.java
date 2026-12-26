package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * per player, the hand and the public zones (battlefield, graveyard, exile) as MAINTAINED counts by card
 * name and by card row, split into classes by what their readers filter on: the zone, whether the card is a token,
 * whether its owner is the zone's player, whether it is face down, whether it is phased out. A card delta moves that
 * one card's contribution from its old class to its new one; a reader sums the classes it wants. ZoneEncode's unseen pool
 * and count, OppEstimate's revealed cards and KnownHand's hand and public counts read these instead of walking the zones.
 * A game's first question reads its zones once. -Daz.visibleaudit compares every answer with the walk.
 */
public final class VisibleCounts {
    static final boolean AUDIT = AzFlags.on("visibleaudit");
    static final java.util.concurrent.atomic.LongAdder ASKED = new java.util.concurrent.atomic.LongAdder(),
            BUILT = new java.util.concurrent.atomic.LongAdder(), RETESTS = new java.util.concurrent.atomic.LongAdder(),
            AUDITED = new java.util.concurrent.atomic.LongAdder(), WRONG = new java.util.concurrent.atomic.LongAdder();
    private static final ZoneType[] ZONES = {ZoneType.Hand, ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile};
    static final int TOKEN = 1, OWNED = 2, FACE_DOWN = 4, PHASED = 8, NAMELESS = 16;

    private VisibleCounts() {
    }

    /** One card's place: its zone's player and zone, its flags, its name (lowercased) and its card row. */
    private record Contrib(int player, int zone, int flags, String name, int row) {
    }

    private static final class Bucket {
        final HashMap<String, Integer> names = new HashMap<>();
        final HashMap<Integer, Integer> rows = new HashMap<>();
        int total;
    }

    private static final class State {
        final HashMap<Integer, Contrib> byCard = new HashMap<>();
        /** Key: player id << 8 | zone index << 5 | flags. */
        final HashMap<Integer, Bucket> buckets = new HashMap<>();
    }

    private static int zoneIndex(ZoneType zt) {
        for (int i = 0; i < ZONES.length; i++) {
            if (ZONES[i] == zt) {
                return i;
            }
        }
        return -1;
    }

    private static Contrib contribOf(Card c) {
        final Zone z = c.getZone();
        if (z == null || z.getPlayer() == null || c.getName() == null || !z.contains(c)) {
            return null;
        }
        final int zi = zoneIndex(z.getZoneType());
        if (zi < 0) {
            return null;
        }
        final int flags = (c.isToken() ? TOKEN : 0) | (c.getOwner() == z.getPlayer() ? OWNED : 0)
                | (c.isFaceDown() ? FACE_DOWN : 0) | (c.isPhasedOut() ? PHASED : 0) | (c.getName().isEmpty() ? NAMELESS : 0);
        return new Contrib(z.getPlayer().getId(), zi, flags, c.getName().toLowerCase(Locale.ROOT),
                ZoneEncode.indexOf(c.getName()));
    }

    private static void apply(State s, Contrib v, int sign) {
        if (v == null) {
            return;
        }
        final Bucket b = s.buckets.computeIfAbsent((v.player() << 8) | (v.zone() << 5) | v.flags(), k -> new Bucket());
        b.names.merge(v.name(), sign, Integer::sum);
        b.rows.merge(v.row(), sign, Integer::sum);
        b.names.remove(v.name(), 0);
        b.rows.remove(v.row(), 0);
        b.total += sign;
    }

    private static State state(Game g) {
        final Deltas.Sink sink = Deltas.sink(g, Deltas.VISIBLE);
        State s = g.azVisible instanceof State ss ? ss : null;
        if (s == null) {
            sink.drainCards((id, k) -> { });
            s = new State();
            BUILT.increment();
            for (final Player p : g.getPlayers()) {
                for (final ZoneType zt : ZONES) {
                    final Zone z = p.getZone(zt);
                    if (z == null) {
                        continue;
                    }
                    for (final Card c : z.getCards()) {
                        final Contrib v = contribOf(c);
                        if (v != null) {
                            s.byCard.put(c.getId(), v);
                            apply(s, v, 1);
                        }
                    }
                }
            }
            g.azVisible = s;
            return s;
        }
        final State fs = s;
        sink.drainCards((id, k) -> {
            RETESTS.increment();
            apply(fs, fs.byCard.remove(id), -1);
            Card c = g.azFindBuilt(id);
            final Contrib v = c == null ? null : contribOf(c);
            if (v != null) {
                fs.byCard.put(id, v);
                apply(fs, v, 1);
            }
        });
        return s;
    }

    /** Whether a bucket's flags pass a reader's filter: {@code must} set, {@code mustNot} clear. */
    private static boolean pass(int flags, int must, int mustNot) {
        return (flags & must) == must && (flags & mustNot) == 0;
    }

    /** Name -> copies over {@code p}'s zones {@code zones}, with the flags {@code must} and without {@code mustNot}. */
    static Map<String, Integer> names(Player p, ZoneType[] zones, int must, int mustNot, int exileMustNot) {
        ASKED.increment();
        final State s = state(p.getGame());
        final Map<String, Integer> out = new HashMap<>();
        for (final ZoneType zt : zones) {
            final int zi = zoneIndex(zt);
            for (int f = 0; f < 32; f++) {
                if (!pass(f, must, mustNot | (zt == ZoneType.Exile ? exileMustNot : 0))) {
                    continue;
                }
                final Bucket b = s.buckets.get((p.getId() << 8) | (zi << 5) | f);
                if (b != null) {
                    b.names.forEach((n, k) -> out.merge(n, k, Integer::sum));
                }
            }
        }
        return out;
    }

    /** Card row -> copies over {@code p}'s zones, filtered as {@link #names}. */
    static Map<Integer, Integer> rows(Player p, ZoneType[] zones, int must, int mustNot, int exileMustNot) {
        ASKED.increment();
        final State s = state(p.getGame());
        final Map<Integer, Integer> out = new HashMap<>();
        for (final ZoneType zt : zones) {
            final int zi = zoneIndex(zt);
            for (int f = 0; f < 32; f++) {
                if (!pass(f, must, mustNot | (zt == ZoneType.Exile ? exileMustNot : 0))) {
                    continue;
                }
                final Bucket b = s.buckets.get((p.getId() << 8) | (zi << 5) | f);
                if (b != null) {
                    b.rows.forEach((r, k) -> out.merge(r, k, Integer::sum));
                }
            }
        }
        return out;
    }

    /** How many cards of {@code p}'s zones pass the filter (as {@link #names}): the buckets' totals, no card read. */
    static int total(Player p, ZoneType[] zones, int must, int mustNot, int exileMustNot) {
        ASKED.increment();
        final State s = state(p.getGame());
        int n = 0;
        for (final ZoneType zt : zones) {
            final int zi = zoneIndex(zt);
            for (int f = 0; f < 32; f++) {
                if (!pass(f, must, mustNot | (zt == ZoneType.Exile ? exileMustNot : 0))) {
                    continue;
                }
                final Bucket b = s.buckets.get((p.getId() << 8) | (zi << 5) | f);
                if (b != null) {
                    n += b.total;
                }
            }
        }
        return n;
    }

    static void audit(Object maintained, Object walk, String what) {
        AUDITED.increment();
        if (!java.util.Objects.equals(maintained, walk)) {
            WRONG.increment();
            if (WRONG.sum() <= 20) {
                System.out.println("[visibleaudit] " + what + ": maintained " + maintained + ", walk " + walk);
            }
        }
    }

    static String report() {
        return String.format("VISIBLE COUNTS: %,d questions, %,d games read once, %,d cards re-tested "
                        + "from deltas%s", ASKED.sum(), BUILT.sum(), RETESTS.sum(),
                AUDIT ? String.format("; audit: %,d compared, %,d WRONG (MUST be 0)", AUDITED.sum(), WRONG.sum()) : "");
    }
}
