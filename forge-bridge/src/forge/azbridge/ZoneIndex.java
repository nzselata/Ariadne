package forge.azbridge;

import forge.game.CardTraitBase;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.IdentityHashMap;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Questions over a zone's cards answered from its type kinds (ZoneCarriers) instead of a copy of the zone
 * filtered card by card.
 *
 * <p>{@link #countPresent}: CardTraitBase's IsPresent counts the cards of some players' zones that pass a Valid
 * restriction list. When every restriction begins, un-negated, with a type word a kind files (Creature, Land, Artifact,
 * Enchantment, Planeswalker), a card passes only if it has one of those types -- Card.isValid tests that word with the
 * same getType().hasStringType the kinds are filed by, before anything else -- so counting the kinds' cards through the
 * same isValid gives the stock count. Anything else returns -1 and the caller counts the stock way. A library with
 * unbuilt slots declines: an unbuilt slot has a type but is in no kind. -Daz.zoneindexaudit counts both ways every call.
 */
public final class ZoneIndex {
    public static final boolean AUDIT = AzFlags.on("zoneindexaudit");
    public static final AtomicLong AUDITED = new AtomicLong(), MISMATCH = new AtomicLong(), ANSWERED = new AtomicLong(),
            DECLINED = new AtomicLong();

    private ZoneIndex() {
    }

    private static final Object[] DECLINED_PARSE = new Object[0];
    private static final java.util.concurrent.ConcurrentHashMap<String, Object[]> PARSED = new java.util.concurrent.ConcurrentHashMap<>();

    private static Object[] parse(final String valid) {
        final String[] restrictions = valid.split(",");
        final int[] kinds = new int[restrictions.length];
        for (int i = 0; i < restrictions.length; i++) {
            final String r = restrictions[i];
            final int dot = r.indexOf('.');
            kinds[i] = ZoneCarriers.typeKind(dot < 0 ? r : r.substring(0, dot));
            if (kinds[i] < 0) {
                return DECLINED_PARSE;
            }
        }
        return new Object[]{restrictions, kinds};
    }

    /** IsPresent's players, as the stock block builds them ({@code allies}: IsPresent adds them for Any, IsPresent2 not). */
    public static List<Player> presentPlayers(final Player you, final String presentPlayer, final boolean allies) {
        final List<Player> out = new java.util.ArrayList<>();
        if (presentPlayer.equals("You") || presentPlayer.equals("Any")) {
            out.add(you);
        }
        if (presentPlayer.equals("Opponent") || presentPlayer.equals("Any")) {
            out.addAll(you.getOpponents());
        }
        if (allies && presentPlayer.equals("Any")) {
            out.addAll(you.getAllies());
        }
        return out;
    }

    /**
     * The number of distinct cards in {@code zones} of {@code players} that pass {@code valid} (a comma-separated
     * restriction list), or -1 when it cannot be answered from the type kinds.
     */
    public static int countPresent(final List<Player> players, final List<ZoneType> zones, final String valid,
                                   final Player activator, final Card source, final CardTraitBase sa) {
        // a script's restriction text never changes: its split and type kinds are parsed once (DECLINED marks one with
        // a leading word that is not a type kind)
        final Object[] parsed = PARSED.computeIfAbsent(valid, ZoneIndex::parse);
        if (parsed == DECLINED_PARSE) {
            DECLINED.incrementAndGet();
            return -1;
        }
        final String[] restrictions = (String[]) parsed[0];
        final int[] kinds = (int[]) parsed[1];
        for (final ZoneType zt : zones) {
            if (zt == ZoneType.Stack || zt == ZoneType.Flashback) {
                DECLINED.incrementAndGet();
                return -1;   // not a zone of the player's own
            }
            if (zt == ZoneType.Library) {
                for (final Player p : players) {
                    final Zone z = p.getZone(zt);
                    if (z != null && z.azPending()) {
                        DECLINED.incrementAndGet();
                        return -1;
                    }
                }
            }
        }
        // one kind: each card is in one zone of one player and appears once in that kind's list, so none repeats
        final IdentityHashMap<Card, Boolean> seen = kinds.length > 1 ? new IdentityHashMap<>() : null;
        int n = 0;
        for (final Player p : players) {
            for (final ZoneType zt : zones) {
                final Zone z = p.getZone(zt);
                for (final int k : kinds) {
                    final List<Card> cs = forge.game.Game.azCarriersIn(z, k);
                    for (int i = 0; i < cs.size(); i++) {
                        final Card c = cs.get(i);
                        if (zt == ZoneType.Battlefield && c.isPhasedOut()) {
                            continue;   // Player.getCardsIn(Battlefield) leaves phased-out cards out
                        }
                        if ((seen == null || seen.put(c, Boolean.TRUE) == null) && c.isValid(restrictions, activator, source, sa)) {
                            n++;
                        }
                    }
                }
            }
        }
        ANSWERED.incrementAndGet();
        return n;
    }

    /** -Daz.zoneindexaudit: an indexed count against the stock one. */
    public static void audit(final int indexed, final int stock, final String what) {
        AUDITED.incrementAndGet();
        if (indexed != stock && MISMATCH.incrementAndGet() <= 10) {
            System.out.println("[zoneindex] MISMATCH " + what + " indexed " + indexed + " stock " + stock);
            System.out.flush();
        }
    }

    public static String report() {
        return String.format("zoneindex: IsPresent counted from type kinds %,d, declined %,d%s",
                ANSWERED.get(), DECLINED.get(),
                AUDIT ? String.format(" | ZONE INDEX AUDIT: %,d compared, %,d mismatches", AUDITED.get(), MISMATCH.get()) : "");
    }
}
