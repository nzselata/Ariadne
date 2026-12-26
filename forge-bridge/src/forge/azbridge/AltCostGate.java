package forge.azbridge;

import forge.card.CardStateName;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardState;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Skip the static sweeps GameActionUtil runs to see what statics would do to a HYPOTHETICAL card
 * (a bestowed, face-down or other alternate-state copy of a card being cast, or that copy on the stack), when no
 * static in the game can reach that copy.
 *
 * <p>Those sweeps pass the copy as a preList: a continuous static reaches a preList card only through AffectedDefined,
 * through an AffectedZone naming the copy's zone, or as the copy's own characteristic-defining ability (the default
 * affected zone is the battlefield, and the copy is never there). So the gate keeps, per game, the union of every
 * AffectedZone and whether any AffectedDefined or granted continuous static exists, over every card that has been in
 * the game; the set only grows. The game is scanned on its first query (every zone but the library, so a lazy library
 * is never built) and every card that changes zone afterwards is added. A skipped probe also skips the reset sweep that
 * undoes it: with nothing applied to the copy, the board's applied statics are what they were.
 *
 * <p>-Daz.altcostgateaudit runs every skipped probe anyway and counts copies whose keywords, types, colours or P/T it
 * changed; it must read zero.
 */
public final class AltCostGate {
    private AltCostGate() {
    }

    public static final boolean AUDIT = AzFlags.on("altcostgateaudit");

    private static final class Reach {
        long zones;          // bit per ZoneType ordinal named by some continuous static's AffectedZone
        boolean defined;     // some continuous static uses AffectedDefined, or a granted continuous static reaches off the battlefield
    }

    private static final Map<Game, Reach> BY_GAME = java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());

    static final AtomicLong ASKED = new AtomicLong();
    static final AtomicLong SKIPPED = new AtomicLong();
    static final AtomicLong AUDITED = new AtomicLong();
    static final AtomicLong VIOLATIONS = new AtomicLong();
    private static final Map<String, AtomicLong> WHY_SWEPT = new java.util.concurrent.ConcurrentHashMap<>();

    private static void noteState(Reach r, CardState st) {
        for (final StaticAbility sa : st.getStaticAbilities()) {
            if (sa.checkMode(StaticAbilityMode.Continuous)) {
                if (sa.hasParam("AffectedDefined")) {
                    r.defined = true;
                    blame(sa.getHostCard() + " static AffectedDefined$ " + sa.getParam("AffectedDefined")
                            + (sa.hasParam("EffectZone") ? " EffectZone$ " + sa.getParam("EffectZone") : ""));
                }
                if (sa.hasParam("AffectedZone")) {
                    for (final ZoneType z : ZoneType.listValueOf(sa.getParam("AffectedZone"))) {
                        r.zones |= 1L << z.ordinal();
                    }
                    blame(sa.getHostCard() + ": AffectedZone$ " + sa.getParam("AffectedZone") + " | " + sa.getParam("Affected"));
                }
            }
        }
        // a continuous static granted at runtime (an effect's or trigger's SVar) is not on the card yet: any that names
        // where it reaches makes every probe sweep
        // a continuous static granted at runtime (an effect's or trigger's SVar) is read from its text: the zones its
        // AffectedZone names are added like a printed static's; AffectedDefined, a characteristic-defining ability or an
        // AffectedZone that cannot be read make every probe sweep
        for (final String v : st.getSVars().values()) {
            if (v == null || !v.contains("Continuous")) {
                continue;
            }
            if (v.contains("AffectedDefined") || v.contains("CharacteristicDefining")) {
                r.defined = true;
                blame("granted: " + v);
                continue;
            }
            final java.util.regex.Matcher m = AFFECTED_ZONE.matcher(v);
            while (m.find()) {
                try {
                    for (final ZoneType z : ZoneType.listValueOf(m.group(1))) {
                        r.zones |= 1L << z.ordinal();
                    }
                    blame("granted (" + c0(st) + "): AffectedZone$ " + m.group(1));
                } catch (RuntimeException e) {
                    Failures.fail("AltCostGate.noteState", e);
                    r.defined = true;
                    blame("granted, unreadable AffectedZone: " + v);
                }
            }
        }
    }

    private static String c0(CardState st) {
        return String.valueOf(st.getCard());
    }

    private static final java.util.regex.Pattern AFFECTED_ZONE = java.util.regex.Pattern.compile("AffectedZone\\$\\s*([A-Za-z,]+)");

    private static final Map<String, AtomicLong> BLAME = new java.util.concurrent.ConcurrentHashMap<>();

    private static void blame(String why) {
        final String k = why.replaceAll(" ?\\(\\d+\\)", "");
        BLAME.computeIfAbsent(k.length() > 200 ? k.substring(0, 200) : k, x -> new AtomicLong()).incrementAndGet();
    }

    private static void noteCard(Reach r, Card c) {
        for (final CardStateName sn : c.getStates()) {
            final CardState st = c.getState(sn);
            if (st != null) {
                noteState(r, st);
            }
        }
    }

    private static Reach reach(Game g) {
        Reach r = BY_GAME.get(g);
        if (r != null) {
            return r;
        }
        r = new Reach();
        for (final forge.game.player.Player p : g.getPlayers()) {
            for (final ZoneType zt : ZoneType.values()) {
                if (zt == ZoneType.Library) {
                    continue;   // a library card reaches nothing until it changes zone, which notes it
                }
                final Zone z = p.getZone(zt);
                if (z != null) {
                    for (final Card c : z.getCards()) {
                        noteCard(r, c);
                    }
                }
            }
        }
        for (final Card c : g.getStackZone().getCards()) {
            noteCard(r, c);
        }
        BY_GAME.put(g, r);
        return r;
    }

    /** A card changed zone: if its game has been scanned, add what its statics can reach. */
    public static void noteMoved(Card c) {
        if (c == null || c.getGame() == null) {
            return;
        }
        final Reach r = BY_GAME.get(c.getGame());
        if (r != null) {
            synchronized (r) {
                noteCard(r, c);
            }
        }
    }

    /** True when no static in {@code g} can reach {@code copy}, so the probe sweep (and its reset) can be skipped. */
    public static boolean canSkip(Game g, Card copy, ZoneType copyZone) {
        if (g == null || copy == null || copyZone == null) {
            return false;
        }
        ASKED.incrementAndGet();
        final Reach r = reach(g);
        final String why;
        if (r.defined) {
            why = "AffectedDefined or granted static";
        } else if ((r.zones & (1L << copyZone.ordinal())) != 0 && reachedBy(g, copy, copyZone) != null) {
            why = "AffectedZone " + copyZone + ": " + reachedBy(g, copy, copyZone);
        } else if (hasCda(copy)) {
            why = "the copy's characteristic-defining ability";
        } else {
            why = null;
        }
        if (why != null) {
            WHY_SWEPT.computeIfAbsent(why, k -> new AtomicLong()).incrementAndGet();
            return false;
        }
        SKIPPED.incrementAndGet();
        return true;
    }

    /**
     * The first live continuous static whose AffectedZone names the copy's zone and whose Affected filter the copy
     * passes, or null. Only reached when the game's scan says some static names that zone: a static whose filter
     * excludes the copy (instant and sorcery spells, the top card of a library) cannot change it. A static with no
     * Affected filter, or one that cannot be evaluated, counts as reaching.
     */
    private static String reachedBy(Game g, Card copy, ZoneType copyZone) {
        for (final forge.game.player.Player p : g.getPlayers()) {
            for (final ZoneType zt : ZoneType.values()) {
                if (zt == ZoneType.Library) {
                    continue;
                }
                final Zone z = p.getZone(zt);
                if (z == null) {
                    continue;
                }
                for (final Card host : z.getCards()) {
                    for (final StaticAbility sa : host.getStaticAbilities()) {
                        if (!sa.checkMode(StaticAbilityMode.Continuous) || !sa.hasParam("AffectedZone")) {
                            continue;
                        }
                        if (!ZoneType.listValueOf(sa.getParam("AffectedZone")).contains(copyZone)) {
                            continue;
                        }
                        if (!sa.hasParam("Affected")) {
                            return host.getName();
                        }
                        try {
                            if (copy.isValid(sa.getParam("Affected").split(","), host.getController(), host, sa)) {
                                return host.getName();
                            }
                        } catch (RuntimeException e) {
                            Failures.fail("AltCostGate.reachedBy", e);
                            return host.getName() + " (filter not evaluable)";
                        }
                    }
                }
            }
        }
        return null;
    }

    /**
     * The hypothetical copy (Spell.getAlternateHost) is built only for the probe sweep and for alternative-cost statics.
     * True when neither can use it: no alternative-cost static can exist in this game, and no static reaches the card's
     * zone (the copy keeps it), names cards by AffectedDefined, or is the card's own characteristic-defining ability.
     */
    public static boolean canSkipHost(Game g, Card source) {
        if (g == null || source == null) {
            return false;
        }
        final Zone z = g.getZoneOf(source);
        if (z == null || EnumScope.anyStaticMode(g, StaticAbilityMode.AlternativeCost)) {
            return false;
        }
        final Reach r = reach(g);
        if (r.defined || (r.zones & (1L << z.getZoneType().ordinal())) != 0) {
            return false;
        }
        for (final CardStateName sn : source.getStates()) {
            final CardState st = source.getState(sn);
            if (st != null) {
                for (final StaticAbility sa : st.getStaticAbilities()) {
                    if (sa.isCharacteristicDefining()) {
                        return false;
                    }
                }
            }
        }
        HOST_SKIPPED.incrementAndGet();
        return true;
    }

    static final AtomicLong HOST_SKIPPED = new AtomicLong();
    static final AtomicLong STACK_SKIPPED = new AtomicLong();

    /**
     * The stack copy (the card as it would be on the stack, for keywords statics grant spells there) is needed only if
     * some live static whose AffectedZone names the stack could match the card. Its Affected filter is tested on the card
     * itself; a filter naming casting or zones (which the copy changes) counts as matching.
     */
    public static boolean canSkipStackCopy(Game g, Card source) {
        if (AUDIT || g == null || source == null) {
            return false;
        }
        if (reach(g).defined) {
            return false;
        }
        for (final forge.game.player.Player p : g.getPlayers()) {
            for (final ZoneType zt : ZoneType.values()) {
                if (zt == ZoneType.Library) {
                    continue;
                }
                final Zone z = p.getZone(zt);
                if (z == null) {
                    continue;
                }
                for (final Card host : z.getCards()) {
                    for (final StaticAbility sa : host.getStaticAbilities()) {
                        if (!sa.checkMode(StaticAbilityMode.Continuous) || !sa.hasParam("AffectedZone")
                                || !ZoneType.listValueOf(sa.getParam("AffectedZone")).contains(ZoneType.Stack)) {
                            continue;
                        }
                        final String aff = sa.getParam("Affected");
                        if (aff == null || aff.matches("(?i).*(cast|zone).*")) {
                            return false;
                        }
                        try {
                            if (source.isValid(aff.split(","), host.getController(), host, sa)) {
                                return false;
                            }
                        } catch (RuntimeException e) {
                            Failures.fail("AltCostGate.canSkipStackCopy", e);
                            return false;
                        }
                    }
                }
            }
        }
        STACK_SKIPPED.incrementAndGet();
        return true;
    }

    private static boolean hasCda(Card c) {
        for (final StaticAbility sa : c.getStaticAbilities()) {
            if (sa.isCharacteristicDefining()) {
                return true;
            }
        }
        return false;
    }

    /** The copy's characteristics, for the audit. */
    public static long print(Card c) {
        long h = 0xcbf29ce484222325L;
        for (final forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            h = h * 31 + String.valueOf(k.getOriginal()).hashCode();
        }
        h = h * 31 + String.valueOf(c.getType()).hashCode();
        h = h * 31 + c.getColor().getColor();
        h = h * 31 + c.getNetPower();
        h = h * 31 + c.getNetToughness();
        return h;
    }

    public static void audit(boolean same) {
        AUDITED.incrementAndGet();
        if (!same) {
            VIOLATIONS.incrementAndGet();
        }
    }

    public static String report() {
        return String.format("ALT-COST GATE: %,d hypothetical copies and %,d stack copies not built, %,d probes "
                        + "asked, %,d skipped; swept because %s%s%n", HOST_SKIPPED.get(), STACK_SKIPPED.get(), ASKED.get(), SKIPPED.get(), WHY_SWEPT,
                AUDIT ? String.format(" | AUDIT: %,d skips re-run, %,d changed the copy (MUST be 0)", AUDITED.get(), VIOLATIONS.get()) : "")
                + "  reaching statics seen (scans): " + BLAME + System.lineSeparator();
    }
}
