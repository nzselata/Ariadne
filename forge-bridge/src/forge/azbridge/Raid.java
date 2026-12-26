package forge.azbridge;

import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.Trigger;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** RAID IN THE COMBAT SEARCH. *** Raid pays off when we attacked this turn, whether or not any damage got through, so
 * the attack that turns it on is any declaration with an attacker. Read from Forge's script, never from a card name: a
 * raid condition is a CheckSVar whose SVar counts the attackers declared this turn ({@code Count$AttackersDeclared},
 * Forge's own RaidTest). Three shapes:
 * <ul>
 *   <li>a creature whose enters trigger is raid-gated (Skyship Buccaneer's draw, Gorehorn Raider's 2 damage), cast in our
 *       second main phase after the attack;</li>
 *   <li>a creature that enters with counters if we attacked (Goblin Boarders' etbCounter), cast the same way;</li>
 *   <li>a permanent of ours with a raid-gated end-step trigger (Searslicer Goblin's token, Perforating Artist's
 *       torment), which fires at the end of any turn we attacked.</li>
 * </ul>
 * The combat search credits each outcome of an attack with what raid adds there (Valuer.addMain2, the difference rule
 * bloodthirst uses): the creatures cast in main 2 with their raid effect against without it, and each end-step trigger's
 * board against the outcome's own. The effects are TapEngine's (TapEngine.chain), one model for every caller; an effect
 * it does not model adds nothing and is counted there by kind.
 */
final class Raid {
    private Raid() {
    }

    /** Outcomes credited for raid creatures cast in main 2, and for end-step raid triggers. */
    static final AtomicLong CREDITED_CAST = new AtomicLong(), CREDITED_END = new AtomicLong();
    /** Main-2 casts of raid creatures played (NetAgent's main-2 cast), and those the policy would not have picked. */
    static final AtomicLong CAST = new AtomicLong(), CAST_FORCED = new AtomicLong();
    /** Main-1 casts of a raid or bloodthirst creature handed to the pre-combat root, and those it held for main 2. */
    static final AtomicLong HANDED = new AtomicLong(), HELD = new AtomicLong();

    private record Shape(boolean etb, int counters, boolean endStep) {
        boolean creature() {
            return etb || counters > 0;
        }
    }

    /** By card name: the shape is the printed card's (no effect in the formats played grants raid). */
    private static final ConcurrentHashMap<String, Shape> BY_NAME = new ConcurrentHashMap<>();

    private static Shape shape(Card c) {
        final String n = c.getName();
        if (n == null) {
            return new Shape(false, 0, false);
        }
        return BY_NAME.computeIfAbsent(n, k -> new Shape(etbTrigger(c) != null, raidCounters(c), !endStep(c).isEmpty()));
    }

    /** Is {@code check} (a CheckSVar's name) on {@code c} a raid condition: the attackers declared this turn, at least one? */
    private static boolean gated(Card c, String check) {
        if (check == null) {
            return false;
        }
        final String v = c.getSVar(check.trim());
        return v != null && v.trim().startsWith("Count$AttackersDeclared");
    }

    private static boolean gatedTrigger(Card c, Trigger t) {
        final String cmp = t.getParam("SVarCompare");
        return gated(c, t.getParam("CheckSVar")) && (cmp == null || "GE1".equals(cmp.trim()));
    }

    /** {@code c}'s raid-gated "when this enters" trigger, or null. */
    static Trigger etbTrigger(Card c) {
        try {
            for (Trigger t : c.getTriggers()) {
                if (t.getMode() != null && "ChangesZone".equals(t.getMode().name())
                        && "Battlefield".equals(t.getParam("Destination"))
                        && "Card.Self".equals(t.getParam("ValidCard")) && gatedTrigger(c, t)) {
                    return t;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("Raid.etbTrigger", e);
        }
        return null;
    }

    /** The +1/+1 counters {@code c} enters with if we attacked (an etbCounter keyword gated by raid), 0 for none. */
    static int raidCounters(Card c) {
        int n = 0;
        try {
            for (var kw : c.getKeywords()) {
                final String s = kw.getOriginal();
                if (s == null || !s.startsWith("etbCounter:P1P1:")) {
                    continue;
                }
                final String[] f = s.split(":");
                final java.util.regex.Matcher m = java.util.regex.Pattern.compile("CheckSVar\\$\\s*(\\w+)").matcher(s);
                if (f.length >= 3 && m.find() && gated(c, m.group(1))) {
                    try {
                        n += Integer.parseInt(f[2].trim());
                    } catch (NumberFormatException ignored) {
                        // a variable amount is not modelled
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("Raid.raidCounters", e);
        }
        return n;
    }

    /** {@code c}'s raid-gated "at the beginning of your end step" triggers. */
    static List<Trigger> endStep(Card c) {
        final List<Trigger> out = new ArrayList<>();
        try {
            for (Trigger t : c.getTriggers()) {
                if (t.getMode() != null && "Phase".equals(t.getMode().name())
                        && "End of Turn".equals(t.getParam("Phase")) && "You".equals(t.getParam("ValidPlayer"))
                        && gatedTrigger(c, t)) {
                    out.add(t);
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("Raid.endStep", e);
        }
        return out;
    }

    /** {@code t}'s ability, played by {@code me} (a trigger's activating player is set only when it fires), or null. */
    static SpellAbility abilityOf(Trigger t, Player me) {
        try {
            final SpellAbility sa = t.ensureAbility();
            if (sa != null && sa.getActivatingPlayer() == null) {
                sa.setActivatingPlayer(me);
            }
            return sa;
        } catch (RuntimeException e) {
            Failures.fail("Raid.abilityOf", e);
            return null;
        }
    }

    /** A "you may" trigger: declining it leaves the board as it was. */
    static boolean optional(Trigger t) {
        return t.hasParam("OptionalDecider");
    }

    /** Whether {@code c} is a raid creature: a creature card whose entering pays off for the attack. */
    static boolean isCreature(Card c) {
        return c.isCreature() && shape(c).creature();
    }

    /** Whether {@code c} has a raid end-step trigger. */
    static boolean hasEndStep(Card c) {
        return shape(c).endStep();
    }

    /** {@code me}'s raid creatures among {@code hand}. */
    static List<Card> creatures(List<Card> hand) {
        final List<Card> out = new ArrayList<>();
        for (Card c : hand) {
            if (isCreature(c)) {
                out.add(c);
            }
        }
        return out;
    }

    /**
     * Whether {@code me} attacked this turn in this outcome: already (Forge's own record, as Count$AttackersDeclared reads
     * it), or by the outcome's own declaration (CombatOverlay.attacked).
     */
    static boolean attacked(Player me, CombatOverlay o) {
        try {
            if (!me.getCreaturesAttackedThisTurn().isEmpty()) {
                return true;
            }
        } catch (RuntimeException e) {
            Failures.fail("Raid.attacked", e);
        }
        return o != null && o.attacked;
    }
}
