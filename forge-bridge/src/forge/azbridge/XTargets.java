package forge.azbridge;

import forge.game.GameEntity;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A TARGET THAT FIXES X. *** Spell Blast ({X}{U}: counter target spell with mana value X), Disembowel, Detonate,
 * Entrancing Melody: the target's restriction reads the spell's own mana X with an equality ({@code cmcEQX},
 * {@code powerEQX}), so each target is legal at exactly one X and choosing the target IS choosing X. There is nothing
 * for the X solver to decide.
 *
 * <p>Forge checks targets against the X written on the ability, and on our cast path that X is whatever the last
 * payability question left there (often nothing, read as 0). Such a spell was therefore never targetable: no option
 * was ever built for it, and it was never cast. Here a target's X is found by asking Forge's own targeting at each
 * payable X (never by parsing the restriction), and each (target, X) pair is one option whose X is set before
 * targeting.
 *
 * <p>Only a MANA X with an equality restriction on a single target. A bound ({@code LEX}, {@code GEX}) leaves X a
 * choice, and a non-mana X is decided where its cost is paid; both are left to the paths that already decide them.
 */
final class XTargets {
    private XTargets() {
    }

    private static final java.util.regex.Pattern EQ_X = java.util.regex.Pattern.compile("EQX\\b");

    static final AtomicLong LINES = new AtomicLong(), CASTS = new AtomicLong(), NONE = new AtomicLong();

    /**
     * The link of {@code sa}'s chain whose single target is restricted by an equality on the root's mana X, or null.
     */
    static SpellAbility link(SpellAbility sa) {
        if (sa == null || !manaX(sa)) {
            return null;
        }
        for (SpellAbility cur = sa; cur != null; cur = cur.getSubAbility()) {
            if (!cur.usesTargeting()) {
                continue;
            }
            final TargetRestrictions tr = cur.getTargetRestrictions();
            final String[] valid = tr == null ? null : tr.getValidTgts();
            if (valid == null) {
                continue;
            }
            for (final String v : valid) {
                if (v != null && EQ_X.matcher(v).find()) {
                    return cur.getMinTargets() == 1 && cur.getMaxTargets() == 1 && xIsPaid(sa) ? cur : null;
                }
            }
        }
        return null;
    }

    /** Does a target restriction of this ability read X at all (any comparison)? Such a set cannot be maintained: the
     *  answer moves with the X written on the ability, which no card event reports. */
    static boolean readsX(SpellAbility link) {
        final TargetRestrictions tr = link == null ? null : link.getTargetRestrictions();
        final String[] valid = tr == null ? null : tr.getValidTgts();
        if (valid == null) {
            return false;
        }
        for (final String v : valid) {
            if (v != null && v.matches(".*(EQ|LE|LT|GE|GT|NE)X\\b.*")) {
                return true;
            }
        }
        return false;
    }

    private static boolean manaX(SpellAbility sa) {
        try {
            return sa.getPayCosts() != null && sa.getPayCosts().getCostMana() != null
                    && sa.getPayCosts().getCostMana().getAmountOfX() > 0;
        } catch (RuntimeException e) {
            Failures.fail("XTargets.manaX", e);
            return false;
        }
    }

    /** The restriction's X is the mana paid for X (its SVar is Count$xPaid), not some other count named X. */
    private static boolean xIsPaid(SpellAbility sa) {
        final String def = sa.getHostCard() == null || !sa.getHostCard().hasSVar("X") ? "" : sa.getHostCard().getSVar("X");
        return def.contains("xPaid");
    }

    /**
     * Every (X, target key) of {@code sa} with X from 0 up to {@code cap}: the targets Forge's own targeting accepts at
     * that X (stack spells by their card, as every counterspell option is offered). Each target appears once, at the
     * one X that makes it legal. The X written on the ability is restored.
     */
    static List<int[]> lines(SpellAbility sa, Player me, int cap) {
        final SpellAbility link = link(sa);
        if (link == null || cap < 0) {
            return List.of();
        }
        final SpellAbility root = sa.getRootAbility();
        final Integer xWas = root.getXManaCostPaid();
        final List<int[]> out = new ArrayList<>();
        final Set<Integer> seen = new HashSet<>();
        try {
            sa.setActivatingPlayer(me);
            link.setActivatingPlayer(me);
            for (int x = 0; x <= cap; x++) {
                root.setXManaCostPaid(x);
                final TargetRestrictions tr = link.getTargetRestrictions();
                for (final GameEntity t : ExternalDecisionSupport.targetCandidatesBeforeChoosing(link, tr)) {
                    final int key = ExternalController.targetKey(t);
                    if (seen.add(key)) {
                        out.add(new int[]{x, key});
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("XTargets.lines", e);
            return List.of();
        } finally {
            root.setXManaCostPaid(xWas);
        }
        if (out.isEmpty()) {
            NONE.incrementAndGet();
        }
        return out;
    }

    /** Is some target of {@code sa} legal at an X its controller can pay now? */
    static boolean targetable(SpellAbility sa, Player me) {
        final Integer xWas = sa.getRootAbility().getXManaCostPaid();
        final int cap = XDecision.affordableX(sa, me);
        sa.getRootAbility().setXManaCostPaid(xWas);
        return !lines(sa, me, cap).isEmpty();
    }

    static String report() {
        return String.format("X FIXED BY TARGET (Spell Blast, Disembowel): %,d options offered, %,d cast, %,d asks with no "
                + "payable target", LINES.get(), CASTS.get(), NONE.get());
    }
}
