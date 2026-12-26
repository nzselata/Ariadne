package forge.azbridge;

import forge.card.mana.ManaCost;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.Cost;
import forge.game.cost.CostDiscard;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayLife;
import forge.game.cost.CostSacrifice;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;

/**
 * *** WHAT AN UNLESS COST ASKS OF US, ON THE "YES" OF ITS DECISION. ***
 *
 * <p>"Pay X unless Y" was a bare yes/no: the yes carried only the effect kind of the asking ability, so 4 life, 2 life,
 * {R}{R}, {3} and a discard looked the same, and nothing said whether paying stops the effect (Sylvan Library putting a
 * card back, Masticore's sacrifice, a shockland entering tapped, a counterspell) or makes it happen (Chain Lightning's
 * copy). These columns say what we pay, what paying leaves us, which way the payment works, whose ability asks, and
 * what is at stake. The asking card rides in the option's card slot (its name), so the net reads the whole script of
 * what is asking, and the card at stake ({@link #stake}: the card Sylvan Library would put back, the spell a counter
 * would counter) in its second card slot, as a target does. Set only on that "yes"; zero on every other option.
 */
final class UnlessFeatures {
    private UnlessFeatures() {
    }

    static final String[] NAMES = {
        "unless_pay", "pay_mana", "pay_w", "pay_u", "pay_b", "pay_r", "pay_g", "pay_c", "pay_generic",
        "pay_life", "pay_discard", "pay_sacrifice", "pay_other", "mana_left_after", "life_left_after",
        "pay_switched", "pay_ours", "stake_mv", "stake_creature",
    };

    static float[] of(Cost cost, SpellAbility sa, Player me) {
        final float[] f = new float[NAMES.length];
        f[0] = 1f;
        int mana = 0;
        int life = 0;
        if (cost != null) {
            for (final CostPart p : cost.getCostParts()) {
                if (p instanceof CostPartMana pm) {
                    final ManaCost mc = pm.getMana();
                    if (mc != null) {
                        mana += mc.getCMC();
                        final int[] c = mc.getColorShardCounts();        // W U B R G C
                        for (int i = 0; i < 6 && i < c.length; i++) {
                            f[2 + i] += c[i] / 3f;
                        }
                        f[8] += mc.getGenericCost() / 3f;
                    }
                } else if (p instanceof CostPayLife) {
                    life += amount(p, sa);
                } else if (p instanceof CostDiscard) {
                    f[10] += amount(p, sa) / 3f;
                } else if (p instanceof CostSacrifice) {
                    f[11] += amount(p, sa) / 3f;
                } else {
                    f[12] = 1f;
                }
            }
        }
        f[1] = mana / 5f;
        f[9] = life / 10f;
        if (me != null) {
            try {
                f[13] = Math.max(0, forge.ai.ComputerUtilMana.getAvailableManaEstimate(me) - mana) / 5f;
            } catch (RuntimeException ignored) {
                Failures.fail("UnlessFeatures.manaEstimate", ignored);
                // an estimate that cannot be made leaves the slot at zero
            }
            f[14] = (me.getLife() - life) / 20f;
        }
        if (sa != null) {
            f[15] = sa.hasParam("UnlessSwitched") ? 1f : 0f;
            Player asker = sa.getActivatingPlayer();
            final Card host = sa.getHostCard();
            if (asker == null && host != null) {
                asker = host.getController();
            }
            f[16] = me != null && me.equals(asker) ? 1f : 0f;
            final Card at = stake(sa);
            if (at != null) {
                f[17] = at.getCMC() / 10f;
                f[18] = at.isCreature() ? 1f : 0f;
            }
        }
        return f;
    }

    /**
     * The card the payment is about, other than the asking card itself: the spell a counter would counter; else the card
     * a repeat loop is deciding (Sylvan Library asks once per chosen card, the current one last in its host's remembered
     * list); else the first card the effect targets. Null when there is none (Masticore's own sacrifice, a shockland).
     */
    static Card stake(SpellAbility sa) {
        if (sa == null) {
            return null;
        }
        try {
            for (SpellAbility s = sa; s != null; s = s.getSubAbility()) {
                if (s.getApi() == ApiType.Counter && s.getTargets() != null) {
                    final SpellAbility t = s.getTargets().getFirstTargetedSpell();
                    if (t != null && t.getHostCard() != null) {
                        return t.getHostCard();
                    }
                }
            }
            final Card host = sa.getHostCard();
            if (host != null) {
                Card last = null;
                for (final Object o : host.getRemembered()) {
                    if (o instanceof Card c && c != host) {
                        last = c;
                    }
                }
                if (last != null) {
                    return last;
                }
            }
            for (SpellAbility s = sa; s != null; s = s.getSubAbility()) {
                if (s.getTargets() != null) {
                    for (final Card c : s.getTargets().getTargetCards()) {
                        if (c != host) {
                            return c;
                        }
                    }
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("UnlessFeatures.stake", ignored);
            // a stake that cannot be read is no stake
        }
        return null;
    }

    private static int amount(CostPart p, SpellAbility sa) {
        try {
            return Math.max(1, p.getAbilityAmount(sa));
        } catch (RuntimeException e) {
            Failures.fail("UnlessFeatures.amount", e);
            return 1;                                   // an X or a count the cost cannot read now
        }
    }
}
