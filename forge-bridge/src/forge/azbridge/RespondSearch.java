package forge.azbridge;

import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A RESPONSE TO REMOVAL IS SEARCHED, NOT GUESSED. *** When an opponent's spell or ability on the
 * stack would remove a permanent of ours (Protect.incoming: aimed at it or swept) and we can do something besides pass,
 * every option of the decision -- passing, a protection grant, a pump, a blink, bouncing our own
 * creature, a counterspell -- is played on a game copy that carries the stack (StackCopy), the whole stack resolved,
 * and the board valued by the judge (NetAgent.respondPick through the probe). The best is played. Forge resolves every
 * effect, so a bounce's lost tempo and the card it saves are priced by the board itself.
 * A regeneration is never an option here: ExternalController's regeneration rule has already played it wherever a shield
 * saves the creature.
 *
 * <p>*** AND A DISCARD AIMED AT US. *** When an opponent's item on the stack would make us discard (Pilfer, Burglar Rat's
 * trigger, Seeker's Folly) and an option casts a card from our hand, the card it could take is cast before it goes: the
 * same search, the pass valued with the discard resolved on the copy, the cast with the card resolved first. Passing
 * with the only card the discard can take in hand throws that card away, which is the play this window exists for.
 *
 * <p>An option the probe cannot play exactly as the net would (a target or mode the option does not fix, a choice
 * during resolution, a stack it cannot copy) hands the whole decision back to the policy, counted: a dropped candidate
 * would silently reweight the choice among the rest. A solver pick ("respond"): never a rollout deviation point.
 */
final class RespondSearch {
    private RespondSearch() {
    }

    static final boolean TRACE = AzFlags.on("respondtrace");

    static final AtomicLong WINDOWS = new AtomicLong();
    /** Of WINDOWS: opened by a discard aimed at us (no permanent of ours threatened). */
    static final AtomicLong DISCARD_WINDOWS = new AtomicLong();
    static final AtomicLong SEARCHED = new AtomicLong();
    static final AtomicLong ACTED = new AtomicLong();
    static final AtomicLong PASSED = new AtomicLong();
    static final AtomicLong HANDED_BACK = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();

    /** Is a permanent of {@code me} threatened by an opponent's item on the stack? */
    static boolean threatened(Player me) {
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (!Protect.incoming(me, c).isEmpty()) {
                return true;
            }
        }
        return false;
    }

    /**
     * Would an opponent's item on the stack make {@code me} discard? A Discard in its chain whose player is us, by target
     * or by Defined (Opponent, Player). A discard we may choose instead of another cost (an UnlessCost) is not one: what
     * it takes is ours to pick when it resolves.
     */
    static boolean discardIncoming(Player me) {
        if (me == null || me.getGame() == null) {
            return false;
        }
        for (forge.game.spellability.SpellAbilityStackInstance si : me.getGame().getStack()) {
            final forge.game.spellability.SpellAbility sa = si.getSpellAbility();
            if (sa == null || sa.getActivatingPlayer() == null || me.equals(sa.getActivatingPlayer())) {
                continue;
            }
            for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                try {
                    if (x.getApi() != forge.game.ability.ApiType.Discard) {
                        continue;
                    }
                    final Iterable<Player> who = x.usesTargeting() && x.getTargets() != null
                            ? x.getTargets().getTargetPlayers()
                            : forge.game.ability.AbilityUtils.getDefinedPlayers(x.getHostCard(), x.getParam("Defined"), x);
                    if (who != null) {
                        for (Player p : who) {
                            if (me.equals(p)) {
                                return true;
                            }
                        }
                    }
                } catch (RuntimeException e) {
                    Failures.fail("RespondSearch.discardIncoming", e);   // an effect we cannot read opens no window
                }
            }
        }
        return false;
    }

    /** Does an option cast a card from our hand (what a discard aimed at us could take)? */
    static boolean castsFromHand(List<ExternalDecisionOption> options) {
        for (ExternalDecisionOption o : options) {
            if (!o.isPass && o.holdWindow < 0 && o.sourceAbility != null && o.sourceAbility.isSpell()
                    && o.sourceAbility.getHostCard() != null
                    && o.sourceAbility.getHostCard().isInZone(ZoneType.Hand)) {
                return true;
            }
        }
        return false;
    }

    /** The options this window weighs: the first pass and every real option but a counterspell (a hold is a pass that
     *  keeps mana; the pass stands for it). Null when there is nothing to weigh besides pass. */
    static boolean[] candidates(List<ExternalDecisionOption> options) {
        final boolean[] only = new boolean[options.size()];
        boolean pass = false;
        boolean act = false;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass) {
                if (!pass) {
                    only[i] = true;
                    pass = true;
                }
            } else if (o.holdWindow < 0 && !counterspell(o)) {
                only[i] = true;
                act = true;
            }
        }
        return pass && act ? only : null;
    }

    /**
     * *** A COUNTERSPELL IS NEVER WEIGHED HERE. *** The judge values the board one stack away; a counterspell's worth is
     * also what else it could counter later, which that board does not show. So it stays the policy's: it is not a
     * candidate, and when the search's best is to pass while one is castable, the decision goes back to the policy.
     */
    static boolean counterspell(ExternalDecisionOption o) {
        for (forge.game.spellability.SpellAbility x = o.sourceAbility; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.Counter) {
                return true;
            }
        }
        return false;
    }

    static boolean anyCounterspell(List<ExternalDecisionOption> options) {
        for (ExternalDecisionOption o : options) {
            if (!o.isPass && o.holdWindow < 0 && counterspell(o)) {
                return true;
            }
        }
        return false;
    }

    static final AtomicLong PASS_TO_POLICY = new AtomicLong();

    static String report() {
        return String.format("  RESPOND: %,d windows with something to do (" + DISCARD_WINDOWS.get()
                + " of them a discard aimed at us), %,d searched, %,d answered, %,d "
                + "passed, %,d handed back to the policy (an option not playable exactly on a copy), %,d passes left to the "
                + "policy (a counterspell castable), %.1f s%n",
                WINDOWS.get(), SEARCHED.get(), ACTED.get(), PASSED.get(), HANDED_BACK.get(), PASS_TO_POLICY.get(),
                NANOS.get() / 1e9);
    }
}
