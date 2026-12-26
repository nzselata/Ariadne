package forge.azbridge;

import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.CostPart;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** THE DEFENDER MAY MAKE A BLOCKER AFTER WE ATTACK. *** Once our attackers are declared and before blocks, a creature
 * token ability on their battlefield (Jade Mage, Krenko, Ant Queen) can put a fresh blocker in front of an attacker. The
 * attack search therefore offers the defender, per attack option, its block plans with each such activation made
 * (CombatSolver.addDefActResponses): the tokens are Forge's own prototypes, blocking in the live combat's predictions as
 * any creature does, laid on the outcome's board as {@link CombatOverlay#fieldAdds}, and played for real on a
 * roll-forward's copy ({@link CombatOverlay#defAct}). An attack is worth its worst response, so it is worth the worst of
 * no activation and each activation.
 *
 * <p>Only their PUBLIC board: a token spell or a flash creature in their hand is hidden information, the trick-reading
 * machinery's. Only abilities whose costs are mana and a tap of their own host, with no further effect; anything else
 * is counted as unmodelled and not offered. Each activation is offered with every token it makes blocking: a token kept
 * home could have been made at our end step as well, and offering it would charge every attack, and not holding back,
 * with a token the defender has either way.
 */
final class DefenderTokens {
    private DefenderTokens() {
    }

    /** The most activations of one untapped-cost ability offered (Jade Mage with six mana up: one, two or three). */
    static final int MAX_TIMES = 3;

    static final AtomicLong DECLS = new AtomicLong();
    static final AtomicLong ACTS = new AtomicLong();
    static final AtomicLong RESPONSES = new AtomicLong();
    static final AtomicLong SWARMS = new AtomicLong();
    static final AtomicLong UNMODELLED = new AtomicLong();
    static final AtomicLong UNPAYABLE = new AtomicLong();
    static final AtomicLong ROLLED = new AtomicLong();
    static final AtomicLong ROLL_MISSING = new AtomicLong();

    /**
     * One activation set: {@code sel} (a {@link CombatTricks#TOKEN} template used {@code times} times, paid), the tokens
     * it makes, the ids it taps (its paying sources, and its host when the cost taps it), and a key naming it.
     */
    record Act(CombatTricks.Sel sel, Card host, List<Card> protos, Set<Integer> tapped, String key) {
    }

    /** {@code opp}'s token activation sets payable now, for our seat {@code ctl}'s search. */
    static List<Act> acts(ExternalController ctl, Player opp) {
        final List<Act> out = new ArrayList<>();
        for (Card host : opp.getCardsIn(ZoneType.Battlefield)) {
            for (SpellAbility sa : host.getSpellAbilities()) {
                if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.getApi() != ApiType.Token) {
                    continue;
                }
                try {
                    addActs(ctl, opp, host, sa, out);
                } catch (RuntimeException e) {
                    Failures.fail("DefenderTokens.acts", e);
                }
            }
        }
        if (!out.isEmpty()) {
            DECLS.incrementAndGet();
            ACTS.addAndGet(out.size());
        }
        return out;
    }

    private static void addActs(ExternalController ctl, Player opp, Card host, SpellAbility sa, List<Act> out) {
        // at instant speed, on our turn: no sorcery-speed, own-turn-only or phase-limited ability
        if (sa.getRestrictions() == null || sa.getRestrictions().isSorcerySpeed() || sa.getRestrictions().isPlayerTurn()
                || !sa.getRestrictions().getPhases().isEmpty() || sa.isPwAbility()) {
            return;
        }
        final String script = sa.getParam("TokenScript");
        if (sa.getSubAbility() != null || script == null || script.contains(",")) {
            UNMODELLED.incrementAndGet();
            return;
        }
        boolean taps = false;
        for (CostPart p : sa.getPayCosts().getCostParts()) {
            switch (p.getClass().getSimpleName()) {
                case "CostTap" -> taps = true;
                case "CostPartMana" -> {
                }
                default -> {
                    UNMODELLED.incrementAndGet();
                    return;
                }
            }
        }
        if (taps && (host.isTapped() || host.hasSickness())) {
            return;
        }
        final int left = CombatTricks.activationsLeft(sa);
        final int per = TapEngine.amount(opp, new CombatOverlay(), host, sa, "TokenAmount", "1");
        if (left <= 0 || per <= 0) {
            return;
        }
        final int[] cost = CombatTricks.costOf(sa.getPayCosts().getTotalMana());
        final int maxTimes = taps ? 1 : Math.min(MAX_TIMES, left);
        for (int times = 1; times <= maxTimes; times++) {
            final CombatTricks.Tpl t = new CombatTricks.Tpl(sa, host, null, CombatTricks.TOKEN, 0, 0, cost, times, false);
            t.tapsHost = taps;
            final CombatTricks.Sel s = new CombatTricks.Sel();
            s.tpls.add(t);
            s.counts.add(times);
            if (!CombatTricks.payInto(s, CombatTricks.sources(opp, Set.of()))) {
                UNPAYABLE.incrementAndGet();
                return;                                    // more activations cannot be paid either
            }
            // identical tokens are one class to the block walk, so their number costs little; the board the judge reads
            // holds at most ZoneEncode.MAX_CARDS, so more would not be seen (as TapEngine clamps ours). A copy that makes
            // more blocks with the first ones it made.
            final int n = Math.min(per * times, ZoneEncode.MAX_CARDS);
            final List<Card> protos = TapEngine.tokens(ctl, opp.getGame(), script, sa, opp, n);
            if (protos.size() < n || !protos.get(0).isCreature()) {
                UNMODELLED.incrementAndGet();
                return;
            }
            final Set<Integer> tapped = new HashSet<>();
            for (Card c : s.paidBy) {
                tapped.add(c.getId());
            }
            if (taps) {
                tapped.add(host.getId());
            }
            out.add(new Act(s, host, protos, tapped, host.getId() + ":" + sa.getId() + "x" + times));
        }
    }

    /** Does {@code plan} block with every token of {@code protos}? */
    static boolean allBlock(List<Card[]> plan, List<Card> protos) {
        for (Card t : protos) {
            boolean in = false;
            for (Card[] pr : plan) {
                in |= pr[1] == t;
            }
            if (!in) {
                return false;
            }
        }
        return true;
    }

    static String readout() {
        return String.format("  DEFENDER BLOCKERS: %,d declarations with a token activation up, %,d activation sets, "
                + "%,d responses (%,d swarm plans built); %,d unmodelled, %,d unpayable; rolled %,d (%,d with a token missing "
                + "on the copy)%n",
                DECLS.get(), ACTS.get(), RESPONSES.get(), SWARMS.get(), UNMODELLED.get(), UNPAYABLE.get(), ROLLED.get(),
                ROLL_MISSING.get());
    }
}
