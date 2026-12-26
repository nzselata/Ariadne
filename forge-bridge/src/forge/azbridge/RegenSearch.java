package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.cost.CostPart;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Against a threat on the stack, is paying a regeneration's non-mana cost better than letting the creature die?
 * (Vampire Warlord: sacrifice another creature.) The regeneration rule pays a cost of mana alone without asking; a cost
 * that spends a card is a real choice, so it is judged: one board where the creature dies, and one board per card the
 * cost could take where it survives (tapped, its damage gone) and that card is paid. The judge values them in one batch,
 * and the rule plays the regeneration only when a paying board wins, with that board's card staged for the payment
 * (CostSolver.STAGED), so the card judged is the card paid. Against combat damage the same regeneration is a trick of
 * the combat search (CombatTricks.catalogue, REGEN), which knows what a sacrificed combatant would have dealt.
 *
 * <p>Every board kills what dies anyway ({@code doomed}: our creatures the stack removes). Without that, sacrificing a
 * creature a sweeper is about to kill looks like losing a creature, and the classic play -- feed the Warlord the
 * creature that was dying -- is never found.
 *
 * <p>A cost part this does not model (more than one card, two card choices, anything but mana, life and one card) is a
 * loud expected failure, and the regeneration is not played: never a blind payment.
 */
final class RegenSearch {

    private RegenSearch() {
    }

    /** The search's verdict: pay, with {@code card} for {@code part} (both null for a cost of mana and life alone). */
    record Pay(CostPart part, Card card) {
    }

    static final AtomicLong SEARCHED = new AtomicLong();
    static final AtomicLong PAID = new AtomicLong();
    static final AtomicLong DECLINED = new AtomicLong();
    static final AtomicLong UNMODELLED = new AtomicLong();

    /**
     * The payment that saves {@code c} through {@code sa}, when the judge prefers it to {@code c} dying; null otherwise
     * (dying is better, nothing to pay with, a cost this does not model, or no judge).
     */
    static Pay decide(ExternalController ctl, SpellAbility sa, Card c, Collection<Card> doomed) {
        final NetAgent agent = ctl.solverAgent();
        final Player me = ctl.getPlayer();
        final Game g = ctl.getGame();
        if (agent == null || me == null || g == null || sa.getPayCosts() == null) {
            return null;
        }
        CostPart cardPart = null;
        int life = 0;
        for (CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostPartMana) {
                continue;
            }
            if (part instanceof forge.game.cost.CostPayLife) {
                life += part.getAbilityAmount(sa);
                continue;
            }
            if (cardPart == null && CostSolver.oneCardChoices(me, sa, part) != null) {
                cardPart = part;
                continue;
            }
            UNMODELLED.incrementAndGet();
            Failures.expected("RegenSearch.cost", "a regeneration cost part the search does not model: " + part
                    + " (" + sa.getHostCard() + ")");
            return null;
        }
        final List<Card> payWith = new ArrayList<>();
        if (cardPart == null) {
            payWith.add(null);
        } else {
            for (Card f : CostSolver.oneCardChoices(me, sa, cardPart)) {
                if (f != c) {                                 // the creature never pays for its own shield
                    payWith.add(f);
                }
            }
            if (payWith.isEmpty()) {
                return null;
            }
        }
        SEARCHED.incrementAndGet();
        final List<CombatOverlay> boards = new ArrayList<>();
        final CombatOverlay die = board(doomed, null);
        die.kill(c);
        boards.add(die);
        for (Card f : payWith) {
            final CombatOverlay o = board(doomed, c);
            o.tapped.put(c.getId(), Boolean.TRUE);
            o.damage.put(c.getId(), 0);
            if (f != null) {
                CostSolver.applyChosen(me, cardPart, List.of(f), o);
            }
            if (life > 0) {
                o.life.put(me, me.getLife() - life);
            }
            boards.add(o);
        }
        final float[] val = agent.valuer().handValues(g, ctl.seatIndex(), boards, "spell");
        if (val == null) {
            Failures.fail("RegenSearch.decide", "the judge valued none of the regeneration boards");
            return null;
        }
        int best = 0;
        for (int i = 1; i < val.length && i < boards.size(); i++) {
            if (val[i] > val[best]) {
                best = i;
            }
        }
        if (ExternalController.traceCast()) {
            final StringBuilder sb = new StringBuilder("  [regen-search] " + name(c) + ": dies " + String.format("%.4f", val[0]));
            for (int i = 0; i < payWith.size(); i++) {
                sb.append(" | pay ").append(payWith.get(i) == null ? "(no card)" : name(payWith.get(i)))
                        .append(String.format(" %.4f", val[i + 1]));
            }
            sb.append(" | doomed ").append(names(doomed)).append(best == 0 ? " -> let it die" : " -> regenerate");
            System.out.println(sb + LogTag.where(g));
        }
        if (best == 0) {
            DECLINED.incrementAndGet();
            return null;
        }
        PAID.incrementAndGet();
        return new Pay(cardPart, payWith.get(best - 1));
    }

    /** A board where everything doomed is gone, except {@code saved}. */
    private static CombatOverlay board(Collection<Card> doomed, Card saved) {
        final CombatOverlay o = new CombatOverlay();
        o.postCombat = false;
        o.phase = null;
        for (Card d : doomed) {
            if (d != saved) {
                o.kill(d);
            }
        }
        return o;
    }

    private static String name(Card c) {
        return c.getName() + "#" + c.getId();
    }

    private static String names(Collection<Card> cs) {
        final List<String> out = new ArrayList<>();
        for (Card c : cs) {
            out.add(name(c));
        }
        return out.toString();
    }

    static String report() {
        return String.format("REGEN SEARCH: %,d non-mana regenerations judged, %,d paid, %,d let die, %,d with a cost "
                + "part it does not model (not played)", SEARCHED.get(), PAID.get(), DECLINED.get(), UNMODELLED.get());
    }
}
