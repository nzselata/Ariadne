package forge.azbridge;

import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** BLOODTHIRST IN THE COMBAT SEARCH. *** A bloodthirst creature enters with its N +1/+1
 * counters if an opponent was dealt damage this turn, so on our turn an attack that gets any damage through turns a
 * bigger creature on for the second main phase. Every combat outcome is valued as the main-2 state after it; while we
 * hold a bloodthirst creature that outcome's remaining mana can cast, the outcome is credited with what the counters
 * are worth there:
 *
 * <pre>  V(outcome) + [an opponent was dealt damage] * (V(outcome, cast WITH counters) - V(outcome, cast WITHOUT))</pre>
 *
 * *** THE DIFFERENCE, NOT THE CREATURE. *** It lands in main 2 either way, so valuing a line with the creature on the
 * board and another with it in hand would credit "getting in" with the whole creature the judge sees; only the counters
 * separate the lines. That prices throwing material away for a bigger creature. Main 2 is modelled for bloodthirst
 * creatures alone. Cast set: all of them if the outcome's sources pay for all, else the largest one they pay for
 * (mana value, then base power). The facts are Forge's: the keyword's magnitude, and Player.hasBloodthirst.
 */
final class Bloodthirst {
    private Bloodthirst() {
    }

    /** Outcomes credited, and those whose cast set was empty (not payable) though damage got through. */
    static final AtomicLong CREDITED = new AtomicLong(), UNPAYABLE = new AtomicLong(), NO_DAMAGE = new AtomicLong();
    /** Attack declarations with the free-planeswalker-kill rule stood down. */
    static final AtomicLong WALKER_RULE_OFF = new AtomicLong();
    /** Main-2 bloodthirst casts played (NetAgent.bloodthirstPick), and those the policy would not have picked. */
    static final AtomicLong CAST = new AtomicLong(), CAST_FORCED = new AtomicLong();

    /** The bloodthirst magnitude of a card (the largest "Bloodthirst:N" it has), 0 for none. */
    static int magnitude(Card c) {
        int n = 0;
        try {
            for (var kw : c.getKeywords()) {
                final String s = kw.getOriginal();
                if (s != null && s.startsWith("Bloodthirst:")) {
                    try {
                        n = Math.max(n, Integer.parseInt(s.substring("Bloodthirst:".length()).trim()));
                    } catch (NumberFormatException ignored) {
                        // a non-numeric magnitude is not modelled
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("Bloodthirst.magnitude", e);
        }
        return n;
    }

    /** Printed bloodthirst, by card name: the encoder asks for every card in hand on every encode, and a keyword walk
     *  allocates. Keyed on the name because no effect in the formats played grants bloodthirst. */
    private static final java.util.concurrent.ConcurrentHashMap<String, Boolean> BY_NAME = new java.util.concurrent.ConcurrentHashMap<>();

    static boolean isBloodthirst(Card c) {
        final String n = c.getName();
        return n != null && BY_NAME.computeIfAbsent(n, k -> magnitude(c) > 0);
    }

    /** {@code me}'s bloodthirst creatures among {@code hand}. */
    static List<Card> creatures(List<Card> hand) {
        final List<Card> out = new ArrayList<>();
        for (Card c : hand) {
            if (c.isCreature() && magnitude(c) > 0) {
                out.add(c);
            }
        }
        return out;
    }

    /** {@code me}'s hand as the overlay shows it (its hand substitution and the cards bounced into it, or the live hand). */
    static List<Card> handOf(Player me, CombatOverlay o) {
        if (o != null && o.hand.containsKey(me)) {
            return new ArrayList<>(o.hand.get(me));
        }
        final List<Card> out = new ArrayList<>();
        for (Card c : me.getCardsIn(ZoneType.Hand)) {
            out.add(c);
        }
        return out;
    }

    /** Whether an opponent of {@code me} was dealt damage this turn in this outcome: already (Forge's own record), or by
     *  the outcome (an opponent's life below its live total). */
    static boolean on(Player me, CombatOverlay o) {
        if (me.hasBloodthirst()) {
            return true;
        }
        if (o == null) {
            return false;
        }
        for (Player opp : me.getOpponents()) {
            final Integer l = o.life.get(opp);
            if (l != null && l < opp.getLife()) {
                return true;
            }
        }
        return false;
    }

    /** The overlay's tapped sources (its tapped overrides set true). */
    static Set<Integer> tappedIn(CombatOverlay o) {
        final Set<Integer> t = new HashSet<>();
        if (o != null) {
            for (Map.Entry<Integer, Boolean> e : o.tapped.entrySet()) {
                if (e.getValue()) {
                    t.add(e.getKey());
                }
            }
        }
        return t;
    }

    /** The cast set: all of {@code cands} if {@code me}'s sources (less {@code tapped}) pay for all, else the largest
     *  single one they pay for, else none. */
    static List<Card> castSet(Player me, List<Card> cands, Set<Integer> tapped) {
        if (cands.isEmpty()) {
            return List.of();
        }
        final List<CombatTricks.Source> src = CombatTricks.sources(me, tapped);
        if (payable(me, cands, src)) {
            return cands;
        }
        final List<Card> bySize = new ArrayList<>(cands);
        bySize.sort(Comparator.<Card>comparingInt(c -> -c.getCMC())
                .thenComparingInt(c -> -c.getCurrentState().getBasePower()).thenComparingInt(Card::getId));
        for (Card c : bySize) {
            if (payable(me, List.of(c), src)) {
                return List.of(c);
            }
        }
        return List.of();
    }

    private static boolean payable(Player me, List<Card> cards, List<CombatTricks.Source> src) {
        final List<CombatTricks.Use> uses = new ArrayList<>(cards.size());
        for (Card c : cards) {
            final SpellAbility fake = new SpellAbility.EmptySa(c, me);
            fake.setActivatingPlayer(me);
            uses.add(new CombatTricks.Use(fake, c.getManaCost(), 1));
        }
        try {
            return CombatTricks.paySet(uses, src, null) != null;
        } catch (RuntimeException e) {
            Failures.fail("Bloodthirst.payable", e);
            return false;
        }
    }

    /** Encoded card rows of a bloodthirst card in hand or on the stack: with its counters on, and off. */
    static final AtomicLong FEATURE_ON = new AtomicLong(), FEATURE_OFF = new AtomicLong();

    /**
     * {@code base}'s board with {@code cast} moved from {@code me}'s hand onto the battlefield, with each one's
     * bloodthirst counters when {@code counters}: the second main phase after the outcome, the creatures cast.
     */
    static CombatOverlay withCast(CombatOverlay base, Player me, List<Card> cast, boolean counters) {
        final Map<Integer, Integer> n = new java.util.HashMap<>();
        if (counters) {
            for (Card c : cast) {
                n.merge(c.getId(), magnitude(c), Integer::sum);
            }
        }
        return withCast(base, me, cast, n);
    }

    /** {@code base}'s board with {@code cast} moved from {@code me}'s hand onto the battlefield, each with the +1/+1
     *  counters {@code counters} gives it by card id (bloodthirst's, raid's). */
    static CombatOverlay withCast(CombatOverlay base, Player me, List<Card> cast, Map<Integer, Integer> counters) {
        final CombatOverlay w = new CombatOverlay();
        w.copyBoardFrom(base);
        w.phase = base.phase;
        w.turn = base.turn;
        w.activeSeat = base.activeSeat;
        w.canBlockMemo = base.canBlockMemo;
        final List<Card> hand = handOf(me, base);
        hand.removeAll(cast);
        w.hand.put(me, hand);
        w.fieldAdds.computeIfAbsent(me, k -> new ArrayList<>()).addAll(cast);
        for (Map.Entry<Integer, Integer> e : counters.entrySet()) {
            if (e.getValue() != 0) {
                w.counters.merge(e.getKey(), e.getValue(), Integer::sum);
            }
        }
        return w;
    }
}
