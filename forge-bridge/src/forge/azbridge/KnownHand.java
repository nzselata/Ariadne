package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.zone.ZoneType;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * *** THE CARDS OF THE OPPONENT'S HAND A SEAT KNOWS, FROM WHAT THE TABLE SAW. *** One tracker per game, updated at every
 * recorded decision of either seat (the rows a corpus holds), so the known set is a function of the decision sequence --
 * the same function tools/known_hand.py backfills from a corpus. Rules, in this order at each update, for each player:
 *
 * <ul>
 *   <li>LEAVING HAND: when copies of a card leave their hand, that many known copies stop being known. Not "the known
 *       one left": a player cannot tell the known copy from an unknown one of the same name.</li>
 *   <li>REVEAL: a 'discard' decision of the other seat while a Thoughtseize is on the stack is its caster choosing from
 *       the revealed hand: every card in it becomes known.</li>
 *   <li>BACK TO HAND: copies that leave their public zones (battlefield, graveyard, face-up exile) and enter their hand
 *       in the same step (a bounce, a regrowth) become known.</li>
 *   <li>TOP REVEALED: their library's top card the other seat could see at the previous update (Courser of Kruphix),
 *       entering their hand now, becomes known. Live only: a corpus never recorded what top card was visible, so the
 *       backfill cannot apply it.</li>
 * </ul>
 *
 * <p>*** KNOWN IS NEVER MORE THAN TRUE. *** Every rule moves a known count by at most the true hand's own change, so a
 * known count never exceeds the hand's. Draws never add knowledge. Keyed by global card row (ZoneEncode.indexOf).
 */
final class KnownHand {
    /** Cards whose resolution shows their caster the target's whole hand, the caster choosing from it. */
    private static final String[] REVEALERS = {"Thoughtseize"};

    @SuppressWarnings("unchecked")
    private final Map<Integer, Integer>[] prevHand = new Map[2];
    @SuppressWarnings("unchecked")
    private final Map<Integer, Integer>[] prevPub = new Map[2];
    /** known[p]: the cards of player p's hand the OTHER seat knows. */
    @SuppressWarnings("unchecked")
    private final Map<Integer, Integer>[] known = new Map[]{new TreeMap<>(), new TreeMap<>()};
    private final int[] prevTop = {-1, -1};

    static final java.util.concurrent.atomic.AtomicLong REVEALS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong BACK = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TOP = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UPDATES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong KNOWING = new java.util.concurrent.atomic.AtomicLong();

    void reset() {
        for (int p = 0; p < 2; p++) {
            prevHand[p] = null;
            prevPub[p] = null;
            known[p].clear();
            prevTop[p] = -1;
        }
    }

    /** One recorded decision of {@code seat} of decision type {@code type}, before it is encoded. */
    void update(Game g, int seat, String type) {
        final List<Player> players = g.getRegisteredPlayers();
        if (players.size() != 2) {
            return;
        }
        UPDATES.incrementAndGet();
        final boolean reveal = "discard".equals(type) && revealerOnStack(g);
        for (int p = 0; p < 2; p++) {
            final Player pl = players.get(p);
            // the maintained row counts -- the hand whole; the public zones face up, the battlefield's
            // view (no phased-out card)
            final Map<Integer, Integer> hand = VisibleCounts.rows(pl, new ZoneType[]{ZoneType.Hand}, 0, 0, 0);
            final Map<Integer, Integer> pub = VisibleCounts.rows(pl, new ZoneType[]{ZoneType.Battlefield}, 0,
                    VisibleCounts.FACE_DOWN | VisibleCounts.PHASED, 0);
            VisibleCounts.rows(pl, new ZoneType[]{ZoneType.Graveyard, ZoneType.Exile}, 0, VisibleCounts.FACE_DOWN, 0)
                    .forEach((k, v) -> pub.merge(k, v, Integer::sum));
            if (VisibleCounts.AUDIT) {
                VisibleCounts.audit(hand, counts(pl.getCardsIn(ZoneType.Hand), false), "known-hand hand");
                final Map<Integer, Integer> walk = new HashMap<>();
                for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile}) {
                    counts(pl.getCardsIn(z), true).forEach((k, v) -> walk.merge(k, v, Integer::sum));
                }
                VisibleCounts.audit(pub, walk, "known-hand public");
            }
            final Map<Integer, Integer> k = known[p];
            final Map<Integer, Integer> ph = prevHand[p];
            if (ph != null) {
                for (Map.Entry<Integer, Integer> e : ph.entrySet()) {
                    final int left = e.getValue() - hand.getOrDefault(e.getKey(), 0);
                    if (left > 0 && k.containsKey(e.getKey())) {
                        final int r = k.get(e.getKey()) - left;
                        if (r > 0) {
                            k.put(e.getKey(), r);
                        } else {
                            k.remove(e.getKey());
                        }
                    }
                }
            }
            if (reveal && p == 1 - seat) {
                k.clear();
                k.putAll(hand);
                REVEALS.incrementAndGet();
            }
            if (ph != null) {
                for (Map.Entry<Integer, Integer> e : hand.entrySet()) {
                    final int gained = e.getValue() - ph.getOrDefault(e.getKey(), 0);
                    if (gained <= 0) {
                        continue;
                    }
                    final int pubDrop = prevPub[p] == null ? 0
                            : prevPub[p].getOrDefault(e.getKey(), 0) - pub.getOrDefault(e.getKey(), 0);
                    int add = Math.min(gained, Math.max(0, pubDrop));
                    if (add < gained && prevTop[p] == e.getKey()) {
                        add++;
                        TOP.incrementAndGet();
                    }
                    if (add > 0) {
                        k.merge(e.getKey(), add, Integer::sum);
                        BACK.addAndGet(add);
                    }
                }
            }
            prevHand[p] = hand;
            prevPub[p] = pub;
            prevTop[p] = visibleTop(pl, players.get(1 - p));
        }
        if (!known[1 - seat].isEmpty()) {
            KNOWING.incrementAndGet();
        }
    }

    /** The cards of the opponent's hand {@code perspSeat} knows: global card row -> copies, in row order. */
    Map<Integer, Integer> of(int perspSeat) {
        return perspSeat == 0 || perspSeat == 1 ? known[1 - perspSeat] : Map.of();
    }

    private static int visibleTop(Player owner, Player viewer) {
        // the top card as the top card, not the whole library handed out
        final Card top = owner.getZone(ZoneType.Library).azTopCard();
        if (top == null) {
            return -1;
        }
        return top.mayPlayerLook(viewer) ? ZoneEncode.indexOf(top.getName()) : -1;
    }

    private static boolean revealerOnStack(Game g) {
        for (SpellAbilityStackInstance si : g.getStack()) {
            final Card c = si.getSourceCard();
            if (c == null) {
                continue;
            }
            for (String n : REVEALERS) {
                if (n.equals(c.getName())) {
                    return true;
                }
            }
        }
        return false;
    }

    private static Map<Integer, Integer> counts(Iterable<Card> cards, boolean faceUpOnly) {
        final Map<Integer, Integer> m = new HashMap<>();
        for (Card c : cards) {
            if (c == null || (faceUpOnly && c.isFaceDown())) {
                continue;
            }
            m.merge(ZoneEncode.indexOf(c.getName()), 1, Integer::sum);
        }
        return m;
    }

    static String readout() {
        return String.format("KNOWN HAND: %,d updates, %,d reveals, %,d copies seen going back to hand (%,d from a "
                        + "revealed top), %,d updates where the decider knew a card", UPDATES.get(), REVEALS.get(),
                BACK.get(), TOP.get(), KNOWING.get());
    }
}
