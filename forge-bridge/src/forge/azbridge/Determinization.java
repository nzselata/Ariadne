package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardFactory;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;
import forge.model.FModel;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * What a lookahead copy may know of hidden zones: our own library positions we know survive its shuffle
 * ({@link #knownPositions}, {@link #restoreKnown}), and under the estimate the copy inherits the live game's evidence
 * about the opponent ({@link #hideOnCopy}).
 *
 * <p>All library ordering goes through {@link LibraryOrder} -- see that class for why "top of
 * library" is not what a bare {@code zone.add()} gives you.
 */
final class Determinization {
    private Determinization() {
    }

    /**
     * The cards of our own library whose positions we know (scry, surveil, a mulligan tuck: GameSession's library
     * knowledge), read from a copy BEFORE it is shuffled. A copy hides our library's order because we cannot see it,
     * but the positions we chose or saw are part of what we know: shuffling them away lets a lookahead draw a card we
     * know is not next. Put back by {@link #restoreKnown} after the shuffle, which keeps every shuffle's random draws
     * unchanged.
     */
    record Known(List<Card> top, List<Card> bottom) {
        static final Known NONE = new Known(List.of(), List.of());
    }

    static Known knownPositions(Player copyMe, int knownTop, int knownBottom) {
        if (copyMe == null || knownTop <= 0 && knownBottom <= 0) {
            return Known.NONE;
        }
        // the known cards only, by position: an unbuilt library builds just those slots
        final Zone z = copyMe.getZone(ZoneType.Library);
        final int n = z == null ? 0 : z.size();
        final int top = Math.max(0, Math.min(knownTop, n));
        final int bottom = Math.max(0, Math.min(knownBottom, n - top));
        final List<Card> t = new ArrayList<>(top);
        final List<Card> b = new ArrayList<>(bottom);
        for (int i = 0; i < top; i++) {
            t.add(z.get(i));
        }
        for (int i = n - bottom; i < n; i++) {
            b.add(z.get(i));
        }
        return new Known(t, b);
    }

    static void restoreKnown(Player copyMe, Known k) {
        if (copyMe == null || k == null || k.top().isEmpty() && k.bottom().isEmpty()) {
            return;
        }
        if (copyMe.getZone(ZoneType.Library).azPinSlots(k.top(), k.bottom())) {
            KNOWN_RESTORED.incrementAndGet();
            return;
        }
        final List<Card> rest = new ArrayList<>(LibraryOrder.topToBottom(copyMe));
        rest.removeAll(k.top());
        rest.removeAll(k.bottom());
        final List<Card> out = new ArrayList<>(k.top().size() + rest.size() + k.bottom().size());
        out.addAll(k.top());
        out.addAll(rest);
        out.addAll(k.bottom());
        LibraryOrder.setFromTop(copyMe, out);
        KNOWN_RESTORED.incrementAndGet();
    }

    static final java.util.concurrent.atomic.AtomicLong KNOWN_RESTORED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Per lookahead copy: what our seat could see when the copy was made -- the ids of our hand and of every
     * public card -- and the two hidden sources a card can come out of: our library's composition, and the opponent's
     * estimated hidden cards (expected copies). Ids, names and numbers only -- nothing in a value may reach the Game
     * that keys it, or the weak entry never clears. {@code cache} holds built candidate lists per (source, zone).
     */
    record DrawInfo(java.util.Set<Integer> knownIds, int meId, Map<String, Integer> library,
                    Map<String, Double> oppHidden, Map<String, Object> cache) {
    }

    static final Map<Game, DrawInfo> DRAWS = Collections.synchronizedMap(new java.util.WeakHashMap<>());

    static final java.util.concurrent.atomic.AtomicLong CHOSEN_KNOWN = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A CARD OUR SEAT CHOOSES OUT OF A LIBRARY ON A COPY IS KNOWN THERE. *** A search (Diabolic Tutor, Evolving Wilds,
     * Liliana Vess's -2) picks a named card from a library whose composition we know: the card that leaves is the one we
     * chose, not a draw. Masked as the mean over our library (ZoneEncode.meanDraws), a tutored Grave Titan read as a
     * random card and a fetched land on the battlefield as a random card in play. What the copy draws, mills or reveals
     * from the top stays masked: its order is the copy's, not the game's.
     */
    static void chosenKnown(Game copy, Player decider, Iterable<Card> chosen) {
        final DrawInfo di = copy == null ? null : DRAWS.get(copy);
        if (di == null || decider == null || decider.getId() != di.meId() || chosen == null) {
            return;
        }
        for (Card c : chosen) {
            if (c != null && c.isInZone(ZoneType.Library)) {
                di.knownIds().add(c.getId());
                CHOSEN_KNOWN.incrementAndGet();
                if (TargetSearch.TRACE) {
                    System.out.println("  [known on copy] our search chose " + c.getName() + "#" + c.getId());
                }
            }
        }
    }
    /** One line for a run's log: the copies' hidden information. */
    static String redealReadout() {
        return String.format("HIDDEN ON COPIES (oppview=%s): " + KNOWN_RESTORED.get()
                        + " copies kept our known library positions | %,d hidden-card slots as means | %,d weighted zones, "
                        + "%,d with a tail slot",
                OppEstimate.ON ? "estimate" : "oracle", ZoneEncode.MEAN_DRAW_SLOTS.get(), ZoneEncode.MEAN_ZONES.get(),
                ZoneEncode.MEAN_TAILS.get());
    }

    /**
     * *** A LOOKAHEAD COPY STARTS FROM WHAT OUR SEAT KNOWS. *** (-Daz.oppview=estimate) GameCopier keeps every hidden
     * zone exactly. A copy is a new Game, so its opponent estimate would begin at what is public on the copied board;
     * it inherits the live game's evidence instead, and the draws it makes are read against that (DRAWS). Oracle mode
     * leaves the copy untouched.
     */
    static void hideOnCopy(Game live, Player liveMe, Game copy, Player copyMe, forge.deck.CardPool myPool) {
        if (!OppEstimate.ON || copy == null || copyMe == null) {
            return;
        }
        Player liveOpp = null;
        Player copyOpp = null;
        for (Player p : live.getPlayers()) {
            if (p != liveMe) {
                liveOpp = p;
            }
        }
        for (Player p : copy.getPlayers()) {
            if (p != copyMe) {
                copyOpp = p;
            }
        }
        if (liveOpp == null || copyOpp == null) {
            return;
        }
        final Map<String, Integer> ourLib = new java.util.TreeMap<>();
        for (Card c : LazyLibrary.idsAndNames(copyMe.getZone(ZoneType.Library))) {   // names only
            if (c.getName() != null && !c.getName().isEmpty()) {
                ourLib.merge(c.getName().toLowerCase(java.util.Locale.ROOT), 1, Integer::sum);
            }
        }
        // The copy's estimate starts from everything the opponent revealed in the LIVE game: a copy is a new Game, and
        // its own evidence would otherwise begin at what is public on the copied board.
        OppEstimate.inherit(live, liveOpp, copy, copyOpp);
        final java.util.Set<Integer> known = new java.util.HashSet<>();
        for (Card c : copyMe.getCardsIn(ZoneType.Hand)) {
            known.add(c.getId());
        }
        for (Player p : copy.getPlayers()) {
            for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile,
                    ZoneType.Command, ZoneType.Stack}) {
                for (Card c : p.getCardsIn(z)) {
                    known.add(c.getId());
                }
            }
        }
        DRAWS.put(copy, new DrawInfo(known, copyMe.getId(), ourLib,
                OppEstimate.unseenExpected(live, liveOpp, myPool), new java.util.concurrent.ConcurrentHashMap<>()));
    }


}
