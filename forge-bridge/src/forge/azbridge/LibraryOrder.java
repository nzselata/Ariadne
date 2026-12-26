package forge.azbridge;

import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * The one place that knows how Forge orders a library. Callers speak in TOP/BOTTOM and never touch
 * {@code zone.add()} for ordering.
 *
 * <p><b>The convention:</b> index 0 is the TOP of the library. {@code Zone.add(c)} APPENDS
 * ({@code cardList.add(c)}, Zone.java) while drawing takes {@code library.get(0)} (Player.java), so
 * a plain {@code add} puts a card on the BOTTOM and the top card is the earliest-added one.
 *
 * <p><b>Why this class exists:</b> reasoning in insertion order instead of top/bottom is what
 * produced the belief-determinization bug -- the weighted "chosen" cards were added after the
 * leftover pool, so they sat at the bottom and were never drawn, and every belief-weighted
 * determinization was silently uniform. The same inverted comment had to be repeated at three call
 * sites to keep it from happening again. Now it is stated once, here, and enforced by
 * {@code tools/test_library_order.py}.
 */
final class LibraryOrder {
    private LibraryOrder() {
    }

    /** The player's library, top card first. Empty list if the player has no library. */
    static List<Card> topToBottom(Player player) {
        Zone library = player == null ? null : player.getZone(ZoneType.Library);
        if (library == null) {
            return new ArrayList<>();
        }
        return new ArrayList<>(new CardCollection(library.getCards()));
    }

    /** The top {@code n} cards (fewer if the library is smaller), top card first. */
    static List<Card> topN(Player player, int n) {
        List<Card> cards = topToBottom(player);
        return new ArrayList<>(cards.subList(0, Math.min(Math.max(n, 0), cards.size())));
    }

    /**
     * Replace the library with exactly {@code cards}, the first element on top. The caller's list is
     * not modified. Cards must already belong to this player's library (or have been removed from
     * another zone by the caller) -- this only reorders, it does not change ownership.
     */
    static void setFromTop(Player player, List<Card> cards) {
        Zone library = player == null ? null : player.getZone(ZoneType.Library);
        if (library == null) {
            return;
        }
        for (Card card : new CardCollection(library.getCards())) {
            library.remove(card);
        }
        for (Card card : cards) {   // append in order => cards.get(0) lands at index 0 = top
            library.add(card);
        }
    }

    /** Uniformly reshuffle the library in place. */
    static void shuffle(Player player, Random rng) {
        shufflePreservingKnown(player, rng, 0, 0);
    }

    /**
     * Reshuffle only the part of the library the player does NOT know: the first {@code knownTop}
     * cards and the last {@code knownBottom} cards keep their exact positions, the middle is
     * shuffled.
     *
     * <p>A library is not uniformly unknown -- after a scry you know exactly which cards are on top
     * and in what order. Determinization has to sample subject to that, or search evaluates worlds
     * where the card you just chose to keep is not the one you draw.
     *
     * <p>Deliberately takes COUNTS rather than card ids: determinization runs on a GameCopier clone
     * whose Card objects are not the live ones, but zone ORDER is preserved by the copy, so "the
     * first K cards are known" transfers to the clone unchanged while ids would not.
     */
    static void shufflePreservingKnown(Player player, Random rng, int knownTop, int knownBottom) {
        if (knownTop <= 0 && knownBottom <= 0 && player != null
                && player.getZone(ZoneType.Library) != null && player.getZone(ZoneType.Library).size() >= 2
                && player.getZone(ZoneType.Library).azShuffleSlots(rng)) {
            return;   // the whole library is the middle: the same draws on the slots, nothing built
        }
        List<Card> cards = topToBottom(player);
        int n = cards.size();
        if (n < 2) {
            return;
        }
        int top = Math.max(0, Math.min(knownTop, n));
        int bottom = Math.max(0, Math.min(knownBottom, n - top));
        List<Card> middle = new ArrayList<>(cards.subList(top, n - bottom));
        if (middle.size() < 2) {
            return;   // everything is known/pinned: nothing left to randomize
        }
        Collections.shuffle(middle, rng);
        List<Card> out = new ArrayList<>(n);
        out.addAll(cards.subList(0, top));
        out.addAll(middle);
        out.addAll(cards.subList(n - bottom, n));
        setFromTop(player, out);
    }

    /**
     * Rebuild the library as {@code top} followed by {@code rest} -- the shape every determinization
     * path needs: the cards that must be drawn go on top, the remainder underneath.
     */
    static void setTopThenRest(Player player, List<Card> top, List<Card> rest) {
        List<Card> all = new ArrayList<>(top.size() + rest.size());
        all.addAll(top);
        all.addAll(rest);
        setFromTop(player, all);
    }

    /**
     * Move every card in hand to the library, returning how many moved. Position is deliberately
     * unspecified: every caller rebuilds the whole library immediately afterwards. Used to collapse
     * hand + library into one hidden pool before re-dealing.
     */
    /** Move the top {@code n} library cards to hand, without drawing (no draw triggers): a re-deal, not a draw. */
    static void dealToHand(Player player, int n) {
        if (player == null || n <= 0) {
            return;
        }
        Zone hand = player.getZone(ZoneType.Hand);
        Zone library = player.getZone(ZoneType.Library);
        if (hand == null || library == null) {
            return;
        }
        for (Card card : topN(player, n)) {
            library.remove(card);
            hand.add(card);
        }
    }

    static int returnHandToLibrary(Player player) {
        if (player == null) {
            return 0;
        }
        Zone hand = player.getZone(ZoneType.Hand);
        Zone library = player.getZone(ZoneType.Library);
        if (hand == null || library == null) {
            return 0;
        }
        CardCollection handCards = new CardCollection(player.getCardsIn(ZoneType.Hand));
        for (Card card : handCards) {
            hand.remove(card);
            library.add(card);
        }
        return handCards.size();
    }
}
