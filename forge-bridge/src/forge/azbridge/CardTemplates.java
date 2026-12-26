package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * *** CARDS THAT EXIST ONLY TO BE READ: IN THE GAME, BUT OUTSIDE IT. *** A card we know only by name (one the opponent's
 * estimate says they may hold) has to be a real Forge card to be read the way a card in hand is: its spells, their
 * costs as its owner would pay them, its targeting. A card built with no game breaks Forge's property checks that read
 * the game; one built the ordinary way takes the game's next card id and changes the game being played. So each is built
 * against the game with an id of its own that no game ever reaches, and is never put in a zone.
 *
 * <p>*** A TEMPLATE WHOSE SPELLS ARE READ NEEDS A POSITIVE ID. *** Built with a negative id, a card comes out with no spell
 * abilities at all (its script's SP$ lines present, its ability lists empty), so every hidden trick read as nothing.
 * {@link #of} builds from the top of the positive range, counting down, far above any id a game hands out.
 * AltAnswers keeps its own negative range (it reads types, mana value, toughness and keywords, never spells, and its
 * features are pilot inputs, so its ids do not move): the two ranges never meet, so two templates never share an id.
 */
final class CardTemplates {
    private CardTemplates() {
    }

    private static final AtomicInteger READABLE_ID = new AtomicInteger(2_000_000_000);

    /** A fresh template of {@code name} owned by {@code owner} with card id {@code id}, or null when Forge has no such card. */
    static Card build(String name, Player owner, int id) {
        final forge.item.PaperCard pc = forge.StaticData.instance().getCommonCards().getCard(name);
        if (pc == null) {
            return null;
        }
        return forge.game.card.CardFactory.getCard(pc, owner, id, owner.getGame());
    }

    /** The lowest id {@link #of} hands out is far above this; no game reaches it. */
    private static final int READABLE_FLOOR = 1_000_000_000;

    /** Is {@code c} a template built by {@link #of} (a card read, never in a zone)? */
    static boolean isReadable(Card c) {
        return c != null && c.getId() > READABLE_FLOOR;
    }

    /** Per thread: the game the cache below belongs to, and its templates by "owner id|name". */
    private static final ThreadLocal<Object[]> CACHE = ThreadLocal.withInitial(() -> new Object[2]);

    /**
     * The template of {@code name} owned by {@code owner} in {@code owner}'s game, with its spells, built once per game and
     * thread (null cached too: Forge has no such card). *** KEYED BY OWNER. *** A spell's cost and targets are read as its
     * owner would cast it, so a template built for one player is not the other player's card.
     */
    @SuppressWarnings("unchecked")
    static Card of(String name, Player owner) {
        final Object[] slot = CACHE.get();
        final Game g = owner.getGame();
        if (slot[0] != g) {
            slot[0] = g;
            slot[1] = new HashMap<String, Card>();
        }
        final Map<String, Card> m = (Map<String, Card>) slot[1];
        final String key = owner.getId() + "|" + name;
        if (m.containsKey(key)) {
            return m.get(key);
        }
        Card c = null;
        try {
            c = build(name, owner, READABLE_ID.decrementAndGet());
        } catch (RuntimeException e) {
            Failures.fail("CardTemplates.of", e);
        }
        m.put(key, c);
        return c;
    }
}
