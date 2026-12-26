package forge.azbridge;

import forge.game.card.Card;

import java.util.IdentityHashMap;
import java.util.function.BooleanSupplier;

/**
 * Per-card answers to Forge queries about a card's LASTING properties -- could it attack or block on a
 * later turn, can it be regenerated -- memoised for the length of one combat-solver declaration.
 *
 * <h2>Why</h2>
 * The solver encodes every outcome board it values, and each encode asks these for every creature: scans of every
 * static ability on the board, the same answer each time, since the outcome boards are a view the encoder reads
 * (CombatOverlay) and Forge itself still sees the unchanged live board.
 *
 * <h2>Exactness</h2>
 * Keyed by the Card OBJECT, not its id, and only the scope's LIVE game's cards: a roll-forward's copy shares ids with
 * the live game but not its state, and its cards take the uncached answer (see get). Some of these checks draw from
 * the game's generator; a miss
 * records its draw count and a hit replays it (MyRandom.burn), so the stream stays where the uncached call leaves it.
 * Outside an open scope every call is the uncached one.
 *
 * <h2>The declaration's generation</h2>
 * Block legality ({@link BlockLegal}) is kept for a whole declaration, but its answers can move WITHIN one: a trick leaf
 * grants live cards keywords and P/T (flying, a power boost against "can't be blocked by power 2 or less") and undoes
 * them after its encodes. So the declaration's scope carries a generation, which every type, keyword, colour, P/T, zone
 * or state-based change to a card of the declaration's live game bumps (IncStatics' mutation hooks), and BlockLegal's
 * table lasts only while it is unchanged. A copy's cards are other objects and other games, and an LKI copy under
 * construction is not the live card: neither bumps.
 */
public final class LiveMemo {
    public static final int ATTACK_LATER = 0, BLOCK_LATER = 1, SHIELDABLE = 2;
    /** -Daz.livememoaudit: every hit of the lasting-property slots recomputed; answer and draw count compared. */
    public static final boolean SLOT_AUDIT = AzFlags.on("livememoaudit");
    public static final java.util.concurrent.atomic.AtomicLong SLOT_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            SLOT_MISMATCH = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong LEGAL_BUMPS = new java.util.concurrent.atomic.AtomicLong();

    /** One declaration's scope for its live game, and the generation that moves when a live card of it changes. */
    private static final class Legal {
        final forge.game.Game game;
        long gen;

        Legal(forge.game.Game game) {
            this.game = game;
        }
    }
    private static final ThreadLocal<Legal> LEGAL_SCOPE = new ThreadLocal<>();
    private static final ThreadLocal<IdentityHashMap<Card, long[]>> MAP = new ThreadLocal<>();
    /** An open scope whose map is not built yet: built at its first question, so a declaration that asks none pays nothing. */
    private static final IdentityHashMap<Card, long[]> UNBUILT = new IdentityHashMap<>();

    private LiveMemo() {
    }

    /** The live game of the open scope: only its cards are memoised inside a declaration scope. */
    private static final ThreadLocal<forge.game.Game> LIVE = new ThreadLocal<>();

    /** Opens a scope on {@code game} unless one is open; returns whether this call opened it (and must close it). */
    public static boolean open(forge.game.Game game) {
        if (MAP.get() != null) {
            return false;
        }
        MAP.set(UNBUILT);
        if (game != null) {
            LEGAL_SCOPE.set(new Legal(game));
        }
        LIVE.set(game);
        return true;
    }

    /** The most distinct games one scope's map has held cards of, read at close. Every card holds its game, so each is
     *  a whole game kept alive until the declaration ends. */
    public static final java.util.concurrent.atomic.AtomicLong MAX_GAMES_HELD = new java.util.concurrent.atomic.AtomicLong();

    public static void close() {
        final IdentityHashMap<Card, long[]> m = MAP.get();
        if (m != null && m != UNBUILT) {
            final java.util.Set<Object> games = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
            for (final Card c : m.keySet()) {
                games.add(c.getGame());
            }
            MAX_GAMES_HELD.accumulateAndGet(games.size(), Math::max);
        }
        MAP.remove();
        LEGAL_SCOPE.remove();
        LIVE.remove();
    }

    /**
     * This thread's declaration scope for {@code g} and its generation (which moves only when a live card of {@code g}
     * changes, not on a combat assignment), or null outside one: {token object, generation}.
     */
    static Object[] scopeGeneration(forge.game.Game g) {
        final Legal l = LEGAL_SCOPE.get();
        return l == null || l.game != g ? null : new Object[]{l, l.gen};
    }

    /** This thread's declaration scope for {@code g}, or null: {@link #scopeGeneration} without an allocation. */
    static Object scopeOf(forge.game.Game g) {
        final Legal l = LEGAL_SCOPE.get();
        return l == null || l.game != g ? null : l;
    }

    /** The generation of a scope {@link #scopeOf} returned. */
    static long genOf(Object scope) {
        return ((Legal) scope).gen;
    }

    /** A card changed: if it belongs to this thread's declaration's live game, every legality answer so far is stale. */
    public static void touched(Card c) {
        if (c != null) {
            final Legal l = LEGAL_SCOPE.get();
            if (l != null && c.getGame() == l.game) {
                l.gen++;
                LEGAL_BUMPS.incrementAndGet();
            }
        }
    }

    public static String legalReport() {
        return String.format("RACE LEGALITY: %,d generation bumps%s",
                LEGAL_BUMPS.get(),
                SLOT_AUDIT ? String.format(" | LIVEMEMO SLOT AUDIT: %,d compared, %,d mismatches", SLOT_AUDITED.get(),
                        SLOT_MISMATCH.get()) : "");
    }

    /** Each slot holds -1 (not asked yet) or answer + 2 * draws. */
    public static boolean get(Card c, int slot, BooleanSupplier upstream) {
        IdentityHashMap<Card, long[]> map = MAP.get();
        final boolean scoped = map != null;
        if (map == null && c != null && forge.util.MyRandom.draws() >= 0) {
            // outside a declaration: the game's ambient scope holds the table, replaced whenever the
            // game's state key moves, so these answers serve ordinary encodes too
            map = EnumScope.memo(c.getGame(), "liveMemo", null, null, IdentityHashMap::new);
        }
        // *** LIVE CARDS ONLY, INSIDE A DECLARATION SCOPE. *** A roll-forward copy's cards are fresh objects, asked about
        // once, so memoising them saves nothing -- and every card holds its game, so keying them in the scope's map kept
        // each copy the declaration rolled alive until it ended. A copy's card takes the uncached answer. The ambient
        // table above is the card's own game's, so it holds no other game.
        if (map == null || c == null || (scoped && c.getGame() != LIVE.get())) {
            return upstream.getAsBoolean();
        }
        if (map == UNBUILT) {
            map = new IdentityHashMap<>();
            MAP.set(map);
        }
        final long[] e = map.computeIfAbsent(c, k -> new long[]{-1, -1, -1});
        if (e[slot] >= 0) {
            if (SLOT_AUDIT) {
                final long d0 = forge.util.MyRandom.draws();
                final boolean fresh = upstream.getAsBoolean();
                SLOT_AUDITED.incrementAndGet();
                if (fresh != ((e[slot] & 1) == 1) || forge.util.MyRandom.draws() - d0 != (e[slot] >> 1)) {
                    if (SLOT_MISMATCH.incrementAndGet() <= 20) {
                        System.out.println("[livememo] MISMATCH slot " + slot + " " + c + " memo=" + ((e[slot] & 1) == 1)
                                + "/" + (e[slot] >> 1) + " fresh=" + fresh + "/" + (forge.util.MyRandom.draws() - d0));
                        System.out.flush();
                    }
                }
                return fresh;
            }
            forge.util.MyRandom.burn(e[slot] >> 1);
            return (e[slot] & 1) == 1;
        }
        final long d0 = forge.util.MyRandom.draws();
        final boolean r = upstream.getAsBoolean();
        e[slot] = (r ? 1 : 0) + 2 * (forge.util.MyRandom.draws() - d0);
        return r;
    }
}
