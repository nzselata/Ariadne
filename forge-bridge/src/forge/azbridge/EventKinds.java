package forge.azbridge;

import forge.game.event.GameEvent;

/**
 * The one classifier of the engine's game events, and the vocabulary of what a change can have moved.
 *
 * <p>Every Forge event class maps to one {@link Kind}; each reader of the event stream takes its own column of that kind
 * and never keeps a table of event classes of its own: the static-dependency epoch reads the category of static text
 * that can depend on it (StaticDeps), the incremental SBA check and the maintained statics read the card bits it can
 * have moved and whether every card it concerns is named by its own change (IncStatics), the maintained statics read
 * whether it moved the turn or a player (MStatics), and the typed deltas read the player and game kinds it emits
 * (Deltas). An event class not listed is {@link Kind#UNKNOWN}: it can have changed anything, and every reader treats it
 * so. A new Forge event is one row in {@link #CLASSES}, under an existing kind or a new one.
 *
 * <p>Classification is by the event's exact class: Forge's events are final records, so a class is its kind.
 */
public final class EventKinds {
    private EventKinds() {
    }

    // ---- what a change can have moved: the bits an event or a card's change note carries ----
    public static final long Z_BF = 1L, Z_HAND = 1L << 1, Z_GY = 1L << 2, Z_LIB = 1L << 3, Z_EXILE = 1L << 4,
            Z_STACK = 1L << 5, Z_CMD = 1L << 6, Z_OTHER = 1L << 7;
    public static final long ZONES = 0xFFL;
    public static final long TAPPED = 1L << 8, COUNTERS = 1L << 9, DAMAGE = 1L << 10, ATTACH = 1L << 11,
            STATS = 1L << 12, COMBAT = 1L << 13, LIBORDER = 1L << 14, LIFE = 1L << 15, PHASE = 1L << 16,
            CAST = 1L << 17, STATICSET = 1L << 18, TYPE = 1L << 19, KW = 1L << 20, COLOR = 1L << 21, PT = 1L << 22,
            ALL = 1L << 62;
    /** Bits only a card's own change sets; an event under them names its card, or is a change no card was told about. */
    static final long CARD_BITS = ZONES | TAPPED | COUNTERS | DAMAGE | ATTACH | STATS | STATICSET | TYPE | KW | COLOR | PT;

    static long zoneBit(forge.game.zone.ZoneType z) {
        if (z == null) {
            return ZONES;
        }
        switch (z) {
            case Battlefield: return Z_BF;
            case Hand: return Z_HAND;
            case Graveyard: return Z_GY;
            case Library: return Z_LIB;
            case Exile: return Z_EXILE;
            case Stack: return Z_STACK;
            case Command: return Z_CMD;
            default: return Z_OTHER;
        }
    }

    /** Static-dependency category: any static may read it (the static sweep's narrow epoch always moves). */
    static final int ANY_STATIC = 0;

    /**
     * What one class of event can have changed. Columns: the static-text category that can read it (StaticDeps; ANY_STATIC
     * or StaticDeps.NEVER), the card bits it can have moved (ALL: anything), whether every card it concerns is named by
     * that card's own change so the next SBA check need not walk every card, whether it moved the turn's phase, and
     * whether it moved a player's state.
     */
    public enum Kind {
        CARD_TAPPED(StaticDeps.TAP, TAPPED, false, false, false),
        CARD_COUNTERS(StaticDeps.COUNTER, COUNTERS, false, false, false),
        PLAYER_COUNTERS(StaticDeps.COUNTER, LIFE, false, false, true),
        CARD_DAMAGED(StaticDeps.LIFE, DAMAGE, false, false, false),
        CARD_ATTACHMENT(ANY_STATIC, ATTACH, false, false, false),
        /** The card's own setters emitted what moved. */
        CARD_STATS(ANY_STATIC, 0L, false, false, false),
        COMBAT_CHANGED(StaticDeps.COMBAT, COMBAT, false, false, false),
        LIBRARY_ORDER(StaticDeps.LIBRARY, LIBORDER, false, false, false),
        PLAYER_LIFE(StaticDeps.LIFE, LIFE, false, false, true),
        PLAYER_DAMAGED(StaticDeps.LIFE, LIFE, false, false, true),
        PLAYER_POISONED(StaticDeps.LIFE, LIFE, false, false, true),
        TURN_PHASE(StaticDeps.PHASE, PHASE, false, true, false),
        TURN_BEGAN(StaticDeps.PHASE, PHASE, false, true, false),
        TURN_ENDED(StaticDeps.PHASE, PHASE, false, true, false),
        SPELL_CAST(StaticDeps.CAST, CAST, false, false, false),
        /** Resolved, or removed from the stack. */
        SPELL_LEFT_STACK(StaticDeps.CAST, CAST, false, false, false),
        LAND_PLAYED(ANY_STATIC, CAST, false, false, false),
        MANA_POOL(StaticDeps.MANA, 0L, false, false, false),
        /**
         * Fired for the log, the interface or a sound only (GameAction.destroy's cue: the card's changes come in its own
         * zone events).
         */
        NOISE(StaticDeps.NEVER, 0L, false, false, false),
        /**
         * A player's keywords, land plays or hand size: nothing a state-based action reads (the player rules run at
         * every check).
         */
        PLAYER_STATS(ANY_STATIC, ALL, true, false, true),
        /**
         * Names no card, but every card it concerns is named by its own change (a token's zone add, a sacrificed
         * card's move, a regenerated card's tap and damage), or it changes nothing a state-based action reads (a
         * player's controller). -Daz.incsbaaudit (Forge's full check after every incremental one) is the test.
         */
        NAMED_ELSEWHERE(ANY_STATIC, ALL, true, false, false),
        /** A zone's contents; its card bits are its zone's. */
        ZONE(ANY_STATIC, 0L, false, false, false),
        /** A card moved; its card bits are its two zones'. */
        CARD_CHANGE_ZONE(ANY_STATIC, 0L, false, false, false),
        /** An event class not classified here: it can have changed anything. */
        UNKNOWN(ANY_STATIC, ALL, false, false, false);

        /** The static-text category that can read it (StaticDeps' categories), ANY_STATIC or StaticDeps.NEVER. */
        public final int staticCategory;
        final long cardBits;
        /** Every card it concerns is named by its own change: the next SBA check need not run Forge's full walk. */
        public final boolean namedElsewhere;
        /** It moved the turn's phase (the maintained statics' phase-read conditions). */
        public final boolean turn;
        /** It moved a player's state (the maintained statics' player-read conditions). */
        public final boolean player;

        Kind(int staticCategory, long cardBits, boolean namedElsewhere, boolean turn, boolean player) {
            this.staticCategory = staticCategory;
            this.cardBits = cardBits;
            this.namedElsewhere = namedElsewhere;
            this.turn = turn;
            this.player = player;
        }
    }

    /** Every classified event class (simple names under forge.game.event) and its kind. */
    private static final Object[][] CLASSES = {
            {"GameEventCardTapped", Kind.CARD_TAPPED},
            {"GameEventCardCounters", Kind.CARD_COUNTERS},
            {"GameEventPlayerCounters", Kind.PLAYER_COUNTERS},
            {"GameEventCardDamaged", Kind.CARD_DAMAGED},
            {"GameEventCardAttachment", Kind.CARD_ATTACHMENT},
            {"GameEventCardStatsChanged", Kind.CARD_STATS},
            {"GameEventCombatChanged", Kind.COMBAT_CHANGED}, {"GameEventAttackersDeclared", Kind.COMBAT_CHANGED},
            {"GameEventBlockersDeclared", Kind.COMBAT_CHANGED}, {"GameEventCombatEnded", Kind.COMBAT_CHANGED},
            {"GameEventCombatUpdate", Kind.COMBAT_CHANGED},
            {"GameEventShuffle", Kind.LIBRARY_ORDER}, {"GameEventScry", Kind.LIBRARY_ORDER},
            {"GameEventSurveil", Kind.LIBRARY_ORDER},
            {"GameEventPlayerLivesChanged", Kind.PLAYER_LIFE},
            {"GameEventPlayerDamaged", Kind.PLAYER_DAMAGED},
            {"GameEventPlayerPoisoned", Kind.PLAYER_POISONED},
            {"GameEventTurnPhase", Kind.TURN_PHASE}, {"GameEventTurnBegan", Kind.TURN_BEGAN},
            {"GameEventTurnEnded", Kind.TURN_ENDED},
            {"GameEventSpellAbilityCast", Kind.SPELL_CAST},
            {"GameEventSpellResolved", Kind.SPELL_LEFT_STACK}, {"GameEventSpellRemovedFromStack", Kind.SPELL_LEFT_STACK},
            {"GameEventLandPlayed", Kind.LAND_PLAYED},
            {"GameEventManaPool", Kind.MANA_POOL},
            {"GameEventPlayerPriority", Kind.NOISE}, {"GameEventAddLog", Kind.NOISE}, {"GameEventRandomLog", Kind.NOISE},
            {"GameEventFlipCoin", Kind.NOISE}, {"GameEventRollDie", Kind.NOISE}, {"GameEventCardModeChosen", Kind.NOISE},
            {"GameEventCardDestroyed", Kind.NOISE},
            {"GameEventPlayerStatsChanged", Kind.PLAYER_STATS},
            {"GameEventTokenCreated", Kind.NAMED_ELSEWHERE}, {"GameEventCardSacrificed", Kind.NAMED_ELSEWHERE},
            {"GameEventCardRegenerated", Kind.NAMED_ELSEWHERE}, {"GameEventPlayerControl", Kind.NAMED_ELSEWHERE},
            {"GameEventZone", Kind.ZONE},
            {"GameEventCardChangeZone", Kind.CARD_CHANGE_ZONE}};

    private static final java.util.Map<Class<?>, Kind> BY_CLASS = new java.util.HashMap<>();

    static {
        for (final Object[] e : CLASSES) {
            try {
                BY_CLASS.put(Class.forName("forge.game.event." + e[0]), (Kind) e[1]);
            } catch (ClassNotFoundException missing) {
                Failures.fail("EventKinds.eventClass", missing);   // an event class this Forge build lacks
            }
        }
    }

    /** The kind of {@code ev}'s class; UNKNOWN for a class not classified here. */
    public static Kind of(final GameEvent ev) {
        final Kind k = BY_CLASS.get(ev.getClass());
        return k == null ? Kind.UNKNOWN : k;
    }

    /** What an event can have changed: a zone event's bits are its zones', every other event's its kind's. */
    public static long cardBits(final GameEvent ev, final Kind k) {
        switch (k) {
            case ZONE:
                return zoneBit(((forge.game.event.GameEventZone) ev).zoneType());
            case CARD_CHANGE_ZONE: {
                final forge.game.event.GameEventCardChangeZone cz = (forge.game.event.GameEventCardChangeZone) ev;
                return (cz.from() == null ? ZONES : zoneBit(cz.from().zoneType()))
                        | (cz.to() == null ? ZONES : zoneBit(cz.to().zoneType()));
            }
            default:
                return k.cardBits;
        }
    }

    /** Does the event name the card whose change it reports? (Only the card events can.) */
    public static boolean namesItsCard(final GameEvent ev, final Kind k) {
        switch (k) {
            case CARD_TAPPED:
                return ((forge.game.event.GameEventCardTapped) ev).card() != null;
            case CARD_CHANGE_ZONE:
                return ((forge.game.event.GameEventCardChangeZone) ev).card() != null;
            case ZONE:
                return ((forge.game.event.GameEventZone) ev).card() != null;
            case CARD_COUNTERS:
                return ((forge.game.event.GameEventCardCounters) ev).card() != null;
            case CARD_DAMAGED:
                return ((forge.game.event.GameEventCardDamaged) ev).card() != null;
            case CARD_ATTACHMENT:
                return ((forge.game.event.GameEventCardAttachment) ev).equipment() != null;
            default:
                return false;
        }
    }
}
