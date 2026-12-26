package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;

/**
 * The one card change channel. Typed deltas: what changed, on which card, player or game, emitted by Forge's own setters
 * (patched) after their did-it-change check; and change notes (note, noteGame), delivered at once to the structures
 * still kept by generation or by a mark at the setter. Every per-card change notification goes through here. Each consumer subscribes to the kinds it reads and holds its own pending map (id -> the kinds that
 * changed since it last drained); an emission ORs the kind into the maps of the consumers that read it and nowhere else.
 *
 * <p>*** A CONSUMER NEVER SEES A KIND IT DOES NOT READ, AND NEVER RE-READS A CARD FOR ONE. *** "This card changed" with
 * no kind made every consumer re-check everything the card could affect: a sweep scoped to dependents. The kind is the
 * delta; a consumer's work per delta grows only with what reads that kind.
 *
 * <p>Copies take their live game's pending maps when seeded (what the live game had not yet drained is still to do in
 * the copy); what the copier named while assembling the copy is dropped, since the copy is the live game at copy time.
 * LKI copies under construction emit nothing.
 */
public final class Deltas {
    private Deltas() {
    }

    // ---- card kinds ----
    public static final long ZONE = 1L, CONTROLLER = 1L << 1, TAPPED = 1L << 2, SICK = 1L << 3, PHASED = 1L << 4,
            COUNTERS = 1L << 5, DAMAGE = 1L << 6, DEATHTOUCH = 1L << 7, PT = 1L << 8, TYPES = 1L << 9,
            KEYWORDS = 1L << 10, TRIGGER_LIST = 1L << 11, STATIC_LIST = 1L << 12, REPLACEMENT_LIST = 1L << 13,
            SPELL_ABILITY_LIST = 1L << 14, NAME = 1L << 15, COLOUR = 1L << 16, MANA_COST = 1L << 17, ATTACH = 1L << 18,
            RELATION = 1L << 19, CHOSEN = 1L << 20, MONSTROUS = 1L << 21, COMBAT = 1L << 22, MAY_PLAY = 1L << 23,
            MAY_LOOK = 1L << 24, SUPPRESSED = 1L << 25;
    public static final long ALL_CARD = (1L << 26) - 1;
    /** A regeneration shield count moved. Outside ALL_CARD: only the encoder's rows read it. */
    public static final long SHIELD = 1L << 26;
    /** A card's order key in its zone was renumbered (Zone.azRenumber). Outside ALL_CARD: only the kept layout reads it. */
    public static final long POSITION = 1L << 27;
    /** The four trait lists. */
    public static final long ALL_LISTS = TRIGGER_LIST | STATIC_LIST | REPLACEMENT_LIST | SPELL_ABILITY_LIST;
    /** A whole-state switch (transform, face down or up, a clone state): every characteristic and every list. */
    public static final long STATE = TYPES | KEYWORDS | COLOUR | PT | NAME | MANA_COST | ALL_LISTS;
    /** A change-table marker, never emitted: the lists the written traits entry holds (traitKinds). */
    public static final long TRAITS = 1L << 62;
    private static final String[] CARD_NAMES = {"zone", "controller", "tapped", "sick", "phased", "counters", "damage",
            "deathtouch", "P/T", "types", "keywords", "trigger list", "static list", "replacement list",
            "spell-ability list", "name", "colour", "mana cost", "attach", "relation", "chosen", "monstrous", "combat",
            "may-play", "may-look", "suppressed", "shield", "position"};

    // ---- player kinds ----
    public static final long LIFE = 1L, POISON = 1L << 1, LAND_PLAYS = 1L << 2, HAND_SIZE = 1L << 3,
            PLAYER_KEYWORDS = 1L << 4, MANA_POOL = 1L << 5, TURN_COUNTS = 1L << 6;
    public static final long ALL_PLAYER = (1L << 7) - 1;

    // ---- game kinds ----
    public static final long PHASE = 1L, TURN = 1L << 1, STACK = 1L << 2, LIBRARY_TOP = 1L << 3;
    /** The phase crossed the end of declare attackers, either way (whether creatures can still attack this combat). */
    public static final long ATTACK_WINDOW = 1L << 4;
    public static final long ALL_GAME = (1L << 5) - 1;

    /** The card kinds a mana source's model, a board reader's count, an outlet's fodder test or the untap step read. */
    public static final long MANA_KINDS = ALL_CARD & ~(DAMAGE | DEATHTOUCH | COMBAT | MAY_PLAY | MAY_LOOK | RELATION
            | TRIGGER_LIST);

    /** A consumer of deltas: its name (readouts) and the kinds it reads. Fixed for the JVM. */
    public static final class Consumer {
        final String name;
        final long cardMask, playerMask, gameMask;
        final int index;

        Consumer(String name, long cardMask, long playerMask, long gameMask, int index) {
            this.name = name;
            this.cardMask = cardMask;
            this.playerMask = playerMask;
            this.gameMask = gameMask;
            this.index = index;
        }
    }

    private static final java.util.List<Consumer> CONSUMERS = new java.util.concurrent.CopyOnWriteArrayList<>();

    /**
     * Registers a consumer (from this class's static initialiser). Its sink exists in every game made after this;
     * consumers register before any game starts.
     */
    public static synchronized Consumer register(String name, long cardMask, long playerMask, long gameMask) {
        final Consumer c = new Consumer(name, cardMask, playerMask, gameMask, CONSUMERS.size());
        CONSUMERS.add(c);
        return c;
    }

    // ---- the consumers (registered here, before any game exists; the order is each consumer's sink index) ----
    /** The maintained trigger table re-tests a host only on what its triggers' activity reads. */
    public static final Consumer TRIGGERS =
            register("trigger registration", ZONE | CONTROLLER | TRIGGER_LIST | SUPPRESSED | PHASED, 0L, 0L);

    /** The maintained statics re-test a set only on the kinds its restriction reads. */
    public static final Consumer STATICS = register("statics", ALL_CARD, 0L, 0L);
    /**
     * The zone index (ZoneCarriers) re-tests a card only for the kinds its delta can move; a card's arrival in a zone is
     * filed by the zone itself (ZoneCarriers.added).
     */
    public static final Consumer ZONES =
            register("zone index", TYPES | TRIGGER_LIST | REPLACEMENT_LIST | STATIC_LIST | SPELL_ABILITY_LIST | KEYWORDS
                    | MAY_PLAY | MAY_LOOK | MONSTROUS, 0L, 0L);
    /**
     * Legal-move enumeration keeps each card's candidate ability list (LegalMoves.azSpellAbilities) until a delta
     * of a kind the list is built from names the card.
     */
    public static final Consumer ENUM =
            register("enumeration lists", ZONE | CONTROLLER | PHASED | TYPES | KEYWORDS | SPELL_ABILITY_LIST | STATIC_LIST
                    | MAY_PLAY | MAY_LOOK | MONSTROUS | MANA_COST | COUNTERS, 0L, 0L);
    /**
     * The mana table (ManaTable) re-tests a card only on the kinds a source's model, a board reader's count, an outlet's
     * fodder test or the untap-step abilities read. Damage, combat, may-play / may-look, relations and trigger lists are
     * none of those.
     */
    public static final Consumer MANA = register("mana sources", MANA_KINDS, LIFE, 0L);
    /** The candidate hosts re-test a card on the kinds that decide whether it offers anything to enumerate. */
    public static final Consumer HOSTS =
            register("enumeration hosts", ZONE | CONTROLLER | PHASED | TYPES | KEYWORDS | SPELL_ABILITY_LIST | STATIC_LIST
                    | MAY_PLAY | MAY_LOOK | MONSTROUS | MANA_COST | COUNTERS, 0L, LIBRARY_TOP);
    /** The legal set marks the items a delta can change; phase, turn and stack moves mark the timed ones. */
    public static final Consumer LEGAL = register("legal set", ALL_CARD, LIFE, PHASE | TURN | STACK);
    /** The loop-break board hash re-hashes a card on the kinds it hashes. */
    public static final Consumer BOARD =
            register("board hash", ZONE | CONTROLLER | TAPPED | PHASED | COUNTERS | PT | DAMAGE, 0L, 0L);
    /** Castability marks -- card deltas, life deltas, and phase/turn/stack moves (cost statics' conditions). */
    public static final Consumer PAY = register("castable now", ALL_CARD, LIFE, PHASE | TURN | STACK);
    /** AltAnswers' threat sums re-test one of our cards, or drop a tracked target, on any of its deltas. */
    public static final Consumer THREATS = register("threat sums", ALL_CARD, 0L, 0L);
    /** The lands entered this turn re-test a card on its zone, controller, types or phasing. */
    public static final Consumer LANDS_IN = register("lands entered this turn", ZONE | CONTROLLER | TYPES | PHASED, 0L, 0L);
    /** The visible counts move a card's contribution on any of its deltas. */
    public static final Consumer VISIBLE = register("visible counts", ALL_CARD, 0L, 0L);
    /**
     * The encoder's kept rows drop a card's row on any of its deltas; a player's untapped sources moving
     * (UntappedSources) marks their mana readers; the attack window marks the rows it flips; phase, turn and stack reach
     * rows only through attack / block statics whose conditions read them.
     */
    public static final Consumer ENCODE =
            register("encode rows", ALL_CARD | SHIELD | POSITION, 0L, PHASE | TURN | STACK | ATTACK_WINDOW);
    /** Each player's untapped mana sources (UntappedSources) re-test a card on the kinds a source reads. */
    public static final Consumer UNTAPPED = register("untapped sources", MANA_KINDS, 0L, 0L);
    /** Targeted abilities' valid-target sets re-test a card a delta names (Targets' change log). */
    public static final Consumer TARGETS = register("valid targets", ALL_CARD, LIFE, PHASE | TURN | STACK);
    /** The IsPresent counts (Presence) re-test a card only on the kinds their restrictions read. */
    public static final Consumer PRESENCE = register("presence counts", ALL_CARD, 0L, 0L);
    /** The fight table (FightSearch) drops a card's rows on what a fight reads; statics or replacements drop them all. */
    public static final Consumer FIGHTS = register("fight table", ZONE | CONTROLLER | PHASED | COUNTERS | DAMAGE | DEATHTOUCH
            | PT | TYPES | KEYWORDS | STATIC_LIST | REPLACEMENT_LIST | SHIELD, 0L, 0L);

    /** One consumer's pending deltas in one game. */
    public static final class Sink {
        final Consumer consumer;
        final IntLongMap cards = new IntLongMap();
        final IntLongMap players = new IntLongMap();
        long game;

        Sink(Consumer consumer) {
            this.consumer = consumer;
        }

        public boolean isEmpty() {
            return cards.size() == 0 && players.size() == 0 && game == 0L;
        }

        /** Hands each pending card id and its kinds to {@code v}, then forgets them. */
        public void drainCards(IntLongMap.Visitor v) {
            if (cards.size() == 0) {
                return;
            }
            final IntLongMap snapshot = cards.takeAll();
            snapshot.forEach(v);
        }

        public void drainPlayers(IntLongMap.Visitor v) {
            if (players.size() == 0) {
                return;
            }
            players.takeAll().forEach(v);
        }

        public long drainGame() {
            final long g = game;
            game = 0L;
            return g;
        }

        /** Diagnostics: the kinds pending for a card id. */
        public long pendingKinds(int id) {
            return cards.get(id);
        }

        public boolean hasCards() {
            return cards.size() != 0;
        }
    }

    /** The sinks of one game, one per registered consumer. */
    /** Diagnostic (-Daz.dzdiag): each game keeps every kind emitted, and every kind a quiet rule dropped, per card. */
    static final boolean HISTORY = AzFlags.on("dzdiag");
    static final java.util.concurrent.atomic.AtomicLong DROP_N = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> DROP_BY = new java.util.concurrent.ConcurrentHashMap<>();

    /** -Daz.touchcount (diagnostic): each game keeps the distinct card ids its deltas named (TouchCount). */
    static final boolean TOUCH = AzFlags.on("touchcount");

    /** The distinct cards this game's deltas named since it was made (0 unless -Daz.touchcount). */
    static int touched(Game g) {
        return TOUCH && g != null && g.azDeltas instanceof Hub h ? h.touched.size() : 0;
    }

    static final class Hub {
        final Sink[] sinks;
        final java.util.HashSet<Integer> touched = TOUCH ? new java.util.HashSet<>() : null;
        final IntLongMap ever = HISTORY ? new IntLongMap() : null, dropped = HISTORY ? new IntLongMap() : null;
        /** Diagnostic: per card, the last events in order (emitted, dropped by which rule, announced, re-tested). */
        final java.util.HashMap<Integer, java.util.ArrayDeque<String>> seq = HISTORY ? new java.util.HashMap<>() : null;
        int seqN;

        Hub() {
            final int n = CONSUMERS.size();
            sinks = new Sink[n];
            for (int i = 0; i < n; i++) {
                sinks[i] = new Sink(CONSUMERS.get(i));
            }
        }
    }

    private static Hub hub(Game g) {
        Object o = g.azDeltas;
        if (o == null) {
            o = new Hub();
            g.azDeltas = o;
        }
        return (Hub) o;
    }

    /** A consumer's sink in {@code g}. */
    public static Sink sink(Game g, Consumer c) {
        return hub(g).sinks[c.index];
    }

    /**
     * Depth of object construction on this thread (an LKI copy, a card's new object for a zone change, a lazily built
     * library slot): what a card being built writes is not a change; its arrival is its ZONE delta.
     */
    public static final ThreadLocal<int[]> BUILDING = ThreadLocal.withInitial(() -> new int[1]);

    private static boolean quiet() {
        return IncStatics.LKI_COPYING.get()[0] != 0 || BUILDING.get()[0] != 0;
    }

    /**
     * A game being assembled by a copier: what it names is its original's state, which the copy's consumers inherit, not
     * a change. A static sweep run inside the assembly (MagicStack.push runs one) is not placement: it changes the
     * copy's cards, so it is announced (Game.azDeltaLoud).
     */
    private static boolean assembling(Game g) {
        return g.azBfQuiet && g.azDeltaLoud == 0;
    }

    /**
     * Card {@code c} changed in the kinds {@code kind} (a value moved; the setter checked). A card in no zone emits
     * nothing: what is written to an object before it is in a zone (being created, between zones, a throwaway copy) is
     * part of its arrival, which its ZONE delta announces.
     */
    public static void emit(final Card c, final long kind) {
        if (c == null || c.getZone() == null && (kind & ZONE) == 0L) {
            return;
        }
        final Game g = c.getGame();
        if (g == null || quiet() || assembling(g)) {
            if (HISTORY && g != null) {
                hub(g).dropped.or(c.getId(), kind);
                note(g, c.getId(), "drop(" + (assembling(g) ? "assembly" : IncStatics.LKI_COPYING.get()[0] != 0 ? "lki" : "building")
                        + ") " + kinds(kind) + " @" + site());
                if ((kind & (KEYWORDS | STATIC_LIST)) != 0 && !assembling(g) && (DROP_N.incrementAndGet() & 15) == 0) {
                    StackWalker.getInstance().walk(st -> st.skip(1).limit(9).map(f -> f.getClassName().substring(
                            f.getClassName().lastIndexOf('.') + 1) + "." + f.getMethodName()).reduce((x, y) -> x + "<" + y))
                            .ifPresent(k -> DROP_BY.computeIfAbsent((IncStatics.LKI_COPYING.get()[0] != 0 ? "LKI " : "BUILDING ") + k,
                                    x -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet());
                }
            }
            return;
        }
        if (TOUCH) {
            hub(g).touched.add(c.getId());
        }
        if (HISTORY) {
            hub(g).ever.or(c.getId(), kind);
            note(g, c.getId(), "emit " + kinds(kind) + " @" + site());
        }
        EMITTED.increment();
        if (WHO) {   // -Daz.deltaswho: which kinds, and which setter, emit (diagnostic)
            for (int b = 0; b < 26; b++) {
                if ((kind & (1L << b)) != 0) {
                    BY_KIND[b].increment();
                }
            }
            if ((WHO_N.incrementAndGet() & 63) == 0) {
                StackWalker.getInstance().walk(st -> st.skip(1).limit(3).map(f -> f.getClassName().substring(f.getClassName().lastIndexOf('.') + 1)
                        + "." + f.getMethodName()).reduce((x, y) -> x + "<" + y)).ifPresent(k -> WHO_BY.computeIfAbsent(k,
                        x -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet());
            }
        }
        final Sink[] ss = hub(g).sinks;
        final int id = c.getId();
        for (int i = 0; i < ss.length; i++) {
            final Sink s = ss[i];
            final long k = s.consumer.cardMask & kind;
            if (k != 0L) {
                s.cards.or(id, k);
            }
        }
    }

    /**
     * A card arrived in a zone as a side effect of other work (a lazily built library slot, built while something else is
     * being constructed): a real arrival in a real zone, announced whatever is under construction at the time.
     */
    public static void arrival(final Card c) {
        if (c == null) {
            return;
        }
        final Game g = c.getGame();
        if (g == null || assembling(g)) {
            return;
        }
        final Sink[] ss = hub(g).sinks;
        final int id = c.getId();
        for (int i = 0; i < ss.length; i++) {
            if ((ss[i].consumer.cardMask & ZONE) != 0L) {
                ss[i].cards.or(id, ZONE);
            }
        }
    }

    /** Player {@code p} changed in the kinds {@code kind}. */
    public static void emit(final Player p, final long kind) {
        if (p == null) {
            return;
        }
        final Game g = p.getGame();
        if (g == null || quiet()) {
            return;
        }
        final Sink[] ss = hub(g).sinks;
        for (int i = 0; i < ss.length; i++) {
            final long k = ss[i].consumer.playerMask & kind;
            if (k != 0L) {
                ss[i].players.or(p.getId(), k);
            }
        }
    }

    /**
     * MagicStack's own event for one entry of the iterated stack: 1 pushed on top, 2 placed under the rest,
     * -1 taken off, 0 every entry taken off ({@code si} null). The seats' kept layouts apply it in place.
     */
    public static void stackEntry(final Game g, final forge.game.spellability.SpellAbilityStackInstance si, final int how) {
        if (g != null && g.azEncodeRows instanceof EncodeRows.State st) {
            for (final ZoneEncode.Kept k : st.seats) {
                if (k != null) {
                    k.stackEntry(si, how);
                }
            }
        }
    }

    /** The game changed in the kinds {@code kind}. */
    public static void emit(final Game g, final long kind) {
        if (g == null || quiet()) {
            return;
        }
        final Sink[] ss = hub(g).sinks;
        for (int i = 0; i < ss.length; i++) {
            ss[i].game |= ss[i].consumer.gameMask & kind;
        }
    }

    /**
     * A copy seeded from {@code live}: its sinks also hold what the live game had not drained. What the copy already
     * holds is kept: the copier's assembly emits nothing (assembling), so anything there is a change made to the copy
     * after it was assembled -- a lookahead restoring the live cards' layers before it re-seeds -- and dropping it would
     * leave every consumer believing the copy is its original.
     */
    public static void seed(Game copy, Game live) {
        if (copy == null) {
            return;
        }
        final Hub ch = hub(copy);
        if (live == null || !(live.azDeltas instanceof Hub lh)) {
            return;
        }
        for (int i = 0; i < ch.sinks.length && i < lh.sinks.length; i++) {
            ch.sinks[i].cards.putAll(lh.sinks[i].cards);
            ch.sinks[i].players.putAll(lh.sinks[i].players);
            ch.sinks[i].game |= lh.sinks[i].game;
        }
    }

    /** The lists a changed-traits entry touches: those it adds to, all four when it removes. */
    public static long traitKinds(Object v) {
        if (!(v instanceof forge.game.card.CardTraitChanges t)) {
            return v == null ? 0L : ALL_LISTS;
        }
        if (t.remove() != null) {
            return ALL_LISTS;
        }
        return (t.getTriggers().isEmpty() ? 0L : TRIGGER_LIST) | (t.getStaticAbilities().isEmpty() ? 0L : STATIC_LIST)
                | (t.getReplacements().isEmpty() ? 0L : REPLACEMENT_LIST) | (t.getAbilities().isEmpty() ? 0L : SPELL_ABILITY_LIST);
    }

    // ---- change notes: the same channel's immediate subscribers ----
    //
    // A typed delta above is drained later by the consumers that read its kind. A NOTE is delivered at once, to the
    // structures still kept by generation or by a mark at the setter (the SBA changed set, the zone carriers' re-test
    // marks, the ambient enumeration scope, the race-legality memo, the static-dependency epoch, the card's trait version,
    // the replacement walk's generation). Every setter reaches them through note / noteGame below and nowhere else;
    // {@link #note} holds the one subscription table, in the one order every hook has always run them.
    //
    // A note is not a delta: it is sent where the hook always stood (often before the setter's did-it-change check), and
    // its gate differs (only the LKI copier's throwaway cards drop one, and only the SBA, characteristic and static-set
    // notes). Turning a note into a typed delta changes which changes reach a subscriber: it is not a move.

    /** An SBA-relevant change (damage, counters, attachment, control, phasing, zone): the next SBA check looks at it. */
    public static final int N_SBA = 1;
    /** A characteristic changed; the bits (EventKinds TYPE, KW, COLOR, PT, Z_BF, ALL) say which. */
    public static final int N_CHARS = 1 << 1;
    /** A static gained or lost in place (no zone event). */
    public static final int N_STATIC_SET = 1 << 2;
    /** The card's trait version (Card.azGen): the ability caches keyed on the card rebuild. */
    public static final int N_VERSION = 1 << 3;
    /** The card's zone re-tests the carrier kinds named (ZoneCarriers' kind bits). */
    public static final int N_CARRIERS = 1 << 4;
    /** A replacement list or the replacement sweep's walk may have changed (Game.azRepGen). */
    public static final int N_WALK = 1 << 5;
    /** The card is about to change in place. */
    public static final int N_PRESERVE = 1 << 6;
    /** The notes a card under the LKI copier sends that are dropped: its changes are not the game's. */
    private static final int LKI_DROPPED = N_SBA | N_CHARS | N_STATIC_SET;

    /**
     * Card {@code c} changed as {@code notes} say ({@code bits}: EventKinds' characteristic bits for N_CHARS;
     * {@code kinds}: ZoneCarriers' kind bits for N_CARRIERS). The subscribers, in order.
     */
    public static void note(final Card c, final int notes, final long bits, final int kinds) {
        if (c == null) {
            return;
        }
        final int live = (notes & LKI_DROPPED) != 0 && IncStatics.LKI_COPYING.get()[0] != 0 ? notes & ~LKI_DROPPED : notes;
        if ((live & N_STATIC_SET) != 0) {
            StaticDeps.silentChange(c.getGame());
        }
        if ((live & (N_SBA | N_CHARS | N_STATIC_SET)) != 0) {
            EnumScope.silentChange(c.getGame());
            LiveMemo.touched(c);   // a declaration's block legality moves with its live cards
        }
        if ((notes & N_VERSION) != 0) {
            c.azGen++;
        }
        // the zone carriers: a type change re-files the card's type kinds, a keyword change its traits
        final int carriers = ((notes & N_CARRIERS) != 0 ? kinds : 0) | ((live & N_CHARS) == 0 ? 0
                : ((bits & (EventKinds.TYPE | EventKinds.ALL)) != 0 ? ZoneCarriers.TYPE_KINDS : 0)
                | ((bits & (EventKinds.KW | EventKinds.ALL)) != 0 ? ZoneCarriers.TRAIT_KINDS : 0));
        if (carriers != 0) {
            ZoneCarriers.touched(c, carriers);
        }
        if ((notes & N_WALK) != 0) {
            RepIndex.touch(c.getGame());
        }
        if ((live & (N_SBA | N_CHARS)) != 0) {
            IncStatics.sbaMark(c, (live & N_SBA) != 0);
        } else if ((notes & N_SBA) != 0) {
            IncStatics.sbaDroppedInCopy();
        }
    }

    /** An SBA-relevant change (damage, counters, attachment, control, phasing, zone). */
    public static void noteSba(final Card c) {
        note(c, N_SBA, 0L, 0);
    }

    /** A characteristic changed: EventKinds' bits say which (types, keywords, colour, P/T, battlefield state, ALL). */
    public static void noteChars(final Card c, final long bits) {
        note(c, N_CHARS, bits, 0);
    }

    /** A static gained or lost in place (no zone event). */
    public static void noteStaticSet(final Card c) {
        note(c, N_STATIC_SET, 0L, 0);
    }

    /**
     * Something {@code c}'s replacement or trigger lists are built from changed (its state, trait or keyword tables,
     * intrinsic keywords, its own lists): a new trait version, its zone re-tests the carrier {@code kinds} (0: none), and
     * the replacement walk's generation moves.
     */
    public static void noteTraits(final Card c, final int kinds) {
        note(c, N_VERSION | N_CARRIERS | N_WALK, 0L, kinds);
    }

    /** As noteTraits, re-testing every carrier kind. */
    public static void noteTraits(final Card c) {
        noteTraits(c, ZoneCarriers.ALL_KINDS);
    }

    /** The card's trait version moved (an in-place change the trait caches must see). */
    public static void noteVersion(final Card c) {
        note(c, N_VERSION, 0L, 0);
    }

    /** The card's zone re-tests the carrier {@code kinds}. */
    public static void noteCarriers(final Card c, final int kinds) {
        note(c, N_CARRIERS, 0L, kinds);
    }

    /** The card is about to change in place. */
    public static void notePreserve(final Card c) {
        note(c, N_PRESERVE, 0L, 0);
    }

    /** Game notes: a static can read what changed (StaticDeps' epoch). */
    public static final int G_STATIC_DEPS = 1;
    /** Game notes: the ambient enumeration scope's state moved with no event (EnumScope). */
    public static final int G_SCOPE = 1 << 1;
    /** Game notes: a replacement list or the replacement sweep's walk may have changed (Game.azRepGen). */
    public static final int G_WALK = 1 << 2;

    /** Game {@code g} changed as {@code notes} say, with no card named. The subscribers, in order. */
    public static void noteGame(final Game g, final int notes) {
        if ((notes & G_STATIC_DEPS) != 0) {
            StaticDeps.silentChange(g);
        }
        if ((notes & G_SCOPE) != 0) {
            EnumScope.silentChange(g);
        }
        if ((notes & G_WALK) != 0) {
            RepIndex.touch(g);
        }
    }

    /**
     * An event moved a card state without naming its card (EventKinds: card bits, no card): the maintained statics are
     * tainted, and the IsPresent counts rebuild at the next question.
     */
    public static void noteUnnamedCard(final Game g, final String why) {
        MStatics.taint(g, why);
        if (g != null) {
            g.azPresence = null;
        }
    }

    /** A player (by id) changed in the kinds {@code kind}. */
    public static void emitPlayer(final Game g, final int playerId, final long kind) {
        if (g == null || quiet()) {
            return;
        }
        final Sink[] ss = hub(g).sinks;
        for (int i = 0; i < ss.length; i++) {
            final long k = ss[i].consumer.playerMask & kind;
            if (k != 0L) {
                ss[i].players.or(playerId, k);
            }
        }
    }

    /**
     * The player and game kinds, from the typed events Forge's own player, mana-pool, stack and phase setters fire
     * (those classes are not patched; the event is their emission). The event's kind is EventKinds'.
     */
    static void onEvent(final Game g, final forge.game.event.GameEvent ev, final EventKinds.Kind kind) {
        switch (kind) {
            case PLAYER_LIFE -> {
                final forge.game.event.GameEventPlayerLivesChanged e = (forge.game.event.GameEventPlayerLivesChanged) ev;
                if (e.player() != null) {
                    emitPlayer(g, e.player().getId(), LIFE | TURN_COUNTS);
                }
            }
            case PLAYER_DAMAGED -> {
                final forge.game.event.GameEventPlayerDamaged e = (forge.game.event.GameEventPlayerDamaged) ev;
                if (e.target() != null) {
                    emitPlayer(g, e.target().getId(), LIFE | TURN_COUNTS);
                }
            }
            case PLAYER_POISONED -> {
                final forge.game.event.GameEventPlayerPoisoned e = (forge.game.event.GameEventPlayerPoisoned) ev;
                if (e.receiver() != null) {
                    emitPlayer(g, e.receiver().getId(), POISON);
                }
            }
            case PLAYER_COUNTERS -> {
                final forge.game.event.GameEventPlayerCounters e = (forge.game.event.GameEventPlayerCounters) ev;
                if (e.receiver() != null) {
                    emitPlayer(g, e.receiver().getId(), POISON);
                }
            }
            case MANA_POOL -> {
                final forge.game.event.GameEventManaPool e = (forge.game.event.GameEventManaPool) ev;
                if (e.player() != null) {
                    emitPlayer(g, e.player().getId(), MANA_POOL);
                }
            }
            case PLAYER_STATS -> {
                final forge.game.event.GameEventPlayerStatsChanged e = (forge.game.event.GameEventPlayerStatsChanged) ev;
                if (e.players() != null) {
                    for (final forge.game.player.PlayerView v : e.players()) {
                        emitPlayer(g, v.getId(), LAND_PLAYS | HAND_SIZE | PLAYER_KEYWORDS);
                    }
                }
            }
            case LAND_PLAYED -> {
                final forge.game.event.GameEventLandPlayed e = (forge.game.event.GameEventLandPlayed) ev;
                if (e.player() != null) {
                    emitPlayer(g, e.player().getId(), TURN_COUNTS);
                }
            }
            case SPELL_CAST -> {
                emit(g, STACK);
                for (final Player p : g.getPlayers()) {
                    emitPlayer(g, p.getId(), TURN_COUNTS);
                }
            }
            case SPELL_LEFT_STACK -> emit(g, STACK);
            case TURN_PHASE -> emit(g, PHASE);
            case TURN_BEGAN -> emit(g, PHASE | TURN);
            default -> {
            }
        }
    }

    /** A card's or player's count of one counter type moved: COUNTERS, and P/T for a type that feeds it. */
    public static void counterChanged(forge.game.GameEntity e, forge.game.card.CounterType t) {
        if (e instanceof Card c) {
            // a stun, shield or finality counter brings or takes a replacement effect: its replacement list changed, so
            // its zone's replacement carriers re-test it; without that a stunned creature untaps
            final boolean reps = Card.azAddsReplacement(t);
            emit(c, COUNTERS | (ptCounter(t) ? PT : 0L) | (reps ? REPLACEMENT_LIST : 0L));
            if (reps) {
                noteCarriers(c, 1 << ZoneCarriers.REPLACEMENTS);
            }
        } else if (e instanceof Player p) {
            emit(p, t.is(forge.game.card.CounterEnumType.POISON) ? POISON : TURN_COUNTS);
        }
    }

    /** The counter types Card.getPowerBonusFromCounters / getToughnessBonusFromCounters read. */
    private static boolean ptCounter(forge.game.card.CounterType t) {
        for (final forge.game.card.CounterEnumType e : PT_COUNTERS) {
            if (t.is(e)) {
                return true;
            }
        }
        return false;
    }

    private static final forge.game.card.CounterEnumType[] PT_COUNTERS = {forge.game.card.CounterEnumType.P1P1,
            forge.game.card.CounterEnumType.M1M1, forge.game.card.CounterEnumType.P1P2, forge.game.card.CounterEnumType.P1P0,
            forge.game.card.CounterEnumType.P2P2, forge.game.card.CounterEnumType.M2M1, forge.game.card.CounterEnumType.M2M2,
            forge.game.card.CounterEnumType.M1M0, forge.game.card.CounterEnumType.P2P0, forge.game.card.CounterEnumType.P0P1,
            forge.game.card.CounterEnumType.P0P2, forge.game.card.CounterEnumType.M0M1, forge.game.card.CounterEnumType.M0M2};

    static final java.util.concurrent.atomic.LongAdder EMITTED = new java.util.concurrent.atomic.LongAdder();
    static final boolean WHO = AzFlags.on("deltaswho");
    static final java.util.concurrent.atomic.LongAdder[] BY_KIND = new java.util.concurrent.atomic.LongAdder[CARD_NAMES.length];
    static {
        for (int i = 0; i < 26; i++) {
            BY_KIND[i] = new java.util.concurrent.atomic.LongAdder();
        }
    }
    static final java.util.concurrent.atomic.AtomicLong WHO_N = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> WHO_BY = new java.util.concurrent.ConcurrentHashMap<>();

    /** Diagnostic: record one event for the card (the last 12 are kept). */
    public static void note(final Game g, final int id, final String what) {
        if (!HISTORY || g == null) {
            return;
        }
        final Hub h = hub(g);
        final java.util.ArrayDeque<String> q = h.seq.computeIfAbsent(id, k -> new java.util.ArrayDeque<>());
        q.addLast((++h.seqN) + ":" + what);
        if (q.size() > 12) {
            q.removeFirst();
        }
    }

    private static String site() {
        return StackWalker.getInstance().walk(st -> st.skip(3).limit(3).map(f -> f.getClassName().substring(
                f.getClassName().lastIndexOf('.') + 1) + "." + f.getMethodName()).reduce((x, y) -> x + "<" + y)).orElse("?");
    }

    /** Diagnostic: the card's recorded events, oldest first. */
    public static String sequence(final Game g, final int id) {
        if (!HISTORY || g == null || !(g.azDeltas instanceof Hub h)) {
            return "";
        }
        final java.util.ArrayDeque<String> q = h.seq.get(id);
        return q == null ? "(none)" : String.join(" ; ", q);
    }

    /** Diagnostic: what this game announced, and what a quiet rule dropped, for the card with this id. */
    public static String history(final Game g, final int id) {
        if (!HISTORY || g == null || !(g.azDeltas instanceof Hub h)) {
            return "no history";
        }
        return "announced [" + kinds(h.ever.get(id)) + "] dropped [" + kinds(h.dropped.get(id)) + "]";
    }

    public static String kinds(long k) {
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < CARD_NAMES.length; i++) {
            if ((k & (1L << i)) != 0) {
                sb.append(sb.length() == 0 ? "" : ",").append(CARD_NAMES[i]);
            }
        }
        return sb.toString();
    }

    public static String report() {
        final StringBuilder sb = new StringBuilder();
        for (final Consumer c : CONSUMERS) {
            sb.append(sb.length() == 0 ? "" : ", ").append(c.name).append(" [").append(kinds(c.cardMask)).append(']');
        }
        final StringBuilder kb = new StringBuilder();
        if (WHO) {
            for (int i = 0; i < 26; i++) {
                if (BY_KIND[i].sum() > 0) {
                    kb.append(kb.length() == 0 ? "" : ", ").append(CARD_NAMES[i]).append(' ').append(String.format("%,d", BY_KIND[i].sum()));
                }
            }
            final java.util.List<java.util.Map.Entry<String, java.util.concurrent.atomic.AtomicLong>> w = new java.util.ArrayList<>(WHO_BY.entrySet());
            w.sort((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()));
            kb.append(" | emitted from (1 in 64): ").append(w.subList(0, Math.min(20, w.size())));
        }
        return String.format("DELTAS: %,d card emissions; consumers: %s%s", EMITTED.sum(), sb,
                kb.length() == 0 ? "" : " | by kind: " + kb);
    }
}
