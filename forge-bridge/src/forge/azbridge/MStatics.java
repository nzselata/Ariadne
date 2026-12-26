package forge.azbridge;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardCollectionView;
import forge.game.player.Player;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

/**
 * Each continuous static's affected cards MAINTAINED from the cards each change names, and its effects APPLIED from them
 * (drain): Forge's own sweep runs only to start a game's table and after a probe, and is then adopted, its sets compared
 * with the maintained ones at the end of that sweep.
 *
 * <h2>What is maintained</h2>
 * The active continuous statics (a card's statics are diffed when the card is named), and per static its affected cards.
 * A named card is re-tested only by the statics that could change their verdict on it: the statics whose filter's
 * leading type word it has (or had: the statics holding it), the statics anchored on it (its host, the card it is
 * attached to, its pair, its remembered cards), and the statics whose filter leads with a word that matches any card
 * ("Card", "Permanent": listed in the readout, each one a place the index is too coarse). A static is recomputed whole
 * from its candidates (the cards of its zones that carry its leading type) when it appears, when its host changes zone or
 * controller, or when an anchor moves.
 *
 * <h2>What is NOT yet maintained (each counted in the readout, the punch list)</h2>
 * An event that names no card (a taint) recomputes every static; a game's first sweep and every copy build the table
 * whole; AffectedDefined statics take Forge's answer. Conditions are not modelled: a static Forge did not apply is not
 * compared.
 *
 * <p>Per-game state hangs on the game (Game.azMStatics), never in a static map.
 */
public final class MStatics {

    /*
     * A static's reconcile visits only the ids whose membership changed since its last reconcile (E.moved), not every
     * applied card against its target. Holds only while the applied set is the affected set at every other id
     * (E.synced); anything that sets the applied cards another way clears it, and the next reconcile diffs in full.
     */
    private static final Map<String, AtomicLong> REC_WHY = new ConcurrentHashMap<>();
    static final AtomicLong REC_FAST = new AtomicLong(), REC_FAST_IDS = new AtomicLong(), REC_FULL = new AtomicLong(),
            REC_FULL_CARDS = new AtomicLong();
    /** -Daz.trace=mstaticsdebug:Card_Name: the reconcile of that card ('_' for a space) is printed. */
    static final String DEBUG = AzFlags.on("mstaticsdebug") ? AzFlags.traceText("mstaticsdebug") : null;
    /** -Daz.mstaticsaudit: after every maintained drain, Forge's stock sweep runs and every card's
     *  characteristics are compared (must not differ). */
    public static final boolean AUDIT = AzFlags.on("mstaticsaudit");

    private MStatics() {
    }

    /** Leading words that match every card: a static led by one, with no anchor, re-tests every named card. */
    private static final Set<String> ANY = Set.of("Card", "Permanent", "Spell");
    /** Properties that pin a restriction to the host's own relations: the candidates are those cards alone. */
    private static final Set<String> ANCHORS = Set.of("Self", "EnchantedBy", "EquippedBy", "AttachedBy", "PairedWith",
            "IsRemembered", "TopLibrary");

    private static final class E {
        final StaticAbility st;
        final Card host;
        /** Affected cards by id (the object kept, so a replaced object is seen as a change). */
        final HashMap<Integer, Card> aff = new HashMap<>();
        String[] restrictions;
        List<ZoneType> zones;
        /** Every alternative is anchored: candidates come from the host's relations alone. */
        boolean anchored;
        /** Leading words of the alternatives (unanchored). */
        final Set<String> words = new HashSet<>();
        boolean any;
        String unsupported;
        /** The host's controller and zone when the set was last computed whole. */
        Player hostCtrl;
        ZoneType hostZone;
        /** The anchor ids registered for this static. */
        final Set<Integer> anchorIds = new HashSet<>();
        /** Its filter reads the top of a library: recomputed when a library's top card changes. */
        boolean topLibrary;
        /** An AUX set (a condition's count, not an affected set): the static whose condition reads it. */
        E owner;
        /** Nonzero: each member weighs its mana symbols of these colours (devotion). */
        byte devotion;
        /** The members' total weight, and each member's weight. */
        long sum;
        final HashMap<Integer, Integer> weights = new HashMap<>();
        /** This static's condition and the aux sets it reads (affected sets only). */
        Cond cond;
        final List<E> aux = new ArrayList<>(0);
        /** An aux set counting one of the owner's amounts (P/T): a change re-checks the owner's amounts. */
        boolean amountSet;
        /** the cards this static's effect is applied to, the players, the timestamp and the amounts
         *  it was applied with. */
        final HashMap<Integer, Card> applied = new HashMap<>();
        List<Player> players = List.of();
        long appliedTs = Long.MIN_VALUE;
        int[] amtApplied;
        /** The amount model: each P/T parameter's SVar, by name, as an aux set (with its math) or an O(1) read. */
        final HashMap<String, E> amtSets = new HashMap<>();
        final HashMap<String, String> amtMath = new HashMap<>();
        String amtForge;
        boolean amtPlayer;
        /**
         * The delta kinds a card's membership in this set reads (Deltas), parsed from its restriction; a
         * card's delta re-tests the set only when it carries one of them.
         */
        long reads = Deltas.ALL_CARD;
        /**
         * The restriction compares a card with other cards or with an amount (greatestPower, powerLEX): whether a card
         * is in the set can change when no delta names it, so the whole set is recomputed at each drain that has changes.
         */
        boolean global;
        /** Copy entries only, while being mapped: members that left the copy's game before the entry was read. */
        List<Card> leftOnMap;
        /**
         * the ids whose membership (or object) changed since the last reconcile, and whether the applied
         * cards equal the affected set at every id outside it.
         */
        final HashSet<Integer> moved = new HashSet<>();
        boolean synced;

        E(StaticAbility st) {
            this.st = st;
            this.host = st.getHostCard();
        }
    }

    /**
     * A static's condition (StaticAbility.checkConditions), evaluated from maintained counts and O(1) reads, and only
     * when an input moved: an aux set's count (it marks the condition dirty), its host being named, a phase or player-
     * state event, a library's top card. Forms the model does not cover are evaluated by Forge (counted, the punch list).
     */
    private static final class Cond {
        final E e;
        boolean value;
        boolean dirty = true;
        boolean phase, player, top;
        String forge;
        E present, metal, fero, thresh, hell;
        final E[] svar = new E[4];

        Cond(E e) {
            this.e = e;
        }
    }

    private static final class State {
        /** Set while a whole recompute rebuilds a set: it touches its static once, and only if the set moved. */
        boolean quiet;
        /** Probe (copy sharing): moves whenever this table processes a change; a copy records its parent's at copy time. */
        long version;
        State parent;
        long parentVer;
        boolean parentSeen;
        final IdentityHashMap<StaticAbility, E> active = new IdentityHashMap<>();
        final HashMap<Integer, List<E>> byHost = new HashMap<>();
        final HashMap<Integer, Set<E>> byCard = new HashMap<>();
        final HashMap<String, Set<E>> byWord = new HashMap<>();
        final Set<E> anyWord = new HashSet<>();
        /** The sets whose restriction reads other cards (E.global). */
        final Set<E> globalSets = new HashSet<>();
        final HashMap<Integer, Set<E>> byAnchor = new HashMap<>();
        /** Each player's library top card id as last seen, and the statics reading it. */
        final HashMap<Player, Integer> tops = new HashMap<>();
        final Set<E> topReaders = new HashSet<>();
        final Set<Cond> dirtyConds = new HashSet<>();
        final Set<Cond> phaseConds = new HashSet<>(), playerConds = new HashSet<>(), topConds = new HashSet<>(),
                forgeConds = new HashSet<>();
        boolean phaseMoved, playerMoved, topMoved;
        /** the statics whose applied effect may differ from their target, the statics that left with
         *  an effect applied, the statics with amounts read from players, and the cards carrying static commands. */
        final Set<E> touched = new HashSet<>();
        final List<E> gone = new ArrayList<>();
        final Set<E> playerAmounts = new HashSet<>();
        final HashMap<Integer, Card> commandCards = new HashMap<>();
        /** Effects a probe applied to its probed cards (static, card): settled at the next drain. */
        final List<Object[]> probeApplied = new ArrayList<>();
        /** The maintained statics own the board's effects (a stock sweep was adopted, or a copy inherited the table). */
        boolean owned;
        String taint;
        boolean built;
        /**
         * While a copy maps its parent's table at its first use: the parent's table, the card mapping, the statics the
         * copier carried, and each parent entry's copy (so an aux set finds its owner's). Cleared once mapped.
         */
        State base;
        java.util.function.Function<Card, Card> baseMap;
        Set<StaticAbility> baseCarried;
        Game game;
        final IdentityHashMap<E, E> fromBase = new IdentityHashMap<>();
        /** The copy's table could not be mapped: the next drain recovers (see failPull). */
        String pullFailed;
    }

    /** An entry of the parent's table that could not be mapped onto the copy: the copy rebuilds its own. */
    private static final class PullFailed extends RuntimeException {
        PullFailed(String why) {
            super(why, null, false, false);
        }
    }

    static final AtomicLong DSTEP_HOST_SKIPPED = new AtomicLong(), DSTEP_RETEST_SKIPPED = new AtomicLong();
    static final AtomicLong LEFT_ON_MAP = new AtomicLong(), MAP_FAILED = new AtomicLong();

    private static final ThreadLocal<String> MAP_MISS = new ThreadLocal<>();

    /** Every parent entry mapped onto the copy's objects; the copy then stands alone. */
    private static void mapWhole(State s) {
        for (final E le : new ArrayList<>(s.base.active.values())) {
            WalkCensus.table("statics table mapped whole per copy", 1 + le.aff.size());
            mat(s, le);
        }
        detach(s);
    }

    private static void detach(State s) {
        s.base = null;
        s.baseMap = null;
        s.baseCarried = null;
        s.fromBase.clear();
    }

    /** The copy's entry for a parent entry (an aux set: its owner's), mapping it now if it was not yet. */
    private static E mat(State s, E le) {
        if (le.owner != null) {
            mat(s, le.owner);
            final E ca = s.fromBase.get(le);
            if (ca == null) {
                throw new PullFailed("a condition's counted set did not map (" + le.host.getName() + ")");
            }
            return ca;
        }
        final E have = s.fromBase.get(le);
        if (have != null) {
            return have;
        }
        MAP_MISS.set("its static (host " + le.host + "@" + le.host.getZone() + ", in the copy: "
                + s.game.findById(le.host.getId()) + ")");
        final E ce = seedEntry(s.game, s, s.base, le, s.baseMap, s.baseCarried);
        if (ce == null) {
            throw new PullFailed("an entry did not map (" + le.host.getName() + "): " + MAP_MISS.get());
        }
        return ce;
    }

    /**
     * A failed pull: what the copier carried onto the copy's cards belongs to entries this copy may never have mapped,
     * so every effect record is removed (the cards as a copy without carried effects has them) and the table is built
     * from the copy's own board, as a copy that could not be seeded is. Counted; the copy then stands alone.
     */
    private static void failPull(Game g, State s, String why, Set<Card> affectedCards,
                                 Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> perLayer) {
        MAP_FAILED.incrementAndGet();
        Failures.fail("MStatics.failPull", why);
        tally(WHOLE, "copy not seeded: " + why);
        detach(s);
        s.pullFailed = null;
        final forge.game.StaticEffects effects = g.getStaticEffects();
        final List<StaticAbility> recs = new ArrayList<>();
        for (final forge.game.StaticEffect se : effects.getEffects()) {
            recs.add(se.azStatic());
        }
        for (final StaticAbility st : recs) {
            effects.azRemoveEffect(st, affectedCards, perLayer);
        }
        build(g, s, "copy: " + why);
    }

    private static State state(Game g) {
        Object o = g.azMStatics;
        if (o instanceof Lazy lz) {
            o = materialize(g, lz);
        }
        if (o == null) {
            o = new State();
            g.azMStatics = o;
        }
        return (State) o;
    }

    /**
     * *** A COPY TAKES NOTHING AT COPY TIME. *** It holds its parent's table (and the parent's version then), the card
     * mapping, and the parent's unsettled marks (taint, phase, player and library-top moves); changes inside the copy add
     * to the holder. The table is mapped only when
     * the copy first needs it (its first drain), and only if the parent's table has not moved since -- a copy is used
     * while its parent waits, so it has not; if it ever has, the copy builds its own (counted). A copy that never drains
     * maps nothing.
     */
    private static final class Lazy {
        final State parent;
        final long parentVer;
        final java.util.function.Function<Card, Card> map;
        String taint;
        boolean phaseMoved, playerMoved, topMoved, owned;

        /** The live statics whose effects the copier carried (null: none; every static is re-applied). */
        Set<StaticAbility> carried;

        Lazy(State parent, java.util.function.Function<Card, Card> map) {
            this.parent = parent;
            this.parentVer = parent.version;
            this.map = map;
        }
    }

    static final AtomicLong LAZY_MADE = new AtomicLong(), LAZY_MAPPED = new AtomicLong(), LAZY_PARENT_MOVED = new AtomicLong();


    /**
     * Parameters whose effect the copier does NOT carry onto a copy's cards (it copies keywords, types, colours, names,
     * granted traits, P/T and block counts of battlefield cards): a static using any of them is undone and re-applied in
     * the copy.
     */
    private static final Set<String> NOT_CARRIED = Set.of("AddSVar", "AdditionalOptionalVote", "AdditionalVillainousChoice",
            "AdditionalVote", "AdjustLandPlays", "CantHaveKeyword", "ChangeColorWordsTo",
            "ControlOpponentsSearchingLibrary", "ControlVote", "DeclaresAttackers", "DeclaresBlockers", "FromDraftNotes",
            "GainControl", "GainTextAbilities", "GainTextOf", "Goad", "IgnoreEffectCost", "Incorporate", "ManaCost", "MayLookAt",
            "MayPlay", "MayPlayAltManaCost", "MayPlayDontGrantZonePermissions", "MayPlayLimit", "MayPlayPlayer",
            "MayPlayWithFlash", "MayPlayWithoutManaCost", "RaiseMaxHandSize", "SetMaxHandSize");
    /**
     * Carried only by a copier that copies the static's cells itself (GameSnapshot): Card.azCopyStaticColumn writes the
     * may-play option, the may-look entry and the SVar column, and carry() the land plays on the copy's players.
     */
    private static final Set<String> CELLS_CARRY = Set.of("AddSVar", "AdjustLandPlays", "MayLookAt", "MayPlay",
            "MayPlayAltManaCost", "MayPlayDontGrantZonePermissions", "MayPlayLimit", "MayPlayPlayer", "MayPlayWithFlash",
            "MayPlayWithoutManaCost");
    /** What StaticAbilityContinuous applies to an affected player; of these only AdjustLandPlays is carried. */
    private static final Set<String> PLAYER_PARTS = Set.of("AddKeyword", "RemoveKeyword", "SetMaxHandSize", "RaiseMaxHandSize",
            "AdjustLandPlays", "ControlOpponentsSearchingLibrary", "ControlVote", "AdditionalVote", "AdditionalOptionalVote",
            "AdditionalVillainousChoice", "DeclaresAttackers", "DeclaresBlockers", "IgnoreEffectCost");
    private static final java.lang.reflect.Field LAND_PLAYS = playerField("adjustLandPlays"),
            LAND_PLAYS_INF = playerField("adjustLandPlaysInfinite");

    private static java.lang.reflect.Field playerField(String name) {
        try {
            final java.lang.reflect.Field f = Player.class.getDeclaredField(name);
            f.setAccessible(true);
            return f;
        } catch (ReflectiveOperationException | RuntimeException x) {
            Failures.fail("MStatics.playerField", x);
            return null;
        }
    }

    /** The copy's player with this live player's id. */
    private static Player copyPlayer(Game copy, Player p) {
        for (final Player x : copy.getRegisteredPlayers()) {
            if (x.getId() == p.getId()) {
                return x;
            }
        }
        return null;
    }

    /** Whether every part the static applies to players is one carry() writes (the land plays). */
    private static boolean playersCarried(StaticAbility st) {
        if (LAND_PLAYS == null || LAND_PLAYS_INF == null) {
            return false;
        }
        for (final String k : st.getMapParams().keySet()) {
            if (PLAYER_PARTS.contains(k) && !"AdjustLandPlays".equals(k)) {
                return false;
            }
        }
        return true;
    }

    static final AtomicLong CARRIED = new AtomicLong(), NOT_CARRIED_N = new AtomicLong(), REKEYED = new AtomicLong();
    private static final Map<String, AtomicLong> CARRY_WHY = new ConcurrentHashMap<>();

    /**
     * GameCopier: the live effects the copy keeps on its cards (each re-keyed to the copy's static where its id differs,
     * with the copy's record of it); null when the live table does not own its effects (the copier undoes them all).
     */
    public static Set<StaticAbility> carry(Game live, Game copy, java.util.function.Function<Card, Card> m) {
        return carry(live, copy, m, false);
    }

    /**
     * {@code copyCells}: the copier carried none of the cards' change tables (GameSnapshot), so each carried static's
     * own cells are copied onto the copy's cards; else (GameCopier) they are there, under the live id, and re-keyed.
     */
    public static Set<StaticAbility> carry(Game live, Game copy, java.util.function.Function<Card, Card> m, boolean copyCells) {
        return carry(live, copy, m, copyCells, false);
    }

    /**
     * Parameters a faithful copy (GameSnapshot) holds on its cards beyond the carried ones: Card.azCopyStateFrom
     * copies the SVar, can't-have-keyword, may-play and may-look entries with every layer.
     */
    private static final Set<String> FAITHFUL_HOLDS = Set.of("AddSVar", "CantHaveKeyword", "MayLookAt", "MayPlay",
            "MayPlayAltManaCost", "MayPlayDontGrantZonePermissions", "MayPlayLimit", "MayPlayPlayer", "MayPlayWithFlash",
            "MayPlayWithoutManaCost");

    private static boolean faithfulHolds(StaticAbility st) {
        for (final String k : st.getMapParams().keySet()) {
            if (NOT_CARRIED.contains(k) && !FAITHFUL_HOLDS.contains(k)) {
                return false;
            }
        }
        return true;
    }

    /** {@code faithful}: the copy's cards hold every layer entry of the original (GameSnapshot). */
    public static Set<StaticAbility> carry(Game live, Game copy, java.util.function.Function<Card, Card> m, boolean copyCells,
                                           boolean faithful) {
        if (live == null || copy == null || !(live.azMStatics instanceof State ls) || !ls.built || !ls.owned
                || ls.taint != null) {
            return null;
        }
        // by id, as Forge compares statics: an effect's record and the table can hold different objects of one static
        final Set<StaticAbility> out = new HashSet<>();
        final Set<Card> refresh = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        for (final forge.game.StaticEffect le : live.getStaticEffects().getEffects()) {
            WalkCensus.table("statics carried per copy (effect + its cards)", 1 + le.getAffectedCards().size());
            final StaticAbility lst = le.azStatic();
            final E e = lst == null ? null : ls.active.get(lst);
            final boolean withPlayers = !e_players(e).isEmpty() || !le.getAffectedPlayers().isEmpty();
            final String why = e == null ? "not in the table" : e.unsupported != null ? "unsupported"
                    : withPlayers && !(copyCells && playersCarried(lst)) ? "affects players"
                    : uncarried(lst, copyCells) && !(faithful && faithfulHolds(lst)) ? "uses an uncarried parameter" : null;
            if (why != null) {
                NOT_CARRIED_N.incrementAndGet();
                tally(CARRY_WHY, "skip: " + why + " (" + (lst == null ? "?" : lst.getHostCard().getName()) + ")");
                continue;
            }
            final StaticAbility cst = mapStatic(lst, m);
            if (cst == null) {
                NOT_CARRIED_N.incrementAndGet();
                tally(CARRY_WHY, "skip: static did not map (" + lst.getHostCard().getName() + ")");
                continue;
            }
            final forge.game.card.CardCollection cards = new forge.game.card.CardCollection();
            boolean ok = true;
            for (final Card c : le.getAffectedCards()) {
                final Card n = m.apply(c);
                // GameCopier copies the change tables of battlefield cards only; GameSnapshot's cells are copied here, any zone
                if (n == null || n.getGame() != copy || !copyCells && !faithful && !c.isInZone(ZoneType.Battlefield)) {
                    ok = false;
                    break;
                }
                cards.add(n);
            }
            final List<Player> players = new ArrayList<>();
            for (final Player p : le.getAffectedPlayers()) {
                final Player cp = copyPlayer(copy, p);
                if (cp == null) {
                    ok = false;
                    break;
                }
                players.add(cp);
            }
            if (!ok) {
                NOT_CARRIED_N.incrementAndGet();
                tally(CARRY_WHY, "skip: a card or player unmapped" + (copyCells ? "" : " or off the battlefield") + " ("
                        + lst.getHostCard().getName() + ")");
                continue;
            }
            if (copyCells) {
                int i = 0;
                for (final Card c : le.getAffectedCards()) {
                    final Card n = cards.get(i++);
                    n.azCopyStaticColumn(c, lst, lst.getId(), cst, le.getTimestamp(), p -> copyPlayer(copy, p));
                    refresh.add(n);
                }
                if (!players.isEmpty() && lst.hasParam("AdjustLandPlays")) {
                    carryLandPlays(le, players);
                }
            } else if (cst.getId() != lst.getId()) {
                for (final Card n : cards) {
                    n.azRekeyStatic(lst.getId(), cst);
                }
                REKEYED.incrementAndGet();
            }
            copy.getStaticEffects().azCarry(cst, cards, players, le.getTimestamp(), le.getParams());
            out.add(lst);
            CARRIED.incrementAndGet();
        }
        for (final Card n : refresh) {
            n.azAfterCarry();
        }
        return out;
    }

    private static List<Player> e_players(E e) {
        return e == null ? List.of() : e.players;
    }

    private static boolean uncarried(StaticAbility st, boolean copyCells) {
        for (final String k : st.getMapParams().keySet()) {
            if (NOT_CARRIED.contains(k) && !(copyCells && CELLS_CARRY.contains(k))) {
                return true;
            }
        }
        return false;
    }

    /** The land plays the live effect gave its players (by its timestamp), given to the copy's. */
    @SuppressWarnings("unchecked")
    private static void carryLandPlays(forge.game.StaticEffect le, List<Player> to) {
        final long ts = le.getTimestamp();
        try {
            int i = 0;
            for (final Player p : le.getAffectedPlayers()) {
                final Player cp = to.get(i++);
                if (((Set<Long>) LAND_PLAYS_INF.get(p)).contains(ts)) {
                    cp.addMaxLandPlaysInfinite(ts);
                }
                final Integer v = ((Map<Long, Integer>) LAND_PLAYS.get(p)).get(ts);
                if (v != null) {
                    cp.addMaxLandPlays(ts, v);
                }
            }
        } catch (IllegalAccessException x) {
            throw new IllegalStateException(x);
        }
    }

    /**
     * The copy's table at its first use: its parent's, mapped whole onto the copy's objects (or unbuilt when the parent
     * moved first). A map that fails leaves the copy's next drain to strip what the copier carried and build its own.
     */
    private static Object materialize(Game g, Lazy lz) {
        g.azMStatics = null;
        if (lz.parent.version != lz.parentVer) {
            LAZY_PARENT_MOVED.incrementAndGet();
            tally(WHOLE, "copy not seeded: its parent's table moved before the copy used it");
            return null;
        }
        final State ls = lz.parent;
        final State cs = new State();
        cs.base = ls;
        cs.baseMap = lz.map;
        cs.baseCarried = lz.carried;
        cs.game = g;
        try {
            for (final Map.Entry<Player, Integer> t : ls.tops.entrySet()) {
                final Player p = playerOf(g, t.getKey());
                if (p != null) {
                    cs.tops.put(p, t.getValue());
                }
            }
            for (final Map.Entry<Integer, Card> cc : ls.commandCards.entrySet()) {
                final Card c = lz.map.apply(cc.getValue());
                if (c != null) {
                    cs.commandCards.put(cc.getKey(), c);
                }
            }
            mapWhole(cs);
        } catch (PullFailed f) {
            Failures.fail("MStatics.materialize.pullFailed", f);
            final State fs = new State();
            fs.pullFailed = f.getMessage();
            g.azMStatics = fs;
            return fs;
        }
        cs.phaseMoved = ls.phaseMoved;
        cs.playerMoved = ls.playerMoved;
        cs.topMoved = ls.topMoved;
        cs.built = true;
        cs.owned = ls.owned;
        cs.parent = ls;   // probe: does the parent change while this copy is in use?
        cs.parentVer = ls.version;
        g.azMStatics = cs;
        SEEDED.incrementAndGet();
        LAZY_MAPPED.incrementAndGet();
        // the parent's marks at copy time, and what changed in the copy since
        cs.taint = lz.taint;
        cs.phaseMoved = lz.phaseMoved;
        cs.playerMoved = lz.playerMoved;
        cs.topMoved = lz.topMoved;
        cs.owned = lz.owned;
        return cs;
    }

    // ---------------------------------------------------------------- the change stream

    /** Zone.setCards: the cards the rewrite added or removed each have a ZONE delta, as Zone.add and remove give it (a
     *  reorder names none; the library top is read at each sync). Work: the rewrite's own size. */
    public static void zoneSet(Game g, Iterable<Card> before, Iterable<Card> after) {
        if (g == null) {
            return;
        }
        final Set<Card> was = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        for (final Card c : before) {
            was.add(c);
        }
        for (final Card c : after) {
            if (!was.remove(c)) {
                Deltas.emit(c, Deltas.ZONE);
            }
        }
        for (final Card c : was) {
            Deltas.emit(c, Deltas.ZONE);
        }
    }

    /** A change that names no card. */
    public static void taint(Game g, String why) {
        if (g != null) {
            if (g.azMStatics instanceof Lazy lz) {
                if (lz.taint == null) {
                    lz.taint = why;
                }
                return;
            }
            final State s = state(g);
            if (s.taint == null) {
                s.taint = why;
            }
        }
    }

    /** A change that names no card and touches no card bit (combat, phase, life, cast): counted, not acted on, so the
     *  comparison shows whether any static's verdict depended on one. */
    public static void unnamed(Game g, String why, EventKinds.Kind kind) {
        if (g != null) {
            tally(UNNAMED, why);
            final boolean phase = kind.turn;
            final boolean player = kind.player;
            if (g.azMStatics instanceof Lazy lz) {
                lz.phaseMoved |= phase;
                lz.playerMoved |= player;
                return;
            }
            final State s = state(g);
            s.phaseMoved |= phase;
            s.playerMoved |= player;
        }
    }

    // ---------------------------------------------------------------- readout

    private static final AtomicLong MAP_FAIL_PRINTED = new AtomicLong();
    static final AtomicLong SEEDED = new AtomicLong(), CONDS_EVAL = new AtomicLong(), CONDS_COMPARED = new AtomicLong(),
            COND_WRONG = new AtomicLong();
    private static final Map<String, AtomicLong> COND_FORGE = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> COND_WRONG_BY = new ConcurrentHashMap<>();
    static final AtomicLong SYNCS = new AtomicLong(), NAMED = new AtomicLong(), RETESTS = new AtomicLong(),
            RECOMPUTES = new AtomicLong(), CANDIDATES = new AtomicLong(), COMPARED = new AtomicLong(),
            WRONG = new AtomicLong(), NOT_APPLIED = new AtomicLong();
    private static final Map<String, AtomicLong> WHOLE = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> WRONG_BY = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> ANY_BY = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> UNSUPPORTED = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> UNNAMED = new ConcurrentHashMap<>();

    private static void tally(Map<String, AtomicLong> m, String k) {
        m.computeIfAbsent(k, x -> new AtomicLong()).incrementAndGet();
    }

    private static String top(Map<String, AtomicLong> m, int n) {
        final List<Map.Entry<String, AtomicLong>> es = new ArrayList<>(m.entrySet());
        es.sort((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()));
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(n, es.size()); i++) {
            sb.append(String.format("%n      %,10d  %s", es.get(i).getValue().get(), es.get(i).getKey()));
        }
        return sb.toString();
    }

    public static String recMovedReport() {
        return String.format("RECONCILE: %,d statics reconciled from their changed ids (%,d ids), "
                + "%,d diffed in full (%,d applied+target cards), by cause:%s", REC_FAST.get(), REC_FAST_IDS.get(), REC_FULL.get(),
                REC_FULL_CARDS.get(), top(REC_WHY, 8));
    }

    public static String report() {
        return String.format("COPY CARRY: %,d effects carried by the copier (%,d re-keyed), %,d not carried %s%n  ",
                CARRIED.get(), REKEYED.get(), NOT_CARRIED_N.get(), CARRY_WHY)
                + String.format("TYPED DELTAS: %,d host checks skipped (no static-list, "
                        + "zone, phasing or controller change), %,d set re-tests skipped (the set reads none of the changed kinds); "
                        + "properties read as every kind (unmapped): %s; properties reading other cards (the set recomputed "
                        + "at each drain, or the count left to Forge): %s%n  ", DSTEP_HOST_SKIPPED.get(), DSTEP_RETEST_SKIPPED.get(),
                        top(UNMAPPED_PROPS, 15), top(GLOBAL_BY, 15))
                + String.format("COPY SHARING: %,d copies took a holder, %,d mapped their parent's table at their first use, "
                        + "%,d found their parent's table moved first (built their own), %,d could not map it (rebuilt); %,d "
                        + "drained, %,d saw the parent's table change while in use; %,d members had left the copy's game "
                        + "when mapped%n  ", LAZY_MADE.get(), LAZY_MAPPED.get(), LAZY_PARENT_MOVED.get(), MAP_FAILED.get(),
                COPY_DRAINED.get(), COPY_PARENT_MOVED.get(), LEFT_ON_MAP.get())
                + String.format("MAINTAINED STATICS (compared at each stock sweep): %,d sweeps compared, %,d statics' sets compared, "
                        + "%,d WRONG (MUST be 0), %,d not applied by Forge (conditions: not compared) | %,d named cards, "
                        + "%,d single-card re-tests, %,d whole recomputes over %,d candidates; %,d copies took the live table"
                        + "%n    whole recomputes, by cause (the punch list):%s"
                        + "%n    statics led by a word matching any card:%s"
                        + "%n    unsupported (Forge's answer taken):%s"
                        + "%n    events naming no card (not acted on):%s"
                        + "%n    wrong, by static:%s"
                        + "%n    CONDITIONS: %,d applied-or-not compared, %,d WRONG (MUST be 0), %,d evaluations"
                        + "%n    conditions evaluated by Forge (not modelled):%s"
                        + "%n    conditions wrong:%s"
                        + "%n    APPLY: %,d drains (%,d rounds), %,d card applications, %,d removals, "
                        + "%,d re-applied for an amount or timestamp; %,d stock sweeps (the punch list):%s"
                        + "%n    amounts counted by Forge (not modelled):%s"
                        + "%n    AUDIT (-Daz.mstaticsaudit): %,d drains compared with Forge's stock sweep, %,d cards DIFFER (MUST be 0):%s"
                        + "%n    PROBES: %,d answered on the probed cards (%,d statics applied, %,d of their own); audit %,d compared, %,d DIFFER (MUST be 0)",
                SYNCS.get(), COMPARED.get(), WRONG.get(), NOT_APPLIED.get(), NAMED.get(), RETESTS.get(),
                RECOMPUTES.get(), CANDIDATES.get(), SEEDED.get(), top(WHOLE, 25), top(ANY_BY, 15), top(UNSUPPORTED, 10), top(UNNAMED, 15),
                top(WRONG_BY, 20), CONDS_COMPARED.get(), COND_WRONG.get(), CONDS_EVAL.get(), top(COND_FORGE, 15),
                top(COND_WRONG_BY, 20), DRAINS.get(), DRAIN_ROUNDS.get(), APPLIED_CARDS.get(),
                REMOVED_CARDS.get(), REAPPLIED_AMOUNT.get(), STOCK.get(), top(STOCK_WHY, 10), top(AMOUNT_FORGE, 15),
                AUDITED.get(), AUDIT_WRONG.get(), top(AUDIT_WRONG_BY, 15), PROBES.get(), PROBE_APPLIED.get(), PROBE_OWN.get(),
                PROBE_AUDITED.get(), PROBE_WRONG.get());
    }

    // ---------------------------------------------------------------- the model of one static

    private static E model(StaticAbility st) {
        final E e = new E(st);
        if (st.hasParam("AffectedDefined")) {
            e.unsupported = "AffectedDefined";
        } else if (st.isCharacteristicDefining()) {
            e.anchored = true;   // affects its host alone
        }
        e.zones = st.hasParam("AffectedZone") ? ZoneType.listValueOf(st.getParam("AffectedZone")) : List.of(ZoneType.Battlefield);
        parse(e, st.getParam("Affected"));
        return e;
    }

    /** A restriction list's index keys: anchored, its leading words, or a word matching any card. */
    private static void parse(E e, String aff) {
        if (aff == null) {
            if (!e.anchored) {
                e.any = true;
            }
            e.restrictions = null;
            return;
        }
        e.restrictions = aff.split(",");
        boolean allAnchored = !e.anchored;
        for (final String alt : e.restrictions) {
            final int dot = alt.indexOf('.');
            final String lead = dot < 0 ? alt : alt.substring(0, dot);
            boolean anchored = false;
            if (dot >= 0) {
                for (final String p : alt.substring(dot + 1).split("\\+")) {
                    if (ANCHORS.contains(p)) {
                        anchored = true;
                    }
                    if (p.equals("TopLibrary")) {
                        e.topLibrary = true;
                    }
                }
            }
            if (!anchored) {
                allAnchored = false;
                if (ANY.contains(lead)) {
                    e.any = true;
                } else {
                    e.words.add(lead);
                }
            }
        }
        if (e.anchored || allAnchored) {
            e.anchored = true;
            e.any = false;
            e.words.clear();
        }
        if (e.any) {
            tally(ANY_BY, e.host.getName() + " | " + aff + (e.owner != null ? " (condition count)" : ""));
        }
        e.reads = readsOf(e, aff);
    }

    static final Map<String, AtomicLong> UNMAPPED_PROPS = new ConcurrentHashMap<>();

    /**
     * The delta kinds a restriction list reads of the card it tests: its zone, phasing and type words always, and each
     * property's own kinds. A property this table does not know reads every kind (listed in the readout, never silent).
     */
    private static long readsOf(E e, String aff) {
        if (aff == null || e.unsupported != null || e.owner == null && e.st.isCharacteristicDefining()) {
            return Deltas.ALL_CARD;
        }
        long k = Deltas.ZONE | Deltas.PHASED | Deltas.TYPES;
        if (e.devotion != 0) {
            k |= Deltas.MANA_COST | Deltas.CONTROLLER;
        }
        for (final String alt : aff.split(",")) {
            final int dot = alt.indexOf('.');
            if (dot < 0) {
                continue;
            }
            for (final String p : alt.substring(dot + 1).split("\\+")) {
                final long r = propReads(p);
                if (r == UNMAPPED) {
                    tally(UNMAPPED_PROPS, p + " (" + e.host.getName() + ")");
                    k |= Deltas.ALL_CARD;
                } else if (r == READS_OTHERS) {
                    tally(GLOBAL_BY, p + " (" + e.host.getName() + ")");
                    e.global = true;
                    k |= Deltas.ALL_CARD;
                } else {
                    k |= r;
                }
            }
        }
        return k;
    }

    /** propReads: the property's answer for a card depends on other cards or on an amount, not on the card alone. */
    static final long READS_OTHERS = -1L;
    /** propReads: a property this table does not know. */
    static final long UNMAPPED = -2L;
    static final Map<String, AtomicLong> GLOBAL_BY = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String, Long> RESTRICTION_READS = new ConcurrentHashMap<>();

    /**
     * The delta kinds a comma-separated restriction list reads of the card it tests (each alternative's leading type
     * word, its zone and phasing, and each property's kinds), or {@link #READS_OTHERS} when a card's answer can change
     * without a delta naming it: a property that compares it with other cards or an amount, one this table does not
     * know, or a leading word that is not a type. Parsed once per text.
     */
    public static long restrictionReads(final String valid) {
        return RESTRICTION_READS.computeIfAbsent(valid, v -> {
            long k = Deltas.ZONE | Deltas.PHASED | Deltas.TYPES;
            for (final String alt : v.split(",")) {
                final int dot = alt.indexOf('.');
                final String lead = dot < 0 ? alt : alt.substring(0, dot);
                if (!ANY.contains(lead) && !isTypeWord(lead)) {
                    tally(UNMAPPED_PROPS, "leading word " + lead + " (counted)");
                    return READS_OTHERS;
                }
                if (dot < 0) {
                    continue;
                }
                for (final String p : alt.substring(dot + 1).split("\\+")) {
                    final long r = propReads(p);
                    if (r == UNMAPPED) {
                        tally(UNMAPPED_PROPS, p + " (counted)");
                        return READS_OTHERS;
                    }
                    if (r == READS_OTHERS) {
                        tally(GLOBAL_BY, p + " (counted)");
                        return READS_OTHERS;
                    }
                    k |= r;
                }
            }
            return k;
        });
    }

    /** A card type, supertype or subtype word, as Card.isValid tests it against the card's type line. */
    private static boolean isTypeWord(final String w) {
        return forge.card.CardType.isACardType(w) || forge.card.CardType.isASupertype(w) || forge.card.CardType.isASubType(w);
    }

    /** The comparison's operand (the text after a two-letter comparator) is a number, not an amount read elsewhere. */
    private static boolean literalOperand(final String p, final int at) {
        return p.length() > at + 2 && INT.matcher(p.substring(at + 2)).matches();
    }

    private static final Set<String> COLOURS = Set.of("White", "Blue", "Black", "Red", "Green", "Colorless", "Multicolor",
            "MonoColor", "Monocolored", "Multicolored", "nonWhite", "nonBlue", "nonBlack", "nonRed", "nonGreen", "nonColorless");

    private static long propReads(String p) {
        if (p.isEmpty()) {
            return 0L;
        }
        switch (p) {
            case "YouCtrl": case "OppCtrl": case "YouDontCtrl": case "ControlledBy": case "OppOwn": case "YouOwn":
                return Deltas.CONTROLLER;
            case "Self": case "Other": case "token": case "nonToken": case "Card": case "Permanent":
                return 0L;
            case "tapped": case "untapped":
                return Deltas.TAPPED;
            case "attacking": case "blocking": case "blocked": case "unblocked": case "blockedBySource": case "blockingSource":
            case "attackingYou":
                return Deltas.COMBAT;
            case "equipped": case "enchanted": case "Attached": case "EnchantedBy": case "EquippedBy": case "AttachedBy":
                return Deltas.ATTACH;
            case "EnchantedPlayerCtrl":
                return Deltas.ATTACH | Deltas.CONTROLLER;
            case "PairedWith": case "Paired": case "IsRemembered": case "Imprinted": case "ExiledWithSource":
                return Deltas.RELATION;
            case "sharesNameWith":
                return Deltas.RELATION | Deltas.NAME;
            case "IsMonstrous": case "renowned":
                return Deltas.MONSTROUS;
            case "TopLibrary":
                return Deltas.ZONE;
            default:
                break;
        }
        if (p.startsWith("greatest") || p.startsWith("least") || p.startsWith("lowest") || p.startsWith("yardGreatest")
                || p.startsWith("MostProminent")) {
            return READS_OTHERS;   // the card against the others
        }
        if (p.startsWith("counters")) {
            // counters_GE1_P1P1: the amount between the first two underscores
            final String[] parts = p.split("_");
            return parts.length >= 3 && literalOperand(parts[1], 0) ? Deltas.COUNTERS : READS_OTHERS;
        }
        if (p.startsWith("with") || p.startsWith("without") || p.startsWith("Has") || p.startsWith("has")) {
            return Deltas.KEYWORDS;
        }
        if (p.startsWith("power") || p.startsWith("toughness")) {
            return literalOperand(p, p.startsWith("power") ? 5 : 9) ? Deltas.PT : READS_OTHERS;
        }
        if (p.startsWith("cmc") || p.startsWith("CMC")) {
            return literalOperand(p, 3) ? Deltas.MANA_COST : READS_OTHERS;
        }
        if (p.startsWith("Chosen")) {
            return Deltas.CHOSEN | Deltas.TYPES | Deltas.COLOUR | Deltas.NAME;
        }
        if (p.startsWith("named") || p.startsWith("Named")) {
            return Deltas.NAME;
        }
        if (COLOURS.contains(p)) {
            return Deltas.COLOUR;
        }
        final String w = p.startsWith("non") && p.length() > 3 && Character.isUpperCase(p.charAt(3)) ? p.substring(3) : p;
        if (isTypeWord(w)) {
            return Deltas.TYPES;
        }
        return UNMAPPED;
    }

    /** The host's relations an anchored static's candidates come from. */
    private static List<Card> anchors(E e) {
        final List<Card> out = new ArrayList<>(4);
        out.add(e.host);
        if (e.host.getEntityAttachedTo() instanceof Card c) {
            out.add(c);
        }
        if (e.host.getPairedWith() != null) {
            out.add(e.host.getPairedWith());
        }
        for (final Object o : e.host.getRemembered()) {
            if (o instanceof Card c) {
                out.add(c);
            }
        }
        if (e.topLibrary) {
            for (final Player p : e.host.getGame().getPlayers()) {
                final Card top = topOf(p);
                if (top != null) {
                    out.add(top);
                }
            }
        }
        return out;
    }

    /** The top of the player's library, building that slot alone of an unbuilt library (never the whole zone). */
    private static Card topOf(Player p) {
        final forge.game.zone.Zone z = p.getZone(ZoneType.Library);
        return z == null ? null : z.azTopCard();
    }

    /** Forge's verdict on one card, as StaticAbilityContinuous.getAffectedCards reaches it. */
    private static boolean matches(E e, Card c) {
        if (c == null || c.getGame() != e.host.getGame()) {
            return false;
        }
        // a CDA affects its host alone; the counts its amount reads (aux sets of the same static) are ordinary filters
        if (e.owner == null && e.st.isCharacteristicDefining()) {
            if (c != e.host) {
                return false;
            }
            if (e.st.hasParam("ExcludeZone")) {
                for (final ZoneType zt : ZoneType.listValueOf(e.st.getParam("ExcludeZone"))) {
                    if (c.isInZone(zt)) {
                        return false;
                    }
                }
            }
            return true;
        }
        final Zone z = c.getZone();
        if (z == null || !e.zones.contains(z.getZoneType()) || !z.contains(c)) {
            return false;
        }
        if (z.is(ZoneType.Battlefield) && c.isPhasedOut()) {
            return false;
        }
        if (e.restrictions != null && !c.isValid(e.restrictions, e.host.getController(), e.host, e.st)) {
            return false;
        }
        return !e.st.getIgnoreEffectCards().contains(c);
    }

    private static void put(State s, E e, Card c, boolean in) {
        final Card was = e.aff.get(c.getId());
        final int oldW = was == null ? 0 : e.weights.getOrDefault(c.getId(), 1);
        final int newW = in ? weight(e, c) : 0;
        if (e.owner == null && (in ? was != c : was != null)) {
            e.moved.add(c.getId());
        }
        if (in) {
            if (was != c) {
                e.aff.put(c.getId(), c);
                s.byCard.computeIfAbsent(c.getId(), k -> new HashSet<>()).add(e);
            }
            if (e.devotion != 0) {
                e.weights.put(c.getId(), newW);
            }
        } else if (was != null) {
            e.aff.remove(c.getId());
            e.weights.remove(c.getId());
            final Set<E> es = s.byCard.get(c.getId());
            if (es != null) {
                es.remove(e);
            }
        }
        if (oldW != newW) {
            e.sum += newW - oldW;
            if (e.owner != null && e.owner.cond != null) {
                s.dirtyConds.add(e.owner.cond);
            }
        }
        if (was != c || !in) {
            touch(s, e);
        }
    }

    private static void touch(State s, E e) {
        if (s.quiet) {
            return;
        }
        if (e.owner == null) {
            s.touched.add(e);
        } else if (e.amountSet) {
            s.touched.add(e.owner);
        }
    }

    /** A member's weight: 1, or its mana symbols of the set's colours (AbilityUtils' devotion count, per card). */
    private static int weight(E e, Card c) {
        if (e.devotion == 0) {
            return 1;
        }
        int n = 0;
        for (final forge.card.mana.ManaCostShard sh : c.getManaCost()) {
            if (sh.isColor(e.devotion)) {
                n++;
            }
        }
        return n;
    }

    private static boolean sameIdentity(Map<Integer, Card> a, Map<Integer, Card> b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (final Map.Entry<Integer, Card> x : a.entrySet()) {
            if (b.get(x.getKey()) != x.getValue()) {
                return false;
            }
        }
        return true;
    }

    private static void clearAff(State s, E e) {
        if (e.owner == null) {
            e.moved.addAll(e.aff.keySet());
        }
        for (final Integer id : e.aff.keySet()) {
            final Set<E> es = s.byCard.get(id);
            if (es != null) {
                es.remove(e);
            }
        }
        e.aff.clear();
        e.weights.clear();
        if (e.sum != 0 && e.owner != null && e.owner.cond != null) {
            s.dirtyConds.add(e.owner.cond);
        }
        e.sum = 0;
        touch(s, e);
    }

    /** The cards a static could reach, from the zones' maintained carriers where its leading words allow. */
    private static Iterable<Card> candidates(Game g, E e) {
        if (e.anchored) {
            return anchors(e);
        }
        final List<Card> out = new ArrayList<>();
        for (final ZoneType zt : e.zones) {
            final List<Zone> zs = new ArrayList<>();
            if (zt == ZoneType.Stack) {
                zs.add(g.getStackZone());
            } else {
                for (final Player p : g.getPlayers()) {
                    zs.add(p.getZone(zt));
                }
            }
            for (final Zone z : zs) {
                if (z == null) {
                    continue;
                }
                int kinds = 0;
                boolean whole = e.any;
                for (final String w : e.words) {
                    final int k = ZoneCarriers.typeKind(w);
                    if (k < 0) {
                        whole = true;
                    } else {
                        kinds |= 1 << k;
                    }
                }
                if (whole || kinds == 0) {
                    for (final Card c : z.getCards()) {
                        out.add(c);
                    }
                } else {
                    final Set<Card> seen = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
                    for (int k = 0; k < ZoneCarriers.KINDS; k++) {
                        if ((kinds & (1 << k)) != 0) {
                            for (final Card c : ZoneCarriers.get(z, k, z::getCards)) {
                                if (seen.add(c)) {
                                    out.add(c);
                                }
                            }
                        }
                    }
                }
            }
        }
        return out;
    }

    private static void unregisterAnchors(State s, E e) {
        for (final Integer id : e.anchorIds) {
            final Set<E> es = s.byAnchor.get(id);
            if (es != null) {
                es.remove(e);
            }
        }
        e.anchorIds.clear();
    }

    /** The static's set computed whole from its candidates. */
    private static void recompute(Game g, State s, E e, String why) {
        tally(WHOLE, why);
        RECOMPUTES.incrementAndGet();
        // *** A RECOMPUTE THAT ARRIVES AT THE SAME SET TOUCHES NOTHING. *** Applying a static names the cards it changes;
        // a static re-touched by its own application (its host is among its cards) would otherwise never let a drain
        // settle.
        final Map<Integer, Card> oldAff = new HashMap<>(e.aff);
        final Map<Integer, Integer> oldW = new HashMap<>(e.weights);
        final boolean wasQuiet = s.quiet;
        s.quiet = true;
        try {
            clearAff(s, e);
            unregisterAnchors(s, e);
            e.hostCtrl = e.host.getController();
            e.hostZone = e.host.getZone() == null ? null : e.host.getZone().getZoneType();
            if (e.unsupported == null) {
                for (final Card c : candidates(g, e)) {
                    CANDIDATES.incrementAndGet();
                    if (matches(e, c)) {
                        put(s, e, c, true);
                    }
                }
            }
        } finally {
            s.quiet = wasQuiet;
        }
        if (!(sameIdentity(oldAff, e.aff) && oldW.equals(e.weights))) {
            touch(s, e);
        }
        if (e.unsupported != null) {
            return;
        }
        if (e.anchored) {
            for (final Card a : anchors(e)) {
                e.anchorIds.add(a.getId());
                s.byAnchor.computeIfAbsent(a.getId(), k -> new HashSet<>()).add(e);
            }
        }
    }

    private static void add(Game g, State s, StaticAbility st, String why) {
        final E e = model(st);
        s.active.put(st, e);
        s.byHost.computeIfAbsent(e.host.getId(), k -> new ArrayList<>()).add(e);
        index(s, e);
        if (e.unsupported != null) {
            tally(UNSUPPORTED, e.unsupported + ": " + e.host.getName());
        }
        recompute(g, s, e, why);
        condOf(g, s, e);
        amountsOf(g, s, e);
        s.touched.add(e);
    }

    private static final String[] AMOUNT_KEYS = {"SetPower", "SetToughness", "AddPower", "AddToughness"};

    /** Each P/T amount's SVar as an aux set (or an O(1) read); a form not modelled is named in the readout. */
    private static void amountsOf(Game g, State s, E e) {
        for (final String k : AMOUNT_KEYS) {
            final String expr = e.st.getParam(k);
            if (expr == null || expr.contains("Affected")) {
                continue;   // a constant, or computed per affected card by Forge's body (card-local)
            }
            final String name = bare(expr);
            if (INT.matcher(name).matches() || e.amtSets.containsKey(name) || e.amtMath.containsKey(name)) {
                continue;
            }
            final String svar = e.st.hasSVar(name) ? e.st.getSVar(name) : e.host.getSVar(name);
            if (svar == null || svar.isEmpty()) {
                e.amtForge = "no SVar " + name;
                continue;
            }
            final int slash = svar.indexOf('/');
            final String base = slash < 0 ? svar : svar.substring(0, slash);
            final String math = slash < 0 ? null : svar.substring(slash + 1);
            E set = null;
            if (base.startsWith("Count$Valid ")) {
                set = auxSet(g, s, e, base.substring("Count$Valid ".length()), List.of(ZoneType.Battlefield), (byte) 0);
            } else if (base.startsWith("Count$ValidGraveyard ")) {
                set = auxSet(g, s, e, base.substring("Count$ValidGraveyard ".length()), List.of(ZoneType.Graveyard), (byte) 0);
            } else if (base.equals("Count$YourLifeTotal")) {
                e.amtPlayer = true;
                s.playerAmounts.add(e);
            } else if (base.startsWith("Count$CardCounters.")) {
                // the host's own counters: the host is named when they change
            } else {
                e.amtForge = name + "=" + svar;
                tally(AMOUNT_FORGE, svar + " (" + e.host.getName() + ")");
                continue;
            }
            if (set != null) {
                set.amountSet = true;
                e.amtSets.put(name, set);
            }
            e.amtMath.put(name, math);
        }
    }

    private static String bare(String expr) {
        String t = expr.trim();
        if (t.startsWith("+") || t.startsWith("-")) {
            t = t.substring(1);
        }
        return t;
    }

    /** An amount parameter's value from the model, or null when it is not modelled. */
    private static Integer amountValue(E e, String expr) {
        final String t0 = expr.trim();
        final int sign = t0.startsWith("-") ? -1 : 1;
        final String name = bare(t0);
        if (INT.matcher(name).matches()) {
            return sign * Integer.parseInt(name);
        }
        if (!e.amtMath.containsKey(name)) {
            return null;
        }
        final String svar = e.st.hasSVar(name) ? e.st.getSVar(name) : e.host.getSVar(name);
        final int slash = svar.indexOf('/');
        final String base = slash < 0 ? svar : svar.substring(0, slash);
        final int n;
        final E set = e.amtSets.get(name);
        if (set != null) {
            n = (int) set.sum;
        } else if (base.equals("Count$YourLifeTotal")) {
            n = e.host.getController().getLife();
        } else if (base.startsWith("Count$CardCounters.")) {
            n = e.host.getCounters(forge.game.card.CounterType.getType(base.substring("Count$CardCounters.".length())));
        } else {
            return null;
        }
        final String math = e.amtMath.get(name);
        return sign * (math == null ? n : forge.game.ability.AbilityUtils.doXMath(n, math, e.host, e.st));
    }

    /** The amounts the static applies now (one per P/T parameter; null entries for absent ones). */
    private static int[] amountsNow(E e) {
        final int[] out = new int[AMOUNT_KEYS.length];
        for (int i = 0; i < AMOUNT_KEYS.length; i++) {
            final String expr = e.st.getParam(AMOUNT_KEYS[i]);
            if (expr == null || expr.contains("Affected")) {
                continue;
            }
            final Integer v = amountValue(e, expr);
            out[i] = v == null ? Integer.MIN_VALUE + i : v;
        }
        return out;
    }

    /**
     * StaticAbilityContinuous.azApply asks the maintained model for an amount (instead of counting the board): the value
     * when the static's model covers it, else null (Forge counts it; tallied).
     */
    public static Integer amount(StaticAbility st, String expr) {
        final Game g = st.getHostCard().getGame();
        if (g == null || !(g.azMStatics instanceof State s)) {
            return null;
        }
        final E e = s.active.get(st);
        final Integer v = e == null ? null : amountValue(e, expr);
        if (v == null) {
            tally(AMOUNT_FORGE, "counted by Forge: " + expr + " (" + st.getHostCard().getName() + ")");
        }
        return v;
    }

    /** The sets whose restriction reads other cards, recomputed whole: no delta names the cards they may gain or lose. */
    private static void recomputeGlobal(Game g, State s) {
        if (s.globalSets.isEmpty()) {
            return;
        }
        for (final E e : new ArrayList<>(s.globalSets)) {
            WalkCensus.table("statics global sets rebuilt every drain", 1);
            if (s.active.containsKey(e.st) && e.unsupported == null) {
                recompute(g, s, e, "its restriction reads other cards");
            }
        }
    }

    private static void index(State s, E e) {
        if (e.any) {
            s.anyWord.add(e);
        }
        if (e.global) {
            s.globalSets.add(e);
        }
        if (e.topLibrary) {
            s.topReaders.add(e);
        }
        for (final String w : e.words) {
            s.byWord.computeIfAbsent(w, k -> new HashSet<>()).add(e);
        }
    }

    private static void unindex(State s, E e) {
        s.anyWord.remove(e);
        s.globalSets.remove(e);
        s.topReaders.remove(e);
        for (final String w : e.words) {
            final Set<E> es = s.byWord.get(w);
            if (es != null) {
                es.remove(e);
            }
        }
        clearAff(s, e);
        unregisterAnchors(s, e);
    }

    /** An aux set of {@code owner}'s condition: the cards matching {@code restr} in {@code zones}. */
    private static E auxSet(Game g, State s, E owner, String restr, List<ZoneType> zones, byte devotion) {
        final E a = new E(owner.st);
        a.owner = owner;
        a.devotion = devotion;
        a.zones = zones;
        parse(a, restr);
        owner.aux.add(a);
        index(s, a);
        recompute(g, s, a, "a condition's count appeared");
        return a;
    }

    private static final java.util.regex.Pattern INT = java.util.regex.Pattern.compile("-?\\d+");

    /** The condition of an affected set's static, with its aux sets; none when it has no condition. */
    private static void condOf(Game g, State s, E e) {
        final StaticAbility st = e.st;
        if (!(st.hasParam("IsPresent") || st.hasParam("Condition") || st.hasParam("Phases") || st.hasParam("PlayerTurn")
                || st.hasParam("TopCardOfLibraryIs") || st.hasParam("GameStage") || st.hasParam("ClassLevel")
                || st.hasParam("CheckSVar"))) {
            return;
        }
        final Cond c = new Cond(e);
        e.cond = c;
        if (st.hasParam("IsPresent")) {
            final String cmp = st.getParamOrDefault("PresentCompare", "GE1");
            if (!INT.matcher(cmp.substring(2)).matches()) {
                c.forge = "PresentCompare " + cmp;
            }
            c.present = auxSet(g, s, e, st.getParam("IsPresent"),
                    st.hasParam("PresentZone") ? ZoneType.listValueOf(st.getParam("PresentZone")) : List.of(ZoneType.Battlefield),
                    (byte) 0);
        }
        final String condition = st.getParam("Condition");
        if (condition != null) {
            switch (condition) {
                case "Metalcraft" -> c.metal = auxSet(g, s, e, "Artifact.YouCtrl", List.of(ZoneType.Battlefield), (byte) 0);
                case "Ferocious" -> c.fero = auxSet(g, s, e, "Creature.YouCtrl+powerGE4", List.of(ZoneType.Battlefield), (byte) 0);
                case "Threshold" -> c.thresh = auxSet(g, s, e, "Card.YouOwn", List.of(ZoneType.Graveyard), (byte) 0);
                case "Hellbent" -> c.hell = auxSet(g, s, e, "Card.YouOwn", List.of(ZoneType.Hand), (byte) 0);
                case "PlayerTurn", "NotPlayerTurn", "ExtraTurn" -> c.phase = true;
                case "FatefulHour", "Blessing", "Monarch", "Night", "MaxSpeed" -> c.player = true;
                default -> c.forge = "Condition$ " + condition;
            }
        }
        if (st.hasParam("Phases") || st.hasParam("PlayerTurn") || st.hasParam("GameStage")) {
            c.phase = true;
        }
        if (st.hasParam("TopCardOfLibraryIs")) {
            c.top = true;
        }
        final String[] svars = {"CheckSVar", "CheckSecondSVar", "CheckThirdSVar", "CheckFourthSVar"};
        final String[] cmps = {"SVarCompare", "SecondSVarCompare", "ThirdSVarCompare", "FourthSVarCompare"};
        for (int i = 0; i < svars.length && st.hasParam(svars[i]); i++) {
            final String why = svarModel(g, s, e, c, i, st.getParam(svars[i]));
            if (why != null && c.forge == null) {
                c.forge = why;
            }
            final String cmp = st.getParamOrDefault(cmps[i], "GE1");
            if (!INT.matcher(cmp.substring(2)).matches() && c.forge == null) {
                c.forge = cmps[i] + " " + cmp;
            }
        }
        if (c.phase) {
            s.phaseConds.add(c);
        }
        if (c.player) {
            s.playerConds.add(c);
        }
        if (c.top) {
            s.topConds.add(c);
        }
        if (c.forge != null) {
            s.forgeConds.add(c);
            tally(COND_FORGE, c.forge + " (" + e.host.getName() + ")");
        }
        s.dirtyConds.add(c);
    }

    /** The SVar a condition compares: an aux set, an O(1) read, or a constant; else why Forge must evaluate it. */
    private static String svarModel(Game g, State s, E e, Cond c, int i, String name) {
        if (INT.matcher(name).matches()) {
            return null;
        }
        final String expr = e.st.hasSVar(name) ? e.st.getSVar(name) : e.host.getSVar(name);
        if (expr == null || expr.contains("/")) {
            return "SVar " + name + "=" + expr;
        }
        if (expr.startsWith("Count$Devotion.") || expr.startsWith("Count$DevotionDual.")) {
            final String[] sq = expr.substring(6).split("\\.");
            if (sq[1].contains("Chosen")) {
                return "SVar " + expr;
            }
            byte code = forge.card.mana.ManaAtom.fromName(sq[1]);
            if (sq[0].equals("DevotionDual")) {
                code |= forge.card.mana.ManaAtom.fromName(sq[2]);
            }
            c.svar[i] = auxSet(g, s, e, "Card.YouCtrl", List.of(ZoneType.Battlefield), code);
            return null;
        }
        if (expr.startsWith("Count$Valid ")) {
            c.svar[i] = auxSet(g, s, e, expr.substring("Count$Valid ".length()), List.of(ZoneType.Battlefield), (byte) 0);
            return null;
        }
        if (expr.startsWith("Count$ValidGraveyard ")) {
            c.svar[i] = auxSet(g, s, e, expr.substring("Count$ValidGraveyard ".length()), List.of(ZoneType.Graveyard), (byte) 0);
            return null;
        }
        if (expr.equals("Count$YourLifeTotal") || expr.equals("PlayerCountOpponents$LowestLifeTotal")) {
            c.player = true;
            return null;
        }
        if (expr.startsWith("Count$CardCounters.")) {
            return null;   // the host's own counters: the host is named when they change
        }
        return "SVar " + expr;
    }

    /** One SVar's value now, from the model. */
    private static int svarValue(Cond c, int i, String name) {
        if (INT.matcher(name).matches()) {
            return Integer.parseInt(name);
        }
        if (c.svar[i] != null) {
            return (int) c.svar[i].sum;
        }
        final E e = c.e;
        final String expr = e.st.hasSVar(name) ? e.st.getSVar(name) : e.host.getSVar(name);
        final Player ctl = e.host.getController();
        if (expr.equals("Count$YourLifeTotal")) {
            return ctl.getLife();
        }
        if (expr.equals("PlayerCountOpponents$LowestLifeTotal")) {
            int min = Integer.MAX_VALUE;
            for (final Player o : ctl.getOpponents()) {
                min = Math.min(min, o.getLife());
            }
            return min == Integer.MAX_VALUE ? 0 : min;
        }
        if (expr.startsWith("Count$CardCounters.")) {
            return e.host.getCounters(forge.game.card.CounterType.getType(expr.substring("Count$CardCounters.".length())));
        }
        throw new IllegalStateException("unmodelled SVar " + expr);
    }

    /** StaticAbility.checkConditions, in its order, from the model. */
    private static boolean evaluate(Cond c) {
        final StaticAbility st = c.e.st;
        if (c.forge != null) {
            return st.checkConditions();
        }
        final Card host = c.e.host;
        final Player ctl = host.getController();
        final Game game = host.getGame();
        final forge.game.phase.PhaseHandler ph = game.getPhaseHandler();
        if (!st.zonesCheck()) {
            return false;
        }
        if (c.present != null) {
            final String cmp = st.getParamOrDefault("PresentCompare", "GE1");
            if (!forge.util.Expressions.compare((int) c.present.sum, cmp, Integer.parseInt(cmp.substring(2)))) {
                return false;
            }
        }
        final String condition = st.getParam("Condition");
        if (condition != null) {
            if (condition.equals("Threshold") && c.thresh.sum < 7) return false;
            if (condition.equals("Hellbent") && c.hell.sum > 0) return false;
            if (condition.equals("Metalcraft") && c.metal.sum < 3) return false;
            if (condition.equals("Ferocious") && c.fero.sum < 1) return false;
            if (condition.equals("Blessing") && !ctl.hasBlessing()) return false;
            if (condition.equals("Monarch") && !ctl.isMonarch()) return false;
            if (condition.equals("Night") && !game.isNight()) return false;
            if (condition.equals("MaxSpeed") && !ctl.maxSpeed()) return false;
            if (condition.equals("PlayerTurn")) {
                if (!ph.isPlayerTurn(ctl)) return false;
            } else if (condition.equals("NotPlayerTurn")) {
                if (ph.isPlayerTurn(ctl)) return false;
            } else if (condition.equals("ExtraTurn")) {
                if (!ph.getPlayerTurn().isExtraTurn()) return false;
            } else if (condition.equals("FatefulHour")) {
                if (ctl.getLife() > 5) return false;
            }
        }
        if (st.hasParam("Phases") && !forge.game.phase.PhaseType.parseRange(st.getParam("Phases")).contains(ph.getPhase())) {
            return false;
        }
        if (st.hasParam("PlayerTurn") && !forge.game.ability.AbilityUtils.getDefinedPlayers(host, st.getParam("PlayerTurn"), st)
                .contains(ph.getPlayerTurn())) {
            return false;
        }
        if (st.hasParam("TopCardOfLibraryIs")) {
            final Card top = topOf(ctl);
            if (top == null || !top.isValid(st.getParam("TopCardOfLibraryIs").split(","), ctl, host, st)) {
                return false;
            }
        }
        if (st.hasParam("GameStage")) {
            boolean relevant = false;
            for (final String stage : forge.util.TextUtil.split(st.getParam("GameStage"), ',')) {
                relevant |= game.getAge() == forge.game.GameStage.valueOf(stage);
            }
            return relevant;
        }
        if (st.hasParam("ClassLevel") && host.getClassLevel() < Integer.parseInt(st.getParam("ClassLevel"))) {
            return false;
        }
        final String[] svars = {"CheckSVar", "CheckSecondSVar", "CheckThirdSVar", "CheckFourthSVar"};
        final String[] cmps = {"SVarCompare", "SecondSVarCompare", "ThirdSVarCompare", "FourthSVarCompare"};
        for (int i = 0; i < svars.length; i++) {
            if (!st.hasParam(svars[i])) {
                return true;
            }
            final String cmp = st.getParamOrDefault(cmps[i], "GE1");
            if (!forge.util.Expressions.compare(svarValue(c, i, st.getParam(svars[i])), cmp.substring(0, 2),
                    Integer.parseInt(cmp.substring(2)))) {
                return false;
            }
        }
        return true;
    }

    private static void remove(State s, E e) {
        s.touched.remove(e);
        if (!e.applied.isEmpty() || !e.players.isEmpty()) {
            s.gone.add(e);
        }
        s.playerAmounts.remove(e);
        s.active.remove(e.st);
        final List<E> hs = s.byHost.get(e.host.getId());
        if (hs != null) {
            hs.remove(e);
        }
        unindex(s, e);
        for (final E a : e.aux) {
            unindex(s, a);
        }
        e.aux.clear();
        if (e.cond != null) {
            s.dirtyConds.remove(e.cond);
            s.phaseConds.remove(e.cond);
            s.playerConds.remove(e.cond);
            s.topConds.remove(e.cond);
            s.forgeConds.remove(e.cond);
            e.cond = null;
        }
    }

    /** The card's continuous statics that function now, as Forge's sweep collects them. */
    private static List<StaticAbility> staticsOf(Card c) {
        final List<StaticAbility> out = new ArrayList<>(2);
        for (final StaticAbility st : c.getStaticAbilities()) {
            if (st.checkMode(StaticAbilityMode.Continuous) && st.zonesCheck()) {
                out.add(st);
            }
        }
        for (final StaticAbility st : c.getHiddenStaticAbilities()) {
            if (st.checkMode(StaticAbilityMode.Continuous) && st.zonesCheck()) {
                out.add(st);
            }
        }
        return out;
    }

    private static void build(Game g, State s, String why) {
        detach(s);
        Deltas.sink(g, Deltas.STATICS).drainCards((id, k) -> { });   // the build reads every card as it is now
        for (final E e : new ArrayList<>(s.active.values())) {
            WalkCensus.table("statics build: every entry", 1);
            remove(s, e);
        }
        s.active.clear();
        s.byHost.clear();
        s.byCard.clear();
        s.byWord.clear();
        s.anyWord.clear();
        s.globalSets.clear();
        s.byAnchor.clear();
        s.topReaders.clear();
        s.tops.clear();
        s.dirtyConds.clear();
        s.phaseConds.clear();
        s.playerConds.clear();
        s.topConds.clear();
        s.forgeConds.clear();
        final List<Card> carriers = new ArrayList<>();
        g.azVisitCarriers(c -> {
            carriers.add(c);
            return true;
        }, Game.AZ_CARRY_SWEEP, true);
        for (final Card c : carriers) {
            WalkCensus.table("statics build: every carrier", 1);
            for (final StaticAbility st : staticsOf(c)) {
                if (!s.active.containsKey(st)) {
                    add(g, s, st, why);
                }
            }
        }
        s.built = true;
    }

    // ---------------------------------------------------------------- copies

    /**
     * *** A COPY TAKES ITS LIVE GAME'S TABLE; IT NEVER BUILDS ONE. *** The copy is the live game at copy time, so the
     * live table is the copy's, every object mapped to the copy's ({@code map}; null maps by id).
     * When a static or card does not map, the copy builds its own at its first sweep (counted).
     */
    public static void seed(Game copy, Game live, java.util.function.Function<Card, Card> map) {
        if (copy == null) {
            return;
        }
        copy.azMStatics = null;
        if (live == null) {
            return;
        }
        final java.util.function.Function<Card, Card> m = map != null ? map : c -> copy.findById(c.getId());
        final Lazy lz;
        if (live.azMStatics instanceof Lazy lp) {
            // a copy of a copy that never used its table: the grandparent's, through both mappings
            lz = new Lazy(lp.parent, lp.map.andThen(c -> c == null ? null : m.apply(c)));
            if (lp.parent.version != lp.parentVer) {
                return;
            }
            lz.taint = lp.taint;
            lz.phaseMoved = lp.phaseMoved;
            lz.playerMoved = lp.playerMoved;
            lz.topMoved = lp.topMoved;
            lz.owned = lp.owned;
        } else if (live.azMStatics instanceof State ls && ls.built) {
            lz = new Lazy(ls, m);
            // *** THE CARRIED SET STAYS WITH THE COPY. *** A copy can be seeded again from the same live game before it
            // is used (the roll-forward's and the exact copies' own seed after the copier's): its cards still hold
            // what was carried, so the new holder must know it, or it re-applies every effect on top of itself
            lz.carried = copy.azMStaticsCarriedFrom == live ? copy.azMStaticsCarried : null;
            lz.taint = ls.taint;
            lz.phaseMoved = ls.phaseMoved;
            lz.playerMoved = ls.playerMoved;
            lz.topMoved = ls.topMoved;
            lz.owned = ls.owned;
        } else {
            return;
        }
        copy.azMStatics = lz;
        LAZY_MADE.incrementAndGet();
    }

    /**
     * One parent entry mapped onto the copy's objects and registered in the copy's table (with its aux sets and
     * condition); null when something did not map. A carried entry starts applied, as its cards already hold its effect;
     * any other starts touched (nothing of it is on the copy's cards yet).
     */
    private static E seedEntry(Game copy, State cs, State ls, E le, java.util.function.Function<Card, Card> m, Set<StaticAbility> carried) {
        final StaticAbility st = mapStatic(le.st, m);
        if (st == null) {
            if (MAP_FAIL_PRINTED.getAndIncrement() < 3) {
                final Card ch = m.apply(le.host);
                final List<String> liveSt = new ArrayList<>(), cop = new ArrayList<>();
                for (final StaticAbility x : le.host.getStaticAbilities()) {
                    liveSt.add(x.getId() + (x == le.st ? "*" : "") + ":" + x.getParam("Mode") + "/" + x.getParam("Affected"));
                }
                for (final StaticAbility x : le.host.getHiddenStaticAbilities()) {
                    liveSt.add("hidden " + x.getId() + (x == le.st ? "*" : "") + ":" + x.getParam("Mode"));
                }
                if (ch != null) {
                    for (final StaticAbility x : ch.getStaticAbilities()) {
                        cop.add(x.getId() + ":" + x.getParam("Mode") + "/" + x.getParam("Affected"));
                    }
                }
                System.out.println("[mstatics] MAP FAIL " + le.host + "@" + le.host.getZone() + " static id " + le.st.getId()
                        + " intrinsic=" + le.st.isIntrinsic() + " params " + le.st.getMapParams() + " | live statics " + liveSt
                        + " | copy host " + ch + (ch == null ? "" : "@" + ch.getZone()) + " statics " + cop);
            }
            return null;
        }
        final E ce = copyE(copy, cs, le, st, null, m);
        if (ce == null) {
            return null;
        }
        ce.amtForge = le.amtForge;
        ce.amtPlayer = le.amtPlayer;
        if (ce.amtPlayer) {
            cs.playerAmounts.add(ce);
        }
        ce.amtMath.putAll(le.amtMath);
        if (carried != null && carried.contains(le.st)) {
            // the copier carried this effect: the copy's cards already hold it, as the live cards do
            for (final Map.Entry<Integer, Card> a : le.applied.entrySet()) {
                final Card n = m.apply(a.getValue());
                if (n != null) {
                    ce.applied.put(a.getKey(), n);
                } else {
                    ce.moved.add(a.getKey());
                }
            }
            // same ids, objects mapped by the same function: in sync wherever the live entry is
            ce.synced = le.synced;
            ce.moved.addAll(le.moved);
            ce.appliedTs = le.appliedTs;
            ce.amtApplied = le.amtApplied == null ? null : le.amtApplied.clone();
            if (!le.players.isEmpty()) {
                final List<Player> ps = new ArrayList<>();
                for (final Player p : le.players) {
                    ps.add(copyPlayer(copy, p));
                }
                ce.players = ps;
            }
        } else {
            cs.touched.add(ce);   // nothing applied on the copy's cards yet
        }
        cs.active.put(st, ce);
        cs.byHost.computeIfAbsent(ce.host.getId(), k -> new ArrayList<>()).add(ce);
        final java.util.IdentityHashMap<E, E> auxOf = new java.util.IdentityHashMap<>();
        for (final E la : le.aux) {
            final E ca = copyE(copy, cs, la, st, ce, m);
            if (ca == null) {
                return null;
            }
            ca.amountSet = la.amountSet;
            ce.aux.add(ca);
            auxOf.put(la, ca);
            cs.fromBase.put(la, ca);
            for (final Map.Entry<String, E> an : le.amtSets.entrySet()) {
                if (an.getValue() == la) {
                    ce.amtSets.put(an.getKey(), ca);
                }
            }
        }
        if (le.cond != null) {
            final Cond lc = le.cond;
            final Cond cc = new Cond(ce);
            ce.cond = cc;
            cc.value = lc.value;
            cc.dirty = lc.dirty;
            cc.phase = lc.phase;
            cc.player = lc.player;
            cc.top = lc.top;
            cc.forge = lc.forge;
            cc.present = auxOf.get(lc.present);
            cc.metal = auxOf.get(lc.metal);
            cc.fero = auxOf.get(lc.fero);
            cc.thresh = auxOf.get(lc.thresh);
            cc.hell = auxOf.get(lc.hell);
            for (int i = 0; i < lc.svar.length; i++) {
                cc.svar[i] = auxOf.get(lc.svar[i]);
            }
            if (cc.phase) {
                cs.phaseConds.add(cc);
            }
            if (cc.player) {
                cs.playerConds.add(cc);
            }
            if (cc.top) {
                cs.topConds.add(cc);
            }
            if (cc.forge != null) {
                cs.forgeConds.add(cc);
            }
            if (ls.dirtyConds.contains(lc)) {
                cs.dirtyConds.add(cc);
            }
        }
        // the members that left the copy's game, taken out now that the condition they may count is attached
        settleLeft(cs, ce);
        for (final E ca : ce.aux) {
            settleLeft(cs, ca);
        }
        cs.fromBase.put(le, ce);
        return ce;
    }

    private static void settleLeft(State cs, E ce) {
        if (ce.leftOnMap == null) {
            return;
        }
        for (final Card gone : ce.leftOnMap) {
            put(cs, ce, gone, false);
            LEFT_ON_MAP.incrementAndGet();
        }
        ce.leftOnMap = null;
    }

    /** One set (affected or aux) for the copy, indexed in the copy's state; null when a member does not map. */
    private static E copyE(Game copy, State cs, E le, StaticAbility st, E owner, java.util.function.Function<Card, Card> m) {
        final E ce = new E(st);
        ce.owner = owner;
        ce.devotion = le.devotion;
        ce.restrictions = le.restrictions;
        ce.zones = le.zones;
        ce.anchored = le.anchored;
        ce.words.addAll(le.words);
        ce.any = le.any;
        ce.reads = le.reads;
        ce.global = le.global;
        ce.unsupported = le.unsupported;
        ce.topLibrary = le.topLibrary;
        ce.hostCtrl = le.hostCtrl == null ? null : playerOf(copy, le.hostCtrl);
        ce.hostZone = le.hostZone;
        // *** A MEMBER THAT LEFT THE COPY'S GAME BEFORE THE ENTRY WAS READ. *** A copy reads its parent's entry when its
        // drain first needs it, possibly after the copy's own play removed a member (a token died: it ceased to exist,
        // so nothing in the copy has its id). Its leaving is applied here as the copy's step for it would have applied
        // it to an entry mapped earlier: the member is put in and taken out again under its id (weights, sums, the
        // owner's condition, the touch), and no object of the parent's game stays in the copy's table.
        List<Card> left = null;
        for (final Map.Entry<Integer, Card> a : le.aff.entrySet()) {
            final Card c0 = m.apply(a.getValue());
            if (c0 == null && copy.findById(a.getKey()) == null) {
                if (left == null) {
                    left = new ArrayList<>(1);
                }
                left.add(a.getValue());
                ce.aff.put(a.getKey(), a.getValue());
                cs.byCard.computeIfAbsent(a.getKey(), k -> new HashSet<>()).add(ce);
                continue;
            }
            final Card c = c0;
            if (c == null) {
                MAP_MISS.set(a.getValue() + "@" + a.getValue().getZone() + " (in the copy: " + copy.findById(a.getKey())
                        + (owner != null ? ", a counted set" : "") + ")");
                return null;
            }
            ce.aff.put(a.getKey(), c);
            cs.byCard.computeIfAbsent(a.getKey(), k -> new HashSet<>()).add(ce);
        }
        ce.leftOnMap = left;
        ce.weights.putAll(le.weights);
        ce.sum = le.sum;
        ce.anchorIds.addAll(le.anchorIds);
        for (final Integer id : ce.anchorIds) {
            cs.byAnchor.computeIfAbsent(id, k -> new HashSet<>()).add(ce);
        }
        index(cs, ce);
        return ce;
    }

    private static Player playerOf(Game g, Player p) {
        for (final Player q : g.getPlayers()) {
            if (q.getId() == p.getId()) {
                return q;
            }
        }
        return null;
    }

    /** The copy's static matching a live one: same host (mapped), same id, else the same position on the host. */
    private static StaticAbility mapStatic(StaticAbility ls, java.util.function.Function<Card, Card> map) {
        final Card host = map.apply(ls.getHostCard());
        if (host == null) {
            return null;
        }
        for (final StaticAbility s : host.getStaticAbilities()) {
            if (s.getId() == ls.getId()) {
                return s;
            }
        }
        for (final StaticAbility s : host.getHiddenStaticAbilities()) {
            if (s.getId() == ls.getId()) {
                return s;
            }
        }
        final int i = ls.getHostCard().getStaticAbilities().indexOf(ls);
        final forge.util.collect.FCollectionView<StaticAbility> hs = host.getStaticAbilities();
        return i >= 0 && i < hs.size() && hs.get(i).getMapParams().equals(ls.getMapParams()) ? hs.get(i) : null;
    }

    // ---------------------------------------------------------------- the sync, and the comparison with Forge

    /**
     * End of a Forge sweep (no probe): bring the maintained sets up to the named changes, then compare each static Forge
     * applied with its maintained set.
     */
    public static void sync(Game g, Map<StaticAbility, CardCollectionView> forge) {
        if (g == null) {
            return;
        }
        final State s = state(g);
        SYNCS.incrementAndGet();
        update(g, s);
        compare(g, s, forge);
        adopt(g, s, forge);
    }

    /** The table brought up to the named changes: membership, library tops, conditions. */
    static final AtomicLong COPY_DRAINED = new AtomicLong(), COPY_PARENT_MOVED = new AtomicLong();

    private static void update(Game g, State s) {
        if (s.taint != null || !s.built || s.topMoved || s.phaseMoved || s.playerMoved) {
            s.version++;
        }
        if (!s.built) {
            build(g, s, GameSession.isLiveGame(g) ? "first sweep of a game" : "first sweep of a copy");
            s.taint = null;
        } else if (s.taint != null) {
            build(g, s, "taint: " + s.taint);
            s.taint = null;
        } else {
            // each card with the kinds that changed
            final IntLongMap batch = new IntLongMap();
            Deltas.sink(g, Deltas.STATICS).drainCards(batch::or);
            NAMED.addAndGet(batch.size());
            batch.forEach((id, k) -> step(g, s, id, k));
            if (batch.size() > 0) {
                recomputeGlobal(g, s);
            }
        }
        if (!s.topReaders.isEmpty() || !s.topConds.isEmpty()) {
            boolean moved = false;
            for (final Player p : g.getPlayers()) {
                // the top's id alone: whether it moved needs no card built
                final forge.game.zone.Zone lib = p.getZone(ZoneType.Library);
                final Integer id = lib == null ? null : lib.azTopId();
                if (!java.util.Objects.equals(s.tops.put(p, id), id)) {
                    moved = true;
                }
            }
            if (moved) {
                s.topMoved = true;
                for (final E e : new ArrayList<>(s.topReaders)) {
                    recompute(g, s, e, "a library's top card changed");
                }
            }
        }
        if (s.topMoved) {
            s.dirtyConds.addAll(s.topConds);
        }
        if (s.phaseMoved) {
            s.dirtyConds.addAll(s.phaseConds);
        }
        if (s.playerMoved) {
            s.dirtyConds.addAll(s.playerConds);
        }
        s.dirtyConds.addAll(s.forgeConds);
        if (s.playerMoved) {
            s.touched.addAll(s.playerAmounts);
        }
        s.topMoved = s.phaseMoved = s.playerMoved = false;
        WalkCensus.table("statics conditions re-evaluated (polled or scoped)", s.dirtyConds.size());
        for (final Cond c : s.dirtyConds) {
            final boolean v = evaluate(c);
            if (v != c.value) {
                s.touched.add(c.e);
            }
            c.value = v;
            CONDS_EVAL.incrementAndGet();
        }
        s.dirtyConds.clear();
    }

    /** Shadow audit: the maintained table against the sets and conditions Forge's sweep just computed. */
    private static void compare(Game g, State s, Map<StaticAbility, CardCollectionView> forge) {
        for (final E e : s.active.values()) {
            final boolean ours = e.cond == null || e.cond.value;
            final boolean theirs = forge.containsKey(e.st);
            CONDS_COMPARED.incrementAndGet();
            if (ours != theirs) {
                final String k = e.host.getName() + " | maintained " + ours + ", Forge " + theirs + " | "
                        + (e.cond == null ? "no condition" : e.cond.forge != null ? "by Forge: " + e.cond.forge : "modelled");
                tally(COND_WRONG_BY, k);
                if (COND_WRONG.incrementAndGet() <= 20) {
                    System.out.println("[mstatics] CONDITION WRONG " + k + " turn " + g.getPhaseHandler().getTurn() + " "
                            + g.getPhaseHandler().getPhase() + LogTag.where(g));
                }
            }
        }
        // a static Forge collected that the maintained table lacks is itself a difference
        for (final Map.Entry<StaticAbility, CardCollectionView> en : forge.entrySet()) {
            final E e = s.active.get(en.getKey());
            COMPARED.incrementAndGet();
            if (e == null) {
                wrong(en.getKey(), "not active in the table", en.getValue(), null);
                continue;
            }
            if (e.unsupported != null) {
                continue;
            }
            if (!same(e, en.getValue())) {
                wrong(en.getKey(), "affected cards differ", en.getValue(), e);
            }
        }
        for (final E e : s.active.values()) {
            if (!forge.containsKey(e.st)) {
                NOT_APPLIED.incrementAndGet();
            }
        }
    }

    // ---------------------------------------------------------------- applying

    static final AtomicLong DRAINS = new AtomicLong(), DRAIN_ROUNDS = new AtomicLong(), APPLIED_CARDS = new AtomicLong(),
            REMOVED_CARDS = new AtomicLong(), REAPPLIED_AMOUNT = new AtomicLong(), STOCK = new AtomicLong(),
            AUDITED = new AtomicLong(), AUDIT_WRONG = new AtomicLong();
    private static final Map<String, AtomicLong> STOCK_WHY = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> AMOUNT_FORGE = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> AUDIT_WRONG_BY = new ConcurrentHashMap<>();

    /** Whether the maintained statics own this game's effects (else Forge's stock sweep must run once and be adopted). */
    public static boolean owned(Game g) {
        if (g != null && g.azMStatics instanceof Lazy) {
            state(g);   // the copy's first use: map its parent's table now
        }
        return g != null && g.azMStatics instanceof State s && s.owned && s.taint == null;
    }

    /** Why the maintained statics do not own this game's effects now. */
    public static String whyStock(Game g) {
        if (!(g.azMStatics instanceof State s) || !s.built) {
            return GameSession.isLiveGame(g) ? "a game's first sweep" : "a copy whose live game had no table";
        }
        return s.taint != null ? "taint: " + s.taint : "after a probe (or a drain that did not settle)";
    }

    /** A stock sweep (a game's first, after a probe) is about to run: why, counted. */
    public static void stock(Game g, String why) {
        STOCK.incrementAndGet();
        tally(STOCK_WHY, why);
    }

    /** A probe (a sweep with substitute cards) rewrote the board's effects: the next sweep is Forge's, then adopted. */
    public static void probed(Game g) {
        if (g != null && g.azMStatics instanceof State s) {
            s.owned = false;
        } else if (g != null && g.azMStatics instanceof Lazy lz) {
            lz.owned = false;
        }
    }

    /** After a stock sweep: what Forge applied becomes what the table has applied. */
    private static void adopt(Game g, State s, Map<StaticAbility, CardCollectionView> forge) {
        s.version++;
        s.touched.clear();
        s.gone.clear();
        for (final E e : s.active.values()) {
            e.applied.clear();
            e.synced = false;   // Forge's applied cards, not the table's
            e.moved.clear();
            final CardCollectionView f = forge.get(e.st);
            if (f != null) {
                for (final Card c : f) {
                    e.applied.put(c.getId(), c);
                }
            }
            final forge.game.StaticEffect se = g.getStaticEffects().azPeek(e.st);
            e.players = se == null || f == null ? List.of() : new ArrayList<>(se.getAffectedPlayers());
            e.appliedTs = e.st.getTimestamp();
            e.amtApplied = amountsNow(e);
        }
        s.owned = true;
    }

    /** The cards carrying static commands (checked at each drain, as the sweep checks them). */
    public static List<Card> commandCards(Game g) {
        return g != null && g.azMStatics instanceof State s ? new ArrayList<>(s.commandCards.values()) : List.of();
    }

    /**
     * the maintained replacement for the static sweep. The table is brought up to the named changes;
     * every static whose target, condition, amount or timestamp moved is reconciled: its effect removed from the cards
     * that left, applied (Forge's per-card body) to the cards that joined, and re-applied to its own cards when an amount
     * or its timestamp changed. Applying names the cards it changes, so this repeats until nothing new is named.
     * Returns whether anything was applied or removed.
     */
    public static boolean drain(Game g, Set<Card> affectedCards, Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> perLayer) {
        final State s = state(g);
        DRAINS.incrementAndGet();
        if (s.parent != null && !s.parentSeen) {
            COPY_DRAINED.incrementAndGet();
            s.parentSeen = true;
        }
        if (s.parent != null && s.parent.version != s.parentVer) {
            COPY_PARENT_MOVED.incrementAndGet();   // the parent changed after this copy was made, the copy still in use
            s.parent = null;
        }
        boolean any = false;
        if (s.pullFailed != null) {
            failPull(g, s, s.pullFailed, affectedCards, perLayer);
        }
        for (int round = 0; round < 32; round++) {
            update(g, s);
            if (s.touched.isEmpty() && s.gone.isEmpty()) {
                return any;
            }
            DRAIN_ROUNDS.incrementAndGet();
            s.version++;
            any = true;
            if (round >= 29) {   // a drain that is not settling: what keeps touching itself
                for (final E e : s.touched) {
                    tally(STOCK_WHY, "  not settling, round " + round + ": " + e.host.getName() + " | " + e.st.getParam("Affected")
                            + " | amts " + java.util.Arrays.toString(amountsNow(e)) + " was " + java.util.Arrays.toString(e.amtApplied)
                            + " ts " + e.st.getTimestamp() + " was " + e.appliedTs);
                }
            }
            // *** EACH ROUND REFRESHES ONLY THE CARDS IT CHANGED. *** A refresh names its card; refreshing an earlier
            // round's cards again would re-name them and the drain would never settle.
            final Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> roundLayers = new HashMap<>();
            reconcile(g, s, affectedCards, roundLayers);
            for (final Map.Entry<forge.game.staticability.StaticAbilityLayer, Set<Card>> rl : roundLayers.entrySet()) {
                perLayer.computeIfAbsent(rl.getKey(), l -> new HashSet<>()).addAll(rl.getValue());
            }
        }
        tally(STOCK_WHY, "drain did not settle in 32 rounds");
        s.owned = false;
        return any;
    }

    private static final java.util.Comparator<E> BY_TIMESTAMP = java.util.Comparator
            .comparing((E e) -> !e.st.isCharacteristicDefining()).thenComparingLong(e -> e.st.getTimestamp());

    private static boolean handSize(StaticAbility st) {
        return st.hasParam("SetMaxHandSize") || st.hasParam("RaiseMaxHandSize");
    }

    private static void reconcile(Game g, State s, Set<Card> affectedCards,
                                  Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> perLayer) {
        final forge.game.StaticEffects effects = g.getStaticEffects();
        boolean handSizeReset = false;
        settleProbes(g, s, affectedCards, perLayer);
        // statics that left: their whole effect goes (StaticEffects removes its cards and players)
        for (final E e : s.gone) {
            effects.azRemoveEffect(e.st, affectedCards, perLayer);
            REMOVED_CARDS.addAndGet(e.applied.size());
            handSizeReset |= !e.players.isEmpty() && handSize(e.st);
            e.applied.clear();
            e.synced = false;
            e.moved.clear();
            e.players = List.of();
        }
        s.gone.clear();
        final List<E> todo = new ArrayList<>(s.touched);
        s.touched.clear();
        todo.sort(BY_TIMESTAMP);
        for (final E e : todo) {
            if (!s.active.containsKey(e.st)) {
                continue;
            }
            final boolean on = e.cond == null || e.cond.value;
            final Map<Integer, Card> target = !on ? Map.of() : e.unsupported != null ? definedTarget(e) : e.aff;
            final long ts = e.st.getTimestamp();
            final int[] amts = amountsNow(e);
            final boolean whole = ts != e.appliedTs || !java.util.Arrays.equals(amts, e.amtApplied);
            if (DEBUG != null && e.host.getName().equals(DEBUG)) {
                System.out.println("[mstaticsdebug] reconcile " + e.host + " st " + e.st.getId() + " amts " + java.util.Arrays.toString(amts)
                        + " applied " + java.util.Arrays.toString(e.amtApplied) + " whole " + whole + " target " + target.keySet()
                        + " appliedCards " + e.applied.keySet() + " sets " + e.amtSets.keySet() + " sums "
                        + e.amtSets.values().stream().map(x -> x.sum + "=" + x.aff.keySet()).toList() + " math " + e.amtMath
                        + LogTag.where(g));
            }
            final forge.game.StaticEffect se = effects.azPeek(e.st);
            final forge.game.card.CardCollection added = new forge.game.card.CardCollection();
            final boolean fromAff = on && e.unsupported == null;
            // taken before applying: an id named while this static applies stays for its next reconcile
            final Integer[] ids = e.moved.toArray(new Integer[0]);
            e.moved.clear();
            if (e.synced && fromAff && !whole && se != null) {
                // only the ids that changed: everywhere else the applied card is the member
                REC_FAST.incrementAndGet();
                REC_FAST_IDS.addAndGet(ids.length);
                for (final Integer id : ids) {
                    final Card a = e.applied.get(id), t = e.aff.get(id);
                    if (a == t) {
                        continue;
                    }
                    if (a != null) {
                        se.azRemoveCard(a, perLayer);
                        affectedCards.add(a);
                        e.applied.remove(id);
                        REMOVED_CARDS.incrementAndGet();
                    }
                    if (t != null) {
                        added.add(t);
                    }
                }
            } else {
                REC_FULL.incrementAndGet();
                tally(REC_WHY, !fromAff ? (on ? "unsupported (Forge's target)" : "condition off") : se == null
                        ? "a copy, nothing applied yet" : whole ? (ts != e.appliedTs ? "timestamp moved" : "amount moved")
                        : "not in sync (first reconcile, adopted, or a copy of one)");
                REC_FULL_CARDS.addAndGet(e.applied.size() + target.size());
                if (se != null) {
                    if (whole && !e.applied.isEmpty()) {
                        for (final Card c : e.applied.values()) {
                            se.azRemoveCard(c, perLayer);
                            affectedCards.add(c);
                        }
                        REAPPLIED_AMOUNT.addAndGet(e.applied.size());
                        e.applied.clear();
                    } else {
                        for (final Map.Entry<Integer, Card> a : new ArrayList<>(e.applied.entrySet())) {
                            if (target.get(a.getKey()) != a.getValue()) {
                                se.azRemoveCard(a.getValue(), perLayer);
                                affectedCards.add(a.getValue());
                                e.applied.remove(a.getKey());
                                REMOVED_CARDS.incrementAndGet();
                            }
                        }
                    }
                } else {
                    e.applied.clear();   // a copy: nothing of this static is on its cards yet
                }
                for (final Map.Entry<Integer, Card> t : target.entrySet()) {
                    if (e.applied.get(t.getKey()) != t.getValue()) {
                        added.add(t.getValue());
                    }
                }
            }
            e.synced = fromAff;   // applied is now the target: the affected set when the static is on and modelled
            if (!added.isEmpty()) {
                for (final forge.game.staticability.StaticAbilityLayer layer : forge.game.staticability.StaticAbilityLayer.CONTINUOUS_LAYERS) {
                    if (e.st.getLayers().contains(layer)) {
                        forge.game.staticability.StaticAbilityContinuous.azApply(e.st, added, layer, false);
                        perLayer.computeIfAbsent(layer, l -> new HashSet<>()).addAll(added);
                    }
                }
                for (final Card c : added) {
                    e.applied.put(c.getId(), c);
                    affectedCards.add(c);
                }
                APPLIED_CARDS.addAndGet(added.size());
            }
            // players: Forge's own affected-player test (a few players), re-applied when they or the amounts change
            final List<Player> players = on && e.st.hasParam("Affected") ? affectedPlayers(e) : List.of();
            if (!players.equals(e.players) || (whole && !players.isEmpty())) {
                final forge.game.StaticEffect pe = effects.azPeek(e.st);
                if (pe != null && !e.players.isEmpty()) {
                    pe.azRemovePlayers(forge.game.staticability.StaticAbilityLayer.CONTINUOUS_LAYERS);
                    handSizeReset |= handSize(e.st);
                }
                if (!players.isEmpty()) {
                    for (final forge.game.staticability.StaticAbilityLayer layer : forge.game.staticability.StaticAbilityLayer.CONTINUOUS_LAYERS) {
                        if (e.st.getLayers().contains(layer)) {
                            forge.game.staticability.StaticAbilityContinuous.azApply(e.st, new forge.game.card.CardCollection(), layer, true);
                        }
                    }
                }
                e.players = players;
            }
            e.appliedTs = ts;
            e.amtApplied = amts;
        }
        if (handSizeReset) {
            // StaticEffect.remove resets a player's hand size wholesale: every remaining hand-size static re-applies its
            // player part, in the sweep's order (a set value, then raises)
            final List<E> hs = new ArrayList<>();
            for (final E e : s.active.values()) {
                if (handSize(e.st) && !e.players.isEmpty()) {
                    hs.add(e);
                }
            }
            hs.sort(BY_TIMESTAMP);
            for (final E e : hs) {
                forge.game.staticability.StaticAbilityContinuous.azApply(e.st, new forge.game.card.CardCollection(),
                        forge.game.staticability.StaticAbilityLayer.RULES, true);
            }
        }
        effects.azUpdateCaches(perLayer);
    }

    // ---------------------------------------------------------------- probes

    static final AtomicLong PROBES = new AtomicLong(), PROBE_APPLIED = new AtomicLong(), PROBE_OWN = new AtomicLong(),
            PROBE_AUDITED = new AtomicLong(), PROBE_WRONG = new AtomicLong();

    /**
     * A probe ("what would this card be": a card about to enter a zone, be cast, or enter as a token or with counters),
     * answered on the probed cards alone: after the pending changes are drained, each probed card gets every static the
     * index says could reach it whose filter admits it where Forge's probe would see it, and its own statics that reach
     * itself. Forge instead re-sweeps the whole board with the card substituted, and again afterwards to restore it.
     * Returns false when the table does not own the board (Forge's probe runs).
     */
    public static boolean probe(Game g, CardCollectionView preList, Set<Card> affectedCards,
                                Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> perLayer) {
        if (!owned(g)) {
            return false;
        }
        final State s = state(g);
        drain(g, affectedCards, perLayer);
        if (!s.owned) {
            return false;
        }
        PROBES.incrementAndGet();
        s.version++;
        for (final Card p : preList) {
            final Set<E> cands = new HashSet<>(s.anyWord);
            for (final forge.card.CardType.CoreType t : p.getType().getCoreTypes()) {
                cands.addAll(s.byWord.getOrDefault(t.name(), Set.of()));
            }
            for (final String t : p.getType().getSubtypes()) {
                cands.addAll(s.byWord.getOrDefault(t, Set.of()));
            }
            for (final forge.card.CardType.Supertype t : p.getType().getSupertypes()) {
                cands.addAll(s.byWord.getOrDefault(t.name(), Set.of()));
            }
            cands.addAll(s.byAnchor.getOrDefault(p.getId(), Set.of()));
            for (final E e : cands) {
                if (e.owner != null || !s.active.containsKey(e.st) || e.unsupported != null || !(e.cond == null || e.cond.value)) {
                    continue;
                }
                if (probeMatches(e, p)) {
                    applyTo(e.st, p, perLayer);
                    s.probeApplied.add(new Object[]{e.st, p});
                    PROBE_APPLIED.incrementAndGet();
                }
            }
            // its own statics: the substitute's (Forge collects them from it), on itself
            for (final StaticAbility st : staticsOf(p)) {
                if (s.active.containsKey(st)) {
                    continue;
                }
                final E t = model(st);
                if (t.unsupported != null || (st.hasParam("IsPresent") || st.hasParam("Condition") || st.hasParam("CheckSVar"))
                        && !st.checkConditions()) {
                    continue;
                }
                if (probeMatches(t, p)) {
                    applyTo(st, p, perLayer);
                    s.probeApplied.add(new Object[]{st, p});
                    PROBE_OWN.incrementAndGet();
                }
            }
            affectedCards.add(p);
        }
        g.getStaticEffects().azUpdateCaches(perLayer);
        return true;
    }

    private static void applyTo(StaticAbility st, Card c, Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> perLayer) {
        final forge.game.card.CardCollection one = new forge.game.card.CardCollection(c);
        for (final forge.game.staticability.StaticAbilityLayer layer : forge.game.staticability.StaticAbilityLayer.CONTINUOUS_LAYERS) {
            if (st.getLayers().contains(layer)) {
                forge.game.staticability.StaticAbilityContinuous.azApply(st, one, layer, false);
                perLayer.computeIfAbsent(layer, l -> new HashSet<>()).add(c);
            }
        }
    }

    /** getAffectedCards' test of a probed card: its zone as CardPredicates.inZone reads it (an LKI's last known zone). */
    private static boolean probeMatches(E e, Card c) {
        if (e.st.isCharacteristicDefining()) {
            return c == e.host || c.getId() == e.host.getId() && e.st.getHostCard() == c;
        }
        boolean inZone = false;
        for (final ZoneType zt : e.zones) {
            inZone |= c.isInZone(zt);
        }
        if (!inZone) {
            return false;
        }
        if (e.restrictions != null && !c.isValid(e.restrictions, e.host.getController(), e.host, e.st)) {
            return false;
        }
        return !e.st.getIgnoreEffectCards().contains(c);
    }

    /** What a probe applied, settled: kept where its card really is in the static's set, else undone on that object. */
    private static void settleProbes(Game g, State s, Set<Card> affectedCards,
                                     Map<forge.game.staticability.StaticAbilityLayer, Set<Card>> perLayer) {
        if (s.probeApplied.isEmpty()) {
            return;
        }
        final forge.game.StaticEffects effects = g.getStaticEffects();
        for (final Object[] pa : s.probeApplied) {
            final StaticAbility st = (StaticAbility) pa[0];
            final Card c = (Card) pa[1];
            final E e = s.active.get(st);
            final forge.game.StaticEffect se = effects.azPeek(st);
            if (e != null && e.aff.get(c.getId()) == c && (e.cond == null || e.cond.value)) {
                if (e.applied.get(c.getId()) != c) {
                    final Card was = e.applied.put(c.getId(), c);
                    if (was != null && se != null) {
                        se.azRemoveCard(was, perLayer);
                    }
                }
                continue;
            }
            if (se != null) {
                se.azRemoveCard(c, perLayer);
                affectedCards.add(c);
                if (e == null && se.getAffectedCards().isEmpty()) {
                    effects.azRemoveEffect(st, affectedCards, perLayer);   // a substitute's own static: its effect goes
                }
            }
            if (e != null) {
                s.touched.add(e);
                e.moved.add(c.getId());   // its effect undone on that object: compare it at the reconcile
            }
        }
        s.probeApplied.clear();
    }

    /** -Daz.mstaticsaudit: a probed card after the maintained probe against Forge's stock probe. */
    public static void auditProbe(Game g, Card p, String maintained, String stock) {
        PROBE_AUDITED.incrementAndGet();
        if (!maintained.equals(stock) && PROBE_WRONG.incrementAndGet() <= 20) {
            System.out.println("[mstaticsaudit] PROBE DIFFERS " + p + "\n    maintained: " + maintained + "\n    stock:      " + stock
                    + LogTag.where(g));
        }
    }

    /** StaticAbilityContinuous.getAffectedPlayers' test: the players in turn order the Affected restriction admits. */
    private static List<Player> affectedPlayers(E e) {
        final List<Player> out = new ArrayList<>(2);
        final String[] strngs = e.st.getParam("Affected").split(",");
        final Player controller = e.host.getController();
        for (final Player p : controller.getGame().getPlayersInTurnOrder()) {
            if (p.isValid(strngs, controller, e.host, e.st)) {
                out.add(p);
            }
        }
        out.removeAll(e.st.getIgnoreEffectPlayers());
        return out;
    }

    /** An AffectedDefined static's cards (the defined cards, not a board walk). */
    private static Map<Integer, Card> definedTarget(E e) {
        final Map<Integer, Card> out = new HashMap<>();
        for (final Card c : forge.game.staticability.StaticAbilityContinuous.getAffectedCards(e.st, forge.game.card.CardCollection.EMPTY)) {
            out.put(c.getId(), c);
        }
        return out;
    }

    /** -Daz.mstaticsaudit: the characteristics after a maintained drain against Forge's stock sweep on the same board. */
    public static void auditResult(Game g, Map<Integer, String> maintained, Map<Integer, String> stock) {
        AUDITED.incrementAndGet();
        for (final Map.Entry<Integer, String> e : stock.entrySet()) {
            final String m = maintained.get(e.getKey());
            if (!e.getValue().equals(m)) {
                tally(AUDIT_WRONG_BY, e.getValue().replaceAll(" in .*", ""));
                if (AUDIT_WRONG.incrementAndGet() <= 20) {
                    System.out.println("[mstaticsaudit] DIFFERS card " + e.getKey() + " turn " + g.getPhaseHandler().getTurn()
                            + "\n    maintained: " + m + "\n    stock:      " + e.getValue() + LogTag.where(g));
                }
            }
        }
        for (final Integer id : maintained.keySet()) {
            if (!stock.containsKey(id) && AUDIT_WRONG.incrementAndGet() <= 20) {
                System.out.println("[mstaticsaudit] card " + id + " only after the maintained drain" + LogTag.where(g));
            }
        }
    }

    private static boolean same(E e, CardCollectionView f) {
        if (f.size() != e.aff.size()) {
            return false;
        }
        for (final Card c : f) {
            if (e.aff.get(c.getId()) != c) {
                return false;
            }
        }
        return true;
    }

    private static void wrong(StaticAbility st, String what, CardCollectionView f, E e) {
        final String k = st.getHostCard().getName() + " | " + st.getParam("Affected") + " | " + what;
        tally(WRONG_BY, k);
        if (WRONG.incrementAndGet() <= 20) {
            final List<String> mine = new ArrayList<>();
            if (e != null) {
                for (final Card c : e.aff.values()) {
                    mine.add(c + "@" + c.getZone());
                }
            }
            final List<String> theirs = new ArrayList<>();
            for (final Card c : f) {
                theirs.add(c + "@" + c.getZone());
            }
            System.out.println("[mstatics] WRONG " + k + " turn " + st.getHostCard().getGame().getPhaseHandler().getTurn()
                    + " | Forge " + theirs + " | maintained " + mine + LogTag.where(st.getHostCard().getGame()));
        }
    }

    /** What a change to a card can move in its host's statics (they appear, go, or are re-read whole). */
    private static final long HOST_KINDS = Deltas.STATIC_LIST | Deltas.ZONE | Deltas.PHASED | Deltas.CONTROLLER;
    /** What a host's change can move in its static's amounts, condition, timestamp or anchors. */
    private static final long HOST_READ_KINDS = Deltas.ALL_CARD & ~(Deltas.TAPPED | Deltas.SICK | Deltas.DAMAGE
            | Deltas.DEATHTOUCH | Deltas.COMBAT | Deltas.MAY_PLAY | Deltas.MAY_LOOK | Deltas.SUPPRESSED);
    /** What moves an anchored static's anchors themselves. */
    private static final long ANCHOR_KINDS = Deltas.ATTACH | Deltas.RELATION | Deltas.ZONE | Deltas.CONTROLLER | Deltas.CHOSEN;

    /**
     * One named card, changed in {@code kinds}: its own statics diffed, the statics it hosts or anchors checked, and it
     * re-tested; only what reads one of the kinds is re-tested.
     */
    private static void step(Game g, State s, int id, long kinds) {
        final Card c = g.findById(id);
        if ((kinds & (HOST_KINDS | Deltas.ALL_LISTS)) != 0) {
            if (c != null && !c.getStaticCommandList().isEmpty()) {
                s.commandCards.put(id, c);
            } else {
                s.commandCards.remove(id);
            }
        }
        // its own statics
        final List<E> hosted = s.byHost.get(id);
        final List<StaticAbility> now = c == null ? List.of() : (kinds & HOST_KINDS) != 0 ? staticsOf(c) : null;
        if (now == null) {
            DSTEP_HOST_SKIPPED.incrementAndGet();
        } else if (hosted != null) {
            for (final E e : new ArrayList<>(hosted)) {
                if (!now.contains(e.st)) {
                    remove(s, e);
                }
            }
        }
        if (now != null) {
            for (final StaticAbility st : now) {
                if (!s.active.containsKey(st)) {
                    add(g, s, st, "a static appeared");
                }
            }
        }
        // statics it hosts: a host that changed controller or zone changes every verdict
        final List<E> still = s.byHost.get(id);
        if (still != null && c != null) {
            for (final E e : new ArrayList<>(still)) {
                if ((kinds & (HOST_READ_KINDS | e.reads)) == 0) {
                    continue;   // a tap, damage, combat: nothing its amounts, condition or anchors read
                }
                final ZoneType zt = c.getZone() == null ? null : c.getZone().getZoneType();
                if (e.hostCtrl != c.getController() || e.hostZone != zt) {
                    recompute(g, s, e, "its host changed controller or zone");
                    for (final E a : e.aux) {
                        recompute(g, s, a, "its host changed controller or zone (condition count)");
                    }
                } else if (e.anchored) {
                    recompute(g, s, e, "its host changed (anchored)");
                }
                if (e.cond != null) {
                    s.dirtyConds.add(e.cond);
                }
                s.touched.add(e);   // its amounts may read its own counters, its timestamp may have moved
            }
        }
        // statics anchored on it
        final Set<E> anchoredOn = s.byAnchor.get(id);
        if (anchoredOn != null) {
            for (final E e : new ArrayList<>(anchoredOn)) {
                if ((kinds & (ANCHOR_KINDS | e.reads)) != 0) {
                    recompute(g, s, e, "an anchor changed");
                }
            }
        }
        // the card itself, by the statics that could change their verdict on it
        final Set<E> retest = new HashSet<>();
        final Set<E> holding = s.byCard.get(id);
        if (holding != null) {
            retest.addAll(holding);
        }
        retest.addAll(s.anyWord);
        if (c != null) {
            for (final forge.card.CardType.CoreType t : c.getType().getCoreTypes()) {
                final Set<E> es = s.byWord.get(t.name());
                if (es != null) {
                    retest.addAll(es);
                }
            }
            for (final String t : c.getType().getSubtypes()) {
                final Set<E> es = s.byWord.get(t);
                if (es != null) {
                    retest.addAll(es);
                }
            }
            for (final forge.card.CardType.Supertype t : c.getType().getSupertypes()) {
                final Set<E> es = s.byWord.get(t.name());
                if (es != null) {
                    retest.addAll(es);
                }
            }
        }
        WalkCensus.table("statics re-tested per changed card", retest.size());
        for (final E e : retest) {
            if (e.anchored || e.unsupported != null || !s.active.containsKey(e.st)) {
                continue;
            }
            if ((e.reads & kinds) == 0) {
                DSTEP_RETEST_SKIPPED.incrementAndGet();
                continue;   // nothing this set reads of the card moved
            }
            RETESTS.incrementAndGet();
            if (c == null) {
                final Card was = e.aff.get(id);
                if (was != null) {
                    put(s, e, was, false);
                }
            } else {
                final Card was = e.aff.get(id);
                if (was != null && was != c) {
                    put(s, e, was, false);   // the old object of this id
                }
                put(s, e, c, matches(e, c));
            }
        }
    }
}
