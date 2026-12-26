package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.replacement.ReplacementEffect;
import forge.game.replacement.ReplacementType;
import forge.game.staticability.StaticAbility;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.Collections;
import java.util.EnumSet;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;

/**
 * May ReplacementHandler skip Hand and Library for THIS event?
 *
 * <h2>The problem</h2>
 * {@code getReplacementList} sweeps {@code game.forEachCardInGame} -- Graveyard, Hand, LIBRARY,
 * Battlefield, Exile, command zones, Stack -- materialising {@code c.getReplacementEffects()} per
 * card and only THEN filtering with {@code re.zonesCheck(zone)}. Most visits are Hand/Library
 * cards (nearly all of them under search), and no replacement effect has ever been seen to match
 * from one. {@code getReplacementEffects} is a large share of search CPU.
 *
 * <h2>Why a per-EVENT gate and not a blanket skip</h2>
 * {@code TriggerReplacementBase.zonesCheck} returns true when {@code validHostZones} is null or
 * empty, so an RE with no {@code ActiveZones$} is live in EVERY zone including a library, and most
 * {@code R:} lines in the card scripts declare no ActiveZones. Across M10-M20 the only events any
 * card can answer from a hidden zone are {@code Moved}
 * and {@code Counter}.
 *
 * <b>{@code Moved} must never be gated.</b> A dual land's
 * {@code R:Event$ Moved | ValidCard$ Card.Self | Destination$ Battlefield | ReplaceWith$ ETBTapped}
 * is found while the card is still in HAND -- that is precisely how "enters tapped" works. Skipping
 * the hand there would make every Temple and Refuge enter untapped: a rules change, not a speedup.
 * The gate discovers this from the card data rather than hard-coding it.
 *
 * <h2>Soundness</h2>
 * The gate is computed over the FULL game population (both libraries, hands, battlefields and
 * SIDEBOARDS) once, and is keyed on card identity rather than zone -- so cards moving between zones
 * can never invalidate it. Three things could:
 * <ol>
 *   <li><b>An RE live from a hidden zone.</b> Its event is excluded from the gate. Exact.</li>
 *   <li><b>A static granting traits INTO a hidden zone</b> -- Falkenrath Gorger gives madness to
 *       Vampire cards in your library, Dream Devourer gives foretell to cards in hand, and madness
 *       and foretell ARE replacement effects. 21 cards pool-wide, 0 in M10-M20. The granting
 *       permanent is itself in the population at gate time (it starts in a library or hand), so
 *       detecting it during the build is correct and conservative: the gate switches off for the
 *       whole game.</li>
 *   <li><b>A card object appearing that we never scored</b> -- {@code MakeCard}/Conjure into hand
 *       or library (100 cards pool-wide, 0 in M10-M20). Card ids come from a monotonic counter, so anything created after
 *       the build has an id above every id we scored. {@link #stillValid} scans the hidden zones'
 *       ids (ints only -- never {@code getReplacementEffects}) and rebuilds on an unknown one.</li>
 * </ol>
 * Rebuilding is one full sweep; a run does hundreds of thousands, so even a rebuild per
 * determinization is negligible against what the gate saves.
 *
 * <p>State is per-Game and weakly held: search clones Games constantly, and a gate shared across
 * clones would answer about a different population. Same reasoning as {@link CloneMarks}.
 */
public final class HiddenZoneGate {

    /** -Daz.zonegateaudit: run BOTH sweeps and shout on any difference. See ReplacementHandler. */
    public static final boolean AUDIT = AzFlags.on("zonegateaudit");

    private static final class State {
        /** Events some card in this game can answer from Hand or Library. Never gated. */
        final EnumSet<ReplacementType> ungateable = EnumSet.noneOf(ReplacementType.class);
        /** A static can grant replacement effects into a hidden zone: gate off entirely. */
        boolean disabled;
        /** No card here has a static that stays live in Hand or Library, so the STATIC sweep
         *  (GameAction.checkStaticAbilities) may skip those zones too. Separate from the
         *  replacement gate: statics have no per-event dimension and the opposite zone default. */
        boolean staticsSafe = true;
        /** *** THE SAME QUESTION, PER CARD. ***
         *  `staticsSafe` above ANDs staysLiveInHiddenZone over every card in the game, so ONE
         *  card with a characteristic-defining static (rare in the pool, but present) turns the
         *  skip off for EVERY card, every sweep. On a deck carrying one, hidden-zone skipping
         *  never fired and the statics sweep became a large share of play wall. The predicate was
         *  always per-card; only the verdict was global. These are the ids it is NOT safe to skip. */
        final Set<Integer> staticsUnsafe = new java.util.HashSet<>();
        /** Every card id scored by the build. Anything above this is new and unscored. */
        int maxScoredId = Integer.MIN_VALUE;
        /** How many cards the build actually saw. ZERO means the gate knows nothing about this
         *  game and must never authorise a skip -- an empty build yields an empty `ungateable`,
         *  which reads as "every event is safe" and would silently drop replacement effects. */
        int scored;
    }

    private static final java.util.concurrent.atomic.AtomicLong BUILDS =
            new java.util.concurrent.atomic.AtomicLong();

    private static final Map<Game, State> STATE =
            Collections.synchronizedMap(new WeakHashMap<>());

    private HiddenZoneGate() {
    }

    /**
     * May the caller skip Hand and Library while sweeping for {@code event}?
     * Answering "false" is always safe; it just costs what the sweep costs today.
     */
    public static boolean canSkip(Game game, ReplacementType event) {
        if (game == null || event == null) {
            return false;
        }
        State s = STATE.get(game);
        if (s == null || !stillValid(game, s)) {
            s = build(game);
            STATE.put(game, s);
        }
        // scored == 0: refuse. A build that saw no cards produces an EMPTY ungateable set, which
        // would otherwise read as "every event is skippable" on a game we know nothing about.
        final boolean yes = s.scored > 0 && !s.disabled && !s.ungateable.contains(event);
        // POSITIVE CONTROL. "0 violations" is only evidence if the gate demonstrably authorised
        // skips; an audit that never fired reports the same zero as an audit that passed.
        final long n = (yes ? SKIP_YES : SKIP_NO).incrementAndGet();
        if (!yes && s.scored == 0) {
            SKIP_NO_UNPOPULATED.incrementAndGet();
        }
        // Periodic, not shutdown-only: a bridge JVM is usually killed rather than stopped, and a
        // shutdown hook alone would leave nothing behind.
        if (yes && n % 250000 == 0) {
            rollup("rollup");
        }
        return yes;
    }

    private static final java.util.concurrent.atomic.AtomicLong SKIP_YES =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SKIP_NO =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SKIP_NO_UNPOPULATED =
            new java.util.concurrent.atomic.AtomicLong();

    /** Rolled up periodically so a killed JVM still leaves the evidence behind. */
    public static void rollup(String why) {
        System.out.println("[zonegate/" + why + "] authorised=" + SKIP_YES.get()
                + " refused=" + SKIP_NO.get()
                + " (of which unpopulated-game=" + SKIP_NO_UNPOPULATED.get() + ")"
                + " | statics authorised=" + STATIC_YES.get()
                + " refused=" + STATIC_NO.get()
                + " | builds=" + BUILDS.get() + " inherited=" + INHERITED.get()
                + " VIOLATIONS=" + VIOLATIONS.get()
                + " distinct=" + SEEN_VIOLATIONS.size());
        System.out.flush();
    }

    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> rollup("shutdown")));
    }

    /** Cheap: ids only. Never touches getReplacementEffects. */
    private static boolean stillValid(Game game, State s) {
        for (final Player p : game.getPlayers()) {
            if (hasUnscored(p.getZone(ZoneType.Hand), s) || hasUnscored(p.getZone(ZoneType.Library), s)) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasUnscored(Zone zone, State s) {
        if (zone == null) {
            return false;
        }
        if (zone.azMaxId <= s.maxScoredId) {   // its highest id ever is scored: no unscored card, read without walking it
            return false;
        }
        for (final Card c : LazyLibrary.idsAndNames(zone)) {   // ids only: an unbuilt library stays unbuilt
            if (c.getId() > s.maxScoredId) {
                return true;
            }
        }
        return false;
    }

    /**
     * A copy starts with its source's state when that state is still valid: the copy holds the same cards with the
     * same ids and traits, so building it again would score the same answer -- after walking every card of the copy,
     * libraries included. stillValid() then guards the copy exactly as it guards any game.
     */
    public static void inherit(Game from, Game to) {
        if (from == null || to == null) {
            return;
        }
        final State s = STATE.get(from);
        if (s != null && s.scored > 0 && stillValid(from, s)) {
            STATE.put(to, s);
            INHERITED.incrementAndGet();
        }
    }

    private static final java.util.concurrent.atomic.AtomicLong INHERITED = new java.util.concurrent.atomic.AtomicLong();

    private static State build(Game game) {
        final State s = new State();
        final forge.util.Visitor<Card> score = new forge.util.Visitor<Card>() {
            @Override
            public boolean visit(Card c) {
                return scoreCard(s, c);
            }
        };
        // *** AN UNBUILT LIBRARY SLOT IS SCORED FROM ITS SOURCE CARD, NOT BUILT. *** The slot's source (the card of the
        // game it was copied from) carries the same id, script and replacement effects its copy would; building every
        // slot of a copy's library just to read them was a measurable share of the loop finder's searches. A live
        // game's libraries are never unbuilt, so a live build is unchanged.
        // Only on the loop finder's threads (LegalMoves.TOP_ONLY) until the pilot's copies are checked by corpus
        // diff: everywhere else the sweep is the original one, which builds every slot it walks.
        final boolean lazy = LegalMoves.TOP_ONLY.get();
        game.azForEachCardInGame(score, true, lazy);   // WITH sideboards: a sideboard card can be brought in
        for (final Player p : lazy ? game.getPlayers() : java.util.List.<Player>of()) {
            final forge.game.zone.Zone lib = p.getZone(ZoneType.Library);
            if (lib.azPending()) {
                for (final Card c : lib.azIdsAndNames()) {
                    if (c.getGame() != game) {           // unbuilt: the built ones were scored above
                        scoreCard(s, c);
                    }
                }
            }
        }
        return finishBuild(game, s);
    }

    private static boolean scoreCard(State s, Card c) {
            s.scored++;
            if (c.getId() > s.maxScoredId) {
                s.maxScoredId = c.getId();
            }
            for (final ReplacementEffect re : c.getReplacementEffects()) {
                final Set<ZoneType> zones = re.getActiveZone();
                // null/empty == "active in every zone" (TriggerReplacementBase.zonesCheck)
                if (zones == null || zones.isEmpty()
                        || zones.contains(ZoneType.Hand) || zones.contains(ZoneType.Library)) {
                    final ReplacementType mode = re.getMode();
                    if (mode != null) {
                        s.ungateable.add(mode);
                    }
                }
            }
            if (!s.disabled && grantsIntoHiddenZone(c)) {
                s.disabled = true;
            }
            if (staysLiveInHiddenZone(c)) {
                s.staticsSafe = false;
                s.staticsUnsafe.add(c.getId());
            }
            return true;
    }

    private static State finishBuild(Game game, State s) {
        BUILDS.incrementAndGet();
        return s;
    }

    private static final java.util.concurrent.atomic.AtomicLong VIOLATIONS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final Set<String> SEEN_VIOLATIONS =
            Collections.synchronizedSet(new java.util.HashSet<>());

    /**
     * A replacement effect matched from Hand or Library for an event the gate declared skippable.
     * Under -Daz.zonegateaudit the gate is not applied, so this is a pure report; with the gate
     * live it means an effect WAS being dropped. Either way it is a defect in the gate, not noise.
     *
     * <p>Deduped by (event, card, effect) so one recurring case cannot bury the others, but the
     * total is always printed -- a count of 1 for a case that fires every sweep would read as rare.
     */
    public static void reportViolation(ReplacementType event, Card host, ReplacementEffect re) {
        final long n = VIOLATIONS.incrementAndGet();
        final String key = event + "|" + (host == null ? "?" : host.getName()) + "|" + re;
        if (SEEN_VIOLATIONS.add(key)) {
            System.out.println("[zonegate] *** VIOLATION *** event=" + event
                    + " host=" + (host == null ? "?" : host.getName())
                    + " re=" + re + " (distinct=" + SEEN_VIOLATIONS.size()
                    + ", total=" + n + ")");
            System.out.flush();
        } else if (n % 10000 == 0) {
            System.out.println("[zonegate] violations total=" + n
                    + " distinct=" + SEEN_VIOLATIONS.size());
            System.out.flush();
        }
    }

    /** For an end-of-run summary: 0 here is the result the gate needs before it can be trusted. */
    public static long violationCount() {
        return VIOLATIONS.get();
    }



    public static boolean canSkipStaticsFor(Game game, Card c) {
        if (game == null || c == null) {
            return false;
        }
        State s = STATE.get(game);
        if (s == null || !stillValid(game, s)) {
            s = build(game);
            STATE.put(game, s);
        }
        // scored == 0 means the build saw NOTHING and knows nothing about this game -- it must
        // never authorise a skip. Same vacuous-scan rule as decidePinnable and anyStaticMode.
        if (s.scored == 0) {
            (false ? STATIC_YES : STATIC_NO).incrementAndGet();
            return false;
        }
        // A card the build never scored is unknown, not safe. stillValid rebuilds when an unscored
        // card appears in a HIDDEN zone, which is the only zone this authorises skipping, but a
        // card is checked here and not there -- so refuse explicitly rather than rely on that.
        final boolean yes = c.getId() <= s.maxScoredId && !s.staticsUnsafe.contains(c.getId());
        (yes ? STATIC_YES : STATIC_NO).incrementAndGet();
        return yes;
    }

    private static final java.util.concurrent.atomic.AtomicLong STATIC_YES =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong STATIC_NO =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * Would any static on this card still apply while the card sits in a Hand or Library?
     *
     * <ol>
     *   <li><b>Characteristic-defining abilities.</b> {@code zonesCheck} skips the zone test
     *       entirely for a CDA, so "CARDNAME's power is equal to..." is live in a library and must
     *       be collected there. Rare in the pool, but the reason this gate is a coin flip per game
     *       rather than always on.</li>
     *   <li><b>An explicit {@code EffectZone$} naming Hand or Library.</b> Almost no static in
     *       the whole pool does this.</li>
     * </ol>
     */
    private static boolean staysLiveInHiddenZone(Card c) {
        if (anyStaticLiveInHiddenZone(c.getStaticAbilities())
                || anyStaticLiveInHiddenZone(c.getHiddenStaticAbilities())) {
            return true;
        }
        return false;
    }

    private static boolean anyStaticLiveInHiddenZone(Iterable<StaticAbility> statics) {
        for (final StaticAbility st : statics) {
            if (st.isCharacteristicDefining()) {
                return true;
            }
            final Set<ZoneType> zones = st.getActiveZone();
            if (zones != null && (zones.contains(ZoneType.Hand) || zones.contains(ZoneType.Library))) {
                return true;
            }
        }
        return false;
    }

    /** A static was collected from a Hand/Library card the gate said could be skipped. */
    public static void reportStaticViolation(Card host, StaticAbility st) {
        reportStaticViolation(host, st, null, null, true);
    }

    /**
     * A static was collected from a Hand/Library card the gate said could be skipped.
     *
     * <p>The extra fields exist because "1 violation" is not actionable: the two candidate causes
     * need different fixes. Either the scan went STALE (the card gained the static after being
     * scored -- stillValid only rebuilds when a new card ID appears in a hidden zone, and cloning
     * reuses the id), or preList SUBSTITUTED a different card object, so the zone was tested on
     * one card and the statics read off another. Print which.
     */
    public static void reportStaticViolation(Card host, StaticAbility st, Card original,
            Object zone, boolean preListEmpty) {
        final long n = VIOLATIONS.incrementAndGet();
        final String key = "STATIC|" + (host == null ? "?" : host.getName()) + "|" + st;
        if (SEEN_VIOLATIONS.add(key)) {
            System.out.println("[zonegate] *** STATIC VIOLATION *** host="
                    + (host == null ? "?" : host.getName()) + " static=" + st
                    + " | zone=" + zone
                    + " | substituted=" + (original != null && original != host)
                    + " | preListEmpty=" + preListEmpty
                    + " | cloned=" + (host != null && host.isCloned())
                    + " | token=" + (host != null && host.isToken())
                    + " | CDA=" + st.isCharacteristicDefining()
                    + " | activeZone=" + st.getActiveZone()
                    + " (distinct=" + SEEN_VIOLATIONS.size() + ", total=" + n + ")");
            System.out.flush();
        }
    }

    /**
     * Does this card carry a static that ADDS a trait to cards in a hidden zone? Such a card could
     * give a library card a replacement effect it does not have in its own script (madness,
     * foretell), which is the one way the population-based gate could go stale mid-game.
     */
    private static boolean grantsIntoHiddenZone(Card c) {
        for (final StaticAbility st : c.getStaticAbilities()) {
            if (!st.hasParam("AffectedZone")) {
                continue;
            }
            final String zones = st.getParam("AffectedZone");
            if (zones == null || (!zones.contains("Hand") && !zones.contains("Library"))) {
                continue;
            }
            if (st.hasParam("AddKeyword") || st.hasParam("AddAbility") || st.hasParam("AddType")
                    || st.hasParam("AddReplacementEffect") || st.hasParam("AddTrigger")) {
                return true;
            }
        }
        return false;
    }

    /** Drop every entry. LeakProbe bisection, and generation-end teardown in serve mode. */
    public static void azClear() {
        STATE.clear();
    }
}
