package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardCollectionView;
import forge.game.staticability.StaticAbility;
import forge.game.zone.ZoneType;
import forge.util.collect.FCollectionView;

/**
 * Memoise board-invariant lookups for the duration of one legality enumeration.
 *
 * <h2>Why</h2>
 * {@code StaticAbilityAlternativeCost.alternativeCosts} and
 * {@code StaticAbilityCastWithFlash.anyWithFlash} each do, PER CANDIDATE SPELL:
 * <pre>
 *   list.addAll(game.getCardsIn(ZoneType.STATIC_ABILITIES_SOURCE_ZONES));   // fresh collection
 *   for (Card ca : list) for (StaticAbility st : ca.getStaticAbilities())   // fresh FCollection
 * </pre>
 * against a board that cannot change while we are asking "could this be played". JFR put a real
 * share of game CPU here, mostly the {@code getCardsIn} allocation and the {@code getStaticAbilities}
 * rebuild.
 *
 * <p>This is the same shape, and the same soundness argument, as the per-enumeration mana-source
 * cache already in {@code ComputerUtilMana} — and it is scoped by the same
 * {@code ExternalController} try/finally. Only the two lookups are cached; no filtering or ordering
 * logic moves, so the callers compute exactly what they computed before.
 *
 * <h2>Soundness</h2>
 * The scope is open ONLY between {@code open()} and {@code close()}, which bracket legality
 * enumeration and nothing else — the one window where the board provably does not change. It is
 * per THREAD, because search runs many sandbox workers against different cloned Games and a shared
 * cache would hand one game's board to another; it additionally checks Game identity and declines
 * rather than answering about the wrong game. Values are handed out read-only: callers copy into
 * their own {@code CardCollection} before mutating.
 *
 * <p>{@code -Daz.enumscopeaudit} recomputes each value fresh and compares against the cached one,
 * so "the board really did not change" is checked rather than asserted.
 */
public final class EnumScope {

    public static final boolean AUDIT = AzFlags.on("enumscopeaudit");

    private static final class Scope {
        Game game;
        CardCollectionView staticSources;
        final java.util.IdentityHashMap<Card, FCollectionView<StaticAbility>> statics =
                new java.util.IdentityHashMap<>();
        /** Generic per-scope memo, see {@link EnumScope#memo}. */
        final java.util.HashMap<MemoKey, Object> memo = new java.util.HashMap<>();
        /** Modes present across every static source, built once per scope. See anyStaticMode. */
        java.util.EnumSet<forge.game.staticability.StaticAbilityMode> modes;
        int hits;
        int misses;
    }

    /**
     * FORGE'S OWN AI decision uses this memo too. A scope is opened around Forge's decision (ExternalController), and
     * AiController runs spell evaluation on a fresh "Game AI Eval" thread per decision, so the scope is an
     * InheritableThreadLocal: it carries the scope to that child thread, but as a FRESH scope of its own (childValue),
     * so no cache object is ever touched by two threads -- the eval thread lives for exactly one decision.
     */
    private static final ThreadLocal<Scope> SCOPE = new InheritableThreadLocal<>() {
        @Override
        protected Scope childValue(Scope parent) {
            if (parent == null) {
                return null;
            }
            final Scope s = new Scope();
            s.game = parent.game;
            return s;
        }
    };

    private static final java.util.concurrent.atomic.AtomicLong HITS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong MISSES =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong STALE =
            new java.util.concurrent.atomic.AtomicLong();

    private EnumScope() {
    }

    /** (tag, k1, k2) by IDENTITY: two Card objects that are equal() but distinct (an LKI copy vs
     *  the live card, a simulator's copy) must never share an entry. */
    private static final class MemoKey {
        final String tag;
        final Object k1;
        final Object k2;

        MemoKey(String tag, Object k1, Object k2) {
            this.tag = tag;
            this.k1 = k1;
            this.k2 = k2;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof MemoKey && ((MemoKey) o).tag.equals(tag)
                    && ((MemoKey) o).k1 == k1 && ((MemoKey) o).k2 == k2;
        }

        @Override
        public int hashCode() {
            return (tag.hashCode() * 31 + System.identityHashCode(k1)) * 31
                    + System.identityHashCode(k2);
        }
    }

    /** True while an EXPLICIT scope is open on this thread (including one inherited by Forge's eval thread). */
    public static boolean active() {
        return SCOPE.get() != null;
    }

    /**
     * a scope for every TRACKED game, explicit window or not, valid while the game's state key is
     * unchanged.
     *
     * <h2>Why</h2>
     * An explicit scope is open only around a legality enumeration, a race-feature encode or a solver declaration, so
     * every memo built on it (PairMemo, the static caches below) stepped aside everywhere else:
     * combat roll-forward copies, Forge's AI on those copies, the solver's block planning, ordinary encodes. What the
     * window guaranteed -- the board does not change -- is a property of the STATE, not of the window, so the ambient
     * scope keys on the state instead and lives on the Game (never in a static map).
     *
     * <h2>The key</h2>
     * (MutationEpoch, which moves on every game event; Game.azSweepGen, which moves when a continuous-effect sweep
     * rewrites cards without an event; Game.azSilentGen, which moves on the mutations that fire no event: every
     * IncStatics hook -- types, keywords, colours, P/T, counters, control, attachment, damage, phasing, face, zone --,
     * Card.setTapped and every Combat assignment). Any move replaces the scope, so nothing is ever answered across a
     * change. A scope belongs to the thread that built it; another thread asking about the same game gets its own.
     * Untracked games (no maintained epoch) get none. An explicit scope for the same game takes precedence, as before.
     * Every memo keeps its own audit (-Daz.enumscopeaudit, -Daz.blockmemoaudit, PairMemo's), which is how the key is
     * proven complete.
     */
    public static final java.util.concurrent.atomic.AtomicLong AMBIENT_BUILT = new java.util.concurrent.atomic.AtomicLong();

    private static final class Ambient {
        final Scope scope;
        final long epoch;
        final long sweep;
        final long silent;
        final Thread thread;

        Ambient(Scope scope, long epoch, long sweep, long silent, Thread thread) {
            this.scope = scope;
            this.epoch = epoch;
            this.sweep = sweep;
            this.silent = silent;
            this.thread = thread;
        }
    }

    /** The scope that answers for {@code g} on this thread: the explicit one if it is g's, else g's ambient one. */
    private static Scope scopeFor(Game g) {
        final Scope s = SCOPE.get();
        if (s != null && s.game == g) {
            return s;
        }
        if (g == null || !MutationEpoch.isTracked(g)) {
            return null;
        }
        final long ep = MutationEpoch.current(g);
        final Thread t = Thread.currentThread();
        final Object o = g.azAmbientScope;
        if (o instanceof Ambient) {
            final Ambient a = (Ambient) o;
            if (a.epoch == ep && a.sweep == g.azSweepGen && a.silent == g.azSilentGen && a.thread == t) {
                return a.scope;
            }
            HITS.addAndGet(a.scope.hits);
            MISSES.addAndGet(a.scope.misses);
        }
        final Scope ns = new Scope();
        ns.game = g;
        g.azAmbientScope = new Ambient(ns, ep, g.azSweepGen, g.azSilentGen, t);
        AMBIENT_BUILT.incrementAndGet();
        return ns;
    }

    /** A card of {@code g} changed without a game event: every ambient answer about g is stale. */
    public static void silentChange(Game g) {
        if (g != null) {
            g.azSilentGen++;
        }
    }

    /**
     * Memoise a board-invariant value for the rest of this scope; null when no scope is open, so a
     * caller outside a scope falls through to its own uncached path.
     *
     * <p>The value must depend only on the board and the keys -- which is exactly what the scope
     * guarantees does not change. A caller whose value might ALSO depend on call context (Forge's
     * recursion guards, say) must audit itself against its uncached path under
     * -Daz.enumscopeaudit and report through {@link #staleFound}.
     */
    @SuppressWarnings("unchecked")
    public static <V> V memo(Game g, String tag, Object k1, Object k2, java.util.function.Supplier<V> compute) {
        final Scope s = scopeFor(g);
        if (s == null) {
            return null;
        }
        final MemoKey k = new MemoKey(tag, k1, k2);
        final Object v = s.memo.get(k);
        if (v != null) {
            s.hits++;
            return (V) v;
        }
        final V built = compute.get();
        s.memo.put(k, built);
        s.misses++;
        return built;
    }

    /** A memoised value disagreed with its uncached recomputation. */
    public static void staleFound(String what) {
        reportStale(what);
    }

    /** Whether the open scope is this game's. A scope declines every other game, and a caller whose key leans on the
     *  scope's cached environments must then not answer at all: a declined environment reads as a constant. */
    public static boolean covers(Game g) {
        return scopeFor(g) != null;
    }

    public static void open(Game game) {
        final Scope s = new Scope();
        s.game = game;
        SCOPE.set(s);
    }

    /** Always from a finally: a scope left open outlives the unchanged-board guarantee. */
    public static void close() {
        final Scope s = SCOPE.get();
        if (s != null) {
            HITS.addAndGet(s.hits);
            MISSES.addAndGet(s.misses);
            // Rolled up periodically, not only from the shutdown hook: bridge JVMs are force-killed,
            // so a shutdown-only reporter leaves nothing behind and "0 STALE" would have no positive
            // control behind it. (Third time this bit me today; fixing it at the source.)
            // n==1 as well as periodic: enumerations are far rarer than replacement sweeps (a
            // 10-decision bench does thousands, not hundreds of thousands), so a high-only
            // threshold prints nothing and leaves the audit with no positive control.
            final long n = SCOPES.incrementAndGet();
            if (n == 1 || n % 500 == 0) {
                rollup("rollup");
                if (PRECHECK_AUDIT) {
                    System.out.println("[enumscope] " + precheckAuditReport());
                    System.out.println("[enumscope] " + gateAuditReport());
                }
            }
        }
        SCOPE.remove();
    }

    private static final java.util.concurrent.atomic.AtomicLong SCOPES =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * The static-source cards every caller of {@link #staticSources} walks only to read each one's statics: the cards
     * that carry a static (Game.azStaticSourceCarriers), since one with none contributes nothing.
     */
    private static CardCollectionView sourceCards(Game game) {
        return new forge.game.card.CardCollection(game.azStaticSourceCarriers());
    }

    public static CardCollectionView staticSources(Game game) {
        final Scope s = scopeFor(game);
        if (s == null) {
            return sourceCards(game);
        }
        if (s.staticSources == null) {
            s.staticSources = sourceCards(game);
            s.misses++;
        } else {
            s.hits++;
            if (AUDIT) {
                final CardCollectionView fresh = sourceCards(game);
                if (fresh.size() != s.staticSources.size()) {
                    reportStale("staticSources size " + s.staticSources.size() + " -> " + fresh.size());
                }
            }
        }
        return s.staticSources;
    }

    /**
     * *** THE PRECHECK: CAN ANY CARD IN THIS GAME'S DECKS EVER PRODUCE THIS STATIC MODE? ***
     *
     * <p>Forge answers every rules question ("can this block?", "is any turn/phase reversed?",
     * "is devotion modified?") by walking every static source x its static abilities and testing a
     * mode -- dozens of such entry points, each a full scan, and in a welcome-deck game almost all
     * find nothing: getStaticAbilities is called hundreds of thousands of times per game.
     *
     * <p>Making getStaticAbilities itself return early was measured and bought NOTHING (it fired on
     * most calls, throughput unchanged) -- the individual call is already cheap. What costs is
     * making the call at all. So this skips the scan entirely, and does it at DECK/FORMAT scope:
     * the answer is computed once per game and never recomputed, because a mode no card in either
     * deck can produce cannot appear however the board changes.
     *
     * <p>*** OVER-INCLUSIVE ON PURPOSE. ***
     * A card can GRANT a static to another card ({@code Mode$ Continuous | AddStaticAbility$
     * CantBlockBy}), so the granter's own mode is Continuous while the mode that shows up in play
     * is CantBlockBy. Collecting only intrinsic modes would miss it and skip a check that was
     * needed. So every static ability's parameter values and SVar values are scanned for mode
     * NAMES as well. The error direction is deliberate: a mode wrongly INCLUDED costs a scan we
     * did not need, a mode wrongly excluded is a silent rules bug.
     *
     * <p>{@code -Daz.enumscopeaudit} verifies the claim at runtime -- every mode actually seen on a
     * card in play is checked against the precomputed set, and a violation is reported loudly.
     * Without that this is an assertion about 33k cards' scripts, which is not something to trust
     * on reasoning alone.
     */
    private static final class Caps {
        final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> modes;
        final java.util.EnumSet<forge.game.replacement.ReplacementType> reps;

        Caps(java.util.EnumSet<forge.game.staticability.StaticAbilityMode> m,
             java.util.EnumSet<forge.game.replacement.ReplacementType> r) {
            this.modes = m;
            this.reps = r;
        }
    }

    /**
     * *** CAPABILITIES BELONG TO THE DECKS, NOT TO A Game OBJECT. ***
     * Keying the cache on Game identity cannot work: there are over a hundred distinct Game
     * objects per game, all from the bridge's own snapshot machinery (Game.stashGameState ->
     * GameSnapshot.makeCopy). Every copy missed and rebuilt the whole set. Misses were all
     * "otherGame" -- never eviction, never GC -- which is what identified this.
     *
     * <p>A copy has the SAME DECKS, so it has the same capabilities. GameSession calls this once
     * when it creates the real game; copies never call it and simply read the result.
     *
     * <p>The set is UNIONED, never replaced, so a bridge hosting successive (or concurrent)
     * matchups accumulates rather than swapping. That is the safe direction: an extra mode costs a
     * scan we did not need, a missing one is a silent rules bug. Until a deck has been registered
     * the prechecks return "cannot rule it out" and behave exactly as before.
     */
    private static volatile java.util.EnumSet<forge.game.staticability.StaticAbilityMode> DECK_MODES;
    private static volatile java.util.EnumSet<forge.game.replacement.ReplacementType> DECK_REPS;

    /** True only once a capability scan has actually examined cards. */
    private static volatile boolean MODES_DECIDED = false;

    /**
     * *** CAN ANY CARD IN THIS FORMAT PRODUCE A CONTINUOUS STATIC ABILITY AT ALL? ***
     *
     * <p>When the scan found NO static-ability mode anywhere in either deck, no
     * {@code stAb.checkMode(Continuous)} can ever be true, so the collection walk inside
     * {@code GameAction.checkStaticAbilities} is guaranteed to collect an empty list -- while
     * still visiting every card in the game, over a thousand times per game, a measurable share of play wall.
     *
     * <p>This is a PER-FORMAT precondition, not a runtime change signal, and that distinction is
     * the whole safety argument. A change signal has to catch every mutation and fails silently
     * when it misses one. This asks a question about the card scripts, is computed once, and is
     * conservative: any occurrence of any mode anywhere -- on any trait, in any param, in any SVar
     * -- disables it for the whole run.
     *
     * <p>THE HOLE IT DOES NOT CLOSE: {@code scanCaps} walks {@code game.getCardsInGame()} at match
     * creation, so a token or copy minted later carrying a static ability was never seen. That is
     * why {@code -Daz.staticgateaudit} exists and why it must run clean before this is trusted.
     */
    public static boolean noStaticModesInPool() {
        final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> m = DECK_MODES;
        // *** MODES_DECIDED, AND THIS IS WHY THE GATE FAILED ITS AUDIT. ***
        // An EMPTY set is the answer a scan of ZERO CARDS produces, and registerDeckCapabilities
        // runs at match.createGame(), before cards are dealt. So "no mode was found" and "nothing
        // was looked at" were the same value here, and this read the second as the first: the gate
        // fired on every game and skipped every sweep. That is where the audit's violations came
        // from -- not from tokens or copies, but from a scan that had examined nothing.
        //
        // anyStaticMode got this guard when the bug was found; this function, one screen away and
        // asking a strictly stronger question off the same field, did not. Same fix.
        return MODES_DECIDED && m != null && m.isEmpty();
    }

    /** -Daz.sweepstats: what the Continuous sweep actually walks, and what a gate could skip. */
    public static final boolean SWEEP_STATS = AzFlags.on("sweepstats");
    private static final java.util.concurrent.atomic.AtomicLong SW_CARDS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SW_HIDDEN =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SW_WITH_STATIC =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SW_WITH_CONT =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SW_POOLGATE_WOULD_FIRE =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong SW_SWEEPS =
            new java.util.concurrent.atomic.AtomicLong();

    public static void sweepCard(boolean hidden, boolean anyStatic, boolean anyContinuous) {
        SW_CARDS.incrementAndGet();
        if (hidden) {
            SW_HIDDEN.incrementAndGet();
        }
        if (anyStatic) {
            SW_WITH_STATIC.incrementAndGet();
        }
        if (anyContinuous) {
            SW_WITH_CONT.incrementAndGet();
        }
    }

    public static void sweepBegin() {
        SW_SWEEPS.incrementAndGet();
        if (noStaticModesInPool()) {
            SW_POOLGATE_WOULD_FIRE.incrementAndGet();
        }
    }

    public static String sweepStats() {
        final long c = SW_CARDS.get();
        if (c == 0) {
            return "sweep stats: (not instrumented -- needs -Daz.sweepstats)";
        }
        return String.format("sweep stats: %,d sweeps, %,d card-visits (%.1f/sweep) | hidden %,d "
                        + "(%.1f%%) | has ANY static %,d (%.2f%%) | has CONTINUOUS %,d (%.2f%%) | "
                        + "pool gate would fire on %,d of %,d sweeps (%.2f%%)",
                SW_SWEEPS.get(), c, (double) c / Math.max(1, SW_SWEEPS.get()),
                SW_HIDDEN.get(), 100.0 * SW_HIDDEN.get() / c,
                SW_WITH_STATIC.get(), 100.0 * SW_WITH_STATIC.get() / c,
                SW_WITH_CONT.get(), 100.0 * SW_WITH_CONT.get() / c,
                SW_POOLGATE_WOULD_FIRE.get(), SW_SWEEPS.get(),
                100.0 * SW_POOLGATE_WOULD_FIRE.get() / Math.max(1, SW_SWEEPS.get()));
    }

    /** -Daz.staticgateaudit: take the gate AND do the real work, shouting on any disagreement. */
    public static final boolean STATIC_GATE_AUDIT =
            AzFlags.on("staticgateaudit");

    private static final java.util.concurrent.atomic.AtomicLong STATIC_GATE_VIOLATIONS =
            new java.util.concurrent.atomic.AtomicLong();

    public static void reportStaticGateViolation(Object card, Object stAb) {
        final long n = STATIC_GATE_VIOLATIONS.incrementAndGet();
        if (n <= 20) {
            System.out.println("[enumscope] *** STATIC GATE VIOLATION *** the pool scan said no "
                    + "card could have a continuous static, but " + card + " has " + stAb);
        }
    }

    public static long staticGateViolations() {
        return STATIC_GATE_VIOLATIONS.get();
    }

    /**
     * Re-run the deck scan the first time a real decision happens, when cards provably exist.
     *
     * <p>Idempotent and cheap: one map probe once the game is scanned. Called from the decision
     * entry point rather than from setup, because that is the earliest place with both a Game and
     * a populated battlefield/library.
     */
    /** Games whose decks have been scanned. Weak: a finished Game must not be retained. */
    private static final java.util.Map<Game, Boolean> SCANNED_GAMES =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());

    public static void ensureScanned(Game game) {
        if (game == null) {
            return;
        }
        // *** PER GAME, NOT PER JVM. ***
        // The gate here used to be the global `PIN_DECIDED && MODES_DECIDED`, which game 1 sets --
        // so games 2..N never rescanned. registerDeckCapabilities IS called per game from
        // GameSession at match.createGame(), but that runs BEFORE cards are dealt, sees 0 cards and
        // defers (one "scan saw 0 cards -- DEFERRED" line per game in the log, against a single
        // "deck capabilities registered"). Between them, DECK_MODES froze at whatever game 1 held.
        //
        // Harmless while every game uses the same deck pair, and unsound the moment they do not:
        // DECK_MODES is UNIONed and never replaced, so a deck change can only ADD modes -- the safe
        // direction, since over-inclusion means fewer skips. But a deck that is never SCANNED
        // contributes nothing, and anyStaticMode then answers "absent" for a mode that is present
        // and skips a sweep that mattered. That is the direction that changes play, and an R-NaD
        // corpus over varied decks is exactly where it would bite.
        if (SCANNED_GAMES.putIfAbsent(game, Boolean.TRUE) != null) {
            return;
        }
        registerDeckCapabilities(game);
    }

    /**
     * *** THE PRECHECK'S SCAN IS INCREMENTAL, NOT A ONE-SHOT CLAIM ABOUT THE DECKS. ***
     *
     * <p>`scanCaps` walks the registered decks once, which cannot see a static mode arriving on a
     * TOKEN, a COPY, or an effect card minted during play. That gap is not hypothetical: a
     * capability gate built on the same scan failed its audit, and the mode precheck itself diverged
     * from stock on a corpus diff.
     *
     * <p>So every card is noted as it lands in a zone, and its modes are UNIONED in before it can
     * act. The set only ever grows, which is the safe direction: a mode wrongly present costs a
     * scan, a mode wrongly absent skips one that mattered. This turns "no card in the decks can
     * produce X" -- an inference -- into "no card that has ever existed in this game produced X",
     * which is an observation.
     *
     * <p>Cheap: one IdentityHashMap probe per zone change, and the mode union runs once per card
     * ever seen, not per query.
     */
    private static final java.util.Map<Game, java.util.Set<Integer>> SEEN_CARDS =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
    private static final java.util.concurrent.atomic.AtomicLong LATE_MODES =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** -Daz.modeprecheckaudit: DOES THE PRECHECK EVER CLAIM A MODE IS ABSENT WHEN IT IS NOT? ***
     *
     * <p>That is the one question standing between the precheck and being default-on: it gains
     * throughput and cuts allocation, corpus-identical on one deck pair, and was disabled because
     * `scanCaps` walks the registered DECKS and cannot see a static mode arriving on a TOKEN, a COPY,
     * or an effect card minted at runtime. A related gate built on the same scan --
     * `noStaticModesInPool`, still hard-disabled in GameAction -- failed its audit.
     *
     * <p>The audit runs with the precheck OFF, so it changes nothing: every card is noted as it
     * lands, and any mode NOT already in DECK_MODES is a mode the precheck would have answered
     * "absent" for while it was in fact live. Zero violations over a varied-deck corpus is the
     * evidence the gate needs; anything above zero names the card that breaks it.
     */
    public static final boolean PRECHECK_AUDIT = AzFlags.on("modeprecheckaudit");
    private static final java.util.Map<String, String> LATE_MODE_BLAME =
            java.util.Collections.synchronizedMap(new java.util.LinkedHashMap<>());

    public static void noteCard(Card c) {
        if (c == null || !MODES_DECIDED) {
            return;
        }

        final Game g = c.getGame();
        if (g == null) {
            return;
        }
        final java.util.Set<Integer> seen =
                SEEN_CARDS.computeIfAbsent(g, k -> java.util.Collections.synchronizedSet(
                        new java.util.HashSet<>()));
        if (!seen.add(c.getId())) {
            return;
        }
        java.util.EnumSet<forge.game.staticability.StaticAbilityMode> add = null;
        for (final forge.card.CardStateName sn : c.getStates()) {
            final forge.game.card.CardState st = c.getState(sn);
            if (st == null) {
                continue;
            }
            for (final StaticAbility sa : st.getStaticAbilities()) {
                if (add == null) {
                    add = java.util.EnumSet.noneOf(forge.game.staticability.StaticAbilityMode.class);
                }
                add.addAll(sa.getMode());
                scanForModes(sa.getMapParams().values(),
                        forge.game.staticability.StaticAbilityMode.values(), add);
                scanForModes(sa.getSVars().values(),
                        forge.game.staticability.StaticAbilityMode.values(), add);
            }
        }
        if (add == null || add.isEmpty()) {
            return;
        }
        synchronized (EnumScope.class) {
            final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> m =
                    java.util.EnumSet.copyOf(DECK_MODES);
            final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> late =
                    java.util.EnumSet.copyOf(add);
            late.removeAll(DECK_MODES);
            if (m.addAll(add)) {
                DECK_MODES = m;
                final long n = LATE_MODES.incrementAndGet();
                for (final forge.game.staticability.StaticAbilityMode md : late) {
                    LATE_MODE_BLAME.putIfAbsent(md.name(), c.getName());
                }
                if (n <= 10) {
                    System.out.println("[enumscope] LATE MODE from " + c.getName() + ": " + late
                            + " -- the one-shot deck scan would have missed this");
                }
            }
        }
    }

    /** The audit verdict. Zero late modes over a varied-deck corpus is what the precheck needs. */
    public static String precheckAuditReport() {
        final long n = LATE_MODES.get();
        if (n == 0) {
            return "precheck audit: 0 late modes -- every mode reaching play was in the deck scan";
        }
        return "precheck audit: " + n + " LATE MODE arrivals, " + LATE_MODE_BLAME.size()
                + " distinct mode(s) the deck scan missed: " + LATE_MODE_BLAME
                + " -- anyStaticMode would have answered ABSENT for these while they were live";
    }

    public static long lateModeDiscoveries() {
        return LATE_MODES.get();
    }

    public static synchronized void registerDeckCapabilities(Game game) {
        if (game == null) {
            return;
        }
        int azSeenCards = 0;
        for (final Card ignored : game.getCardsInGame()) {
            azSeenCards++;
        }
        if (azSeenCards == 0) {
            // A scan of nothing records nothing. ensureScanned re-runs this from the first decision
            // window, when a board exists.
            System.out.println("[enumscope] capability scan saw 0 cards -- DEFERRED "
                    + "(anyStaticMode answers 'possible' until a real scan)");
            return;
        }
        final Caps caps = scanCaps(game);
        final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> m =
                DECK_MODES == null ? java.util.EnumSet.noneOf(forge.game.staticability.StaticAbilityMode.class)
                                   : java.util.EnumSet.copyOf(DECK_MODES);
        final java.util.EnumSet<forge.game.replacement.ReplacementType> r =
                DECK_REPS == null ? java.util.EnumSet.noneOf(forge.game.replacement.ReplacementType.class)
                                  : java.util.EnumSet.copyOf(DECK_REPS);
        m.addAll(caps.modes);
        r.addAll(caps.reps);
        DECK_MODES = m;
        DECK_REPS = r;
        MODES_DECIDED = true;
        System.out.println("[enumscope] deck capabilities registered: static " + m.size() + "/"
                + forge.game.staticability.StaticAbilityMode.values().length + " " + m
                + " | replacement " + r.size() + "/"
                + forge.game.replacement.ReplacementType.values().length + " " + r);
    }

    private static Caps scanCaps(Game game) {
        final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> modes =
                java.util.EnumSet.noneOf(forge.game.staticability.StaticAbilityMode.class);
        final java.util.EnumSet<forge.game.replacement.ReplacementType> reps =
                java.util.EnumSet.noneOf(forge.game.replacement.ReplacementType.class);
        final forge.game.staticability.StaticAbilityMode[] allModes =
                forge.game.staticability.StaticAbilityMode.values();
        final forge.game.replacement.ReplacementType[] allReps =
                forge.game.replacement.ReplacementType.values();
        for (final Card c : game.getCardsInGame()) {
            for (final forge.card.CardStateName sn : c.getStates()) {
                final forge.game.card.CardState st = c.getState(sn);
                if (st == null) {
                    continue;
                }
                for (final StaticAbility sa : st.getStaticAbilities()) {
                    modes.addAll(sa.getMode());
                    scanForModes(sa.getMapParams().values(), allModes, modes);
                    scanForModes(sa.getSVars().values(), allModes, modes);
                    scanForRepTypes(sa.getMapParams().values(), allReps, reps);
                    scanForRepTypes(sa.getSVars().values(), allReps, reps);
                }
                for (final forge.game.replacement.ReplacementEffect re : st.getReplacementEffects()) {
                    reps.add(re.getMode());
                    scanForRepTypes(re.getMapParams().values(), allReps, reps);
                    scanForRepTypes(re.getSVars().values(), allReps, reps);
                }
                for (final forge.game.trigger.Trigger tr : st.getTriggers()) {
                    scanForRepTypes(tr.getMapParams().values(), allReps, reps);
                }
            }
        }
        return new Caps(modes, reps);
    }

    private static java.util.EnumSet<forge.game.staticability.StaticAbilityMode> formatModes(Game game) {
        return DECK_MODES;
    }

    /**
     * Is NO replacement effect of this type present on any card in the game right now? Then
     * ReplacementHandler.getReplacementList can answer empty without its sweep.
     *
     * <p>The deck-level precheck above cannot catch the common case: it matches type NAMES as substrings
     * of every script, and "Tap" occurs in countless scripts ("Tapped$ True"), so Tap is always
     * "possible" -- and every tap-cost check (CostTap.canPay -> Card.canTap -> cantHappenCheck) swept
     * every card in the game for a can't-happen tap replacement that almost never exists: a real share
     * of game CPU from that one caller. Here the modes actually present are kept per game (the zones'
     * counts, or a sweep at each move of Game.azRepGen); a query for an absent type is O(1). For any non-Moved event the effects getReplacementList considers are
     * exactly those cards' getReplacementEffects(), so the swept set is a superset. Moved is excluded:
     * its ETB path builds an LKI and applies statics to it, which can grant replacements no current
     * card carries. -Daz.reptypeaudit runs the full scan on every skip and demands it come back empty.
     */
    public static final boolean REP_TYPE_AUDIT = AzFlags.on("reptypeaudit");
    public static final java.util.concurrent.atomic.AtomicLong REPTYPE_SKIPS = new java.util.concurrent.atomic.AtomicLong(),
            REPTYPE_SWEEPS = new java.util.concurrent.atomic.AtomicLong(),
            REPTYPE_AUDITED = new java.util.concurrent.atomic.AtomicLong(),
            REPTYPE_VIOLATIONS = new java.util.concurrent.atomic.AtomicLong();
    private static final ThreadLocal<Boolean> REPTYPE_AUDITING = ThreadLocal.withInitial(() -> false);

    /**
     * The modes present come from the per-zone counts ZoneCarriers keeps (Game.azRepTypesPresent), not from a sweep of
     * every replacement carrier each time the game's card lists move. Needs the carriers' reading of a lazy library
     * (unbuilt slots hold none), as the sweep it replaces did; without it the sweep at azRepGen answers.
     */
    static final boolean REP_TYPE_COUNTS = !HiddenZoneGate.AUDIT && !ScanStats.ON;

    public static boolean repTypeAbsentNow(Game g, forge.game.replacement.ReplacementType t) {
        if (t == null || t == forge.game.replacement.ReplacementType.Moved || g == null
                || REPTYPE_AUDITING.get()) {
            return false;
        }
        if (REP_TYPE_COUNTS) {
            final boolean absent = (g.azRepTypesPresent() & (1L << t.ordinal())) == 0L;
            if (absent) {
                REPTYPE_SKIPS.incrementAndGet();
            }
            return absent;
        }
        // The set of replacement types present changes only when a card's replacement list or the set of cards
        // does, which is exactly what Game.azRepGen counts: held on the game and swept again only when it moves,
        // in any game and outside any scope.
        // The generation is read BEFORE the sweep, so a change during it leaves the key stale and the next call
        // sweeps again.
        Object[] h = (Object[]) g.azRepTypes;
        final long gen = g.azRepGen;
        if (h == null || (Long) h[0] != gen) {
            h = new Object[]{gen, sweepRepTypes(g)};
            g.azRepTypes = h;
            REPTYPE_SWEEPS.incrementAndGet();
        }
        @SuppressWarnings("unchecked")
        final java.util.EnumSet<forge.game.replacement.ReplacementType> present =
                (java.util.EnumSet<forge.game.replacement.ReplacementType>) h[1];
        final boolean absent = !present.contains(t);
        if (absent) {
            REPTYPE_SKIPS.incrementAndGet();
        }
        return absent;
    }

    /**
     * The modes over the replacement sweep's own walk (sideboard included, a superset): unbuilt library slots are passed
     * over exactly when the sweep passes them over (LazyLibrary's rule), since walking them BUILDS them -- every game
     * copy's whole library, which undid the lazy copies.
     */
    private static java.util.EnumSet<forge.game.replacement.ReplacementType> sweepRepTypes(Game g) {
        final java.util.EnumSet<forge.game.replacement.ReplacementType> sw =
                java.util.EnumSet.noneOf(forge.game.replacement.ReplacementType.class);
        final forge.util.Visitor<forge.game.card.Card> v = c -> {
            for (final forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
                sw.add(re.getMode());
            }
            return true;
        };
        final boolean skipUnbuilt = !HiddenZoneGate.AUDIT && !ScanStats.ON;
        if (skipUnbuilt) {
            g.azVisitCarriers(v, forge.game.Game.AZ_CARRY_REPLACEMENTS, true);   // a card with none adds no mode
        } else {
            g.azForEachCardInGame(v, true, skipUnbuilt);
        }
        return sw;
    }

    /** Audit one skip: the full scan, with the skip disabled, must find nothing. */
    public static void auditRepTypeSkip(java.util.function.Supplier<java.util.List<?>> fullScan, Object what) {
        if (!REP_TYPE_AUDIT) {
            return;
        }
        REPTYPE_AUDITED.incrementAndGet();
        REPTYPE_AUDITING.set(true);
        try {
            final java.util.List<?> r = fullScan.get();
            if (r != null && !r.isEmpty() && REPTYPE_VIOLATIONS.incrementAndGet() <= 20) {
                System.out.println("[reptypeaudit] VIOLATION " + what + " -> " + r);
            }
        } finally {
            REPTYPE_AUDITING.set(false);
        }
    }

    public static String repTypeStats() {
        return String.format("replacement types absent: %d skips, %d sweeps%s", REPTYPE_SKIPS.get(),
                REPTYPE_SWEEPS.get(), !REP_TYPE_AUDIT ? "" : String.format(" | audit: %d re-scanned, %d VIOLATIONS",
                        REPTYPE_AUDITED.get(), REPTYPE_VIOLATIONS.get()));
    }

    private static void scanForRepTypes(java.util.Collection<String> values,
                                        forge.game.replacement.ReplacementType[] all,
                                        java.util.EnumSet<forge.game.replacement.ReplacementType> out) {
        for (final String v : values) {
            if (v == null || v.isEmpty()) {
                continue;
            }
            for (final forge.game.replacement.ReplacementType t : all) {
                if (v.contains(t.name())) {
                    out.add(t);
                }
            }
        }
    }

    private static final java.util.concurrent.atomic.AtomicLong REP_HIT =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong REP_SKIP =
            new java.util.concurrent.atomic.AtomicLong();

    public static String repStats() {
        final long h = REP_HIT.get();
        final long k = REP_SKIP.get();
        if (h + k == 0) {
            return "reps: (no queries)";
        }
        return String.format("reps: queries=%d skipped=%d (%.1f%%)", h + k, k, 100.0 * k / (h + k));
    }

    private static void reportFormatCapabilities(Game game, int staticPresent, int staticTotal) {
        final java.util.EnumSet<forge.game.replacement.ReplacementType> reps =
                java.util.EnumSet.noneOf(forge.game.replacement.ReplacementType.class);
        final java.util.EnumSet<forge.game.trigger.TriggerType> trigs =
                java.util.EnumSet.noneOf(forge.game.trigger.TriggerType.class);
        for (final Card c : game.getCardsInGame()) {
            for (final forge.card.CardStateName sn : c.getStates()) {
                final forge.game.card.CardState st = c.getState(sn);
                if (st == null) {
                    continue;
                }
                for (final forge.game.replacement.ReplacementEffect re : st.getReplacementEffects()) {
                    reps.add(re.getMode());
                }
                for (final forge.game.trigger.Trigger tr : st.getTriggers()) {
                    trigs.add(tr.getMode());
                }
            }
        }
        System.out.println(String.format(
                "[enumscope] FORMAT CAPABILITIES: static %d/%d (%.0f%% unreachable) | "
                + "replacement %d/%d (%.0f%% unreachable) | trigger %d/%d (%.0f%% unreachable)",
                staticPresent, staticTotal, 100.0 * (staticTotal - staticPresent) / staticTotal,
                reps.size(), forge.game.replacement.ReplacementType.values().length,
                100.0 * (forge.game.replacement.ReplacementType.values().length - reps.size())
                        / forge.game.replacement.ReplacementType.values().length,
                trigs.size(), forge.game.trigger.TriggerType.values().length,
                100.0 * (forge.game.trigger.TriggerType.values().length - trigs.size())
                        / forge.game.trigger.TriggerType.values().length));
        System.out.println("[enumscope]   replacements present: " + reps);
        System.out.println("[enumscope]   triggers present: " + trigs);
    }

    private static void scanForModes(java.util.Collection<String> values,
                                     forge.game.staticability.StaticAbilityMode[] all,
                                     java.util.EnumSet<forge.game.staticability.StaticAbilityMode> out) {
        for (final String v : values) {
            if (v == null || v.isEmpty()) {
                continue;
            }
            for (final forge.game.staticability.StaticAbilityMode mode : all) {
                if (v.contains(mode.name())) {
                    out.add(mode);
                }
            }
        }
    }

    /**
     * The mode precheck: may some static of this game carry {@code mode}? It answers from the modes the game's DECKS can
     * produce (a per-game scan, never per JVM: a JVM-wide one froze at game 1's cards) unioned with the modes of every
     * card as it LANDS ({@code noteCard}), so a token, copy or effect card minted at runtime contributes though the deck
     * scan never saw it. Until a scan has actually seen cards it answers "possible", which costs a scan and can never
     * skip a real one.
     *
     * <p>{@code -Daz.modeprecheckaudit} verifies the claim INDEPENDENTLY of the scan that made it: at every point the
     * gate would answer "absent" it does the sweep the caller was about to skip and shouts if any static ability there
     * carries the mode, and it reports its own denominator, calling a run without tokens or clones VACUOUS rather than
     * clean. An audited run never skips.
     *
     * <p>The related {@code noStaticModesInPool} gate is a DIFFERENT and unsound claim -- it asks whether DECK_MODES is
     * EMPTY and skips the Continuous collection wholesale. It stays hard-disabled in GameAction; this audit does not
     * clear it.
     */
    public static boolean anyStaticMode(Game game, forge.game.staticability.StaticAbilityMode mode) {
        if (game == null) {
            return true;
        }
        final java.util.EnumSet<forge.game.staticability.StaticAbilityMode> deck = DECK_MODES;
        // *** NULL IS NOT THE ONLY WAY THIS SCAN DECIDES NOTHING. ***
        // registerDeckCapabilities runs at match.createGame(), BEFORE cards are dealt, so scanCaps
        // examined zero cards and produced a non-null EMPTY set -- which reads here as "no card can
        // ever produce any mode" and skips every scan. Exactly the vacuous-scan bug fixed in
        // decidePinnable the same day, one function over, and it was caught only because the corpus
        // diff went red when three more callers started trusting this.
        //
        // MODES_DECIDED is set only by a scan that actually saw cards. Until then, answer "yes,
        // it could be present", which costs a scan and can never skip a real one.
        if (deck == null || !MODES_DECIDED) {
            return true;
        }
        final boolean present = deck.contains(mode);
        // *** VERIFY THE EXACT CLAIM, INDEPENDENTLY OF THE SCAN THAT MADE IT. ***
        // The earlier audit was built on noteCard, so it shared noteCard's blind spots and could
        // never find them -- a scan auditing itself. This does the work the caller was about to
        // skip and shouts if the gate was wrong, which is the pattern the Continuous gate already
        // uses (azStaticAudit in GameAction). It returns true regardless, so an audited run never
        // actually skips and play is stock.
        if (!present && PRECHECK_AUDIT) {
            verifyAbsent(game, mode);
            return true;
        }
        return present;
    }

    private static final java.util.concurrent.atomic.AtomicLong TOKENS_SEEN =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong CLONES_SEEN =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong GATE_ABSENT =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong GATE_VIOLATIONS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Map<String, String> GATE_BLAME =
            java.util.Collections.synchronizedMap(new java.util.LinkedHashMap<>());

    /**
     * The gate is about to claim no card in the static-source zones carries {@code mode}. Do the
     * sweep it would have skipped and record any card that proves it wrong.
     *
     * <p>{@code checkConditions(mode)} is {@code checkMode(mode) && checkConditions()}, so
     * {@code checkMode} alone is the necessary condition: if no static ability anywhere has the
     * mode in its set, no caller's {@code checkConditions(mode)} can be true either. That is
     * exactly the claim, so that is what gets verified.
     */
    private static void verifyAbsent(Game game, forge.game.staticability.StaticAbilityMode mode) {
        final long n = GATE_ABSENT.incrementAndGet();
        // *** THE DENOMINATOR, SAMPLED FROM THE LIVE POPULATION. ***
        // Counting at noteCard (zone change) reported 0 clones even on a dedicated clone deck, and
        // that is not a measurement -- addCloneState mutates a card ALREADY on the battlefield, so
        // a clone never passes through changeZone. The population the gate actually reasons about
        // is this sweep's, so count here. Sampled, because this runs millions of times.
        if ((n & 0x3FFF) == 0) {
            for (final Card c : game.getCardsIn(ZoneType.STATIC_ABILITIES_SOURCE_ZONES)) {
                if (c.isToken()) {
                    TOKENS_SEEN.incrementAndGet();
                } else if (c.isCloned()) {
                    CLONES_SEEN.incrementAndGet();
                }
            }
        }
        for (final Card c : game.getCardsIn(ZoneType.STATIC_ABILITIES_SOURCE_ZONES)) {
            for (final StaticAbility sa : c.getStaticAbilities()) {
                if (sa.checkMode(mode)) {
                    GATE_VIOLATIONS.incrementAndGet();
                    GATE_BLAME.putIfAbsent(mode.name(), c.getName()
                            + (c.isToken() ? " [TOKEN]" : c.isCloned() ? " [CLONE]" : "")
                            + " in " + game.getZoneOf(c));
                    return;
                }
            }
        }
    }

    /**
     * What the gate would have got wrong -- WITH ITS DENOMINATOR.
     *
     * <p>"0 violations" is worth nothing without evidence the run exercised the case the gate
     * fails on. The blind spot is a static mode arriving on a token, a copy or a runtime-minted
     * card, so a corpus where no token ever entered play would report a clean audit while testing
     * nothing -- the same vacuous-scan trap as decidePinnable examining 0 cards and confidently
     * printing PINNABLE=true. So the counts of tokens and clones actually seen are part of the
     * verdict, and a zero there voids it.
     */
    public static String gateAuditReport() {
        final long a = GATE_ABSENT.get();
        final long v = GATE_VIOLATIONS.get();
        final String seen = String.format(" [exercised, sampled 1-in-16384 sweeps: %,d token / %,d clone card-sightings]",
                TOKENS_SEEN.get(), CLONES_SEEN.get());
        if (TOKENS_SEEN.get() == 0 && CLONES_SEEN.get() == 0) {
            return "gate audit: " + a + " absent-verdicts, " + v + " violations -- but NO tokens and"
                    + " NO clones were ever seen, so this run did not exercise the gate's blind"
                    + " spot and the verdict is VACUOUS. Use token- and clone-heavy decks.";
        }
        if (a == 0) {
            return "gate audit: NO absent-verdicts reached -- the gate decided nothing, so this "
                    + "proves nothing (needs -Daz.modeprecheckaudit AND a populated DECK_MODES)";
        }
        if (v == 0) {
            return String.format("gate audit: %,d absent-verdicts ALL VERIFIED, 0 violations", a)
                    + seen;
        }
        return String.format("gate audit: %,d of %,d absent-verdicts were WRONG (%.4f%%): %s",
                v, a, 100.0 * v / a, GATE_BLAME) + seen;
    }

    public static FCollectionView<StaticAbility> statics(Card c) {
        final Scope s = c == null ? null : scopeFor(c.getGame());
        if (s == null) {
            return c == null ? null : c.getStaticAbilities();
        }
        FCollectionView<StaticAbility> cached = s.statics.get(c);
        if (cached == null) {
            cached = c.getStaticAbilities();
            s.statics.put(c, cached);
            s.misses++;
        } else {
            s.hits++;
            if (AUDIT && c.getStaticAbilities().size() != cached.size()) {
                reportStale("statics on " + c.getName() + " size " + cached.size()
                        + " -> " + c.getStaticAbilities().size());
            }
        }
        return cached;
    }

    /**
     * The cached static-source cards with {@code source} first, WITHOUT allocating a combined
     * collection. Equivalent to upstream's {@code new CardCollection(source)} +
     * {@code addAll(getCardsIn(...))}: FCollection de-duplicates and Card equality is identity, so
     * the only thing to reproduce is skipping {@code source} on its second appearance.
     */
    public static Iterable<Card> sourceFirst(final Card source) {
        final CardCollectionView rest = staticSources(source.getGame());
        return () -> new java.util.Iterator<Card>() {
            private boolean sourceDone;
            private int i;

            private int skipSource(int from) {
                int j = from;
                while (j < rest.size() && rest.get(j) == source) {
                    j++;
                }
                return j;
            }

            @Override
            public boolean hasNext() {
                if (!sourceDone) {
                    return true;
                }
                i = skipSource(i);
                return i < rest.size();
            }

            @Override
            public Card next() {
                if (!sourceDone) {
                    sourceDone = true;
                    return source;
                }
                i = skipSource(i);
                return rest.get(i++);
            }
        };
    }

    private static void reportStale(String what) {
        final long n = STALE.incrementAndGet();
        if (n <= 20) {
            System.out.println("[enumscope] *** STALE *** " + what + " (total=" + n + ")");
            System.out.flush();
        }
    }

    public static void rollup(String why) {
        System.out.println("[enumscope/" + why + "] hits=" + HITS.get() + " misses=" + MISSES.get()
                + " STALE=" + STALE.get());
        System.out.flush();
    }

    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> rollup("shutdown")));
    }

    /** Drop every entry. LeakProbe bisection, and generation-end teardown in serve mode. */
    public static void azClear() {
        SCANNED_GAMES.clear();
        SEEN_CARDS.clear();
        SCOPE.remove();
    }
}
