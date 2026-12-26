package forge.azbridge;

import forge.card.CardStateName;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardState;
import forge.game.event.GameEvent;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * a static sweep is skipped unless something the game's statics READ has changed since the last one.
 *
 * <p>The epoch skip ({@link MutationEpoch}) treats every game event as a possible change, so tapping a land for mana,
 * a priority pass or a mana-pool update forces the next sweep to clear and re-apply every continuous effect. This keeps
 * a second, narrower epoch per game: an event bumps it only if its CATEGORY (tapped state, counters, life and damage,
 * combat, turn and phase, library order, mana, casting; the event's EventKinds.Kind.staticCategory) is one some static in
 * the game can read, judged from the text of every continuous static's parameters and SVars (Affected filters,
 * conditions, Count$ expressions). Zone changes, control changes, stat changes and any event of no category always bump. The text scan only over-includes:
 * a category whose word appears anywhere in a static's text is relevant.
 *
 * <p>A skip still runs the sweep's trigger step (state triggers, immediate triggers: GameAction), so a game holding
 * either skips like any other. A Soulbond pair forms or breaks with no event, so Card.setPairedWith bumps
 * ({@link #silentChange}). Untracked games (no event subscriber) never skip.
 *
 * <p>Cards that change zone are added to the scan as they move (tokens, effect cards). Before a game's first query
 * every event bumps, so a scan taken late misses nothing.
 *
 * <p>-Daz.staticdepsaudit runs every sweep this would skip and counts the state components it moved; it must read zero.
 */
public final class StaticDeps {
    private StaticDeps() {
    }

    public static final boolean AUDIT = AzFlags.on("staticdepsaudit");

    // categories: bit i is WORDS[i]; an event's category is its EventKinds.Kind.staticCategory
    static final int TAP = 1, COUNTER = 2, LIFE = 4, COMBAT = 8, PHASE = 16, LIBRARY = 32, MANA = 64, CAST = 128;
    static final int NEVER = 1 << 20;
    private static final String[][] WORDS = {
            {"tapped"}, {"counter"}, {"life", "damage", "poison"}, {"attack", "block"},
            {"turn", "phase"}, {"library"}, {"unspent", "manapool", "mana pool"}, {"cast"}};

    private static final class State {
        long epoch;
        boolean scanned;
        int mask;            // categories some static reads
        final java.util.ArrayDeque<String> ignored = new java.util.ArrayDeque<>();   // audit: ignored since the last sweep
    }

    private static final Map<String, AtomicLong> BUMPED = new java.util.concurrent.ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> IGNORED = new java.util.concurrent.ConcurrentHashMap<>();
    static final AtomicLong SKIPS = new AtomicLong();
    static final AtomicLong AUDITED = new AtomicLong();
    static final AtomicLong VIOLATIONS = new AtomicLong();
    private static final Map<String, AtomicLong> VIOLATED = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * This game's state, held by its GameAction (one per Game): a static map keyed by Game took a global lock on every
     * event of every game, and held game objects from a static.
     */
    private static State state(Game g) {
        final forge.game.GameAction a = g.getAction();
        Object s = a.azStaticDepsState;
        if (s == null) {
            s = new State();
            a.azStaticDepsState = s;
        }
        return (State) s;
    }

    public static long current(Game g) {
        return g == null ? 0L : state(g).epoch;
    }

    /** Every event of a tracked game passes here (MutationEpoch's subscriber), with its kind (EventKinds). */
    public static void onEvent(Game g, GameEvent ev, EventKinds.Kind kind) {
        if (g == null) {
            return;
        }
        final State s = state(g);
        final int cat = kind.staticCategory;
        final boolean bump = cat == EventKinds.ANY_STATIC || !s.scanned || (cat != NEVER && (s.mask & cat) != 0);
        if (bump) {
            s.epoch++;
        }
        if (AUDIT) {
            (bump ? BUMPED : IGNORED).computeIfAbsent(ev.getClass().getSimpleName(), k -> new AtomicLong()).incrementAndGet();
            if (!bump) {
                if (s.ignored.size() >= 24) {
                    s.ignored.pollFirst();
                }
                s.ignored.addLast(ev.getClass().getSimpleName().replace("GameEvent", "") + " " + ev);
            }
        }
    }

    private static void noteText(State s, String t) {
        if (t == null) {
            return;
        }
        final String l = t.toLowerCase(Locale.ROOT);
        for (int i = 0; i < WORDS.length; i++) {
            for (final String w : WORDS[i]) {
                if (l.contains(w)) {
                    s.mask |= 1 << i;
                }
            }
        }
    }

    private static void noteCard(State s, Card c) {
        for (final CardStateName sn : c.getStates()) {
            final CardState st = c.getState(sn);
            if (st == null) {
                continue;
            }
            boolean anyContinuous = false;
            for (final StaticAbility sa : st.getStaticAbilities()) {
                if (sa.checkMode(StaticAbilityMode.Continuous)) {
                    anyContinuous = true;
                    for (final String v : sa.getMapParams().values()) {
                        noteText(s, v);
                    }
                }
            }
            for (final String v : st.getSVars().values()) {
                if (v == null) {
                    continue;
                }
                if (anyContinuous) {
                    noteText(s, v);   // a static's Count$ and condition SVars live here
                } else if (v.contains("Continuous")) {
                    noteText(s, v);   // a static granted at runtime
                }
            }
        }
    }

    private static void scan(Game g, State s) {
        for (final forge.game.player.Player p : g.getPlayers()) {
            for (final ZoneType zt : ZoneType.values()) {
                if (zt == ZoneType.Library) {
                    continue;   // a library card reads nothing until it changes zone, which notes it
                }
                final Zone z = p.getZone(zt);
                if (z != null) {
                    for (final Card c : z.getCards()) {
                        noteCard(s, c);
                    }
                }
            }
        }
        for (final Card c : g.getStackZone().getCards()) {
            noteCard(s, c);
        }
        s.scanned = true;
    }

    /**
     * Something a static can read changed with no game event (the static-set note, Deltas.noteStaticSet: a resolved Animate's "loses
     * all abilities", a granted ability; Card.setPairedWith: a Soulbond pair formed or broke): the next sweep must run.
     */
    public static void silentChange(Game g) {
        if (g != null) {
            state(g).epoch++;
        }
    }

    /** A card changed zone: add what its statics read. */
    public static void noteMoved(Card c) {
        if (c == null || c.getGame() == null) {
            return;
        }
        final Object o = c.getGame().getAction().azStaticDepsState;
        final State s = o instanceof State st ? st : null;
        if (s != null && s.scanned) {
            noteCard(s, c);
        }
    }

    /**
     * A game copy holds the cards its source holds, so the categories its statics read are those the source's scan (and
     * every card it noted since) found, or fewer: the copy starts scanned with the source's mask instead of reading
     * every card's statics and SVars again. A mask that is a superset only makes more events count, so more sweeps run
     * -- and a sweep that runs leaves the game as a skipped one would.
     */
    public static void inherit(Game from, Game to) {
        if (from == null || to == null) {
            return;
        }
        final Object o = from.getAction().azStaticDepsState;
        if (o instanceof State src && src.scanned) {
            final State s = state(to);
            s.mask = src.mask;
            s.scanned = true;
            s.epoch++;
        }
    }

    /** May this game's sweeps be skipped on the narrow epoch at all? Scans the game on first use. */
    public static boolean skippable(Game g) {
        if (g == null || !MutationEpoch.isTracked(g)) {
            return false;
        }
        final State s = state(g);
        if (!s.scanned) {
            scan(g, s);
            s.epoch++;   // the scan changes which events count: nothing recorded before it may be compared
            return false;
        }
        return true;
    }

    /** Audit: the events ignored since the last recorded sweep (read before the sweep, which clears them). */
    public static String ignoredSince(Game g) {
        final State s = state(g);
        final String r = String.join(" | ", s.ignored);
        return r;
    }

    public static void recorded(Game g) {
        if (AUDIT && g != null) {
            state(g).ignored.clear();
        }
    }

    private static final AtomicLong LOGGED = new AtomicLong();

    public static void logViolation(Game g, String cards, String ignored) {
        if (LOGGED.incrementAndGet() <= 20) {
            final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
            System.out.println("[staticdeps] VIOLATION turn " + ph.getTurn() + " " + ph.getPhase() + " ("
                    + (GameSession.isLiveGame(g) ? "live" : "copy") + "): " + cards + System.lineSeparator()
                    + "    ignored since the last sweep: " + ignored);
        }
    }

    public static void countSkip() {
        SKIPS.incrementAndGet();
    }

    public static boolean audit(long[] before, long[] after, String[] parts) {
        AUDITED.incrementAndGet();
        boolean bad = false;
        for (int i = 0; i < parts.length; i++) {
            if (before[i] != after[i]) {
                bad = true;
                VIOLATED.computeIfAbsent(parts[i], k -> new AtomicLong()).incrementAndGet();
            }
        }
        if (bad) {
            VIOLATIONS.incrementAndGet();
        }
        return bad;
    }

    public static String report() {
        final StringBuilder sb = new StringBuilder(String.format(
                "STATIC DEPS: %,d sweeps skipped on the narrow epoch%n", SKIPS.get()));
        if (AUDIT) {
            sb.append(String.format("  AUDIT: %,d would-be skips re-run, %,d moved the state (MUST be 0) %s%n",
                    AUDITED.get(), VIOLATIONS.get(), VIOLATED));
            sb.append("  events that bumped: ").append(BUMPED).append(System.lineSeparator());
            sb.append("  events ignored:     ").append(IGNORED).append(System.lineSeparator());
        }
        return sb.toString();
    }
}
