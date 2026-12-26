package forge.azbridge;

import forge.game.Game;
import forge.game.event.GameEvent;

import com.google.common.eventbus.Subscribe;

/**
 * A monotonic "something happened" counter, maintained INCREMENTALLY.
 *
 * <h2>Why this exists</h2>
 * A probe (-Daz.sbaprobe) shows that <b>most continuous-effect sweeps see the identical game state
 * they saw last time</b>, with ZERO cases where the state was unchanged going in but the sweep still
 * changed something. So most of the work is rebuilding an identical answer.
 *
 * <p>But the fingerprint that proved it is not usable as the gate: to be SOUND it walks every card
 * in every zone (Threshold counts a graveyard, Hellbent an empty hand, Affected expressions read
 * life and damage), which is the same order of work as the sweep it would skip -- it costs real
 * throughput. Recomputing "did anything change" from scratch cannot win.
 * The signal has to be maintained as mutations happen, not derived afterwards.
 *
 * <h2>How it is maintained</h2>
 * One subscriber on the game's EventBus, bumping on {@link GameEvent} -- the BASE type, so every
 * event of every kind counts. That is deliberately over-conservative: most events cannot change
 * anything the layers read, and bumping for them only costs a missed skip, never correctness.
 *
 * <h2>The gaps, and why the audit is not optional</h2>
 * Mutations that fire no event are invisible here. Known: {@code Zone.reorder} and
 * {@code Zone.removeAllCards(true)} post nothing; {@code Card.setTapped} posts nothing itself (the
 * event comes from {@code Card.tap()}), so a direct call is silent; counters added with
 * {@code fireEvents=false} are silent. A missed mutation means a skip that should not have
 * happened, leaving stale P/T, types or keywords applied -- silent rules corruption of exactly the
 * kind a pinned statics cache produced once before its fingerprint was fixed.
 *
 * <p>So {@code -Daz.epochaudit} runs the expensive fingerprint alongside and reports every case
 * where this counter said "unchanged" and the fingerprint disagreed. It must read zero before this
 * gates anything, and the corpus diff is the backstop after that.
 *
 * <p>Per game, held ON the Game (Game.azEpoch, Game.azEpochTracked): snapshot clones are separate Games, and a static
 * map keyed by games both leaked the whole game graph once already and, synchronized, took a global
 * lock on every event and every epoch read of every game thread. Volatile, because the old map's lock is what made a
 * bump visible to any other thread that reads it.
 */
public final class MutationEpoch {

    public static final boolean AUDIT = AzFlags.on("epochaudit");

    private static final java.util.concurrent.atomic.AtomicLong SKIPS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong RUNS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong CHECKED =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong VIOLATIONS =
            new java.util.concurrent.atomic.AtomicLong();

    private MutationEpoch() {
    }

    public static long current(Game g) {
        return g == null ? 0L : g.azEpoch;
    }

    public static void bump(Game g) {
        if (g != null) {
            g.azEpoch++;   // one writer: the game's own thread, which fires its events
        }
    }

    /**
     * *** A GAME NOBODY SUBSCRIBED HAS A CONSTANT EPOCH. *** current() on an untracked Game (a
     * GameSimulator copy, a snapshot clone) reads 0 forever, so anything keyed on the epoch would
     * never invalidate there. Memos must check this, not assume it.
     */
    public static boolean isTracked(Game g) {
        return g != null && g.azEpochTracked;
    }

    /**
     * A game copy starts tracked, from the moment it is complete. Untracked, its epoch reads 0 forever, so the sweep
     * skips keyed on it (static abilities, trigger registration) would compare a constant; tracked, they skip only
     * what is really unchanged, and the epoch-keyed memos (attack, block, enum scope) hold in copies as in live games.
     * Events fired while the copy was assembled are not counted, and a sweep run during assembly saw a half-built
     * board, so the copy's sweep record is voided here and its first sweep after this always runs.
     */
    public static void trackCopy(final Game copy) {
        if (copy != null && !isTracked(copy)) {
            copy.subscribeToEvents(subscriber(copy));
            // a sweep run while the copy was being assembled recorded its epochs against a half-built board, with no
            // event to say otherwise since: the first sweep after this must run
            copy.getAction().azInvalidateSweep();
        }
    }

    public static Object subscriber(final Game g) {
        g.azEpochTracked = true;
        return new Object() {
            @Subscribe
            @SuppressWarnings("unused")
            public void onAny(GameEvent ev) {
                bump(g);
                final EventKinds.Kind kind = EventKinds.of(ev);   // classified once; each reader takes its column
                StaticDeps.onEvent(g, ev, kind);
                IncStatics.onEvent(g, ev, kind);
            }
        };
    }

    public static void countSkip() {
        SKIPS.incrementAndGet();
    }

    public static void countRun() {
        RUNS.incrementAndGet();
    }

    /**
     * Audit one "nothing changed" claim against the sound fingerprint.
     *
     * <p>CHECKED is incremented before the comparison, so "0 violations" can never be confused
     * with "never compared" -- the failure that produced a vacuous pinnable scan and a memo that
     * reported no misses because nothing ever consulted it.
     */
    private static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> BY_FIELD =
            new java.util.concurrent.ConcurrentHashMap<>();

    /** Violations the gate would have acted on: the previous sweep found no statics, so this one would be skipped. */
    private static final java.util.concurrent.atomic.AtomicLong ACTIONABLE = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> ACTIONABLE_BY_FIELD =
            new java.util.concurrent.ConcurrentHashMap<>();

    public static void auditUnchanged(boolean fingerprintAgrees, String field, boolean gateWouldSkip) {
        if (!fingerprintAgrees && gateWouldSkip) {
            ACTIONABLE.incrementAndGet();
            ACTIONABLE_BY_FIELD.computeIfAbsent(field == null ? "?" : field,
                    k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        }
        auditUnchanged(fingerprintAgrees, field);
    }

    public static void auditUnchanged(boolean fingerprintAgrees, String field) {
        CHECKED.incrementAndGet();
        if (!fingerprintAgrees) {
            VIOLATIONS.incrementAndGet();
            BY_FIELD.computeIfAbsent(field == null ? "?" : field,
                    k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        }
    }

    /** Which field moved without an event -- the whole point of the component-wise fingerprint. */
    public static String violationsByField() {
        if (BY_FIELD.isEmpty()) {
            return "";
        }
        final StringBuilder sb = new StringBuilder("[epoch] missed mutations by field:");
        BY_FIELD.entrySet().stream()
                .sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()))
                .forEach(e -> sb.append(String.format("  %s=%,d", e.getKey(), e.getValue().get())));
        return sb.toString();
    }

    public static String report() {
        final long s = SKIPS.get();
        final long r = RUNS.get();
        if (s + r == 0) {
            return "[epoch] never consulted";
        }
        final StringBuilder sb = new StringBuilder(String.format(
                "[epoch] %,d sweeps skipped, %,d run (%.1f%% skipped)", s, r, 100.0 * s / (s + r)));
        if (AUDIT) {
            sb.append(String.format(" | AUDIT: %,d claims checked, %,d violations, %,d ACTIONABLE (the gate would have skipped)%s",
                    CHECKED.get(), VIOLATIONS.get(), ACTIONABLE.get(), ACTIONABLE_BY_FIELD.isEmpty() ? "" : " " + ACTIONABLE_BY_FIELD));
            final String byField = violationsByField();
            if (!byField.isEmpty()) {
                sb.append(System.lineSeparator()).append(byField);
            }
        }
        return sb.toString();
    }
}
