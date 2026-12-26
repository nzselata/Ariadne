package forge.azbridge;

import forge.game.Game;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * -Daz.lkiaudit: WHO WRITES AND WHO READS last-known information, and does the static sweep change anything?
 *
 * <p>Writes: Game.copyLastState (a whole-battlefield and graveyard snapshot), updateLastStateForCard, the zone-change
 * LKI table, combat's LKI list. Reads: getLastStateBattlefield / getLastStateGraveyard, getChangeZoneLKIInfo (a hit
 * returns a stored copy, a miss the card itself), combat's LKI lookups. Static sweeps: did the state fingerprint
 * change across the sweep. Every event split live game vs copy; one in {@link #SAMPLE} of each kind records its caller (the first frame
 * outside the accessor classes). Measurement only: nothing here changes a game.
 */
public final class LkiAudit {
    private LkiAudit() {
    }

    public static final boolean ON = AzFlags.on("lkiaudit");
    static final int SAMPLE = 256;

    private static final Map<String, LongAdder> COUNTS = new ConcurrentHashMap<>();
    private static final Map<String, Map<String, LongAdder>> CALLERS = new ConcurrentHashMap<>();
    private static final Map<String, AtomicLong> SEEN = new ConcurrentHashMap<>();
    private static final Map<String, LongAdder> NANOS = new ConcurrentHashMap<>();
    private static final StackWalker WALKER = StackWalker.getInstance();

    private static String side(Game g) {
        return g != null && GameSession.isLiveGame(g) ? "live" : "copy";
    }

    /** Count one event of {@code kind} in {@code g}, sampling its caller. */
    public static void event(Game g, String kind) {
        add(kind + " [" + side(g) + "]", 1);
    }

    public static void add(String key, long n) {
        COUNTS.computeIfAbsent(key, k -> new LongAdder()).add(n);
        if (n == 1 && SEEN.computeIfAbsent(key, k -> new AtomicLong()).incrementAndGet() % SAMPLE == 1) {
            final String caller = WALKER.walk(s -> s.map(f -> f.getClassName() + "." + f.getMethodName())
                    .filter(f -> !f.startsWith("forge.azbridge.LkiAudit") && !f.startsWith("forge.game.Game.")
                            && !f.startsWith("forge.game.card.CardCopyService") && !f.startsWith("forge.game.zone.Zone.")
                            && !f.startsWith("forge.game.combat.Combat.") && !f.startsWith("forge.game.GameAction.checkStaticAbilities"))
                    .limit(3).reduce((a, b) -> a + " < " + b).orElse("?"));
            CALLERS.computeIfAbsent(key, k -> new ConcurrentHashMap<>()).computeIfAbsent(caller, k -> new LongAdder())
                    .add(SAMPLE);
        }
    }

    /** Wall time spent in {@code kind}, split live vs copy. */
    public static void time(Game g, String kind, long nanos) {
        NANOS.computeIfAbsent(kind + " [" + side(g) + "]", k -> new LongAdder()).add(nanos);
    }

    /** One outermost static sweep: was it skipped by the epoch, and if it ran, which state components did it move. */
    public static void sweep(Game g, long[] before, long[] after, String[] parts, int effBefore, int effAfter, long nanos,
                             boolean skipped) {
        final String s = side(g);
        if (skipped) {
            event(g, "SWEEP skipped by the epoch");
            time(g, "T sweep, skipped by the epoch", nanos);
            return;
        }
        boolean changed = false;
        for (int i = 0; i < parts.length; i++) {
            if (before[i] != after[i]) {
                changed = true;
                add("SWEEP moved: " + parts[i] + " [" + s + "]", 1);
            }
        }
        event(g, changed ? "SWEEP ran, CHANGED the state" : "SWEEP ran, state unchanged");
        time(g, changed ? "T sweep ran, changed" : "T sweep ran, unchanged", nanos);
        if (effBefore == 0 && effAfter == 0) {
            add("SWEEP ran with no static effect applied before or after [" + s + "]", 1);
            time(g, "T sweep ran with no static effect applied", nanos);
        }
        if (effBefore != effAfter) {
            add("SWEEP changed the number of applied static effects [" + s + "]", 1);
        }
    }

    public static String report() {
        if (!ON) {
            return "";
        }
        final StringBuilder sb = new StringBuilder("LKI AUDIT (-Daz.lkiaudit): W = writes, R = reads, "
                + "SWEEP = static sweeps; callers sampled 1 in " + SAMPLE + " (counts scaled)\n");
        COUNTS.keySet().stream().sorted().forEach(k -> {
            sb.append(String.format("  %-70s %,15d%n", k, COUNTS.get(k).sum()));
            final Map<String, LongAdder> c = CALLERS.get(k);
            if (c != null) {
                c.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue().sum(), x.getValue().sum())).limit(6)
                        .forEach(e -> sb.append(String.format("        ~%,13d  %s%n", e.getValue().sum(), e.getKey())));
            }
        });
        sb.append("  wall time (thread-summed):%n".formatted());
        NANOS.keySet().stream().sorted().forEach(k -> sb.append(String.format("  %-70s %12.1f s%n", k, NANOS.get(k).sum() / 1e9)));
        return sb.toString();
    }
}
