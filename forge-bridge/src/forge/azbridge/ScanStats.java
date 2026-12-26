package forge.azbridge;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * -Daz.scanstats rollup for ReplacementHandler's whole-game card sweeps.
 *
 * WHY: the JFR map of a searched decision puts a real share of search CPU in updateReplacementEffects
 * and ReplacementHandler.run. Both are reached from `game.forEachCardInGame(...)` sweeps that
 * visit Graveyard, Hand, LIBRARY, Battlefield, Exile, command zones and the Stack, materialising
 * `c.getReplacementEffects()` for every card and only THEN filtering with `re.zonesCheck(zone)`.
 * In a Limited game most of the visited card objects are sitting in a library.
 *
 * Card-script analysis says that sweep is almost pure waste: only a small fraction of the card pool
 * has a replacement effect that passes zonesCheck from a library, on M10-M20 the only such events are
 * Moved and Counter, and every M-set instance is the self-referential ETB-tapped pattern. But the
 * saving from gating the sweep depends on something static analysis cannot see: the mix of
 * ReplacementTypes by CALL COUNT at runtime. If Moved -- the one event that genuinely needs the
 * hand (a dual land's "enters tapped" RE is found while the card is still in hand) -- dominates,
 * the gate captures far less than the headline share.
 *
 * So this counts, per ReplacementType:
 *   calls        how many getReplacementList invocations
 *   visits       card objects visited by the sweep
 *   hidden       of those, cards found in Hand or Library
 *   hiddenHits   REs actually ADDED to possibleReplacers from a Hand/Library card
 *
 * hiddenHits is the safety column, not a perf column: an event whose hiddenHits is 0 over a large
 * sample is one where skipping Hand+Library provably changed nothing in the games observed.
 *
 * Counters rather than a line per sweep: this fires thousands of times per game and a print per
 * sweep would both flood the log and perturb what it measures. Rolled up every ROLLUP_EVERY calls
 * plus once on shutdown -- the periodic dump is the one that matters, because a bridge JVM is
 * usually killed rather than stopped and a shutdown hook alone would leave nothing behind.
 */
public final class ScanStats {
    /** Off unless -Daz.scanstats is set. */
    public static final boolean ON = AzFlags.on("scanstats");

    private static final long ROLLUP_EVERY = 250000;

    // event -> {calls, visits, hidden, hiddenHits}
    private static final Map<String, long[]> TABLE = new ConcurrentHashMap<>();
    private static final AtomicLong CALLS = new AtomicLong();

    private ScanStats() {
    }

    static {
        if (ON) {
            Runtime.getRuntime().addShutdownHook(new Thread(() -> dump("shutdown")));
        }
    }

    public static void record(String event, long visits, long hidden, long hiddenHits) {
        long[] row = TABLE.computeIfAbsent(event, k -> new long[4]);
        synchronized (row) {
            row[0]++;
            row[1] += visits;
            row[2] += hidden;
            row[3] += hiddenHits;
        }
        if (CALLS.incrementAndGet() % ROLLUP_EVERY == 0) {
            dump("rollup");
        }
    }

    public static void dump(String why) {
        List<Map.Entry<String, long[]>> rows = new ArrayList<>(TABLE.entrySet());
        if (rows.isEmpty()) {
            return;
        }
        long tCalls = 0, tVisits = 0, tHidden = 0, tHits = 0;
        for (Map.Entry<String, long[]> e : rows) {
            long[] r = e.getValue();
            tCalls += r[0];
            tVisits += r[1];
            tHidden += r[2];
            tHits += r[3];
        }
        rows.sort(Comparator.comparingLong((Map.Entry<String, long[]> e) -> -e.getValue()[2]));
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("[scanstats/%s] calls=%d visits=%d hidden=%d (%.1f%% of visits) "
                + "hiddenHits=%d%n", why, tCalls, tVisits, tHidden,
                tVisits == 0 ? 0.0 : 100.0 * tHidden / tVisits, tHits));
        sb.append(String.format("[scanstats] %-28s %10s %12s %12s %8s %10s%n",
                "event", "calls", "visits", "hidden", "hid%", "hiddenHits"));
        for (Map.Entry<String, long[]> e : rows) {
            long[] r = e.getValue();
            sb.append(String.format("[scanstats] %-28s %10d %12d %12d %7.1f%% %10d%n",
                    e.getKey(), r[0], r[1], r[2],
                    r[1] == 0 ? 0.0 : 100.0 * r[2] / r[1], r[3]));
        }
        System.out.print(sb);
        System.out.flush();
    }
}
