package forge.azbridge;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * -Daz.propstats: which property strings Card.hasProperty evaluates, and how often. A measurement aid for deciding
 * which properties are worth a fast path; off, it costs one boolean check per call.
 */
public final class PropStats {

    public static final boolean ON = AzFlags.on("propstats");
    private static final Map<String, LongAdder> COUNTS = new ConcurrentHashMap<>();
    private static final AtomicLong CALLS = new AtomicLong();
    private static final long EVERY = 20_000_000L;

    private PropStats() {
    }

    public static void count(String property) {
        COUNTS.computeIfAbsent(property, k -> new LongAdder()).increment();
        if (CALLS.incrementAndGet() % EVERY == 0) {
            final long n = CALLS.get();
            final StringBuilder sb = new StringBuilder(String.format("[propstats] %,d calls, %,d distinct; top:", n,
                    COUNTS.size()));
            COUNTS.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(30)
                    .forEach(e -> sb.append(String.format("%n  %5.1f%%  %s", 100.0 * e.getValue().sum() / n, e.getKey())));
            System.out.println(sb);
            System.out.flush();
        }
    }
}
