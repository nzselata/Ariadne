package forge.azbridge;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * What a copy-side computation failed WITH, by kind, and where: the first stack of each kind, so a readout names the
 * line that threw instead of only its message.
 *
 * <p>*** EVERY FAILURE IS COUNTED. *** The recorders this replaced stopped merging once twenty kinds existed -- the
 * kinds already listed stopped counting too -- and the readout's counts fell short of the total failed.
 */
final class FailureKinds {
    private static final int MAX_KINDS = 40;
    private static final int FRAMES = 12;

    private final ConcurrentHashMap<String, AtomicLong> counts = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, String> stacks = new ConcurrentHashMap<>();
    private final AtomicLong other = new AtomicLong();

    void record(Throwable e) {
        record(e.getClass().getSimpleName() + ": " + String.valueOf(e.getMessage()).split("\n")[0], e);
    }

    /** {@code e} may be null (a failure that is not an exception). */
    void record(String kind, Throwable e) {
        AtomicLong c = counts.get(kind);
        if (c == null) {
            if (counts.size() >= MAX_KINDS) {
                other.incrementAndGet();
                return;
            }
            c = counts.computeIfAbsent(kind, k -> new AtomicLong());
        }
        if (c.incrementAndGet() == 1 && e == null) {
            final String label = SelfPlay.GAME_LABEL.get();
            if (label != null) {
                stacks.put(kind, "first in " + label);
            }
        } else if (c.get() == 1) {
            final StringBuilder sb = new StringBuilder();
            final StackTraceElement[] fr = e.getStackTrace();
            for (int i = 0; i < Math.min(fr.length, FRAMES); i++) {
                sb.append(i == 0 ? "" : " < ").append(fr[i].getClassName().replaceAll(".*[.]", "")).append('.')
                        .append(fr[i].getMethodName()).append(':').append(fr[i].getLineNumber());
            }
            final String label = SelfPlay.GAME_LABEL.get();
            stacks.put(kind, sb.toString() + (label == null ? "" : " | first in " + label));
        }
    }

    /** One line per kind, most frequent first, each with its first stack. */
    void appendTo(StringBuilder sb, String indent) {
        counts.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()))
                .forEach(en -> {
                    sb.append(String.format("%sfailed x%,d: %s%n", indent, en.getValue().get(), en.getKey()));
                    final String st = stacks.get(en.getKey());
                    if (st != null) {
                        sb.append(indent).append("    at ").append(st).append(System.lineSeparator());
                    }
                });
        if (other.get() > 0) {
            sb.append(String.format("%sfailed x%,d: kinds past the first %d%n", indent, other.get(), MAX_KINDS));
        }
    }
}
