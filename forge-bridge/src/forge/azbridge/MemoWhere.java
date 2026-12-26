package forge.azbridge;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;
import java.util.stream.Collectors;

/**
 * -Daz.memowhere (DIAGNOSTIC, off): where do the combat memos' BYPASSED calls come from? Every 64th bypass on a thread
 * walks the stack and counts its call site (the nearest frames above the memo plus the first frame of ours), so a
 * memo that is bypassed can be traced to the code that asks outside a scope. A per-thread counter, not a random draw:
 * the game's RNG is never touched, so a diagnostic run plays the same games.
 */
public final class MemoWhere {
    public static final boolean ON = AzFlags.on("memowhere");
    private static final Map<String, LongAdder> SITES = new ConcurrentHashMap<>();
    private static final ThreadLocal<int[]> TICK = ThreadLocal.withInitial(() -> new int[1]);
    private static final StackWalker WALKER = StackWalker.getInstance();

    private MemoWhere() {
    }

    public static void bypassed(String memo, String why) {
        if (!ON || (++TICK.get()[0] & 63) != 0) {
            return;
        }
        final String site = WALKER.walk(s -> s
                .map(f -> f.getClassName().replace("forge.azbridge.", "").replaceAll(".*\\.", "") + "." + f.getMethodName())
                .filter(n -> !n.startsWith("MemoWhere.") && !n.startsWith("PairMemo.")
                        && !n.contains("lambda$"))
                .limit(5)
                .collect(Collectors.joining(" < ")));
        final String ours = WALKER.walk(s -> s
                .filter(f -> f.getClassName().startsWith("forge.azbridge.") && !f.getClassName().endsWith("MemoWhere")
                        && !f.getClassName().endsWith("PairMemo"))
                .map(f -> f.getClassName().replace("forge.azbridge.", "") + "." + f.getMethodName())
                .findFirst().orElse("-"));
        SITES.computeIfAbsent(memo + " [" + why + "] ours=" + ours + " | " + site, k -> new LongAdder()).increment();
    }

    public static String report() {
        if (!ON) {
            return "";
        }
        final StringBuilder sb = new StringBuilder("  MEMO BYPASS SITES (1 in 64 sampled, top 25):\n");
        SITES.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(25)
                .forEach(e -> sb.append(String.format("    %,8d  %s%n", e.getValue().sum() * 64, e.getKey())));
        return sb.toString();
    }
}
