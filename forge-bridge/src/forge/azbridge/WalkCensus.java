package forge.azbridge;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * -Daz.walkcensus: the walk counter. The design rule is that state is maintained by typed deltas and read per question,
 * so the work a question or a change does grows with what changed, never with a zone, the board or a table. Exactness
 * and the audits pass a cache or a walk exactly as they pass maintained state; this is the check that does not.
 *
 * <p>A VISIT is one card handed out by a whole-zone read (Zone.getCards, Zone.iterator, Game's memoised zone views) or one
 * entry handed out by a loop over a maintained table (zone-index carrier lists, statics entries, trigger tables, mana
 * entries, presence entries: {@link #table}). Every visit is charged EXACTLY to the scope it runs in -- the innermost of
 * the engine entry points that {@link #enter} tags (enumeration, options, copy, SBA, statics, trigger reset and dispatch,
 * combat declarations, the mana table) or OTHER -- so nothing hides by being untagged. Where it came from is sampled by
 * weight: each time a thread accumulates {@link #SAMPLE} visits, the first frames outside the collection plumbing are
 * recorded with that weight. The readout sets the visits beside the scope's entries and the typed deltas emitted, so a
 * path whose visits do not come from the cards its changes named shows as a number with the line it came from.
 */
public final class WalkCensus {
    public static final boolean ON = AzFlags.on("walkcensus");
    /** How many call frames name a site (more tell a shared helper's callers apart). */
    static final int FRAMES = 3;
    private static final int SAMPLE = 256;

    public static final int OTHER = 0, ENUM = 1, OPTIONS = 2, COPY = 3, SBA = 4, STATICS = 5, TRIG_RESET = 6,
            TRIG_RUN = 7, COMBAT = 8, MANA = 9;
    private static final String[] NAMES = {"other", "enumeration", "options", "copy", "SBA", "statics", "trigger reset",
            "trigger dispatch", "combat declarations", "mana table"};
    private static final int N = NAMES.length;

    private static final ThreadLocal<int[]> CUR = ThreadLocal.withInitial(() -> new int[1]);
    /** Visits a thread has accumulated since its last site sample. */
    private static final ThreadLocal<long[]> ACC = ThreadLocal.withInitial(() -> new long[1]);
    private static final LongAdder[] ZONE = adders(), TABLE = adders(), ENTRIES = adders();
    private static final ConcurrentHashMap<String, LongAdder> SITES = new ConcurrentHashMap<>();

    private WalkCensus() {
    }

    private static LongAdder[] adders() {
        final LongAdder[] a = new LongAdder[N];
        for (int i = 0; i < N; i++) {
            a[i] = new LongAdder();
        }
        return a;
    }

    /** Opens scope {@code k} on this thread; returns what to hand {@link #exit}. */
    public static int enter(int k) {
        if (!ON) {
            return 0;
        }
        final int[] c = CUR.get();
        final int prev = c[0];
        c[0] = k;
        ENTRIES[k].increment();
        return prev;
    }

    public static void exit(int prev) {
        if (ON) {
            CUR.get()[0] = prev;
        }
    }

    private static boolean plumbing(String cls) {
        return cls.startsWith("forge.game.zone.") || cls.equals("forge.game.player.Player")
                || cls.equals("forge.game.player.PlayerCollection") || cls.equals("forge.game.Game")
                || cls.startsWith("forge.game.card.CardCollection") || cls.equals("forge.game.card.CardLists")
                || cls.startsWith("forge.util.") || cls.equals("forge.azbridge.WalkCensus") || cls.startsWith("java.")
                || cls.startsWith("com.google.") || cls.startsWith("jdk.");
    }

    /** A whole-zone read handed out {@code n} cards. */
    public static void walked(String zone, int n) {
        if (!ON || n == 0) {
            return;
        }
        final int k = CUR.get()[0];
        ZONE[k].add(n);
        sample(k, "zone " + zone, n);
    }

    /** A loop over a maintained table visited {@code n} entries. */
    public static void table(String what, int n) {
        if (!ON || n <= 0) {
            return;
        }
        final int k = CUR.get()[0];
        TABLE[k].add(n);
        sample(k, "table " + what, n);
    }

    private static void sample(int k, String what, long n) {
        final long[] acc = ACC.get();
        acc[0] += n;
        if (acc[0] < SAMPLE) {
            return;
        }
        final long w = acc[0];
        acc[0] = 0;
        final String site = StackWalker.getInstance().walk(s -> s.filter(f -> !plumbing(f.getClassName())).limit(FRAMES)
                .map(f -> f.getClassName().substring(f.getClassName().lastIndexOf('.') + 1) + "." + f.getMethodName() + ":"
                        + f.getLineNumber())
                .collect(java.util.stream.Collectors.joining(" <- ")));
        SITES.computeIfAbsent(NAMES[k] + " | " + what + " @ " + site, x -> new LongAdder()).add(w);
    }

    public static String report() {
        long zone = 0, table = 0;
        for (int i = 0; i < N; i++) {
            zone += ZONE[i].sum();
            table += TABLE[i].sum();
        }
        final StringBuilder sb = new StringBuilder(String.format("WALK CENSUS (-Daz.walkcensus): %,d visits = %,d cards from "
                + "whole-zone reads + %,d maintained-table entries; %,d typed deltas emitted in the same run "
                + "(the goal: visits only of what the changes named)", zone + table, zone, table, Deltas.EMITTED.sum()));
        for (int i = 0; i < N; i++) {
            final long z = ZONE[i].sum(), t = TABLE[i].sum(), e = ENTRIES[i].sum();
            if (z + t == 0 && e == 0) {
                continue;
            }
            sb.append(String.format("%n  %-20s %,14d visits (zone %,d, table %,d) over %,d entries = %,.1f per entry", NAMES[i],
                    z + t, z, t, e, e == 0 ? 0.0 : (z + t) / (double) e));
        }
        if (forge.game.Game.AZ_CARD_STATE_AUDIT) {
            sb.append(String.format("%n  getCardState audit (-Daz.cardstateaudit): %,d compared, %,d mismatches (MUST be 0)",
                    forge.game.Game.AZ_CS_AUDITED.get(), forge.game.Game.AZ_CS_MISMATCH.get()));
        }
        sb.append(String.format("%n  top sites (sampled by weight, est. visits):"));
        SITES.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(60)
                .forEach(e -> sb.append(String.format("%n  %,12d  %s", e.getValue().sum(), e.getKey())));
        return sb.toString();
    }
}
