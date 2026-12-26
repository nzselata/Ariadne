package forge.azbridge;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * Every swallowed exception and every fallback to another path, counted by the site that took it, so a failure prints
 * instead of quietly taking the other path. The end-of-run readouts (SelfPlay, DraftPlay) print {@link #readout()}.
 *
 * <p>Two books. {@link #fail} is a failure: the line reads MUST be 0 unless the user names the site as acceptable.
 * {@link #expected} is a path the code takes by design in normal play (a documented "declined, Forge decides", a
 * budget cap, a torn last line after a kill); its reason is stated at the call site and it prints on its own line.
 *
 * <p>*** COUNTING NEVER CHANGES CONTROL FLOW. *** A call here only counts: it returns normally whatever happens inside,
 * draws no randomness and touches no game object, so every catch keeps doing exactly what it did. Which sites become
 * hard errors is decided by reading these counts, not here.
 *
 * <p>*** FLOW CONTROL IS NOT A FAILURE. *** A retired game is stopped by throwing through whatever is on its stack
 * ({@link GameSession.Halted}, {@link GameHaltedException}, {@link RetiredGameException}), so any broad catch on that
 * stack sees it. Those are tallied apart (the readout's "flow control" figure) and never counted at a site.
 */
public final class Failures {
    private static final int FRAMES = 8;

    private static final class Site {
        final LongAdder n = new LongAdder();
        volatile String first;
    }

    private static final ConcurrentHashMap<String, Site> FAILED = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String, Site> EXPECTED = new ConcurrentHashMap<>();
    private static final LongAdder FLOW = new LongAdder();

    /**
     * -Daz.failkinds (DIAGNOSTIC, off): each failure site's count split by what failed -- the exception's class, its
     * message's first line and the frame that threw, or the fallback's text, numbers blanked so one kind is one line --
     * printed under the FAILURES line. A site keeps only its first occurrence otherwise, which cannot say what most of
     * its count is.
     */
    private static final boolean KINDS = AzFlags.on("failkinds");
    private static final ConcurrentHashMap<String, ConcurrentHashMap<String, LongAdder>> KIND = new ConcurrentHashMap<>();

    private Failures() {
    }

    /** A swallowed exception at {@code site}: the catch goes on as before; this only counts it. */
    public static void fail(String site, Throwable e) {
        count(FAILED, site, e, null);
    }

    /** A fallback at {@code site} that is not an exception (a null plan, a cap, a table that did not load). */
    public static void fail(String site, String what) {
        count(FAILED, site, null, what);
    }

    /** A path taken by design in normal play; its reason is stated where this is called. */
    public static void expected(String site, Throwable e) {
        count(EXPECTED, site, e, null);
    }

    /** A path taken by design in normal play; its reason is stated where this is called. */
    public static void expected(String site, String what) {
        count(EXPECTED, site, null, what);
    }

    private static void count(ConcurrentHashMap<String, Site> book, String site, Throwable e, String what) {
        try {
            if (e != null && flowControl(e)) {
                FLOW.increment();
                return;
            }
            Site s = book.get(site);
            if (s == null) {
                s = book.computeIfAbsent(site, k -> new Site());
            }
            s.n.increment();
            if (KINDS && book == FAILED) {
                KIND.computeIfAbsent(site, k -> new ConcurrentHashMap<>())
                        .computeIfAbsent(kindOf(e, what), k -> new LongAdder()).increment();
            }
            if (s.first == null) {
                final String f = describe(e, what);
                synchronized (s) {
                    if (s.first == null) {
                        s.first = f;
                    }
                }
            }
        } catch (Throwable ignored) {
            // the counter itself must never be what changes a catch's outcome
        }
    }

    /**
     * Rethrows {@code e} when it is how a retired game's thread is stopped ({@link #flowControl}); returns otherwise. A
     * catch that falls back to another path or keeps its own error tally calls this first, so a game being shut down
     * ends there instead of reading as a failure of whatever search it was inside and running that search's fallback.
     * This is control flow, kept apart from counting: {@link #fail} still only counts.
     */
    static void rethrowRetired(Throwable e) {
        if (!flowControl(e)) {
            return;
        }
        if (e instanceof RuntimeException re) {
            throw re;
        }
        if (e instanceof Error er) {
            throw er;
        }
        Thread.currentThread().interrupt();                 // a checked InterruptedException: keep the thread's flag
        throw new GameSession.Halted();
    }

    /** Whether {@code e} (or what it wraps) is how a retired game's thread is stopped. */
    static boolean flowControl(Throwable e) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            if (t instanceof GameSession.Halted || t instanceof GameHaltedException || t instanceof RetiredGameException
                    || t instanceof InterruptedException) {
                return true;
            }
            if (t.getCause() == t) {
                break;
            }
        }
        return false;
    }

    /** One failure's kind for {@link #KINDS}: what failed and where it was thrown, its numbers blanked. */
    private static String kindOf(Throwable e, String what) {
        final StringBuilder sb = new StringBuilder();
        if (what != null) {
            sb.append(what.split("\n")[0]);
        }
        if (e != null) {
            Throwable root = e;
            while (root.getCause() != null && root.getCause() != root) {
                root = root.getCause();
            }
            sb.append(what == null ? "" : " | ").append(root.getClass().getSimpleName()).append(": ")
                    .append(String.valueOf(root.getMessage()).split("\n")[0]);
            final StackTraceElement[] fr = root.getStackTrace();
            if (fr != null && fr.length > 0) {
                sb.append(" | at ").append(fr[0].getClassName().replaceAll(".*[.]", "")).append('.')
                        .append(fr[0].getMethodName());
            }
        }
        final String k = sb.toString().replaceAll("[0-9]+", "N");
        return k.length() > 220 ? k.substring(0, 220) : k;
    }

    private static String describe(Throwable e, String what) {
        final StringBuilder sb = new StringBuilder();
        if (what != null) {
            sb.append(what);
        }
        if (e != null) {
            sb.append(what == null ? "" : " | ").append(e.getClass().getSimpleName()).append(": ")
                    .append(String.valueOf(e.getMessage()).split("\n")[0]);
            final StackTraceElement[] fr = e.getStackTrace();
            if (fr != null && fr.length > 0) {
                sb.append(" | at ");
                for (int i = 0; i < Math.min(fr.length, FRAMES); i++) {
                    sb.append(i == 0 ? "" : " < ").append(fr[i].getClassName().replaceAll(".*[.]", "")).append('.')
                            .append(fr[i].getMethodName()).append(':').append(fr[i].getLineNumber());
                }
            }
        }
        final String label = SelfPlay.GAME_LABEL.get();
        if (label != null) {
            sb.append(" | first in ").append(label);
        }
        return sb.toString();
    }

    /** Total failures counted (both books' flow control excluded). */
    static long failures() {
        long n = 0;
        for (Site s : FAILED.values()) {
            n += s.n.sum();
        }
        return n;
    }

    /**
     * The FAILURES line (every non-zero failure site, most frequent first), the EXPECTED line, and under each the first
     * occurrence of every site: what it was and where.
     */
    public static String readout() {
        final StringBuilder sb = new StringBuilder();
        book(sb, "FAILURES (must be 0 unless named)", FAILED);
        if (KINDS) {
            for (Map.Entry<String, ConcurrentHashMap<String, LongAdder>> site : KIND.entrySet()) {
                final java.util.List<Map.Entry<String, LongAdder>> ks = new java.util.ArrayList<>(site.getValue().entrySet());
                ks.sort((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum()));
                sb.append("  FAILKINDS ").append(site.getKey()).append(" (").append(ks.size()).append(" kinds):")
                        .append(System.lineSeparator());
                for (int i = 0; i < Math.min(15, ks.size()); i++) {
                    sb.append(String.format("    %,7d  %s%n", ks.get(i).getValue().sum(), ks.get(i).getKey()));
                }
            }
        }
        book(sb, "EXPECTED FALLBACKS (taken by design; each one's reason is stated at its site)", EXPECTED);
        sb.append(String.format("  flow control caught at these sites, not counted (a retired game stopping): %,d",
                FLOW.sum()));
        return sb.toString();
    }

    private static void book(StringBuilder sb, String title, ConcurrentHashMap<String, Site> m) {
        final java.util.List<Map.Entry<String, Site>> es = new java.util.ArrayList<>(m.entrySet());
        es.removeIf(x -> x.getValue().n.sum() == 0);
        es.sort((a, b) -> {
            final int c = Long.compare(b.getValue().n.sum(), a.getValue().n.sum());
            return c != 0 ? c : a.getKey().compareTo(b.getKey());
        });
        sb.append(title).append(':');
        if (es.isEmpty()) {
            sb.append(" none");
        }
        for (Map.Entry<String, Site> x : es) {
            sb.append(' ').append(x.getKey()).append('=').append(x.getValue().n.sum());
        }
        sb.append(System.lineSeparator());
        for (Map.Entry<String, Site> x : es) {
            sb.append("    first ").append(x.getKey()).append(": ").append(x.getValue().first)
                    .append(System.lineSeparator());
        }
    }
}
