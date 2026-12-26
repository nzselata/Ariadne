package forge.azbridge;

import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * -Daz.trace=sampler: an in-process sampling profiler for the game threads (JFR cannot attach to the project runtime).
 * A daemon thread takes every game thread's stack each MS milliseconds and counts, per sample: the bucket the game
 * thread was in (first match, innermost bucket wins: the combat solver, our decision, Forge's enumeration of legal
 * moves, applying a move, resolving the stack, state-based actions, a static sweep, other phase work), the top frame
 * (self time), and every distinct method on the stack (inclusive time), overall and per bucket. Thread.getStackTrace
 * samples at safepoints, so short methods between safepoints are attributed to their callers; read it for where the
 * time is, not for exact shares of tiny methods.
 *
 * <p>-Daz.lkitally: every outermost LKI copy counts its caller (the first frames outside the copier and the zone copy).
 */
public final class Sampler {
    private Sampler() {
    }

    public static final int MS = AzFlags.on("sampler") ? 1 : 0;
    public static final boolean LKI_TALLY = AzFlags.on("lkitally");

    private static final String[][] BUCKETS = {
            {"combat solver", "forge.azbridge.CombatSolver.", "forge.azbridge.CombatRollout."},
            {"decide (ours: encode, net, scoring)", "forge.azbridge.NetAgent.decide"},
            {"enumerate legal moves (Forge)", "forge.azbridge.ExternalController.chooseSpellAbilityToPlay"},
            {"apply the move", "forge.game.spellability.SpellAbility.", "forge.game.player.PlaySpellAbility",
                    "forge.ai.ComputerUtil.handlePlayingSpellAbility", "forge.game.GameAction.playSpellAbility"},
            {"resolve the stack", "forge.game.zone.MagicStack.resolveStack"},
            {"state-based actions", "forge.game.GameAction.checkStateEffects"},
            {"static sweep", "forge.game.GameAction.checkStaticAbilities"},
            {"phase advance (other)", "forge.game.phase.PhaseHandler.onPhaseBegin", "forge.game.phase.PhaseHandler.azOnPhaseBegin",
                    "forge.game.phase.PhaseHandler.onPhaseEnd"},
    };

    private static final Map<String, LongAdder> BUCKET = new ConcurrentHashMap<>();
    private static final Map<String, Map<String, LongAdder>> INCL = new ConcurrentHashMap<>();
    private static final Map<String, Map<String, LongAdder>> SELF = new ConcurrentHashMap<>();
    private static final AtomicLong SAMPLES = new AtomicLong();
    private static volatile boolean started;

    public static synchronized void start() {
        if (MS <= 0 || started) {
            return;
        }
        started = true;
        final Thread t = new Thread(() -> {
            while (true) {
                try {
                    Thread.sleep(MS);
                } catch (InterruptedException e) {
                    return;
                }
                for (final Map.Entry<Thread, StackTraceElement[]> e : Thread.getAllStackTraces().entrySet()) {
                    if (e.getKey().getName().startsWith("forge-game-") && e.getValue().length > 0) {
                        record(e.getValue());
                    }
                }
            }
        }, "az-sampler");
        t.setDaemon(true);
        t.start();
    }

    private static String name(StackTraceElement f) {
        return f.getClassName() + "." + f.getMethodName();
    }

    private static void record(StackTraceElement[] st) {
        SAMPLES.incrementAndGet();
        String bucket = "other";
        outer:
        for (final StackTraceElement f : st) {   // innermost first
            final String n = name(f);
            for (final String[] b : BUCKETS) {
                for (int i = 1; i < b.length; i++) {
                    if (n.startsWith(b[i])) {
                        bucket = b[0];
                        break outer;
                    }
                }
            }
        }
        BUCKET.computeIfAbsent(bucket, k -> new LongAdder()).increment();
        final String self = name(st[0]);
        SELF.computeIfAbsent(bucket, k -> new ConcurrentHashMap<>()).computeIfAbsent(self, k -> new LongAdder()).increment();
        SELF.computeIfAbsent("ALL", k -> new ConcurrentHashMap<>()).computeIfAbsent(self, k -> new LongAdder()).increment();
        final Set<String> seen = new HashSet<>();
        for (final StackTraceElement f : st) {
            final String n = name(f);
            if ((n.startsWith("forge.") || n.startsWith("java.util.")) && seen.add(n)) {
                INCL.computeIfAbsent(bucket, k -> new ConcurrentHashMap<>()).computeIfAbsent(n, k -> new LongAdder()).increment();
            }
        }
    }

    // ---- LKI copies by caller ----
    private static final Map<String, LongAdder> LKI = new ConcurrentHashMap<>();
    private static final StackWalker WALKER = StackWalker.getInstance();

    public static void lkiCaller() {
        final java.util.List<String> fs = WALKER.walk(s -> s.map(f -> f.getClassName() + "." + f.getMethodName())
                .filter(f -> !f.startsWith("forge.azbridge.Sampler") && !f.startsWith("forge.game.card.CardCopyService")
                        && !f.startsWith("forge.game.zone.Zone.") && !f.startsWith("forge.game.zone.PlayerZone")
                        && !f.startsWith("forge.game.Game.azCopyLastState"))
                .limit(9).map(f -> f.replace("forge.game.", "").replace("forge.azbridge.", "az."))
                .collect(java.util.stream.Collectors.toList()));
        // a copy for casting under another controller: keep enough frames to reach who asked
        final int n = !fs.isEmpty() && fs.get(0).contains("canPlayFromHost") ? fs.size() : Math.min(3, fs.size());
        final String c = String.join(" < ", fs.subList(0, n));
        LKI.computeIfAbsent(c, k -> new LongAdder()).increment();
    }

    private static void top(StringBuilder sb, String title, Map<String, LongAdder> m, long total, int n) {
        if (m == null) {
            return;
        }
        sb.append(title).append(System.lineSeparator());
        m.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(n)
                .forEach(e -> sb.append(String.format("      %5.1f%%  %s%n", 100.0 * e.getValue().sum() / Math.max(1, total),
                        e.getKey().replace("forge.game.", "").replace("forge.azbridge.", "az."))));
    }

    public static String report() {
        final StringBuilder sb = new StringBuilder();
        if (MS > 0) {
            final long total = SAMPLES.get();
            sb.append(String.format("SAMPLER (-Daz.trace=sampler=%d ms): %,d samples of the game threads%n", MS, total));
            BUCKET.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum()))
                    .forEach(e -> sb.append(String.format("  %5.1f%%  %s%n", 100.0 * e.getValue().sum() / Math.max(1, total), e.getKey())));
            top(sb, "  self time, all buckets (top frame):", SELF.get("ALL"), total, 30);
            for (final String b : new String[]{"enumerate legal moves (Forge)", "apply the move", "resolve the stack",
                    "state-based actions", "phase advance (other)", "other"}) {
                final LongAdder bc = BUCKET.get(b);
                if (bc == null) {
                    continue;
                }
                top(sb, "  [" + b + "] inclusive, % of ALL samples:", INCL.get(b), total, 25);
                top(sb, "  [" + b + "] self, % of ALL samples:", SELF.get(b), total, 15);
            }
        }
        if (LKI_TALLY) {
            final long n = LKI.values().stream().mapToLong(LongAdder::sum).sum();
            sb.append(String.format("LKI COPIES BY CALLER (-Daz.lkitally): %,d outermost copies%n", n));
            LKI.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(30)
                    .forEach(e -> sb.append(String.format("  %,10d  %5.1f%%  %s%n", e.getValue().sum(),
                            100.0 * e.getValue().sum() / Math.max(1, n), e.getKey())));
        }
        return sb.toString();
    }
}
