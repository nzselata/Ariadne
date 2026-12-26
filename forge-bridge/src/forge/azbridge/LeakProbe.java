package forge.azbridge;

import forge.game.Game;

import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Are finished games being RETAINED, and by which cache?
 *
 * <p>Every Game GameSession creates is registered here WEAKLY. At the end of a serve-mode
 * generation {@link #report} forces a GC and counts the ones still reachable: with no game running,
 * that number must be zero, and it is written into done.properties so the loop journal carries it
 * every generation -- a guard, not a one-off investigation.
 *
 * <p>With {@code -Daz.leakprobe} it also BISECTS: clears each static cache in turn, re-collects,
 * and prints how many games survive after each. The first clear that drops the count names the
 * holder. A leak here shows up as a heap that stays full after a full GC, millions of GameLogEntry
 * and CombatView objects live, and throughput collapsing over a long serve loop.
 */
public final class LeakProbe {
    private static final boolean BISECT = AzFlags.on("leakprobe");
    private static final List<WeakReference<Game>> GAMES = new ArrayList<>();

    private LeakProbe() {
    }

    static void track(Game g) {
        if (g == null) {
            return;
        }
        synchronized (GAMES) {
            GAMES.add(new WeakReference<>(g));
        }
    }

    /** Games still reachable; prunes the collected ones. */
    static int alive() {
        synchronized (GAMES) {
            GAMES.removeIf(r -> r.get() == null);
            return GAMES.size();
        }
    }

    private static int collect() {
        for (int i = 0; i < 3; i++) {
            System.gc();
            try {
                Thread.sleep(50);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        return alive();
    }

    private static Map<String, Runnable> clearers() {
        final Map<String, Runnable> m = new LinkedHashMap<>();
        m.put("CloneMarks", CloneMarks::azClear);
        m.put("EnumScope", EnumScope::azClear);
        m.put("HiddenZoneGate", HiddenZoneGate::azClear);
        m.put("PairMemo", PairMemo::azClear);
        m.put("ComputerUtil.AZ_BOARD", forge.ai.ComputerUtil::azClear);
        m.put("CardCopyService.AZ_LKI_SEEN", forge.game.card.CardCopyService::azClear);
        return m;
    }

    /**
     * End of a serve-mode generation, with NO game running: count the games the caches still
     * pin, then clear every cache and count again. Returns {before, after}.
     *
     * <p>Clearing is safe here -- every per-game entry belongs to a finished game -- and it is the
     * backstop the structural fixes cannot be: a cache added later with the same value-reaches-key
     * shape pins games only until the generation ends, and shows up as a nonzero BEFORE in the
     * journal instead of as a heap that fills over a night. A nonzero AFTER is a holder outside
     * every cache listed in {@link #clearers}; find it before trusting a long run.
     *
     * <p>With -Daz.leakprobe the clears run one at a time with a GC between, naming the holder.
     *
     * <p>Returns {before, after, threads}: the third is the game/eval threads still alive, which
     * is the signature of the 2026-09-11 second holder (an abandoned game that KEPT PLAYING) --
     * live_games alone can read small while such a thread runs. DraftPlay reads [0] and [1];
     * SelfPlay journals all three.
     */
    static int[] report(java.io.PrintStream out) {
        final int before = collect();
        final long threads = Thread.getAllStackTraces().keySet().stream()
                .filter(t -> t.getName().startsWith("forge-game-") || t.getName().startsWith("Game AI Eval"))
                .count();
        out.printf("[leak] %d games still reachable after GC with none running; %d game/eval threads alive%n",
                before, threads);
        int n = before;
        for (final Map.Entry<String, Runnable> e : clearers().entrySet()) {
            e.getValue().run();
            if (BISECT && before > 0) {
                final int m = collect();
                out.printf("[leak]   after clearing %-32s %d reachable (%+d)%n", e.getKey(), m, m - n);
                n = m;
            }
        }
        if (!BISECT && before > 0) {
            n = collect();
        }
        out.printf("[leak] after clearing every cache: %d reachable%n", n);
        out.flush();
        return new int[]{before, n, (int) threads};
    }
}
