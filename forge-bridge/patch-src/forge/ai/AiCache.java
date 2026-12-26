/*
 * AZ BRIDGE PATCH FILE.
 * Upstream Forge's own AiCache, copied VERBATIM from the Card-Forge/forge source tree at
 * C:/Users/Nadav/Documents/forge-src (tree HEAD fdc720c6ff) and carrying one change, marked by
 * "AZ BRIDGE PATCH" banners: the map is per GAME rather than per JVM (upstream's static dataMap is gone).
 *
 * TO RE-SYNC after a Forge upgrade: copy the upstream file over this one, re-apply the banner-marked
 * blocks, update the commit hash above.
 */
package forge.ai;

import com.google.common.collect.ArrayListMultimap;
import com.google.common.collect.Lists;
import com.google.common.collect.Multimap;
import com.google.common.collect.Multimaps;

import java.util.Arrays;
import java.util.List;
import java.util.function.BiFunction;
import java.util.function.Supplier;

public class AiCache {

    // AZ BRIDGE PATCH: per-game AiCache, storing result + args as vector. ----------------------
    // *** UPSTREAM ASSUMES ONE GAME PER JVM; THE HARNESS RUNS EIGHT. *** Upstream's dataMap is a single
    // static map, and AiController.chooseSpellAbilityToPlay opens with AiCache.clear() -- so every
    // game's decision start wiped the cache for the other seven mid-thought, and every lookup took
    // one lock shared by all game and "Game AI Eval" threads and copied the key's entry list first.
    // The cached functions are the expensive ones: evaluateBoardPosition and aiLifeInDanger both
    // run predictNextCombatsRemainingLife, and evaluateBoardPosition's UNCACHED body dominated
    // CPU in the slowest games (per-game JFR attribution) and was minor in the rest. Keys are
    // Player identities, so games never read each other's values; they only destroyed them.
    //
    // Here each game thread binds a fresh map when it starts (GameSession) and
    // Forge's per-decision eval threads SHARE their game's map (childValue returns the parent's):
    // they are working on that same decision, and the game thread is blocked while they do. clear()
    // then clears only the calling game's map -- exactly upstream's single-game semantics.
    // -Daz.aicacheaudit recomputes every hit fresh and counts disagreements.
    private static final boolean AZ_AUDIT = forge.azbridge.AzFlags.on("aicacheaudit");
    private static final InheritableThreadLocal<Multimap<String, List<Object>>> AZ_MAP =
            new InheritableThreadLocal<>() {
                @Override
                protected Multimap<String, List<Object>> initialValue() {
                    return Multimaps.synchronizedMultimap(ArrayListMultimap.create());
                }

                @Override
                protected Multimap<String, List<Object>> childValue(Multimap<String, List<Object>> parent) {
                    return parent;
                }
            };
    /** While an audit recomputes, nested lookups must bypass the cache or the value is not fresh. */
    private static final ThreadLocal<Boolean> AZ_AUDITING = ThreadLocal.withInitial(() -> false);
    public static final java.util.concurrent.atomic.AtomicLong AZ_HITS = new java.util.concurrent.atomic.AtomicLong();
    /** Per key: [hits, misses, nanos spent computing misses]. The keys differ wildly in cost. */
    public static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLongArray> AZ_BY_KEY =
            new java.util.concurrent.ConcurrentHashMap<>();
    private static java.util.concurrent.atomic.AtomicLongArray azKey(String k) {
        return AZ_BY_KEY.computeIfAbsent(k, x -> new java.util.concurrent.atomic.AtomicLongArray(3));
    }
    public static final java.util.concurrent.atomic.AtomicLong AZ_MISSES = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_AUDITED = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_STALE = new java.util.concurrent.atomic.AtomicLong();

    /** Called first thing on each game thread: that game's own, empty cache. */
    public static void azBindFreshForThisGame() {
        AZ_MAP.set(Multimaps.synchronizedMultimap(ArrayListMultimap.create()));
    }

    private static Multimap<String, List<Object>> azMap() {
        return AZ_MAP.get();
    }
    // ----------------------------------------------------------------------------------------------

    public static boolean identity(Object a, Object b) {
        return a == b;
    }

    // the cache is global for calculations that can be shared between games
    // but that also means unwanted collisions need to be considered:
    // for that you can pass Functions that compare the args
    public static <T> T getCached(String key, Supplier<T> func, List<BiFunction<Object, Object, Boolean>> argsCheck, Object... args) {
        // TODO would like a good strategy to derive default key, but there's no clean way to obtain the method name
        if (AZ_AUDITING.get()) {
            return func.get();                              // AZ BRIDGE PATCH: fresh, for the audit
        }
        final Multimap<String, List<Object>> dataMap = azMap();   // AZ BRIDGE PATCH
        for (List<Object> cached : Lists.newArrayList(dataMap.get(key))) {
            boolean hit = true;
            for (int i = 0; i < args.length; i++) {
                BiFunction<Object, Object, Boolean> checker = argsCheck == null ? Object::equals : argsCheck.get(i);
                if (!checker.apply(args[i], cached.get(i + 1))) {
                    hit = false;
                    break;
                }
            }
            if (hit) {
                AZ_HITS.incrementAndGet();                  // AZ BRIDGE PATCH
                azKey(key).incrementAndGet(0);
                if (AZ_AUDIT) {
                    AZ_AUDITED.incrementAndGet();
                    AZ_AUDITING.set(true);
                    final T fresh;
                    try {
                        fresh = func.get();
                    } finally {
                        AZ_AUDITING.set(false);
                    }
                    if (!java.util.Objects.equals(fresh, cached.get(0))
                            && AZ_STALE.incrementAndGet() <= 20) {
                        System.out.println("[aicacheaudit] STALE " + key + " on "
                                + Thread.currentThread().getName() + ": cached=" + cached.get(0)
                                + " fresh=" + fresh);
                    }
                }
                return (T) cached.get(0);
            }
        }
        AZ_MISSES.incrementAndGet();                        // AZ BRIDGE PATCH
        final long azT0 = System.nanoTime();
        T result = func.get();
        azKey(key).incrementAndGet(1);
        azKey(key).addAndGet(2, System.nanoTime() - azT0);
        List<Object> cached = Lists.newArrayList(result);
        cached.addAll(Arrays.asList(args));
        dataMap.put(key, cached);
        return result;
    }

    public static void clear() {
        azMap().clear();                                    // AZ BRIDGE PATCH: this game's only
    }
}
