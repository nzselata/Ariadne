package forge.azbridge;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;

/**
 * *** mustBlockAnAttacker, ONCE PER BLOCKER PER ATTACK OPTION. ***
 *
 * <p>{@code CombatUtil.canBlock(attacker, blocker, combat)} ends with
 * {@code mustBlockAnAttacker(blocker, combat, null)} -- "is this blocker required to block something else". It does
 * not depend on the ATTACKER, but it is called once per (attacker, blocker) pair and itself loops over every attacker
 * (calling canBlock, and through it getBlockCost) for each one. On a stalled token board that was a large share of
 * the whole game: the combat solver asks block legality for every pair, for each of up to 128 attack options.
 *
 * <p>*** SCOPED, NOT GLOBAL. *** The answer changes with the combat, so the memo is live only while
 * {@link #begin} is in force: the solver's enumeration of ONE attack option, where the attackers are fixed and no
 * blocks are assigned. {@link #suspend}/{@link #resume} bracket the band predictions, which DO assign blockers
 * temporarily. Off by default outside that window, so Forge's own AI is unaffected. Every {@link #AUDIT}-th hit is
 * recomputed and compared; a mismatch is counted, logged and the fresh answer used.
 */
public final class LureMemo {

    // The sampling audit is opt-in (-Daz.audit=lurememoaudit), as every other memo's is.
    static final int AUDIT = AzFlags.on("lurememoaudit") ? 64 : 0;
    public static final AtomicLong HITS = new AtomicLong();
    public static final AtomicLong MISSES = new AtomicLong();
    public static final AtomicLong AUDITED = new AtomicLong();
    public static final AtomicLong MISMATCH = new AtomicLong();
    private static final AtomicLong LOG_LEFT = new AtomicLong(10);

    private static final class Scope {
        final Map<Integer, Boolean> byBlocker = new HashMap<>();
        final Map<Integer, Boolean> canBeBlocked = new HashMap<>();
        final Map<Integer, Boolean> fits = new HashMap<>();
        int suspended;
        long hits;
    }

    private static final ThreadLocal<Scope> SCOPE = new ThreadLocal<>();
    /**
     * Blockers that must block NOTHING when every eligible attacker attacks. The requirement can only come from an
     * attacker, so it is MONOTONE in the attacker set: false with all of them is false for every subset. Set once per
     * declaration, and it removes the per-option recomputation entirely on a board with no lure effects.
     */
    private static final ThreadLocal<java.util.Set<Integer>> NEVER = new ThreadLocal<>();

    public static void beginDeclaration(java.util.Set<Integer> neverMustBlock) {
        NEVER.set(neverMustBlock);
    }

    public static void endDeclaration() {
        NEVER.remove();
    }

    /**
     * Outside the solver's window: the same two answers held by the game's ambient scope, keyed by the
     * combat object (a hypothetical one included) and the defender. The scope is replaced when the game's state key
     * moves, and every Combat assignment moves it, so an entry never outlives the attackers and blocks it was asked
     * about.
     */
    public static boolean canBeBlocked(forge.game.card.Card attacker, Object combat, Object defender, BooleanSupplier fresh) {
        if (SCOPE.get() != null || attacker == null) {
            return canBeBlocked(attacker == null ? -1 : attacker.getId(), fresh);
        }
        final Map<Integer, Boolean> m = EnumScope.memo(attacker.getGame(), "lureCanBeBlocked", combat, defender, HashMap::new);
        return ambient(m, attacker.getId(), fresh);
    }

    public static boolean mustBlock(forge.game.card.Card blocker, Object combat, BooleanSupplier fresh) {
        if (SCOPE.get() != null || blocker == null) {
            return mustBlock(blocker == null ? -1 : blocker.getId(), fresh);
        }
        final Map<Integer, Boolean> m = EnumScope.memo(blocker.getGame(), "lureMustBlock", combat, null, HashMap::new);
        return ambient(m, blocker.getId(), fresh);
    }

    private static boolean ambient(Map<Integer, Boolean> m, int id, BooleanSupplier fresh) {
        if (m == null) {
            return fresh.getAsBoolean();
        }
        final Boolean hit = m.get(id);
        if (hit != null) {
            HITS.incrementAndGet();
            if (AUDIT <= 0 || HITS.get() % AUDIT != 0) {
                return hit;
            }
            final boolean v = fresh.getAsBoolean();
            AUDITED.incrementAndGet();
            if (hit != v) {
                MISMATCH.incrementAndGet();
                if (LOG_LEFT.getAndDecrement() > 0) {
                    System.out.println("[lurememo] MISMATCH (ambient) " + id + ": memo " + hit + " fresh " + v);
                }
            }
            return v;
        }
        MISSES.incrementAndGet();
        final boolean v = fresh.getAsBoolean();
        m.put(id, v);
        return v;
    }

    /** canBeBlocked(attacker, combat, defender): fixed while the attackers are, like the lure answer. */
    public static boolean canBeBlocked(int attackerId, BooleanSupplier fresh) {
        final Scope s = SCOPE.get();
        if (s == null || s.suspended > 0) {
            return fresh.getAsBoolean();
        }
        final Boolean hit = s.canBeBlocked.get(attackerId);
        if (hit != null) {
            HITS.incrementAndGet();
            if (AUDIT <= 0 || s.hits++ % AUDIT != 0) {
                return hit;
            }
        } else {
            MISSES.incrementAndGet();
        }
        final boolean v = fresh.getAsBoolean();
        if (hit != null) {
            AUDITED.incrementAndGet();
            if (hit != v) {
                MISMATCH.incrementAndGet();
                if (LOG_LEFT.getAndDecrement() > 0) {
                    System.out.println("[lurememo] MISMATCH canBeBlocked " + attackerId + ": memo " + hit + " fresh " + v);
                }
            }
        }
        s.canBeBlocked.put(attackerId, v);
        return v;
    }

    private LureMemo() {
    }

    /** Start a window in which (attackers, blocks) do not change. */
    public static void begin() {
        SCOPE.set(new Scope());
    }

    public static void end() {
        SCOPE.remove();
    }

    /** Around anything that mutates the combat inside the window (band predictions assign blockers, then restore). */
    public static void suspend() {
        final Scope s = SCOPE.get();
        if (s != null) {
            s.suspended++;
        }
    }

    public static void resume() {
        final Scope s = SCOPE.get();
        if (s != null) {
            s.suspended--;
        }
    }

    /**
     * CombatUtil.canBlock(blocker, combat)'s combat part -- room for another block, the block-count
     * restriction -- once per blocker in the window, where no blocks are assigned (band predictions suspend it). It was
     * recomputed for every (attacker, blocker) pair, though it never reads the attacker.
     */
    public static boolean fits(forge.game.card.Card blocker, BooleanSupplier fresh) {
        final Scope s = SCOPE.get();
        if (s == null || s.suspended > 0 || blocker == null) {
            return fresh.getAsBoolean();
        }
        final Boolean hit = s.fits.get(blocker.getId());
        if (hit != null) {
            HITS.incrementAndGet();
            if (AUDIT <= 0 || s.hits++ % AUDIT != 0) {
                return hit;
            }
        } else {
            MISSES.incrementAndGet();
        }
        final boolean v = fresh.getAsBoolean();
        if (hit != null) {
            AUDITED.incrementAndGet();
            if (hit != v) {
                MISMATCH.incrementAndGet();
                if (LOG_LEFT.getAndDecrement() > 0) {
                    System.out.println("[lurememo] MISMATCH fits " + blocker.getId() + ": memo " + hit + " fresh " + v);
                }
            }
        }
        s.fits.put(blocker.getId(), v);
        return v;
    }

    /** The memoised answer for this blocker in the current window, or {@code fresh} when there is none. */
    public static boolean mustBlock(int blockerId, BooleanSupplier fresh) {
        final Scope s = SCOPE.get();
        if (s == null || s.suspended > 0) {
            return fresh.getAsBoolean();
        }
        final java.util.Set<Integer> never = NEVER.get();
        if (never != null && never.contains(blockerId)) {
            HITS.incrementAndGet();
            if (AUDIT <= 0 || s.hits++ % AUDIT != 0) {
                return false;
            }
            final boolean v0 = fresh.getAsBoolean();
            AUDITED.incrementAndGet();
            if (v0) {
                MISMATCH.incrementAndGet();
                if (LOG_LEFT.getAndDecrement() > 0) {
                    System.out.println("[lurememo] MISMATCH never-must-block " + blockerId + ": fresh true");
                }
            }
            return v0;
        }
        final Boolean hit = s.byBlocker.get(blockerId);
        if (hit != null) {
            HITS.incrementAndGet();
            if (AUDIT <= 0 || s.hits++ % AUDIT != 0) {
                return hit;
            }
        } else {
            MISSES.incrementAndGet();
        }
        final boolean v = fresh.getAsBoolean();
        if (hit != null) {
            AUDITED.incrementAndGet();
            if (hit != v) {
                MISMATCH.incrementAndGet();
                if (LOG_LEFT.getAndDecrement() > 0) {
                    System.out.println("[lurememo] MISMATCH blocker " + blockerId + ": memo " + hit + " fresh " + v);
                }
            }
        }
        s.byBlocker.put(blockerId, v);
        return v;
    }

    public static String readout() {
        return String.format("LURE MEMO: %,d hits, %,d misses, %,d audited, %,d MISMATCHED",
                HITS.get(), MISSES.get(), AUDITED.get(), MISMATCH.get());
    }
}
