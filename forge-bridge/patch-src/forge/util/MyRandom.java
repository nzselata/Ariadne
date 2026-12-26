/*
 * Forge: Play Magic: the Gathering.
 * Copyright (C) 2011  Forge Team
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package forge.util;

import java.security.SecureRandom;
import java.util.Random;

/**
 * <p>
 * MyRandom class.<br>
 * Preferably all Random numbers should be retrieved using this wrapper class
 * </p>
 * 
 * @author Forge
 * @version $Id$
 */
public class MyRandom {
    /**
     * *** PER THREAD, BECAUSE THE DRAW SEQUENCE IS THE DETERMINISM GUARANTEE. ***
     *
     * <p>Stock is one JVM-global {@code Random}. Single-threaded that is fine, and
     * {@code GameSession} relies on it: it calls {@code setRandom(new Random(librarySeed))} once
     * per game so a seed reproduces a shuffle exactly.
     *
     * <p>With N game threads in one JVM that breaks twice over. The assignment RACES -- one
     * thread's seed overwrites another's and both then draw from whichever won -- and even without
     * the race the draws INTERLEAVE, so each game's shuffle would depend on the timing of the
     * others. {@code Random} is internally thread-safe, so neither failure corrupts anything; they
     * just make the corpus non-reproducible, silently.
     *
     * <p>That matters more here than performance would. A clean same-seed run being EXACTLY
     * deterministic is what lets a column-by-column corpus diff stand as a complete statement about
     * whether a change altered play -- the verification this project leans on hardest. Threading
     * without this patch would trade that away for throughput.
     *
     * <p>INHERITABLE, and that is load-bearing rather than incidental. {@code GameSession} calls
     * {@code setRandom(new Random(librarySeed))} on the CALLING thread and only then creates the
     * {@code forge-game-selfplay} thread that actually draws. A plain ThreadLocal breaks that link:
     * the game thread never sees the seeded generator, falls back to a fresh SecureRandom, and
     * every deal changes, so every corpus column differs from the baseline. InheritableThreadLocal hands the child the parent's generator at thread
     * creation, so single-threaded behaviour is bit-identical to stock.
     *
     * <p>The child inherits the parent's Random OBJECT, not a copy. One parent spawning N game
     * threads after a single setRandom would share one generator again -- so under threaded
     * self-play each game thread must seed itself, which is the design regardless.
     */
    private static final ThreadLocal<Random> RANDOM = new InheritableThreadLocal<Random>() {
        @Override
        protected Random initialValue() {
            return new SecureRandom();
        }
    };

    /**
     * <p>
     * percentTrue.<br>
     * If percent is like 30, then 30% of the time it will be true.
     * </p>
     * 
     * @param percent an int.
     * @return a boolean.
     */
    public static boolean percentTrue(final int percent) {
        return percent > MyRandom.getRandom().nextInt(100);
    }

    /**
     * Gets the random.
     * 
     * @return the random
     */
    public static Random getRandom() {
        return RANDOM.get();
    }

    /**
     * Sets the random provider. Used for deterministic simulation.
     * @param random the random
     */
    public static void setRandom(Random random) {
        RANDOM.set(random);
    }

    // AZ BRIDGE PATCH: draw counting, so a memo can replay the randomness it skips. --------------
    /**
     * A Random that counts its internal next() calls -- and, seeded the same, produces exactly the
     * sequence new Random(seed) does, since next() just delegates.
     *
     * <p>*** WHY COUNT. *** A memo of a computation that rolls dice skips those rolls on a hit, and
     * every later roll in the game then lands differently: a board-rating memo whose audit found no
     * stale hit still changed the result of replayed games. java.util.Random advances
     * its state exactly ONCE per next() call whatever the output type, so replaying the same NUMBER
     * of next() calls on a hit leaves the stream exactly where the skipped computation would have.
     */
    /**
     * The generator a bridge site seeds for a side computation (a combat roll-forward, a rollout branch, a probe). It
     * counts, so the epoch-keyed memos (mana grouping, block legality, ...) can replay a hit's draws there as they do in
     * the live game; an uncounted generator would make them step aside. Same seed, same sequence as new Random(seed).
     */
    public static Random seeded(long seed) {
        return new CountingRandom(seed);
    }

    public static final class CountingRandom extends Random {
        private long draws;

        public CountingRandom(long seed) {
            super(seed);
        }

        /** Diagnostics only (forge.azbridge.Deal, -Daz.dealrngtrace): each draw's caller, while set. */
        public volatile java.util.List<String> trace;

        /**
         * The only thread whose draws advance this generator, or null for any (the default). A recorded game's
         * generator (forge.azbridge.Deal) is its game thread's: threads are pooled and inherit their parent's generator
         * object, so a thread of another session can hold this one and draw from it at any moment, which shifts every
         * later draw of the game by a timing accident. A draw from another thread comes from {@link #FOREIGN_SOURCE}
         * instead and is counted.
         */
        public volatile Thread owner;
        public static final java.util.concurrent.atomic.AtomicLong FOREIGN = new java.util.concurrent.atomic.AtomicLong();
        private static final Random FOREIGN_SOURCE = new Random();

        @Override
        protected int next(int bits) {
            final Thread o = owner;
            if (o != null && Thread.currentThread() != o) {
                FOREIGN.incrementAndGet();
                return FOREIGN_SOURCE.nextInt() >>> (32 - bits);
            }
            draws++;
            final java.util.List<String> t = trace;
            if (t != null && t.size() < 5000) {
                final StringBuilder sb = new StringBuilder().append(draws).append(':');
                int n = 0;
                for (StackTraceElement e : Thread.currentThread().getStackTrace()) {
                    final String c = e.getClassName();
                    if (c.startsWith("java.") || c.equals("forge.util.MyRandom") || c.startsWith("forge.util.MyRandom$")) {
                        continue;
                    }
                    sb.append(' ').append(c.substring(c.lastIndexOf('.') + 1)).append('.').append(e.getMethodName())
                            .append(':').append(e.getLineNumber());
                    if (++n == 6) {
                        break;
                    }
                }
                t.add(sb.toString());
            }
            return super.next(bits);
        }

        public long draws() {
            return draws;
        }

        /** Advance the state as n next() calls would; the outputs are discarded. */
        public void burn(long n) {
            for (long i = 0; i < n; i++) {
                next(32);
            }
        }
    }

    /** Draws so far on this thread's generator, or -1 if it does not count. */
    public static long draws() {
        final Random r = getRandom();
        return r instanceof CountingRandom ? ((CountingRandom) r).draws() : -1L;
    }

    /** Replay n draws on this thread's generator (no-op if it does not count). */
    public static void burn(long n) {
        final Random r = getRandom();
        if (n > 0 && r instanceof CountingRandom) {
            ((CountingRandom) r).burn(n);
        }
    }

    public static int[] splitIntoRandomGroups(final int value, final int numGroups) {
        int[] groups = new int[numGroups];

        for (int i = 0; i < value; i++) {
            groups[getRandom().nextInt(numGroups)]++;
        }

        return groups;
    }
}
