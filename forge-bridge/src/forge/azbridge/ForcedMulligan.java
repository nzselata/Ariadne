package forge.azbridge;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * FORCED MULLIGANS: an unbiased sample of P(win | exact kept hand, on the play, opponent's depth).
 *
 * <p>*** THE OPENERS CORPUS IS CENSORED TWICE OVER, AND NEITHER CENSORING IS FIXABLE IN PYTHON. ***
 * First, {@code extract_forge_mulligan} marks only KEPT hands valid, and it is right to: a hand the
 * policy threw back is labelled with the result of the game that FOLLOWED the mulligan, so
 * P(win | keep it) is simply not observed. Second, a mulligan the head decides returns early in
 * {@link ExternalController#azMulliganKeepHand} and never reaches {@code waitForChoice}, so no
 * row is written at all -- head decisions are a small minority against fallbacks, i.e. the corpus
 * is the hands the head could NOT handle. Training on that is training on a doubly selected sample.
 *
 * <p>The fix is to make the keep EXOGENOUS: force the depth, force the keep at that depth, and
 * randomise the bottoming. Then every (hand, result) pair is a draw from the hand distribution
 * rather than from the policy's taste, and the depth is an experimental condition instead of a
 * decision. Forced 7 down to 4 (k = 0..3).
 *
 * <p>*** THE BOTTOMING IS RANDOMISED, NOT CHOSEN. *** Under London you draw seven and bottom k, and
 * if the bottoming policy picks them the kept SIX is selected all over again -- we would be
 * measuring the bottomer, not the hand. A uniform random subset makes the kept hand an unbiased
 * draw from "what a k-deep mulligan actually looks like".
 *
 * <p>*** THE OPPONENT'S DEPTH IS RECORDED. *** A six that beat a four is not
 * evidence that sixes are good. Once depth is forced the opponent's depth varies by construction, so
 * it stops averaging out and becomes a first-order confounder; it is written on every row so the
 * estimator can condition on it.
 *
 * <p>*** THESE ROWS DO NOT GO INTO THE R-NaD CORPUS. *** A forced action recorded as a policy
 * decision would be an off-policy action with pi/mu = 1 asserted, which is exactly the quantity
 * v-trace exists to get right. This writes its own log, the way {@link DrawLog} does, and the
 * mulligan decision is never offered to {@code waitForChoice} while forcing is on.
 *
 * <p>The depth is drawn per (game, seat) from a hash, NOT per decision: rollout replays must see the
 * same forced depth as their base game or the replay is a different game rather than a
 * counterfactual (a mulligan reshuffles -- see SelfPlay's rollskip, which excludes mulligans for the
 * same reason).
 *
 * <p>{@code -Daz.forcedmull=<seat>} (0, 1, or 2 = both; unset/-1 = off),
 * {@code -Daz.forcedmulllog=<path>}, {@code -Daz.forcedmullmax=<k>} (default 3 = down to four
 * cards), {@code -Daz.forcedmullsalt=<n>}.
 */
final class ForcedMulligan {

    static final String PATH = Job.str("forcedmulllog", "");
    /** Which seat is forced: 0, 1, 2 = both, -1 = off. Volatile so a batch can flip it. */
    static volatile int SEAT = Job.i("forcedmull", -1);
    /** Deepest forced mulligan: 3 means hands of 7, 6, 5 and 4 are all sampled. */
    static volatile int MAX_K = Job.i("forcedmullmax", 3);
    static volatile int SALT = Job.i("forcedmullsalt", 0);
    static final AtomicLong ROWS = new AtomicLong();
    static final AtomicLong FORCED = new AtomicLong();

    /** sessionKey -> the hand that seat actually kept, captured at the bottoming. */
    private static final Map<String, Kept> STASH = new ConcurrentHashMap<>();
    private static BufferedWriter out;

    private ForcedMulligan() {
    }

    private static final class Kept {
        final List<String> hand;
        final int k;
        final boolean onPlay;

        Kept(List<String> hand, int k, boolean onPlay) {
            this.hand = hand;
            this.k = k;
            this.onPlay = onPlay;
        }
    }

    static boolean wants(int seat) {
        final int s = SEAT;
        return !PATH.isEmpty() && (s == 2 || (s >= 0 && s == seat));
    }

    /**
     * The forced depth for this (game, seat), in 0..MAX_K. A hash, not a draw from an RNG: the same
     * game replayed must force the same depth, and nothing here may depend on call order.
     */
    static int depthFor(Object session, int seat) {
        final int[] w = weights();
        int total = 0;
        for (int x : w) {
            total += x;
        }
        if (total <= 0) {
            return 0;
        }
        // *** THE TWO SEATS MUST BE INDEPENDENT, AND A WEAK HASH MAKES THEM NOT. ***
        // The first version was `id * 31 + seat * 7` with one xor-shift, so the seats' inputs
        // differed by 7 in the low bits and floorMod(h, 10) mapped them to picks p and p+7 -- which
        // with cumulative weights 4,4,1,1 makes (5,5) and (4,4) ARITHMETICALLY IMPOSSIBLE: a five
        // never faces a five. That is a hole in exactly the variable
        // this design exists to vary, so mix properly (splitmix64's finalizer) rather than stir.
        long z = System.identityHashCode(session) * 0x9E3779B97F4A7C15L
                + seat * 0xBF58476D1CE4E5B9L + SALT * 0x94D049BB133111EBL;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        z = z ^ (z >>> 31);
        int pick = (int) Math.floorMod(z, (long) total);
        for (int i = 0; i < w.length; i++) {
            pick -= w[i];
            if (pick < 0) {
                return i;
            }
        }
        return w.length - 1;
    }

    /**
     * Relative frequency of each forced depth 0..MAX_K. {@code -Daz.forcedmullweights=4,4,1,1}.
     *
     * <p>*** DELIBERATELY NOT UNIFORM: biased to SEVENS AND SIXES. *** Fours
     * and fives are rare in real play and easy to rank -- nearly any four is a keep because there is
     * nothing below it to mulligan to -- so a uniform budget spends a quarter of the games each on
     * two depths where no decision is close. Sevens and sixes are where the rule has to discriminate.
     */
    private static int[] weights() {
        final int m = Math.max(0, MAX_K) + 1;
        final int[] w = new int[m];
        final String[] parts = Job.str("forcedmullweights", "4,4,1,1").split(",");
        for (int i = 0; i < m; i++) {
            int v = 1;
            if (i < parts.length) {
                try {
                    v = Math.max(0, Integer.parseInt(parts[i].trim()));
                } catch (NumberFormatException ignored) {
                    Failures.fail("ForcedMulligan.weights", ignored);
                    v = 1;
                }
            }
            w[i] = v;
        }
        return w;
    }

    /**
     * Uniform random subset of `count` indices of `n` -- the cards to put on the bottom.
     *
     * <p>*** SEEDED, NOT Collections.shuffle(). *** An unseeded shuffle makes the bottoming differ
     * between a base game and its replay, and a rollout replay is only a counterfactual if it is
     * the same game up to the deviation: unseeded, every replay diverges.
     * Seeding on (session, seat, k) keeps it reproducible while leaving it independent of the
     * hand's contents, which is the property that makes the kept hand an unbiased draw.
     */
    static List<Integer> randomBottom(Object session, int seat, int k, int n, int count) {
        final List<Integer> idx = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            idx.add(i);
        }
        final long seed = ((long) System.identityHashCode(session) << 20)
                ^ ((long) seat << 8) ^ k ^ ((long) SALT << 32);
        Collections.shuffle(idx, new java.util.Random(seed));
        return new ArrayList<>(idx.subList(0, Math.max(0, Math.min(count, n))));
    }

    private static String key(Object session, int seat) {
        return System.identityHashCode(session) + ":" + seat;
    }

    /** Called at the bottoming with the hand that survives it -- the exact kept hand. */
    static void stashKept(Object session, int seat, List<String> keptHand, int k, boolean onPlay) {
        if (session == null) {
            return;
        }
        STASH.put(key(session, seat), new Kept(new ArrayList<>(keptHand), k, onPlay));
    }

    /**
     * One row per (game, seat) once the result is known. Mirrors {@link DrawLog#record}: the caller
     * is SelfPlay, which is the only place that knows the winner.
     */
    /** Drop a session's stashed keeps without logging them (a best-of-3 postboard game: not a game-1 opener). */
    static void discard(Object session) {
        for (int seat = 0; seat < 2; seat++) {
            STASH.remove(key(session, seat));
        }
    }

    static void record(Object session, int winnerSeat, String deckA, String deckB) {
        if (PATH.isEmpty() || session == null || winnerSeat < 0) {
            return;                    // an unfinished game has no result to attribute
        }
        try {
            final Kept[] both = new Kept[2];
            for (int seat = 0; seat < 2; seat++) {
                both[seat] = STASH.remove(key(session, seat));
            }
            for (int seat = 0; seat < 2; seat++) {
                final Kept k = both[seat];
                if (k == null) {
                    continue;
                }
                final Kept opp = both[1 - seat];
                // *** WON, PLAY/DRAW, AND BOTH HAND SIZES. THAT IS THE WHOLE ROW. *** The winner is the only OUTCOME there is to record -- turn counts,
                // margins and the R-NaD corpus are all irrelevant to P(win | hand). Sizes rather
                // than depths because the size is the thing the estimator conditions on, and it is
                // self-checking: a kept hand at depth k has exactly 7-k cards.
                // 0 = the opponent's size is not known (its seat was not forced, or not captured).
                // Never defaulted to 7: seven is a claim, and it is the most common true value, so
                // a wrong default would be invisible.
                final int oppN = opp == null ? 0 : opp.hand.size();
                // *** BOTH DECKS, NOT JUST OURS. *** Matchup advantage is
                // real, and confounds this even though it cannot affect a mulligan taken in a
                // vacuum: if deck X beats deck Y then hands drawn in X-vs-Y games win more for
                // reasons that have nothing to do with the hand. With both names on the row the
                // matchup is identifiable and can be controlled for.
                line(String.format("%d\t%d\t%d\t%d\t%s\t%s\t%s", seat == winnerSeat ? 1 : 0,
                        k.onPlay ? 1 : 0, k.hand.size(), oppN,
                        deckName(seat == 0 ? deckA : deckB),
                        deckName(seat == 0 ? deckB : deckA),
                        // *** "|", NOT ",". *** Card names contain commas -- "Odric, Master Tactician",
                        // "Jace, Memory Adept" -- so a comma-joined hand cannot be parsed back,
                        // and such a row reads one card too long. The rest of
                        // this project joins name lists with "|" for exactly this reason.
                        String.join("|", k.hand)));
                ROWS.incrementAndGet();
            }
        } catch (RuntimeException ignored) {
            Failures.fail("ForcedMulligan.record", ignored);
            // A statistic is never worth failing a finished game for.
        }
    }

    private static String deckName(String path) {
        if (path == null) {
            return "?";
        }
        final int slash = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
        final String base = slash >= 0 ? path.substring(slash + 1) : path;
        return base.endsWith(".dck") ? base.substring(0, base.length() - 4) : base;
    }

    private static synchronized void line(String s) {
        try {
            if (out == null) {
                out = Files.newBufferedWriter(Paths.get(PATH), StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
                out.write("won\ton_play\tn\topp_n\tdeck\topp_deck\thand\n");
            }
            out.write(s);
            out.write(System.lineSeparator());
            out.flush();       // per line: an 83-minute farm was lost once to a buffer that never flushed
        } catch (IOException | RuntimeException ignored) {
            Failures.fail("ForcedMulligan.line", ignored);
        }
    }

    static String report() {
        return ROWS.get() == 0 ? ""
                : String.format("  FORCED MULLIGANS: %,d forced decisions, %,d (game, seat) rows -> %s%n",
                        FORCED.get(), ROWS.get(), PATH);
    }
}
