package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** MULLIGAN AND DISCARD BY THE VALUE NET: a one-ply lookahead, like CombatSolver. ***
 *
 * <p>DISCARD: V(state with the hand minus the discarded cards, those cards in the graveyard) for
 * every candidate discard; take the best. A handful of valuations.
 *
 * <p>MULLIGAN (London): keep a 7-card hand after t mulligans iff K_t(hand) >= M_t, where
 * K_t(h) = max over the t cards to bottom of V(h minus them) is the value of KEEPING, and M_t is the
 * value of mulliganing. After a mulligan the WHOLE hand is reshuffled, so M_t does not depend on the
 * current hand at all -- only on the two decks, play/draw and t. It is therefore computed ONCE per
 * (my deck, opponent's deck, on play, t) from sampled 7s and cached for the JVM's life:
 * <pre>
 *   M_2 = E_h[ K_3(h) ]                     (a 4-card keep is forced)
 *   M_1 = E_h[ max(K_2(h), M_2) ]
 *   M_0 = E_h[ max(K_1(h), M_1) ]
 * </pre>
 * with h a uniform 7 from the deck. The per-decision cost is K_t of the actual hand: C(7, t)
 * valuations.
 *
 * <p>A kept hand is valued as the game's FIRST decision would see it -- turn 1, main phase 1, the
 * right player active, a priority ("spell") decision -- NOT as the mulligan window: the value net
 * learned the mulligan window under Forge's own keep/mulligan policy, so a bad hand's value there
 * already assumes it will be mulliganed.
 */
final class HandSolver {

    /** cmd "solvermull": -1 off, 0/1 that net seat, 2 both. */
    static volatile int MULL_SEAT = -1;
    /** cmd "solverdiscard": -1 off, 0/1 that net seat, 2 both. */
    static volatile int DISCARD_SEAT = -1;
    static final int SAMPLES = 1000;
    /**
     * cmd "mullgate": GATE-ONLY mode. At the mulligan window compute the table AND the offline gates
     * mulligan v2 was held to (mtg_az/mulligan_policy.py) -- the 7->6 / 6->5 price in logits (to be
     * compared with the 17lands constants), the predicted mulligan rate, the
     * keep rate by land count (must be a hump) -- print them once per key, and DEFER (return null),
     * so no game decision changes. Judge the value net on these before letting it decide anything.
     */
    static volatile boolean GATE_ONLY = false;
    private static final java.util.Set<String> GATED = ConcurrentHashMap.newKeySet();
    /** -Daz.trace=mulllog: print the first N mulligan decisions (hand, lands, K_t, M_t, verdict). */
    private static final java.util.concurrent.atomic.AtomicInteger LOG_LEFT =
            new java.util.concurrent.atomic.AtomicInteger(AzFlags.on("mulllog") ? 50 : 0);
    /** Keep iff K_t(h) >= M_t - MARGIN (MARGIN > 0 leans toward keeping). */
    static final double MARGIN = Double.parseDouble(Pilot.setting("mullmargin"));
    static final int MAX_DISCARD_SUBSETS = 64;

    static final AtomicLong MULL_DECISIONS = new AtomicLong();
    static final AtomicLong MULL_KEEPS = new AtomicLong();
    static final AtomicLong MULL_PRECOMPUTES = new AtomicLong();
    static final AtomicLong MULL_PRECOMPUTE_NANOS = new AtomicLong();
    static final AtomicLong DISCARD_DECISIONS = new AtomicLong();
    /** -Daz.digtrace: print each dig the solver decides (cards seen, cards kept). */
    static final boolean DIG_TRACE = AzFlags.on("digtrace");
    static final java.util.concurrent.atomic.AtomicLong DIG_DECISIONS = new java.util.concurrent.atomic.AtomicLong();
    /** StateProbe's discard check: print every candidate discard with its value. Off everywhere else. */
    static final ThreadLocal<Boolean> TRACE = ThreadLocal.withInitial(() -> Boolean.FALSE);
    static final AtomicLong FAILS = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();

    static void resetCounters() {
        MULL_DECISIONS.set(0);
        MULL_KEEPS.set(0);
        MULL_PRECOMPUTES.set(0);
        MULL_PRECOMPUTE_NANOS.set(0);
        DISCARD_DECISIONS.set(0);
        FAILS.set(0);
        NANOS.set(0);
    }

    static String readout() {
        final long md = MULL_DECISIONS.get();
        return String.format("HAND SOLVER: %d mulligan decisions (%d keeps, %.1f%%), %d M-table precomputes "
                        + "(%.1f s), %d discard decisions, %d dig decisions, "
                        + "%d failures (fell back), %.2f ms/decision",
                md, MULL_KEEPS.get(), 100.0 * MULL_KEEPS.get() / Math.max(1, md), MULL_PRECOMPUTES.get(),
                MULL_PRECOMPUTE_NANOS.get() / 1e9, DISCARD_DECISIONS.get(),
                DIG_DECISIONS.get(), FAILS.get(), NANOS.get() / 1e6
                        / Math.max(1, md + DISCARD_DECISIONS.get() + DIG_DECISIONS.get()));
    }

    static boolean wantsMulligan(int seat) {
        final int s = MULL_SEAT;
        return s == 2 || (s >= 0 && s == seat);
    }

    static boolean wantsDiscard(int seat) {
        final int s = DISCARD_SEAT;
        return s == 2 || (s >= 0 && s == seat);
    }

    /** M_t tables, by (my pool, opponent pool, on play). Pools are per-deck objects, stable for the JVM. */
    private static final Map<String, double[]> M_TABLE = new ConcurrentHashMap<>();
    /** The chosen bottoming for a player's pending keep, by player id (consumed by tuckCardsViaMulligan). */
    private static final Map<Integer, List<Integer>> PENDING_TUCK = new ConcurrentHashMap<>();

    private HandSolver() {
    }

    // ------------------------------------------------------------------ mulligan

    /**
     * Keep (true) or mulligan (false), or null to fall back to the ordinary path.
     */
    static Boolean decideMulligan(NetAgent agent, Game g, Player p, int seat, int tuck, boolean onPlay) {
        final long t0 = System.nanoTime();
        try {
            final List<Card> hand = new ArrayList<>(p.getCardsIn(ZoneType.Hand));
            if (hand.size() != 7 || tuck < 0 || tuck > 3) {
                return null;
            }
            final double[] m = mTable(agent, g, p, seat, onPlay, hand);
            if (m == null) {
                return null;
            }
            if (GATE_ONLY) {
                gate(agent, g, p, seat, onPlay, hand, m);
                return null;
            }
            final Best k = keepValue(agent, g, p, seat, onPlay, hand, tuck);
            if (k == null) {
                return null;
            }
            final boolean keep = tuck >= 3 || k.value >= m[tuck] - MARGIN;
            if (LOG_LEFT.getAndDecrement() > 0) {
                int lands = 0;
                final StringBuilder sb = new StringBuilder();
                for (Card c : hand) {
                    if (c.isLand()) {
                        lands++;
                    }
                    sb.append(c.getName()).append("; ");
                }
                System.out.printf("MULL seat %d %s t=%d lands=%d K=%.4f M=%.4f -> %s | %s%n", seat,
                        onPlay ? "play" : "draw", tuck, lands, k.value, tuck < 3 ? m[tuck] : Double.NaN,
                        keep ? "KEEP" : "MULL", sb);
            }
            MULL_DECISIONS.incrementAndGet();
            if (keep) {
                MULL_KEEPS.incrementAndGet();
                if (tuck > 0) {
                    PENDING_TUCK.put(p.getId(), k.tuckIds);
                }
            }
            return keep;
        } catch (RuntimeException e) {
            Failures.fail("HandSolver.decideMulligan", e);
            FAILS.incrementAndGet();
            return null;
        } finally {
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /** The bottoming chosen when the keep was decided, if it still matches the hand. */
    static List<Card> pendingTuck(Player p, Iterable<Card> hand, int count) {
        final List<Integer> ids = PENDING_TUCK.remove(p.getId());
        if (ids == null || ids.size() != count) {
            return null;
        }
        final List<Card> out = new ArrayList<>();
        for (Card c : hand) {
            if (ids.contains(c.getId())) {
                out.add(c);
            }
        }
        return out.size() == count ? out : null;
    }

    private record Best(double value, List<Integer> tuckIds) {
    }

    private static CombatOverlay firstTurn(Player p, int seat, boolean onPlay, List<Card> hand) {
        final CombatOverlay o = new CombatOverlay();
        o.postCombat = false;          // valued at the live phase: combat is still ahead
        o.hand.put(p, hand);
        o.phase = "MAIN1";
        o.turn = 1;
        o.activeSeat = onPlay ? seat : 1 - seat;
        return o;
    }

    /** K_t(hand): the best value over the t cards to bottom. */
    private static Best keepValue(NetAgent agent, Game g, Player p, int seat, boolean onPlay,
                                  List<Card> hand, int t) {
        final List<int[]> subsets = subsets(hand.size(), t);
        final List<CombatOverlay> os = new ArrayList<>(subsets.size());
        for (int[] s : subsets) {
            os.add(firstTurn(p, seat, onPlay, without(hand, s)));
        }
        final float[] v = agent.valuer().handValues(g, seat, os, "spell");
        if (v == null) {
            return null;
        }
        // *** DOUBLE ESTIMATION: select the bottoming by the seat's own value head, score it by the
        // solver value net. *** One noisy net doing both inflates the max over subsets (winner's
        // curse), and that max appears only on the MULLIGAN side of the comparison (K_1..K_3 inside
        // M_t), never on "keep this 7" (K_0, one state) -- so it biased toward mulliganing.
        final float[] sel = v;
        int bi = 0;
        for (int i = 1; i < sel.length; i++) {
            if (sel[i] > sel[bi]) {
                bi = i;
            }
        }
        final List<Integer> ids = new ArrayList<>();
        for (int j : subsets.get(bi)) {
            ids.add(hand.get(j).getId());
        }
        return new Best(v[bi], ids);
    }

    /**
     * M_t, ONE valuation per sampled hand (a deliberate simplification): a mulligan is
     * modelled as "you get a uniformly random (6-t)-card hand" rather than "a fresh 7, best t+1
     * bottomed". That UNDERSTATES the mulligan a little (bottoming is a real choice, left to the
     * learned policy), so the solver errs toward keeping -- and it removes the max over bottoming
     * subsets, whose winner's curse biases the solver toward mulliganing far too many openers.
     * <pre>
     *   M_2 = E[ V(h_4) ]      M_1 = E[ max(V(h_5), M_2) ]      M_0 = E[ max(V(h_6), M_1) ]
     * </pre>
     * Cached in memory and on disk (data/az/mull_tables.tsv), keyed by deck CONTENTS, play/draw,
     * sample count and the value net: the table is a constant of those, so it is computed once ever.
     */
    private static double[] mTable(NetAgent agent, Game g, Player p, int seat, boolean onPlay, List<Card> hand) {
        final String key = deckKey(agent.pool(seat)) + ":"
                + (OppEstimate.ON ? OppEstimate.keyFor(agent.pool(seat)) : deckKey(agent.pool(1 - seat))) + ":"
                + (onPlay ? "play" : "draw") + ":" + SAMPLES + ":" + VALUE_TAG;
        loadDiskCache();
        final double[] have = M_TABLE.get(key);
        if (have != null) {
            return have;
        }
        final long t0 = System.nanoTime();
        final List<Card> deck = new ArrayList<>(hand);
        deck.addAll(p.getCardsIn(ZoneType.Library));
        if (deck.size() < 7) {
            return null;
        }
        final Random rng = new Random(key.hashCode() * 1_000_003L + 17);
        final double[] m = new double[3];
        double next = Double.NEGATIVE_INFINITY;           // M_3: no mulligan below 4 cards
        for (int t = 2; t >= 0; t--) {
            final int size = 6 - t;
            final List<CombatOverlay> os = new ArrayList<>(SAMPLES);
            for (int s = 0; s < SAMPLES; s++) {
                os.add(firstTurn(p, seat, onPlay, sample(deck, size, rng)));
            }
            double acc = 0;
            for (int from = 0; from < SAMPLES; from += 512) {
                final float[] v = agent.valuer().handValues(g, seat, os.subList(from, Math.min(SAMPLES, from + 512)), "spell");
                if (v == null) {
                    return null;
                }
                for (float x : v) {
                    acc += Math.max(x, next);
                }
            }
            m[t] = acc / SAMPLES;
            next = m[t];
        }
        M_TABLE.put(key, m);
        appendDiskCache(key, m);
        MULL_PRECOMPUTES.incrementAndGet();
        MULL_PRECOMPUTE_NANOS.addAndGet(System.nanoTime() - t0);
        System.out.printf("HAND SOLVER: M table %s = [%.4f, %.4f, %.4f] from %d sampled hands per depth (%.2f s)%n",
                key, m[0], m[1], m[2], SAMPLES, (System.nanoTime() - t0) / 1e9);
        return m;
    }

    /** 2 atanh(v): a tanh value in (-1, 1) as the log-odds of P(win) = (1 + v) / 2. */
    private static double logit(double v) {
        final double c = Math.max(-0.999999, Math.min(0.999999, v));
        return Math.log((1 + c) / (1 - c));
    }

    /** The offline gates for one (deck, opponent, play/draw) key, printed once. See GATE_ONLY. */
    private static void gate(NetAgent agent, Game g, Player p, int seat, boolean onPlay, List<Card> hand,
                             double[] m) {
        final String key = deckKey(agent.pool(seat)) + ":"
                + (OppEstimate.ON ? OppEstimate.keyFor(agent.pool(seat)) : deckKey(agent.pool(1 - seat))) + ":"
                + (onPlay ? "play" : "draw");
        if (!GATED.add(key)) {
            return;
        }
        final List<Card> deck = new ArrayList<>(hand);
        deck.addAll(p.getCardsIn(ZoneType.Library));
        final Random rng = new Random(key.hashCode() * 7_919L + 5);
        final double[] meanLogit = new double[8];         // by hand size 4..7 (indices 4..7)
        final double[] meanV = new double[8];
        final int[] keptByLands = new int[8];
        final int[] nByLands = new int[8];
        int mulls = 0;
        for (int size = 7; size >= 4; size--) {
            final List<CombatOverlay> os = new ArrayList<>(SAMPLES);
            final int[] lands = new int[SAMPLES];
            for (int s = 0; s < SAMPLES; s++) {
                final List<Card> h = sample(deck, size, rng);
                for (Card c : h) {
                    if (c.isLand()) {
                        lands[s]++;
                    }
                }
                os.add(firstTurn(p, seat, onPlay, h));
            }
            int at = 0;
            for (int from = 0; from < SAMPLES; from += 512) {
                final float[] v = agent.valuer().handValues(g, seat, os.subList(from, Math.min(SAMPLES, from + 512)), "spell");
                if (v == null) {
                    return;
                }
                for (float x : v) {
                    meanLogit[size] += logit(x) / SAMPLES;
                    meanV[size] += x / SAMPLES;
                    if (size == 7) {
                        final int l = Math.min(7, lands[at]);
                        nByLands[l]++;
                        if (x >= m[0]) {
                            keptByLands[l]++;
                        } else {
                            mulls++;
                        }
                    }
                    at++;
                }
            }
        }
        final StringBuilder byLands = new StringBuilder();
        for (int l = 0; l <= 7; l++) {
            byLands.append(l).append(':').append(nByLands[l] == 0 ? "-"
                    : String.format("%.2f(%d)", keptByLands[l] / (double) nByLands[l], nByLands[l])).append(' ');
        }
        System.out.printf("MULL GATE %s | price 7->6 %.3f, 6->5 %.3f logits (17lands ~0.6 / ~0.73) | "
                        + "mean V 7/6/5/4 %.3f/%.3f/%.3f/%.3f | M0 %.3f | predicted mulligan rate %.1f%% | "
                        + "keep rate by lands %s%n",
                key, meanLogit[7] - meanLogit[6], meanLogit[6] - meanLogit[5], meanV[7], meanV[6], meanV[5],
                meanV[4], m[0], 100.0 * mulls / SAMPLES, byLands);
    }

    /** Set by SelfPlay from the solver value net's sha256: a table is only valid for the net that scored it. */
    static volatile String VALUE_TAG = "none";
    private static volatile boolean diskLoaded;

    private static java.nio.file.Path diskPath() {
        final String repo = Job.str("repo", ".");
        return java.nio.file.Paths.get(repo, "data", "az", "mull_tables.tsv");
    }

    private static synchronized void loadDiskCache() {
        if (diskLoaded) {
            return;
        }
        diskLoaded = true;
        final java.nio.file.Path f = diskPath();
        if (!java.nio.file.Files.exists(f)) {
            return;
        }
        try {
            int n = 0;
            for (String line : java.nio.file.Files.readAllLines(f)) {
                final String[] a = line.split("\t");
                if (a.length >= 4 && !a[0].startsWith("#")) {
                    M_TABLE.put(a[0], new double[]{Double.parseDouble(a[1]), Double.parseDouble(a[2]),
                            Double.parseDouble(a[3])});
                    n++;
                }
            }
            System.out.printf("HAND SOLVER: loaded %d M tables from %s%n", n, f);
        } catch (Exception e) {
            Failures.fail("HandSolver.loadDiskCache", e);
            System.out.println("HAND SOLVER: could not read " + f + ": " + e);
        }
    }

    private static synchronized void appendDiskCache(String key, double[] m) {
        final java.nio.file.Path f = diskPath();
        try {
            // Files.write of the UTF-8 bytes, not Files.writeString: the same bytes, and the hand solver also runs in
            // Forge's Android app, whose runtime has no writeString (tools/android_api_check.py).
            java.nio.file.Files.write(f, String.format("%s\t%.6f\t%.6f\t%.6f%n", key, m[0], m[1], m[2])
                            .getBytes(java.nio.charset.StandardCharsets.UTF_8),
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (Exception e) {
            Failures.fail("HandSolver.appendDiskCache", e);
            System.out.println("HAND SOLVER: could not append " + f + ": " + e);
        }
    }

    /** A stable identity for a deck's contents (sorted name:count), unlike the pool object's hash. */
    private static String deckKey(forge.deck.CardPool pool) {
        if (pool == null) {
            return "nopool";
        }
        final java.util.TreeMap<String, Integer> m = new java.util.TreeMap<>();
        for (Map.Entry<forge.item.PaperCard, Integer> e : pool) {
            m.merge(e.getKey().getName(), e.getValue(), Integer::sum);
        }
        return Integer.toHexString(m.toString().hashCode());
    }

    private static List<Card> sample(List<Card> deck, int k, Random rng) {
        final List<Card> pool = new ArrayList<>(deck);
        final List<Card> out = new ArrayList<>(k);
        for (int i = 0; i < k; i++) {
            out.add(pool.remove(rng.nextInt(pool.size())));
        }
        return out;
    }

    // ------------------------------------------------------------------ discard

    /**
     * The cards to discard (between min and max of them, taking exactly min), or null to fall back.
     */
    static List<Card> chooseDiscard(NetAgent agent, Game g, Player p, int seat, List<Card> options, int min, int max) {
        final long t0 = System.nanoTime();
        try {
            final int n = options.size();
            // Discard exactly `min` (legal for "up to N" too, and discarding fewer is almost always
            // right); a zero-minimum choice is left to the ordinary path.
            final int k = min;
            if (k <= 0 || k > n) {
                return null;
            }
            final List<int[]> subsets = subsets(n, k);
            if (subsets.size() > MAX_DISCARD_SUBSETS) {
                return null;
            }
            final List<Card> liveHand = new ArrayList<>(p.getCardsIn(ZoneType.Hand));
            final List<CombatOverlay> os = new ArrayList<>(subsets.size());
            for (int[] s : subsets) {
                final CombatOverlay o = new CombatOverlay();
        o.postCombat = false;          // valued at the live phase: combat is still ahead
                o.phase = null;                          // keep the live phase
                final List<Card> gone = new ArrayList<>();
                for (int j : s) {
                    gone.add(options.get(j));
                }
                final List<Card> h = new ArrayList<>(liveHand);
                h.removeAll(gone);
                o.hand.put(p, h);
                o.graveExtra.put(p, gone);
                os.add(o);
            }
            final float[] v = agent.valuer().handValues(g, seat, os, "spell");
            if (v == null) {
                return null;
            }
            if (TRACE.get()) {
                for (int i = 0; i < v.length; i++) {
                    final List<String> nm = new ArrayList<>();
                    for (int j : subsets.get(i)) {
                        nm.add(options.get(j).getName());
                    }
                    System.out.println(String.format("    discard %-40s value %+.4f", nm, v[i]));
                }
            }
            int bi = 0;
            for (int i = 1; i < v.length; i++) {
                if (v[i] > v[bi]) {
                    bi = i;
                }
            }
            final List<Card> out = new ArrayList<>();
            for (int j : subsets.get(bi)) {
                out.add(options.get(j));
            }
            DISCARD_DECISIONS.incrementAndGet();
            return out;
        } catch (RuntimeException e) {
            Failures.fail("HandSolver.chooseDiscard", e);
            FAILS.incrementAndGet();
            return null;
        } finally {
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /**
     * "Look at the top N of your library, put K of them into your hand" (Dig, e.g. Dig Through Time: 7 choose 2): V(hand
     * plus those K) for every K-subset, all in one batch, the best taken. Exact on the encoder's view: our library zone
     * is the deck minus every zone it is shown, so the kept cards leave it as they join the hypothetical
     * hand and the rest stay in it, where they go back. Null to fall back to the policy.
     */
    /**
     * *** TWO PILES, THE PILE TAKEN (Sphinx of Uthuun, Fact or Fiction). *** True to take {@code pile1}: V(hand plus
     * the pile) for each, both in one batch, the higher taken. The pile not taken goes to the graveyard, which the
     * hand overlay does not model. Null to fall back to the policy.
     */
    static Boolean choosePile(NetAgent agent, Game g, Player p, int seat, List<Card> pile1, List<Card> pile2) {
        try {
            final List<Card> liveHand = new ArrayList<>(p.getCardsIn(ZoneType.Hand));
            final List<CombatOverlay> os = new ArrayList<>(2);
            for (List<Card> pile : List.of(pile1, pile2)) {
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;
                o.phase = null;
                final List<Card> h = new ArrayList<>(liveHand);
                h.addAll(pile);
                o.hand.put(p, h);
                os.add(o);
            }
            final float[] v = agent.valuer().handValues(g, seat, os, "spell");
            if (v == null) {
                return null;
            }
            PILES_CHOSEN.incrementAndGet();
            if (PILES_CHOSEN.get() <= 20) {
                System.out.printf("  [piles] took %s %+.4f over %s %+.4f%n", v[0] >= v[1] ? pile1 : pile2,
                        Math.max(v[0], v[1]), v[0] >= v[1] ? pile2 : pile1, Math.min(v[0], v[1]));
            }
            return v[0] >= v[1];
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("HandSolver.choosePile", e);
            return null;
        }
    }

    /**
     * *** TWO PILES, THE SPLIT WE MAKE (an opponent's Sphinx of Uthuun). *** Every split of {@code cards} into two
     * piles (each split once, not its mirror), valued from the CHOOSER's seat with that seat's hand replaced by the
     * pile alone: the revealed cards are public, the rest of their hand is not ours to read, so both piles are valued
     * on the same unknown remainder. The chooser takes the pile better for them; we make the split whose better pile
     * is worst for them. The first pile's cards, or null to fall back to the policy.
     */
    static List<Card> separatePiles(NetAgent agent, Game g, Player chooser, int chooserSeat, List<Card> cards) {
        final int n = cards.size();
        if (n < 1 || n > 10) {
            return null;
        }
        try {
            final List<int[]> splits = new ArrayList<>();
            final List<CombatOverlay> os = new ArrayList<>();
            for (int mask = 0; mask < (1 << n); mask++) {
                if ((mask & 1) == 0) {
                    continue;                          // a split and its mirror are one split: card 0 is in pile 1
                }
                final List<Card> a = new ArrayList<>();
                final List<Card> b = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    ((mask >> i & 1) != 0 ? a : b).add(cards.get(i));
                }
                for (List<Card> pile : List.of(a, b)) {
                    final CombatOverlay o = new CombatOverlay();
                    o.postCombat = false;
                    o.phase = null;
                    o.hand.put(chooser, new ArrayList<>(pile));
                    os.add(o);
                }
                splits.add(new int[]{mask});
            }
            final float[] v = agent.valuer().handValues(g, chooserSeat, os, "spell");
            if (v == null) {
                return null;
            }
            int best = -1;
            float bestTheirs = Float.POSITIVE_INFINITY;
            for (int k = 0; k < splits.size(); k++) {
                final float theirs = Math.max(v[2 * k], v[2 * k + 1]);
                if (theirs < bestTheirs) {
                    bestTheirs = theirs;
                    best = k;
                }
            }
            final List<Card> pile1 = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                if ((splits.get(best)[0] >> i & 1) != 0) {
                    pile1.add(cards.get(i));
                }
            }
            PILES_SPLIT.incrementAndGet();
            if (PILES_SPLIT.get() <= 20) {
                System.out.printf("  [piles] split %s | rest, of %d splits: their better pile %+.4f%n", pile1,
                        splits.size(), bestTheirs);
            }
            return pile1;
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("HandSolver.separatePiles", e);
            return null;
        }
    }

    /**
     * *** THEIR TWO PILES, OUR CHOICE PUT INTO THEIR HAND (an opponent's Curator of Destinies). *** True to give them
     * {@code pile1}: each pile valued from THEIR seat with their hand replaced by the pile alone (as in
     * {@link #separatePiles}: the rest of their hand is not ours to read, so both piles stand on the same unknown
     * remainder), and the pile lower for them given. Both piles must be face up: the cards are read as the game holds
     * them, so a face-down pile (Curator's) would be read by a seat that cannot see it; the caller does not ask then.
     * Null to fall back to the policy.
     */
    static Boolean choosePileForThem(NetAgent agent, Game g, Player them, int theirSeat, List<Card> pile1,
                                     List<Card> pile2) {
        try {
            final List<CombatOverlay> os = new ArrayList<>(2);
            for (List<Card> pile : List.of(pile1, pile2)) {
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;
                o.phase = null;
                o.hand.put(them, new ArrayList<>(pile));
                os.add(o);
            }
            final float[] v = agent.valuer().handValues(g, theirSeat, os, "spell");
            if (v == null) {
                return null;
            }
            PILES_GIVEN.incrementAndGet();
            if (PILES_GIVEN.get() <= 20) {
                System.out.printf("  [piles] gave them %s %+.4f over %s %+.4f%n", v[0] <= v[1] ? pile1 : pile2,
                        Math.min(v[0], v[1]), v[0] <= v[1] ? pile2 : pile1, Math.max(v[0], v[1]));
            }
            if (DecisionRecord.Notes.on()) {
                DecisionRecord.Notes.add(String.format("  [piles] pile 1 %s: theirs %+.4f; pile 2 %s: theirs %+.4f",
                        pile1, v[0], pile2, v[1]));
            }
            return v[0] <= v[1];
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("HandSolver.choosePileForThem", e);
            return null;
        }
    }

    /**
     * *** TWO PILES WE SPLIT, THEIR CHOICE PUT INTO OUR HAND (Curator of Destinies). *** The mirror of
     * {@link #separatePiles}: here the pile the opponent chooses goes to OUR hand and the other to our graveyard, so they
     * hand us the pile worse for us. Every subset of {@code cards} is valued once from our seat as V(our hand plus it),
     * all in one batch; a split is worth the lower of its two piles, and the split whose lower pile is highest is made.
     * The returned cards are the pile Forge asked for (the face-down one); the other is the rest.
     *
     * <p>The opponent is assumed to see both piles. A face-down pile is hidden from them, so this is the cautious
     * split: it never counts on their guessing wrong. Null to fall back to the policy.
     */
    static List<Card> splitPilesForOurHand(NetAgent agent, Game g, Player me, int seat, List<Card> cards) {
        final int n = cards.size();
        if (n < 1 || n > 10) {
            return null;
        }
        try {
            final List<Card> liveHand = new ArrayList<>(me.getCardsIn(ZoneType.Hand));
            final List<CombatOverlay> os = new ArrayList<>(1 << n);
            for (int mask = 0; mask < (1 << n); mask++) {
                final List<Card> h = new ArrayList<>(liveHand);
                for (int i = 0; i < n; i++) {
                    if ((mask >> i & 1) != 0) {
                        h.add(cards.get(i));
                    }
                }
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;
                o.phase = null;
                o.hand.put(me, h);
                os.add(o);
            }
            final float[] v = agent.valuer().handValues(g, seat, os, "spell");
            if (v == null) {
                return null;
            }
            final int full = (1 << n) - 1;
            final Integer[] order = new Integer[1 << n];
            for (int mask = 0; mask <= full; mask++) {
                order[mask] = mask;
            }
            // a split's worth is its lower pile; the highest first, and on a tie the larger face-down pile first so the
            // pick does not depend on how the masks happen to be numbered past that
            java.util.Arrays.sort(order, (x, y) -> {
                final int c = Float.compare(Math.min(v[y], v[full ^ y]), Math.min(v[x], v[full ^ x]));
                return c != 0 ? c : Integer.compare(Integer.bitCount(y), Integer.bitCount(x));
            });
            final int best = order[0];
            final List<Card> down = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                if ((best >> i & 1) != 0) {
                    down.add(cards.get(i));
                }
            }
            PILES_SPLIT_OURS.incrementAndGet();
            if (PILES_SPLIT_OURS.get() <= 20) {
                System.out.printf("  [piles] our split: down %s | up %s, of %d: we get %+.4f%n", pileText(cards, best),
                        pileText(cards, full ^ best), 1 << n, Math.min(v[best], v[full ^ best]));
            }
            if (DecisionRecord.Notes.on()) {
                for (int k = 0; k < Math.min(8, order.length); k++) {
                    final int m = order[k];
                    DecisionRecord.Notes.add(String.format("  [piles] down %s | up %s: we get %+.4f (down %+.4f, up %+.4f)",
                            pileText(cards, m), pileText(cards, full ^ m), Math.min(v[m], v[full ^ m]), v[m], v[full ^ m]));
                }
            }
            return down;
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("HandSolver.splitPilesForOurHand", e);
            return null;
        }
    }

    private static String pileText(List<Card> cards, int mask) {
        final List<String> s = new ArrayList<>();
        for (int i = 0; i < cards.size(); i++) {
            if ((mask >> i & 1) != 0) {
                s.add(cards.get(i).getName());
            }
        }
        return s.toString();
    }

    static final java.util.concurrent.atomic.AtomicLong PILES_CHOSEN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PILES_SPLIT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PILES_SPLIT_OURS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PILES_GIVEN = new java.util.concurrent.atomic.AtomicLong();

    static List<Card> chooseDig(NetAgent agent, Game g, Player p, int seat, List<Card> options, int k) {
        final long t0 = System.nanoTime();
        try {
            final int n = options.size();
            if (k <= 0 || k >= n) {
                return null;                              // nothing to choose between
            }
            final List<int[]> subsets = subsets(n, k);
            if (subsets.size() > MAX_DISCARD_SUBSETS) {
                return null;
            }
            final List<Card> liveHand = new ArrayList<>(p.getCardsIn(ZoneType.Hand));
            final List<CombatOverlay> os = new ArrayList<>(subsets.size());
            for (int[] s : subsets) {
                final CombatOverlay o = new CombatOverlay();
                o.postCombat = false;
                o.phase = null;
                final List<Card> h = new ArrayList<>(liveHand);
                for (int j : s) {
                    h.add(options.get(j));
                }
                o.hand.put(p, h);
                os.add(o);
            }
            final float[] v = agent.valuer().handValues(g, seat, os, "spell");
            if (v == null) {
                return null;
            }
            int bi = 0;
            for (int i = 1; i < v.length; i++) {
                if (v[i] > v[bi]) {
                    bi = i;
                }
            }
            if (TRACE.get() || DIG_TRACE) {
                final List<String> nm = new ArrayList<>();
                for (int j : subsets.get(bi)) {
                    nm.add(options.get(j).getName());
                }
                final List<String> seen = new ArrayList<>();
                for (Card c : options) {
                    seen.add(c.getName());
                }
                System.out.println(String.format("DIGTRACE keeps %s value %+.4f | saw %s | hand %d", nm, v[bi], seen,
                        liveHand.size()));
            }
            final List<Card> out = new ArrayList<>();
            for (int j : subsets.get(bi)) {
                out.add(options.get(j));
            }
            DIG_DECISIONS.incrementAndGet();
            return out;
        } catch (RuntimeException e) {
            Failures.fail("HandSolver.chooseDig", e);
            FAILS.incrementAndGet();
            return null;
        } finally {
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    // ------------------------------------------------------------------ helpers

    private static List<Card> without(List<Card> hand, int[] drop) {
        final List<Card> out = new ArrayList<>(hand.size());
        outer:
        for (int i = 0; i < hand.size(); i++) {
            for (int d : drop) {
                if (d == i) {
                    continue outer;
                }
            }
            out.add(hand.get(i));
        }
        return out;
    }

    /** All k-subsets of 0..n-1, in lexicographic order. */
    static List<int[]> subsets(int n, int k) {
        final List<int[]> out = new ArrayList<>();
        if (k < 0 || k > n) {
            return out;
        }
        final int[] c = new int[k];
        for (int i = 0; i < k; i++) {
            c[i] = i;
        }
        while (true) {
            out.add(c.clone());
            int i = k - 1;
            while (i >= 0 && c[i] == n - k + i) {
                i--;
            }
            if (i < 0) {
                return out;
            }
            c[i]++;
            for (int j = i + 1; j < k; j++) {
                c[j] = c[j - 1] + 1;
            }
        }
    }
}
