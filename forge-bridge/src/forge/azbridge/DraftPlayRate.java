package forge.azbridge;

import java.util.List;
import java.util.Locale;

/**
 * *** THE DRAFTER'S PLAY INPUT: THE CHANCE A CANDIDATE MAKES THIS SEAT'S DECK. *** Per candidate, one number from the
 * stack's play_oncolour.tsv (each card's play rate when its colours lie in its deck's pair) and play_depth.tsv (which
 * pair a pool ends in, by its depth; both refit from our games every generation by tools/card_play_rates):
 * <pre>
 *   p(c)       = max(FLOOR, onplay(c) x P(c's colours lie in the final pair | the pool with c taken))
 *   P(pair)    = softmax over the ten colour pairs of theta[pick] x depth(pair)
 *   depth(pair) = the sum of the pool's 23 best spells castable in the pair, an unfilled slot counting the filler
 * </pre>
 * *** DEPTH, NOT THE POOL'S COLOUR SHARE, IS WHAT DECIDES A SEAT'S PAIR. *** A pool's best-23 strength per pair
 * predicts the pair its deck ends in; how a colour's cards have been flowing adds nothing beyond it. Reading depth
 * also keeps the input honest early: with one or two cards taken every pair is nearly as deep, so an off-colour card
 * keeps most of its chance, and the discount grows only as the pool's pairs separate. theta per pick is fitted to the
 * pairs our decks actually end in (card_play_rates.scan_depth), with the card values and colours written beside it, so
 * this class scores depth exactly as the fit did. A card absent from the depth file is no spell (a land): it never
 * counts toward depth and is never discounted, as a colourless spell is not. Scaled by {@link #SCALE}, pinned.
 */
final class DraftPlayRate {
    /** The floor the trainer's estimate takes: below it every card is equally unplayable. */
    static final double FLOOR = 0.02;
    /**
     * *** PINNED, AS DraftSynergy.SCALE: the input on the residual column's spread. *** A change needs the drafter's
     * play_proj first layer divided by the same factor (an exact port).
     */
    static final double SCALE = 2.4487;
    /** Spells a deck plays: the depth of a pair is its best this many. */
    static final int DECK_SPELLS = 23;
    /** The ten colour pairs as masks (bit b = WUBRG[b]), in card_play_rates.PAIRS order. */
    static final int[] PAIRS = new int[10];

    static {
        int k = 0;
        for (int a = 0; a < 5; a++) {
            for (int b = a + 1; b < 5; b++) {
                PAIRS[k++] = (1 << a) | (1 << b);
            }
        }
    }

    private final int n;
    private final float[] onplay;
    private final boolean[] spell;      // in the depth file: counts toward depth, discounted by colour
    private final double[] value;
    private final int[] mask;
    private final double filler;
    private final double[] theta;       // per pick index: the pool after that pick holds the card taken at it

    private DraftPlayRate(DraftUniverse u, String onPath, String depthPath) {
        n = u.size();
        onplay = new float[n];
        spell = new boolean[n];
        value = new double[n];
        mask = new int[n];
        final java.util.Map<String, Double> on = new java.util.HashMap<>();
        final java.util.Map<String, double[]> cards = new java.util.HashMap<>();
        final java.util.TreeMap<Integer, Double> th = new java.util.TreeMap<>();
        Double fill = null;
        try {
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(onPath))) {
                final String[] f = ln.split("\t");
                if (f.length >= 2) {
                    try {
                        on.put(f[0].toLowerCase(Locale.ROOT), Double.parseDouble(f[1]));
                    } catch (NumberFormatException e) {
                        // a header line
                    }
                }
            }
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(depthPath))) {
                final String[] f = ln.split("\t", -1);
                switch (f[0]) {
                    case "filler" -> fill = Double.parseDouble(f[2]);
                    case "theta" -> th.put(Integer.parseInt(f[1]), Double.parseDouble(f[2]));
                    case "card" -> cards.put(f[1].toLowerCase(Locale.ROOT),
                            new double[]{Double.parseDouble(f[2]), Integer.parseInt(f[3])});
                    case "kind" -> { }
                    default -> throw new IllegalStateException(depthPath + ": unknown row kind " + f[0]);
                }
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("play tables " + onPath + ", " + depthPath, e);
        }
        if (on.isEmpty() || cards.isEmpty() || th.isEmpty() || fill == null) {
            throw new IllegalStateException("play tables " + onPath + ", " + depthPath + ": empty");
        }
        if (th.firstKey() != 0 || th.lastKey() != th.size() - 1) {
            throw new IllegalStateException(depthPath + ": theta must cover pick indices 0.." + (th.size() - 1));
        }
        filler = fill;
        theta = th.values().stream().mapToDouble(Double::doubleValue).toArray();
        final double base = on.values().stream().mapToDouble(Double::doubleValue).average().orElse(0.5);
        for (int j = 0; j < n; j++) {
            final String nm = u.names[j].toLowerCase(Locale.ROOT);
            onplay[j] = (float) (double) on.getOrDefault(nm, base);
            final double[] c = cards.get(nm);
            if (c != null) {
                spell[j] = true;
                value[j] = c[0];
                mask[j] = (int) c[1];
            }
        }
    }

    private static final java.util.Map<String, DraftPlayRate> BY_UNIVERSE = new java.util.concurrent.ConcurrentHashMap<>();

    /** The stack's play tables for this universe (read once per universe), or null when the stack has none. */
    static DraftPlayRate forUniverse(DraftUniverse u) {
        final String on = Stack.file(Stack.PLAY_ONCOLOUR), dp = Stack.file(Stack.PLAY_DEPTH);
        if (on.isEmpty() != dp.isEmpty()) {
            throw new IllegalStateException("the stack holds one of " + Stack.PLAY_ONCOLOUR + " and " + Stack.PLAY_DEPTH
                    + " without the other: the play input reads both");
        }
        if (on.isEmpty()) {
            return null;
        }
        return BY_UNIVERSE.computeIfAbsent(u.code, k -> {
            final DraftPlayRate p = new DraftPlayRate(u, on, dp);
            System.out.println("DRAFT PLAY RATE: " + u.code + " (" + on + ", " + dp + "): depth over the pool's best "
                    + DECK_SPELLS + " spells per pair, filler " + p.filler + ", theta at picks 1/8/15/22/29/36 "
                    + java.util.stream.IntStream.of(0, 7, 14, 21, 28, 35).filter(i -> i < p.theta.length)
                    .mapToObj(i -> String.format(Locale.ROOT, "%.1f", p.theta[i]))
                    .collect(java.util.stream.Collectors.joining(" ")));
            return p;
        });
    }

    /**
     * {@code out[i]}: candidate i's play input against the seat's pool ({@code counts}, copies per universe slot) at
     * global pick index {@code pickIndex}.
     */
    void compute(float[] counts, int pickIndex, List<Integer> cand, float[] out) {
        // each pair's depth now, and what a new castable card would displace from its best 23: the filler of an open
        // slot while the pair holds fewer than 23, else its 23rd best
        final double[] vals = new double[64];
        final double[] depth = new double[PAIRS.length];
        final double[] cut = new double[PAIRS.length];
        final boolean[] full = new boolean[PAIRS.length];
        for (int p = 0; p < PAIRS.length; p++) {
            int m = 0;
            double[] buf = vals;
            for (int k = 0; k < n; k++) {
                if (counts[k] > 0 && spell[k] && (mask[k] & ~PAIRS[p]) == 0) {
                    for (int q = 0; q < (int) counts[k]; q++) {
                        if (m == buf.length) {
                            buf = java.util.Arrays.copyOf(buf, 2 * m);
                        }
                        buf[m++] = value[k];
                    }
                }
            }
            java.util.Arrays.sort(buf, 0, m);                     // ascending: the best are at the end
            double s = 0;
            final int take = Math.min(m, DECK_SPELLS);
            for (int i = 0; i < take; i++) {
                s += buf[m - 1 - i];
            }
            depth[p] = s + filler * (DECK_SPELLS - take);
            full[p] = take == DECK_SPELLS;
            cut[p] = full[p] ? buf[m - DECK_SPELLS] : filler;
        }
        final double t = theta[Math.min(Math.max(pickIndex, 0), theta.length - 1)];
        final double[] u = new double[PAIRS.length];
        for (int i = 0; i < cand.size(); i++) {
            final int c = cand.get(i);
            double in = 1.0;
            if (spell[c] && mask[c] != 0) {
                // the pool with c taken: c joins the best 23 of every pair it is castable in
                double top = Double.NEGATIVE_INFINITY;
                for (int p = 0; p < PAIRS.length; p++) {
                    double d = depth[p];
                    if ((mask[c] & ~PAIRS[p]) == 0) {
                        // an open slot held the filler; a full pair keeps its best 23
                        d += full[p] ? Math.max(0.0, value[c] - cut[p]) : value[c] - filler;
                    }
                    u[p] = t * d;
                    top = Math.max(top, u[p]);
                }
                double z = 0;
                double hit = 0;
                for (int p = 0; p < PAIRS.length; p++) {
                    final double e = Math.exp(u[p] - top);
                    z += e;
                    if ((mask[c] & ~PAIRS[p]) == 0) {
                        hit += e;
                    }
                }
                in = hit / z;
            }
            out[i] = (float) (SCALE * Math.max(FLOOR, onplay[c] * in));
        }
    }
}
