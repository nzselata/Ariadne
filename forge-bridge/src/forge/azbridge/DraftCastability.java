package forge.azbridge;

import java.util.List;
import java.util.Locale;

/**
 * *** THE DRAFTER'S CURVE INPUTS: THE BUILDER'S GOLDFISH, AS A TABLE. *** Per candidate, two numbers (pp, times their pinned scales), both read from
 * the stack's draft_castability.tsv (tools/draft_castability: fitted on the builder's joint goldfish over our decks and
 * lopsided variants of them, ManaSim --castability), its joint_weights.tsv (each turn's reach and empty-turn cost) and its
 * cast_value.tsv (each card's per-cast value):
 * <ol>
 *   <li>CASTABILITY: 100 x the card's per-cast value x (how castable a card of its mana value is in the pool's projected
 *       curve with it added - how castable it is in our usual decks): a fifth 5-drop casts less of its value in time;</li>
 *   <li>EMPTY TURNS: the change in the deck's empty-turn cost (sum over turns of reach x empty-turn pp x the chance of
 *       casting nothing) from the card in place of an average one: a first 2-drop fills turn 2.</li>
 * </ol>
 * The PROJECTED CURVE is the pool's spells in its two colours (DraftRollout.poolPair, the synergy input's rule; every
 * pool spell before two colours are set), counted per mana-value bucket, with the slots a 22-spell deck has left filled
 * by our decks' usual curve and an overfull pool scaled down to 22, so the candidate is the 23rd spell. The table, not
 * a goldfish per pick: drafting must not play games for every candidate. A land candidate gets 0 for both.
 */
final class DraftCastability {
    static final int B = ManaSim.CURVE_BUCKETS;
    /** The spells a deck holds beside the candidate (23 with 17 lands). */
    static final double OTHERS = 22.0;
    /**
     * *** PINNED, AS DraftSynergy.SCALE: each input on the residual column's spread. *** A change needs the drafter's
     * cast_proj first-layer column divided by the same factor (an exact port).
     */
    static final double CAST_SCALE = 39.02, GAP_SCALE = 3.264;

    private final int n;
    private final int[] bucket;           // per universe slot: its mana-value bucket, -1 for a land
    private final int[] mask;             // per slot: its colours
    private final float[] value;          // per slot: per-cast value (cast_value.tsv)
    private final double[][] w = new double[B][B];
    private final double[] q = new double[B];
    private final double[] usual = new double[B];
    private final double[] mix = new double[B];
    private final double[][] ew;          // per turn: the empty-turn chance's weights on the curve
    private final double[] turnCost;      // per turn: reach x empty-turn pp

    private DraftCastability(DraftUniverse u, String tablePath, java.util.Map<String, Double> castValue) {
        n = u.size();
        bucket = new int[n];
        mask = new int[n];
        value = new float[n];
        for (int j = 0; j < n; j++) {
            final forge.item.PaperCard pc = forge.model.FModel.getMagicDb().getCommonCards().getUniqueByName(u.names[j]);
            final boolean land = pc == null || pc.getRules().getType().isLand();
            bucket[j] = land ? -1 : ManaSim.curveBucket(pc.getRules().getManaCost().getCMC());
            mask[j] = DraftRollout.colourMask(u, j);
            value[j] = castValue.getOrDefault(u.names[j].toLowerCase(Locale.ROOT), 0.0).floatValue();
        }
        final java.util.TreeMap<Integer, double[]> empty = new java.util.TreeMap<>();
        boolean gotMix = false;
        int gotBuckets = 0;
        try {
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(tablePath))) {
                final String[] f = ln.split("\t");
                if (f.length < 3 + B + 1 || "bucket".equals(f[0])) {
                    continue;
                }
                final double[] ws = new double[B];
                for (int b = 0; b < B; b++) {
                    ws[b] = Double.parseDouble(f[3 + b]);
                }
                if ("mix".equals(f[0])) {
                    System.arraycopy(ws, 0, mix, 0, B);
                    gotMix = true;
                } else if ("empty".equals(f[0])) {
                    empty.put(Integer.parseInt(f[1]), ws);
                } else {
                    final int m = Integer.parseInt(f[0]) - 1;
                    usual[m] = Double.parseDouble(f[1]);
                    w[m] = ws;
                    q[m] = Double.parseDouble(f[3 + B]);
                    gotBuckets++;
                }
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("draft castability " + tablePath, e);
        }
        final double[] jw = NetBuilder.jointWeights();
        final int H = jw.length - 1;
        if (!gotMix || gotBuckets != B || empty.size() != H) {
            throw new IllegalStateException("draft castability " + tablePath + ": needs " + B + " bucket rows, the mix row and "
                    + H + " empty rows (the joint weights' turns); has " + gotBuckets + ", " + gotMix + ", " + empty.size());
        }
        ew = new double[H][];
        turnCost = new double[H];
        for (int t = 0; t < H; t++) {
            ew[t] = empty.get(t + 1);
            turnCost[t] = jw[t] * NetBuilder.emptyPP(t + 1);
        }
    }

    private static final java.util.Map<String, DraftCastability> BY_UNIVERSE = new java.util.concurrent.ConcurrentHashMap<>();

    /** The stack's tables for this universe (read once per universe), or null when the stack has no castability table. */
    static DraftCastability forUniverse(DraftUniverse u) {
        final String path = Stack.file(Stack.DRAFT_CASTABILITY);
        if (path.isEmpty()) {
            return null;
        }
        if (!NetBuilder.jointOn()) {
            throw new IllegalStateException("the stack has " + Stack.DRAFT_CASTABILITY + " without the joint search's "
                    + Stack.JOINT_WEIGHTS + " and " + Stack.CAST_VALUE + ": the curve inputs read all three");
        }
        return BY_UNIVERSE.computeIfAbsent(u.code, k -> {
            final DraftCastability c = new DraftCastability(u, path, NetBuilder.castValues());
            System.out.println("DRAFT CASTABILITY: " + u.code + " (" + path + ")");
            return c;
        });
    }

    private double castability(int m, double[] x) {
        double s = q[m] * x[m] * x[m];
        for (int b = 0; b < B; b++) {
            s += w[m][b] * x[b];
        }
        return s;
    }

    private double emptyCost(double[] x) {
        double s = 0;
        for (int t = 0; t < turnCost.length; t++) {
            double p = 0;
            for (int b = 0; b < B; b++) {
                p += ew[t][b] * x[b];
            }
            s += turnCost[t] * Math.max(0.0, Math.min(1.0, p));
        }
        return s;
    }

    /**
     * {@code out[2i]}, {@code out[2i+1]}: candidate i's castability and empty-turn inputs (pp) against the seat's pool
     * ({@code counts}, per universe slot) in its colours ({@code colours}, 0 before two are set: every pool spell).
     */
    void compute(float[] counts, int colours, List<Integer> cand, float[] out) {
        final double[] curve = new double[B];
        double have = 0;
        for (int k = 0; k < n; k++) {
            if (counts[k] > 0 && bucket[k] >= 0 && (Integer.bitCount(colours) != 2 || (mask[k] & ~colours) == 0)) {
                curve[bucket[k]] += counts[k];
                have += counts[k];
            }
        }
        double mixSum = 0;
        for (double v : mix) {
            mixSum += v;
        }
        final double[] proj = new double[B];
        for (int b = 0; b < B; b++) {
            proj[b] = have <= OTHERS ? curve[b] + (OTHERS - have) * mix[b] / mixSum : curve[b] * OTHERS / have;
        }
        final double[] without = new double[B];
        for (int b = 0; b < B; b++) {
            without[b] = proj[b] + mix[b] / mixSum;
        }
        final double base = emptyCost(without);
        final double[] with = new double[B];
        for (int i = 0; i < cand.size(); i++) {
            final int c = cand.get(i);
            if (bucket[c] < 0) {
                out[2 * i] = 0f;
                out[2 * i + 1] = 0f;
                continue;
            }
            System.arraycopy(proj, 0, with, 0, B);
            with[bucket[c]] += 1;
            out[2 * i] = (float) (CAST_SCALE * 100.0 * value[c] * (castability(bucket[c], with) - usual[bucket[c]]));
            out[2 * i + 1] = (float) (GAP_SCALE * (emptyCost(with) - base));
        }
    }
}
