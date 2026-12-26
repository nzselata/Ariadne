package forge.azbridge;

/**
 * Attention pooling: one learned seed query attends over a padded token set -> one vector.
 *
 * <p>The Java half of {@code mtg_deckbuild.net.SetPool}, which is every set->vector reduction the
 * drafter and builder use (pack, drafted pool, format pool, partial deck). Ported rather than
 * approximated: this is the primitive both nets are built out of, so a drift here is a drift in
 * every context vector.
 *
 * <p>*** WHY THE SINGLE-QUERY CASE IS WRITTEN OUT RATHER THAN A GENERAL MHA. ***
 * torch's {@code nn.MultiheadAttention} packs Q, K and V into one {@code in_proj_weight} of
 * (3d, d). With exactly one query the whole thing collapses to: project the seed once, project N
 * tokens twice, one softmax over N per head, one weighted sum. No causal mask, no batching over
 * queries, no attention matrix to materialise. Writing the general form would be more code and
 * more places to disagree with torch.
 *
 * <p>*** AN ALL-PADDING SET IS A ZERO VECTOR, NOT A NaN. *** Softmax over an all-masked row is
 * 0/0. The Python side guards this explicitly (an empty deck is a real input on pick 1), and the
 * two must agree on the value, not merely both avoid crashing.
 */
final class SetPool {
    private final int dModel;
    private final int nHeads;
    private final int headDim;

    private final float[] query;        // (dModel)
    private final float[] inW;          // (3*dModel, dModel) packed Q|K|V, torch's in_proj_weight
    private final float[] inB;          // (3*dModel)
    private final float[] outW;         // (dModel, dModel)
    private final float[] outB;         // (dModel)
    private final float[] normW;        // (dModel)
    private final float[] normB;        // (dModel)

    SetPool(int dModel, int nHeads, float[] query, float[] inW, float[] inB,
            float[] outW, float[] outB, float[] normW, float[] normB) {
        if (dModel % nHeads != 0) {
            throw new IllegalArgumentException("d_model " + dModel + " not divisible by " + nHeads);
        }
        if (inW.length != 3 * dModel * dModel) {
            throw new IllegalArgumentException("in_proj_weight is " + inW.length + ", expected "
                    + (3 * dModel * dModel) + " for packed Q|K|V at d_model " + dModel);
        }
        this.dModel = dModel;
        this.nHeads = nHeads;
        this.headDim = dModel / nHeads;
        this.query = query;
        this.inW = inW;
        this.inB = inB;
        this.outW = outW;
        this.outB = outB;
        this.normW = normW;
        this.normB = normB;
    }

    /**
     * @param tokens (n * dModel) row-major; only the first {@code n} rows are read.
     * @param out    (dModel) destination.
     */
    void pool(float[] tokens, int n, float[] out, Scratch s) {
        java.util.Arrays.fill(out, 0, dModel, 0f);
        if (n <= 0) {
            // *** AN EMPTY SET IS THE NORM'S BIAS, NOT ZEROS. ***
            // torch zero-fills the POOLED vector for an all-masked row and applies the LayerNorm
            // AFTER, so the result is layerNorm(0) = beta. Returning zeros here instead was a live
            // divergence on every seat's FIRST pick of every draft (an empty pool means
            // deck_valid is all false) and on the builder's first step, visible on the logits --
            // not a rounding difference, a different function.
            //
            // Written as the layerNorm of a zero vector rather than a copy of beta so there is ONE
            // definition: if the normalisation ever changes, this follows it.
            SetPool.layerNorm(out, normW, normB, out, dModel);
            return;
        }
        // q = W_q @ query + b_q, from the first dModel rows of the packed in_proj.
        Linalg.matvec(inW, dModel, dModel, query, sliceBias(0), s.q);
        // k and v for every token: rows [dModel, 2*dModel) and [2*dModel, 3*dModel).
        for (int t = 0; t < n; t++) {
            matvecOffset(inW, dModel, dModel, dModel * dModel, tokens, t * dModel,
                    sliceBias(1), s.k, t * dModel);
            matvecOffset(inW, dModel, dModel, 2 * dModel * dModel, tokens, t * dModel,
                    sliceBias(2), s.v, t * dModel);
        }
        final float scale = (float) (1.0 / Math.sqrt(headDim));
        java.util.Arrays.fill(s.ctx, 0, dModel, 0f);
        for (int h = 0; h < nHeads; h++) {
            final int off = h * headDim;
            float max = Float.NEGATIVE_INFINITY;
            for (int t = 0; t < n; t++) {
                float d = 0f;
                for (int i = 0; i < headDim; i++) {
                    d += s.q[off + i] * s.k[t * dModel + off + i];
                }
                s.scores[t] = d * scale;
                max = Math.max(max, s.scores[t]);
            }
            float sum = 0f;
            for (int t = 0; t < n; t++) {
                s.scores[t] = (float) Math.exp(s.scores[t] - max);
                sum += s.scores[t];
            }
            final float inv = sum > 0f ? 1f / sum : 0f;
            for (int t = 0; t < n; t++) {
                final float a = s.scores[t] * inv;
                if (a == 0f) {
                    continue;
                }
                for (int i = 0; i < headDim; i++) {
                    s.ctx[off + i] += a * s.v[t * dModel + off + i];
                }
            }
        }
        Linalg.matvec(outW, dModel, dModel, s.ctx, outB, s.proj);
        layerNorm(s.proj, normW, normB, out, dModel);
    }

    private float[] sliceBias(int part) {
        final float[] b = new float[dModel];
        System.arraycopy(inB, part * dModel, b, 0, dModel);
        return b;
    }

    /** matvec where the weight block starts at {@code wOff} and the input at {@code xOff}. */
    private static void matvecOffset(float[] w, int rows, int cols, int wOff,
                                     float[] x, int xOff, float[] bias, float[] out, int outOff) {
        for (int i = 0; i < rows; i++) {
            float acc = 0f;
            final int base = wOff + i * cols;
            for (int j = 0; j < cols; j++) {
                acc += w[base + j] * x[xOff + j];
            }
            out[outOff + i] = bias == null ? acc : bias[i] + acc;
        }
    }

    /** torch's LayerNorm: normalise over the feature axis with eps INSIDE the sqrt, biased var. */
    static void layerNorm(float[] x, float[] gamma, float[] beta, float[] out, int d) {
        float mean = 0f;
        for (int i = 0; i < d; i++) {
            mean += x[i];
        }
        mean /= d;
        float var = 0f;
        for (int i = 0; i < d; i++) {
            final float c = x[i] - mean;
            var += c * c;
        }
        var /= d;                                   // BIASED, as torch does
        final float inv = (float) (1.0 / Math.sqrt(var + 1e-5));
        for (int i = 0; i < d; i++) {
            out[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
        }
    }

    /** Per-call buffers, so pooling allocates nothing on the hot path. */
    static final class Scratch {
        final float[] q;
        final float[] k;
        final float[] v;
        final float[] ctx;
        final float[] proj;
        final float[] scores;

        Scratch(int dModel, int maxTokens) {
            q = new float[dModel];
            k = new float[maxTokens * dModel];
            v = new float[maxTokens * dModel];
            ctx = new float[dModel];
            proj = new float[dModel];
            scores = new float[maxTokens];
        }
    }
}
