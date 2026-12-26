package forge.azbridge;

/**
 * torch's {@code nn.TransformerEncoder} over a short sequence, PRE-NORM and GELU.
 *
 * <p>The Java half of {@code DraftNet.seq_encoder}: two
 * {@code nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2*d, dropout=0.0,
 * batch_first=True, norm_first=True, activation="gelu")} layers over the pick sequence.
 *
 * <p>*** FOUR THINGS HERE DIVERGE SILENTLY IF GUESSED, AND ALL FOUR ARE WRONG IN THE DEFAULT. ***
 * <ul>
 *   <li>{@code norm_first=True} is PRE-norm: {@code x += attn(norm1(x)); x += ff(norm2(x))}.
 *       torch's DEFAULT is post-norm, {@code x = norm1(x + attn(x))}. Both run, both look
 *       plausible, and they are different functions.</li>
 *   <li>{@code activation="gelu"}, not the default ReLU.</li>
 *   <li>{@code dim_feedforward = 2*d_model}, not torch's default 2048.</li>
 *   <li>A pre-norm {@code nn.TransformerEncoder} built with {@code norm=None} applies NO final
 *       norm after the last layer. Adding one is the natural mistake.</li>
 * </ul>
 * The parity harness carries a planted defect for each.
 *
 * <p>Self-attention here is FULL N-to-N, unlike {@link SetPool}'s single learned query, so it is a
 * genuinely separate kernel rather than a special case of one.
 */
final class TransformerEnc {
    /** One pre-norm layer. */
    static final class Layer {
        final int dModel;
        final int nHeads;
        final int headDim;
        final int ffDim;
        final float[] inW;      // (3d, d) packed Q|K|V
        final float[] inB;      // (3d)
        final float[] outW;     // (d, d)
        final float[] outB;     // (d)
        final float[] l1W;      // (ff, d)
        final float[] l1B;
        final float[] l2W;      // (d, ff)
        final float[] l2B;
        final float[] n1W;
        final float[] n1B;
        final float[] n2W;
        final float[] n2B;

        Layer(int dModel, int nHeads, int ffDim, float[] inW, float[] inB, float[] outW,
              float[] outB, float[] l1W, float[] l1B, float[] l2W, float[] l2B,
              float[] n1W, float[] n1B, float[] n2W, float[] n2B) {
            this.dModel = dModel;
            this.nHeads = nHeads;
            this.headDim = dModel / nHeads;
            this.ffDim = ffDim;
            this.inW = inW;
            this.inB = inB;
            this.outW = outW;
            this.outB = outB;
            this.l1W = l1W;
            this.l1B = l1B;
            this.l2W = l2W;
            this.l2B = l2B;
            this.n1W = n1W;
            this.n1B = n1B;
            this.n2W = n2W;
            this.n2B = n2B;
        }
    }

    private final Layer[] layers;
    private final int dModel;

    TransformerEnc(Layer[] layers) {
        this.layers = layers;
        this.dModel = layers[0].dModel;
    }

    /**
     * In place over {@code x} = (n * dModel). No final norm: torch applies one only when
     * TransformerEncoder is constructed with an explicit {@code norm=}, and DraftNet is not.
     */
    void apply(float[] x, int n, Scratch s) {
        for (Layer L : layers) {
            // ---- x = x + selfAttn(norm1(x)) ----
            for (int t = 0; t < n; t++) {
                SetPool.layerNorm(slice(x, t, dModel, s.tmp), L.n1W, L.n1B, s.normed, dModel);
                System.arraycopy(s.normed, 0, s.h, t * dModel, dModel);
            }
            selfAttention(L, s.h, n, s.attn, s);
            for (int i = 0; i < n * dModel; i++) {
                x[i] += s.attn[i];
            }
            // ---- x = x + linear2(gelu(linear1(norm2(x)))) ----
            for (int t = 0; t < n; t++) {
                SetPool.layerNorm(slice(x, t, dModel, s.tmp), L.n2W, L.n2B, s.normed, dModel);
                Linalg.matvec(L.l1W, L.ffDim, dModel, s.normed, L.l1B, s.ff);
                Linalg.gelu(s.ff, 0, L.ffDim);
                Linalg.matvec(L.l2W, dModel, L.ffDim, s.ff, L.l2B, s.normed);
                for (int i = 0; i < dModel; i++) {
                    x[t * dModel + i] += s.normed[i];
                }
            }
        }
    }

    /** Full N-to-N multi-head self-attention over `in` (n * dModel) into `out`. */
    private void selfAttention(Layer L, float[] in, int n, float[] out, Scratch s) {
        final int d = dModel;
        for (int t = 0; t < n; t++) {
            proj(L.inW, 0, L.inB, 0, in, t * d, s.q, t * d, d, d);
            proj(L.inW, d * d, L.inB, d, in, t * d, s.k, t * d, d, d);
            proj(L.inW, 2 * d * d, L.inB, 2 * d, in, t * d, s.v, t * d, d, d);
        }
        final float scale = (float) (1.0 / Math.sqrt(L.headDim));
        java.util.Arrays.fill(out, 0, n * d, 0f);
        for (int t = 0; t < n; t++) {
            for (int h = 0; h < L.nHeads; h++) {
                final int off = h * L.headDim;
                float max = Float.NEGATIVE_INFINITY;
                for (int u = 0; u < n; u++) {
                    float dot = 0f;
                    for (int i = 0; i < L.headDim; i++) {
                        dot += s.q[t * d + off + i] * s.k[u * d + off + i];
                    }
                    s.scores[u] = dot * scale;
                    max = Math.max(max, s.scores[u]);
                }
                float sum = 0f;
                for (int u = 0; u < n; u++) {
                    s.scores[u] = (float) Math.exp(s.scores[u] - max);
                    sum += s.scores[u];
                }
                final float inv = sum > 0f ? 1f / sum : 0f;
                for (int u = 0; u < n; u++) {
                    final float a = s.scores[u] * inv;
                    for (int i = 0; i < L.headDim; i++) {
                        s.ctx[t * d + off + i] += a * s.v[u * d + off + i];
                    }
                }
            }
        }
        for (int t = 0; t < n; t++) {
            Linalg.matvec(L.outW, d, d, sliceOf(s.ctx, t * d, d, s.tmp), L.outB, s.normed);
            System.arraycopy(s.normed, 0, out, t * d, d);
        }
        java.util.Arrays.fill(s.ctx, 0, n * d, 0f);
    }

    private static void proj(float[] w, int wOff, float[] b, int bOff, float[] x, int xOff,
                             float[] dst, int dstOff, int rows, int cols) {
        for (int i = 0; i < rows; i++) {
            float acc = b[bOff + i];
            final int base = wOff + i * cols;
            for (int j = 0; j < cols; j++) {
                acc += w[base + j] * x[xOff + j];
            }
            dst[dstOff + i] = acc;
        }
    }

    private static float[] slice(float[] x, int t, int d, float[] tmp) {
        System.arraycopy(x, t * d, tmp, 0, d);
        return tmp;
    }

    private static float[] sliceOf(float[] x, int off, int d, float[] tmp) {
        System.arraycopy(x, off, tmp, 0, d);
        return tmp;
    }

    static final class Scratch {
        final float[] q;
        final float[] k;
        final float[] v;
        final float[] ctx;
        final float[] h;
        final float[] attn;
        final float[] scores;
        final float[] normed;
        final float[] ff;
        final float[] tmp;

        Scratch(int d, int ffDim, int maxTokens) {
            q = new float[maxTokens * d];
            k = new float[maxTokens * d];
            v = new float[maxTokens * d];
            ctx = new float[maxTokens * d];
            h = new float[maxTokens * d];
            attn = new float[maxTokens * d];
            scores = new float[maxTokens];
            normed = new float[Math.max(d, ffDim)];
            ff = new float[ffDim];
            tmp = new float[d];
        }
    }
}
