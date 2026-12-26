package forge.azbridge;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The builder's SPELL net forward ({@link BuilderNet#forward}, game 1: no rebuild context, no mana facts) on the GPU, for
 * the re-query decode (the stack's buildspellrequery), which asks the spell net again before every spell step. the stack's buildergpu.
 *
 * <p>*** ONE QUERY'S RESULT NEVER DEPENDS ON ITS BATCH-MATES. *** Building threads hand their queries to a shared queue
 * and block; executor lanes run whatever has queued, up to MAXB at a time. Rollout replays rebuild their
 * base game's decks and must get them again, so every kernel computes a query's values from that query alone, each sum
 * in a fixed order inside one block, and the tiled products sum every output over k in order whatever tile its row
 * lands in. Nothing uses atomics.
 *
 * <p>*** WHAT IS COMPUTED ONCE, AND WHY THAT IS THE SAME FUNCTION. *** A card token's first layer reads the card's static
 * vector and three count features. The static part is fixed for a net and a universe, so it is computed once per slot
 * on the CPU and each query adds only the count part. The skill and event conditioning inputs are fixed for a run, so
 * their outputs are computed once. Each attention pool's query is its learned seed, fixed for a net, so it is projected
 * once. The format context is the one {@link NetBuilder} pools on the CPU. None of these reads anything a query varies.
 *
 * <p>*** NOT BIT-EXACT WITH THE CPU NET. *** Sums run in a different order (block reductions, the static part summed
 * apart from the count part), GELU is the exact erf form where the CPU uses a table, and the softmax uses expf. The
 * check is the CPU's own: the blob's torch parity cases within its tolerance ({@link #main}). A corpus built on this
 * path is its own run condition.
 */
final class GpuBuilderJ {
    static final boolean ON = Stack.flag("buildergpu");
    /** the most queries one pass takes. */
    static final int MAXB = 32;
    /** executor lanes per engine, so one lane's host work overlaps another's device work. */
    static final int LANES = 2;

    static final AtomicLong QUERIES = new AtomicLong();
    static final AtomicLong PASSES = new AtomicLong();
    static final AtomicLong WAIT_NS = new AtomicLong();

    private static final String KERNELS = String.join("\n",
            "#define NEG_INF __int_as_float(0xff800000)",
            "__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f)); }",
            // block-wide sum, fixed tree order (blockDim.x a power of two): deterministic
            "__device__ float bsum(float v, float* sh) {",
            "  int t = threadIdx.x; sh[t] = v; __syncthreads();",
            "  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }",
            "  float r = sh[0]; __syncthreads(); return r; }",
            // torch LayerNorm over the block's D values: biased variance, eps inside the sqrt
            "__device__ float lnorm(float v, float w, float b, float* sh) {",
            "  float mean = bsum(v, sh) / D; float c = v - mean; float var = bsum(c * c, sh) / D;",
            "  return c * (1.0f / sqrtf(var + 1e-5f)) * w + b; }",
            // 1. a card token's first layer: the slot's precomputed static part plus its count features, LayerNorm, GELU
            "extern \"C\" __global__ void k_tok(const float* S0, const float* Wc, const float* lnW, const float* lnB,",
            "    const float* cnt, const float* lim, int S, float* hid) {",
            "  __shared__ float sh[D];",
            "  int b = blockIdx.x, s = blockIdx.y, p = threadIdx.x;",
            "  float c = cnt[b * S + s], l = lim[b * S + s];",
            "  float L = fmaxf(l, 1.0f), rem = fmaxf(l - c, 0.0f);",
            "  float v = S0[(long)s * D + p] + Wc[p * 3] * (c / L) + Wc[p * 3 + 1] * (rem / L)",
            "      + Wc[p * 3 + 2] * (c > 0.0f ? 1.0f : 0.0f);",
            "  hid[((long)b * S + s) * D + p] = gelu(lnorm(v, lnW[p], lnB[p], sh)); }",
            // 2. out = in W^T + bias on T rows of D: 32x64 output tiles, every output summed over k in order 0..D-1, so a
            // row's values do not depend on which tile or batch it landed in
            "extern \"C\" __global__ void k_mm(const float* in, int T, const float* w, const float* bias, int N, float* out) {",
            "  __shared__ float As[32][33]; __shared__ float Bs[32][65];",
            "  int r0 = blockIdx.x * 32, c0 = blockIdx.y * 64;",
            "  int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;",
            "  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};",
            "  for (int k0 = 0; k0 < D; k0 += 32) {",
            "    for (int i = tid; i < 32 * 32; i += 256) { int r = i >> 5, k = i & 31;",
            "      As[k][r] = r0 + r < T ? in[(long)(r0 + r) * D + k0 + k] : 0.0f; }",
            "    for (int i = tid; i < 64 * 32; i += 256) { int c = i >> 5, k = i & 31;",
            "      Bs[k][c] = w[(long)(c0 + c) * D + k0 + k]; }",
            "    __syncthreads();",
            "    for (int k = 0; k < 32; k++) { float a0 = As[k][ty * 2], a1 = As[k][ty * 2 + 1];",
            "      for (int j = 0; j < 4; j++) { float bv = Bs[k][tx * 4 + j]; acc[0][j] += a0 * bv; acc[1][j] += a1 * bv; } }",
            "    __syncthreads(); }",
            "  for (int i = 0; i < 2; i++) { int r = r0 + ty * 2 + i; if (r >= T) continue;",
            "    for (int j = 0; j < 4; j++) { int c = c0 + tx * 4 + j; out[(long)r * N + c] = acc[i][j] + bias[c]; } } }",
            // 3. the deck view (set 0: slots with copies placed) and the pool view (set 1: slots the pool holds): one seed
            // query's attention over the set's tokens per head, the output projection, LayerNorm. An empty set is the
            // LayerNorm of a zero vector, as SetPool returns it. KV rows hold [K deck | V deck | K pool | V pool].
            "extern \"C\" __global__ void k_pool(const float* KV, const float* cnt, const float* lim, int S, const float* q,",
            "    const float* outW, const float* outB, const float* nW, const float* nB, float* ctx) {",
            "  extern __shared__ float sm[]; float* sc = sm; float* attn = sm + HEADS * S; float* red = attn + D;",
            "  int b = blockIdx.x, set = blockIdx.y, p = threadIdx.x;",
            "  const float* qv = q + set * D; const float scale = 1.0f / sqrtf((float)HD);",
            "  int kOff = set * 2 * D, vOff = kOff + D;",
            "  float nv = 0.0f;",
            "  for (int t = p; t < S; t += D) nv += (set == 0 ? cnt[b * S + t] > 0.0f : lim[b * S + t] > 0.0f) ? 1.0f : 0.0f;",
            "  float n = bsum(nv, red);",
            "  for (int i = p; i < HEADS * S; i += D) { int h = i / S, t = i - h * S;",
            "    bool valid = set == 0 ? cnt[b * S + t] > 0.0f : lim[b * S + t] > 0.0f; float dsum = 0.0f;",
            "    if (valid) { const float* kr = KV + ((long)b * S + t) * 4 * D + kOff + h * HD;",
            "      for (int j = 0; j < HD; j++) dsum += qv[h * HD + j] * kr[j]; }",
            "    sc[i] = valid ? dsum * scale : NEG_INF; }",
            "  __syncthreads();",
            "  if (p < HEADS) { float* r = sc + p * S; float mx = NEG_INF;",
            "    for (int t = 0; t < S; t++) mx = fmaxf(mx, r[t]);",
            "    float s = 0.0f; for (int t = 0; t < S; t++) { float e = r[t] == NEG_INF ? 0.0f : expf(r[t] - mx); r[t] = e; s += e; }",
            "    float inv = s > 0.0f ? 1.0f / s : 0.0f; for (int t = 0; t < S; t++) r[t] = r[t] * inv; }",
            "  __syncthreads();",
            "  int h = p / HD; float acc = 0.0f;",
            "  for (int t = 0; t < S; t++) { float a = sc[h * S + t]; if (a != 0.0f) acc += a * KV[((long)b * S + t) * 4 * D + vOff + p]; }",
            "  attn[p] = acc; __syncthreads();",
            "  float o = 0.0f;",
            "  if (n > 0.0f) { const float* W = outW + (long)set * D * D;",
            "    for (int j = 0; j < D; j++) o += W[(long)p * D + j] * attn[j]; o = outB[set * D + p] + o; }",
            "  ctx[(long)b * 3 * D + set * D + p] = lnorm(o, nW[set * D + p], nB[set * D + p], red); }",
            // 4. the context ([deck | pool | format] plus the conditioning outputs, in the CPU's order) and the heads:
            // the query, the value, the pick head's projection of the context
            "extern \"C\" __global__ void k_head(const float* pools, const float* fmt, const float* condA, const float* condB,",
            "    const float* land, int hasLand, const float* qW0, const float* qB0, const float* qW2, const float* qB2,",
            "    const float* vW0, const float* vB0, const float* vW2, const float* vB2, const float* pW, const float* pB,",
            "    int hasPick, float* query, float* pickP, float* value) {",
            "  extern __shared__ float sm[]; float* cx = sm; float* hid = sm + 3 * D; float* red = hid + D;",
            "  int b = blockIdx.x, p = threadIdx.x;",
            "  for (int i = p; i < 3 * D; i += D) { float v = i < 2 * D ? pools[(long)b * 3 * D + i] : fmt[i - 2 * D];",
            "    v = v + condA[i]; v = v + condB[i]; if (hasLand) v = v + land[(long)b * 3 * D + i]; cx[i] = v; }",
            "  __syncthreads();",
            "  float a = 0.0f; for (int j = 0; j < 3 * D; j++) a += qW0[(long)p * 3 * D + j] * cx[j];",
            "  hid[p] = gelu(qB0[p] + a); __syncthreads();",
            "  float qo = 0.0f; for (int j = 0; j < D; j++) qo += qW2[(long)p * D + j] * hid[j];",
            "  query[(long)b * D + p] = qB2[p] + qo; __syncthreads();",
            "  float va = 0.0f; for (int j = 0; j < 3 * D; j++) va += vW0[(long)p * 3 * D + j] * cx[j];",
            "  float vh = gelu(vB0[p] + va);",
            "  float v = bsum(vW2[p] * vh, red); if (p == 0) value[b] = vB2[0] + v;",
            "  if (hasPick) { float pa = 0.0f; for (int j = 0; j < 3 * D; j++) pa += pW[(long)p * 3 * D + j] * cx[j];",
            "    pickP[(long)b * D + p] = pB[p] + pa; } }",
            // 5. each slot's logit: the pointer dot with the query, plus the pick head's residual g([t; P; t*P])
            "extern \"C\" __global__ void k_score(const float* tok, int S, const float* query, const float* pickP, int hasPick,",
            "    const float* aW, const float* aB, const float* bW, const float* bB, float* logits) {",
            "  extern __shared__ float sm[]; float* x = sm; float* red = sm + 3 * D;",
            "  int b = blockIdx.x, s = blockIdx.y, p = threadIdx.x;",
            "  float t = tok[((long)b * S + s) * D + p];",
            "  float lg = bsum(query[(long)b * D + p] * t, red) * (1.0f / sqrtf((float)D));",
            "  if (hasPick) { float pp = pickP[(long)b * D + p]; x[p] = t; x[D + p] = pp; x[2 * D + p] = t * pp; __syncthreads();",
            "    float m = 0.0f; for (int k = 0; k < 3 * D; k++) m += aW[(long)p * 3 * D + k] * x[k];",
            "    float r = bsum(bW[p] * gelu(aB[p] + m), red); lg = lg + (bB[0] + r); }",
            "  if (p == 0) logits[(long)b * S + s] = lg; }");

    private static final String[] NAMES = {"k_tok", "k_mm", "k_pool", "k_head", "k_score"};

    private final int d;
    private final int heads;
    private final int slots;
    private final boolean hasLand;
    private final boolean hasPick;
    private final float landCentre;
    private final float landUnit;
    private final SetPolicyNet.Mlp landProj;
    // host copies of what each lane uploads
    private final float[] s0, wc, lnW, lnB, w3, b3, wkv, bkv, q2, outW2, outB2, nW2, nB2, fmt, condA, condB;
    private final float[] qW0, qB0, qW2, qB2, vW0, vB0, vW2, vB2, pW, pB, aW, aB, bW, bB;
    private final LinkedBlockingQueue<Req> queue = new LinkedBlockingQueue<>();
    private final List<Thread> lanes = new ArrayList<>();

    private record Req(float[] counts, float[] limits, float[] land, float[] logits, float[] value,
                       CompletableFuture<Void> done) {
    }

    private static final Map<String, GpuBuilderJ> REG = new java.util.HashMap<>();

    /** The engine for this net on this universe at this run's skill and event, shared by every builder that asks. */
    static synchronized GpuBuilderJ acquire(BuilderNet net, float[] statics, int slots, float[] formatCtx, float skill,
                                            float isTraditional, String universe) {
        if (net.source() == null) {
            throw new IllegalStateException("the spell net carries no loader: the GPU path reads its weights from it");
        }
        final String key = net.source().signature + "/" + universe + "/" + skill + "/" + isTraditional + "/" + slots;
        GpuBuilderJ g = REG.get(key);
        if (g == null) {
            g = new GpuBuilderJ(net.source(), statics, slots, formatCtx, skill, isTraditional, LANES);
            REG.put(key, g);
        }
        return g;
    }

    GpuBuilderJ(BuilderNetLoader L, float[] statics, int slots, float[] formatCtx, float skill, float isTraditional,
                int nLanes) {
        final Map<String, float[]> t = L.tensors;
        this.d = L.dModel;
        this.heads = L.nHeads;
        this.slots = slots;
        final int sd = L.staticDim;
        final int cin = sd + SetPolicyNet.COUNT_DIM;
        if (Integer.bitCount(d) != 1 || d > 1024 || d % 64 != 0 || d % heads != 0) {
            throw new IllegalStateException("the GPU builder needs d_model a power of two, a multiple of 64, at most 1024 "
                    + "and divisible by the heads; got d " + d + ", heads " + heads);
        }
        if (t.containsKey("mana_feat_proj.0.weight")) {
            throw new IllegalStateException("the GPU builder runs the SPELL net; this net reads mana facts");
        }
        // the card projection's first layer, split: the static part per slot (once), the count part per query
        final float[] w0 = need(t, "card_proj.0.weight", d * cin);
        final float[] b0 = need(t, "card_proj.0.bias", d);
        s0 = new float[slots * d];
        wc = new float[d * 3];
        for (int o = 0; o < d; o++) {
            for (int c = 0; c < 3; c++) {
                wc[o * 3 + c] = w0[o * cin + sd + c];
            }
        }
        for (int s = 0; s < slots; s++) {
            for (int o = 0; o < d; o++) {
                float acc = 0f;
                final int wo = o * cin;
                final int so = s * sd;
                for (int k = 0; k < sd; k++) {
                    acc += w0[wo + k] * statics[so + k];
                }
                s0[s * d + o] = b0[o] + acc;
            }
        }
        lnW = need(t, "card_proj.1.weight", d);
        lnB = need(t, "card_proj.1.bias", d);
        w3 = need(t, "card_proj.3.weight", d * d);
        b3 = need(t, "card_proj.3.bias", d);
        // the two pools: set_pool is the DECK encoder, pool_encoder the POOL encoder (BuilderNetLoader.build)
        final String[] pools = {"set_pool", "pool_encoder"};
        wkv = new float[4 * d * d];
        bkv = new float[4 * d];
        q2 = new float[2 * d];
        outW2 = new float[2 * d * d];
        outB2 = new float[2 * d];
        nW2 = new float[2 * d];
        nB2 = new float[2 * d];
        for (int k = 0; k < 2; k++) {
            final String pf = pools[k];
            final float[] inW = need(t, pf + ".attn.in_proj_weight", 3 * d * d);
            final float[] inB = need(t, pf + ".attn.in_proj_bias", 3 * d);
            final float[] seed = need(t, pf + ".query", d);
            final float[] qb = new float[d];
            System.arraycopy(inB, 0, qb, 0, d);
            final float[] qk = new float[d];
            Linalg.matvec(inW, d, d, seed, qb, qk);
            System.arraycopy(qk, 0, q2, k * d, d);
            // rows [d, 2d) are K, [2d, 3d) are V
            System.arraycopy(inW, d * d, wkv, (2 * k) * d * d, d * d);
            System.arraycopy(inW, 2 * d * d, wkv, (2 * k + 1) * d * d, d * d);
            System.arraycopy(inB, d, bkv, (2 * k) * d, d);
            System.arraycopy(inB, 2 * d, bkv, (2 * k + 1) * d, d);
            System.arraycopy(need(t, pf + ".attn.out_proj.weight", d * d), 0, outW2, k * d * d, d * d);
            System.arraycopy(need(t, pf + ".attn.out_proj.bias", d), 0, outB2, k * d, d);
            System.arraycopy(need(t, pf + ".norm.weight", d), 0, nW2, k * d, d);
            System.arraycopy(need(t, pf + ".norm.bias", d), 0, nB2, k * d, d);
        }
        if (formatCtx == null || formatCtx.length != d) {
            throw new IllegalArgumentException("the format context is required (NetBuilder pools it once per set)");
        }
        fmt = formatCtx.clone();
        // the run's fixed conditioning: skill, then event (the CPU adds them in that order)
        final int ctx = 3 * d;
        final SetPolicyNet.Mlp skillP = mlp(t, "skill_proj", BuilderNet.SKILL_FEATS, d, ctx);
        final SetPolicyNet.Mlp eventP = mlp(t, "event_proj", 1, d, ctx);
        final float[] sf = new float[BuilderNet.SKILL_FEATS];
        DraftNet.skillFeatures(skill, sf);
        condA = new float[ctx];
        skillP.apply(sf, new float[d], condA);
        condB = new float[ctx];
        eventP.apply(new float[]{isTraditional}, new float[d], condB);
        hasLand = t.containsKey("land_proj.0.weight");
        landProj = hasLand ? mlp(t, "land_proj", 1, d, ctx) : null;
        final float[] ls = hasLand ? need(t, "land_input.scale", 2) : new float[]{0f, 1f};
        landCentre = ls[0];
        landUnit = ls[1];
        qW0 = need(t, "query_head.0.weight", d * ctx);
        qB0 = need(t, "query_head.0.bias", d);
        qW2 = need(t, "query_head.2.weight", d * d);
        qB2 = need(t, "query_head.2.bias", d);
        vW0 = need(t, "value_head.0.weight", d * ctx);
        vB0 = need(t, "value_head.0.bias", d);
        vW2 = need(t, "value_head.2.weight", d);
        vB2 = need(t, "value_head.2.bias", 1);
        hasPick = t.containsKey("pick_on") && t.get("pick_on")[0] == 1f;
        pW = hasPick ? need(t, "pick_proj.weight", d * ctx) : new float[1];
        pB = hasPick ? need(t, "pick_proj.bias", d) : new float[1];
        aW = hasPick ? need(t, "pick_mlp.0.weight", d * 3 * d) : new float[1];
        aB = hasPick ? need(t, "pick_mlp.0.bias", d) : new float[1];
        bW = hasPick ? need(t, "pick_mlp.2.weight", d) : new float[1];
        bB = hasPick ? need(t, "pick_mlp.2.bias", 1) : new float[1];
        for (int i = 0; i < Math.max(1, nLanes); i++) {
            final CompletableFuture<Void> ready = new CompletableFuture<>();
            final Thread th = new Thread(() -> lane(ready), "gpu-builder-" + i);
            th.setDaemon(true);
            th.start();
            ready.join();
            lanes.add(th);
        }
    }

    private static float[] need(Map<String, float[]> t, String name, int n) {
        final float[] a = t.get(name);
        if (a == null || a.length != n) {
            throw new IllegalStateException("tensor '" + name + "' is " + (a == null ? "absent" : a.length + " floats")
                    + ", the GPU builder needs " + n);
        }
        return a;
    }

    private static SetPolicyNet.Mlp mlp(Map<String, float[]> t, String pf, int in, int hid, int out) {
        return new SetPolicyNet.Mlp(
                new SetPolicyNet.Linear(need(t, pf + ".0.weight", in * hid), need(t, pf + ".0.bias", hid), in, hid),
                new SetPolicyNet.Linear(need(t, pf + ".2.weight", hid * out), need(t, pf + ".2.bias", out), hid, out));
    }

    /**
     * One query: as {@link BuilderNet#forward} with no rebuild context and no mana facts. Fills {@code logits} for every
     * slot and {@code legal} as the CPU sets it; returns the value. Blocks until its pass is done.
     */
    float forward(float[] counts, float[] limits, float landCount, float[] logits, boolean[] legal) {
        if (Float.isNaN(landCount) == hasLand) {
            throw new IllegalArgumentException(hasLand ? "this spell net reads the land count and was handed none"
                    : "a land count was passed to a spell net without land_proj");
        }
        for (int i = 0; i < slots; i++) {
            legal[i] = limits[i] - counts[i] > 0f && limits[i] > 0f;
        }
        float[] land = null;
        if (hasLand) {
            land = new float[3 * d];
            landProj.apply(new float[]{(landCount - landCentre) / landUnit}, new float[d], land);
        }
        final float[] value = new float[1];
        final Req r = new Req(java.util.Arrays.copyOf(counts, slots), java.util.Arrays.copyOf(limits, slots), land,
                logits, value, new CompletableFuture<>());
        final long t0 = System.nanoTime();
        queue.add(r);
        r.done.join();
        WAIT_NS.addAndGet(System.nanoTime() - t0);
        QUERIES.incrementAndGet();
        return value[0];
    }

    /** Several queries handed over together (the parity check's batch): returns each one's value. */
    float[] forwardAll(List<float[]> counts, List<float[]> limits, List<float[]> logits) {
        final List<Req> rs = new ArrayList<>();
        for (int i = 0; i < counts.size(); i++) {
            rs.add(new Req(counts.get(i), limits.get(i), null, logits.get(i), new float[1], new CompletableFuture<>()));
        }
        queue.addAll(rs);
        final float[] v = new float[rs.size()];
        for (int i = 0; i < rs.size(); i++) {
            rs.get(i).done.join();
            v[i] = rs.get(i).value[0];
        }
        return v;
    }

    private void lane(CompletableFuture<Void> ready) {
        final GpuKernels k;
        final int S = slots;
        final int D = d;
        final MemorySegment dS0, dWc, dLnW, dLnB, dW3, dB3, dWkv, dBkv, dQ, dOutW, dOutB, dNW, dNB, dFmt, dCondA, dCondB;
        final MemorySegment dQW0, dQB0, dQW2, dQB2, dVW0, dVB0, dVW2, dVB2, dPW, dPB, dAW, dAB, dBW, dBB;
        final MemorySegment dIn, dCnt, dLim, dLand, dHid, dTok, dKV, dCtx, dQuery, dPick, dOut, dLogits, dValue, hIn, hOut;
        try {
            k = new GpuKernels("gpubuilder", KERNELS,
                    new String[]{"--fmad=false", "-DD=" + D, "-DHEADS=" + heads, "-DHD=" + (D / heads)}, NAMES);
            dS0 = k.upload(s0);
            dWc = k.upload(wc);
            dLnW = k.upload(lnW);
            dLnB = k.upload(lnB);
            dW3 = k.upload(w3);
            dB3 = k.upload(b3);
            dWkv = k.upload(wkv);
            dBkv = k.upload(bkv);
            dQ = k.upload(q2);
            dOutW = k.upload(outW2);
            dOutB = k.upload(outB2);
            dNW = k.upload(nW2);
            dNB = k.upload(nB2);
            dFmt = k.upload(fmt);
            dCondA = k.upload(condA);
            dCondB = k.upload(condB);
            dQW0 = k.upload(qW0);
            dQB0 = k.upload(qB0);
            dQW2 = k.upload(qW2);
            dQB2 = k.upload(qB2);
            dVW0 = k.upload(vW0);
            dVB0 = k.upload(vB0);
            dVW2 = k.upload(vW2);
            dVB2 = k.upload(vB2);
            dPW = k.upload(pW);
            dPB = k.upload(pB);
            dAW = k.upload(aW);
            dAB = k.upload(aB);
            dBW = k.upload(bW);
            dBB = k.upload(bB);
            final long inFloats = 2L * MAXB * S + 3L * MAXB * D;
            dIn = k.dzero(4L * inFloats);
            dCnt = dIn;
            dLim = GpuNetJ.Ffm.off(dIn, 4L * MAXB * S);
            dLand = GpuNetJ.Ffm.off(dIn, 8L * MAXB * S);
            dHid = k.dalloc(4L * MAXB * S * D);
            dTok = k.dalloc(4L * MAXB * S * D);
            dKV = k.dalloc(16L * MAXB * S * D);
            dCtx = k.dalloc(12L * MAXB * D);
            dQuery = k.dalloc(4L * MAXB * D);
            dPick = k.dalloc(4L * MAXB * D);
            dOut = k.dalloc(4L * MAXB * S + 4L * MAXB);
            dLogits = dOut;
            dValue = GpuNetJ.Ffm.off(dOut, 4L * MAXB * S);
            hIn = k.hostAlloc(4L * inFloats);
            hOut = k.hostAlloc(4L * MAXB * S + 4L * MAXB);
            k.sync();
            ready.complete(null);
        } catch (Throwable t) {
            ready.completeExceptionally(t);
            return;
        }
        final List<Req> batch = new ArrayList<>(MAXB);
        while (!Thread.currentThread().isInterrupted()) {
            try {
                batch.add(queue.take());
            } catch (InterruptedException e) {
                break;
            }
            queue.drainTo(batch, MAXB - 1);
            try {
                final int B = batch.size();
                for (int b = 0; b < B; b++) {
                    final Req r = batch.get(b);
                    MemorySegment.copy(r.counts, 0, hIn, java.lang.foreign.ValueLayout.JAVA_FLOAT, 4L * b * S, S);
                    MemorySegment.copy(r.limits, 0, hIn, java.lang.foreign.ValueLayout.JAVA_FLOAT,
                            4L * MAXB * S + 4L * b * S, S);
                    if (hasLand) {
                        MemorySegment.copy(r.land, 0, hIn, java.lang.foreign.ValueLayout.JAVA_FLOAT,
                                8L * MAXB * S + 4L * b * 3 * D, 3 * D);
                    }
                }
                k.copyAsync(dCnt, hIn, 4L * B * S, 1);
                k.copyAsync(dLim, GpuNetJ.Ffm.off(hIn, 4L * MAXB * S), 4L * B * S, 1);
                if (hasLand) {
                    k.copyAsync(dLand, GpuNetJ.Ffm.off(hIn, 8L * MAXB * S), 12L * B * D, 1);
                }
                final int rows = B * S;
                k.launch("k_tok", B, S, D, 0, dS0, dWc, dLnW, dLnB, dCnt, dLim, S, dHid);
                k.launch("k_mm", (rows + 31) / 32, D / 64, 256, 0, dHid, rows, dW3, dB3, D, dTok);
                k.launch("k_mm", (rows + 31) / 32, 4 * D / 64, 256, 0, dTok, rows, dWkv, dBkv, 4 * D, dKV);
                k.launch("k_pool", B, 2, D, 4 * (heads * S + 2 * D), dKV, dCnt, dLim, S, dQ, dOutW, dOutB, dNW, dNB,
                        dCtx);
                k.launch("k_head", B, 1, D, 4 * (5 * D), dCtx, dFmt, dCondA, dCondB, dLand, hasLand ? 1 : 0, dQW0, dQB0,
                        dQW2, dQB2, dVW0, dVB0, dVW2, dVB2, dPW, dPB, hasPick ? 1 : 0, dQuery, dPick, dValue);
                k.launch("k_score", B, S, D, 4 * (4 * D), dTok, S, dQuery, dPick, hasPick ? 1 : 0, dAW, dAB, dBW, dBB,
                        dLogits);
                k.copyAsync(hOut, dLogits, 4L * B * S, 2);
                k.copyAsync(GpuNetJ.Ffm.off(hOut, 4L * MAXB * S), dValue, 4L * B, 2);
                k.sync();
                PASSES.incrementAndGet();
                for (int b = 0; b < B; b++) {
                    final Req r = batch.get(b);
                    MemorySegment.copy(hOut, java.lang.foreign.ValueLayout.JAVA_FLOAT, 4L * b * S, r.logits, 0, S);
                    r.value[0] = hOut.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, (long) MAXB * S + b);
                    r.done.complete(null);
                }
            } catch (Throwable t) {
                for (Req r : batch) {
                    r.done.completeExceptionally(t);
                }
            }
            batch.clear();
        }
        k.free();
    }



    private static double err(float got, float want) {
        return Math.abs((double) got - want) / Math.max(1.0, Math.abs((double) want));
    }

    static String readout() {
        final long q = QUERIES.get();
        return String.format("GPU BUILDER: %d queries in %d passes (%.1f per pass), %.3f ms waited per query", q,
                PASSES.get(), PASSES.get() == 0 ? 0.0 : (double) q / PASSES.get(),
                q == 0 ? 0.0 : WAIT_NS.get() / 1e6 / q);
    }

    /**
     * Does the GPU builder compute the blob's torch outputs? For every parity case of a spell-net blob that the GPU path
     * covers (no rebuild context, no mana facts, no sideboard): the case alone, then the case among perturbed copies of
     * itself in ONE batch, which must give the same bits (a result may not depend on its batch-mates).
     */
    public static void main(String[] args) throws Exception {
        final BuilderNetLoader L = BuilderNetLoader.read(args[0]);
        final BuilderNet net = L.build();
        double worst = 0.0;
        int run = 0;
        boolean invariant = true;
        for (SetNetBlob.Case c : L.cases) {
            final Map<String, float[]> in = c.in;
            if (in.containsKey("out.sb_in") || in.containsKey("in.board_ctx") || in.containsKey("in.mana_feats")
                    || in.containsKey("in.land_count")) {
                System.out.printf("  %-12s skipped (outside the GPU path)%n", c.name);
                continue;
            }
            final int S = c.shape.get("in.deck_counts")[1];
            final int fmtN = c.shape.get("in.format_static")[1];
            final BuilderNet.Scratch s = net.scratch(S, fmtN);
            final float[] fmtCtx = net.poolFormat(in.get("in.format_static"), fmtN, s);
            final GpuBuilderJ g = new GpuBuilderJ(L, in.get("in.deck_static"), S, fmtCtx, in.get("in.skill")[0],
                    in.get("in.is_traditional")[0], 1);
            final float[] lg = new float[S];
            final boolean[] legal = new boolean[S];
            final float v = g.forward(in.get("in.deck_counts"), in.get("in.deck_limits"), BuilderNet.NO_LAND_COUNT, lg,
                    legal);
            final float[] want = in.get("out.logits");
            final float[] wantLegal = in.get("in.cand_legal");
            double w = err(v, in.get("out.value")[0]);
            for (int i = 0; i < S; i++) {
                if (legal[i] != (wantLegal[i] != 0f)) {
                    throw new IllegalStateException(c.name + ": legality disagrees at slot " + i);
                }
                if (legal[i]) {
                    w = Math.max(w, err(lg[i], want[i]));
                }
            }
            // the same query among perturbed batch-mates: every copy of the case must come back bit-identical
            final List<float[]> cs = new ArrayList<>();
            final List<float[]> ls = new ArrayList<>();
            final List<float[]> outs = new ArrayList<>();
            final java.util.Random rng = new java.util.Random(7);
            for (int j = 0; j < Math.min(MAXB, 9); j++) {
                final float[] cnt = in.get("in.deck_counts").clone();
                if (j % 2 == 1) {
                    final int at = rng.nextInt(S);
                    cnt[at] = Math.min(in.get("in.deck_limits")[at], cnt[at] + 1f);
                }
                cs.add(cnt);
                ls.add(in.get("in.deck_limits").clone());
                outs.add(new float[S]);
            }
            final float[] vs = g.forwardAll(cs, ls, outs);
            for (int j = 0; j < cs.size(); j += 2) {
                if (vs[j] != v || !java.util.Arrays.equals(outs.get(j), lg)) {
                    invariant = false;
                    System.out.printf("  %-12s copy %d in a batch differs from the query alone%n", c.name, j);
                }
            }
            System.out.printf("  %-12s slots=%-3d value %+.6f vs %+.6f  max|diff| %.3e%n", c.name, S, v,
                    in.get("out.value")[0], w);
            worst = Math.max(worst, w);
            run++;
        }
        System.out.printf("%nGPU builder: %d cases, worst max|diff| %.3e (tolerance 1e-5), batch-invariant: %s%n", run,
                worst, invariant);
        if (run == 0 || !(worst <= 1e-5) || !invariant) {
            System.exit(1);
        }
    }
}
