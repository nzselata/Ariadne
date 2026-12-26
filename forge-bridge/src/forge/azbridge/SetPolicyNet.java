package forge.azbridge;

import java.util.List;

/**
 * The drafter and the builder, which are the same network with a different number of contexts.
 *
 * <p>{@code DraftNet} pools deck / pack / format (ctx = 3d); {@code DeckBuilderNet} pools deck /
 * pool / meta / format (ctx = 4d). Everything else is identical: project cards to tokens, pool each
 * set to one vector, concatenate, add zero-init conditioning, then score every candidate by a dot
 * product against a query built from the context. So this is ONE class parameterised by the number
 * of pools rather than two that drift apart.
 *
 * <pre>
 *   tokens[p] = card_proj( [static[p] | count_features[p]] )        (P, d)
 *   ctx       = [ pool_0(set_0) | ... | pool_{K-1}(set_{K-1}) ]     (K*d)
 *   ctx      += cond_j(feat_j)   for each conditioning module       zero-init, additive
 *   query     = query_head(ctx)                                     (d)
 *   logit[p]  = dot(query, tokens[p]) / sqrt(d)
 *   value     = value_head(ctx)
 * </pre>
 *
 * <p>*** THE CONDITIONING MODULES ARE ZERO-INIT AND ADDITIVE, AND THAT IS A TRAP, NOT A DETAIL. ***
 * Omitting one is a near no-op on an untrained net and load-bearing on a trained one -- a trained
 * net served without its conditioning scores far worse, and that absence once manufactured a
 * fictitious "generalisation collapse" plus a string of wrong conclusions. A net that
 * declares conditioning inputs and is handed none must therefore FAIL rather than quietly compute
 * the untrained answer, which is what {@link #score} enforces.
 */
final class SetPolicyNet {
    /** Linear layer, row-major (out, in). */
    static final class Linear {
        final float[] w;
        final float[] b;
        final int in;
        final int out;

        Linear(float[] w, float[] b, int in, int out) {
            if (w.length != (long) in * out) {
                throw new IllegalArgumentException("Linear " + in + "->" + out + " wants "
                        + ((long) in * out) + " weights, got " + w.length);
            }
            this.w = w;
            this.b = b;
            this.in = in;
            this.out = out;
        }

        void apply(float[] x, float[] dst) {
            Linalg.matvec(w, out, in, x, b, dst);
        }
    }

    /** Linear -> GELU -> Linear, the shape every head and conditioning module uses. */
    static final class Mlp {
        final Linear a;
        final Linear b;

        Mlp(Linear a, Linear b) {
            this.a = a;
            this.b = b;
        }

        void apply(float[] x, float[] hid, float[] dst) {
            a.apply(x, hid);
            Linalg.gelu(hid, 0, a.out);
            b.apply(hid, dst);
        }
    }

    /**
     * *** THE RESIDUAL PICK SCORER: logit[i] += g([t_i; P(ctx); t_i * P(ctx)]). ***
     * {@code mtg_deckbuild.net.pick_residual}, shared by the drafter and every builder net (the same tensor names,
     * pick_proj / pick_mlp, in both). The pointer logit is bilinear in the context and the card; g sees the
     * candidate, the context and their product, so a card's score can depend on the pool in ways one dot product
     * cannot express. P reads the context AFTER every conditioning addition -- the vector the query head reads, which
     * {@link #score} leaves in {@code Scratch.ctx} -- and the concatenation order is part of the function: Python
     * builds [t; p; t*p].
     */
    static final class PickHead {
        final Linear proj;     // ctx -> d
        final Mlp mlp;         // 3d -> d -> 1
        final int d;

        PickHead(Linear proj, Mlp mlp) {
            this.proj = proj;
            this.mlp = mlp;
            this.d = proj.out;
            if (mlp.a.in != 3 * d || mlp.b.out != 1) {
                throw new IllegalArgumentException("pick_mlp must map 3d=" + (3 * d) + " -> 1, got "
                        + mlp.a.in + " -> " + mlp.b.out);
            }
        }

        /**
         * Adds the residual to {@code logits[i]} for every candidate {@code i < n} with {@code only == null ||
         * only[i]}. {@code swapOrder} is the parity harness's planted defect ([p; t; t*p]); false everywhere else.
         */
        void add(float[] ctx, float[] tok, int n, boolean[] only, float[] logits, Buf b, boolean swapOrder) {
            proj.apply(ctx, b.p);
            for (int c = 0; c < n; c++) {
                if (only != null && !only[c]) {
                    continue;
                }
                final int t0 = c * d;
                for (int i = 0; i < d; i++) {
                    final float t = tok[t0 + i];
                    final float q = b.p[i];
                    b.x[swapOrder ? d + i : i] = t;
                    b.x[swapOrder ? i : d + i] = q;
                    b.x[2 * d + i] = t * q;
                }
                mlp.apply(b.x, b.hid, b.out);
                logits[c] += b.out[0];
            }
        }

        /** Per-caller buffers, so a decision allocates nothing. */
        static final class Buf {
            final float[] p;
            final float[] x;
            final float[] hid;
            final float[] out = new float[1];

            Buf(int d) {
                p = new float[d];
                x = new float[3 * d];
                hid = new float[d];
            }
        }
    }

    private final int dModel;
    private final int staticDim;
    private final int ctxDim;

    private final Linear cardIn;        // (staticDim + COUNT_DIM) -> d
    private final float[] cardNormW;
    private final float[] cardNormB;
    private final Linear cardOut;       // d -> d
    private final List<SetPool> pools;  // K of them; ctxDim = K * d
    private final List<Mlp> cond;       // zero-init additive, each -> ctxDim
    private final Mlp queryHead;        // ctx -> d
    private final Mlp valueHead;        // ctx -> 1

    static final int COUNT_DIM = 3;

    /**
     * "This conditioning input genuinely does not exist for this decision", as distinct from null,
     * which means "the caller forgot".
     *
     * <p>The distinction is real and not pedantry. DraftNet's Python forward SKIPS {@code seq_proj}
     * entirely when the pick sequence is empty (P1P1), and skipping is NOT the same as feeding it
     * zeros: only the module's LAST layer is zero-init, so {@code seq_proj(0)} on a trained net is
     * some nonzero bias-driven offset added to every first pick. Both mistakes -- passing zeros for
     * an absent input, and passing nothing for a present one -- are silent, so each gets its own
     * spelling and neither is the default.
     */
    static final float[] ABSENT = new float[0];

    SetPolicyNet(int dModel, int staticDim, Linear cardIn, float[] cardNormW, float[] cardNormB,
                 Linear cardOut, List<SetPool> pools, List<Mlp> cond, Mlp queryHead, Mlp valueHead) {
        this.dModel = dModel;
        this.staticDim = staticDim;
        this.ctxDim = dModel * pools.size();
        this.cardIn = cardIn;
        this.cardNormW = cardNormW;
        this.cardNormB = cardNormB;
        this.cardOut = cardOut;
        this.pools = pools;
        this.cond = cond;
        this.queryHead = queryHead;
        this.valueHead = valueHead;
        if (cardIn.in != staticDim + COUNT_DIM) {
            throw new IllegalArgumentException("card_proj takes " + cardIn.in + " but static_dim "
                    + staticDim + " + " + COUNT_DIM + " count features is "
                    + (staticDim + COUNT_DIM) + ". The two sides disagree about the card vector.");
        }
    }

    int dModel() {
        return dModel;
    }

    int staticDim() {
        return staticDim;
    }

    int nPools() {
        return pools.size();
    }

    /**
     * The three count features, exactly as {@code DraftNet._count_features}:
     * {@code [counts/lim, remaining/lim, counts>0]} with {@code lim = max(limits, 1)}.
     */
    static void countFeatures(float count, float limit, float[] dst, int off) {
        final float lim = Math.max(limit, 1.0f);
        final float remaining = Math.max(limit - count, 0.0f);
        dst[off] = count / lim;
        dst[off + 1] = remaining / lim;
        dst[off + 2] = count > 0f ? 1.0f : 0.0f;
    }

    /** Project one card's static vector + counts to a token. */
    void token(float[] statics, int statOff, float count, float limit, float[] dst, int dstOff,
               Scratch s) {
        token(statics, statOff, count, limit, null, null, dst, dstOff, s);
    }

    /**
     * As above, with the two PER-CARD conditioning paths DraftNet adds on top of the shared core.
     *
     * <p>*** THE ORDER IS RECENCY FIRST, THEN FiLM, AND IT IS NOT ARBITRARY. ***
     * Python is {@code t = card_proj(x); t += recency_proj(r); t = t*(1+g) + b}, so the FiLM gain
     * multiplies the recency bias too. Applying FiLM first instead leaves {@code t*(1+g)+b+r},
     * which differs by {@code g*r} -- a quiet, small, everywhere-nonzero divergence of exactly the
     * kind a smoke test passes and a win rate pays for.
     *
     * @param recAdd (dModel) recency_proj's output, or null where the caller passes no recency:
     *               the pack, the seen set, the sequence and the format pool all omit it.
     * @param film   (2*dModel) rank_film's gamma|beta, or null. Zero-init, so on a fresh net it is
     *               the identity and its absence is INVISIBLE -- which is why the parity case
     *               supplies a non-zero rank rather than leaving it at the default.
     */
    void token(float[] statics, int statOff, float count, float limit, float[] recAdd, float[] film,
               float[] dst, int dstOff, Scratch s) {
        System.arraycopy(statics, statOff, s.cardIn, 0, staticDim);
        countFeatures(count, limit, s.cardIn, staticDim);
        cardIn.apply(s.cardIn, s.cardHid);
        SetPool.layerNorm(s.cardHid, cardNormW, cardNormB, s.cardNorm, dModel);
        Linalg.gelu(s.cardNorm, 0, dModel);
        cardOut.apply(s.cardNorm, s.cardTok);
        if (recAdd != null) {
            for (int i = 0; i < dModel; i++) {
                s.cardTok[i] += recAdd[i];
            }
        }
        if (film != null) {
            for (int i = 0; i < dModel; i++) {
                s.cardTok[i] = s.cardTok[i] * (1.0f + film[i]) + film[dModel + i];
            }
        }
        System.arraycopy(s.cardTok, 0, dst, dstOff, dModel);
    }

    /**
     * The count features the FORMAT pool uses: {@code [0, 1, 0]} -- own none, all remaining, none
     * in deck. Format character is a property of which cards EXIST, not of any pool state, so it is
     * a fixed neutral placeholder rather than the live counts, and it takes NEITHER per-card
     * conditioning path.
     */
    void formatToken(float[] statics, int statOff, float[] dst, int dstOff, Scratch s) {
        System.arraycopy(statics, statOff, s.cardIn, 0, staticDim);
        s.cardIn[staticDim] = 0f;
        s.cardIn[staticDim + 1] = 1f;
        s.cardIn[staticDim + 2] = 0f;
        cardIn.apply(s.cardIn, s.cardHid);
        SetPool.layerNorm(s.cardHid, cardNormW, cardNormB, s.cardNorm, dModel);
        Linalg.gelu(s.cardNorm, 0, dModel);
        cardOut.apply(s.cardNorm, s.cardTok);
        System.arraycopy(s.cardTok, 0, dst, dstOff, dModel);
    }

    /**
     * @param setTokens  K token blocks, one per pool, each (n_k * dModel)
     * @param setSizes   K sizes
     * @param condFeats  one feature vector per conditioning module, in the SAME ORDER the weights
     *                   were loaded. A null entry is REFUSED -- see the class comment.
     * @param candTokens (nCand * dModel)
     * @param logits     (nCand) destination
     * @return the value head's scalar
     */
    float score(float[][] setTokens, int[] setSizes, float[][] condFeats,
                float[] candTokens, int nCand, float[] logits, Scratch s) {
        return score(setTokens, setSizes, null, condFeats, candTokens, nCand, logits, s);
    }

    /**
     * As above, but a non-null {@code cachedCtx[k]} supplies pool k's OUTPUT directly instead of
     * pooling {@code setTokens[k]}.
     *
     * <p>This is exact, not an approximation: a pool's output is a pure function of its tokens, and
     * the drafter's format context is the same ~250 cards on every pick of every seat of every pod.
     * Recomputing it per decision is ~32 MFLOP of attention thrown away each time. Caching it is
     * only safe because it depends on NOTHING that varies within a set -- the format tokens take
     * pinned count features and neither per-card conditioning path, which is precisely why
     * {@link #formatToken} exists as its own method.
     */
    float score(float[][] setTokens, int[] setSizes, float[][] cachedCtx, float[][] condFeats,
                float[] candTokens, int nCand, float[] logits, Scratch s) {
        if (setTokens.length != pools.size()) {
            throw new IllegalArgumentException("net has " + pools.size() + " pools, got "
                    + setTokens.length + " token sets");
        }
        if (condFeats.length != cond.size()) {
            throw new IllegalArgumentException("net declares " + cond.size()
                    + " conditioning modules, got " + condFeats.length + ". A missing one is a "
                    + "NO-OP on an untrained net and load-bearing on a trained one; it is refused "
                    + "rather than silently computing the untrained answer.");
        }
        for (int k = 0; k < pools.size(); k++) {
            if (cachedCtx != null && cachedCtx[k] != null) {
                System.arraycopy(cachedCtx[k], 0, s.ctx, k * dModel, dModel);
                continue;
            }
            pools.get(k).pool(setTokens[k], setSizes[k], s.poolOut, s.poolScratch);
            System.arraycopy(s.poolOut, 0, s.ctx, k * dModel, dModel);
        }
        for (int j = 0; j < cond.size(); j++) {
            if (condFeats[j] == null) {
                throw new IllegalArgumentException("conditioning module " + j + " was handed null."
                        + " Pass SetPolicyNet.ABSENT if the input truly does not exist here.");
            }
            if (condFeats[j] == ABSENT) {
                continue;       // Python skips the module; feeding it zeros would NOT be the same.
            }
            if (condFeats[j].length != cond.get(j).a.in) {
                throw new IllegalArgumentException("conditioning module " + j + " takes "
                        + cond.get(j).a.in + " features, got " + condFeats[j].length);
            }
            cond.get(j).apply(condFeats[j], s.condHid, s.condOut);
            for (int i = 0; i < ctxDim; i++) {
                s.ctx[i] += s.condOut[i];
            }
        }
        queryHead.apply(s.ctx, s.headHid, s.query);
        final float scale = (float) (1.0 / Math.sqrt(dModel));
        for (int p = 0; p < nCand; p++) {
            float d = 0f;
            for (int i = 0; i < dModel; i++) {
                d += s.query[i] * candTokens[p * dModel + i];
            }
            logits[p] = d * scale;
        }
        valueHead.apply(s.ctx, s.headHid, s.value);
        return s.value[0];
    }

    /** Run pool {@code k} over {@code n} tokens. Exposed so a caller can cache a fixed context. */
    void pool(int k, float[] tokens, int n, float[] out, SetPool.Scratch ps) {
        pools.get(k).pool(tokens, n, out, ps);
    }

    Scratch scratch(int maxTokens, int maxCondIn) {
        return new Scratch(dModel, staticDim, ctxDim, maxTokens, maxCondIn);
    }

    /** Per-call buffers so a decision allocates nothing. */
    static final class Scratch {
        final float[] cardIn;
        final float[] cardHid;
        final float[] cardNorm;
        final float[] cardTok;
        final float[] ctx;
        final float[] poolOut;
        final float[] condHid;
        final float[] condOut;
        final float[] headHid;
        final float[] query;
        final float[] value;
        final SetPool.Scratch poolScratch;

        Scratch(int d, int staticDim, int ctxDim, int maxTokens, int maxCondIn) {
            cardIn = new float[staticDim + COUNT_DIM];
            cardHid = new float[d];
            cardNorm = new float[d];
            cardTok = new float[d];
            ctx = new float[ctxDim];
            poolOut = new float[d];
            condHid = new float[Math.max(d, maxCondIn)];
            condOut = new float[ctxDim];
            headHid = new float[d];
            query = new float[d];
            value = new float[Math.max(1, d)];
            poolScratch = new SetPool.Scratch(d, Math.max(1, maxTokens));
        }
    }
}
