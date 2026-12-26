package forge.azbridge;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The policy/value network's forward pass, in Java.
 *
 * <p>This is the half of the port that pays for itself: with the actor in process there is no HTTP
 * round trip per decision, which was most of the cost of a Forge-AI game over the bridge. It is also
 * the half that is DANGEROUS, and the danger is specific -- a
 * second implementation of arithmetic that already exists in PyTorch. In 2026-08 exactly this
 * drifted: a 4-zone/10-scalar JVM snapshot was left behind while Python moved to 6 zones plus
 * per-card features, and every in-JVM evaluation was quietly a different function than the trained
 * net, with no error anywhere. Three guards exist because of that, and none is optional:
 *
 * <ol>
 *   <li>{@link Weights#requireCompatible} refuses weights whose {@code layout_hash} or card matrix
 *       is not the one this encoder produces.</li>
 *   <li>The configuration below is DERIVED FROM THE WEIGHT SHAPES, never hardcoded, and the trunk
 *       width is reconciled against what the encoder actually emits. A layout change therefore
 *       fails at load rather than silently reading the wrong columns.</li>
 *   <li>{@link NetParity} compares every output against PyTorch on recorded cases, and the bench
 *       refuses to print a timing until that passes.</li>
 * </ol>
 *
 * <p>*** TWO GRAPHS, NOT ONE. ***
 * {@link #encode} runs once per decision; {@link #scoreCandidates} runs per candidate and reuses
 * the trunk vector. Since the trunk contribution to the candidate scorer is constant across
 * candidates it is folded in once ({@code hiddenPart}), so each candidate pays only for its dynamic
 * columns. That split is the structural reason SIMD beat ONNX in the sibling project: a general
 * runtime sees one graph and recomputes the static part every call.
 */
final class Net {
    /** Library zones are not in the weight shapes (pooling is count-agnostic): a net is checked against
     *  ZoneEncode.NUM_LIB_ZONES at load, read there rather than copied, because an app hosting two pilots switches it. */
    static final int MAX_LIB_CARDS = 60;

    private final Weights w;
    private final CardMatrix matrix;

    final int cardDim;
    final int cardFeat;
    final int cardIn;
    final int poolDim;
    final int hidden;
    final int trunkIn;
    final int numZones;
    final int numLibZones;
    final int scalarDim;
    final int entityDim;
    final int candIn;
    final int candFeatDim;
    final boolean hasFormatPool;
    final boolean hasEdges;

    /** cardProj(0-vector): what an EMPTY card slot projects to. Constant, so computed once. */
    private final float[] emptyCard;

    /**
     * *** THE STATIC PER-CARD PRECOMPUTE: card_proj layer 1's embedding half, per card identity. ***
     *
     * <p>card_proj's input is [card embedding | per-card features], and the first Linear is
     * therefore separable:
     *
     * <pre>
     *   W0 @ [emb | feat]  ==  W0[:, :cardDim] @ emb  +  W0[:, cardDim:] @ feat
     * </pre>
     *
     * <p>The left term depends ONLY on which card it is -- not on the game state, not on the turn,
     * not on anything that changes during play. With the embedding far wider than the feature slots,
     * that is most of the layer, computed once at load and thereafter a table lookup.
     *
     * <p>This is the single largest cost in the forward pass and the reason SIMD beat ONNX in the
     * sibling project: a general runtime sees one Linear over one concatenated input and cannot
     * hoist a segment out of it; card_proj over the occupied slots was most of a decision's forward
     * pass. Two things that did NOT help, both already measured by TM before I repeated them --
     * batching the slots and extra FMA accumulators -- because this was never bandwidth-bound or
     * latency-bound. It was doing work it did not need to do.
     *
     * <p>Rebuilt whenever the weights change, which is automatic: it is computed in the constructor
     * from the Weights instance, so a new checkpoint cannot be paired with a stale table.
     */
    private final float[] cardProjStatic;

    /**
     * L1 norm of each embedding row, so the occupancy mask needs no gather.
     *
     * <p>The mask is {@code |[emb | feat]|_1 > 1e-6} over the concatenated row, exactly as Python
     * computes it, and it has to be evaluated for every slot including the empty ones. Precomputing
     * the embedding's contribution turns that from a 414-float copy plus a 449-float reduction per
     * slot into one array read plus a 35-float reduction.
     */
    private final float[] embL1;

    // Resolved once. These were read through Weights.get() inside the per-slot loop, which is a
    // HashMap lookup plus string hashing on the hottest path in the actor.
    private float[] cpW0;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] cpB0;
    private float[] cpW2;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] cpB2;
    private float[] edgeW;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] edgeRel;
    /**
     * target_slot_proj.weight (PolicyValueNet.target_slot): the candidate scorer's first layer also reads the TARGET's
     * per-card vector after message passing, so what is attached to a target reaches the choice of target. Null when
     * the export lacks it or it is all zero -- the scorer is then exactly what it was, and no slot vector is computed.
     */
    private final float[] tsW;
    private final int numRel;
    private final float[] zoneQ;
    private final float[] queryCtx;   // (poolDim x scalarDim), or null if the net has none
    private final float[] libQ;
    /**
     * lib_ctx.weight (PolicyValueNet.lib_ctx): per library zone, an offset to that zone's query from [scalars, the board
     * zones' attention blocks], (numLibZones*poolDim x (scalarDim + numZones*poolDim)). Null when the export lacks it or
     * it is all zero: library pooling is then exactly what it was, and its per-decision reuse stays valid.
     */
    private final float[] libCtx;
    // *** THE TRUNK IS N LAYERS, READ FROM THE FILE, NOT TWO. ***
    // These were trW0/trW2, hardcoding depth 2 -- so a depth-3 net would have had its third layer
    // SILENTLY IGNORED and the actor would have been a different function from the trainer. That
    // is the exact drift the port exists to prevent, and it would have survived a clean load: the
    // extra tensor is simply never asked for. PyTorch builds the trunk as [Linear, GELU] repeated,
    // so the Linears are the EVEN indices and the count is however many the file holds.
    private final float[][] trW;
    private final short[] trW0Bf16;
    /**
     * -Daz.twinonly=1: once a layer's EXACT bf16 twin exists, release its fp32 copy, which the CPU path never reads
     * then -- every paired kernel call takes the twin and candW0's element reads convert the twin exactly (candW0At).
     * So the arithmetic is unchanged and only the memory goes. The GPU path uploads the fp32 arrays, so the two are
     * refused together.
     */
    static final boolean TWIN_ONLY = Job.flag("twinonly");
    /**
     * -Daz.memocap=N (power of two, default 8192): entries in each projection memo of a Scratch. The memos verify
     * their full key, so capacity decides only how often a projection is recomputed, never its value; a device
     * with a small heap runs them smaller.
     */
    static final int MEMO_CAP = Integer.highestOneBit(Math.max(16, Job.i("memocap", 8192)));
    final double trW0Bf16MaxErr;   // 0.0 iff the export really was bf16-rounded
    private final float[][] trB;
    private float[] valW0;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] valB0;
    private float[] valW2;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] valB2;
    private float[] candW0;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] candB0;
    private float[] candW2;              // null once its bf16 twin replaces it (-Daz.twinonly)
    private final float[] candB2;
    /**
     * Each big layer that is EXACTLY bf16-representable (the export rounds them: train_rnad.round_big_bf16_) gets a
     * bf16 twin and its kernels read that instead -- identical results, half the bytes. A layer that is not exact keeps
     * null here and runs fp32.
     */
    private final short[] cpW0b;
    private final short[] cpW2b;
    private final short[] edgeWb;
    private final short[][] trWb;
    private final short[] valW0b;
    private final short[] valW2b;
    private final short[] candW0b;
    private final short[] candW2b;
    final int bf16Layers;
    final int bf16Candidates;

    Net(Weights weights, CardMatrix matrix) {
        this.w = weights;
        this.matrix = matrix;

        this.cardDim = matrix.dim();
        final int[] cp = weights.shape("card_proj.0.weight");
        this.poolDim = cp[0];
        this.cardIn = cp[1];
        this.cardFeat = cardIn - cardDim;
        if (cardFeat != ZoneEncode.CARD_FEAT_DIM) {
            throw new IllegalStateException("weights expect " + cardIn + " inputs per card and the "
                    + "matrix is " + cardDim + " wide, leaving " + cardFeat + " feature slots -- "
                    + "but ZoneEncode produces " + ZoneEncode.CARD_FEAT_DIM + ". The encoder and "
                    + "the weights disagree about the per-card layout.");
        }
        final int[] tr = weights.shape("trunk.0.weight");
        this.hidden = tr[0];
        this.trunkIn = tr[1];
        this.numZones = weights.shape("zone_query")[0];
        this.numLibZones = weights.shape("lib_query")[0];
        this.hasEdges = weights.shape("edge_proj.weight") != null;

        if (numZones != ZoneEncode.NUM_ZONES) {
            throw new IllegalStateException("weights were trained with " + numZones
                    + " zones, ZoneEncode emits " + ZoneEncode.NUM_ZONES);
        }
        if (numLibZones != ZoneEncode.NUM_LIB_ZONES) {
            throw new IllegalStateException("weights were trained with " + numLibZones
                    + " library zones, this build assumes " + ZoneEncode.NUM_LIB_ZONES);
        }

        // *** RECONCILE THE TRUNK WIDTH RATHER THAN ASSUMING IT. ***
        // trunk input is [pooled zones | pooled library zones | (format pool) | scalars]. The
        // format pool is optional and contributes exactly one pooled vector, so the residual after
        // the zone blocks distinguishes the two cases. Guessing instead would mean reading the
        // scalars out of the format-pool columns -- correct shapes, wrong features, no error.
        // *** EACH POOLED BLOCK IS NOW TWO VECTORS: attention AND sum. ***
        // Attention is a softmax-weighted sum -- a convex combination, and therefore
        // scale-free: one 5/5 and five 5/5s pool identically, and so would a mean or a max.
        // The un-normalised sum is what carries cardinality, and Magic positions are judged
        // on sums (lethal on board, blockers outnumbered). Python appends them in the order
        // [zone_attn, zone_sum, lib_attn, lib_sum, scalars] and this must match exactly.
        final int zoneBlock = poolDim * (numZones + numLibZones) * 2;
        final int residual = trunkIn - zoneBlock;
        if (residual == EncoderLayout.SCALAR_SLOTS.length) {
            this.hasFormatPool = false;
            this.scalarDim = residual;
        } else if (residual == EncoderLayout.SCALAR_SLOTS.length + poolDim) {
            this.hasFormatPool = true;
            this.scalarDim = residual - poolDim;
        } else {
            throw new IllegalStateException("trunk takes " + trunkIn + " inputs; " + zoneBlock
                    + " are pooled zones, leaving " + residual + ", which is neither the "
                    + EncoderLayout.SCALAR_SLOTS.length + " scalars this encoder emits nor that "
                    + "plus a " + poolDim + "-wide format pool. The encoder and the weights "
                    + "disagree about the trunk layout.");
        }
        if (hasFormatPool) {
            throw new IllegalStateException("these weights carry a format-pool block, which the "
                    + "Java encoder does not produce yet. Refusing rather than feeding it zeros: "
                    + "an unfilled input the net was TRAINED with is this repo's top bug class "
                    + "(see conditioning-omission-is-the-top-bug-class) and produces plausible "
                    + "wrong numbers instead of an error.");
        }

        // The candidate scorer's input is [hidden | primary | secondary | 2 flags | action
        // features]. The entity width is KNOWN (a card is embedding + features), so the action
        // block is whatever is left -- derived, not assumed, like every other width here.
        this.candIn = weights.shape("candidate_scorer.0.weight")[1];
        this.entityDim = cardIn;
        this.candFeatDim = candIn - hidden - 2 * entityDim - 2;
        if (candFeatDim < 0) {
            throw new IllegalStateException("candidate scorer takes " + candIn + " inputs, fewer "
                    + "than hidden(" + hidden + ") + 2 entities(" + entityDim + ") + 2 flags. The "
                    + "weights and this encoder disagree about the candidate layout.");
        }

        this.cpW0 = weights.get("card_proj.0.weight");
        this.cpB0 = weights.get("card_proj.0.bias");
        this.cpW2 = weights.get("card_proj.2.weight");
        this.cpB2 = weights.get("card_proj.2.bias");
        this.edgeW = hasEdges ? weights.get("edge_proj.weight") : null;
        this.edgeRel = hasEdges ? weights.get("edge_rel_embed.weight") : null;
        this.numRel = hasEdges ? weights.shape("edge_rel_embed.weight")[0] : 0;
        final float[] ts = weights.has("target_slot_proj.weight") ? weights.get("target_slot_proj.weight") : null;
        boolean tsLive = false;
        if (ts != null) {
            final int[] sh = weights.shape("target_slot_proj.weight");
            final int pool = weights.shape("card_proj.2.weight")[0];
            if (sh.length != 2 || sh[0] != pool || sh[1] != pool) {
                throw new IllegalStateException("target_slot_proj.weight is " + java.util.Arrays.toString(sh)
                        + ", expected [" + pool + ", " + pool + "] (the scorer's first-layer width x the card pool)");
            }
            for (final float v : ts) {
                if (v != 0f) {
                    tsLive = true;
                    break;
                }
            }
        }
        this.tsW = tsLive ? ts : null;
        this.zoneQ = weights.get("zone_query");
        // *** THE ATTENTION QUERY IS OTHERWISE CONTEXT-FREE. *** zone_query is a fixed
        // parameter per zone, so a card's weight never depends on life totals, the phase,
        // or what the opponent has -- it can learn "big creatures matter" but not
        // "blockers matter right now". query_ctx derives an additive offset from the
        // scalars; it is zero-init in Python, so a net that has not learned it computes
        // exactly what it computed before.
        this.queryCtx = weights.has("query_ctx.weight") ? weights.get("query_ctx.weight") : null;
        this.libQ = weights.get("lib_query");
        float[] lc = weights.has("lib_ctx.weight") ? weights.get("lib_ctx.weight") : null;
        if (lc != null) {
            final int[] sh = weights.shape("lib_ctx.weight");
            if (sh.length != 2 || sh[0] != numLibZones * poolDim || sh[1] != scalarDim + numZones * poolDim) {
                throw new IllegalStateException("lib_ctx.weight is " + java.util.Arrays.toString(sh) + ", expected ["
                        + numLibZones * poolDim + ", " + (scalarDim + numZones * poolDim)
                        + "] (library zones x pool, scalars + board zones x pool)");
            }
            boolean live = false;
            for (final float v : lc) {
                if (v != 0f) {
                    live = true;
                    break;
                }
            }
            if (!live) {
                lc = null;
            }
        }
        this.libCtx = lc;
        final java.util.List<float[]> tw = new java.util.ArrayList<>();
        final java.util.List<float[]> tb = new java.util.ArrayList<>();
        for (int li = 0; weights.has("trunk." + (2 * li) + ".weight"); li++) {
            tw.add(weights.get("trunk." + (2 * li) + ".weight"));
            tb.add(weights.get("trunk." + (2 * li) + ".bias"));
        }
        if (tw.isEmpty()) {
            throw new IllegalStateException("no trunk.N.weight tensors in the weights file");
        }
        this.trW = tw.toArray(new float[0][]);
        // *** LAYER 1 IS HELD IN bf16. ***
        // It is trunkIn x hidden -- the majority of the net's parameters, tens of MB in fp32 -- and
        // measured bandwidth-bound rather than compute-bound, so halving the BYTES read is the
        // whole optimisation. The exported weights are already rounded to bf16 on the Python side
        // (save_checkpoint), so this conversion is EXACT and Java and Python still compute over
        // identical values: the on-policy invariant pi/mu = 1 is preserved, which it would not be
        // if only the actor rounded.
        final float[] w0 = this.trW[0];
        this.trW0Bf16 = new short[w0.length];
        double maxErr = 0.0;
        for (int i = 0; i < w0.length; i++) {
            this.trW0Bf16[i] = Linalg.floatToBf16(w0[i]);
            maxErr = Math.max(maxErr, Math.abs(Linalg.bf16ToFloat(this.trW0Bf16[i]) - w0[i]));
        }
        this.trW0Bf16MaxErr = maxErr;
        this.trB = tb.toArray(new float[0][]);
        this.valW0 = weights.get("value_head.0.weight");
        this.valB0 = weights.get("value_head.0.bias");
        this.valW2 = weights.get("value_head.2.weight");
        this.valB2 = weights.get("value_head.2.bias");
        this.candW0 = weights.get("candidate_scorer.0.weight");
        this.candB0 = weights.get("candidate_scorer.0.bias");
        this.candW2 = weights.get("candidate_scorer.2.weight");
        this.candB2 = weights.get("candidate_scorer.2.bias");
        this.cpW0b = Linalg.bf16TwinIfExact(cpW0);
        this.cpW2b = Linalg.bf16TwinIfExact(cpW2);
        this.edgeWb = Linalg.bf16TwinIfExact(edgeW);
        this.trWb = new short[trW.length][];
        // Layer 0's twin already exists (trW0Bf16); the batched path uses it too, but only when it is exact.
        this.trWb[0] = trW0Bf16MaxErr == 0.0 ? trW0Bf16 : null;
        for (int li = 1; li < trW.length; li++) {
            this.trWb[li] = Linalg.bf16TwinIfExact(trW[li]);
        }
        this.valW0b = Linalg.bf16TwinIfExact(valW0);
        this.valW2b = Linalg.bf16TwinIfExact(valW2);
        this.candW0b = Linalg.bf16TwinIfExact(candW0);
        this.candW2b = Linalg.bf16TwinIfExact(candW2);
        int nb = 0;
        int nc = 0;
        for (Object[] pr : new Object[][]{{cpW0, cpW0b}, {cpW2, cpW2b}, {edgeW, edgeWb},
                {valW0, valW0b}, {valW2, valW2b}, {candW0, candW0b}, {candW2, candW2b}}) {
            if (pr[0] != null) {
                nc++;
                nb += pr[1] != null ? 1 : 0;
            }
        }
        for (int li = 0; li < trW.length; li++) {
            nc++;
            nb += trWb[li] != null ? 1 : 0;
        }
        this.bf16Layers = nb;
        this.bf16Candidates = nc;

        this.emptyCard = new float[poolDim];
        cardProject(new float[cardIn], emptyCard);

        final float[] s0 = new float[poolDim];
        // Per-card tables hold the matrix's STORED rows (all of them unless -Daz.cardsets kept a subset) and are
        // indexed through matrix.slot(row), never by the global row directly.
        final int nRows = matrix.storedRows();
        this.cardProjStatic = new float[nRows * poolDim];
        this.embL1 = new float[nRows];
        final float[] embRow = new float[cardDim];
        for (int r = 0; r < nRows; r++) {
            matrix.storedRow(r, embRow, 0);
            float l1 = 0f;
            for (final float v : embRow) {
                l1 += Math.abs(v);
            }
            embL1[r] = l1;
            // No bias here: the bias belongs to the layer, not to the embedding half, and adding it
            // in both halves would double it. projectSlots passes cpB0 to the feature half only.
            Linalg.matvecStrided(cpW0, cpW0b, poolDim, cardIn, 0, cardDim, embRow, null, s0);
            System.arraycopy(s0, 0, cardProjStatic, r * poolDim, poolDim);
        }
        if (TWIN_ONLY) {
            releaseTwinned();
        }
    }

    /** -Daz.twinonly: drop the fp32 copy of every layer whose exact twin now does its work. */
    private void releaseTwinned() {
        if (cpW0b != null) { w.release("card_proj.0.weight"); cpW0 = null; }
        if (cpW2b != null) { w.release("card_proj.2.weight"); cpW2 = null; }
        if (edgeWb != null) { w.release("edge_proj.weight"); edgeW = null; }
        if (valW0b != null) { w.release("value_head.0.weight"); valW0 = null; }
        if (valW2b != null) { w.release("value_head.2.weight"); valW2 = null; }
        if (candW0b != null) { w.release("candidate_scorer.0.weight"); candW0 = null; }
        if (candW2b != null) { w.release("candidate_scorer.2.weight"); candW2 = null; }
        for (int li = 0; li < trW.length; li++) {
            // Layer 0 runs from trW0Bf16, which is trWb[0] when exact.
            if (trWb[li] != null) {
                w.release("trunk." + (2 * li) + ".weight");
                trW[li] = null;
            }
        }
    }

    String describe() {
        return "card " + cardDim + "+" + cardFeat + "=" + cardIn + "  pool " + poolDim
                + "  hidden " + hidden + "  trunk_layers " + trW.length
                + "  trunk0=bf16(err " + trW0Bf16MaxErr + ")"
                + "  bf16 " + bf16Layers + "/" + bf16Candidates + " layers"
                + "  trunk_in " + trunkIn + "  zones " + numZones + "+"
                + numLibZones + "  scalars " + scalarDim
                + "  entity " + entityDim + "  cand_feat " + candFeatDim
                + (hasEdges ? "  edges" : "  no-edges");
    }

    // ---------------------------------------------------------------- graph A: once per decision

    /**
     * A projection cache keyed on (entity identity, its feature vector), verified exactly.
     *
     * <p>*** WHAT MAKES THIS SOUND IS THAT THE KEY IS COMPLETE. ***
     * The value is a pure function of the key -- the same card with the same features projects to
     * the same vector, in any zone, any turn, any GAME. So an entry can never go stale and the only
     * reason to clear the table is that the WEIGHTS changed or the entries have stopped being
     * useful. Deck-scoped is the natural granularity: a deck's cards are fixed for the match, so
     * the table stays hot across every game of a pairing and only a deck change makes it dead
     * weight.
     *
     * <p>Keying on the features rather than on the ZONE is deliberate, and it has already caught a
     * wrong belief: power, toughness and the keyword flags are NET values -- post-buff, post-counter
     * -- not printed ones, so "those are identity-derived" is false and a cache built on it would
     * return a pumped creature's old power with no error anywhere. Verifying the full key makes
     * this exact for whatever actually arrives and needs no such judgement.
     */
    static final class Memo {
        private final int mask;
        private final int keyW;
        private final int valW;
        private final int[] id;          // entity key per entry, -1 when empty
        private final float[] key;
        private final float[] val;
        long hits;
        long misses;

        Memo(int capacity, int keyW, int valW) {
            this.mask = capacity - 1;
            this.keyW = keyW;
            this.valW = valW;
            this.id = new int[capacity];
            this.key = new float[capacity * keyW];
            this.val = new float[capacity * valW];
            java.util.Arrays.fill(id, -1);
        }

        void reset() {
            java.util.Arrays.fill(id, -1);
            hits = 0;
            misses = 0;
        }

        private int hash(int entity, float[] f, int off) {
            int h = entity * 0x9E3779B1;
            for (int i = 0; i < keyW; i++) {
                h = (h ^ Float.floatToRawIntBits(f[off + i])) * 0x01000193;
            }
            return (h ^ (h >>> 16)) & 0x7fffffff;
        }

        private boolean keyEquals(int entry, float[] f, int off) {
            final int base = entry * keyW;
            // Bitwise, not ==: -0.0 == 0.0 is true and NaN == NaN is false, and neither is the comparison wanted for
            // something used as an identity. Arrays.equals compares floatToIntBits (bitwise, NaNs canonical), vectorised.
            return java.util.Arrays.equals(key, base, base + keyW, f, off, off + keyW);
        }

        /** Copy the cached value into {@code out} and return true, or return false. */
        boolean get(int entity, float[] f, int off, float[] out, int outOff) {
            final int h = hash(entity, f, off) & mask;
            for (int probe = 0; probe < 8; probe++) {
                final int e = (h + probe) & mask;
                if (id[e] == -1) {
                    break;                       // empty slot: the key is not present
                }
                if (id[e] == entity && keyEquals(e, f, off)) {
                    System.arraycopy(val, e * valW, out, outOff, valW);
                    hits++;
                    return true;
                }
            }
            misses++;
            return false;
        }

        void put(int entity, float[] f, int off, float[] v, int vOff) {
            final int h = hash(entity, f, off) & mask;
            for (int probe = 0; probe < 8; probe++) {
                final int e = (h + probe) & mask;
                if (id[e] == -1 || (id[e] == entity && keyEquals(e, f, off))) {
                    id[e] = entity;
                    System.arraycopy(f, off, key, e * keyW, keyW);
                    System.arraycopy(v, vOff, val, e * valW, valW);
                    return;
                }
            }
            // Every probe slot taken by a different key. Dropping the entry is always safe: the
            // memo is an optimisation and a miss costs arithmetic, never correctness.
        }
    }

    /** Reusable buffers. One per game thread; never shared, never checkpointed. */
    static final class Scratch {
        float[] perCard;        // (numZones*MAX_CARDS) * poolDim
        float[] libCard;        // (numLibZones*MAX_LIB_CARDS) * poolDim
        /** Per library slot, its weight (ZoneEncode.libWeights), or null: every occupied slot is one copy. */
        float[] libW;
        /** Per zone slot, its weight (ZoneEncode.zoneWeights), or null: every slot one card. Set per encode by load. */
        float[] zoneW;
        /**
         * Per zone slot, whether the encoder gave it a row of its own (not the shared all-zero row of an empty slot), or
         * null: every slot is read. Only such a slot can hold a nonzero row, so packing tests only these.
         */
        boolean[] zoneRowSet;
        /** the kept layout's record words per zone slot (null: pack from the flat rows). */
        int[][] zoneRowWords;
        // The previous encode's library side, reused while its inputs are unchanged (see encodeTrunkInput)
        int[] lastLibIdx;
        float[] lastLibFeat;
        float[] lastLibW;
        int[] lastTailRows;
        float[] lastTailP;
        int[] lastHandTailRows;
        float[] lastHandTailP;
        boolean lastLibValid;
        float[] libCtxIn, libCtxOut;      // lib_ctx's input [scalars, board attention] and its per-zone offsets
        float[] libSeg;
        int libSegOff;
        int libSegLen;
        int libL0n;
        float[] libL0w, libL0sw;
        int[] libL0attB, libL0sumB, libL0off;
        long[] libL0key;
        /** The opponent library zone's tail slot (ZoneEncode.libTail), or null. */
        ZoneEncode.Tail libTail;
        /** The opponent hand zone's tail slot (ZoneEncode.handTail, -Daz.handzone), or null. */
        ZoneEncode.Tail handTail;
        /** Hand slots drawn inside a lookahead copy, encoded as the mean of their candidates (meandraw), or null. */
        java.util.List<ZoneEncode.MeanDraw> meanDraw;
        boolean[] mask;
        boolean[] libMask;
        float[] trunkX;
        /** The solver/hand-solver value scratch: its stage times ALSO go to the *_V counters, so a
         *  solver-on profile can split the solver's trunk-input build from the policy path's. */
        final boolean valueOnly;
        int[] blockSeg;         // one [start,len] pair, reused per block
        float[] blockTmp;       // the scalar tail's layer-0 contribution
        // The (card, attention weight) decomposition pool() records and runTrunk consumes.
        int l0n;
        float[] l0w;
        /** Per per-card entry: its slot's weight in the SUM pool (1 unless a weighted library slot). */
        float[] l0sw;
        int[] l0attB;
        int[] l0sumB;
        int[] l0off;
        long[] l0key;
        boolean[] l0lib;
        /** Per-card hit/miss counts, per block, published ONCE per layer-0 call. They used to be
         *  CARD_HITS.incrementAndGet per lookup -- ~470 increments per decision on one shared 20-slot
         *  AtomicLongArray, from every thread: cache-line contention in the hottest loop there is. */
        long[] cardHitLocal;
        long[] cardMissLocal;
        /** One memo per block (see {@link #memoBlock}). */
        BlockMemo[] l0memo;
        long l0MemoHitLocal;
        long l0MemoMissLocal;
        /** The entry index memoBlock last hit or filled (so the SUM entry can lend its stack to ATT). */
        int lastMemoWay;
        long l0StackHitLocal;
        long l0StackBuildLocal;
        float[] h1;
        float[] h2;                 // second trunk buffer, for depths past 2
        float[] hidden;
        /** -Daz.gpu: the board encodeTrunkInput captured for a later batched GPU valuation. */
        GpuNetJ.Packed raw;
        /** -Daz.gpu: the value logit the GPU returned with {@link #hidden} at the last encode. */
        float gpuLogit;
        boolean gpuLogitValid;
        float[] cardX;
        float[] scores;
        float[] edgeAcc;
        int[] edgeCount;
        float[] candHiddenPart;
        float[] candEntity;
        float[] candBlock;
        int[] actIdx;
        float[] actVal;
        float[] candMid;
        float[] projMid;
        float[] activeX;
        float[] activeMid;
        float[] activeOut;
        int[] activeSlot;
        int[] activeRow;

        // ---- the projection memos. See Net.projectSlots for why these are the main lever. ----
        // Three, not one: the same (card, features) key maps to a DIFFERENT vector under each
        // weight block, so sharing a table between them would return card_proj's answer to the
        // candidate scorer. Same key space, different functions.
        Memo projMemo;                // card_proj over a zone slot
        Memo candPrimaryMemo;         // candidate_scorer's primary-entity columns
        Memo candSecondaryMemo;       // candidate_scorer's secondary-entity columns

        Scratch(Net n) {
            this(n, false);
        }

        /**
         * @param valueOnly for a net that only ever VALUES states (the combat solver's value net):
         *                  no candidate-scorer memos. Each is 8192 x (poolDim + cardFeat) floats, and
         *                  per-worker unused tables were a large share of the heap; the serve JVM hit
         *                  GC-overhead OOM within a few batches without this.
         */
        Scratch(Net n, boolean valueOnly) {
            this.valueOnly = valueOnly;
            final int zoneSlots = n.numZones * ZoneEncode.MAX_CARDS;
            final int libSlots = n.numLibZones * MAX_LIB_CARDS;
            perCard = new float[zoneSlots * n.poolDim];
            libCard = new float[libSlots * n.poolDim];
            mask = new boolean[zoneSlots];
            libMask = new boolean[libSlots];
            trunkX = new float[n.trunkIn];
            h1 = new float[n.hidden];
            h2 = new float[n.hidden];
            hidden = new float[n.hidden];
            cardX = new float[n.cardIn];
            scores = new float[Math.max(ZoneEncode.MAX_CARDS, MAX_LIB_CARDS)];
            edgeAcc = new float[zoneSlots * n.poolDim];
            edgeCount = new int[zoneSlots];
            candHiddenPart = new float[n.poolDim];
            candEntity = new float[n.entityDim];
            candBlock = new float[n.poolDim];
            actIdx = new int[Math.max(1, n.candFeatDim)];
            actVal = new float[Math.max(1, n.candFeatDim)];
            candMid = new float[n.poolDim];
            projMid = new float[n.poolDim];
            // Sized for the LARGER of the two grids: projectSlots runs on the zones and the
            // library separately, never both at once.
            final int widest = Math.max(zoneSlots, libSlots);
            activeX = new float[widest * n.cardFeat];   // FEATURES only now
            activeMid = new float[widest * n.poolDim];
            activeOut = new float[widest * n.poolDim];
            activeSlot = new int[widest];
            activeRow = new int[widest];

            blockSeg = new int[2];
            blockTmp = new float[n.hidden];
            // The per-card table lives on the Net (sharedCards), one per instance, not here.
            final int nb = (n.numZones + n.numLibZones) * 2;
            cardHitLocal = new long[nb];
            cardMissLocal = new long[nb];
            l0memo = new BlockMemo[nb];
            for (int b = 0; b < nb; b++) {
                l0memo[b] = new BlockMemo(L0_MEMO_SLOTS, L0_MEMO_ASSOC);
            }
            final int maxSlots = zoneSlots + libSlots;
            l0w = new float[maxSlots];
            l0sw = new float[maxSlots];
            l0attB = new int[maxSlots];
            l0sumB = new int[maxSlots];
            l0off = new int[maxSlots];
            l0key = new long[maxSlots];
            l0lib = new boolean[maxSlots];
            // 8192 entries each: a deck presents a few hundred distinct (card, state) pairs, so
            // these stay sparse and linear probing almost never walks. 8192 * (poolDim + cardFeat)
            // floats is several MB per table, which is the real cost and why they are per-Scratch (per thread)
            // rather than sized by the slot count.
            final int cap = MEMO_CAP;
            projMemo = new Memo(cap, n.cardFeat, n.poolDim);
            candPrimaryMemo = valueOnly ? null : new Memo(cap, n.cardFeat, n.poolDim);
            candSecondaryMemo = valueOnly ? null : new Memo(cap, n.cardFeat, n.poolDim);
        }
    }

    /** Memo hit rates, for a harness that wants to know whether the cache is earning its keep. */
    String memoReport(Scratch s) {
        if (s.candPrimaryMemo == null) {
            return String.format("memo proj %d/%d (value-only scratch)",
                    s.projMemo.hits, s.projMemo.hits + s.projMemo.misses);
        }
        return String.format("memo proj %d/%d, cand primary %d/%d, secondary %d/%d",
                s.projMemo.hits, s.projMemo.hits + s.projMemo.misses,
                s.candPrimaryMemo.hits, s.candPrimaryMemo.hits + s.candPrimaryMemo.misses,
                s.candSecondaryMemo.hits, s.candSecondaryMemo.hits + s.candSecondaryMemo.misses);
    }

    Scratch scratch() {
        return new Scratch(this);
    }

    /**
     * Drop the projection memos. Call when the DECKS change, or never.
     *
     * <p>Correctness never depends on this. Entries are keyed on the full (identity, features) pair
     * and verified exactly, so a stale entry is impossible: a card in a given state projects to the
     * same vector in any zone, any turn and any game. The tables therefore stay valid across every
     * game of a pairing, which is the point -- a deck's cards are fixed for the match, so the cache
     * is hot from the second game onward and only a DECK CHANGE makes its contents dead weight.
     *
     * <p>It MUST be called if the weights change, because the cached projections were computed
     * under the old ones. In practice new weights mean a new {@link Net} and a new Scratch, so that
     * is a note rather than a live hazard.
     */
    void resetMemo(Scratch s) {
        s.projMemo.reset();
        if (s.candPrimaryMemo != null) {
            s.candPrimaryMemo.reset();
            s.candSecondaryMemo.reset();
        }
    }

    /** The export trained the target-slot input (target_slot_proj non-zero): candidates need slotVector. */
    boolean targetSlotLive() {
        return tsW != null;
    }

    /**
     * One zone slot's per-card vector AFTER message passing, computed on its own: the slot's card projection (the
     * arithmetic of projectSlots) plus edge_proj of the mean over its incoming edges of (source projection + relation
     * embedding), as passMessages applies it. The candidate scorer needs it for the few targeted slots only, and the
     * trunk's per-card grid may live on the GPU, so it is recomputed here rather than read back.
     */
    float[] slotVector(int[] zoneIdx, float[] zoneFeat, int[] edges, int numEdges, int flatSlot) {
        final float[] out = new float[poolDim];
        projectOne(zoneIdx, zoneFeat, flatSlot, out);
        if (!hasEdges || edges == null || numEdges <= 0) {      // not edgeW == null: -Daz.twinonly nulls it
            return out;
        }
        final int z = numZones;
        final int c = ZoneEncode.MAX_CARDS;
        final float[] acc = new float[poolDim];
        final float[] src = new float[poolDim];
        int n = 0;
        for (int e = 0; e < numEdges; e++) {
            final int b = e * 5;
            final int dz = edges[b];
            final int ds = edges[b + 1];
            final int sz = edges[b + 2];
            final int ss = edges[b + 3];
            if (dz < 0 || dz >= z || sz < 0 || sz >= z || ds < 0 || ds >= c || ss < 0 || ss >= c
                    || dz * c + ds != flatSlot) {
                continue;
            }
            final int r = Math.max(0, Math.min(numRel - 1, edges[b + 4]));
            projectOne(zoneIdx, zoneFeat, sz * c + ss, src);
            for (int k = 0; k < poolDim; k++) {
                acc[k] += src[k] + edgeRel[r * poolDim + k];
            }
            n++;
        }
        if (n == 0) {
            return out;
        }
        final float inv = 1f / n;
        for (int k = 0; k < poolDim; k++) {
            acc[k] *= inv;
        }
        final float[] delta = new float[poolDim];
        Linalg.matvec(edgeW, edgeWb, poolDim, poolDim, acc, null, delta);
        for (int k = 0; k < poolDim; k++) {
            out[k] += delta[k];
        }
        return out;
    }

    /** One zone slot's card projection, the arithmetic of projectSlots (an empty slot is emptyCard). */
    private void projectOne(int[] zoneIdx, float[] zoneFeat, int slot, float[] out) {
        float l1 = 0f;
        for (int f = 0; f < cardFeat; f++) {
            l1 += Math.abs(zoneFeat[slot * cardFeat + f]);
        }
        // the per-card tables hold only the matrix's kept rows (-Daz.cardsets): read them through matrix.slot, as
        // projectSlots does, never by the global row
        final int c = matrix.slot(zoneIdx[slot]);
        if (c >= 0) {
            l1 += embL1[c];
        }
        if (!(l1 > 1e-6f)) {
            System.arraycopy(emptyCard, 0, out, 0, poolDim);
            return;
        }
        final float[] feat = java.util.Arrays.copyOfRange(zoneFeat, slot * cardFeat, (slot + 1) * cardFeat);
        final float[] mid = new float[poolDim];
        Linalg.matvecStrided(cpW0, cpW0b, poolDim, cardIn, cardDim, cardFeat, feat, cpB0, mid);
        if (c >= 0) {
            Linalg.addInto(mid, 0, cardProjStatic, c * poolDim, poolDim);
        }
        Linalg.gelu(mid);
        Linalg.matvec(cpW2, cpW2b, poolDim, poolDim, mid, cpB2, out);
        Linalg.gelu(out);
    }

    /** cardProj: Linear -> GELU -> Linear -> GELU. */
    private void cardProject(float[] x, float[] out) {
        final float[] mid = new float[poolDim];
        Linalg.matvec(cpW0, cpW0b, poolDim, cardIn, x, cpB0, mid);
        Linalg.gelu(mid);
        Linalg.matvec(cpW2, cpW2b, poolDim, poolDim, mid, cpB2, out);
        Linalg.gelu(out);
    }

    /**
     * Encode one {@link Encoding} into the trunk vector and run the trunk: the encoder's entry. Its slot weights, tails,
     * mean-draw slots and packing hints are this encode's inputs, set on the scratch here and nowhere else.
     */
    void encode(Encoding e, Scratch s) {
        load(e, s);
        encode(e.zi, e.zf, e.li, Encoding.LIB_FEAT_ZEROS, e.scalars, e.ce, e.nEdges, s);
    }

    /** {@link #encode(Encoding, Scratch)} stopped at the trunk input, for {@link #valueBatch} / {@link #valueBatchGpu}. */
    void encodeTrunkInput(Encoding e, Scratch s) {
        load(e, s);
        encodeTrunkInput(e.zi, e.zf, e.li, Encoding.LIB_FEAT_ZEROS, e.scalars, e.ce, e.nEdges, s);
    }

    private static void load(Encoding e, Scratch s) {
        s.meanDraw = e.meanDraw;
        s.zoneRowSet = e.zoneRowSet;
        s.zoneRowWords = e.zoneRowWords;
        s.libTail = e.libTail();
        s.handTail = e.handTail();
        s.libW = e.libW;
        s.zoneW = e.zoneW;
    }

    /**
     * Encode one information state into the trunk vector.
     *
     * @param zoneIdx  numZones*MAX_CARDS embedding rows, negative or >= rows meaning "no card"
     * @param zoneFeat numZones*MAX_CARDS*cardFeat per-card features
     * @param libIdx   numLibZones*MAX_LIB_CARDS rows
     * @param libFeat  numLibZones*MAX_LIB_CARDS*cardFeat features
     * @param scalars  scalarDim
     * @param edges    numEdges*5 of [dstZone, dstSlot, srcZone, srcSlot, relation], or null
     */
    void encode(int[] zoneIdx, float[] zoneFeat, int[] libIdx, float[] libFeat, float[] scalars,
                int[] edges, int numEdges, Scratch s) {
        if (gpu == null) {
            encodeTrunkInputCpu(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, numEdges, s);
            runTrunk(s);
            s.gpuLogitValid = false;
            return;
        }
        float[] cpuHidden = null;
        float cpuValue = 0f;
        if (GpuClient.CHECK) {
            encodeTrunkInputCpu(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, numEdges, s);
            runTrunk(s);
            s.gpuLogitValid = false;
            cpuHidden = s.hidden.clone();
            cpuValue = value(s);
        }
        final GpuNetJ.Packed b = pack(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, numEdges, s,
                GpuClient.CHECK ? s.trunkX.clone() : null);
        final float[] logit = gpuForward(java.util.List.of(b), new float[][]{s.hidden});
        s.gpuLogit = logit[0];
        s.gpuLogitValid = true;
        if (cpuHidden != null) {
            double worst = 0.0;
            for (int i = 0; i < hidden; i++) {
                worst = Math.max(worst, Math.abs(cpuHidden[i] - s.hidden[i]));
            }
            GpuClient.MAX_HIDDEN_DIFF.accumulate(worst);
            GpuClient.MAX_VALUE_DIFF.accumulate(Math.abs(cpuValue - value(s)));
            GpuClient.CHECKED.incrementAndGet();
        }
    }

    /**
     * One encoder input packed for the GPU (the record copies everything it needs, so the caller's buffers may be
     * reused). The library tail and mean-draw slots are projected HERE, by the same memoised code the CPU forward uses,
     * and travel as finished vectors.
     */
    private GpuNetJ.Packed pack(int[] zoneIdx, float[] zoneFeat, int[] libIdx, float[] libFeat, float[] scalars,
                                int[] edges, int numEdges, Scratch s, float[] cpuX) {
        // The GPU projects library slots from the card row alone: their features are zero by construction (the encoder
        // passes one shared zero block). -Daz.gpucheck verifies it; every call does not re-read 25k zeros.
        if (GpuClient.CHECK) {
            for (final float f : libFeat) {
                if (f != 0f) {
                    throw new IllegalStateException("-Daz.gpu: a library slot carries features; the GPU forward assumes "
                            + "library features are all zero");
                }
            }
        }
        if (scalars.length != scalarDim) {
            throw new IllegalArgumentException("got " + scalars.length + " scalars, the trunk expects " + scalarDim);
        }
        final int ne = (hasEdges && edges != null) ? numEdges : 0;
        final float[] tail = s.libTail == null ? null : tailVector(s.libTail);
        final float[] tail2 = s.handTail == null ? null : tailVector(s.handTail);
        int[] mdSlots = new int[0];
        float[][] mdVecs = new float[0][];
        if (s.meanDraw != null && !s.meanDraw.isEmpty()) {
            final java.util.List<Integer> sl = new java.util.ArrayList<>();
            final java.util.List<float[]> vs = new java.util.ArrayList<>();
            for (ZoneEncode.MeanDraw md : s.meanDraw) {
                final float[] v = meanDrawVector(md, s);
                if (v != null) {
                    sl.add(md.slot());
                    vs.add(v);
                }
            }
            mdSlots = sl.stream().mapToInt(Integer::intValue).toArray();
            mdVecs = vs.toArray(new float[0][]);
        }
        final GpuNetJ.Packed p = gpu.pack(zoneIdx, zoneFeat, s.zoneRowSet, s.zoneRowWords, s.zoneW, libIdx, s.libW, scalars,
                edges, ne,
                tail, tail2,
                mdSlots, mdVecs);
        s.zoneRowSet = null;   // the hint belongs to this encode's rows: a later encode on this scratch sets its own
        s.zoneRowWords = null;
        return cpuX == null ? p : new GpuNetJ.Packed(p.words(), cpuX);
    }

    /** Counted GPU call: value logits, and trunk outputs into {@code hid} when non-null. */
    private float[] gpuForward(java.util.List<GpuNetJ.Packed> boards, float[][] hid) {
        GameSession.haltCheck();
        final long t0 = System.nanoTime();
        final float[] out = gpu.forward(boards, hid);
        GpuClient.WAIT_NS.addAndGet(System.nanoTime() - t0);
        GpuClient.CALLS.incrementAndGet();
        GpuClient.BOARDS.addAndGet(boards.size());
        return out;
    }

    /**
     * Value of every board {@link #encodeTrunkInput} captured under -Daz.gpu, as {@link #valueBatch} computes it: the
     * value head's tanh.
     */
    float[] valueBatchGpu(java.util.List<GpuNetJ.Packed> boards, Scratch s) {
        final int n = boards.size();
        final float[] out = new float[n];
        if (n == 0) {
            return out;
        }
        final float[] logit = gpuForward(boards, null);
        for (int i = 0; i < n; i++) {
            out[i] = (float) Math.tanh(logit[i]);
        }
        if (GpuClient.CHECK && boards.get(0).cpuX() != null) {
            final float[][] xs = new float[n][];
            for (int i = 0; i < n; i++) {
                xs[i] = boards.get(i).cpuX();
            }
            final float[] ref = valueBatch(xs, n, s, null);
            double worst = 0.0;
            for (int i = 0; i < n; i++) {
                worst = Math.max(worst, Math.abs(ref[i] - out[i]));
            }
            GpuClient.MAX_VALUE_DIFF.accumulate(worst);
            GpuClient.CHECKED.addAndGet(n);
        }
        return out;
    }

    /**
     * Everything up to the trunk: slot projections, message passing, pooling and the scalar tail,
     * written into {@code s.trunkX}. {@link #encode} is this followed by {@link #runTrunk}; the
     * combat solver calls it alone and hands many trunk inputs to {@link #valueBatch}.
     */
    void encodeTrunkInput(int[] zoneIdx, float[] zoneFeat, int[] libIdx, float[] libFeat,
                          float[] scalars, int[] edges, int numEdges, Scratch s) {
        if (gpu == null) {
            encodeTrunkInputCpu(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, numEdges, s);
            return;
        }
        // -Daz.gpu: nothing is computed here; the board is kept whole for valueBatchGpu. Under gpucheck the CPU trunk
        // input is built as well and carried with it, so the batch can be valued both ways.
        float[] cpuX = null;
        if (GpuClient.CHECK) {
            encodeTrunkInputCpu(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, numEdges, s);
            cpuX = s.trunkX.clone();
        }
        s.raw = pack(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, numEdges, s, cpuX);
        s.gpuLogitValid = false;
    }

    private void encodeTrunkInputCpu(int[] zoneIdx, float[] zoneFeat, int[] libIdx, float[] libFeat,
                                     float[] scalars, int[] edges, int numEdges, Scratch s) {
        if (scalars.length != scalarDim) {
            throw new IllegalArgumentException("got " + scalars.length + " scalars, the trunk "
                    + "expects " + scalarDim);
        }
        long azT = System.nanoTime();
        projectSlots(zoneIdx, zoneFeat, s.perCard, s.mask, s);
        if (s.meanDraw != null) {
            applyMeanDraws(s);
        }
        // *** THE LIBRARIES ARE THE SAME FOR EVERY BOARD OF A DECISION. *** The combat solver encodes dozens of
        // outcome boards per declaration, and the roll-forward copies more, and neither library changes between them:
        // the estimated opponent library is a function of what was revealed, not of the combat. The library side --
        // projected slots, the tail slot, the pooled segment and the per-card layer-0 entries -- is a pure function of
        // (libIdx, libFeat, the slot weights, the tail), because library pooling reads no board context. So when all four
        // equal the previous encode's on this scratch, all of it is reused; libCard is written only here, so it still
        // holds the same vectors for the per-card path.
        final ZoneEncode.Tail tl = s.libTail;
        final ZoneEncode.Tail ht = s.handTail;
        final boolean libSame = s.lastLibValid && Arrays.equals(libIdx, s.lastLibIdx)
                && Arrays.equals(libFeat, s.lastLibFeat) && Arrays.equals(s.libW, s.lastLibW)
                && Arrays.equals(tl == null ? null : tl.rows(), s.lastTailRows)
                && Arrays.equals(tl == null ? null : tl.p(), s.lastTailP)
                && Arrays.equals(ht == null ? null : ht.rows(), s.lastHandTailRows)
                && Arrays.equals(ht == null ? null : ht.p(), s.lastHandTailP);
        if (!libSame) {
            projectSlots(libIdx, libFeat, s.libCard, s.libMask, s);
            if (s.libTail != null || s.handTail != null) {
                applyLibTail(s);
            }
        }
        if (libSame) {
            LIB_REUSED.incrementAndGet();
        } else {
            LIB_BUILT.incrementAndGet();
        }
        long azD = System.nanoTime() - azT;
        PROF_PROJECT.addAndGet(azD);
        if (s.valueOnly) PROF_PROJECT_V.addAndGet(azD);
        azT = System.nanoTime();
        if (hasEdges && edges != null && numEdges > 0) {
            passMessages(edges, numEdges, s);
        }
        azD = System.nanoTime() - azT;
        PROF_EDGES.addAndGet(azD);
        if (s.valueOnly) PROF_EDGES_V.addAndGet(azD);
        int off = 0;
        float[] ctx = null;
        if (queryCtx != null) {
            ctx = new float[poolDim];
            for (int k = 0; k < poolDim; k++) {
                float d = 0f;
                for (int j = 0; j < scalarDim; j++) {
                    d += queryCtx[k * scalarDim + j] * scalars[j];
                }
                ctx[k] = d;
            }
        }
        azT = System.nanoTime();
        s.l0n = 0;                      // per-card decomposition is rebuilt per encode
        off = pool(s.perCard, s.mask, numZones, ZoneEncode.MAX_CARDS, zoneQ, ctx, 0,
                s.trunkX, off, s, false, s.zoneW);
        // *** WITH A LIBRARY CONTEXT THE LIBRARY POOL READS THE BOARD. *** Its attention then changes with every board
        // even when the libraries do not, so the pooled segment is re-pooled each encode; only the projected library
        // cards (libCard, written above only when the libraries change) are still reused.
        float[] lctx = null;
        if (libCtx != null) {
            final int in = scalarDim + numZones * poolDim;
            if (s.libCtxIn == null || s.libCtxIn.length < in) {
                s.libCtxIn = new float[in];
                s.libCtxOut = new float[numLibZones * poolDim];
            }
            System.arraycopy(scalars, 0, s.libCtxIn, 0, scalarDim);          // [scalars, board attention blocks],
            System.arraycopy(s.trunkX, 0, s.libCtxIn, scalarDim, numZones * poolDim);   // PolicyValueNet's order
            Linalg.matvec(libCtx, numLibZones * poolDim, in, s.libCtxIn, null, s.libCtxOut);
            lctx = s.libCtxOut;
        }
        if (libSame && lctx == null) {
            System.arraycopy(s.libSeg, 0, s.trunkX, off, s.libSegLen);
            final int b0 = s.l0n;
            System.arraycopy(s.libL0w, 0, s.l0w, b0, s.libL0n);
            System.arraycopy(s.libL0sw, 0, s.l0sw, b0, s.libL0n);
            System.arraycopy(s.libL0attB, 0, s.l0attB, b0, s.libL0n);
            System.arraycopy(s.libL0sumB, 0, s.l0sumB, b0, s.libL0n);
            System.arraycopy(s.libL0off, 0, s.l0off, b0, s.libL0n);
            System.arraycopy(s.libL0key, 0, s.l0key, b0, s.libL0n);
            Arrays.fill(s.l0lib, b0, b0 + s.libL0n, true);
            s.l0n += s.libL0n;
            off += s.libSegLen;
        } else {
            final int segOff = off;
            final int l0Before = s.l0n;
            off = pool(s.libCard, s.libMask, numLibZones, MAX_LIB_CARDS, libQ, lctx, poolDim,
                    s.trunkX, off, s, true, s.libW);
            // Remember this library side for the next encode on this scratch.
            s.libSegLen = off - segOff;
            if (s.libSeg == null || s.libSeg.length < s.libSegLen) {
                s.libSeg = new float[s.libSegLen];
            }
            System.arraycopy(s.trunkX, segOff, s.libSeg, 0, s.libSegLen);
            final int m = s.l0n - l0Before;
            if (s.libL0w == null || s.libL0w.length < m) {
                final int cap = Math.max(m, 16);
                s.libL0w = new float[cap];
                s.libL0sw = new float[cap];
                s.libL0attB = new int[cap];
                s.libL0sumB = new int[cap];
                s.libL0off = new int[cap];
                s.libL0key = new long[cap];
            }
            System.arraycopy(s.l0w, l0Before, s.libL0w, 0, m);
            System.arraycopy(s.l0sw, l0Before, s.libL0sw, 0, m);
            System.arraycopy(s.l0attB, l0Before, s.libL0attB, 0, m);
            System.arraycopy(s.l0sumB, l0Before, s.libL0sumB, 0, m);
            System.arraycopy(s.l0off, l0Before, s.libL0off, 0, m);
            System.arraycopy(s.l0key, l0Before, s.libL0key, 0, m);
            s.libL0n = m;
            s.lastLibIdx = libIdx.clone();
            s.lastLibFeat = libFeat.clone();
            s.lastLibW = s.libW == null ? null : s.libW.clone();
            s.lastTailRows = tl == null ? null : tl.rows().clone();
            s.lastTailP = tl == null ? null : tl.p().clone();
            s.lastHandTailRows = ht == null ? null : ht.rows().clone();
            s.lastHandTailP = ht == null ? null : ht.p().clone();
            s.lastLibValid = true;
        }
        System.arraycopy(scalars, 0, s.trunkX, off, scalarDim);
        azD = System.nanoTime() - azT;
        PROF_POOL.addAndGet(azD);
        if (s.valueOnly) PROF_POOL_V.addAndGet(azD);
    }

    /** The trunk MLP on {@code s.trunkX}, into {@code s.hidden}. */
    private void runTrunk(Scratch s) {
        final long azT = System.nanoTime();
        // Layer 0 maps trunkIn -> hidden; every later layer is hidden -> hidden. The final result
        // must land in s.hidden, so the buffers alternate and the last write targets s.hidden.
        float[] src = s.trunkX;
        int srcDim = trunkIn;
        for (int li = 0; li < trW.length; li++) {
            final boolean last = (li == trW.length - 1);
            final float[] dst = last ? s.hidden : ((li % 2 == 0) ? s.h1 : s.h2);
            if (li == 0) {
                layer0PerCard(s, dst);
            } else {
                Linalg.matvec(trW[li], trWb[li], hidden, srcDim, src, trB[li], dst);
            }
            Linalg.gelu(dst);
            src = dst;
            srcDim = hidden;
        }
        PROF_TRUNK.addAndGet(System.nanoTime() - azT);
    }

    /**
     * *** LAYER 0 AS A WEIGHTED SUM OVER CARDS. ***
     *
     * <p>Pooling is linear in the cards and layer 0 is linear, so the two commute:
     * {@code W0[:,b] . x_b = sum_c a_c (W0[:,b] . card_c)}. Caching {@code u(c,b)} per card instead
     * of per BLOCK is what breaks the dependence a block cache has: a pooled block's
     * content changes whenever the scalars move (the attention query carries a ctx term derived
     * from them) or whenever ANY card in the zone changes -- but the individual cards recur far more
     * often, including on the big board zones that miss worst at block granularity.
     *
     * <p>*** ONE u COSTS WHAT A WHOLE BLOCK COSTS, so this is a bet on REUSE, not on arithmetic. ***
     * Both are hidden x poolDim. What makes it pay is that a miss is amortised over every later
     * decision holding that card, while a block-granular miss is amortised over almost nothing.
     *
     * <p>Exact up to float summation order: it sums one contribution per card rather than one
     * sweep over the pooled columns. {@code scoreCandidate} splits its first layer the same way.
     */
    private void layer0PerCard(Scratch s, float[] dst) {
        layer0PerCard(s, dst, 0);
    }

    /**
     * As above, writing at {@code dstOff}. The offset form is what lets the COMBAT SOLVER use this:
     * {@link #valueBatch} receives already-pooled trunk inputs and so cannot see the cards, but
     * {@code Valuer.postCombatValues} encodes each candidate one at a time -- and at that moment
     * the decomposition for that candidate is sitting in the scratch. Folding layer 0 in right there
     * costs no snapshot of the (card, weight) list.
     */
    void layer0PerCard(Scratch s, float[] dst, int dstOff) {
        System.arraycopy(trB[0], 0, dst, dstOff, hidden);
        final float scale = (float) (1.0 / Math.sqrt(poolDim));
        // Entries are appended zone by zone (pool() walks zi then ci), so each zone is one
        // contiguous run sharing its ATT and SUM block indices.
        int e0 = 0;
        while (e0 < s.l0n) {
            final int sb = s.l0sumB[e0];
            int e1 = e0 + 1;
            while (e1 < s.l0n && s.l0sumB[e1] == sb) {
                e1++;
            }
            boolean anyW = false;
            for (int e = e0; e < e1 && !anyW; e++) {
                anyW = s.l0w[e] != 0f;
            }
            // SUM is looked up FIRST so its verified entry can lend the zone's card stack to the ATT
            // block; the two are still ADDED in the original order (ATT, then SUM), so dst's bits
            // are unchanged by the reordering.
            final float[] vs = memoBlock(s, sb, e0, e1, false, scale, -1, -1);
            final int sumWay = s.lastMemoWay;
            if (anyW) {
                final boolean board = !s.l0lib[e0];   // library ATT has no scalar term: it hits its own memo
                final float[] va = memoBlock(s, s.l0attB[e0], e0, e1, true, scale,
                        board ? sb : -1, board ? sumWay : -1);
                Linalg.addInto(dst, dstOff, va, hidden);
            }
            Linalg.addInto(dst, dstOff, vs, hidden);
            e0 = e1;
        }
        layer0Tail(s, dst, dstOff);
        publishL0Counts(s);
    }

    /** The scalar tail is not pooled and has no per-card form: a small fraction of the columns,
     *  computed every decision either way. */
    private void layer0Tail(Scratch s, float[] dst, int dstOff) {
        final int tailOff = (numZones + numLibZones) * 2 * poolDim;
        final int tailLen = trunkIn - tailOff;
        if (tailLen > 0) {
            s.blockSeg[0] = tailOff;
            s.blockSeg[1] = tailLen;
            Linalg.matvecSegBf16(trW0Bf16, hidden, trunkIn, s.trunkX, s.blockSeg, 1, null, s.blockTmp);
            for (int i = 0; i < hidden; i++) {
                dst[dstOff + i] += s.blockTmp[i];
            }
        }
    }

    /**
     * *** ONE LOOKUP PER ZONE INSTEAD OF ONE PER CARD. ***
     *
     * <p>The single-thread production profile put per-card layer 0 as the largest net cost on BOTH
     * paths, and most of its ~470 contributions per decision are LIBRARY cards -- zones of up to 60
     * cards that almost never change between decisions, with no scalar context in their attention.
     * Summing dozens of cached hidden-width vectors (each lookup verifying a pooled row) to rebuild a block
     * that is identical to last time is the waste this removes.
     *
     * <p>*** THE KEY IS THE ORDERED CARD LIST, NOT THE POOLED BLOCK. *** A block summed from per-card
     * terms is a function of which cards, in which order, with which weights -- not of the pooled 512
     * columns alone. Keyed on the pooled content, two card lists pooling to the same bits could return
     * each other's value, and which one you got would depend on thread timing -- fatal for rollout
     * replays, which must reproduce their base game bit for bit. So the key is (block, ordered card
     * keys, and for ATT the attention weights), verified in full, PLUS the pooled block content as a
     * guard against a 64-bit card-key collision. The value is then a pure function of what was
     * verified: a hit and a recompute give identical bits.
     *
     * <p>Per-thread (it lives in the Scratch): {@link #L0_MEMO_SLOTS} entries per block in buckets of
     * {@link #L0_MEMO_ASSOC}, LRU within a bucket (see {@link BlockMemo}) -- sized per
     * block. The policy path needs only the last few decisions; the solver's ~16 candidates per
     * declaration share most blocks with each other.
     */
    private float[] memoBlock(Scratch s, int block, int e0, int e1, boolean att, float scale,
                              int stackBlock, int stackWay) {
        final int n = e1 - e0;
        long h = (1469598103934665603L ^ block) * 1099511628211L;
        h = (h ^ n) * 1099511628211L;
        for (int e = e0; e < e1; e++) {
            h = (h ^ s.l0key[e]) * 1099511628211L;
            if (att) {
                h = (h ^ Float.floatToRawIntBits(s.l0w[e])) * 1099511628211L;
            } else if (s.l0sw[e] != 1f) {
                // a weighted SUM entry: its weight is part of the value (memoMatches' pooled-content check also
                // separates it, this keeps it out of the unweighted entries' bucket)
                h = (h ^ Float.floatToRawIntBits(s.l0sw[e])) * 1099511628211L;
            }
        }
        final BlockMemo m = s.l0memo[block];
        final int base = ((int) (h ^ (h >>> 32)) & m.setMask) * m.assoc;
        final int xOff = block * poolDim;
        int way = -1;
        long oldest = Long.MAX_VALUE;
        for (int j = base; j < base + m.assoc; j++) {
            if (m.n[j] == n && m.h[j] == h && memoMatches(m, j, s, e0, e1, att, xOff)) {
                m.stamp[j] = ++m.clock;
                s.l0MemoHitLocal++;
                s.lastMemoWay = j;
                return m.v[j];
            }
            // victim for a miss: the first empty entry, else the least recently used
            final long st = m.n[j] < 0 ? Long.MIN_VALUE : m.stamp[j];
            if (st < oldest) {
                oldest = st;
                way = j;
            }
        }
        s.l0MemoMissLocal++;
        m.stamp[way] = ++m.clock;
        s.lastMemoWay = way;
        float[] v = m.v[way];
        if (v == null) {
            v = new float[hidden];
            m.v[way] = v;
        } else {
            Arrays.fill(v, 0f);
        }
        if (!att) {
            m.stackN[way] = 0;          // this entry now holds a different zone: its old stack is stale
        }
        if (att && stackWay >= 0) {
            // *** THE BOARD-ZONE ATT PATH: the cards are unchanged (the SUM entry just verified them),
            // only the scalar-driven attention weights moved. Reuse the zone's stacked u(c, attB) and
            // redo just the weighted sum -- no per-card lookups, no per-card row verification.
            // Same u values, same order, same zero-weight skip as the loop below: BIT-IDENTICAL. ***
            final BlockMemo sm = s.l0memo[stackBlock];
            float[] st = sm.stack[stackWay];
            if (sm.stackN[stackWay] != n) {
                if (st == null || st.length < n * hidden) {
                    st = new float[Math.max(n, 4) * hidden];
                    sm.stack[stackWay] = st;
                }
                for (int e = e0; e < e1; e++) {
                    final float[] src = s.l0lib[e] ? s.libCard : s.perCard;
                    final float[] u = cardContrib(s, block, s.l0key[e], src, s.l0off[e]);
                    System.arraycopy(u, 0, st, (e - e0) * hidden, hidden);
                }
                sm.stackN[stackWay] = n;
                s.l0StackBuildLocal++;
            } else {
                s.l0StackHitLocal++;
            }
            for (int e = e0; e < e1; e++) {
                final float w = s.l0w[e];
                if (w != 0f) {
                    Linalg.axpy(v, 0, w, st, (e - e0) * hidden, hidden);
                }
            }
        } else for (int e = e0; e < e1; e++) {
            final float[] src = s.l0lib[e] ? s.libCard : s.perCard;
            if (att) {
                final float w = s.l0w[e];
                if (w != 0f) {
                    final float[] u = cardContrib(s, block, s.l0key[e], src, s.l0off[e]);
                    Linalg.axpy(v, 0, w, u, 0, hidden);
                }
            } else {
                final float[] u = cardContrib(s, block, s.l0key[e], src, s.l0off[e]);
                Linalg.axpy(v, 0, scale * s.l0sw[e], u, 0, hidden);
            }
        }
        long[] k = m.keys[way];
        if (k == null || k.length < n) {
            k = new long[Math.max(n, 8)];
            m.keys[way] = k;
        }
        for (int e = e0; e < e1; e++) {
            k[e - e0] = s.l0key[e];
        }
        if (att) {
            float[] w = m.w[way];
            if (w == null || w.length < n) {
                w = new float[Math.max(n, 8)];
                m.w[way] = w;
            }
            for (int e = e0; e < e1; e++) {
                w[e - e0] = s.l0w[e];
            }
        }
        float[] x = m.x[way];
        if (x == null) {
            x = new float[poolDim];
            m.x[way] = x;
        }
        System.arraycopy(s.trunkX, xOff, x, 0, poolDim);
        m.h[way] = h;
        m.n[way] = n;
        return v;
    }

    private boolean memoMatches(BlockMemo m, int way, Scratch s, int e0, int e1, boolean att,
                                int xOff) {
        final long[] k = m.keys[way];
        for (int e = e0; e < e1; e++) {
            if (k[e - e0] != s.l0key[e]) {
                return false;
            }
        }
        if (att) {
            final float[] w = m.w[way];
            for (int e = e0; e < e1; e++) {
                if (Float.floatToRawIntBits(w[e - e0]) != Float.floatToRawIntBits(s.l0w[e])) {
                    return false;
                }
            }
        }
        final float[] x = m.x[way];
        for (int i = 0; i < poolDim; i++) {
            if (Float.floatToRawIntBits(x[i]) != Float.floatToRawIntBits(s.trunkX[xOff + i])) {
                return false;
            }
        }
        return true;
    }

    /** Publish the per-scratch counts: at most ~22 atomic adds per layer-0 call, not ~470. */
    private static void publishL0Counts(Scratch s) {
        final long[] hl = s.cardHitLocal;
        final long[] ml = s.cardMissLocal;
        for (int b = 0; b < hl.length; b++) {
            if (hl[b] != 0) {
                CARD_HITS.addAndGet(b, hl[b]);
                hl[b] = 0;
            }
            if (ml[b] != 0) {
                CARD_MISSES.addAndGet(b, ml[b]);
                ml[b] = 0;
            }
        }
        if (s.l0MemoHitLocal != 0) {
            (s.valueOnly ? L0_MEMO_HITS_V : L0_MEMO_HITS).addAndGet(s.l0MemoHitLocal);
            s.l0MemoHitLocal = 0;
        }
        if (s.l0MemoMissLocal != 0) {
            (s.valueOnly ? L0_MEMO_MISSES_V : L0_MEMO_MISSES).addAndGet(s.l0MemoMissLocal);
            s.l0MemoMissLocal = 0;
        }
        if (s.l0StackHitLocal != 0) {
            L0_STACK_HITS.addAndGet(s.l0StackHitLocal);
            s.l0StackHitLocal = 0;
        }
        if (s.l0StackBuildLocal != 0) {
            L0_STACK_BUILDS.addAndGet(s.l0StackBuildLocal);
            s.l0StackBuildLocal = 0;
        }
    }

    /** This Net's per-card table, created on first use (one per instance, so the
     *  policy net and the solver's value net -- different weights -- can never share an entry). */
    private volatile SharedCardCache[] sharedCards;

    private SharedCardCache[] sharedCards() {
        SharedCardCache[] t = sharedCards;
        if (t == null) {
            synchronized (this) {
                t = sharedCards;
                if (t == null) {
                    t = new SharedCardCache[(numZones + numLibZones) * 2];
                    for (int b = 0; b < t.length; b++) {
                        t[b] = new SharedCardCache(SHARED_CARD_CAP);
                    }
                    sharedCards = t;
                }
            }
        }
        return t;
    }

    /** {@code W0[:, block] . card}, from the per-card table or computed and stored. */
    private float[] cardContrib(Scratch s, int block, long key, float[] src, int off) {
        final SharedCardCache sc = sharedCards()[block];
        float[] v = sc.get(key, src, off, poolDim);
        if (v != null) {
            s.cardHitLocal[block]++;
            return v;
        }
        s.cardMissLocal[block]++;
        v = new float[hidden];
        Linalg.matvecStridedBf16(trW0Bf16, hidden, trunkIn, block * poolDim, poolDim, src, off, null, v);
        sc.put(key, src, off, poolDim, v);
        return v;
    }

    /** Where Net.encode's time goes. The trunk's FIRST layer is trunkIn x hidden, and trunkIn is
     *  (zones + libZones) * poolDim * 2 + scalarDim -- the *2 is attention-plus-sum pooling. That one
     *  layer is the majority of the net's parameters and tens of MB streamed per decision, so it is
     *  the first thing to look at and the reason these counters exist. */
    static final java.util.concurrent.atomic.AtomicLong PROF_PROJECT =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_EDGES =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_POOL =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_TRUNK =
            new java.util.concurrent.atomic.AtomicLong();
    /** The same three trunk-input stages, restricted to valueOnly (solver) scratches. */
    static final java.util.concurrent.atomic.AtomicLong PROF_PROJECT_V =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_EDGES_V =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_POOL_V =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** ZERO THE PROFILE COUNTERS AT THE WARMUP BARRIER, OR THE ARM METRIC IS A WARMUP METRIC. ***
     * SelfPlay's -Daz.warmup resets the game and wall counters and prints "warmup done", which reads
     * as though everything downstream of it is warm. These were never in that reset, so
     * "trunk: X s -- THE ARM METRIC" has always carried the cold-JIT games, and the
     * trunk's printed SHARE OF WALL was worse than wrong: its numerator included warmup while its
     * denominator had been zeroed. Both arms of an A/B are penalised, but not equally -- warmup is
     * exactly where a cold cache lives -- so the comparison the flag exists to make was the one it
     * could not make. Caller holds the barrier, so no worker is still adding to these.
     */
    static void resetProf() {
        L0_MEMO_HITS.set(0);
        L0_MEMO_MISSES.set(0);
        L0_MEMO_HITS_V.set(0);
        L0_MEMO_MISSES_V.set(0);
        L0_STACK_HITS.set(0);
        L0_STACK_BUILDS.set(0);
        PROF_PROJECT_V.set(0);
        PROF_EDGES_V.set(0);
        PROF_POOL_V.set(0);
        PROF_PROJECT.set(0);
        PROF_EDGES.set(0);
        PROF_POOL.set(0);
        PROF_TRUNK.set(0);
    }

    /**
     * Project every slot: memo first, then a table lookup for the embedding half of what is left.
     *
     * <p>*** THE MEMO IS THE LEVER, AND WHAT MAKES IT PAY IS THE ZONE, NOT THE FEATURE. ***
     * A slot's projection is a pure function of (card identity, its 35 features). It is tempting to
     * say power, toughness and the keyword flags are identity-derived -- and that is FALSE. They
     * are {@code getNetPower()} / {@code getNetToughness()} and the LIVE keyword list, so an aura,
     * a +1/+1 counter or a pump spell moves them, exactly as encoding.py says: they "reflect
     * current (post-buff, post-combat-assignment) state, which the printed-text embedding cannot".
     * On the battlefield, essentially every one of the 35 can vary.
     *
     * <p>What is actually true is about ZONES: no continuous effect acts on a card in the LIBRARY,
     * HAND, GRAVEYARD or EXILE, so there its features are the printed values and do not change
     * while it sits there. In a real position the two library zones alone hold ~73 of ~100 encoded
     * cards -- the deck and the opponent's unseen cards, which change by one card per draw.
     * Recomputing all of that every decision was the bulk of the forward pass.
     *
     * <p>*** AND THE MEMO DOES NOT NEED TO KNOW ANY OF THAT, WHICH IS THE POINT. ***
     * It is keyed on the feature vector itself and every hit is verified against the full key, so a
     * creature that gets pumped simply presents a different key and correctly misses. Keying on the
     * ZONE instead would have encoded the false claim above and silently cached a buffed creature
     * at its old power -- a wrong number, with no error anywhere. That is the failure the sibling
     * project names outright: most of its board columns "look constant over 40,000 rows and are
     * not constant in the game". The paragraph above is why that rule earns its keep here; the
     * classification it warns against is one I had already written down and got wrong.
     *
     * <p>Three further wins, unchanged, on whatever misses: the embedding half of layer 1 is
     * {@link #cardProjStatic}, a per-identity table (most of that layer); empty slots are a
     * constant; and the survivors go through {@link Linalg#matmatStrided} in one call.
     *
     * <p>The mask is computed exactly as Python's is -- {@code zones.abs().sum(-1) > 1e-6} over the
     * CONCATENATED row -- rather than from "is the index a pad row". A real card whose features and
     * embedding row are all zero must mask out on both sides, and a pad index carrying live
     * features must NOT. {@link #embL1} supplies the embedding's half of that sum without a gather.
     */
    private void projectSlots(int[] idx, float[] feat, float[] out, boolean[] mask, Scratch s) {
        int n = 0;
        for (int slot = 0; slot < idx.length; slot++) {
            float l1 = 0f;
            for (int f = 0; f < cardFeat; f++) {
                l1 += Math.abs(feat[slot * cardFeat + f]);
            }
            final int row = idx[slot];
            final int c = matrix.slot(row);
            if (c >= 0) {
                l1 += embL1[c];
            }
            mask[slot] = l1 > 1e-6f;
            if (!mask[slot]) {
                System.arraycopy(emptyCard, 0, out, slot * poolDim, poolDim);
                continue;
            }
            if (s.projMemo.get(entityKey(row), feat, slot * cardFeat, out, slot * poolDim)) {
                continue;
            }
            System.arraycopy(feat, slot * cardFeat, s.activeX, n * cardFeat, cardFeat);
            s.activeSlot[n] = slot;
            s.activeRow[n] = row;
            n++;
        }
        if (n == 0) {
            return;
        }
        Linalg.matmatStrided(cpW0, cpW0b, poolDim, cardIn, cardDim, cardFeat, s.activeX, n, cpB0,
                s.activeMid);
        for (int k = 0; k < n; k++) {
            final int c = matrix.slot(s.activeRow[k]);
            if (c < 0) {
                continue;                       // unknown card: embedding is the zero row
            }
            Linalg.addInto(s.activeMid, k * poolDim, cardProjStatic, c * poolDim, poolDim);
        }
        Linalg.gelu(s.activeMid, 0, n * poolDim);
        Linalg.matmat(cpW2, cpW2b, poolDim, poolDim, s.activeMid, n, cpB2, s.activeOut);
        Linalg.gelu(s.activeOut, 0, n * poolDim);
        for (int k = 0; k < n; k++) {
            final int slot = s.activeSlot[k];
            System.arraycopy(s.activeOut, k * poolDim, out, slot * poolDim, poolDim);
            s.projMemo.put(entityKey(s.activeRow[k]), feat, slot * cardFeat, s.activeOut,
                    k * poolDim);
        }
    }

    /**
     * The opponent library's TAIL slot: the card projection of the probability-weighted mean of the tail cards' raw
     * vectors. Library slots have all-zero features, so the first layer is its bias plus the weighted sum of each
     * card's precomputed embedding half (layer 1 is linear) -- the same function Python's card_proj computes on the
     * mean vector rnad_feed builds.
     */
    /** An exact memo key for a tail slot: its card rows and probabilities, compared in full. */
    static final java.util.concurrent.atomic.AtomicLong LIB_REUSED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LIB_BUILT = new java.util.concurrent.atomic.AtomicLong();

    static String libReuseReadout() {
        return String.format("LIBRARY REUSE: %,d encodes reused the library side, %,d built it (%.1f%% reused)",
                LIB_REUSED.get(), LIB_BUILT.get(),
                100.0 * LIB_REUSED.get() / Math.max(1, LIB_REUSED.get() + LIB_BUILT.get()));
    }

    private static final class TailKey {
        final int[] rows;
        final float[] p;
        final int hash;

        TailKey(int[] rows, float[] p) {
            this.rows = rows;
            this.p = p;
            this.hash = 31 * Arrays.hashCode(rows) + Arrays.hashCode(p);
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof TailKey k && Arrays.equals(rows, k.rows) && Arrays.equals(p, k.p);
        }
    }

    /**
     * {@link #applyLibTail}'s output by the tail's exact content, per net (the weights are this net's). The tail is
     * the same for every board valued within a decision -- the estimate does not change inside it -- and the output is
     * a pure function of (rows, p), so a hit returns the bits a recompute would.
     */
    private final java.util.Map<TailKey, float[]> tailMemo = OppEstimate.sharedMemo(4096);

    private void applyLibTail(Scratch s) {
        if (s.libTail != null) {
            System.arraycopy(tailVector(s.libTail), 0, s.libCard, ZoneEncode.TAIL_SLOT * poolDim, poolDim);
            s.libMask[ZoneEncode.TAIL_SLOT] = true;
        }
        if (s.handTail != null) {
            System.arraycopy(tailVector(s.handTail), 0, s.libCard, ZoneEncode.HAND_TAIL_SLOT * poolDim, poolDim);
            s.libMask[ZoneEncode.HAND_TAIL_SLOT] = true;
        }
    }

    /** The tail slot's projected vector (memoised by content; the returned array is shared, never written). */
    private float[] tailVector(ZoneEncode.Tail t) {
        final TailKey key = new TailKey(t.rows(), t.p());
        final float[] hit = tailMemo.get(key);
        if (hit != null) {
            return hit;
        }
        final float[] mid = new float[poolDim];
        System.arraycopy(cpB0, 0, mid, 0, poolDim);
        for (int k = 0; k < t.rows().length; k++) {
            final int c = matrix.slot(t.rows()[k]);
            if (c >= 0) {
                Linalg.axpy(mid, 0, t.p()[k], cardProjStatic, c * poolDim, poolDim);
            }
        }
        Linalg.gelu(mid, 0, poolDim);
        final float[] out = new float[poolDim];
        Linalg.matmat(cpW2, cpW2b, poolDim, poolDim, mid, 1, cpB2, out);
        Linalg.gelu(out, 0, poolDim);
        tailMemo.put(key, out);
        return out;
    }

    /**
     * A slot whose card was hidden when its lookahead copy was made: its projected vector replaced by the
     * probability-weighted mean of its candidates' projections (each through the ordinary, memoised projection). Pooling, message passing and the per-card
     * layer-0 path key slots on their vector content, so a mean vector needs nothing further.
     */
    /** A mean-draw slot's vector: the p-weighted mean of its candidates' projections, or null if none is a card. */
    private float[] meanDrawVector(ZoneEncode.MeanDraw md, Scratch s) {
        final long tm = ZoneEncode.PROF ? System.nanoTime() : 0L;
        try {
            return meanDrawVector0(md, s);
        } finally {
            if (ZoneEncode.PROF) {
                MEAN_NS.addAndGet(System.nanoTime() - tm);
                MEAN_SLOTS.incrementAndGet();
            }
        }
    }

    /** Measurement (-Daz.trace=readprof): time making mean-card slot vectors, and how many were made. */
    static final java.util.concurrent.atomic.AtomicLong MEAN_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong MEAN_SLOTS = new java.util.concurrent.atomic.AtomicLong();

    private float[] meanDrawVector0(ZoneEncode.MeanDraw md, Scratch s) {
        final int n = md.idx().length;
        final float[] out = new float[n * poolDim];
        final boolean[] m = new boolean[n];
        projectSlots(md.idx(), md.feat(), out, m, s);
        float wsum = 0f;
        for (int k = 0; k < n; k++) {
            if (m[k]) {
                wsum += md.p()[k];
            }
        }
        if (wsum <= 0f) {
            return null;
        }
        final float[] v = new float[poolDim];
        for (int k = 0; k < n; k++) {
            if (m[k]) {
                Linalg.axpy(v, 0, md.p()[k] / wsum, out, k * poolDim, poolDim);
            }
        }
        return v;
    }

    private void applyMeanDraws(Scratch s) {
        final long tm = ZoneEncode.PROF ? System.nanoTime() : 0L;
        applyMeanDraws0(s);
        if (ZoneEncode.PROF) {
            MEAN_NS.addAndGet(System.nanoTime() - tm);
            MEAN_SLOTS.addAndGet(s.meanDraw.size());
        }
    }

    private void applyMeanDraws0(Scratch s) {
        for (ZoneEncode.MeanDraw md : s.meanDraw) {
            final int n = md.idx().length;
            final float[] out = new float[n * poolDim];
            final boolean[] m = new boolean[n];
            projectSlots(md.idx(), md.feat(), out, m, s);
            float wsum = 0f;
            for (int k = 0; k < n; k++) {
                if (m[k]) {
                    wsum += md.p()[k];
                }
            }
            if (wsum <= 0f) {
                continue;
            }
            final int base = md.slot() * poolDim;        // md.slot() is the flat zone-grid slot
            Arrays.fill(s.perCard, base, base + poolDim, 0f);
            for (int k = 0; k < n; k++) {
                if (m[k]) {
                    Linalg.axpy(s.perCard, base, md.p()[k] / wsum, out, k * poolDim, poolDim);
                }
            }
            s.mask[md.slot()] = true;
        }
    }

    /**
     * The memo key for a card row, normalised so every key is non-negative.
     *
     * <p>-1 marks an EMPTY memo entry, so a real key must never be negative. An unresolvable card
     * (a set the catalog predates) folds onto one shared key: its embedding is the zero row, so
     * every such card genuinely does project identically for identical features.
     */
    /** candW0's element {@code i} from whichever copy is held: the twin is exact, so both give the same float. */
    private float candW0At(int i) {
        return candW0 != null ? candW0[i] : Linalg.bf16ToFloat(candW0b[i]);
    }

    private int entityKey(int row) {
        final int c = matrix.slot(row);
        return c >= 0 ? c : embL1.length;
    }

    /** Memo keys for the two abstract player targets, past every card key and each other. */
    private int playerKey(boolean owned) {
        return embL1.length + (owned ? 1 : 2);
    }

    /**
     * One round of attachment/exile message passing over the ZONE grid.
     *
     * <p>Every message is read from the pre-update projections and applied in a single pass -- the
     * updates must not cascade, because PyTorch gathers all sources before its one index_add.
     * Reading a source that an earlier edge had already updated would be a different function that
     * happens to produce plausible numbers.
     */
    private void passMessages(int[] edges, int numEdges, Scratch s) {
        final int z = numZones;
        final int c = ZoneEncode.MAX_CARDS;
        // *** ZERO A ROW WHEN ITS FIRST MESSAGE ARRIVES, NOT THE WHOLE GRID ON EVERY ENCODE. *** edgeAcc is every
        // zone slot x poolDim, and a board carries only a handful of edges, so clearing all of it per encode was most
        // of this method's cost, on every decision and every hypothetical board. Each row still starts at +0.0 and
        // sums its messages in edge order, so the result is bit-for-bit the same.
        Arrays.fill(s.edgeCount, 0);
        boolean any = false;
        for (int e = 0; e < numEdges; e++) {
            final int b = e * 5;
            final int dz = edges[b];
            final int ds = edges[b + 1];
            final int sz = edges[b + 2];
            final int ss = edges[b + 3];
            // A row is live only if BOTH endpoints land inside the grid. Dropping an out-of-range
            // edge loses information; letting a slot >= c wrap into the next zone's slot 0 would
            // deliver a real message from the WRONG card, which no shape check would catch.
            if (dz < 0 || dz >= z || sz < 0 || sz >= z || ds < 0 || ds >= c || ss < 0 || ss >= c) {
                continue;
            }
            final int dst = dz * c + ds;
            final int src = sz * c + ss;
            final int r = Math.max(0, Math.min(numRel - 1, edges[b + 4]));
            if (s.edgeCount[dst] == 0) {
                Arrays.fill(s.edgeAcc, dst * poolDim, (dst + 1) * poolDim, 0f);
            }
            for (int k = 0; k < poolDim; k++) {
                s.edgeAcc[dst * poolDim + k] += s.perCard[src * poolDim + k] + edgeRel[r * poolDim + k];
            }
            s.edgeCount[dst]++;
            any = true;
        }
        if (!any) {
            return;
        }
        final float[] mean = new float[poolDim];
        final float[] delta = new float[poolDim];
        for (int dst = 0; dst < s.edgeCount.length; dst++) {
            final int n = s.edgeCount[dst];
            if (n == 0) {
                continue;
            }
            final float inv = 1f / n;
            for (int k = 0; k < poolDim; k++) {
                mean[k] = s.edgeAcc[dst * poolDim + k] * inv;
            }
            // edge_proj has NO BIAS, deliberately: Linear(0) == bias, so a bias would add a learned
            // constant to every card the moment it moved off zero and the "identity on unattached
            // cards" property would quietly die. Passing null here preserves that.
            Linalg.matvec(edgeW, edgeWb, poolDim, poolDim, mean, null, delta);
            for (int k = 0; k < poolDim; k++) {
                s.perCard[dst * poolDim + k] += delta[k];
            }
        }
    }

    /**
     * A card vector's key for the per-card layer-0 memos: FNV-1a over its bits in four interleaved lanes, so the
     * multiplies do not form one serial chain. Only a key -- every memo hit is verified against the full vector --
     * so any good 64-bit hash gives the same results; it must only be the same function everywhere a key is made,
     * which is here alone.
     */
    private long cardKey(float[] v, int off) {
        final int len = poolDim;
        long h0 = 1469598103934665603L;
        long h1 = h0 ^ 0x9E3779B97F4A7C15L;
        long h2 = h0 ^ 0xC2B2AE3D27D4EB4FL;
        long h3 = h0 ^ 0x165667B19E3779F9L;
        final int n4 = off + (len & ~3);
        int k = off;
        for (; k < n4; k += 4) {
            h0 = (h0 ^ Float.floatToRawIntBits(v[k])) * 1099511628211L;
            h1 = (h1 ^ Float.floatToRawIntBits(v[k + 1])) * 1099511628211L;
            h2 = (h2 ^ Float.floatToRawIntBits(v[k + 2])) * 1099511628211L;
            h3 = (h3 ^ Float.floatToRawIntBits(v[k + 3])) * 1099511628211L;
        }
        for (; k < off + len; k++) {
            h0 = (h0 ^ Float.floatToRawIntBits(v[k])) * 1099511628211L;
        }
        return h0 ^ Long.rotateLeft(h1, 17) ^ Long.rotateLeft(h2, 31) ^ Long.rotateLeft(h3, 47);
    }

    /** Masked per-zone attention pool, writing each zone's vector into {@code out} at {@code off}. */
    /**
     * Attention pool followed by SUM pool, written as two consecutive blocks.
     *
     * <p>{@code ctx} is an optional per-row offset added to every zone's query, or null. Python
     * applies it to the board zones only, not to the library, so callers must match that.
     */
    /** {@code ctxStride}: 0 when one ctx offsets every zone's query (the board), poolDim when each zone has its own
     *  (the library's lib_ctx). */
    private int pool(float[] cards, boolean[] mask, int zones, int slots, float[] query,
                     float[] ctx, int ctxStride, float[] out, int off, Scratch s, boolean lib, float[] slotW) {
        final float scale = (float) (1.0 / Math.sqrt(poolDim));
        // A slot of weight w counts as w copies of its card: + log w on its attention score (softmax weight x w) and
        // x w in the sum pool. For whole w this is the duplicated-slot encoding. The per-card layer-0 path records the
        // attention weight (softmax, so already x w) and the sum weight (l0sw) per entry.
        final int sumOff = off + zones * poolDim;     // the sum block follows the attention block
        final float[] qv = new float[poolDim];
        for (int zi = 0; zi < zones; zi++) {
            // The zone's query, formed once: query + ctx is the same float for every card, so this is the value the
            // per-card loop used to recompute. The dot product below keeps its sequential order (a reduction):
            // exact.
            for (int k = 0; k < poolDim; k++) {
                qv[k] = query[zi * poolDim + k] + (ctx == null ? 0f : ctx[zi * ctxStride + k]);
            }
            for (int ci = 0; ci < slots; ci++) {
                final int slot = zi * slots + ci;
                if (!mask[slot]) {
                    s.scores[ci] = Float.NEGATIVE_INFINITY;
                    continue;
                }
                float d = 0f;
                final int cb = slot * poolDim;
                for (int k = 0; k < poolDim; k++) {
                    d += cards[cb + k] * qv[k];
                }
                s.scores[ci] = d * scale + (slotW == null ? 0f : (float) Math.log(slotW[slot]));
            }
            final float[] a = Arrays.copyOf(s.scores, slots);
            Linalg.softmax(a);                       // all-masked -> all zeros, matching nan_to_num
            Arrays.fill(out, off + zi * poolDim, off + (zi + 1) * poolDim, 0f);
            Arrays.fill(out, sumOff + zi * poolDim, sumOff + (zi + 1) * poolDim, 0f);
            for (int ci = 0; ci < slots; ci++) {
                final int slot = zi * slots + ci;
                if (mask[slot]) {
                    // *** RECORD THE DECOMPOSITION FOR THE PER-CARD LAYER 0. ***
                    // Pooling is a linear combination of the cards and layer 0 is linear, so
                    // W0[:,b] . x_b = sum_c a_c (W0[:,b] . card_c). runTrunk needs the (card, a_c)
                    // pairs to evaluate that sum; this is where they exist. The hash is computed
                    // ONCE per card and reused for the attention and sum blocks, which key the same
                    // card vector under different weight columns.
                    final int e = s.l0n++;
                    s.l0w[e] = a[ci];
                    s.l0sw[e] = slotW == null ? 1f : slotW[slot];
                    s.l0attB[e] = off / poolDim + zi;
                    s.l0sumB[e] = sumOff / poolDim + zi;
                    s.l0off[e] = slot * poolDim;
                    s.l0lib[e] = lib;
                    s.l0key[e] = cardKey(cards, slot * poolDim);
                    // Scaled by the same 1/sqrt(poolDim) the scores use, as in Python, so a
                    // 20-card zone does not reach the first trunk weight an order of magnitude
                    // larger than a 1-card one. (SIMD axpy: per element the same multiply then add.)
                    Linalg.axpy(out, sumOff + zi * poolDim, slotW == null ? scale : scale * slotW[slot], cards,
                            slot * poolDim, poolDim);
                }
                if (a[ci] == 0f) {
                    continue;
                }
                Linalg.axpy(out, off + zi * poolDim, a[ci], cards, slot * poolDim, poolDim);
            }
        }
        return sumOff + zones * poolDim;
    }

    // ------------------------------------------------------------------------------- output heads

    /**
     * The value head for {@code n} trunk inputs at once -- the combat solver's candidate outcomes.
     * The later layers and the head are batched. Exact up to float summation order.
     *
     * @param pre0 n*hidden of ALREADY-COMPUTED layer-0 pre-activations (bias included), or null to
     *             compute layer 0 here from the pooled trunk inputs.
     *
     * <p>*** THE SOLVER'S LAYER 0, PER CARD. *** A cache of whole pooled blocks misses on most
     * board ATTENTION blocks, because the attention query carries a ctx term built from the scalars.
     * Every candidate outcome has different life totals, so ctx moves, so every board attention block
     * changes -- even in zones the combat never touched.
     *
     * <p>Per-card is immune to that: {@code u(c,b)} does not depend on ctx, so a candidate that
     * differs only in life totals reuses every one of them and pays only the re-weighting.
     */
    float[] valueBatch(float[][] xs, int n, Scratch s, float[] pre0) {
        GameSession.haltCheck();
        final float[] out = new float[n];
        if (n == 0) {
            return out;
        }
        if (pre0 != null) {
            // Layer 0 was folded in per candidate at encode time.
            return valueTail(pre0, n, s, out);
        }
        final float[] pre = new float[n * hidden];
        for (int k = 0; k < n; k++) {
            System.arraycopy(trB[0], 0, pre, k * hidden, hidden);
        }
        layer0Blocks(xs, n, pre);
        return valueTail(pre, n, s, out);
    }

    /** Layer 0 for a batch from the pooled trunk inputs, added into {@code pre} (bias already there): per block, one
     *  strided product over the inputs whose block is non-zero. */
    private void layer0Blocks(float[][] xs, int n, float[] pre) {
        final int nBlocks = (numZones + numLibZones) * 2;
        for (int b = 0; b < nBlocks; b++) {
            final int colOff = b * poolDim;
            final List<Integer> live = new ArrayList<>();
            for (int k = 0; k < n; k++) {
                final float[] x = xs[k];
                for (int c = colOff; c < colOff + poolDim; c++) {
                    if (x[c] != 0f) {
                        live.add(k);
                        break;
                    }
                }
            }
            if (live.isEmpty()) {
                continue;                            // an empty zone pools to 0: contributes 0
            }
            final int m = live.size();
            final float[] bx = new float[m * poolDim];
            for (int j = 0; j < m; j++) {
                System.arraycopy(xs[live.get(j)], colOff, bx, j * poolDim, poolDim);
            }
            final float[] d = new float[m * hidden];
            Linalg.matmatStrided(trW[0], trWb[0], hidden, trunkIn, colOff, poolDim, bx, m, null, d);
            for (int j = 0; j < m; j++) {
                final int dst = live.get(j) * hidden;
                for (int i = 0; i < hidden; i++) {
                    pre[dst + i] += d[j * hidden + i];
                }
            }
        }
        // The scalar tail differs per state (life, phase...): computed directly, batched.
        final int tailOff = nBlocks * poolDim;
        final int tail = trunkIn - tailOff;
        if (tail > 0) {
            final float[] tx = new float[n * tail];
            for (int k = 0; k < n; k++) {
                System.arraycopy(xs[k], tailOff, tx, k * tail, tail);
            }
            final float[] d = new float[n * hidden];
            Linalg.matmatStrided(trW[0], trWb[0], hidden, trunkIn, tailOff, tail, tx, n, null, d);
            for (int i = 0; i < n * hidden; i++) {
                pre[i] += d[i];
            }
        }
    }

    /** Everything after layer 0: the later trunk layers, the value head and tanh.
     *  Shared by both layer-0 kernels so there is ONE definition of the rest of the graph. */
    private float[] valueTail(float[] pre, int n, Scratch s, float[] out) {
        Linalg.gelu(pre, 0, n * hidden);
        float[] cur = pre;
        for (int li = 1; li < trW.length; li++) {
            final float[] nxt = new float[n * hidden];
            Linalg.matmat(trW[li], trWb[li], hidden, hidden, cur, n, trB[li], nxt);
            Linalg.gelu(nxt, 0, n * hidden);
            cur = nxt;
        }
        final float[] mid = new float[n * poolDim];
        Linalg.matmat(valW0, valW0b, poolDim, hidden, cur, n, valB0, mid);
        Linalg.gelu(mid, 0, n * poolDim);
        Linalg.matmat(valW2, valW2b, 1, poolDim, mid, n, valB2, out);
        for (int k = 0; k < n; k++) {
            out[k] = (float) Math.tanh(out[k]);
        }
        return out;
    }

    /** *** ENTRIES per block in the layer-0 block memo, and how many share a bucket. ***
     *  The first cut had "16 ways" that were really 16 DIRECT-MAPPED slots: the hash picked one slot and
     *  a different card list landing there evicted it. In the solver, a declaration's ~16 candidate boards
     *  give ~16 different battlefield blocks, and 16 of those hashed into 16 slots evict each other on
     *  birthday odds. A bucket of {@link #L0_MEMO_ASSOC} entries, all compared, LRU within the bucket,
     *  keeps them resident. Size costs HEAP, not per-decision traffic: a decision touches one entry per
     *  block whatever the table size, so a bigger table only changes retention. Both rounded down to
     *  powers of two; assoc is clamped to slots. */
    static final int L0_MEMO_SLOTS =
            Integer.highestOneBit(Math.max(1, 64));
    static final int L0_MEMO_ASSOC = Math.min(L0_MEMO_SLOTS,
            Integer.highestOneBit(Math.max(1, 4)));
    /** Slots per block in the shared per-card table ({@link SharedCardCache}); rounded down to a power of two. */
    static final int SHARED_CARD_CAP =
            Integer.highestOneBit(Math.max(64, 4096));
    static final java.util.concurrent.atomic.AtomicLong L0_MEMO_HITS =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong L0_MEMO_MISSES =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong L0_MEMO_HITS_V =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong L0_MEMO_MISSES_V =
            new java.util.concurrent.atomic.AtomicLong();
    /** Board-zone ATT misses served from the zone's stacked vectors (hit) vs stacks built. */
    static final java.util.concurrent.atomic.AtomicLong L0_STACK_HITS =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong L0_STACK_BUILDS =
            new java.util.concurrent.atomic.AtomicLong();

    static final java.util.concurrent.atomic.AtomicLongArray CARD_HITS =
            new java.util.concurrent.atomic.AtomicLongArray(32);
    static final java.util.concurrent.atomic.AtomicLongArray CARD_MISSES =
            new java.util.concurrent.atomic.AtomicLongArray(32);

    /** Per-block, per-thread memo for {@link #memoBlock}: {@code slots / assoc} buckets of
     *  {@code assoc} entries, LRU within a bucket, arrays reused in place. */
    static final class BlockMemo {
        final int assoc;
        final int setMask;
        final long[] h;
        final int[] n;
        final long[] stamp;
        long clock;
        final long[][] keys;
        final float[][] w;
        final float[][] x;
        final float[][] v;
        /** SUM entries of BOARD zones only: the zone's cards' ATT-block vectors u(c, attB), stacked
         *  n x hidden. stackN = cards it covers; 0 = not built (reset whenever the entry is refilled). */
        final float[][] stack;
        final int[] stackN;

        BlockMemo(int slots, int assoc) {
            this.assoc = assoc;
            this.setMask = slots / assoc - 1;
            h = new long[slots];
            n = new int[slots];
            Arrays.fill(n, -1);                 // -1 = empty: no run has a negative length
            stamp = new long[slots];
            keys = new long[slots][];
            w = new float[slots][];
            x = new float[slots][];
            v = new float[slots][];
            stack = new float[slots][];
            stackN = new int[slots];
        }
    }

    /**
     * *** A PER-CARD TABLE SHARED BY EVERY THREAD. ***
     *
     * <p>Lock-free: an {@link java.util.concurrent.atomic.AtomicReferenceArray} of IMMUTABLE entries,
     * two ways per key. Readers never block; a writer publishes a whole entry in one volatile store,
     * so a reader sees either the old entry or the new one, never a half-written one. Races are
     * harmless because the stored value is a pure function of the verified 512-float card row --
     * whichever thread computed it produced the same bits -- so eviction order and interleaving can
     * change hit rates but never a number.
     */
    static final class SharedCardCache {
        static final class Entry {
            final long key;
            final float[] x;
            final float[] v;

            Entry(long key, float[] x, float[] v) {
                this.key = key;
                this.x = x;
                this.v = v;
            }
        }

        private final java.util.concurrent.atomic.AtomicReferenceArray<Entry> t;
        private final int mask;

        SharedCardCache(int cap) {
            this.t = new java.util.concurrent.atomic.AtomicReferenceArray<>(cap);
            this.mask = cap - 1;
        }

        private int idx(long key) {
            return (int) (key ^ (key >>> 29)) & mask;
        }

        private static boolean same(Entry e, long key, float[] src, int off, int len) {
            if (e == null || e.key != key) {
                return false;
            }
            // Arrays.equals compares floatToIntBits (canonical NaN) rather than raw bits: two NaN payloads match,
            // and a NaN input yields a NaN value either way, so a hit is still the value a recompute would give.
            return java.util.Arrays.equals(e.x, 0, len, src, off, off + len);
        }

        float[] get(long key, float[] src, int off, int len) {
            final int i = idx(key);
            Entry e = t.get(i);
            if (same(e, key, src, off, len)) {
                return e.v;
            }
            e = t.get(i ^ 1);
            return same(e, key, src, off, len) ? e.v : null;
        }

        void put(long key, float[] src, int off, int len, float[] v) {
            final Entry ne = new Entry(key, Arrays.copyOfRange(src, off, off + len), v);
            final int i = idx(key);
            final Entry a = t.get(i);
            if (a == null || a.key == key) {
                t.set(i, ne);
                return;
            }
            final Entry b = t.get(i ^ 1);
            if (b == null || b.key == key) {
                t.set(i ^ 1, ne);
                return;
            }
            t.set(((key >>> 17) & 1L) == 0L ? i : (i ^ 1), ne);   // both taken: evict one, by the key
        }
    }

    float value(Scratch s) {
        if (s.gpuLogitValid) {
            return (float) Math.tanh(s.gpuLogit);
        }
        final float[] mid = new float[poolDim];
        Linalg.matvec(valW0, valW0b, poolDim, hidden, s.hidden,
                valB0, mid);
        Linalg.gelu(mid);
        final float[] v = new float[1];
        Linalg.matvec(valW2, valW2b, 1, poolDim, mid,
                valB2, v);
        return (float) Math.tanh(v[0]);
    }

    // ------------------------------------------------------- graph B: once per candidate action

    /**
     * Fold the trunk's contribution to the candidate scorer in once.
     *
     * <p>Must be called after {@link #encode} and before {@link #scoreCandidate}. This is the split
     * that makes per-candidate scoring affordable -- see {@link Linalg#matvecStrided}.
     */
    void beginCandidates(Scratch s) {
        Linalg.matvecStrided(candW0, candW0b, poolDim, candIn, 0, hidden,
                s.hidden, candB0, s.candHiddenPart);
    }

    /**
     * Score one candidate. {@code primaryIdx}/{@code secondaryIdx} are embedding rows;
     * {@code secondaryIsPlayer} substitutes the learned self/opponent target embedding instead.
     *
     * <p>*** THE FIRST LAYER IS FOUR INDEPENDENT COLUMN BLOCKS, AND THREE OF THEM REPEAT. ***
     * Its input is [hidden 512 | primary entity 449 | secondary entity 449 | owned | is_player],
     * so the dot product splits by block and each block can be cached on its own terms:
     *
     * <ul>
     *   <li>the HIDDEN block is identical for every candidate at this decision -- folded in once by
     *       {@link #beginCandidates}, which is the two-graph split;</li>
     *   <li>each ENTITY block is a pure function of (identity, features), so it is memoised. The
     *       same card is offered as a candidate turn after turn, and a target's features change far
     *       more slowly than the candidate list does;</li>
     *   <li>only the two FLAG columns are genuinely per-candidate, and they are two multiplies.</li>
     * </ul>
     *
     * <p>Splitting the dot product reassociates the additions -- the same class of change as the
     * SIMD reduction itself, and bounded by the same parity guard, which held at 2.6e-08 across it.
     */
    float scoreCandidate(Scratch s, int primaryIdx, float[] primaryFeat, int primaryFeatOff,
                         int secondaryIdx, float[] secondaryFeat, int secondaryFeatOff,
                         boolean secondaryIsPlayer, boolean secondaryOwned,
                         float[] candFeat, int candFeatOff) {
        return scoreCandidate(s, primaryIdx, primaryFeat, primaryFeatOff, secondaryIdx, secondaryFeat, secondaryFeatOff,
                secondaryIsPlayer, secondaryOwned, candFeat, candFeatOff, null);
    }

    /** targetVec: the target's slotVector, or null when the target is a player / occupies no slot (a zero vector). */
    float scoreCandidate(Scratch s, int primaryIdx, float[] primaryFeat, int primaryFeatOff,
                         int secondaryIdx, float[] secondaryFeat, int secondaryFeatOff,
                         boolean secondaryIsPlayer, boolean secondaryOwned,
                         float[] candFeat, int candFeatOff, float[] targetVec) {
        GameSession.haltCheck();
        // candHiddenPart already carries the layer's bias (beginCandidates passes candB0).
        System.arraycopy(s.candHiddenPart, 0, s.candMid, 0, poolDim);

        // --- primary entity ---
        final int pKey = entityKey(primaryIdx);
        if (!s.candPrimaryMemo.get(pKey, primaryFeat, primaryFeatOff, s.candBlock, 0)) {
            matrix.row(primaryIdx, s.candEntity, 0);
            System.arraycopy(primaryFeat, primaryFeatOff, s.candEntity, cardDim, cardFeat);
            Linalg.matvecStrided(candW0, candW0b, poolDim, candIn, hidden, entityDim, s.candEntity, null,
                    s.candBlock);
            s.candPrimaryMemo.put(pKey, primaryFeat, primaryFeatOff, s.candBlock, 0);
        }
        Linalg.addInto(s.candMid, s.candBlock);

        // --- secondary entity: a card, or one of the two abstract player targets ---
        final int sKey = secondaryIsPlayer ? playerKey(secondaryOwned) : entityKey(secondaryIdx);
        if (!s.candSecondaryMemo.get(sKey, secondaryFeat, secondaryFeatOff, s.candBlock, 0)) {
            if (secondaryIsPlayer) {
                final float[] t = w.get(secondaryOwned ? "self_target_embed"
                                                       : "opponent_target_embed");
                System.arraycopy(t, 0, s.candEntity, 0, cardDim);
            } else {
                matrix.row(secondaryIdx, s.candEntity, 0);
            }
            System.arraycopy(secondaryFeat, secondaryFeatOff, s.candEntity, cardDim, cardFeat);
            Linalg.matvecStrided(candW0, candW0b, poolDim, candIn, hidden + entityDim, entityDim,
                    s.candEntity, null, s.candBlock);
            s.candSecondaryMemo.put(sKey, secondaryFeat, secondaryFeatOff, s.candBlock, 0);
        }
        Linalg.addInto(s.candMid, s.candBlock);

        // --- the two flag columns ---
        final int flagCol = hidden + 2 * entityDim;
        if (secondaryOwned) {
            for (int i = 0; i < poolDim; i++) {
                s.candMid[i] += candW0At(i * candIn + flagCol);
            }
        }
        if (secondaryIsPlayer) {
            for (int i = 0; i < poolDim; i++) {
                s.candMid[i] += candW0At(i * candIn + flagCol + 1);
            }
        }

        // --- the action feature block ---
        // NOT memoised, and that is deliberate rather than an omission: unlike an entity, which is
        // the same card turn after turn, these features describe THIS option in THIS decision and
        // repeat far less. Measure before caching it.
        if (candFeatDim > 0) {
            if (candFeat == null) {
                throw new IllegalArgumentException("this net was trained with " + candFeatDim
                        + " per-candidate action features and none were supplied. Passing zeros "
                        + "instead would score plausibly and wrongly -- see "
                        + "conditioning-omission-is-the-top-bug-class.");
            }
            // *** SPARSE, BECAUSE THE BLOCK IS MOSTLY ZEROS BY CONSTRUCTION. ***
            // It is three one-hots (ApiType, source zone, option class) plus a handful of small
            // cost numbers: a few non-zeros in a few hundred slots, so a dense pass does almost all
            // of its multiply-adds on zeros.
            //
            // Skipping zeros is EXACT -- a zero contributes nothing to a dot product -- so this is
            // not an approximation and parity is unaffected. It is also cheaper on MEMORY, which is
            // the part I first got backwards: a row spans many cache lines, and a few scattered
            // non-zeros touch only a few of them. Fewer MACs and fewer lines.
            //
            // Gathered once per candidate, then applied row by row, so each output row walks its
            // own contiguous span of the weight matrix rather than striding down a column.
            int nnz = 0;
            for (int j = 0; j < candFeatDim; j++) {
                final float v = candFeat[candFeatOff + j];
                if (v != 0f) {
                    s.actIdx[nnz] = j;
                    s.actVal[nnz] = v;
                    nnz++;
                }
            }
            if (nnz > 0) {
                final int colBase = flagCol + 2;
                for (int i = 0; i < poolDim; i++) {
                    final int rowBase = i * candIn + colBase;
                    float acc = 0f;
                    for (int k = 0; k < nnz; k++) {
                        acc += s.actVal[k] * candW0At(rowBase + s.actIdx[k]);
                    }
                    s.candMid[i] += acc;
                }
            }
        }

        // the target's slot after message passing, added to the first layer like every other part of the input
        if (tsW != null && targetVec != null) {
            final float[] t = new float[poolDim];
            Linalg.matvec(tsW, poolDim, poolDim, targetVec, null, t);
            Linalg.addInto(s.candMid, t);
        }

        Linalg.gelu(s.candMid);
        final float[] o = new float[1];
        Linalg.matvec(candW2, candW2b, 1, poolDim, s.candMid, candB2, o);
        return o[0];
    }

    /** The net in {@code weightsFile} over {@code matrixFile}; on the GPU under -Daz.gpu. */
    static Net load(Path weightsFile, Path matrixFile, String expectLayoutHash,
                    String indexMatrixSig) throws IOException {
        return load(weightsFile, matrixFile, expectLayoutHash, indexMatrixSig, null);
    }

    /** {@link #load}, the matrix carrying the censored rows of {@code censorRows} (CensorRows) when it is not null. */
    static Net load(Path weightsFile, Path matrixFile, String expectLayoutHash,
                    String indexMatrixSig, Path censorRows) throws IOException {
        CardMatrix m = CardMatrix.load(matrixFile);
        m.requirePairedWith(indexMatrixSig);
        if (censorRows != null) {
            if (GpuClient.ON) {
                throw new IllegalStateException("the pilot's censored judge rows (solver_censor.bin) are rows the GPU path does"
                        + " not gather: run it with gpu off");
            }
            m = CensorRows.attach(censorRows, m);
        }
        final Weights weights = Weights.load(weightsFile);
        weights.requireCompatible(expectLayoutHash, m.sig());
        final Net net = new Net(weights, m);
        if (GpuClient.ON && TWIN_ONLY) {
            throw new IllegalStateException("-Daz.twinonly releases the fp32 layers the GPU path uploads: "
                    + "run it with -Daz.gpu=0");
        }
        if (GpuClient.ON && m.storedRows() != m.rows()) {
            // The GPU gathers its per-card tables by GLOBAL row; a kept subset stores them compacted.
            throw new IllegalStateException("-Daz.cardsets keeps a card subset, which the GPU path cannot index: "
                    + "run it with -Daz.gpu=0");
        }
        if (GpuClient.ON) {
            final GpuNetJ.Spec sp = net.gpuSpec();
            net.gpu = GpuNetJ.acquire(digest(weightsFile) + ":" + m.sig(), sp, GpuClient.torchLib());
            System.out.println("GPU NET: " + weightsFile.getFileName() + " on the GPU (lanes " + GpuNetJ.LANES
                    + (GpuClient.CHECK ? ", gpucheck: the CPU forward also runs and is compared)" : ")")
                    + " shapes: pool " + sp.pool() + " hidden " + sp.hidden() + " trunkIn " + sp.trunkIn() + " trunk layers "
                    + sp.trW().length + " cardFeat " + sp.cardFeat() + " zones " + sp.zones() + "x" + ZoneEncode.MAX_CARDS
                    + " lib " + sp.libZones() + "x" + sp.libCards() + " scalars " + sp.scalarDim() + " edges " + sp.hasEdges());
        }
        return net;
    }

    /** The GPU server's id for this net (-Daz.gpu), or -1: every forward runs here. */
    GpuNetJ gpu;
    private boolean gpuReleased;

    /** This net is done with its GPU instance (the batch that loaded it is over); idempotent. */
    synchronized void releaseGpu() {
        if (gpu != null && !gpuReleased) {
            gpuReleased = true;
            GpuNetJ.release(gpu);
        }
    }

    private static String digest(Path f) throws IOException {
        try {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            try (java.io.InputStream in = java.nio.file.Files.newInputStream(f)) {
                final byte[] buf = new byte[1 << 20];
                for (int r; (r = in.read(buf)) > 0; ) {
                    md.update(buf, 0, r);
                }
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    boolean onGpu() {
        return gpu != null;
    }

    private GpuNetJ.Spec gpuSpec() {
        return new GpuNetJ.Spec(cardDim, cardFeat, poolDim, hidden, trunkIn, numZones, numLibZones, MAX_LIB_CARDS,
                scalarDim, hasEdges, numRel, emptyCard, cardProjStatic, embL1, cpW0, cpB0, cpW2, cpB2, edgeW, edgeRel,
                zoneQ, libQ, queryCtx, libCtx, trW, trB, valW0, valB0, valW2, valB2);
    }
}
