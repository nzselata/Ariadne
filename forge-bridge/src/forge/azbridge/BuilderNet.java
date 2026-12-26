package forge.azbridge;

import java.util.ArrayList;
import java.util.List;

/**
 * The deckbuilder: {@code mtg_deckbuild.net.DeckBuilderNet}, in Java.
 *
 * <p>The SECOND net in the draft pod, and deliberately the same {@link SetPolicyNet} core as
 * {@link DraftNet} with a different number of pools -- deck / pool / meta / format (ctx = 4d)
 * against the drafter's deck / pack / format (3d). What the builder does NOT have is the drafter's
 * per-card conditioning: no rank FiLM, no recency, no pick sequence. It is the simpler of the two,
 * which is why the shared core was written parameterised by pool count in the first place.
 *
 * <p>*** THE DECK VIEW AND THE POOL VIEW ARE THE SAME TOKENS. ***
 * {@code PoolEncoder.state_batch} hands the identical (static, counts, limits) to both; they
 * differ only in which slots each POOLS -- {@code counts > 0} for the deck, {@code limits > 0} for
 * the pool -- and in having separate attention weights, because "what I have built" and "what is
 * available" are different questions about the same cards. So tokens are constructed ONCE per step
 * and pooled twice.
 *
 * <p>*** THE METAGAME CONTEXT IS CUT: ctx = 3d. ***
 * {@code meta_ctx} is the expected FIELD of opponent decks -- each gauntlet deck through the shared
 * deck encoder, then meta-pooled. It is genuinely unavailable in a pod: all eight seats build
 * SIMULTANEOUSLY from pools drafted moments earlier, so no opponent deck exists at build time. It
 * has also never been populated anywhere in this project ({@code encode_meta} has zero call sites),
 * so carrying it meant a permanently-zero quarter of ctx_dim in the query and value heads plus a
 * pool receiving no gradient. Exported with {@code use_meta=False}; the flag survives in Python for
 * CONSTRUCTED, where a gauntlet is real.
 *
 * <p>*** AND THE DECODE IS SAMPLED, WHICH IS NOT THE PRODUCTION RULE. ***
 * The shipped builder decodes "proportional" -- a deterministic largest-remainder rule that has no
 * behaviour distribution at all. R-NaD's importance ratio is pi/mu, so the behaviour policy must be
 * something we can evaluate: {@link NetBuilder} samples from the per-step softmax and records the
 * chosen card's probability. That is a real difference from the production builder and it is
 * forced, not preferred. Sampling is also what "proportional" was built to IMITATE at lower
 * variance (its own note: "same expected composition as sampling"), so it does not reintroduce the
 * over-landing that argmax has.
 */
final class BuilderNet {
    static final int SKILL_FEATS = 4;

    /** Conditioning slots, in the order {@link SetPolicyNet#score} consumes them. */
    static final int C_SKILL = 0;
    static final int C_EVENT = 1;
    /** The between-games REBUILD context ({@code board_proj}), present only in a net trained with it. */
    static final int C_BOARD = 2;
    /** [opp W,U,B,R,G as known, won the previous game, game 3 is next, skill bucket]: DeckBuilderNet.BOARD_CTX. */
    static final int BOARD_CTX = 8;
    /** No land count: the spell net was trained without DeckBuilderNet.land_proj, or this is not a spell query. */
    static final float NO_LAND_COUNT = Float.NaN;

    /** Pool slots. There is no META slot; see the class comment. */
    static final int P_DECK = 0;
    static final int P_POOL = 1;
    static final int P_FORMAT = 2;
    static final int N_POOLS = 3;

    /** Parity-harness ONLY; an instance field, never a system property. See {@link DraftNet}. */
    String defect = "";

    /** The blob this net was built from: the GPU path (GpuBuilderJ) reads the same weights from it. Set by the loader. */
    private BuilderNetLoader source;

    void setSource(BuilderNetLoader l) {
        source = l;
    }

    BuilderNetLoader source() {
        return source;
    }

    private boolean bad(String name) {
        return defect.equals(name);
    }

    private final SetPolicyNet core;
    private final int dModel;
    private final int staticDim;
    private final boolean hasBoard;
    /** The sideboard path (DeckBuilderNet.opp_proj, sb_head); see {@link #sideboard}. */
    private final SetPolicyNet.Mlp oppProj;
    private final SetPolicyNet.Mlp sbHead;
    /** DeckBuilderNet.sb_wwd_proj: the sideboard path's per-card value input, or null in a net trained without it. */
    private final SetPolicyNet.Mlp sbWwdProj;
    /** DeckBuilderNet.SB_WWD: per card [within-set win-when-drawn z, missing flag]. */
    static final int SB_WWD = 2;
    /**
     * DeckBuilderNet.mana_feat_proj: the MANA net's per-land input (the mana teacher's facts for the deck being built,
     * ManaSim: delta mana spent, delta life, enters tapped, restricted), added to each slot's CANDIDATE token after the
     * deck and pool views are taken -- Python's {@code pool_tokens + mana_feat_proj(mana_feats)} for the main logits and
     * the pick residual. Null in a net without it. Set by the loader.
     */
    private SetPolicyNet.Mlp manaFeatProj;

    void setManaFeatProj(SetPolicyNet.Mlp m) {
        manaFeatProj = m;
    }

    /** The net reads the mana teacher's per-land facts ({@code mana_feat_proj}). */
    boolean hasManaFeat() {
        return manaFeatProj != null;
    }
    /** The residual pick scorer on the build logits ({@link SetPolicyNet.PickHead}), or null: off or absent. */
    private final SetPolicyNet.PickHead pick;
    private final boolean hasLand;
    private final float landCentre;
    private final float landUnit;
    private final SetPolicyNet.Mlp landHead;
    private final int landHeadMin;
    /** DeckBuilderNet.SB_CTX: [opp W,U,B,R,G as known, won the previous game, game 3 is next, skill bucket]. */
    static final int SB_CTX = 8;
    /** DeckBuilderNet.field_pool and field_proj: the expected field, read by the sideboard query only; null in a net
     *  trained without it. */
    private SetPool fieldPool;
    private SetPolicyNet.Mlp fieldProj;

    void setField(SetPool pool, SetPolicyNet.Mlp proj) {
        this.fieldPool = pool;
        this.fieldProj = proj;
    }

    /** The sideboard query reads the expected field (DeckBuilderNet.field_pool / field_proj). */
    boolean hasField() {
        return fieldPool != null;
    }

    /**
     * One deck as the shared deck encoder sees it (DeckBuilderNet.encode_deck): its cards' tokens, pooled by the DECK
     * pool -- the same computation as the deck view of {@link #forward}, for a deck of the field.
     */
    float[] deckVector(float[] statics, float[] counts, float[] limits, int slots, Scratch s) {
        int n = 0;
        for (int i = 0; i < slots; i++) {
            if (counts[i] > 0f) {
                core.token(statics, i * staticDim, counts[i], limits[i], s.tok, n * dModel, s.net);
                n++;
            }
        }
        final float[] out = new float[dModel];
        core.pool(P_DECK, s.tok, n, out, s.poolScratch);
        return out;
    }

    /** The field (DeckBuilderNet.encode_field): {@code k} deck vectors, row after row, pooled into one. */
    float[] fieldContext(float[] deckVecs, int k, Scratch s) {
        if (fieldPool == null) {
            throw new IllegalStateException("this builder's sideboard query does not read a field");
        }
        final float[] out = new float[dModel];
        fieldPool.pool(deckVecs, k, out, s.poolScratch);
        return out;
    }

    BuilderNet(SetPolicyNet core, boolean hasBoard) {
        this(core, hasBoard, null, null, null);
    }

    BuilderNet(SetPolicyNet core, boolean hasBoard, SetPolicyNet.Mlp oppProj, SetPolicyNet.Mlp sbHead,
               SetPolicyNet.Mlp sbWwdProj) {
        this(core, hasBoard, oppProj, sbHead, sbWwdProj, null);
    }

    BuilderNet(SetPolicyNet core, boolean hasBoard, SetPolicyNet.Mlp oppProj, SetPolicyNet.Mlp sbHead,
               SetPolicyNet.Mlp sbWwdProj, SetPolicyNet.PickHead pick) {
        this(core, hasBoard, oppProj, sbHead, sbWwdProj, pick, false, 0f, 1f, null, 0);
    }

    /**
     * {@code hasLand}: the LAST conditioning module is DeckBuilderNet.land_proj, fed (L - centre) / unit -- the land
     * count a constructed spell fill is built for. {@code landHead}: DeckBuilderNet.land_count_head, one logit per land
     * count from {@code landHeadMin}, read from the final context (see {@link #landCountLogits}).
     */
    BuilderNet(SetPolicyNet core, boolean hasBoard, SetPolicyNet.Mlp oppProj, SetPolicyNet.Mlp sbHead,
               SetPolicyNet.Mlp sbWwdProj, SetPolicyNet.PickHead pick, boolean hasLand, float landCentre,
               float landUnit, SetPolicyNet.Mlp landHead, int landHeadMin) {
        this.hasLand = hasLand;
        this.landCentre = landCentre;
        this.landUnit = landUnit;
        this.landHead = landHead;
        this.landHeadMin = landHeadMin;
        this.core = core;
        this.pick = pick;
        this.hasBoard = hasBoard;
        this.oppProj = oppProj;
        this.sbHead = sbHead;
        this.sbWwdProj = sbWwdProj;
        this.dModel = core.dModel();
        this.staticDim = core.staticDim();
        if (core.nPools() != N_POOLS) {
            throw new IllegalArgumentException("DeckBuilderNet pools deck/pool/format = " + N_POOLS
                    + " with the metagame context cut, got " + core.nPools());
        }
    }

    int dModel() {
        return dModel;
    }

    /** Whether this net carries the between-games rebuild context, {@code board_proj}. */
    boolean hasBoard() {
        return hasBoard;
    }

    /** Whether this spell net reads the land count it builds for (DeckBuilderNet.land_proj). */
    boolean hasLand() {
        return hasLand;
    }

    /** Whether this land net decides the count with its categorical head (DeckBuilderNet.land_count_head). */
    boolean hasLandHead() {
        return landHead != null;
    }

    /** The land count of the head's first logit. */
    int landHeadMin() {
        return landHeadMin;
    }

    /** How many land counts the head scores, from {@link #landHeadMin}. */
    int landHeadCounts() {
        return landHead == null ? 0 : landHead.b.out;
    }

    /**
     * The categorical land-count logits at the state of the LAST {@link #forward} on this scratch (its final context),
     * into {@code out} (length {@link #landHeadCounts}).
     */
    void landCountLogits(Scratch s, float[] out) {
        if (landHead == null) {
            throw new IllegalStateException("this builder has no land-count head");
        }
        landHead.apply(s.net.ctx, s.landHid, out);
    }

    int staticDim() {
        return staticDim;
    }

    /** Whether the residual pick scorer is part of this net's function (the blob's pick_on). */
    boolean hasPickHead() {
        return pick != null;
    }

    /** Pool the whole format once; see {@link DraftNet#poolFormat}. */
    float[] poolFormat(float[] statics, int n, Scratch s) {
        for (int i = 0; i < n; i++) {
            core.formatToken(statics, i * staticDim, s.fmtTok, i * dModel, s.net);
        }
        final float[] out = new float[dModel];
        core.pool(P_FORMAT, s.fmtTok, n, out, s.poolScratch);
        return out;
    }

    /**
     * One build step.
     *
     * @param statics  (slots * staticDim) the shared candidate universe
     * @param counts   (slots) copies already placed
     * @param limits   (slots) copy cap; 0 means "not in this seat's pool"
     * @param slots    size of the shared axis
     * @param logits   (slots) destination; ILLEGAL SLOTS ARE LEFT UNTOUCHED, see below
     * @param legal    (slots) filled with the legality mask this step used
     * @return the value head's scalar
     */
    float forward(float[] statics, float[] counts, float[] limits, int slots,
                  float[] formatCtx, float skill, float isTraditional,
                  float[] logits, boolean[] legal, Scratch s) {
        return forward(statics, counts, limits, slots, formatCtx, skill, isTraditional, null, logits, legal, s);
    }

    /**
     * As above, with the between-games rebuild context. {@code board} null is GAME 1: the module is ABSENT, which
     * is exactly Python's forward without {@code board_ctx}. A non-null board on a net without the module is
     * refused -- it would be dropped, and a rebuild that silently ignores what game 1 showed looks like a
     * decision to keep the deck.
     */
    float forward(float[] statics, float[] counts, float[] limits, int slots,
                  float[] formatCtx, float skill, float isTraditional, float[] board,
                  float[] logits, boolean[] legal, Scratch s) {
        return forward(statics, counts, limits, slots, formatCtx, skill, isTraditional, board, NO_LAND_COUNT, logits,
                legal, s);
    }

    /**
     * As above, with the land count the spells are built for ({@link #NO_LAND_COUNT} = none). Passed exactly when the
     * net reads it, as Python refuses otherwise: a spell net trained with the count and served without it builds for a
     * land count nobody chose.
     */
    float forward(float[] statics, float[] counts, float[] limits, int slots,
                  float[] formatCtx, float skill, float isTraditional, float[] board, float landCount,
                  float[] logits, boolean[] legal, Scratch s) {
        return forward(statics, counts, limits, slots, formatCtx, skill, isTraditional, board, landCount, null, logits,
                legal, s);
    }

    /**
     * As above, with the mana teacher's per-land facts ({@code slots * ManaSim.FEATS}, row-major), passed exactly when
     * the net reads them: a mana net trained with them and served without them scores every land as if the deck's
     * spells said nothing about it.
     */
    float forward(float[] statics, float[] counts, float[] limits, int slots,
                  float[] formatCtx, float skill, float isTraditional, float[] board, float landCount, float[] manaFeat,
                  float[] logits, boolean[] legal, Scratch s) {
        // facts on a net without the input would be dropped silently: refused. A net WITH the input and no facts is the
        // sideboard query's main logits (Python's forward with return_sideboard); the build query's caller
        // (NetBuilder.manaForward) refuses to query such a net without them.
        if (manaFeat != null && manaFeatProj == null) {
            throw new IllegalArgumentException("mana teacher facts were passed to a builder without mana_feat_proj");
        }
        if (Float.isNaN(landCount) == hasLand) {
            throw new IllegalArgumentException(hasLand ? "this spell net reads the land count and was handed none"
                    : "a land count was passed to a builder without land_proj");
        }
        if (board != null && !hasBoard) {
            throw new IllegalArgumentException("a rebuild context was passed to a builder without board_proj");
        }
        if (formatCtx == null) {
            throw new IllegalArgumentException("the builder's format context is required. Python "
                    + "would silently use ZEROS, which is a different function -- the same default "
                    + "that made six probe tools evaluate the wrong net.");
        }
        // Tokens once; the deck view and the pool view read the same ones.
        for (int i = 0; i < slots; i++) {
            core.token(statics, i * staticDim, counts[i], limits[i], s.tok, i * dModel, s.net);
        }
        // Compact each view to its valid slots -- Java expresses a mask by passing the real rows.
        int deckN = 0;
        int poolN = 0;
        for (int i = 0; i < slots; i++) {
            if (counts[i] > 0f || bad("deck_all_slots")) {
                System.arraycopy(s.tok, i * dModel, s.deckTok, deckN * dModel, dModel);
                deckN++;
            }
            if (limits[i] > 0f || bad("pool_all_slots")) {
                System.arraycopy(s.tok, i * dModel, s.poolTok, poolN * dModel, dModel);
                poolN++;
            }
            legal[i] = limits[i] - counts[i] > 0f && limits[i] > 0f;
        }

        s.sets[P_DECK] = bad("swap_pools") ? s.poolTok : s.deckTok;
        s.sets[P_POOL] = bad("swap_pools") ? s.deckTok : s.poolTok;
        s.sets[P_FORMAT] = s.tok;           // unread: the format context is supplied pre-pooled
        s.sizes[P_DECK] = bad("swap_pools") ? poolN : deckN;
        s.sizes[P_POOL] = bad("swap_pools") ? deckN : poolN;
        s.sizes[P_FORMAT] = 0;
        s.cached[P_DECK] = null;
        s.cached[P_POOL] = null;
        s.cached[P_FORMAT] = formatCtx;

        DraftNet.skillFeatures(skill, s.skillFeat);
        s.eventFeat[0] = isTraditional;
        s.cond[C_SKILL] = bad("no_skill") ? SetPolicyNet.ABSENT : s.skillFeat;
        s.cond[C_EVENT] = bad("no_event") ? SetPolicyNet.ABSENT : s.eventFeat;
        if (hasBoard) {
            s.cond[C_BOARD] = board == null || bad("no_board") ? SetPolicyNet.ABSENT : board;
        }
        if (hasLand) {
            s.landFeat[0] = (landCount - landCentre) / landUnit;
            s.cond[hasBoard ? C_BOARD + 1 : C_BOARD] = bad("no_land") ? SetPolicyNet.ABSENT : s.landFeat;
        }

        if (manaFeat != null) {
            // after the deck and pool views were copied out: only the CANDIDATE tokens read the facts
            for (int i = 0; i < slots; i++) {
                System.arraycopy(manaFeat, i * ManaSim.FEATS, s.mfIn, 0, ManaSim.FEATS);
                manaFeatProj.apply(s.mfIn, s.mfHid, s.mfTok);
                for (int k = 0; k < dModel; k++) {
                    s.tok[i * dModel + k] += s.mfTok[k];
                }
            }
        }
        // *** THE CANDIDATES ARE THE POOL TOKENS, ALL `slots` OF THEM. ***
        // Python scores every slot and masks the illegal ones to -inf. Java scores every slot too
        // and hands back the mask, so the CALLER applies it -- because the caller is also what
        // samples, and a -inf that has to survive a softmax is a worse contract than a boolean.
        final float v = core.score(s.sets, s.sizes, s.cached, s.cond, s.tok, slots, logits, s.net);
        if (pick != null && !bad("no_pick")) {
            // Python adds the residual to every slot and then masks the illegal ones; their logits are never read
            // here (the caller samples among legal slots), so only the legal ones pay for it.
            pick.add(s.net.ctx, s.tok, slots, legal, logits, s.pick, bad("pick_order"));
        }
        return v;
    }

    /**
     * SIDEBOARDING between games: DeckBuilderNet(return_sideboard=True). {@code counts} is the deck being boarded and
     * {@code limits} the pool, so every card's token carries whether it is in the deck and how many spares the pool
     * holds; the context is the same one {@link #forward} builds (deck, pool, format, skill, event), plus
     * {@code opp_proj(opp)}; {@code sb_head} turns it into a bring-in and a take-out query, each dotted with every
     * slot's token. Both logit arrays are filled for EVERY slot; which moves are possible is the caller's (a spare
     * copy to bring in, a copy in the deck to take out).
     */
    void sideboard(float[] statics, float[] counts, float[] limits, int slots, float[] formatCtx, float skill,
                   float isTraditional, float[] opp, float[] wwd, float[] inLogits, float[] outLogits, Scratch s) {
        sideboard(statics, counts, limits, slots, formatCtx, skill, isTraditional, NO_LAND_COUNT, opp, wwd, null,
                inLogits, outLogits, s);
    }

    /**
     * As above, for any query of the sideboard path: {@code landCount} as {@link #forward} takes it (a spell net that
     * reads the land count needs it here too), {@code opp} null = no opponent (Python's opp_colors=None: opp_proj is not
     * applied at all), and {@code fieldCtx} ({@link #fieldContext}) the expected field, passed exactly when the net
     * reads one -- the constructed 15's query is (land count, no opponent, the field).
     */
    void sideboard(float[] statics, float[] counts, float[] limits, int slots, float[] formatCtx, float skill,
                   float isTraditional, float landCount, float[] opp, float[] wwd, float[] fieldCtx,
                   float[] inLogits, float[] outLogits, Scratch s) {
        if ((fieldPool != null) != (fieldCtx != null)) {
            throw new IllegalArgumentException(fieldPool != null
                    ? "this sideboard query reads the field and was handed none"
                    : "a field was passed to a sideboard query trained without one");
        }
        if ((sbWwdProj != null) != (wwd != null)) {
            throw new IllegalArgumentException(sbWwdProj != null
                    ? "this sideboard head reads a per-card value input and was handed none"
                    : "a per-card value input was passed to a sideboard head trained without one");
        }
        if (wwd != null && wwd.length < slots * SB_WWD) {
            throw new IllegalArgumentException("the value input needs " + SB_WWD + " features per slot");
        }
        if (oppProj == null || sbHead == null) {
            throw new IllegalStateException("this builder was loaded without its sideboard head");
        }
        if (opp != null && opp.length != SB_CTX) {
            throw new IllegalArgumentException("the sideboard context has " + SB_CTX + " features");
        }
        forward(statics, counts, limits, slots, formatCtx, skill, isTraditional, null, landCount, s.sbScratchLogits,
                s.sbScratchLegal, s);
        final int ctxDim = s.net.ctx.length;
        System.arraycopy(s.net.ctx, 0, s.sbCtx, 0, ctxDim);
        if (opp != null && !bad("no_opp")) {
            oppProj.apply(opp, s.sbHid, s.sbOpp);
            for (int i = 0; i < ctxDim; i++) {
                s.sbCtx[i] += s.sbOpp[i];
            }
        }
        if (fieldCtx != null && !bad("no_field")) {
            fieldProj.apply(fieldCtx, s.sbHid, s.sbOpp);
            for (int i = 0; i < ctxDim; i++) {
                s.sbCtx[i] += s.sbOpp[i];
            }
        }
        sbHead.apply(s.sbCtx, s.sbHid, s.sbQ);
        final float scale = (float) (1.0 / Math.sqrt(dModel));
        for (int p = 0; p < slots; p++) {
            float di = 0f;
            float dout = 0f;
            final int o = p * dModel;
            if (sbWwdProj != null && !bad("no_sbwwd")) {
                // The value input shifts only the tokens the sideboard queries score (Python: sb_tok).
                s.sbWIn[0] = wwd[p * SB_WWD];
                s.sbWIn[1] = wwd[p * SB_WWD + 1];
                sbWwdProj.apply(s.sbWIn, s.sbHid, s.sbWTok);
                for (int i = 0; i < dModel; i++) {
                    final float t = s.tok[o + i] + s.sbWTok[i];
                    di += s.sbQ[i] * t;
                    dout += s.sbQ[dModel + i] * t;
                }
                inLogits[p] = di * scale;
                outLogits[p] = dout * scale;
                continue;
            }
            for (int i = 0; i < dModel; i++) {
                di += s.sbQ[i] * s.tok[o + i];
                dout += s.sbQ[dModel + i] * s.tok[o + i];
            }
            inLogits[p] = di * scale;
            outLogits[p] = dout * scale;
        }
    }

    boolean hasSideboard() {
        return oppProj != null && sbHead != null;
    }

    /** The sideboard head reads a per-card value input ({@code sb_wwd_proj}). */
    boolean hasSbWwd() {
        return sbWwdProj != null;
    }

    Scratch scratch(int maxSlots, int maxFormat) {
        return new Scratch(this, maxSlots, maxFormat);
    }

    static final class Scratch {
        final SetPolicyNet.Scratch net;
        final SetPool.Scratch poolScratch;
        final float[] tok;
        final float[] deckTok;
        final float[] poolTok;
        final float[] fmtTok;
        final float[] skillFeat;
        final float[] eventFeat;
        final float[] mfIn = new float[ManaSim.FEATS];
        final float[] mfHid;
        final float[] mfTok;
        final float[][] sets = new float[N_POOLS][];
        final float[][] cached = new float[N_POOLS][];
        final float[][] cond;
        final int[] sizes = new int[N_POOLS];

        Scratch(BuilderNet n, int maxSlots, int maxFormat) {
            final int d = n.dModel;
            final int widest = Math.max(maxSlots, maxFormat);
            net = n.core.scratch(widest, Math.max(d, Math.max(SKILL_FEATS, BOARD_CTX)));
            poolScratch = new SetPool.Scratch(d, Math.max(1, widest));
            tok = new float[Math.max(1, widest) * d];
            deckTok = new float[Math.max(1, maxSlots) * d];
            poolTok = new float[Math.max(1, maxSlots) * d];
            fmtTok = new float[Math.max(1, maxFormat) * d];
            skillFeat = new float[SKILL_FEATS];
            eventFeat = new float[1];
            mfHid = new float[d];
            mfTok = new float[d];
            cond = new float[2 + (n.hasBoard ? 1 : 0) + (n.hasLand ? 1 : 0)][];
            landFeat = new float[1];
            landHid = new float[d];
            sbScratchLogits = new float[Math.max(1, maxSlots)];
            sbScratchLegal = new boolean[Math.max(1, maxSlots)];
            sbCtx = new float[net.ctx.length];
            sbOpp = new float[net.ctx.length];
            sbHid = new float[d];
            sbQ = new float[2 * d];
            sbWIn = new float[SB_WWD];
            sbWTok = new float[d];
            pick = new SetPolicyNet.PickHead.Buf(d);
        }
        final SetPolicyNet.PickHead.Buf pick;
        final float[] landFeat;
        final float[] landHid;
        final float[] sbWIn;
        final float[] sbWTok;
        final float[] sbScratchLogits;
        final boolean[] sbScratchLegal;
        final float[] sbCtx;
        final float[] sbOpp;
        final float[] sbHid;
        final float[] sbQ;
    }

    /** The conditioning modules, in the order {@link SetPolicyNet#score} adds them. */
    static List<SetPolicyNet.Mlp> condOrder(SetPolicyNet.Mlp skill, SetPolicyNet.Mlp event,
                                            SetPolicyNet.Mlp board) {
        return condOrder(skill, event, board, null);
    }

    /** Python adds skill, event, board, then the land count; the sums are taken in that order to match it. */
    static List<SetPolicyNet.Mlp> condOrder(SetPolicyNet.Mlp skill, SetPolicyNet.Mlp event,
                                            SetPolicyNet.Mlp board, SetPolicyNet.Mlp land) {
        final List<SetPolicyNet.Mlp> l = new ArrayList<>(4);
        l.add(skill);
        l.add(event);
        if (board != null) {
            l.add(board);
        }
        if (land != null) {
            l.add(land);
        }
        return l;
    }
}
