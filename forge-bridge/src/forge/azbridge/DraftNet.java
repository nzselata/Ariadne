package forge.azbridge;

import java.util.ArrayList;
import java.util.List;

/**
 * The drafter: {@code mtg_deckbuild.draft_net.DraftNet}, in Java, for the in-JVM actor.
 *
 * <p>{@link SetPolicyNet} is the part the builder shares -- card tokens, pooled contexts, additive
 * context conditioning, a pointer query and a value head. This class owns what is DRAFT-specific
 * and nothing else: the two per-card conditioning paths (recency, rank FiLM), the format pool's
 * neutral count features, and the pick-SEQUENCE branch (positional embedding -> pre-norm
 * transformer -> pooled -> zero-init projection into the context).
 *
 * <p>*** WHY THIS IS A SECOND IMPLEMENTATION AT ALL, AND WHAT KEEPS IT HONEST. ***
 * The trainer stays in Python; only inference moves here. That is exactly the configuration this
 * project has already been burned by -- a JVM encoder drifted from its Python twin and every
 * in-JVM evaluation quietly became a different function from the trained net. The guard is
 * {@link DraftNetParity}: the weights blob carries a recorded input and torch's own output for it,
 * the loader refuses a signature mismatch, and the parity main runs the case with planted defects
 * that must fail it.
 *
 * <p>*** NINE CONDITIONING PATHS, ALL ZERO-INIT, ALL INVISIBLE ON A FRESH NET. ***
 * skill, event, position, rank (context), seen, sequence (context, via their own pools), recency
 * and rank-FiLM (per card), plus the seq positional table. Every one is a no-op at init and
 * load-bearing once trained -- dropping them late in training costs a large share of pick
 * accuracy, and a missing one can manufacture a fictitious "generalisation collapse". So they are refused rather than defaulted, and the parity
 * case supplies all of them non-zero.
 *
 * <p>The residual pick scorer ({@link PickHead}) is added to the pointer logits after scoring, only when the
 * blob switches it on; a blob written before it existed has none and computes the pointer alone.
 *
 * <p>ORDER OF THE CONTEXT ADDITIONS MATCHES PYTHON: skill, event, position, rank, sequence, seen.
 * Float addition is not associative, so this is about the last ulp rather than correctness, but a
 * matching order costs nothing and removes one explanation when a diff shows up.
 */
final class DraftNet {
    static final int SKILL_FEATS = 4;
    static final int RANK_FEATS = 7;
    static final int POS_FEATS = 6;

    /** Conditioning slots, in the order {@link SetPolicyNet#score} consumes them. */
    static final int C_SKILL = 0;
    static final int C_EVENT = 1;
    static final int C_POS = 2;
    static final int C_RANK = 3;
    static final int C_SEQ = 4;
    static final int C_SEEN = 5;
    static final int C_POOL = 6;
    static final int N_COND = 7;

    /**
     * *** POOL COLOUR CONCENTRATION -- MUST MATCH mtg_deckbuild/draft_net.py:pool_features EXACTLY. ***
     * The pool reaches the net only through deck_pool attention, a learned weighted average; "top-2
     * colour share" is a sort-and-ratio and reconstructing it from a permutation-invariant pooled
     * vector is the ask pos_proj's own note refuses to make for two free integers. Without
     * this feature, pool top-2 colour share can erode generation after generation even though
     * the policy could express colour fit the whole time.
     *
     * Colour comes from the card matrix's PIP columns, so basics contribute nothing (no mana cost,
     * no pips) -- which also sidesteps card_colours()' basics-are-black parse bug on the Python side.
     * Generation 0's is_ratio is the parity check on this: if Java and Python disagree by so much as
     * a clamp, pi/mu != 1 and the run fails loudly instead of training a different function.
     */
    static final int POOL_FEATS = 8;
    /** mtg_deckbuild.draft_net.SYN_FEATS: each candidate's synergy with the pool, one number. */
    static final int SYN_FEATS = 1;
    /** mtg_deckbuild.draft_net.CAST_FEATS: each candidate's curve inputs, in pp (DraftCastability): how much more or
     *  less of its value it would cast in time in the pool's projected curve, and how much it changes the deck's
     *  empty-turn cost. */
    static final int CAST_FEATS = 2;
    /** mtg_deckbuild.draft_net.PLAY_FEATS: each candidate's chance of making this seat's deck (DraftPlayRate). */
    static final int PLAY_FEATS = 1;
    /** mtg_deckbuild.draft_net.LATENESS_FEATS: how late this pick is against the candidate's usual pick in our pods (pick
     *  within the pack minus its ATA, minus its ALSA; DraftLateness). */
    static final int LATENESS_FEATS = 2;
    /** mtg_deckbuild.draft_net.SEEN_TIMING_FEATS: for each passed card, the latest pick within a pack at which this seat
     *  saw it, minus its ATA, minus its ALSA (DraftLateness). */
    static final int SEEN_TIMING_FEATS = 2;

    /**
     * {@code pipCols}: the static columns holding the W, U, B, R, G pips, carried by the exported net ({@code pip_cols}),
     * never a constant: their index moves whenever the script block in front of them changes width, and a shared
     * hard-coded offset kept reading unrelated script columns on both sides after it did.
     */
    static void poolFeatures(float[] deckStatic, float[] deckCounts, int deckN, int staticDim, int[] pipCols,
                             float[] dst) {
        java.util.Arrays.fill(dst, 0.0f);
        final float[] mass = new float[5];
        for (int i = 0; i < deckN; i++) {
            final float q = Math.max(deckCounts[i], 0.0f);
            if (q <= 0.0f) {
                continue;
            }
            final int base = i * staticDim;
            for (int c = 0; c < 5; c++) {
                if (deckStatic[base + pipCols[c]] > 0.0f) {
                    mass[c] += q;
                }
            }
        }
        float tot = 0.0f;
        for (int c = 0; c < 5; c++) {
            tot += mass[c];
        }
        final float den = Math.max(tot, 1.0f);
        float m1 = 0.0f, m2 = 0.0f;
        int ncol = 0;
        for (int c = 0; c < 5; c++) {
            final float sh = mass[c] / den;
            dst[c] = sh;
            if (sh >= 0.15f) {
                ncol++;
            }
            if (sh > m1) {
                m2 = m1;
                m1 = sh;
            } else if (sh > m2) {
                m2 = sh;
            }
        }
        dst[5] = m1 + m2;
        dst[6] = ncol / 5.0f;
        dst[7] = Math.min(tot / 45.0f, 2.0f);
    }

    private final SetPolicyNet core;          // deck / pack / format pools + the 6 cond modules
    private final SetPolicyNet.Mlp recencyProj;   // (2 -> d -> d), per DECK card
    private final SetPolicyNet.Mlp rankFilm;      // (RANK_FEATS -> d -> 2d), per card
    private final SetPool seenPool;
    private final SetPool seqPool;
    private final TransformerEnc seqEnc;
    private final float[] seqPos;             // (maxSeq * d)
    private final int maxSeq;
    private final int dModel;
    private final int staticDim;
    private final int[] pipCols;
    /** The residual pick scorer ({@link SetPolicyNet.PickHead}); null when the blob's pick_on is 0 or it predates the head. */
    private final SetPolicyNet.PickHead pick;
    /**
     * The synergy input (mtg_deckbuild.draft_net.add_syn_proj): (SYN_FEATS -> d -> d) added to each CANDIDATE token after
     * its FiLM; null when the blob predates it. {@link #synMoved}: whether its last layer is anything but its zero init,
     * so whether the net's function depends on the input at all.
     */
    private SetPolicyNet.Mlp synProj;
    private boolean synMoved;
    /** The curve input (mtg_deckbuild.draft_net.add_cast_proj): (CAST_FEATS -> d -> d), added like the synergy input;
     *  null when the blob predates it. {@link #castMoved}: whether its last layer has left its zero init. */
    private SetPolicyNet.Mlp castProj;
    private boolean castMoved;
    /** The play input (mtg_deckbuild.draft_net.add_play_proj): (PLAY_FEATS -> d -> d), added after the curve input; null
     *  when the blob predates it. {@link #playMoved}: whether its last layer has left its zero init. */
    private SetPolicyNet.Mlp playProj;
    private boolean playMoved;
    /** The lateness input (mtg_deckbuild.draft_net.add_lateness_proj): (LATENESS_FEATS -> d -> d), added to each candidate
     *  token after the play input; null when the blob predates it. {@link #latenessMoved}: left its zero init. */
    private SetPolicyNet.Mlp latenessProj;
    private boolean latenessMoved;
    /** The seen-timing input (mtg_deckbuild.draft_net.add_seen_timing_proj): (SEEN_TIMING_FEATS -> d -> d), added to each
     *  SEEN token before the seen pool; null when the blob predates it. {@link #seenTimingMoved}: left its zero init. */
    private SetPolicyNet.Mlp seenTimingProj;
    private boolean seenTimingMoved;

    DraftNet(SetPolicyNet core, SetPolicyNet.Mlp recencyProj, SetPolicyNet.Mlp rankFilm,
             SetPool seenPool, SetPool seqPool, TransformerEnc seqEnc, float[] seqPos, int maxSeq, int[] pipCols) {
        this(core, recencyProj, rankFilm, seenPool, seqPool, seqEnc, seqPos, maxSeq, pipCols, null);
    }

    DraftNet(SetPolicyNet core, SetPolicyNet.Mlp recencyProj, SetPolicyNet.Mlp rankFilm,
             SetPool seenPool, SetPool seqPool, TransformerEnc seqEnc, float[] seqPos, int maxSeq, int[] pipCols,
             SetPolicyNet.PickHead pick) {
        this.core = core;
        this.pick = pick;
        this.pipCols = pipCols.clone();
        this.recencyProj = recencyProj;
        this.rankFilm = rankFilm;
        this.seenPool = seenPool;
        this.seqPool = seqPool;
        this.seqEnc = seqEnc;
        this.seqPos = seqPos;
        this.maxSeq = maxSeq;
        this.dModel = core.dModel();
        this.staticDim = core.staticDim();
        if (core.nPools() != 3) {
            throw new IllegalArgumentException("DraftNet pools deck/pack/format = 3, got "
                    + core.nPools());
        }
        if (this.pipCols.length != 5) {
            throw new IllegalArgumentException("pip_cols holds " + this.pipCols.length + " columns, expected 5 (WUBRG)");
        }
        for (int c : this.pipCols) {
            if (c < 0 || c >= staticDim) {
                throw new IllegalArgumentException("pip column " + c + " is outside the " + staticDim
                        + "-wide card vector: this net was never stamped (tools/stamp_pip_columns.py) or was "
                        + "stamped for another matrix");
            }
        }
    }

    /**
     * Parity-harness ONLY: names a deliberate divergence so {@link DraftNetParity} can show the
     * check bites rather than asserting that it would.
     *
     * <p>An instance field set explicitly, NOT a system property read from a static initialiser --
     * a production path cannot enable this by accident, and a stray {@code -Daz.*} on a self-play
     * command line cannot silently detune the drafter. It stays "" everywhere but the harness.
     */
    String defect = "";

    /** Attach the synergy input (the loader, when the blob carries syn_proj). */
    void setSynergy(SetPolicyNet.Mlp proj, boolean moved) {
        this.synProj = proj;
        this.synMoved = moved;
    }

    /** Attach the curve input (the loader, when the blob carries cast_proj). */
    void setCastability(SetPolicyNet.Mlp proj, boolean moved) {
        this.castProj = proj;
        this.castMoved = moved;
    }

    /** Attach the play input (the loader, when the blob carries play_proj). */
    void setPlay(SetPolicyNet.Mlp proj, boolean moved) {
        this.playProj = proj;
        this.playMoved = moved;
    }

    /** Attach the lateness input (the loader, when the blob carries lateness_proj). */
    void setLateness(SetPolicyNet.Mlp proj, boolean moved) {
        this.latenessProj = proj;
        this.latenessMoved = moved;
    }

    /** Attach the seen-timing input (the loader, when the blob carries seen_timing_proj). */
    void setSeenTiming(SetPolicyNet.Mlp proj, boolean moved) {
        this.seenTimingProj = proj;
        this.seenTimingMoved = moved;
    }

    /** Whether this net reads how late each candidate is going, or when each passed card was seen. */
    boolean hasLateness() {
        return latenessProj != null || seenTimingProj != null;
    }

    /** Whether this net reads the candidates' lateness. */
    boolean hasPackLateness() {
        return latenessProj != null;
    }

    /** Whether this net reads the passed cards' timing. */
    boolean hasSeenTiming() {
        return seenTimingProj != null;
    }

    /** Whether either timing input has moved from its zero init: such a net computes a different function without it. */
    boolean latenessInputMoved() {
        return latenessMoved || seenTimingMoved;
    }

    /** Whether this net reads each candidate's chance of making the deck. */
    boolean hasPlay() {
        return playProj != null;
    }

    /** Whether the play input has moved from its zero init: such a net computes a different function without it. */
    boolean playInputMoved() {
        return playMoved;
    }

    /** Whether this net reads each candidate's curve inputs. */
    boolean hasCastability() {
        return castProj != null;
    }

    /** Whether the curve input has moved from its zero init: such a net computes a different function without it. */
    boolean castabilityMoved() {
        return castMoved;
    }

    /** Whether this net reads each candidate's synergy with the pool. */
    boolean hasSynergy() {
        return synProj != null;
    }

    /** Whether the synergy input has moved from its zero init: such a net computes a different function without it. */
    boolean synergyMoved() {
        return synMoved;
    }

    private boolean bad(String name) {
        return defect.equals(name);
    }

    int dModel() {
        return dModel;
    }

    int staticDim() {
        return staticDim;
    }

    /** Whether the residual pick scorer is part of this net's function (the blob's pick_on). */
    boolean hasPickHead() {
        return pick != null;
    }

    // ---------------------------------------------------------------- feature transforms

    /**
     * {@code skill_features}: a bare scalar through one Linear can only express a monotone shift,
     * so the basis lets the effect BEND -- weak and strong drafters differ in kind, not degree.
     *
     * <p>The literal is 6.2832, not {@code 2*Math.PI}. Python writes 6.2832 and the difference is
     * ~3.1e-6 radians of phase; matching the literal keeps the diff at float noise instead of
     * leaving a real one to argue about.
     */
    static void skillFeatures(float skill, float[] dst) {
        final float c = skill - 0.5f;
        dst[0] = c;
        dst[1] = 4.0f * c * c;
        dst[2] = (float) Math.sin(6.2832 * skill);
        dst[3] = (float) Math.cos(6.2832 * skill);
    }

    /**
     * {@code rank_features}: 7 one-hot slots, index clamped to [0, 6].
     *
     * <p>BLANK IS SLOT 0 AND IS ITS OWN CATEGORY, not an imputed worst rank -- a quarter of the
     * pick corpus has no rank because Traditional Draft does not record one.
     */
    static void rankFeatures(float rank, float[] dst) {
        java.util.Arrays.fill(dst, 0, RANK_FEATS, 0f);
        final int idx = Math.max(0, Math.min(RANK_FEATS - 1, (int) rank));
        dst[idx] = 1f;
    }

    /**
     * {@code position_features}: TWO different clocks, and conflating them is the trap. Pick index
     * counts picks across the whole draft (how committed the pool is); the legal-candidate count
     * counts what is left in THIS pack (how constrained the decision is). They reset against each
     * other at every pack boundary.
     *
     * <p>{@code picksPerPack} is per-SET and must be real: hard-coding 15 puts the pack boundary in
     * the wrong place on most 17lands sets (packs run 13-15), so {@code within} never
     * reaches 1 and pack-2 picks get labelled pack-1.
     *
     * <p>The trailing sin/cos are a HALF cycle (3.1416, not 6.2832). At a full cycle the basis is
     * periodic over exactly the span {@code within} covers, collapsing P1P1 and the last pick of
     * the pack -- the two most different decisions in it.
     */
    static void positionFeatures(float pickIndex, int nLegal, float picksPerPack, float[] dst) {
        final float ppp = Math.max(picksPerPack, 1.0f);
        final float legal = Math.max(nLegal, 1.0f);
        final float pDraft = pickIndex / Math.max(3.0f * ppp - 1.0f, 1.0f);
        final float within = (pickIndex % ppp) / Math.max(ppp - 1.0f, 1.0f);
        final float packNo = (float) Math.floor(pickIndex / ppp) / 2.0f;
        dst[0] = pDraft - 0.5f;
        dst[1] = within - 0.5f;
        dst[2] = packNo - 0.5f;
        dst[3] = legal / 15.0f - 0.5f;
        dst[4] = (float) Math.sin(3.1416 * within);
        dst[5] = (float) Math.cos(3.1416 * within);
    }

    // ---------------------------------------------------------------- forward

    /**
     * Pool the whole format ONCE: the {@code format_pool} context for a fixed card universe.
     *
     * <p>Depends on nothing that varies within a set -- format tokens take pinned {@code [0, 1, 0]}
     * count features and neither per-card conditioning path -- so the result is exact for every
     * pick of every seat, and caching it removes the largest repeated cost in the draft loop
     * (~250 card projections plus a 250-token attention pool, per decision).
     *
     * <p>The cache belongs to the UNIVERSE and is keyed on the net instance, because R-NaD replaces
     * the net every generation and a context carried across that boundary would be a stale format
     * read against fresh weights.
     */
    float[] poolFormat(float[] statics, int n, Scratch s) {
        for (int i = 0; i < n; i++) {
            core.formatToken(statics, i * staticDim, s.fmtTok, i * dModel, s.net);
        }
        final float[] out = new float[dModel];
        core.pool(2, s.fmtTok, n, out, s.poolScratch);
        return out;
    }

    /**
     * One draft decision.
     *
     * <p>All masks are expressed by the CALLER passing only real entries: {@link SetPool} pools
     * whatever it is given, and a masked softmax over valid slots is by construction a softmax over
     * the valid subset. So {@code deckN}, {@code packN}, {@code formatN}, {@code seenN} and
     * {@code seqN} are counts of REAL entries, and there are no padding slots to mask.
     *
     * @param in     the decision's inputs; see {@link Input}, which refuses a missing one
     * @param logits (packN) destination, unmasked -- every pack slot passed here is legal
     * @return the value head's scalar (a logit; Python does not squash it either)
     */
    float forward(Input in, float[] logits, Scratch s) {
        in.check(staticDim);
        final int d = dModel;

        // ---- per-card conditioning, computed once and reused across every card ----
        rankFeatures(in.rank, s.rankFeat);
        rankFilm.apply(s.rankFeat, s.filmHid, s.film);           // (2d) gamma | beta
        // Zero-init, so on a FRESH net dropping FiLM entirely is a bit-exact no-op; it diverges
        // only once trained, which is why the parity net is randomised rather than freshly built.
        final float[] film = bad("no_film") ? null : s.film;

        // ---- deck tokens: recency THEN FiLM (see SetPolicyNet.token) ----
        for (int i = 0; i < in.deckN; i++) {
            s.rec2[0] = in.deckRecency[2 * i];
            s.rec2[1] = in.deckRecency[2 * i + 1];
            recencyProj.apply(s.rec2, s.recHid, s.recOut);
            if (bad("film_before_recency")) {
                // t*(1+g)+b+r instead of (t+r)*(1+g)+b -- off by g*r, small and everywhere.
                core.token(in.deckStatic, i * staticDim, in.deckCounts[i], in.deckLimits[i],
                           null, film, s.deckTok, i * d, s.net);
                for (int k = 0; k < d; k++) {
                    s.deckTok[i * d + k] += s.recOut[k];
                }
                continue;
            }
            core.token(in.deckStatic, i * staticDim, in.deckCounts[i], in.deckLimits[i],
                       bad("no_recency") ? null : s.recOut, film, s.deckTok, i * d, s.net);
        }
        // ---- pack tokens: FiLM but NO recency. These are ALSO the pointer targets. ----
        for (int i = 0; i < in.packN; i++) {
            core.token(in.packStatic, i * staticDim, in.packCounts[i], in.packLimits[i],
                       null, film, s.packTok, i * d, s.net);
            // the candidate's synergy with the pool, added AFTER its FiLM as Python adds it to _tokens' output; an
            // ABSENT input skips the module (zeros through a trained one are not nothing)
            if (synProj != null && in.packSyn != null && !bad("no_synergy")) {
                s.syn1[0] = in.packSyn[i];
                synProj.apply(s.syn1, s.synHid, s.synOut);
                for (int k = 0; k < d; k++) {
                    s.packTok[i * d + k] += s.synOut[k];
                }
            }
            // the candidate's curve inputs, after the synergy input as Python adds them; absent: skipped, as above
            if (castProj != null && in.packCast != null && !bad("no_castability")) {
                System.arraycopy(in.packCast, i * CAST_FEATS, s.cast1, 0, CAST_FEATS);
                castProj.apply(s.cast1, s.synHid, s.synOut);
                for (int k = 0; k < d; k++) {
                    s.packTok[i * d + k] += s.synOut[k];
                }
            }
            // the candidate's play input, after the curve inputs as Python adds it; absent: skipped, as above
            if (playProj != null && in.packPlay != null && !bad("no_play")) {
                s.play1[0] = in.packPlay[i];
                playProj.apply(s.play1, s.synHid, s.synOut);
                for (int k = 0; k < d; k++) {
                    s.packTok[i * d + k] += s.synOut[k];
                }
            }
            // how late this pick is against the candidate's usual pick, after the play input; absent: skipped, as above
            if (latenessProj != null && in.packLateness != null && !bad("no_lateness")) {
                System.arraycopy(in.packLateness, i * LATENESS_FEATS, s.late1, 0, LATENESS_FEATS);
                latenessProj.apply(s.late1, s.synHid, s.synOut);
                for (int k = 0; k < d; k++) {
                    s.packTok[i * d + k] += s.synOut[k];
                }
            }
        }
        // ---- format tokens: neutral counts, and NEITHER per-card path ----
        // Skipped entirely when the caller has cached the pooled result, which is the normal case:
        // the format context is the same ~250 cards on every pick of every seat.
        for (int i = 0; in.formatCtx == null && i < in.formatN; i++) {
            if (bad("format_live_counts")) {
                // The natural guess: reuse token() with the real counts. Format character is a
                // property of which cards EXIST, so Python pins [0, 1, 0] instead.
                core.token(in.formatStatic, i * staticDim, 0f, 0f, null, null, s.fmtTok, i * d, s.net);
            } else {
                core.formatToken(in.formatStatic, i * staticDim, s.fmtTok, i * d, s.net);
            }
        }

        // ---- seen: the passed-cards signal. NO rank FiLM and NO recency -- Python's encode_seen
        // passes neither.
        //
        // *** SEEN CARDS ARE DIFFERENT UNIVERSE SLOTS THAN OWNED CARDS, SO THEY NEED THEIR OWN
        // ROWS. *** Python reads the FULL universe table and masks with seen_counts > 0; Java
        // passes only the real entries, so indexing the OWNED block by a seen ordinal would embed
        // an unrelated card. This read in.deckStatic at first and still passed parity, because the
        // exported case makes the two slices identical -- a reminder that a green check bounds
        // what the case exercises, not what the code does.
        for (int i = 0; !in.seenAbsent && i < in.seenN; i++) {
            core.token(in.seenStatic, i * staticDim, in.seenCounts[i], in.seenLimits[i],
                       null, bad("seen_film") ? film : null, s.seenTok, i * d, s.net);
            // when this seat last saw the card against its usual pick, added to its seen token before the pool as
            // Python's encode_seen adds it; absent: skipped, as the candidate inputs
            if (seenTimingProj != null && in.seenTiming != null && !bad("no_seen_timing")) {
                System.arraycopy(in.seenTiming, i * SEEN_TIMING_FEATS, s.late1, 0, SEEN_TIMING_FEATS);
                seenTimingProj.apply(s.late1, s.synHid, s.synOut);
                for (int k = 0; k < d; k++) {
                    s.seenTok[i * d + k] += s.synOut[k];
                }
            }
        }
        if (!in.seenAbsent) {
            seenPool.pool(s.seenTok, in.seenN, s.seenCtx, s.poolScratch);
        }

        // ---- sequence: the pool IN ORDER, which the order-less deck pool cannot represent ----
        float[] seqFeat = SetPolicyNet.ABSENT;
        if (in.seqN > 0) {
            for (int t = 0; t < in.seqN; t++) {
                // Counts are neutral (own 1 of a 1-copy limit): a sequence entry is one physical
                // card that was taken, so a second copy shows up as a second entry.
                core.token(in.seqStatic, t * staticDim, 1f, 1f, null, film, s.seqTok, t * d, s.net);
                if (!bad("no_seq_pos")) {
                    final int pos = Math.min(t, maxSeq - 1);   // clamp, never truncate the pool
                    for (int i = 0; i < d; i++) {
                        s.seqTok[t * d + i] += seqPos[pos * d + i];
                    }
                }
            }
            seqEnc.apply(s.seqTok, in.seqN, s.encScratch);
            seqPool.pool(s.seqTok, in.seqN, s.seqCtx, s.poolScratch);
            seqFeat = bad("no_seq") ? SetPolicyNet.ABSENT : s.seqCtx;
        }

        // ---- context conditioning ----
        skillFeatures(in.skill, s.skillFeat);
        s.eventFeat[0] = in.isTraditional;
        positionFeatures(in.position, in.packN, in.picksPerPack, s.posFeat);
        if (bad("full_cycle")) {
            // A FULL cycle makes the basis periodic over exactly the span `within` covers, so the
            // first and last pick of a pack -- the two most different decisions in it -- collapse
            // onto the identical (0, 1).
            final float ppp = Math.max(in.picksPerPack, 1.0f);
            final float within = (in.position % ppp) / Math.max(ppp - 1.0f, 1.0f);
            s.posFeat[4] = (float) Math.sin(6.2832 * within);
            s.posFeat[5] = (float) Math.cos(6.2832 * within);
        }

        poolFeatures(in.deckStatic, in.deckCounts, in.deckN, staticDim, pipCols, s.poolFeat);
        s.cond[C_POOL] = s.poolFeat;
        s.cond[C_SKILL] = s.skillFeat;
        s.cond[C_EVENT] = s.eventFeat;
        s.cond[C_POS] = s.posFeat;
        s.cond[C_RANK] = s.rankFeat;
        s.cond[C_SEQ] = seqFeat;
        s.cond[C_SEEN] = (bad("no_seen") || in.seenAbsent)
                ? SetPolicyNet.ABSENT : s.seenCtx;

        s.sets[0] = s.deckTok;
        s.sets[1] = s.packTok;
        s.sets[2] = s.fmtTok;
        s.sizes[0] = in.deckN;
        s.sizes[1] = in.packN;
        s.sizes[2] = in.formatN;

        s.cached[2] = in.formatCtx;
        final float value = core.score(s.sets, s.sizes, s.cached, s.cond, s.packTok, in.packN, logits, s.net);
        if (pick != null && !bad("no_pick")) {
            // core.score leaves the fully conditioned context in s.net.ctx: the query head's input.
            pick.add(s.net.ctx, s.packTok, in.packN, null, logits, s.pick, bad("pick_order"));
        }
        return value;
    }

    /**
     * One decision's inputs. A struct rather than an eighteen-argument call, and it CHECKS itself:
     * every field here is a conditioning input the net was trained with, and the top bug class in
     * this repo is a consumer that quietly omits one and reports a plausible wrong number.
     */
    static final class Input {
        float[] deckStatic;
        float[] deckCounts;
        float[] deckLimits;
        float[] deckRecency;      // (deckN * 2): when taken, and whether taken at all
        int deckN;
        float[] packStatic;
        float[] packCounts;
        float[] packLimits;
        int packN;
        float[] formatStatic;
        int formatN;
        /**
         * The POOLED format context (dModel), if the caller has it. Exact, not an approximation --
         * see {@link SetPolicyNet#score}. When set, {@code formatStatic} is not read.
         */
        float[] formatCtx;
        /**
         * *** ABSENT IS NOT THE SAME AS EMPTY. ***
         * Python skips seen_proj entirely when the caller passes no seen signal (DraftPicker does
         * exactly that until something has been passed). Pooling an empty set instead and feeding
         * the module its result is a DIFFERENT function: only the module's LAST layer is zero-init,
         * so seen_proj(pooled-empty) is a nonzero offset on every first pick.
         */
        boolean seenAbsent;
        /** (packN) each candidate's synergy with the pool, or null: ABSENT, and the synergy input is skipped. */
        float[] packSyn;
        /** (packN * CAST_FEATS) each candidate's curve inputs, or null: ABSENT, and the curve input is skipped. */
        float[] packCast;
        /** (packN) each candidate's chance of making the deck, or null: ABSENT, and the play input is skipped. */
        float[] packPlay;
        /** (packN * LATENESS_FEATS) how late each candidate is going, or null: ABSENT, and the input is skipped. */
        float[] packLateness;
        /** (seenN * SEEN_TIMING_FEATS) when each passed card was last seen against its usual pick, or null: ABSENT. */
        float[] seenTiming;
        float[] seenCounts;       // counts of cards SEEN and passed
        float[] seenStatic;       // (seenN * staticDim), the seen cards' universe rows
        float[] seenLimits;       // (seenN), the seen cards' copy limits
        int seenN;
        float[] seqStatic;
        int seqN;
        float skill;
        float isTraditional;
        float position;           // pick index, 0 = P1P1
        float picksPerPack;
        float rank;

        void check(int staticDim) {
            need(deckStatic, deckN * staticDim, "deckStatic");
            need(deckCounts, deckN, "deckCounts");
            need(deckLimits, deckN, "deckLimits");
            need(deckRecency, deckN * 2, "deckRecency");
            need(packStatic, packN * staticDim, "packStatic");
            need(packCounts, packN, "packCounts");
            need(packLimits, packN, "packLimits");
            need(seenCounts, seenN, "seenCounts");
            if (packLateness != null) {
                need(packLateness, packN * DraftNet.LATENESS_FEATS, "packLateness");
            }
            if (seenTiming != null && seenN > 0) {
                need(seenTiming, seenN * DraftNet.SEEN_TIMING_FEATS, "seenTiming");
            }
            if (seenN > 0) {
                need(seenStatic, seenN * staticDim, "seenStatic");
                need(seenLimits, seenN, "seenLimits");
            }
            if (packN <= 0) {
                throw new IllegalArgumentException("a draft decision needs at least one candidate");
            }
            // *** THE FORMAT POOL IS NOT OPTIONAL HERE, THOUGH PYTHON LETS IT BE. ***
            // Python defaults it to a ZERO context, and six probe tools took that default and
            // silently evaluated a different function than the one that was trained. In the actor
            // the set's card list is always available, so an absent one is a wiring bug, not a
            // configuration.
            if (formatCtx != null) {
                return;         // the format branch is supplied pre-pooled; nothing else to check
            }
            need(formatStatic, formatN * staticDim, "formatStatic");
            if (formatN <= 0) {
                throw new IllegalArgumentException("formatStatic is empty. Python would silently "
                        + "use a ZERO format context; six probe tools did exactly that and "
                        + "evaluated a different function than the trained one.");
            }
            if (seqN > 0) {
                need(seqStatic, seqN * staticDim, "seqStatic");
            }
        }

        private static void need(float[] a, int n, String name) {
            if (a == null) {
                throw new IllegalArgumentException(name + " is null");
            }
            if (a.length < n) {
                throw new IllegalArgumentException(name + " needs " + n + " floats, has " + a.length);
            }
        }
    }

    /**
     * @param maxSeen sized SEPARATELY from maxDeck: a seat owns at most ~45 distinct cards but has
     *                SEEN most of the set by pack 3, so sizing the seen buffers off the pool
     *                overflows partway through every draft.
     */
    Scratch scratch(int maxDeck, int maxSeen, int maxPack, int maxFormat, int maxSeqLen) {
        return new Scratch(this, maxDeck, maxSeen, maxPack, maxFormat, maxSeqLen);
    }

    /** Per-decision buffers, so a decision inside the draft loop allocates nothing. */
    static final class Scratch {
        final SetPolicyNet.Scratch net;
        final SetPool.Scratch poolScratch;
        final TransformerEnc.Scratch encScratch;
        final float[] deckTok;
        final float[] packTok;
        final float[] fmtTok;
        final float[] seenTok;
        final float[] seqTok;
        final float[] seenCtx;
        final float[] seqCtx;
        final float[] film;
        final float[] filmHid;
        final float[] rankFeat;
        final float[] skillFeat;
        final float[] eventFeat;
        final float[] posFeat;
        final float[] poolFeat;
        final float[] rec2;
        final float[] recHid;
        final float[] recOut;
        final float[] syn1 = new float[SYN_FEATS];
        final float[] cast1 = new float[CAST_FEATS];
        final float[] play1 = new float[PLAY_FEATS];
        final float[] late1 = new float[Math.max(LATENESS_FEATS, SEEN_TIMING_FEATS)];
        final float[] synHid;
        final float[] synOut;
        final SetPolicyNet.PickHead.Buf pick;
        final float[][] sets = new float[3][];
        final float[][] cached = new float[3][];
        final int[] sizes = new int[3];
        final float[][] cond = new float[N_COND][];

        Scratch(DraftNet n, int maxDeck, int maxSeen, int maxPack, int maxFormat, int maxSeqLen) {
            final int d = n.dModel;
            final int widest = Math.max(Math.max(Math.max(maxDeck, maxSeen), maxPack),
                    Math.max(maxFormat, maxSeqLen));
            net = n.core.scratch(widest, Math.max(d, RANK_FEATS));
            poolScratch = new SetPool.Scratch(d, Math.max(1, widest));
            encScratch = new TransformerEnc.Scratch(d, 2 * d, Math.max(1, maxSeqLen));
            deckTok = new float[Math.max(1, maxDeck) * d];
            packTok = new float[Math.max(1, maxPack) * d];
            fmtTok = new float[Math.max(1, maxFormat) * d];
            seenTok = new float[Math.max(1, maxSeen) * d];
            seqTok = new float[Math.max(1, maxSeqLen) * d];
            seenCtx = new float[d];
            seqCtx = new float[d];
            film = new float[2 * d];
            filmHid = new float[d];
            rankFeat = new float[RANK_FEATS];
            skillFeat = new float[SKILL_FEATS];
            eventFeat = new float[1];
            posFeat = new float[POS_FEATS];
            poolFeat = new float[POOL_FEATS];
            rec2 = new float[2];
            recHid = new float[d];
            recOut = new float[d];
            synHid = new float[d];
            synOut = new float[d];
            pick = new SetPolicyNet.PickHead.Buf(d);
        }
    }

    /** The conditioning modules, in the order {@link SetPolicyNet#score} adds them. */
    static List<SetPolicyNet.Mlp> condOrder(SetPolicyNet.Mlp skill, SetPolicyNet.Mlp event,
                                            SetPolicyNet.Mlp pos, SetPolicyNet.Mlp rank,
                                            SetPolicyNet.Mlp seq, SetPolicyNet.Mlp seen,
                                            SetPolicyNet.Mlp pool) {
        final List<SetPolicyNet.Mlp> l = new ArrayList<>(N_COND);
        l.add(skill);
        l.add(event);
        l.add(pos);
        l.add(rank);
        l.add(seq);
        l.add(seen);
        l.add(pool);
        return l;
    }
}
