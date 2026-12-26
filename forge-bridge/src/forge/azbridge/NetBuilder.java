package forge.azbridge;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import forge.deck.Deck;
import forge.item.PaperCard;
import forge.model.FModel;

/**
 * The learned deckbuilder: 40 autoregressive "add one card" decisions per seat.
 *
 * <p>Replaces Forge's {@code LimitedDeckBuilder} in the pod so the builder is a SECOND learned
 * component under the same pod win-share reward as the drafter.
 *
 * <p>*** THE CANDIDATE AXIS IS SHARED ACROSS SEATS, AND A SEAT'S POOL IS EXPRESSED AS LIMITS. ***
 * Every seat scores the same {@code nCards + nBasics} universe slots; "card j is not in this seat's
 * pool" is {@code limits[j] == 0}, which puts j outside {@code pool_valid} and outside
 * {@code cand_legal}, so the pool encoder never attends to it and it can never be picked. That is
 * exactly how {@code BatchedPoolEncoder} expresses it in Python, so it is the same model input
 * rather than an approximation -- and it means a corpus row's action index means the same card for
 * all eight seats.
 *
 * <p>*** APPORTION AT A TEMPERATURE: ONE NET QUERY, FORTY DEFICIT DECISIONS. ***
 * The net is asked ONCE, at the EMPTY prefix, for a whole-deck composition
 * {@code target_share = softmax(logits) * 40}. Each of the 40 steps then takes the card furthest
 * below its share -- softened by a temperature so the choice still has a probability.
 *
 * <p>Two things this fixes, both measured:
 * <ul>
 *   <li>*** THE NET WAS TRAINED ONE-SHOT AND MUST ONLY EVER BE ASKED AT THE EMPTY PREFIX. ***
 *       {@code --prefix-dist zero} sets k=0 on every training example, so `counts` was all-zeros
 *       in every one of them. The previous decode re-queried the net after every pick, making
 *       nearly all decisions per deck off-distribution extrapolation. The tell was argmax running to
 *       absurd land counts: p(basic) barely fell as basics accumulated, because the net had never been
 *       shown a partial deck. Apportion is the MATCHING rule for one-shot for exactly this reason.
 *   <li>*** SAMPLING 40 TIMES FROM p WAS ALL OF THE LAND SPREAD. *** Forty independent draws at the
 *       basic share have a binomial sd as large as the observed spread, so the model's own
 *       per-pool variation contributed essentially nothing. The deficit SELF-CORRECTS -- taking a
 *       basic drops its deficit immediately -- so land count stabilises while the choice among
 *       near-tied spells stays genuinely stochastic. Low variance where it was noise, exploration
 *       where the signal is.
 * </ul>
 *
 * <p>mu is the chosen card's probability under {@code softmax(deficit / temperature)}, which is a
 * real behaviour distribution and is what v-trace divides by. At temperature 0 this is exactly
 * `apportion`, the rule the oracle test shows reproduces a deck from its own composition exactly.
 *
 * <p>*** A 40-CARD DECK IS NOT GUARANTEED TO BE PLAYABLE, AND THAT IS THE POINT OF LEARNING IT. ***
 * Nothing here enforces a land count or a colour pair. A cold-started builder will produce bad
 * decks and lose with them, which is the reward signal. What IS enforced is legality: 40 cards, no
 * more copies of a card than the pool holds (basics excepted).
 */
final class NetBuilder {
    /** A limited deck is 40 cards. */
    static final int DECK_SIZE = 40;

    private final BuilderNet net;
    private final DraftUniverse universe;
    private final BuilderNet.Scratch scratch;
    private final float[] formatCtx;
    /** The spell net on the GPU for the re-query decode (the stack's buildergpu with the stack's buildspellrequery), else null. */
    private final GpuBuilderJ gpuSpell;
    private final Random rng;
    private final float temperature;
    /**
     * *** ONE RANDOM STREAM PER SEAT (common random numbers at T > 0). *** One builder builds every seat of a pod,
     * and it used to draw all of them from one sequential stream -- so rebuilding seat s ALONE (a draft rollout's
     * deviation) started from a different point of the stream than the base build did, and at T=1 could not even
     * reproduce the base deck. build(seat, ..) now reseeds a per-seat stream from (seed, seat): a seat's build is a
     * pure function of its pool and the seed, whatever else the builder built first. Identical at T=0 (no draws).
     */
    private final long seed;
    private final ThreadLocal<Random> seatRng = new ThreadLocal<>();
    /** A SAMPLED land count (no fixed count) below this probability is never drawn. */
    static final double LAND_FLOOR = 0.001;
    /** the stack's buildfixedlands=N: EVERY deck plays exactly N lands, rather than a pool-dependent count that can produce a
     *  13- or 20-lander. The limited mana solve still picks WHICH lands; a deviation's forceLands still wins. DEFAULT 17, here
     *  and not in a launcher: a default that lived only in phase4_loop's arguments left every other launcher (the
     *  standalone evals) building with the land net. 0 or below = the land net's count. */
    static final int FIXED_LANDS = Integer.parseInt(Stack.setting("buildfixedlands").trim());

    private Random rng() {
        final Random r = seatRng.get();
        return r != null ? r : rng;
    }
    private final BuildCorpus corpus;      // null when not recording
    private final int pod;

    // ---- the FACTORED builder (null in the single-net apportion decode) ----
    private final BuilderNet landNet;      // how many lands
    private final float landLogSigma;      // width of the land-count distribution
    private final float landOffset;        // lands added to 40 x the land-slot share
    private final BuilderNet.Scratch landScratch;
    private final float[] landFormatCtx;

    /** Land-count candidates: [max(LAND_MIN, 40 - spells available), max(that, LAND_MAX)]. */
    static final int LAND_MIN = 8;
    static final int LAND_MAX = 24;

    /** Held fixed for self-play, like the drafter's; see {@link NetDrafter}. */
    static final float SELFPLAY_SKILL = 1.0f;
    static final float SELFPLAY_IS_TRADITIONAL = 0.0f;

    NetBuilder(BuilderNet net, DraftUniverse universe, float temperature, long seed,
               BuildCorpus corpus, int pod) {
        this(net, null, 0f, 0f, universe, temperature, seed, corpus, pod);
    }

    /**
     * The FACTORED builder: three nets, three decisions, one query each at the empty prefix.
     *
     * <p>*** WHY FACTORED. *** On a warm-start corpus, with one net deciding
     * the whole deck, land count is a coarse summary of 40 high-entropy steps, and the policy
     * gradient's push on it barely correlated with reward x (lands - mean) -- at the batch size used
     * decks the update was indistinguishable from training on SHUFFLED rewards, for lands and for
     * colours alike, although low-land decks lose. Making land count its own small decision makes
     * the gradient on it the ideal statistic.
     *
     * <ol>
     *   <li>LAND COUNT (landNet). L-hat = 40 x the composition's share on land slots; L is drawn
     *       from a discretised Gaussian around it, width exp(landLogSigma), over the legal counts.
     *       At the warm start (three copies of one net, sigma at its initial value) this is what the
     *       single-net decode already did: the same land share, the same land spread per pool.</li>
     *   <li>SPELLS (spellNet = {@code net}). 40 - L copies apportioned over SPELL slots only, from
     *       the composition renormalised over spells.</li>
     *   <li>LANDS. A limited deck's L lands come from the limited mana solve (ManaSim.solveLimited,
     *       the stack's mana_worth.tsv: the lands that let the deck cast the most value over turns 1-6); a
     *       constructed deck's from the mana teacher's options (chooseManaOption). There is no mana net.</li>
     * </ol>
     */
    NetBuilder(BuilderNet spellNet, BuilderNet landNet, float landLogSigma,
               float landOffset, DraftUniverse universe, float temperature, long seed,
               BuildCorpus corpus, int pod) {
        this.net = spellNet;
        this.landNet = landNet;
        this.landLogSigma = landLogSigma;
        this.landOffset = landOffset;
        this.universe = universe;
        this.temperature = temperature;
        this.rng = new Random(seed);
        this.seed = seed;
        this.corpus = corpus;
        this.pod = pod;
        if (net.staticDim() != universe.staticDim) {
            throw new IllegalArgumentException("builder was trained on " + net.staticDim()
                    + "-d card vectors, universe " + universe.code + " supplies "
                    + universe.staticDim);
        }
        this.scratch = net.scratch(universe.builderSize(), universe.size());
        // Pooled once for the whole run: the format is the SET, which does not change between
        // seats or steps. Over nCards, excluding the basics -- they are an artifact of the
        // candidate axis, not part of what the format contains.
        this.formatCtx = net.poolFormat(universe.statics, universe.size(), scratch);
        this.gpuSpell = GpuBuilderJ.ON && SPELL_REQUERY
                ? GpuBuilderJ.acquire(net, universe.statics, universe.builderSize(), formatCtx, SELFPLAY_SKILL,
                        SELFPLAY_IS_TRADITIONAL, universe.code)
                : null;
        if (landNet != null) {
            this.landScratch = landNet.scratch(universe.builderSize(), universe.size());
            this.landFormatCtx = landNet.poolFormat(universe.statics, universe.size(), landScratch);
        } else {
            this.landScratch = null;
            this.landFormatCtx = null;
        }
    }

    boolean factored() {
        return landNet != null;
    }

    private static final java.util.Map<DraftUniverse, boolean[]> LAND_SLOTS =
            new com.google.common.collect.MapMaker().weakKeys().makeMap();   // identity, and a universe is per GENERATION

    /**
     * Which builder slots are LANDS: the basics, and every set card whose Forge type line says
     * Land. Written into the corpus's format.json so Python never decides this for itself.
     */
    static boolean[] landSlots(DraftUniverse u) {
        return LAND_SLOTS.computeIfAbsent(u, k -> {
            final boolean[] out = new boolean[k.builderSize()];
            for (int j = 0; j < k.builderSize(); j++) {
                if (j >= k.size()) {
                    out[j] = true;
                    continue;
                }
                final PaperCard c = FModel.getMagicDb().getCommonCards().getUniqueByName(k.names[j]);
                if (c == null) {
                    throw new IllegalStateException("cannot resolve '" + k.names[j] + "' to decide "
                            + "whether it is a land");
                }
                out[j] = c.getRules().getType().isLand();
            }
            return out;
        });
    }

    /**
     * Build one seat's deck from its drafted pool.
     *
     * @param pool the 45 cards the seat drafted, as Forge hands them back
     */
    Deck build(int seat, List<PaperCard> pool) {
        seatRng.set(new Random(seed * 0x9E3779B97F4A7C15L + (seat + 1) * 0xC2B2AE3D27D4EB4FL));
        if (landNet != null) {
            return buildFactored(seat, pool);
        }
        final int slots = universe.builderSize();
        final float[] limits = new float[slots];
        final float[] counts = new float[slots];
        // Drafted cards: capped at how many were physically drafted. Basics: free, at the
        // universe's own limit -- a real limited builder takes as many as it needs.
        for (PaperCard c : pool) {
            final int j = universe.builderIndexOf(c.getName());
            if (j >= 0 && j < universe.size()) {
                limits[j] += 1f;
            }
        }
        for (int j = universe.size(); j < slots; j++) {
            limits[j] = universe.limits[j];
        }

        final float[] logits = new float[slots];
        final boolean[] legal = new boolean[slots];
        final double[] pr = new double[slots];
        final int[] cand = new int[slots];

        // *** THE ONE AND ONLY NET QUERY, AT THE EMPTY PREFIX. ***
        final float value = net.forward(universe.statics, counts, limits, slots,
                formatCtx, SELFPLAY_SKILL, SELFPLAY_IS_TRADITIONAL, logits, legal, scratch);
        // target_share[j] = p(j) * DECK_SIZE -- how many copies of j the composition asks for.
        final double[] target = new double[slots];
        double max0 = Double.NEGATIVE_INFINITY;
        for (int j = 0; j < slots; j++) {
            if (legal[j]) {
                max0 = Math.max(max0, logits[j]);
            }
        }
        double z = 0.0;
        for (int j = 0; j < slots; j++) {
            if (legal[j]) {
                target[j] = Math.exp(logits[j] - max0);
                z += target[j];
            }
        }
        for (int j = 0; j < slots; j++) {
            target[j] = legal[j] ? target[j] / z * DECK_SIZE : 0.0;
        }

        for (int step = 0; step < DECK_SIZE; step++) {
            int n = 0;
            for (int j = 0; j < slots; j++) {
                // Legality is recomputed from the LIVE counts; the net is not consulted again.
                legal[j] = limits[j] - counts[j] > 0f && limits[j] > 0f;
                if (legal[j]) {
                    cand[n++] = j;
                }
            }
            if (n == 0) {
                // Every copy of every pool card is placed and the basics are exhausted. Cannot
                // happen with a 30-copy basic cap, so it means the limits are not what they claim.
                throw new IllegalStateException("seat " + seat + " ran out of legal cards at step "
                        + step + " of " + DECK_SIZE + " -- the pool limits are wrong");
            }
            final int slot = pickByDeficit(target, counts, cand, n, pr);
            if (corpus != null) {
                corpus.addStep(pod, seat, step, BuildCorpus.KIND_WHOLE, cand, n, slot, (float) pr[slot],
                        value, counts, limits);
            }
            counts[cand[slot]] += 1f;
        }
        return toDeck(seat, pool, counts, slots);
    }

    private float[] poolLimits(List<PaperCard> pool) {
        final int slots = universe.builderSize();
        final float[] limits = new float[slots];
        for (PaperCard c : pool) {
            final int j = universe.builderIndexOf(c.getName());
            if (j >= 0 && j < universe.size()) {
                limits[j] += 1f;
            }
        }
        for (int j = universe.size(); j < slots; j++) {
            limits[j] = universe.limits[j];
        }
        return limits;
    }

    /** softmax(logits) over the slots where {@code in} holds; 0 elsewhere. */
    private static double[] groupSoftmax(float[] logits, boolean[] in, int slots) {
        final double[] p = new double[slots];
        double mx = Double.NEGATIVE_INFINITY;
        for (int j = 0; j < slots; j++) {
            if (in[j]) {
                mx = Math.max(mx, logits[j]);
            }
        }
        double z = 0.0;
        for (int j = 0; j < slots; j++) {
            if (in[j]) {
                p[j] = Math.exp(logits[j] - mx);
                z += p[j];
            }
        }
        for (int j = 0; j < slots; j++) {
            p[j] = in[j] ? p[j] / z : 0.0;
        }
        return p;
    }

    /**
     * DraftRollout: what a factored build decided, per seat -- the final counts, the spell net's shares over its
     * group, the land count, the pool
     * limits. The rollout's build deviations sit where this builder was closest to indifferent: the lowest-share
     * played spell against the highest-share bench spell, L +- 1, one land for another.
     */
    static final class Trace {
        float[] counts;
        float[] limits;
        double[] spellShare;
        boolean[] spellG;
        boolean[] landG;
        int nLands;
        /** The build's swap pass, as "out -> in (+gap)" entries; null when it swapped nothing or is off. */
        String swaps;
    }

    final java.util.Map<Integer, Trace> traces = new java.util.concurrent.ConcurrentHashMap<>();
    /** DraftRollout: force the land count of the NEXT build of this seat (-1 = the policy's). */
    final java.util.Map<Integer, Integer> forceLands = new java.util.concurrent.ConcurrentHashMap<>();
    /** DraftRollout's SPLASH-CUT: force the SPELLS of the NEXT build of this seat (counts over builder slots; only spell
     *  slots are read). The lands are then built for exactly those spells, as for its own. */
    final java.util.Map<Integer, float[]> forceSpells = new java.util.concurrent.ConcurrentHashMap<>();

    /** A runaway expected swap count is capped here, as the 17lands sideboarder's decode capped it. */
    static final int BOARD_MAX_SWAPS = 6;

    /**
     * The sideboard head's served per-card value input: set code -> card name (lower case) -> within-set win-when-drawn
     * z, from the spell net's sidecar ({@code <blob>.wwd.tsv}, tools/export_sideboard_wwd.py). A card absent from its
     * set's table (never drawn, or a basic) is served as MISSING, the flag the head was trained with.
     */
    static volatile java.util.Map<String, java.util.Map<String, Float>> SB_WWD_TABLE;

    static java.util.Map<String, java.util.Map<String, Float>> loadSbWwd(String blobPath) throws java.io.IOException {
        final java.nio.file.Path side = java.nio.file.Paths.get(blobPath + ".wwd.tsv");
        if (!java.nio.file.Files.exists(side)) {
            throw new IllegalStateException("the spell net's sideboard head reads a per-card value input, and its "
                    + "sidecar " + side + " is missing (tools/export_sideboard_wwd.py writes it)");
        }
        final java.util.Map<String, java.util.Map<String, Float>> t = new java.util.HashMap<>();
        for (String ln : java.nio.file.Files.readAllLines(side)) {
            if (ln.isEmpty() || ln.startsWith("#")) {
                continue;
            }
            final String[] f = ln.split("\t");
            t.computeIfAbsent(f[0], k -> new java.util.HashMap<>())
                    .put(f[1].toLowerCase(java.util.Locale.ROOT), Float.parseFloat(f[2]));
        }
        return t;
    }

    /** (slots x 2) [z, missing] for this universe's builder axis. */
    private float[] sbWwdFeatures(int slots) {
        final java.util.Map<String, java.util.Map<String, Float>> t = SB_WWD_TABLE;
        if (t == null || !t.containsKey(universe.code)) {
            throw new IllegalStateException("no sideboard value table for " + universe.code);
        }
        final java.util.Map<String, Float> m = t.get(universe.code);
        final float[] f = new float[slots * BuilderNet.SB_WWD];
        for (int j = 0; j < slots; j++) {
            final Float z = j < universe.size() ? m.get(universe.names[j].toLowerCase(java.util.Locale.ROOT)) : null;
            f[2 * j] = z == null ? 0f : z;
            f[2 * j + 1] = z == null ? 1f : 0f;
        }
        return f;
    }

    /**
     * SIDEBOARDING with the SPELL net's own head ({@link BuilderNet#sideboard}): the deck being boarded goes in as
     * the deck view, and each pool card gets a bring-in and a take-out logit against it. The deck moves by k swaps,
     * k = round(min(sum p_in, sum p_out)) -- the expected number of cards to move, which is zero whenever that
     * rounds to zero, so keeping the deck is the head's own answer (tools/train_builder_sideboard.py) -- the k
     * likeliest ins against the k likeliest outs.
     *
     * <p>*** SPELLS ONLY, THEN THE MANA SOLVE REBUILDS THE LANDS. *** The head swaps spell for spell; the lands are then
     * rebuilt for the boarded spells by the same limited mana solve a game-1 build runs, at the deck's land count. A
     * card brought in off colour gets its sources as every mana base does, instead of sitting in a deck that cannot
     * cast it, and a swap can never change the land count. No swap: the deck is returned untouched.
     *
     * <p>Writes no corpus row, so it is refused under one. Synchronized because the pod's games run on several
     * threads and share this builder's scratch.
     */
    synchronized Deck board(int seat, List<PaperCard> pool, Deck current, float[] opp, int[] swapsOut) {
        return board(seat, pool, current, opp, swapsOut, -1);
    }

    /** As above; {@code forceK} >= 0 makes exactly that many swaps (the head's likeliest ones) whatever k it would
     *  choose -- the counterfactual board a sideboard deviation replays. */
    synchronized Deck board(int seat, List<PaperCard> pool, Deck current, float[] opp, int[] swapsOut, int forceK) {
        if (!net.hasSideboard()) {
            throw new IllegalStateException("the spell net carries no sideboard head");
        }
        if (corpus != null) {
            throw new IllegalStateException("sideboarding under a build corpus: its rows would not describe the deck");
        }
        final boolean[] isLand = landSlots(universe);
        final int slots = universe.builderSize();
        final float[] limits = poolLimits(pool);
        final float[] counts = new float[slots];
        for (java.util.Map.Entry<PaperCard, Integer> e : current.getMain()) {
            final int j = universe.builderIndexOf(e.getKey().getName());
            if (j < 0) {
                throw new IllegalStateException("'" + e.getKey().getName() + "' is in the deck but not on the builder's"
                        + " axis for " + universe.code);
            }
            counts[j] += e.getValue();
        }
        for (int j = 0; j < slots; j++) {
            if (counts[j] > limits[j]) {
                throw new IllegalStateException("the deck plays " + counts[j] + " " + universe.names[j]
                        + " but the pool holds " + limits[j]);
            }
        }
        final float[] li = new float[slots];
        final float[] lo = new float[slots];
        net.sideboard(universe.statics, counts, limits, slots, formatCtx, SELFPLAY_SKILL, SELFPLAY_IS_TRADITIONAL, opp,
                net.hasSbWwd() ? sbWwdFeatures(slots) : null, li, lo, scratch);
        final List<Integer> ins = new ArrayList<>();
        final List<Integer> outs = new ArrayList<>();
        double expIn = 0.0;
        double expOut = 0.0;
        for (int j = 0; j < slots; j++) {
            if (isLand[j]) {
                continue;                   // lands are the mana solve's, below
            }
            if (limits[j] > 0f && limits[j] - counts[j] > 0f) {
                ins.add(j);
                expIn += 1.0 / (1.0 + Math.exp(-li[j]));
            }
            if (counts[j] > 0f) {
                outs.add(j);
                expOut += 1.0 / (1.0 + Math.exp(-lo[j]));
            }
        }
        int k = forceK >= 0 ? forceK : (int) Math.round(Math.min(expIn, expOut));
        k = Math.max(0, Math.min(Math.min(k, BOARD_MAX_SWAPS), Math.min(ins.size(), outs.size())));
        swapsOut[0] = k;
        if (k == 0) {
            return current;
        }
        ins.sort((x, y) -> Float.compare(li[y], li[x]));
        outs.sort((x, y) -> Float.compare(lo[y], lo[x]));
        final float[] next = counts.clone();
        for (int i = 0; i < k; i++) {
            next[ins.get(i)] += 1f;
            next[outs.get(i)] -= 1f;
        }
        // ---- the lands, rebuilt for the boarded spells by the limited mana solve, as the build itself solves them ----
        int nLands = 0;
        final boolean[] landG = new boolean[slots];
        final boolean[] spellG = new boolean[slots];
        for (int j = 0; j < slots; j++) {
            if (isLand[j]) {
                nLands += Math.round(next[j]);
                next[j] = 0f;
                landG[j] = limits[j] > 0f;
            } else {
                spellG[j] = limits[j] > 0f;
            }
        }
        return limitedManaSolve(seat, pool, next, spellG, landG, limits, null, nLands, slots, DECK_SIZE, false);
    }

    private Deck buildFactored(int seat, List<PaperCard> pool) {
        return buildFactored(seat, pool, poolLimits(pool), new float[universe.builderSize()], DECK_SIZE,
                LAND_MIN, LAND_MAX, FIXED_LANDS, SPELL_REQUERY);
    }

    /** A constructed deck is 60 cards. */
    static final int CONSTRUCTED_DECK_SIZE = 60;
    /** Constructed land-count candidates: the land net's count, within [min, max]. */
    static final int CONSTRUCTED_LAND_MIN = 16;
    static final int CONSTRUCTED_LAND_MAX = 28;

    /**
     * A constructed 60 around cards already chosen: {@code placed} (per builder slot) are in the deck before any query, and
     * the land count is fixed at {@code lands}. With placed + lands = the deck size the spell step has nothing to fill,
     * so this re-picks only the LANDS for a given set of spells -- the mana teacher's options for those spells, as in
     * a build, rather than a mana base left over from other spells.
     */
    synchronized Deck buildConstructedAround(int seat, float[] placed, int lands) {
        if (landNet == null) {
            throw new IllegalStateException("a constructed build needs the factored builder");
        }
        final int slots = universe.builderSize();
        final float[] limits = new float[slots];
        System.arraycopy(universe.limits, 0, limits, 0, slots);
        final float[] counts = java.util.Arrays.copyOf(placed, slots);
        seatRng.set(new Random(seed * 0x9E3779B97F4A7C15L + (seat + 1) * 0xC2B2AE3D27D4EB4FL));
        return buildFactored(seat, java.util.Collections.emptyList(), limits, counts, CONSTRUCTED_DECK_SIZE,
                CONSTRUCTED_LAND_MIN, CONSTRUCTED_LAND_MAX, lands, true);
    }

    /**
     * {@code counts} holds the cards placed before the build (a constructed deck's spells; zeros in limited): every query sees
     * them, and the spell step fills {@code deckSize - lands - placed} more.
     */
    private Deck buildFactored(int seat, List<PaperCard> pool, float[] limits, float[] counts,
                               int deckSize, int landMin, int landMax, int fixedLands, boolean requery) {
        final int slots = universe.builderSize();
        int placed0 = 0;
        for (float c : counts) {
            placed0 += Math.round(c);
        }
        final boolean[] isLand = landSlots(universe);

        // *** THE NET QUERIES, ALL AT THE EMPTY PREFIX, ALL ON THE SAME POOL. ***
        final float[] lgL = new float[slots];
        final float[] lgS = new float[slots];
        final boolean[] legal0 = new boolean[slots];
        final float vL = landNet.forward(universe.statics, counts, limits, slots, landFormatCtx,
                SELFPLAY_SKILL, SELFPLAY_IS_TRADITIONAL, lgL, legal0, landScratch);
        // A spell net that reads the land count is queried once the count is decided (below); it reads nothing else
        // the land step changes, so for any other spell net the order of the queries changes no number.
        float vS = net.hasLand() ? 0f : net.forward(universe.statics, counts, limits, slots, formatCtx,
                SELFPLAY_SKILL, SELFPLAY_IS_TRADITIONAL, lgS, legal0, scratch);

        final boolean[] spellG = new boolean[slots];
        final boolean[] landG = new boolean[slots];
        int spellsAvail = 0;
        for (int j = 0; j < slots; j++) {
            spellG[j] = legal0[j] && !isLand[j];
            landG[j] = legal0[j] && isLand[j];
            if (spellG[j]) {
                spellsAvail += Math.round(limits[j]);
            }
        }

        // ---- 1. LAND COUNT ----
        final int lo;
        final int hi;
        final int nL;
        final int[] candL;
        final double[] prL;
        double mx = Double.NEGATIVE_INFINITY;
        if (landNet.hasLandHead()) {
            // CATEGORICAL (DeckBuilderNet.land_count_head): one logit per count, read from the context of the land
            // query just made, over the head's counts that leave room for the cards already placed and that the pool
            // can fill with spells. The Gaussian's [landMin, landMax] is its own bound and does not apply.
            final int h0 = landNet.landHeadMin();
            final float[] lc = new float[landNet.landHeadCounts()];
            landNet.landCountLogits(landScratch, lc);
            lo = Math.max(h0, deckSize - spellsAvail);
            hi = Math.min(h0 + lc.length - 1, deckSize - placed0);
            if (hi < lo) {
                throw new IllegalStateException("no land count in the head's range [" + h0 + ", "
                        + (h0 + lc.length - 1) + "] fits a " + deckSize + "-card deck with " + placed0
                        + " cards placed and " + spellsAvail + " spells in the pool");
            }
            nL = hi - lo + 1;
            candL = new int[nL];
            prL = new double[nL];
            for (int i = 0; i < nL; i++) {
                candL[i] = lo + i;
                prL[i] = lc[candL[i] - h0];
                mx = Math.max(mx, prL[i]);
            }
        } else {
            final double[] pAll = groupSoftmax(lgL, legal0, slots);
            double lhat = 0.0;
            for (int j = 0; j < slots; j++) {
                if (landG[j]) {
                    lhat += pAll[j];
                }
            }
            lhat = lhat * deckSize + landOffset;
            lo = Math.max(landMin, deckSize - spellsAvail);
            hi = Math.max(lo, landMax);
            nL = hi - lo + 1;
            candL = new int[nL];
            prL = new double[nL];
            final double sigma = Math.exp(landLogSigma);
            for (int i = 0; i < nL; i++) {
                candL[i] = lo + i;
                final double d = (candL[i] - lhat) / sigma;
                prL[i] = -0.5 * d * d;
                mx = Math.max(mx, prL[i]);
            }
        }
        final int iL;
        // *** A FIXED COUNT IS DECODED GREEDILY. *** The count played is the fixed one (or a deviation's), so a sample
        // here would decide nothing and only spend a draw of the seat's stream, shifting every spell draw after it.
        final float landTemp = fixedLands > 0 ? 0f : temperature;
        if (landTemp <= 1e-6f) {
            int best = 0;
            for (int i = 1; i < nL; i++) {
                if (prL[i] > prL[best]) {
                    best = i;
                }
            }
            java.util.Arrays.fill(prL, 0.0);
            prL[best] = 1.0;
            iL = best;
        } else {
            double z = 0.0;
            for (int i = 0; i < nL; i++) {
                prL[i] = Math.exp((prL[i] - mx) / landTemp);
                z += prL[i];
            }
            // *** A LAND COUNT BELOW THE FLOOR IS NEVER DRAWN (LAND_FLOOR). *** The head's prior gives every
            // count outside 16-18 a tiny weight so that one can GROW if the land deviations' labels favour it; sampled
            // as it stands, that weight is a random try at 27 or 32 lands about once in five thousand decks. Counts
            // whose probability is below the floor are cut and the rest renormalised, so a count enters only once
            // the trained head has raised it there; the recorded mu is the renormalised probability actually drawn from.
            // The most likely count is never cut: its probability is at least 1/nL, above any floor below that.
            if (LAND_FLOOR < 1.0 / nL) {
                double z2 = 0.0;
                for (int i = 0; i < nL; i++) {
                    if (prL[i] / z < LAND_FLOOR) {
                        prL[i] = 0.0;
                    }
                    z2 += prL[i];
                }
                z = z2;
            }
            double r = rng().nextDouble() * z;
            int pick = nL - 1;
            for (int i = 0; i < nL; i++) {
                r -= prL[i];
                if (r <= 0) {
                    pick = i;
                    break;
                }
            }
            for (int i = 0; i < nL; i++) {
                prL[i] /= z;
            }
            iL = pick;
        }
        final Integer forcedL = forceLands.remove(seat);
        final int nLands = forcedL != null ? Math.max(lo, Math.min(hi, forcedL))
                : fixedLands > 0 ? Math.max(lo, Math.min(hi, fixedLands)) : candL[iL];
        int row = 0;
        if (corpus != null) {
            // A FIXED or forced count is what the deck actually plays: record THAT (mu 1, deterministic), or the corpus
            // says L=16 over a deck with 23 spells + 17 lands and FactoredBuildBatcher.seat refuses it (Phase 4 gen 10).
            final int iRec = nLands != candL[iL] ? nLands - lo : iL;
            final float muRec = nLands != candL[iL] ? 1f : (float) prL[iL];
            corpus.addStep(pod, seat, row, BuildCorpus.KIND_LAND_COUNT, candL, nL, iRec, muRec,
                    vL, counts, limits);
        }
        row++;
        final float landIn = net.hasLand() ? (float) nLands : BuilderNet.NO_LAND_COUNT;
        if (net.hasLand()) {
            vS = net.forward(universe.statics, counts, limits, slots, formatCtx, SELFPLAY_SKILL,
                    SELFPLAY_IS_TRADITIONAL, null, landIn, lgS, new boolean[slots], scratch);
        }

        // ---- 2. SPELLS: 40 - L over spell slots ----
        final float[] fs = forceSpells.remove(seat);
        if (fs != null) {
            for (int j = 0; j < slots; j++) {
                if (spellG[j]) {
                    counts[j] = fs[j];
                }
            }
        } else if (requery) {
            // A copy: lgS stays the empty-prefix query, which is what the seat's trace reports below.
            final int nS = deckSize - nLands - placed0;
            if (!postPassOn()) {
                row = apportionRequery(seat, row, nS, spellG, limits, counts, landIn, lgS.clone(), vS, null, null);
            } else {
                // *** THE SHAPE PASS AFTER THE RE-QUERY DECODE: THE PASS'S DECK IS THE BUILD. *** As for the
                // empty-prefix decode below: the decode's rows are held, the pass rebuilds the spells by rule, and a
                // changed deck is decoded again by the FORCED re-query decode and that decode is recorded, so the deck
                // that plays is the deck the builder is credited for. Credited as a
                // whole deck (the trainers' --build-credit deck), it trains "as though the decode drew it": one deck
                // ratio, so a forced card the policy priced low is one factor of it, never a runaway row of its own.
                final float[] before = counts.clone();
                final List<Object[]> held = new ArrayList<>();
                final int rowEnd = apportionRequery(seat, row, nS, spellG, limits, counts, landIn, lgS.clone(), vS,
                        null, held);
                final float[] swapped = postPasses(seat, counts, spellG, limits, slots);
                if (swapped == null) {
                    if (corpus != null) {
                        for (Object[] h : held) {
                            corpus.addStep(pod, seat, (int) h[0], BuildCorpus.KIND_SPELL, (int[]) h[1], (int) h[2],
                                    (int) h[3], (float) h[4], (float) h[5], (float[]) h[6], (float[]) h[7]);
                        }
                    }
                    row = rowEnd;
                } else {
                    System.arraycopy(before, 0, counts, 0, slots);
                    row = apportionRequery(seat, row, nS, spellG, limits, counts, landIn, lgS.clone(), vS, swapped,
                            null);
                }
            }
        } else if (!postPassOn()) {
            row = apportion(seat, row, BuildCorpus.KIND_SPELL, groupSoftmax(lgS, spellG, slots),
                    deckSize - nLands - placed0, spellG, limits, counts, vS);
        } else {
            // *** THE SHAPE PASS: THE PASS'S DECK IS THE BUILD. *** The decode runs as always but its rows are held;
            // the pass then rebuilds the spells by rule (shapePass). When it keeps the decode's deck the held rows are
            // written as they are -- the same picks, probabilities and draws as without the pass. Otherwise the
            // spells are decoded again FORCED to the pass's deck and that decode is recorded
            // (apportionForced), so the deck that plays is the deck the builder is credited and trained for.
            final double[] shareS = groupSoftmax(lgS, spellG, slots);
            final int nS = deckSize - nLands - placed0;
            final float[] before = counts.clone();
            final List<Object[]> held = new ArrayList<>();
            final int rowEnd = apportion(seat, row, BuildCorpus.KIND_SPELL, shareS, nS, spellG, limits, counts, vS,
                    held);
            final float[] swapped = postPasses(seat, counts, spellG, limits, slots);
            if (swapped == null) {
                if (corpus != null) {
                    for (Object[] h : held) {
                        corpus.addStep(pod, seat, (int) h[0], BuildCorpus.KIND_SPELL, (int[]) h[1], (int) h[2],
                                (int) h[3], (float) h[4], (float) h[5], (float[]) h[6], (float[]) h[7]);
                    }
                }
                row = rowEnd;
            } else {
                System.arraycopy(before, 0, counts, 0, slots);
                row = apportionForced(seat, row, shareS, nS, spellG, limits, counts, vS, swapped);
            }
        }
        // ---- 3. MANA: L over land slots ----
        // The mana draws get their OWN per-seat stream: a forced spell step (the splash-cut) consumes no spell draws,
        // and without this its lands would differ by the RNG's offset as well as by the spells they are built for.
        seatRng.set(new Random(seed * 0x9E3779B97F4A7C15L + (seat + 1) * 0xC2B2AE3D27D4EB4FL + 0x2545F4914F6CDD1DL));
        if (deckSize == CONSTRUCTED_DECK_SIZE) {
            // ---- 3. MANA (constructed): the option net picks one of the mana teacher's options for these spells ----
            final ManaOptionChoice mo = chooseManaOption(counts, isLand, nLands, slots);
            for (int j = 0; j < slots; j++) {
                if (isLand[j] && counts[j] != 0f) {
                    throw new IllegalStateException("constructed mana options: land slot " + universe.names[j]
                            + " already holds copies before the mana step");
                }
                counts[j] += mo.lands[mo.chosen][j];
            }
            if (corpus != null) {
                try {
                    corpus.addManaOption(pod, seat, mo.feats, mo.p, mo.chosen, mo.castable, mo.lands, isLand, slots);
                } catch (java.io.IOException e) {
                    throw new java.io.UncheckedIOException(e);
                }
            }
            final Trace tr = new Trace();
            tr.spellShare = groupSoftmax(lgS, spellG, slots);
            tr.limits = limits.clone();
            tr.spellG = spellG;
            tr.landG = landG;
            tr.nLands = nLands;
            tr.counts = counts.clone();
            tr.swaps = swapNotes.remove(seat);
            traces.put(seat, tr);
            return toDeck(seat, pool, counts, slots, deckSize);
        }
        if (!LAND_FACTS.isEmpty()) {
            throw new IllegalStateException("the stack's land_facts.tsv is the constructed mana teacher's; a " + deckSize
                    + "-card build has no teacher");
        }
        // ---- 3. LANDS (limited): the limited mana solve, for the spells just placed ----
        return limitedManaSolve(seat, pool, counts, spellG, landG, limits, groupSoftmax(lgS, spellG, slots), nLands,
                slots, deckSize, true);
    }

    /**
     * the stack's mana_worth.tsv (REQUIRED for a limited build; a "name TAB value" win-when-CAST table): a limited
     * build's lands come from ManaSim.solveLimited -- the swap search that maximises the value the limited goldfish
     * casts over turns 1-6, each spell's value floored at 0 -- over LIMITED_MANA_SAMPLES sampled orders, with the
     * land table the stack's goldfish_facts.tsv. The served bundles name both (azagent.properties); there is no other limited mana
     * builder.
     */
    static final String LIMITED_MANA_SOLVE = Stack.file(Stack.MANA_WORTH);
    static final int LIMITED_MANA_SAMPLES = 1000;
    private static volatile java.util.Map<String, Double> lmsTable;
    /** Pools holding an unvalued utility land: played in place of a basic, held out (the other half), or no basic to
     *  replace without leaving a spell uncastable. */
    static final java.util.concurrent.atomic.AtomicLong LMS_UTILITY_FORCED = new java.util.concurrent.atomic.AtomicLong(),
            LMS_UTILITY_HELD_OUT = new java.util.concurrent.atomic.AtomicLong(),
            LMS_UTILITY_NO_BASIC = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The pool's utility land (ManaSim.isUtilityLand) that the mana table has no value for, the solve may place, and the
     * solve left out; the first by name when there are several; null when none.
     */
    private static String unvaluedUtility(ManaSim.LimitedDeck ld, java.util.Map<String, Integer> poolLands,
                                          java.util.Set<String> allowed, java.util.Map<String, Integer> lands) {
        for (String n : new java.util.TreeSet<>(ld.utility)) {
            if (poolLands.getOrDefault(n, 0) > 0 && allowed.contains(n) && !lmsTable.containsKey(n)
                    && lands.getOrDefault(n, 0) == 0) {
                return n;
            }
        }
        return null;
    }

    /**
     * Is this build in the half that plays its unvalued utility land? A function of the pool's cards and the seat alone,
     * so a rerun of the same draft builds the same deck, and the split falls across pools, not by a counter that depends
     * on thread order.
     */
    static boolean exploresUtility(List<PaperCard> pool, int seat) {
        final List<String> names = new ArrayList<>();
        for (PaperCard c : pool) {
            names.add(c.getName());
        }
        java.util.Collections.sort(names);
        int h = seat;
        for (String n : names) {
            h = 31 * h + n.hashCode();
        }
        h ^= h >>> 16;
        h *= 0x45d9f3b;
        h ^= h >>> 16;
        return (h & 1) == 0;
    }

    /**
     * *** THE JOINT SEARCH STARTS WITH THE POOL'S FIXING IN THE DECK. *** Every copy the pool holds of a land that makes
     * two or more of the deck's colours (a dual, a fetch of basics) replaces a basic -- the most numerous one, so the
     * colours stay balanced -- unless that would leave a spell uncastable. A fixing land's gain over a basic shows only in
     * the few sampled games that draw it and were short a colour, so from a start of basics its swap in rarely clears the
     * noise bar even when it is better; started in, it leaves only when swapping it OUT clears the bar.
     */
    private static java.util.TreeMap<String, Integer> fixingStart(ManaSim.LimitedDeck ld,
            java.util.TreeMap<String, Integer> start, java.util.Map<String, Integer> poolLands,
            java.util.Set<String> allowed) {
        final java.util.TreeMap<String, Integer> lands = new java.util.TreeMap<>(start);
        lands.values().removeIf(q -> q == 0);
        int deckCols = 0;
        for (int c = 0; c < 5; c++) {
            deckCols |= ld.sp.totalPips[c] > 0 ? 1 << c : 0;
        }
        final boolean castable = ManaSim.missing(ld.sp, lands, lmsFacts) == 0;
        for (String n : new java.util.TreeSet<>(poolLands.keySet())) {
            final ManaSim.Fact f = lmsFacts.get(n);
            if (f == null || ManaSim.BASICS.containsKey(n) || !allowed.contains(n)
                    || Integer.bitCount((f.free | f.fetch) & deckCols) < 2) {
                continue;
            }
            for (int q = 0; q < poolLands.get(n); q++) {
                String basic = null;
                for (java.util.Map.Entry<String, Integer> e : lands.entrySet()) {
                    if (ManaSim.BASICS.containsKey(e.getKey()) && e.getValue() > 0
                            && (basic == null || e.getValue() > lands.get(basic))) {
                        basic = e.getKey();
                    }
                }
                if (basic == null) {
                    break;
                }
                final java.util.TreeMap<String, Integer> trial = new java.util.TreeMap<>(lands);
                if (trial.merge(basic, -1, Integer::sum) == 0) {
                    trial.remove(basic);
                }
                trial.merge(n, 1, Integer::sum);
                if (castable && ManaSim.missing(ld.sp, trial, lmsFacts) != 0) {
                    break;
                }
                lands.clear();
                lands.putAll(trial);
            }
        }
        return lands;
    }

    /** Limited mana solves by the stack's table, and by mana spent (no spell of the deck in the table). */
    static final java.util.concurrent.atomic.AtomicLong LMS_VALUED = new java.util.concurrent.atomic.AtomicLong(),
            LMS_MANA_SPENT = new java.util.concurrent.atomic.AtomicLong();
    private static volatile java.util.Map<String, ManaSim.Fact> lmsFacts;
    private static final java.util.Map<Integer, int[][]> LMS_ORDERS = new java.util.concurrent.ConcurrentHashMap<>();

    /** The limited mana solve for the spells in {@code counts}; {@code record}: keep the build's trace for this seat
     *  (a game-1 build), not for a sideboard rebuild. */
    private Deck limitedManaSolve(int seat, List<PaperCard> pool, float[] counts, boolean[] spellG, boolean[] landG,
                                  float[] limits, double[] spellShare, int nLands, int slots, int deckSize,
                                  boolean record) {
        if (LIMITED_MANA_SOLVE.isEmpty()) {
            throw new IllegalStateException("a limited build needs the stack's mana_worth.tsv (its win-when-cast table) and "
                    + "the stack's goldfish_facts.tsv: the limited mana solve is the only limited mana builder (a served bundle's "
                    + "azagent.properties names both)");
        }
        if (lmsTable == null || lmsFacts == null) {
            synchronized (NetBuilder.class) {
                if (lmsTable == null) {
                    final java.util.Map<String, Double> t = new java.util.HashMap<>();
                    try {
                        for (String l : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(LIMITED_MANA_SOLVE))) {
                            final String[] f = l.split("\t");
                            if (f.length >= 2) {
                                try {
                                    t.put(f[0].toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[1]));
                                } catch (NumberFormatException ignored) {
                                    // a header line
                                }
                            }
                        }
                        if (DraftPlay.GOLDFISH_FACTS.isEmpty()) {
                            throw new IllegalStateException("the stack's mana_worth.tsv needs the stack's goldfish_facts.tsv");
                        }
                        lmsFacts = ManaSim.readFacts(java.nio.file.Paths.get(DraftPlay.GOLDFISH_FACTS));
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                    lmsTable = t;
                }
            }
        }
        final java.util.Map<String, PaperCard> inPool = new java.util.HashMap<>();
        for (PaperCard c : pool) {
            inPool.putIfAbsent(c.getName().toLowerCase(java.util.Locale.ROOT), c);
        }
        final java.util.Map<String, Integer> slotOf = new java.util.HashMap<>();
        final java.util.Map<PaperCard, Integer> spells = new java.util.LinkedHashMap<>();
        final List<PaperCard> poolLandCards = new ArrayList<>();
        final java.util.Map<String, Integer> poolLands = new java.util.HashMap<>();
        for (int j = 0; j < slots; j++) {
            if (universe.names[j] == null) {
                continue;
            }
            final String n = universe.names[j].toLowerCase(java.util.Locale.ROOT);
            slotOf.putIfAbsent(n, j);
            final boolean spell = spellG[j] && counts[j] > 0.5f;
            final boolean poolLand = landG[j] && limits[j] > 0f && !ManaSim.BASICS.containsKey(n);
            if (!spell && !poolLand) {
                continue;
            }
            PaperCard pc = inPool.get(n);
            if (pc == null) {
                pc = FModel.getMagicDb().getCommonCards().getUniqueByName(universe.names[j]);
            }
            if (spell) {
                spells.merge(pc, Math.round(counts[j]), Integer::sum);
            } else {
                poolLandCards.add(pc);
                poolLands.put(n, Math.round(limits[j]));
            }
        }
        final ManaSim.LimitedDeck ld = new ManaSim.LimitedDeck(spells, poolLandCards);
        // the lands the solve may choose: the mana step's own rule (liveLandGroup), so a dual needs both its colours
        final boolean[] live = liveLandGroup(landG, counts, slots);
        final java.util.Set<String> allowed = new java.util.HashSet<>();
        for (int j = 0; j < slots; j++) {
            if (live[j] && universe.names[j] != null) {
                allowed.add(universe.names[j].toLowerCase(java.util.Locale.ROOT));
            }
        }
        final double[] worth = new double[ld.sp.names.size()];
        // *** NO VALUES, MANA SPENT. *** A deck none of whose spells the table values (a set the stack has never
        // measured: a cold start) is solved for the mana it spends, each spell worth its mana value; with no values
        // every spell would be worth 0 and no land swap could ever clear the test. A deck with any valued spell keeps
        // the table, so one table's units never mix with mana value inside a deck.
        boolean valued = false;
        for (int k = 0; k < worth.length && !valued; k++) {
            valued = lmsTable.containsKey(ld.sp.names.get(k));
        }
        for (int k = 0; k < worth.length; k++) {
            worth[k] = valued ? Math.max(0.0, lmsTable.getOrDefault(ld.sp.names.get(k), 0.0)) : ld.sp.mv[k];
        }
        (valued ? LMS_VALUED : LMS_MANA_SPENT).incrementAndGet();
        ManaSim.setRiders(ld, lmsTable);
        final int[][] orders = LMS_ORDERS.computeIfAbsent(deckSize, k -> ManaSim.orders(LIMITED_MANA_SAMPLES, 1, k));
        // *** WITH THE JOINT SEARCH ON, IT ALONE MOVES THE LANDS. *** The solve's climb judges a swap by its own table
        // (mana_worth, or mana value when that is empty) and the joint search then judges the same lands again by the
        // per-cast values the loop refits (cast_value): two scores for one choice, and the joint search, climbing one
        // swap at a time past a noise bar, cannot undo a start the first score chose. So the joint search starts from the
        // solve's own start (basics by pips, made castable) and makes every land move by its one score.
        final JointCands jc = jointOn() ? jointCands.remove(seat) : null;
        java.util.TreeMap<String, Integer> lands;
        if (jc != null) {
            lands = fixingStart(ld, ManaSim.makeCastable(ld.sp, ManaSim.startBase(ld.sp, nLands), lmsFacts), poolLands,
                    allowed);
        } else {
            lands = ManaSim.solveLimited(ld, nLands, lmsFacts, orders, worth, poolLands, allowed, 50);
        }
        // *** AN UNVALUED UTILITY LAND IS PLAYED IN HALF THE DECKS THAT HOLD ONE. *** A utility land the table has no
        // value for earns no rider, so the solve never plays it, its games never draw it, and it never gets the value
        // that would let the solve weigh it. Half the pools that hold one (a fixed half: exploresUtility) play one copy
        // in place of the basic the solve's own swap test loses least to (ManaSim.withUtility); the other half are
        // solved as they stand. A land with a value is the rider's to place, never forced. Only in a deck solved by mana
        // spent (a set the stack has no values for): a valued set's table may simply hold no land rows (the served 11-19
        // win-when-cast table holds none), and its builds are not this rule's to change.
        final String util = valued ? null : unvaluedUtility(ld, poolLands, allowed, lands);
        if (util != null) {
            if (exploresUtility(pool, seat)) {
                final java.util.TreeMap<String, Integer> forced = ManaSim.withUtility(ld, lands, util, lmsFacts, orders,
                        worth);
                if (forced != null) {
                    lands = forced;
                    LMS_UTILITY_FORCED.incrementAndGet();
                } else {
                    LMS_UTILITY_NO_BASIC.incrementAndGet();
                }
            } else {
                LMS_UTILITY_HELD_OUT.incrementAndGet();
            }
        }
        if (jc != null) {
            lands = jointSearch(seat, pool, counts, spellG, slotOf, inPool, poolLandCards, poolLands, allowed, lands, jc,
                    orders, slots);
        }
        for (java.util.Map.Entry<String, Integer> e : lands.entrySet()) {
            final Integer j = slotOf.get(e.getKey());
            if (j == null) {
                throw new IllegalStateException("seat " + seat + ": the mana solve chose " + e.getKey()
                        + ", which has no slot in this set");
            }
            counts[j] += e.getValue();
        }
        if (record) {
            final Trace tr = new Trace();
            tr.spellShare = spellShare;
            tr.limits = limits.clone();
            tr.spellG = spellG;
            tr.landG = landG;
            tr.nLands = nLands;
            tr.counts = counts.clone();
            tr.swaps = swapNotes.remove(seat);
            traces.put(seat, tr);
        }
        return toDeck(seat, pool, counts, slots, deckSize);
    }

    /** the stack's build_values.tsv: the value table the forced shape pass reads ("name TAB wwd TAB measured"). */
    static final String WWD_TABLE = Stack.file(Stack.BUILD_VALUES);
    private static volatile java.util.Map<String, double[]> valueTableLoaded;

    /**
     * The stack's buildshape=1|2|3 (DEFAULT 0: off): the FORCED SHAPE pass (shapePass) -- the deck's spells decoded by rule to
     * the pool's top 1, 2 or 3 colours by good-card count, the limited mana solve then building the lands for them.
     * Needs a value table (the stack's build_values.tsv).
     */
    static final int SHAPE = Integer.parseInt(Stack.setting("buildshape").trim());
    /** This builder's forced shape (SHAPE unless a build-only run rebuilds the same pools for another: DraftPlay
     *  -Daz.buildshapes). */
    int shape = SHAPE;
    static final java.util.concurrent.atomic.AtomicLong SHAPE_DECKS = new java.util.concurrent.atomic.AtomicLong(),
            SHAPE_CHANGED = new java.util.concurrent.atomic.AtomicLong(),
            SHAPE_SHORT = new java.util.concurrent.atomic.AtomicLong(),
            SHAPE_SPLASH = new java.util.concurrent.atomic.AtomicLong();

    /** Whether the post-decode pass (the forced shape pass) runs. */
    boolean postPassOn() {
        return shape > 0;
    }

    /**
     * A value table file ("name TAB wwd TAB measured [TAB colour]", a header and # lines skipped), by lower-case name:
     * {wwd, measured 1/0, colour}. *** wwd RANKS CARDS INSIDE THE DECK'S COLOURS; colour (wwd + beta x GIH) ONLY CHOOSES
     * THE COLOURS (goodByColour). *** wwd is a within-deck contrast, the right comparison between two cards of one pair;
     * GIH carries how strong an archetype is, which only the choice between pairs needs (card_value_filter
     * .write_build_values). A three-column table was built with one value for both jobs, so its value serves both.
     */
    static java.util.Map<String, double[]> readValueTable(String path) {
        final java.util.Map<String, double[]> m = new java.util.HashMap<>();
        try {
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(path))) {
                final String[] f = ln.split("\t");
                if (f.length >= 3 && !ln.startsWith("#") && !"name".equals(f[0])) {
                    final double v = Double.parseDouble(f[1]);
                    m.put(f[0].toLowerCase(java.util.Locale.ROOT),
                            new double[]{v, Double.parseDouble(f[2]), f.length >= 4 ? Double.parseDouble(f[3]) : v});
                }
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("value table " + path, e);
        }
        return m;
    }

    /**
     * the stack's build_colour_terms.tsv (default off; tools/matchup_wwd --colour-terms writes it: "name TAB need TAB shift_in TAB
     * shift_out", need = the colours the card's rules text asks for beyond its own cost's). *** A CARD THAT NEEDS
     * ANOTHER COLOUR IS VALUED IN THE DECK IT IS IN. *** The value table holds one number per card, averaged over the
     * decks it was played in, so Dauntless River Marshal ({3}{U}, an Island) reads the same in WR, where it is a vanilla
     * 2/1, as in WU, and a colourless ring that counters only black creatures reads the same in every deck. The forced
     * shape pass chooses the deck's colours first (by the value table alone, unchanged) and then ranks the spells; in
     * that ranking such a card's value is the table's plus shift_in when one of its needed colours is the deck's, else
     * shift_out.
     */
    static final String PAIR_TABLE = Stack.file(Stack.BUILD_COLOUR_TERMS);
    /** Colour-dependent cards in the shape pass's chosen decks: with a needed colour in the deck, without one. */
    static final java.util.concurrent.atomic.AtomicLong PAIR_IN = new java.util.concurrent.atomic.AtomicLong(),
            PAIR_OUT = new java.util.concurrent.atomic.AtomicLong();
    private static volatile java.util.Map<String, double[]> pairTableLoaded;

    /** Colour terms by lower-case name: {needed-colour mask (W=1 .. G=16), shift_in, shift_out}. */
    static java.util.Map<String, double[]> readPairTable(String path) {
        final java.util.Map<String, double[]> m = new java.util.HashMap<>();
        try {
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(path))) {
                final String[] f = ln.split("\t");
                if (f.length < 4 || ln.startsWith("#") || "name".equals(f[0])) {
                    continue;
                }
                int mask = 0;
                for (char c : f[1].toCharArray()) {
                    final int b = "WUBRG".indexOf(c);
                    if (b < 0) {
                        throw new IllegalStateException("pair table " + path + ": need '" + f[1] + "' for " + f[0]);
                    }
                    mask |= 1 << b;
                }
                m.put(f[0].toLowerCase(java.util.Locale.ROOT),
                        new double[]{mask, Double.parseDouble(f[2]), Double.parseDouble(f[3])});
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("pair table " + path, e);
        }
        return m;
    }

    /** The colour terms this builder's shape pass reads: the run's, or null (off). */
    java.util.Map<String, double[]> pairTerms() {
        if (PAIR_TABLE.isEmpty()) {
            return null;
        }
        java.util.Map<String, double[]> t = pairTableLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (pairTableLoaded == null) {
                    pairTableLoaded = readPairTable(PAIR_TABLE);
                    System.out.println("BUILD PAIR TABLE: " + PAIR_TABLE + ", " + pairTableLoaded.size()
                            + " colour-dependent cards (the stack's build_colour_terms.tsv)");
                }
                t = pairTableLoaded;
            }
        }
        return t;
    }

    /**
     * the stack's pair_values.tsv (tools/pair_values: "card_a TAB card_b TAB adj_pp TAB build_wwd"), absent = off. ***
     * THE VALUE TABLE PRICES A CARD ALONE. *** A pair of commons that win more drawn together than apart (a sacrifice
     * outlet and its fodder, a lifegain payoff and the cards that gain life) is worth more in one deck than its two wwd
     * say, and a sort by wwd cannot see it: it plays whichever half rates higher and benches the other as often as
     * chance would. build_wwd is the pair's bonus already in the value table's unit and weighted by how often both are
     * drawn, so the shape pass adds it straight to the spells' wwd.
     */
    static final String PAIR_VALUES = Stack.file(Stack.PAIR_VALUES);
    /** Shape-pass decks the pair swaps changed, and the swaps made. */
    static final java.util.concurrent.atomic.AtomicLong PAIR_DECKS = new java.util.concurrent.atomic.AtomicLong(),
            PAIR_SWAPS = new java.util.concurrent.atomic.AtomicLong();
    private static volatile java.util.Map<String, Double> pairValuesLoaded;

    /** Pair values by "a TAB b" (lower-case names, a before b), in the value table's unit. */
    static java.util.Map<String, Double> readPairValues(String path) {
        final java.util.Map<String, Double> m = new java.util.HashMap<>();
        try {
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(path))) {
                final String[] f = ln.split("	");
                if (ln.startsWith("#") || "card_a".equals(f[0])) {
                    continue;
                }
                if (f.length < 4) {
                    throw new IllegalStateException("pair values " + path + ": a row without build_wwd: " + ln);
                }
                m.put(pairKey(f[0], f[1]), Double.parseDouble(f[3]));
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("pair values " + path, e);
        }
        return m;
    }

    static String pairKey(String a, String b) {
        final String x = a.toLowerCase(java.util.Locale.ROOT), y = b.toLowerCase(java.util.Locale.ROOT);
        return x.compareTo(y) <= 0 ? x + "	" + y : y + "	" + x;
    }

    /**
     * *** THE PAIR TERM COUNTS ONLY PARTNERS BEYOND A TYPICAL DECK'S. *** A card's wwd is measured in the decks it is
     * played in, so the partners those decks usually hold are already in it; adding every partner's pair value on top
     * counts that part twice, and more so the more our decks pair the card (wwd rises as they do). Each spell of a deck
     * in colours {@code mask} therefore gives up half the pair value of a typical deck of those colours -- the stack's
     * pair_rates.tsv: how often our decks of the colours play each card -- so the deck's pair term is its partners
     * BEYOND the typical ones (the half because a pair is shared by its two cards). The drafter's feature subtracts the
     * same average (DraftSynergy). Per universe and colour mask, in the value table's unit; zeros when the rates hold
     * no deck of those colours.
     */
    double[] pairCentre(int mask, java.util.Map<String, Double> pvt) {
        return PAIR_CENTRE.computeIfAbsent(universe.code + "/" + mask, k -> {
            final double[] out = new double[universe.size()];
            final java.util.Map<String, Double> rate = pairRates().get(mask);
            if (rate == null) {
                return out;
            }
            for (int c = 0; c < universe.size(); c++) {
                final String nc = universe.names[c].toLowerCase(java.util.Locale.ROOT);
                double s = 0;
                for (java.util.Map.Entry<String, Double> e : rate.entrySet()) {
                    if (!e.getKey().equals(nc)) {
                        s += e.getValue() * pvt.getOrDefault(pairKey(nc, e.getKey()), 0.0);
                    }
                }
                out[c] = 0.5 * s;
            }
            return out;
        });
    }

    private static final java.util.Map<String, double[]> PAIR_CENTRE = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * *** A PAIR IS VALUED IN THE DECK'S COLOURS WHERE OUR GAMES MEASURED IT THERE. *** The stack's pair_colours.tsv
     * (tools/pair_values --pair-colours: "card_a TAB card_b TAB colours TAB adj_pp TAB build_wwd"): per colour mask, the
     * pairs whose own term was measured in decks of those colours. A two-colour deck reads them in place of the pairs'
     * rows; any other deck, or a pair without a row for its colours, reads the pair's row. Empty without the file.
     */
    static final String PAIR_COLOURS = Stack.file(Stack.PAIR_COLOURS);
    private static volatile java.util.Map<Integer, java.util.Map<String, double[]>> pairColoursLoaded;
    private static final java.util.Map<Integer, java.util.Map<String, Double>> PAIR_PP_AT = new java.util.concurrent.ConcurrentHashMap<>(),
            PAIR_WWD_AT = new java.util.concurrent.ConcurrentHashMap<>();

    static java.util.Map<Integer, java.util.Map<String, double[]>> pairColours() {
        java.util.Map<Integer, java.util.Map<String, double[]>> t = pairColoursLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (pairColoursLoaded == null) {
                    final java.util.Map<Integer, java.util.Map<String, double[]>> m = new java.util.HashMap<>();
                    if (!PAIR_COLOURS.isEmpty()) {
                        int rows = 0;
                        try {
                            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(PAIR_COLOURS))) {
                                final String[] f = ln.split("	");
                                if (ln.startsWith("#") || "card_a".equals(f[0])) {
                                    continue;
                                }
                                if (f.length < 5) {
                                    throw new IllegalStateException("pair colours " + PAIR_COLOURS + ": a short row: " + ln);
                                }
                                int mask = 0;
                                for (char ch : f[2].toCharArray()) {
                                    mask |= 1 << "WUBRG".indexOf(ch);
                                }
                                m.computeIfAbsent(mask, x -> new java.util.HashMap<>()).put(pairKey(f[0], f[1]),
                                        new double[]{Double.parseDouble(f[3]), Double.parseDouble(f[4])});
                                rows++;
                            }
                        } catch (java.io.IOException e) {
                            throw new java.io.UncheckedIOException("pair colours " + PAIR_COLOURS, e);
                        }
                        System.out.println("BUILD PAIR COLOURS: " + PAIR_COLOURS + ", " + rows + " colour-keyed pairs over "
                                + m.size() + " colour pairs");
                    }
                    pairColoursLoaded = m;
                }
                t = pairColoursLoaded;
            }
        }
        return t;
    }

    /** {@code base} with the colour rows of {@code mask} (column {@code col}: 0 adj_pp, 1 build_wwd) in place. */
    private static java.util.Map<String, Double> atColours(java.util.Map<String, Double> base, int mask, int col,
            java.util.Map<Integer, java.util.Map<String, Double>> memo) {
        final java.util.Map<String, double[]> rows = Integer.bitCount(mask) == 2 ? pairColours().get(mask) : null;
        if (rows == null || base == null || base.isEmpty()) {
            return base;
        }
        return memo.computeIfAbsent(mask, k -> {
            final java.util.Map<String, Double> out = new java.util.HashMap<>(base);
            for (java.util.Map.Entry<String, double[]> e : rows.entrySet()) {
                out.put(e.getKey(), e.getValue()[col]);
            }
            return out;
        });
    }

    /** The pair table in pp for a deck of colours {@code mask} (pairColours' rule). */
    static java.util.Map<String, Double> pairPP(int mask) {
        return atColours(pairPP(), mask, 0, PAIR_PP_AT);
    }

    /** The pair table in the value table's unit for a deck of colours {@code mask} (pairColours' rule), or null (off). */
    static java.util.Map<String, Double> pairValues(int mask) {
        return atColours(pairValues(), mask, 1, PAIR_WWD_AT);
    }
    private static volatile java.util.Map<Integer, java.util.Map<String, Double>> pairRatesLoaded;

    /** The stack's pair_rates.tsv as colour mask -> card -> share of our decks of those colours playing it. */
    static java.util.Map<Integer, java.util.Map<String, Double>> pairRates() {
        java.util.Map<Integer, java.util.Map<String, Double>> t = pairRatesLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (pairRatesLoaded == null) {
                    final String path = Stack.file(Stack.PAIR_RATES);
                    if (path.isEmpty()) {
                        throw new IllegalStateException("the stack has " + Stack.PAIR_VALUES + " without "
                                + Stack.PAIR_RATES + ": the pair term is centred on our decks' rates (tools/pair_values "
                                + "writes both)");
                    }
                    final java.util.Map<Integer, java.util.Map<String, Double>> m = new java.util.HashMap<>();
                    try {
                        for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(path))) {
                            final String[] f = ln.split("	");
                            if (ln.startsWith("#") || "card".equals(f[0])) {
                                continue;
                            }
                            int mask = 0;
                            for (char ch : f[1].toCharArray()) {
                                mask |= 1 << "WUBRG".indexOf(ch);
                            }
                            m.computeIfAbsent(mask, x -> new java.util.HashMap<>())
                                    .put(f[0].toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[2]));
                        }
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException("pair rates " + path, e);
                    }
                    pairRatesLoaded = m;
                }
                t = pairRatesLoaded;
            }
        }
        return t;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // THE JOINT SEARCH: spells and lands by one score.
    // ---------------------------------------------------------------------------------------------------------------

    /** The stack's joint weights and per-cast values (both, or neither: the search is off). */
    static final String JOINT_WEIGHTS = Stack.file(Stack.JOINT_WEIGHTS);
    static final String CAST_VALUE = Stack.file(Stack.CAST_VALUE);
    /** Joint searches run, and the spell and land swaps they made. */
    static final java.util.concurrent.atomic.AtomicLong JOINT_DECKS = new java.util.concurrent.atomic.AtomicLong(),
            JOINT_SPELL_SWAPS = new java.util.concurrent.atomic.AtomicLong(),
            JOINT_LAND_SWAPS = new java.util.concurrent.atomic.AtomicLong();
    /** Spell swaps tried per round: the deck's this many lowest and the bench's this many highest by the score's linear
     *  part (card value, pairs with the deck, less its centre); the goldfish scores each of those pairings. */
    static final int JOINT_CANDIDATES = 8;
    /** The z a land move's paired gain must clear (ManaSim.clearsNoise). A land swap changes only the sampled games
     *  that draw the land and were short of mana or a colour, so a real gain sits near its noise; the start already holds
     *  the pool's fixing (fixingStart), so the bar decides how sure a move must be to change a sound start. */
    static final double JOINT_LAND_Z = 1;

    static boolean jointOn() {
        if (JOINT_WEIGHTS.isEmpty() != CAST_VALUE.isEmpty()) {
            throw new IllegalStateException("the stack has one of " + Stack.JOINT_WEIGHTS + " and " + Stack.CAST_VALUE
                    + " without the other: the joint search scores cards with both (tools/joint_weights, tools/cast_value)");
        }
        return !JOINT_WEIGHTS.isEmpty();
    }

    /** The shape pass's bench for one seat: its candidates (slot per copy), its colours, the pool's copy limits. */
    record JointCands(List<Integer> rest, int keep, float[] limits) {
    }

    private final java.util.Map<Integer, JointCands> jointCands = new java.util.concurrent.ConcurrentHashMap<>();
    private static volatile double[] jointLoaded;
    /** joint_weights.tsv's "empty TAB turn TAB pp" rows: what a turn on which the deck casts nothing costs (pp). */
    private static final java.util.Map<Integer, Double> EMPTY_PP = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * joint_weights.tsv's "draw TAB w" row: what drawing an average card is worth, in per-cast value's units (NaN: an
     * older table without it). A card's per-cast value is RELATIVE (the average card 0), so a card left uncast cost
     * nothing; each card's value gains w over ITS OWN cast rate (cast_value's rate column), so cast as often as it
     * usually is, every card collects the same w -- no card is paid for being easy to cast -- and only a card this deck
     * casts less (or more) than usual loses (or gains) part of it.
     */
    private static volatile double drawW = Double.NaN;
    /** cast_value.tsv's rate column: the share of a card's draws in our games that it was cast. */
    private static final java.util.Map<String, Double> CAST_RATE = new java.util.concurrent.ConcurrentHashMap<>();

    /** The empty-turn weight of our turn {@code turn} (pp; 0 when the table has none), after jointWeights() has read it. */
    static double emptyPP(int turn) {
        jointWeights();
        return EMPTY_PP.getOrDefault(turn, 0.0);
    }
    private static volatile java.util.Map<String, Double> castValueLoaded;
    private static volatile java.util.Map<String, Double> pairPPLoaded;

    /** The pair table's window in our turns: pairs count among the cards seen by the end of this goldfish turn. */
    static final int PAIR_TURNS = 6;

    /**
     * The stack's joint_weights.tsv (tools/joint_weights: "turn TAB reach" for turns 1..N, "card TAB card_pp", the worth
     * of drawing an average card, "draw TAB w" (drawW; absent from an older table), and the empty-turn weights, "empty
     * TAB turn TAB pp" (EMPTY_PP). With a draw row the search charges no empty turn -- the weights are the drafter's
     * empty-turn input only (DraftCastability); an older table without one charges them, as it was built to):
     * {reach on turns 1..N, then card pp}. The goldfish plays N turns.
     */
    static double[] jointWeights() {
        double[] t = jointLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (jointLoaded == null) {
                    final java.util.TreeMap<Integer, Double> rows = new java.util.TreeMap<>();
                    Double card = null;
                    try {
                        for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(JOINT_WEIGHTS))) {
                            final String[] f = ln.split("\t");
                            if (f.length < 2 || "turn".equals(f[0])) {
                                continue;
                            }
                            if ("card".equals(f[0])) {
                                card = Double.parseDouble(f[1]);
                            } else if ("empty".equals(f[0])) {
                                EMPTY_PP.put(Integer.parseInt(f[1]), Double.parseDouble(f[2]));
                            } else if ("draw".equals(f[0])) {
                                drawW = Double.parseDouble(f[1]);
                            } else {
                                rows.put(Integer.parseInt(f[0]), Double.parseDouble(f[1]));
                            }
                        }
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException("joint weights " + JOINT_WEIGHTS, e);
                    }
                    if (card == null || rows.isEmpty() || rows.firstKey() != 1 || rows.lastKey() != rows.size()
                            || rows.size() < PAIR_TURNS) {
                        throw new IllegalStateException("joint weights " + JOINT_WEIGHTS + ": need turns 1..N (N >= "
                                + PAIR_TURNS + ") and the card row; have turns " + rows.keySet() + (card == null ? ", no card row" : ""));
                    }
                    final double[] w = new double[rows.size() + 1];
                    for (java.util.Map.Entry<Integer, Double> e : rows.entrySet()) {
                        w[e.getKey() - 1] = e.getValue();
                    }
                    w[rows.size()] = card;
                    System.out.println("BUILD JOINT SEARCH: joint weights " + JOINT_WEIGHTS + " (reach per turn, then card pp) "
                            + java.util.Arrays.toString(w) + ", cast values " + CAST_VALUE + ", pairs by turn " + PAIR_TURNS
                            + (Double.isNaN(drawW) ? "; empty turns charged " + new java.util.TreeMap<>(EMPTY_PP)
                                                   : "; an average draw worth " + drawW + " over each card's cast rate; "
                                                     + "empty turns not charged (the drafter's input only)"));
                    jointLoaded = w;
                }
                t = jointLoaded;
            }
        }
        return t;
    }

    static java.util.Map<String, Double> castValues() {
        java.util.Map<String, Double> t = castValueLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (castValueLoaded == null) {
                    final java.util.Map<String, Double> m = new java.util.HashMap<>();
                    try {
                        for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(CAST_VALUE))) {
                            final String[] f = ln.split("\t");
                            if (f.length >= 2 && !"card".equals(f[0])) {
                                m.put(f[0].toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[1]));
                                if (f.length >= 6 && !f[5].isBlank()) {
                                    CAST_RATE.put(f[0].toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[5]));
                                }
                                if (f.length >= 7 && !f[6].isBlank()) {
                                    CAST_PAID.put(f[0].toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[6]));
                                }
                            }
                        }
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException("cast values " + CAST_VALUE, e);
                    }
                    castValueLoaded = m;
                }
                t = castValueLoaded;
            }
        }
        return t;
    }

    /** The pair table's adj_pp (pp of win when both are drawn), by pairKey; empty without a table. */
    static java.util.Map<String, Double> pairPP() {
        java.util.Map<String, Double> t = pairPPLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (pairPPLoaded == null) {
                    final java.util.Map<String, Double> m = new java.util.HashMap<>();
                    if (!PAIR_VALUES.isEmpty()) {
                        try {
                            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(PAIR_VALUES))) {
                                final String[] f = ln.split("\t");
                                if (!ln.startsWith("#") && !"card_a".equals(f[0]) && f.length >= 3) {
                                    m.put(pairKey(f[0], f[1]), Double.parseDouble(f[2]));
                                }
                            }
                        } catch (java.io.IOException e) {
                            throw new java.io.UncheckedIOException("pair values " + PAIR_VALUES, e);
                        }
                    }
                    pairPPLoaded = m;
                }
                t = pairPPLoaded;
            }
        }
        return t;
    }

    /**
     * *** ONE SEARCH, ONE SCORE, FOR SPELLS AND LANDS. *** From the shape pass's spells and the mana solve's lands, the
     * best single move -- a land for a land, or a spell for a benched spell -- by the goldfish's per-game score
     * (ManaSim.JointScore: per-cast value of the cards cast by turn TURNS, pp per mana spent each turn, pairs drawn), less
     * each spell's share of a typical deck's pairs (as the shape pass centres them), until no move's paired gain over the
     * same sampled games clears its noise (ManaSim.clearsNoise). Per-cast value, not wwd: the goldfish casts the card or
     * not in THIS deck, and wwd already holds the castability of the decks that measured it, so wwd would discount it
     * twice. A spell swap puts the new card in the old card's position, so a game that never drew it is the same game and
     * is not replayed (jointPerSample's reuse). The forced card (FORCE) is never swapped out. Writes the spells into
     * {@code counts}; returns the lands.
     */
    private java.util.TreeMap<String, Integer> jointSearch(int seat, List<PaperCard> pool, float[] counts, boolean[] spellG,
            java.util.Map<String, Integer> slotOf, java.util.Map<String, PaperCard> inPool, List<PaperCard> poolLandCards,
            java.util.Map<String, Integer> poolLands, java.util.Set<String> allowed, java.util.TreeMap<String, Integer> lands,
            JointCands jc, int[][] orders, int slots) {
        final java.util.Map<String, Double> pp = pairPP(jc.keep());
        // the union of the deck's spells and the bench, one spell type per card
        final java.util.Map<PaperCard, Integer> union = new java.util.LinkedHashMap<>();
        final java.util.function.IntFunction<PaperCard> card = j -> {
            final PaperCard pc = inPool.get(universe.names[j].toLowerCase(java.util.Locale.ROOT));
            return pc != null ? pc : FModel.getMagicDb().getCommonCards().getUniqueByName(universe.names[j]);
        };
        for (int j = 0; j < slots; j++) {
            if (spellG[j] && counts[j] > 0.5f) {
                union.merge(card.apply(j), Math.round(counts[j]), Integer::sum);
            }
        }
        for (int j : jc.rest()) {
            union.merge(card.apply(j), 1, Integer::sum);
        }
        final ManaSim.LimitedDeck ld = jointDeck(union, poolLandCards);
        ManaSim.setRiders(ld, lmsTable);
        final int n = ld.sp.names.size();
        final int[] slotOfType = new int[n];
        for (int t = 0; t < n; t++) {
            slotOfType[t] = slotOf.get(ld.sp.names.get(t));
        }
        final ManaSim.JointScore js = jointScore(ld, true, jc.keep());
        final double[] castVal = js.castVal;
        final double[][] pair = js.pair;
        // each spell gives up half a typical deck's pairs in these colours (pairCentre's rule, in pp)
        final java.util.Map<String, Double> rate = pp.isEmpty() ? null : pairRates().get(jc.keep());
        final double[] centre = new double[n];
        if (rate != null) {
            for (int t = 0; t < n; t++) {
                double s = 0;
                for (java.util.Map.Entry<String, Double> e : rate.entrySet()) {
                    if (!e.getKey().equals(ld.sp.names.get(t))) {
                        s += e.getValue() * pp.getOrDefault(pairKey(ld.sp.names.get(t), e.getKey()), 0.0);
                    }
                }
                centre[t] = 0.5 * s;
            }
        }
        final int[] limit = new int[n];
        final List<Integer> spellList = new ArrayList<>();
        for (int t = 0; t < n; t++) {
            limit[t] = Math.max(1, Math.round(jc.limits()[slotOfType[t]]));
            for (int q = 0; q < Math.round(counts[slotOfType[t]]) * (spellG[slotOfType[t]] ? 1 : 0); q++) {
                spellList.add(t);
            }
        }
        int[] types = spellList.stream().mapToInt(Integer::intValue).toArray();
        final int pinned = FORCE.isEmpty() ? -1 : ld.sp.names.indexOf(FORCE.toLowerCase(java.util.Locale.ROOT));
        List<String> landSlots = ManaSim.canonicalSlots(lands);
        ManaSim.LimitedPlayed cur = ManaSim.jointPerSample(ld, landSlots, types, lmsFacts, orders, js, null);
        // P(two given cards both seen by turn PAIR_TURNS on the play, draw spells aside): the centre's weight per deck
        final int size = landSlots.size() + types.length;
        final int seenBy = 7 + PAIR_TURNS - 1;
        final double pb = (double) seenBy * (seenBy - 1) / ((double) size * (size - 1));
        final java.util.function.ToDoubleFunction<int[]> deckConst = ts -> {
            double c = 0;
            for (int t : ts) {
                c -= pb * centre[t];
            }
            return c;
        };
        double curC = deckConst.applyAsDouble(types);
        int spellSwaps = 0, landSwaps = 0;
        for (int it = 0; it < 50; it++) {
            ManaSim.LimitedPlayed topPer = null;
            java.util.TreeMap<String, Integer> topLands = null;
            int[] topTypes = null;
            double topGain = 0, topC = curC;
            // land moves: the mana solve's candidates for the deck's current colours
            int deckCols = 0;
            for (int t : types) {
                for (int c = 0; c < 5; c++) {
                    deckCols |= ld.sp.pips[t][c] > 0 ? 1 << c : 0;
                }
            }
            final List<String> cand = new ArrayList<>();
            for (int c = 0; c < 5; c++) {
                if ((deckCols >> c & 1) != 0 && lmsFacts.containsKey(ManaSim.BASIC_OF[c]) && allowed.contains(ManaSim.BASIC_OF[c])) {
                    cand.add(ManaSim.BASIC_OF[c]);
                }
            }
            for (String nm : new java.util.TreeSet<>(poolLands.keySet())) {
                final ManaSim.Fact f = lmsFacts.get(nm);
                final int[] ex = ld.landExtra.get(nm);
                if (f != null && !ManaSim.BASICS.containsKey(nm) && allowed.contains(nm)
                        && (((f.free | f.fetch) & deckCols) != 0 || (ex != null && ex[1] != 0) || ld.rider.getOrDefault(nm, 0.0) > 0)) {
                    cand.add(nm);
                }
            }
            java.util.Collections.sort(cand);
            final double[] base = shifted(cur.val(), curC);
            for (String out : new ArrayList<>(lands.keySet())) {
                for (String in : cand) {
                    if (in.equals(out) || (!ManaSim.BASICS.containsKey(in) && lands.getOrDefault(in, 0) >= poolLands.getOrDefault(in, 0))) {
                        continue;
                    }
                    final java.util.TreeMap<String, Integer> trial = new java.util.TreeMap<>(lands);
                    if (trial.merge(out, -1, Integer::sum) == 0) {
                        trial.remove(out);
                    }
                    trial.merge(in, 1, Integer::sum);
                    final ManaSim.LimitedPlayed tp = ManaSim.jointPerSample(ld, ManaSim.swapSlots(landSlots, out, in), types,
                            lmsFacts, orders, js, List.of(cur));
                    final double gain = ManaSim.clearsNoise(shifted(tp.val(), curC), base, JOINT_LAND_Z);
                    if (gain > topGain) {
                        topGain = gain;
                        topPer = tp;
                        topLands = trial;
                        topTypes = types;
                        topC = curC;
                    }
                }
            }
            // spell moves: the deck's lowest and the bench's highest by the score's linear part
            final int[] have = new int[n];
            for (int t : types) {
                have[t]++;
            }
            final double[] lin = new double[n];
            for (int t = 0; t < n; t++) {
                double s = js.cardPP * castVal[t] - pb * centre[t];
                for (int u = 0; u < n; u++) {
                    if (u != t && have[u] > 0) {
                        s += pb * pair[t][u];
                    }
                }
                lin[t] = s;
            }
            final List<Integer> outs = new ArrayList<>(), ins = new ArrayList<>();
            for (int t = 0; t < n; t++) {
                if (have[t] > 0 && t != pinned) {
                    outs.add(t);
                }
                if (have[t] < limit[t] && union.getOrDefault(card.apply(slotOfType[t]), 0) > have[t]) {
                    ins.add(t);
                }
            }
            outs.sort((x, y) -> lin[x] != lin[y] ? Double.compare(lin[x], lin[y]) : Integer.compare(x, y));
            ins.sort((x, y) -> lin[x] != lin[y] ? Double.compare(lin[y], lin[x]) : Integer.compare(x, y));
            for (int out : outs.subList(0, Math.min(JOINT_CANDIDATES, outs.size()))) {
                int pos = -1;
                for (int k = 0; k < types.length && pos < 0; k++) {
                    if (types[k] == out) {
                        pos = k;
                    }
                }
                for (int in : ins.subList(0, Math.min(JOINT_CANDIDATES, ins.size()))) {
                    if (in == out) {
                        continue;
                    }
                    final int[] trial = types.clone();
                    trial[pos] = in;
                    final double c = deckConst.applyAsDouble(trial);
                    final ManaSim.LimitedPlayed tp = ManaSim.jointPerSample(ld, landSlots, trial, lmsFacts, orders, js,
                            List.of(cur));
                    final double gain = ManaSim.clearsNoise(shifted(tp.val(), c), base);
                    if (gain > topGain) {
                        topGain = gain;
                        topPer = tp;
                        topLands = lands;
                        topTypes = trial;
                        topC = c;
                    }
                }
            }
            if (topPer == null) {
                break;
            }
            if (topTypes == types) {
                landSwaps++;
                lands = topLands;
                landSlots = topPer.slots().subList(0, landSlots.size());
                landSlots = new ArrayList<>(landSlots);
            } else {
                spellSwaps++;
                if (JOINT_TRACE) {
                    traceSwap(seat, ld, landSlots, types, topTypes, orders, js, curC, topC);
                }
                types = topTypes;
            }
            cur = topPer;
            curC = topC;
        }
        JOINT_DECKS.incrementAndGet();
        JOINT_SPELL_SWAPS.addAndGet(spellSwaps);
        JOINT_LAND_SWAPS.addAndGet(landSwaps);
        if (spellSwaps + landSwaps > 0) {
            swapNotes.merge(seat, "joint swaps: " + spellSwaps + " spell, " + landSwaps + " land", (x, y) -> x + "; " + y);
        }
        for (int t = 0; t < n; t++) {
            counts[slotOfType[t]] = 0f;
        }
        for (int t : types) {
            counts[slotOfType[t]] += 1f;
        }
        return lands;
    }

    /**
     * The joint search's goldfish deck for these spells and lands. *** NO SPELL DRAWS (user's rule). *** A drawing spell's
     * per-cast value already holds what its draws did in our games, discards and all (Thrill of Possibility discards
     * one); drawing here as well would credit the draws a second time through the mana they let the goldfish spend.
     * Ramp IS simulated: the mana sources a deck casts let it cast its other cards sooner.
     */
    static ManaSim.LimitedDeck jointDeck(java.util.Map<PaperCard, Integer> spells, List<PaperCard> lands) {
        final ManaSim.LimitedDeck ld = new ManaSim.LimitedDeck(spells, lands);
        java.util.Arrays.fill(ld.draws, 0);
        // *** A COST REDUCER COSTS WHAT OUR GAMES PAID. *** (Tolarian Terror costs {1} less per instant and sorcery in the
        // graveyard; the goldfish has no graveyard.) A card whose mean mana paid in our games (cast_value.tsv "paid") is
        // below its printed mana value has its generic part cut to the rounded mean, never below its coloured pips. Not
        // for an X spell, whose payment is mostly its X. The stack without a cast value table changes nothing.
        if (!CAST_VALUE.isEmpty()) {
            castValues();
            for (int t = 0; t < ld.sp.names.size(); t++) {
                final Double paid = CAST_PAID.get(ld.sp.names.get(t));
                if (paid == null || ld.xs[t]) {
                    continue;
                }
                int pips = 0;
                for (int c = 0; c < 5; c++) {
                    pips += ld.sp.pips[t][c];
                }
                final int cost = Math.max(pips, (int) Math.round(paid));
                if (cost < ld.sp.mv[t]) {
                    ld.sp.mv[t] = cost;
                    COST_REDUCED.incrementAndGet();
                }
            }
        }
        return ld;
    }

    /** cast_value.tsv's mean mana paid per cast, by lower-case name (castValues fills it). */
    private static final java.util.Map<String, Double> CAST_PAID = new java.util.concurrent.ConcurrentHashMap<>();
    static final boolean JOINT_TRACE = AzFlags.on("jointtrace");
    /** Joint-score spell types with no cast rate (a card our games never drew), given the mean rate's share of w. */
    static final java.util.concurrent.atomic.AtomicLong NO_RATE = new java.util.concurrent.atomic.AtomicLong();

    /** The mean cast rate over cast_value.tsv's cards (castValues() loaded first). */
    private static double meanCastRate() {
        castValues();
        return CAST_RATE.values().stream().mapToDouble(Double::doubleValue).average().orElse(1.0);
    }

    /**
     * -Daz.trace=jointtrace: one line per spell swap the joint search makes -- the card out and in, the gain, and the gain
     * split by re-scoring both decks with one part of the score at a time (card values, per-cast worth and empty turns,
     * pairs with the centre), plus the mean copies of each cast per game. A diagnostic only: the search never reads it.
     */
    private void traceSwap(int seat, ManaSim.LimitedDeck ld, List<String> landSlots, int[] before, int[] after,
                           int[][] orders, ManaSim.JointScore js, double cBefore, double cAfter) {
        final int H = js.turns(), n = ld.sp.names.size();
        final double[] zH = new double[H];
        final double[][] zP = new double[n][n];
        // the card part split: its own relative value, and the average draw's share (w over its cast rate)
        final double[] rel = new double[n], drawPart = new double[n];
        final java.util.Map<String, Double> cvs = castValues();
        for (int t = 0; t < n; t++) {
            rel[t] = cvs.getOrDefault(ld.sp.names.get(t), 0.0);
            drawPart[t] = js.castVal[t] - rel[t];
        }
        final ManaSim.JointScore card = new ManaSim.JointScore(js.cardPP, js.reach, rel, zP, js.pairTurns, zH);
        final ManaSim.JointScore cast = new ManaSim.JointScore(js.cardPP, js.reach, drawPart, zP, js.pairTurns, js.empty);
        final ManaSim.JointScore pairs = new ManaSim.JointScore(0.0, js.reach, js.castVal, js.pair, js.pairTurns, zH);
        final java.util.function.BiFunction<int[], ManaSim.JointScore, Double> mean = (ts, sc) -> java.util.Arrays.stream(
                ManaSim.jointPerSample(ld, landSlots, ts, lmsFacts, orders, sc, null).val()).average().orElse(0.0);
        final double[] castsB = new double[n], castsA = new double[n];
        final double[][] byTurnB = new double[H][n], byTurnA = new double[H][n];
        final double full = java.util.Arrays.stream(ManaSim.jointPerSample(ld, landSlots, after, lmsFacts, orders, js, null,
                castsA, byTurnA).val()).average().orElse(0.0) + cAfter - java.util.Arrays.stream(ManaSim.jointPerSample(ld,
                landSlots, before, lmsFacts, orders, js, null, castsB, byTurnB).val()).average().orElse(0.0) - cBefore;
        int out = -1, in = -1;
        final int[] d = new int[n];
        for (int t : before) {
            d[t]--;
        }
        for (int t : after) {
            d[t]++;
        }
        for (int t = 0; t < n; t++) {
            if (d[t] < 0) {
                out = t;
            } else if (d[t] > 0) {
                in = t;
            }
        }
        final double g = orders.length;
        System.out.printf(java.util.Locale.ROOT, "JOINT SWAP seat %d: %s -> %s | gain %+.3f pp | own value %+.3f, draw share and empty turns %+.3f, "
                        + "pairs %+.3f | cast per game: out %.2f -> 0, in 0 -> %.2f | per-cast value out %+.4f in %+.4f%n",
                seat, ld.sp.names.get(out), ld.sp.names.get(in), full, mean.apply(after, card) - mean.apply(before, card),
                mean.apply(after, cast) - mean.apply(before, cast),
                mean.apply(after, pairs) + cAfter - mean.apply(before, pairs) - cBefore,
                castsB[out] / g, castsA[in] / g, js.castVal[out], js.castVal[in]);
        // the other cards: each one's change in draw share (its reach-weighted casts x its share), largest first, with
        // the turns its casts moved on
        final Integer[] others = new Integer[n];
        final double[] dShare = new double[n];
        for (int j = 0; j < n; j++) {
            others[j] = j;
            for (int t = 0; t < H; t++) {
                dShare[j] += js.cardPP * drawPart[j] * js.reach[t] * (byTurnA[t][j] - byTurnB[t][j]) / g;
            }
        }
        java.util.Arrays.sort(others, (x, y) -> Double.compare(Math.abs(dShare[y]), Math.abs(dShare[x])));
        final StringBuilder sb = new StringBuilder("JOINT SWAP   other cards' draw share:");
        int shown = 0;
        for (int j : others) {
            if (j == out || j == in || shown == 5 || Math.abs(dShare[j]) < 0.01) {
                continue;
            }
            shown++;
            sb.append(String.format(java.util.Locale.ROOT, " | %s %+.3f (", ld.sp.names.get(j), dShare[j]));
            for (int t = 0; t < H; t++) {
                final double dc = (byTurnA[t][j] - byTurnB[t][j]) / g;
                if (Math.abs(dc) >= 0.005) {
                    sb.append(String.format(java.util.Locale.ROOT, " t%d %+.3f", t + 1, dc));
                }
            }
            sb.append(" )");
        }
        double totIn = 0, totOut = 0, rest = 0;
        for (int t = 0; t < H; t++) {
            totIn += js.reach[t] * byTurnA[t][in] / g;
            totOut += js.reach[t] * byTurnB[t][out] / g;
        }
        for (int j = 0; j < n; j++) {
            if (j != out && j != in) {
                rest += dShare[j];
            }
        }
        System.out.println(sb.append(String.format(java.util.Locale.ROOT, " | all others %+.3f; the swapped pair's own "
                + "share %+.3f", rest, js.cardPP * (drawPart[in] * totIn - drawPart[out] * totOut))));
    }

    /** Goldfish decks in which a card was charged its mean paid cost below its printed one (jointDeck). */
    static final java.util.concurrent.atomic.AtomicLong COST_REDUCED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The joint score for {@code ld}'s spell types, from the stack's tables: per-cast values, the card pp and each
     * turn's reach (tools/joint_weights), and with {@code pairs} the pair table for a deck of colours {@code mask}. The
     * ONE place it is built, so every caller scores a deck alike.
     */
    static ManaSim.JointScore jointScore(ManaSim.LimitedDeck ld, boolean pairs, int mask) {
        final double[] jw = jointWeights();
        final java.util.Map<String, Double> cv = castValues();
        final java.util.Map<String, Double> pp = pairs ? pairPP(mask) : java.util.Map.of();
        final int n = ld.sp.names.size();
        final double[] castVal = new double[n];
        for (int t = 0; t < n; t++) {
            castVal[t] = cv.getOrDefault(ld.sp.names.get(t), 0.0);
            if (!Double.isNaN(drawW)) {
                final Double r = CAST_RATE.get(ld.sp.names.get(t));
                if (r == null || r <= 0) {
                    // a card our games never drew has no value either (0, the average card): it takes the average cast
                    // rate's share, so it collects w like any card cast as often as usual
                    castVal[t] += drawW / meanCastRate();
                    NO_RATE.incrementAndGet();
                } else {
                    castVal[t] += drawW / r;
                }
            }
        }
        final double[][] pair = new double[n][n];
        for (int a = 0; a < n; a++) {
            for (int b = a + 1; b < n; b++) {
                pair[a][b] = pair[b][a] = pp.getOrDefault(pairKey(ld.sp.names.get(a), ld.sp.names.get(b)), 0.0);
            }
        }
        final int horizon = jw.length - 1;
        final double[] empty = new double[horizon];
        for (int k = 0; k < horizon; k++) {
            empty[k] = Double.isNaN(drawW) ? EMPTY_PP.getOrDefault(k + 1, 0.0) : 0.0;
        }
        // *** WITH A DRAW ROW, EVERY CAST WITHIN THE HORIZON COUNTS IN FULL. *** Curve is castability only: a card counts
        // if it comes down, and only a card never cast by the horizon loses its worth. Weighting a cast by the share of
        // our games still going on its turn paid a goldfish with no opponent for moving casts earlier, which a cheap
        // card in place of a dear one always does; the reach rows stay for the drafter's castability input.
        final double[] reach = Double.isNaN(drawW) ? java.util.Arrays.copyOf(jw, horizon) : ones(horizon);
        return new ManaSim.JointScore(jw[horizon], reach, castVal, pair, PAIR_TURNS, empty);
    }

    private static double[] ones(int n) {
        final double[] o = new double[n];
        java.util.Arrays.fill(o, 1.0);
        return o;
    }

    private static double[] shifted(double[] v, double c) {
        final double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            out[i] = v[i] + c;
        }
        return out;
    }

    /** The pair values this builder's shape pass reads: the stack's, or null (off). */
    static java.util.Map<String, Double> pairValues() {
        if (PAIR_VALUES.isEmpty()) {
            return null;
        }
        java.util.Map<String, Double> t = pairValuesLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (pairValuesLoaded == null) {
                    pairValuesLoaded = readPairValues(PAIR_VALUES);
                    System.out.println("BUILD PAIR VALUES: " + PAIR_VALUES + ", " + pairValuesLoaded.size()
                            + " card pairs (the stack's pair_values.tsv)");
                }
                t = pairValuesLoaded;
            }
        }
        return t;
    }

    /**
     * The shape pass's deck by wwd PLUS pair values: from the wwd-sorted deck, the best one-for-one swap (a deck card out,
     * a benched candidate in) by the deck's total -- each spell's wwd plus the pair value of every two spells in it --
     * until no swap gains. Copies of one card pair with nothing (a pair table holds two different cards). With {@code pt},
     * the deck's partner term is part of the total: its state follows the deck, and a swap's gain is its exact change.
     * Deterministic: ties keep the earlier swap in list order. Returns the swaps made.
     */
    static int pairSwaps(List<Integer> deck, List<Integer> rest, double[] w, java.util.function.BiFunction<Integer, Integer, Double> pv,
            int maxSwaps, PartnerTerm pt) {
        int swaps = 0;
        if (pt != null) {
            pt.reset(deck);
        }
        while (swaps < maxSwaps) {
            final double[] rd = new double[deck.size()], rr = new double[rest.size()];
            for (int a = 0; a < deck.size(); a++) {
                for (int b = 0; b < deck.size(); b++) {
                    if (a != b) {
                        rd[a] += pv.apply(deck.get(a), deck.get(b));
                    }
                }
            }
            for (int o = 0; o < rest.size(); o++) {
                for (int d : deck) {
                    rr[o] += pv.apply(rest.get(o), d);
                }
            }
            double best = 1e-12;
            int bi = -1, bo = -1;
            for (int i = 0; i < deck.size(); i++) {
                for (int o = 0; o < rest.size(); o++) {
                    final double gain = w[rest.get(o)] + rr[o] - pv.apply(rest.get(o), deck.get(i)) - w[deck.get(i)] - rd[i]
                            + (pt == null ? 0.0 : pt.gain(deck.get(i), rest.get(o)));
                    if (gain > best) {
                        best = gain;
                        bi = i;
                        bo = o;
                    }
                }
            }
            if (bi < 0) {
                break;
            }
            final int out = deck.get(bi);
            if (pt != null) {
                pt.swap(out, rest.get(bo));
            }
            deck.set(bi, rest.get(bo));
            rest.set(bo, out);
            swaps++;
        }
        return swaps;
    }

    static java.util.Map<String, double[]> valueTable() {
        if (WWD_TABLE.isEmpty()) {
            throw new IllegalStateException("the forced shape pass needs a value table: the stack's build_values.tsv");
        }
        java.util.Map<String, double[]> t = valueTableLoaded;
        if (t == null) {
            synchronized (NetBuilder.class) {
                if (valueTableLoaded == null) {
                    final java.util.Map<String, double[]> m = readValueTable(WWD_TABLE);
                    final boolean split = m.values().stream().anyMatch(v -> v[2] != v[0]);
                    System.out.println("BUILD PASSES: value table " + WWD_TABLE + ", " + m.size() + " cards; "
                            + (split ? "colours chosen by wwd + beta x GIH, cards ranked by wwd"
                                     : "one value chooses colours and ranks cards"));
                    valueTableLoaded = m;
                }
                t = valueTableLoaded;
            }
        }
        return t;
    }

    /** Per seat: the last build's swaps, for its trace (and so the deck dump). */
    private final java.util.Map<Integer, String> swapNotes = new java.util.concurrent.ConcurrentHashMap<>();

    /** The post-decode pass: the forced shape pass. Null when it kept the decode's spells. */
    private float[] postPasses(int seat, float[] counts, boolean[] spellG, float[] limits, int slots) {
        return shapePass(seat, counts, spellG, limits, slots);
    }

    /**
     * -Daz.buildforce=NAME (build only; off by default): every deck whose POOL holds NAME and whose two colours can cast
     * it (the shape pass's colours, or a shape-short deck's own main colours: shapeShort) holds one copy of it, in place of the lowest-valued spell whose removal keeps each of the deck's
     * colours present; the limited mana solve then builds the lands for those spells as for any deck. Any other deck is left as
     * built. For a focus round that measures one card in the decks the current builder makes from the pools that drafted
     * it, against a field it also built (tools/rebuild_pools.py).
     */
    static final String FORCE = Job.str("buildforce", "").trim();
    static final java.util.concurrent.atomic.AtomicLong FORCE_IN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FORCE_HELD = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FORCE_OFF = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FORCE_NOT_IN_POOL = new java.util.concurrent.atomic.AtomicLong();

    /** {@link #FORCE}: put the forced card into {@code deck} (slot indices) when its colours lie within {@code keep}. */
    private void forceIn(int seat, List<Integer> deck, double[] w, int[] mask, int keep, boolean[] spellG, String cols) {
        if (FORCE.isEmpty()) {
            return;
        }
        // *** ONLY A POOL THAT DRAFTED IT. *** The card is forced into the deck of a pool that holds it; a pool without it
        // (or a set without it) is left as built and counted. The decode offers only the pool's cards, so it could not
        // replay a deck holding a card the pool lacks.
        int fj = -1;
        for (int j = 0; j < universe.names.length && fj < 0; j++) {
            if (universe.names[j].equalsIgnoreCase(FORCE)) {
                fj = j;
            }
        }
        if (fj < 0 || !spellG[fj]) {
            FORCE_NOT_IN_POOL.incrementAndGet();
            return;
        }
        final int fmask = DraftRollout.colourMask(universe, fj);
        if ((fmask & ~keep) != 0) {
            FORCE_OFF.incrementAndGet();
            swapNotes.merge(seat, "force " + FORCE + ": not castable in " + cols, (x, y) -> x + "; " + y);
            return;
        }
        if (deck.contains(fj)) {
            FORCE_HELD.incrementAndGet();
            swapNotes.merge(seat, "force " + FORCE + ": already in", (x, y) -> x + "; " + y);
            return;
        }
        int out = -1;
        for (int i = 0; i < deck.size(); i++) {
            int others = 0;
            int present = 0;
            for (int k = 0; k < deck.size(); k++) {
                present |= mask[deck.get(k)] & keep;
                if (k != i) {
                    others |= mask[deck.get(k)] & keep;
                }
            }
            present |= fmask & keep;
            others |= fmask & keep;
            if ((present & ~others) == 0 && (out < 0 || w[deck.get(i)] < w[deck.get(out)])) {
                out = i;
            }
        }
        if (out < 0) {
            FORCE_OFF.incrementAndGet();
            swapNotes.merge(seat, "force " + FORCE + ": no spell can make room", (x, y) -> x + "; " + y);
            return;
        }
        final String gone = universe.names[deck.get(out)];
        deck.set(out, fj);
        FORCE_IN.incrementAndGet();
        swapNotes.merge(seat, "force " + FORCE + " for " + gone, (x, y) -> x + "; " + y);
    }

    /**
     * The shape pass's colours: among the sets of {@code shape} colours that each hold a good card (goodByColour), only
     * those that can FILL the deck -- at least {@code n} castable spells (colours within the set, colourless always) and
     * a castable spell of every colour in it -- and of those the most good cards, then the most castable spells, then
     * the lower colour bits. Without the fill condition a set first by good cards alone could hold too few spells while
     * a set it tied with held plenty, and the deck fell back to the decode's pile. Where good cards decide, this is the
     * top {@code shape} colours by good cards. 0 when no set can fill the deck (the pass is short).
     */
    private int shapeColours(double[] good, int[] mask, boolean[] spellG, float[] limits, int slots, int n) {
        return shapeColours(good, mask, spellG, limits, slots, n, true);
    }

    /** shapeColours; {@code mustFill} false keeps a set that cannot fill the deck (the splash fill tops it up). */
    private int shapeColours(double[] good, int[] mask, boolean[] spellG, float[] limits, int slots, int n,
            boolean mustFill) {
        int best = 0;
        double bestGood = -1;
        int bestCast = -1;
        for (int set = 1; set < 32; set++) {
            if (Integer.bitCount(set) != shape) {
                continue;
            }
            double g = 0;
            boolean allGood = true;
            for (int b = 0; b < 5; b++) {
                if ((set >> b & 1) != 0) {
                    allGood &= good[b] > 0;
                    g += good[b];
                }
            }
            if (!allGood) {
                continue;
            }
            int cast = 0;
            int covered = 0;
            for (int j = 0; j < slots; j++) {
                if (spellG[j] && (mask[j] & ~set) == 0) {
                    cast += Math.round(limits[j]);
                    covered |= mask[j];
                }
            }
            if ((mustFill && cast < n) || covered != set) {
                continue;
            }
            // sets are visited in increasing bit order, so only a strict improvement replaces: a full tie keeps the
            // lower bits
            if (g > bestGood || (g == bestGood && cast > bestCast)) {
                best = set;
                bestGood = g;
                bestCast = cast;
            }
        }
        return best;
    }

    /**
     * *** THE FORCED SHAPE PASS (the stack's buildshape=k). *** The deck's spells are replaced by "play your best cards" in k
     * colours (shapeColours): the best spells by published wwd (ties by slot) among the pool's spells whose colours lie
     * within them (colourless always), as many as the decode placed, with at least one card of each of the k colours -- a
     * colour absent from the best ones takes its best card in place of the worst card whose removal leaves every other
     * colour present. The limited mana solve builds the lands after, for these spells. SHORT (no k colours can fill the
     * deck): every spell in the best k colours plus the rest from one splash colour (splashFill); only when no single
     * splash colour can fill it does the decode's own deck stand ("shape short"). Null when the decode's deck is already
     * the shape's.
     */
    private float[] shapePass(int seat, float[] counts, boolean[] spellG, float[] limits, int slots) {
        SHAPE_DECKS.incrementAndGet();
        final java.util.Map<String, double[]> tab = valueTable();
        final double[] good = goodByColour(tab, spellG, limits, slots);
        final int[] mask = new int[slots];
        int n = 0;
        for (int j = 0; j < slots; j++) {
            if (spellG[j]) {
                n += Math.round(counts[j]);
                mask[j] = DraftRollout.colourMask(universe, j);
            }
        }
        int keepFull = shapeColours(good, mask, spellG, limits, slots, n);
        // *** A SHORT POOL IS STILL "THE BEST SPELLS IN THE TOP COLOURS". *** When no k colours can fill the deck, the
        // same k colours are chosen without the fill requirement, every spell castable in them is played, and the rest
        // of the deck comes from ONE more colour (splashFill). Falling back to the decode's own deck here handed short
        // pools to the spell net's sampled decode, which builds piles.
        final boolean splash = keepFull == 0;
        if (splash) {
            keepFull = shapeColours(good, mask, spellG, limits, slots, n, false);
        }
        final int keep = keepFull;
        final List<Integer> cols = new ArrayList<>();
        for (int b = 0; b < 5; b++) {
            if ((keep >> b & 1) != 0) {
                cols.add(b);
            }
        }
        cols.sort((a, b) -> good[a] != good[b] ? Double.compare(good[b], good[a]) : Integer.compare(a, b));
        final double[] w = new double[slots];
        final List<Integer> cand = new ArrayList<>();
        // the deck's colours are chosen: a colour-dependent card is valued in them (pairTerms)
        final java.util.Map<String, double[]> pt = pairTerms();
        final double[][] term = new double[slots][];
        for (int j = 0; j < slots; j++) {
            if (!spellG[j]) {
                continue;
            }
            final String nm = universe.names[j].toLowerCase(java.util.Locale.ROOT);
            final double[] v = tab.get(nm);
            w[j] = v == null ? 0.0 : v[0];
            if (keep != 0 && pt != null && (term[j] = pt.get(nm)) != null) {
                w[j] += ((int) term[j][0] & keep) != 0 ? term[j][1] : term[j][2];
            }
            if (keep != 0 && (mask[j] & ~keep) == 0) {
                for (int k = 0; k < Math.round(limits[j]); k++) {
                    cand.add(j);
                }
            }
        }
        if (keep == 0) {
            return shapeShort(seat, "no " + shape + " colours with a good card can fill " + n + " spells", counts, w,
                    mask, spellG, slots);
        }
        cand.sort((x, y) -> w[x] != w[y] ? Double.compare(w[y], w[x]) : Integer.compare(x, y));
        if (splash) {
            return splashFill(seat, cand, n, keep, counts, w, mask, spellG, limits, slots);
        }
        final List<Integer> deck = new ArrayList<>(cand.subList(0, n));
        final List<Integer> rest = new ArrayList<>(cand.subList(n, cand.size()));
        final java.util.Map<String, Double> pvt = pairValues(keep);
        final PartnerTerm pterm = PartnerTerm.of(universe.names, slots, PartnerTerm.rows());
        if (pvt != null || pterm != null) {
            // each spell gives up half a typical deck's pair value in these colours (pairCentre), so the swaps value only
            // partners beyond the typical ones; the wwd sort above is untouched by it
            final double[] wc = w.clone();
            if (pvt != null) {
                final double[] centre = pairCentre(keep, pvt);
                for (int j = 0; j < slots && j < centre.length; j++) {   // the builder axis's basics sit past the universe
                    wc[j] -= centre[j];
                }
            }
            final java.util.Map<Long, Double> memo = new java.util.HashMap<>();
            final int swaps = pairSwaps(deck, rest, wc, (x, y) -> pvt == null || x.equals(y) ? 0.0 : memo.computeIfAbsent(
                    (long) Math.min(x, y) << 32 | Math.max(x, y),
                    k -> pvt.getOrDefault(pairKey(universe.names[x], universe.names[y]), 0.0)), 4 * n, pterm);
            if (swaps > 0) {
                PAIR_DECKS.incrementAndGet();
                PAIR_SWAPS.addAndGet(swaps);
                swapNotes.merge(seat, (pterm != null ? "pair+partner swaps " : "pair swaps ") + swaps,
                        (x, y) -> x + "; " + y);
            }
        }
        for (int c : cols) {
            final int bit = 1 << c;
            if (deck.stream().anyMatch(j -> (mask[j] & bit) != 0)) {
                continue;
            }
            final Integer add = rest.stream().filter(j -> (mask[j] & bit) != 0).findFirst().orElse(null);
            if (add == null) {
                return shapeShort(seat, "no castable " + "WUBRG".charAt(c) + " spell", counts, w, mask, spellG, slots);
            }
            int present = 0;
            for (int j : deck) {
                present |= mask[j] & keep;
            }
            for (int i = deck.size() - 1; i >= 0; i--) {
                int others = 0;
                for (int k = 0; k < deck.size(); k++) {
                    if (k != i) {
                        others |= mask[deck.get(k)] & keep;
                    }
                }
                if ((present & ~others) == 0) {
                    deck.remove(i);
                    break;
                }
            }
            rest.remove(add);
            deck.add(add);
        }
        final StringBuilder colsName = new StringBuilder();
        for (int c : cols) {
            colsName.append("WUBRG".charAt(c));
        }
        forceIn(seat, deck, w, mask, keep, spellG, colsName.toString());
        if (jointOn()) {
            jointCands.put(seat, new JointCands(new ArrayList<>(rest), keep, limits.clone()));
        }
        final float[] out = counts.clone();
        for (int j = 0; j < slots; j++) {
            if (spellG[j]) {
                out[j] = 0f;
            }
        }
        for (int j : deck) {
            out[j] += 1f;
            if (term[j] != null) {
                (((int) term[j][0] & keep) != 0 ? PAIR_IN : PAIR_OUT).incrementAndGet();
            }
        }
        if (java.util.Arrays.equals(out, counts)) {
            swapNotes.merge(seat, "shape " + colsName + ": the decode's own deck", (x, y) -> x + "; " + y);
            return null;
        }
        SHAPE_CHANGED.incrementAndGet();
        swapNotes.merge(seat, "shape " + colsName, (x, y) -> x + "; " + y);
        return out;
    }

    /**
     * The pool's good cards per colour (W U B R G), copies counted: GOOD = the table's colour value (wwd + beta x GIH)
     * above the median of this set's cards in the value table (train_draft_rnad.good_card_weights; the table, not the universe's published wwd, which a run
     * without the drafter's wwd inputs never loads). A gold card counts for each of its colours.
     */
    private double[] goodByColour(java.util.Map<String, double[]> tab, boolean[] spellG, float[] limits, int slots) {
        return goodByColour(tab, universe, spellG, limits, slots);
    }

    /**
     * goodByColour for any universe: per colour, the copies of {@code limits} whose value in {@code tab} is above the
     * median of the universe's cards there. {@code spellG} null: every slot counts (a land carries no colour). The ONE
     * count the shape pass and the drafter's colour terms (NetDrafter) both read, so a pool's colours are the same pair
     * to both.
     */
    static double[] goodByColour(java.util.Map<String, double[]> tab, DraftUniverse u, boolean[] spellG, float[] limits,
                                 int slots) {
        final double[] inTable = java.util.Arrays.stream(u.names)
                .map(nm -> nm == null ? null : tab.get(nm.toLowerCase(java.util.Locale.ROOT)))
                .filter(java.util.Objects::nonNull).mapToDouble(v -> v[2]).sorted().toArray();
        final double line = inTable.length == 0 ? Double.POSITIVE_INFINITY : inTable.length % 2 == 1
                ? inTable[inTable.length / 2] : 0.5 * (inTable[inTable.length / 2 - 1] + inTable[inTable.length / 2]);
        final double[] good = new double[5];
        for (int j = 0; j < slots; j++) {
            if ((spellG != null && !spellG[j]) || limits[j] <= 0) {
                continue;
            }
            final double[] v = tab.get(u.names[j].toLowerCase(java.util.Locale.ROOT));
            if (v != null && v[2] > line) {
                final int m = DraftRollout.colourMask(u, j);
                for (int b = 0; b < 5; b++) {
                    if ((m >> b & 1) != 0) {
                        good[b] += limits[j];
                    }
                }
            }
        }
        return good;
    }

    /**
     * A short pool's deck: every spell castable in the chosen colours ({@code inKeep}, sorted best first), then the
     * {@code n - inKeep.size()} best spells needing exactly one more colour, from the colour whose best that many add
     * the most value (ties: the lower colour bit). Only when no single extra colour has enough spells does the decode's
     * own deck stand (shapeShort). Pair swaps and the joint search's spell moves are not run on it: there is no bench
     * in its colours to swap from.
     */
    private float[] splashFill(int seat, List<Integer> inKeep, int n, int keep, float[] counts, double[] w, int[] mask,
            boolean[] spellG, float[] limits, int slots) {
        final int need = n - inKeep.size();
        int bestC = -1;
        double bestV = Double.NEGATIVE_INFINITY;
        List<Integer> bestAdd = null;
        for (int c = 0; c < 5; c++) {
            final int bit = 1 << c;
            if ((keep & bit) != 0) {
                continue;
            }
            final List<Integer> extra = new ArrayList<>();
            for (int j = 0; j < slots; j++) {
                if (spellG[j] && (mask[j] & bit) != 0 && (mask[j] & ~(keep | bit)) == 0) {
                    for (int k = 0; k < Math.round(limits[j]); k++) {
                        extra.add(j);
                    }
                }
            }
            if (extra.size() < need) {
                continue;
            }
            extra.sort((x, y) -> w[x] != w[y] ? Double.compare(w[y], w[x]) : Integer.compare(x, y));
            double v = 0;
            for (int i = 0; i < need; i++) {
                v += w[extra.get(i)];
            }
            if (v > bestV) {
                bestV = v;
                bestC = c;
                bestAdd = new ArrayList<>(extra.subList(0, need));
            }
        }
        if (bestAdd == null) {
            return shapeShort(seat, "no " + shape + " colours plus one splash can fill " + n + " spells", counts, w,
                    mask, spellG, slots);
        }
        SHAPE_SPLASH.incrementAndGet();
        final StringBuilder name = new StringBuilder();
        for (int b = 0; b < 5; b++) {
            if ((keep >> b & 1) != 0) {
                name.append("WUBRG".charAt(b));
            }
        }
        final List<Integer> deck = new ArrayList<>(inKeep);
        deck.addAll(bestAdd);
        forceIn(seat, deck, w, mask, keep | (1 << bestC), spellG, name + " + " + "WUBRG".charAt(bestC));
        final float[] out = counts.clone();
        for (int j = 0; j < slots; j++) {
            if (spellG[j]) {
                out[j] = 0f;
            }
        }
        for (int j : deck) {
            out[j] += 1f;
        }
        swapNotes.merge(seat, "shape " + name + " + splash " + "WUBRG".charAt(bestC) + " (" + need + " spells; short pool)",
                (x, y) -> x + "; " + y);
        SHAPE_CHANGED.incrementAndGet();
        return java.util.Arrays.equals(out, counts) ? null : out;
    }

    /**
     * A pool the shape pass cannot shape keeps the decode's own deck. -Daz.buildforce still applies to that deck, in ITS
     * main colours (DraftRollout.deckMain): "short" is about the colours the pass tried, not the deck that plays, so a
     * pool whose decode built a deck that can cast the card is a pool the probe measures. Null when nothing changed.
     */
    private float[] shapeShort(int seat, String why, float[] counts, double[] w, int[] mask, boolean[] spellG,
                               int slots) {
        SHAPE_SHORT.incrementAndGet();
        swapNotes.merge(seat, "shape short: " + why, (x, y) -> x + "; " + y);
        if (FORCE.isEmpty()) {
            return null;
        }
        final List<Integer> deck = new ArrayList<>();
        for (int j = 0; j < slots; j++) {
            if (spellG[j]) {
                for (int k = 0; k < Math.round(counts[j]); k++) {
                    deck.add(j);
                }
            }
        }
        final int keep = DraftRollout.deckMain(DraftRollout.deckCount(counts, spellG, universe));
        final StringBuilder name = new StringBuilder();
        for (int b = 0; b < 5; b++) {
            if ((keep >> b & 1) != 0) {
                name.append("WUBRG".charAt(b));
            }
        }
        forceIn(seat, deck, w, mask, keep, spellG, name + " (the decode's deck)");
        final float[] out = counts.clone();
        for (int j = 0; j < slots; j++) {
            if (spellG[j]) {
                out[j] = 0f;
            }
        }
        for (int j : deck) {
            out[j] += 1f;
        }
        return java.util.Arrays.equals(out, counts) ? null : out;
    }

    /**
     * The spell steps decoded FORCED to {@code forced} (final spell counts) and recorded: each step takes, among the
     * forced cards still to place, the one the net's share ranks highest, at the probability the decode gives it among
     * that step's candidates -- the build written as though the builder had decoded it. Every legal card is a
     * candidate (spellCandidates), so a forced card missing from them is a bug, refused. Returns the next row index.
     */
    private int apportionForced(int seat, int row, double[] share, int n, boolean[] group, float[] limits,
                                float[] counts, float value, float[] forced) {
        final int slots = share.length;
        final int[] cand = new int[slots + 1];
        final double[] pr = new double[slots + 1];
        for (int step = 0; step < n; step++) {
            int m = spellCandidates(group, limits, counts, cand);
            int j = -1;
            for (int k = 0; k < slots; k++) {
                if (group[k] && forced[k] - counts[k] > 0.5f && (j < 0 || share[k] > share[j])) {
                    j = k;
                }
            }
            if (j < 0) {
                throw new IllegalStateException("seat " + seat + ": the swapped deck has no spell left to place at step "
                        + step + " of " + n);
            }
            int slot = -1;
            for (int i = 0; i < m; i++) {
                if (cand[i] == j) {
                    slot = i;
                }
            }
            if (slot < 0) {
                throw new IllegalStateException("seat " + seat + ": forced spell " + universe.names[j]
                        + " is not a legal candidate at step " + step + " of " + n);
            }
            pickByShare(share, cand, m, pr);                // the decode's probabilities over this step's candidates
            if (corpus != null) {
                corpus.addStep(pod, seat, row, BuildCorpus.KIND_SPELL, cand, m, slot, (float) pr[slot], value, counts,
                        limits);
            }
            row++;
            counts[j] += 1f;
        }
        return row;
    }

    /**
     * The spell step's candidates: every legal card of the group, in slot order. The step samples share^(1/T) among
     * them (pickByShare).
     *
     * <p>*** NO CAP: THE POLICY DECIDES WHAT IT TRIES. *** A cap truncates the build to cards the net already favours,
     * so a card outside them can never be played and never earn the reward that would raise it -- and in a format the
     * net has not seen, its distribution is flatter and a cap would cut exactly that exploration. Off-colour lands are
     * kept out by a rule (liveLandGroup) and off-colour spells by the rewards.
     */
    private static int spellCandidates(boolean[] group, float[] limits, float[] counts, int[] cand) {
        int m = 0;
        for (int j = 0; j < group.length; j++) {
            if (group[j] && limits[j] - counts[j] > 0f) {
                cand[m++] = j;
            }
        }
        return m;
    }

    private int apportion(int seat, int row, int kind, double[] share, int n, boolean[] group,
                          float[] limits, float[] counts, float value) {
        return apportion(seat, row, kind, share, n, group, limits, counts, value, null);
    }

    /**
     * the stack's buildspellrequery (DEFAULT OFF): the spell step re-asks the spell net before every spell, with the spells
     * already placed as its deck, instead of drawing all of them from the one empty-prefix query.
     *
     * <p>*** WHY. *** From one empty-prefix distribution, the 23rd spell is chosen knowing nothing about the 22 before
     * it: a deck that has drifted into two colours still draws its last slots from shares set before any colour was
     * chosen. The net's deck pool already reads the placed cards; re-querying is what lets it use them.
     *
     * <p>The step rule is the rank decode's ({@link #spellCandidates}, {@link #pickByShare}) on each step's own share,
     * over the spell group restricted to the cards still legal at that step -- the set Python's softmax sees, since it
     * masks every illegal slot to -inf before the group. The corpus row records the counts the net was queried at
     * and that query's value, so the trainer rebuilds each step's state exactly ("spell_query": "each").
     *
     * <p>Step 0 reuses the empty-prefix query: it IS that state. A net trained only at the empty prefix answers
     * arbitrarily at partial decks, so this needs the spell net (and its anchors) distilled into those states first
     * (tools/distill_spell_requery.py).
     */
    static final boolean SPELL_REQUERY = Stack.flag("buildspellrequery");

    private int apportionRequery(int seat, int row, int n, boolean[] spellG, float[] limits, float[] counts,
                                 float landIn, float[] lg, float v0, float[] forced, List<Object[]> hold) {
        final int slots = lg.length;
        final int[] cand = new int[slots];
        final double[] pr = new double[slots];
        final boolean[] legal = new boolean[slots];
        final boolean[] group = new boolean[slots];
        float v = v0;
        for (int step = 0; step < n; step++) {
            if (step > 0) {
                if (gpuSpell != null) {
                    v = gpuSpell.forward(counts, limits, landIn, lg, legal);
                } else {
                    v = net.forward(universe.statics, counts, limits, slots, formatCtx,
                            SELFPLAY_SKILL, SELFPLAY_IS_TRADITIONAL, null, landIn, lg, legal, scratch);
                }
                for (int j = 0; j < slots; j++) {
                    group[j] = spellG[j] && legal[j];
                }
            } else {
                System.arraycopy(spellG, 0, group, 0, slots);
            }
            final double[] share = groupSoftmax(lg, group, slots);
            final int m = spellCandidates(group, limits, counts, cand);
            if (m == 0) {
                throw new IllegalStateException("seat " + seat + " ran out of legal spells at step " + step + " of "
                        + n + " -- the land-count range is wrong");
            }
            int slot;
            if (forced != null) {
                // the policy's own probabilities over the candidates, then the forced card it ranks highest
                pickByShare(share, cand, m, pr);
                slot = -1;
                for (int i = 0; i < m; i++) {
                    final int j = cand[i];
                    if (forced[j] - counts[j] > 0.5f && (slot < 0 || pr[i] > pr[slot])) {
                        slot = i;
                    }
                }
                if (slot < 0) {
                    throw new IllegalStateException("seat " + seat + ": no forced spell is a candidate at step " + step
                            + " (the forced deck needs a card the decode cannot offer)");
                }
            } else {
                slot = pickByShare(share, cand, m, pr);
            }
            if (hold != null) {
                hold.add(new Object[]{row, java.util.Arrays.copyOf(cand, m), m, slot, (float) pr[slot], v,
                        counts.clone(), limits.clone()});
            } else if (corpus != null) {
                corpus.addStep(pod, seat, row, BuildCorpus.KIND_SPELL, cand, m, slot, (float) pr[slot], v, counts,
                        limits);
            }
            row++;
            counts[cand[slot]] += 1f;
        }
        return row;
    }

    /** {@link #apportion}, its corpus rows held in {@code hold} (copies of each addStep's arguments) instead of
     *  written, when {@code hold} is non-null. */
    private int apportion(int seat, int row, int kind, double[] share, int n, boolean[] group,
                          float[] limits, float[] counts, float value, List<Object[]> hold) {
        final int slots = share.length;
        final int[] cand = new int[slots];
        final double[] pr = new double[slots];
        for (int step = 0; step < n; step++) {
            final int m = spellCandidates(group, limits, counts, cand);
            if (m == 0) {
                throw new IllegalStateException("seat " + seat + " ran out of legal cards in group "
                        + kind + " at step " + step + " of " + n + " -- the land-count range is wrong");
            }
            // sample by the net's own share among the candidates (T=0 takes the best one)
            final int slot = pickByShare(share, cand, m, pr);
            if (hold != null) {
                hold.add(new Object[]{row, java.util.Arrays.copyOf(cand, m), m, slot, (float) pr[slot], value,
                        counts.clone(), limits.clone()});
            } else if (corpus != null) {
                corpus.addStep(pod, seat, row, kind, cand, m, slot, (float) pr[slot], value, counts, limits);
            }
            row++;
            counts[cand[slot]] += 1f;
        }
        return row;
    }

    /**
     * Take the card furthest below its target share, softened by {@link #temperature}.
     *
     * <p>The score is {@code target[j] - counts[j]}, in units of CARDS. A basic's share is ~8 and a
     * singleton spell's is ~1, so early on the deficit ordering is decisive and the land count
     * comes out near-deterministic -- which is the point, since sampling that choice was the whole
     * of the observed spread. As the deck fills, the remaining spells sit at nearly equal deficits
     * and the softmax there is a genuine choice, so exploration survives exactly where the card
     * SELECTION signal lives.
     *
     * <p>At temperature 0 this is plain `apportion`, the rule the oracle test shows reproduces a
     * deck exactly from its own composition.
     *
     * @return an index into {@code cand}; {@code pr} holds that block's probabilities.
     */
    /**
     * the stack's land_facts.tsv (tools/mana_solver.py facts): the mana TEACHER, required by a constructed build. ManaSim solves
     * its options (ManaSim.TEACHERS) for the deck's spells, and the option net picks the one the deck plays
     * (chooseManaOption).
     */
    static final String LAND_FACTS = Stack.file(Stack.LAND_FACTS);
    /** the stack's mana_option.bin: the option net (tools/mana_option_net.py export), required by a constructed build. */
    static final String MANA_OPTION_NET = Stack.file(Stack.MANA_OPTION);
    private static ManaOptionNet optionNet;
    /** Sampled games per mana base evaluation (one fixed set of orders, every deck the same). */
    static final int MANA_SIM_SAMPLES = 500;
    /** the sampled orders' seed. */
    static final long MANA_SIM_SEED = 1L;
    private static java.util.Map<String, ManaSim.Fact> simFacts;
    private static int[][] simOrders;
    private int[][] slotCost;

    /** The land facts the mana teacher reads (loaded on first use). */
    static java.util.Map<String, ManaSim.Fact> simFacts() {
        ensureSim();
        return simFacts;
    }

    static synchronized void ensureSim() {
        if (simFacts == null) {
            try {
                simFacts = ManaSim.readFacts(java.nio.file.Paths.get(LAND_FACTS));
            } catch (java.io.IOException e) {
                throw new IllegalStateException("the stack's land_facts.tsv: cannot read " + LAND_FACTS, e);
            }
            simOrders = ManaSim.orders(MANA_SIM_SAMPLES, MANA_SIM_SEED);
        }
    }

    private static synchronized void ensureOptions() {
        if (optionNet != null) {
            return;
        }
        if (MANA_OPTION_NET.isEmpty()) {
            throw new IllegalStateException("a constructed build picks among the mana teacher's options: "
                    + "the stack's mana_option.bin (tools/mana_option_net.py) is required");
        }
        try {
            optionNet = ManaOptionNet.load(java.nio.file.Paths.get(MANA_OPTION_NET));
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        if (ManaSim.TEACHERS.length != ManaOptionNet.N_FEAT - 11) {
            throw new IllegalStateException("the option features carry a one-hot over " + (ManaOptionNet.N_FEAT - 11)
                    + " options; ManaSim has " + ManaSim.TEACHERS.length);
        }
        System.out.printf("  mana options: %s, picked by option net %s%n", String.join(" ", ManaSim.TEACHERS),
                optionNet.signature);
    }

    /** One constructed deck's mana options: per option its features, lands (per slot) and probability; the pick. */
    static final class ManaOptionChoice {
        float[][] feats;
        float[][] lands;
        double[] p;
        /** Whether the option's lands can cast every spell of the deck (ManaSim.uncastable); an option that cannot is
         *  never picked, unless no option can (then all stay open and the deck's dead draws do not count). */
        boolean[] castable;
        int chosen;
    }

    /** Builds whose every mana option left some spell uncastable (all options stayed open): printed by the caller. */
    static final java.util.concurrent.atomic.AtomicInteger NO_CASTABLE_OPTION = new java.util.concurrent.atomic.AtomicInteger();

    /** A 60's spells (counts on the non-land slots) as ManaSim sees them, or null when spells + lands is not a 60. */
    private ManaSim.Spells deckSpells(float[] counts, boolean[] isLand, int nLands, int slots) {
        if (slotCost == null) {
            slotCost = new int[slots][];
        }
        return deckSpells(universe, slotCost, counts, isLand, nLands, slots);
    }

    /** deckSpells for any universe, with the caller's per-slot cost cache (filled on first use of a slot). */
    static ManaSim.Spells deckSpells(DraftUniverse universe, int[][] slotCost, float[] counts, boolean[] isLand,
                                     int nLands, int slots) {
        final java.util.TreeMap<String, int[]> costs = new java.util.TreeMap<>();
        final java.util.Map<String, Integer> copies = new java.util.HashMap<>();
        int nSpells = 0;
        for (int j = 0; j < slots; j++) {
            final int q = Math.round(counts[j]);
            if (isLand[j] || q <= 0) {
                continue;
            }
            if (slotCost[j] == null) {
                final PaperCard pc = FModel.getMagicDb().getCommonCards().getUniqueByName(universe.names[j]);
                if (pc == null) {
                    throw new IllegalStateException("mana teacher: cannot resolve '" + universe.names[j] + "'");
                }
                final int[] c = ManaSim.cost(pc.getRules().getManaCost(), pc.getRules().getType().isPermanent());
                slotCost[j] = java.util.Arrays.copyOf(c, 8);
                slotCost[j][7] = ManaSim.landNeeds(pc.getRules().getMainPart().getKeywords());
            }
            final String n = universe.names[j].toLowerCase(java.util.Locale.ROOT);
            costs.put(n, slotCost[j]);
            copies.merge(n, q, Integer::sum);
            nSpells += q;
        }
        return nSpells + nLands == ManaSim.DECK ? new ManaSim.Spells(costs, copies) : null;
    }

    /**
     * The option net's pick among the mana teacher's options for a constructed deck's spells: each option is solved by
     * ManaSim, described by {@link #manaOptionFeatures} and scored by
     * the option net; one is SAMPLED from the softmax (the mana step's own seat stream) and recorded with its
     * probability, so the option net's update is on-policy.
     */
    private ManaOptionChoice chooseManaOption(float[] counts, boolean[] isLand, int nLands, int slots) {
        if (LAND_FACTS.isEmpty()) {
            throw new IllegalStateException("a constructed build picks among the mana teacher's options: "
                    + "the stack's land_facts.tsv is required");
        }
        ensureSim();
        ensureOptions();
        final ManaSim.Spells sp = deckSpells(counts, isLand, nLands, slots);
        if (sp == null) {
            throw new IllegalStateException("constructed mana options: spells + " + nLands + " lands is not a "
                    + ManaSim.DECK);
        }
        final ManaOptionChoice c = scoreManaOptions(universe, sp, isLand, slots, nLands, optionNet);
        // the first option whose cumulative probability passes the draw; the last one if rounding leaves a sliver
        final double u = rng().nextDouble();
        double acc = 0.0;
        c.chosen = -1;
        for (int o = c.p.length - 1; o >= 0 && c.chosen < 0; o--) {
            if (c.p[o] > 0.0) {
                c.chosen = o;          // the last open option if rounding leaves a sliver
            }
        }
        for (int o = 0; o < c.p.length; o++) {
            acc += c.p[o];
            if (u < acc) {
                c.chosen = o;
                break;
            }
        }
        return c;
    }

    /**
     * The mana teacher's options for a deck's spells, each with its lands, features and the option net's probability
     * (chosen unset): the decode samples from it.
     */
    static ManaOptionChoice scoreManaOptions(DraftUniverse universe, ManaSim.Spells sp, boolean[] isLand, int slots,
                                             int nLands, ManaOptionNet optionNet) {
        final ManaSim.Teacher[] ts = ManaSim.teachers(sp, nLands, simFacts, simOrders, false);
        final java.util.Map<String, Integer> slotOf = new java.util.HashMap<>();
        for (int j = 0; j < slots; j++) {
            if (isLand[j]) {
                slotOf.put(universe.names[j].toLowerCase(java.util.Locale.ROOT), j);
            }
        }
        final int n = ts.length;
        final ManaOptionChoice c = new ManaOptionChoice();
        c.lands = new float[n][slots];
        c.castable = new boolean[n];
        boolean any = false;
        for (int o = 0; o < n; o++) {
            c.castable[o] = ManaSim.uncastable(sp, ts[o].base, simFacts).isEmpty();
            any |= c.castable[o];
        }
        if (!any) {
            java.util.Arrays.fill(c.castable, true);
            NO_CASTABLE_OPTION.incrementAndGet();
        }
        for (int o = 0; o < n; o++) {
            for (java.util.Map.Entry<String, Integer> e : ts[o].base.entrySet()) {
                final Integer j = slotOf.get(e.getKey());
                if (j == null) {
                    throw new IllegalStateException("mana teacher chose " + e.getKey() + ", which is no land slot of "
                            + universe.code);
                }
                c.lands[o][j] = e.getValue();
            }
        }
        c.feats = new float[n][];
        c.p = new double[n];
        double mx = Double.NEGATIVE_INFINITY;
        final double[] lg = new double[n];
        for (int o = 0; o < n; o++) {
            c.feats[o] = manaOptionFeatures(ts[o], nLands, o, n);
            lg[o] = optionNet.logit(c.feats[o]);
            if (c.castable[o]) {
                mx = Math.max(mx, lg[o]);
            }
        }
        // the softmax over the castable options only (tools/mana_option_net.py masks the same ones from the record)
        double z = 0.0;
        for (int o = 0; o < n; o++) {
            c.p[o] = c.castable[o] ? Math.exp(lg[o] - mx) : 0.0;
            z += c.p[o];
        }
        for (int o = 0; o < n; o++) {
            c.p[o] /= z;
        }
        return c;
    }

    /**
     * One mana option's features, the option net's input (ManaOptionNet.N_FEAT wide; the trainer reads them back from the
     * corpus, never recomputes them): goldfish mana spent and life paid per game (over ten); two zeros (the input
     * layout is fixed: every trained option net reads its land make-up and one-hot at these positions); the option's land
     * make-up as shares of its lands (basics, two-colour lands, three- and four-colour lands, any-colour
     * lands, fetches, lands that can enter tapped, pain lands); the option's one-hot.
     */
    static float[] manaOptionFeatures(ManaSim.Teacher t, int nLands, int option, int nOptions) {
        final float[] x = new float[ManaOptionNet.N_FEAT];
        x[0] = (float) (t.spent / (double) MANA_SIM_SAMPLES / 10.0);
        x[1] = (float) (t.life / (double) MANA_SIM_SAMPLES / 10.0);
        for (java.util.Map.Entry<String, Integer> e : t.base.entrySet()) {
            final ManaSim.Fact f = simFacts.get(e.getKey());
            final float s = e.getValue() / (float) nLands;
            final int colours = Integer.bitCount(f.free);
            if (ManaSim.BASICS.containsKey(e.getKey())) {
                x[4] += s;
            } else if (colours == 2) {
                x[5] += s;
            } else if (colours == 3 || colours == 4) {
                x[6] += s;
            } else if (colours == 5) {
                x[7] += s;
            }
            if (f.fetch != 0) {
                x[8] += s;
            }
            if (f.tapped || (f.fetch != 0 && f.fetchTapped)) {
                x[9] += s;
            }
            if (f.pain != ManaSim.PAIN_NONE) {
                x[10] += s;
            }
        }
        x[11 + option] = 1f;
        return x;
    }

    private static final String[] BASIC_NAMES = {"plains", "island", "swamp", "mountain", "forest"};

    /**
     * [0]: colour bit (W U B R G = 1 2 4 8 16) of each builder slot that is a basic land, 0 otherwise; [1]: the
     * colour-identity bits of each slot's card; [2]: 1 for a land whose only job is fetching a basic land from the
     * library (Terramorphic Expanse, Evolving Wilds), 0 otherwise. Built once per builder and published as ONE
     * reference, so a thread never sees one table without the others.
     */
    private volatile int[][] colourTables;

    /**
     * The mana step may place a land that makes coloured mana only when the placed SPELLS use every colour it makes --
     * a mana symbol of that colour in a placed spell's cost or rules text (Forge's colour identity). A basic is one
     * colour; a dual (a checkland) needs both of its colours in the deck. Lands that make no coloured mana of their
     * own (colourless, any colour) are untouched, and a land that fetches a basic is placeable only when the spells use
     * two or more colours: in a one-colour deck it is a basic that enters tapped a turn late.
     *
     * <p>*** A RULE, NOT A LEARNED PREFERENCE. *** A land of a colour nothing in the deck asks for is a dead land, and a
     * dual with only one of its colours is a basic that sometimes enters tapped; neither is ever right, and the pod
     * outcome barely sees one such land, so a learned "don't" drifts back.
     *
     * <p>*** THE COLOURS ARE THE SPELLS', NEVER THE PLACED LANDS'. *** Counting a placed dual's colours as used made its
     * colours' basics live, and made the group change across mana rows. The masked group is the candidate set the corpus
     * records for every mana row, and the trainer takes it from the FIRST mana row's offered candidates
     * (tools/draft_state.FactoredBuildBatcher), so it must not change while the lands are placed. If the placed spells
     * use no colour at all, the group is left whole, since then no coloured land is live and the deck still needs
     * lands.
     */
    private boolean[] liveLandGroup(boolean[] landG, float[] counts, int slots) {
        int[][] t = colourTables;
        if (t == null) {
            final int[] bc = new int[slots];
            final int[] id = new int[slots];
            final int[] fetch = new int[slots];
            for (int j = 0; j < slots; j++) {
                final String nm = universe.nameAt(j).toLowerCase(java.util.Locale.ROOT);
                for (int b = 0; b < 5; b++) {
                    if (nm.equals(BASIC_NAMES[b])) {
                        bc[j] = 1 << b;
                    }
                }
                final PaperCard pc = FModel.getMagicDb().getCommonCards().getUniqueByName(universe.nameAt(j));
                id[j] = pc == null ? 0 : (pc.getRules().getColorIdentity().getColor() & 0x1f);
                if (pc != null && pc.getRules().getType().isLand() && id[j] == 0) {
                    for (String ab : pc.getRules().getMainPart().getAbilities()) {
                        if (ab.contains("ChangeZone") && ab.contains("Origin$ Library") && ab.contains("Land.Basic")) {
                            fetch[j] = 1;
                        }
                    }
                }
            }
            t = new int[][] {bc, id, fetch};
            colourTables = t;
        }
        final int[] basicColour = t[0];
        final int[] identity = t[1];
        final int[] fetches = t[2];
        int used = 0;
        for (int j = 0; j < slots; j++) {
            if (counts[j] > 0f && !landG[j]) {          // a placed land is a pool land: landG holds it
                used |= identity[j];
            }
        }
        if (used == 0) {
            return landG;
        }
        final boolean[] g = landG.clone();
        for (int j = 0; j < slots; j++) {
            if (g[j] && !ManaSim.landLive(basicColour[j] != 0 ? basicColour[j] : identity[j], fetches[j] != 0, used)) {
                g[j] = false;
            }
        }
        return g;
    }

    /**
     * The FACTORED builder's spell and mana picks score {@code log(max(target - count, 0) + LOG_SCORE_EPS)}, not
     * {@code target - count} (the corpus records "score": "logdeficit"; the trainer uses the same function).
     *
     * <p>*** THE LINEAR SCORE CANNOT EXPRESS "NEVER PLAY THIS CARD". *** Every legal card has a deficit >= 0, so at
     * T=1 its weight is at least e^0, comparable to an on-colour card's: the decode would play off-colour cards
     * whatever the spell net learned. The log score draws in proportion to the remaining deficit -- an urn holding
     * the net's target composition -- so a card the net gives ~0 share is ~never drawn, and on the first pick the
     * policy IS softmax(net logits). T=0 is unchanged (argmax of a monotone transform). The EPS is a floor.
     */
    static final double LOG_SCORE_EPS = 1e-3;

    /** Sample a candidate by share^(1/T), normalised over the kept set; T=0 takes the highest share. */
    private int pickByShare(double[] share, int[] cand, int n, double[] pr) {
        if (temperature <= 1e-6f) {
            int best = 0;
            for (int i = 1; i < n; i++) {
                if (share[cand[i]] > share[cand[best]]) {
                    best = i;
                }
            }
            java.util.Arrays.fill(pr, 0, n, 0.0);
            pr[best] = 1.0;
            return best;
        }
        double mx = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            mx = Math.max(mx, Math.log(Math.max(share[cand[i]], 1e-30)) / temperature);
        }
        double z = 0.0;
        for (int i = 0; i < n; i++) {
            pr[i] = Math.exp(Math.log(Math.max(share[cand[i]], 1e-30)) / temperature - mx);
            z += pr[i];
        }
        double r = rng().nextDouble() * z;
        int pick = n - 1;
        for (int i = 0; i < n; i++) {
            r -= pr[i];
            if (r <= 0) {
                pick = i;
                break;
            }
        }
        for (int i = 0; i < n; i++) {
            pr[i] /= z;
        }
        return pick;
    }

    private int pickByDeficit(double[] target, float[] counts, int[] cand, int n, double[] pr) {
        return pickByDeficit(target, counts, cand, n, pr, false);
    }

    private int pickByDeficit(double[] target, float[] counts, int[] cand, int n, double[] pr,
                              boolean logScore) {
        if (temperature <= 1e-6f) {
            int best = 0;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                final double d = target[cand[i]] - counts[cand[i]];
                if (d > bestScore) {
                    bestScore = d;
                    best = i;
                }
                pr[i] = 0.0;
            }
            pr[best] = 1.0;
            return best;
        }
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            final double d = target[cand[i]] - counts[cand[i]];
            pr[i] = logScore ? Math.log(Math.max(d, 0.0) + LOG_SCORE_EPS) : d;
            max = Math.max(max, pr[i]);
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            pr[i] = Math.exp((pr[i] - max) / temperature);
            sum += pr[i];
        }
        double r = rng().nextDouble() * sum;
        int chosen = n - 1;
        for (int i = 0; i < n; i++) {
            r -= pr[i];
            if (r <= 0) {
                chosen = i;
                break;
            }
        }
        for (int i = 0; i < n; i++) {
            pr[i] /= sum;
        }
        return chosen;
    }

    /**
     * Counts over the universe -> a Forge deck.
     *
     * <p>Drafted cards are taken from the seat's OWN pool objects, so the deck holds the exact
     * printings that were drafted. Basics are looked up by name, since a limited builder is given
     * them rather than drafting them.
     */
    private Deck toDeck(int seat, List<PaperCard> pool, float[] counts, int slots) {
        return toDeck(seat, pool, counts, slots, DECK_SIZE);
    }

    private Deck toDeck(int seat, List<PaperCard> pool, float[] counts, int slots, int deckSize) {
        final List<PaperCard> byIndex = new ArrayList<>(java.util.Collections.nCopies(slots, null));
        for (PaperCard c : pool) {
            final int j = universe.builderIndexOf(c.getName());
            if (j >= 0 && byIndex.get(j) == null) {
                byIndex.set(j, c);
            }
        }
        final Deck deck = new Deck("net-seat-" + seat);
        int placed = 0;
        for (int j = 0; j < slots; j++) {
            final int k = Math.round(counts[j]);
            if (k <= 0) {
                continue;
            }
            PaperCard card = byIndex.get(j);
            if (card == null) {
                card = FModel.getMagicDb().getCommonCards().getUniqueByName(universe.names[j]);
            }
            if (card == null) {
                throw new IllegalStateException("cannot resolve '" + universe.names[j] + "'");
            }
            deck.getMain().add(card, k);
            placed += k;
        }
        if (placed != deckSize) {
            throw new IllegalStateException("seat " + seat + " built " + placed + " cards, not "
                    + deckSize);
        }
        return deck;
    }
}
