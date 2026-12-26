package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * The builder's R-NaD corpus: one row per "add a card" step, as .npy columns.
 *
 * <p>Separate from {@link DraftCorpus} because it trains a DIFFERENT NET over a different action
 * space. Folding both into one directory with a `kind` column would make every loader start by
 * splitting them, and would let a row from one net reach the other's update -- which trains and
 * produces a number.
 *
 * <p>*** THE DECK PREFIX IS STORED SPARSELY, NOT REBUILT FROM THE ACTION SEQUENCE. ***
 * The draft corpus stores only raw decisions because pool counts, recency and the seen set are all
 * functions of the pick sequence. Here the prefix IS the action sequence -- counts after t steps is
 * just the first t actions tallied -- so in principle the same argument applies. It is stored
 * anyway, at ~7 nonzero slots per row, because it is the one thing that makes a row independently
 * checkable: {@link tools/read_build_corpus.py} verifies that the tallied prefix equals the stored
 * one, which is a direct test that Java and Python agree about what state each decision was made
 * in. That check found nothing here only because the draft side had already found the bug it was
 * looking for.
 *
 * <pre>
 *   per STEP        pod seat step n_cand chosen mu value share deck_nnz
 *   per CANDIDATE   cand_card                 (universe slot; n_cand of them)
 *   per DECK SLOT   deck_card deck_count      (the prefix, sparse)
 * </pre>
 *
 * <p>Rows for one seat's build land contiguously and in step order, for the reason
 * {@link DraftCorpus} spells out: v-trace scans a trajectory backwards and a misordered row makes
 * it bootstrap off the wrong successor state. A seat's 40 steps ARE produced consecutively (unlike
 * draft picks, which interleave across seats), but they are buffered per seat anyway so that
 * concurrent pods cannot interleave.
 */
final class BuildCorpus extends PodCorpus {
    /** Row kinds. WHOLE is the single-net decode; the other two are the factored builder's. Kind 2 was the retired mana
     *  net's rows (limited lands come from the limited mana solve, which records none): never reused. */
    static final int KIND_LAND_COUNT = 0;
    static final int KIND_SPELL = 1;
    static final int KIND_WHOLE = 3;

    private long stepRows;
    private long candRows;
    BuildCorpus(Path dir, DraftUniverse universe, String setCode, int seats,
                float temperature) throws IOException {
        this(dir, universe, setCode, seats, temperature, null, Float.NaN, 0f);
    }

    /**
     * @param landSlots non-null for the FACTORED builder: which slots are lands, written into
     *                  format.json so the trainer never decides that for itself. A land-count row's
     *                  candidates ({@code cand_card}) are the land COUNTS on offer, not slots.
     */
    BuildCorpus(Path dir, DraftUniverse universe, String setCode, int seats,
                float temperature, boolean[] landSlots, float landLogSigma, float landOffset)
            throws IOException {
        this(dir, universe, setCode, seats, temperature, landSlots, landLogSigma, landOffset, null, null);
    }

    /** A LIMITED factored build whose nets may decide the land count as constructed does (see LandSpec). */
    BuildCorpus(Path dir, DraftUniverse universe, String setCode, int seats,
                float temperature, boolean[] landSlots, float landLogSigma, float landOffset, LandSpec land)
            throws IOException {
        this(dir, universe, setCode, seats, temperature, landSlots, landLogSigma, landOffset, null, land);
    }

    BuildCorpus(Path dir, DraftUniverse universe, String setCode, int seats,
                float temperature, boolean[] landSlots, float landLogSigma, float landOffset, Constructed cons)
            throws IOException {
        this(dir, universe, setCode, seats, temperature, landSlots, landLogSigma, landOffset, cons, null);
    }

    /**
     * How a factored build's land count was decided and whether the spell net was told it -- the land net's categorical
     * head or the Gaussian, and DeckBuilderNet.land_proj -- for a LIMITED build: a constructed build carries the same in
     * Constructed. The trainer rebuilds each land row's distribution and each spell state from these, so a limited
     * corpus from nets that have the head or the input must say so, or it is read back as the Gaussian.
     */
    static final class LandSpec {
        final boolean landHead;
        final int landHeadMin;
        final boolean spellReadsLand;

        LandSpec(boolean landHead, int landHeadMin, boolean spellReadsLand) {
            this.landHead = landHead;
            this.landHeadMin = landHeadMin;
            this.spellReadsLand = spellReadsLand;
        }
    }

    /**
     * A CONSTRUCTED build (NetBuilder.buildConstructed): what differs from a limited one is written into format.json,
     * never left to the flags a limited run reads -- the deck size, the cards placed before the first decision (the
     * anchor), the spell net re-queried before every spell whatever the stack's buildspellrequery says, no fixed land count,
     * how the land count was decided (the land net's categorical head, or the Gaussian over [min, max]), and whether the
     * spell net was told the land count.
     */
    static final class Constructed {
        final int deckSize;
        final int prePlaced;
        final int landMin;
        final int landMax;
        final boolean landHead;
        final int landHeadMin;
        final boolean spellReadsLand;

        Constructed(int deckSize, int prePlaced, int landMin, int landMax, boolean landHead, int landHeadMin,
                    boolean spellReadsLand) {
            this.deckSize = deckSize;
            this.prePlaced = prePlaced;
            this.landMin = landMin;
            this.landMax = landMax;
            this.landHead = landHead;
            this.landHeadMin = landHeadMin;
            this.spellReadsLand = spellReadsLand;
        }
    }

    BuildCorpus(Path dir, DraftUniverse universe, String setCode, int seats,
                float temperature, boolean[] landSlots, float landLogSigma, float landOffset, Constructed cons,
                LandSpec landIn)
            throws IOException {
        final LandSpec land = cons != null ? new LandSpec(cons.landHead, cons.landHeadMin, cons.spellReadsLand) : landIn;
        if (cons != null && landSlots == null) {
            throw new IllegalArgumentException("a constructed build is the factored builder: it needs the land slots");
        }
        super(dir, seats);

        col("pod", "<i4", 1);
        col("seat", "<i1", 1);
        col("kind", "<i1", 1);
        col("step", "<i2", 1);
        col("n_cand", "<i2", 1);
        col("chosen", "<i2", 1);        // index INTO the candidate block, not a universe slot
        col("mu", "<f4", 1);
        col("value", "<f4", 1);
        col("share", "<f4", 1);
        col("deck_nnz", "<i4", 1);
        col("cand_card", "<i2", 1);
        col("deck_card", "<i2", 1);
        col("deck_count", "<f2", 1);
        // *** THE SEAT'S COPY LIMITS, AND THEY ARE NOT RECOVERABLE WITHOUT THEM. ***
        // The limits ARE the seat's pool: limits[j] is how many copies of j it drafted, 0 for a
        // card it does not own, and the basics' free cap. The trainer must rebuild the same
        // pool_valid and cand_legal the actor used, and the legal mask alone does not carry them --
        // it only says limits[j] > counts[j], so a card never exhausted has an unknown limit.
        // Inferring them from when a card leaves the legal set works only for cards that DO get
        // exhausted, which is a minority. Stored per row so a row is self-contained.
        col("pool_card", "<i2", 1);
        col("pool_limit", "<f2", 1);
        col("pool_nnz", "<i4", 1);

        final StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"kind\": \"build\",\n");
        sb.append("  \"set\": \"").append(setCode).append("\",\n");
        sb.append("  \"n_cards\": ").append(universe.size()).append(",\n");
        sb.append("  \"n_basics\": ").append(universe.nBasics).append(",\n");
        sb.append("  \"universe_size\": ").append(universe.builderSize()).append(",\n");
        sb.append("  \"static_dim\": ").append(universe.staticDim).append(",\n");
        sb.append("  \"deck_size\": ").append(cons != null ? cons.deckSize : NetBuilder.DECK_SIZE).append(",\n");
        if (cons != null) {
            sb.append("  \"constructed\": true,\n");
            // cards in the deck before the first decision (the anchor): every row's recorded prefix holds them
            sb.append("  \"pre_placed\": ").append(cons.prePlaced).append(",\n");
        }
        if (land != null) {
            sb.append("  \"land_decode\": \"").append(land.landHead ? "categorical" : "gaussian").append("\",\n");
            sb.append("  \"land_head_min\": ").append(land.landHeadMin).append(",\n");
            sb.append("  \"spell_reads_land\": ").append(land.spellReadsLand).append(",\n");
        }
        sb.append("  \"seats\": ").append(seats).append(",\n");
        sb.append("  \"skill\": ").append(NetBuilder.SELFPLAY_SKILL).append(",\n");
        sb.append("  \"is_traditional\": ").append(NetBuilder.SELFPLAY_IS_TRADITIONAL).append(",\n");
        // *** THE TEMPERATURE mu WAS COMPUTED AT, BECAUSE THE TRAINER MUST
        // REPRODUCE IT. *** The actor queries the net ONCE at the empty prefix and
        // derives every step's distribution as softmax((target_share - counts)/T).
        // A trainer using a different T computes a different pi for the same row,
        // and pi/mu stops meaning what it says.
        if (landSlots == null) {
            sb.append("  \"decode\": \"apportion\",\n");
        } else {
            sb.append("  \"decode\": \"factored\",\n");
            // WHICH score the spell/mana steps were drawn from; the trainer must use the same one.
            sb.append("  \"score\": \"logdeficit\",\n");
            sb.append("  \"score_eps\": ").append(NetBuilder.LOG_SCORE_EPS).append(",\n");
            // The per-card target ("linear") and the SPELL step's rule ("rank": share^(1/T) over every legal card, which
            // is what each step's recorded candidate list holds; NetBuilder.spellCandidates). Fixed: the trainer reads
            // them to form the same targets and steps.
            sb.append("  \"target\": \"linear\",\n");
            sb.append("  \"spell_decode\": \"rank\",\n");
            sb.append("  \"spell_topk\": 1000000,\n");
            // WHEN the spell net was queried (NetBuilder.SPELL_REQUERY): "each" = before every spell step, with the spells
            // already placed as its deck (each spell row's own recorded counts); "empty" = once, at the empty prefix.
            sb.append("  \"spell_query\": \"").append(cons != null || NetBuilder.SPELL_REQUERY ? "each" : "empty")
                    .append("\",\n");
            // a limited deck's lands come from the limited mana solve (NetBuilder.limitedManaSolve): there are no mana rows
            sb.append("  \"lands_by\": \"limited_mana_solve\",\n");
            // the stack's buildfixedlands: the land count was FORCED, so each land row records it with mu 1. Without this field a
            // reader rescores those rows with the land net's distribution and sees a mismatch on every one of them.
            sb.append("  \"fixed_lands\": ").append(cons != null ? 0 : NetBuilder.FIXED_LANDS).append(",\n");
            sb.append("  \"land_min\": ").append(cons != null ? cons.landMin : NetBuilder.LAND_MIN).append(",\n");
            sb.append("  \"land_max\": ").append(cons != null ? cons.landMax : NetBuilder.LAND_MAX).append(",\n");
            sb.append("  \"land_log_sigma\": ").append(landLogSigma).append(",\n");
            sb.append("  \"land_offset\": ").append(landOffset).append(",\n");
            sb.append("  \"land_slots\": [");
            boolean first = true;
            for (int j = 0; j < landSlots.length; j++) {
                if (landSlots[j]) {
                    sb.append(first ? "" : ", ").append(j);
                    first = false;
                }
            }
            sb.append("],\n");
        }
        sb.append("  \"temperature\": ").append(temperature).append(",\n");
        // what the JVM ran with (its az.* properties), as the draft corpus records it
        sb.append("  \"run_conditions\": ").append(runConditionsJson()).append("\n}\n");
        Files.write(dir.resolve("format.json"), sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    /**
     * One build step.
     *
     * @param cand   universe slots that were legal, in the order the net scored them
     * @param chosen index INTO {@code cand}
     * @param counts the deck prefix BEFORE this step, over the full universe axis
     */
    synchronized void addStep(int pod, int seat, int step, int kind, int[] cand, int nCand, int chosen,
                              float mu, float value, float[] counts, float[] limits) {
        if (chosen < 0 || chosen >= nCand) {
            throw new IllegalArgumentException("chosen " + chosen + " is not a slot in a "
                    + nCand + "-candidate block");
        }
        if (!(mu > 0f)) {
            throw new IllegalArgumentException("mu must be > 0, got " + mu);
        }
        final SeatBuf s = seat(pod, seat);
        int nnz = 0;
        for (float c : counts) {
            if (c > 0f) {
                nnz++;
            }
        }
        put(s, "pod", i4(pod), 1);
        put(s, "seat", i1(seat), 1);
        put(s, "kind", i1(kind), 1);
        put(s, "step", i2(step), 1);
        put(s, "n_cand", i2(nCand), 1);
        put(s, "chosen", i2(chosen), 1);
        put(s, "mu", f4(mu), 1);
        put(s, "value", f4(value), 1);
        put(s, "share", f4(Float.NaN), 1);
        put(s, "deck_nnz", i4(nnz), 1);
        for (int i = 0; i < nCand; i++) {
            put(s, "cand_card", i2(cand[i]), 1);
        }
        for (int j = 0; j < counts.length; j++) {
            if (counts[j] > 0f) {
                put(s, "deck_card", i2(j), 1);
                put(s, "deck_count", f2(counts[j]), 1);
            }
        }
        int pnnz = 0;
        for (int j = 0; j < limits.length; j++) {
            if (limits[j] > 0f) {
                put(s, "pool_card", i2(j), 1);
                put(s, "pool_limit", f2(limits[j]), 1);
                pnnz++;
            }
        }
        put(s, "pool_nnz", i4(pnnz), 1);
        s.n++;
        stepRows++;
        candRows += nCand;
    }

    /** Write each seat's win share onto its own rows and append the pod contiguously. */
    void endPod(int pod, double[] shares) throws IOException {
        endPodRows(pod, shares, new PodCheck() {
            @Override
            public void sizes(int pod, int buffered, int scored) {
            }

            @Override
            public void empty(int pod, int seat) {
                throw new IllegalStateException("pod " + pod + " seat " + seat + " built no "
                        + "deck but was scored");
            }
        });
    }

    void report() {
        System.out.printf("build corpus: %d steps, %d candidate rows (%.1f per step)%n",
                stepRows, candRows, candRows / (double) Math.max(1, stepRows));
    }

    private java.io.Writer manaOut;

    /**
     * A constructed seat's mana-option choice (NetBuilder.chooseManaOption), appended to {@code mana_options.tsv} and
     * flushed: one line per option, {@code pod seat option name chosen mu p f0..f(N_FEAT-1) lands} -- the option's
     * features as the option net read them, its probability, whether it was the one played (mu: the chosen option's
     * probability, on every row), and its lands as {@code slot=copies;...}. The chosen option's lands are the seat's
     * mana base: tools/draft_state reads them back to complete the finished 60. Read by tools/mana_option_net.read_options.
     */
    synchronized void addManaOption(int pod, int seat, float[][] feats, double[] p, int chosen, boolean[] castable,
                                    float[][] lands,
                                    boolean[] isLand, int slots) throws IOException {
        if (manaOut == null) {
            final Path f = dir.resolve("mana_options.tsv");
            final boolean fresh = !Files.exists(f);
            manaOut = Files.newBufferedWriter(f, StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE,
                    java.nio.file.StandardOpenOption.APPEND);
            if (fresh) {
                final StringBuilder h = new StringBuilder("pod\tseat\toption\tname\tchosen\tcastable\tmu\tp");
                for (int k = 0; k < ManaOptionNet.N_FEAT; k++) {
                    h.append("\tf").append(k);
                }
                manaOut.write(h.append("\tlands\n").toString());
            }
        }
        final StringBuilder b = new StringBuilder();
        for (int o = 0; o < feats.length; o++) {
            b.append(pod).append('\t').append(seat).append('\t').append(o).append('\t').append(ManaSim.TEACHERS[o])
                    .append('\t').append(o == chosen ? 1 : 0).append('\t').append(castable[o] ? 1 : 0)
                    .append('\t').append((float) p[chosen])
                    .append('\t').append((float) p[o]);
            for (float x : feats[o]) {
                b.append('\t').append(x);
            }
            b.append('\t');
            boolean first = true;
            for (int j = 0; j < slots; j++) {
                if (isLand[j] && lands[o][j] > 0f) {
                    b.append(first ? "" : ";").append(j).append('=').append(Math.round(lands[o][j]));
                    first = false;
                }
            }
            b.append('\n');
        }
        manaOut.write(b.toString());
        manaOut.flush();
    }

    @Override
    public void close() throws IOException {
        if (manaOut != null) {
            manaOut.close();
        }
        finishColumns("steps carry a NaN reward");
    }
}
