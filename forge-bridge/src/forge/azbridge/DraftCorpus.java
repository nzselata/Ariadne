package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * The draft R-NaD corpus: one row per PICK, written as .npy columns for the Python trainer.
 *
 * <p>Same division of labour as {@link CorpusWriter} for gameplay -- Java writes columns of
 * indices, Python opens them, looks the indices up in a static table and concatenates. Python never
 * encodes a draft state. That is the whole point of the port: there is ONE encoder, it is this one,
 * and there is no second implementation to drift from it.
 *
 * <p>*** THE DRAFT STATE IS ENTIRELY DERIVABLE FROM THE PICK SEQUENCE AND THE PACKS, SO ONLY THOSE
 * ARE STORED. *** Pool counts, recency, and the seen set are all functions of what a seat took and
 * what it was offered; storing the derived tensors instead would be larger, and would let the
 * trainer's reconstruction silently disagree with the actor's. The columns here are the RAW
 * decision -- which cards were on offer, which was taken, at what probability -- plus the pod
 * outcome. Anything the net conditions on is rebuilt from those by one function, and that function
 * is checked against Java by replaying a recorded pod.
 *
 * <pre>
 *   per PICK      pod seat pick_index pack_size picks_per_pack n_cand chosen mu value share
 *   per CANDIDATE cand_card cand_syn              (universe index; the synergy with the pool the net was given,
 *                                                 NaN where it was given none -- DraftSynergy)
 *   per SEEN CARD seen_card seen_count            (nnz per pick)
 * </pre>
 *
 * <p>*** ROWS FOR ONE SEAT'S DRAFT LAND CONTIGUOUSLY AND IN PICK ORDER, WHICH TAKES WORK. ***
 * v-trace scans backwards over a trajectory and bootstraps off the successor state; a misordered
 * row makes it bootstrap off the wrong one, which is the single quantity it exists to get right.
 *
 * <p>A draft does NOT produce rows in that order. Picks interleave across seats round by round --
 * all eight seats pick from their current pack, then all eight pick again -- so recording in
 * arrival order gives eight trajectories shuffled together. Each SEAT therefore buffers on its own
 * and a pod is written seat by seat at the footer, once, under a lock. Concurrent pods interleave
 * BETWEEN trajectories and never within one.
 */
final class DraftCorpus extends PodCorpus {
    private long pickRows;
    private long candRows;

    DraftCorpus(Path dir, DraftUniverse universe, String setCode, int seats, int gamesPerPairing)
            throws IOException {
        super(dir, seats);

        // --- per PICK ---
        col("pod", "<i4", 1);
        col("seat", "<i1", 1);
        col("pick_index", "<i2", 1);
        col("pack_size", "<i2", 1);          // cards left in THIS pack: how constrained the pick is
        col("picks_per_pack", "<i2", 1);     // per-SET, and a hard-coded 15 is wrong on most sets
        col("n_cand", "<i2", 1);
        col("chosen", "<i2", 1);             // index INTO this pick's candidate block, not a card
        col("mu", "<f4", 1);                 // behaviour probability: v-trace divides by this
        col("value", "<f4", 1);
        col("share", "<f4", 1);              // the seat's pod win share, filled at the pod footer
        col("seen_nnz", "<i4", 1);

        // --- per CANDIDATE ---
        col("cand_card", "<i2", 1);          // universe index; THE ACTION SPACE
        col("cand_syn", "<f4", 1);           // the synergy input the net read, NaN when it read none
        col("cand_cast", "<f4", 1);          // the curve inputs the net read (DraftCastability: castability, then
        col("cand_gap", "<f4", 1);           // empty turns), NaN when it read none
        col("cand_play", "<f4", 1);          // the play input the net read (DraftPlayRate), NaN when it read none
        col("cand_late_ata", "<f4", 1);      // the lateness input the net read (DraftLateness: pick within the pack
        col("cand_late_alsa", "<f4", 1);     // minus ATA, minus ALSA, scaled), NaN when it read none

        // --- per SEEN CARD (cards passed, sparse) ---
        col("seen_card", "<i2", 1);
        col("seen_count", "<f2", 1);
        col("seen_late_ata", "<f4", 1);      // the seen-timing input the net read for this passed card (DraftLateness:
        col("seen_late_alsa", "<f4", 1);     // latest pick seen minus ATA, minus ALSA, scaled), NaN when it read none

        writeFormat(universe, setCode, seats, gamesPerPairing);
    }

    /**
     * What the trainer needs to rebuild a state, and what it must NOT guess.
     *
     * <p>The conditioning inputs held fixed for self-play are written down here rather than left
     * implicit, because a trainer that serves a different skill/rank/event than the actor used is
     * serving a different function -- the top bug class in this repo, and one that shows up only as
     * a bad number.
     */
    private void writeFormat(DraftUniverse u, String setCode, int seats, int gpp)
            throws IOException {
        final StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"kind\": \"draft\",\n");
        sb.append("  \"set\": \"").append(setCode).append("\",\n");
        sb.append("  \"universe_size\": ").append(u.size()).append(",\n");
        sb.append("  \"static_dim\": ").append(u.staticDim).append(",\n");
        sb.append("  \"seats\": ").append(seats).append(",\n");
        sb.append("  \"games_per_pairing\": ").append(gpp).append(",\n");
        sb.append("  \"skill\": ").append(NetDrafter.SELFPLAY_SKILL).append(",\n");
        sb.append("  \"rank\": ").append(NetDrafter.SELFPLAY_RANK).append(",\n");
        sb.append("  \"is_traditional\": ").append(NetDrafter.SELFPLAY_IS_TRADITIONAL).append(",\n");
        sb.append("  \"run_conditions\": ").append(runConditionsJson()).append("\n}\n");
        Files.write(dir.resolve("format.json"), sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    /**
     * One pick.
     *
     * @param candCards  universe index of each candidate, in the order the net scored them
     * @param chosen     index INTO {@code candCards}, not a universe index -- the corpus's action
     *                   is a position in the candidate block, because that is what the policy's
     *                   softmax ranges over
     * @param seenCard   universe indices of cards seen and passed, with {@code seenCount} beside
     */
    synchronized void addPick(int pod, int seat, int pickIndex, int packSize, int picksPerPack,
                 int[] candCards, int nCand, int chosen, float mu, float value,
                 int[] seenCard, float[] seenCount, int seenNnz, float[] candSyn, float[] candCast,
                 float[] candPlay, float[] candLate, float[] seenTiming) {
        if (chosen < 0 || chosen >= nCand) {
            throw new IllegalArgumentException("chosen " + chosen + " is not a slot in a "
                    + nCand + "-candidate block");
        }
        if (!(mu > 0f)) {
            // v-trace's importance ratio is pi/mu. A zero here is not a small number, it is a
            // division by zero that silently becomes inf or NaN several transforms later.
            throw new IllegalArgumentException("mu must be > 0, got " + mu);
        }
        final SeatBuf s = seat(pod, seat);
        put(s, "pod", i4(pod), 1);
        put(s, "seat", i1(seat), 1);
        put(s, "pick_index", i2(pickIndex), 1);
        put(s, "pack_size", i2(packSize), 1);
        put(s, "picks_per_pack", i2(picksPerPack), 1);
        put(s, "n_cand", i2(nCand), 1);
        put(s, "chosen", i2(chosen), 1);
        put(s, "mu", f4(mu), 1);
        put(s, "value", f4(value), 1);
        put(s, "share", f4(Float.NaN), 1);      // rewritten at the footer; NaN so a miss is loud
        put(s, "seen_nnz", i4(seenNnz), 1);
        for (int i = 0; i < nCand; i++) {
            put(s, "cand_card", i2(candCards[i]), 1);
            put(s, "cand_syn", f4(candSyn == null ? Float.NaN : candSyn[i]), 1);
            put(s, "cand_cast", f4(candCast == null ? Float.NaN : candCast[2 * i]), 1);
            put(s, "cand_gap", f4(candCast == null ? Float.NaN : candCast[2 * i + 1]), 1);
            put(s, "cand_play", f4(candPlay == null ? Float.NaN : candPlay[i]), 1);
            put(s, "cand_late_ata", f4(candLate == null ? Float.NaN : candLate[2 * i]), 1);
            put(s, "cand_late_alsa", f4(candLate == null ? Float.NaN : candLate[2 * i + 1]), 1);
        }
        for (int i = 0; i < seenNnz; i++) {
            put(s, "seen_card", i2(seenCard[i]), 1);
            put(s, "seen_count", f2(seenCount[i]), 1);
            put(s, "seen_late_ata", f4(seenTiming == null ? Float.NaN : seenTiming[2 * i]), 1);
            put(s, "seen_late_alsa", f4(seenTiming == null ? Float.NaN : seenTiming[2 * i + 1]), 1);
        }
        s.n++;
        pickRows++;
        candRows += nCand;
    }

    /**
     * Close a pod: write each seat's win share onto its own rows and append the pod contiguously.
     *
     * <p>*** THE SHARE IS PATCHED IN, NOT APPENDED AS A SECOND COLUMN. ***
     * It is the only quantity that is not known when the pick is made, and it is per-SEAT while the
     * rows are per-pick. Writing it back into the reserved slots keeps one row per pick with every
     * field on it, so a loader cannot join the two halves wrongly -- and the NaN placeholder means
     * a seat whose span was never closed shows up as NaN in training rather than as a zero reward.
     */
    void endPod(int pod, double[] shares) throws IOException {
        endPodRows(pod, shares, new PodCheck() {
            @Override
            public void sizes(int pod, int buffered, int scored) {
                if (buffered != scored) {
                    throw new IllegalStateException("pod " + pod + " buffered " + buffered
                            + " seat trajectories but the round robin scored " + scored + " seats");
                }
            }

            @Override
            public void empty(int pod, int seat) {
                throw new IllegalStateException("pod " + pod + " seat " + seat + " recorded no "
                        + "picks. A seat with an outcome and no decisions is a recorder bug, "
                        + "not an empty draft.");
            }
        });
    }

    void report() {
        System.out.printf("draft corpus: %d picks, %d candidate rows (%.1f per pick)%n",
                pickRows, candRows, candRows / (double) Math.max(1, pickRows));
    }

    @Override
    public void close() throws IOException {
        finishColumns("picks carry a NaN reward. Rows without an outcome are not a partial corpus, "
                + "they are rows v-trace cannot use.");
    }
}
