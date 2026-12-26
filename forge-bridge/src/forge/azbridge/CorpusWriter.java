package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The training corpus, written during generation, one pass, no stitch.
 *
 * <p>Following the sibling Root project's
 * {@code RootPackDirect}. Each column is a {@link NpyColumn} with a reserved header; a game's rows
 * are buffered in memory and appended to EVERY column together under one lock at the game boundary.
 *
 * <h2>WHY ONE LOCK AND WHY PER GAME</h2>
 * The columns must stay ROW-ALIGNED: row i of {@code scalars} is the same decision as row i of
 * {@code seat}. If two generation threads appended to different columns independently the columns
 * would interleave differently and desynchronise -- silently, since every file would still be a
 * valid array. So a thread flushes ALL of its columns inside one critical section, and it flushes
 * at the GAME boundary, where the footer columns (result, winner_rel) have just been filled in for
 * every row of that game. The lock is held only for the memcpy.
 *
 * <p>Flushing per game also gives v-trace what it needs for free: a game's rows land CONTIGUOUSLY
 * and in order, which is the invariant the backward scan depends on and which the old replay path
 * did not guarantee.
 *
 * <h2>SPARSE FEATURE BLOCKS, MEASURED RATHER THAN ASSUMED</h2>
 * Every wide float block is stored as (index, value) pairs plus a per-row count. Sparse rather than
 * bit-packed because bit-packing needs each column CLASSIFIED as boolean, and a classification
 * drawn from a sample is exactly what this project has been bitten by -- the sibling project
 * records most of its board columns as "looking constant over a large sample and not constant in
 * the game". Sparse needs no classification: it is exact for whatever arrives.
 *
 * <p>{@link #report} prints the achieved bytes per row per column, so the sparsity is a MEASUREMENT
 * at the end of every run rather than a number someone remembered from a different layout.
 */
final class CorpusWriter implements AutoCloseable {

    private final Path dir;
    private final CardTable cards;
    private final Map<String, NpyColumn> cols = new LinkedHashMap<>();
    private final Object flushLock = new Object();
    /**
     * Games between checkpoints (headers + card table + rows.json). A checkpoint is also what a resumed batch
     * restarts from, so up to this many finished games are played again after a kill -- cheap next to a batch.
     */
    private static final int SIDECAR_EVERY = 16;
    private int sinceSidecar;
    /** Card-table size at the last write: the table only grows, so an unchanged size means nothing to rewrite. */
    private int cardsWritten = -1;

    /** The per-column row counts, so an unclosed corpus can have its .npy headers repaired. */
    private void writeRowSidecar() {
        // *** THE CARD TABLE TOO. *** Card columns hold LOCAL indices, and card_table.txt is the only map
        // back to real cards -- written only in close(), so a killed batch's card columns were
        // undecodable numbers. It only grows, and a card is registered before any row using it is
        // flushed, so a snapshot taken here (under CardTable's own lock) covers every card in the rows
        // this checkpoint counts. Written BEFORE rows.json for the same reason.
        try {
            final int n = cards.size();
            if (n != cardsWritten) {
                final Path tmp = dir.resolve("card_table.txt.tmp");
                cards.write(tmp);
                moveAtomic(tmp, dir.resolve("card_table.txt"));
                cardsWritten = n;
            }
        } catch (IOException ignored) {
            Failures.fail("CorpusWriter.cardTable", ignored);
            // A recovery aid must never take the run down with it; close() writes it regardless.
        }
        final StringBuilder sb = new StringBuilder("{\n");
        boolean first = true;
        for (Map.Entry<String, NpyColumn> e : cols.entrySet()) {
            sb.append(first ? "  \"" : ",\n  \"").append(e.getKey()).append("\": ").append(e.getValue().rows());
            first = false;
        }
        sb.append("\n}\n");
        try {
            writeAtomic(dir.resolve("rows.json"), sb.toString().getBytes(StandardCharsets.UTF_8));
        } catch (IOException ignored) {
            Failures.fail("CorpusWriter.rowsJson", ignored);
            // A diagnostic aid must never take the run down with it.
        }
    }

    /** Write via a temp file and rename, so a kill mid-write never leaves a torn file behind. */
    private static void writeAtomic(Path target, byte[] bytes) throws IOException {
        final Path tmp = target.resolveSibling(target.getFileName() + ".tmp");
        Files.write(tmp, bytes);
        moveAtomic(tmp, target);
    }

    private static void moveAtomic(Path tmp, Path target) throws IOException {
        try {
            Files.move(tmp, target, java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            // expected: Windows refuses an atomic replace while a reader holds the target open; the plain replace
            // writes the same file
            Failures.expected("CorpusWriter.moveAtomic.plainReplace", e);
            // Windows refuses a replace while a reader holds the target open; fall back to a plain
            // replace rather than lose the checkpoint.
            Files.move(tmp, target, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
    }

    // ---- buffers for the game in progress ----
    private final List<byte[]> pending = new ArrayList<>();
    /**
     * *** KEYED BY GAME, NOT BY THREAD. ***
     *
     * <p>These hold one game's rows until its winner is known. Thread-local is the obvious shape
     * and it is wrong here, because the three calls run on three DIFFERENT threads:
     * {@code beginGame} on the worker, {@code addDecision} on the {@code forge-game-selfplay}
     * thread the session creates, {@code endGame} back on the worker. A thread-local buffer
     * accumulates on the game thread and is then flushed from the worker's empty one: games
     * complete cleanly and write an EMPTY corpus.
     *
     * <p>Keyed by game id there is no thread coupling at all. Different games are different
     * entries, and within a game only that game's thread touches its entry, so the map must be
     * concurrent but the buffers themselves need no locking. The column append still happens once
     * per GAME under {@code flushLock}, so a game's rows land contiguously -- which is what
     * v-trace needs.
     */
    private static final class GameBuf {
        final Map<String, java.io.ByteArrayOutputStream> buf = new LinkedHashMap<>();
        final Map<String, Integer> rows = new LinkedHashMap<>();
    }

    private final Map<Integer, GameBuf> live = new java.util.concurrent.ConcurrentHashMap<>();

    private GameBuf bufFor(int gameId) {
        return live.computeIfAbsent(gameId, k -> {
            final GameBuf g = new GameBuf();
            for (final String name : cols.keySet()) {
                g.buf.put(name, new java.io.ByteArrayOutputStream());
                g.rows.put(name, 0);
            }
            return g;
        });
    }

    // Atomic: concurrent game threads must not be handed the same id, and these counters are
    // incremented from every one of them.
    private final java.util.concurrent.atomic.AtomicInteger gameCounter =
            new java.util.concurrent.atomic.AtomicInteger();
    private final java.util.concurrent.atomic.AtomicLong decisionRows =
            new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong candidateRows =
            new java.util.concurrent.atomic.AtomicLong();

    CorpusWriter(Path dir, CardTable cards) throws IOException {
        this(dir, cards, false);
    }

    /** Resume state: the row count of every column at the checkpoint resumed from, or null for a fresh corpus. */
    private final Map<String, Long> resumeRows;
    /** Game ids whose rows the resumed checkpoint holds (empty for a fresh corpus). */
    private final java.util.Set<Integer> resumedGames = new java.util.HashSet<>();

    /**
     * @param resume continue the corpus in {@code dir} from its last checkpoint (rows.json) instead of starting it
     *               empty: every column is cut back to that checkpoint, the card table reloaded, and game ids continue
     *               after the largest one kept. With no checkpoint on disk it starts empty, exactly as without.
     */
    CorpusWriter(Path dir, CardTable cards, boolean resume) throws IOException {
        this.dir = dir;
        this.cards = cards;
        Files.createDirectories(dir);
        final Path rj = dir.resolve("rows.json");
        if (resume && Files.exists(rj)) {
            final Map<String, Long> m = new LinkedHashMap<>();
            final java.util.regex.Matcher mm = java.util.regex.Pattern.compile("\"(\\w+)\": (\\d+)")
                    .matcher(Files.readString(rj, StandardCharsets.UTF_8));
            while (mm.find()) {
                m.put(mm.group(1), Long.parseLong(mm.group(2)));
            }
            cards.restore(dir.resolve("card_table.txt"));
            cardsWritten = cards.size();
            resumeRows = m;
        } else {
            // A fresh corpus in a reused directory drops the earlier corpus's checkpoint: a resume before this one's
            // first checkpoint would otherwise cut the new columns "back" to the old row counts.
            Files.deleteIfExists(rj);
            resumeRows = null;
        }
        // *** THE HEADER GOES FIRST (CLAUDE.md: "A partial file must be readable. Header first"). ***
        // format.json used to be written only in close(), so a batch that was killed, timed out or
        // crashed left every row on disk -- column headers checkpointed, rows.json current -- and still
        // could not be opened: RnadCorpus refuses a directory without it. Nothing in it depends on the
        // games (layout hash, card matrix, dimensions, run conditions), so it is written before game 1.
        writeAtomic(dir.resolve("format.json"),
                CorpusFormat.formatJson().getBytes(StandardCharsets.UTF_8));

        // --- per DECISION ---
        col("scalars_idx", "<i2", 1);
        col("scalars_val", "<f2", 1);
        col("scalars_nnz", "<i4", 1);
        col("zone_slot", "<i2", 1);          // occupied slots only
        col("zone_card", "<i2", 1);          // LOCAL card index, see CardTable
        col("zone_nnz", "<i4", 1);
        col("zone_feat_idx", "<i2", 1);
        col("zone_feat_val", "<f2", 1);
        col("zone_feat_nnz", "<i4", 1);
        col("zone_w_idx", "<i2", 1);         // zone slot weights as h = w - 1, sparse: a collapsed zone's shared slots
        col("zone_w_val", "<f2", 1);         // (ZoneEncode's zone collapse); a slot of one card stores nothing
        col("zone_w_nnz", "<i4", 1);
        col("lib_card", "<i2", 1);           // dense: the library zones are mostly OCCUPIED
        col("lib_w_idx", "<i2", 1);          // library slot weights as h = w - 1, sparse (unweighted: nothing)
        col("lib_w_val", "<f2", 1);
        col("lib_w_nnz", "<i4", 1);
        col("lib_tail_idx", "<i2", 1);       // the opponent library's tail slot: LOCAL card indices...
        col("lib_tail_p", "<f2", 1);         // ...and their probabilities within the tail (fp16-exact)
        col("lib_tail_nnz", "<i4", 1);
        if (ZoneEncode.HAND_ZONE) {
            col("hand_tail_idx", "<i2", 1);  // the opponent HAND zone's tail (-Daz.handzone), as lib_tail_*
            col("hand_tail_p", "<f2", 1);
            col("hand_tail_nnz", "<i4", 1);
            // the opponent's cards the deciding seat KNOWS are in their hand (KnownHand): LOCAL card indices, one per
            // copy. An input of the hand zone; tools/known_hand.py backfills the same column for older corpora.
            col("known_hand", "<i2", 1);
            col("known_hand_nnz", "<i4", 1);
        }
        col("edge", "<i2", 5);
        col("edge_nnz", "<i4", 1);
        col("n_cand", "<i4", 1);
        col("chosen", "<i4", 1);
        col("mu", "<f4", 1);
        col("seat", "<i1", 1);
        col("game", "<i4", 1);
        col("decision_index", "<i4", 1);
        col("turn", "<i4", 1);
        col("decision_type", "<i1", 1);
        col("value", "<f4", 1);
        // 1 where a RULE made the pick (combat solver, a committed plan, lethal, a bound hold...): the policy did not
        // sample it, so its mu is the policy's probability of someone else's choice and its row is environment, not a
        // policy action (train_rnad gives it ratio 1 and no policy credit)
        col("by_rule", "<i1", 1);
        col("result", "<i1", 1);             // filled at the game footer
        col("winner_rel", "<i1", 1);
        col("terminal_reason", "<i1", 1);
        // The OPPONENT'S TRUE HAND at this decision (LOCAL card indices), a label for a belief over hidden cards.
        // Never an input: the deciding seat's encoding shows only the estimate. Empty where the caller did not set it.
        col("opp_hand", "<i2", 1);
        col("opp_hand_nnz", "<i4", 1);

        // --- per CANDIDATE ---
        col("cand_primary", "<i2", 1);
        col("cand_secondary", "<i2", 1);
        col("cand_flags", "<i1", 1);         // bit 0 owned, bit 1 is_player, bit 2 masked (a vetoed option, NetAgent.resampleMasked)
        col("cand_tslot", "<i2", 1);         // the target's flat zone slot (zone * MAX_CARDS + slot), -1 for none
        col("cand_feat_idx", "<i2", 1);
        col("cand_feat_val", "<f2", 1);
        col("cand_feat_nnz", "<i4", 1);
        col("cand_pfeat_idx", "<i2", 1);
        col("cand_pfeat_val", "<f2", 1);
        col("cand_pfeat_nnz", "<i4", 1);
        col("cand_sfeat_idx", "<i2", 1);
        col("cand_sfeat_val", "<f2", 1);
        col("cand_sfeat_nnz", "<i4", 1);
        if (resumeRows != null) {
            verifyResumed();
            System.out.printf("CORPUS RESUMED at its last checkpoint: %,d games, %,d decisions, %,d candidates (%s)%n",
                    resumedGames.size(), decisionRows.get(), candidateRows.get(), dir);
        }
    }

    private void col(String name, String dtype, int width) throws IOException {
        long r = -1;
        if (resumeRows != null) {
            final Long n = resumeRows.get(name);
            if (n == null) {
                throw new IOException(dir.resolve("rows.json") + " has no count for column " + name
                        + ": not a checkpoint of this corpus layout");
            }
            r = n;
        }
        cols.put(name, new NpyColumn(dir.resolve(name + ".npy"), dtype, width, r));
    }

    /**
     * After a resume: the checkpoint must be ONE consistent state -- per-decision columns the same length, every
     * sparse block's counts summing to its index/value rows, candidates summing to n_cand -- or the resume refuses
     * rather than append to a corpus whose rows no longer line up. Then the kept game ids and the counters.
     */
    private void verifyResumed() throws IOException {
        final long nd = cols.get("game").rows();
        for (String c : new String[]{"scalars_nnz", "zone_nnz", "zone_feat_nnz", "edge_nnz", "n_cand", "chosen", "mu",
                "seat", "decision_index", "turn", "decision_type", "value", "by_rule", "result",
                "winner_rel", "terminal_reason", "opp_hand_nnz"}) {
            if (cols.get(c).rows() != nd) {
                throw new IOException("resume: " + c + " has " + cols.get(c).rows() + " rows, game has " + nd);
            }
        }
        final long nc = cols.get("cand_primary").rows();
        for (String c : new String[]{"cand_secondary", "cand_flags", "cand_tslot", "cand_feat_nnz", "cand_pfeat_nnz",
                "cand_sfeat_nnz"}) {
            if (cols.get(c).rows() != nc) {
                throw new IOException("resume: " + c + " has " + cols.get(c).rows() + " rows, cand_primary has " + nc);
            }
        }
        checkSum("n_cand", nd, "cand_primary");
        checkSum("zone_nnz", nd, "zone_slot");
        checkSum("zone_nnz", nd, "zone_card");
        checkSum("edge_nnz", nd, "edge");
        checkSum("opp_hand_nnz", nd, "opp_hand");
        if (ZoneEncode.HAND_ZONE) {
            if (cols.get("known_hand_nnz").rows() != nd) {
                throw new IOException("resume: known_hand_nnz has " + cols.get("known_hand_nnz").rows() + " rows, game has "
                        + nd);
            }
            checkSum("known_hand_nnz", nd, "known_hand");
        }
        for (String sp : new String[]{"scalars", "zone_feat"}) {
            checkSum(sp + "_nnz", nd, sp + "_idx");
            checkSum(sp + "_nnz", nd, sp + "_val");
        }
        for (String sp : new String[]{"cand_feat", "cand_pfeat", "cand_sfeat"}) {
            checkSum(sp + "_nnz", nc, sp + "_idx");
            checkSum(sp + "_nnz", nc, sp + "_val");
        }
        int max = -1;
        for (int g : cols.get("game").readI4(nd)) {
            resumedGames.add(g);
            max = Math.max(max, g);
        }
        gameCounter.set(max + 1);
        decisionRows.set(nd);
        candidateRows.set(nc);
    }

    private void checkSum(String counts, long n, String rowsCol) throws IOException {
        long sum = 0;
        for (int v : cols.get(counts).readI4(n)) {
            sum += v;
        }
        if (sum != cols.get(rowsCol).rows()) {
            throw new IOException("resume: " + counts + " sums to " + sum + " but " + rowsCol + " has "
                    + cols.get(rowsCol).rows() + " rows -- the checkpoint is not one consistent state");
        }
    }

    /** Game ids already in the corpus when it was resumed. */
    java.util.Set<Integer> resumedGames() {
        return java.util.Collections.unmodifiableSet(resumedGames);
    }

    private void put(int gameId, String name, byte[] data, int rows) {
        final GameBuf g = bufFor(gameId);
        g.buf.get(name).writeBytes(data);
        g.rows.merge(name, rows, Integer::sum);
    }

    private static byte[] i1(int v) {
        return new byte[]{(byte) v};
    }

    private static byte[] i2(int v) {
        return ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort((short) v).array();
    }

    private static byte[] i4(int v) {
        return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array();
    }

    private static byte[] f4(float v) {
        return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(v).array();
    }

    /** fp16, the same bits the dense form would have stored. */
    private static byte[] f2(float v) {
        return i2(floatToHalf(v));
    }

    /**
     * IEEE-754 binary16, with round-to-nearest-even.
     *
     * <p>Written out rather than delegating because Java 17 has no float->half in the standard
     * library ({@code Float.floatToFloat16} arrives in 20). Sub-normals and overflow are handled
     * explicitly: a feature that silently became Infinity because it exceeded 65504 would be a
     * plausible number in the corpus and a NaN after the first multiply.
     */
    /** v through the corpus's fp16 storage and back: what a reader of the corpus will see. */
    static float halfRound(float v) {
        final int h = floatToHalf(v) & 0xffff;
        final int sign = (h & 0x8000) << 16;
        final int exp = (h >>> 10) & 0x1f;
        final int man = h & 0x3ff;
        if (exp == 0) {
            final float f = man * 0x1p-24f;                // sub-normal (or zero)
            return sign != 0 ? -f : f;
        }
        if (exp == 0x1f) {
            return Float.intBitsToFloat(sign | 0x7f800000 | (man << 13));
        }
        return Float.intBitsToFloat(sign | ((exp - 15 + 127) << 23) | (man << 13));
    }

    static short floatToHalf(float v) {
        final int bits = Float.floatToIntBits(v);
        final int sign = (bits >>> 16) & 0x8000;
        int val = (bits & 0x7fffffff) + 0x1000;          // round
        if (val >= 0x47800000) {                          // overflow -> Inf (or keep NaN)
            if ((bits & 0x7fffffff) >= 0x7f800000) {
                return (short) (sign | 0x7c00 | ((bits & 0x007fffff) != 0 ? 0x200 : 0));
            }
            return (short) (sign | 0x7bff);               // CLAMP, not Inf: see the note above
        }
        if (val >= 0x38800000) {                          // normal
            return (short) (sign | ((val - 0x38000000) >>> 13));
        }
        if (val < 0x33000000) {                           // too small -> signed zero
            return (short) sign;
        }
        val = (bits & 0x7fffffff) >>> 23;
        return (short) (sign | ((((bits & 0x7fffff) | 0x800000) + (0x800000 >>> (val - 102)))
                >>> (126 - val)));
    }

    /** Append a sparse float block: non-zeros as (index, value) plus the count. */
    private void sparse(int gameId, String prefix, float[] v) {
        final java.io.ByteArrayOutputStream idx = new java.io.ByteArrayOutputStream();
        final java.io.ByteArrayOutputStream val = new java.io.ByteArrayOutputStream();
        int nnz = 0;
        for (int i = 0; i < v.length; i++) {
            if (v[i] != 0f) {
                idx.writeBytes(i2(i));
                val.writeBytes(f2(v[i]));
                nnz++;
            }
        }
        put(gameId, prefix + "_idx", idx.toByteArray(), nnz);
        put(gameId, prefix + "_val", val.toByteArray(), nnz);
        put(gameId, prefix + "_nnz", i4(nnz), 1);
    }

    int beginGame() {
        return gameCounter.getAndIncrement();
    }

    /** The opponent's true hand for the NEXT addDecision on this thread (LOCAL card indices); see "opp_hand". */
    static final ThreadLocal<int[]> TRUE_OPP_HAND = new ThreadLocal<>();
    /** The opponent's cards the deciding seat knows are in their hand, for the NEXT addDecision (LOCAL indices). */
    static final ThreadLocal<int[]> KNOWN_OPP_HAND = new ThreadLocal<>();
    /** Set before addDecision: whether a rule, not the policy, made this row's pick (column by_rule). */
    static final ThreadLocal<Boolean> BY_RULE = new ThreadLocal<>();

    /**
     * Record one decision and its candidates.
     *
     * <p>Buffered, not written: the footer columns cannot be filled until the game ends, and a row
     * whose result is unknown must never reach the file where a reader could pick it up.
     *
     * @param zoneH    per zone slot, h = w - 1 of its weight (ZoneEncode.zoneWeights), or null: one card per slot.
     * @param libH     per library slot, h = w - 1 of its weight (ZoneEncode.libWeights), or null: unweighted.
     * @param tailIdx  the opponent library's tail slot as LOCAL card indices (ZoneEncode.libTail), or null: no tail.
     * @param tailP    their probabilities within the tail, fp16-exact.
     * @param handTailIdx the opponent hand zone's tail (-Daz.handzone) as LOCAL card indices, or null; and
     * @param handTailP   its probabilities.
     */
    void addDecision(int gameId, int seat, int decisionIndex, int turn, String decisionType, float value,
                     int chosen, float mu, float[] scalars, int[] zoneIdx, float[] zoneFeat, float[] zoneH,
                     int[] libIdx, float[] libH, int[] tailIdx, float[] tailP, int[] handTailIdx, float[] handTailP,
                     int[] edges, int nEdges,
                     List<CandidateRow> candidates) {
        sparse(gameId, "scalars", scalars);

        final java.io.ByteArrayOutputStream zs = new java.io.ByteArrayOutputStream();
        final java.io.ByteArrayOutputStream zc = new java.io.ByteArrayOutputStream();
        int occupied = 0;
        for (int slot = 0; slot < zoneIdx.length; slot++) {
            if (zoneIdx[slot] != CardTable.LOCAL_PAD) {
                zs.writeBytes(i2(slot));
                zc.writeBytes(i2(zoneIdx[slot]));
                occupied++;
            }
        }
        put(gameId, "zone_slot", zs.toByteArray(), occupied);
        put(gameId, "zone_card", zc.toByteArray(), occupied);
        put(gameId, "zone_nnz", i4(occupied), 1);
        sparse(gameId, "zone_feat", zoneFeat);
        // zone slot weights as h = w - 1 (whole counts: fp16-exact), so training pools as play pooled
        sparse(gameId, "zone_w", zoneH == null ? new float[zoneIdx.length] : zoneH);

        final java.io.ByteArrayOutputStream lb = new java.io.ByteArrayOutputStream();
        for (int v : libIdx) {
            lb.writeBytes(i2(v));
        }
        put(gameId, "lib_card", lb.toByteArray(), libIdx.length);
        // Library slot weights as h = w - 1 (sparse: an unweighted slot stores nothing), fp16-exact by construction
        // (ZoneEncode.fillWeighted), so training pools with exactly the weights play pooled with.
        sparse(gameId, "lib_w", libH == null ? new float[libIdx.length] : libH);
        final java.io.ByteArrayOutputStream ti = new java.io.ByteArrayOutputStream();
        final java.io.ByteArrayOutputStream tp = new java.io.ByteArrayOutputStream();
        final int nt = tailIdx == null ? 0 : tailIdx.length;
        for (int i = 0; i < nt; i++) {
            ti.writeBytes(i2(tailIdx[i]));
            tp.writeBytes(f2(tailP[i]));
        }
        put(gameId, "lib_tail_idx", ti.toByteArray(), nt);
        put(gameId, "lib_tail_p", tp.toByteArray(), nt);
        put(gameId, "lib_tail_nnz", i4(nt), 1);
        if (ZoneEncode.HAND_ZONE) {
            final java.io.ByteArrayOutputStream hi = new java.io.ByteArrayOutputStream();
            final java.io.ByteArrayOutputStream hp = new java.io.ByteArrayOutputStream();
            final int nh = handTailIdx == null ? 0 : handTailIdx.length;
            for (int i = 0; i < nh; i++) {
                hi.writeBytes(i2(handTailIdx[i]));
                hp.writeBytes(f2(handTailP[i]));
            }
            put(gameId, "hand_tail_idx", hi.toByteArray(), nh);
            put(gameId, "hand_tail_p", hp.toByteArray(), nh);
            put(gameId, "hand_tail_nnz", i4(nh), 1);
        } else if (handTailIdx != null) {
            throw new IllegalStateException("a hand-zone tail without -Daz.handzone");
        }

        final java.io.ByteArrayOutputStream eb = new java.io.ByteArrayOutputStream();
        for (int e = 0; e < nEdges; e++) {
            for (int c = 0; c < ZoneEncode.CARD_EDGE_COLS; c++) {
                eb.writeBytes(i2(edges[e * ZoneEncode.CARD_EDGE_COLS + c]));
            }
        }
        put(gameId, "edge", eb.toByteArray(), nEdges);
        put(gameId, "edge_nnz", i4(nEdges), 1);

        put(gameId, "n_cand", i4(candidates.size()), 1);
        put(gameId, "chosen", i4(chosen), 1);
        put(gameId, "mu", f4(mu), 1);
        put(gameId, "seat", i1(seat), 1);
        put(gameId, "game", i4(gameId), 1);
        put(gameId, "decision_index", i4(decisionIndex), 1);
        put(gameId, "turn", i4(turn), 1);
        put(gameId, "decision_type", i1(decisionTypeId(decisionType)), 1);
        put(gameId, "value", f4(value), 1);
        final Boolean byRule = BY_RULE.get();
        BY_RULE.remove();
        put(gameId, "by_rule", i1(byRule != null && byRule ? 1 : 0), 1);
        // Footer columns: placeholders, overwritten wholesale in endGame.
        put(gameId, "result", i1(0), 1);
        put(gameId, "winner_rel", i1(0), 1);
        put(gameId, "terminal_reason", i1(0), 1);
        // One-shot: taken and cleared here, so a row whose caller set nothing records an empty hand rather than the
        // previous decision's on this thread.
        final int[] oh = TRUE_OPP_HAND.get();
        TRUE_OPP_HAND.remove();
        final java.io.ByteArrayOutputStream hb = new java.io.ByteArrayOutputStream();
        final int nh = oh == null ? 0 : oh.length;
        for (int i = 0; i < nh; i++) {
            hb.writeBytes(i2(oh[i]));
        }
        put(gameId, "opp_hand", hb.toByteArray(), nh);
        put(gameId, "opp_hand_nnz", i4(nh), 1);
        final int[] kh = KNOWN_OPP_HAND.get();
        KNOWN_OPP_HAND.remove();
        if (ZoneEncode.HAND_ZONE) {
            final java.io.ByteArrayOutputStream kb = new java.io.ByteArrayOutputStream();
            final int nk = kh == null ? 0 : kh.length;
            for (int i = 0; i < nk; i++) {
                kb.writeBytes(i2(kh[i]));
            }
            put(gameId, "known_hand", kb.toByteArray(), nk);
            put(gameId, "known_hand_nnz", i4(nk), 1);
        }
        decisionRows.incrementAndGet();

        for (CandidateRow c : candidates) {
            put(gameId, "cand_primary", i2(c.primary), 1);
            put(gameId, "cand_secondary", i2(c.secondary), 1);
            put(gameId, "cand_flags", i1((c.owned ? 1 : 0) | (c.isPlayer ? 2 : 0) | (c.vetoed ? 4 : 0)), 1);
            put(gameId, "cand_tslot", i2(c.tslot), 1);
            sparse(gameId, "cand_feat", c.action);
            sparse(gameId, "cand_pfeat", c.primaryFeat);
            sparse(gameId, "cand_sfeat", c.secondaryFeat);
            candidateRows.incrementAndGet();
        }
    }

    private static int decisionTypeId(String t) {
        for (int i = 0; i < EncoderLayout.DECISION_TYPES.length; i++) {
            if (EncoderLayout.DECISION_TYPES[i].equals(t)) {
                return i;
            }
        }
        return 0;                                        // "unknown"
    }

    /** One candidate's encoded form. */
    static final class CandidateRow {
        int primary;
        int secondary;
        boolean owned;
        boolean isPlayer;
        /** Masked at this decision: the veto found it changes nothing, and the pick was drawn without it (resampleMasked). */
        boolean vetoed;
        /** The target's flat zone slot, zone * MAX_CARDS + slot, as the net's per-card grid indexes it; -1 when the
         *  target is a player or occupies no slot. What PolicyValueNet.target_slot_vectors gathers. */
        int tslot = -1;
        float[] action;
        float[] primaryFeat;
        float[] secondaryFeat;
    }

    /**
     * Close out a game: stamp the footer onto every row of it, then append all columns together.
     *
     * @param rowsThisGame how many decision rows this game contributed
     * @param winnerSeat   the winning seat, or -1 for a draw
     * @param seats        the seat of each decision row, in order
     */
    /** Games thrown away for having no outcome, and the rows that went with them. */
    final java.util.concurrent.atomic.AtomicInteger droppedGames =
            new java.util.concurrent.atomic.AtomicInteger();
    final java.util.concurrent.atomic.AtomicLong droppedRows =
            new java.util.concurrent.atomic.AtomicLong();

    /** terminal_reason of a rollout replay RETIRED at its label horizon (SelfPlay rolltrunc): its rows are kept -- the
     *  graded label reads them -- but it has no outcome, so result is 0 there and means UNKNOWN, never a draw.
     *  Every reader of result must exclude these rows (RnadCorpus turns them into NaN). */
    static final int TERMINAL_TRUNCATED = 3;
    /** terminal_reason of a DRAWN game (GameSession.isDrawn: Forge's own draw, or a stalemate at the cap): winnerSeat
     *  is -1 and its rows are kept with result 0, which here IS the outcome. The only reason a winnerless game's
     *  rows may be written as a draw. */
    static final int TERMINAL_DRAW = 4;
    /** Drawn games written (their rows kept with result 0). */
    final java.util.concurrent.atomic.AtomicInteger drawnGames = new java.util.concurrent.atomic.AtomicInteger();

    /** One-row-per-decision and one-row-per-candidate columns: within a game's buffer each group must agree. */
    private static final String[] PER_DECISION = java.util.stream.Stream.concat(java.util.stream.Stream.of(
            "scalars_nnz", "zone_nnz", "zone_feat_nnz", "zone_w_nnz", "lib_w_nnz", "lib_tail_nnz", "edge_nnz", "n_cand",
            "chosen", "mu", "seat", "game", "decision_index", "turn", "decision_type", "value"),
            ZoneEncode.HAND_ZONE ? java.util.stream.Stream.of("hand_tail_nnz", "known_hand_nnz")
                    : java.util.stream.Stream.empty())
            .toArray(String[]::new);
    private static final String[] PER_CANDIDATE = {"cand_primary", "cand_secondary", "cand_flags", "cand_tslot",
            "cand_feat_nnz", "cand_pfeat_nnz", "cand_sfeat_nnz"};
    /** Games refused at the flush for a partial row (a column group whose row counts disagree). */
    final java.util.concurrent.atomic.AtomicInteger partialGames = new java.util.concurrent.atomic.AtomicInteger();

    /** The game's rows are whole: every per-decision column holds rowsThisGame rows and the candidate columns agree. */
    private static boolean whole(GameBuf g, int rowsThisGame) {
        for (String c : PER_DECISION) {
            if (g.rows.containsKey(c) && g.rows.get(c) != rowsThisGame) {
                return false;
            }
        }
        Integer n = null;
        for (String c : PER_CANDIDATE) {
            if (!g.rows.containsKey(c)) {
                continue;
            }
            if (n == null) {
                n = g.rows.get(c);
            } else if (!n.equals(g.rows.get(c))) {
                return false;
            }
        }
        return true;
    }

    /** Base games stopped before they played (-Daz.rollneedabil): discarded, and counted apart from dropped ones. */
    final java.util.concurrent.atomic.AtomicInteger skippedGames = new java.util.concurrent.atomic.AtomicInteger();

    /** A game stopped by design before it recorded anything (NetAgent.dealSkipped): nothing of it is written. */
    void skipGame(int gameId) {
        live.remove(gameId);
        skippedGames.incrementAndGet();
    }

    void endGame(int gameId, int rowsThisGame, int winnerSeat, int[] seats, int terminalReason)
            throws IOException {
        final GameBuf g = bufFor(gameId);
        // *** AN UNFINISHED GAME IS DISCARDED, NOT LABELLED A DRAW. ***
        // winnerSeat is -1 when the game never ended (the harness's 300 s await elapsed), and this
        // method used to write `rel = 0` for every row of it -- which is not "unknown", it is the
        // label for a DRAW. Those rows then train the value head toward 0 and enter v-trace as a
        // real terminal reward, and nothing downstream can tell them from a genuine draw. The
        // caller's own comment claimed "no row whose outcome is unknown can ever reach the file";
        // this is what makes that true. A DRAWN game (TERMINAL_DRAW) is the one exception: its outcome is known.
        if (winnerSeat < 0 && terminalReason != TERMINAL_TRUNCATED && terminalReason != TERMINAL_DRAW) {
            live.remove(gameId);
            droppedGames.incrementAndGet();
            droppedRows.addAndGet(rowsThisGame);
            return;
        }
        // *** A PARTIAL ROW NEVER REACHES THE FILE. *** Columns are appended independently, so one row missing from
        // some of them would misalign every row written after it; the game is refused instead, and counted.
        if (!whole(g, rowsThisGame)) {
            live.remove(gameId);
            partialGames.incrementAndGet();
            droppedGames.incrementAndGet();
            droppedRows.addAndGet(rowsThisGame);
            System.out.printf("CORPUS: game %d refused, a partial row (%d decisions)%n", gameId, rowsThisGame);
            return;
        }
        // The footer is written PER ROW and SEAT-RELATIVE: "did the player who was deciding win",
        // not "who won". A seat-absolute label would make the value head learn the seat.
        final java.io.ByteArrayOutputStream res = new java.io.ByteArrayOutputStream();
        final java.io.ByteArrayOutputStream wr = new java.io.ByteArrayOutputStream();
        final java.io.ByteArrayOutputStream tr = new java.io.ByteArrayOutputStream();
        if (terminalReason == TERMINAL_DRAW) {
            drawnGames.incrementAndGet();
        }
        for (int i = 0; i < rowsThisGame; i++) {
            final int rel = winnerSeat < 0 ? 0 : (seats[i] == winnerSeat ? 1 : -1);
            res.writeBytes(i1(rel));
            wr.writeBytes(i1(winnerSeat));
            tr.writeBytes(i1(terminalReason));
        }
        g.buf.get("result").reset();
        g.buf.get("winner_rel").reset();
        g.buf.get("terminal_reason").reset();
        g.buf.get("result").writeBytes(res.toByteArray());
        g.buf.get("winner_rel").writeBytes(wr.toByteArray());
        g.buf.get("terminal_reason").writeBytes(tr.toByteArray());

        synchronized (flushLock) {
            for (Map.Entry<String, NpyColumn> e : cols.entrySet()) {
                final String name = e.getKey();
                e.getValue().write(g.buf.get(name).toByteArray(), g.rows.get(name));
            }
            // *** PATCH THE HEADERS IN PLACE SO A RUNNING GENERATION IS READABLE. ***
            // The rows were always streamed out as each game finished, but NpyColumn only patched the
            // .npy shape in finish() -- so a partly written corpus read as shape (0,): all the data,
            // none of it loadable, and every deck/pool metric had to wait for the set's games to end
            // or come from the -Daz.dumpdir decklists instead. checkpoint() flushes
            // and rewrites the 128-byte header, so a reader mid-run simply sees fewer rows. Same
            // cadence as the sidecar, inside the same lock, because a header must never name more rows
            // than are flushed. The SIDECAR STAYS: it repairs corpora written before this, and it is
            // still the fallback if a crash lands between two checkpoints.
            sinceSidecar++;
            if (sinceSidecar >= SIDECAR_EVERY) {
                sinceSidecar = 0;
                for (NpyColumn c : cols.values()) {
                    c.checkpoint();
                }
                writeRowSidecar();
            }
        }
        // Drop the entry rather than reset it: this game is finished, and a long run would
        // otherwise retain one buffer set per game ever played.
        live.remove(gameId);
    }

    String report() throws IOException {
        final StringBuilder sb = new StringBuilder();
        long total = 0;
        for (NpyColumn c : cols.values()) {
            total += c.bytesOnDisk();
        }
        if (droppedGames.get() > 0) {
            sb.append(String.format("  DROPPED %d unfinished game(s), %d rows: no winner, so no "
                    + "value target. Not written.%n", droppedGames.get(), droppedRows.get()));
        }
        if (drawnGames.get() > 0) {
            sb.append(String.format("  DRAWN %d game(s): written with result 0 (terminal_reason %d)%n",
                    drawnGames.get(), TERMINAL_DRAW));
        }
        sb.append(String.format("corpus: %d decisions, %d candidates, %d games, %.1f MB total, "
                        + "%.0f bytes/decision%n", decisionRows.get(), candidateRows.get(), gameCounter.get(),
                total / 1e6, decisionRows.get() == 0 ? 0 : (double) total / decisionRows.get()));
        for (Map.Entry<String, NpyColumn> e : cols.entrySet()) {
            final NpyColumn c = e.getValue();
            sb.append(String.format("    %-18s %9d rows  %8.2f MB%n",
                    e.getKey(), c.rows(), c.bytesOnDisk() / 1e6));
        }
        return sb.toString();
    }

    @Override
    public void close() throws IOException {
        for (NpyColumn c : cols.values()) {
            c.finish();
        }
        cards.write(dir.resolve("card_table.txt"));
        Files.write(dir.resolve("format.json"),
                CorpusFormat.formatJson().getBytes(StandardCharsets.UTF_8));
    }
}
