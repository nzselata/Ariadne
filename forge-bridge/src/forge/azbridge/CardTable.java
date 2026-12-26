package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Per-corpus card identities: the few hundred cards a corpus actually contains, not the whole
 * catalog.
 *
 * <p>*** WHY THIS EXISTS: the INDEX column is the biggest thing in a row. ***
 * The global card index has tens of thousands of rows, which does not fit in an int16 and forces
 * int32 -- 160 zone slots at 4 bytes is 640 B/row, several times the whole sparse feature block. But
 * a corpus is generated over one format, so only a few hundred distinct cards ever appear. Numbering
 * those locally fits int16 with a hundredfold margin and, combined with storing only the OCCUPIED
 * slots, shrinks the column several-fold.
 *
 * <p>*** THE TABLE IS BUILT FROM WHAT OCCURRED, NEVER FROM WHAT WAS EXPECTED. ***
 * The obvious construction -- take the two decklists, number them -- is wrong, and wrong in the way
 * that does not announce itself. TOKENS appear on the battlefield under names no decklist contains,
 * and so do cards created, transformed or copied by effects. Any of those would find no local index
 * and fall to the pad row: a real permanent encoded as "no card", with correct shapes and plausible
 * output. That is a classification drawn from what someone expected rather than what happened, the
 * same failure as bit-packing columns off a sample: many board columns look constant over a large
 * sample and are not constant in the game.
 *
 * <p>So an index is assigned the FIRST TIME A ROW IS ACTUALLY SEEN, and the table is written when
 * the corpus closes. Exact by construction, sized by what really occurred, and no card that appears
 * can be missing from it.
 *
 * <p>*** A LOCAL INDEX IS MEANINGLESS WITHOUT THIS TABLE, so the table ships with the corpus ***
 * and carries the global matrix signature it was resolved against. Same contract as
 * {@code layout_hash} and {@code matrix_sig}: a local index read against a different table is not
 * an error anywhere downstream, it is a different card.
 *
 * <p>SCOPE: this is a CORPUS STORAGE concern only. The Java actor keeps addressing global rows at
 * inference -- its projection memo already gets the same benefit dynamically and deck-scoped, with
 * no table to keep in step.
 */
final class CardTable {

    /** Local index reserved for "no card in this slot". Never assigned to a real card. */
    static final int LOCAL_PAD = 0;

    /**
     * KEYED ON THE GLOBAL EMBEDDING ROW, not the card NAME.
     *
     * <p>The row IS the identity as far as the net is concerned: two cards that both resolve to the
     * pad row -- a token, a card the catalog predates -- embed identically, so a corpus that
     * distinguished them would record a difference the network cannot see. Keying on the row keeps
     * the corpus faithful to the encoding and removes a name lookup from the hot path.
     */
    // CONCURRENT, and the hit path never takes a lock. See localIndex.
    private final Map<Integer, Integer> localOf = new java.util.concurrent.ConcurrentHashMap<>();
    private final List<Integer> globalRows = new ArrayList<>();
    private final Object assignLock = new Object();
    private final String matrixSig;

    /**
     * How many lookups landed on the pad row -- a card the catalog does not know.
     *
     * <p>COUNTED rather than inferred from the table. Keying on the global row means an
     * unresolvable card collapses to LOCAL_PAD and never becomes an entry, so the table itself can
     * no longer show how often that happened. A handful is normal (tokens); a large number means
     * the catalog and the game disagree about what cards exist, which belongs at the top of the
     * file rather than being discovered later in a training curve.
     */
    // Atomic: incremented from the hit path, which is no longer under a lock.
    private final java.util.concurrent.atomic.AtomicLong padHits =
            new java.util.concurrent.atomic.AtomicLong();

    CardTable(String matrixSig) {
        this.matrixSig = matrixSig == null ? "" : matrixSig;
        // Slot 0 is the pad, occupied explicitly so a real card can never be assigned 0 and be
        // confused with an empty slot. Distinguished by construction, not by everyone remembering
        // to add one.
        globalRows.add(ZoneEncode.padIdx());
    }

    /**
     * The local index for an embedding row, assigning one if this is the first sighting.
     *
     * <p>Threads sharing one table must agree on a card's index, or the corpus's columns describe
     * different cards per thread. That needs mutual exclusion only on ASSIGNMENT.
     *
     * <p>*** THE HIT PATH IS LOCK-FREE, AND THAT IS THE POINT. ***
     * This was a {@code synchronized} method, whose comment reasoned "contention is negligible --
     * after the opening turns almost every call is a hit". True of ONE table per process, which is
     * how it ran until games moved into threads. It is called once per card slot per decision --
     * NUM_ZONES x MAX_CARDS for the zones, NUM_LIB_ZONES x MAX_LIB_CARDS for the libraries, plus
     * two per candidate -- so hundreds of acquisitions per decision, on the order of 10^5 per
     * second across 8 workers, all on ONE monitor. An uncontended monitor is still a barrier; a
     * contended one serialises the encode.
     *
     * <p>A hit now reads a ConcurrentHashMap and takes no lock. Only a first sighting enters
     * {@code assignLock}, where the get is repeated because another thread may have assigned the
     * same row while this one waited -- without that recheck two threads could hand out two indices
     * for one card.
     */
    int localIndex(int globalRow) {
        if (globalRow < 0 || globalRow == ZoneEncode.padIdx()) {
            padHits.incrementAndGet();
            return LOCAL_PAD;
        }
        final Integer hit = localOf.get(globalRow);
        if (hit != null) {
            return hit;
        }
        synchronized (assignLock) {
            final Integer raced = localOf.get(globalRow);
            if (raced != null) {
                return raced;
            }
            return assign(globalRow);
        }
    }

    /** Caller holds {@code assignLock}. */
    private int assign(int globalRow) {
        final int local = globalRows.size();
        if (local > Short.MAX_VALUE) {
            throw new IllegalStateException(
                    "this corpus has seen " + local + " distinct cards, past what an int16 local "
                    + "index can address. The column widths assume a FORMAT, not a catalog -- "
                    + "widen them deliberately rather than letting indices wrap.");
        }
        localOf.put(globalRow, local);
        globalRows.add(globalRow);
        return local;
    }

    /**
     * *** RESUME: THE CORPUS'S LOCAL INDICES MUST MEAN THE SAME CARDS AFTER A RESTART. *** A resumed batch appends to
     * columns that already hold local indices, so the table is rebuilt from the card_table.txt written at the same
     * checkpoint, in its own order, before any new card is assigned. Refuses a table made against another matrix:
     * its global rows would name different cards.
     */
    void restore(Path in) throws IOException {
        synchronized (assignLock) {
            if (globalRows.size() != 1) {
                throw new IllegalStateException("restore into a card table that is already in use");
            }
            for (String ln : Files.readAllLines(in, StandardCharsets.UTF_8)) {
                if (ln.startsWith("# matrix ")) {
                    final String sig = ln.substring("# matrix ".length()).trim();
                    if (!sig.equals(matrixSig)) {
                        throw new IllegalStateException(in + " was written against matrix " + sig
                                + ", this run serves " + matrixSig + ": its local indices name other cards");
                    }
                    continue;
                }
                if (ln.startsWith("#") || ln.isBlank()) {
                    continue;
                }
                final String[] f = ln.split("\t");
                final int local = Integer.parseInt(f[0]);
                final int global = Integer.parseInt(f[1]);
                if (local == LOCAL_PAD) {
                    continue;
                }
                if (local != globalRows.size()) {
                    throw new IllegalStateException(in + ": local index " + local + " out of order (expected "
                            + globalRows.size() + ")");
                }
                assign(global);
            }
        }
    }

    int size() {
        synchronized (assignLock) {
            return globalRows.size();
        }
    }

    /** Lookups that fell to the pad row. See the field for why this is counted, not derived. */
    long padHits() {
        return padHits.get();
    }

    /**
     * {@code local <TAB> global_row <TAB> name}, with a header carrying the matrix signature.
     *
     * <p>Text, not JSON, for the same reason the encoder spec is: Java has no JSON parser here, and
     * hashing "canonical JSON" identically in two languages is a trap.
     */
    void write(Path out) throws IOException {
        // Under assignLock throughout: globalRows is appended by any worker that first sees a card,
        // and this walks it. Today every caller runs after the workers have joined, but that is a
        // fact about the caller, not about this class -- and a table written mid-run would either
        // throw ConcurrentModificationException or silently drop a card. Taken once, at the end.
        synchronized (assignLock) {
        final StringBuilder sb = new StringBuilder();
        final char nl = '\n';
        sb.append("# matrix ").append(matrixSig).append(nl);
        sb.append("# count ").append(globalRows.size()).append(nl);
        sb.append("# pad_local ").append(LOCAL_PAD).append(nl);
        sb.append("# pad_lookups ").append(padHits.get())
                .append("   (slots holding NO CARD, plus any card the catalog does not know -- ")
                .append("indistinguishable here; ZoneEncode.unknownNames separates them)")
                .append(nl);
        for (int i = 0; i < globalRows.size(); i++) {
            sb.append(i).append('\t').append(globalRows.get(i)).append('\t')
                    .append(ZoneEncode.nameOfRow(globalRows.get(i))).append(nl);
        }
        Files.createDirectories(out.toAbsolutePath().getParent());
        Files.write(out, sb.toString().getBytes(StandardCharsets.UTF_8));
        }
    }
}
