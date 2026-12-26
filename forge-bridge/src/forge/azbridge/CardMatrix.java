package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/**
 * The card-embedding rows, as written by {@code tools/export_card_matrix.py}.
 *
 * <p>Under the HTTP bridge this gather happened in Python and never crossed the boundary: the
 * client sent card NAMES and received tensors. A Java-native actor has to do it itself, so the rows
 * come across as a flat binary and {@link ZoneEncode}'s name-to-row index addresses them.
 *
 * <p>*** THE INDEX AND THE MATRIX ARE ONE PAIR. ***
 * Row 21822 is one card for this matrix and an unrelated card for the next build, so
 * {@code data/card_index.txt} and this file both carry {@code matrix_sig} and
 * {@link #requirePairedWith} refuses a mismatch. Nothing downstream would report it: a wrong row is
 * not an error, it is a different card, embedded confidently. The same reasoning as
 * {@code layout_hash} in {@link Weights}.
 *
 * <p>The REPRESENTATION here is Forge's card scripts, not a learned text embedding -- decided
 * 2026-09-04, see {@code mtg_az/embeddings.py:ACTIVE_EMBED_MATRIX} for the measurement behind that.
 */
final class CardMatrix {
    private static final byte[] MAGIC = {'A', 'Z', 'M', '1'};

    private final float[] data;          // stored rows * dim, row-major
    private final int rows;              // rows in the FILE: the index addresses these
    private final int dim;
    private final String sig;
    /** Global row -> stored row, -1 when that row was not kept; null when every row is stored. */
    private final int[] stored;
    private final int nStored;
    /**
     * Rows past the file's, held after the stored ones: a judge's censored rows (CensorRows), addressed by global rows
     * {@code rows .. rows + extra - 1}, which no name in the index resolves to -- only an overlay reaches them. Another
     * net's matrix has none, and reads such a row as the zero row, as it reads any row it lacks.
     */
    private final int extra;

    /**
     * *** ROWS TO KEEP, OR NULL FOR ALL. *** Set before {@link #load} (DraftPilot, from -Daz.cardsets) when the cards
     * that can appear are known in advance -- a device that only ever plays some sets. The file and its digest are
     * the whole matrix, so every pairing and weight check still sees the matrix the net was trained with; only the
     * rows held in memory shrink, and with them every per-card table sized from {@link #storedRows}.
     */
    static volatile int[] KEEP;

    /** Lookups of a real card whose row was not kept: that card reads as unknown, so this must stay 0. */
    static final java.util.concurrent.atomic.AtomicLong DROPPED_HITS = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.Set<Integer> DROPPED_SEEN = java.util.concurrent.ConcurrentHashMap.newKeySet();

    private CardMatrix(float[] data, int rows, int dim, String sig, int[] stored, int nStored, int extra) {
        this.data = data;
        this.rows = rows;
        this.dim = dim;
        this.sig = sig;
        this.stored = stored;
        this.nStored = nStored;
        this.extra = extra;
    }

    /** This matrix with {@code count} more rows ({@code more}, row-major), at global rows {@code rows()} onward. */
    CardMatrix withExtraRows(float[] more, int count) {
        if (extra != 0) {
            throw new IllegalStateException("this card matrix already carries extra rows");
        }
        if (more.length != count * dim) {
            throw new IllegalArgumentException(count + " extra rows of width " + dim + " need " + count * dim
                    + " floats, not " + more.length);
        }
        final float[] all = java.util.Arrays.copyOf(data, (nStored + count) * dim);
        System.arraycopy(more, 0, all, nStored * dim, more.length);
        return new CardMatrix(all, rows, dim, sig, stored, nStored, count);
    }

    /** Extra rows this matrix carries past the file's (withExtraRows). */
    int extraRows() {
        return extra;
    }

    int rows() {
        return rows;
    }

    /** Rows actually held: every per-card table is sized by this and indexed through {@link #slot}. */
    int storedRows() {
        return nStored + extra;
    }

    /**
     * Where global row {@code idx} is stored, or -1 when it is out of range (an unknown card, the zero row) or was
     * not kept. A row that was not kept is COUNTED and its first sighting printed: silently reading a real card as
     * unknown would be a different model, not a smaller one.
     */
    int slot(int idx) {
        if (idx >= rows && idx < rows + extra) {
            return nStored + (idx - rows);              // an extra row, stored after the file's
        }
        if (idx < 0 || idx >= rows) {
            return -1;
        }
        if (stored == null) {
            return idx;
        }
        final int c = stored[idx];
        if (c < 0) {
            DROPPED_HITS.incrementAndGet();
            if (DROPPED_SEEN.add(idx)) {
                System.out.println("[cardmatrix] row " + idx + " is outside the kept card sets; read as unknown");
            }
        }
        return c;
    }

    int dim() {
        return dim;
    }

    String sig() {
        return sig;
    }

    /**
     * Copy row {@code idx} into {@code out} at {@code off}.
     *
     * <p>An out-of-range row writes ZEROS rather than throwing, matching the pad row the exporter
     * appends and what Python's gather does for a name it could not resolve. A card Forge can play
     * but the catalog does not know is a real situation (a set the catalog predates), and it should
     * degrade to "no information about this card" rather than kill the game in progress.
     */
    void row(int idx, float[] out, int off) {
        final int c = slot(idx);
        if (c < 0) {
            java.util.Arrays.fill(out, off, off + dim, 0f);
            return;
        }
        System.arraycopy(data, c * dim, out, off, dim);
    }

    /** Copy the {@code c}-th STORED row, for a loop over every stored row (construction of per-card tables). */
    void storedRow(int c, float[] out, int off) {
        System.arraycopy(data, c * dim, out, off, dim);
    }

    static CardMatrix load(Path file) throws IOException {
        // STREAMED, not Files.readAllBytes: reading the whole file and then copying it into floats held both at once,
        // twice the matrix at the load peak, which is exactly where a small heap fails first.
        try (java.io.DataInputStream in = new java.io.DataInputStream(
                new java.io.BufferedInputStream(Files.newInputStream(file), 1 << 16))) {
            final byte[] magic = new byte[4];
            in.readFully(magic);
            for (int i = 0; i < 4; i++) {
                if (magic[i] != MAGIC[i]) {
                    throw new IOException("not an AZM1 card matrix: " + file);
                }
            }
            final String sig = pstr(in);
            final String digest = pstr(in);
            final int rows = intLE(in);
            final int dim = intLE(in);
            final long header = 4 + 4 + sig.getBytes(java.nio.charset.StandardCharsets.UTF_8).length
                    + 4 + digest.getBytes(java.nio.charset.StandardCharsets.UTF_8).length + 8;
            final long need = (long) rows * dim * 4;
            if (Files.size(file) - header != need) {
                throw new IOException("card matrix says " + rows + "x" + dim + " (" + need
                        + " bytes) but " + (Files.size(file) - header) + " bytes follow the header -- truncated file");
            }
            final int[] keep = KEEP;
            int[] stored = null;
            int nStored = rows;
            if (keep != null) {
                stored = new int[rows];
                java.util.Arrays.fill(stored, -1);
                nStored = 0;
                for (final int r : keep) {
                    if (r >= 0 && r < rows && stored[r] < 0) {
                        stored[r] = nStored++;
                    }
                }
            }
            final float[] data = new float[nStored * dim];
            // The digest covers EVERY row in file order, whichever rows are kept: tools/export_card_matrix.py's
            // matrix_digest, int32 dims then every float little-endian.
            // Raw little-endian bytes are what digest() serialises each float back into, so hashing them directly
            // is the same hash without materialising the dropped rows.
            final MessageDigest md;
            try {
                md = MessageDigest.getInstance("SHA-256");
            } catch (NoSuchAlgorithmException e) {
                throw new IllegalStateException(e);
            }
            final ByteBuffer hdr = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            hdr.putInt(rows).putInt(dim);
            md.update(hdr.array());
            final byte[] rowBytes = new byte[dim * 4];
            final java.nio.FloatBuffer rowFloats = ByteBuffer.wrap(rowBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            for (int r = 0; r < rows; r++) {
                in.readFully(rowBytes);
                md.update(rowBytes);
                final int c = stored == null ? r : stored[r];
                if (c >= 0) {
                    rowFloats.rewind();
                    rowFloats.get(data, c * dim, dim);
                }
            }
            final String got = hex16(md.digest());
            // Recompute the digest rather than trusting the header. The header's `matrix_sig` goes
            // through Python's repr of a shape tuple and so can only ever be COMPARED; this one is
            // built from int32 dims and raw bytes precisely so both languages can produce it.
            if (!got.equals(digest)) {
                throw new IOException("card matrix digest mismatch: file says " + digest
                        + ", contents hash to " + got + ". Suspect a truncated or partially written "
                        + "file, not the model.");
            }
            return new CardMatrix(data, rows, dim, sig, stored, nStored, 0);
        }
    }

    private static int intLE(java.io.DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());
    }

    private static String pstr(java.io.DataInputStream in) throws IOException {
        final byte[] b = new byte[intLE(in)];
        in.readFully(b);
        return new String(b, java.nio.charset.StandardCharsets.UTF_8);
    }

    private static String hex16(byte[] d) {
        final StringBuilder hex = new StringBuilder();
        for (final byte b : d) {
            hex.append(String.format("%02x", b));
        }
        return hex.substring(0, 16);
    }

    /** Refuse a matrix that is not the one the name index was generated from. */
    void requirePairedWith(String indexMatrixSig) {
        if (indexMatrixSig != null && !indexMatrixSig.isEmpty() && !sig.equals(indexMatrixSig)) {
            throw new IllegalStateException("card_index.txt was generated from matrix "
                    + indexMatrixSig + ", this matrix is " + sig + ". Every name would resolve to "
                    + "the wrong row. Regenerate both: -m tools.gen_card_index && "
                    + "-m tools.export_card_matrix");
        }
    }

    public static void main(String[] args) throws IOException {
        final CardMatrix m = load(Paths.get(args.length > 0 ? args[0] : "data/az/card_matrix.bin"));
        System.out.println("rows " + m.rows() + "  dim " + m.dim() + "  matrix " + m.sig());
    }
}
