package forge.azbridge;

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * One corpus column as a {@code .npy} file, written in ONE PASS with the row count patched at the
 * end.
 *
 * <p>*** WHY A RESERVED HEADER RATHER THAN A SECOND PASS. ***
 * A .npy header states the array's shape, and the shape is not known until generation finishes. The
 * obvious answers are to buffer everything in memory (the corpus is gigabytes) or to write shards
 * and stitch them afterwards (a second full pass over those gigabytes). Instead the header is
 * written at a FIXED 128 bytes with a placeholder shape, data is streamed straight after it, and
 * {@link #finish} seeks back and overwrites the placeholder. Ported from the sibling Root project's
 * {@code RootPackDirect}, which measured the stitch as the dominant cost of packing.
 *
 * <p>128 bytes is chosen because numpy requires the header to be a multiple of 64 bytes for
 * alignment, and every shape this project will ever write fits in the second 64.
 *
 * <p>*** THE PLACEHOLDER MUST BE THE SAME LENGTH AS THE REAL VALUE, and it is not, so it is
 * PADDED. *** A dict whose shape reads {@code (0,)} is shorter than one reading {@code (1738291,)},
 * and rewriting it in place would leave trailing bytes of the old header inside the new one. The
 * header is therefore padded with spaces to exactly 128 bytes on both writes, which numpy accepts
 * (it strips whitespace) and which makes the patch a fixed-width overwrite.
 */
final class NpyColumn {

    private static final int HEADER_BYTES = 128;

    private final Path path;
    private final String dtype;
    private final int cols;                 // 1 for a flat column
    private final java.io.RandomAccessFile raf;
    private final OutputStream out;
    private long rows;

    NpyColumn(Path path, String dtype, int cols) throws IOException {
        this(path, dtype, cols, -1);
    }

    /**
     * *** RESUME: REOPEN AT A CHECKPOINT, NOT AT THE END OF THE FILE. *** Rows past a checkpoint may be a game's rows
     * written to SOME columns and not others (a kill inside the append), and even the headers can disagree (a kill
     * between two header patches). So the caller passes the row count every column had TOGETHER -- the corpus's
     * rows.json, written after all the headers -- the file is cut back to exactly that, and appending continues
     * from there. {@code resumeRows < 0}, or no file, starts empty as before.
     */
    NpyColumn(Path path, String dtype, int cols, long resumeRows) throws IOException {
        this.path = path;
        this.dtype = dtype;
        this.cols = cols;
        Files.createDirectories(path.toAbsolutePath().getParent());
        if (resumeRows >= 0 && Files.exists(path) && Files.size(path) >= HEADER_BYTES) {
            this.raf = new java.io.RandomAccessFile(path.toFile(), "rw");
            final long n = resumeRows;
            final long want = HEADER_BYTES + n * itemBytes(dtype) * cols;
            final long have = raf.length();
            if (have < want) {
                raf.close();
                throw new IOException(path + ": the checkpoint names " + n + " rows but the file holds only "
                        + (have - HEADER_BYTES) + " data bytes -- not a checkpoint this writer made");
            }
            raf.setLength(want);
            raf.seek(0);
            raf.write(header(n));
            raf.seek(want);
            this.rows = n;
            this.out = new BufferedOutputStream(
                    java.nio.channels.Channels.newOutputStream(raf.getChannel()), 1 << 20);
            return;
        }
        // *** ONE HANDLE, NOT TWO. ***
        // The data stream and the header patch address the same bytes, so they go through the same
        // RandomAccessFile: a BufferedOutputStream over its channel streams the rows, and seek(0)
        // rewrites the shape. Opening a second handle to patch a file the stream still holds is the
        // kind of thing that works until it is a live run on Windows.
        this.raf = new java.io.RandomAccessFile(path.toFile(), "rw");
        this.raf.setLength(0);
        this.out = new BufferedOutputStream(
                java.nio.channels.Channels.newOutputStream(raf.getChannel()), 1 << 20);
        out.write(header(0));
    }

    static int itemBytes(String dtype) {
        switch (dtype.substring(1)) {
            case "i1": return 1;
            case "i2": case "f2": return 2;
            case "i4": case "f4": return 4;
            case "i8": case "f8": return 8;
            default: throw new IllegalArgumentException("unknown dtype " + dtype);
        }
    }

    private byte[] header(long n) {
        final String shape = cols == 1 ? "(" + n + ",)" : "(" + n + ", " + cols + ")";
        final String dict = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': "
                + shape + ", }";
        final StringBuilder sb = new StringBuilder();
        sb.append((char) 0x93).append("NUMPY");
        sb.append((char) 1).append((char) 0);
        final int dictLen = HEADER_BYTES - 10;
        sb.append((char) (dictLen & 0xFF)).append((char) ((dictLen >> 8) & 0xFF));
        sb.append(dict);
        while (sb.length() < HEADER_BYTES - 1) {
            sb.append(' ');
        }
        sb.append('\n');
        final byte[] b = new byte[HEADER_BYTES];
        for (int i = 0; i < HEADER_BYTES; i++) {
            b[i] = (byte) sb.charAt(i);
        }
        return b;
    }

    void write(byte[] data, int rowsAdded) throws IOException {
        out.write(data);
        rows += rowsAdded;
    }

    long rows() {
        return rows;
    }

    /** The first {@code n} values of an {@code <i4} column, read back from disk (flushed first). */
    int[] readI4(long n) throws IOException {
        if (!"<i4".equals(dtype) || cols != 1) {
            throw new IllegalStateException(path + " is not a flat <i4 column");
        }
        out.flush();
        final byte[] b = new byte[(int) (n * 4)];
        final long pos = raf.getFilePointer();
        raf.seek(HEADER_BYTES);
        raf.readFully(b);
        raf.seek(pos);
        final int[] v = new int[(int) n];
        java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(v);
        return v;
    }

    /**
     * Flush the rows written so far and patch the shape, leaving a VALID, LOADABLE .npy on disk.
     *
     * <p>*** THIS IS WHAT MAKES A RUNNING GENERATION READABLE. *** The rows were always streamed
     * out as they were produced, but the shape stayed {@code (0,)} until {@link #finish}, so a
     * reader mid-run got 0 bytes or {@code EOFError: No data left in file} -- all the data, none of
     * it loadable. A corpus that is 60% written now reads as 60% of the rows, which is the repo's
     * standing rule (EVERYTHING DUMPS RESULTS AS THEY ARRIVE) applied to the one artifact that was
     * exempt from it. Before this, deck-level metrics had to come from the {@code -Daz.dumpdir}
     * decklists and POOL metrics had to wait for the set's games to finish.
     *
     * <p>Costs one 128-byte positional write per call, so the caller sets the cadence -- currently
     * the same one that writes {@code rows.json}. The sidecar is KEPT: it still repairs corpora
     * written before this existed, and it is the fallback if a crash lands between two checkpoints.
     */
    void checkpoint() throws IOException {
        out.flush();
        final long pos = raf.getFilePointer();
        raf.seek(0);
        raf.write(header(rows));
        raf.seek(pos);                      // the stream writes at the channel position -- restore it
    }

    /** Patch the real shape into the reserved header, then close. */
    void finish() throws IOException {
        checkpoint();
        out.close();                        // closes the channel, and with it the file
        raf.close();
    }

    long bytesOnDisk() throws IOException {
        return Files.size(path);
    }

    String name() {
        return path.getFileName().toString();
    }

    static byte[] utf8(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
    }
}
