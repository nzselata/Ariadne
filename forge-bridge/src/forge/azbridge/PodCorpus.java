package forge.azbridge;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * *** THE SHARED BODY OF THE TWO POD CORPORA (DraftCorpus: picks; BuildCorpus: build steps). *** Both are .npy column
 * sets whose rows are buffered per (pod, seat), because a pod's seats act interleaved and a trajectory must land
 * contiguously, and both learn their reward (the seat's pod win share) only once the pod's round robin is scored. So:
 * a column map, one buffer per seat of each live pod, the footer that patches the share into the reserved {@code
 * share} rows and appends the pod seat by seat under one lock, the per-pod header checkpoint that keeps the corpus
 * readable while the generation runs, and the close that refuses an unclosed pod. A fix to one copy and not the other
 * already happened once; this is the one copy.
 *
 * <p>The subclass declares its columns ({@link #col}), writes its format.json, and fills a seat's rows with {@link
 * #put}, counting each row-level record in {@link SeatBuf#n}: the number of {@code share} rows the footer patches.
 */
abstract class PodCorpus implements AutoCloseable {
    protected final Path dir;
    protected final Map<String, NpyColumn> cols = new LinkedHashMap<>();
    private final Object flushLock = new Object();
    private final Map<Integer, PodBuf> live = new java.util.concurrent.ConcurrentHashMap<>();
    private final int nSeats;

    /** One seat's trajectory, buffered so it can be written contiguously. {@code n}: its share rows. */
    protected static final class SeatBuf {
        final Map<String, ByteArrayOutputStream> buf = new LinkedHashMap<>();
        final Map<String, Integer> rows = new LinkedHashMap<>();
        int n;
    }

    /** One pod: its seat trajectories, held until the round robin has decided the win shares. */
    private static final class PodBuf {
        final List<SeatBuf> seats = new ArrayList<>();
    }

    protected PodCorpus(Path dir, int seats) throws IOException {
        this.dir = dir;
        this.nSeats = seats;
        Files.createDirectories(dir);
    }

    protected void col(String name, String dtype, int width) throws IOException {
        cols.put(name, new NpyColumn(dir.resolve(name + ".npy"), dtype, width));
    }

    /** The buffer of {@code seat} in {@code pod}, the pod's buffers created on its first row. */
    protected SeatBuf seat(int pod, int seat) {
        return live.computeIfAbsent(pod, k -> {
            final PodBuf p = new PodBuf();
            for (int i = 0; i < nSeats; i++) {
                final SeatBuf sb = new SeatBuf();
                for (String name : cols.keySet()) {
                    sb.buf.put(name, new ByteArrayOutputStream());
                    sb.rows.put(name, 0);
                }
                p.seats.add(sb);
            }
            return p;
        }).seats.get(seat);
    }

    protected static void put(SeatBuf s, String name, byte[] data, int rows) {
        s.buf.get(name).writeBytes(data);
        s.rows.merge(name, rows, Integer::sum);
    }

    /** The checks a pod must pass before its rows are written; they differ between the two corpora. */
    protected interface PodCheck {
        /** {@code buffered}: the pod's seat trajectories; {@code scored}: the shares the round robin gave. */
        void sizes(int pod, int buffered, int scored);

        /** A scored seat with no rows. */
        void empty(int pod, int seat);
    }

    /**
     * Close a pod: write each seat's win share onto its own rows and append the pod contiguously, then checkpoint every
     * column. A pod never opened (no rows) is nothing to write.
     *
     * <p>*** THE SHARE IS PATCHED IN, NOT APPENDED AS A SECOND COLUMN. *** It is the only quantity that is not known
     * when the row is made, and it is per-SEAT while the rows are per decision. Writing it back into the reserved
     * slots keeps one row per decision with every field on it, so a loader cannot join the two halves wrongly -- and
     * the NaN placeholder means a seat whose span was never closed shows up as NaN in training, not as a zero reward.
     *
     * <p>*** THE HEADERS ARE PATCHED PER POD, SO THE CORPUS IS READABLE WHILE THE GENERATION RUNS. *** Without it a
     * column holds its rows in a buffered stream and declares shape (0,) until close, so a reader mid-run gets 0
     * bytes; a pod is the natural cadence, since this is where rows become final.
     */
    protected void endPodRows(int pod, double[] shares, PodCheck check) throws IOException {
        final PodBuf p = live.remove(pod);
        if (p == null) {
            return;
        }
        check.sizes(pod, p.seats.size(), shares.length);
        synchronized (flushLock) {
            for (int seat = 0; seat < shares.length; seat++) {
                final SeatBuf s = p.seats.get(seat);
                if (s.n == 0) {
                    check.empty(pod, seat);
                }
                final byte[] share = s.buf.get("share").toByteArray();
                final ByteBuffer sb = ByteBuffer.wrap(share).order(ByteOrder.LITTLE_ENDIAN);
                for (int r = 0; r < s.n; r++) {
                    sb.putFloat(r * 4, (float) shares[seat]);
                }
                for (Map.Entry<String, NpyColumn> e : cols.entrySet()) {
                    final byte[] data = "share".equals(e.getKey())
                            ? share : s.buf.get(e.getKey()).toByteArray();
                    e.getValue().write(data, s.rows.get(e.getKey()));
                }
            }
        }
        for (NpyColumn c : cols.values()) {
            c.checkpoint();
        }
    }

    /** Finish every column; a pod still open is refused with {@code unclosed} (its rows carry no reward). */
    protected void finishColumns(String unclosed) throws IOException {
        if (!live.isEmpty()) {
            throw new IllegalStateException(live.size() + " pod(s) were never closed, so their " + unclosed);
        }
        for (NpyColumn c : cols.values()) {
            c.finish();
        }
    }

    /** The run conditions as a JSON array (format.json's {@code run_conditions}). */
    protected static String runConditionsJson() {
        final StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (String s : CorpusFormat.runConditions()) {
            if (!first) {
                sb.append(", ");
            }
            sb.append('"').append(s.replace("\\", "\\\\").replace("\"", "\\\"")).append('"');
            first = false;
        }
        return sb.append(']').toString();
    }

    protected static byte[] i1(int v) {
        return new byte[]{(byte) v};
    }

    protected static byte[] i2(int v) {
        return ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort((short) v).array();
    }

    protected static byte[] i4(int v) {
        return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array();
    }

    protected static byte[] f4(float v) {
        return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(v).array();
    }

    protected static byte[] f2(float v) {
        return i2(CorpusWriter.floatToHalf(v));
    }
}
