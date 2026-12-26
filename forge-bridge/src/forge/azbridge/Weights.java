package forge.azbridge;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The trained parameters, as written by {@code tools/export_weights.py}.
 *
 * <p>*** WEIGHTS ARE MEANINGLESS AGAINST A DIFFERENT ENCODER. ***
 * They address feature slots BY POSITION, so a layout whose slots moved repoints every one of them
 * -- with no error, correct shapes and plausible outputs. That is the 2026-08 failure exactly. So
 * the file carries the {@code layout_hash} it was trained at and the identity of the card-embedding
 * matrix its indices address, and {@link #requireCompatible} refuses a mismatch. It is the same
 * contract {@code mtg_az/net_io.py} enforces on the Python side.
 *
 * <p>The format is deliberately trivial to read -- length-prefixed names, int32 dims, float32 data,
 * no dtype branching -- because a loader with choices in it is a second place for the two sides to
 * disagree. Everything is LITTLE-ENDIAN: the JVM reads big-endian by default, so this byte-swaps
 * explicitly rather than leaving it to chance.
 */
final class Weights {
    private static final byte[] MAGIC = {'A', 'Z', 'W', '1'};

    private final Map<String, float[]> data = new LinkedHashMap<>();
    private final Map<String, int[]> shapes = new LinkedHashMap<>();
    private final String layoutHash;
    private final String matrixSig;

    private Weights(String layoutHash, String matrixSig) {
        this.layoutHash = layoutHash;
        this.matrixSig = matrixSig;
    }

    String layoutHash() {
        return layoutHash;
    }

    String matrixSig() {
        return matrixSig;
    }

    /** Is this tensor present? Used to read a trunk of whatever depth the file actually holds. */
    /** Drop a tensor its consumer no longer needs (Net under -Daz.twinonly), so the fp32 copy can be collected. */
    void release(String name) {
        data.remove(name);
    }

    boolean has(String name) {
        return data.containsKey(name);
    }

    float[] get(String name) {
        float[] t = data.get(name);
        if (t == null) {
            throw new IllegalArgumentException("no tensor '" + name + "' in the weights file; "
                    + "have " + data.size() + " tensors. The exporter and this loader disagree "
                    + "about the model.");
        }
        return t;
    }

    int[] shape(String name) {
        return shapes.get(name);
    }

    List<String> names() {
        return new ArrayList<>(data.keySet());
    }

    private static int i32(DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());          // file is little-endian
    }

    private static float f32(DataInputStream in) throws IOException {
        return Float.intBitsToFloat(Integer.reverseBytes(in.readInt()));
    }

    private static String pstr(DataInputStream in) throws IOException {
        byte[] b = new byte[i32(in)];
        in.readFully(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    static Weights load(Path file) throws IOException {
        try (InputStream raw = Files.newInputStream(file);
             DataInputStream in = new DataInputStream(new BufferedInputStream(raw, 1 << 20))) {
            byte[] magic = new byte[4];
            in.readFully(magic);
            for (int i = 0; i < 4; i++) {
                if (magic[i] != MAGIC[i]) {
                    throw new IOException("not an AZW1 weights file: " + file);
                }
            }
            Weights w = new Weights(pstr(in), pstr(in));
            int n = i32(in);
            for (int t = 0; t < n; t++) {
                String name = pstr(in);
                int ndim = i32(in);
                int[] dims = new int[ndim];
                long count = 1;
                for (int d = 0; d < ndim; d++) {
                    dims[d] = i32(in);
                    count *= dims[d];
                }
                if (count > Integer.MAX_VALUE) {
                    throw new IOException("tensor " + name + " is too large for one float[]");
                }
                float[] vals = new float[(int) count];
                for (int i = 0; i < vals.length; i++) {
                    vals[i] = f32(in);
                }
                w.data.put(name, vals);
                w.shapes.put(name, dims);
            }
            return w;
        }
    }

    /**
     * Refuse weights that do not belong to the encoder about to run.
     *
     * <p>Both halves matter and they fail differently: a layout mismatch means the FEATURES moved,
     * a matrix mismatch means the CARD INDICES address a different embedding table. Neither
     * produces an error downstream -- just a confidently wrong network.
     */
    void requireCompatible(String expectLayoutHash, String expectMatrixSig) {
        if (!layoutHash.equals(expectLayoutHash)) {
            throw new IllegalStateException("weights were trained at encoder layout " + layoutHash
                    + " but this encoder is " + expectLayoutHash + ". Every feature slot may have "
                    + "moved; the weights would read the wrong features and report nothing.");
        }
        if (!expectMatrixSig.isEmpty() && !matrixSig.isEmpty()
                && !matrixSig.equals(expectMatrixSig)) {
            throw new IllegalStateException("weights address card-embedding matrix " + matrixSig
                    + " but the loaded card index is " + expectMatrixSig + ". Card rows would "
                    + "resolve to different cards.");
        }
    }

    /**
     * A digest of NAMES, SHAPES and VALUES, matching tools/export_weights.py's `manifest`.
     *
     * <p>Shapes alone would pass a loader that read the right dimensions and the wrong bytes --
     * a byte order slip, a stride error -- which is the only interesting way this can fail. So the
     * values are hashed too, and the two sides are compared on the number rather than on trust.
     */
    String manifest() {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            for (Map.Entry<String, float[]> e : data.entrySet()) {
                md.update(e.getKey().getBytes(StandardCharsets.UTF_8));
                int[] dims = shapes.get(e.getKey());
                // Dims as little-endian int32, matching the exporter. An earlier version built a
                // Python-style tuple string here and got "(512, )" against Python's "(512,)" --
                // a formatting difference that reported itself as a data mismatch.
                byte[] db = new byte[dims.length * 4];
                for (int i = 0; i < dims.length; i++) {
                    int d = dims[i];
                    db[i * 4] = (byte) d;
                    db[i * 4 + 1] = (byte) (d >>> 8);
                    db[i * 4 + 2] = (byte) (d >>> 16);
                    db[i * 4 + 3] = (byte) (d >>> 24);
                }
                md.update(db);
                byte[] buf = new byte[e.getValue().length * 4];
                int p = 0;
                for (float v : e.getValue()) {
                    int bits = Float.floatToRawIntBits(v);
                    buf[p++] = (byte) (bits);
                    buf[p++] = (byte) (bits >>> 8);
                    buf[p++] = (byte) (bits >>> 16);
                    buf[p++] = (byte) (bits >>> 24);
                }
                md.update(buf);
            }
            StringBuilder hex = new StringBuilder();
            for (byte b : md.digest()) {
                hex.append(String.format("%02x", b));
            }
            return hex.substring(0, 16);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * {@code java -cp ... forge.azbridge.Weights <weights.bin> [expected-manifest]}.
     *
     * <p>Exists so the loader can be PROVEN to read what PyTorch wrote, before any arithmetic
     * depends on it. Comparing the manifest catches the failures a shape check cannot: byte order,
     * stride, a truncated read.
     */
    public static void main(String[] args) throws IOException {
        if (args.length < 1) {
            System.err.println("usage: Weights <weights.bin> [expected-manifest]");
            System.exit(2);
        }
        Weights w = load(Paths.get(args[0]));
        String got = w.manifest();
        System.out.println("tensors " + w.names().size() + "  layout " + w.layoutHash()
                + "  matrix " + w.matrixSig() + "  manifest " + got);
        if (args.length >= 2 && !args[1].equals(got)) {
            System.err.println("MANIFEST MISMATCH: python wrote " + args[1] + ", java read " + got
                    + ". The loader is not reading what the exporter wrote -- suspect byte order "
                    + "or a stride, not the model.");
            System.exit(1);
        }
    }
}
