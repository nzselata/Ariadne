package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

/**
 * Which of the mana teacher's options a constructed deck plays: the twin of {@code tools.mana_option_net.ManaOptionNet},
 * read from the AZO1 blob it exports. logit(option) = wq x x[Q_FEAT] + l1(gelu(l0(x))), x the option's features
 * ({@link NetBuilder#manaOptionFeatures}, the only place they are computed: the trainer reads them from the corpus).
 */
final class ManaOptionNet {
    private static final String MAGIC = "AZO1";
    /** The feature width NetBuilder writes; a blob of another width is refused (it was trained on other features). */
    static final int N_FEAT = 14;

    final String signature;
    private final int hidden;
    private final int qFeat;
    private final float wq;
    private final float[] l0w;
    private final float[] l0b;
    private final float[] l1w;
    private final float l1b;

    private ManaOptionNet(String sig, int hidden, int qFeat, Map<String, float[]> t) {
        this.signature = sig;
        this.hidden = hidden;
        this.qFeat = qFeat;
        this.wq = t.get("wq")[0];
        this.l0w = t.get("l0.weight");
        this.l0b = t.get("l0.bias");
        this.l1w = t.get("l1.weight");
        this.l1b = t.get("l1.bias")[0];
        if (l0w.length != hidden * N_FEAT || l0b.length != hidden || l1w.length != hidden) {
            throw new IllegalStateException("mana option net shapes do not match " + N_FEAT + " features x " + hidden);
        }
    }

    static ManaOptionNet load(Path file) throws IOException {
        final ByteBuffer bb = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] m = new byte[4];
        bb.get(m);
        if (!new String(m, StandardCharsets.US_ASCII).equals(MAGIC)) {
            throw new IOException("not an AZO1 mana option net: " + file);
        }
        final String sig = pstr(bb);
        final int nFeat = bb.getInt();
        final int hidden = bb.getInt();
        final int qFeat = bb.getInt();
        if (nFeat != N_FEAT) {
            throw new IOException(file + " was trained on " + nFeat + " option features; NetBuilder writes " + N_FEAT);
        }
        final int from = bb.position() + 4;
        final int n = bb.getInt();
        final Map<String, float[]> t = new HashMap<>();
        for (int i = 0; i < n; i++) {
            final String name = pstr(bb);
            final int nd = bb.getInt();
            int count = 1;
            for (int d = 0; d < nd; d++) {
                count *= bb.getInt();
            }
            final float[] a = new float[count];
            for (int k = 0; k < count; k++) {
                a[k] = bb.getFloat();
            }
            t.put(name, a);
        }
        try {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            md.update(bb.array(), from, bb.position() - from);
            final StringBuilder sb = new StringBuilder();
            for (byte x : md.digest()) {
                sb.append(String.format("%02x", x));
            }
            if (!sb.substring(0, 16).equals(sig)) {
                throw new IOException(file + ": signature " + sig + ", weights hash to " + sb.substring(0, 16));
            }
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("no SHA-256", e);
        }
        if (bb.remaining() != 0) {
            throw new IOException(bb.remaining() + " unread bytes in " + file);
        }
        if (t.size() != 5) {
            throw new IOException(file + " has " + t.size() + " tensors, expected wq, l0.{weight,bias}, l1.{weight,bias}");
        }
        return new ManaOptionNet(sig, hidden, qFeat, t);
    }

    /** One option's logit from its features. */
    double logit(float[] x) {
        double o = l1b + wq * x[qFeat];
        for (int i = 0; i < hidden; i++) {
            double a = l0b[i];
            for (int k = 0; k < N_FEAT; k++) {
                a += l0w[i * N_FEAT + k] * x[k];
            }
            o += l1w[i] * Linalg.geluExact(a);
        }
        return o;
    }

    private static String pstr(ByteBuffer bb) {
        final byte[] b = new byte[bb.getInt()];
        bb.get(b);
        return new String(b, StandardCharsets.UTF_8);
    }
}
