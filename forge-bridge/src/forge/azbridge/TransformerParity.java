package forge.azbridge;

import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Does the Java TransformerEncoder compute what torch's does, on the exact layer DraftNet builds?
 *
 * <p>Same contract as {@link SetPoolParity}: real torch weights, real inputs, torch's own outputs,
 * and planted defects proving the check bites. The defects here are the four non-default settings,
 * because each one runs happily and computes a different function:
 * {@code post_norm}, {@code relu}, {@code final_norm}, {@code one_layer}.
 *
 * <pre>
 *   magic "AZTE", int32 nCases
 *   per case: int32 dModel, nHeads, nTokens, nLayers
 *             per layer: in_w[3d*d] in_b[3d] out_w[d*d] out_b[d]
 *                        l1_w[2d*d] l1_b[2d] l2_w[d*2d] l2_b[d]
 *                        n1_w[d] n1_b[d] n2_w[d] n2_b[d]
 *             x[n*d], expected[n*d]
 * </pre>
 */
public final class TransformerParity {
    private TransformerParity() {}

    public static void main(String[] args) throws Exception {
        final ToolArgs ta = ToolArgs.parse("transformerparity", args, "defect");
        final String path = ta.positional().isEmpty() ? "data/az/transformer_cases.bin" : ta.positional().get(0);
        final String defect = ta.str("defect", "");
        System.out.println(ta.describe());
        final ByteBuffer bb = ByteBuffer.wrap(new FileInputStream(path).readAllBytes())
                .order(ByteOrder.LITTLE_ENDIAN);
        final byte[] magic = new byte[4];
        bb.get(magic);
        if (!new String(magic).equals("AZTE")) {
            throw new IllegalStateException("bad magic: " + new String(magic));
        }
        final int nCases = bb.getInt();
        System.out.printf("TransformerEncoder parity: %d cases from %s%s%n", nCases, path,
                defect.isEmpty() ? "" : "   DEFECT=" + defect);

        double worst = 0.0;
        for (int c = 0; c < nCases; c++) {
            final int d = bb.getInt();
            final int h = bb.getInt();
            final int n = bb.getInt();
            int nL = bb.getInt();
            final int ff = 2 * d;
            final TransformerEnc.Layer[] layers = new TransformerEnc.Layer[nL];
            for (int l = 0; l < nL; l++) {
                layers[l] = new TransformerEnc.Layer(d, h, ff,
                        read(bb, 3 * d * d), read(bb, 3 * d), read(bb, d * d), read(bb, d),
                        read(bb, ff * d), read(bb, ff), read(bb, d * ff), read(bb, d),
                        read(bb, d), read(bb, d), read(bb, d), read(bb, d));
            }
            final float[] x = read(bb, n * d);
            final float[] expected = read(bb, n * d);

            TransformerEnc.Layer[] use = layers;
            if ("one_layer".equals(defect) && nL > 1) {
                use = new TransformerEnc.Layer[] {layers[0]};
            }
            final TransformerEnc enc = new TransformerEnc(use);
            final TransformerEnc.Scratch s = new TransformerEnc.Scratch(d, ff, Math.max(1, n));
            final float[] got = x.clone();
            enc.apply(got, n, s);
            if ("final_norm".equals(defect)) {
                // A final LayerNorm exists only when TransformerEncoder is given norm=; adding one
                // is the natural mistake and it is silent.
                final float[] ones = new float[d];
                final float[] zeros = new float[d];
                java.util.Arrays.fill(ones, 1f);
                final float[] tmp = new float[d];
                for (int t = 0; t < n; t++) {
                    System.arraycopy(got, t * d, tmp, 0, d);
                    SetPool.layerNorm(tmp, ones, zeros, tmp, d);
                    System.arraycopy(tmp, 0, got, t * d, d);
                }
            }

            double diff = 0.0;
            for (int i = 0; i < n * d; i++) {
                diff = Math.max(diff, Math.abs(got[i] - expected[i]));
            }
            worst = Math.max(worst, diff);
            System.out.printf("  case %d: d=%d heads=%d tokens=%-3d layers=%d  max|diff| = %.3e%n",
                    c, d, h, n, nL, diff);
        }
        System.out.printf("%nWORST max|diff| across all cases: %.3e%n", worst);
        if (worst > 1e-4) {
            System.out.println("PARITY FAILED -- the Java encoder is not computing torch's function.");
            System.exit(1);
        }
        System.out.println("parity OK");
    }

    private static float[] read(ByteBuffer bb, int n) {
        final float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = bb.getFloat();
        }
        return a;
    }
}
