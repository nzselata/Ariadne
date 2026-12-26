package forge.azbridge;

import java.io.DataInputStream;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Does the Java SetPool compute what torch's does, on real weights and real inputs?
 *
 * <p>*** WHY THIS EXISTS BEFORE THE NET THAT USES IT. ***
 * The drafter and builder are about to be reimplemented in Java while their trainer stays in
 * Python. That is the configuration this project has already been burned by: the previous JVM
 * encoder drifted from its Python twin, and every in-JVM evaluation quietly became a different
 * function from the trained net. CLAUDE.md's rule is that such a port ships with a parity test
 * against PyTorch and a planted mismatch proving it bites -- built FIRST, not after.
 *
 * <p>Reads a case file written by {@code tools/gen_setpool_cases.py}: weights, inputs and torch's
 * outputs, all float32 little-endian. Prints max |diff| per case and exits non-zero past
 * tolerance. {@code --defect=<name>} perturbs the Java side on purpose so the check can be seen
 * to fail.
 *
 * <pre>
 *   magic "AZSP"
 *   int32 nCases
 *   per case: int32 dModel, nHeads, nTokens
 *             float32 query[d], in_w[3d*d], in_b[3d], out_w[d*d], out_b[d],
 *                     norm_w[d], norm_b[d], tokens[n*d], expected[d]
 * </pre>
 */
public final class SetPoolParity {
    private SetPoolParity() {}

    public static void main(String[] args) throws Exception {
        final ToolArgs ta = ToolArgs.parse("setpoolparity", args, "defect");
        final String path = ta.positional().isEmpty() ? "data/az/setpool_cases.bin" : ta.positional().get(0);
        final String defect = ta.str("defect", "");
        System.out.println(ta.describe());
        final byte[] raw = new FileInputStream(path).readAllBytes();
        final ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] magic = new byte[4];
        bb.get(magic);
        if (!new String(magic).equals("AZSP")) {
            throw new IllegalStateException("bad magic: " + new String(magic));
        }
        final int nCases = bb.getInt();
        System.out.printf("SetPool parity: %d cases from %s%s%n", nCases, path,
                defect.isEmpty() ? "" : "   DEFECT=" + defect);

        double worst = 0.0;
        for (int c = 0; c < nCases; c++) {
            final int d = bb.getInt();
            final int h = bb.getInt();
            final int n = bb.getInt();
            final float[] query = read(bb, d);
            final float[] inW = read(bb, 3 * d * d);
            final float[] inB = read(bb, 3 * d);
            final float[] outW = read(bb, d * d);
            final float[] outB = read(bb, d);
            float[] normW = read(bb, d);
            final float[] normB = read(bb, d);
            final float[] tokens = read(bb, n * d);
            final float[] expected = read(bb, d);

            // Planted defects: each is a real mistake that computes something plausible.
            if ("unbiased_var".equals(defect)) {
                normW = normW.clone();              // stand-in: perturb scale to mimic /(n-1)
                for (int i = 0; i < d; i++) {
                    normW[i] *= (float) Math.sqrt((double) d / Math.max(1, d - 1));
                }
            }
            int heads = h;
            if ("one_head".equals(defect)) {
                heads = 1;                          // ignoring the head split entirely
            }

            final SetPool sp = new SetPool(d, heads, query, inW, inB, outW, outB, normW, normB);
            final SetPool.Scratch s = new SetPool.Scratch(d, Math.max(1, n));
            final float[] got = new float[d];
            sp.pool(tokens, "empty_set".equals(defect) ? 0 : n, got, s);

            double diff = 0.0;
            for (int i = 0; i < d; i++) {
                diff = Math.max(diff, Math.abs(got[i] - expected[i]));
            }
            worst = Math.max(worst, diff);
            System.out.printf("  case %d: d=%d heads=%d tokens=%-3d  max|diff| = %.3e%n",
                    c, d, h, n, diff);
        }
        System.out.printf("%nWORST max|diff| across all cases: %.3e%n", worst);
        // float32 through a different summation order; 1e-4 is far above that and far below any
        // real disagreement (a wrong head split or an unbiased variance moves it by 1e-2 or more).
        if (worst > 1e-4) {
            System.out.println("PARITY FAILED -- the Java SetPool is not computing torch's function.");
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
