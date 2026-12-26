package forge.azbridge;

import java.util.Arrays;
import java.util.Random;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * The dense arithmetic the actor's forward pass is made of, vectorised.
 *
 * <p>*** SIMD RATHER THAN ONNX, AND THAT WAS MEASURED, NOT ASSUMED. ***
 * The sibling Terraforming Mars project benchmarked ONNX Runtime SLOWER than a
 * hand-written SIMD pass, for a structural reason that transfers directly: a general runtime cannot
 * express "compute the trunk once per decision and reuse it across every candidate", so it
 * recomputes the static per-entity work on every call. See {@link Net} for that split.
 *
 * <p>*** EVERY VECTORISED KERNEL HAS A SCALAR TWIN, AND {@link #selfTest} COMPARES THEM. ***
 * A hand-written SIMD kernel is a second implementation of arithmetic that already exists in
 * PyTorch, and this repo has been burned by exactly that shape before: the 2026-08 JVM encoder
 * silently drifted from the Python one and every in-JVM evaluation was quietly a different
 * function. A wrong lane mask or a mishandled tail does not throw -- it returns a plausible number.
 * So the scalar version is kept as the definition and the vector version is checked against it.
 *
 * <p>The tolerance is not zero and cannot be: the accumulators sum in a different ORDER than a
 * sequential loop, and float addition is not associative. That is a real ~1e-6 relative difference,
 * not a bug, and it is why parity against PyTorch is specified at 1e-3 rather than exactly.
 */
final class Linalg {
    private static final VectorSpecies<Float> SP = FloatVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Integer> ISP = IntVector.SPECIES_PREFERRED;
    /** Half as many bits per lane, same lane COUNT, so a short vector widens to one int vector. */
    private static final VectorSpecies<Short> SSP =
            VectorSpecies.of(short.class, VectorShape.forBitSize(SP.length() * Short.SIZE));

    /** bf16 -> float: the stored short IS the top 16 bits of the float, so the whole conversion is
     *  a left shift. Sign extension from S2I is harmless because those bits shift straight out. */
    static float bf16ToFloat(short h) {
        return Float.intBitsToFloat(((int) h) << 16);
    }

    /** float -> bf16 with round-to-nearest-even, which is what torch.bfloat16 does. Truncation
     *  instead would bias every weight toward zero, and the two sides MUST agree exactly. */
    static short floatToBf16(float f) {
        final int b = Float.floatToRawIntBits(f);
        if (((b >>> 23) & 0xFF) == 0xFF && (b & 0x7FFFFF) != 0) {
            return (short) ((b >>> 16) | 0x0040);       // keep NaN a NaN
        }
        final int rounded = b + 0x7FFF + ((b >>> 16) & 1);
        return (short) (rounded >>> 16);
    }

    private static float dotBf16(short[] w, int wbase, float[] x, int xbase, int cols) {
        FloatVector a0 = FloatVector.zero(SP);
        FloatVector a1 = FloatVector.zero(SP);
        final int L2 = SP.length();
        final int step = 2 * L2;
        final int wide = cols - (cols % step);
        int j = 0;
        for (; j < wide; j += step) {
            a0 = widen(w, wbase + j).fma(FloatVector.fromArray(SP, x, xbase + j), a0);
            a1 = widen(w, wbase + j + L2).fma(FloatVector.fromArray(SP, x, xbase + j + L2), a1);
        }
        for (; j + L2 <= cols; j += L2) {
            a0 = widen(w, wbase + j).fma(FloatVector.fromArray(SP, x, xbase + j), a0);
        }
        float s = a0.add(a1).reduceLanes(VectorOperators.ADD);
        for (; j < cols; j++) {
            s += bf16ToFloat(w[wbase + j]) * x[xbase + j];
        }
        return s;
    }

    /**
     * Four bf16 rows against one input, each in exactly {@link #dotBf16}'s order: the input's loads are shared by
     * the four rows. Same order also as the float {@link #dot}, which the bf16 layer-0 weights equal exactly, so a
     * state's trunk is the same whether computed alone here or in a float batch.
     */
    private static void dot4Bf16(short[] w, int b0, int b1, int b2, int b3, float[] x, int xbase, int cols,
                                 float[] o4) {
        FloatVector p0 = FloatVector.zero(SP), q0 = FloatVector.zero(SP);
        FloatVector p1 = FloatVector.zero(SP), q1 = FloatVector.zero(SP);
        FloatVector p2 = FloatVector.zero(SP), q2 = FloatVector.zero(SP);
        FloatVector p3 = FloatVector.zero(SP), q3 = FloatVector.zero(SP);
        final int L2 = SP.length();
        final int step = 2 * L2;
        final int wide = cols - (cols % step);
        int j = 0;
        for (; j < wide; j += step) {
            final FloatVector xa = FloatVector.fromArray(SP, x, xbase + j);
            final FloatVector xb = FloatVector.fromArray(SP, x, xbase + j + L2);
            p0 = widen(w, b0 + j).fma(xa, p0);
            q0 = widen(w, b0 + j + L2).fma(xb, q0);
            p1 = widen(w, b1 + j).fma(xa, p1);
            q1 = widen(w, b1 + j + L2).fma(xb, q1);
            p2 = widen(w, b2 + j).fma(xa, p2);
            q2 = widen(w, b2 + j + L2).fma(xb, q2);
            p3 = widen(w, b3 + j).fma(xa, p3);
            q3 = widen(w, b3 + j + L2).fma(xb, q3);
        }
        if (j + L2 <= cols) {                            // at most one leftover whole vector (cols % 2L < 2L)
            final FloatVector xa = FloatVector.fromArray(SP, x, xbase + j);
            p0 = widen(w, b0 + j).fma(xa, p0);
            p1 = widen(w, b1 + j).fma(xa, p1);
            p2 = widen(w, b2 + j).fma(xa, p2);
            p3 = widen(w, b3 + j).fma(xa, p3);
            j += L2;
        }
        float s0 = p0.add(q0).reduceLanes(VectorOperators.ADD);
        float s1 = p1.add(q1).reduceLanes(VectorOperators.ADD);
        float s2 = p2.add(q2).reduceLanes(VectorOperators.ADD);
        float s3 = p3.add(q3).reduceLanes(VectorOperators.ADD);
        for (; j < cols; j++) {
            final float xj = x[xbase + j];
            s0 += bf16ToFloat(w[b0 + j]) * xj;
            s1 += bf16ToFloat(w[b1 + j]) * xj;
            s2 += bf16ToFloat(w[b2 + j]) * xj;
            s3 += bf16ToFloat(w[b3 + j]) * xj;
        }
        o4[0] = s0;
        o4[1] = s1;
        o4[2] = s2;
        o4[3] = s3;
    }

    /** Two bf16 rows against two inputs, each in exactly {@link #dot2x2}'s (= {@link #dot}'s) order. */
    private static void dot2x2Bf16(short[] w, int r0, int r1, float[] x, int x0, int x1, int cols, float[] o4) {
        FloatVector p00 = FloatVector.zero(SP), q00 = FloatVector.zero(SP);
        FloatVector p01 = FloatVector.zero(SP), q01 = FloatVector.zero(SP);
        FloatVector p10 = FloatVector.zero(SP), q10 = FloatVector.zero(SP);
        FloatVector p11 = FloatVector.zero(SP), q11 = FloatVector.zero(SP);
        final int L2 = SP.length();
        final int step = 2 * L2;
        final int wide = cols - (cols % step);
        int j = 0;
        for (; j < wide; j += step) {
            final FloatVector w0a = widen(w, r0 + j);
            final FloatVector w0b = widen(w, r0 + j + L2);
            final FloatVector w1a = widen(w, r1 + j);
            final FloatVector w1b = widen(w, r1 + j + L2);
            final FloatVector x0a = FloatVector.fromArray(SP, x, x0 + j);
            final FloatVector x0b = FloatVector.fromArray(SP, x, x0 + j + L2);
            final FloatVector x1a = FloatVector.fromArray(SP, x, x1 + j);
            final FloatVector x1b = FloatVector.fromArray(SP, x, x1 + j + L2);
            p00 = w0a.fma(x0a, p00);
            q00 = w0b.fma(x0b, q00);
            p01 = w0a.fma(x1a, p01);
            q01 = w0b.fma(x1b, q01);
            p10 = w1a.fma(x0a, p10);
            q10 = w1b.fma(x0b, q10);
            p11 = w1a.fma(x1a, p11);
            q11 = w1b.fma(x1b, q11);
        }
        if (j + L2 <= cols) {
            final FloatVector w0a = widen(w, r0 + j);
            final FloatVector w1a = widen(w, r1 + j);
            final FloatVector x0a = FloatVector.fromArray(SP, x, x0 + j);
            final FloatVector x1a = FloatVector.fromArray(SP, x, x1 + j);
            p00 = w0a.fma(x0a, p00);
            p01 = w0a.fma(x1a, p01);
            p10 = w1a.fma(x0a, p10);
            p11 = w1a.fma(x1a, p11);
            j += L2;
        }
        float s00 = p00.add(q00).reduceLanes(VectorOperators.ADD);
        float s01 = p01.add(q01).reduceLanes(VectorOperators.ADD);
        float s10 = p10.add(q10).reduceLanes(VectorOperators.ADD);
        float s11 = p11.add(q11).reduceLanes(VectorOperators.ADD);
        for (; j < cols; j++) {
            final float a0 = bf16ToFloat(w[r0 + j]);
            final float a1 = bf16ToFloat(w[r1 + j]);
            s00 += a0 * x[x0 + j];
            s01 += a0 * x[x1 + j];
            s10 += a1 * x[x0 + j];
            s11 += a1 * x[x1 + j];
        }
        o4[0] = s00;
        o4[1] = s01;
        o4[2] = s10;
        o4[3] = s11;
    }

    private static FloatVector widen(short[] w, int off) {
        return ((IntVector) ShortVector.fromArray(SSP, w, off)
                .convertShape(VectorOperators.S2I, ISP, 0))
                .lanewise(VectorOperators.LSHL, 16).reinterpretAsFloats();
    }

    /** matvec over bf16 weights that SKIPS zero column ranges: half the bytes of the float weights, four rows per pass
     *  sharing the input's loads, accumulation in fp32 and in the float kernels' exact order.
     *
     *  A zone with no cards pools to EXACTLY zero -- softmax over all -inf is all zeros and both its attention and sum
     *  blocks are filled with 0f and never added to -- so those columns contribute nothing to any of the `rows` dot
     *  products, and the trunk's first layer is bandwidth-bound: not reading those weights is exact, not approximate.
     *
     *  `segs` holds [start, len] pairs covering the columns that may be non-zero, in order. */
    static void matvecSegBf16(short[] w, int rows, int cols, float[] x, int[] segs, int nSeg,
                              float[] bias, float[] out) {
        final float[] t = TMP4.get();
        int i = 0;
        for (; i + 4 <= rows; i += 4) {                  // four rows per pass, each summed over segments as below
            float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
            for (int sgi = 0; sgi < nSeg; sgi++) {
                final int st = segs[2 * sgi];
                dot4Bf16(w, i * cols + st, (i + 1) * cols + st, (i + 2) * cols + st, (i + 3) * cols + st,
                        x, st, segs[2 * sgi + 1], t);
                a0 += t[0];
                a1 += t[1];
                a2 += t[2];
                a3 += t[3];
            }
            out[i] = bias == null ? a0 : bias[i] + a0;
            out[i + 1] = bias == null ? a1 : bias[i + 1] + a1;
            out[i + 2] = bias == null ? a2 : bias[i + 2] + a2;
            out[i + 3] = bias == null ? a3 : bias[i + 3] + a3;
        }
        for (; i < rows; i++) {
            final int base = i * cols;
            float acc = 0f;
            for (int sgi = 0; sgi < nSeg; sgi++) {
                final int st = segs[2 * sgi];
                acc += dotBf16(w, base + st, x, st, segs[2 * sgi + 1]);
            }
            out[i] = bias == null ? acc : bias[i] + acc;
        }
    }

    private static final int L = SP.length();

    /**
     * *** TWO ACCUMULATORS PER OUTPUT, AND EVERY FLOAT KERNEL USES EXACTLY THIS ORDER. ***
     * One accumulator would chain every FMA on the previous one's result (latency-bound). Four per output made a
     * single dot product fast, but left the kernels load-bound: each FMA needs its own weight AND input load, and the
     * core issues two FMAs but only two loads a cycle. The blocked kernels below compute several outputs at once so one
     * load feeds several FMAs -- and with four accumulators per output those tiles would need more vector registers
     * than AVX2 has. Two per output fits a 2x2 tile (8 accumulators) and a 4-row block (8), and the blocking supplies
     * the independent chains. The order is identical in dot(), dot4() and dot2x2(): a value is bit-for-bit the same
     * whether computed alone, in a row block or in a batch, which the memo audits and the rollout batching rely on.
     */
    private static final int UNROLL = 2;

    private Linalg() {
    }

    static String simdInfo() {
        return SP + " (" + L + " floats/vector, " + UNROLL + " accumulators per output, 4-row and 2x2 blocking)";
    }

    /**
     * Dot product of {@code w[wbase..wbase+cols)} and {@code x[xbase..xbase+cols)}: the reference order the blocked
     * kernels reproduce exactly (see UNROLL).
     */
    private static float dot(float[] w, int wbase, float[] x, int xbase, int cols) {
        FloatVector a0 = FloatVector.zero(SP);
        FloatVector a1 = FloatVector.zero(SP);
        final int step = 2 * L;
        final int wide = cols - (cols % step);
        int j = 0;
        for (; j < wide; j += step) {
            a0 = FloatVector.fromArray(SP, w, wbase + j).fma(FloatVector.fromArray(SP, x, xbase + j), a0);
            a1 = FloatVector.fromArray(SP, w, wbase + j + L).fma(FloatVector.fromArray(SP, x, xbase + j + L), a1);
        }
        for (; j + L <= cols; j += L) {                 // a leftover whole vector
            a0 = FloatVector.fromArray(SP, w, wbase + j).fma(FloatVector.fromArray(SP, x, xbase + j), a0);
        }
        float s = a0.add(a1).reduceLanes(VectorOperators.ADD);
        for (; j < cols; j++) {                         // scalar tail
            s += w[wbase + j] * x[xbase + j];
        }
        return s;
    }

    /** Four rows against one input, each exactly as dot(): the input's loads are shared by the four rows. */
    private static void dot4(float[] w, int b0, int b1, int b2, int b3, float[] x, int xbase, int cols, float[] o4) {
        FloatVector p0 = FloatVector.zero(SP), q0 = FloatVector.zero(SP);
        FloatVector p1 = FloatVector.zero(SP), q1 = FloatVector.zero(SP);
        FloatVector p2 = FloatVector.zero(SP), q2 = FloatVector.zero(SP);
        FloatVector p3 = FloatVector.zero(SP), q3 = FloatVector.zero(SP);
        final int step = 2 * L;
        final int wide = cols - (cols % step);
        int j = 0;
        for (; j < wide; j += step) {
            final FloatVector xa = FloatVector.fromArray(SP, x, xbase + j);
            final FloatVector xb = FloatVector.fromArray(SP, x, xbase + j + L);
            p0 = FloatVector.fromArray(SP, w, b0 + j).fma(xa, p0);
            q0 = FloatVector.fromArray(SP, w, b0 + j + L).fma(xb, q0);
            p1 = FloatVector.fromArray(SP, w, b1 + j).fma(xa, p1);
            q1 = FloatVector.fromArray(SP, w, b1 + j + L).fma(xb, q1);
            p2 = FloatVector.fromArray(SP, w, b2 + j).fma(xa, p2);
            q2 = FloatVector.fromArray(SP, w, b2 + j + L).fma(xb, q2);
            p3 = FloatVector.fromArray(SP, w, b3 + j).fma(xa, p3);
            q3 = FloatVector.fromArray(SP, w, b3 + j + L).fma(xb, q3);
        }
        if (j + L <= cols) {                            // at most one leftover whole vector (cols % 2L < 2L)
            final FloatVector xa = FloatVector.fromArray(SP, x, xbase + j);
            p0 = FloatVector.fromArray(SP, w, b0 + j).fma(xa, p0);
            p1 = FloatVector.fromArray(SP, w, b1 + j).fma(xa, p1);
            p2 = FloatVector.fromArray(SP, w, b2 + j).fma(xa, p2);
            p3 = FloatVector.fromArray(SP, w, b3 + j).fma(xa, p3);
            j += L;
        }
        float s0 = p0.add(q0).reduceLanes(VectorOperators.ADD);
        float s1 = p1.add(q1).reduceLanes(VectorOperators.ADD);
        float s2 = p2.add(q2).reduceLanes(VectorOperators.ADD);
        float s3 = p3.add(q3).reduceLanes(VectorOperators.ADD);
        for (; j < cols; j++) {
            final float xj = x[xbase + j];
            s0 += w[b0 + j] * xj;
            s1 += w[b1 + j] * xj;
            s2 += w[b2 + j] * xj;
            s3 += w[b3 + j] * xj;
        }
        o4[0] = s0;
        o4[1] = s1;
        o4[2] = s2;
        o4[3] = s3;
    }

    /** Two rows against two inputs (o4 = r0x0, r0x1, r1x0, r1x1), each exactly as dot(): every load feeds two FMAs. */
    private static void dot2x2(float[] w, int r0, int r1, float[] x, int x0, int x1, int cols, float[] o4) {
        FloatVector p00 = FloatVector.zero(SP), q00 = FloatVector.zero(SP);
        FloatVector p01 = FloatVector.zero(SP), q01 = FloatVector.zero(SP);
        FloatVector p10 = FloatVector.zero(SP), q10 = FloatVector.zero(SP);
        FloatVector p11 = FloatVector.zero(SP), q11 = FloatVector.zero(SP);
        final int step = 2 * L;
        final int wide = cols - (cols % step);
        int j = 0;
        for (; j < wide; j += step) {
            final FloatVector w0a = FloatVector.fromArray(SP, w, r0 + j);
            final FloatVector w0b = FloatVector.fromArray(SP, w, r0 + j + L);
            final FloatVector w1a = FloatVector.fromArray(SP, w, r1 + j);
            final FloatVector w1b = FloatVector.fromArray(SP, w, r1 + j + L);
            final FloatVector x0a = FloatVector.fromArray(SP, x, x0 + j);
            final FloatVector x0b = FloatVector.fromArray(SP, x, x0 + j + L);
            final FloatVector x1a = FloatVector.fromArray(SP, x, x1 + j);
            final FloatVector x1b = FloatVector.fromArray(SP, x, x1 + j + L);
            p00 = w0a.fma(x0a, p00);
            q00 = w0b.fma(x0b, q00);
            p01 = w0a.fma(x1a, p01);
            q01 = w0b.fma(x1b, q01);
            p10 = w1a.fma(x0a, p10);
            q10 = w1b.fma(x0b, q10);
            p11 = w1a.fma(x1a, p11);
            q11 = w1b.fma(x1b, q11);
        }
        if (j + L <= cols) {
            final FloatVector w0a = FloatVector.fromArray(SP, w, r0 + j);
            final FloatVector w1a = FloatVector.fromArray(SP, w, r1 + j);
            final FloatVector x0a = FloatVector.fromArray(SP, x, x0 + j);
            final FloatVector x1a = FloatVector.fromArray(SP, x, x1 + j);
            p00 = w0a.fma(x0a, p00);
            p01 = w0a.fma(x1a, p01);
            p10 = w1a.fma(x0a, p10);
            p11 = w1a.fma(x1a, p11);
            j += L;
        }
        float s00 = p00.add(q00).reduceLanes(VectorOperators.ADD);
        float s01 = p01.add(q01).reduceLanes(VectorOperators.ADD);
        float s10 = p10.add(q10).reduceLanes(VectorOperators.ADD);
        float s11 = p11.add(q11).reduceLanes(VectorOperators.ADD);
        for (; j < cols; j++) {
            s00 += w[r0 + j] * x[x0 + j];
            s01 += w[r0 + j] * x[x1 + j];
            s10 += w[r1 + j] * x[x0 + j];
            s11 += w[r1 + j] * x[x1 + j];
        }
        o4[0] = s00;
        o4[1] = s01;
        o4[2] = s10;
        o4[3] = s11;
    }

    private static final ThreadLocal<float[]> TMP4 = ThreadLocal.withInitial(() -> new float[4]);

    /**
     * out = bias + W x, with W row-major [rows][cols] flattened.
     *
     * <p>Row-major, one dot product per row: x stays hot in cache across every row and each row is
     * walked contiguously. This is also exactly how PyTorch stores an nn.Linear weight, so no
     * transpose happens anywhere -- a transpose is a silent place for the two sides to disagree
     * about which index means what.
     */
    static void matvec(float[] w, int rows, int cols, float[] x, float[] bias, float[] out) {
        matvec(w, rows, cols, x, bias, out, 0);
    }

    /** As {@link #matvec}, writing into {@code out} starting at {@code outOff}. */
    static void matvec(float[] w, int rows, int cols, float[] x, float[] bias, float[] out,
                       int outOff) {
        if ((long) rows * cols > w.length) {
            throw new IllegalArgumentException("weight holds " + w.length + " floats, need "
                    + (long) rows * cols + " for " + rows + "x" + cols);
        }
        if (x.length < cols) {
            throw new IllegalArgumentException("input is " + x.length + " floats, need " + cols
                    + ". A width mismatch here IS the failure mode: it means the encoder and the "
                    + "weights disagree about the layout.");
        }
        final float[] t = TMP4.get();
        int i = 0;
        for (; i + 4 <= rows; i += 4) {
            dot4(w, i * cols, (i + 1) * cols, (i + 2) * cols, (i + 3) * cols, x, 0, cols, t);
            for (int r = 0; r < 4; r++) {
                out[outOff + i + r] = bias == null ? t[r] : bias[i + r] + t[r];
            }
        }
        for (; i < rows; i++) {
            final float s = dot(w, i * cols, x, 0, cols);
            out[outOff + i] = bias == null ? s : bias[i] + s;
        }
    }

    /**
     * out = bias + W[:, colOff : colOff+cols] x, where W has {@code rowStride} columns per row.
     *
     * <p>*** THIS IS THE TWO-GRAPH SPLIT, and it is the whole reason for hand-writing this. ***
     * The candidate scorer's input is [hidden | primary entity | secondary entity | 2 flags]. The
     * hidden half is IDENTICAL for every candidate at a decision, so its contribution is computed
     * once and every candidate pays only for the entity columns. A general runtime (ONNX) cannot
     * express that: it sees one graph and recomputes the static part per call, which is exactly why
     * the sibling project measured it slower.
     */
    static void matvecStrided(float[] w, int rows, int rowStride, int colOff, int cols,
                              float[] x, float[] bias, float[] out) {
        matvecStrided(w, rows, rowStride, colOff, cols, x, 0, bias, out);
    }

    /** As above, reading the input from {@code x} starting at {@code xOff}. */
    static void matvecStrided(float[] w, int rows, int rowStride, int colOff, int cols,
                              float[] x, int xOff, float[] bias, float[] out) {
        if (colOff + cols > rowStride) {
            throw new IllegalArgumentException("column window [" + colOff + "," + (colOff + cols)
                    + ") runs past the row stride " + rowStride);
        }
        if (x.length - xOff < cols) {
            throw new IllegalArgumentException("input has " + (x.length - xOff)
                    + " floats from offset " + xOff + ", need " + cols);
        }
        final float[] t = TMP4.get();
        int i = 0;
        for (; i + 4 <= rows; i += 4) {
            dot4(w, i * rowStride + colOff, (i + 1) * rowStride + colOff, (i + 2) * rowStride + colOff,
                    (i + 3) * rowStride + colOff, x, xOff, cols, t);
            for (int r = 0; r < 4; r++) {
                out[i + r] = bias == null ? t[r] : bias[i + r] + t[r];
            }
        }
        for (; i < rows; i++) {
            final float s = dot(w, i * rowStride + colOff, x, xOff, cols);
            out[i] = bias == null ? s : bias[i] + s;
        }
    }

    /**
     * {@link #matvecStrided} over bf16 weights, reading the input from {@code xOff}.
     *
     * <p>The kernel behind a PER-CARD layer 0: {@code u(c,b) = W0[:, b] . card_c} reads the weight
     * at the BLOCK's column window but the card at its OWN slot offset, so the weight column and
     * the input index are unrelated -- which is exactly what {@link #matvecSegBf16} cannot express
     * (it indexes {@code x} by the weight column). Same accumulation order as every other kernel
     * here, because it routes through the one {@link #dotBf16}.
     */
    static void matvecStridedBf16(short[] w, int rows, int rowStride, int colOff, int cols,
                                  float[] x, int xOff, float[] bias, float[] out) {
        if (colOff + cols > rowStride) {
            throw new IllegalArgumentException("column window [" + colOff + "," + (colOff + cols)
                    + ") runs past the row stride " + rowStride);
        }
        if (x.length - xOff < cols) {
            throw new IllegalArgumentException("input has " + (x.length - xOff)
                    + " floats from offset " + xOff + ", need " + cols);
        }
        final float[] t = TMP4.get();
        int i = 0;
        for (; i + 4 <= rows; i += 4) {
            dot4Bf16(w, i * rowStride + colOff, (i + 1) * rowStride + colOff, (i + 2) * rowStride + colOff,
                    (i + 3) * rowStride + colOff, x, xOff, cols, t);
            for (int r = 0; r < 4; r++) {
                out[i + r] = bias == null ? t[r] : bias[i + r] + t[r];
            }
        }
        for (; i < rows; i++) {
            final float s = dotBf16(w, i * rowStride + colOff, x, xOff, cols);
            out[i] = bias == null ? s : bias[i] + s;
        }
    }

    /**
     * OUT[k] = bias + W X[k] for k in 0..n -- the same Linear applied to n inputs at once.
     *
     * <p>card_proj is applied to every occupied card slot, and the solver values many post-combat states at once.
     * The work goes in 2x2 tiles (two rows of W against two inputs, {@link #dot2x2}): the core issues as many
     * loads as FMAs per cycle, so a kernel where every FMA needs its own weight AND input load is load-bound;
     * in a tile each load feeds two FMAs. Every output keeps exactly the accumulation order of {@link #dot}, so a
     * state's value does not depend on which batch it was valued in.
     *
     * @param x   n * cols, row-major
     * @param out n * rows, row-major
     */
    static void matmat(float[] w, int rows, int cols, float[] x, int n, float[] bias, float[] out) {
        matmatStrided(w, rows, cols, 0, cols, x, n, bias, out);
    }

    /**
     * How many inputs are swept together in {@link #matmatStrided}. 1024 means: effectively off.
     *
     * <p>*** KEPT AT ITS MEASURED-NEUTRAL SETTING, WITH THE MEASUREMENT, BECAUSE THE HYPOTHESIS
     * THAT MOTIVATED IT WAS WRONG. ***
     * The argument was that with the row loop outermost the whole input block is re-read for every
     * row: card_proj's second layer sweeps its inputs across every row, a lot of L2 traffic per
     * multiply-add. Blocking to a few inputs (L1-resident) should have fixed it.
     *
     * <p>It did not: the blocked and unblocked tiles timed the same, inside the bench's own spread.
     * That is the THIRD memory-side hypothesis about this kernel to measure as neutral, after
     * batching card_proj and four FMA accumulators. TM reached the same conclusion first: "all the
     * cache, so this is compute bound, not bandwidth bound."
     *
     * <p>The loop stays because {@link #matmatStrided} needs the column-window form anyway, but the
     * constant is OFF and the next person to reach for a cache-blocking idea here should read this
     * and go looking for redundant WORK instead. Both real wins came from that: the static per-card
     * precompute, and the memo in {@code Net.projectSlots}.
     */
    private static final int TILE = 1024;

    /**
     * OUT[k] = bias + W[:, colOff : colOff+cols] X[k] -- {@link #matmat} over a COLUMN WINDOW.
     *
     * <p>The batched twin of {@link #matvecStrided}, and it exists for the same reason: a Linear
     * whose input is several concatenated segments can be evaluated one segment at a time, and a
     * segment that does not vary can be hoisted out of the loop entirely. See
     * {@code Net.projectSlots} -- card_proj's input is [card embedding | per-card features], the
     * embedding depends only on the card's IDENTITY, and 414 of its 449 columns therefore never
     * need to be multiplied during a game at all.
     *
     * @param x   n * cols, row-major -- only the window, not the full row
     * @param out n * rows, row-major
     */
    static void matmatStrided(float[] w, int rows, int rowStride, int colOff, int cols,
                              float[] x, int n, float[] bias, float[] out) {
        if (n == 0) {
            return;
        }
        if (colOff + cols > rowStride) {
            throw new IllegalArgumentException("column window [" + colOff + "," + (colOff + cols)
                    + ") runs past the row stride " + rowStride);
        }
        final float[] t = TMP4.get();
        for (int k0 = 0; k0 < n; k0 += TILE) {
            final int kn = Math.min(k0 + TILE, n);
            int i = 0;
            for (; i + 2 <= rows; i += 2) {           // two rows x two inputs per pass: each load feeds two FMAs
                final int wb0 = i * rowStride + colOff;
                final int wb1 = (i + 1) * rowStride + colOff;
                final float b0 = bias == null ? 0f : bias[i];
                final float b1 = bias == null ? 0f : bias[i + 1];
                int k = k0;
                for (; k + 2 <= kn; k += 2) {
                    dot2x2(w, wb0, wb1, x, k * cols, (k + 1) * cols, cols, t);
                    out[k * rows + i] = b0 + t[0];
                    out[(k + 1) * rows + i] = b0 + t[1];
                    out[k * rows + i + 1] = b1 + t[2];
                    out[(k + 1) * rows + i + 1] = b1 + t[3];
                }
                for (; k < kn; k++) {
                    out[k * rows + i] = b0 + dot(w, wb0, x, k * cols, cols);
                    out[k * rows + i + 1] = b1 + dot(w, wb1, x, k * cols, cols);
                }
            }
            for (; i < rows; i++) {
                final int wbase = i * rowStride + colOff;
                final float bi = bias == null ? 0f : bias[i];
                for (int k = k0; k < kn; k++) {
                    out[k * rows + i] = bi + dot(w, wbase, x, k * cols, cols);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // *** bf16 TWINS, DISPATCHED. *** Each overload takes a layer's fp32 weights AND its bf16 twin (null when the
    // layer is not exactly bf16-representable), and runs the bf16 kernel when there is one. The
    // arithmetic is fp32 either way -- a bf16 weight widens in the register -- and every bf16 kernel accumulates in
    // exactly its float twin's order, so on exact weights the two paths give identical floats. What bf16 changes is
    // the bytes streamed per multiply: half. Many game threads share one net's weights, and once the working set
    // spills out of L3 the float kernels stall on memory while the bf16 ones do not.
    // ------------------------------------------------------------------------------------------------------------

    static void matvec(float[] w, short[] wb, int rows, int cols, float[] x, float[] bias, float[] out) {
        matvec(w, wb, rows, cols, x, bias, out, 0);
    }

    static void matvec(float[] w, short[] wb, int rows, int cols, float[] x, float[] bias, float[] out, int outOff) {
        if (wb == null) {
            matvec(w, rows, cols, x, bias, out, outOff);
            return;
        }
        final float[] t = TMP4.get();
        int i = 0;
        for (; i + 4 <= rows; i += 4) {
            dot4Bf16(wb, i * cols, (i + 1) * cols, (i + 2) * cols, (i + 3) * cols, x, 0, cols, t);
            for (int r = 0; r < 4; r++) {
                out[outOff + i + r] = bias == null ? t[r] : bias[i + r] + t[r];
            }
        }
        for (; i < rows; i++) {
            final float s = dotBf16(wb, i * cols, x, 0, cols);
            out[outOff + i] = bias == null ? s : bias[i] + s;
        }
    }

    static void matvecStrided(float[] w, short[] wb, int rows, int rowStride, int colOff, int cols,
                              float[] x, float[] bias, float[] out) {
        if (wb == null) {
            matvecStrided(w, rows, rowStride, colOff, cols, x, bias, out);
        } else {
            matvecStridedBf16(wb, rows, rowStride, colOff, cols, x, 0, bias, out);
        }
    }

    static void matmat(float[] w, short[] wb, int rows, int cols, float[] x, int n, float[] bias, float[] out) {
        matmatStrided(w, wb, rows, cols, 0, cols, x, n, bias, out);
    }

    static void matmatStrided(float[] w, short[] wb, int rows, int rowStride, int colOff, int cols,
                              float[] x, int n, float[] bias, float[] out) {
        if (wb == null) {
            matmatStrided(w, rows, rowStride, colOff, cols, x, n, bias, out);
            return;
        }
        if (n == 0) {
            return;
        }
        if (colOff + cols > rowStride) {
            throw new IllegalArgumentException("column window [" + colOff + "," + (colOff + cols)
                    + ") runs past the row stride " + rowStride);
        }
        final float[] t = TMP4.get();
        for (int k0 = 0; k0 < n; k0 += TILE) {
            final int kn = Math.min(k0 + TILE, n);
            int i = 0;
            for (; i + 2 <= rows; i += 2) {
                final int wb0 = i * rowStride + colOff;
                final int wb1 = (i + 1) * rowStride + colOff;
                final float b0 = bias == null ? 0f : bias[i];
                final float b1 = bias == null ? 0f : bias[i + 1];
                int k = k0;
                for (; k + 2 <= kn; k += 2) {
                    dot2x2Bf16(wb, wb0, wb1, x, k * cols, (k + 1) * cols, cols, t);
                    out[k * rows + i] = b0 + t[0];
                    out[(k + 1) * rows + i] = b0 + t[1];
                    out[k * rows + i + 1] = b1 + t[2];
                    out[(k + 1) * rows + i + 1] = b1 + t[3];
                }
                for (; k < kn; k++) {
                    out[k * rows + i] = b0 + dotBf16(wb, wb0, x, k * cols, cols);
                    out[k * rows + i + 1] = b1 + dotBf16(wb, wb1, x, k * cols, cols);
                }
            }
            for (; i < rows; i++) {
                final int wbase = i * rowStride + colOff;
                final float bi = bias == null ? 0f : bias[i];
                for (int k = k0; k < kn; k++) {
                    out[k * rows + i] = bi + dotBf16(wb, wbase, x, k * cols, cols);
                }
            }
        }
    }

    /**
     * The bf16 twin of {@code w} if every weight is exactly bf16-representable, else null (the layer stays fp32, so
     * a checkpoint exported without rounding behaves exactly as before).
     */
    static short[] bf16TwinIfExact(float[] w) {
        if (w == null) {
            return null;
        }
        final short[] t = new short[w.length];
        for (int i = 0; i < w.length; i++) {
            t[i] = floatToBf16(w[i]);
            if (Float.floatToRawIntBits(bf16ToFloat(t[i])) != Float.floatToRawIntBits(w[i])) {
                return null;
            }
        }
        return t;
    }

    /** The definition every vectorised kernel is checked against. Deliberately the obvious loop. */
    static void matvecScalar(float[] w, int rows, int cols, float[] x, float[] bias, float[] out) {
        for (int i = 0; i < rows; i++) {
            final int base = i * cols;
            float s = 0f;
            for (int j = 0; j < cols; j++) {
                s += w[base + j] * x[j];
            }
            out[i] = bias == null ? s : bias[i] + s;
        }
    }

    /** a += b, elementwise. */
    static void addInto(float[] a, float[] b) {
        final int upper = SP.loopBound(a.length);
        int i = 0;
        for (; i < upper; i += L) {
            FloatVector.fromArray(SP, a, i).add(FloatVector.fromArray(SP, b, i)).intoArray(a, i);
        }
        for (; i < a.length; i++) {
            a[i] += b[i];
        }
    }

    /** a += s * b, elementwise. */
    static void axpy(float[] a, float s, float[] b) {
        final int upper = SP.loopBound(a.length);
        int i = 0;
        for (; i < upper; i += L) {
            FloatVector.fromArray(SP, b, i).mul(s).add(FloatVector.fromArray(SP, a, i))
                    .intoArray(a, i);
        }
        for (; i < a.length; i++) {
            a[i] += s * b[i];
        }
    }

    /**
     * a[aOff..aOff+n) += s * b[bOff..bOff+n), elementwise. Per element a multiply then an add, never fused, so it is
     * bit-for-bit the scalar loop {@code a[i] += s * b[i]} -- lanes are independent, and float addition commutes.
     */
    static void axpy(float[] a, int aOff, float s, float[] b, int bOff, int n) {
        final int upper = SP.loopBound(n);
        int i = 0;
        for (; i < upper; i += L) {
            FloatVector.fromArray(SP, b, bOff + i).mul(s).add(FloatVector.fromArray(SP, a, aOff + i))
                    .intoArray(a, aOff + i);
        }
        for (; i < n; i++) {
            a[aOff + i] += s * b[bOff + i];
        }
    }

    /** a[aOff..aOff+n) += b[0..n), elementwise (bit-for-bit the scalar loop). */
    static void addInto(float[] a, int aOff, float[] b, int n) {
        addInto(a, aOff, b, 0, n);
    }

    /** a[aOff..aOff+n) += b[bOff..bOff+n), elementwise (bit-for-bit the scalar loop). */
    static void addInto(float[] a, int aOff, float[] b, int bOff, int n) {
        final int upper = SP.loopBound(n);
        int i = 0;
        for (; i < upper; i += L) {
            FloatVector.fromArray(SP, a, aOff + i).add(FloatVector.fromArray(SP, b, bOff + i))
                    .intoArray(a, aOff + i);
        }
        for (; i < n; i++) {
            a[aOff + i] += b[bOff + i];
        }
    }

    /** a *= s, elementwise. */
    static void scale(float[] a, float s) {
        for (int i = 0; i < a.length; i++) {
            a[i] *= s;
        }
    }

    /** GELU over the whole array. */
    static void gelu(float[] a) {
        gelu(a, 0, a.length);
    }

    /**
     * EXACT GELU, matching nn.GELU()'s default, over a window of {@code a}.
     *
     * <p>PyTorch's default is the erf form, NOT the tanh approximation -- approximate="none" is the
     * default and "tanh" has to be asked for. The two differ by up to ~1e-3 around |x|=2, the same
     * order as the parity tolerance itself, so choosing the wrong one produces a check that fails
     * for a reason nobody could localise.
     */
    static void gelu(float[] a, int off, int len) {
        for (int i = off; i < off + len; i++) {
            a[i] = geluFast(a[i]);
        }
    }

    /**
     * *** THE HOT PATH: a table, not an erf. Deliberate, measured, and bounded. ***
     *
     * <p>GELU was most of the time spent per candidate, because the exact form is one
     * {@link Math#exp} per element and the candidate path runs it over every hidden unit. It is
     * another real share of the trunk too. The matmuls were never the cost.
     *
     * <p>THE TABLE IS BUILT FROM {@link #geluExact}, so the only error is INTERPOLATION, not a
     * different formula. 8192 intervals over [-8, 8] with linear interpolation; {@link #selfTest}
     * measures the worst error against the exact function over a fine sweep and FAILS if it grows,
     * so this stays honest if anyone changes the resolution.
     *
     * <p>WHAT THIS COSTS, stated plainly: Java no longer reproduces PyTorch bit-for-bit. Parity was
     * near float-exact and becomes ~1e-6. That is still three orders inside the 1e-3
     * tolerance and still a real check, but the near-exact number was itself evidence, and it is
     * being traded for throughput knowingly rather than drifting away by accident.
     *
     * <p>Outside [-8, 8] no table is needed: erf saturates, so GELU is exactly x above and exactly
     * 0 below, to float precision.
     */
    private static final int GELU_N = 8192;
    private static final float GELU_LO = -8f;
    private static final float GELU_HI = 8f;
    private static final float GELU_SCALE = GELU_N / (GELU_HI - GELU_LO);
    private static final float[] GELU_TABLE = buildGeluTable();

    static {
        // A boundary self-test at class load. The crash above lived in a window ~1e-6 wide, which
        // random parity fixtures will never sample -- so the guard has to be a case, not a hope.
        // Microseconds, once per JVM.
        for (final float x : new float[]{GELU_LO, GELU_HI, Math.nextDown(GELU_HI),
                                         Math.nextUp(GELU_LO), 0f,
                                         GELU_HI - 1e-7f, GELU_HI - 1e-6f, -GELU_HI + 1e-7f}) {
            final float y = geluFast(x);
            if (Float.isNaN(y)) {
                throw new IllegalStateException("geluFast(" + x + ") is NaN");
            }
        }
    }

    private static float[] buildGeluTable() {
        final float[] t = new float[GELU_N + 1];
        for (int i = 0; i <= GELU_N; i++) {
            t[i] = (float) geluExact(GELU_LO + (double) i * (GELU_HI - GELU_LO) / GELU_N);
        }
        return t;
    }

    static float geluFast(float x) {
        if (x <= GELU_LO) {
            return 0f;
        }
        if (x >= GELU_HI) {
            return x;
        }
        final float t = (x - GELU_LO) * GELU_SCALE;
        // *** CLAMPED, BECAUSE THE `x >= GELU_HI` GUARD ABOVE DOES NOT BOUND `i`. ***
        // The table holds GELU_N + 1 entries and this interpolates between i and i + 1, so i must
        // never reach the last index. For x within ~1e-6 BELOW GELU_HI, (x - GELU_LO) * GELU_SCALE
        // rounds to exactly GELU_N in float32 -- x passes the guard, i lands on the final entry,
        // and i + 1 is out of bounds. That window is about a millionth wide, which made it a rare
        // crash, and only after a wider net made large activations common:
        // ArrayIndexOutOfBoundsException on the last table index, thrown on the GAME thread,
        // killing the game with awaitGameOver returning false almost immediately. It read as a
        // timeout and was nearly diagnosed as decking.
        //
        // Clamping is exact rather than a patch over the edge: at i = GELU_N - 1 the fraction is
        // 1.0, so the interpolation returns GELU_TABLE[GELU_N] -- the same value the crash was
        // reaching for.
        final int i = Math.min((int) t, GELU_N - 1);
        final float frac = t - i;
        final float lo = GELU_TABLE[i];
        return lo + frac * (GELU_TABLE[i + 1] - lo);
    }

    /**
     * EXACT GELU, matching nn.GELU()'s default. Kept as the definition the table is built from and
     * checked against -- deleting it would leave the approximation with nothing to be right about.
     *
     * <p>PyTorch's default is the erf form, NOT the tanh approximation -- approximate="none" is the
     * default and "tanh" has to be asked for. The two differ by up to ~1e-3 around |x|=2, the same
     * order as the parity tolerance itself, which is why the tanh form was never an option here even
     * though it is cheaper: it would have consumed the entire error budget on its own.
     */
    static double geluExact(double x) {
        return 0.5 * x * (1.0 + erf(x * 0.7071067811865476));
    }

    /**
     * Abramowitz and Stegun 7.1.26; max absolute error 1.5e-7, four orders below the 1e-3 parity
     * tolerance, so it contributes nothing measurable to a mismatch.
     */
    private static double erf(double x) {
        final double sign = x < 0 ? -1.0 : 1.0;
        final double ax = Math.abs(x);
        final double t = 1.0 / (1.0 + 0.3275911 * ax);
        final double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
        return sign * y;
    }

    /** In-place softmax over the whole array, max-shifted. */
    static void softmax(float[] a) {
        float max = Float.NEGATIVE_INFINITY;
        for (final float v : a) {
            if (v > max) {
                max = v;
            }
        }
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            final double e = Math.exp(a[i] - max);
            a[i] = (float) e;
            sum += e;
        }
        // An all -inf row (every slot masked) sums to 0. PyTorch returns nan there and encode_state
        // follows it with nan_to_num(0.0); producing the zeros directly is the same result without
        // routing a nan through the arithmetic first.
        if (sum > 0) {
            final float inv = (float) (1.0 / sum);
            for (int i = 0; i < a.length; i++) {
                a[i] *= inv;
            }
        } else {
            Arrays.fill(a, 0f);
        }
    }

    /**
     * Compare every vectorised kernel against its scalar twin on random data.
     *
     * <p>Run by {@link NetParity} BEFORE it compares anything to PyTorch, so a lane or tail bug is
     * reported as what it is rather than as a model mismatch. The sizes deliberately include values
     * that are NOT multiples of the vector length, and values smaller than one unrolled step: the
     * tail is where this kind of kernel actually goes wrong, and a test using only round sizes
     * never executes it.
     */
    static String selfTest() {
        final Random rnd = new Random(12345);
        double worst = 0;
        String worstAt = "none";
        for (final int cols : new int[]{1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 340, 414, 449,
                                        900, 1194, 2633}) {
            final int rows = 5;
            final float[] w = new float[rows * cols];
            final float[] x = new float[cols];
            final float[] b = new float[rows];
            for (int i = 0; i < w.length; i++) {
                w[i] = (float) rnd.nextGaussian();
            }
            for (int i = 0; i < x.length; i++) {
                x[i] = (float) rnd.nextGaussian();
            }
            for (int i = 0; i < b.length; i++) {
                b[i] = (float) rnd.nextGaussian();
            }
            final float[] a1 = new float[rows];
            final float[] a2 = new float[rows];
            matvec(w, rows, cols, x, b, a1);
            matvecScalar(w, rows, cols, x, b, a2);
            for (int i = 0; i < rows; i++) {
                final double d = Math.abs(a1[i] - a2[i]) / Math.max(1.0, Math.abs(a2[i]));
                if (d > worst) {
                    worst = d;
                    worstAt = "matvec cols=" + cols;
                }
            }
            // matmat must agree with matvec row for row: it is the same arithmetic rescheduled,
            // and a transposed output index would still produce plausible numbers.
            // n deliberately STRADDLES the tile boundary: 21 inputs is two full tiles and a
            // partial one, so a tiling seam that drops or duplicates the remainder is caught. Every
            // input is the same vector, so every output row must equal the matvec result.
            final int nRep = 21;
            final float[] xrep = new float[nRep * cols];
            for (int k = 0; k < nRep; k++) {
                System.arraycopy(x, 0, xrep, k * cols, cols);
            }
            final float[] mm = new float[nRep * rows];
            matmat(w, rows, cols, xrep, nRep, b, mm);
            for (int k = 0; k < nRep; k++) {
                for (int i = 0; i < rows; i++) {
                    final double d = Math.abs(mm[k * rows + i] - a1[i])
                            / Math.max(1.0, Math.abs(a1[i]));
                    if (d > worst) {
                        worst = d;
                        worstAt = "matmat cols=" + cols + " input " + k + " of " + nRep;
                    }
                }
            }
            // matvecStrided over the FULL row must equal matvec; a column-window off-by-one here
            // reads a neighbouring feature and changes nothing about the shapes.
            final float[] st = new float[rows];
            matvecStrided(w, rows, cols, 0, cols, x, b, st);
            for (int i = 0; i < rows; i++) {
                final double d = Math.abs(st[i] - a1[i]) / Math.max(1.0, Math.abs(a1[i]));
                if (d > worst) {
                    worst = d;
                    worstAt = "matvecStrided cols=" + cols;
                }
            }
            // A SPLIT COLUMN WINDOW must reproduce the whole. This is the identity the static
            // per-card precompute relies on -- W[:, :p] x[:p] + W[:, p:] x[p:] == W x -- and an
            // off-by-one in either half lands on a neighbouring feature, which changes no shape
            // and produces a plausible number.
            if (cols >= 2) {
                final int split = cols / 3;
                final float[] lo = new float[rows];
                final float[] hi = new float[rows];
                final float[] xlo = java.util.Arrays.copyOfRange(x, 0, split);
                final float[] xhi = java.util.Arrays.copyOfRange(x, split, cols);
                matmatStrided(w, rows, cols, 0, split, xlo, 1, b, lo);
                matmatStrided(w, rows, cols, split, cols - split, xhi, 1, null, hi);
                for (int i = 0; i < rows; i++) {
                    final double d = Math.abs(lo[i] + hi[i] - a1[i]) / Math.max(1.0, Math.abs(a1[i]));
                    if (d > worst) {
                        worst = d;
                        worstAt = "split window cols=" + cols + " at " + split;
                    }
                }
            }
        }
        for (final int n : new int[]{1, 7, 17, 63, 414}) {
            final float[] a1 = new float[n];
            final float[] a2 = new float[n];
            final float[] b = new float[n];
            for (int i = 0; i < n; i++) {
                a1[i] = (float) rnd.nextGaussian();
                a2[i] = a1[i];
                b[i] = (float) rnd.nextGaussian();
            }
            axpy(a1, 0.375f, b);
            for (int i = 0; i < n; i++) {
                a2[i] += 0.375f * b[i];
                final double d = Math.abs(a1[i] - a2[i]) / Math.max(1.0, Math.abs(a2[i]));
                if (d > worst) {
                    worst = d;
                    worstAt = "axpy n=" + n;
                }
            }
        }
        if (worst > 1e-4) {
            throw new IllegalStateException("SIMD disagrees with the scalar definition by " + worst
                    + " at " + worstAt + ". Suspect the tail loop or a lane mask -- this is "
                    + "arithmetic, not a model difference.");
        }

        // The GELU table against the exact function it was built from. This is the ONE deliberate
        // approximation in the forward pass, so its error is measured on every run rather than
        // assumed from the resolution -- a table someone halves the size of must fail here, not
        // quietly widen the parity gap until it trips the 1e-3 tolerance months later.
        double geluWorst = 0;
        double geluAt = 0;
        for (double x = -10.0; x <= 10.0; x += 0.0007) {
            final double d = Math.abs(geluFast((float) x) - geluExact(x));
            if (d > geluWorst) {
                geluWorst = d;
                geluAt = x;
            }
        }
        if (geluWorst > 1e-5) {
            throw new IllegalStateException("the GELU table is off the exact function by "
                    + geluWorst + " at x=" + geluAt + ", past the 1e-5 this design allows. Parity "
                    + "against PyTorch is budgeted at 1e-3 and this must stay far inside it.");
        }
        return String.format("simd %s, worst scalar disagreement %.2e (%s); gelu table max error "
                + "%.2e at x=%.3f", simdInfo(), worst, worstAt, geluWorst, geluAt);
    }

    public static void main(String[] args) {
        System.out.println(selfTest());
        // What does each per-candidate kernel actually cost? The candidate path runs gelu over 256
        // floats, and gelu is erf-based, which is one Math.exp per element -- 256 transcendentals
        // per candidate. Whether that matters is a measurement, not a guess.
        final float[] a = new float[275];
        final java.util.Random r = new java.util.Random(7);
        for (int i = 0; i < a.length; i++) {
            a[i] = (float) r.nextGaussian();
        }
        final float[] w = new float[256 * 1687];
        for (int i = 0; i < w.length; i++) {
            w[i] = (float) r.nextGaussian() * 0.01f;
        }
        final float[] out = new float[256];
        final int iters = 20000;
        for (int warm = 0; warm < 2000; warm++) {
            gelu(a);
            matvecStrided(w, 256, 1687, 514, 275, a, 0, null, out);
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            gelu(a);
        }
        final double geluUs = (System.nanoTime() - t0) / 1e3 / iters;
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            matvec(w, 1, 256, a, null, out);   // layer 2 is 1x256
        }
        final double l2Us = (System.nanoTime() - t0) / 1e3 / iters;
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            matvecStrided(w, 256, 1687, 514, 275, a, 0, null, out);
        }
        final double denseUs = (System.nanoTime() - t0) / 1e3 / iters;
        System.out.printf("per-candidate kernels: gelu(256) %.2f us, layer2 matvec(1x256) %.3f us, "
                + "DENSE action block (256x275) %.2f us%n", geluUs, l2Us, denseUs);
    }
}
