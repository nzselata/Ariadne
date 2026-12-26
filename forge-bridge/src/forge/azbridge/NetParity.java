package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * Does the Java forward pass compute the same function as PyTorch? And how fast?
 *
 * <p>Reads the cases written by {@code tools/gen_forward_cases.py}, runs {@link Net} on the same
 * inputs and compares every output.
 *
 * <p>*** THE BENCH WILL NOT PRINT A TIMING UNTIL PARITY PASSES. ***
 * That ordering is the whole design. A fast forward pass computing the wrong function is worse than
 * no forward pass: it produces games, and a corpus, and a training curve, and nothing anywhere says
 * the numbers came from a different network than the one being trained. That is exactly what
 * happened in 2026-08 when the JVM encoder drifted from the Python one, and the reason it survived
 * so long is that every downstream measurement stayed plausible. So the timing is a REWARD for
 * correctness, not a separate mode -- there is deliberately no flag to skip the check.
 *
 * <pre>
 * java --add-modules jdk.incubator.vector -cp out;FORGE_JAR forge.azbridge.NetParity \
 *      data/az/weights.bin data/az/card_matrix.bin data/az/forward_cases.bin data/card_index.txt
 * </pre>
 */
final class NetParity {
    /**
     * Absolute tolerance. NOT zero and it cannot be: SIMD reduces in a different ORDER than
     * PyTorch's accumulation and float addition is not associative, so ~1e-6 of drift is arithmetic
     * rather than error. 1e-3 leaves wide room above that; the observed
     * margin is reported so a REAL drift shows up as the number creeping toward it rather than as a
     * sudden failure.
     */
    private static final double TOL = 1e-3;
    /**
     * The trunk INPUT's tolerance: pooled blocks and scalars, before any wide product, so the drift between the two
     * implementations is far smaller there than in the hidden state -- and the library blocks, which barely move the
     * hidden state of a random net, are seen directly.
     */
    private static final double TOL_X = 2e-5;

    private NetParity() {
    }

    private static String pstr(ByteBuffer bb) {
        final byte[] b = new byte[bb.getInt()];
        bb.get(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    private static float[] floats(ByteBuffer bb, int n) {
        final float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = bb.getFloat();
        }
        return a;
    }

    private static int[] ints(ByteBuffer bb, int n) {
        final int[] a = new int[n];
        for (int i = 0; i < n; i++) {
            a[i] = bb.getInt();
        }
        return a;
    }

    private static double worst(float[] got, float[] want, int[] argmaxOut) {
        double w = 0;
        int gi = 0;
        int wi = 0;
        for (int i = 0; i < want.length; i++) {
            w = Math.max(w, Math.abs(got[i] - want[i]));
            if (got[i] > got[gi]) {
                gi = i;
            }
            if (want[i] > want[wi]) {
                wi = i;
            }
        }
        if (argmaxOut != null) {
            argmaxOut[0] = gi;
            argmaxOut[1] = wi;
        }
        return w;
    }

    public static void main(String[] args) throws IOException {
        final Path wf = Paths.get(args.length > 0 ? args[0] : "data/az/weights.bin");
        final Path mf = Paths.get(args.length > 1 ? args[1] : "data/az/card_matrix.bin");
        final Path cf = Paths.get(args.length > 2 ? args[2] : "data/az/forward_cases.bin");
        final Path xf = Paths.get(args.length > 3 ? args[3] : "data/card_index.txt");

        // The kernels before the model: a lane or tail bug must be reported as arithmetic, not as
        // a model mismatch, or the next hour goes into the wrong file.
        System.out.println(Linalg.selfTest());

        String indexSig = "";
        if (Files.exists(xf)) {
            for (final String line : Files.readAllLines(xf)) {
                if (line.startsWith("# matrix ")) {
                    indexSig = line.substring(9).trim();
                    break;
                }
                if (!line.startsWith("#")) {
                    break;
                }
            }
        }

        final ByteBuffer bb = ByteBuffer.wrap(Files.readAllBytes(cf)).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] magic = new byte[4];
        bb.get(magic);
        if (magic[0] != 'A' || magic[1] != 'Z' || magic[2] != 'C' || magic[3] != '1') {
            throw new IOException("not an AZC1 case file: " + cf);
        }
        final String caseLayout = pstr(bb);
        final String caseMatrix = pstr(bb);
        final int nCases = bb.getInt();
        final int numZones = bb.getInt();
        final int maxCards = bb.getInt();
        final int numLib = bb.getInt();
        final int maxLib = bb.getInt();
        final int cardFeat = bb.getInt();
        final int scalarDim = bb.getInt();
        final int cardDim = bb.getInt();
        final int hiddenDim = bb.getInt();
        final int candFeatDim = bb.getInt();

        final Net net = Net.load(wf, mf, caseLayout, indexSig);
        if (!caseMatrix.equals(indexSig) && !indexSig.isEmpty()) {
            throw new IllegalStateException("cases were built against matrix " + caseMatrix
                    + ", the card index is " + indexSig);
        }
        System.out.println("net  " + net.describe());
        System.out.println("cases " + nCases + "  layout " + caseLayout + "  matrix " + caseMatrix);

        if (net.cardDim != cardDim || net.scalarDim != scalarDim
                || net.hidden != hiddenDim || net.numZones != numZones
                || net.numLibZones != numLib || net.cardFeat != cardFeat
                || net.candFeatDim != candFeatDim) {
            throw new IllegalStateException("the case file and the net disagree about dimensions");
        }

        if (net.onGpu() && !GpuClient.CHECK) {
            throw new IllegalStateException("-Daz.gpu without -Daz.gpucheck: the GPU forward builds no CPU trunk input to "
                    + "compare, and its own is never read back");
        }
        final Net.Scratch s = net.scratch();
        final int zoneSlots = numZones * maxCards;
        final int libSlots = numLib * maxLib;
        double worstAll = 0;
        String worstWhat = "none";
        int failures = 0;
        int argmaxAgree = 0;

        // Keep one case to time, so the bench measures a REAL state rather than a synthetic one.
        int[] benchZoneIdx = null;
        float[] benchZoneFeat = null;
        int[] benchLibIdx = null;
        float[] benchLibFeat = null;
        float[] benchScalars = null;
        int[] benchEdges = null;
        int benchNumEdges = 0;
        int benchCand = 0;
        int[] benchCpIdx = null;
        float[] benchCpFeat = null;
        int[] benchCsIdx = null;
        float[] benchCsFeat = null;
        int[] benchIsPlayer = null;
        int[] benchOwned = null;
        float[] benchCandFeat = null;
        // The all-empty state, timed separately. encode(empty) is the FIXED cost -- masks, pooling,
        // trunk -- with zero card projections, so (mixed - empty) attributes the rest to card_proj
        // without instrumenting the method. Two measurements beat one guess: a speedup predicted on
        // card_proj delivers much less on encode when the fixed cost is a bigger share than assumed,
        // and a share is not something to estimate.
        int[] emptyZoneIdx = null;
        float[] emptyZoneFeat = null;
        int[] emptyLibIdx = null;
        float[] emptyLibFeat = null;
        float[] emptyScalars = null;

        for (int ci = 0; ci < nCases; ci++) {
            final String name = pstr(bb);
            final int[] zoneIdx = ints(bb, zoneSlots);
            final float[] zoneFeat = floats(bb, zoneSlots * cardFeat);
            final int[] libIdx = ints(bb, libSlots);
            final float[] libFeat = floats(bb, libSlots * cardFeat);
            final float[] scalars = floats(bb, scalarDim);
            final int nEdges = bb.getInt();
            final int[] edges = ints(bb, nEdges * 5);
            final int nCand = bb.getInt();
            final int[] cpIdx = ints(bb, nCand);
            final float[] cpFeat = floats(bb, nCand * cardFeat);
            final int[] csIdx = ints(bb, nCand);
            final float[] csFeat = floats(bb, nCand * cardFeat);
            final int[] isPlayer = ints(bb, nCand);
            final int[] owned = ints(bb, nCand);
            final int[] csTslot = ints(bb, nCand);
            final float[] candFeat = floats(bb, nCand * candFeatDim);
            final float[] wantHidden = floats(bb, hiddenDim);
            final float wantValue = bb.getFloat();
            final float[] wantCand = floats(bb, nCand);
            final int nX = bb.getInt();
            final float[] wantX = floats(bb, nX);
            if (nX != net.trunkIn) {
                throw new IllegalStateException("the case's trunk input is " + nX + " wide, the net's " + net.trunkIn);
            }

            net.encode(zoneIdx, zoneFeat, libIdx, libFeat, scalars, edges, nEdges, s);
            // the CPU trunk input: on the CPU path, or under -Daz.gpucheck (which builds it beside the GPU's and
            // compares the two, GpuClient.MAX_X_DIFF)
            final double dx = worst(java.util.Arrays.copyOf(s.trunkX, nX), wantX, null);
            final float[] gotHidden = java.util.Arrays.copyOf(s.hidden, hiddenDim);
            final float gotValue = net.value(s);
            net.beginCandidates(s);
            final float[] gotCand = new float[nCand];
            for (int k = 0; k < nCand; k++) {
                // the target's slot after message passing, recomputed per slot as the actor does (Net.slotVector)
                final float[] tvec = net.targetSlotLive() && csTslot[k] >= 0
                        ? net.slotVector(zoneIdx, zoneFeat, edges, nEdges, csTslot[k]) : null;
                gotCand[k] = net.scoreCandidate(s, cpIdx[k], cpFeat, k * cardFeat,
                        csIdx[k], csFeat, k * cardFeat, isPlayer[k] != 0, owned[k] != 0,
                        candFeat, k * candFeatDim, tvec);
            }

            final double dh = worst(gotHidden, wantHidden, null);
            final double dv = Math.abs(gotValue - wantValue);
            final int[] amc = new int[2];
            final double dc = worst(gotCand, wantCand, amc);
            final double d = Math.max(Math.max(dh, dv), dc);
            final boolean candArgmax = amc[0] == amc[1];
            if (candArgmax) {
                argmaxAgree++;
            }
            if (d > worstAll) {
                worstAll = d;
                worstWhat = name;
            }
            final boolean ok = d <= TOL && dx <= TOL_X && candArgmax;
            if (!ok) {
                failures++;
            }
            System.out.printf("  %-20s %s  trunk-in %.2e  hidden %.2e  value %.2e  cand %.2e%s%n",
                    name, ok ? "OK  " : "FAIL", dx, dh, dv, dc,
                    candArgmax ? "" : "   ARGMAX DIFFERS (cand " + amc[0] + " vs " + amc[1] + ")");

            if (name.startsWith("empty-zones")) {
                emptyZoneIdx = zoneIdx;
                emptyZoneFeat = zoneFeat;
                emptyLibIdx = libIdx;
                emptyLibFeat = libFeat;
                emptyScalars = scalars;
            }
            if (benchZoneIdx == null || name.startsWith("mixed-edges")) {
                benchZoneIdx = zoneIdx;
                benchZoneFeat = zoneFeat;
                benchLibIdx = libIdx;
                benchLibFeat = libFeat;
                benchScalars = scalars;
                benchEdges = edges;
                benchNumEdges = nEdges;
                benchCand = nCand;
                benchCpIdx = cpIdx;
                benchCpFeat = cpFeat;
                benchCsIdx = csIdx;
                benchCsFeat = csFeat;
                benchIsPlayer = isPlayer;
                benchOwned = owned;
                benchCandFeat = candFeat;
            }
        }

        System.out.printf("%nparity: %d/%d cases, %d argmax agreements, worst |diff| %.2e at %s "
                + "(tolerance %.0e)%n", nCases - failures, nCases, argmaxAgree, worstAll,
                worstWhat, TOL);

        if (net.onGpu()) {
            System.out.println(GpuClient.readout());
            if (GpuClient.MAX_X_DIFF.get() > TOL_X || GpuClient.MAX_HIDDEN_DIFF.get() > TOL) {
                System.out.printf("GPU FAIL: max |gpu-cpu| trunk input %.2e (tolerance %.0e), trunk output %.2e%n",
                        GpuClient.MAX_X_DIFF.get(), TOL_X, GpuClient.MAX_HIDDEN_DIFF.get());
                failures++;
            }
        }
        if (failures > 0) {
            System.err.println("PARITY FAILED. The Java net is not the function PyTorch trained. "
                    + "No timing is reported: a fast wrong forward pass produces a corpus and a "
                    + "training curve and never announces itself.");
            System.exit(1);
        }
        if (net.onGpu()) {
            // the bench times the CPU forward one board at a time; on the GPU that measures launch latency, not the net
            System.out.println("OK (GPU forward); bench skipped under -Daz.gpu");
            System.exit(0);
        }

        // ---- earned ----
        //
        // *** THE BENCH REPORTS A DISTRIBUTION, BECAUSE ONE READING IS NOT A MEASUREMENT. ***
        // A single mean over many iterations varies across consecutive runs of the SAME binary by
        // more than any optimisation being evaluated, so a conclusion drawn off one reading is
        // unsupported.
        //
        // MIN is the headline rather than mean or median: every source of noise here (another
        // process, a frequency drop, a GC, a JIT recompile mid-trial) makes a trial SLOWER and none
        // makes it faster, so the fastest trial is the closest estimate of what the code costs and
        // the spread says how much to trust it. A difference smaller than the spread is not a
        // result -- which is the same rule the paired evaluation harness applies to win rates.
        final Net.Scratch bs = net.scratch();
        final float[] cand = new float[benchCand];
        final int trials = 7;
        final int iters = 400;

        // *** THE MEMO MAKES A SINGLE-STATE BENCH A LIE, SO BOTH BOUNDS ARE REPORTED. ***
        // Timing one position 400 times gives a 100% memo hit rate, which no real game produces.
        // Timing it with the memo cleared each iteration gives a 0% hit rate, which no real game
        // produces either. The truth is between, and where between depends on how much of the
        // board changes per decision -- a property of Magic, not of this code, and one that has to
        // be measured on a real game trace rather than asserted here.
        final double[] cold = new double[trials];
        final double[] full = new double[trials];
        final double[] enc = new double[trials];
        final double[] emptyEnc = new double[trials];
        final double[] head = new double[trials];
        final double[] cnd = new double[trials];

        for (int t = -1; t < trials; t++) {          // t = -1 is warm-up, discarded
            long t0 = System.nanoTime();
            for (int it = 0; it < iters; it++) {
                net.resetMemo(bs);               // COLD: every card recomputed, the upper bound
                net.encode(benchZoneIdx, benchZoneFeat, benchLibIdx, benchLibFeat, benchScalars,
                        benchEdges, benchNumEdges, bs);
                net.value(bs);
                net.beginCandidates(bs);
                for (int k = 0; k < benchCand; k++) {
                    cand[k] = net.scoreCandidate(bs, benchCpIdx[k], benchCpFeat, k * cardFeat,
                            benchCsIdx[k], benchCsFeat, k * cardFeat,
                            benchIsPlayer[k] != 0, benchOwned[k] != 0,
                            benchCandFeat, k * candFeatDim);
                }
            }
            final double coldUs = (System.nanoTime() - t0) / 1e3 / iters;

            t0 = System.nanoTime();
            for (int it = 0; it < iters; it++) {
                net.encode(benchZoneIdx, benchZoneFeat, benchLibIdx, benchLibFeat, benchScalars,
                        benchEdges, benchNumEdges, bs);
                net.value(bs);
                net.beginCandidates(bs);
                for (int k = 0; k < benchCand; k++) {
                    cand[k] = net.scoreCandidate(bs, benchCpIdx[k], benchCpFeat, k * cardFeat,
                            benchCsIdx[k], benchCsFeat, k * cardFeat,
                            benchIsPlayer[k] != 0, benchOwned[k] != 0,
                            benchCandFeat, k * candFeatDim);
                }
            }
            final double fullUs = (System.nanoTime() - t0) / 1e3 / iters;

            t0 = System.nanoTime();
            for (int it = 0; it < iters; it++) {
                net.encode(benchZoneIdx, benchZoneFeat, benchLibIdx, benchLibFeat, benchScalars,
                        benchEdges, benchNumEdges, bs);
            }
            final double encUs = (System.nanoTime() - t0) / 1e3 / iters;

            double emptyUs = Double.NaN;
            if (emptyZoneIdx != null) {
                t0 = System.nanoTime();
                for (int it = 0; it < iters; it++) {
                    net.encode(emptyZoneIdx, emptyZoneFeat, emptyLibIdx, emptyLibFeat, emptyScalars,
                            null, 0, bs);
                }
                emptyUs = (System.nanoTime() - t0) / 1e3 / iters;
            }

            t0 = System.nanoTime();
            for (int it = 0; it < iters; it++) {
                net.value(bs);
            }
            final double headUs = (System.nanoTime() - t0) / 1e3 / iters;

            net.encode(benchZoneIdx, benchZoneFeat, benchLibIdx, benchLibFeat, benchScalars,
                    benchEdges, benchNumEdges, bs);
            t0 = System.nanoTime();
            for (int it = 0; it < iters; it++) {
                net.beginCandidates(bs);
                for (int k = 0; k < benchCand; k++) {
                    cand[k] = net.scoreCandidate(bs, benchCpIdx[k], benchCpFeat, k * cardFeat,
                            benchCsIdx[k], benchCsFeat, k * cardFeat,
                            benchIsPlayer[k] != 0, benchOwned[k] != 0,
                            benchCandFeat, k * candFeatDim);
                }
            }
            final double candUs = (System.nanoTime() - t0) / 1e3 / iters;

            if (t >= 0) {
                cold[t] = coldUs;
                full[t] = fullUs;
                enc[t] = encUs;
                emptyEnc[t] = emptyUs;
                head[t] = headUs;
                cnd[t] = candUs;
            }
        }

        int active = 0;
        for (final boolean b : bs.mask) {
            if (b) {
                active++;
            }
        }
        int libActive = 0;
        for (final boolean b : bs.libMask) {
            if (b) {
                libActive++;
            }
        }
        final int occupied = active + libActive;

        final double fullMin = min(full);
        final double encMin = min(enc);
        final double emptyMin = min(emptyEnc);
        System.out.printf("%nbench (min of %d trials x %d iters; spread = slowest/fastest):%n",
                trials, iters);
        final double coldMin = min(cold);
        System.out.printf("  decision COLD %8.1f us   %.0f/s   (memo cleared every decision: "
                        + "no card carried over)%n", coldMin, 1e6 / coldMin);
        System.out.printf("  decision WARM %8.1f us   %.0f/s   (every card already seen)   "
                        + "spread %.2fx%n", fullMin, 1e6 / fullMin, max(full) / fullMin);
        System.out.printf("  -> real self-play lies BETWEEN these; the share depends on how much "
                        + "of the board changes per decision.%n");
        System.out.printf("  encode        %8.1f us   spread %.2fx%n", encMin, max(enc) / encMin);
        if (!Double.isNaN(emptyMin)) {
            System.out.printf("    fixed       %8.1f us   (empty board: mask, pool, trunk)%n",
                    emptyMin);
            System.out.printf("    %2d cards    %8.1f us   %.2f us/card%n",
                    occupied, encMin - emptyMin,
                    occupied > 0 ? (encMin - emptyMin) / occupied : 0.0);
        }
        System.out.printf("  value         %8.1f us%n", min(head));
        System.out.printf("  %2d candidates %8.1f us   %.2f us/candidate%n",
                benchCand, min(cnd), min(cnd) / benchCand);
        System.out.printf("  memo hits     proj %d/%d, cand primary %d/%d, cand secondary %d/%d%n",
                bs.projMemo.hits, bs.projMemo.hits + bs.projMemo.misses,
                bs.candPrimaryMemo.hits, bs.candPrimaryMemo.hits + bs.candPrimaryMemo.misses,
                bs.candSecondaryMemo.hits,
                bs.candSecondaryMemo.hits + bs.candSecondaryMemo.misses);
        System.out.printf("  [checksum %.4f]%n", cand[0]);
    }

    private static double min(double[] a) {
        double m = Double.POSITIVE_INFINITY;
        for (final double v : a) {
            if (!Double.isNaN(v) && v < m) {
                m = v;
            }
        }
        return m;
    }

    private static double max(double[] a) {
        double m = 0;
        for (final double v : a) {
            if (!Double.isNaN(v) && v > m) {
                m = v;
            }
        }
        return m;

    }
}
