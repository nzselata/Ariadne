package forge.azbridge;

import java.util.Map;

/**
 * Does the Java {@link DraftNet} compute what torch's DraftNet computes, end to end?
 *
 * <p>This is the check the whole Java drafter rests on. {@link SetPoolParity} and
 * {@link TransformerParity} each verify one kernel; this verifies the COMPOSITION -- token
 * construction, the order of the per-card conditioning, which branch gets FiLM and which does not,
 * the format pool's pinned count features, the sequence branch, and the six additive context
 * modules -- against torch's own output on a recorded input.
 *
 * <p>*** AND THE CASES COVER THE DEGENERATE SHAPES, WHICH IS NOT DECORATION. ***
 * A single mid-draft case left the boundaries untested and one of them was a live bug: at P1P1 a
 * seat owns nothing, so {@code deck_valid} is all false, and torch's SetPool returns
 * {@code norm.bias} for an empty set (it zero-fills the pooled vector and applies the LayerNorm
 * AFTER) while Java returned zeros. Every seat's FIRST pick in every draft was computed
 * differently, and no amount of re-running the mid-draft case could have shown it. The cases are
 * {@code mid_draft}, {@code p1p1}, {@code second_pick} (the smallest non-empty set) and
 * {@code last_card} (one candidate, where the softmax is degenerate).
 *
 * <p>*** THE CASE SUPPLIES EVERY OPTIONAL INPUT, NON-ZERO, AND THE NET IS RANDOMISED. ***
 * Nine of the conditioning paths are zero-init: on a fresh net, omitting any of them is a bit-exact
 * no-op, so a parity case built at defaults would PASS against a Java net that implemented none of
 * them. {@code tools/export_draft_weights.py} therefore randomises every parameter and fills every
 * optional input. The planted defects below exist to demonstrate that -- each is a mistake a
 * careful person makes, each runs happily, and each must fail this check:
 *
 * <pre>
 *   no_film              drop the per-card rank FiLM
 *   film_before_recency  FiLM then add recency, instead of recency then FiLM (off by gamma*recency)
 *   no_recency           drop the per-card recency bias
 *   seen_film            FiLM the seen tokens too (Python's encode_seen does not)
 *   format_live_counts   real counts for format tokens instead of the pinned [0, 1, 0]
 *   no_seq               drop the pick-sequence branch
 *   no_seq_pos           keep the sequence but drop its positional embedding
 *   no_seen              drop the passed-cards branch
 *   full_cycle           a full sin/cos cycle in position_features instead of a half
 *   no_pick              drop the residual pick scorer
 *   pick_order           build the pick scorer's input as [p; t; t*p] instead of [t; p; t*p]
 *   no_synergy           drop each candidate's synergy input
 *   no_castability       drop each candidate's curve inputs
 *   no_play              drop each candidate's play input
 *   no_lateness          drop each candidate's lateness input
 *   no_seen_timing       drop each passed card's timing input
 * </pre>
 *
 * <p>The two pick defects can only bite a blob whose pick head is on; against one without it they are
 * skipped and reported as such, never counted as caught.
 *
 * <p>Run with no argument to check parity; {@code --defect=<name>} to watch one fail; and
 * {@code --all-defects} to run every one of them and assert that ALL fail, which is the form that
 * cannot rot -- a defect list nobody executes is a comment.
 */
public final class DraftNetParity {
    private DraftNetParity() {}

    private static final String[] DEFECTS = {
        "no_film", "film_before_recency", "no_recency", "seen_film", "format_live_counts",
        "no_seq", "no_seq_pos", "no_seen", "full_cycle", "no_pick", "pick_order", "no_synergy",
        "no_castability", "no_play", "no_lateness", "no_seen_timing",
    };

    /**
     * *** SET FROM THE MEASURED NOISE FLOOR, NOT COPIED FROM THE KERNEL HARNESSES. ***
     * {@link SetPoolParity} and {@link TransformerParity} use 1e-4, and taking that here leaves a
     * REAL HOLE: the weakest planted defects ({@code format_live_counts}, {@code no_seq_pos}) land
     * below 1e-4, so they run green while computing a different function. A clean run sits orders of
     * magnitude below that -- the loose bound was never buying tolerance for float noise, it was
     * buying tolerance for bugs. 1e-5 keeps wide headroom over the noise and catches every planted
     * defect.
     *
     * <p>Widening the pooled sets would raise the accumulation noise by at most ~sqrt(N): a real
     * 250-card format pool still sits well inside this bound.
     */
    private static final double TOL = 1e-5;

    /**
     * *** THE BOUND IS RELATIVE TO THE LOGIT SPREAD, BECAUSE THE ABSOLUTE ONE TIGHTENS ITSELF. ***
     * Float error in a dot product scales with operand magnitude, and a policy's logits grow as it
     * trains. From a cold net to a trained one, logit magnitude and absolute error grow by about
     * the same large factor, while error/spread stays flat.
     *
     * So an absolute bound is really a bound on how SHARP the policy may become, and it fails a
     * correct implementation the moment the net learns anything -- uniformly across the cases,
     * with every argmax still identical.
     *
     * REL_TOL keeps a wide margin over the measured relative error. The absolute floor stays for a policy
     * so flat that its spread is meaningless.
     */
    private static final double REL_TOL = 1e-5;

    public static void main(String[] args) throws Exception {
        final ToolArgs ta = ToolArgs.parse("draftnetparity", args, "all-defects", "defect");
        final String path = ta.positional().isEmpty() ? "data/az/draft_net.bin" : ta.positional().get(0);
        final boolean allDefects = Boolean.parseBoolean(ta.str("all-defects", "false"));
        final String defectArg = ta.str("defect", "");
        System.out.println(ta.describe());
        final DraftNetLoader L = DraftNetLoader.read(path);
        final DraftNet net = L.build();
        System.out.printf("DraftNet parity: %s%n  signature %s%n"
                + "  d_model=%d static_dim=%d ctx=%d heads=%d seq_layers=%d max_seq=%d%n"
                + "  %d weight tensors, %d parity cases, pick head %s%n",
                path, L.signature, L.dModel, L.staticDim, L.ctxDim, L.nHeads, L.nLayers, L.maxSeq,
                L.tensors.size(), L.cases.size(), net.hasPickHead() ? "on" : "off");

        if (allDefects) {
            int bit = 0;
            int ran = 0;
            for (String d : DEFECTS) {
                if ((d.equals("no_pick") || d.equals("pick_order")) && !net.hasPickHead()) {
                    System.out.printf("  defect %-20s skipped: this blob's pick head is off%n", d);
                    continue;
                }
                if (d.equals("no_synergy") && !net.hasSynergy()) {
                    System.out.printf("  defect %-20s skipped: this blob has no synergy input%n", d);
                    continue;
                }
                if (d.equals("no_castability") && !net.hasCastability()) {
                    System.out.printf("  defect %-20s skipped: this blob has no curve input%n", d);
                    continue;
                }
                if (d.equals("no_play") && !net.hasPlay()) {
                    System.out.printf("  defect %-20s skipped: this blob has no play input%n", d);
                    continue;
                }
                if (d.equals("no_lateness") && !net.hasPackLateness()) {
                    System.out.printf("  defect %-20s skipped: this blob has no lateness input%n", d);
                    continue;
                }
                if (d.equals("no_seen_timing") && !net.hasSeenTiming()) {
                    System.out.printf("  defect %-20s skipped: this blob has no seen-timing input%n", d);
                    continue;
                }
                ran++;
                net.defect = d;
                final double diff = runAll(net, L, false);
                final boolean fails = !(diff <= REL_TOL) || Double.isNaN(diff);
                System.out.printf("  defect %-20s max|diff| = %-10.3e  %s%n", d, diff,
                        fails ? "caught" : "*** NOT CAUGHT ***");
                if (fails) {
                    bit++;
                }
            }
            net.defect = "";
            System.out.printf("%n%d of %d planted defects caught%n", bit, ran);
            if (bit != ran) {
                System.out.println("A defect the check does not catch is a hole in the check.");
                System.exit(1);
            }
        } else {
            net.defect = defectArg;
            if (!net.defect.isEmpty()) {
                System.out.println("  DEFECT=" + net.defect);
            }
        }

        final double diff = runAll(net, L, true);
        System.out.printf("%nWORST relative |diff| across all cases: %.3e  (bound %.0e)%n",
                diff, REL_TOL);
        if (!(diff <= REL_TOL)) {
            System.out.println("PARITY FAILED -- Java is not computing the trained function.");
            System.exit(1);
        }
        System.out.println("parity OK");
    }

    /** Every case; the worst diff decides. */
    /**
     * *** A DRAFTER THAT DOES NOT COMPUTE ITS TRAINED FUNCTION IS REFUSED AT LOAD. *** The blob carries torch's outputs
     * on its own cases; this runs them on a SEPARATE instance built from the same blob (so the check leaves no state in
     * the net that plays) and throws if any case is past REL_TOL. Returns the worst relative error for the log line.
     */
    static double checkAtLoad(String path, DraftNetLoader L) {
        if (L.cases.isEmpty()) {
            throw new IllegalStateException(path + " carries no parity cases: it cannot be checked, so it is not loaded");
        }
        final double worst = runAll(L.build(), L, false);
        if (!(worst <= REL_TOL)) {
            throw new IllegalStateException(String.format("%s fails its own parity cases: worst relative |diff| %.3e > "
                    + "%.0e -- Java is not computing the trained function (run forge.azbridge.DraftNetParity on it)",
                    path, worst, REL_TOL));
        }
        return worst;
    }

    private static double runAll(DraftNet net, DraftNetLoader L, boolean verbose) {
        double worst = 0.0;
        for (SetNetBlob.Case k : L.cases) {
            final double d = run(net, L, k, verbose);
            worst = Math.max(worst, d);
        }
        return worst;
    }

    /** Build the recorded decision, run it, return max|diff| against torch's logits and value. */
    private static double run(DraftNet net, DraftNetLoader L, SetNetBlob.Case k,
                              boolean verbose) {
        final Map<String, float[]> c = k.in;
        final Map<String, int[]> shape = k.shape;
        final int slots = shape.get("in.deck_counts")[1];
        final int packN = shape.get("in.pack_counts")[1];
        final int fmtN = shape.get("in.format_static")[1];
        final int seqN = k.has("in.seq_static") ? shape.get("in.seq_static")[1] : 0;

        // *** JAVA EXPRESSES A MASK BY PASSING ONLY THE REAL ENTRIES. ***
        // torch masks in place over a full universe axis; Java hands SetPool the valid rows and
        // nothing else, which is the same softmax over the same keys. So the case's masks are
        // COMPACTED here rather than required to be all-true -- and an all-false mask compacts to
        // zero rows, which is exactly the P1P1 shape this check exists to cover.
        final float[] deckStatic = c.get("in.deck_static");
        final float[] deckCounts = c.get("in.deck_counts");
        final float[] deckLimits = c.get("in.deck_limits");
        final float[] deckRecency = c.get("in.deck_recency");
        final float[] deckValid = c.get("in.deck_valid");
        final int sd = L.staticDim;
        final float[] dS = new float[slots * sd];
        final float[] dC = new float[Math.max(1, slots)];
        final float[] dL = new float[Math.max(1, slots)];
        final float[] dR = new float[Math.max(1, slots) * 2];
        int deckN = 0;
        for (int i = 0; i < slots; i++) {
            if (deckValid[i] != 0f) {
                System.arraycopy(deckStatic, i * sd, dS, deckN * sd, sd);
                dC[deckN] = deckCounts[i];
                dL[deckN] = deckLimits[i];
                dR[2 * deckN] = deckRecency[2 * i];
                dR[2 * deckN + 1] = deckRecency[2 * i + 1];
                deckN++;
            }
        }
        final float[] sS = new float[Math.max(1, slots) * sd];
        final float[] sC = new float[Math.max(1, slots)];
        final float[] sL = new float[Math.max(1, slots)];
        final int tf = DraftNet.SEEN_TIMING_FEATS;
        final float[] seenTimingAll = k.has("in.seen_timing") ? c.get("in.seen_timing") : null;
        final float[] sT = seenTimingAll == null ? null : new float[Math.max(1, slots) * tf];
        int seenN = 0;
        if (k.has("in.seen_counts")) {
            final float[] seenCounts = c.get("in.seen_counts");
            final float[] seenValid = c.get("in.seen_valid");
            for (int i = 0; i < slots; i++) {
                if (seenValid[i] != 0f) {
                    System.arraycopy(deckStatic, i * sd, sS, seenN * sd, sd);
                    sC[seenN] = seenCounts[i];
                    sL[seenN] = deckLimits[i];
                    if (sT != null) {
                        System.arraycopy(seenTimingAll, i * tf, sT, seenN * tf, tf);
                    }
                    seenN++;
                }
            }
        }
        requireAllTrue(c, "in.pack_valid", packN);
        requireAllTrue(c, "in.cand_legal", packN);
        if (k.has("in.seq_valid")) {
            requireAllTrue(c, "in.seq_valid", seqN);
        }

        final DraftNet.Input in = new DraftNet.Input();
        in.deckStatic = dS;
        in.deckCounts = dC;
        in.deckLimits = dL;
        in.deckRecency = dR;
        in.deckN = deckN;
        in.packStatic = c.get("in.pack_static");
        in.packCounts = c.get("in.pack_counts");
        in.packLimits = c.get("in.pack_limits");
        in.packN = packN;
        in.packSyn = k.has("in.pack_synergy") ? c.get("in.pack_synergy") : null;
        in.packCast = k.has("in.pack_castability") ? c.get("in.pack_castability") : null;
        in.packPlay = k.has("in.pack_play") ? c.get("in.pack_play") : null;
        in.packLateness = k.has("in.pack_lateness") ? c.get("in.pack_lateness") : null;
        in.seenTiming = sT;
        in.formatStatic = c.get("in.format_static");
        in.formatN = fmtN;
        // The seen set indexes the same universe TABLE as the deck but different SLOTS, which
        // an earlier version got wrong and still passed -- the old single case made the two
        // slices identical. Compacted independently now.
        in.seenCounts = sC;
        in.seenStatic = sS;
        in.seenLimits = sL;
        in.seenN = seenN;
        // *** ABSENT, NOT EMPTY. *** Python SKIPS seen_proj/seq_proj when the caller passes
        // nothing; feeding them a pooled empty set instead is a DIFFERENT function, because only
        // the modules' last layer is zero-init.
        in.seenAbsent = !k.has("in.seen_counts");
        in.seqStatic = k.has("in.seq_static") ? c.get("in.seq_static") : null;
        in.seqN = seqN;
        in.skill = c.get("in.skill")[0];
        in.isTraditional = c.get("in.is_traditional")[0];
        in.position = c.get("in.position")[0];
        in.picksPerPack = c.get("in.picks_per_pack")[0];
        in.rank = c.get("in.rank")[0];

        final float[] logits = new float[packN];
        final DraftNet.Scratch s = net.scratch(Math.max(1, deckN), Math.max(1, seenN), packN,
                fmtN, Math.max(1, seqN));
        final float value = net.forward(in, logits, s);

        final float[] wantLogits = c.get("out.logits");
        final float wantValue = c.get("out.value")[0];
        double lDiffMax = 0.0;
        double lMagMax = 0.0;
        float lo = Float.POSITIVE_INFINITY;
        float hi = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < packN; i++) {
            lDiffMax = Math.max(lDiffMax, Math.abs(logits[i] - wantLogits[i]));
            lMagMax = Math.max(lMagMax, Math.abs(wantLogits[i]));
            lo = Math.min(lo, wantLogits[i]);
            hi = Math.max(hi, wantLogits[i]);
        }
        final double vDiff = Math.abs(value - wantValue);
        // *** EACH OUTPUT IS JUDGED AT THE SCALE ITS ERROR IS GENERATED AT. *** The logits' error grows with their
        // magnitude; the spread is that scale for a real choice, and a ONE-card pack has no spread (its logit decides
        // nothing), so the logits' own magnitude stands in. The value head has its own scale and is judged on its own:
        // dividing its error by the logit spread would let a value bug through. Both floored at 1, so a near-zero
        // output is judged on the absolute number rather than amplified by a tiny denominator.
        final double absWorst = Math.max(lDiffMax, vDiff);
        final double worst = Math.max(lDiffMax / Math.max(1.0, Math.max(hi - lo, lMagMax)),
                vDiff / Math.max(1.0, Math.abs(wantValue)));
        if (verbose) {
            double lDiff = 0.0;
            double lMag = 0.0;
            for (int i = 0; i < packN; i++) {
                lDiff = Math.max(lDiff, Math.abs(logits[i] - wantLogits[i]));
                lMag = Math.max(lMag, Math.abs(wantLogits[i]));
            }
            System.out.printf("  %-12s deck=%-3d seen=%-3d pack=%-3d seq=%-3d  argmax %d/%d  "
                    + "spread %6.2f  abs %.3e  REL %.3e  [logit diff %.3e at |logit| %.2f; value diff %.3e at |value| %.3f]%n",
                    k.name, deckN, seenN, packN, seqN,
                    argmax(logits), argmax(wantLogits), hi - lo, absWorst, worst, lDiff, lMag, vDiff,
                    Math.abs(wantValue));
        }
        return worst;
    }

    private static void requireAllTrue(Map<String, float[]> c, String name, int n) {
        final float[] m = c.get(name);
        if (m == null) {
            throw new IllegalStateException("case is missing " + name);
        }
        for (int i = 0; i < n; i++) {
            if (m[i] == 0f) {
                throw new IllegalStateException(name + " has a false slot. Java expresses masking "
                        + "by passing only the real entries, so a partially-masked case cannot be "
                        + "run here -- and the transformer would additionally need a padding mask "
                        + "it does not implement.");
            }
        }
    }

    private static int argmax(float[] a) {
        int best = 0;
        for (int i = 1; i < a.length; i++) {
            if (a[i] > a[best]) {
                best = i;
            }
        }
        return best;
    }
}
