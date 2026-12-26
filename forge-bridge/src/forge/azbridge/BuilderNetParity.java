package forge.azbridge;

import java.util.Map;

/**
 * Does the Java {@link BuilderNet} compute what torch's DeckBuilderNet computes?
 *
 * <p>Same contract as {@link DraftNetParity}, on the second net. The cases cover {@code step0}
 * (the deck pool sees an EMPTY set -- the shape that was a live bug in {@link SetPool}),
 * {@code step1}, {@code mid_build}, and {@code zero_limits} (out-of-pool slots at limit 0, which is
 * how a shared candidate axis carries per-seat pools).
 *
 * <p>The planted defects are the mistakes that are specific to THIS net -- each runs happily and
 * computes a different function:
 *
 * <pre>
 *   swap_pools      set_pool and pool_encoder exchanged. The names do not line up with the roles
 *                   (set_pool is the DECK encoder), so this is the natural transcription error.
 *   deck_all_slots  pool the deck over every slot instead of counts > 0.
 *   pool_all_slots  pool the pool over every slot instead of limits > 0, so zero-limit
 *                   out-of-pool cards join the context.
 *   no_skill        drop skill conditioning (zero-init: invisible on a fresh net).
 *   no_event        drop event conditioning.
 *   no_board        drop the between-games rebuild context (only a net with board_proj has a case
 *                   that reads it, the {@code board} case).
 *   no_opp          drop opp_proj from the sideboard path (the {@code sideboard} case).
 *   no_field        drop the expected field from the sideboard query (the {@code sideboard_field} case).
 *   no_sbwwd        drop the sideboard path's per-card value input (a net with sb_wwd_proj only).
 *   no_pick         drop the residual pick scorer (a net with it switched on only).
 *   no_land         drop the land-count input (a spell net with land_proj only).
 *   pick_order      build the pick scorer's input as [p; t; t*p] instead of [t; p; t*p].
 * </pre>
 */
public final class BuilderNetParity {
    private BuilderNetParity() {}

    private static final String[] DEFECTS = {
        "swap_pools", "deck_all_slots", "pool_all_slots", "no_skill", "no_event", "no_board", "no_opp", "no_field",
        "no_sbwwd", "no_pick", "pick_order", "no_land",
    };

    /** Set from the measured floor, as in {@link DraftNetParity}; see its note. */
    private static final double TOL = 1e-5;

    /**
     * |Java - Python| over max(1, |Python|): absolute for outputs below 1, where TOL was measured, relative above it.
     * *** NOT A LOOSER BAR. *** A trained constructed spell net scores logits an order of magnitude larger than the
     * limited nets did, and single-precision rounding grows with the magnitude: an absolute bar fails a correct port
     * there, and loosening it would let a real defect through on the small outputs.
     */
    private static double err(float got, float want) {
        return Math.abs((double) got - want) / Math.max(1.0, Math.abs((double) want));
    }

    public static void main(String[] args) throws Exception {
        final ToolArgs ta = ToolArgs.parse("buildernetparity", args, "all-defects", "defect");
        final String path = ta.positional().isEmpty() ? "data/az/builder_net.bin" : ta.positional().get(0);
        final boolean allDefects = Boolean.parseBoolean(ta.str("all-defects", "false"));
        final String defectArg = ta.str("defect", "");
        System.out.println(ta.describe());
        final BuilderNetLoader L = BuilderNetLoader.read(path);
        if (L.tensors.containsKey("land.log_sigma")) {
            System.out.printf("  land net: sigma %.4f, offset %+.4f%n", Math.exp(L.landLogSigma()),
                    L.landOffset());
        }
        final BuilderNet net = L.build();
        System.out.printf("BuilderNet parity: %s%n  signature %s%n"
                + "  d_model=%d static_dim=%d ctx=%d heads=%d%n  %d weight tensors, %d cases, pick head %s%n",
                path, L.signature, L.dModel, L.staticDim, L.ctxDim, L.nHeads,
                L.tensors.size(), L.cases.size(), net.hasPickHead() ? "on" : "off");

        if (allDefects) {
            int caught = 0;
            int planted = 0;
            for (String d : DEFECTS) {
                if (d.equals("no_sbwwd") && !net.hasSbWwd()) {
                    continue;
                }
                if (d.equals("no_board") && !net.hasBoard()) {
                    continue;                       // nothing to drop
                }
                if (d.equals("no_land") && !net.hasLand()) {
                    continue;
                }
                if (d.equals("no_opp") && L.cases.stream().noneMatch(k -> k.in.containsKey("in.opp_colors"))) {
                    continue;                       // no case reads opp_proj (the constructed spell net's 15 has none)
                }
                if (d.equals("no_opp") && zero(L, "opp_proj.2.weight") && zero(L, "opp_proj.2.bias")) {
                    // opp_proj's output layer is zero-initialised and only sideboard training moves it: dropping a term
                    // that is identically zero computes the same function, so no case can tell
                    System.out.printf("  defect %-16s skipped: this blob's opp_proj output is zero (never trained)%n", d);
                    continue;
                }
                if (d.equals("no_field") && !net.hasField()) {
                    continue;
                }
                if ((d.equals("no_pick") || d.equals("pick_order")) && !net.hasPickHead()) {
                    System.out.printf("  defect %-16s skipped: this blob's pick head is off%n", d);
                    continue;
                }
                planted++;
                net.defect = d;
                final double diff = runAll(net, L, false);
                final boolean fails = !(diff <= TOL) || Double.isNaN(diff);
                System.out.printf("  defect %-16s max|diff| = %-10.3e  %s%n", d, diff,
                        fails ? "caught" : "*** NOT CAUGHT ***");
                if (fails) {
                    caught++;
                }
            }
            net.defect = "";
            System.out.printf("%n%d of %d planted defects caught%n", caught, planted);
            if (caught != planted) {
                System.out.println("A defect the check does not catch is a hole in the check.");
                System.exit(1);
            }
        } else {
            net.defect = defectArg;
        }

        final double diff = runAll(net, L, true);
        System.out.printf("%nWORST max|diff| across all cases: %.3e%n", diff);
        if (!(diff <= TOL)) {
            System.out.println("PARITY FAILED -- Java is not computing the trained function.");
            System.exit(1);
        }
        System.out.println("parity OK");
    }

    /** Whether the blob's tensor {@code name} is all zeros (false when absent). */
    private static boolean zero(BuilderNetLoader L, String name) {
        final float[] t = L.tensors.get(name);
        if (t == null) {
            return false;
        }
        for (float v : t) {
            if (v != 0f) {
                return false;
            }
        }
        return true;
    }

    /**
     * Refuses a builder blob whose Java net does not compute its own recorded torch outputs, at load, as
     * DraftNetParity.checkAtLoad does for the drafter: a blob with no cases cannot be checked and is not loaded. Runs on
     * a separate instance built from {@code L}, so call it after the role's own reads (a land net's scalars): build()
     * refuses a blob with tensors nobody read, which is what catches a blob handed to the wrong role.
     */
    static double checkAtLoad(String path, BuilderNetLoader L) {
        if (L.cases.isEmpty()) {
            throw new IllegalStateException(path + " carries no parity cases: it cannot be checked, so it is not loaded");
        }
        final double worst = runAll(L.build(), L, false);
        if (!(worst <= TOL)) {
            throw new IllegalStateException(String.format("%s fails its own parity cases: worst |diff| %.3e > %.0e -- "
                    + "Java is not computing the trained function (run forge.azbridge.BuilderNetParity on it)",
                    path, worst, TOL));
        }
        return worst;
    }

    private static double runAll(BuilderNet net, BuilderNetLoader L, boolean verbose) {
        double worst = 0.0;
        for (SetNetBlob.Case k : L.cases) {
            worst = Math.max(worst, run(net, L, k, verbose));
        }
        return worst;
    }

    private static double run(BuilderNet net, BuilderNetLoader L, SetNetBlob.Case k,
                              boolean verbose) {
        final Map<String, float[]> c = k.in;
        final int slots = k.shape.get("in.deck_counts")[1];
        final int fmtN = k.shape.get("in.format_static")[1];

        final BuilderNet.Scratch s = net.scratch(slots, fmtN);
        final float[] formatCtx = net.poolFormat(c.get("in.format_static"), fmtN, s);

        final float[] logits = new float[slots];
        final boolean[] legal = new boolean[slots];
        final float landCount = c.containsKey("in.land_count") ? c.get("in.land_count")[0] : BuilderNet.NO_LAND_COUNT;
        final float value = net.forward(c.get("in.deck_static"), c.get("in.deck_counts"),
                c.get("in.deck_limits"), slots, formatCtx,
                c.get("in.skill")[0], c.get("in.is_traditional")[0], c.get("in.board_ctx"), landCount,
                c.get("in.mana_feats"), logits, legal, s);
        double landDiff = 0.0;
        if (c.containsKey("out.land_logits")) {
            final float[] want = c.get("out.land_logits");
            final float[] got = new float[net.landHeadCounts()];
            net.landCountLogits(s, got);
            if (got.length != want.length) {
                throw new IllegalStateException(k.name + ": the land head scores " + got.length + " counts, Python "
                        + want.length);
            }
            for (int i = 0; i < got.length; i++) {
                landDiff = Math.max(landDiff, err(got[i], want[i]));
            }
            if (verbose) {
                System.out.printf("  %-12s land-count head (%d counts from %d)  max|diff| %.3e%n", k.name, got.length,
                        net.landHeadMin(), landDiff);
            }
        }

        if (c.containsKey("out.sb_in")) {
            // The sideboard path: in/out logits over the slots the pool holds. A field case recomputes the field from
            // its decks' counts: each through the deck encoder, then the field pool.
            final float[] li = new float[slots];
            final float[] lo = new float[slots];
            float[] fieldCtx = null;
            if (c.containsKey("in.field_counts")) {
                final int kf = k.shape.get("in.field_counts")[0];
                final float[] fc = c.get("in.field_counts");
                final float[] vecs = new float[kf * net.dModel()];
                for (int f = 0; f < kf; f++) {
                    final float[] v = net.deckVector(c.get("in.deck_static"),
                            java.util.Arrays.copyOfRange(fc, f * slots, (f + 1) * slots), c.get("in.deck_limits"),
                            slots, s);
                    System.arraycopy(v, 0, vecs, f * net.dModel(), net.dModel());
                }
                fieldCtx = net.fieldContext(vecs, kf, s);
            }
            net.sideboard(c.get("in.deck_static"), c.get("in.deck_counts"), c.get("in.deck_limits"), slots, formatCtx,
                    c.get("in.skill")[0], c.get("in.is_traditional")[0], landCount, c.get("in.opp_colors"),
                    c.get("in.sb_wwd"), fieldCtx, li, lo, s);
            final float[] wi = c.get("out.sb_in");
            final float[] wo = c.get("out.sb_out");
            final float[] lim = c.get("in.deck_limits");
            double w = 0.0;
            for (int i = 0; i < slots; i++) {
                if (lim[i] > 0f) {
                    w = Math.max(w, Math.max(err(li[i], wi[i]), err(lo[i], wo[i])));
                }
            }
            if (verbose) {
                System.out.printf("  %-12s slots=%-3d sideboard in/out  max|diff| %.3e%n", k.name, slots, w);
            }
            return w;
        }
        final float[] wantLogits = c.get("out.logits");
        final float[] wantLegal = c.get("in.cand_legal");
        final float wantValue = c.get("out.value")[0];
        double worst = Math.max(err(value, wantValue), landDiff);
        int nLegal = 0;
        for (int i = 0; i < slots; i++) {
            // *** ONLY LEGAL SLOTS ARE COMPARED, AND THE MASK ITSELF IS COMPARED FIRST. ***
            // torch writes -inf into illegal slots; Java leaves them as the raw dot product and
            // hands back a boolean mask instead. Those are the same policy, so the check is that
            // the MASKS agree and the legal logits agree -- comparing an -inf against a finite
            // number would fail on a difference that is only a representation.
            if (legal[i] != (wantLegal[i] != 0f)) {
                throw new IllegalStateException(k.name + ": legality disagrees at slot " + i
                        + " (java " + legal[i] + ", torch " + (wantLegal[i] != 0f) + ")");
            }
            if (legal[i]) {
                worst = Math.max(worst, err(logits[i], wantLogits[i]));
                nLegal++;
            }
        }
        if (verbose) {
            System.out.printf("  %-12s slots=%-3d legal=%-3d fmt=%d  value %+.6f vs %+.6f  "
                    + "max|diff| %.3e%n", k.name, slots, nLegal, fmtN, value, wantValue, worst);
        }
        return worst;
    }
}
