package forge.azbridge;

import java.io.IOException;
import java.util.List;
import java.util.Map;

/**
 * Reads the {@code AZB1} blob {@code tools/export_builder_weights.py} writes and assembles a
 * {@link BuilderNet}. Same contract as {@link DraftNetLoader}: every tensor fetched by name with
 * its shape checked, the signature RECOMPUTED over the weight bytes rather than merely read, and a
 * tensor the loader never consumes treated as a defect ({@link SetNetBlob} owns all three).
 */
final class BuilderNetLoader {
    private static final String MAGIC = "AZB1";

    /**
     * *** HEADS THE AUTOREGRESSIVE BUILD DOES NOT USE, NAMED RATHER THAN IGNORED. ***
     * The blob carries a whole DeckBuilderNet so a checkpoint round-trips, but the pod's build is
     * the AR decode: pick one card, 40 times, from {@code query_head}. Four modules take no part.
     * They are listed instead of being skipped silently, because "unread tensor" is otherwise a
     * REAL error meaning Python grew a module Java does not implement -- and a blanket exemption
     * would retire that guard for every future addition too.
     *
     * <ul>
     *   <li>{@code qty_head}, {@code pres_head} -- the split presence/quantity head, used only by
     *       the ONE-SHOT hurdle decode. The AR path carries quantity in its own target.</li>
     * </ul>
     *
     * <p>{@code sb_head} and {@code opp_proj} are read: they are the sideboard path ({@link BuilderNet#sideboard}).
     *
     * <p>{@code meta_pool} is not on this list either -- the net is exported with
     * {@code use_meta=False}, so the tensor does not exist at all. See {@link BuilderNet}.
     */
    private static final String[] UNUSED_PREFIXES = {
        "qty_head.", "pres_head.",
    };

    /** The blob (SetNetBlob: tensors, signature, parity cases); the fields below alias it for the parity main. */
    final SetNetBlob blob;
    final Map<String, float[]> tensors;
    final Map<String, int[]> shapes;
    final List<SetNetBlob.Case> cases;

    final String signature;
    final int dModel;
    final int staticDim;
    final int ctxDim;
    final int nHeads;
    final int sbCtx;

    private BuilderNetLoader(SetNetBlob b) {
        blob = b;
        tensors = b.tensors;
        shapes = b.shapes;
        cases = b.cases;
        signature = b.signature;
        dModel = b.header[0];
        staticDim = b.header[1];
        ctxDim = b.header[2];
        nHeads = b.header[3];
        sbCtx = b.header[4];
    }

    static BuilderNetLoader read(String path) throws IOException {
        final BuilderNetLoader L = new BuilderNetLoader(SetNetBlob.read(path, MAGIC, "builder-net", 5));
        if (L.ctxDim != 3 * L.dModel) {
            throw new IllegalStateException("DeckBuilderNet pools deck/pool/format with the "
                    + "metagame context cut, so ctx must be 3*d = " + (3 * L.dModel)
                    + "; blob says " + L.ctxDim + ". A 4*d blob is a pre-cut export.");
        }
        return L;
    }

    /**
     * The land net's {@code land.log_sigma}, the width of its land-count distribution. Only the
     * land net's blob carries it, and reading it is what marks it consumed -- so a land blob handed
     * to a role that never asks for it still fails build()'s unread-tensor check.
     */
    float landLogSigma() {
        return get("land.log_sigma", 1)[0];
    }

    /**
     * The land net's {@code land.offset}: lands added to 40 x its land-slot share. Initialised at
     * +1.3 because the warm-start builder imitated humans who play fewer BASICS and fill the rest
     * with drafted duals; on a set with few nonbasics it kept the basics habit and under-landed.
     */
    float landOffset() {
        return get("land.offset", 1)[0];
    }

    float[] get(String name, int expected) {
        return blob.get(name, expected);
    }

    private SetPolicyNet.Linear linear(String prefix, int in, int out) {
        return blob.linear(prefix, in, out);
    }

    private SetPolicyNet.Mlp mlp(String prefix, int in, int hid, int out) {
        return blob.mlp(prefix, in, hid, out);
    }

    private SetPool pool(String prefix) {
        return blob.pool(prefix, dModel, nHeads);
    }

    BuilderNet build() {
        final int d = dModel;
        final int ctx = ctxDim;
        // set_pool is the DECK encoder and pool_encoder is the POOL encoder -- the names do not
        // line up with the roles, and swapping them loads cleanly and scores every candidate
        // against the wrong context.
        final SetPolicyNet core = new SetPolicyNet(d, staticDim,
                linear("card_proj.0", staticDim + SetPolicyNet.COUNT_DIM, d),
                get("card_proj.1.weight", d), get("card_proj.1.bias", d),
                linear("card_proj.3", d, d),
                java.util.Arrays.asList(pool("set_pool"), pool("pool_encoder"),
                        pool("format_pool")),
                BuilderNet.condOrder(mlp("skill_proj", BuilderNet.SKILL_FEATS, d, ctx),
                        mlp("event_proj", 1, d, ctx),
                        hasBoard() ? mlp("board_proj", BuilderNet.BOARD_CTX, d, ctx) : null,
                        hasLand() ? mlp("land_proj", 1, d, ctx) : null),
                mlp("query_head", ctx, d, d),
                mlp("value_head", ctx, d, 1));

        final SetPolicyNet.Mlp oppProj = mlp("opp_proj", BuilderNet.SB_CTX, d, ctx);
        final SetPolicyNet.Mlp sbHead = mlp("sb_head", ctx, d, 2 * d);
        final SetPolicyNet.Mlp sbWwd = tensors.containsKey("sb_wwd_proj.0.weight")
                ? mlp("sb_wwd_proj", BuilderNet.SB_WWD, d, d) : null;
        final SetPolicyNet.Mlp manaFeat = tensors.containsKey("mana_feat_proj.0.weight")
                ? mlp("mana_feat_proj", ManaSim.FEATS, d, d) : null;
        // *** THE PICK HEAD IS PART OF THE FUNCTION ONLY WHEN pick_on SAYS SO *** (as in DraftNetLoader): a blob
        // written before the head has none of its tensors; one that carries them is read whole either way, and with
        // pick_on = 0 Python skips the residual, so Java must too.
        SetPolicyNet.PickHead pick = null;
        if (tensors.containsKey("pick_on")) {
            final float on = get("pick_on", 1)[0];
            final SetPolicyNet.PickHead h = new SetPolicyNet.PickHead(linear("pick_proj", ctx, d),
                    mlp("pick_mlp", 3 * d, d, 1));
            if (on != 0f && on != 1f) {
                throw new IllegalStateException("pick_on is " + on + ", expected 0 or 1");
            }
            pick = on == 1f ? h : null;
        }
        // The land-count input's scale and the land head's first count travel in the blob: Python's net.LAND_INPUT_*
        // and LAND_HEAD_MIN are their only definition.
        final float[] landScale = hasLand() ? get("land_input.scale", 2) : new float[]{0f, 1f};
        SetPolicyNet.Mlp landHead = null;
        int landHeadMin = 0;
        if (tensors.containsKey("land_count_head.0.weight")) {
            landHead = mlp("land_count_head", ctx, d, shapes.get("land_count_head.2.bias")[0]);
            landHeadMin = Math.round(get("land_head.min", 1)[0]);
        }
        // the expected field, read by the sideboard query (DeckBuilderNet.enable_field)
        final SetPool fieldPool = tensors.containsKey("field_pool.query") ? pool("field_pool") : null;
        final SetPolicyNet.Mlp fieldProj = fieldPool != null ? mlp("field_proj", d, d, ctx) : null;
        final List<String> unread = blob.unread(k -> {
            for (String pfx : UNUSED_PREFIXES) {
                if (k.startsWith(pfx)) {
                    return true;
                }
            }
            return false;
        });
        if (!unread.isEmpty()) {
            throw new IllegalStateException(unread.size() + " tensor(s) were never read and are not"
                    + " on the known-unused list, so Java is not computing Python's function: "
                    + unread);
        }
        final BuilderNet net = new BuilderNet(core, hasBoard(), oppProj, sbHead, sbWwd, pick, hasLand(), landScale[0],
                landScale[1], landHead, landHeadMin);
        if (manaFeat != null) {
            net.setManaFeatProj(manaFeat);
        }
        if (fieldPool != null) {
            net.setField(fieldPool, fieldProj);
        }
        net.setSource(this);
        return net;
    }

    /** The blob carries the between-games rebuild input (a builder trained with DeckBuilderNet(board=True)). */
    boolean hasBoard() {
        return tensors.containsKey("board_proj.0.weight");
    }

    /** The blob's spell net reads the land count its spells are built for (DeckBuilderNet(land_input=True)). */
    boolean hasLand() {
        return tensors.containsKey("land_proj.0.weight");
    }
}
