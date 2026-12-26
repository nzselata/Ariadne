package forge.azbridge;

import java.io.IOException;
import java.util.Map;

/**
 * Reads the {@code AZD1} blob {@code tools/export_draft_weights.py} writes, and assembles a
 * {@link DraftNet}.
 *
 * <p>*** EVERY TENSOR IS FETCHED BY NAME AND ITS SHAPE IS CHECKED. ***
 * The failure this guards is not a crash -- it is a load that succeeds against the wrong tensor and
 * computes a plausible wrong answer. So {@link #get} refuses a missing name and refuses a shape
 * mismatch, and {@link #load} refuses any tensor in the file it did not consume: an unread tensor
 * means Python grew a module that Java does not implement, which is exactly how the last encoder
 * pair drifted apart while both sides kept running.
 *
 * <p>The blob also carries a SIGNATURE over the weights and recorded parity cases. The signature
 * is the same contract as {@code layout_hash} and {@code matrix_sig} elsewhere in this bridge:
 * refused at load, never warned about. {@link DraftNetParity} runs the cases. Reading, the signature check and
 * the tensor bookkeeping are {@link SetNetBlob}'s.
 */
final class DraftNetLoader {
    private static final String MAGIC = "AZD2";      // AZD1 carried a single parity case

    /** The blob (SetNetBlob: tensors, signature, parity cases); the fields below alias it for the parity main. */
    final SetNetBlob blob;
    final Map<String, float[]> tensors;
    final Map<String, int[]> shapes;
    final java.util.List<SetNetBlob.Case> cases;

    final String signature;
    final int dModel;
    final int staticDim;
    final int ctxDim;
    final int nHeads;
    final int nLayers;
    final int maxSeq;

    private DraftNetLoader(SetNetBlob b) {
        blob = b;
        tensors = b.tensors;
        shapes = b.shapes;
        cases = b.cases;
        signature = b.signature;
        dModel = b.header[0];
        staticDim = b.header[1];
        ctxDim = b.header[2];
        nHeads = b.header[3];
        nLayers = b.header[4];
        maxSeq = b.header[5];
    }

    static DraftNetLoader read(String path) throws IOException {
        final DraftNetLoader L = new DraftNetLoader(SetNetBlob.read(path, MAGIC, "draft-net", 6));
        if (L.ctxDim != 3 * L.dModel) {
            throw new IllegalStateException("DraftNet pools deck/pack/format, so ctx must be 3*d = "
                    + (3 * L.dModel) + "; blob says " + L.ctxDim);
        }
        return L;
    }

    /** A weight tensor by name, with its element count checked. */
    float[] get(String name, int expected) {
        return blob.get(name, expected);
    }

    private SetPolicyNet.Linear linear(String prefix, int in, int out) {
        return blob.linear(prefix, in, out);
    }

    /** The Linear -> GELU -> Linear shape every head and conditioning module uses. */
    private SetPolicyNet.Mlp mlp(String prefix, int in, int hid, int out) {
        return blob.mlp(prefix, in, hid, out);
    }

    private SetPool pool(String prefix) {
        return blob.pool(prefix, dModel, nHeads);
    }

    private TransformerEnc.Layer encLayer(int i) {
        final int d = dModel;
        final int ff = 2 * d;      // dim_feedforward = 2*d_model, NOT torch's default 2048
        final String p = "seq_encoder.layers." + i + ".";
        return new TransformerEnc.Layer(d, nHeads, ff,
                get(p + "self_attn.in_proj_weight", 3 * d * d),
                get(p + "self_attn.in_proj_bias", 3 * d),
                get(p + "self_attn.out_proj.weight", d * d),
                get(p + "self_attn.out_proj.bias", d),
                get(p + "linear1.weight", ff * d), get(p + "linear1.bias", ff),
                get(p + "linear2.weight", d * ff), get(p + "linear2.bias", d),
                get(p + "norm1.weight", d), get(p + "norm1.bias", d),
                get(p + "norm2.weight", d), get(p + "norm2.bias", d));
    }

    DraftNet build() {
        final int d = dModel;
        final int ctx = ctxDim;
        final SetPolicyNet core = new SetPolicyNet(d, staticDim,
                linear("card_proj.0", staticDim + SetPolicyNet.COUNT_DIM, d),
                get("card_proj.1.weight", d), get("card_proj.1.bias", d),
                linear("card_proj.3", d, d),
                java.util.Arrays.asList(pool("deck_pool"), pool("pack_pool"), pool("format_pool")),
                DraftNet.condOrder(
                        mlp("skill_proj", DraftNet.SKILL_FEATS, d, ctx),
                        mlp("event_proj", 1, d, ctx),
                        mlp("pos_proj", DraftNet.POS_FEATS, d, ctx),
                        mlp("rank_proj", DraftNet.RANK_FEATS, d, ctx),
                        mlp("seq_proj", d, d, ctx),
                        mlp("seen_proj", d, d, ctx),
                        mlp("pool_proj", DraftNet.POOL_FEATS, d, ctx)),
                mlp("query_head", ctx, d, d),
                mlp("value_head", ctx, d, 1));

        final TransformerEnc.Layer[] layers = new TransformerEnc.Layer[nLayers];
        for (int i = 0; i < nLayers; i++) {
            layers[i] = encLayer(i);
        }
        final float[] pipF = get("pip_cols", 5);
        final int[] pipCols = new int[5];
        for (int c = 0; c < 5; c++) {
            pipCols[c] = Math.round(pipF[c]);
        }
        // *** THE PICK HEAD IS PART OF THE FUNCTION ONLY WHEN pick_on SAYS SO. ***
        // A blob exported before the head existed has none of its tensors and computes the pointer
        // alone, exactly as it was trained. A blob that carries them is read whole either way --
        // shapes checked, nothing left unread -- but with pick_on = 0 Python skips the residual, so
        // Java must too: an off head is not a zero head once anything has moved it.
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
        final DraftNet net = new DraftNet(core,
                mlp("recency_proj", 2, d, d),
                mlp("rank_film", DraftNet.RANK_FEATS, d, 2 * d),
                pool("seen_pool"), pool("seq_pool"),
                new TransformerEnc(layers),
                get("seq_pos.weight", maxSeq * d), maxSeq, pipCols, pick);

        // *** THE SYNERGY INPUT IS OPTIONAL, AS THE PICK HEAD IS. *** A blob exported before it carries none of its tensors
        // and computes exactly what it trained; one that carries them is read whole. Whether its last layer has moved from
        // the zero init is recorded, so a drafter whose function depends on the input refuses to run without it.
        if (tensors.containsKey("syn_proj.2.weight")) {
            boolean moved = false;
            for (final String n : new String[]{"syn_proj.2.weight", "syn_proj.2.bias"}) {
                for (final float v : tensors.get(n)) {
                    moved |= v != 0f;
                }
            }
            net.setSynergy(mlp("syn_proj", DraftNet.SYN_FEATS, d, d), moved);
        }
        // the curve input: optional in the same way, its last layer's movement recorded the same way
        if (tensors.containsKey("cast_proj.2.weight")) {
            boolean moved = false;
            for (final String n : new String[]{"cast_proj.2.weight", "cast_proj.2.bias"}) {
                for (final float v : tensors.get(n)) {
                    moved |= v != 0f;
                }
            }
            net.setCastability(mlp("cast_proj", DraftNet.CAST_FEATS, d, d), moved);
        }
        // the play input: optional in the same way, its last layer's movement recorded the same way
        if (tensors.containsKey("play_proj.2.weight")) {
            boolean moved = false;
            for (final String n : new String[]{"play_proj.2.weight", "play_proj.2.bias"}) {
                for (final float v : tensors.get(n)) {
                    moved |= v != 0f;
                }
            }
            net.setPlay(mlp("play_proj", DraftNet.PLAY_FEATS, d, d), moved);
        }
        // the lateness and seen-timing inputs: optional in the same way, their last layers' movement recorded the same way
        if (tensors.containsKey("lateness_proj.2.weight")) {
            boolean moved = false;
            for (final String n : new String[]{"lateness_proj.2.weight", "lateness_proj.2.bias"}) {
                for (final float v : tensors.get(n)) {
                    moved |= v != 0f;
                }
            }
            net.setLateness(mlp("lateness_proj", DraftNet.LATENESS_FEATS, d, d), moved);
        }
        if (tensors.containsKey("seen_timing_proj.2.weight")) {
            boolean moved = false;
            for (final String n : new String[]{"seen_timing_proj.2.weight", "seen_timing_proj.2.bias"}) {
                for (final float v : tensors.get(n)) {
                    moved |= v != 0f;
                }
            }
            net.setSeenTiming(mlp("seen_timing_proj", DraftNet.SEEN_TIMING_FEATS, d, d), moved);
        }

        // *** AN UNREAD TENSOR IS A DEFECT, NOT SPARE DATA. ***
        // It means Python carries a module this loader does not implement -- which runs, and
        // computes a different function than the trained net. That is the exact failure the old
        // Java/Python encoder pair died of.
        final java.util.List<String> unread = blob.unread(k -> false);
        if (!unread.isEmpty()) {
            throw new IllegalStateException(unread.size() + " tensor(s) in the blob were never "
                    + "read, so Java is not computing Python's function: " + unread);
        }
        return net;
    }
}
