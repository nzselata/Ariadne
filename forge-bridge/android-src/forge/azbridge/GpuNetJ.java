package forge.azbridge;

import java.nio.file.Path;
import java.util.List;

/**
 * ANDROID STAND-IN for src/forge/azbridge/GpuNetJ.java, which drives CUDA through java.lang.foreign -- an API Android's
 * runtime does not have. The signatures the rest of the code compiles against are kept; creating one fails at once,
 * so a device configured with the GPU path on (az.gpu, default on) stops at load with a message rather than running
 * something else. Keep the members in step with the real class: the Android build compiles every other source
 * against this one.
 */
final class GpuNetJ {

    static final int CHUNK = 8;
    static final int LANES = 3;
    static final int INV_CHECK = 0;
    static final java.util.concurrent.atomic.AtomicLong PASSES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PASS_BOARDS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PASS_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong INV_BOARDS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong INV_BAD = new java.util.concurrent.atomic.AtomicLong();

    record Spec(int cardDim, int cardFeat, int pool, int hidden, int trunkIn, int zones, int libZones, int libCards,
                int scalarDim, boolean hasEdges, int numRel, float[] emptyCard, float[] cardProjStatic, float[] embL1,
                float[] cpW0, float[] cpB0, float[] cpW2, float[] cpB2, float[] edgeW, float[] edgeRel, float[] zoneQ,
                float[] libQ, float[] queryCtx, float[] libCtx, float[][] trW, float[][] trB, float[] valW0, float[] valB0,
                float[] valW2, float[] valB2) {
    }

    record Packed(int[] words, float[] cpuX) {
    }

    private GpuNetJ() {
    }

    static GpuNetJ create(Spec sp, Path torchLib) {
        throw new UnsupportedOperationException("no GPU path on this platform: set az.gpu=0");
    }

    Packed pack(int[] zoneIdx, float[] zoneFeat, boolean[] rowSet, int[][] rowWords, float[] zoneW, int[] libIdx,
                float[] libW, float[] scalars, int[] edges, int nE, float[] tailVec, float[] handTailVec, int[] mdSlots,
                float[][] mdVecs) {
        throw new UnsupportedOperationException("no GPU path on this platform");
    }

    float[] forward(List<Packed> boards, float[][] hidden) {
        throw new UnsupportedOperationException("no GPU path on this platform");
    }

    static String profReadout() {
        return "";
    }
}
