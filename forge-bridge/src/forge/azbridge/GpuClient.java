package forge.azbridge;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicLong;

/**
 * -Daz.gpu: the gameplay nets' forward on the GPU, in this JVM ({@link GpuNetJ}). This holds the switches, where the
 * CUDA libraries come from, and the run's readout.
 *
 * <p>The CUDA runtime, cuBLAS and NVRTC are the DLLs the checkout's torch install carries (.venv/Lib/site-packages/
 * torch/lib), so nothing is installed for this. The JVM needs
 * {@code --enable-native-access=ALL-UNNAMED} (the final java.lang.foreign API, JDK 22+).
 */
final class GpuClient {

    static final boolean ON = Job.flag("gpu");
    static final boolean CHECK = ON && AzFlags.on("gpucheck");

    static final AtomicLong CALLS = new AtomicLong();
    static final AtomicLong BOARDS = new AtomicLong();
    static final AtomicLong WAIT_NS = new AtomicLong();
    /** -Daz.gpucheck: boards compared, and the largest |gpu - cpu| over trunk outputs and over values. */
    static final AtomicLong CHECKED = new AtomicLong();
    static final java.util.concurrent.atomic.DoubleAccumulator MAX_HIDDEN_DIFF =
            new java.util.concurrent.atomic.DoubleAccumulator(Math::max, 0.0);
    static final java.util.concurrent.atomic.DoubleAccumulator MAX_VALUE_DIFF =
            new java.util.concurrent.atomic.DoubleAccumulator(Math::max, 0.0);
    /** -Daz.gpucheck: the largest |gpu - cpu| over trunk INPUTS (pooled blocks and scalars), read back per board. */
    static final java.util.concurrent.atomic.DoubleAccumulator MAX_X_DIFF =
            new java.util.concurrent.atomic.DoubleAccumulator(Math::max, 0.0);

    private GpuClient() {
    }

    /**
     * The directory holding cudart / cuBLAS / NVRTC: this checkout's torch install, found above the class path, else in
     * the repo the run names (-Daz.repo), for classes compiled outside it.
     */
    static Path torchLib() {
        final String repo = Job.str("repo", "");
        if (!repo.isEmpty()) {
            final Path lib = Path.of(repo, ".venv", "Lib", "site-packages", "torch", "lib");
            if (Files.exists(lib.resolve("cudart64_12.dll"))) {
                return lib;
            }
        }
        try {
            Path p = Path.of(GpuClient.class.getProtectionDomain().getCodeSource().getLocation().toURI());
            while (p != null) {
                final Path lib = p.resolve(".venv").resolve("Lib").resolve("site-packages").resolve("torch").resolve("lib");
                if (Files.exists(lib.resolve("cudart64_12.dll"))) {
                    return lib;
                }
                p = p.getParent();
            }
        } catch (java.net.URISyntaxException e) {
            throw new IllegalStateException(e);
        }
        throw new IllegalStateException("-Daz.gpu: no .venv/Lib/site-packages/torch/lib with cudart64_12.dll in -Daz.repo "
                + "or above the class path");
    }

    static String readout() {
        final long c = CALLS.get();
        final long b = BOARDS.get();
        final long p = GpuNetJ.PASSES.get();
        return String.format("GPU: %s, %,d calls, %,d boards (%.1f per call), %.2f ms waited per call; %,d passes, "
                        + "%.1f boards per pass, %.2f ms per pass (chunks %s)%s",
                ON ? "ON (policy net and judge)" : "OFF", c, b, (double) b / Math.max(1, c), WAIT_NS.get() / 1e6 / Math.max(1, c), p,
                (double) GpuNetJ.PASS_BOARDS.get() / Math.max(1, p), GpuNetJ.PASS_NS.get() / 1e6 / Math.max(1, p),
                java.util.Arrays.toString(GpuNetJ.CHUNKS),
                CHECK ? String.format(", CHECK %,d boards: max |gpu-cpu| trunk input %.2e, trunk %.2e, value %.2e",
                        CHECKED.get(), MAX_X_DIFF.get(), MAX_HIDDEN_DIFF.get(), MAX_VALUE_DIFF.get()) : "")
                + (GpuNetJ.INV_CHECK > 0 ? String.format(", INVARIANCE %,d boards re-run alone, %,d differ",
                        GpuNetJ.INV_BOARDS.get(), GpuNetJ.INV_BAD.get()) : "") + GpuNetJ.passHistogram() + GpuNetJ.profReadout() + GpuNetJ.packReadout();
    }
}
