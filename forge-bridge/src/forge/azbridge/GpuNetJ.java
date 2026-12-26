package forge.azbridge;


import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodType;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.LinkedBlockingQueue;

/**
 * A gameplay {@link Net}'s forward on the GPU, inside this JVM: the CUDA runtime, driver, NVRTC and cuBLAS called
 * through the incubator foreign-function API, from the DLLs the checkout's torch install already carries.
 *
 * <p>One executor thread owns the device. Game threads hand it packed boards and block; it takes every request that
 * queued while the previous pass ran and evaluates them CHUNK boards at a time: one upload, the forward, one download.
 *
 * <p>*** A BOARD'S RESULT MUST NOT DEPEND ON ITS BATCH-MATES. *** Rollout replays reproduce their base game bit for bit,
 * so every matrix product runs on the same fixed shape (CHUNK boards, or CHUNK times a fixed per-board cap), and every
 * reduction a kernel does belongs to one board, in one thread block, in a fixed order. Nothing uses atomics.
 *
 * <p>What stays on the CPU: the library tail's projected vector and the mean-draw slots' vectors, which {@link Net}
 * computes with its own memoised code and sends along, and everything after the trunk except the value logit.
 */
final class GpuNetJ {

    /** The small set of memory accessors this class uses, on the final foreign-function API. */
    static final class Ffm {
        private Ffm() {
        }

        static int getInt(MemorySegment s) {
            return s.get(ValueLayout.JAVA_INT, 0);
        }

        static void setInt(MemorySegment s, int v) {
            s.set(ValueLayout.JAVA_INT, 0, v);
        }

        static int getIntAtIndex(MemorySegment s, long i) {
            return s.getAtIndex(ValueLayout.JAVA_INT, i);
        }

        static void setIntAtIndex(MemorySegment s, long i, int v) {
            s.setAtIndex(ValueLayout.JAVA_INT, i, v);
        }

        static long getLong(MemorySegment s) {
            return s.get(ValueLayout.JAVA_LONG, 0);
        }

        static void setLong(MemorySegment s, long v) {
            s.set(ValueLayout.JAVA_LONG, 0, v);
        }

        static float getFloatAtIndex(MemorySegment s, long i) {
            return s.getAtIndex(ValueLayout.JAVA_FLOAT, i);
        }

        static void setFloat(MemorySegment s, float v) {
            s.set(ValueLayout.JAVA_FLOAT, 0, v);
        }

        static MemorySegment getAddress(MemorySegment s) {
            return s.get(ValueLayout.ADDRESS, 0);
        }

        static void setAddress(MemorySegment s, MemorySegment a) {
            s.set(ValueLayout.ADDRESS, 0, a);
        }

        static void setAddressAtIndex(MemorySegment s, long i, MemorySegment a) {
            s.setAtIndex(ValueLayout.ADDRESS, i, a);
        }

        /** A device pointer {@code off} bytes past {@code base} (device memory is never dereferenced here). */
        static MemorySegment off(MemorySegment base, long off) {
            return MemorySegment.ofAddress(base.address() + off);
        }
    }

    /**
     * The chunk sizes each lane can run, each its own engine -- kernel
     * module, scratch, pinned buffers and captured graph -- over the lane's one set of weights. A drain runs in chunks
     * of the largest size while that many boards remain, then on the smallest engine that holds the rest: one board
     * does not pay a full chunk's padding, and a large request does not pay a launch and a sync per 8 boards. Every
     * kernel computes a board's rows from that board alone in a fixed order, so a board's values do not depend on the
     * chunk size it ran in (-Daz.audit=gpuinvcheck re-runs boards alone on another engine and compares bit for bit).
     */
    static final int[] CHUNKS = parseChunks("1,2,4,8,32,64");

    private static int[] parseChunks(String spec) {
        final java.util.TreeSet<Integer> t = new java.util.TreeSet<>();
        for (String x : spec.split(",")) {
            if (!x.isBlank()) {
                final int c = Integer.parseInt(x.trim());
                if (c < 1 || (c > 8 && c % 8 != 0)) {
                    throw new IllegalArgumentException("chunk " + c + " (1..8, or a multiple of 8)");
                }
                t.add(c);
            }
        }
        if (t.isEmpty()) {
            throw new IllegalArgumentException("no chunk sizes");
        }
        final int[] a = new int[t.size()];
        int i = 0;
        for (int c : t) {
            a[i++] = c;
        }
        return a;
    }
    static final int MAX_EDGES = 24;
    private static final int ZC = ZoneEncode.MAX_CARDS;

    /** Everything the forward reads from a {@link Net}, by reference. */
    record Spec(int cardDim, int cardFeat, int pool, int hidden, int trunkIn, int zones, int libZones, int libCards,
                int scalarDim, boolean hasEdges, int numRel, float[] emptyCard, float[] cardProjStatic, float[] embL1,
                float[] cpW0, float[] cpB0, float[] cpW2, float[] cpB2, float[] edgeW, float[] edgeRel, float[] zoneQ,
                float[] libQ, float[] queryCtx, float[] libCtx, float[][] trW, float[][] trB, float[] valW0, float[] valB0,
                float[] valW2, float[] valB2) {
    }

    /** One board, packed by the calling thread. {@code words} is the record the kernels read (ints and float bits). */
    record Packed(int[] words, float[] cpuX) {
    }

    // ------------------------------------------------------------------ CUDA bindings (process-wide)

    private static final Linker L = Linker.nativeLinker();
    private static boolean loaded;
    static MethodHandle cudaStreamCreate, cudaMemcpyAsync, cudaStreamSync, cudaBeginCapture, cudaEndCapture,
            cudaGraphInstantiate, cudaGraphLaunch, cublasSetStream, cublasSetWorkspace, cudaEventCreate,
            cudaEventRecord, cudaEventElapsed;
    static MethodHandle cudaFree, cudaFreeHost, cudaStreamDestroy, cudaGraphExecDestroy, cudaGraphDestroy,
            cudaEventDestroy, cublasDestroy, cuModuleUnload, nvrtcDestroy, cuPrimaryRelease;
    static MethodHandle cudaMalloc, cudaMemcpy, cudaMallocHost, cudaMemset, cudaSync, cudaGetAttr, cudaSetDevice,
            cuInit, cuPrimaryRetain, cuCtxSetCurrent, cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel,
            nvrtcCreate, nvrtcCompile, nvrtcPtxSize, nvrtcPtx, nvrtcLogSize, nvrtcLog, cublasCreate, cublasSgemm;
    private static final Arena SCOPE = Arena.global();

    private static MethodHandle h(SymbolLookup lk, String name, Class<?> ret, MemoryLayout retL, Object... args) {
        final Class<?>[] cls = new Class<?>[args.length / 2];
        final MemoryLayout[] lay = new MemoryLayout[args.length / 2];
        for (int i = 0; i < cls.length; i++) {
            cls[i] = (Class<?>) args[2 * i];
            lay[i] = (MemoryLayout) args[2 * i + 1];
        }
        final MemorySegment sym = lk.find(name).orElseThrow(() -> new IllegalStateException("no CUDA symbol " + name));
        return L.downcallHandle(sym, retL == null ? FunctionDescriptor.ofVoid(lay) : FunctionDescriptor.of(retL, lay));
    }

    static void ok(String what, int rc) {
        if (rc != 0) {
            throw new IllegalStateException("CUDA: " + what + " returned " + rc);
        }
    }

    static synchronized void loadLibraries(Path torchLib) {
        if (loaded) {
            return;
        }
        System.load(Path.of(System.getenv("SystemRoot"), "System32", "nvcuda.dll").toString());
        for (String d : new String[]{"cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"}) {
            System.load(torchLib.resolve(d).toString());
        }
        // NVRTC's file names carry its version; take what this torch ships.
        try (var ds = Files.newDirectoryStream(torchLib, "nvrtc-builtins64_*.dll")) {
            for (Path p : ds) {
                System.load(p.toString());
            }
        } catch (java.io.IOException e) {
            throw new IllegalStateException(e);
        }
        try (var ds = Files.newDirectoryStream(torchLib, "nvrtc64_*.dll")) {
            for (Path p : ds) {
                System.load(p.toString());
            }
        } catch (java.io.IOException e) {
            throw new IllegalStateException(e);
        }
        final SymbolLookup lk = SymbolLookup.loaderLookup();
        final Class<?> I = int.class, P = MemorySegment.class, J = long.class;
        final MemoryLayout CI = ValueLayout.JAVA_INT, CP = ValueLayout.ADDRESS, CL = ValueLayout.JAVA_LONG;
        cudaSetDevice = h(lk, "cudaSetDevice", I, CI, I, CI);
        cudaFree = h(lk, "cudaFree", I, CI, P, CP);
        cudaFreeHost = h(lk, "cudaFreeHost", I, CI, P, CP);
        cudaStreamDestroy = h(lk, "cudaStreamDestroy", I, CI, P, CP);
        cudaGraphExecDestroy = h(lk, "cudaGraphExecDestroy", I, CI, P, CP);
        cudaGraphDestroy = h(lk, "cudaGraphDestroy", I, CI, P, CP);
        cudaEventDestroy = h(lk, "cudaEventDestroy", I, CI, P, CP);
        cublasDestroy = h(lk, "cublasDestroy_v2", I, CI, P, CP);
        cuModuleUnload = h(lk, "cuModuleUnload", I, CI, P, CP);
        nvrtcDestroy = h(lk, "nvrtcDestroyProgram", I, CI, P, CP);
        cuPrimaryRelease = h(lk, "cuDevicePrimaryCtxRelease", I, CI, I, CI);
        cudaMalloc = h(lk, "cudaMalloc", I, CI, P, CP, J, CL);
        cudaMallocHost = h(lk, "cudaMallocHost", I, CI, P, CP, J, CL);
        cudaMemcpy = h(lk, "cudaMemcpy", I, CI, P, CP, P, CP, J, CL, I, CI);
        cudaMemset = h(lk, "cudaMemset", I, CI, P, CP, I, CI, J, CL);
        cudaSync = h(lk, "cudaDeviceSynchronize", I, CI);
        cudaStreamCreate = h(lk, "cudaStreamCreateWithFlags", I, CI, P, CP, I, CI);
        cudaMemcpyAsync = h(lk, "cudaMemcpyAsync", I, CI, P, CP, P, CP, J, CL, I, CI, P, CP);
        cudaStreamSync = h(lk, "cudaStreamSynchronize", I, CI, P, CP);
        cudaBeginCapture = h(lk, "cudaStreamBeginCapture", I, CI, P, CP, I, CI);
        cudaEndCapture = h(lk, "cudaStreamEndCapture", I, CI, P, CP, P, CP);
        cudaGraphInstantiate = h(lk, "cudaGraphInstantiate", I, CI, P, CP, P, CP, J, CL);
        cudaGraphLaunch = h(lk, "cudaGraphLaunch", I, CI, P, CP, P, CP);
        cublasSetStream = h(lk, "cublasSetStream_v2", I, CI, P, CP, P, CP);
        cudaEventCreate = h(lk, "cudaEventCreate", I, CI, P, CP);
        cudaEventRecord = h(lk, "cudaEventRecord", I, CI, P, CP, P, CP);
        cudaEventElapsed = h(lk, "cudaEventElapsedTime", I, CI, P, CP, P, CP, P, CP);
        cublasSetWorkspace = h(lk, "cublasSetWorkspace_v2", I, CI, P, CP, P, CP, J, CL);
        cudaGetAttr = h(lk, "cudaDeviceGetAttribute", I, CI, P, CP, I, CI, I, CI);
        cuInit = h(lk, "cuInit", I, CI, I, CI);
        cuPrimaryRetain = h(lk, "cuDevicePrimaryCtxRetain", I, CI, P, CP, I, CI);
        cuCtxSetCurrent = h(lk, "cuCtxSetCurrent", I, CI, P, CP);
        cuModuleLoadData = h(lk, "cuModuleLoadData", I, CI, P, CP, P, CP);
        cuModuleGetFunction = h(lk, "cuModuleGetFunction", I, CI, P, CP, P, CP, P, CP);
        cuLaunchKernel = h(lk, "cuLaunchKernel", I, CI, P, CP, I, CI, I, CI, I, CI, I, CI, I, CI, I, CI, I, CI, P, CP,
                P, CP, P, CP);
        nvrtcCreate = h(lk, "nvrtcCreateProgram", I, CI, P, CP, P, CP, P, CP, I, CI, P, CP, P, CP);
        nvrtcCompile = h(lk, "nvrtcCompileProgram", I, CI, P, CP, I, CI, P, CP);
        nvrtcPtxSize = h(lk, "nvrtcGetPTXSize", I, CI, P, CP, P, CP);
        nvrtcPtx = h(lk, "nvrtcGetPTX", I, CI, P, CP, P, CP);
        nvrtcLogSize = h(lk, "nvrtcGetProgramLogSize", I, CI, P, CP, P, CP);
        nvrtcLog = h(lk, "nvrtcGetProgramLog", I, CI, P, CP, P, CP);
        cublasCreate = h(lk, "cublasCreate_v2", I, CI, P, CP);
        cublasSgemm = h(lk, "cublasSgemm_v2", I, CI, P, CP, I, CI, I, CI, I, CI, I, CI, I, CI, P, CP, P, CP, I, CI,
                P, CP, I, CI, P, CP, P, CP, I, CI);
        loaded = true;
    }


    // ------------------------------------------------------------------ kernels

    private static final String KERNELS = String.join("\n",
            "#define NEG_INF __int_as_float(0xff800000)",
            "__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f)); }",
            // Block-wide sum in a fixed tree order (blockDim.x a power of two): deterministic.
            "__device__ float bsum(float v, float* sh) {",
            "  int t = threadIdx.x; sh[t] = v; __syncthreads();",
            "  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }",
            "  float r = sh[0]; __syncthreads(); return r; }",
            // hdr layout (words): per board [nOcc, nE, tails, nMD, zi[ZS], li[LS], lw[LS], sc[S], ed[ME*5], mdSlot[MD],
            // tail[P] (+ handTail[P] with a hand zone), zw[ZS]]; tails is a bit mask: 1 the pool tail, 2 the hand tail
            // then nOcc rows of [slot, F features], then nMD vectors of P floats. off[b] < 0: a padding board.
            "struct Dims { int ZS, LS, S, F, P, ME, MD, HW, H, Z, LZ, LC, rows, xs; };",
            // 4. library slots from the per-row table; the tail slot from the vector the CPU sent
            "extern \"C\" __global__ void k_lib(const int* buf, const int* off, Dims d, const float* libProj,",
            "    const float* embL1, const float* empty, float* lib, unsigned char* lmask, int tailSlot, int tailOff,",
            "    int tailSlot2, int tailOff2) {",
            "  int b = blockIdx.x, s = blockIdx.y, p = threadIdx.x; int o = off[b]; if (o < 0) return;",
            "  int row = buf[o + 4 + d.ZS + s];",
            "  bool live = row >= 0 && row < d.rows && embL1[row] > 1e-6f;",
            "  float v = live ? libProj[(long)row * d.P + p] : empty[p];",
            "  if (o >= 0 && s == tailSlot && (buf[o + 2] & 1)) { v = __int_as_float(buf[o + tailOff + p]); live = true; }",
            "  if (o >= 0 && s == tailSlot2 && (buf[o + 2] & 2)) { v = __int_as_float(buf[o + tailOff2 + p]); live = true; }",
            "  lib[((long)b * d.LS + s) * d.P + p] = v; if (p == 0) lmask[b * d.LS + s] = live; }",
            // 5. message passing, first half: per receiving slot (first-appearance order) the mean of its messages
            "extern \"C\" __global__ void k_edge_mean(const int* buf, const int* off, Dims d, const float* per,",
            "    const float* rel, int numRel, float* rmean, int* rdst, int* nrecv) {",
            "  int b = blockIdx.x, p = threadIdx.x; int o = off[b];",
            "  int nE = o < 0 ? 0 : buf[o + 1]; const int* ed = buf + o + 4 + d.ZS + 2 * d.LS + d.S;",
            "  int recv[24]; int nr = 0;",
            "  for (int e = 0; e < nE; e++) { const int* E = ed + e * 5;",
            "    if (E[0] < 0 || E[0] >= d.Z || E[2] < 0 || E[2] >= d.Z || E[1] < 0 || E[1] >= 20 || E[3] < 0 || E[3] >= 20) continue;",
            "    int dst = E[0] * 20 + E[1]; bool seen = false; for (int r = 0; r < nr; r++) seen |= recv[r] == dst;",
            "    if (!seen) recv[nr++] = dst; }",
            "  for (int r = 0; r < 24; r++) {",
            "    float acc = 0.0f; int cnt = 0;",
            "    if (r < nr) for (int e = 0; e < nE; e++) { const int* E = ed + e * 5;",
            "      if (E[0] < 0 || E[0] >= d.Z || E[2] < 0 || E[2] >= d.Z || E[1] < 0 || E[1] >= 20 || E[3] < 0 || E[3] >= 20) continue;",
            "      if (E[0] * 20 + E[1] != recv[r]) continue;",
            "      int src = E[2] * 20 + E[3]; int k = min(max(E[4], 0), numRel - 1);",
            "      acc += per[((long)b * d.ZS + src) * d.P + p] + rel[k * d.P + p]; cnt++; }",
            "    rmean[((long)b * 24 + r) * d.P + p] = cnt > 0 ? acc * (1.0f / cnt) : 0.0f;",
            "    if (p == 0) rdst[b * 24 + r] = r < nr ? recv[r] : -1; }",
            "  if (p == 0) nrecv[b] = nr; }",
            // 6. message passing, second half: add edge_proj(mean) (rdelta = rmean edgeW^T) to each receiver
            "extern \"C\" __global__ void k_edge_apply(Dims d, float* per, const float* rdelta, const int* rdst) {",
            "  int b = blockIdx.x, r = blockIdx.y, p = threadIdx.x; int dst = rdst[b * 24 + r]; if (dst < 0) return;",
            "  per[((long)b * d.ZS + dst) * d.P + p] += rdelta[((long)b * 24 + r) * d.P + p]; }",
            // 7. pooling: one block per (board, zone); attention then sum; board zones read ctx, library zones weights.
            // Every card is scored at once: one warp per card (cards warp, warp + warps, ...), each dot summed
            // lane-strided then by a fixed butterfly, so a score depends on its card and the query alone. The query lives
            // in shared memory for the warps to read.
            "extern \"C\" __global__ void k_pool2(const int* buf, const int* off, Dims d, const float* per,",
            "    const unsigned char* mask, const float* lib, const unsigned char* lmask, const float* zq, const float* lq,",
            "    const float* qctx, int hasCtx, float* X, int zBase, const float* lctx, int hasLctx) {",
            "  extern __shared__ float sh[]; float* qs = sh; float* scores = sh + blockDim.x;",
            "  int b = blockIdx.x, z = blockIdx.y + zBase, p = threadIdx.x; int o = off[b]; if (o < 0) return;",
            "  bool isLib = z >= d.Z; int zz = isLib ? z - d.Z : z; int n = isLib ? d.LC : 20;",
            "  const float* sc = (const float*)(buf + o + 4 + d.ZS + 2 * d.LS);",
            "  const float* lw = (const float*)(buf + o + 4 + d.ZS + d.LS);",
            "  const float* zw = (const float*)(buf + o + d.HW - d.ZS);",
            "  float q = isLib ? lq[zz * d.P + p] : zq[zz * d.P + p];",
            "  if (!isLib && hasCtx) { float c = 0.0f; for (int j = 0; j < d.S; j++) c += qctx[(long)p * d.S + j] * sc[j]; q += c; }",
            "  if (isLib && hasLctx) q += lctx[((long)b * d.LZ + zz) * d.P + p];",
            "  qs[p] = q;",
            "  const float scale = rsqrtf((float)d.P);",
            "  __syncthreads();",
            "  int warp = p >> 5, lane = p & 31, nw = blockDim.x >> 5;",
            "  for (int c = warp; c < n; c += nw) {",
            "    int slot = zz * n + c; bool m = isLib ? lmask[b * d.LS + slot] : mask[b * d.ZS + slot];",
            "    const float* card = isLib ? lib + ((long)b * d.LS + slot) * d.P : per + ((long)b * d.ZS + slot) * d.P;",
            "    float v = 0.0f; for (int k = lane; k < d.P; k += 32) v += card[k] * qs[k];",
            "    for (int w = 16; w > 0; w >>= 1) v += __shfl_xor_sync(0xffffffffu, v, w);",
            "    if (lane == 0) scores[c] = m ? v * scale + logf(isLib ? lw[slot] : zw[slot]) : NEG_INF; }",
            "  __syncthreads();",
            "  if (p == 0) { float mx = NEG_INF; for (int c = 0; c < n; c++) mx = fmaxf(mx, scores[c]);",
            "    float s = 0.0f; for (int c = 0; c < n; c++) { float e = mx == NEG_INF ? 0.0f : expf(scores[c] - mx); scores[c] = e; s += e; }",
            "    for (int c = 0; c < n; c++) scores[c] = s > 0.0f ? scores[c] / s : 0.0f; }",
            "  __syncthreads();",
            "  float att = 0.0f, sum = 0.0f;",
            "  for (int c = 0; c < n; c++) { int slot = zz * n + c; bool m = isLib ? lmask[b * d.LS + slot] : mask[b * d.ZS + slot];",
            "    const float* card = isLib ? lib + ((long)b * d.LS + slot) * d.P : per + ((long)b * d.ZS + slot) * d.P;",
            "    if (m) sum += scale * (isLib ? lw[slot] : zw[slot]) * card[p];",
            "    if (scores[c] != 0.0f) att += scores[c] * card[p]; }",
            "  float* x = X + (long)b * d.xs;",
            "  int attOff = isLib ? 2 * d.Z * d.P + zz * d.P : zz * d.P;",
            "  int sumOff = isLib ? 2 * d.Z * d.P + d.LZ * d.P + zz * d.P : d.Z * d.P + zz * d.P;",
            "  x[attOff + p] = att; x[sumOff + p] = sum;",
            "  if (z == 0) for (int j = p; j < d.S; j += blockDim.x) x[2 * (d.Z + d.LZ) * d.P + j] = o < 0 ? 0.0f : sc[j]; }",
            // 7b. lib_ctx's input, [scalars, the board zones' attention blocks] (PolicyValueNet's order), one row per
            // board at stride kp; the padding columns past S + Z*P are never written (zeroed at allocation)
            "extern \"C\" __global__ void k_lctxin(const int* buf, const int* off, Dims d, const float* X, float* in, int kp) {",
            "  int b = blockIdx.x; int o = off[b]; if (o < 0) return;",
            "  const float* sc = (const float*)(buf + o + 4 + d.ZS + 2 * d.LS);",
            "  float* r = in + (long)b * kp; const float* x = X + (long)b * d.xs;",
            "  for (int j = threadIdx.x; j < d.S; j += blockDim.x) r[j] = sc[j];",
            "  for (int j = threadIdx.x; j < d.Z * d.P; j += blockDim.x) r[d.S + j] = x[j]; }",
            // 16. the live receiver rows of the chunk, in board order: row b*24+r for r below board b's receiver count
            "extern \"C\" __global__ void k_elist(const int* nrecv, int* list, int* nList) {",
            "  if (threadIdx.x == 0) { int t = 0; for (int b = 0; b < CHUNK; b++) { int n = nrecv[b];",
            "    for (int r = 0; r < n; r++) list[t++] = b * 24 + r; } nList[0] = t; } }",
            // 17. out[row] = in[row] W^T on the listed rows only (no bias, no activation), rows gathered and scattered by the
            // list: k_zproj's 32x64 tiles and fixed k order, so a row's values do not depend on its position in the list
            "extern \"C\" __global__ void k_eproj(const float* in, const int* list, const int* nList, const float* w, int P,",
            "    float* out) {",
            "  __shared__ float As[32][33]; __shared__ float Bs[32][65];",
            "  int T = nList[0]; int r0 = blockIdx.x * 32; if (r0 >= T) return; int c0 = blockIdx.y * 64;",
            "  int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;",
            "  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};",
            "  for (int k0 = 0; k0 < P; k0 += 32) {",
            "    for (int i = tid; i < 32 * 32; i += 256) { int r = i >> 5, k = i & 31;",
            "      As[k][r] = r0 + r < T ? in[(long)list[r0 + r] * P + k0 + k] : 0.0f; }",
            "    for (int i = tid; i < 64 * 32; i += 256) { int c = i >> 5, k = i & 31;",
            "      Bs[k][c] = w[(long)(c0 + c) * P + k0 + k]; }",
            "    __syncthreads();",
            "    for (int k = 0; k < 32; k++) { float a0 = As[k][ty * 2], a1 = As[k][ty * 2 + 1];",
            "      for (int j = 0; j < 4; j++) { float bv = Bs[k][tx * 4 + j]; acc[0][j] += a0 * bv; acc[1][j] += a1 * bv; } }",
            "    __syncthreads(); }",
            "  for (int i = 0; i < 2; i++) { int r = r0 + ty * 2 + i; if (r >= T) continue; long row = list[r];",
            "    for (int j = 0; j < 4; j++) out[row * P + c0 + tx * 4 + j] = acc[i][j]; } }",
            // 8. bias + GELU over a (rows x n) activation
            "extern \"C\" __global__ void k_bias_gelu(float* x, const float* bias, int n, long total) {",
            "  long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < total) x[i] = gelu(x[i] + bias[i % n]); }",
            // 9. the value head's last layer: one block per board
            "extern \"C\" __global__ void k_value(const float* vmid, const float* w2, const float* b2, int P, float* out) {",
            "  extern __shared__ float sh[]; int b = blockIdx.x, p = threadIdx.x;",
            "  float v = bsum(vmid[(long)b * P + p] * w2[p], sh); if (p == 0) out[b] = v + b2[0]; }",
            // 10. the library table: the projection of every card row with zero features (mid already = gelu(b0 + static))
            "extern \"C\" __global__ void k_libmid(const float* stat, const float* b0, float* mid, int P, long rows) {",
            "  long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < rows * P) mid[i] = gelu(stat[i] + b0[i % P]); }",
            // 11. a dense layer on CHUNK rows, gelu(X W^T + b), for weights too big to re-read per row: each block stages a
            // SK_TK-column tile of SK_RG rows at a time in shared memory (groups of rows in turn, so the tile does not grow
            // with the chunk) and each warp computes SK_NPW output neurons for every row of the group. Every output is summed in a fixed order (lane stride within a tile, tiles in sequence, then a fixed
            // butterfly), so a row's result never depends on the other rows. W rows are zero-padded to kp (a multiple of
            // SK_TK's float4 step) and X's padding columns are zero, so the padding adds exact zeros.
            "#define SK_TK 1024",
            "#define SK_NPW 2",
            "#define SK_RG (CHUNK < 8 ? CHUNK : 8)",
            "#define SK_GELU(v) gelu(v)",
            "#define SK_LIN(v) (v)",
            "#define SK_BODY(LOADW, ACT) \\",
            "  __shared__ float4 xt[SK_RG * (SK_TK / 4)]; \\",
            "  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31; \\",
            "  int n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * SK_NPW; \\",
            "  for (int g = 0; g < CHUNK; g += SK_RG) { \\",
            "  float acc[SK_NPW][SK_RG]; \\",
            "  for (int j = 0; j < SK_NPW; j++) for (int b = 0; b < SK_RG; b++) acc[j][b] = 0.0f; \\",
            "  for (int t = 0; t < kp; t += SK_TK) { \\",
            "    int q = min(SK_TK, kp - t) / 4; \\",
            "    __syncthreads(); \\",
            "    for (int i = threadIdx.x; i < SK_RG * q; i += blockDim.x) { \\",
            "      int b = i / q, c = i - b * q; xt[b * (SK_TK / 4) + c] = *(const float4*)(X + (long)(g + b) * xs + t + 4 * c); } \\",
            "    __syncthreads(); \\",
            "    for (int j = 0; j < SK_NPW; j++) { \\",
            "      for (int c = lane; c < q; c += 32) { \\",
            "        float w0, w1, w2, w3; LOADW(n0 + j, t + 4 * c); \\",
            "        for (int b = 0; b < SK_RG; b++) { float4 x = xt[b * (SK_TK / 4) + c]; \\",
            "          acc[j][b] += x.x * w0; acc[j][b] += x.y * w1; acc[j][b] += x.z * w2; acc[j][b] += x.w * w3; } } } } \\",
            "  for (int j = 0; j < SK_NPW; j++) for (int b = 0; b < SK_RG; b++) { float v = acc[j][b]; \\",
            "    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); acc[j][b] = v; } \\",
            "  if (lane == 0) for (int j = 0; j < SK_NPW; j++) for (int b = 0; b < SK_RG; b++) \\",
            "    Y[(long)(g + b) * N + n0 + j] = ACT(acc[j][b] + bias[n0 + j]); }",
            // bf16 weights: element 2i is the low half of word i (little-endian), and a bf16 is the top half of a float
            "#define SK_LOAD_BF16(n, k) { uint2 u = *(const uint2*)(W + (long)(n) * kp + (k)); \\",
            "  w0 = __uint_as_float(u.x << 16); w1 = __uint_as_float(u.x & 0xffff0000u); \\",
            "  w2 = __uint_as_float(u.y << 16); w3 = __uint_as_float(u.y & 0xffff0000u); }",
            "#define SK_LOAD_F32(n, k) { float4 u = *(const float4*)(W + (long)(n) * kp + (k)); w0 = u.x; w1 = u.y; w2 = u.z; w3 = u.w; }",
            // 12. the zone slots that need a projection, packed. One block walks the boards in order; for each board every
            // slot decides whether it is live (l1 of its features plus its card row's embedding l1) and a block scan gives
            // live slots consecutive positions in slot order. A row's position depends on its batch-mates, its values
            // never do: every kernel below computes a packed row from that row alone, in a fixed order.
            "extern \"C\" __global__ void k_zpack(const int* buf, const int* off, Dims d, const float* embL1,",
            "    int* cRow, int* cFeat, int* slotPos, int* nPacked) {",
            "  __shared__ int feat[256]; __shared__ int scan[256]; __shared__ int base;",
            "  int s = threadIdx.x; if (s == 0) base = 0;",
            "  for (int b = 0; b < CHUNK; b++) {",
            "    int o = off[b]; __syncthreads();",
            "    if (o < 0) { for (int i = s; i < d.ZS; i += blockDim.x) slotPos[b * d.ZS + i] = -1; continue; }",
            "    if (s < d.ZS) feat[s] = -1; __syncthreads();",
            "    int nOcc = buf[o]; const int* rows = buf + o + d.HW;",
            "    for (int r = s; r < nOcc; r += blockDim.x) { int sl = rows[r * (1 + d.F)]; if (sl >= 0 && sl < d.ZS) feat[sl] = o + d.HW + r * (1 + d.F) + 1; }",
            "    __syncthreads();",
            "    int live = 0, row = -1;",
            "    if (s < d.ZS) { row = buf[o + 4 + s]; bool ok = row >= 0 && row < d.rows; float l1 = 0.0f;",
            "      if (feat[s] >= 0) for (int k = 0; k < d.F; k++) l1 += fabsf(__int_as_float(buf[feat[s] + k]));",
            "      if (ok) l1 += embL1[row]; else row = -1; live = l1 > 1e-6f; }",
            "    scan[s] = live; __syncthreads();",
            "    for (int w = 1; w < blockDim.x; w <<= 1) { int v = s >= w ? scan[s - w] : 0; __syncthreads(); scan[s] += v; __syncthreads(); }",
            "    if (s < d.ZS) { int t = base + scan[s] - live;",
            "      slotPos[b * d.ZS + s] = live ? t : -1;",
            "      if (live) { cRow[t] = row; cFeat[t] = feat[s]; } }",
            "    __syncthreads(); if (s == 0) base += scan[blockDim.x - 1]; }",
            "  __syncthreads(); if (s == 0) nPacked[0] = base; }",
            // 13. layer 0 of the card projection on packed rows: gelu(feat W0f^T + b0 + static[row])
            "extern \"C\" __global__ void k_zmid(const int* buf, Dims d, const int* cRow, const int* cFeat, const int* nPacked,",
            "    const float* w0f, const float* b0, const float* stat, float* mid) {",
            "  int t = blockIdx.x, p = threadIdx.x; if (t >= nPacked[0]) return;",
            "  int fo = cFeat[t], row = cRow[t]; float dot = 0.0f;",
            "  if (fo >= 0) for (int k = 0; k < d.F; k++) dot += __int_as_float(buf[fo + k]) * w0f[(long)p * d.F + k];",
            "  float v = dot + b0[p]; if (row >= 0) v += stat[(long)row * d.P + p];",
            "  mid[(long)t * d.P + p] = gelu(v); }",
            // 14. out = gelu(mid W^T + bias) on the packed rows (n = K = P): 32x64 output tiles, k in order 0..P-1 for
            // every output, so a row's values do not depend on which tile it landed in
            "extern \"C\" __global__ void k_zproj(const float* mid, const int* nPacked, const float* w, const float* bias,",
            "    int P, float* out) {",
            "  __shared__ float As[32][33]; __shared__ float Bs[32][65];",
            "  int T = nPacked[0]; int r0 = blockIdx.x * 32; if (r0 >= T) return; int c0 = blockIdx.y * 64;",
            "  int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;",
            "  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};",
            "  for (int k0 = 0; k0 < P; k0 += 32) {",
            "    for (int i = tid; i < 32 * 32; i += 256) { int r = i >> 5, k = i & 31;",
            "      As[k][r] = r0 + r < T ? mid[(long)(r0 + r) * P + k0 + k] : 0.0f; }",
            "    for (int i = tid; i < 64 * 32; i += 256) { int c = i >> 5, k = i & 31;",
            "      Bs[k][c] = w[(long)(c0 + c) * P + k0 + k]; }",
            "    __syncthreads();",
            "    for (int k = 0; k < 32; k++) { float a0 = As[k][ty * 2], a1 = As[k][ty * 2 + 1];",
            "      for (int j = 0; j < 4; j++) { float bv = Bs[k][tx * 4 + j]; acc[0][j] += a0 * bv; acc[1][j] += a1 * bv; } }",
            "    __syncthreads(); }",
            "  for (int i = 0; i < 2; i++) { int r = r0 + ty * 2 + i; if (r >= T) continue;",
            "    for (int j = 0; j < 4; j++) { int c = c0 + tx * 4 + j; out[(long)r * P + c] = gelu(acc[i][j] + bias[c]); } } }",
            // 15. back to the slot layout: an empty slot takes the empty card, a mean-draw slot its vector, every other
            // slot the projection from its packed row
            "extern \"C\" __global__ void k_zscatter(const int* buf, const int* off, Dims d, const float* packed,",
            "    const int* slotPos, float* per, const float* empty, unsigned char* mask) {",
            "  int b = blockIdx.x, s = blockIdx.y, p = threadIdx.x; int o = off[b]; if (o < 0) return;",
            "  int t = slotPos[b * d.ZS + s]; float v = t >= 0 ? packed[(long)t * d.P + p] : empty[p];",
            "  if (p == 0) mask[b * d.ZS + s] = t >= 0;",
            "  int nMD = buf[o + 3]; int nOcc = buf[o];",
            "  const int* mdSlot = buf + o + 4 + d.ZS + 2 * d.LS + d.S + d.ME * 5;",
            "  const float* mdv = (const float*)(buf + o + d.HW + nOcc * (1 + d.F));",
            "  for (int i = 0; i < nMD; i++) if (mdSlot[i] == s) { v = mdv[(long)i * d.P + p]; if (p == 0) mask[b * d.ZS + s] = 1; }",
            "  per[((long)b * d.ZS + s) * d.P + p] = v; }",
            "extern \"C\" __global__ void k_skinny_bf16(const float* X, int xs, const unsigned short* W, int kp,",
            "    const float* bias, float* Y, int N) { SK_BODY(SK_LOAD_BF16, SK_GELU) }",
            "extern \"C\" __global__ void k_skinny_f32(const float* X, int xs, const float* W, int kp,",
            "    const float* bias, float* Y, int N) { SK_BODY(SK_LOAD_F32, SK_GELU) }",
            // lib_ctx: X W^T, no activation (its bias is a zero vector, so the sum is exactly the product)
            "extern \"C\" __global__ void k_skinny_lin_f32(const float* X, int xs, const float* W, int kp,",
            "    const float* bias, float* Y, int N) { SK_BODY(SK_LOAD_F32, SK_LIN) }");

    // ------------------------------------------------------------------ device state for one net

    private final Spec sp;
    private final int ZS, LS, HW;
    /**
     * Mean-draw slots per board: one per zone slot, the most a board can hold. A fixed eight once failed every copy whose
     * hidden draws had been placed on more slots (a long roll-forward), and the copy lost its value. The kernels read
     * each board's own count; this sizes only the header and the scratch.
     */
    private final int MAX_MD;
    /** Tail vectors per board record: the pool tail, plus the hand tail when the net has a hand zone. */
    private final int NT;
    private MemorySegment cublas;
    /** This net's stream (non-blocking: it never waits on another net's work) and its captured forward. */
    private MemorySegment stream, graphExec, graph;
    /** What this lane holds, so close() can give all of it back: its device allocations, its host arena (launch
     *  arguments, scratch), its kernel module and program, and the primary context it retained. */
    private final List<MemorySegment> devs = new ArrayList<>();
    private final Arena arena = Arena.ofShared();
    private MemorySegment ctx, module, prog;
    /** The lane whose init() is running on this thread: dalloc() records into it. */
    private static final ThreadLocal<GpuNetJ> BUILDING = new ThreadLocal<>();
    /** Every lane of this net (on the first lane only). */
    private List<GpuNetJ> lanes = List.of();
    private boolean closed;
    private java.util.Map<String, MemorySegment> fn = new java.util.HashMap<>();
    /** The chunk size of the engine in use (see CHUNKS). */
    private int chunk;

    /** One chunk size's state on a lane: everything sized by the chunk or compiled for it. */
    private static final class Engine {
        final int chunk;
        java.util.Map<String, MemorySegment> fn;
        MemorySegment module, graph, graphExec;
        MemorySegment dBuf, dOff, dMid, dPer, dMask, dLib, dLmask, dRmean, dRdelta, dRdst, dNrecv, dX, dH1, dH2,
                dVmid, dOut, hBuf, hOut, dEList, dENList, dCRow, dCFeat, dSlotPos, dNPacked, dCOut, dLctxIn, dLctx;
        long bufWords;

        Engine(int chunk) {
            this.chunk = chunk;
        }
    }

    private final List<Engine> engines = new ArrayList<>();
    private Engine current;

    /** Make {@code e} the engine the forward runs on (the captured graph of the one it leaves is kept on it). */
    private void use(Engine e) {
        if (current == e) {
            return;
        }
        if (current != null) {
            current.graph = graph;
            current.graphExec = graphExec;
        }
        current = e;
        chunk = e.chunk;
        fn = e.fn;
        module = e.module;
        graph = e.graph;
        graphExec = e.graphExec;
        dBuf = e.dBuf;
        dOff = e.dOff;
        dMid = e.dMid;
        dPer = e.dPer;
        dMask = e.dMask;
        dLib = e.dLib;
        dLmask = e.dLmask;
        dRmean = e.dRmean;
        dRdelta = e.dRdelta;
        dRdst = e.dRdst;
        dNrecv = e.dNrecv;
        dX = e.dX;
        dH1 = e.dH1;
        dH2 = e.dH2;
        dVmid = e.dVmid;
        dOut = e.dOut;
        dLctxIn = e.dLctxIn;
        dLctx = e.dLctx;
        hBuf = e.hBuf;
        hOut = e.hOut;
        dEList = e.dEList;
        dENList = e.dENList;
        dCRow = e.dCRow;
        dCFeat = e.dCFeat;
        dSlotPos = e.dSlotPos;
        dNPacked = e.dNPacked;
        dCOut = e.dCOut;
        bufWords = e.bufWords;
    }

    /** The engine for the next chunk of {@code n} boards: the largest while that many remain, else the smallest that
     *  holds them. */
    private Engine engineFor(int n) {
        final Engine big = engines.get(engines.size() - 1);
        if (n >= big.chunk) {
            return big;
        }
        for (Engine e : engines) {
            if (e.chunk >= n) {
                return e;
            }
        }
        return big;
    }

    /** PTX per (architecture, chunk), compiled once per JVM: every lane of every net loads the same kernels. */
    private static final java.util.Map<String, byte[]> PTX = new java.util.concurrent.ConcurrentHashMap<>();
    private MemorySegment dStatic, dEmbL1, dW0f, dB0, dW2, dB2, dEmpty, dLibProj, dEdgeW, dRel, dZq, dLq, dQctx,
            dValW0, dValB0, dValW2, dValB2;
    /** lib_ctx (Spec.libCtx), rows zero-padded to LCK, and a zero bias for it; null when the net has none (or it is
     *  all zero), and then pooling is the single launch it always was. */
    private MemorySegment dLctxW, dLctxB;
    /** lib_ctx's padded input width: padK(scalars + board zones x pool). */
    private final int LCK;
    private MemorySegment[] dTrW, dTrB;
    /** Per trunk layer (then the value head's first layer, last): its skinny weights are bf16. */
    private boolean[] skBf16;
    /** The trunk input's row stride: its width, padded for the skinny kernel's float4 steps. */
    private final int XS;

    // The trunk layers and the value head's first layer run as k_skinny: these layers read far more weight bytes than
    // activations, so what they cost is the weight read, and bf16 halves it wherever the weights are bf16-exact. The
    // card projection runs on the live zone slots only, packed (k_zpack), and the edge projection on the live receiver
    // rows only (k_elist, k_eproj).
    private MemorySegment dEList, dENList;
    private MemorySegment dCRow, dCFeat, dSlotPos, dNPacked, dCOut;
    private static final int SK_TK = 1024, SK_NPW = 2, SK_WARPS = 8;

    private static int padK(int k) {
        return (k + 127) / 128 * 128;
    }

    /** Every weight has a zero low half: the bf16 copy is the same number. */
    private static boolean bf16Exact(float[] w) {
        for (float v : w) {
            if ((Float.floatToRawIntBits(v) & 0xFFFF) != 0) {
                return false;
            }
        }
        return true;
    }

    /** Row-major (n x k) weights as (n x kp), zero-padded, in bf16 or fp32. */
    private static MemorySegment uploadRows(float[] w, int n, int k, boolean bf16) {
        final int kp = padK(k);
        if (!bf16) {
            final float[] out = new float[n * kp];
            for (int r = 0; r < n; r++) {
                System.arraycopy(w, r * k, out, r * kp, k);
            }
            return upload(out);
        }
        final short[] out = new short[n * kp];
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < k; c++) {
                out[r * kp + c] = (short) (Float.floatToRawIntBits(w[r * k + c]) >>> 16);
            }
        }
        final MemorySegment d = dalloc(2L * out.length);
        try (Arena s = Arena.ofConfined()) {
            final MemorySegment h = s.allocate(2L * out.length, 8);
            h.copyFrom(MemorySegment.ofArray(out));
            memcpy(d, h, 2L * out.length, 1);
        }
        return d;
    }
    // per-chunk scratch
    private MemorySegment dBuf, dOff, dMid, dPer, dMask, dLib, dLmask, dRmean, dRdelta, dRdst, dNrecv, dX, dH1, dH2,
            dVmid, dOut, dLctxIn, dLctx;
    private MemorySegment hBuf, hOut;
    private long bufWords;
    private final MemorySegment one = arena.allocate(4, 8);
    private final MemorySegment zero = arena.allocate(4, 8);
    private final MemorySegment dims;

    /** Shared by every lane of one net: whichever lane is free takes the next requests. */
    private final LinkedBlockingQueue<Req> queue;
    /** executor lanes per net, each with its own stream, buffers and graph, so one lane's host work
     *  (packing, waiting, unpacking) overlaps another's device work. */
    static final int LANES = 3;
    private final Thread exec;

    private record Req(List<Packed> boards, float[] logits, float[][] hidden, CompletableFuture<Void> done) {
    }

    /** A net's GPU forward on {@link #LANES} lanes; the returned lane packs and submits for all of them. */
    static GpuNetJ create(Spec sp, Path torchLib) {
        final LinkedBlockingQueue<Req> q = new LinkedBlockingQueue<>();
        GpuNetJ first = null;
        final List<GpuNetJ> all = new ArrayList<>();
        for (int i = 0; i < Math.max(1, LANES); i++) {
            final GpuNetJ g = new GpuNetJ(sp, torchLib, q, i);
            all.add(g);
            if (first == null) {
                first = g;
            }
        }
        first.lanes = List.copyOf(all);
        int n = 0;
        for (boolean b : first.skBf16) {
            n += b ? 1 : 0;
        }
        System.out.println("GPU NET: skinny layers " + first.skBf16.length + ", bf16 " + n + "; compact zone projection");
        return first;
    }

    private GpuNetJ(Spec sp, Path torchLib, LinkedBlockingQueue<Req> queue, int lane) {
        this.sp = sp;
        this.queue = queue;
        this.ZS = sp.zones() * ZC;
        this.LS = sp.libZones() * sp.libCards();
        this.MAX_MD = this.ZS;
        this.XS = padK(sp.trunkIn());
        this.LCK = padK(sp.scalarDim() + sp.zones() * sp.pool());
        if (sp.libCtx() != null && (sp.libZones() * sp.pool()) % (SK_WARPS * SK_NPW) != 0) {
            throw new IllegalStateException("k_skinny: lib_ctx's outputs must split into whole blocks");
        }
        if (ZS > 256) {
            throw new IllegalStateException("k_zpack gives each of a board's " + ZS + " zone slots one of 256 threads");
        }
        if (sp.hidden() % (SK_WARPS * SK_NPW) != 0 || sp.pool() % (SK_WARPS * SK_NPW) != 0 || sp.hidden() % 128 != 0) {
            throw new IllegalStateException("k_skinny: hidden and pool must split into whole blocks");
        }
        // header words: 4 counts, zi, li, lw, sc, edges, md slots, tail vector(s)
        this.NT = ZoneEncode.HAND_ZONE ? 2 : 1;          // tails: zone 1, and the hand zone's; never the top zones
        this.HW = 4 + ZS + LS + LS + sp.scalarDim() + MAX_EDGES * 5 + MAX_MD + NT * sp.pool() + ZS;
        loadLibraries(torchLib);
        Ffm.setFloat(one, 1f);
        Ffm.setFloat(zero, 0f);
        this.dims = arena.allocate(4 * 14, 8);
        final int[] dv = {ZS, LS, sp.scalarDim(), sp.cardFeat(), sp.pool(), MAX_EDGES, MAX_MD, HW, sp.hidden(),
                sp.zones(), sp.libZones(), sp.libCards(), sp.embL1().length, XS};
        for (int i = 0; i < dv.length; i++) {
            Ffm.setIntAtIndex(dims, i, dv[i]);
        }
        final CompletableFuture<Void> ready = new CompletableFuture<>();
        this.exec = new Thread(() -> {
            try {
                BUILDING.set(this);
                init();
                ready.complete(null);
            } catch (Throwable t) {
                ready.completeExceptionally(t);
                return;
            } finally {
                BUILDING.remove();
            }
            loop();
        }, "gpu-exec-" + lane);
        exec.setDaemon(true);
        exec.start();
        ready.join();
    }

    // ------------------------------------------------------------------ lifetime

    /**
     * *** A NET'S GPU STATE IS FREED, NOT DROPPED. *** Every lane holds device copies of the weights, pinned host buffers,
     * a cuBLAS handle, a stream, a captured graph, a compiled kernel module and an executor thread; a serve JVM loads a
     * net per batch (and per generation), and dropping the Java object freed none of it, so a long run's private memory
     * grew batch after batch until the machine's commit ran short. Lanes are therefore shared by every net with the same
     * weights and matrix (acquire) and freed when idle and another net needs the GPU.
     */
    private static final java.util.Map<String, GpuNetJ> REG = new java.util.LinkedHashMap<>();
    private static final java.util.Map<GpuNetJ, Integer> REFS = new java.util.IdentityHashMap<>();
    static final java.util.concurrent.atomic.AtomicLong CREATED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong REUSED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FREED = new java.util.concurrent.atomic.AtomicLong();

    /** The GPU instance for {@code key} (the weights' and matrix's digests), shared; idle instances of other nets are
     *  freed first. */
    static synchronized GpuNetJ acquire(String key, Spec sp, Path torchLib) {
        final GpuNetJ have = REG.get(key);
        if (have != null) {
            REFS.merge(have, 1, Integer::sum);
            REUSED.incrementAndGet();
            return have;
        }
        for (java.util.Iterator<java.util.Map.Entry<String, GpuNetJ>> it = REG.entrySet().iterator(); it.hasNext(); ) {
            final GpuNetJ idle = it.next().getValue();
            if (REFS.getOrDefault(idle, 0) == 0) {
                idle.closeAll();
                REFS.remove(idle);
                it.remove();
                FREED.incrementAndGet();
            }
        }
        final GpuNetJ g = create(sp, torchLib);
        REG.put(key, g);
        REFS.put(g, 1);
        CREATED.incrementAndGet();
        return g;
    }

    /** One user of {@code g} is done with it; it stays loaded, idle, until another net needs the GPU. */
    static synchronized void release(GpuNetJ g) {
        REFS.computeIfPresent(g, (k, v) -> Math.max(0, v - 1));
    }

    static String lifetimeReadout() {
        return String.format("GPU NETS: %d created, %d reused, %d freed, %d loaded", CREATED.get(), REUSED.get(),
                FREED.get(), REG.size());
    }

    /** Free every lane of this net. Its executor threads stop first, so nothing uses what is freed. */
    private void closeAll() {
        for (GpuNetJ lane : lanes.isEmpty() ? List.of(this) : lanes) {
            lane.free();
        }
    }

    private void free() {
        if (closed) {
            return;
        }
        closed = true;
        exec.interrupt();
        try {
            exec.join(10_000);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        try {
            soft("cudaSetDevice", (int) cudaSetDevice.invokeExact(0));
            soft("cuCtxSetCurrent", (int) cuCtxSetCurrent.invokeExact(ctx));
            soft("cudaStreamSynchronize", (int) cudaStreamSync.invokeExact(stream));
            if (current != null) {
                current.graph = graph;
                current.graphExec = graphExec;
            }
            for (Engine en : engines) {
                if (en.graphExec != null) {
                    soft("cudaGraphExecDestroy", (int) cudaGraphExecDestroy.invokeExact(en.graphExec));
                }
                if (en.graph != null) {
                    soft("cudaGraphDestroy", (int) cudaGraphDestroy.invokeExact(en.graph));
                }
                if (en.module != null) {
                    soft("cuModuleUnload", (int) cuModuleUnload.invokeExact(en.module));
                }
                if (en.hBuf != null) {
                    soft("cudaFreeHost", (int) cudaFreeHost.invokeExact(en.hBuf));
                }
                if (en.hOut != null) {
                    soft("cudaFreeHost", (int) cudaFreeHost.invokeExact(en.hOut));
                }
            }
            if (ev != null) {
                for (MemorySegment e : ev) {
                    soft("cudaEventDestroy", (int) cudaEventDestroy.invokeExact(e));
                }
            }
            soft("cublasDestroy", (int) cublasDestroy.invokeExact(cublas));
            soft("cudaStreamDestroy", (int) cudaStreamDestroy.invokeExact(stream));
            for (MemorySegment d : devs) {
                soft("cudaFree", (int) cudaFree.invokeExact(d));
            }
            soft("cuDevicePrimaryCtxRelease", (int) cuPrimaryRelease.invokeExact(0));
        } catch (Throwable t) {
            Failures.fail("GpuNetJ.free", t);
            System.out.println("GPU NET free failed: " + t);
        }
        devs.clear();
        arena.close();
    }

    static void soft(String what, int rc) {
        if (rc != 0) {
            System.out.println("GPU NET free: " + what + " returned " + rc);
        }
    }

    // ------------------------------------------------------------------ helpers (executor thread only)

    private static MemorySegment dalloc(long bytes) {
        try (Arena s = Arena.ofConfined()) {
            final MemorySegment p = s.allocate(8, 8);
            ok("cudaMalloc " + bytes, (int) cudaMalloc.invokeExact(p, Math.max(4L, bytes)));
            final MemorySegment d = Ffm.getAddress(p);
            final GpuNetJ owner = BUILDING.get();
            if (owner != null) {
                owner.devs.add(d);
            }
            return d;
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    private static MemorySegment upload(float[] a) {
        final MemorySegment d = dalloc(4L * a.length);
        try (Arena s = Arena.ofConfined()) {          // a staging copy: the synchronous memcpy is its only reader
            final MemorySegment h = s.allocate(4L * a.length, 8);
            h.copyFrom(MemorySegment.ofArray(a));
            memcpy(d, h, 4L * a.length, 1);
        }
        return d;
    }

    private void copyAsync(MemorySegment dst, MemorySegment src, long bytes, int kind) {
        try {
            ok("cudaMemcpyAsync", (int) cudaMemcpyAsync.invokeExact(dst, src, bytes, kind, stream));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    private static void memcpy(MemorySegment dst, MemorySegment src, long bytes, int kind) {
        try {
            ok("cudaMemcpy", (int) cudaMemcpy.invokeExact(dst, src, bytes, kind));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    static RuntimeException rethrow(Throwable t) {
        return t instanceof RuntimeException r ? r : new IllegalStateException(t);
    }

    /** Row-major Y(M x N) = X(M x K) W^T with W row-major (N x K): cuBLAS column-major C = W^T' X'. */
    private void gemm(MemorySegment x, MemorySegment w, MemorySegment y, int m, int n, int k) {
        try {
            ok("cublasSgemm", (int) cublasSgemm.invokeExact(cublas, 1, 0, n, m, k, one, w, k, x, k,
                    zero, y, n));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    /** Argument blocks already built, by their contents: a pass launches the same kernels on the same buffers. */
    private final java.util.Map<java.util.List<Object>, MemorySegment> argCache = new java.util.HashMap<>();

    private void launch(String name, int gx, int gy, int block, int shared, Object... args) {
        final java.util.List<Object> key = new java.util.ArrayList<>(args.length + 1);
        key.add(name);
        for (Object a : args) {
            key.add(a instanceof MemorySegment m && m.byteSize() == 0 ? (Object) m.address() : a);
        }
        MemorySegment ptrs = argCache.get(key);
        if (ptrs == null) {
            ptrs = arena.allocate(8L * args.length, 8);
            for (int i = 0; i < args.length; i++) {
                final MemorySegment v;
                if (args[i] instanceof MemorySegment a && a.byteSize() == 0) {
                    v = arena.allocate(8, 8);
                    Ffm.setAddress(v, a);
                } else if (args[i] instanceof Integer n) {
                    v = arena.allocate(4, 8);
                    Ffm.setInt(v, n);
                } else if (args[i] instanceof Long n) {
                    v = arena.allocate(8, 8);
                    Ffm.setLong(v, n);
                } else if (args[i] instanceof MemorySegment seg) {
                    v = seg;                                  // a struct passed by value (Dims)
                } else {
                    throw new IllegalArgumentException("kernel arg " + args[i]);
                }
                Ffm.setAddressAtIndex(ptrs, i, v);
            }
            argCache.put(key, ptrs);
        }
        try {
            ok("cuLaunchKernel " + name, (int) cuLaunchKernel.invokeExact(fn.get(name), gx, gy, 1, block, 1, 1,
                    shared, stream, ptrs, MemorySegment.NULL));
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    private void init() throws Throwable {
        ok("cudaSetDevice", (int) cudaSetDevice.invokeExact(0));
        final MemorySegment tmp = arena.allocate(16, 8);
        ok("cuInit", (int) cuInit.invokeExact(0));
        ok("cuDevicePrimaryCtxRetain", (int) cuPrimaryRetain.invokeExact(tmp, 0));
        ctx = Ffm.getAddress(tmp);
        ok("cuCtxSetCurrent", (int) cuCtxSetCurrent.invokeExact(ctx));
        ok("cublasCreate", (int) cublasCreate.invokeExact(tmp));
        cublas = Ffm.getAddress(tmp);
        ok("cudaStreamCreateWithFlags", (int) cudaStreamCreate.invokeExact(tmp, 1));
        stream = Ffm.getAddress(tmp);
        ok("cublasSetStream", (int) cublasSetStream.invokeExact(cublas, stream));
        if (PROF) {
            ev = new MemorySegment[STAGES.length - 1];
            for (int i = 0; i < ev.length; i++) {
                ok("cudaEventCreate", (int) cudaEventCreate.invokeExact(tmp));
                ev[i] = Ffm.getAddress(tmp);
            }
        }
        // a fixed workspace, so cuBLAS never allocates while a graph is being captured
        ok("cublasSetWorkspace", (int) cublasSetWorkspace.invokeExact(cublas, dalloc(32L << 20), 32L << 20));
        // compile the kernels for this device
        ok("attr", (int) cudaGetAttr.invokeExact(tmp, 75, 0));
        final int major = Ffm.getInt(tmp);
        ok("attr", (int) cudaGetAttr.invokeExact(tmp, 76, 0));
        final int minor = Ffm.getInt(tmp);
        for (int c : CHUNKS) {
            final Engine e = new Engine(c);
            e.module = loadModule(major, minor, c, tmp);
            e.fn = new java.util.HashMap<>();
            for (String k : new String[]{"k_lib", "k_edge_mean", "k_edge_apply",
                    "k_bias_gelu", "k_value", "k_libmid", "k_skinny_bf16", "k_skinny_f32", "k_zpack", "k_zmid", "k_zproj",
                    "k_pool2", "k_elist", "k_eproj", "k_zscatter", "k_lctxin", "k_skinny_lin_f32"}) {
                ok("cuModuleGetFunction " + k, (int) cuModuleGetFunction.invokeExact(tmp, e.module,
                        arena.allocateFrom(k)));
                e.fn.put(k, Ffm.getAddress(tmp));
            }
            engines.add(e);
        }
        use(engines.get(0));

        // weights
        final int P = sp.pool(), F = sp.cardFeat(), CD = sp.cardDim(), CIN = CD + F, H = sp.hidden();
        final float[] w0f = new float[P * F];
        for (int r = 0; r < P; r++) {
            System.arraycopy(sp.cpW0(), r * CIN + CD, w0f, r * F, F);
        }
        dStatic = upload(sp.cardProjStatic());
        dEmbL1 = upload(sp.embL1());
        dW0f = upload(w0f);
        dB0 = upload(sp.cpB0());
        dW2 = upload(sp.cpW2());
        dB2 = upload(sp.cpB2());
        dEmpty = upload(sp.emptyCard());
        dEdgeW = sp.hasEdges() ? upload(sp.edgeW()) : dalloc(4L * P * P);
        dRel = sp.hasEdges() ? upload(sp.edgeRel()) : dalloc(4L * P);
        dZq = upload(sp.zoneQ());
        dLq = upload(sp.libQ());
        dQctx = sp.queryCtx() != null ? upload(sp.queryCtx()) : dalloc(4L * P);
        if (sp.libCtx() != null) {
            dLctxW = uploadRows(sp.libCtx(), sp.libZones() * P, sp.scalarDim() + sp.zones() * P, false);
            dLctxB = upload(new float[sp.libZones() * P]);
        }
        dTrW = new MemorySegment[sp.trW().length];
        dTrB = new MemorySegment[sp.trW().length];
        skBf16 = new boolean[dTrW.length + 1];
        for (int i = 0; i < dTrW.length; i++) {
            skBf16[i] = bf16Exact(sp.trW()[i]);
            dTrW[i] = uploadRows(sp.trW()[i], H, i == 0 ? sp.trunkIn() : H, skBf16[i]);
            dTrB[i] = upload(sp.trB()[i]);
        }
        skBf16[dTrW.length] = bf16Exact(sp.valW0());
        dValW0 = uploadRows(sp.valW0(), P, H, skBf16[dTrW.length]);
        dValB0 = upload(sp.valB0());
        dValW2 = upload(sp.valW2());
        dValB2 = upload(sp.valB2());
        // the library table: every card row projected with zero features, in fixed 4096-row slabs
        final int rows = sp.embL1().length;
        dLibProj = dalloc(4L * rows * P);
        final MemorySegment slabMid = dalloc(4L * 4096 * P);
        for (int r0 = 0; r0 < rows; r0 += 4096) {
            final int n = Math.min(4096, rows - r0);
            launch("k_libmid", (int) ((4096L * P + 255) / 256), 1, 256, 0,
                    Ffm.off(dStatic, 4L * r0 * P), dB0, slabMid, P, (long) n);
            final MemorySegment outp = Ffm.off(dLibProj, 4L * r0 * P);
            gemm(slabMid, dW2, outp, n, P, P);
            launch("k_bias_gelu", (int) (((long) n * P + 255) / 256), 1, 256, 0, outp, dB2, P, (long) n * P);
        }
        // per-chunk scratch, one set per engine
        for (Engine e : engines) {
            use(e);
            allocScratch(tmp);
            e.dBuf = dBuf;
            e.dOff = dOff;
            e.dMid = dMid;
            e.dPer = dPer;
            e.dMask = dMask;
            e.dLib = dLib;
            e.dLmask = dLmask;
            e.dRmean = dRmean;
            e.dRdelta = dRdelta;
            e.dRdst = dRdst;
            e.dNrecv = dNrecv;
            e.dX = dX;
            e.dH1 = dH1;
            e.dH2 = dH2;
            e.dVmid = dVmid;
            e.dOut = dOut;
            e.dLctxIn = dLctxIn;
            e.dLctx = dLctx;
            e.hBuf = hBuf;
            e.hOut = hOut;
            e.dEList = dEList;
            e.dENList = dENList;
            e.dCRow = dCRow;
            e.dCFeat = dCFeat;
            e.dSlotPos = dSlotPos;
            e.dNPacked = dNPacked;
            e.dCOut = dCOut;
            e.bufWords = bufWords;
        }
        use(engines.get(0));
        ok("sync", (int) cudaSync.invokeExact());
    }

    /** This lane's kernels compiled for {@code c} boards a chunk (the PTX shared by every lane), loaded. */
    private MemorySegment loadModule(int major, int minor, int c, MemorySegment tmp) throws Throwable {
        byte[] ptxBytes = PTX.get(major + "." + minor + "/" + c);
        if (ptxBytes == null) {
            ptxBytes = compilePtx(major, minor, c, tmp);
            PTX.put(major + "." + minor + "/" + c, ptxBytes);
        }
        final MemorySegment ptx = arena.allocate(ptxBytes.length + 1L, 8);
        ptx.copyFrom(MemorySegment.ofArray(ptxBytes));
        ok("cuModuleLoadData", (int) cuModuleLoadData.invokeExact(tmp, ptx));
        return Ffm.getAddress(tmp);
    }

    private byte[] compilePtx(int major, int minor, int c, MemorySegment tmp) throws Throwable {
        ok("nvrtcCreateProgram", (int) nvrtcCreate.invokeExact(tmp, arena.allocateFrom(KERNELS),
                arena.allocateFrom("gpunet.cu"), 0, MemorySegment.NULL, MemorySegment.NULL));
        final MemorySegment prog = Ffm.getAddress(tmp);
        try {
            // --fmad=false: multiply and add stay separate, as the CPU forward does them
            final String[] opts = {"--gpu-architecture=compute_" + major + minor, "--fmad=false", "-DCHUNK=" + c};
            final MemorySegment optv = arena.allocate(8L * opts.length, 8);
            for (int i = 0; i < opts.length; i++) {
                Ffm.setAddressAtIndex(optv, i, arena.allocateFrom(opts[i]));
            }
            final int crc = (int) nvrtcCompile.invokeExact(prog, opts.length, optv);
            if (crc != 0) {
                ok("nvrtcGetProgramLogSize", (int) nvrtcLogSize.invokeExact(prog, tmp));
                final MemorySegment log = arena.allocate(Ffm.getLong(tmp) + 1, 8);
                ok("nvrtcGetProgramLog", (int) nvrtcLog.invokeExact(prog, log));
                throw new IllegalStateException("NVRTC failed to compile the GPU net kernels for chunk " + c + ":\n"
                        + log.getString(0));
            }
            ok("nvrtcGetPTXSize", (int) nvrtcPtxSize.invokeExact(prog, tmp));
            final long n = Ffm.getLong(tmp);
            final MemorySegment ptx = arena.allocate(n, 8);
            ok("nvrtcGetPTX", (int) nvrtcPtx.invokeExact(prog, ptx));
            return ptx.toArray(ValueLayout.JAVA_BYTE);
        } finally {
            final MemorySegment pp = arena.allocate(8, 8);
            Ffm.setAddress(pp, prog);
            soft("nvrtcDestroyProgram", (int) nvrtcDestroy.invokeExact(pp));
        }
    }

    /** The current engine's scratch, sized by its chunk. */
    private void allocScratch(MemorySegment tmp) throws Throwable {
        final int P = sp.pool(), F = sp.cardFeat(), H = sp.hidden();
        bufWords = chunk + (long) chunk * (HW + (long) ZS * (1 + F) + (long) MAX_MD * P);
        dBuf = dalloc(4 * bufWords);
        dOff = dBuf;
        dMid = dalloc(4L * chunk * ZS * P);
        dPer = dalloc(4L * chunk * ZS * P);
        dMask = dalloc((long) chunk * ZS);
        dLib = dalloc(4L * chunk * LS * P);
        dLmask = dalloc((long) chunk * LS);
        dRmean = dalloc(4L * chunk * MAX_EDGES * P);
        dRdelta = dalloc(4L * chunk * MAX_EDGES * P);
        dRdst = dalloc(4L * chunk * MAX_EDGES);
        dNrecv = dalloc(4L * chunk);
        dX = dalloc(4L * chunk * XS);
        // the padding columns are read (times zero weights) and never written: they must hold zeros, not garbage
        ok("cudaMemset", (int) cudaMemset.invokeExact(dX, 0, 4L * chunk * XS));
        dH1 = dalloc(4L * chunk * H);
        dH2 = dalloc(4L * chunk * H);
        dVmid = dalloc(4L * chunk * P);
        if (sp.libCtx() != null) {
            dLctxIn = dalloc(4L * chunk * LCK);
            // the padding columns are read (times zero weights) and never written, as dX's
            ok("cudaMemset", (int) cudaMemset.invokeExact(dLctxIn, 0, 4L * chunk * LCK));
            dLctx = dalloc(4L * chunk * sp.libZones() * P);
        }
        dEList = dalloc(4L * chunk * MAX_EDGES);
        dENList = dalloc(4);
        dCRow = dalloc(4L * chunk * ZS);
        dCFeat = dalloc(4L * chunk * ZS);
        dSlotPos = dalloc(4L * chunk * ZS);
        dNPacked = dalloc(4);
        dCOut = dalloc(4L * chunk * ZS * P);
        dOut = dalloc(4L * chunk * (1 + H));
        ok("cudaMallocHost", (int) cudaMallocHost.invokeExact(tmp, 4 * bufWords));
        hBuf = Ffm.getAddress(tmp);
        ok("cudaMallocHost", (int) cudaMallocHost.invokeExact(tmp, 4L * chunk * (1 + H)));
        hOut = Ffm.getAddress(tmp);
    }

    // ------------------------------------------------------------------ packing (calling thread)

    /**
     * One board as the record the kernels read. {@code tailVec}: the library tail slot's projected vector or null;
     * {@code handTailVec}: the hand zone's tail slot's, or null (always null without a hand zone);
     * {@code mdSlots}/{@code mdVecs}: mean-draw slots and their projected vectors (may be empty).
     */
    Packed pack(int[] zoneIdx, float[] zoneFeat, boolean[] rowSet, int[][] rowWords, float[] zoneW, int[] libIdx,
                float[] libW,
                float[] scalars, int[] edges,
                int nE, float[] tailVec, float[] handTailVec, int[] mdSlots, float[][] mdVecs) {
        final int F = sp.cardFeat(), P = sp.pool(), S = sp.scalarDim();
        if (nE > MAX_EDGES) {
            throw new IllegalStateException(nE + " edges exceeds the GPU net's MAX_EDGES=" + MAX_EDGES);
        }
        if (mdSlots.length > MAX_MD) {
            throw new IllegalStateException(mdSlots.length + " mean-draw slots exceeds the GPU net's MAX_MD=" + MAX_MD);
        }
        // which slots hold a nonzero feature row: scanned once, for the count and again for the rows below; only a slot
        // the encoder gave a row of its own can (rowSet), so the shared zero rows of empty slots are not read
        final boolean[] occ = new boolean[ZS];
        int nOcc = 0;
        for (int s = 0; s < ZS; s++) {
            if (rowWords != null ? rowWords[s] != null : (rowSet == null || rowSet[s]) && nonZero(zoneFeat, s * F, F)) {
                occ[s] = true;
                nOcc++;
            }
        }
        final int[] w = new int[HW + nOcc * (1 + F) + mdSlots.length * P];
        w[0] = nOcc;
        w[1] = nE;
        if (handTailVec != null && NT < 2) {
            throw new IllegalStateException("a hand-zone tail for a net without a hand zone");
        }
        w[2] = (tailVec != null ? 1 : 0) | (handTailVec != null ? 2 : 0);
        w[3] = mdSlots.length;
        int o = 4;
        System.arraycopy(zoneIdx, 0, w, o, ZS);
        o += ZS;
        System.arraycopy(libIdx, 0, w, o, LS);
        o += LS;
        for (int s = 0; s < LS; s++) {
            w[o + s] = Float.floatToRawIntBits(libW == null ? 1f : libW[s]);
        }
        o += LS;
        for (int j = 0; j < S; j++) {
            w[o + j] = Float.floatToRawIntBits(scalars[j]);
        }
        o += S;
        System.arraycopy(edges, 0, w, o, nE * 5);
        o += MAX_EDGES * 5;
        System.arraycopy(mdSlots, 0, w, o, mdSlots.length);
        o += MAX_MD;
        if (tailVec != null) {
            for (int p = 0; p < P; p++) {
                w[o + p] = Float.floatToRawIntBits(tailVec[p]);
            }
        }
        if (handTailVec != null) {
            for (int p = 0; p < P; p++) {
                w[o + P + p] = Float.floatToRawIntBits(handTailVec[p]);
            }
        }
        o += NT * P;
        for (int s = 0; s < ZS; s++) {
            w[o + s] = Float.floatToRawIntBits(zoneW == null ? 1f : zoneW[s]);   // the header's last ZS words
        }
        o += ZS;
        for (int s = 0; s < ZS; s++) {
            if (occ[s]) {
                w[o++] = s;
                if (rowWords != null) {
                    if (rowWords[s].length != F) {
                        throw new IllegalStateException("kept row words " + rowWords[s].length + " != card features " + F);
                    }
                    System.arraycopy(rowWords[s], 0, w, o, F);
                    o += F;
                } else {
                    for (int f = 0; f < F; f++) {
                        w[o++] = Float.floatToRawIntBits(zoneFeat[s * F + f]);
                    }
                }
            }
        }
        for (float[] v : mdVecs) {
            for (int p = 0; p < P; p++) {
                w[o++] = Float.floatToRawIntBits(v[p]);
            }
        }
        PACK_N.increment();
        PACK_OCC.add(nOcc);
        PACK_MD.add(mdSlots.length);
        PACK_WORDS.add(w.length);
        return new Packed(w, null);
    }

    /** Readout: packs, their occupied rows, mean-draw slots and record words. */
    static final java.util.concurrent.atomic.LongAdder PACK_N = new java.util.concurrent.atomic.LongAdder(),
            PACK_OCC = new java.util.concurrent.atomic.LongAdder(), PACK_MD = new java.util.concurrent.atomic.LongAdder(),
            PACK_WORDS = new java.util.concurrent.atomic.LongAdder();

    static String packReadout() {
        final long n = Math.max(1, PACK_N.sum());
        return String.format(" | packs %,d: %.1f occupied rows, %.1f mean-draw slots, %.0f words each", PACK_N.sum(),
                PACK_OCC.sum() / (double) n, PACK_MD.sum() / (double) n, PACK_WORDS.sum() / (double) n);
    }

    private static boolean nonZero(float[] a, int off, int len) {
        for (int i = off; i < off + len; i++) {
            if (a[i] != 0f) {
                return true;
            }
        }
        return false;
    }

    /** Value logits (and, when {@code hidden} is non-null, trunk outputs) for {@code boards}; blocks until done. */
    float[] forward(List<Packed> boards, float[][] hidden) {
        final float[] logits = new float[boards.size()];
        final Req r = new Req(boards, logits, hidden, new CompletableFuture<>());
        queue.add(r);
        try {
            r.done().join();
        } catch (java.util.concurrent.CompletionException e) {
            throw rethrow(e.getCause());
        }
        return logits;
    }

    // ------------------------------------------------------------------ executor

    static final java.util.concurrent.atomic.AtomicLong PASSES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PASS_BOARDS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PASS_NS = new java.util.concurrent.atomic.AtomicLong();
    /** Readout: passes and their time by the boards a pass held, so a pass's fixed cost can be told from its per-board
     *  cost (buckets: 1, 2, 3, 4, 5-8, 9-16, 17-32, 33-64, 65+). */
    static final int[] PASS_BUCKET_TOP = {1, 2, 3, 4, 8, 16, 32, 64, Integer.MAX_VALUE};
    static final java.util.concurrent.atomic.AtomicLongArray PASS_N_BY = new java.util.concurrent.atomic.AtomicLongArray(9);
    static final java.util.concurrent.atomic.AtomicLongArray PASS_NS_BY = new java.util.concurrent.atomic.AtomicLongArray(9);
    static final java.util.concurrent.atomic.AtomicLongArray PASS_BOARDS_BY = new java.util.concurrent.atomic.AtomicLongArray(9);

    static String passHistogram() {
        final StringBuilder sb = new StringBuilder(" | chunks run by size:");
        for (int i = 0; i < CHUNKS.length; i++) {
            sb.append(String.format(" %d: %,d", CHUNKS[i], CHUNKS_RUN.get(i)));
        }
        sb.append(" | passes by boards held:");
        final String[] lab = {"1", "2", "3", "4", "5-8", "9-16", "17-32", "33-64", "65+"};
        for (int i = 0; i < lab.length; i++) {
            final long n = PASS_N_BY.get(i);
            if (n > 0) {
                sb.append(String.format(" %s: %,d x %.2f ms (%.1f boards)", lab[i], n, PASS_NS_BY.get(i) / 1e6 / n,
                        (double) PASS_BOARDS_BY.get(i) / n));
            }
        }
        return sb.toString();
    }

    /** One readout line per 30 s for the whole JVM, whichever lane gets there first. */
    private static final java.util.concurrent.atomic.AtomicLong LAST_REPORT =
            new java.util.concurrent.atomic.AtomicLong(System.nanoTime());

    private void loop() {
        final List<Req> reqs = new ArrayList<>();
        while (true) {
            reqs.clear();
            try {
                reqs.add(queue.take());
            } catch (InterruptedException e) {
                return;
            }
            queue.drainTo(reqs);
            final long t0 = System.nanoTime();
            try {
                final List<Packed> all = new ArrayList<>();
                for (Req r : reqs) {
                    all.addAll(r.boards());
                }
                final float[] logits = new float[all.size()];
                final float[][] hid = new float[all.size()][];
                for (int s = 0; s < all.size(); ) {
                    final Engine eng = engineFor(all.size() - s);
                    use(eng);
                    final int e = Math.min(all.size(), s + eng.chunk);
                    runChunk(all, s, e, logits, hid);
                    CHUNKS_RUN.incrementAndGet(java.util.Arrays.binarySearch(CHUNKS, eng.chunk));
                    if (INV_CHECK > 0 && (e - s > 1 || engines.size() > 1) && INV_CHUNKS.incrementAndGet() % INV_CHECK == 0) {
                        invCheck(all, s, e, logits, hid);
                    }
                    s = e;
                }
                int k = 0;
                for (Req r : reqs) {
                    for (int i = 0; i < r.boards().size(); i++, k++) {
                        r.logits()[i] = logits[k];
                        if (r.hidden() != null) {
                            if (r.hidden()[i] == null || r.hidden()[i].length != sp.hidden()) {
                                r.hidden()[i] = hid[k];
                            } else {
                                System.arraycopy(hid[k], 0, r.hidden()[i], 0, sp.hidden());
                            }
                        }
                    }
                    r.done().complete(null);
                }
                PASSES.incrementAndGet();
                PASS_BOARDS.addAndGet(all.size());
                final long azPassNs = System.nanoTime() - t0;
                PASS_NS.addAndGet(azPassNs);
                int azB = 0;
                while (all.size() > PASS_BUCKET_TOP[azB]) {
                    azB++;
                }
                PASS_N_BY.incrementAndGet(azB);
                PASS_NS_BY.addAndGet(azB, azPassNs);
                PASS_BOARDS_BY.addAndGet(azB, all.size());
                final long last = LAST_REPORT.get();
                if (t0 - last > 30_000_000_000L && LAST_REPORT.compareAndSet(last, t0)) {   // progress on a clock
                    System.out.println(GpuClient.readout());
                }
            } catch (Throwable t) {
                for (Req r : reqs) {
                    r.done().completeExceptionally(t);
                }
            }
        }
    }

    /** -Daz.gpuprof: per-stage times of a pass, added here. The host stages (pack, unpack) are wall clock; the device
     *  stages are CUDA events recorded on the lane's stream and read after the pass's own sync, so the profile does
     *  not serialise the pass. It runs without the captured graph, so a device stage also holds any wait for the
     *  host to launch its kernels. */
    static final boolean PROF = AzFlags.on("gpuprof");
    static final String[] STAGES = {"pack", "h2d", "zone_proj", "lib", "edges", "pool", "trunk", "value", "d2h", "unpack"};
    static final java.util.concurrent.atomic.AtomicLongArray STAGE_NS =
            new java.util.concurrent.atomic.AtomicLongArray(STAGES.length);
    private long markT;
    private MemorySegment[] ev;
    private final MemorySegment evMs = arena.allocate(4, 8);

    /** Ends {@code stage}: host stages (first and last) by the clock, device stages by an event on the stream. */
    private void mark(int stage) {
        if (!PROF) {
            return;
        }
        if (stage == 0 || stage == STAGES.length - 1) {
            final long now = System.nanoTime();
            STAGE_NS.addAndGet(stage, now - markT);
            markT = now;
        }
        if (stage < ev.length) {
            try {
                ok("cudaEventRecord", (int) cudaEventRecord.invokeExact(ev[stage], stream));
            } catch (Throwable t) {
                throw rethrow(t);
            }
        }
    }

    /** After the pass's sync: the device stages' times from consecutive events. */
    private void profGather() throws Throwable {
        if (!PROF) {
            return;
        }
        for (int st = 1; st < ev.length; st++) {
            ok("cudaEventElapsedTime", (int) cudaEventElapsed.invokeExact(evMs, ev[st - 1], ev[st]));
            STAGE_NS.addAndGet(st, (long) (Ffm.getFloatAtIndex(evMs, 0) * 1e6));
        }
        markT = System.nanoTime();
    }

    static String profReadout() {
        if (!PROF) {
            return "";
        }
        final long p = Math.max(1, PASSES.get());
        final StringBuilder sb = new StringBuilder("; per pass:");
        for (int i = 0; i < STAGES.length; i++) {
            sb.append(String.format(" %s %.0f us", STAGES[i], STAGE_NS.get(i) / 1e3 / p));
        }
        return sb.toString();
    }

    /** -Daz.audit=gpuinvcheck: every Nth chunk holding more than one board is re-run one board at a time, each board alone
     *  at the chunk's first position, and every output compared bit for bit. Any difference means a board's result
     *  depends on its batch-mates or its position, which breaks the bit-exact replay of rollouts. */
    static final int INV_CHECK = AzFlags.on("gpuinvcheck") ? 8 : 0;
    static final java.util.concurrent.atomic.AtomicLong INV_CHUNKS = new java.util.concurrent.atomic.AtomicLong();
    /** Chunks run per engine size (index into CHUNKS). */
    static final java.util.concurrent.atomic.AtomicLongArray CHUNKS_RUN = new java.util.concurrent.atomic.AtomicLongArray(CHUNKS.length);
    static final java.util.concurrent.atomic.AtomicLong INV_BOARDS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong INV_BAD = new java.util.concurrent.atomic.AtomicLong();

    private void invCheck(List<Packed> all, int s, int e, float[] logits, float[][] hid) throws Throwable {
        // each board alone, on another engine where there is one: neither its batch-mates nor its chunk size may
        // change a bit of its result
        final Engine ran = current;
        Engine other = ran;
        for (Engine x : engines) {
            if (x != ran) {
                other = x;
                break;
            }
        }
        for (int i = s; i < e; i++) {
            final float[] l1 = new float[1];
            final float[][] h1 = new float[1][];
            use(other);
            runChunk(List.of(all.get(i)), 0, 1, l1, h1);
            use(ran);
            boolean same = Float.floatToRawIntBits(l1[0]) == Float.floatToRawIntBits(logits[i]);
            for (int k = 0; same && k < h1[0].length; k++) {
                same = Float.floatToRawIntBits(h1[0][k]) == Float.floatToRawIntBits(hid[i][k]);
            }
            INV_BOARDS.incrementAndGet();
            if (!same) {
                INV_BAD.incrementAndGet();
            }
        }
    }

    private void runChunk(List<Packed> all, int s, int e, float[] logits, float[][] hid) throws Throwable {
        markT = System.nanoTime();
        final int P = sp.pool(), H = sp.hidden(), F = sp.cardFeat();
        final MemorySegment hb = hBuf.reinterpret(4 * bufWords);
        long o = chunk;
        for (int i = 0; i < chunk; i++) {
            if (s + i < e) {
                final int[] w = all.get(s + i).words();
                Ffm.setIntAtIndex(hb, i, (int) o);
                hb.asSlice(4 * o, 4L * w.length).copyFrom(MemorySegment.ofArray(w));
                o += w.length;
            } else {
                Ffm.setIntAtIndex(hb, i, -1);
            }
        }
        mark(0);
        copyAsync(dBuf, hBuf, 4 * o, 1);
        mark(1);
        // The forward replays as one captured CUDA graph instead of a launch per kernel; the profiler times each
        // launch, so it runs them directly.
        if (!PROF) {
            if (graphExec == null) {
                final MemorySegment g = arena.allocate(8, 8);
                ok("cudaStreamBeginCapture", (int) cudaBeginCapture.invokeExact(stream, 1));   // thread-local mode
                compute();
                ok("cudaStreamEndCapture", (int) cudaEndCapture.invokeExact(stream, g));
                final MemorySegment ge = arena.allocate(8, 8);
                graph = Ffm.getAddress(g);
                ok("cudaGraphInstantiate", (int) cudaGraphInstantiate.invokeExact(ge, graph, 0L));
                graphExec = Ffm.getAddress(ge);
            }
            ok("cudaGraphLaunch", (int) cudaGraphLaunch.invokeExact(graphExec, stream));
        } else {
            compute();
        }
        copyAsync(hOut, dOut, 4L * chunk * (1 + H), 2);
        mark(8);
        ok("cudaStreamSynchronize", (int) cudaStreamSync.invokeExact(stream));
        profGather();
        if (GpuClient.CHECK) {
            checkTrunkInputs(all, s, e);
        }
        final MemorySegment ho = hOut.reinterpret(4L * chunk * (1 + H));
        for (int i = s; i < e; i++) {
            logits[i] = Ffm.getFloatAtIndex(ho, i - s);
            final float[] h = new float[H];
            MemorySegment.ofArray(h).copyFrom(ho.asSlice(4L * (chunk + (long) (i - s) * H), 4L * H));
            hid[i] = h;
        }
        mark(9);
    }

    /**
     * -Daz.gpucheck: this chunk's trunk inputs read back and compared with the CPU's (Packed.cpuX), the largest
     * difference into GpuClient.MAX_X_DIFF. The trunk output is a poor witness for pooling -- the library blocks
     * barely move it -- so a pool computed wrong on the GPU shows here first.
     */
    private void checkTrunkInputs(List<Packed> all, int s, int e) {
        if (all.get(s).cpuX() == null) {
            return;
        }
        final int n = e - s;
        final float[] host = new float[n * XS];
        try (Arena a = Arena.ofConfined()) {
            final MemorySegment h = a.allocate(4L * n * XS, 8);
            memcpy(h, dX, 4L * n * XS, 2);
            MemorySegment.ofArray(host).copyFrom(h);
        }
        double worst = 0.0;
        for (int i = s; i < e; i++) {
            final float[] cpu = all.get(i).cpuX();
            if (cpu == null) {
                continue;
            }
            final int base = (i - s) * XS;
            for (int j = 0; j < sp.trunkIn(); j++) {
                worst = Math.max(worst, Math.abs(cpu[j] - host[base + j]));
            }
        }
        GpuClient.MAX_X_DIFF.accumulate(worst);
    }

    /** gelu(X W^T + b) on the engine's chunk of rows of X (row stride xs) into Y (chunk x n), by k_skinny. */
    private void skinny(MemorySegment x, int xs, MemorySegment w, boolean bf16, int kp, MemorySegment bias,
                        MemorySegment y, int n) {
        launch(bf16 ? "k_skinny_bf16" : "k_skinny_f32", n / (SK_WARPS * SK_NPW), 1, 32 * SK_WARPS, 0, x, xs, w, kp,
                bias, y, n);
    }

    /** The forward on the uploaded chunk, into dOut (logits, then trunk outputs): the part a graph captures. */
    private void compute() {
        final int P = sp.pool(), H = sp.hidden();
        // board offsets (the first chunk words) count from the buffer start, which is also where the kernels index from
        final MemorySegment base = dBuf;
        // grids sized for a full chunk (the graph fixes them); blocks past the packed count return at once
        launch("k_zpack", 1, 1, 256, 0, base, dOff, dims, dEmbL1, dCRow, dCFeat, dSlotPos, dNPacked);
        launch("k_zmid", chunk * ZS, 1, P, 0, base, dims, dCRow, dCFeat, dNPacked, dW0f, dB0, dStatic, dMid);
        launch("k_zproj", (chunk * ZS + 31) / 32, P / 64, 256, 0, dMid, dNPacked, dW2, dB2, P, dCOut);
        launch("k_zscatter", chunk, ZS, P, 0, base, dOff, dims, dCOut, dSlotPos, dPer, dEmpty, dMask);
        mark(2);
        // the tails are the header's words before its last ZS (the zone weights, zw)
        launch("k_lib", chunk, LS, P, 0, base, dOff, dims, dLibProj, dEmbL1, dEmpty, dLib, dLmask, ZoneEncode.TAIL_SLOT,
                HW - ZS - NT * P, NT > 1 ? ZoneEncode.HAND_TAIL_SLOT : -1, HW - ZS - P);
        mark(3);
        if (sp.hasEdges()) {
            launch("k_edge_mean", chunk, 1, P, 0, base, dOff, dims, dPer, dRel, sp.numRel(), dRmean, dRdst, dNrecv);
            launch("k_elist", 1, 1, 32, 0, dNrecv, dEList, dENList);
            launch("k_eproj", (chunk * MAX_EDGES + 31) / 32, P / 64, 256, 0, dRmean, dEList, dENList, dEdgeW, P,
                    dRdelta);
            launch("k_edge_apply", chunk, MAX_EDGES, P, 0, dims, dPer, dRdelta, dRdst);
        }
        mark(4);
        final int poolShared = 4 * (P + Math.max(ZC, sp.libCards()));
        final int hasCtx = sp.queryCtx() != null ? 1 : 0;
        if (sp.libCtx() == null) {
            launch("k_pool2", chunk, sp.zones() + sp.libZones(), P, poolShared, base, dOff, dims,
                    dPer, dMask, dLib, dLmask, dZq, dLq, dQctx, hasCtx, dX, 0, dX, 0);
        } else {
            // *** THE LIBRARY QUERY READS THE POOLED BOARD. *** So the board zones pool first, lib_ctx is applied to
            // [scalars, their attention blocks], and only then the library zones pool with their offsets.
            launch("k_pool2", chunk, sp.zones(), P, poolShared, base, dOff, dims,
                    dPer, dMask, dLib, dLmask, dZq, dLq, dQctx, hasCtx, dX, 0, dX, 0);
            launch("k_lctxin", chunk, 1, 256, 0, base, dOff, dims, dX, dLctxIn, LCK);
            launch("k_skinny_lin_f32", sp.libZones() * P / (SK_WARPS * SK_NPW), 1, 32 * SK_WARPS, 0, dLctxIn, LCK,
                    dLctxW, LCK, dLctxB, dLctx, sp.libZones() * P);
            launch("k_pool2", chunk, sp.libZones(), P, poolShared, base, dOff, dims,
                    dPer, dMask, dLib, dLmask, dZq, dLq, dQctx, hasCtx, dX, sp.zones(), dLctx, 1);
        }
        mark(5);
        MemorySegment cur = dX;
        int curW = sp.trunkIn();
        for (int li = 0; li < dTrW.length; li++) {
            final MemorySegment nxt = (li % 2 == 0) ? dH1 : dH2;
            skinny(cur, li == 0 ? XS : H, dTrW[li], skBf16[li], padK(curW), dTrB[li], nxt, H);
            cur = nxt;
            curW = H;
        }
        mark(6);
        skinny(cur, H, dValW0, skBf16[dTrW.length], padK(H), dValB0, dVmid, P);
        launch("k_value", chunk, 1, P, 4 * P, dVmid, dValW2, dValB2, P, dOut);
        mark(7);
        copyAsync(Ffm.off(dOut, 4L * chunk), cur, 4L * chunk * H, 3);
    }
}
