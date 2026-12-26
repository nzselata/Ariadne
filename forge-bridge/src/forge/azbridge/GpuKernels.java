package forge.azbridge;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * One GPU worker's device state, on the CUDA bindings {@link GpuNetJ} loads (process-wide, package-private): device 0's
 * primary context made current on the constructing thread, a non-blocking stream, a kernel source compiled by NVRTC
 * (once per JVM per source tag and device architecture) and loaded, and the allocations it makes, all given back by
 * {@link #free}. Every method runs on the thread that constructed it: the context is current there.
 *
 * <p>Kernel arguments follow GpuNetJ.launch: a zero-length MemorySegment is a device pointer, an Integer or Long a
 * scalar, a sized MemorySegment a struct passed by value; argument blocks are built once per distinct argument list.
 */
final class GpuKernels {
    private final Arena arena = Arena.ofShared();
    private final List<MemorySegment> devs = new ArrayList<>();
    private final List<MemorySegment> hosts = new ArrayList<>();
    private final Map<String, MemorySegment> fn = new HashMap<>();
    private final Map<List<Object>, MemorySegment> argCache = new HashMap<>();
    private final MemorySegment tmp;
    private MemorySegment ctx;
    private MemorySegment stream;
    private MemorySegment module;
    private boolean closed;
    private static final Map<String, byte[]> PTX = new ConcurrentHashMap<>();

    /**
     * @param tag     names the source for the PTX cache: one tag, one source text
     * @param options NVRTC options after the architecture (e.g. "--fmad=false", "-DD=256")
     */
    GpuKernels(String tag, String source, String[] options, String... kernels) {
        GpuNetJ.loadLibraries(GpuClient.torchLib());
        tmp = arena.allocate(16, 8);
        try {
            GpuNetJ.ok("cudaSetDevice", (int) GpuNetJ.cudaSetDevice.invokeExact(0));
            GpuNetJ.ok("cuInit", (int) GpuNetJ.cuInit.invokeExact(0));
            GpuNetJ.ok("cuDevicePrimaryCtxRetain", (int) GpuNetJ.cuPrimaryRetain.invokeExact(tmp, 0));
            ctx = GpuNetJ.Ffm.getAddress(tmp);
            GpuNetJ.ok("cuCtxSetCurrent", (int) GpuNetJ.cuCtxSetCurrent.invokeExact(ctx));
            GpuNetJ.ok("cudaStreamCreateWithFlags", (int) GpuNetJ.cudaStreamCreate.invokeExact(tmp, 1));
            stream = GpuNetJ.Ffm.getAddress(tmp);
            GpuNetJ.ok("attr", (int) GpuNetJ.cudaGetAttr.invokeExact(tmp, 75, 0));
            final int major = GpuNetJ.Ffm.getInt(tmp);
            GpuNetJ.ok("attr", (int) GpuNetJ.cudaGetAttr.invokeExact(tmp, 76, 0));
            final int minor = GpuNetJ.Ffm.getInt(tmp);
            final String key = tag + "/" + major + "." + minor + "/" + String.join(" ", options);
            byte[] ptx = PTX.get(key);
            if (ptx == null) {
                ptx = compile(tag, source, major, minor, options);
                PTX.put(key, ptx);
            }
            final MemorySegment image = arena.allocate(ptx.length + 1L, 8);
            image.copyFrom(MemorySegment.ofArray(ptx));
            GpuNetJ.ok("cuModuleLoadData", (int) GpuNetJ.cuModuleLoadData.invokeExact(tmp, image));
            module = GpuNetJ.Ffm.getAddress(tmp);
            for (String k : kernels) {
                GpuNetJ.ok("cuModuleGetFunction " + k,
                        (int) GpuNetJ.cuModuleGetFunction.invokeExact(tmp, module, arena.allocateFrom(k)));
                fn.put(k, GpuNetJ.Ffm.getAddress(tmp));
            }
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
    }

    private byte[] compile(String tag, String source, int major, int minor, String[] options) throws Throwable {
        GpuNetJ.ok("nvrtcCreateProgram", (int) GpuNetJ.nvrtcCreate.invokeExact(tmp, arena.allocateFrom(source),
                arena.allocateFrom(tag + ".cu"), 0, MemorySegment.NULL, MemorySegment.NULL));
        final MemorySegment prog = GpuNetJ.Ffm.getAddress(tmp);
        try {
            final String[] opts = new String[options.length + 1];
            opts[0] = "--gpu-architecture=compute_" + major + minor;
            System.arraycopy(options, 0, opts, 1, options.length);
            final MemorySegment optv = arena.allocate(8L * opts.length, 8);
            for (int i = 0; i < opts.length; i++) {
                GpuNetJ.Ffm.setAddressAtIndex(optv, i, arena.allocateFrom(opts[i]));
            }
            final int crc = (int) GpuNetJ.nvrtcCompile.invokeExact(prog, opts.length, optv);
            if (crc != 0) {
                GpuNetJ.ok("nvrtcGetProgramLogSize", (int) GpuNetJ.nvrtcLogSize.invokeExact(prog, tmp));
                final MemorySegment log = arena.allocate(GpuNetJ.Ffm.getLong(tmp) + 1, 8);
                GpuNetJ.ok("nvrtcGetProgramLog", (int) GpuNetJ.nvrtcLog.invokeExact(prog, log));
                throw new IllegalStateException("NVRTC failed to compile " + tag + ":\n" + log.getString(0));
            }
            GpuNetJ.ok("nvrtcGetPTXSize", (int) GpuNetJ.nvrtcPtxSize.invokeExact(prog, tmp));
            final MemorySegment out = arena.allocate(GpuNetJ.Ffm.getLong(tmp), 8);
            GpuNetJ.ok("nvrtcGetPTX", (int) GpuNetJ.nvrtcPtx.invokeExact(prog, out));
            return out.toArray(ValueLayout.JAVA_BYTE);
        } finally {
            final MemorySegment pp = arena.allocate(8, 8);
            GpuNetJ.Ffm.setAddress(pp, prog);
            GpuNetJ.soft("nvrtcDestroyProgram", (int) GpuNetJ.nvrtcDestroy.invokeExact(pp));
        }
    }

    /** A device allocation of {@code bytes}, owned by this worker. */
    MemorySegment dalloc(long bytes) {
        try {
            GpuNetJ.ok("cudaMalloc " + bytes, (int) GpuNetJ.cudaMalloc.invokeExact(tmp, Math.max(4L, bytes)));
            final MemorySegment d = GpuNetJ.Ffm.getAddress(tmp);
            devs.add(d);
            return d;
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
    }

    /** A device allocation of {@code bytes}, zero-filled. */
    MemorySegment dzero(long bytes) {
        final MemorySegment d = dalloc(bytes);
        try {
            GpuNetJ.ok("cudaMemset", (int) GpuNetJ.cudaMemset.invokeExact(d, 0, Math.max(4L, bytes)));
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
        return d;
    }

    /** {@code a} on the device. */
    MemorySegment upload(float[] a) {
        final MemorySegment d = dalloc(4L * a.length);
        try (Arena s = Arena.ofConfined()) {
            final MemorySegment h = s.allocate(4L * Math.max(1, a.length), 8);
            h.copyFrom(MemorySegment.ofArray(a));
            GpuNetJ.ok("cudaMemcpy", (int) GpuNetJ.cudaMemcpy.invokeExact(d, h, 4L * a.length, 1));
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
        return d;
    }

    /** Pinned host memory of {@code bytes}, owned by this worker, sized so Java can read and write it. */
    MemorySegment hostAlloc(long bytes) {
        try {
            GpuNetJ.ok("cudaMallocHost " + bytes, (int) GpuNetJ.cudaMallocHost.invokeExact(tmp, Math.max(4L, bytes)));
            final MemorySegment h = GpuNetJ.Ffm.getAddress(tmp);
            hosts.add(h);
            return h.reinterpret(Math.max(4L, bytes));
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
    }

    /** cudaMemcpyAsync on this worker's stream; kind 1 host to device, 2 device to host. */
    void copyAsync(MemorySegment dst, MemorySegment src, long bytes, int kind) {
        try {
            GpuNetJ.ok("cudaMemcpyAsync", (int) GpuNetJ.cudaMemcpyAsync.invokeExact(dst, src, bytes, kind, stream));
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
    }

    void sync() {
        try {
            GpuNetJ.ok("cudaStreamSynchronize", (int) GpuNetJ.cudaStreamSync.invokeExact(stream));
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
    }

    void launch(String name, int gx, int gy, int block, int shared, Object... args) {
        final List<Object> key = new ArrayList<>(args.length + 1);
        key.add(name);
        for (Object a : args) {
            key.add(a instanceof MemorySegment m && m.byteSize() == 0 ? (Object) m.address() : a);
        }
        MemorySegment ptrs = argCache.get(key);
        if (ptrs == null) {
            ptrs = arena.allocate(8L * Math.max(1, args.length), 8);
            for (int i = 0; i < args.length; i++) {
                final MemorySegment v;
                if (args[i] instanceof MemorySegment a && a.byteSize() == 0) {
                    v = arena.allocate(8, 8);
                    GpuNetJ.Ffm.setAddress(v, a);
                } else if (args[i] instanceof Integer n) {
                    v = arena.allocate(4, 8);
                    GpuNetJ.Ffm.setInt(v, n);
                } else if (args[i] instanceof Long n) {
                    v = arena.allocate(8, 8);
                    GpuNetJ.Ffm.setLong(v, n);
                } else if (args[i] instanceof MemorySegment seg) {
                    v = seg;
                } else {
                    throw new IllegalArgumentException("kernel arg " + args[i]);
                }
                GpuNetJ.Ffm.setAddressAtIndex(ptrs, i, v);
            }
            argCache.put(key, ptrs);
        }
        final MemorySegment f = fn.get(name);
        if (f == null) {
            throw new IllegalArgumentException("no kernel " + name + " in this module");
        }
        try {
            GpuNetJ.ok("cuLaunchKernel " + name, (int) GpuNetJ.cuLaunchKernel.invokeExact(f, gx, gy, 1, block, 1, 1,
                    shared, stream, ptrs, MemorySegment.NULL));
        } catch (Throwable t) {
            throw GpuNetJ.rethrow(t);
        }
    }

    /** Give back everything this worker holds. */
    void free() {
        if (closed) {
            return;
        }
        closed = true;
        try {
            GpuNetJ.soft("cuCtxSetCurrent", (int) GpuNetJ.cuCtxSetCurrent.invokeExact(ctx));
            GpuNetJ.soft("cudaStreamSynchronize", (int) GpuNetJ.cudaStreamSync.invokeExact(stream));
            for (MemorySegment h : hosts) {
                GpuNetJ.soft("cudaFreeHost", (int) GpuNetJ.cudaFreeHost.invokeExact(h));
            }
            for (MemorySegment d : devs) {
                GpuNetJ.soft("cudaFree", (int) GpuNetJ.cudaFree.invokeExact(d));
            }
            if (module != null) {
                GpuNetJ.soft("cuModuleUnload", (int) GpuNetJ.cuModuleUnload.invokeExact(module));
            }
            GpuNetJ.soft("cudaStreamDestroy", (int) GpuNetJ.cudaStreamDestroy.invokeExact(stream));
            GpuNetJ.soft("cuDevicePrimaryCtxRelease", (int) GpuNetJ.cuPrimaryRelease.invokeExact(0));
        } catch (Throwable t) {
            Failures.fail("GpuKernels.free", t);
        }
        devs.clear();
        hosts.clear();
        arena.close();
    }
}
