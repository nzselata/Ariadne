package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Predicate;

/**
 * *** ONE READER FOR THE SET-NET BLOBS (the drafter's AZD2, the builders' AZB1). *** Both formats are: magic, signature,
 * a few header ints (the caller's), the weight tensors, the parity cases, nothing after. DraftNetLoader and
 * BuilderNetLoader read the header fields and assemble their nets; everything else lives here.
 *
 * <p>*** EVERY TENSOR IS FETCHED BY NAME AND ITS SHAPE IS CHECKED. *** The failure this guards is not a crash -- it is
 * a load that succeeds against the wrong tensor and computes a plausible wrong answer. {@link #get} refuses a missing
 * name and a size mismatch, and {@link #unread} lists every tensor the assembly did not consume: an unread tensor means
 * Python grew a module that Java does not implement, which runs and computes a different function.
 *
 * <p>*** THE SIGNATURE IS RECOMPUTED, NOT JUST READ. *** Python hashes exactly the weight-tensor byte range, so Java
 * hashes the same bytes and refuses a file that does not match: a truncated copy, a half-written export, or a blob
 * paired with the wrong checkpoint. A signature that is carried but never checked is decoration.
 *
 * <p>The parity cases are read and kept; DraftNetParity and BuilderNetParity run them.
 */
final class SetNetBlob {

    /** One recorded decision: input tensors plus torch's own outputs for them. */
    static final class Case {
        final String name;
        final Map<String, float[]> in = new LinkedHashMap<>();
        final Map<String, int[]> shape = new LinkedHashMap<>();

        Case(String name) {
            this.name = name;
        }

        boolean has(String tensor) {
            return in.containsKey(tensor);
        }
    }

    final Map<String, float[]> tensors = new LinkedHashMap<>();
    final Map<String, int[]> shapes = new LinkedHashMap<>();
    final List<Case> cases = new ArrayList<>();
    final Set<String> consumed = new HashSet<>();
    final String signature;
    /** The format's header ints, in file order (their meaning is the caller's). */
    final int[] header;

    private SetNetBlob(String signature, int[] header) {
        this.signature = signature;
        this.header = header;
    }

    /** Read {@code path}: {@code magic} first, then the signature, {@code headerInts} ints, tensors and cases. */
    static SetNetBlob read(String path, String magic, String what, int headerInts) throws IOException {
        final ByteBuffer bb = ByteBuffer.wrap(Files.readAllBytes(Paths.get(path))).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] m = new byte[4];
        bb.get(m);
        if (!new String(m, StandardCharsets.US_ASCII).equals(magic)) {
            throw new IllegalStateException("not an " + magic + " " + what + " blob: " + path);
        }
        final String sig = pstr(bb);
        final int[] header = new int[headerInts];
        for (int i = 0; i < headerInts; i++) {
            header[i] = bb.getInt();
        }
        final SetNetBlob b = new SetNetBlob(sig, header);
        final int weightsFrom = bb.position() + 4;      // past the tensor COUNT, which is not hashed
        readTensors(bb, b.tensors, b.shapes);
        b.verifySignature(what, bb.array(), weightsFrom, bb.position());
        final int nCases = bb.getInt();
        for (int c = 0; c < nCases; c++) {
            final Case k = new Case(pstr(bb));
            readTensors(bb, k.in, k.shape);
            b.cases.add(k);
        }
        if (bb.remaining() != 0) {
            throw new IllegalStateException(bb.remaining() + " unread bytes in " + path + ": the writer and this "
                    + "reader disagree about the format.");
        }
        return b;
    }

    private static void readTensors(ByteBuffer bb, Map<String, float[]> into, Map<String, int[]> shapesInto) {
        final int n = bb.getInt();
        for (int t = 0; t < n; t++) {
            final String name = pstr(bb);
            final int ndim = bb.getInt();
            final int[] dims = new int[ndim];
            int count = 1;
            for (int i = 0; i < ndim; i++) {
                dims[i] = bb.getInt();
                count *= dims[i];
            }
            final float[] a = new float[count];
            for (int i = 0; i < count; i++) {
                a[i] = bb.getFloat();
            }
            into.put(name, a);
            shapesInto.put(name, dims);
        }
    }

    private void verifySignature(String what, byte[] raw, int from, int to) {
        final String got;
        try {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            md.update(raw, from, to - from);
            final StringBuilder sb = new StringBuilder();
            for (byte b : md.digest()) {
                sb.append(String.format("%02x", b));
            }
            got = sb.substring(0, 16);
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("no SHA-256", e);
        }
        if (!got.equals(signature)) {
            throw new IllegalStateException(what + " signature mismatch: the file declares " + signature + " but its "
                    + (to - from) + " weight bytes hash to " + got
                    + ". The blob is truncated, corrupt, or was assembled by a different writer.");
        }
    }

    private static String pstr(ByteBuffer bb) {
        final byte[] b = new byte[bb.getInt()];
        bb.get(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    /** A weight tensor by name, with its element count checked; it is then consumed. */
    float[] get(String name, int expected) {
        final float[] a = tensors.get(name);
        if (a == null) {
            throw new IllegalStateException("the blob has no tensor '" + name + "'. Python has "
                    + "renamed or removed a module and this loader still expects it.");
        }
        if (a.length != expected) {
            throw new IllegalStateException("tensor '" + name + "' has " + a.length
                    + " elements, expected " + expected + " -- the two sides disagree about a shape,"
                    + " which loads fine and computes the wrong function.");
        }
        consumed.add(name);
        return a;
    }

    SetPolicyNet.Linear linear(String prefix, int in, int out) {
        return new SetPolicyNet.Linear(get(prefix + ".weight", in * out), get(prefix + ".bias", out), in, out);
    }

    /** The Linear -> GELU -> Linear shape every head and conditioning module uses. */
    SetPolicyNet.Mlp mlp(String prefix, int in, int hid, int out) {
        return new SetPolicyNet.Mlp(linear(prefix + ".0", in, hid), linear(prefix + ".2", hid, out));
    }

    SetPool pool(String prefix, int d, int heads) {
        return new SetPool(d, heads,
                get(prefix + ".query", d),
                get(prefix + ".attn.in_proj_weight", 3 * d * d),
                get(prefix + ".attn.in_proj_bias", 3 * d),
                get(prefix + ".attn.out_proj.weight", d * d),
                get(prefix + ".attn.out_proj.bias", d),
                get(prefix + ".norm.weight", d),
                get(prefix + ".norm.bias", d));
    }

    /** The tensors never consumed, other than those {@code known} names as deliberately unused. */
    List<String> unread(Predicate<String> known) {
        final List<String> out = new ArrayList<>();
        for (String k : tensors.keySet()) {
            if (!consumed.contains(k) && !known.test(k)) {
                out.add(k);
            }
        }
        return out;
    }
}
