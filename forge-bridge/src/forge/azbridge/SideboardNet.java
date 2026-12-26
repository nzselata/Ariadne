package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The constructed sideboarder (mtg_deckbuild/sideboard_net.py SideboardNet), in Java: each of our non-land cards' value
 * per copy (win probability) against the opponent's estimated list. A set transformer -- their tokens through one
 * self-attention block, ours alternating self-attention and cross-attention to theirs, pre-LayerNorm, exact GELU --
 * loaded from tools/export_sideboard_net.py's export.
 *
 * <p>*** THE CARD PROJECTION IS READ, NOT COMPUTED. *** It depends on the card alone, so the export carries it for every
 * catalog card (<export>.cards): any card in any 75 is read through its features, never a fallback.
 *
 * <p>*** A SELF-ATTENTION BLOCK'S KEYS USE THE QUERY'S LAYERNORM. *** The Python block normalises the key/value input
 * with its own LayerNorm only when it is a different set (cross-attention); attending to itself it reuses the
 * normalised queries. Porting the "obvious" form (ln_kv on every block) gives different numbers from an identical
 * checkpoint.
 *
 * <p>*** PARITY IS CHECKED AT LOAD, AND A MISMATCH REFUSES TO LOAD. *** The export's fixtures are real end-of-game rows
 * through the PyTorch forward; every one is recomputed here.
 */
final class SideboardNet {
    private final int d;
    private final int heads;
    private final int ourBlocks;
    private final Map<String, float[]> w = new HashMap<>();
    private final Map<String, int[]> shape = new HashMap<>();
    private final Map<String, float[]> cardProj = new HashMap<>();
    final String path;
    /** The format's average deck (the main-deck prior's opponent), after their self-attention block; null without one. */
    private float[][] field;
    private double[] fieldBias;
    /** The field as an opponent object (tokens, bias, and its projected keys and values per cross block). */
    private Object[] fieldOpp;

    private static final Map<String, SideboardNet> LOADED = new java.util.concurrent.ConcurrentHashMap<>();

    static SideboardNet load(Path p) throws IOException {
        final String key = p.toAbsolutePath().toString();
        final SideboardNet have = LOADED.get(key);
        if (have != null) {
            return have;
        }
        final SideboardNet n = new SideboardNet(p);
        LOADED.put(key, n);
        return n;
    }

    private SideboardNet(Path p) throws IOException {
        path = p.toAbsolutePath().toString();
        final ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(p)).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] magic = new byte[6];
        b.get(magic);
        if (!"SBNET1".equals(new String(magic, StandardCharsets.US_ASCII))) {
            throw new IllegalStateException(p + " is not a tools/export_sideboard_net.py export");
        }
        b.getInt();                                           // feat_dim: the card projection is read precomputed
        d = b.getInt();
        heads = b.getInt();
        ourBlocks = b.getInt();
        final int nt = b.getInt();
        for (int t = 0; t < nt; t++) {
            final byte[] nb = new byte[b.getInt()];
            b.get(nb);
            final int nd = b.getInt();
            final int[] dims = new int[nd];
            int size = 1;
            for (int i = 0; i < nd; i++) {
                dims[i] = b.getInt();
                size *= dims[i];
            }
            final float[] v = new float[size];
            b.asFloatBuffer().get(v);
            b.position(b.position() + 4 * size);
            final String name = new String(nb, StandardCharsets.UTF_8);
            w.put(name, v);
            shape.put(name, dims);
        }
        final ByteBuffer c = ByteBuffer.wrap(Files.readAllBytes(Path.of(path + ".cards"))).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] cm = new byte[8];
        c.get(cm);
        if (!"SBCARDS1".equals(new String(cm, StandardCharsets.US_ASCII))) {
            throw new IllegalStateException(path + ".cards is not a sideboarder card table");
        }
        final int nc = c.getInt();
        final int cd = c.getInt();
        if (cd != d) {
            throw new IllegalStateException(path + ".cards: card vectors are " + cd + " wide, the net's are " + d);
        }
        for (int i = 0; i < nc; i++) {
            final byte[] nb = new byte[c.getInt()];
            c.get(nb);
            final float[] v = new float[d];
            c.asFloatBuffer().get(v);
            c.position(c.position() + 4 * d);
            cardProj.put(new String(nb, StandardCharsets.UTF_8), v);
        }
        final Path fieldFile = Path.of(path + ".field.tsv");
        if (Files.exists(fieldFile)) {
            final List<String> fn = new ArrayList<>();
            final List<Float> fw = new ArrayList<>();
            for (String line : Files.readAllLines(fieldFile, StandardCharsets.UTF_8)) {
                final int tab = line.lastIndexOf('\t');
                if (tab > 0) {
                    fn.add(line.substring(0, tab));
                    fw.add(Float.parseFloat(line.substring(tab + 1)));
                }
            }
            final float[] fwa = new float[fw.size()];
            for (int k = 0; k < fwa.length; k++) {
                fwa[k] = fw.get(k);
            }
            final Object[] ft = theirTokens(fn, fwa, new float[fwa.length]);
            field = (float[][]) ft[0];
            fieldBias = (double[]) ft[1];
            fieldOpp = ft;
        }
        final double worst = parity(Path.of(path + ".fixtures"));
        if (worst > 1e-4) {
            throw new IllegalStateException(String.format("SideboardNet %s FAILS PARITY: max |java - python| %.3g "
                    + "(tolerance 1e-4) -- refusing to load", path, worst));
        }
        System.out.printf("SIDEBOARD NET %s: d %d, %d heads, %d blocks, %,d cards, parity max |diff| %.2g%n",
                p.getFileName(), d, heads, ourBlocks, cardProj.size(), worst);
    }

    boolean knows(String card) {
        return cardProj.containsKey(card);
    }

    /**
     * Value per copy (win probability) of each of our non-land cards, in the order given. {@code ourMain/ourSide}:
     * copies in our main deck and sideboard; {@code their*}: the opponent's estimated cards, expected copies, revealed in
     * the match (1/0). Unknown card names are left out of their side and refused on ours.
     */
    double[] values(List<String> ours, int[] ourMain, int[] ourSide, List<String> theirs, float[] theirW,
                    float[] theirRev, boolean onPlay, int game) {
        return values(ours, ourMain, ourSide, theirs, theirW, theirRev, onPlay, game, null, null);
    }

    /**
     * The value of each card's NEXT copy given the deck placed so far: {@code placed} copies of each card already in the
     * presented deck and {@code avail} copies still available (null = nothing placed yet, the warm start's input). An
     * export without placed_in (a net trained before the board was a policy) reads them as zero, as its training did.
     */
    double[] values(List<String> ours, int[] ourMain, int[] ourSide, List<String> theirs, float[] theirW,
                    float[] theirRev, boolean onPlay, int game, int[] placed, int[] avail) {
        final int l = ours.size();
        final float[][] cnt = new float[l][];
        for (int i = 0; i < l; i++) {
            cnt[i] = new float[]{ourMain[i] / 4f, ourSide[i] / 4f, ourMain[i] > 0 ? 1f : 0f, ourMain[i] == 0 ? 1f : 0f};
        }
        return values(ours, ourMain, ourSide, opponent(theirs, theirW, theirRev), onPlay, game, placed, avail);
    }

    /**
     * The opponent's tokens after their self-attention block, for {@link #values} to reuse: they depend on the estimate
     * alone, which is fixed for the whole board, so a board's every step reads them once (identical numbers).
     */
    Object[] opponent(List<String> theirs, float[] theirW, float[] theirRev) {
        return theirTokens(theirs, theirW, theirRev);
    }

    double[] values(List<String> ours, int[] ourMain, int[] ourSide, Object[] opp, boolean onPlay, int game,
                    int[] placed, int[] avail) {
        final int l = ours.size();
        final float[][] cnt = new float[l][];
        for (int i = 0; i < l; i++) {
            cnt[i] = new float[]{ourMain[i] / 4f, ourSide[i] / 4f, ourMain[i] > 0 ? 1f : 0f, ourMain[i] == 0 ? 1f : 0f};
        }
        return head("out", encode(ours, cnt, opp, onPlay, game, placed, avail));
    }

    /** True when the export carries the main-deck prior (the policy head and the field it was trained against). */
    boolean hasPolicy() {
        return w.containsKey("pol.1.weight") && field != null;
    }

    /**
     * The main-deck prior's logit for each card being the NEXT copy placed: our 75 shown as a POOL ({@code pool} copies
     * of each, never which are main), against the format's average deck, in game-1 context -- as it was trained
     * (tools/train_sideboarder.py imitation). Not masked: the caller masks copies no longer available.
     */
    double[] policy(List<String> ours, int[] pool, boolean onPlay, int[] placed, int[] avail) {
        final int l = ours.size();
        final float[][] cnt = new float[l][];
        for (int i = 0; i < l; i++) {
            cnt[i] = new float[]{0f, pool[i] / 4f, 0f, 0f};
        }
        return head("pol", encode(ours, cnt, fieldOpp, onPlay, 1, placed, avail));
    }

    private double[] head(String pre, float[][] x) {
        final double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = linear(pre + ".1", layerNorm(pre + ".0", x[i]))[0];
        }
        return out;
    }

    /** Their tokens after their self-attention block, and the attention bias of each (log expected copies). */
    private Object[] theirTokens(List<String> theirs, float[] theirW, float[] theirRev) {
        final List<float[]> th = new ArrayList<>();
        final List<Float> tw = new ArrayList<>();
        for (int k = 0; k < theirs.size(); k++) {
            final float[] cp = cardProj.get(theirs.get(k));
            if (cp == null || theirW[k] <= 0) {
                continue;
            }
            final float[] in = linear("theirs_in", new float[]{theirW[k] / 4f, theirRev[k]});
            final float[] t = new float[d];
            for (int j = 0; j < d; j++) {
                t[j] = cp[j] + in[j];
            }
            th.add(t);
            tw.add(theirW[k]);
        }
        final float[][] t = th.toArray(new float[0][]);
        final double[] tb = new double[t.length];
        for (int k = 0; k < t.length; k++) {
            tb[k] = Math.log(Math.max(tw.get(k), 1e-6f));
        }
        // *** AN OPPONENT OBJECT CARRIES ITS OWN PROJECTED KEYS AND VALUES. *** Every cross-attention block projects their
        // tokens the same way at every step of every decode of a board (and of every board, for the field), so the
        // projections are made once per block and kept here; thread-safe, the field's object is shared by every game.
        return new Object[]{block("theirs_self", t, t, tb, true, null), tb,
                new java.util.concurrent.ConcurrentHashMap<String, float[][][]>()};
    }

    @SuppressWarnings("unchecked")
    private float[][] encode(List<String> ours, float[][] cnt, Object[] opp, boolean onPlay, int game, int[] placed,
                             int[] avail) {
        final int l = ours.size();
        final boolean usePlaced = placed != null && w.containsKey("placed_in.weight");
        final float[][] o = new float[l][];
        final float[] ctx = linear("ctx_in", new float[]{onPlay ? 1f : 0f, game - 2f});
        for (int i = 0; i < l; i++) {
            final float[] cp = cardProj.get(ours.get(i));
            if (cp == null) {
                throw new IllegalArgumentException("sideboarder: unknown card " + ours.get(i));
            }
            final float[] in = linear("ours_in", cnt[i]);
            final float[] pl = usePlaced ? linear("placed_in", new float[]{placed[i] / 4f, avail[i] / 4f}) : null;
            o[i] = new float[d];
            for (int j = 0; j < d; j++) {
                o[i][j] = cp[j] + in[j] + ctx[j] + (pl == null ? 0f : pl[j]);
            }
        }
        final float[][] t = (float[][]) opp[0];
        final double[] tb = (double[]) opp[1];
        final Map<String, float[][][]> kvCache = (Map<String, float[][][]>) opp[2];
        final double[] ob = new double[l];
        float[][] x = o;
        for (int bk = 0; bk < ourBlocks; bk++) {
            x = block("ours_self." + bk, x, x, ob, true, null);
            x = block("ours_cross." + bk, x, t, tb, false, kvCache);
        }
        return x;
    }

    /**
     * One pre-LN block: x attends to kv under the additive key bias, then the feed-forward; both residual. The dense
     * layers run batched over all tokens (Linalg.matmat, SIMD); a cross block's keys and values come from
     * {@code kvCache} when the opponent object has them.
     */
    private float[][] block(String pre, float[][] x, float[][] kv, double[] bias, boolean self,
                            Map<String, float[][][]> kvCache) {
        final int l = x.length;
        final int k = kv.length;
        final float[][] q = new float[l][];
        for (int i = 0; i < l; i++) {
            q[i] = layerNorm(pre + ".ln_q", x[i]);
        }
        final float[][] qq = proj(pre, 0, q);
        final float[][] kk;
        final float[][] vv;
        final float[][][] hit = self || kvCache == null ? null : kvCache.get(pre);
        if (hit != null) {
            kk = hit[0];
            vv = hit[1];
        } else {
            final float[][] kin;
            if (self) {
                kin = q;
            } else {
                kin = new float[k][];
                for (int j = 0; j < k; j++) {
                    kin[j] = layerNorm(pre + ".ln_kv", kv[j]);
                }
            }
            kk = proj(pre, 1, kin);
            vv = proj(pre, 2, kin);
            if (!self && kvCache != null) {
                kvCache.putIfAbsent(pre, new float[][][]{kk, vv});
            }
        }
        final int dh = d / heads;
        final double scale = 1.0 / Math.sqrt(dh);
        final float[][] ctx = new float[l][d];
        final double[] s = new double[k];
        for (int i = 0; i < l; i++) {
            for (int h = 0; h < heads; h++) {
                double mx = Double.NEGATIVE_INFINITY;
                for (int j = 0; j < k; j++) {
                    double acc = 0;
                    for (int e = 0; e < dh; e++) {
                        acc += (double) qq[i][h * dh + e] * kk[j][h * dh + e];
                    }
                    s[j] = acc * scale + bias[j];
                    mx = Math.max(mx, s[j]);
                }
                double z = 0;
                for (int j = 0; j < k; j++) {
                    s[j] = Math.exp(s[j] - mx);
                    z += s[j];
                }
                for (int e = 0; e < dh; e++) {
                    double acc = 0;
                    for (int j = 0; j < k; j++) {
                        acc += s[j] * vv[j][h * dh + e];
                    }
                    ctx[i][h * dh + e] = (float) (acc / z);
                }
            }
        }
        final float[][] a = linearAll(pre + ".attn.out_proj", ctx);
        final float[][] y = new float[l][d];
        final float[][] ny = new float[l][];
        for (int i = 0; i < l; i++) {
            for (int e = 0; e < d; e++) {
                y[i][e] = x[i][e] + a[i][e];
            }
            ny[i] = layerNorm(pre + ".ln_ff", y[i]);
        }
        final float[][] h1 = linearAll(pre + ".ff.0", ny);
        for (float[] hrow : h1) {
            for (int e = 0; e < hrow.length; e++) {
                hrow[e] = (float) Linalg.geluExact(hrow[e]);
            }
        }
        final float[][] f = linearAll(pre + ".ff.2", h1);
        for (int i = 0; i < l; i++) {
            for (int e = 0; e < d; e++) {
                y[i][e] += f[i][e];
            }
        }
        return y;
    }

    /** Rows [part * d, (part + 1) * d) of a block's packed (3d x d) in_proj, applied to every token, batched. */
    private float[][] proj(String pre, int part, float[][] xs) {
        final String key = pre + ".attn.in_proj." + part;
        float[][] wb = SPLIT.get(key);
        if (wb == null) {
            final float[] wi = w.get(pre + ".attn.in_proj_weight");
            final float[] bi = w.get(pre + ".attn.in_proj_bias");
            wb = new float[][]{java.util.Arrays.copyOfRange(wi, part * d * d, (part + 1) * d * d),
                    java.util.Arrays.copyOfRange(bi, part * d, (part + 1) * d)};
            SPLIT.putIfAbsent(key, wb);
        }
        return matmatAll(wb[0], wb[1], d, d, xs);
    }

    private final Map<String, float[][]> SPLIT = new java.util.concurrent.ConcurrentHashMap<>();

    /** A Linear applied to every token, batched (Linalg.matmat). */
    private float[][] linearAll(String name, float[][] xs) {
        final int[] sh = shape.get(name + ".weight");
        return matmatAll(w.get(name + ".weight"), w.get(name + ".bias"), sh[0], sh[1], xs);
    }

    private static float[][] matmatAll(float[] wt, float[] bias, int rows, int cols, float[][] xs) {
        final int n = xs.length;
        final float[][] out = new float[n][rows];
        if (n == 0) {
            return out;
        }
        final float[] flat = new float[n * cols];
        for (int i = 0; i < n; i++) {
            System.arraycopy(xs[i], 0, flat, i * cols, cols);
        }
        final float[] o = new float[n * rows];
        Linalg.matmat(wt, rows, cols, flat, n, bias, o);
        for (int i = 0; i < n; i++) {
            System.arraycopy(o, i * rows, out[i], 0, rows);
        }
        return out;
    }

    /** rows [row0, row0 + d) of a packed (3d x d) projection, with their bias. */
    private float[] affine(float[] wt, float[] bias, int row0, float[] in) {
        final float[] out = new float[d];
        for (int r = 0; r < d; r++) {
            double acc = bias[row0 + r];
            final int base = (row0 + r) * d;
            for (int c = 0; c < d; c++) {
                acc += (double) wt[base + c] * in[c];
            }
            out[r] = (float) acc;
        }
        return out;
    }

    private float[] linear(String name, float[] in) {
        final float[] wt = w.get(name + ".weight");
        final float[] bias = w.get(name + ".bias");
        final int[] sh = shape.get(name + ".weight");
        final int rows = sh[0];
        final int cols = sh[1];
        final float[] out = new float[rows];
        for (int r = 0; r < rows; r++) {
            double acc = bias[r];
            for (int c = 0; c < cols; c++) {
                acc += (double) wt[r * cols + c] * in[c];
            }
            out[r] = (float) acc;
        }
        return out;
    }

    private float[] layerNorm(String name, float[] x) {
        final float[] g = w.get(name + ".weight");
        final float[] bb = w.get(name + ".bias");
        double mean = 0;
        for (float v : x) {
            mean += v;
        }
        mean /= x.length;
        double var = 0;
        for (float v : x) {
            var += (v - mean) * (v - mean);
        }
        var /= x.length;
        final double inv = 1.0 / Math.sqrt(var + 1e-5);
        final float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = (float) ((x[i] - mean) * inv * g[i] + bb[i]);
        }
        return out;
    }

    private double parity(Path fx) throws IOException {
        double worst = 0;
        int n = 0;
        for (String line : Files.readAllLines(fx, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            final String[] f = line.split("\t");
            final List<String> ours = new ArrayList<>();
            final String[] ou = f[0].split("\\|");
            final int[] mn = new int[ou.length];
            final int[] sd = new int[ou.length];
            for (int i = 0; i < ou.length; i++) {
                final int a = ou[i].lastIndexOf(':');
                final int b2 = ou[i].lastIndexOf(':', a - 1);
                ours.add(ou[i].substring(0, b2));
                mn[i] = Integer.parseInt(ou[i].substring(b2 + 1, a));
                sd[i] = Integer.parseInt(ou[i].substring(a + 1));
            }
            final String[] tu = f[1].split("\\|");
            final List<String> th = new ArrayList<>();
            final float[] tw = new float[tu.length];
            final float[] tr = new float[tu.length];
            for (int i = 0; i < tu.length; i++) {
                final int a = tu[i].lastIndexOf(':');
                final int b2 = tu[i].lastIndexOf(':', a - 1);
                th.add(tu[i].substring(0, b2));
                tw[i] = Float.parseFloat(tu[i].substring(b2 + 1, a));
                tr[i] = Float.parseFloat(tu[i].substring(a + 1));
            }
            // optional sixth field: placed:available per our card (the board policy's step input)
            int[] pl = null;
            int[] av = null;
            if (f.length > 5 && !f[5].isEmpty()) {
                final String[] pu = f[5].split("\\|");
                pl = new int[pu.length];
                av = new int[pu.length];
                for (int i = 0; i < pu.length; i++) {
                    final int a = pu[i].indexOf(':');
                    pl[i] = Integer.parseInt(pu[i].substring(0, a));
                    av[i] = Integer.parseInt(pu[i].substring(a + 1));
                }
            }
            final double[] got = values(ours, mn, sd, th, tw, tr, "1".equals(f[2]), Integer.parseInt(f[3]), pl, av);
            if (f.length > 6 && !f[6].isEmpty() && hasPolicy()) {
                final int[] pool = new int[mn.length];
                for (int i = 0; i < pool.length; i++) {
                    pool[i] = Math.min(mn[i] + sd[i], 4);
                }
                final double[] gp = policy(ours, pool, "1".equals(f[2]), pl, av);
                final String[] wp = f[6].split("\\|");
                for (int i = 0; i < wp.length; i++) {
                    worst = Math.max(worst, Math.abs(gp[i] - Double.parseDouble(wp[i])));
                }
            }
            final String[] want = f[4].split("\\|");
            for (int i = 0; i < want.length; i++) {
                worst = Math.max(worst, Math.abs(got[i] - Double.parseDouble(want[i])));
            }
            n++;
        }
        if (n == 0) {
            throw new IllegalStateException(fx + ": no parity fixtures -- refusing to load");
        }
        return worst;
    }

    /** Standalone parity check: {@code java -cp ... forge.azbridge.SideboardNet <export>}. No game, no Forge. */
    public static void main(String[] args) throws Exception {
        load(Path.of(args[0]));
    }
}
