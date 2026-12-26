package forge.azbridge;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** THE MULLIGAN-V2 HEAD, IN JAVA. *** A port of mtg_az/mulligan_v2.py's forward pass plus
 * mtg_az/mulligan_policy.py's London rule, loaded from tools/export_mulligan_v2.py's text export.
 *
 * <pre>
 *   keep(h, k) = f(hand, n_to_bottom = k, num_mulligans = k)          (pre-bottom: the seven seen)
 *   V(k)       = E_fresh7[ max(keep(h, k+1), V(k+1)) ],  V(4) = E_fresh7[ keep(h, 4) ]
 *   keep iff keep(h, k) >= V(k)
 * </pre>
 * V is cached per (deck multiset, on play) from {@link #SAMPLES} fresh sevens; the bottoming is the
 * argmax of f(subset, 0, k) over the C(7, k) subsets ({@link #chooseBottom}). The per-card MLP is
 * precomputed in the export, so this class is attention pooling, three small linears and the head.
 *
 * <p>*** FORGE BOTTOMS BEFORE IT ASKS, SO THE BOTTOMING IS CHOSEN AT THE TUCK. *** Forge 2.0.14's
 * LondonMulligan.mulliganDraw() draws the new seven and calls tuckCardsViaMulligan straight away; the
 * next mulliganKeepHand then sees the 7-k post-bottom hand (read off the bytecode, and what the net's
 * own logged openers show). The first version chose the bottoming inside decide() "on a keep with
 * k > 0" and parked it for the tuck -- but that keep is asked AFTER the tuck, so the parked choice was
 * never used: every bottom was the policy's, and a parked entry could outlive its game
 * (keyed by player id) into the next one's first tuck. Now ExternalController.tuckCardsViaMulligan
 * asks {@link #chooseBottom} directly.
 *
 * <p>*** PARITY IS CHECKED AT LOAD, AND A MISMATCH REFUSES TO LOAD. *** The export carries real
 * held-out hands scored through MulliganPolicy.score; every one is recomputed here. Two hand-written
 * implementations of one function is the configuration this project has paid for before.
 *
 * <p>Evidence it is worth running comes from tools/gate_mulligan_forge.py on held-out Forge games:
 * hands this rule would mulligan but Forge's pure land-count rule keeps win LESS than the same deck's
 * mulligans on the same seat. is_bo3 = 1: Forge shuffles hypergeometrically.
 */
final class MulliganHead {

    /** cmd "mullheadseat": -1 off, 0/1 that net seat, 2 both. */
    static volatile int SEAT = -1;
    static volatile MulliganHead ACTIVE;
    static final int SAMPLES = 1000;
    /**
     * -Daz.mullmargin=D (win probability; the default is the pilot's, Pilot.SETTINGS): mulligan only when P(win | keep) is MORE than D below the
     * threshold. The head's resolution between neighbouring hands is coarse, so on near-ties a mulligan is mostly noise
     * overriding a keep the hand's owner (Forge's rule underneath) already made; D keeps those keeps and still catches
     * hands clearly below. In probability, not logits, so D means the same thing at every win rate.
     */
    static final double MARGIN = Double.parseDouble(Pilot.setting("mullmargin"));

    /** Is keeping (logit {@code keep}) worse than the threshold (logit {@code threshold}) by more than MARGIN? */
    static boolean worseByMargin(double keep, double threshold) {
        if (MARGIN <= 0) {
            return keep < threshold;
        }
        return 1.0 / (1.0 + Math.exp(-keep)) < 1.0 / (1.0 + Math.exp(-threshold)) - MARGIN;
    }

    static final AtomicLong DECISIONS = new AtomicLong();
    static final AtomicLong MULLS = new AtomicLong();
    static final AtomicLong BOTTOMS = new AtomicLong();
    static final AtomicLong TABLES = new AtomicLong();

    /**
     * *** A SEAT THE HEAD SERVES IS DECIDED BY THE HEAD OR THE RUN STOPS. *** There is no other decider to fall back
     * to: a hand card the head has no vector for, a wrong bottoming count or an exception inside it stops this JVM with
     * the reason, so the collection, eval or loop step that launched it fails. A head that once returned "no decision"
     * instead handed the hand to the policy's mulligan and Forge's bottoming with nothing but a counter to show it: a
     * pilot directory without the head's all-cards sidecar ran every FDN mulligan of a draft eval that way.
     */
    static void fatal(String what, Throwable cause) {
        final String msg = "MULLIGAN HEAD CANNOT DECIDE, STOPPING THE JVM (no other decider): " + what;
        System.out.println(msg);
        System.err.println(msg);
        if (cause != null) {
            cause.printStackTrace();
        }
        System.out.flush();
        System.err.flush();
        System.exit(3);
    }

    static void resetCounters() {
        DECISIONS.set(0);
        MULLS.set(0);
        BOTTOMS.set(0);
        TABLES.set(0);
    }

    static String readout() {
        final long d = DECISIONS.get();
        return String.format("MULLIGAN HEAD: %d decisions, %d mulligans (%.1f%%), %d bottomings, %d V tables computed "
                        + "(%d read from the V-table file at load), margin %.3f, land rule %s", d,
                MULLS.get(), 100.0 * MULLS.get() / Math.max(1, d), BOTTOMS.get(), TABLES.get(), TABLES_FROM_DISK.get(),
                MARGIN, ExternalController.LAND_RULE ? "on" : "off");
    }

    static boolean wants(int seat) {
        final int s = SEAT;
        return ACTIVE != null && (s == 2 || (s >= 0 && s == seat));
    }

    private static final Map<String, MulliganHead> LOADED = new ConcurrentHashMap<>();

    static MulliganHead load(Path p) throws Exception {
        final String key = p.toAbsolutePath().toString();
        final MulliganHead have = LOADED.get(key);
        if (have != null) {
            return have;
        }
        final MulliganHead h = new MulliganHead(p);
        LOADED.put(key, h);
        return h;
    }

    // ------------------------------------------------------------------ weights

    private final Map<String, float[]> cardVec = new HashMap<>();     // card_proj output, attn_dim
    private final Map<String, float[]> cardStruct = new HashMap<>();  // is_land, cmc, pips x5
    private final Map<String, float[]> vecs = new HashMap<>();
    private final Map<String, float[][]> mats = new HashMap<>();
    private final float skill;
    private final float isBo3;
    private final int maxDeck;
    private final int dim;
    final String ckpt;
    private final Map<String, double[]> vCache = new ConcurrentHashMap<>();
    /** The deck half of the forward pass per sorted deck (it depends on the deck alone). */
    private final Map<String, Deck> deckCache = new ConcurrentHashMap<>();

    /**
     * *** THE LAYERS ARE HELD FLAT AND RUN ON Linalg's SIMD KERNELS. *** A layer looked up by name per call and
     * multiplied in scalar loops was most of a V table's cost, and a V table is 1,000 hands at four levels.
     * {@link Dense} is one PyTorch (out, in) weight, row-major, with its bias.
     */
    private record Dense(float[] w, float[] b, int rows, int cols) {
        float[] apply(float[] in, boolean gelu) {
            final float[] out = new float[rows];
            Linalg.matvec(w, rows, cols, in, b, out);
            if (gelu) {
                for (int i = 0; i < rows; i++) {
                    out[i] = (float) Linalg.geluExact(out[i]);
                }
            }
            return out;
        }
    }

    private Dense deckProj;
    private Dense handQuery;
    private Dense head0;
    private Dense head2;
    private Dense head4;
    private float[] fmt;
    private float[] deckQuery;
    /** head0's two level columns (n_to_bottom, num_mulligans), the only inputs that vary across a hand's levels. */
    private float[] head0Bottom;
    private float[] head0Mulls;

    /**
     * The export's path + ".vcache.tsv": every V table computed is appended here, flushed per line, and read back at load, so a deck's table is built once, not once per JVM. A row is
     * used only under the same export (its SHA-256), the same sample count and the same arithmetic version
     * ({@link #VCACHE_ARITH}): the table is a deterministic function of those and the deck (the sample seed is the
     * deck key's), so a row read back is the table this run would compute. Doubles are written in their shortest
     * round-trip form, so a row reads back to the same bits.
     */
    private static final String VCACHE_ARITH = "simd1";
    private final Path vCacheFile;
    private final String digest;
    static final AtomicLong TABLES_FROM_DISK = new AtomicLong();
    /**
     * EMPIRICAL V(0) per (sorted deck, on play), in logits: the win rate of games where that seat
     * mulliganed (export `vtarget`). The head's own mulligan side runs consistently too high across
     * (deck, seat) groups while its keep side is close, so V(k) is shifted to land V(0) here.
     */
    private final Map<String, Double> vTarget = new HashMap<>();
    /**
     * FORMAT-LEVEL calibration, per on_play (export `vshift`, tools/gate_mulligan_forge.py --fit-shift): a logit
     * shift of V(k) for every deck WITHOUT its own vtarget. A Limited format has thousands of decks with few games
     * each, too few for a per-deck target, but the head's error on its mulligan side generalises across decks
     * (same sign in every group), so one shift fitted on pooled post-mulligan win rates carries it.
     */
    private final double[] vShift = {Double.NaN, Double.NaN};

    private MulliganHead(Path p) throws Exception {
        final Map<String, String> meta = new HashMap<>();
        final List<String[]> tests = new ArrayList<>();
        for (String line : Files.readAllLines(p, StandardCharsets.UTF_8)) {
            if (line.isEmpty()) {
                continue;
            }
            final String[] a = line.split("\t");
            switch (a[0]) {
                case "MULLV2" -> {
                }
                case "meta" -> meta.put(a[1], a[2]);
                case "card" -> {
                    final float[] s = new float[7];
                    for (int i = 0; i < 7; i++) {
                        s[i] = Float.parseFloat(a[2 + i]);
                    }
                    final float[] v = new float[a.length - 9];
                    for (int i = 0; i < v.length; i++) {
                        v[i] = Float.parseFloat(a[9 + i]);
                    }
                    cardStruct.put(a[1], s);
                    cardVec.put(a[1], v);
                }
                case "vec" -> {
                    final int n = Integer.parseInt(a[2]);
                    final float[] v = new float[n];
                    for (int i = 0; i < n; i++) {
                        v[i] = Float.parseFloat(a[3 + i]);
                    }
                    vecs.put(a[1], v);
                }
                case "mat" -> {
                    final int r = Integer.parseInt(a[2]);
                    final int c = Integer.parseInt(a[3]);
                    final float[][] m = new float[r][c];
                    for (int i = 0; i < r; i++) {
                        for (int j = 0; j < c; j++) {
                            m[i][j] = Float.parseFloat(a[4 + i * c + j]);
                        }
                    }
                    mats.put(a[1], m);
                }
                case "test" -> tests.add(a);
                case "vtarget" -> vTarget.put(a[1] + "#" + "1".equals(a[2]), Double.parseDouble(a[3]));
                case "vshift" -> vShift[Integer.parseInt(a[1])] = Double.parseDouble(a[2]);
                default -> throw new IllegalArgumentException("unknown record " + a[0] + " in " + p);
            }
        }
        deckProj = dense("deck_proj");
        handQuery = dense("hand_query");
        head0 = dense("head0");
        head2 = dense("head2");
        head4 = dense("head4");
        fmt = vecs.get("fmt");
        deckQuery = vecs.get("deck_query");
        skill = Float.parseFloat(meta.get("skill"));
        isBo3 = Float.parseFloat(meta.get("is_bo3"));
        maxDeck = Integer.parseInt(meta.get("max_deck"));
        dim = Integer.parseInt(meta.get("attn_dim"));
        ckpt = meta.getOrDefault("ckpt", p.getFileName().toString());
        final int sc = dim + deckProj.rows() + fmt.length;          // head0's first scalar column
        head0Bottom = new float[head0.rows()];
        head0Mulls = new float[head0.rows()];
        for (int i = 0; i < head0.rows(); i++) {
            head0Bottom[i] = head0.w()[i * head0.cols() + sc + 2];
            head0Mulls[i] = head0.w()[i * head0.cols() + sc + 3];
        }
        // *** EVERY CARD, NOT ONLY THE POOLS'. *** The per-card MLP depends on the card alone, so the exporter's
        // <export>.allcards.bin carries every catalog card's vector; read beside the export, the text's own entries
        // winning. A name outside it was a fallback to Forge's rule -- the head never judged that deck at all.
        final Path side = Path.of(p.toAbsolutePath() + ".allcards.bin");
        byte[] sideBytes = new byte[0];
        if (Files.exists(side)) {
            sideBytes = Files.readAllBytes(side);
            final java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(sideBytes).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            final byte[] magic = new byte[10];
            bb.get(magic);
            if (!"MULLCARDS1".equals(new String(magic, StandardCharsets.US_ASCII))) {
                throw new IllegalStateException(side + " is not an export_mulligan_v2 --all-cards sidecar");
            }
            final int n = bb.getInt();
            final int d = bb.getInt();
            if (d != dim) {
                throw new IllegalStateException(side + ": card vectors are " + d + " wide, the head's are " + dim);
            }
            for (int i = 0; i < n; i++) {
                final byte[] nb = new byte[bb.getInt()];
                bb.get(nb);
                final String name = new String(nb, StandardCharsets.UTF_8);
                final float[] st = new float[7];
                bb.asFloatBuffer().get(st);
                bb.position(bb.position() + 28);
                final float[] v = new float[d];
                bb.asFloatBuffer().get(v);
                bb.position(bb.position() + 4 * d);
                cardStruct.putIfAbsent(name, st);
                cardVec.putIfAbsent(name, v);
            }
        }
        digest = sha256(concat(Files.readAllBytes(p), sideBytes));
        vCacheFile = Path.of(p.toAbsolutePath() + ".vcache.tsv");
        int fromDisk = 0;
        if (Files.exists(vCacheFile)) {
            for (String line : Files.readAllLines(vCacheFile, StandardCharsets.UTF_8)) {
                final String[] a = line.split("\t");
                if (a.length < 4 || !a[0].equals(digest) || !a[1].equals(VCACHE_ARITH)
                        || !a[2].equals(Integer.toString(SAMPLES))) {
                    continue;
                }
                final double[] v = new double[a.length - 4];
                for (int i = 0; i < v.length; i++) {
                    v[i] = Double.parseDouble(a[4 + i]);
                }
                vCache.put(a[3], v);
                fromDisk++;
            }
        }
        TABLES_FROM_DISK.addAndGet(fromDisk);
        // Parity against the export's fixtures, BEFORE anything can use this head.
        double worst = 0;
        for (String[] t : tests) {
            final int k = Integer.parseInt(t[1]);
            final int bottom = Integer.parseInt(t[2]);
            final boolean onPlay = !"0".equals(t[3]);
            final double want = Double.parseDouble(t[4]);
            final List<String> hand = List.of(t[5].split("\\|"));
            final List<String> deck = List.of(t[6].split("\\|"));
            final Deck dk = deck(deck);
            worst = Math.max(worst, Math.abs(score(hand, dk, bottom, k, onPlay) - want));
        }
        if (tests.isEmpty() || worst > 1e-3) {
            throw new IllegalStateException(String.format("MulliganHead %s FAILS PARITY: %d fixtures, max "
                    + "|java - python| = %.3g (tolerance 1e-3) -- refusing to load", p, tests.size(), worst));
        }
        System.out.printf("MULLIGAN HEAD %s: %d cards, parity %d fixtures max |diff| %.2g, %d empirical V(0) "
                        + "targets, %d V tables read from %s, %s%n", ckpt, cardVec.size(), tests.size(), worst,
                vTarget.size(), vCache.size(), vCacheFile,
                ExternalController.LAND_RULE ? "OWNS THE MULLIGAN except 0-1 / 6-7-land sevens (the land rule)"
                        : "OWNS EVERY MULLIGAN (land rule off)");
    }

    // ------------------------------------------------------------------ forward

    /** The deck-side half of the forward pass: depends only on the deck, so computed once per deck. */
    private record Deck(float[] vec, float[] query, List<String> cards) {
    }

    private Deck deck(List<String> deckNames) {
        final String key = String.join("|", deckNames);
        final Deck have = deckCache.get(key);
        if (have != null) {
            return have;
        }
        final Deck dk = deck0(deckNames);
        deckCache.put(key, dk);
        return dk;
    }

    private Deck deck0(List<String> deckNames) {
        final List<String> d = deckNames.size() > maxDeck ? deckNames.subList(0, maxDeck) : deckNames;
        final float[][] x = new float[d.size()][];
        int lands = 0;
        double cmc = 0;
        final double[] pips = new double[5];
        for (int i = 0; i < d.size(); i++) {
            final float[] v = cardVec.get(d.get(i));
            final float[] s = cardStruct.get(d.get(i));
            if (v == null || s == null) {
                throw new IllegalArgumentException("unknown card " + d.get(i));
            }
            x[i] = v;
            lands += s[0] > 0.5f ? 1 : 0;
            cmc += s[1];
            for (int c = 0; c < 5; c++) {
                pips[c] += s[2 + c];
            }
        }
        final float[] pooled = attnPool(x, deckQuery);
        final float[] in = new float[dim + 8 + fmt.length];
        System.arraycopy(pooled, 0, in, 0, dim);
        in[dim] = d.size() / 40f;
        in[dim + 1] = lands / 17f;
        in[dim + 2] = (float) (cmc / Math.max(1, d.size()));
        for (int c = 0; c < 5; c++) {
            in[dim + 3 + c] = (float) (pips[c] / 40.0);
        }
        System.arraycopy(fmt, 0, in, dim + 8, fmt.length);
        final float[] dv = deckProj.apply(in, true);
        final float[] qin = new float[dv.length + fmt.length];
        System.arraycopy(dv, 0, qin, 0, dv.length);
        System.arraycopy(fmt, 0, qin, dv.length, fmt.length);
        final float[] q = handQuery.apply(qin, false);
        return new Deck(dv, q, d);
    }

    /** keep(h) logit for one hand: MulliganPolicy.score, scalar for scalar. */
    private double score(List<String> hand, Deck dk, int bottom, int mulls, boolean onPlay) {
        final float[][] x = new float[hand.size()][];
        int lands = 0;
        for (int i = 0; i < hand.size(); i++) {
            x[i] = cardVec.get(hand.get(i));
            final float[] s = cardStruct.get(hand.get(i));
            if (x[i] == null || s == null) {
                throw new IllegalArgumentException("unknown card " + hand.get(i));
            }
            lands += s[0] > 0.5f ? 1 : 0;
        }
        final float[] hv = attnPool(x, dk.query);
        final float[] in = new float[dim + dk.vec.length + fmt.length + 7];
        int o = 0;
        System.arraycopy(hv, 0, in, o, dim);
        o += dim;
        System.arraycopy(dk.vec, 0, in, o, dk.vec.length);
        o += dk.vec.length;
        System.arraycopy(fmt, 0, in, o, fmt.length);
        o += fmt.length;
        in[o] = hand.size() / 7f;
        in[o + 1] = lands / 7f;
        in[o + 2] = bottom / 3f;
        in[o + 3] = mulls / 3f;
        in[o + 4] = onPlay ? 1f : 0f;
        in[o + 5] = skill;
        in[o + 6] = isBo3;
        final float[] h1 = head0.apply(in, true);
        final float[] h2 = head2.apply(h1, true);
        return head4.apply(h2, false)[0];
    }

    static final boolean VCHECK = AzFlags.on("mullvcheck");

    /**
     * score(hand, dk, m, m, onPlay) for m = 1..maxM (index m; index 0 unused) for every hand at once, sharing everything
     * that does not depend on m: the attention pool, and head0 over [hv, deck vec, fmt, the fixed scalars]. Per level
     * only head0's two level columns are added before the activation, then head2 and head4 -- each a batched matmat
     * over all the hands.
     */
    private double[][] scoreLevels(List<List<String>> hands, Deck dk, int maxM, boolean onPlay) {
        final int n = hands.size();
        final int in0 = head0.cols();
        final int h0 = head0.rows();
        final int h2 = head2.rows();
        final int sc = dim + dk.vec.length + fmt.length;
        final float[] x0 = new float[n * in0];
        for (int s = 0; s < n; s++) {
            final List<String> hand = hands.get(s);
            final float[][] x = new float[hand.size()][];
            int lands = 0;
            for (int i = 0; i < hand.size(); i++) {
                x[i] = cardVec.get(hand.get(i));
                final float[] st = cardStruct.get(hand.get(i));
                if (x[i] == null || st == null) {
                    throw new IllegalArgumentException("unknown card " + hand.get(i));
                }
                lands += st[0] > 0.5f ? 1 : 0;
            }
            final float[] hv = attnPool(x, dk.query);
            final int o = s * in0;
            System.arraycopy(hv, 0, x0, o, dim);
            System.arraycopy(dk.vec, 0, x0, o + dim, dk.vec.length);
            System.arraycopy(fmt, 0, x0, o + dim + dk.vec.length, fmt.length);
            x0[o + sc] = hand.size() / 7f;
            x0[o + sc + 1] = lands / 7f;
            // sc + 2, sc + 3 (n_to_bottom, num_mulligans) stay 0 here: added per level below
            x0[o + sc + 4] = onPlay ? 1f : 0f;
            x0[o + sc + 5] = skill;
            x0[o + sc + 6] = isBo3;
        }
        final float[] base = new float[n * h0];
        Linalg.matmat(head0.w(), h0, in0, x0, n, head0.b(), base);
        final double[][] out = new double[n][maxM + 1];
        final float[] a1 = new float[n * h0];
        final float[] a2 = new float[n * h2];
        final float[] a4 = new float[n];
        for (int m = 1; m <= maxM; m++) {
            final float bottom = m / 3f;
            final float mulls = m / 3f;
            for (int s = 0; s < n; s++) {
                for (int i = 0; i < h0; i++) {
                    a1[s * h0 + i] = (float) Linalg.geluExact(base[s * h0 + i] + head0Bottom[i] * bottom
                            + head0Mulls[i] * mulls);
                }
            }
            Linalg.matmat(head2.w(), h2, h0, a1, n, head2.b(), a2);
            for (int i = 0; i < a2.length; i++) {
                a2[i] = (float) Linalg.geluExact(a2[i]);
            }
            Linalg.matmat(head4.w(), 1, h2, a2, n, head4.b(), a4);
            for (int s = 0; s < n; s++) {
                out[s][m] = a4[s];
            }
        }
        return out;
    }

    private float[] attnPool(float[][] x, float[] q) {
        final double[] s = new double[x.length];
        double max = Double.NEGATIVE_INFINITY;
        final double scale = 1.0 / Math.sqrt(dim);
        for (int i = 0; i < x.length; i++) {
            double d = 0;
            for (int j = 0; j < dim; j++) {
                d += x[i][j] * q[j];
            }
            s[i] = d * scale;
            max = Math.max(max, s[i]);
        }
        double z = 0;
        for (int i = 0; i < x.length; i++) {
            s[i] = Math.exp(s[i] - max);
            z += s[i];
        }
        final float[] out = new float[dim];
        for (int i = 0; i < x.length; i++) {
            final double w = s[i] / z;
            for (int j = 0; j < dim; j++) {
                out[j] += (float) (w * x[i][j]);
            }
        }
        return out;
    }

    // ------------------------------------------------------------------ the London rule

    private double[] vTable(List<String> deckNames, boolean onPlay) {
        final List<String> sorted = new ArrayList<>(deckNames);
        java.util.Collections.sort(sorted);
        final String key = String.join("|", sorted) + "#" + onPlay;
        final double[] have = vCache.get(key);
        if (have != null) {
            return have;
        }
        final Deck dk = deck(sorted);
        final Random rng = new Random(key.hashCode() * 1_000_003L + 11);
        final List<List<String>> draws = new ArrayList<>(SAMPLES);
        for (int s = 0; s < SAMPLES; s++) {
            final List<String> pool = new ArrayList<>(sorted);
            final List<String> h = new ArrayList<>(7);
            for (int i = 0; i < 7 && !pool.isEmpty(); i++) {
                h.add(pool.remove(rng.nextInt(pool.size())));
            }
            draws.add(h);
        }
        final int maxM = 4;
        // *** ONE HAND, FOUR LEVELS: THE HAND-SIDE WORK IS SHARED. *** A sampled hand is scored at every
        // mulligan level m = 1..maxM, and those calls differ ONLY in the bottom/mulligan scalars. So the hand's
        // attention pool and the non-scalar part of head0 are computed once per hand (scoreLevels), and each
        // level adds only its 7 scalar columns. The table is the same quantity; only the float summation order
        // differs. -Daz.mullvcheck=1 builds it both ways and prints the largest difference.
        final double[][] lv = scoreLevels(draws, dk, maxM, onPlay);
        final double[] v = new double[maxM + 1];
        double acc = 0;
        for (double[] sl : lv) {
            acc += sl[maxM];
        }
        v[maxM] = acc / SAMPLES;
        for (int k = maxM - 1; k >= 0; k--) {
            acc = 0;
            for (double[] sl : lv) {
                acc += Math.max(sl[k + 1], v[k + 1]);
            }
            v[k] = acc / SAMPLES;
        }
        if (VCHECK) {
            double worst = 0;
            for (int s = 0; s < draws.size(); s++) {
                for (int m = 1; m <= maxM; m++) {
                    worst = Math.max(worst, Math.abs(lv[s][m] - score(draws.get(s), dk, m, m, onPlay)));
                }
            }
            System.out.printf("MULLIGAN V-TABLE CHECK: max |shared - per-call score| %.3e over %d hands%n",
                    worst, draws.size());
        }
        final Double target = vTarget.get(key);
        final double fmtShift = vShift[onPlay ? 1 : 0];
        if (target != null || !Double.isNaN(fmtShift)) {
            final double shift = target != null ? target - v[0] : fmtShift;
            for (int k = 0; k <= maxM; k++) {
                v[k] += shift;
            }
        }
        vCache.put(key, v);
        TABLES.incrementAndGet();
        appendVTable(key, v);
        return v;
    }

    private synchronized void appendVTable(String key, double[] v) {
        final StringBuilder sb = new StringBuilder().append(digest).append('\t').append(VCACHE_ARITH).append('\t')
                .append(SAMPLES).append('\t').append(key);
        for (double x : v) {
            sb.append('\t').append(x);
        }
        sb.append('\n');
        try {
            Files.writeString(vCacheFile, sb, StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE,
                    java.nio.file.StandardOpenOption.APPEND);
        } catch (java.io.IOException e) {
            throw new IllegalStateException("the V-table file: cannot append to " + vCacheFile, e);
        }
    }

    private static byte[] concat(byte[] a, byte[] b) {
        final byte[] out = java.util.Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static String sha256(byte[] b) {
        try {
            final byte[] h = java.security.MessageDigest.getInstance("SHA-256").digest(b);
            final StringBuilder sb = new StringBuilder();
            for (byte x : h) {
                sb.append(String.format("%02x", x));
            }
            return sb.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private Dense dense(String name) {
        final float[][] m = mats.get(name);
        final float[] b = vecs.get(name + "_b");
        if (m == null || b == null) {
            throw new IllegalStateException("mulligan export has no layer " + name);
        }
        final int rows = m.length;
        final int cols = m[0].length;
        final float[] w = new float[rows * cols];
        for (int i = 0; i < rows; i++) {
            System.arraycopy(m[i], 0, w, i * cols, cols);
        }
        return new Dense(w, b, rows, cols);
    }

    /**
     * What the head thinks of a hand, for showing a person (Hints): {P(win | keep this hand), P(win | mulligan)} after k
     * mulligans, the two sides decide() compares, as probabilities; null when a card is unknown to the head.
     */
    double[] hint(List<String> hand, List<String> deckNames, int k, boolean onPlay) {
        try {
            final double[] v = vTable(deckNames, onPlay);
            final List<String> sorted = new ArrayList<>(deckNames);
            java.util.Collections.sort(sorted);
            final double keepV = score(hand, deck(sorted), hand.size() == 7 ? k : 0, k, onPlay);
            final double mullV = v[Math.min(k, v.length - 1)];       // decide's threshold: mulliganing from here
            return new double[]{1.0 / (1.0 + Math.exp(-keepV)), 1.0 / (1.0 + Math.exp(-mullV))};
        } catch (RuntimeException e) {
            return null;
        }
    }

    /**
     * Keep (true) or mulligan (false) after k mulligans; anything it cannot decide stops the JVM ({@link #fatal}). At k >= 1
     * the hand is already the 7-k post-bottom hand ({@link #chooseBottom} chose it at the tuck).
     *
     * <p>*** THE HEAD OWNS THE MULLIGAN. *** The policy's own mulligan output gets no rollout signal (a mulligan
     * reshuffles, so mulligans are never deviated). An opening seven with 0-1 or 6-7 lands never reaches it (the land
     * rule in ExternalController.azMulliganKeepHand); every other hand the head decides BOTH ways. The head is
     * refreshed on the loop's own logged openers (tools/refresh_mulligan_head.py), so its V(k) is OUR pilot's. The
     * BOTTOMING is always the head's ({@link #chooseBottom}): it ranks cards within one hand, which needs no V(k)
     * calibration.
     */
    Boolean decide(int playerId, List<String> hand7, List<String> deckNames, int k, boolean onPlay) {
        try {
            if (k == 0) {
                for (String c : hand7) {
                    if (!cardStruct.containsKey(c)) {
                        fatal("hand card '" + c + "' has no vector in " + ckpt + " (" + cardStruct.size() + " cards; is its "
                                + ".allcards.bin sidecar beside it?)", null);
                    }
                }
            }
            if (k >= 4) {
                return Boolean.TRUE;
            }
            final double[] v = vTable(deckNames, onPlay);
            final List<String> sorted = new ArrayList<>(deckNames);
            java.util.Collections.sort(sorted);
            final Deck dk = deck(sorted);
            // This engine asks AFTER bottoming: at k >= 1 the hand is already 7-k cards (post-bottom,
            // n_to_bottom 0) -- measured in the net's own logged openers, not only Forge's rows.
            final int bottom = hand7.size() == 7 ? k : 0;
            final double keepV = score(hand7, dk, bottom, k, onPlay);
            final boolean keep = !worseByMargin(keepV, v[k]);
            DECISIONS.incrementAndGet();
            if (!keep) {
                MULLS.incrementAndGet();
            }
            return keep;
        } catch (RuntimeException e) {
            fatal("decide threw on " + hand7 + " after " + k + " mulligans", e);
            return null;                                     // unreachable: fatal exits
        }
    }

    /**
     * The London BOTTOMING, asked at the tuck (Forge tucks right after the redraw, before it asks keep):
     * the {@code k} of these seven names to put on the bottom; anything it cannot choose stops the JVM. The
     * kept 7-k are scored the way this engine next asks about them -- post-bottom, n_to_bottom 0, k
     * mulligans taken -- so the head bottoms toward the hand it would then value most.
     */
    List<String> chooseBottom(List<String> hand7, List<String> deckNames, int k, boolean onPlay) {
        try {
            for (String c : hand7) {
                if (!cardStruct.containsKey(c)) {
                    fatal("hand card '" + c + "' has no vector in " + ckpt + " (" + cardStruct.size() + " cards; is its "
                            + ".allcards.bin sidecar beside it?)", null);
                }
            }
            final List<String> sorted = new ArrayList<>(deckNames);
            java.util.Collections.sort(sorted);
            final List<String> out = bestBottom(hand7, deck(sorted), k, onPlay);
            if (out.size() != k) {
                fatal("the bottoming chose " + out.size() + " of " + hand7 + ", not " + k, null);
            }
            BOTTOMS.incrementAndGet();
            return out;
        } catch (RuntimeException e) {
            fatal("chooseBottom threw on " + hand7 + " bottoming " + k, e);
            return null;                                     // unreachable: fatal exits
        }
    }

    /** The k cards to BOTTOM: complement of argmax_subset f(subset, 0, k) over the C(7, 7-k) kept subsets. */
    private List<String> bestBottom(List<String> hand7, Deck dk, int k, boolean onPlay) {
        double best = Double.NEGATIVE_INFINITY;
        int[] bestDrop = null;
        for (int[] drop : HandSolver.subsets(hand7.size(), k)) {
            final List<String> kept = new ArrayList<>(hand7);
            for (int j = drop.length - 1; j >= 0; j--) {
                kept.remove(drop[j]);
            }
            final double s = score(kept, dk, 0, k, onPlay);
            if (s > best) {
                best = s;
                bestDrop = drop;
            }
        }
        final List<String> out = new ArrayList<>();
        if (bestDrop != null) {
            for (int j : bestDrop) {
                out.add(hand7.get(j));
            }
        }
        return out;
    }

    /** Standalone parity check: {@code java -cp ... forge.azbridge.MulliganHead <export>}. No game, no Forge. */
    public static void main(String[] args) throws Exception {
        final MulliganHead h = new MulliganHead(Path.of(args[0]));
        // One V table on a fixture deck, to time it and eyeball the recursion.
        final List<String> lines = Files.readAllLines(Path.of(args[0]), StandardCharsets.UTF_8);
        for (String line : lines) {
            if (line.startsWith("test\t")) {
                final String[] a = line.split("\t");
                final List<String> deck = List.of(a[6].split("\\|"));
                for (boolean onPlay : new boolean[]{true, false}) {
                    final long t0 = System.nanoTime();
                    final double[] v = h.vTable(deck, onPlay);
                    System.out.printf("V(k) %s = %s  (%.2f s, %d samples)%n", onPlay ? "play" : "draw",
                            java.util.Arrays.toString(v), (System.nanoTime() - t0) / 1e9, SAMPLES);
                }
                break;
            }
        }
    }

}
