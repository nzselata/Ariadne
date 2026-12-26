package forge.azbridge;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * *** THE OPPONENT'S UNSEEN POOL AND HAND, FROM THE ESTIMATOR NETS THE CONSTRUCTED NETS TRAINED ON. *** (-Daz.oppnet)
 *
 * <p>tools/opp_pool_estimator.py fits two nets on public information only -- the opponent's cards seen on their
 * battlefield, graveyard and exile, plus eleven public scalars -- one for their unseen pool (library plus hand), one
 * for their hand. Its backfill wrote their outputs into the corpus's library zones 1 and 2 (the estimate_hand view),
 * and the judge and clone trained on exactly that. This class computes the same outputs during play, from the same
 * encoded zones and scalars the corpus records, so a net reads in play the input it trained on.
 *
 * <p>*** THE INPUTS ARE THE ENCODER'S, NOT THE GAME'S. *** The seen counts come from the encoded zone grid (zones 2,
 * 5, 7: the slots the corpus stores, face-down cards already masked), and the scalars from the encoded vector through
 * the corpus's fp16. Reading the game directly would differ wherever the encoder masks, truncates or rounds.
 *
 * <p>The forward is fp32 on the CPU; the backfill ran on the GPU, so outputs agree to float rounding, not bits.
 *
 * <p>*** OPPNET2: THE KNOWN PART OF THEIR HAND IS AN INPUT. *** A net exported with the known-hand block (KnownHand: a
 * Thoughtseize, a card seen going back) reads [seen V][known V][scalars S]. The hand net then predicts only the
 * UNKNOWN part of their hand, and the hand zone is the known copies, exact, plus that estimate of the rest -- added
 * after the cutoff, as the backfill adds them. An OPPNET1 net reads [seen V][scalars S] and ignores the known cards.
 *
 * <p>*** OPPCNT1: A COUNTED ESTIMATOR, NO NET. *** pool.bin or hand.bin may instead hold opp_pool_estimator's counted
 * estimator: a posterior over the field's decklists from the revealed cards, and for the hand a counted per-card
 * retention by turn. It reads the OPPNET2 input layout but only its seen and known blocks (and the turn), and its memo
 * key holds only those (see {@link #keyInput}). The rest of the path -- count scaling, copy cap, cutoff, known copies
 * added -- is the nets'.
 *
 * <p>*** ONE FIELD PER FORMAT. *** A run that plays several formats gives each its own field:
 * {@code -Daz.oppnet=std_som_2010=<dir>;std_isd_2011=<dir>;...}, a format named by a piece of its decks' paths. A game
 * started from deck paths resolves its field from them ({@link #fieldFor}) and its game thread binds it
 * ({@link #bind}), so every estimate on that thread -- the game's own and its lookahead copies' -- reads that format's
 * lists. A plain {@code -Daz.oppnet=<dir>} is the one field every game reads.
 */
final class OppNetEstimate {
    private OppNetEstimate() {
    }

    /** Directory holding pool.bin and hand.bin (opp_pool_estimator export), or format=directory entries split by ';';
     *  empty = off. */
    static volatile String DIR = Pilot.oppNetSpec();
    static volatile boolean ON = !DIR.isEmpty();
    /** Format (a piece of its decks' paths) -> its field's directory, in the order given; one entry keyed "" for a plain
     *  directory. */
    private static volatile Map<String, String> SPEC = parseSpec(DIR);

    private static Map<String, String> parseSpec(String s) {
        final Map<String, String> m = new LinkedHashMap<>();
        if (s.isEmpty()) {
            return m;
        }
        if (!s.contains("=")) {
            m.put("", s);
            return m;
        }
        for (String e : s.split(";")) {
            if (e.isBlank()) {
                continue;
            }
            final int eq = e.indexOf('=');
            if (eq <= 0) {
                throw new IllegalStateException("-Daz.oppnet: entry '" + e + "' is not format=directory");
            }
            m.put(e.substring(0, eq).trim(), e.substring(eq + 1).trim());
        }
        return m;
    }

    /**
     * The estimator spec of the pilot about to play ({@code ""}: off): AppProfile calls this between games when an
     * app hosting two pilots switches. Each directory is its own field with its own nets and memos, so switching back
     * and forth never answers one pilot's game from another's nets. Called between games only: a game binds its field
     * at its start and keeps it.
     */
    static synchronized void select(String spec) {
        final String d = spec == null ? "" : spec;
        SPEC = parseSpec(d);
        DIR = d;
        ON = !d.isEmpty();
    }
    /** Their battlefield, graveyard, exile: the zone grid's opponent-public zones (opp_pool_estimator OPP_ZONES). */
    static final int[] OPP_ZONES = {2, 5, 7};
    static final int MAX_SEEN = 64;
    /** Expected copies below this are dropped, as the backfill drops them. */
    static final double CUTOFF = 0.001;
    /**
     * No card is expected in more copies than the rules allow. The net's softmax has no notion
     * of a copy limit, and off its training distribution (long games) it piles a whole library's mass onto one card;
     * a non-basic card's unseen copies are capped at 4 minus its seen copies (the hand zone: minus its known copies
     * too), and the excess spread over the uncapped cards in proportion -- the net's own distribution conditioned on
     * the limit. The Python twin is tools/opp_pool_estimator.cap_copies; the two must stay the same arithmetic.
     */
    static final int MAX_COPIES = 4;
    /** Cards a list may hold any number of: the basic lands (lower case, as the vocabulary is). */
    static final java.util.Set<String> UNLIMITED = java.util.Set.of("plains", "island", "swamp", "mountain", "forest",
            "wastes", "snow-covered plains", "snow-covered island", "snow-covered swamp", "snow-covered mountain",
            "snow-covered forest");

    static final class Model {
        final String name;
        int v, s, h;
        boolean known;
        String[] vocab;
        boolean[] unlimited;                            // per vocabulary card: any number of copies (basics)
        float[] div;
        int[] scalPos;
        /** First layer stored INPUT-major (w1t[j * h + i] = weight of input j into hidden i): see {@link #softmax}. */
        float[] w1t, b1, w2, b2, w3, b3;

        /** OPPCNT1: a counted estimator, no net (see {@link #counted}); the fields below are its, the net's unused. */
        boolean counted;
        int d;                                          // lists
        double[] em;                                    // eps x the lists' card marginal, per card
        double[] ltot, logLtot;                         // per list: |L_d| + eps, and its log
        int[] listStart, listIdx;                       // list-major sparse copies: list d's cards
        float[] listCnt;
        int[] cardStart, cardList;                      // card-major: the lists holding card c, and delta_dc for each
        double[] cardDelta;
        int tb;                                         // hand: turn bands (0 = the pool, no retention)
        float turnMult;
        int turnJ;                                      // the turn's position among the model's scalars
        float[] retention;                              // hand: (tb, v), band-major

        Model(String name) {
            this.name = name;
        }
    }

    /** One format's estimator: its pool and hand models, its vocabulary map and its own memos (a memo key holds no
     *  format, so two fields never share one). */
    static final class Field {
        final String dir;
        volatile Model pool, hand;
        /** Global card row -> vocabulary index, -1 for a card the vocabulary does not hold (tokens, face-down). */
        int[] rowToVocab;
        final Map<Key, Map<String, Double>> memo = OppEstimate.sharedMemo(20000);
        final Map<SparseKey, Map<String, Double>> sparse = OppEstimate.sharedMemo(20000);

        Field(String dir) {
            this.dir = dir;
        }
    }

    private static final Map<String, Field> FIELDS = new HashMap<>();
    private static final ThreadLocal<Field> BOUND = new ThreadLocal<>();

    private static synchronized Field field(String dir) {
        return FIELDS.computeIfAbsent(dir, Field::new);
    }

    /**
     * The field of a game between these decks: the one plain field, or the format whose name both paths contain.
     * *** BOTH DECKS MUST BE ONE FORMAT. *** A pair whose paths name different formats, none, or several is refused:
     * an estimate drawn from another format's lists would be read as this game's opponent.
     */
    static Field fieldFor(java.util.List<String> deckPaths) {
        if (SPEC.containsKey("")) {
            return field(SPEC.get(""));
        }
        String found = null;
        for (String path : deckPaths) {
            final String norm = path.replace('\\', '/');
            String hit = null;
            for (String fmt : SPEC.keySet()) {
                if (norm.contains(fmt)) {
                    if (hit != null) {
                        throw new IllegalStateException("-Daz.oppnet: deck " + path + " names formats " + hit + " and " + fmt);
                    }
                    hit = fmt;
                }
            }
            if (hit == null) {
                throw new IllegalStateException("-Daz.oppnet: deck " + path + " names none of the formats " + SPEC.keySet());
            }
            if (found != null && !found.equals(hit)) {
                throw new IllegalStateException("-Daz.oppnet: a game between formats " + found + " and " + hit
                        + " -- matches are played within one format");
            }
            found = hit;
        }
        return field(SPEC.get(found));
    }

    /** This thread's games read {@code f} (null: unbind). Set by the game thread at its start. */
    static void bind(Field f) {
        if (f == null) {
            BOUND.remove();
        } else {
            BOUND.set(f);
        }
    }

    /** The directory of the field this thread's game reads (the bound one, else the one plain field), or null. */
    static String boundDir() {
        final Field b = BOUND.get();
        return b != null ? b.dir : SPEC.containsKey("") ? SPEC.get("") : null;
    }

    /** The field this thread reads: the bound one, else the one plain field. Several fields and none bound is refused. */
    private static Field cur() {
        final Field b = BOUND.get();
        final Field f = b != null ? b : SPEC.containsKey("") ? field(SPEC.get("")) : null;
        if (f == null) {
            throw new IllegalStateException("-Daz.oppnet has a field per format and this thread has none bound: only a game "
                    + "started from deck paths knows its format");
        }
        init(f);
        return f;
    }
    static final java.util.concurrent.atomic.AtomicLong CALLS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong HITS = new java.util.concurrent.atomic.AtomicLong();
    /** States whose public unseen count differed from the oracle pool's (LOG_ON only), and how many were compared. */
    static final java.util.concurrent.atomic.AtomicLong COUNT_DIFF = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong COUNT_CMP = new java.util.concurrent.atomic.AtomicLong();

    /**
     * -Daz.trace=oppnetlog (<tracedir>/oppnetlog.tsv): every computed (not memoised) query as one line -- kind, count, the input's nonzero
     * entries, every expected copy -- for opp_pool_estimator java-parity, which recomputes them with the Python nets.
     * Flushed per line.
     */
    private static final String LOG = AzFlags.tracePath("oppnetlog");
    static final boolean LOG_ON = !LOG.isEmpty();
    private static java.io.PrintWriter logOut;

    private static synchronized void logLine(String line) {
        if (logOut == null) {
            try {
                logOut = new java.io.PrintWriter(Files.newBufferedWriter(Paths.get(LOG), StandardCharsets.UTF_8));
            } catch (IOException e) {
                throw new IllegalStateException("the oppnetlog trace: cannot open " + LOG, e);
            }
        }
        logOut.println(line);
        logOut.flush();
    }

    static void noteOracleCount(int pub, int oracle) {
        COUNT_CMP.incrementAndGet();
        if (Math.min(pub, ZoneEncode.MAX_LIB_CARDS) != Math.min(oracle, ZoneEncode.MAX_LIB_CARDS)) {
            COUNT_DIFF.incrementAndGet();
        }
    }

    private record Key(boolean hand, float[] x, int count) {
        @Override
        public boolean equals(Object o) {
            return o instanceof Key k && hand == k.hand && count == k.count && Arrays.equals(x, k.x);
        }

        @Override
        public int hashCode() {
            return 31 * (31 * Boolean.hashCode(hand) + Arrays.hashCode(x)) + count;
        }
    }

    private static void init(Field f) {
        if (f.pool != null) {
            return;
        }
        synchronized (f) {
            if (f.pool != null) {
                return;
            }
            final Model p = load(Paths.get(f.dir, "pool.bin"), "pool");
            final Model hd = load(Paths.get(f.dir, "hand.bin"), "hand");
            if (!Arrays.equals(p.vocab, hd.vocab)) {
                throw new IllegalStateException("-Daz.oppnet: pool.bin and hand.bin have different vocabularies");
            }
            if (p.known != hd.known) {
                throw new IllegalStateException("-Daz.oppnet: pool.bin and hand.bin disagree on the known-hand input");
            }
            final Map<Integer, Integer> m = new HashMap<>();
            int maxRow = 0;
            for (int v = 0; v < p.v; v++) {
                final int row = ZoneEncode.indexOf(p.vocab[v]);
                if (row == ZoneEncode.padIdx() || row < 0) {
                    throw new IllegalStateException("-Daz.oppnet: vocabulary card '" + p.vocab[v]
                            + "' is not in the card index, so its zone slots could never be read");
                }
                m.put(row, v);
                maxRow = Math.max(maxRow, row);
            }
            final int[] r2v = new int[maxRow + 1];
            Arrays.fill(r2v, -1);
            m.forEach((row, v) -> r2v[row] = v);
            f.rowToVocab = r2v;
            f.hand = hd;
            f.pool = p;
            if (!p.counted && !hd.counted) {
                System.out.printf("OPP NET ESTIMATE: %s (vocabulary %d, hidden %d, known-hand input %s)%n", f.dir, p.v,
                        p.h, p.known ? "ON (OPPNET2)" : "off (OPPNET1)");
            } else {
                System.out.printf("OPP NET ESTIMATE: %s (vocabulary %d; pool %s; hand %s)%n", f.dir, p.v, describe(p),
                        describe(hd));
            }
        }
    }

    private static String describe(Model m) {
        if (!m.counted) {
            return "net, hidden " + m.h + (m.known ? ", OPPNET2" : ", OPPNET1");
        }
        return "COUNTED over " + m.d + " lists" + (m.tb > 0 ? ", retention in " + m.tb + " turn bands" : "")
                + " (OPPCNT1)";
    }

    private static Model load(Path f, String name) {
        final byte[] all;
        try {
            all = Files.readAllBytes(f);
        } catch (IOException e) {
            throw new IllegalStateException("-Daz.oppnet: cannot read " + f, e);
        }
        final ByteBuffer b = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] magic = new byte[8];
        b.get(magic);
        final String mg = new String(magic, StandardCharsets.US_ASCII);
        if ("OPPCNT1\0".equals(mg)) {
            return loadCounted(f, b, name);
        }
        if (!"OPPNET1\0".equals(mg) && !"OPPNET2\0".equals(mg)) {
            throw new IllegalStateException(f + " is not an opp_pool_estimator export (OPPNET1, OPPNET2 or OPPCNT1)");
        }
        final Model m = new Model(name);
        m.known = "OPPNET2\0".equals(mg);
        m.v = b.getInt();
        m.s = b.getInt();
        m.h = b.getInt();
        m.div = new float[m.s];
        m.scalPos = new int[m.s];
        final java.util.List<String> slots = Arrays.asList(EncoderLayout.SCALAR_SLOTS);
        for (int j = 0; j < m.s; j++) {
            final String sn = str(b);
            m.div[j] = b.getFloat();
            m.scalPos[j] = slots.indexOf(sn);
            if (m.scalPos[j] < 0) {
                throw new IllegalStateException(f + ": scalar '" + sn + "' is not in the encoder's scalar layout");
            }
        }
        m.vocab = new String[m.v];
        m.unlimited = new boolean[m.v];
        for (int i = 0; i < m.v; i++) {
            m.vocab[i] = str(b);
            m.unlimited[i] = UNLIMITED.contains(m.vocab[i]);
        }
        final int in = m.v * (m.known ? 2 : 1) + m.s;
        final float[] w1 = floats(b, m.h * in);                // written hidden-major, as torch stores it
        m.w1t = new float[w1.length];
        for (int i = 0; i < m.h; i++) {
            for (int j = 0; j < in; j++) {
                m.w1t[j * m.h + i] = w1[i * in + j];
            }
        }
        m.b1 = floats(b, m.h);
        m.w2 = floats(b, m.h * m.h);
        m.b2 = floats(b, m.h);
        m.w3 = floats(b, m.v * m.h);
        m.b3 = floats(b, m.v);
        if (b.hasRemaining()) {
            throw new IllegalStateException(f + ": " + b.remaining() + " bytes past the last tensor");
        }
        return m;
    }

    /**
     * OPPCNT1 (opp_pool_estimator write_oppcnt): V, S, role; the scalar names and divisors and the vocabulary as OPPNET;
     * D, eps, the marginal m; each list sparse (nnz, ids, copies); TB, the turn multiplier, and for the hand the
     * retention (TB x V). Both sparse views of the lists are built here, so a forward touches only live entries.
     */
    private static Model loadCounted(Path f, ByteBuffer b, String name) {
        final Model m = new Model(name);
        m.counted = true;
        m.known = true;                                 // the input is always [seen V][known V][scalars S]
        m.v = b.getInt();
        m.s = b.getInt();
        final int role = b.getInt();
        if (role != ("hand".equals(name) ? 1 : 0)) {
            throw new IllegalStateException(f + ": a counted " + (role == 1 ? "hand" : "pool") + " estimator, loaded as "
                    + name);
        }
        m.div = new float[m.s];
        m.scalPos = new int[m.s];
        m.turnJ = -1;
        final java.util.List<String> slots = Arrays.asList(EncoderLayout.SCALAR_SLOTS);
        for (int j = 0; j < m.s; j++) {
            final String sn = str(b);
            m.div[j] = b.getFloat();
            m.scalPos[j] = slots.indexOf(sn);
            if (m.scalPos[j] < 0) {
                throw new IllegalStateException(f + ": scalar '" + sn + "' is not in the encoder's scalar layout");
            }
            if ("turn".equals(sn)) {
                m.turnJ = j;
            }
        }
        m.vocab = new String[m.v];
        m.unlimited = new boolean[m.v];
        for (int i = 0; i < m.v; i++) {
            m.vocab[i] = str(b);
            m.unlimited[i] = UNLIMITED.contains(m.vocab[i]);
        }
        m.d = b.getInt();
        final double eps = b.getFloat();
        final float[] mg = floats(b, m.v);
        m.em = new double[m.v];
        double emSum = 0.0;
        for (int c = 0; c < m.v; c++) {
            m.em[c] = eps * mg[c];
            emSum += m.em[c];
        }
        m.listStart = new int[m.d + 1];
        final java.util.List<int[]> ids = new java.util.ArrayList<>(m.d);
        final java.util.List<float[]> cps = new java.util.ArrayList<>(m.d);
        final int[] perCard = new int[m.v];
        for (int d = 0; d < m.d; d++) {
            final int nnz = b.getInt();
            final int[] id = new int[nnz];
            b.asIntBuffer().get(id);
            b.position(b.position() + 4 * nnz);
            ids.add(id);
            cps.add(floats(b, nnz));
            m.listStart[d + 1] = m.listStart[d] + nnz;
            for (int c : id) {
                perCard[c]++;
            }
        }
        final int nz = m.listStart[m.d];
        m.listIdx = new int[nz];
        m.listCnt = new float[nz];
        m.ltot = new double[m.d];
        m.logLtot = new double[m.d];
        m.cardStart = new int[m.v + 1];
        for (int c = 0; c < m.v; c++) {
            m.cardStart[c + 1] = m.cardStart[c] + perCard[c];
        }
        m.cardList = new int[nz];
        m.cardDelta = new double[nz];
        final int[] fill = Arrays.copyOf(m.cardStart, m.v);
        for (int d = 0; d < m.d; d++) {
            final int[] id = ids.get(d);
            final float[] cp = cps.get(d);
            double tot = emSum;
            for (int k = 0; k < id.length; k++) {
                final int c = id[k];
                m.listIdx[m.listStart[d] + k] = c;
                m.listCnt[m.listStart[d] + k] = cp[k];
                tot += cp[k];
                final int at = fill[c]++;
                m.cardList[at] = d;
                m.cardDelta[at] = Math.log(cp[k] + m.em[c]) - Math.log(m.em[c]);
            }
            m.ltot[d] = tot;
            m.logLtot[d] = Math.log(tot);
        }
        m.tb = b.getInt();
        m.turnMult = b.getFloat();
        if (m.tb > 0) {
            if (m.turnJ < 0) {
                throw new IllegalStateException(f + ": a counted hand estimator without the turn among its scalars");
            }
            m.retention = floats(b, m.tb * m.v);
        }
        if ((m.tb > 0) != (role == 1)) {
            throw new IllegalStateException(f + ": the hand, and only the hand, carries a retention table");
        }
        if (b.hasRemaining()) {
            throw new IllegalStateException(f + ": " + b.remaining() + " bytes past the last table");
        }
        return m;
    }

    /** The hand's 0-based turn band: the normalised turn scalar times the multiplier, rounded, clamped to 1..TB. */
    private static int countedTurn(Model m, float[] x) {
        final int t = Math.round(x[2 * m.v + m.turnJ] * m.turnMult);
        return Math.max(1, Math.min(m.tb, t)) - 1;
    }

    /**
     * The counted estimator's distribution over the vocabulary (the Python twin is CountedEstimator.forward): a
     * posterior over the lists from the revealed copies (seen plus known), each list's remainder averaged under it,
     * and for the hand the known copies taken out and each card's retention at this turn multiplied in.
     *
     * <p>A list's log-likelihood is sum_c obs_c delta_dc - |obs| log |Ls_d|, delta_dc = log(L_dc + eps m_c) -
     * log(eps m_c), zero for a card off the list. The full multinomial term also has sum_c obs_c log(eps m_c), which is
     * the same for every list and cancels in the softmax, so it is never computed. Nothing here is D x V dense: the
     * likelihood walks the lists holding each revealed card, the remainder walks each list's own cards.
     */
    private static float[] counted(Model m, float[] x) {
        final int v = m.v;
        final double[] ll = new double[m.d];
        double nObs = 0.0, nSeen = 0.0;
        for (int c = 0; c < v; c++) {
            nObs += (double) x[c] + x[v + c];
            nSeen += x[c];
        }
        for (int d = 0; d < m.d; d++) {
            ll[d] = -nObs * m.logLtot[d];
        }
        for (int c = 0; c < v; c++) {
            final double obs = (double) x[c] + x[v + c];
            if (obs != 0.0) {
                for (int k = m.cardStart[c]; k < m.cardStart[c + 1]; k++) {
                    ll[m.cardList[k]] += obs * m.cardDelta[k];
                }
            }
        }
        double mx = Double.NEGATIVE_INFINITY;
        for (double l : ll) {
            mx = Math.max(mx, l);
        }
        double z = 0.0;
        for (int d = 0; d < m.d; d++) {
            ll[d] = Math.exp(ll[d] - mx);
            z += ll[d];
        }
        final double[] rem = new double[v];
        double sa = 0.0;
        for (int d = 0; d < m.d; d++) {
            final double a = ll[d] / z / Math.max(1.0, m.ltot[d] - nSeen);
            if (a == 0.0) {
                continue;
            }
            sa += a;
            for (int k = m.listStart[d]; k < m.listStart[d + 1]; k++) {
                rem[m.listIdx[k]] += a * m.listCnt[k];
            }
        }
        final boolean ofHand = m.tb > 0;
        final int ro = ofHand ? countedTurn(m, x) * v : 0;
        double tot = 0.0;
        for (int c = 0; c < v; c++) {
            double r = rem[c] + sa * m.em[c] - sa * x[c];
            if (ofHand) {
                r -= x[v + c];
            }
            r = Math.max(r, 1e-9);
            if (ofHand) {
                r *= m.retention[ro + c];
            }
            rem[c] = r;
            tot += r;
        }
        final float[] p = new float[v];
        for (int c = 0; c < v; c++) {
            p[c] = (float) (rem[c] / tot);
        }
        return p;
    }

    private static String str(ByteBuffer b) {
        final byte[] s = new byte[b.getInt()];
        b.get(s);
        return new String(s, StandardCharsets.UTF_8);
    }

    private static float[] floats(ByteBuffer b, int n) {
        final float[] out = new float[n];
        b.asFloatBuffer().get(out);
        b.position(b.position() + 4 * n);
        return out;
    }

    /** The net's input: seen-card counts over the vocabulary, [the known-hand counts,] then the scalars through fp16
     *  and the divisors. */
    private static float[] input(Field f, Model m, int[][] zi, float[] scalars, float[] known) {
        final int[] rowToVocab = f.rowToVocab;
        final int sc = m.v * (m.known ? 2 : 1);
        final float[] x = new float[sc + m.s];
        int seen = 0;
        for (int z : OPP_ZONES) {
            for (int row : zi[z]) {
                final int v = row >= 0 && row < rowToVocab.length ? rowToVocab[row] : -1;
                if (v >= 0 && seen < MAX_SEEN) {
                    x[v] += 1f;
                    seen++;
                }
            }
        }
        if (m.known && known != null) {
            System.arraycopy(known, 0, x, m.v, m.v);
        }
        for (int j = 0; j < m.s; j++) {
            x[sc + j] = CorpusWriter.halfRound(scalars[m.scalPos[j]]) / m.div[j];
        }
        return x;
    }

    private static float[] softmax(Model m, float[] x) {
        final int in = x.length;
        final float[] h1 = m.b1.clone();
        // The input is mostly zeros: add the live inputs only, each one's hidden weights read as one contiguous run.
        // Hidden-major storage read the same weights a whole input row apart, one cache line per hidden unit per live
        // input, on every memo miss of every encode. Same products, same order per hidden unit: bit-identical.
        final int hd = m.h;
        for (int j = 0; j < in; j++) {
            final float xj = x[j];
            if (xj != 0f) {
                final int o = j * hd;
                for (int i = 0; i < hd; i++) {
                    h1[i] += m.w1t[o + i] * xj;
                }
            }
        }
        Linalg.gelu(h1, 0, m.h);
        final float[] h2 = dense(m.w2, m.b2, h1, m.h, m.h);
        Linalg.gelu(h2, 0, m.h);
        final float[] lg = dense(m.w3, m.b3, h2, m.v, m.h);
        float mx = Float.NEGATIVE_INFINITY;
        for (float v : lg) {
            mx = Math.max(mx, v);
        }
        double z = 0;
        for (int i = 0; i < m.v; i++) {
            lg[i] = (float) Math.exp(lg[i] - mx);
            z += lg[i];
        }
        for (int i = 0; i < m.v; i++) {
            lg[i] = (float) (lg[i] / z);
        }
        return lg;
    }

    /**
     * {@code w x + bias}, eight output rows per pass over {@code x}. Each row's sum is still accumulated from its bias,
     * column by column in order, so every output is bit-identical to one row at a time; the eight independent sums
     * keep the floating-point adder busy instead of waiting on one serial chain, and {@code x} is read once per eight
     * rows. (A vectorised or tree sum would change the rounding, so the estimate would differ from the Python twin.)
     */
    private static float[] dense(float[] w, float[] bias, float[] x, int rows, int cols) {
        final float[] out = new float[rows];
        int i = 0;
        for (; i + 8 <= rows; i += 8) {
            float a0 = bias[i], a1 = bias[i + 1], a2 = bias[i + 2], a3 = bias[i + 3];
            float a4 = bias[i + 4], a5 = bias[i + 5], a6 = bias[i + 6], a7 = bias[i + 7];
            final int o0 = i * cols, o1 = o0 + cols, o2 = o1 + cols, o3 = o2 + cols;
            final int o4 = o3 + cols, o5 = o4 + cols, o6 = o5 + cols, o7 = o6 + cols;
            for (int j = 0; j < cols; j++) {
                final float xj = x[j];
                a0 += w[o0 + j] * xj;
                a1 += w[o1 + j] * xj;
                a2 += w[o2 + j] * xj;
                a3 += w[o3 + j] * xj;
                a4 += w[o4 + j] * xj;
                a5 += w[o5 + j] * xj;
                a6 += w[o6 + j] * xj;
                a7 += w[o7 + j] * xj;
            }
            out[i] = a0;
            out[i + 1] = a1;
            out[i + 2] = a2;
            out[i + 3] = a3;
            out[i + 4] = a4;
            out[i + 5] = a5;
            out[i + 6] = a6;
            out[i + 7] = a7;
        }
        for (; i < rows; i++) {
            float acc = bias[i];
            final int o = i * cols;
            for (int j = 0; j < cols; j++) {
                acc += w[o + j] * x[j];
            }
            out[i] = acc;
        }
        return out;
    }

    /**
     * Name -> expected copies: the net's distribution times {@code count}, entries below {@link #CUTOFF} dropped --
     * the map {@link ZoneEncode#fillWeighted} turns into a weighted zone, exactly as the backfill did.
     */
    private static Map<String, Double> expected(boolean ofHand, int[][] zi, float[] scalars, int count, float[] known) {
        final Field f = cur();
        final Model m = ofHand ? f.hand : f.pool;
        if (!LOG_ON) {
            final SparseKey sk = sparseKey(f, m, ofHand, zi, scalars, count, known);
            final Map<String, Double> hit = f.sparse.get(sk);
            if (hit != null) {
                CALLS.incrementAndGet();
                HITS.incrementAndGet();
                SPARSE_HITS.incrementAndGet();
                if (SPARSE_AUDIT) {
                    SPARSE_AUDITED.incrementAndGet();
                    final Map<String, Double> fresh = compute(f, ofHand, m, input(f, m, zi, scalars, known), count, known);
                    if (!fresh.equals(hit) && SPARSE_MISMATCH.incrementAndGet() <= 10) {
                        System.out.println("[oppkeyaudit] MISMATCH " + (ofHand ? "hand" : "pool") + " count " + count);
                        System.out.flush();
                    }
                }
                return hit;
            }
            final Map<String, Double> r = compute(f, ofHand, m, input(f, m, zi, scalars, known), count, known);
            f.sparse.put(sk, r);
            return r;
        }
        return compute(f, ofHand, m, input(f, m, zi, scalars, known), count, known);
    }

    /**
     * The memo above is keyed on keyInput(input(...)), a vector as wide as the vocabulary (twice, with the
     * known block) built, copied and hashed on every query. This key holds the same information sparsely, read straight
     * from the encoded zones: the seen cards (the vocabulary entries of the opponent's public zones, the first MAX_SEEN
     * in input's order, as a sorted multiset), the known cards' nonzero entries, and the scalars the key part reads --
     * for a counted estimator with a known block only its turn band, otherwise the whole scalar block. Equal sparse keys
     * mean equal keyInputs (and counts), so they get the same estimate. -Daz.oppkeyaudit recomputes every hit.
     */
    private static final boolean SPARSE_AUDIT = AzFlags.on("oppkeyaudit");
    static final java.util.concurrent.atomic.AtomicLong SPARSE_HITS = new java.util.concurrent.atomic.AtomicLong(),
            SPARSE_AUDITED = new java.util.concurrent.atomic.AtomicLong(), SPARSE_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    private record SparseKey(boolean hand, int count, int[] seen, int[] knownIdx, float[] knownVal, float[] scal) {
        @Override
        public boolean equals(Object o) {
            return o instanceof SparseKey k && hand == k.hand && count == k.count && Arrays.equals(seen, k.seen)
                    && Arrays.equals(knownIdx, k.knownIdx) && Arrays.equals(knownVal, k.knownVal) && Arrays.equals(scal, k.scal);
        }

        @Override
        public int hashCode() {
            int h = Boolean.hashCode(hand) * 31 + count;
            h = h * 31 + Arrays.hashCode(seen);
            h = h * 31 + Arrays.hashCode(knownIdx);
            h = h * 31 + Arrays.hashCode(knownVal);
            return h * 31 + Arrays.hashCode(scal);
        }
    }

    private static SparseKey sparseKey(Field f, Model m, boolean ofHand, int[][] zi, float[] scalars, int count,
                                       float[] known) {
        final int[] rowToVocab = f.rowToVocab;
        int[] seen = new int[MAX_SEEN];
        int n = 0;
        for (int z : OPP_ZONES) {
            for (int row : zi[z]) {
                final int v = row >= 0 && row < rowToVocab.length ? rowToVocab[row] : -1;
                if (v >= 0 && n < MAX_SEEN) {
                    seen[n++] = v;
                }
            }
        }
        seen = Arrays.copyOf(seen, n);
        Arrays.sort(seen);
        int[] ki = new int[0];
        float[] kv = new float[0];
        if (m.known && known != null) {
            int nk = 0;
            for (float kf : known) {
                if (kf != 0f) {
                    nk++;
                }
            }
            ki = new int[nk];
            kv = new float[nk];
            for (int i = 0, j = 0; i < known.length && j < nk; i++) {
                if (known[i] != 0f) {
                    ki[j] = i;
                    kv[j++] = known[i];
                }
            }
        }
        final float[] scal;
        if (m.counted && m.known) {
            scal = m.tb > 0 ? new float[]{Math.max(1, Math.min(m.tb, Math.round(
                    CorpusWriter.halfRound(scalars[m.scalPos[m.turnJ]]) / m.div[m.turnJ] * m.turnMult))) - 1} : new float[0];
        } else {
            scal = new float[m.s];
            for (int j = 0; j < m.s; j++) {
                scal[j] = CorpusWriter.halfRound(scalars[m.scalPos[j]]) / m.div[j];
            }
        }
        return new SparseKey(ofHand, count, seen, ki, kv, scal);
    }

    /**
     * {@link #expected} on an input vector already built ({@link #input}'s layout): OppNetParity replays logged or
     * corpus inputs through it with no game. The known-hand block of {@code x} stands for the known cards; an all-zero
     * block gives the same estimate as no known cards at all.
     */
    static Map<String, Double> expectedFromInput(boolean ofHand, float[] x, int count) {
        final Field f = cur();
        final Model m = ofHand ? f.hand : f.pool;
        if (x.length != m.v * (m.known ? 2 : 1) + m.s) {
            throw new IllegalArgumentException("input of width " + x.length + " for the " + m.name + " estimator");
        }
        return compute(f, ofHand, m, x, count, m.known ? Arrays.copyOfRange(x, m.v, 2 * m.v) : null);
    }

    /** The width of the input {@link #expectedFromInput} takes for this estimator. */
    static int inputWidth(boolean ofHand) {
        final Field f = cur();
        final Model m = ofHand ? f.hand : f.pool;
        return m.v * (m.known ? 2 : 1) + m.s;
    }

    /** The bare forward (the distribution before count, cap and cutoff), no memo: OppNetParity times it. */
    static float[] forward(boolean ofHand, float[] x) {
        final Field f = cur();
        final Model m = ofHand ? f.hand : f.pool;
        return m.counted ? counted(m, x) : softmax(m, x);
    }

    /**
     * The memo key's input part. A net reads the whole input. A counted estimator reads only the seen and known
     * blocks (and, for the hand, the turn band), so the key holds only those: a hypothetical board that changes life
     * totals or the battlefield size but reveals no card hits the memo instead of recomputing an identical estimate.
     */
    private static float[] keyInput(Model m, float[] x) {
        if (!m.counted) {
            return x;
        }
        final float[] k = Arrays.copyOf(x, 2 * m.v + (m.tb > 0 ? 1 : 0));
        if (m.tb > 0) {
            k[2 * m.v] = countedTurn(m, x);
        }
        return k;
    }

    private static Map<String, Double> compute(Field f, boolean ofHand, Model m, float[] x, int count, float[] known) {
        // the hand zone of an OPPNET2 net: the known copies, exact, on top of the estimate of the unknown rest
        final boolean addKnown = ofHand && m.known && known != null;
        final Key k = new Key(ofHand, keyInput(m, x), count);
        CALLS.incrementAndGet();
        final Map<String, Double> hit = f.memo.get(k);
        if (hit != null) {
            HITS.incrementAndGet();
            return hit;
        }
        final Map<String, Double> out = new LinkedHashMap<>();
        final float[] p = count > 0 ? (m.counted ? counted(m, x) : softmax(m, x)) : null;
        final double[] ex = new double[m.v];
        if (p != null) {
            for (int i = 0; i < m.v; i++) {
                ex[i] = (double) p[i] * count;
            }
            capCopies(m, ex, x, addKnown);
        }
        for (int i = 0; i < m.v; i++) {
            double e = ex[i];
            if (e < CUTOFF) {
                e = 0.0;
            }
            if (addKnown) {
                e += known[i];
            }
            if (e > 0.0) {
                out.put(m.vocab[i], e);
            }
        }
        final Map<String, Double> frozen = java.util.Collections.unmodifiableMap(out);
        f.memo.put(k, frozen);
        if (LOG_ON) {
            final StringBuilder sb = new StringBuilder(ofHand ? "hand" : "pool").append('	').append(count).append('	');
            for (int j = 0; j < x.length; j++) {
                if (x[j] != 0f) {
                    sb.append(j).append(':').append(Float.floatToRawIntBits(x[j])).append(',');
                }
            }
            sb.append('	');
            frozen.forEach((n, e) -> sb.append(n).append('=').append(Double.doubleToRawLongBits(e)).append('|'));
            logLine(sb.toString());
        }
        return frozen;
    }

    /**
     * Caps each card's expected copies at what the rules leave unseen (4 minus its seen copies, minus its known hand
     * copies when {@code subKnown}; basics unlimited) and spreads the excess over the cards still under their cap in
     * proportion to their mass, until nothing is over. Order of operations is the Python twin's (cap_copies).
     */
    static void capCopies(Model m, double[] e, float[] x, boolean subKnown) {
        final double[] cap = new double[m.v];
        for (int i = 0; i < m.v; i++) {
            cap[i] = m.unlimited[i] ? Double.POSITIVE_INFINITY
                    : Math.max(0.0, MAX_COPIES - (double) x[i] - (subKnown ? (double) x[m.v + i] : 0.0));
        }
        for (int it = 0; it < m.v; it++) {
            double excess = 0.0;
            for (int i = 0; i < m.v; i++) {
                if (e[i] > cap[i]) {
                    excess += e[i] - cap[i];
                    e[i] = cap[i];
                }
            }
            if (excess <= 0.0) {
                return;
            }
            double room = 0.0;
            for (int i = 0; i < m.v; i++) {
                if (e[i] > 0.0 && e[i] < cap[i]) {
                    room += e[i];
                }
            }
            if (room <= 0.0) {
                return;
            }
            final double f = 1.0 + excess / room;
            for (int i = 0; i < m.v; i++) {
                if (e[i] > 0.0 && e[i] < cap[i]) {
                    e[i] *= f;
                }
            }
        }
    }

    /** Their unseen pool: library plus hand, at most one library zone's worth (the oracle zone the label came from). */
    static Map<String, Double> pool(int[][] zi, float[] scalars, int unseen, float[] known) {
        return expected(false, zi, scalars, Math.min(unseen, ZoneEncode.MAX_LIB_CARDS), known);
    }

    /** Their hand: as many expected copies as they hold cards -- the known ones exact under OPPNET2, the rest estimated. */
    static Map<String, Double> hand(int[][] zi, float[] scalars, int handSize, float[] known) {
        int nk = 0;
        if (known != null) {
            for (float k : known) {
                nk += (int) k;
            }
        }
        return expected(true, zi, scalars, handSize - nk, known);
    }

    /** True when the loaded nets read the known part of the opponent's hand (OPPNET2). */
    static boolean usesKnown() {
        return cur().pool.known;
    }

    /**
     * The known cards of their hand (KnownHand, global card row -> copies) as vocabulary counts: cards outside the
     * vocabulary dropped, as the backfill drops them, and at most {@code handSize} copies in row order -- a lookahead
     * copy whose opponent has since played cards holds fewer than the live hand the knowledge was formed on.
     */
    static float[] knownVector(Map<Integer, Integer> known, int handSize) {
        final Field f = cur();
        final int[] rowToVocab = f.rowToVocab;
        final float[] v = new float[f.pool.v];
        int left = handSize;
        for (Map.Entry<Integer, Integer> e : known.entrySet()) {
            if (left <= 0) {
                break;
            }
            final int row = e.getKey();
            final int vi = row >= 0 && row < rowToVocab.length ? rowToVocab[row] : -1;
            if (vi < 0) {
                continue;
            }
            final int c = Math.min(e.getValue(), left);
            v[vi] += c;
            left -= c;
        }
        return v;
    }

    static String readout() {
        return String.format("OPP NET ESTIMATE: %s | %,d queries, %,d memo hits", ON ? DIR : "OFF", CALLS.get(),
                HITS.get()) + (COUNT_CMP.get() > 0 ? String.format(" | public unseen count != oracle on %,d of %,d",
                COUNT_DIFF.get(), COUNT_CMP.get()) : "");
    }
}
