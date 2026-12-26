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
 * One set's draft universe: every non-land card in the set, its 414-d static vector and its copy
 * limit, as written by {@code tools/export_draft_universe.py}.
 *
 * <p>*** PYTHON OWNS THE CARD VOCABULARY; JAVA OWNS THE TENSORS. ***
 * Resolving the universe means parsing a Forge edition file, land-filtering it, resolving each name
 * through {@code CardFeatureTable} (split, adventure and modal faces all have their own rules) and
 * reading a copy limit. Reimplementing that here would give this project a second card parser
 * beside the one the trainer uses -- the same two-implementations configuration that already cost
 * it an encoder, and which fails silently because a mis-resolved name is not an error, it is a
 * different card. So the resolution is exported and this class only indexes it.
 *
 * <p>The static rows are gathered from {@link CardMatrix} by the exported row numbers, and the blob
 * carries the matrix signature it was resolved against: row 21822 is one card for this matrix and
 * an unrelated card for the next build, so a mismatched pair is REFUSED rather than warned about.
 */
final class DraftUniverse {
    private static final String MAGIC = "AZDV";      // AZDU had no basics block

    final String code;
    final String[] names;
    final float[] statics;                  // (U * staticDim), row-major, gathered from CardMatrix
    final float[] limits;                   // (U)
    final int staticDim;
    /**
     * *** TWO NETS, TWO PREFIXES, ONE TABLE. ***
     * {@code [0, nCards)} is the set's non-land cards -- the DRAFTER's universe, and both nets'
     * format pool. {@code [0, nCards + nBasics)} adds the five basics and is the BUILDER's
     * candidate axis. Giving the two nets separate universes would mean two card tables, which is
     * the failure this whole export exists to prevent, so a universe index means the same card to
     * both and the builder's corpus records one action space shared by all eight seats.
     */
    final int nCards;
    final int nBasics;
    private final Map<String, Integer> byName;

    /**
     * The POOLED format context, cached per net.
     *
     * <p>Exact, not an approximation: the format branch takes pinned count features and neither
     * per-card conditioning path, so its pooled output depends only on the universe. It is the same
     * ~250 cards on every pick of every seat of every pod, and recomputing it per decision is the
     * single largest piece of wasted work in the draft loop.
     */
    private DraftNet formatCtxNet;
    private float[] formatCtx;

    private DraftUniverse(String code, String[] names, float[] statics, float[] limits,
                          int staticDim, int nCards, int nBasics) {
        this.nCards = nCards;
        this.nBasics = nBasics;
        this.code = code;
        this.names = names;
        this.statics = statics;
        this.limits = limits;
        this.staticDim = staticDim;
        this.byName = new HashMap<>(names.length * 2);
        for (int i = 0; i < names.length; i++) {
            // Lowercased, matching how card_index.txt is keyed -- Forge hands back display case and
            // a case-sensitive miss here would silently drop a card from the universe.
            byName.put(names[i].toLowerCase(java.util.Locale.ROOT), i);
        }
    }

    /** The DRAFTER's universe: the set's non-land cards, excluding the appended basics. */
    int size() {
        return nCards;
    }

    /** The card at a slot of either axis, in Forge's display case -- the inverse of the two indexOf. */
    String nameAt(int i) {
        return names[i];
    }

    /** The BUILDER's candidate axis: the set's cards plus the five basics. */
    int builderSize() {
        return nCards + nBasics;
    }

    /**
     * Slot for a card name in the BUILDER's axis (cards + basics), or -1.
     *
     * <p>*** THERE IS NO BARE indexOf, ON PURPOSE. *** Appending the basics made a single lookup
     * ambiguous: the drafter's arrays are sized {@code nCards}, so a basic resolving to slot 249
     * of a 249-length array is an ArrayIndexOutOfBounds at best and a silent overwrite at worst.
     * It threw on the first pod that ran both nets. Each caller now says which axis it means.
     */
    int builderIndexOf(String name) {
        final Integer i = byName.get(name.toLowerCase(java.util.Locale.ROOT));
        return i == null ? -1 : i;
    }

    /**
     * Slot in the DRAFTER's axis (the set's non-land cards), or -1.
     *
     * <p>A basic land returns -1 here even though it is in the table, which is correct and is the
     * whole point: basics are free at deckbuilding time, so they are never a draft decision.
     */
    int draftIndexOf(String name) {
        final int i = builderIndexOf(name);
        return i >= nCards ? -1 : i;
    }

    /** The pooled format context for {@code net}, computing it on first use. */
    float[] formatContext(DraftNet net, DraftNet.Scratch s) {
        if (formatCtxNet != net) {
            // Over nCards, NOT names.length: the format is what the SET contains, and the basics
            // are an artifact of the builder's candidate axis rather than part of the format.
            formatCtx = net.poolFormat(statics, nCards, s);
            formatCtxNet = net;
        }
        return formatCtx;
    }

    /** Every set in the blob, keyed by set code. */
    static Map<String, DraftUniverse> loadAll(Path file, CardMatrix matrix) throws IOException {
        final ByteBuffer bb = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        final byte[] magic = new byte[4];
        bb.get(magic);
        if (!new String(magic, StandardCharsets.US_ASCII).equals(MAGIC)) {
            throw new IOException("not an AZDU draft universe: " + file);
        }
        final String matrixSig = pstr(bb);
        if (!matrixSig.equals(matrix.sig())) {
            throw new IOException("draft universe was resolved against card matrix " + matrixSig
                    + " but the loaded matrix is " + matrix.sig() + ". A row number means a "
                    + "DIFFERENT CARD across builds, so this pairing would embed the wrong cards "
                    + "and never report it.");
        }
        final int staticDim = bb.getInt();
        if (staticDim != matrix.dim()) {
            throw new IOException("universe says static_dim " + staticDim + ", matrix is "
                    + matrix.dim() + " wide");
        }
        final int nSets = bb.getInt();
        final Map<String, DraftUniverse> out = new HashMap<>();
        for (int s = 0; s < nSets; s++) {
            final String code = pstr(bb);
            final int nCards = bb.getInt();
            final int nBasics = bb.getInt();
            final int u = nCards + nBasics;
            final String[] names = new String[u];
            final float[] statics = new float[u * staticDim];
            final float[] limits = new float[u];
            for (int i = 0; i < u; i++) {
                names[i] = pstr(bb);
                final int row = bb.getInt();
                limits[i] = bb.getFloat();
                if (row < 0 || row >= matrix.rows()) {
                    // CardMatrix.row writes ZEROS for an out-of-range index, which is right for a
                    // card the catalog predates during a game but wrong here: a zero vector is a
                    // real embedding the drafter will score, and the exporter already refuses an
                    // unmapped name, so reaching this means the pair is not what it claims.
                    throw new IOException(code + " card '" + names[i] + "' wants matrix row " + row
                            + " of " + matrix.rows() + ". Embedding it as zeros would be a silent "
                            + "hole in the universe.");
                }
                matrix.row(row, statics, i * staticDim);
            }
            out.put(code, new DraftUniverse(code, names, statics, limits, staticDim,
                    nCards, nBasics));
        }
        if (bb.remaining() != 0) {
            throw new IOException(bb.remaining() + " unread bytes in " + file);
        }
        return out;
    }

    /** Universes for the sets in a block, in the order the blob lists them. */
    static List<DraftUniverse> subset(Map<String, DraftUniverse> all, String... codes) {
        final List<DraftUniverse> out = new ArrayList<>();
        for (String c : codes) {
            final DraftUniverse u = all.get(c);
            if (u == null) {
                throw new IllegalArgumentException("no universe for set " + c + "; the blob has "
                        + all.keySet());
            }
            out.add(u);
        }
        return out;
    }

    private static String pstr(ByteBuffer bb) {
        final byte[] b = new byte[bb.getInt()];
        bb.get(b);
        return new String(b, StandardCharsets.UTF_8);
    }
}
