package forge.azbridge;

import java.util.List;

/**
 * *** ONE ENCODED STATE, IMMUTABLE. *** Everything the net reads of a board and everything a corpus row records of it:
 * the zone grid (per zone for candidate lookup, flat for the net and the row), the library grid with its weights,
 * tails and the opponent estimate it came from ({@link ZoneEncode.LibGrid}), the scalars, the card edges, the mean-draw
 * slots, and the GPU packing hints. {@link NetAgent#encodeState} returns one; {@link Net#encode(Encoding, Net.Scratch)}
 * reads one.
 *
 * <p>*** WHY IT OWNS ITS ARRAYS. *** A decision's row is written after its picks have searched, and every search encodes
 * boards of its own; when the encoder wrote into the agent's buffers, the row was right only because each search path
 * remembered to snapshot and restore them. An Encoding never changes after it is built, so a holder needs no snapshot:
 * the kept layout's buffers (which the layout rewrites in place at the next change) are copied here, never referenced.
 * Nothing may write into these arrays. The per-zone feature rows themselves are shared, read-only by contract
 * (the layout replaces a row, never edits it; ZoneEncode.zoneFeat rows are written once).
 *
 * <p>*** THE ONE EXCEPTION: AN ENCODE NOBODY KEEPS. *** The Valuer encodes many boards per declaration and hands each to
 * the trunk-input build at once; copying the layout or allocating a zone grid for every one of them is garbage that
 * never has to exist. Its encodes are built on a {@link Buffers} (and reference the kept layout's buffers as they
 * stand): such an Encoding is valid only until the next encode on the same Buffers or the layout's next change, and is
 * never held past the call that made it.
 */
final class Encoding {
    /** The library feature block is all zeros by definition: a card nobody can see has no observable state, so only its
     *  identity is encoded. One array serves every encode on every thread; the net only reads it. */
    static final float[] LIB_FEAT_ZEROS =
            new float[ZoneEncode.NUM_LIB_ZONES * ZoneEncode.MAX_LIB_CARDS * ZoneEncode.CARD_FEAT_DIM];

    /** Per zone, each slot's card row and feature row (empty slots share ZoneEncode's zero row). */
    final int[][] zi2;
    final float[][][] zf2;
    /** The same slots flat: NUM_ZONES * MAX_CARDS card rows, and their features CARD_FEAT_DIM each. */
    final int[] zi;
    final float[] zf;
    /** The GPU packing hints (Net.pack): which slots hold a row of their own (a full walk), or the kept layout's record
     *  words per slot; the other is null. */
    final boolean[] zoneRowSet;
    final int[][] zoneRowWords;
    /** The library grid and what it was built from. */
    final ZoneEncode.LibGrid lib;
    /** The library grid flat: NUM_LIB_ZONES * MAX_LIB_CARDS card rows. */
    final int[] li;
    /** Per library slot, h = w - 1 (the corpus's lib_w) and the weight w = 1 + h; both null when every slot is one copy. */
    final float[] libH;
    final float[] libW;
    /** Per zone slot, its weight (ZoneEncode.zoneWeights: a collapsed zone's slot of w identical cards) and h = w - 1
     *  (the corpus's zone_w); both null when every slot holds one card. */
    final float[] zoneW;
    final float[] zoneH;
    final float[] scalars;
    /** Card edges, MAX_CARD_EDGES rows of CARD_EDGE_COLS, the first {@link #nEdges} filled and the rest zero. */
    final int[] ce;
    final int nEdges;
    /** Hand slots drawn inside a lookahead copy, encoded as the mean of their candidates; null or empty when none. */
    final List<ZoneEncode.MeanDraw> meanDraw;

    /** Reusable zone and edge arrays for encodes nobody keeps (see the class doc). */
    static final class Buffers {
        final int[] zi = new int[ZoneEncode.NUM_ZONES * ZoneEncode.MAX_CARDS];
        final float[] zf = new float[ZoneEncode.NUM_ZONES * ZoneEncode.MAX_CARDS * ZoneEncode.CARD_FEAT_DIM];
        final boolean[] rowSet = new boolean[ZoneEncode.NUM_ZONES * ZoneEncode.MAX_CARDS];
        final int[] ce = new int[ZoneEncode.MAX_CARD_EDGES * ZoneEncode.CARD_EDGE_COLS];
    }

    private Encoding(int[][] zi2, float[][][] zf2, int[] zi, float[] zf, boolean[] zoneRowSet, int[][] zoneRowWords,
                     ZoneEncode.LibGrid lib, float[] scalars, int[] ce, int nEdges, List<ZoneEncode.MeanDraw> meanDraw,
                     float[] zoneW) {
        this.zoneW = zoneW;
        if (zoneW == null) {
            this.zoneH = null;
        } else {
            this.zoneH = new float[zoneW.length];
            for (int i = 0; i < zoneW.length; i++) {
                this.zoneH[i] = zoneW[i] - 1f;
            }
        }
        this.zi2 = zi2;
        this.zf2 = zf2;
        this.zi = zi;
        this.zf = zf;
        this.zoneRowSet = zoneRowSet;
        this.zoneRowWords = zoneRowWords;
        this.lib = lib;
        this.scalars = scalars;
        this.ce = ce;
        this.nEdges = nEdges;
        this.meanDraw = meanDraw;
        final int[][] grid = lib.grid();
        this.li = new int[ZoneEncode.NUM_LIB_ZONES * ZoneEncode.MAX_LIB_CARDS];
        for (int z = 0; z < ZoneEncode.NUM_LIB_ZONES; z++) {
            System.arraycopy(grid[z], 0, li, z * ZoneEncode.MAX_LIB_CARDS, ZoneEncode.MAX_LIB_CARDS);
        }
        final float[][] lh = lib.h();
        if (lh == null) {
            this.libH = null;
            this.libW = null;
        } else {
            final int libSlots = ZoneEncode.NUM_LIB_ZONES * ZoneEncode.MAX_LIB_CARDS;
            final float[] h = new float[libSlots];
            final float[] w = new float[libSlots];
            for (int z = 0; z < ZoneEncode.NUM_LIB_ZONES; z++) {
                System.arraycopy(lh[z], 0, h, z * ZoneEncode.MAX_LIB_CARDS, ZoneEncode.MAX_LIB_CARDS);
            }
            for (int i = 0; i < libSlots; i++) {
                w[i] = 1f + h[i];
            }
            this.libH = h;
            this.libW = w;
        }
    }

    /** The seat's kept layout as it stands now, copied (the layout rewrites its buffers at its next change); with
     *  {@code into}, referenced instead, for an encode nobody keeps. */
    static Encoding ofKept(ZoneEncode.Kept k, float[] scalars, ZoneEncode.LibGrid lib, List<ZoneEncode.MeanDraw> meanDraw,
                           Buffers into) {
        if (into != null) {
            java.util.Arrays.fill(into.ce, 0);
            System.arraycopy(k.edges, 0, into.ce, 0, k.nEdges * ZoneEncode.CARD_EDGE_COLS);
            return new Encoding(k.zi2, k.rows2, k.zi, k.flatZf, null, k.words, lib, scalars, into.ce, k.nEdges, meanDraw,
                    null);
        }
        final int[][] zi2 = new int[ZoneEncode.NUM_ZONES][];
        final float[][][] zf2 = new float[ZoneEncode.NUM_ZONES][][];
        for (int z = 0; z < ZoneEncode.NUM_ZONES; z++) {
            zi2[z] = k.zi2[z].clone();
            zf2[z] = k.rows2[z].clone();
        }
        final int[] ce = new int[ZoneEncode.MAX_CARD_EDGES * ZoneEncode.CARD_EDGE_COLS];
        System.arraycopy(k.edges, 0, ce, 0, k.nEdges * ZoneEncode.CARD_EDGE_COLS);
        return new Encoding(zi2, zf2, k.zi.clone(), k.flatZf.clone(), null, k.words.clone(), lib, scalars, ce,
                k.nEdges, meanDraw, null);
    }

    /** A full walk's zones ({@link ZoneEncode#zoneIdx}, {@link ZoneEncode#zoneFeat}), edges
     *  ({@link ZoneEncode#cardEdges}) and slot weights ({@link ZoneEncode#zoneWeights}, null: one card per slot), all
     *  fresh per call and owned here from now on. */
    static Encoding ofWalk(int[][] zi2, float[][][] zf2, int[][] edges, float[] scalars, ZoneEncode.LibGrid lib,
                           List<ZoneEncode.MeanDraw> meanDraw, Buffers into, float[] zoneW) {
        final int zoneSlots = ZoneEncode.NUM_ZONES * ZoneEncode.MAX_CARDS;
        final int[] zi = into != null ? into.zi : new int[zoneSlots];
        final float[] zf = into != null ? into.zf : new float[zoneSlots * ZoneEncode.CARD_FEAT_DIM];
        final boolean[] rowSet = into != null ? into.rowSet : new boolean[zoneSlots];
        for (int z = 0; z < ZoneEncode.NUM_ZONES; z++) {
            for (int c = 0; c < ZoneEncode.MAX_CARDS; c++) {
                final int slot = z * ZoneEncode.MAX_CARDS + c;
                zi[slot] = zi2[z][c];
                rowSet[slot] = !ZoneEncode.isZeroRow(zf2[z][c]);
                System.arraycopy(zf2[z][c], 0, zf, slot * ZoneEncode.CARD_FEAT_DIM, ZoneEncode.CARD_FEAT_DIM);
            }
        }
        final int[] ce;
        if (into != null) {
            ce = into.ce;
            java.util.Arrays.fill(ce, 0);    // only the first n rows are written below; the rest must read zero
        } else {
            ce = new int[ZoneEncode.MAX_CARD_EDGES * ZoneEncode.CARD_EDGE_COLS];
        }
        int n = 0;
        for (int[] row : edges) {
            if (row[0] < 0) {
                continue;
            }
            System.arraycopy(row, 0, ce, n * ZoneEncode.CARD_EDGE_COLS, ZoneEncode.CARD_EDGE_COLS);
            n++;
        }
        return new Encoding(zi2, zf2, zi, zf, rowSet, null, lib, scalars, ce, n, meanDraw, zoneW);
    }

    /** The opponent library's tail slot, or null. */
    ZoneEncode.Tail libTail() {
        return lib.tail();
    }

    /** The opponent hand zone's tail slot (-Daz.handzone), or null. */
    ZoneEncode.Tail handTail() {
        return lib.handTail();
    }
}
