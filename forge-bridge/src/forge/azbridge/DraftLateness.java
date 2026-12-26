package forge.azbridge;

import java.util.List;
import java.util.Locale;

/**
 * *** THE DRAFTER'S TIMING INPUTS: HOW LATE A CARD IS GOING AGAINST ITS USUAL PICK. *** From the stack's
 * card_draft_position.tsv (tools/card_play_rates.scan_draft_position: each card's ATA and ALSA in our own pods, refit
 * every generation), in picks within the pack (1 = the pack's first pick):
 * <pre>
 *   candidate c at pick w:        (w - ata(c), w - alsa(c))
 *   passed card c, last seen at w: (w - ata(c), w - alsa(c))   w = the latest pick within a pack this seat saw it
 * </pre>
 * 0 is "on time"; positive is later than our drafters usually let it go. A card still in a pack past its usual pick says
 * the seats upstream are not taking it, which is the open-colour signal; the passed-card form carries what this seat has
 * seen across the draft so far. Each feature is scaled by its own pinned factor to the residual column's spread, and the
 * net learns how to weigh it from outcomes. A card the table lacks reads the table's mean.
 */
final class DraftLateness {
    /**
     * *** PINNED, AS DraftSynergy.SCALE: each input on the residual column's spread. *** A change needs the drafter's
     * lateness_proj / seen_timing_proj first layer's matching column divided by the same factor (an exact port).
     */
    static final double CAND_ATA_SCALE = 0.26074;
    static final double CAND_ALSA_SCALE = 0.28404;
    static final double SEEN_ATA_SCALE = 0.31502;
    static final double SEEN_ALSA_SCALE = 0.34763;

    private final float[] ata;
    private final float[] alsa;

    private DraftLateness(DraftUniverse u, String path) {
        final int n = u.size();
        ata = new float[n];
        alsa = new float[n];
        final java.util.Map<String, double[]> tab = new java.util.HashMap<>();
        try {
            for (String ln : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(path))) {
                final String[] f = ln.split("\t");
                if (f.length >= 3) {
                    try {
                        tab.put(f[0].toLowerCase(Locale.ROOT), new double[]{Double.parseDouble(f[1]), Double.parseDouble(f[2])});
                    } catch (NumberFormatException e) {
                        // the header line
                    }
                }
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException("draft position table " + path, e);
        }
        if (tab.isEmpty()) {
            throw new IllegalStateException("draft position table " + path + ": empty");
        }
        double ma = 0, ml = 0;
        for (double[] v : tab.values()) {
            ma += v[0];
            ml += v[1];
        }
        ma /= tab.size();
        ml /= tab.size();
        for (int j = 0; j < n; j++) {
            final double[] v = tab.get(u.names[j].toLowerCase(Locale.ROOT));
            ata[j] = (float) (v == null ? ma : v[0]);
            alsa[j] = (float) (v == null ? ml : v[1]);
        }
    }

    private static final java.util.Map<String, DraftLateness> BY_UNIVERSE = new java.util.concurrent.ConcurrentHashMap<>();

    /** The stack's draft position table for this universe (read once per universe), or null when the stack has none. */
    static DraftLateness forUniverse(DraftUniverse u) {
        final String p = Stack.file(Stack.DRAFT_POSITION);
        if (p.isEmpty()) {
            return null;
        }
        return BY_UNIVERSE.computeIfAbsent(u.code, k -> {
            final DraftLateness l = new DraftLateness(u, p);
            System.out.println("DRAFT LATENESS: " + u.code + " (" + p + ")");
            return l;
        });
    }

    /** The pick within its pack, 1-based, as scan_draft_position counts it. */
    static int within(int pickIndex, int picksPerPack) {
        return pickIndex % Math.max(picksPerPack, 1) + 1;
    }

    /** {@code out[2i], out[2i+1]}: candidate i's lateness at pick {@code within} (1-based). */
    void candidates(int within, List<Integer> cand, float[] out) {
        for (int i = 0; i < cand.size(); i++) {
            final int c = cand.get(i);
            out[2 * i] = (float) (CAND_ATA_SCALE * (within - ata[c]));
            out[2 * i + 1] = (float) (CAND_ALSA_SCALE * (within - alsa[c]));
        }
    }

    /** {@code out[2r], out[2r+1]}: the timing of passed card {@code c}, last seen at pick {@code lastWithin}. */
    void seen(int c, int lastWithin, float[] out, int r) {
        out[2 * r] = (float) (SEEN_ATA_SCALE * (lastWithin - ata[c]));
        out[2 * r + 1] = (float) (SEEN_ALSA_SCALE * (lastWithin - alsa[c]));
    }
}
