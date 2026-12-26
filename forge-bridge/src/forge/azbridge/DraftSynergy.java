package forge.azbridge;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.List;
import java.util.Locale;

/**
 * *** EACH CANDIDATE'S SYNERGY WITH A DRAFTING SEAT'S POOL: THE DRAFTER'S SYNERGY INPUT. ***
 *
 * <p>From the stack's pair tables (tools/pair_values: pair_values.tsv, each pair of commons/uncommons' bonus drawn
 * together beyond each alone, in pp of win rate; pair_rates.tsv, per card its builder play rate and per colour pair how
 * often our decks play it), for candidate c and a pool of counts n:
 * <pre>
 *   syn(c) = SCALE * ( sum_k n_k q_k pair(c, k)  -  f * avg(c, colours) )
 *   avg(c, colours) = sum_k rate(k | colours) pair(c, k)          the partners a typical deck of the colours holds
 *   f = sum_k n_k q_k [k castable in colours] / DECK_SPELLS         how much of a deck the pool already holds
 * </pre>
 * q_k is the builder's play rate (a pool card is a deck card only that often), and colours the pool's two by the one pool
 * rule (DraftRollout.poolPair). *** THE COLOUR AVERAGE IS SUBTRACTED, NOT LEFT IN. *** A card's own value (its wwd, which
 * the drafter already reads) is measured in the decks it usually goes into, so its typical synergy in its colours is
 * already in it; what the per-card value cannot see is how much MORE of a card's partners this pool holds than a
 * typical one. Before the pool has two colours the average has no colours to read, and the term is the pool sum alone.
 *
 * <p>*** ONCE THE POOL HAS TWO COLOURS, A PAIR IS VALUED IN THOSE COLOURS. *** pair_colours.tsv holds, for the pairs
 * our games measured in decks of a colour pair, the pair's value there (its own term measured in those colours); for
 * a two-colour pool both the sum and the colour average read it in place of the pair's row, so the average stays the
 * typical deck's partners valued as the sum values them.
 *
 * <p>*** AND THE CARD'S IN-DECK PARTNERS (the stack's build_partners.tsv, when it holds one). *** A pair is valued when
 * both are drawn; a card whose own effect wants partners in its deck (a tutor's targets, a payoff counting a kind of
 * card) gains from partners never drawn with it. Added in the same unit, pp of win beyond a typical deck, so the number
 * the drafter has learned to read keeps its meaning and only grows more complete: syn(c) += SCALE * 100 *
 * PartnerTerm.draftGain (the table is in the value table's unit, a win share). The builder adds the same term to the
 * same deck sum, so the drafter takes a partner for the value the builder will play it for.
 *
 * <p>The actor computes this once per pick and the draft corpus records it (cand_syn), so the trainer reads exactly
 * what the net was given and there is no second implementation to drift.
 */
final class DraftSynergy {
    /** Spells in a limited deck (40 cards, 17 lands). */
    static final float DECK_SPELLS = 23f;
    /**
     * *** PINNED: THE INPUT'S SPREAD IS ITS LEARNING RATE. *** Under Adam a weight moves about one learning rate per step
     * whatever its gradient's size, so how far an input moves the drafter per step is its spread. This puts the synergy
     * input on the residual column's spread (measured once on real candidates, then fixed, as the residual's scale
     * is): changing it would rescale the input under weights learned on the old one, so a change needs the drafter's
     * syn_proj first layer divided by the same factor (an exact port).
     */
    static final float SCALE = 0.68481f;

    private final int n;
    private final float[] pair;        // (n * n) adj_pp, 0 for a pair the table does not hold
    private final float[][] pairC;     // [colour mask] -> (n * n) pair with that colour pair's rows, null without any
    private final float[] play;        // (n) builder play rate
    private final float[][] avg;       // [colour mask] -> (n) avg(c, colours), null for a mask the rates do not hold
    private final int[] mask;          // (n) colour mask
    final int pairs;
    final int colourPairs;
    /** The stack's partner term over this universe, or null when it has none. */
    final PartnerTerm partners;

    private DraftSynergy(int n, float[] pair, float[][] pairC, float[] play, float[][] avg, int[] mask, int pairs,
            int colourPairs, PartnerTerm partners) {
        this.partners = partners;
        this.n = n;
        this.pair = pair;
        this.pairC = pairC;
        this.colourPairs = colourPairs;
        this.play = play;
        this.avg = avg;
        this.mask = mask;
        this.pairs = pairs;
    }

    /** The tables for this universe's cards, by lower-case name; a name the universe lacks is skipped. */
    static DraftSynergy load(DraftUniverse u, String pairPath, String ratesPath, String coloursPath) {
        final int n = u.size();
        final java.util.Map<String, Integer> at = new java.util.HashMap<>();
        for (int j = 0; j < n; j++) {
            at.put(u.names[j].toLowerCase(Locale.ROOT), j);
        }
        final float[] pair = new float[n * n];
        int pairs = 0;
        for (String[] f : rows(pairPath, "card_a", 3)) {
            final Integer a = at.get(f[0]), b = at.get(f[1]);
            if (a != null && b != null && !a.equals(b)) {
                final float v = Float.parseFloat(f[2]);
                pair[a * n + b] = v;
                pair[b * n + a] = v;
                pairs++;
            }
        }
        final float[][] pairC = new float[32][];
        int colourPairs = 0;
        if (!coloursPath.isEmpty()) {
            for (String[] f : rows(coloursPath, "card_a", 4)) {
                final Integer a = at.get(f[0]), b = at.get(f[1]);
                if (a == null || b == null || a.equals(b)) {
                    continue;
                }
                final int m = mask(f[2], coloursPath);
                if (pairC[m] == null) {
                    pairC[m] = pair.clone();
                }
                final float v = Float.parseFloat(f[3]);
                pairC[m][a * n + b] = v;
                pairC[m][b * n + a] = v;
                colourPairs++;
            }
        }
        final float[] play = new float[n];
        final float[][] rate = new float[32][];
        for (String[] f : rows(ratesPath, "card", 4)) {
            final Integer j = at.get(f[0]);
            if (j == null) {
                continue;
            }
            final int m = mask(f[1], ratesPath);
            if (rate[m] == null) {
                rate[m] = new float[n];
            }
            rate[m][j] = Float.parseFloat(f[2]);
            play[j] = Float.parseFloat(f[3]);
        }
        final float[][] avg = new float[32][];
        for (int m = 0; m < 32; m++) {
            if (rate[m] == null) {
                continue;
            }
            avg[m] = new float[n];
            final float[] pm = pairC[m] != null ? pairC[m] : pair;
            for (int c = 0; c < n; c++) {
                double s = 0;
                for (int k = 0; k < n; k++) {
                    s += rate[m][k] * pm[c * n + k];
                }
                avg[m][c] = (float) s;
            }
        }
        final int[] mask = new int[n];
        for (int j = 0; j < n; j++) {
            mask[j] = DraftRollout.colourMask(u, j);
        }
        return new DraftSynergy(n, pair, pairC, play, avg, mask, pairs, colourPairs,
                PartnerTerm.of(u.names, n, PartnerTerm.rows()));
    }

    private static int mask(String colours, String path) {
        int m = 0;
        for (char c : colours.toCharArray()) {
            final int b = "WUBRG".indexOf(c);
            if (b < 0) {
                throw new IllegalStateException(path + ": colours '" + colours + "'");
            }
            m |= 1 << b;
        }
        return m;
    }

    private static List<String[]> rows(String path, String header, int width) {
        try {
            final List<String[]> out = new java.util.ArrayList<>();
            for (String ln : Files.readAllLines(Paths.get(path))) {
                final String[] f = ln.split("\t");
                if (ln.startsWith("#") || header.equals(f[0])) {
                    continue;
                }
                if (f.length < width) {
                    throw new IllegalStateException(path + ": a row with fewer than " + width + " fields: " + ln);
                }
                f[0] = f[0].toLowerCase(Locale.ROOT);
                if ("card_a".equals(header)) {   // a pair table: both names
                    f[1] = f[1].toLowerCase(Locale.ROOT);
                }
                out.add(f);
            }
            return out;
        } catch (IOException e) {
            throw new UncheckedIOException(path, e);
        }
    }

    /** syn(c) for each candidate (universe indices), into out[0 .. cand.size()). */
    void compute(float[] counts, int colours, List<Integer> cand, float[] out) {
        final float[] a = Integer.bitCount(colours) == 2 ? avg[colours] : null;
        final float[] pm = Integer.bitCount(colours) == 2 && pairC[colours] != null ? pairC[colours] : pair;
        double f = 0;
        if (a != null) {
            for (int k = 0; k < n; k++) {
                if (counts[k] > 0 && (mask[k] & ~colours) == 0) {
                    f += counts[k] * play[k];
                }
            }
            f /= DECK_SPELLS;
        }
        final PartnerTerm.Pool pp = partners == null ? null : partners.pool(counts, play);
        for (int i = 0; i < cand.size(); i++) {
            final int c = cand.get(i);
            double s = pp == null ? 0 : 100.0 * partners.draftGain(pp, c);
            for (int k = 0; k < n; k++) {
                if (counts[k] > 0) {
                    s += counts[k] * play[k] * pm[c * n + k];
                }
            }
            if (a != null) {
                s -= f * a[c];
            }
            out[i] = (float) (SCALE * s);
        }
    }
}
