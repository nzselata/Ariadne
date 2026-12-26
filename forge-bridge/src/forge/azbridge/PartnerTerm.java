package forge.azbridge;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * The partner term of a deck's value, as state the shape pass's swap search maintains: for every card with partner
 * classes (the stack's build_partners.tsv), each copy of it in the deck is worth
 * {@code first * ([n >= 1] - first_mean) + more * (max(n - 1, 0) - more_mean)} more, n the DISTINCT partner cards of
 * that class in the deck.
 *
 * <p>Distinct cards, because the measurement counts which cards a deck holds, not their copies; centred on the decks it
 * was measured in, so a card's average value stays its table value. The slopes are measured net of the partners being
 * drawn together, which the pair table values: the two terms add without counting the in-hand synergy twice.
 *
 * <p>The state is the deck's copies per card name, each class's partner count and its owner's copies. A swap's gain
 * touches only the classes the two cards own or belong to, so it is exact without re-summing the deck.
 */
final class PartnerTerm {
    private static volatile List<String[]> loaded;

    /** The stack's table rows (card, members, first, more, first_mean, more_mean), or null when the stack has none. */
    static List<String[]> rows() {
        final String path = Stack.file(Stack.BUILD_PARTNERS);
        if (path.isEmpty()) {
            return null;
        }
        List<String[]> t = loaded;
        if (t == null) {
            synchronized (PartnerTerm.class) {
                if (loaded == null) {
                    final List<String[]> r = new ArrayList<>();
                    try {
                        for (String ln : Files.readAllLines(Paths.get(path), StandardCharsets.UTF_8)) {
                            final String[] f = ln.split("\t", -1);
                            if (ln.isBlank() || ln.startsWith("card\t")) {
                                continue;
                            }
                            if (f.length < 6) {
                                throw new IllegalArgumentException("build_partners row with " + f.length
                                        + " fields (want 6): " + ln);
                            }
                            r.add(f);
                        }
                    } catch (IOException e) {
                        throw new UncheckedIOException("partner table " + path, e);
                    }
                    System.out.println("BUILD PARTNERS: " + path + ", " + r.size() + " partner classes");
                    loaded = r;
                }
                t = loaded;
            }
        }
        return t;
    }

    private final int[] nameOf;          // slot -> distinct card id
    private final int[] owner;           // class -> its card's id
    private final double[] first, more, firstMean, moreMean;
    private final int[][] owns;          // card id -> classes it owns
    private final int[][] memberOf;      // card id -> classes it is a partner in
    private final boolean[][] isMember;  // class -> card id -> partner
    private final int[] copies, count;   // card id -> copies in the deck; class -> distinct partners in the deck

    /** The term over this universe's slots, or null when no class names a card of it. */
    static PartnerTerm of(String[] names, int slots, List<String[]> rows) {
        if (rows == null) {
            return null;
        }
        final Map<String, Integer> id = new HashMap<>();
        final int[] nameOf = new int[slots];
        for (int j = 0; j < slots; j++) {
            final String nm = j < names.length && names[j] != null ? names[j].toLowerCase(Locale.ROOT) : "\u0000slot" + j;
            nameOf[j] = id.computeIfAbsent(nm, k -> id.size());
        }
        final List<String[]> use = new ArrayList<>();
        for (String[] r : rows) {
            if (id.containsKey(r[0].toLowerCase(Locale.ROOT))) {
                use.add(r);
            }
        }
        return use.isEmpty() ? null : new PartnerTerm(nameOf, id, use);
    }

    private PartnerTerm(int[] nameOf, Map<String, Integer> id, List<String[]> rows) {
        this.nameOf = nameOf;
        final int n = rows.size(), cards = id.size();
        owner = new int[n];
        first = new double[n];
        more = new double[n];
        firstMean = new double[n];
        moreMean = new double[n];
        isMember = new boolean[n][cards];
        final List<List<Integer>> ow = new ArrayList<>(), mo = new ArrayList<>();
        for (int k = 0; k < cards; k++) {
            ow.add(new ArrayList<>());
            mo.add(new ArrayList<>());
        }
        for (int c = 0; c < n; c++) {
            final String[] r = rows.get(c);
            owner[c] = id.get(r[0].toLowerCase(Locale.ROOT));
            first[c] = Double.parseDouble(r[2]);
            more[c] = Double.parseDouble(r[3]);
            firstMean[c] = Double.parseDouble(r[4]);
            moreMean[c] = Double.parseDouble(r[5]);
            ow.get(owner[c]).add(c);
            for (String m : r[1].split(";")) {
                final Integer k = m.isEmpty() ? null : id.get(m.toLowerCase(Locale.ROOT));
                // a member outside this universe is never in its decks; a card is never its own partner
                if (k != null && k != owner[c] && !isMember[c][k]) {
                    isMember[c][k] = true;
                    mo.get(k).add(c);
                }
            }
        }
        owns = ow.stream().map(l -> l.stream().mapToInt(Integer::intValue).toArray()).toArray(int[][]::new);
        memberOf = mo.stream().map(l -> l.stream().mapToInt(Integer::intValue).toArray()).toArray(int[][]::new);
        copies = new int[cards];
        count = new int[n];
    }

    private double f(int c, int partners) {
        return first[c] * ((partners >= 1 ? 1 : 0) - firstMean[c]) + more[c] * (Math.max(partners - 1, 0) - moreMean[c]);
    }

    /** Sets the state to {@code deck} (slot indices, a copy per entry). */
    void reset(List<Integer> deck) {
        java.util.Arrays.fill(copies, 0);
        java.util.Arrays.fill(count, 0);
        for (int s : deck) {
            add(nameOf[s]);
        }
    }

    private void add(int k) {
        if (copies[k]++ == 0) {
            for (int c : memberOf[k]) {
                count[c]++;
            }
        }
    }

    private void remove(int k) {
        if (--copies[k] == 0) {
            for (int c : memberOf[k]) {
                count[c]--;
            }
        }
    }

    /** The deck's whole partner term (each class's value times its card's copies). */
    double total() {
        double t = 0;
        for (int c = 0; c < owner.length; c++) {
            t += copies[owner[c]] * f(c, count[c]);
        }
        return t;
    }

    /** The change in the deck's partner term if one copy of slot {@code out} is replaced by one of slot {@code in}. */
    double gain(int out, int in) {
        final int ko = nameOf[out], ki = nameOf[in];
        if (ko == ki) {
            return 0.0;
        }
        double g = 0;
        // the classes the two cards own: their owner's copies change, and the other card may be a partner of them
        for (int c : owns[ko]) {
            final int n1 = count[c] + (isMember[c][ki] && copies[ki] == 0 ? 1 : 0);
            g += (copies[ko] - 1) * f(c, n1) - copies[ko] * f(c, count[c]);
        }
        for (int c : owns[ki]) {
            final int n1 = count[c] - (isMember[c][ko] && copies[ko] == 1 ? 1 : 0);
            g += (copies[ki] + 1) * f(c, n1) - copies[ki] * f(c, count[c]);
        }
        // the classes of other cards: a partner leaves with its last copy, or arrives with its first
        if (copies[ko] == 1) {
            for (int c : memberOf[ko]) {
                if (owner[c] != ki && !(isMember[c][ki] && copies[ki] == 0)) {
                    g += copies[owner[c]] * (f(c, count[c] - 1) - f(c, count[c]));
                }
            }
        }
        if (copies[ki] == 0) {
            for (int c : memberOf[ki]) {
                if (owner[c] != ko && !(isMember[c][ko] && copies[ko] == 1)) {
                    g += copies[owner[c]] * (f(c, count[c] + 1) - f(c, count[c]));
                }
            }
        }
        return g;
    }

    /** Applies the swap {@link #gain} valued. */
    void swap(int out, int in) {
        remove(nameOf[out]);
        add(nameOf[in]);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // THE DRAFTER'S VIEW: a pool, each card a deck card only at its play rate.
    // ---------------------------------------------------------------------------------------------------------------

    /** {@link #f} at a fractional partner count: the first partner's share min(n, 1), the further ones max(n - 1, 0). */
    private double fx(int c, double partners) {
        return first[c] * (Math.min(partners, 1.0) - firstMean[c]) + more[c] * (Math.max(partners - 1.0, 0.0) - moreMean[c]);
    }

    /**
     * A drafting pool's partner state: per card, the chance it is in the deck (min(1, copies x play rate)) and its
     * expected copies there; per class, its expected distinct partners. Built once per pick; {@link #draftGain} reads it
     * for every candidate.
     */
    final class Pool {
        final double[] present, played, partners;

        Pool(float[] counts, float[] play) {
            final int cards = copies.length;
            present = new double[cards];
            played = new double[cards];
            partners = new double[owner.length];
            for (int j = 0; j < nameOf.length && j < counts.length; j++) {
                if (counts[j] > 0) {
                    final int k = nameOf[j];
                    played[k] += counts[j] * play[j];
                    present[k] = Math.min(1.0, played[k]);
                }
            }
            for (int k = 0; k < cards; k++) {
                if (present[k] > 0) {
                    for (int c : memberOf[k]) {
                        partners[c] += present[k];
                    }
                }
            }
        }
    }

    /** The pool state for {@code counts} (per slot) and the builder's play rates {@code play} (per slot). */
    Pool pool(float[] counts, float[] play) {
        return new Pool(counts, play);
    }

    /**
     * *** WHAT A CANDIDATE ADDS TO THE POOL'S PARTNER TERM, IN THE TABLE'S UNIT, AS THE BUILDER WOULD COUNT IT. *** As the
     * drafter's pair synergy is (DraftSynergy), the value given that the candidate is played and the pool's cards are
     * played at their rates: its own classes valued at the pool's expected partners (it is not its own partner), plus,
     * for every pool card whose class it belongs to, that card's expected copies times the class's change when the
     * candidate's presence rises to certain. The same f the builder's swaps maintain, so the drafter takes a partner
     * for the value the builder will credit it with.
     */
    double draftGain(Pool p, int slot) {
        final int k = nameOf[slot];
        double g = 0;
        for (int c : owns[k]) {
            g += fx(c, p.partners[c]);
        }
        final double rise = 1.0 - p.present[k];
        if (rise > 0) {
            for (int c : memberOf[k]) {
                final double w = p.played[owner[c]];
                if (w > 0 && owner[c] != k) {
                    g += w * (fx(c, p.partners[c] + rise) - fx(c, p.partners[c]));
                }
            }
        }
        return g;
    }
}
