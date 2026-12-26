package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * The mana base TEACHER and the per-land facts the builders read: a goldfish curve-out of a deck's ACTUAL
 * spells over sampled orders. The twin of {@code tools/mana_solver.py}, which is the reference: the same sampled orders
 * (xorshift64*), turn policy, enumeration order and tie-breaks, and integer totals, so the two agree EXACTLY
 * ({@code tests/test_mana_sim_parity.py}). Change one, change both.
 *
 * <p>THE GOLDFISH (on the play, turns 1..{@link #TURNS}): draw from turn 2; play the land type in hand whose untapped
 * lands then cast the most mana value from the hand, ties to a TAPPED land (it costs nothing this turn), then the least
 * life, then the lowest land type; cast that multiset. Life: a painland 1 when its mana pays a coloured pip, Mana
 * Confluence 1 every tap, a fetch the life its ability costs when played. A fetch is played as ONE basic of a type the
 * deck plays that it can fetch and makes only that colour afterwards: each fetchable type is its own candidate under
 * the rule above, and among equal ones a colour a spell in hand needs that no land on the battlefield makes yet wins,
 * then the lowest colour (no thinning). Hybrid pips are generic, X is 0. DEVOTION: the single-colour pips of the permanents
 * cast on earlier turns; a devotion land (Nykthos) may instead pay its generic cost with other lands and tap for that
 * many mana of one colour ({@link #turnCast}). LAND-TYPE NEEDS: a spell that must enchant a basic land type you
 * control (Chained to the Rocks: a Mountain) is cast only when a land of that type is on the battlefield; a basic is its
 * type, a played fetch the type of the basic it became, any other land none.
 *
 * <p>THE TEACHER: the colour-land mana base maximising total mana spent, by best single-copy swaps from basics in
 * proportion to pips. THE FEATURES of a land: the change in mana spent and in life paid per game when one copy replaces
 * one copy of the teacher's most-played basic (else its most-played land), whether it enters tapped, whether its
 * coloured mana is restricted.
 */
final class ManaSim {
    static final int TURNS = 6;
    static final int DECK = 60;
    static final int PAIN_NONE = 0;
    static final int PAIN_COLOUR = 1;
    static final int PAIN_ALWAYS = 2;
    static final String COLOURS = "WUBRG";
    static final Map<String, Integer> BASICS = Map.of("plains", 0, "island", 1, "swamp", 2, "mountain", 3, "forest", 4);
    /**
     * Per-land feature width: delta spent, delta life (per game, against the curve teacher's base), enters tapped,
     * restricted mana, scry on entering, a painland's coloured pain, every-tap pain, whether it is a fetch.
     */
    static final int FEATS = 8;
    /** The life_cap teacher's life per game over the goldfish turns (mana_solver.LIFE_CAP). */
    static final double LIFE_CAP = 2.0;
    /** The teacher's options, in order (mana_solver.TEACHERS). */
    static final String[] TEACHERS = {"curve", "no_confluence", "life_cap"};

    /** One land's row of the facts table (tools/mana_solver.py facts). */
    static final class Fact {
        int free;
        boolean colourless;
        boolean tapped;
        int pain;
        int fetch;
        boolean fetchTapped;
        /** The life a fetch's ability costs (a KTK fetch 1, Evolving Wilds 0). */
        int fetchLife;
        boolean restricted;
        int scry;
        /** A devotion mana ability's generic cost (Nykthos: 2); 0 = none. */
        int devotion;
        /** A legendary land: a second copy is never played while one is on the battlefield. */
        boolean legendary;
        /** The basic land types (as colours) it gives every land (Urborg: Swamp, so black); 0 = none. */
        int grant;
    }

    static Map<String, Fact> readFacts(Path tsv) throws IOException {
        final Map<String, Fact> out = new HashMap<>();
        final List<String> lines = Files.readAllLines(tsv, StandardCharsets.UTF_8);
        final String[] head = lines.get(0).split("\t", -1);
        final Map<String, Integer> col = new HashMap<>();
        for (int i = 0; i < head.length; i++) {
            col.put(head[i], i);
        }
        for (int k = 1; k < lines.size(); k++) {
            final String[] f = lines.get(k).split("\t", -1);
            if (f.length < head.length) {
                continue;
            }
            final Fact x = new Fact();
            x.free = mask(f[col.get("free")]);
            x.colourless = f[col.get("colourless")].equals("1");
            x.tapped = f[col.get("tapped")].equals("1");
            x.pain = Integer.parseInt(f[col.get("pain")]);
            x.fetch = mask(f[col.get("fetch")]);
            x.fetchTapped = f[col.get("fetch_tapped")].equals("1");
            // a facts table written before fetch_life existed: every fetch paid OLD_FETCH_LIFE (mana_solver's twin)
            x.fetchLife = col.containsKey("fetch_life") && !f[col.get("fetch_life")].isEmpty()
                    ? Integer.parseInt(f[col.get("fetch_life")]) : OLD_FETCH_LIFE;
            x.restricted = f[col.get("restricted")].equals("1");
            x.scry = col.containsKey("scry") ? Integer.parseInt(f[col.get("scry")]) : 0;
            x.devotion = col.containsKey("devotion") && !f[col.get("devotion")].isEmpty()
                    ? Integer.parseInt(f[col.get("devotion")]) : 0;
            x.legendary = col.containsKey("legendary") && f[col.get("legendary")].equals("1");
            x.grant = col.containsKey("grant") ? mask(f[col.get("grant")]) : 0;
            out.put(f[col.get("card")], x);
        }
        return out;
    }

    static int mask(String s) {
        int m = 0;
        for (int i = 0; i < s.length(); i++) {
            final int c = COLOURS.indexOf(s.charAt(i));
            if (c >= 0) {
                m |= 1 << c;
            }
        }
        return m;
    }

    /** A facts table written before fetch_life existed: every fetch paid this much life when played. */
    static final int OLD_FETCH_LIFE = 1;

    /**
     * A land TYPE as the goldfish sees it in one deck. A fetch ({@code fetch}) never reaches the battlefield as itself:
     * played, it becomes ONE basic of a type it can fetch ({@link #fetchedBasic}); its mask is the colours it could
     * become and {@code fetchLife} the life its ability costs.
     */
    static final class Land {
        final int mask;
        final int mana;
        final boolean tapped;
        final int pain;
        final boolean fetch;
        /** Its devotion ability's generic cost; 0 = none. */
        final int devotion;
        /** Legendary: a second copy is never played while one is on the battlefield (the legend rule). */
        final boolean legendary;
        /** The basic land types it is, as a WUBRG bit mask (Plains .. Forest): what a land-type need asks for. */
        final int types;
        final int fetchLife;
        /** The basic land types (as colours) it gives every land while it is on the battlefield (Urborg). */
        final int grant;
        /** LIMITED only: the basic land types (WUBRG mask) whose presence lets it enter untapped -- a checkland's
         *  "enters tapped unless you control a Plains or an Island" (ManaSim.landExtra); 0 = none. */
        final int check;
        /** LIMITED only: it can turn one OTHER mana into one mana of any colour ("{1}, {T}: add one mana of any
         *  colour": Shimmering Grotto, Prophetic Prism); pay() charges the extra mana. */
        final boolean filter;

        Land(int mask, int mana, boolean tapped, int pain, boolean fetch) {
            this(mask, mana, tapped, pain, fetch, 0, false);
        }

        Land(int mask, int mana, boolean tapped, int pain, boolean fetch, int devotion, boolean legendary) {
            this(mask, mana, tapped, pain, fetch, devotion, legendary, 0, 0, 0);
        }

        Land(int mask, int mana, boolean tapped, int pain, boolean fetch, int devotion, boolean legendary, int types,
             int fetchLife, int grant) {
            this(mask, mana, tapped, pain, fetch, devotion, legendary, types, fetchLife, grant, 0, false);
        }

        Land(int mask, int mana, boolean tapped, int pain, boolean fetch, int devotion, boolean legendary, int types,
             int fetchLife, int grant, int check, boolean filter) {
            this.check = check;
            this.filter = filter;
            this.types = types;
            this.mask = mask;
            this.mana = mana;
            this.tapped = tapped;
            this.pain = pain;
            this.fetch = fetch;
            this.devotion = devotion;
            this.legendary = legendary;
            this.fetchLife = fetchLife;
            this.grant = grant;
        }

        /** This land with the limited goldfish's extras (a checkland's types, a filter). */
        Land limited(int check, boolean filter) {
            return new Land(mask, mana, tapped, pain, fetch, devotion, legendary, types, fetchLife, grant, check, filter);
        }

        /** This land entering tapped (a checkland without its type on the battlefield). */
        Land enteringTapped() {
            return new Land(mask, mana, true, pain, fetch, devotion, legendary, types, fetchLife, grant, check, filter);
        }
    }

    /**
     * mana_solver.granted: the first n lands as they actually are -- while a land granting a basic type is among them,
     * every land is that type too and taps for that colour (a land with no mana ability gains one). Pain stays the land's
     * own. Returns {@code field} itself when nothing grants.
     */
    static Land[] granted(Land[] field, int n) {
        int g = 0;
        for (int i = 0; i < n; i++) {
            g |= field[i].grant;
        }
        if (g == 0) {
            return field;
        }
        final Land[] out = new Land[field.length];
        for (int i = 0; i < n; i++) {
            final Land L = field[i];
            out[i] = new Land(L.mask | g, Math.max(L.mana, 1), L.tapped, L.pain, L.fetch, L.devotion, L.legendary,
                    L.types | g, L.fetchLife, L.grant, L.check, L.filter);
        }
        return out;
    }

    /** The basic a fetch becomes, by colour (WUBRG index) and whether it enters tapped: shared, never modified. */
    private static final Land[][] FETCHED = new Land[2][5];

    static {
        for (int t = 0; t < 2; t++) {
            for (int c = 0; c < 5; c++) {
                FETCHED[t][c] = new Land(1 << c, 1, t == 1, PAIN_NONE, false, 0, false, 1 << c, 0, 0);
            }
        }
    }

    /** mana_solver.fetched_basic: that colour only, that basic land type, tapped if the fetch puts it in tapped. */
    static Land fetchedBasic(int c, boolean tapped) {
        return FETCHED[tapped ? 1 : 0][c];
    }

    static Land landOf(Fact f, int basicsMask) {
        if (f.grant != 0) {
            // it is the type it grants: it taps for that colour (plus whatever it makes of its own)
            return new Land(f.free | f.grant, 1, f.tapped, f.pain, false, f.devotion, f.legendary, 0, 0, f.grant);
        }
        if (f.free != 0) {
            return new Land(f.free, 1, f.tapped, f.pain, false, f.devotion, f.legendary);
        }
        if (f.fetch != 0) {
            final int m = f.fetch & basicsMask;
            return new Land(m, m != 0 ? 1 : 0, f.fetchTapped, PAIN_NONE, true, f.devotion, f.legendary, 0, f.fetchLife,
                    0);
        }
        return new Land(0, f.colourless ? 1 : 0, f.tapped, PAIN_NONE, false, f.devotion, f.legendary);
    }

    /** landOf with the land's basic land types: a basic is its own type, a fetch what it can fetch, a land granting a
     *  type that type, others none. */
    static Land landOf(Fact f, int basicsMask, String name) {
        final Land L = landOf(f, basicsMask);
        final Integer b = BASICS.get(name);
        final int types = b != null ? 1 << b : L.fetch ? L.mask : L.grant;
        return new Land(L.mask, L.mana, L.tapped, L.pain, L.fetch, L.devotion, L.legendary, types, L.fetchLife, L.grant);
    }

    /**
     * The basic land types a spell needs on the battlefield to be cast, as a WUBRG bit mask: an Aura whose only legal
     * object is a basic land type you control ("Enchant:Mountain.YouCtrl"). A filter with alternatives, or naming
     * anything but one basic land type, needs nothing (it has other legal objects).
     */
    static int landNeeds(Iterable<String> keywords) {
        int needs = 0;
        for (String k : keywords) {
            if (!k.startsWith("Enchant:")) {
                continue;
            }
            final String filter = k.split(":")[1];
            if (filter.contains(",") || !filter.contains("YouCtrl")) {
                continue;
            }
            final Integer b = BASICS.get(filter.split("[.+]")[0].toLowerCase(java.util.Locale.ROOT));
            if (b != null) {
                needs |= 1 << b;
            }
        }
        return needs;
    }

    /**
     * mana_solver.castable's twin over a deck's spells: the names of those this mana base can NEVER cast -- a colour among
     * its pips that no land of the deck makes (a fetch counts for the deck's basics it can fetch), or a basic land type
     * it needs on the battlefield (landNeeds) that no land of the deck is. Only lands make mana, as in the goldfish.
     *
     * <p>*** A SPELL ITS DECK CANNOT CAST IS NEVER BUILT. *** It sits in hand dead, and the games it is drawn in say
     * nothing about the card (tools/drawn_sets marks such draws and every reader drops them).
     */
    static List<String> uncastable(Spells sp, Map<String, Integer> lands, Map<String, Fact> facts) {
        final int[] ct = manaOf(lands, facts);
        final List<String> out = new ArrayList<>();
        for (int i = 0; i < sp.names.size(); i++) {
            if (missingFor(sp, i, ct) != 0) {
                out.add(sp.names.get(i));
            }
        }
        return out;
    }

    /** The WUBRG bits a mana base lacks for this deck's spells (mana_solver.missing): 0 = it casts every spell. */
    static int missing(Spells sp, Map<String, Integer> lands, Map<String, Fact> facts) {
        final int[] ct = manaOf(lands, facts);
        int out = 0;
        for (int i = 0; i < sp.names.size(); i++) {
            out |= missingFor(sp, i, ct);
        }
        return out;
    }

    private static int missingFor(Spells sp, int i, int[] ct) {
        int need = 0;
        for (int k = 0; k < 5; k++) {
            if (sp.pips[i][k] > 0) {
                need |= 1 << k;
            }
        }
        return (need & ~ct[0]) | (sp.needs[i] & ~ct[1]);
    }

    /**
     * The start base made to cast every spell (mana_solver.make_castable): for each missing bit, in WUBRG order, one copy
     * of the most common basic holding two or more (ties: name order) becomes that basic.
     */
    static TreeMap<String, Integer> makeCastable(Spells sp, TreeMap<String, Integer> start, Map<String, Fact> facts) {
        final TreeMap<String, Integer> base = new TreeMap<>(start);
        for (int c = 0; c < 5; c++) {
            if ((missing(sp, base, facts) >> c & 1) == 0) {
                continue;
            }
            String donor = null;
            for (Map.Entry<String, Integer> e : base.entrySet()) {
                if (BASICS.containsKey(e.getKey()) && e.getValue() >= 2
                        && (donor == null || e.getValue() > base.get(donor))) {
                    donor = e.getKey();
                }
            }
            if (donor == null) {
                break;
            }
            base.put(donor, base.get(donor) - 1);
            base.merge(BASIC_OF[c], 1, Integer::sum);
        }
        return base;
    }

    /** {colours made, basic land types present} of a mana base, as WUBRG masks (mana_solver._mana_of). */
    private static int[] manaOf(Map<String, Integer> lands, Map<String, Fact> facts) {
        int basicsMask = 0;
        for (Map.Entry<String, Integer> b : BASICS.entrySet()) {
            if (lands.getOrDefault(b.getKey(), 0) > 0) {
                basicsMask |= 1 << b.getValue();
            }
        }
        int colours = 0;
        int types = 0;
        for (Map.Entry<String, Integer> e : lands.entrySet()) {
            if (e.getValue() <= 0) {
                continue;
            }
            final Fact f = facts.get(e.getKey());
            if (f == null) {
                throw new IllegalArgumentException("no land fact for " + e.getKey());
            }
            final Land L = landOf(f, basicsMask, e.getKey());
            if (L.mana > 0) {
                colours |= L.mask;
            }
            types |= L.types;
        }
        return new int[]{colours, types};
    }

    /** xorshift64*: mana_solver.Rng's twin. */
    static final class Rng {
        long x;

        Rng(long seed) {
            x = seed * 0x9E3779B97F4A7C15L + 0x632BE59BD9B4E019L;
            if (x == 0) {
                x = 1;
            }
        }

        long next() {
            x ^= x >>> 12;
            x ^= x << 25;
            x ^= x >>> 27;
            return x * 0x2545F4914F6CDD1DL;
        }

        int below(int n) {
            return (int) Long.remainderUnsigned(next() >>> 11, n);
        }
    }

    static int[][] orders(int samples, long seed) {
        return orders(samples, seed, DECK);
    }

    /** Each sample a permutation of 0..size-1 (Fisher-Yates as above): a 40-card limited deck passes 40. */
    static int[][] orders(int samples, long seed, int size) {
        final int[][] out = new int[samples][];
        for (int s = 0; s < samples; s++) {
            final Rng r = new Rng(seed * 1_000_003L + s);
            final int[] p = new int[size];
            for (int i = 0; i < size; i++) {
                p[i] = i;
            }
            for (int i = size - 1; i > 0; i--) {
                final int j = r.below(i + 1);
                final int t = p[i];
                p[i] = p[j];
                p[j] = t;
            }
            out[s] = p;
        }
        return out;
    }

    /** A deck's spells: sorted names, (mana value, pips), copies, and whether each is a permanent (devotion). */
    static final class Spells {
        final List<String> names;
        final int[] mv;
        final int[][] pips;
        final int[] counts;
        final boolean[] perm;
        /** Each spell's land-type needs (landNeeds), 0 for none: cast only when the field has every type in it. */
        final int[] needs;
        final int[] totalPips = new int[5];
        /**
         * turnCast's answers for this deck, keyed on everything turnCast reads (castKey). A pure function of its key, so
         * a cached answer is the computed one: the same small hands and land sets recur across the sampled games and
         * across trial bases a swap apart. Cleared at CAST_CACHE_MAX entries to bound the memory.
         */
        final java.util.concurrent.ConcurrentHashMap<CastKey, Cast> casts = new java.util.concurrent.ConcurrentHashMap<>();

        Spells(TreeMap<String, int[]> costs, Map<String, Integer> copies) {
            names = new ArrayList<>(costs.keySet());
            mv = new int[names.size()];
            pips = new int[names.size()][];
            counts = new int[names.size()];
            perm = new boolean[names.size()];
            needs = new int[names.size()];
            for (int i = 0; i < names.size(); i++) {
                final int[] c = costs.get(names.get(i));
                perm[i] = c.length > 6 && c[6] != 0;
                needs[i] = c.length > 7 ? c[7] : 0;
                mv[i] = c[0];
                pips[i] = new int[]{c[1], c[2], c[3], c[4], c[5]};
                counts[i] = copies.get(names.get(i));
                for (int k = 0; k < 5; k++) {
                    totalPips[k] += counts[i] * pips[i][k];
                }
            }
        }
    }

    /** (mana value, pips WUBRG) of a Forge mana cost: single-colour shards count, other shards generic, X 0. */
    static int[] cost(forge.card.mana.ManaCost mc) {
        final int[] out = new int[6];
        if (mc == null) {
            return out;
        }
        for (forge.card.mana.ManaCostShard sh : mc) {
            if (sh.isMonoColor() && !sh.isOr2Generic() && !sh.isPhyrexian() && !sh.isSnow()) {
                final int c = colourIndex(sh);
                if (c >= 0) {
                    out[1 + c]++;
                    out[0]++;
                    continue;
                }
            }
            if (sh.isOfKind(forge.card.mana.ManaAtom.IS_X)) {
                continue;
            }
            out[0]++;
        }
        out[0] += mc.getGenericCost();
        return out;
    }

    /** {@link #cost(forge.card.mana.ManaCost)} and a seventh entry: 1 if the spell is a permanent (devotion counts it). */
    static int[] cost(forge.card.mana.ManaCost mc, boolean permanent) {
        final int[] c = cost(mc);
        final int[] out = java.util.Arrays.copyOf(c, 7);
        out[6] = permanent ? 1 : 0;
        return out;
    }

    private static int colourIndex(forge.card.mana.ManaCostShard sh) {
        if (sh == forge.card.mana.ManaCostShard.WHITE) {
            return 0;
        }
        if (sh == forge.card.mana.ManaCostShard.BLUE) {
            return 1;
        }
        if (sh == forge.card.mana.ManaCostShard.BLACK) {
            return 2;
        }
        if (sh == forge.card.mana.ManaCostShard.RED) {
            return 3;
        }
        if (sh == forge.card.mana.ManaCostShard.GREEN) {
            return 4;
        }
        return -1;
    }

    // ------------------------------------------------------------------------------------------------ the goldfish

    /** The least life to pay a cost with these untapped lands, or -1 if they cannot. */
    static int pay(Land[] lands, int nLands, int[] pips, int mv) {
        int supply = 0;
        for (int i = 0; i < nLands; i++) {
            supply += lands[i].mana;
        }
        if (mv > supply) {
            return -1;
        }
        int nNeed = 0;
        for (int c = 0; c < 5; c++) {
            nNeed += pips[c];
        }
        final int[] need = new int[nNeed];
        int k = 0;
        for (int c = 0; c < 5; c++) {
            for (int q = 0; q < pips[c]; q++) {
                need[k++] = c;
            }
        }
        final int[] best = {Integer.MAX_VALUE};
        payRec(lands, nLands, need, mv, 0, 0, 0, best, 0);
        return best[0] == Integer.MAX_VALUE ? -1 : best[0];
    }

    /** filt: the pips a filter land paid so far; each takes one more mana from the rest (only a limited goldfish's
     *  lands filter, so the constructed path never takes that branch). */
    private static void payRec(Land[] lands, int n, int[] need, int mv, int k, long used, int life, int[] best,
                               int filt) {
        if (life >= best[0]) {
            return;
        }
        if (k == need.length) {
            int free = 0;
            int pained = 0;
            for (int i = 0; i < n; i++) {
                if ((used >> i & 1L) == 0 && lands[i].mana != 0) {
                    if (lands[i].pain == PAIN_ALWAYS) {
                        pained++;
                    } else {
                        free++;
                    }
                }
            }
            final int g = mv - need.length + filt;
            if (g > free + pained) {
                return;
            }
            final int total = life + Math.max(0, g - free);
            if (total < best[0]) {
                best[0] = total;
            }
            return;
        }
        final int c = need[k];
        for (int i = 0; i < n; i++) {
            if ((used >> i & 1L) != 0) {
                continue;
            }
            final boolean makes = lands[i].mana != 0 && (lands[i].mask >> c & 1) != 0;
            if (makes) {
                payRec(lands, n, need, mv, k + 1, used | 1L << i, life
                        + (lands[i].pain == PAIN_COLOUR || lands[i].pain == PAIN_ALWAYS ? 1 : 0), best, filt);
            } else if (lands[i].filter) {
                payRec(lands, n, need, mv, k + 1, used | 1L << i, life, best, filt + 1);
            }
        }
    }

    /** A turn's casts: {mana spent, life, chosen copies per spell type}. */
    static final class Cast {
        int mv;
        int life;
        int[] chosen;
    }

    /** fieldTypes: the basic land types on the battlefield (a spell with unmet land-type needs is not cast). */
    static Cast bestCast(Land[] lands, int nLands, int[] hand, Spells sp, int fieldTypes) {
        int nTypes = 0;
        final int[] types = new int[hand.length];
        for (int t = 0; t < hand.length; t++) {
            if (hand[t] > 0) {
                types[nTypes++] = t;
            }
        }
        int cap = 0;
        for (int i = 0; i < nLands; i++) {
            cap += lands[i].mana;
        }
        final Cast best = new Cast();
        best.chosen = new int[hand.length];
        castRec(lands, nLands, hand, sp, types, nTypes, 0, 0, new int[5], new int[hand.length], cap, best, fieldTypes, 0);
        return best;
    }

    /** bestCast on top of what this turn already cast ({@code mv0}, {@code pips0}): the lands must pay both, and the
     *  returned mv includes mv0; nothing more castable returns mv0 and no copies. */
    static Cast bestCastFrom(Land[] lands, int nLands, int[] hand, Spells sp, int fieldTypes, int mv0, int[] pips0) {
        int nTypes = 0;
        final int[] types = new int[hand.length];
        for (int t = 0; t < hand.length; t++) {
            if (hand[t] > 0) {
                types[nTypes++] = t;
            }
        }
        int cap = 0;
        for (int i = 0; i < nLands; i++) {
            cap += lands[i].mana;
        }
        final Cast best = new Cast();
        best.mv = mv0;
        best.chosen = new int[hand.length];
        castRec(lands, nLands, hand, sp, types, nTypes, 0, mv0, pips0.clone(), new int[hand.length], cap, best,
                fieldTypes, mv0);
        return best;
    }

    private static void castRec(Land[] lands, int nLands, int[] hand, Spells sp, int[] types, int nTypes, int i, int mv,
                                int[] pips, int[] chosen, int cap, Cast best, int fieldTypes, int mv0) {
        if (i == nTypes) {
            if (mv == mv0) {
                return;
            }
            final int life = pay(lands, nLands, pips, mv);
            if (life < 0) {
                return;
            }
            if (mv > best.mv || (mv == best.mv && life < best.life)) {
                best.mv = mv;
                best.life = life;
                System.arraycopy(chosen, 0, best.chosen, 0, chosen.length);
            }
            return;
        }
        final int t = types[i];
        final int top = (sp.needs[t] & ~fieldTypes) != 0 ? 0 : hand[t];
        for (int q = 0; q <= top; q++) {
            if (mv + q * sp.mv[t] > cap) {
                break;
            }
            chosen[t] = q;
            final int[] p = new int[5];
            for (int c = 0; c < 5; c++) {
                p[c] = pips[c] + q * sp.pips[t][c];
            }
            castRec(lands, nLands, hand, sp, types, nTypes, i + 1, mv + q * sp.mv[t], p, chosen, cap, best, fieldTypes,
                    mv0);
        }
        chosen[t] = 0;
    }

    /**
     * bestCast with the field's first devotion land also tried ACTIVATED (mana_solver.turn_cast): for each colour whose
     * devotion D is at least its cost + 2 (else tapping it and the lands paying the cost does as well), and each set of
     * `cost` other mana lands paying it in index order, those lands are replaced by D single lands of that colour --
     * capped at the hand's total mana value, past which more mana pays nothing more. Strictly better casts only (more
     * mana, or as much for less life; every-tap pain on a land paying the cost counts).
     */
    static Cast turnCast(Land[] field0, int n, int[] hand, Spells sp, int[] dev) {
        final Land[] field = granted(field0, n);
        final CastKey key = castKey(field, n, hand, dev);
        final Cast hit = sp.casts.get(key);
        if (hit != null) {
            return hit;
        }
        final Cast c = turnCastComputed(field, n, hand, sp, dev);
        if (sp.casts.size() >= CAST_CACHE_MAX) {
            sp.casts.clear();
        }
        sp.casts.putIfAbsent(key, c);
        return c;
    }

    static final int CAST_CACHE_MAX = 200_000;

    /** A turnCast question as an int key; the returned Cast is shared, so no caller may modify one. */
    static final class CastKey {
        final int[] a;
        final int h;

        CastKey(int[] a) {
            this.a = a;
            this.h = java.util.Arrays.hashCode(a);
        }

        @Override
        public int hashCode() {
            return h;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof CastKey k && k.h == h && java.util.Arrays.equals(k.a, a);
        }
    }

    /**
     * Everything turnCast reads: each field land IN ORDER (the devotion activation tries its payers in field order, and
     * the first strictly better combination wins) by the fields bestCast, pay and the activation read -- colour mask,
     * mana, pain, devotion cost, basic land types; tapped, fetch and legendary only steer goldfish, never the cast -- then
     * the hand, then
     * the devotion counts only when a devotion land that makes mana is on the field (otherwise they are never read).
     */
    static CastKey castKey(Land[] field, int n, int[] hand, int[] dev) {
        boolean devRead = false;
        for (int i = 0; i < n; i++) {
            devRead |= field[i].devotion > 0 && field[i].mana != 0;
        }
        final int[] a = new int[1 + n + hand.length + (devRead ? 5 : 0)];
        a[0] = n;
        for (int i = 0; i < n; i++) {
            final Land L = field[i];
            a[1 + i] = L.mask | L.mana << 5 | L.pain << 8 | L.devotion << 10 | L.types << 20 | (L.filter ? 1 << 27 : 0);
        }
        System.arraycopy(hand, 0, a, 1 + n, hand.length);
        if (devRead) {
            System.arraycopy(dev, 0, a, 1 + n + hand.length, 5);
        }
        return new CastKey(a);
    }

    static Cast turnCastComputed(Land[] field, int n, int[] hand, Spells sp, int[] dev) {
        // the basic land types on the battlefield: from the field itself, also when the devotion activation below
        // stands its payers in for single-colour mana (they are still on the battlefield)
        int fieldTypes = 0;
        for (int i = 0; i < n; i++) {
            fieldTypes |= field[i].types;
        }
        Cast best = bestCast(field, n, hand, sp, fieldTypes);
        int idx = -1;
        for (int i = 0; i < n; i++) {
            if (field[i].devotion > 0 && field[i].mana != 0) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            return best;
        }
        final int g = field[idx].devotion;
        final int[] others = new int[n];
        int nO = 0;
        for (int i = 0; i < n; i++) {
            if (i != idx && field[i].mana != 0) {
                others[nO++] = i;
            }
        }
        int cap = 0;
        for (int t = 0; t < hand.length; t++) {
            cap += sp.mv[t] * hand[t];
        }
        if (g > nO) {
            return best;
        }
        for (int c = 0; c < 5; c++) {
            final int d = Math.min(dev[c], cap);
            if (d < g + 2) {
                continue;
            }
            final int[] combo = new int[g];
            for (int k = 0; k < g; k++) {
                combo[k] = k;
            }
            while (true) {
                final boolean[] gone = new boolean[n];
                gone[idx] = true;
                int extra = 0;
                for (int k = 0; k < g; k++) {
                    gone[others[combo[k]]] = true;
                    extra += field[others[combo[k]]].pain == PAIN_ALWAYS ? 1 : 0;
                }
                final Land[] lands = new Land[n - 1 - g + d];
                int m = 0;
                for (int i = 0; i < n; i++) {
                    if (!gone[i]) {
                        lands[m++] = field[i];
                    }
                }
                final Land single = new Land(1 << c, 1, false, PAIN_NONE, false);
                for (int q = 0; q < d; q++) {
                    lands[m++] = single;
                }
                final Cast x = bestCast(lands, m, hand, sp, fieldTypes);
                if (x.mv > best.mv || (x.mv == best.mv && x.life + extra < best.life)) {
                    x.life += extra;
                    best = x;
                }
                // the next combination in lexicographic order (itertools.combinations)
                int k = g - 1;
                while (k >= 0 && combo[k] == nO - g + k) {
                    k--;
                }
                if (k < 0) {
                    break;
                }
                combo[k]++;
                for (int j = k + 1; j < g; j++) {
                    combo[j] = combo[j - 1] + 1;
                }
            }
        }
        return best;
    }

    /**
     * One sampled game: {mana spent, life paid}. deck[i] < nLandTypes is a land type, else spell type + nLandTypes.
     * Devotion: the single-colour pips of the permanents cast on earlier turns.
     */
    static int[] goldfish(int[] deck, Land[] landTypes, Spells sp, int[] order) {
        return goldfish(deck, landTypes, sp, order, null, null, null);
    }

    /**
     * *** THE LIMITED GOLDFISH. NO PYTHON TWIN: this is the only implementation. *** (A Python port checked an earlier
     * version exact and was removed.) {@code ld} null: every turn exactly as above, the path tools/mana_solver.py is held
     * to. With a LimitedDeck:
     * - an X spell is left out of the turn's main cast, so it never displaces a spell without X, then cast with the mana
     *   left (in type order) at X >= 1, the first one taking every mana still left;
     * - a drawing spell draws on resolving (-1 = X), the cards joining the hand at once: their spells are cast with the
     *   mana left this turn on top of what is cast, a drawn land played if no land was;
     * - a MANA SOURCE spell (a tap-for-mana creature or artifact, from its script) is a source once cast: an artifact
     *   at once (the turn's casts are searched again with it), a creature from the next turn (summoning sickness), Arbor
     *   Elf only while a Forest is out;
     * - a checkland enters tapped unless a land of its types is on the battlefield; a filter land or rock (Shimmering
     *   Grotto, Prophetic Prism) turns one other mana into any colour;
     * - a 0-cost spell is cast for free.
     * castBy (TURNS x types): the copies of each type cast by the end of each turn; handEnd: in hand after the last turn.
     * Nothing here reads what a card is worth.
     */
    static int[] goldfish(int[] deck, Land[] landTypes, Spells sp, int[] order, LimitedDeck ld, int[][] castBy,
                          int[] handEnd) {
        return goldfish(deck, landTypes, sp, order, ld, castBy, handEnd, null);
    }

    /** As above; landsBy (TURNS x land types, limited only): the copies of each land type on the battlefield at the end of
     *  each turn, for a land valued by being in play (a utility land's rider, limitedPerSample). null: not kept. */
    static int[] goldfish(int[] deck, Land[] landTypes, Spells sp, int[] order, LimitedDeck ld, int[][] castBy,
                          int[] handEnd, int[][] landsBy) {
        return goldfish(deck, landTypes, sp, order, ld, castBy, handEnd, landsBy, null, TURNS, 7, null);
    }

    /** As above, for {@code turns} turns (castBy and landsBy that many rows); track (2 x turns): per turn, the mana spent by
     *  its end (cumulative) and the cards seen by its end (the joint search, jointPerSample). null: not kept. */
    static int[] goldfish(int[] deck, Land[] landTypes, Spells sp, int[] order, LimitedDeck ld, int[][] castBy,
                          int[] handEnd, int[][] landsBy, int[][] track, int turns) {
        return goldfish(deck, landTypes, sp, order, ld, castBy, handEnd, landsBy, track, turns, 7, null);
    }

    /**
     * As above, with the opening hand's size and the cards drawn at the start of each turn ({@code drawsAt}, one per
     * turn; null: none on turn 1 and one on every later turn, the goldfish's own rule): a recorded game replayed
     * (replay: the hand the game kept after its mulligans, the draws it made, on the play or the draw).
     */
    static int[] goldfish(int[] deck, Land[] landTypes, Spells sp, int[] order, LimitedDeck ld, int[][] castBy,
                          int[] handEnd, int[][] landsBy, int[][] track, int turns, int handSize, int[] drawsAt) {
        final boolean limited = ld != null;
        final int[] castN = new int[sp.mv.length];
        final int[] dev = new int[5];
        final int nL = landTypes.length;
        final int[] handL = new int[nL];
        final int[] handS = new int[sp.mv.length];
        for (int i = 0; i < handSize; i++) {
            final int c = deck[order[i]];
            if (c < nL) {
                handL[c]++;
            } else {
                handS[c - nL]++;
            }
        }
        int nxt = handSize;
        // limited: lands plus mana sources, one land a turn and every source a deck can cast
        final Land[] field = new Land[limited ? turns + 1 + deck.length : turns + 1];
        final TurnState ts = limited ? new TurnState(field.length) : null;
        if (ts != null && landsBy != null) {
            ts.onField = new int[nL];
        }
        int nField = 0;
        int spent = 0;
        int life = 0;
        for (int turn = 1; turn <= turns; turn++) {
            final int nDraw = drawsAt == null ? (turn > 1 ? 1 : 0) : drawsAt[turn - 1];
            for (int q = 0; q < nDraw; q++) {
                final int c = deck[order[nxt++]];
                if (c < nL) {
                    handL[c]++;
                } else {
                    handS[c - nL]++;
                }
            }
            if (limited) {
                nField = ts.wakeSources(field, nField);
            }
            final int[] handMain = limited ? mainHand(handS, ld.xs) : handS;
            int bestLt = -1;
            Land bestPlaced = null;
            boolean bestWant = false;
            Cast bestCast = null;
            int bestLife = 0;
            // the colours a spell in hand needs that no land on the battlefield makes yet: a fetch's tie-break
            int made = 0;
            int fieldTypes = 0;
            final Land[] asIs = granted(field, nField);
            for (int i = 0; i < nField; i++) {
                if (asIs[i].mana != 0) {
                    made |= asIs[i].mask;
                }
                fieldTypes |= asIs[i].types;
            }
            int wanted = 0;
            for (int t = 0; t < handS.length; t++) {
                if (handS[t] > 0) {
                    for (int col = 0; col < 5; col++) {
                        if (sp.pips[t][col] > 0) {
                            wanted |= 1 << col;
                        }
                    }
                }
            }
            wanted &= ~made;
            for (int lt = 0; lt < nL; lt++) {
                if (handL[lt] == 0) {
                    continue;
                }
                final Land L = landTypes[lt];
                if (L.legendary && onField(field, nField, L)) {
                    continue;
                }
                // *** A FETCH IS PLAYED AS ONE BASIC, NOT AS A LAND OF EVERY COLOUR IT COULD FETCH. *** Each colour it
                // can fetch is its own candidate (colours ascending); the one placed makes only that colour afterwards.
                final boolean split = L.fetch && L.mask != 0;
                for (int col = split ? 0 : -1; col < (split ? 5 : 0); col++) {
                    if (split && (L.mask >> col & 1) == 0) {
                        continue;
                    }
                    Land P = split ? fetchedBasic(col, L.tapped) : L;
                    if (L.check != 0 && (fieldTypes & L.check) == 0 && !P.tapped) {
                        P = L.enteringTapped();          // a checkland without its type on the battlefield
                    }
                    int n = nField;
                    if (!P.tapped) {
                        field[n++] = P;
                    }
                    final Cast c = turnCast(field, n, handMain, sp, dev);
                    final int lf = c.life + (L.fetch ? L.fetchLife : 0);
                    final boolean want = split && (wanted >> col & 1) != 0;
                    // key (mv, tapped, -life, -lt, want, -colour): larger is better; lt and colour ascending, so a
                    // later equal key never wins
                    final boolean bt = bestCast != null && bestPlaced.tapped;
                    if (bestCast == null || c.mv > bestCast.mv
                            || (c.mv == bestCast.mv && P.tapped && !bt)
                            || (c.mv == bestCast.mv && P.tapped == bt && lf < bestLife)
                            || (c.mv == bestCast.mv && P.tapped == bt && lf == bestLife && lt == bestLt
                                && want && !bestWant)) {
                        bestLt = lt;
                        bestPlaced = P;
                        bestWant = want;
                        bestCast = c;
                        bestLife = lf;
                    }
                }
            }
            final Cast c;
            final int lf;
            int nAvail = nField;
            if (bestLt < 0) {
                c = turnCast(field, nField, handMain, sp, dev);
                lf = c.life;
            } else {
                c = bestCast;
                lf = bestLife;
                handL[bestLt]--;
                field[nField++] = bestPlaced;
                if (ts != null && ts.onField != null) {
                    ts.onField[bestLt]++;
                }
                if (!bestPlaced.tapped) {
                    nAvail = nField;
                }
            }
            for (int t = 0; t < handS.length; t++) {
                handS[t] -= c.chosen[t];
                castN[t] += c.chosen[t];
                if (sp.perm[t]) {
                    for (int col = 0; col < 5; col++) {
                        dev[col] += c.chosen[t] * sp.pips[t][col];
                    }
                }
            }
            spent += c.mv;
            life += lf;
            if (limited) {
                // the turn's untapped mana: the field less a land that entered tapped this turn
                ts.nAvail = 0;
                for (int i = 0; i < nAvail; i++) {
                    ts.avail[ts.nAvail++] = field[i];
                }
                ts.nField = nField;
                ts.nxt = nxt;
                ts.landPlayed = bestLt >= 0;
                ts.spent = spent;
                limitedRest(deck, landTypes, sp, order, ld, c.chosen, field, handL, handS, castN, dev, ts);
                nxt = ts.nxt;
                nField = ts.nField;
                spent = ts.spent;
            }
            if (castBy != null) {
                System.arraycopy(castN, 0, castBy[turn - 1], 0, castN.length);
            }
            if (track != null) {
                track[0][turn - 1] = spent;
                track[1][turn - 1] = nxt;
            }
            if (landsBy != null && ts != null) {
                System.arraycopy(ts.onField, 0, landsBy[turn - 1], 0, nL);
            }
        }
        if (handEnd != null) {
            System.arraycopy(handS, 0, handEnd, 0, handS.length);
        }
        return new int[]{spent, life, nxt};
    }

    /** A limited game's state across a turn's casts: the untapped mana, the field size, the next card, whether a land
     *  was played, the mana spent, and the creature sources waiting out their summoning sickness. */
    private static final class TurnState {
        final Land[] avail;
        int nAvail;
        int nField;
        int nxt;
        boolean landPlayed;
        int spent;
        /** copies of each land type put onto the battlefield so far (goldfish's landsBy); null when not kept */
        int[] onField;
        final List<Land> sick = new ArrayList<>();
        final List<Integer> sickNeed = new ArrayList<>();

        TurnState(int cap) {
            avail = new Land[cap];
        }

        /** At the start of a turn: the creature sources cast before it join the field (Arbor Elf only with a Forest). */
        int wakeSources(Land[] field, int nField) {
            if (sick.isEmpty()) {
                return nField;
            }
            int types = 0;
            final Land[] g = granted(field, nField);
            for (int i = 0; i < nField; i++) {
                types |= g[i].types;
            }
            for (int i = 0; i < sick.size(); ) {
                final int need = sickNeed.get(i);
                if (need == 0 || (types & need) != 0) {
                    field[nField++] = sick.remove(i);
                    sickNeed.remove(i);
                } else {
                    i++;
                }
            }
            return nField;
        }
    }

    private static int[] mainHand(int[] handS, boolean[] xs) {
        final int[] h = handS.clone();
        for (int t = 0; t < h.length; t++) {
            if (xs[t]) {
                h[t] = 0;
            }
        }
        return h;
    }

    /** {@code q} copies of spell type t were just cast: a source among them joins the mana now (an artifact) or next
     *  turn (a creature). True when mana was added this turn. */
    private static boolean addSources(LimitedDeck ld, int t, int q, Land[] field, TurnState ts) {
        if (ld.src[t] == null || q == 0) {
            return false;
        }
        for (int k = 0; k < q; k++) {
            if (ld.sick[t]) {
                ts.sick.add(ld.src[t]);
                ts.sickNeed.add(ld.srcNeed[t]);
            } else {
                field[ts.nField++] = ld.src[t];
                ts.avail[ts.nAvail++] = ld.src[t];
            }
        }
        return !ld.sick[t];
    }

    /**
     * The rest of a limited turn after its main cast: sources the main cast made, then draws, then what they bring
     * cast with the mana left, then the X spells; repeat while anything drew or added mana; then the 0-cost spells.
     */
    private static void limitedRest(int[] deck, Land[] landTypes, Spells sp, int[] order, LimitedDeck ld, int[] chosen,
                                    Land[] field, int[] handL, int[] handS, int[] castN, int[] dev, TurnState ts) {
        final int nL = landTypes.length;
        int comMv = 0;
        final int[] comP = new int[5];
        int pending = 0;
        boolean mana = false;
        for (int t = 0; t < chosen.length; t++) {
            comMv += sp.mv[t] * chosen[t];
            for (int c = 0; c < 5; c++) {
                comP[c] += sp.pips[t][c] * chosen[t];
            }
            if (ld.draws[t] > 0) {
                pending += ld.draws[t] * chosen[t];
            }
            mana |= addSources(ld, t, chosen[t], field, ts);
        }
        while (true) {
            while (pending > 0 && ts.nxt < order.length) {
                final int c = deck[order[ts.nxt++]];
                pending--;
                if (c >= nL) {
                    handS[c - nL]++;
                    continue;
                }
                Land L = landTypes[c];
                if (ts.landPlayed || (L.legendary && onField(field, ts.nField, L))) {
                    handL[c]++;
                    continue;
                }
                if (L.check != 0 && !L.tapped) {
                    int types = 0;
                    final Land[] g = granted(field, ts.nField);
                    for (int i = 0; i < ts.nField; i++) {
                        types |= g[i].types;
                    }
                    if ((types & L.check) == 0) {
                        L = L.enteringTapped();
                    }
                }
                ts.landPlayed = true;
                field[ts.nField++] = L;
                if (ts.onField != null) {
                    ts.onField[c]++;
                }
                if (!L.tapped) {
                    ts.avail[ts.nAvail++] = L;
                    mana = true;
                }
            }
            pending = 0;
            mana = false;
            final int na = ts.nAvail;
            final Land[] g = granted(ts.avail, na);
            int ft = 0;
            for (int i = 0; i < na; i++) {
                ft |= g[i].types;
            }
            final Cast c2 = bestCastFrom(g, na, mainHand(handS, ld.xs), sp, ft, comMv, comP);
            for (int t = 0; t < handS.length; t++) {
                final int q = c2.chosen[t];
                if (q == 0) {
                    continue;
                }
                cast(sp, t, q, handS, castN, dev);
                if (ld.draws[t] > 0) {
                    pending += ld.draws[t] * q;
                }
                for (int col = 0; col < 5; col++) {
                    comP[col] += sp.pips[t][col] * q;
                }
                mana |= addSources(ld, t, q, field, ts);
            }
            ts.spent += c2.mv - comMv;
            comMv = c2.mv;
            if (pending > 0 || mana) {
                continue;
            }
            // X spells with the mana left, each at X >= 1, never in place of the spells above
            final int[] xcast = new int[64];
            int nx = 0;
            for (int t = 0; t < handS.length; t++) {
                if (!ld.xs[t]) {
                    continue;
                }
                for (int k = 0; k < handS[t] && nx < xcast.length; k++) {
                    final int[] p = comP.clone();
                    for (int col = 0; col < 5; col++) {
                        p[col] += sp.pips[t][col];
                    }
                    if (pay(g, na, p, comMv + sp.mv[t] + 1) < 0) {
                        break;
                    }
                    comMv += sp.mv[t] + 1;
                    System.arraycopy(p, 0, comP, 0, 5);
                    xcast[nx++] = t;
                }
            }
            if (nx == 0) {
                break;
            }
            int extra = 0;
            while (pay(g, na, comP, comMv + extra + 1) >= 0) {
                extra++;
            }
            comMv += extra;
            for (int k = 0; k < nx; k++) {
                final int t = xcast[k];
                final int x = 1 + (k == 0 ? extra : 0);
                cast(sp, t, 1, handS, castN, dev);
                ts.spent += sp.mv[t] + x;
                pending += ld.draws[t] < 0 ? x : ld.draws[t];
                mana |= addSources(ld, t, 1, field, ts);
            }
            if (pending == 0 && !mana) {
                break;
            }
        }
        // a 0-cost spell (Ornithopter) costs nothing: the cast search above only takes casts that spend mana
        for (int t = 0; t < handS.length; t++) {
            if (handS[t] > 0 && sp.mv[t] == 0 && !ld.xs[t]) {
                final int q = handS[t];
                cast(sp, t, q, handS, castN, dev);
                addSources(ld, t, q, field, ts);
            }
        }
    }

    private static void cast(Spells sp, int t, int q, int[] handS, int[] castN, int[] dev) {
        handS[t] -= q;
        castN[t] += q;
        if (sp.perm[t]) {
            for (int col = 0; col < 5; col++) {
                dev[col] += q * sp.pips[t][col];
            }
        }
    }

    /** A deck's limited cast profile over the sampled orders: per spell type, the mean copies cast by the end of each
     *  turn (TURNS x types) and in hand after the last turn, and the mean mana spent. */
    static final class Profile {
        final double[][] castBy;
        final double[] handEnd;
        final double spent;

        Profile(double[][] castBy, double[] handEnd, double spent) {
            this.castBy = castBy;
            this.handEnd = handEnd;
            this.spent = spent;
        }
    }

    static Profile limitedProfile(LimitedDeck ld, TreeMap<String, Integer> lands, Map<String, Fact> facts,
                                  int[][] orders) {
        final Spells sp = ld.sp;
        final Object[] lay = limitedLayout(ld, canonicalSlots(lands), facts, orders);
        final int[] deck = (int[]) lay[0];
        final Land[] types = (Land[]) lay[1];
        final int n = sp.mv.length;
        final double[][] castBy = new double[TURNS][n];
        final double[] handEnd = new double[n];
        long spent = 0;
        final int[][] cb = new int[TURNS][n];
        final int[] he = new int[n];
        for (int[] o : orders) {
            spent += goldfish(deck, types, sp, o, ld, cb, he)[0];
            for (int t = 0; t < TURNS; t++) {
                for (int j = 0; j < n; j++) {
                    castBy[t][j] += cb[t][j];
                }
            }
            for (int j = 0; j < n; j++) {
                handEnd[j] += he[j];
            }
        }
        final double m = Math.max(1, orders.length);
        for (double[] row : castBy) {
            for (int j = 0; j < n; j++) {
                row[j] /= m;
            }
        }
        for (int j = 0; j < n; j++) {
            handEnd[j] /= m;
        }
        return new Profile(castBy, handEnd, spent / m);
    }

    /** {deck as card types, the land types} for these land positions (lands first, in slot order, then each spell
     *  type's copies), each land with its limited extras. */
    static Object[] limitedLayout(LimitedDeck ld, List<String> slots, Map<String, Fact> facts, int[][] orders) {
        final List<String> names = new ArrayList<>(new java.util.TreeSet<>(slots));
        final int bm = basicsMask(names);
        final Land[] types = new Land[names.size()];
        for (int i = 0; i < names.size(); i++) {
            final Fact f = facts.get(names.get(i));
            if (f == null) {
                throw new IllegalArgumentException("no land fact for " + names.get(i));
            }
            types[i] = landOf(f, bm, names.get(i));
            final int[] ex = ld.landExtra.get(names.get(i));
            if (ex != null) {
                types[i] = types[i].limited(ex[0], ex[1] != 0);
            }
        }
        int size = slots.size();
        for (int q : ld.sp.counts) {
            size += q;
        }
        final int[] deck = new int[size];
        int k = 0;
        for (String n : slots) {
            deck[k++] = names.indexOf(n);
        }
        for (int j = 0; j < ld.sp.counts.length; j++) {
            for (int q = 0; q < ld.sp.counts[j]; q++) {
                deck[k++] = names.size() + j;
            }
        }
        if (orders.length > 0 && orders[0].length != size) {
            throw new IllegalArgumentException("deck has " + size + " cards, the orders " + orders[0].length);
        }
        return new Object[]{deck, types};
    }

    /** A limited land layout already played: its slots, per game the value cast and how many cards it drew. */
    record LimitedPlayed(List<String> slots, double[] val, int[] seen) {
    }

    /**
     * Per game, the value cast averaged over turns 1..TURNS ({@code worth} per spell type) and how many cards of the
     * order it drew -- a game takes both from the first known layout it cannot tell apart from this one (the same basic
     * types, and none of the positions where the two differ among the cards IT drew: draw spells see past REACH) and is
     * played otherwise (perSample's rule).
     */
    static LimitedPlayed limitedPerSample(LimitedDeck ld, List<String> slots, Map<String, Fact> facts, int[][] orders,
                                          double[] worth, List<LimitedPlayed> known) {
        final Object[] lay = limitedLayout(ld, slots, facts, orders);
        final int[] deck = (int[]) lay[0];
        final Land[] types = (Land[]) lay[1];
        final int bm = basicsMask(new java.util.TreeSet<>(slots));
        final int nk = known == null ? 0 : known.size();
        final int[][] diff = new int[nk][];
        for (int b = 0; b < nk; b++) {
            final List<String> ks = known.get(b).slots();
            if (ks.size() == slots.size() && basicsMask(new java.util.TreeSet<>(ks)) == bm) {
                diff[b] = java.util.stream.IntStream.range(0, slots.size()).filter(x -> !ks.get(x).equals(slots.get(x)))
                        .toArray();
            }
        }
        final int n = ld.sp.mv.length;
        final double[] val = new double[orders.length];
        final int[] seen = new int[orders.length];
        final int[][] cb = new int[TURNS][n];
        // a utility land earns its rider for every turn it is on the battlefield, as a spell earns its worth for every
        // turn after it is cast: the same units, so the swap test weighs the rider against the spells its colours cost
        final List<String> typeNames = new ArrayList<>(new java.util.TreeSet<>(slots));
        final double[] landRider = new double[typeNames.size()];
        boolean anyRider = false;
        for (int i = 0; i < landRider.length; i++) {
            landRider[i] = ld.rider.getOrDefault(typeNames.get(i), 0.0);
            anyRider |= landRider[i] > 0;
        }
        final int[][] lb = anyRider ? new int[TURNS][landRider.length] : null;
        for (int i = 0; i < orders.length; i++) {
            final int[] o = orders[i];
            int src = -1;
            for (int b = 0; b < nk && src < 0; b++) {
                if (diff[b] != null && !seesAny(o, diff[b], known.get(b).seen()[i])) {
                    src = b;
                }
            }
            if (src >= 0) {
                val[i] = known.get(src).val()[i];
                seen[i] = known.get(src).seen()[i];
                continue;
            }
            seen[i] = goldfish(deck, types, ld.sp, o, ld, cb, null, lb)[2];
            double v = 0;
            for (int t = 0; t < TURNS; t++) {
                for (int j = 0; j < n; j++) {
                    v += cb[t][j] * worth[j];
                }
                if (lb != null) {
                    for (int k = 0; k < landRider.length; k++) {
                        v += lb[t][k] * landRider[k];
                    }
                }
            }
            val[i] = v / TURNS;
        }
        return new LimitedPlayed(slots, val, seen);
    }

    /**
     * The joint search's score of one sampled game, in pp of win (tools/joint_weights fits cardPP and reach on our own
     * games, replayed by this goldfish). The goldfish plays {@code reach.length} turns; turn t counts at reach[t], the
     * share of our games that reached it, because ours end and the goldfish's do not. Per turn: cardPP times the
     * per-cast value (tools/cast_value) of the copies cast that turn; plus each pair of different spells both seen by
     * the end of turn {@code pairTurns} (pair, pp; the stack's pair table, measured by that turn); plus a utility land's
     * rider per turn on the battlefield in the card unit; plus, for a turn on which nothing is cast, that turn's empty
     * weight (pp, card-blind: having a play on a turn, not owning a cheap card). *** NOTHING FOR MANA SPENT (user's
     * rule): beyond an empty turn, curve counts only as castability -- a card still in hand when the game ends, or cast
     * late, scores less. *** A per-mana term credits
     * whatever spends the mana, a weak 1-drop or a trick cast into an empty board as much as a good card. Indexed by the
     * union deck's spell types. A deck's constant (its pair centre) is the caller's: a known game's value is reused
     * across decks, so it must not hold a term that differs between them while the game does not.
     */
    static final class JointScore {
        final double cardPP;
        final double[] reach;
        final double[] castVal;
        final double[][] pair;
        final int pairTurns;
        /** Per turn, what a turn on which nothing is cast costs (pp; an older joint_weights table), at the turn's reach. */
        final double[] empty;

        JointScore(double cardPP, double[] reach, double[] castVal, double[][] pair, int pairTurns, double[] empty) {
            if (pairTurns < 1 || pairTurns > reach.length || empty.length != reach.length) {
                throw new IllegalArgumentException("reach for " + reach.length + " turns, pairs by turn " + pairTurns);
            }
            this.cardPP = cardPP;
            this.reach = reach;
            this.castVal = castVal;
            this.pair = pair;
            this.pairTurns = pairTurns;
            this.empty = empty;
        }

        int turns() {
            return reach.length;
        }
    }

    /**
     * jointPerSample's deck: {@code landSlots} (land names, one per copy) then {@code spellTypes} (one union spell type per
     * copy). The slot key is the land names followed by "#type" per spell, so known games compare across spell swaps as
     * across land swaps (a game takes a known layout's value when it drew none of the positions where they differ).
     */
    static List<String> jointSlots(List<String> landSlots, int[] spellTypes) {
        final List<String> out = new ArrayList<>(landSlots);
        for (int s : spellTypes) {
            out.add("#" + s);
        }
        return out;
    }

    /** Per game, the JointScore value of the deck {@code landSlots} + {@code spellTypes} (jointSlots), and the cards each
     *  game drew; known: layouts already played (limitedPerSample's reuse rule). */
    static LimitedPlayed jointPerSample(LimitedDeck ld, List<String> landSlots, int[] spellTypes, Map<String, Fact> facts,
                                        int[][] orders, JointScore js, List<LimitedPlayed> known) {
        return jointPerSample(ld, landSlots, spellTypes, facts, orders, js, known, null);
    }

    /** As above; castsOut (per spell type), when given: the copies cast by the last turn, summed over the games played
     *  here (not those taken from a known layout). */
    static LimitedPlayed jointPerSample(LimitedDeck ld, List<String> landSlots, int[] spellTypes, Map<String, Fact> facts,
                                        int[][] orders, JointScore js, List<LimitedPlayed> known, double[] castsOut) {
        return jointPerSample(ld, landSlots, spellTypes, facts, orders, js, known, castsOut, null);
    }

    /** As above; castsByTurn ([turn][spell type]), when given: the copies cast on each turn, summed over the games played
     *  here (a diagnostic: NetBuilder's jointtrace). */
    static LimitedPlayed jointPerSample(LimitedDeck ld, List<String> landSlots, int[] spellTypes, Map<String, Fact> facts,
                                        int[][] orders, JointScore js, List<LimitedPlayed> known, double[] castsOut,
                                        double[][] castsByTurn) {
        final List<String> slots = jointSlots(landSlots, spellTypes);
        final List<String> names = new ArrayList<>(new java.util.TreeSet<>(landSlots));
        final int bm = basicsMask(names);
        final Land[] types = new Land[names.size()];
        for (int i = 0; i < names.size(); i++) {
            final Fact f = facts.get(names.get(i));
            if (f == null) {
                throw new IllegalArgumentException("no land fact for " + names.get(i));
            }
            types[i] = landOf(f, bm, names.get(i));
            final int[] ex = ld.landExtra.get(names.get(i));
            if (ex != null) {
                types[i] = types[i].limited(ex[0], ex[1] != 0);
            }
        }
        final int[] deck = new int[slots.size()];
        for (int k = 0; k < landSlots.size(); k++) {
            deck[k] = names.indexOf(landSlots.get(k));
        }
        for (int k = 0; k < spellTypes.length; k++) {
            deck[landSlots.size() + k] = names.size() + spellTypes[k];
        }
        if (orders.length > 0 && orders[0].length != deck.length) {
            throw new IllegalArgumentException("deck has " + deck.length + " cards, the orders " + orders[0].length);
        }
        final int nk = known == null ? 0 : known.size();
        final int[][] diff = new int[nk][];
        for (int b = 0; b < nk; b++) {
            final List<String> ks = known.get(b).slots();
            if (ks.size() == slots.size()
                    && basicsMask(new java.util.TreeSet<>(ks.subList(0, landSlots.size()))) == bm) {
                diff[b] = java.util.stream.IntStream.range(0, slots.size()).filter(x -> !ks.get(x).equals(slots.get(x)))
                        .toArray();
            }
        }
        final int n = ld.sp.mv.length;
        final double[] rider = new double[names.size()];
        boolean anyRider = false;
        for (int i = 0; i < rider.length; i++) {
            rider[i] = ld.rider.getOrDefault(names.get(i), 0.0);
            anyRider |= rider[i] > 0;
        }
        final int H = js.turns();
        final int[][] cb = new int[H][n];
        final int[][] lb = anyRider ? new int[H][rider.length] : null;
        final int[][] tr = new int[2][H];
        final double[] val = new double[orders.length];
        final int[] seen = new int[orders.length];
        final boolean[] drawnType = new boolean[n];
        final int[] drawnList = new int[n];
        for (int i = 0; i < orders.length; i++) {
            final int[] o = orders[i];
            int src = -1;
            for (int b = 0; b < nk && src < 0; b++) {
                if (diff[b] != null && !seesAny(o, diff[b], known.get(b).seen()[i])) {
                    src = b;
                }
            }
            if (src >= 0) {
                val[i] = known.get(src).val()[i];
                seen[i] = known.get(src).seen()[i];
                continue;
            }
            seen[i] = goldfish(deck, types, ld.sp, o, ld, cb, null, lb, tr, H)[2];
            if (castsOut != null) {
                for (int j = 0; j < n; j++) {
                    castsOut[j] += cb[H - 1][j];
                }
            }
            if (castsByTurn != null) {
                for (int t = 0; t < H; t++) {
                    for (int j = 0; j < n; j++) {
                        castsByTurn[t][j] += cb[t][j] - (t > 0 ? cb[t - 1][j] : 0);
                    }
                }
            }
            double v = 0;
            for (int t = 0; t < H; t++) {
                double c = 0;
                boolean any = false;
                for (int j = 0; j < n; j++) {
                    final int cast = cb[t][j] - (t > 0 ? cb[t - 1][j] : 0);
                    if (cast != 0) {
                        c += cast * js.castVal[j];
                        any = true;
                    }
                }
                if (!any) {
                    v += js.reach[t] * js.empty[t];
                }
                if (lb != null) {
                    for (int k = 0; k < rider.length; k++) {
                        c += lb[t][k] * rider[k] / TURNS;
                    }
                }
                v += js.reach[t] * js.cardPP * c;
            }
            int nd = 0;
            for (int k = 0; k < tr[1][js.pairTurns - 1]; k++) {
                final int c = deck[o[k]] - names.size();
                if (c >= 0 && !drawnType[c]) {
                    drawnType[c] = true;
                    drawnList[nd++] = c;
                }
            }
            for (int a = 0; a < nd; a++) {
                final double[] row = js.pair[drawnList[a]];
                for (int b = a + 1; b < nd; b++) {
                    v += row[drawnList[b]];
                }
                drawnType[drawnList[a]] = false;
            }
            val[i] = v;
        }
        return new LimitedPlayed(slots, val, seen);
    }

    /** Does this order deal any of these positions among its first {@code upTo} cards? */
    static boolean seesAny(int[] order, int[] positions, int upTo) {
        for (int k = 0; k < upTo; k++) {
            for (int x : positions) {
                if (order[k] == x) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * A limited deck as the goldfish takes it, keyed by lower-case name: its spells' costs and copies, what each draws,
     * whether it has X, the mana source it becomes once cast (null: none) and whether that source is summoning sick
     * (a creature) or needs a basic land type out (Arbor Elf); and for its lands (and any land it may be given), a
     * checkland's types and whether it filters (landExtra).
     */
    static final class LimitedDeck {
        final Spells sp;
        final int[] draws;
        final boolean[] xs;
        final Land[] src;
        final boolean[] sick;
        final int[] srcNeed;
        final Map<String, int[]> landExtra = new HashMap<>();
        /** the pool's utility lands (isUtilityLand) */
        final java.util.Set<String> utility = new java.util.HashSet<>();
        /** a utility land's rider (setRiders): what being on the battlefield is worth beyond its mana; none: 0 */
        final Map<String, Double> rider = new HashMap<>();

        LimitedDeck(Map<forge.item.PaperCard, Integer> spells, Iterable<forge.item.PaperCard> lands) {
            final TreeMap<String, int[]> costs = new TreeMap<>();
            final TreeMap<String, Integer> copies = new TreeMap<>();
            final Map<String, forge.item.PaperCard> byName = new HashMap<>();
            for (Map.Entry<forge.item.PaperCard, Integer> e : spells.entrySet()) {
                final forge.item.PaperCard pc = e.getKey();
                final String n = pc.getName().toLowerCase(java.util.Locale.ROOT);
                costs.put(n, cost(pc.getRules().getManaCost(), pc.getRules().getType().isPermanent()));
                copies.merge(n, e.getValue(), Integer::sum);
                byName.put(n, pc);
            }
            sp = new Spells(costs, copies);
            final int n = sp.names.size();
            draws = new int[n];
            xs = new boolean[n];
            src = new Land[n];
            sick = new boolean[n];
            srcNeed = new int[n];
            for (int j = 0; j < n; j++) {
                final forge.item.PaperCard pc = byName.get(sp.names.get(j));
                final forge.card.mana.ManaCost mc = pc.getRules().getManaCost();
                xs[j] = mc != null && mc.countX() > 0;
                draws[j] = drawsOf(pc.getRules().getMainPart(), xs[j]);
                final int[] need = new int[1];
                src[j] = sourceOf(pc.getRules().getMainPart(), need);
                sick[j] = src[j] != null && pc.getRules().getType().isCreature();
                srcNeed[j] = need[0];
            }
            for (forge.item.PaperCard pc : lands) {
                final int[] ex = landExtra(pc.getRules().getMainPart());
                if (ex[0] != 0 || ex[1] != 0) {
                    landExtra.put(pc.getName().toLowerCase(java.util.Locale.ROOT), ex);
                }
                if (isUtilityLand(pc.getRules().getMainPart())) {
                    utility.add(pc.getName().toLowerCase(java.util.Locale.ROOT));
                }
            }
        }
    }

    /**
     * *** THE ONE LAND RULE (NetBuilder.liveLandGroup and solveLimited). *** A land making coloured mana is placeable
     * only when the deck's spells use every colour it makes ({@code used}: their colour identity, activation costs
     * included); a land that fetches a basic only in a deck of two or more colours. {@code makes}: a basic's colour, else
     * the land's colour identity (0 for a colourless or any-colour land, which is always placeable). Spells using no
     * colour leave every land placeable.
     */
    static boolean landLive(int makes, boolean fetchesBasic, int used) {
        if (used == 0) {
            return true;
        }
        if (makes != 0 && (makes & ~used) != 0) {
            return false;
        }
        return !fetchesBasic || Integer.bitCount(used) >= 2;
    }

    /** landLive for cards: the lands among {@code basicsAndPool} the spells' colour identities allow. */
    static java.util.Set<String> liveLands(Iterable<forge.item.PaperCard> spells, Iterable<forge.item.PaperCard> pool) {
        int used = 0;
        for (forge.item.PaperCard pc : spells) {
            used |= pc.getRules().getColorIdentity().getColor() & 0x1f;
        }
        final java.util.Set<String> out = new java.util.HashSet<>();
        for (int b = 0; b < 5; b++) {
            if (landLive(1 << b, false, used)) {
                out.add(BASIC_OF[b]);
            }
        }
        for (forge.item.PaperCard pc : pool) {
            boolean fetch = false;
            final int id = pc.getRules().getColorIdentity().getColor() & 0x1f;
            if (id == 0) {
                for (String ab : pc.getRules().getMainPart().getAbilities()) {
                    fetch |= ab.contains("ChangeZone") && ab.contains("Origin$ Library") && ab.contains("Land.Basic");
                }
            }
            if (landLive(id, fetch, used)) {
                out.add(pc.getName().toLowerCase(java.util.Locale.ROOT));
            }
        }
        return out;
    }

    /** WUBRG mask of the basic land types named in a "Island.YouCtrl,Swamp.YouCtrl" list. */
    private static int basicTypes(String list) {
        int m = 0;
        for (String part : list.split(",")) {
            final String t = part.trim().replace(".YouCtrl", "").toLowerCase(java.util.Locale.ROOT);
            for (int c = 0; c < 5; c++) {
                if (t.equals(BASIC_OF[c])) {
                    m |= 1 << c;
                }
            }
        }
        return m;
    }

    /**
     * {checkland types, filters (1/0)} of a land, from its script: a replacement that taps it on entering unless a land
     * of the named basic types is present ("ConditionPresent$ Island.YouCtrl,Swamp.YouCtrl | ConditionCompare$ EQ0");
     * a mana ability costing {1} and the tap that makes coloured mana (Shimmering Grotto).
     */
    static int[] landExtra(forge.card.ICardFace face) {
        final Map<String, String> sv = new HashMap<>();
        for (Map.Entry<String, String> e : face.getVariables()) {
            sv.put(e.getKey(), e.getValue());
        }
        int check = 0;
        for (String r : face.getReplacements()) {
            final Map<String, String> p = params(r);
            final Map<String, String> q = params(sv.getOrDefault(p.getOrDefault("ReplaceWith", ""), ""));
            if ("Tap".equals(q.get("DB")) && "EQ0".equals(q.get("ConditionCompare")) && q.containsKey("ConditionPresent")) {
                check |= basicTypes(q.get("ConditionPresent"));
            }
        }
        boolean filter = false;
        for (String a : face.getAbilities()) {
            final Map<String, String> p = params(a);
            if ("Mana".equals(p.get("AB")) && "1 T".equals(p.get("Cost")) && producedMask(p.get("Produced")) != 0) {
                filter = true;
            }
        }
        return new int[]{check, filter ? 1 : 0};
    }

    /**
     * A UTILITY LAND: an activated ability that is neither a mana ability nor a basic-land fetch (Gargoyle Castle's
     * token, Buried Ruin's return). A fetch (Evolving Wilds) or a filter (Shimmering Grotto) is a mana land the goldfish
     * already plays for its mana, so it never gets a rider: crediting it as well would count its mana twice.
     */
    static boolean isUtilityLand(forge.card.ICardFace face) {
        for (String a : face.getAbilities()) {
            final Map<String, String> p = params(a);
            final String ab = p.get("AB");
            if (ab == null || "Mana".equals(ab)) {
                continue;
            }
            if ("ChangeZone".equals(ab) && "Library".equals(p.get("Origin"))
                    && p.getOrDefault("ChangeType", "").contains("Land.Basic")) {
                continue;
            }
            return true;
        }
        return false;
    }

    private static final String[] BASIC_NAMES = {"plains", "island", "swamp", "mountain", "forest"};

    /**
     * {@code cur} with one copy of {@code land} in place of the basic whose loss its per-game value cast suffers least
     * (the solve's own measure, on the same deals: limitedPerSample of each one-basic swap), never a basic whose loss
     * leaves a spell uncastable when {@code cur} casts them all; null when every basic is such a one.
     */
    static TreeMap<String, Integer> withUtility(LimitedDeck ld, TreeMap<String, Integer> cur, String land,
                                                Map<String, Fact> facts, int[][] orders, double[] worth) {
        final boolean keepCastable = missing(ld.sp, cur, facts) == 0;
        final List<String> curSlots = canonicalSlots(cur);
        final LimitedPlayed curPer = limitedPerSample(ld, curSlots, facts, orders, worth, null);
        TreeMap<String, Integer> best = null;
        double bestV = Double.NEGATIVE_INFINITY;
        for (String out : new ArrayList<>(cur.keySet())) {
            if (!BASICS.containsKey(out)) {
                continue;
            }
            final TreeMap<String, Integer> trial = new TreeMap<>(cur);
            if (trial.merge(out, -1, Integer::sum) == 0) {
                trial.remove(out);
            }
            trial.merge(land, 1, Integer::sum);
            if (keepCastable && missing(ld.sp, trial, facts) != 0) {
                continue;
            }
            final double[] v = limitedPerSample(ld, swapSlots(curSlots, out, land), facts, orders, worth,
                    List.of(curPer)).val();
            double s = 0;
            for (double x : v) {
                s += x;
            }
            if (s > bestV) {
                bestV = s;
                best = trial;
            }
        }
        return best;
    }

    /**
     * *** A UTILITY LAND'S RIDER = ITS VALUE IN THE SOLVE'S TABLE LESS THE BASICS' MEAN, FLOORED AT 0. *** The goldfish
     * already plays the land for its mana; the rider is only what it adds beyond being a land, so the table's own basics
     * are the baseline, and a land no better than a basic (most utility lands) gets 0 and stays out unless its mana
     * helps. A table without all five basics carries no land values: no riders, the solve as before.
     */
    static void setRiders(LimitedDeck ld, Map<String, Double> table) {
        double base = 0;
        for (String b : BASIC_NAMES) {
            final Double v = table.get(b);
            if (v == null) {
                return;
            }
            base += v / BASIC_NAMES.length;
        }
        for (String n : ld.utility) {
            final Double v = table.get(n);
            if (v != null && v > base) {
                ld.rider.put(n, v - base);
            }
        }
    }

    private static int producedMask(String prod) {
        if (prod == null) {
            return 0;
        }
        int m = 0;
        for (String tok : prod.trim().split("\\s+")) {
            if (tok.equals("Any")) {
                m |= 0x1f;
            } else if (tok.length() == 1 && COLOURS.indexOf(tok.charAt(0)) >= 0) {
                m |= 1 << COLOURS.indexOf(tok.charAt(0));
            }
        }
        return m;
    }

    /**
     * The mana source a permanent spell becomes, from its script (null: none): a mana ability paid by the tap alone
     * ("AB$ Mana | Cost$ T | Produced$ G | Amount$ 2"; "C" colourless, "Any" every colour) -- unrestricted mana only;
     * else a {1},{T} any-colour ability, a filter (Prophetic Prism); else Arbor Elf's untap of a Forest, a green source
     * while a Forest is out ({@code need[0]}: those basic types).
     */
    static Land sourceOf(forge.card.ICardFace face, int[] need) {
        Land filter = null;
        Land untap = null;
        for (String a : face.getAbilities()) {
            final Map<String, String> p = params(a);
            if ("Mana".equals(p.get("AB")) && !p.containsKey("RestrictValid")) {
                final String cost = p.getOrDefault("Cost", "");
                final int mask = producedMask(p.get("Produced"));
                if (cost.equals("T")) {
                    final String amt = p.getOrDefault("Amount", "1");
                    final int mana = amt.matches("\\d+") ? Integer.parseInt(amt) : 1;
                    return new Land(mask, mana, false, PAIN_NONE, false);
                }
                if (cost.equals("1 T") && mask != 0) {
                    filter = new Land(0, 0, false, PAIN_NONE, false).limited(0, true);
                }
            } else if ("Untap".equals(p.get("AB")) && "T".equals(p.get("Cost")) && p.containsKey("ValidTgts")) {
                final int t = basicTypes(p.get("ValidTgts"));
                if (Integer.bitCount(t) == 1) {
                    untap = new Land(t, 1, false, PAIN_NONE, false);
                    need[0] = t;
                }
            }
        }
        if (filter != null) {
            need[0] = 0;
            return filter;
        }
        return untap;
    }

    /**
     * *** THE LIMITED MANA SOLVE (the stack's mana_worth.tsv). *** The constructed teacher's search (solve): basics in
     * proportion to the pips, made castable, then the best strictly better single-copy swap until none helps (out in
     * name order, in in candidate order) -- judged by what a limited deck is judged by here: the value of the spells the
     * limited goldfish CASTS, averaged over turns 1..TURNS ({@code worth}: per spell type, already floored). A spell that
     * stays in hand counts nothing, so the value table must be win-when-CAST: win-when-drawn already charges a card for
     * the games it rotted in hand. Candidates: the basics of the deck's colours and the pool's own non-basic lands (at
     * most the copies the pool holds) that make one of them or filter -- each in {@code allowed} (landLive: a dual
     * needs both of its colours in the deck) and with a fact. Deterministic: fixed orders, strict improvements only.
     */
    static TreeMap<String, Integer> solveLimited(LimitedDeck ld, int nLands, Map<String, Fact> facts, int[][] orders,
                                                 double[] worth, Map<String, Integer> poolLands,
                                                 java.util.Set<String> allowed, int maxIters) {
        final List<String> cand = new ArrayList<>();
        for (int c = 0; c < 5; c++) {
            if (ld.sp.totalPips[c] > 0 && facts.containsKey(BASIC_OF[c]) && allowed.contains(BASIC_OF[c])) {
                cand.add(BASIC_OF[c]);
            }
        }
        int deckCols = 0;
        for (int c = 0; c < 5; c++) {
            deckCols |= ld.sp.totalPips[c] > 0 ? 1 << c : 0;
        }
        for (String n : new java.util.TreeSet<>(poolLands.keySet())) {
            final Fact f = facts.get(n);
            final int[] ex = ld.landExtra.get(n);
            if (f != null && !BASICS.containsKey(n) && allowed.contains(n)
                    && (((f.free | f.fetch) & deckCols) != 0 || (ex != null && ex[1] != 0)
                        || ld.rider.getOrDefault(n, 0.0) > 0)) {
                cand.add(n);
            }
        }
        java.util.Collections.sort(cand);
        // *** A SWAP IS JUDGED ON ITS BASE'S DEALS *** (solve): the incoming land takes the outgoing land's position, so
        // every sampled order deals the same hand but for that card, and a game that never drew it is the same game
        TreeMap<String, Integer> cur = makeCastable(ld.sp, startBase(ld.sp, nLands), facts);
        final boolean keepCastable = missing(ld.sp, cur, facts) == 0;
        List<String> curSlots = canonicalSlots(cur);
        LimitedPlayed curPer = limitedPerSample(ld, curSlots, facts, orders, worth, null);
        Map<String, LimitedPlayed> prev = new HashMap<>();
        for (int it = 0; it < maxIters; it++) {
            final Map<String, LimitedPlayed> played = new HashMap<>();
            TreeMap<String, Integer> top = null;
            LimitedPlayed topPer = null;
            double topGain = 0;
            for (String out : new ArrayList<>(cur.keySet())) {
                for (String in : cand) {
                    if (in.equals(out)
                            || (!BASICS.containsKey(in) && cur.getOrDefault(in, 0) >= poolLands.getOrDefault(in, 0))) {
                        continue;
                    }
                    final TreeMap<String, Integer> trial = new TreeMap<>(cur);
                    if (trial.merge(out, -1, Integer::sum) == 0) {
                        trial.remove(out);
                    }
                    trial.merge(in, 1, Integer::sum);
                    if (keepCastable && missing(ld.sp, trial, facts) != 0) {
                        continue;
                    }
                    final String key = out + '\t' + in;
                    final List<LimitedPlayed> kn = new ArrayList<>(2);
                    kn.add(curPer);
                    if (prev.containsKey(key)) {
                        kn.add(prev.get(key));
                    }
                    final LimitedPlayed tp = limitedPerSample(ld, swapSlots(curSlots, out, in), facts, orders, worth, kn);
                    played.put(key, tp);
                    final double gain = clearsNoise(tp.val(), curPer.val());
                    if (gain > topGain) {
                        topGain = gain;
                        top = trial;
                        topPer = tp;
                    }
                }
            }
            if (top == null) {
                break;
            }
            cur = top;
            curSlots = topPer.slots();
            curPer = topPer;
            prev = played;
        }
        return cur;
    }

    /** the z a swap's paired per-game gain must clear (solveLimited). A round tries few
     *  swaps (2 for a two-colour deck of basics), so a higher bar mostly stops the climb one near-tie short. */
    static final double LIMITED_MANA_Z = 2;

    /**
     * *** A SWAP IS TAKEN ONLY WHEN ITS GAIN CLEARS ITS OWN NOISE. *** The trial and its base play the same deals, so each
     * game gives a paired difference (0 for a game that never drew the swapped land); the swap's mean gain counts only
     * when it is above LIMITED_MANA_Z standard errors. A swap that changes nothing real (a land that only reorders the
     * goldfish's tie-breaks between land types) otherwise wins on luck among the ~10 tried each round. Returns the mean
     * gain, or 0 when it does not clear. Every game the same gain (se 0) clears when that gain is positive.
     */
    static double clearsNoise(double[] trial, double[] base) {
        return clearsNoise(trial, base, LIMITED_MANA_Z);
    }

    /** clearsNoise against the bar {@code z}. */
    static double clearsNoise(double[] trial, double[] base, double z) {
        final int n = trial.length;
        double m = 0;
        for (int i = 0; i < n; i++) {
            m += trial[i] - base[i];
        }
        m /= n;
        if (m <= 0) {
            return 0;
        }
        double ss = 0;
        for (int i = 0; i < n; i++) {
            final double d = trial[i] - base[i] - m;
            ss += d * d;
        }
        final double se = n > 1 ? Math.sqrt(ss / (n - 1) / n) : 0;
        return se == 0 || m / se > z ? m : 0;
    }

    private static double sum(double[] x) {
        double s = 0;
        for (double v : x) {
            s += v;
        }
        return s;
    }

    /** The value the limited goldfish casts with these lands, averaged over turns 1..TURNS and the orders. */
    static double limitedValue(LimitedDeck ld, TreeMap<String, Integer> lands, Map<String, Fact> facts, int[][] orders,
                               double[] worth) {
        final Profile pr = limitedProfile(ld, lands, facts, orders);
        double v = 0;
        for (int t = 0; t < TURNS; t++) {
            for (int j = 0; j < worth.length; j++) {
                v += pr.castBy[t][j] * worth[j];
            }
        }
        return v / TURNS;
    }

    /**
     * Cards a card draws for its caster on resolving, from its Forge script: the first SP$ ability's chain, or a permanent's enters trigger's chain. A Draw counts when it draws
     * for us (Defined$ You, no Defined, or a target player: the goldfish targets itself) with no condition; NumCards$ a
     * number (default 1), a Count$Compare's else branch, or X when the cost has X (-1). Anything else draws nothing.
     */
    static int drawsOf(forge.card.ICardFace face, boolean paidX) {
        final Map<String, String> sv = new HashMap<>();
        for (Map.Entry<String, String> e : face.getVariables()) {
            sv.put(e.getKey(), e.getValue());
        }
        final List<String> roots = new ArrayList<>();
        for (String a : face.getAbilities()) {
            if (a.startsWith("SP$")) {
                roots.add(a);
                break;
            }
        }
        for (String t : face.getTriggers()) {
            final Map<String, String> p = params(t);
            if ("ChangesZone".equals(p.get("Mode")) && "Battlefield".equals(p.get("Destination"))
                    && "Card.Self".equals(p.get("ValidCard")) && sv.containsKey(p.get("Execute"))) {
                roots.add(sv.get(p.get("Execute")));
            }
        }
        int n = 0;
        boolean x = false;
        for (String r : roots) {
            final java.util.Set<String> seen = new java.util.HashSet<>();
            while (r != null) {
                final Map<String, String> p = params(r);
                final String api = p.containsKey("SP") ? p.get("SP") : p.get("DB");
                boolean cond = false;
                for (String key : p.keySet()) {
                    cond |= key.startsWith("Condition");
                }
                if ("Draw".equals(api) && !cond) {
                    final String d = p.get("Defined");
                    if (d == null || d.equals("You")) {
                        final String k = p.getOrDefault("NumCards", "1");
                        final String cmp = sv.getOrDefault(k, "");
                        if (k.matches("\\d+")) {
                            n += Integer.parseInt(k);
                        } else if (cmp.startsWith("Count$Compare")) {
                            final String[] tail = cmp.substring(cmp.lastIndexOf(' ') + 1).split("\\.");
                            n += tail[tail.length - 1].matches("\\d+") ? Integer.parseInt(tail[tail.length - 1]) : 0;
                        } else if (k.equals("X") && paidX) {
                            x = true;
                        }
                    }
                }
                final String nxt = p.get("SubAbility");
                if (nxt == null || !seen.add(nxt)) {
                    break;
                }
                r = sv.get(nxt);
            }
        }
        return x ? -1 : n;
    }

    private static Map<String, String> params(String text) {
        final Map<String, String> out = new HashMap<>();
        for (String part : text.split("\\|")) {
            final int i = part.indexOf('$');
            if (i > 0) {
                out.put(part.substring(0, i).trim(), part.substring(i + 1).trim());
            }
        }
        return out;
    }

    private static boolean onField(Land[] field, int n, Land L) {
        for (int i = 0; i < n; i++) {
            if (field[i] == L) {
                return true;
            }
        }
        return false;
    }

    /** {total mana spent, total life paid} over the orders for this mana base (land name -> copies), its lands in
     *  their canonical positions. */
    static long[] evaluate(Spells sp, TreeMap<String, Integer> lands, Map<String, Fact> facts, int[][] orders) {
        return evaluate(sp, canonicalSlots(lands), facts, orders);
    }

    /** The lands in their land positions: by name, copies consecutive (mana_solver.canonical_slots). */
    static List<String> canonicalSlots(TreeMap<String, Integer> lands) {
        final List<String> out = new ArrayList<>();
        for (Map.Entry<String, Integer> e : lands.entrySet()) {
            for (int q = 0; q < e.getValue(); q++) {
                out.add(e.getKey());
            }
        }
        return out;
    }

    /**
     * {@code slots} with its LAST copy of {@code out} replaced by {@code in}, in that position (mana_solver.swap_slots).
     * *** A SWAP MUST BE JUDGED ON THE SAME DEALS AS ITS BASE. *** Rebuilt from counts, a deck with one copy changed lays
     * its lands out anew, every later land shifts a position, and each sampled order deals different hands.
     */
    static List<String> swapSlots(List<String> slots, String out, String in) {
        final List<String> r = new ArrayList<>(slots);
        r.set(r.lastIndexOf(out), in);
        return r;
    }

    /** {total mana spent, total life paid} with each land at its position in {@code slots} (mana_solver.Deck.evaluate). */
    static long[] evaluate(Spells sp, List<String> slots, Map<String, Fact> facts, int[][] orders) {
        return totals(perSample(sp, slots, facts, orders, null));
    }

    /** A land layout already played: its slots and its per-game {spent, life}. */
    record Played(List<String> slots, int[][] per) {
    }

    /** The cards a goldfish game sees: the opening hand and one draw on each later turn. */
    static final int REACH = 7 + TURNS - 1;

    static long[] totals(int[][] per) {
        long s = 0;
        long l = 0;
        for (int i = 0; i < per[0].length; i++) {
            s += per[0][i];
            l += per[1][i];
        }
        return new long[]{s, l};
    }

    static int basicsMask(java.util.Collection<String> names) {
        int m = 0;
        for (Map.Entry<String, Integer> b : BASICS.entrySet()) {
            if (names.contains(b.getKey())) {
                m |= 1 << b.getValue();
            }
        }
        return m;
    }

    /**
     * {mana spent per game, life paid per game} (mana_solver.Deck.per_sample). {@code known}: layouts already played; a
     * game takes its result from the first one it cannot tell apart from this one -- the same basic types, and none of
     * the positions where the two differ among the cards it sees -- and is played otherwise.
     * *** A GAME THAT SEES NONE OF THE POSITIONS WHERE TWO LAYOUTS DIFFER IS THE SAME GAME. *** Every card it sees lies
     * where it did, and the land types it holds keep their relative order (the goldfish breaks ties by that order), so
     * its turns are identical; only the basics a fetch can find depend on cards it has not seen.
     */
    static int[][] perSample(Spells sp, List<String> slots, Map<String, Fact> facts, int[][] orders,
                             List<Played> known) {
        final List<String> names = new ArrayList<>(new java.util.TreeSet<>(slots));
        final int basicsMask = basicsMask(names);
        final Land[] types = new Land[names.size()];
        for (int i = 0; i < names.size(); i++) {
            final Fact f = facts.get(names.get(i));
            if (f == null) {
                throw new IllegalArgumentException("no land fact for " + names.get(i));
            }
            types[i] = landOf(f, basicsMask, names.get(i));
        }
        final int[] deck = new int[DECK];
        int k = 0;
        for (String n : slots) {
            if (k >= DECK) {
                throw new IllegalArgumentException("more than " + DECK + " cards");
            }
            deck[k++] = names.indexOf(n);
        }
        for (int j = 0; j < sp.counts.length; j++) {
            for (int q = 0; q < sp.counts[j]; q++) {
                deck[k++] = names.size() + j;
            }
        }
        if (k != DECK) {
            throw new IllegalArgumentException("deck has " + k + " cards, not " + DECK);
        }
        final int nk = known == null ? 0 : known.size();
        final int[][] diff = new int[nk][];
        for (int b = 0; b < nk; b++) {
            final List<String> ks = known.get(b).slots();
            if (ks.size() == slots.size() && basicsMask(ks) == basicsMask) {
                diff[b] = java.util.stream.IntStream.range(0, slots.size()).filter(x -> !ks.get(x).equals(slots.get(x)))
                        .toArray();
            }
        }
        final int[][] per = new int[2][orders.length];
        for (int i = 0; i < orders.length; i++) {
            final int[] o = orders[i];
            int src = -1;
            for (int b = 0; b < nk && src < 0; b++) {
                if (diff[b] != null && !seesAny(o, diff[b])) {
                    src = b;
                }
            }
            if (src < 0) {
                final int[] r = goldfish(deck, types, sp, o);
                per[0][i] = r[0];
                per[1][i] = r[1];
            } else {
                per[0][i] = known.get(src).per()[0][i];
                per[1][i] = known.get(src).per()[1][i];
            }
        }
        return per;
    }

    /** Does this sampled order deal any of these deck positions within the goldfish's turns? */
    static boolean seesAny(int[] order, int[] positions) {
        for (int k = 0; k < REACH; k++) {
            for (int x : positions) {
                if (order[k] == x) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Threads the independent trial bases of a solve or of the facts run on. 1 (the default) is serial: a match worker's
     * between-games rebuild runs beside the other workers. ConstructedBuild, which builds one deck at a time, sets every
     * core. The result never depends on it: each base's totals are integer sums over the same games, and every choice
     * between bases is made afterwards in the serial order.
     */
    private static java.util.concurrent.ForkJoinPool pool;

    static synchronized void setParallelism(int threads) {
        if (pool != null) {
            pool.shutdown();
        }
        pool = threads > 1 ? new java.util.concurrent.ForkJoinPool(threads) : null;
    }

    /** evaluate(...) of each trial base, in the trials' order, its lands in canonical positions. */
    static long[][] evaluateAll(Spells sp, List<TreeMap<String, Integer>> trials, Map<String, Fact> facts,
                                int[][] orders) {
        final List<List<String>> slots = new ArrayList<>();
        for (TreeMap<String, Integer> t : trials) {
            slots.add(canonicalSlots(t));
        }
        return evaluateAllSlots(sp, slots, facts, orders);
    }

    /** evaluate(...) of each trial's land positions, in the trials' order. */
    static long[][] evaluateAllSlots(Spells sp, List<List<String>> trials, Map<String, Fact> facts, int[][] orders) {
        final int[][][] per = perSampleAll(sp, trials, facts, orders, null);
        final long[][] out = new long[trials.size()][];
        for (int i = 0; i < per.length; i++) {
            out[i] = totals(per[i]);
        }
        return out;
    }

    /** perSample(...) of each trial, in the trials' order, with known.get(i) its layouts already played (null: none). */
    static int[][][] perSampleAll(Spells sp, List<List<String>> trials, Map<String, Fact> facts, int[][] orders,
                                  List<List<Played>> known) {
        final int[][][] out = new int[trials.size()][][];
        final java.util.function.IntConsumer one = i -> out[i] = perSample(sp, trials.get(i), facts, orders,
                known == null ? null : known.get(i));
        final java.util.concurrent.ForkJoinPool p = pool;
        if (p == null || trials.size() < 2) {
            for (int i = 0; i < trials.size(); i++) {
                one.accept(i);
            }
            return out;
        }
        try {
            p.submit(() -> java.util.stream.IntStream.range(0, trials.size()).parallel().forEach(one)).get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        } catch (java.util.concurrent.ExecutionException e) {
            throw e.getCause() instanceof RuntimeException r ? r : new IllegalStateException(e.getCause());
        }
        return out;
    }

    /**
     * Basics of the deck's colours and of every basic land type a spell needs (mana_solver.teacher_candidates: a deck
     * with Chained to the Rocks may play Mountains whatever its colours), every colour land making or fetching one of
     * the deck's colours, and every devotion land.
     */
    static List<String> candidates(Spells sp, Map<String, Fact> facts, boolean noAlways) {
        int cols = 0;
        for (int c = 0; c < 5; c++) {
            if (sp.totalPips[c] > 0) {
                cols |= 1 << c;
            }
        }
        int basicCols = cols;
        for (int need : sp.needs) {
            basicCols |= need;
        }
        final List<String> out = new ArrayList<>();
        for (Map.Entry<String, Fact> e : facts.entrySet()) {
            final Fact f = e.getValue();
            if (f.restricted && f.free == 0) {
                continue;
            }
            if (noAlways && f.pain == PAIN_ALWAYS) {
                continue;
            }
            final Integer b = BASICS.get(e.getKey());
            if (b != null) {
                if ((basicCols >> b & 1) != 0) {
                    out.add(e.getKey());
                }
            } else if ((((f.free != 0 ? f.free : f.fetch) | f.grant) & cols) != 0 || f.devotion > 0) {
                out.add(e.getKey());
            }
        }
        java.util.Collections.sort(out);
        return out;
    }

    static final String[] BASIC_OF = {"plains", "island", "swamp", "mountain", "forest"};

    /** Basics in proportion to pips, by largest remainder (colourless decks: Plains). */
    static TreeMap<String, Integer> startBase(Spells sp, int nLands) {
        final TreeMap<String, Integer> out = new TreeMap<>();
        int tot = 0;
        for (int c = 0; c < 5; c++) {
            tot += sp.totalPips[c];
        }
        if (tot == 0) {
            out.put("plains", nLands);
            return out;
        }
        final List<double[]> share = new ArrayList<>();
        int sum = 0;
        for (int c = 0; c < 5; c++) {
            if (sp.totalPips[c] > 0) {
                final double v = (double) (sp.totalPips[c] * nLands) / tot;
                share.add(new double[]{v, c});
                out.put(BASIC_OF[c], (int) v);
                sum += (int) v;
            }
        }
        // largest fractional part first, then colour order (Python: key (-(v - int(v)), c))
        share.sort((a, b) -> {
            final int x = Double.compare(b[0] - (int) b[0], a[0] - (int) a[0]);
            return x != 0 ? x : Double.compare(a[1], b[1]);
        });
        for (int i = 0; i < nLands - sum; i++) {
            final String b = BASIC_OF[(int) share.get(i)[1]];
            out.put(b, out.get(b) + 1);
        }
        return out;
    }

    /** The teacher and its totals. */
    static final class Teacher {
        TreeMap<String, Integer> base;
        long spent;
        long life;
    }

    static Teacher solve(Spells sp, int nLands, Map<String, Fact> facts, int[][] orders, int maxIters) {
        return solve(sp, nLands, facts, orders, maxIters, false, -1.0);
    }

    /** A teacher (mana_solver.solve): noAlways drops every-tap-pain lands; lifeCap >= 0 bounds life per game. */
    static Teacher solve(Spells sp, int nLands, Map<String, Fact> facts, int[][] orders, int maxIters, boolean noAlways,
                         double lifeCap) {
        return solve(sp, nLands, facts, orders, maxIters, noAlways, lifeCap, null);
    }

    /**
     * mana_solver.better: is (ts, tl) strictly better than (rs, rl)? lam null: more mana. lam {num, den}, den > 0: more
     * of spent - (num / den) * life, in exact integer arithmetic. den 0: less life, then more mana.
     */
    static boolean better(long ts, long tl, long rs, long rl, long[] lam) {
        if (lam == null) {
            return ts > rs;
        }
        if (lam[1] == 0) {
            return tl < rl || (tl == rl && ts > rs);
        }
        return (ts - rs) * lam[1] > lam[0] * (tl - rl);
    }

    /** solve with better() judged at lam (mana_solver.solve's lam). */
    static Teacher solve(Spells sp, int nLands, Map<String, Fact> facts, int[][] orders, int maxIters, boolean noAlways,
                         double lifeCap, long[] lam) {
        final List<String> cand = candidates(sp, facts, noAlways);
        final double cap = lifeCap < 0 ? Double.POSITIVE_INFINITY : lifeCap * orders.length;
        // *** EVERY OPTION CASTS EVERY SPELL *** (mana_solver.solve): the start casts everything and no swap breaks it,
        // unless no start could -- the goldfish alone would trade a card's only Mountain for a Nykthos
        TreeMap<String, Integer> cur = makeCastable(sp, startBase(sp, nLands), facts);
        List<String> curSlots = canonicalSlots(cur);
        final boolean keepCastable = missing(sp, cur, facts) == 0;
        int[][] curPer = perSample(sp, curSlots, facts, orders, null);
        long[] v = totals(curPer);
        // the previous iteration's trials, by swap: a trial differs from its namesake there only where the chosen swap did
        Map<String, Played> prev = new HashMap<>();
        for (int it = 0; it < maxIters; it++) {
            // every single-copy swap of this iteration, valued together on its base's deals (the incoming land in the
            // outgoing land's position); then the choice, in the order they were listed
            final List<TreeMap<String, Integer>> trials = new ArrayList<>();
            final List<List<String>> trialSlots = new ArrayList<>();
            final List<String> trialKey = new ArrayList<>();
            final List<List<Played>> trialKnown = new ArrayList<>();
            for (Map.Entry<String, Integer> e : cur.entrySet()) {
                if (e.getValue() == 0) {
                    continue;
                }
                final String out = e.getKey();
                for (String in : cand) {
                    if (in.equals(out) || (!BASICS.containsKey(in) && cur.getOrDefault(in, 0) >= 4)) {
                        continue;
                    }
                    final TreeMap<String, Integer> trial = new TreeMap<>(cur);
                    trial.put(out, trial.get(out) - 1);
                    trial.merge(in, 1, Integer::sum);
                    if (keepCastable && missing(sp, trial, facts) != 0) {
                        continue;
                    }
                    trials.add(trial);
                    trialSlots.add(swapSlots(curSlots, out, in));
                    final String key = out + '\t' + in;
                    final List<Played> kn = new ArrayList<>(2);
                    kn.add(new Played(curSlots, curPer));
                    if (prev.containsKey(key)) {
                        kn.add(prev.get(key));
                    }
                    trialKey.add(key);
                    trialKnown.add(kn);
                }
            }
            final int[][][] tps = perSampleAll(sp, trialSlots, facts, orders, trialKnown);
            final Map<String, Played> played = new HashMap<>();
            for (int i = 0; i < trials.size(); i++) {
                played.put(trialKey.get(i), new Played(trialSlots.get(i), tps[i]));
            }
            TreeMap<String, Integer> top = null;
            List<String> topSlots = null;
            int[][] topPer = null;
            long[] topV = null;
            for (int i = 0; i < trials.size(); i++) {
                final long[] tv = totals(tps[i]);
                if (tv[1] > cap) {
                    continue;
                }
                if (better(tv[0], tv[1], topV != null ? topV[0] : v[0], topV != null ? topV[1] : v[1], lam)) {
                    top = trials.get(i);
                    topSlots = trialSlots.get(i);
                    topPer = tps[i];
                    topV = tv;
                }
            }
            if (top == null) {
                break;
            }
            cur = top;
            curSlots = topSlots;
            curPer = topPer;
            v = topV;
            prev = played;
        }
        cur.values().removeIf(q -> q == 0);
        final Teacher t = new Teacher();
        t.base = cur;
        t.spent = v[0];
        t.life = v[1];
        return t;
    }

    /** Per land name: {delta spent, delta life} totals over the orders against the teacher base (see the class doc). */
    static Map<String, long[]> deltas(Spells sp, Teacher teacher, Map<String, Fact> facts, List<String> landNames,
                                      int[][] orders) {
        final TreeMap<String, Integer> base = teacher.base;
        String outLand = null;
        for (boolean basicsOnly : new boolean[]{true, false}) {
            for (Map.Entry<String, Integer> e : base.entrySet()) {
                if (e.getValue() <= 0 || (basicsOnly && !BASICS.containsKey(e.getKey()))) {
                    continue;
                }
                if (outLand == null || e.getValue() > base.get(outLand)) {
                    outLand = e.getKey();
                }
            }
            if (outLand != null) {
                break;
            }
        }
        final Map<String, long[]> out = new HashMap<>();
        final List<String> swapped = new ArrayList<>();
        final List<List<String>> trials = new ArrayList<>();
        final List<String> baseSlots = canonicalSlots(base);
        // the reference is the base in the SAME positions its swaps were made in (the teacher's own totals came from
        // the order its search reached, a different sample of deals)
        final int[][] basePer = perSample(sp, baseSlots, facts, orders, null);
        for (String n : landNames) {
            if (!facts.containsKey(n)) {
                continue;
            }
            if (n.equals(outLand)) {
                out.put(n, new long[]{0, 0});
                continue;
            }
            swapped.add(n);
            trials.add(swapSlots(baseSlots, outLand, n));
        }
        final List<Played> kn = List.of(new Played(baseSlots, basePer));
        final int[][][] tps = perSampleAll(sp, trials, facts, orders, java.util.Collections.nCopies(trials.size(), kn));
        final long[] ref = totals(basePer);
        for (int i = 0; i < swapped.size(); i++) {
            final long[] tv = totals(tps[i]);
            out.put(swapped.get(i), new long[]{tv[0] - ref[0], tv[1] - ref[1]});
        }
        return out;
    }

    /**
     * mana_solver.hull: the mana bases on the upper edge of the convex hull of (life paid, mana spent), most mana first.
     * A goldfish cannot say what a point of life is worth, only which bases are best for SOME exchange rate; the games
     * choose among them. The two ends, then between two vertices the solve at the lambda where they tie, kept when
     * strictly above the line joining them; filtered to the upper hull, since the greedy search can stop at a local best.
     */
    static List<Teacher> hull(Spells sp, int nLands, Map<String, Fact> facts, int[][] orders, int maxIters) {
        final Teacher a = solve(sp, nLands, facts, orders, maxIters, false, -1.0, new long[]{0, 1});
        final Teacher b = solve(sp, nLands, facts, orders, maxIters, false, -1.0, new long[]{1, 0});
        final List<Teacher> pts = new ArrayList<>();
        pts.add(a);
        if (b.spent != a.spent || b.life != a.life) {
            pts.add(b);
        }
        final java.util.ArrayDeque<Teacher[]> stack = new java.util.ArrayDeque<>();
        if (a.spent > b.spent && a.life > b.life) {
            stack.push(new Teacher[]{a, b});
        }
        while (!stack.isEmpty()) {
            final Teacher[] pq = stack.pop();
            final Teacher p = pq[0];
            final Teacher q = pq[1];
            final long num = p.spent - q.spent;
            final long den = p.life - q.life;
            final Teacher r = solve(sp, nLands, facts, orders, maxIters, false, -1.0, new long[]{num, den});
            boolean fresh = true;
            for (Teacher x : pts) {
                fresh &= x.spent != r.spent || x.life != r.life;
            }
            if ((r.spent - p.spent) * den > num * (r.life - p.life) && fresh) {
                pts.add(r);
                if (p.spent > r.spent && p.life > r.life) {
                    stack.push(new Teacher[]{p, r});
                }
                if (r.spent > q.spent && r.life > q.life) {
                    stack.push(new Teacher[]{r, q});
                }
            }
        }
        return upperHull(pts);
    }

    /** mana_solver.upper_hull: the points on the upper edge of the convex hull in (life, spent), most mana first. */
    static List<Teacher> upperHull(List<Teacher> pts0) {
        final List<Teacher> pts = new ArrayList<>(pts0);
        pts.sort((x, y) -> x.life != y.life ? Long.compare(x.life, y.life) : Long.compare(y.spent, x.spent));
        final List<Teacher> pareto = new ArrayList<>();
        for (Teacher x : pts) {
            if (pareto.isEmpty() || x.spent > pareto.get(pareto.size() - 1).spent) {
                pareto.add(x);
            }
        }
        final List<Teacher> up = new ArrayList<>();
        for (Teacher x : pareto) {
            while (up.size() >= 2) {
                final Teacher o = up.get(up.size() - 2);
                final Teacher m = up.get(up.size() - 1);
                if ((m.life - o.life) * (x.spent - o.spent) - (m.spent - o.spent) * (x.life - o.life) >= 0) {
                    up.remove(up.size() - 1);
                } else {
                    break;
                }
            }
            up.add(x);
        }
        java.util.Collections.reverse(up);
        return up;
    }

    static boolean tappedFeature(Fact f) {
        return f.tapped || (f.fetch != 0 && f.free == 0 && f.fetchTapped);
    }

    /** The teacher's options (mana_solver.teachers): an option the curve teacher already satisfies is the curve teacher. */
    static Teacher[] teachers(Spells sp, int nLands, Map<String, Fact> facts, int[][] orders) {
        return teachers(sp, nLands, facts, orders, false);
    }

    /**
     * With {@code curveOnly} only the curve teacher: the other options exist for the update's pull toward their mixture,
     * and the per-land facts are measured against the curve teacher alone, so once the pull ends they are
     * never read.
     */
    static Teacher[] teachers(Spells sp, int nLands, Map<String, Fact> facts, int[][] orders, boolean curveOnly) {
        final Teacher a = solve(sp, nLands, facts, orders, 50);
        if (curveOnly) {
            return new Teacher[]{a};
        }
        boolean always = false;
        for (String n : a.base.keySet()) {
            always |= facts.get(n).pain == PAIN_ALWAYS;
        }
        final Teacher b = always ? solve(sp, nLands, facts, orders, 50, true, -1.0) : a;
        final Teacher c = a.life > LIFE_CAP * orders.length ? solve(sp, nLands, facts, orders, 50, false, LIFE_CAP) : a;
        return new Teacher[]{a, b, c};
    }

    /** The land's own facts beside the deltas (mana_solver.static_feats), into {@code out[at..at+6)}. */
    static void staticFeats(Fact f, float[] out, int at) {
        out[at] = tappedFeature(f) ? 1f : 0f;
        out[at + 1] = f.restricted ? 1f : 0f;
        out[at + 2] = f.scry;
        out[at + 3] = f.pain == PAIN_COLOUR ? 1f : 0f;
        out[at + 4] = f.pain == PAIN_ALWAYS ? 1f : 0f;
        out[at + 5] = f.fetch != 0 && f.free == 0 ? 1f : 0f;
    }

    // ------------------------------------------------------------------------------------------------- parity CLI

    /**
     * {@code ManaSim FACTS SPELLS_TSV LANDS_TSV SAMPLES SEED [THREADS]}: SPELLS_TSV lines {@code name<TAB>copies<TAB>mv<TAB>W U B R
     * G<TAB>permanent} (tab-separated pips; the permanent flag optional), LANDS_TSV lines {@code name<TAB>copies} (the deck's own mana base). Prints the own and
     * teacher totals, the teacher base and every fact land's deltas, one tab-separated line each: the parity test diffs
     * them against tools/mana_solver.py. THREADS (default 1): setParallelism, so a timing exercises the build's path.
     */
    /**
     * --batch FACTS LIST SAMPLES SEED THREADS: one JVM for many decks. Each LIST line is "id TAB spells.tsv TAB lands",
     * the spells file in main's format; prints "id TAB spent TAB life TAB land=n ..." for the castable curve teacher at
     * that land count, one line per deck as it is solved.
     */
    static void batch(String[] args) throws IOException {
        final Map<String, Fact> facts = readFacts(Paths.get(args[1]));
        final int[][] ords = orders(Integer.parseInt(args[3]), Long.parseLong(args[4]));
        setParallelism(Integer.parseInt(args[5]));
        for (String job : Files.readAllLines(Paths.get(args[2]), StandardCharsets.UTF_8)) {
            if (job.isBlank()) {
                continue;
            }
            final String[] j = job.split("\t");
            final TreeMap<String, int[]> costs = new TreeMap<>();
            final Map<String, Integer> copies = new HashMap<>();
            for (String l : Files.readAllLines(Paths.get(j[1]), StandardCharsets.UTF_8)) {
                if (l.isBlank()) {
                    continue;
                }
                final String[] f = l.split("\t");
                costs.put(f[0], new int[]{Integer.parseInt(f[2]), Integer.parseInt(f[3]), Integer.parseInt(f[4]),
                        Integer.parseInt(f[5]), Integer.parseInt(f[6]), Integer.parseInt(f[7]),
                        f.length > 8 ? Integer.parseInt(f[8]) : 0, f.length > 9 ? Integer.parseInt(f[9]) : 0});
                copies.put(f[0], Integer.parseInt(f[1]));
            }
            final Teacher t = teachers(new Spells(costs, copies), Integer.parseInt(j[2]), facts, ords, true)[0];
            final StringBuilder b = new StringBuilder(j[0] + "\t" + t.spent + "\t" + t.life);
            for (Map.Entry<String, Integer> e : t.base.entrySet()) {
                b.append('\t').append(e.getKey()).append('=').append(e.getValue());
            }
            System.out.println(b);
            System.out.flush();
        }
    }

    /**
     * {@code --hull-batch <facts> <jobs> <samples> <seed> <threads> <out>}: each job line {@code id <TAB> spells.tsv <TAB>
     * lands} gets its hull (mana_solver.hull), one row per vertex, most mana first: {@code id k spent life land=count...}.
     * Rows are appended to {@code out} and flushed per deck, after a {@code done id vertices} row closes it; a job whose
     * done row is already in {@code out} is skipped, so a killed batch resumes. A deck cut off before its done row is
     * solved again (a reader keeps only the rows of closed decks).
     */
    static void hullBatch(String[] args) throws IOException {
        final Map<String, Fact> facts = readFacts(Paths.get(args[1]));
        final int[][] ords = orders(Integer.parseInt(args[3]), Long.parseLong(args[4]));
        setParallelism(Integer.parseInt(args[5]));
        final Path out = Paths.get(args[6]);
        final java.util.Set<String> done = new java.util.HashSet<>();
        if (Files.exists(out)) {
            for (String l : Files.readAllLines(out, StandardCharsets.UTF_8)) {
                if (l.startsWith("done\t")) {
                    done.add(l.split("\t")[1]);
                }
            }
        }
        try (java.io.BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND)) {
            for (String job : Files.readAllLines(Paths.get(args[2]), StandardCharsets.UTF_8)) {
                if (job.isBlank()) {
                    continue;
                }
                final String[] j = job.split("\t");
                if (done.contains(j[0])) {
                    continue;
                }
                final List<Teacher> hl = hull(readSpells(Paths.get(j[1])), Integer.parseInt(j[2]), facts, ords, 50);
                final StringBuilder b = new StringBuilder();
                for (int k = 0; k < hl.size(); k++) {
                    b.append(j[0]).append('\t').append(k).append('\t').append(hl.get(k).spent).append('\t')
                            .append(hl.get(k).life);
                    for (Map.Entry<String, Integer> e : hl.get(k).base.entrySet()) {
                        b.append('\t').append(e.getKey()).append('=').append(e.getValue());
                    }
                    b.append('\n');
                }
                b.append("done\t").append(j[0]).append('\t').append(hl.size()).append('\n');
                w.write(b.toString());
                w.flush();
            }
        } finally {
            setParallelism(1);
        }
    }

    /** A spells file (name, copies, mana value, WUBRG pips, permanent, land-type needs per line) as Spells. */
    static Spells readSpells(Path p) throws IOException {
        final TreeMap<String, int[]> costs = new TreeMap<>();
        final Map<String, Integer> copies = new HashMap<>();
        for (String l : Files.readAllLines(p, StandardCharsets.UTF_8)) {
            if (l.isBlank()) {
                continue;
            }
            final String[] f = l.split("\t");
            costs.put(f[0], new int[]{Integer.parseInt(f[2]), Integer.parseInt(f[3]), Integer.parseInt(f[4]),
                    Integer.parseInt(f[5]), Integer.parseInt(f[6]), Integer.parseInt(f[7]),
                    f.length > 8 ? Integer.parseInt(f[8]) : 0, f.length > 9 ? Integer.parseInt(f[9]) : 0});
            copies.put(f[0], Integer.parseInt(f[1]));
        }
        return new Spells(costs, copies);
    }

    /** One dumped limited deck: its spells, its own lands, and the non-basic lands its pool offers. */
    static final class DumpedDeck {
        final Map<forge.item.PaperCard, Integer> spells = new java.util.LinkedHashMap<>();
        final List<forge.item.PaperCard> landCards = new ArrayList<>();
        final TreeMap<String, Integer> own = new TreeMap<>();
        final Map<String, Integer> poolLands = new HashMap<>();
        int nLands;
        int size;
    }

    /** DraftPlay's pod*_seat*.deck.txt: "N Name" main-deck lines, then the pool as "# Name" lines under "# POOL". */
    static DumpedDeck readDump(Path f) throws IOException {
        final DumpedDeck d = new DumpedDeck();
        boolean inPool = false;
        for (String l : Files.readAllLines(f, StandardCharsets.UTF_8)) {
            final String t = l.trim();
            if (t.startsWith("# POOL")) {
                inPool = true;
                continue;
            }
            final String name;
            final int q;
            if (inPool) {
                if (!t.startsWith("# ")) {
                    continue;
                }
                name = t.substring(2).trim();
                q = 1;
            } else {
                if (t.isEmpty() || t.startsWith("#")) {
                    continue;
                }
                final int sp = t.indexOf(' ');
                q = Integer.parseInt(t.substring(0, sp));
                name = t.substring(sp + 1).trim();
            }
            final forge.item.PaperCard pc = forge.model.FModel.getMagicDb().getCommonCards().getUniqueByName(name);
            if (pc == null) {
                throw new IllegalArgumentException(f + ": no card " + name);
            }
            final String n = name.toLowerCase(java.util.Locale.ROOT);
            final boolean land = pc.getRules().getType().isLand();
            if (inPool) {
                if (land && !BASICS.containsKey(n)) {
                    d.poolLands.merge(n, 1, Integer::sum);
                    d.landCards.add(pc);
                }
            } else if (land) {
                d.own.merge(n, q, Integer::sum);
                d.landCards.add(pc);
                d.nLands += q;
                d.size += q;
            } else {
                d.spells.merge(pc, q, Integer::sum);
                d.size += q;
            }
        }
        return d;
    }

    /**
     * *** A RECORDED GAME, REPLAYED BY THIS GOLDFISH (--replay CHUNK OUT TURNS [THREADS]). *** The builder's joint search
     * scores decks with this goldfish, so what a mana spent on a turn is worth is measured on the same goldfish's spend
     * (tools/joint_weights), never on a second model of it. CHUNK is a kept loop chunk (phase4_loop's pairs keep):
     * draw_log.tsv, games.tsv and dump/pod{P}_seat{S}.deck.txt. Per seat-game: the hand the game kept after its
     * mulligans (the cards logged at game turn 0) and, at the start of each of our turns, every card it drew since our
     * previous turn (spell draws included: the game drew them; the goldfish's own spell draws are off, as in the joint
     * search). On the play or the draw as the game was (its first later draw's game turn). Lands, colours, mana sources
     * and X by the goldfish's rules, with the deck's own lands. The land table is the stack's goldfish_facts.tsv.
     * OUT (TSV, header first, flushed per row, resumed by game and seat): game, seat, won, deck, play, mulligans, the
     * game's last game turn, the lands in its kept hand, the mana spent on each of our turns 1..TURNS, the lands and the
     * spells drawn by the start of each of our turns 1..TURNS (the kept hand included), and the casts ("name@turn:mana|...", our turn
     * 1-based; an X spell's mana is what the turn spent beyond the fixed-cost casts, shared among its X casts). A game
     * holding a card its decklist does not is skipped and counted.
     */
    static void replay(Path chunk, Path out, int turns, int threads) throws Exception {
        ForgeRuntime.ensureForge();
        final Map<String, Fact> facts = readFacts(Paths.get(DraftPlay.GOLDFISH_FACTS));
        final Map<String, String> lastTurn = new HashMap<>();
        {
            final List<String> gl = Files.readAllLines(chunk.resolve("games.tsv"), StandardCharsets.UTF_8);
            final List<String> head = java.util.Arrays.asList(gl.get(0).split("\t", -1));
            final int li = head.indexOf("label"), ti = head.indexOf("turns");
            for (String l : gl.subList(1, gl.size())) {
                final String[] f = l.split("\t", -1);
                lastTurn.put(f[li], f[ti]);
            }
        }
        final java.util.Set<String> done = new java.util.HashSet<>();
        if (Files.exists(out)) {
            for (String l : Files.readAllLines(out, StandardCharsets.UTF_8)) {
                final String[] f = l.split("\t", -1);
                if (f.length > 1 && !"game".equals(f[0])) {
                    done.add(f[0] + "\t" + f[1]);
                }
            }
        }
        final List<String> rows = Files.readAllLines(chunk.resolve("draw_log.tsv"), StandardCharsets.UTF_8);
        final List<String> head = java.util.Arrays.asList(rows.get(0).split("\t", -1));
        final int gi = head.indexOf("game"), si = head.indexOf("seat"), wi = head.indexOf("won"), di = head.indexOf("deck"),
                ti = head.indexOf("drawn_t"), mi = head.indexOf("mulligans");
        final java.io.BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        if (done.isEmpty()) {
            final StringBuilder h = new StringBuilder("game\tseat\twon\tdeck\tplay\tmulligans\tlast_turn\topener_lands");
            for (int t = 1; t <= turns; t++) {
                h.append("\tspent").append(t);
            }
            for (int t = 1; t <= turns; t++) {
                h.append("\tlands").append(t);
            }
            for (int t = 1; t <= turns; t++) {
                h.append("\tspells").append(t);
            }
            w.write(h.append("\tcasts\n").toString());
            w.flush();
        }
        final Map<String, Object[]> decks = new java.util.concurrent.ConcurrentHashMap<>();
        final java.util.concurrent.atomic.AtomicLong wrote = new java.util.concurrent.atomic.AtomicLong(),
                skipped = new java.util.concurrent.atomic.AtomicLong(), unknown = new java.util.concurrent.atomic.AtomicLong();
        final long t0 = System.nanoTime();
        final java.util.concurrent.ExecutorService ex = java.util.concurrent.Executors.newFixedThreadPool(threads);
        final List<java.util.concurrent.Future<?>> fs = new ArrayList<>();
        for (String l : rows.subList(1, rows.size())) {
            final String[] f = l.split("\t", -1);
            if (f.length <= ti || !(f[wi].equals("0") || f[wi].equals("1")) || done.contains(f[gi] + "\t" + f[si])
                    || !lastTurn.containsKey(f[gi])) {
                continue;
            }
            fs.add(ex.submit(() -> {
                final String row;
                try {
                    row = replayRow(chunk, f[gi], f[si], f[wi], f[di], f[ti], f[mi], lastTurn.get(f[gi]), turns, facts, decks);
                } catch (Exception e) {
                    throw new RuntimeException(f[gi] + " seat " + f[si], e);
                }
                if (row == null) {
                    unknown.incrementAndGet();
                    return null;
                }
                if (row.isEmpty()) {
                    skipped.incrementAndGet();
                    return null;
                }
                synchronized (w) {
                    w.write(row);
                    w.flush();
                }
                if (wrote.incrementAndGet() % 5000 == 0) {
                    System.out.printf("  replay %s: %d rows (%.0f s)%n", chunk.getFileName(), wrote.get(),
                            (System.nanoTime() - t0) / 1e9);
                }
                return null;
            }));
        }
        try {
            for (java.util.concurrent.Future<?> fu : fs) {
                fu.get();
            }
        } finally {
            ex.shutdown();
            w.close();
        }
        System.out.printf("REPLAY %s: %d rows written, %d already done, %d without a later draw (play/draw unknown), "
                        + "%d holding a card their decklist does not (%.1f s)%n", chunk, wrote.get(), done.size(),
                skipped.get(), unknown.get(), (System.nanoTime() - t0) / 1e9);
    }

    /** The mana-value buckets a deck's curve is counted in (castability): 1, 2, 3, 4, 5, 6 and more; 0 counts as 1. */
    static final int CURVE_BUCKETS = 6;

    static int curveBucket(int mv) {
        return Math.max(1, Math.min(CURVE_BUCKETS, mv)) - 1;
    }

    /**
     * *** HOW CASTABLE IS A CARD OF THIS MANA VALUE IN A DECK WITH THIS CURVE? (--castability CHUNK OUT ORDERS VARIANTS
     * [THREADS]) *** The drafter's castability input (tools/draft_castability fits a table on these rows) must speak the
     * builder's goldfish, so the rows come from it: every deck the chunk dumped (dump/pod*_seat*.deck.txt), with its own
     * lands, played by the joint search's goldfish (NetBuilder.jointDeck: no spell draws, a cost reducer at its paid
     * cost) over ORDERS sampled orders for the joint weights' turns. Per spell: its copies cast on each turn, weighted by
     * that turn's reach (the share of our games that reach it), per copy and order -- "cast in time". Our decks have
     * sensible curves and a pool mid-draft often does not, so each deck is also played in VARIANTS - 1 lopsided
     * variants: 2, 4, 6... of its spells replaced by more copies of its own spells at another mana value (its colours
     * kept), seeded by the deck. OUT (TSV, header first, flushed per deck, resumed by deck): chunk, deck, variant, the
     * deck's spell copies per curve bucket (mv 1..5, 6+), then per spell: name, bucket, copies, castability; and beside
     * it OUT's stem + ".empty.tsv": per deck variant its curve and, per turn, the share of orders on which it cast
     * nothing (the drafter's empty-turn input). The stack gives the goldfish facts, the joint weights and the cast values.
     */
    static void castability(Path chunk, Path out, int nOrders, int variants, int threads) throws Exception {
        ForgeRuntime.ensureForge();
        final Map<String, Fact> facts = readFacts(Paths.get(DraftPlay.GOLDFISH_FACTS));
        final double[] jw = NetBuilder.jointWeights();
        final int H = jw.length - 1;
        final double[] reach = java.util.Arrays.copyOf(jw, H);
        final java.util.Set<String> done = new java.util.HashSet<>();
        if (Files.exists(out)) {
            for (String l : Files.readAllLines(out, StandardCharsets.UTF_8)) {
                final String[] f = l.split("\t", -1);
                if (f.length > 2 && !"chunk".equals(f[0])) {
                    done.add(f[1]);
                }
            }
        }
        final java.io.BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        final Path emptyOut = out.resolveSibling(out.getFileName().toString().replaceAll("[.]tsv$", "") + ".empty.tsv");
        final java.io.BufferedWriter ew = Files.newBufferedWriter(emptyOut, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        if (done.isEmpty()) {
            final StringBuilder eh = new StringBuilder("chunk\tdeck\tvariant");
            for (int b = 1; b <= CURVE_BUCKETS; b++) {
                eh.append("\tc").append(b);
            }
            for (int t = 1; t <= H; t++) {
                eh.append("\te").append(t);
            }
            ew.write(eh.append("\n").toString());
            ew.flush();
            final StringBuilder h = new StringBuilder("chunk\tdeck\tvariant");
            for (int b = 1; b <= CURVE_BUCKETS; b++) {
                h.append("\tc").append(b);
            }
            w.write(h.append("\tcard\tbucket\tcopies\tcastability\n").toString());
            w.flush();
        }
        final List<Path> decks = new ArrayList<>();
        try (java.util.stream.Stream<Path> st = Files.list(chunk.resolve("dump"))) {
            st.filter(p -> p.getFileName().toString().matches("pod\\d+_seat\\d+\\.deck\\.txt")).sorted().forEach(decks::add);
        }

        final java.util.concurrent.ExecutorService ex = java.util.concurrent.Executors.newFixedThreadPool(threads);
        final List<java.util.concurrent.Future<?>> fs = new ArrayList<>();
        final java.util.concurrent.atomic.AtomicLong wrote = new java.util.concurrent.atomic.AtomicLong();
        final long t0 = System.nanoTime();
        final String chunkName = chunk.getFileName().toString();
        for (Path dp : decks) {
            final String deckKey = dp.getFileName().toString().replace(".deck.txt", "");
            if (done.contains(deckKey)) {
                continue;
            }
            fs.add(ex.submit(() -> {
                final DumpedDeck d = readDump(dp);
                final StringBuilder sb = new StringBuilder(), esb = new StringBuilder();
                final LimitedDeck ld = NetBuilder.jointDeck(d.spells, d.landCards);
                final List<String> landSlots = canonicalSlots(d.own);
                final int n = ld.sp.names.size();
                final int[] base = new int[ld.sp.names.size() == 0 ? 0 : java.util.Arrays.stream(ld.sp.counts).sum()];
                int k = 0;
                for (int t = 0; t < n; t++) {
                    for (int q = 0; q < ld.sp.counts[t]; q++) {
                        base[k++] = t;
                    }
                }
                final int size = landSlots.size() + base.length;
                final int[][] ord = ManaSim.orders(nOrders, deckKey.hashCode(), size);
                final java.util.Random rng = new java.util.Random(deckKey.hashCode() * 31L + 7);
                for (int v = 0; v < variants; v++) {
                    final int[] types = base.clone();
                    for (int s = 0; s < 2 * v && types.length > 1; s++) {
                        final int pos = rng.nextInt(types.length);
                        final int src = types[rng.nextInt(types.length)];
                        if (curveBucket(ld.sp.mv[src]) != curveBucket(ld.sp.mv[types[pos]])) {
                            types[pos] = src;
                        }
                    }
                    final int[] copies = new int[n];
                    final int[] curve = new int[CURVE_BUCKETS];
                    for (int t : types) {
                        copies[t]++;
                        curve[curveBucket(ld.sp.mv[t])]++;
                    }
                    final double[] cast = new double[n];
                    final double[] empty = new double[H];
                    castPerTurn(ld, landSlots, types, facts, ord, H, reach, cast, empty);
                    esb.append(chunkName).append('\t').append(deckKey).append('\t').append(v);
                    for (int c : curve) {
                        esb.append('\t').append(c);
                    }
                    for (double e : empty) {
                        esb.append('\t').append(String.format(java.util.Locale.ROOT, "%.4f", e / ord.length));
                    }
                    esb.append('\n');
                    for (int t = 0; t < n; t++) {
                        if (copies[t] == 0) {
                            continue;
                        }
                        sb.append(chunkName).append('\t').append(deckKey).append('\t').append(v);
                        for (int c : curve) {
                            sb.append('\t').append(c);
                        }
                        sb.append('\t').append(ld.sp.names.get(t)).append('\t').append(curveBucket(ld.sp.mv[t]) + 1)
                                .append('\t').append(copies[t]).append('\t')
                                .append(String.format(java.util.Locale.ROOT, "%.5f", cast[t] / (copies[t] * (double) ord.length)))
                                .append('\n');
                    }
                }
                synchronized (w) {
                    w.write(sb.toString());
                    w.flush();
                    ew.write(esb.toString());
                    ew.flush();
                }
                if (wrote.incrementAndGet() % 100 == 0) {
                    System.out.printf("  castability %s: %d decks (%.0f s)%n", chunkName, wrote.get(), (System.nanoTime() - t0) / 1e9);
                }
                return null;
            }));
        }
        try {
            for (java.util.concurrent.Future<?> fu : fs) {
                fu.get();
            }
        } finally {
            ex.shutdown();
            w.close();
            ew.close();
        }
        System.out.printf("CASTABILITY %s: %d decks written, %d already done, %d variants each, %d orders (%.1f s)%n",
                chunk, wrote.get(), done.size(), variants, nOrders, (System.nanoTime() - t0) / 1e9);
    }

    /** castability's games: per spell type, its copies cast on each turn weighted by that turn's reach, summed over the
     *  orders (the joint search's layout of lands then spells, jointPerSample's). */
    private static void castPerTurn(LimitedDeck ld, List<String> landSlots, int[] spellTypes, Map<String, Fact> facts,
                                    int[][] orders, int H, double[] reach, double[] out, double[] emptyOut) {
        final List<String> names = new ArrayList<>(new java.util.TreeSet<>(landSlots));
        final int bm = basicsMask(names);
        final Land[] types = new Land[names.size()];
        for (int i = 0; i < names.size(); i++) {
            final Fact f = facts.get(names.get(i));
            if (f == null) {
                throw new IllegalArgumentException("no land fact for " + names.get(i));
            }
            types[i] = landOf(f, bm, names.get(i));
            final int[] lx = ld.landExtra.get(names.get(i));
            if (lx != null) {
                types[i] = types[i].limited(lx[0], lx[1] != 0);
            }
        }
        final int[] deck = new int[landSlots.size() + spellTypes.length];
        for (int k = 0; k < landSlots.size(); k++) {
            deck[k] = names.indexOf(landSlots.get(k));
        }
        for (int k = 0; k < spellTypes.length; k++) {
            deck[landSlots.size() + k] = names.size() + spellTypes[k];
        }
        final int n = ld.sp.mv.length;
        final int[][] cb = new int[H][n];
        for (int[] o : orders) {
            goldfish(deck, types, ld.sp, o, ld, cb, null, null, null, H, 7, null);
            for (int t = 0; t < H; t++) {
                boolean any = false;
                for (int j = 0; j < n; j++) {
                    final int c = cb[t][j] - (t > 0 ? cb[t - 1][j] : 0);
                    if (c != 0) {
                        out[j] += reach[t] * c;
                        any = true;
                    }
                }
                if (!any) {
                    emptyOut[t] += 1;
                }
            }
        }
    }

    /** One replay row (replay), "" for a game with no later draw, null for one holding a card its decklist lacks. */
    private static String replayRow(Path chunk, String game, String seat, String won, String deckKey, String drawnT,
                                    String mull, String last, int turns, Map<String, Fact> facts,
                                    Map<String, Object[]> decks) throws IOException {
        final Object[] dk = decks.computeIfAbsent(deckKey, k -> {
            final java.util.regex.Matcher m = java.util.regex.Pattern.compile("pod(\\d+)s(\\d+)").matcher(k);
            if (!m.matches()) {
                throw new IllegalArgumentException("deck key " + k);
            }
            try {
                final DumpedDeck d = readDump(chunk.resolve("dump").resolve("pod" + m.group(1) + "_seat" + m.group(2) + ".deck.txt"));
                // the joint search's goldfish deck exactly (no spell draws; a cost reducer at its mean paid cost when the
                // stack holds a cast value table), so the weights are fitted on the deck the search scores
                final LimitedDeck ld = NetBuilder.jointDeck(d.spells, d.landCards);
                final List<String> names = new ArrayList<>(d.own.keySet());
                final int bm = basicsMask(names);
                final Land[] types = new Land[names.size()];
                for (int i = 0; i < names.size(); i++) {
                    final Fact fa = facts.get(names.get(i));
                    if (fa == null) {
                        throw new IllegalArgumentException("no land fact for " + names.get(i));
                    }
                    types[i] = landOf(fa, bm, names.get(i));
                    final int[] lx = ld.landExtra.get(names.get(i));
                    if (lx != null) {
                        types[i] = types[i].limited(lx[0], lx[1] != 0);
                    }
                }
                return new Object[]{ld, names, types};
            } catch (IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        });
        final LimitedDeck ld = (LimitedDeck) dk[0];
        @SuppressWarnings("unchecked")
        final List<String> landNames = (List<String>) dk[1];
        final Land[] types = (Land[]) dk[2];
        final int nL = landNames.size();
        final List<Integer> seq = new ArrayList<>();
        final List<Integer> at = new ArrayList<>();
        int firstLater = Integer.MAX_VALUE;
        for (String x : drawnT.split("\\|")) {
            if (x.isEmpty()) {
                continue;
            }
            final int a = x.lastIndexOf('@');
            final String nm = x.substring(0, a).toLowerCase(java.util.Locale.ROOT);
            final int gt = Integer.parseInt(x.substring(a + 1));
            int c = landNames.indexOf(nm);
            if (c < 0) {
                final int s = ld.sp.names.indexOf(nm);
                if (s < 0) {
                    return null;
                }
                c = nL + s;
            }
            seq.add(c);
            at.add(gt);
            if (gt > 0) {
                firstLater = Math.min(firstLater, gt);
            }
        }
        if (firstLater == Integer.MAX_VALUE) {
            return "";
        }
        final boolean play = firstLater % 2 == 1;
        int hand = 0;
        final int[] drawsAt = new int[turns];
        for (int gt : at) {
            if (gt == 0) {
                hand++;
                continue;
            }
            // our turn k (1-based) is game turn 2k-1 on the play, 2k on the draw: a card drawn after our previous turn
            // and by this one is in hand from its start (the first k whose game turn is at least its own)
            final int k = play ? (gt + 2) / 2 : (gt + 1) / 2;
            if (k >= 1 && k <= turns) {
                drawsAt[k - 1]++;
            }
        }
        final int[] deck = new int[seq.size()];
        final int[] order = new int[seq.size()];
        for (int i = 0; i < deck.length; i++) {
            deck[i] = seq.get(i);
            order[i] = i;
        }
        // cards drawn past the horizon are never reached; the draws counted fit the sequence by construction
        final int n = ld.sp.mv.length;
        final int[][] cb = new int[turns][n];
        final int[][] tr = new int[2][turns];
        goldfish(deck, types, ld.sp, order, ld, cb, null, null, tr, turns, hand, drawsAt);
        int openerLands = 0;
        for (int i = 0; i < hand; i++) {
            openerLands += deck[i] < nL ? 1 : 0;
        }
        final StringBuilder sb = new StringBuilder();
        sb.append(game).append('\t').append(seat).append('\t').append(won).append('\t').append(deckKey).append('\t')
                .append(play ? 1 : 0).append('\t').append(mull.isEmpty() ? "0" : mull).append('\t').append(last)
                .append('\t').append(openerLands);
        for (int t = 0; t < turns; t++) {
            sb.append('\t').append(tr[0][t] - (t > 0 ? tr[0][t - 1] : 0));
        }
        // the draw itself, per turn: lands and spells the game had drawn by the start of our turn t (the kept hand
        // included), so a fit can hold the luck of the draw (screw, flood) apart from what the deck's cards cast
        final int[] heldL = new int[turns], heldS = new int[turns];
        {
            int cum = hand;
            for (int t = 0; t < turns; t++) {
                cum += drawsAt[t];
                for (int i = 0; i < Math.min(cum, deck.length); i++) {
                    if (deck[i] < nL) {
                        heldL[t]++;
                    } else {
                        heldS[t]++;
                    }
                }
            }
        }
        for (int t = 0; t < turns; t++) {
            sb.append('\t').append(heldL[t]);
        }
        for (int t = 0; t < turns; t++) {
            sb.append('\t').append(heldS[t]);
        }
        sb.append('\t');
        boolean first = true;
        for (int t = 0; t < turns; t++) {
            int fixed = 0, xCasts = 0;
            for (int j = 0; j < n; j++) {
                final int c = cb[t][j] - (t > 0 ? cb[t - 1][j] : 0);
                if (ld.xs[j]) {
                    xCasts += c;
                } else {
                    fixed += c * ld.sp.mv[j];
                }
            }
            final int spentT = tr[0][t] - (t > 0 ? tr[0][t - 1] : 0);
            for (int j = 0; j < n; j++) {
                final int c = cb[t][j] - (t > 0 ? cb[t - 1][j] : 0);
                for (int q = 0; q < c; q++) {
                    final double mana = ld.xs[j] ? (double) (spentT - fixed) / xCasts : ld.sp.mv[j];
                    sb.append(first ? "" : "|").append(ld.sp.names.get(j)).append('@').append(t + 1).append(':')
                            .append(String.format(java.util.Locale.ROOT, "%.2f", mana));
                    first = false;
                }
            }
        }
        return sb.append('\n').toString();
    }

    /**
     * *** THE LIMITED LAB (--limited-serve DIR). *** One JVM kept up so Forge's card database loads once: it waits for
     * DIR/cmd.ready, runs the command in DIR/cmd.txt, writes DIR/out.txt (whole, by a rename) and removes cmd.ready.
     * The worth table is the stack's mana_worth.tsv (win-when-cast, floored at 0), the land table the stack's goldfish_facts.tsv.
     * Commands:
     *   deck DUMP [SAMPLES]   one dumped deck: per card its worth and copies cast by turn 6 with its own lands and with
     *                         the lands solveLimited picks from its pool, and both bases' value cast
     *   dir ROOT NAME [SAMPLES [own]]  every deck of OUR seats under ROOT/<set>_<dir>_T0 (1v7: seat 0; 7v1: seats
     *                         0-6), its lands solved from its own spells and pool (no redraft, no builder) -- or, with
     *                         "own", the lands it was built with -- profiled and written as ROOT/<set>_<dir>_T0/NAME in
     *                         goldfish.tsv's columns, decks in parallel
     *   quit
     */
    static void limitedServe(Path dir) throws Exception {
        ForgeRuntime.ensureForge();
        final Map<String, Fact> facts = readFacts(Paths.get(DraftPlay.GOLDFISH_FACTS));
        final Map<String, Double> tab = new HashMap<>();
        for (String l : Files.readAllLines(Paths.get(NetBuilder.LIMITED_MANA_SOLVE), StandardCharsets.UTF_8)) {
            final String[] f = l.split("\\t");
            try {
                tab.put(f[0].toLowerCase(java.util.Locale.ROOT), Double.parseDouble(f[1]));
            } catch (RuntimeException ignored) {
                // a header or blank line
            }
        }
        final java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(
                Math.max(1, Runtime.getRuntime().availableProcessors() - 2));
        final Path ready = dir.resolve("cmd.ready");
        System.out.println("LIMITED LAB ready: " + dir);
        System.out.flush();
        while (true) {
            if (!Files.exists(ready)) {
                Thread.sleep(50);
                continue;
            }
            final String cmd = Files.readString(dir.resolve("cmd.txt"), StandardCharsets.UTF_8).trim();
            final StringBuilder out = new StringBuilder();
            final long t0 = System.nanoTime();
            try {
                final String[] a = cmd.split("\\s+");
                if (a[0].equals("quit")) {
                    Files.deleteIfExists(ready);
                    break;
                } else if (a[0].equals("deck")) {
                    out.append(deckReport(readDump(Paths.get(a[1])), facts, tab, a.length > 2 ? Integer.parseInt(a[2]) : 1000));
                } else if (a[0].equals("hands")) {
                    out.append(handsDir(Paths.get(a[1]), a.length > 2 ? Integer.parseInt(a[2]) : 1000, facts, pool));
                } else if (a[0].equals("dir")) {
                    out.append(solveDir(Paths.get(a[1]), a[2], facts, tab, a.length > 3 ? Integer.parseInt(a[3]) : 1000,
                            a.length > 4 && a[4].equals("own"), pool));
                } else {
                    out.append("unknown command: ").append(cmd).append('\n');
                }
            } catch (Exception e) {
                final java.io.StringWriter w = new java.io.StringWriter();
                e.printStackTrace(new java.io.PrintWriter(w));
                out.append("ERROR ").append(w);
            }
            out.append(String.format("(%s: %.2f s)%n", cmd, (System.nanoTime() - t0) / 1e9));
            final Path tmp = dir.resolve("out.tmp");
            Files.writeString(tmp, out.toString(), StandardCharsets.UTF_8);
            Files.move(tmp, dir.resolve("out.txt"), java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE);
            Files.deleteIfExists(ready);
        }
        pool.shutdown();
    }

    private static double[] worthOf(LimitedDeck ld, Map<String, Double> tab) {
        final double[] w = new double[ld.sp.names.size()];
        for (int j = 0; j < w.length; j++) {
            w[j] = Math.max(0.0, tab.getOrDefault(ld.sp.names.get(j), 0.0));
        }
        return w;
    }

    static String deckReport(DumpedDeck d, Map<String, Fact> facts, Map<String, Double> tab, int samples) {
        final LimitedDeck ld = new LimitedDeck(d.spells, d.landCards);
        final double[] worth = worthOf(ld, tab);
        final int[][] orders = orders(samples, 1, d.size);
        final long t0 = System.nanoTime();
        final TreeMap<String, Integer> solved = solveLimited(ld, d.nLands, facts,
                orders(NetBuilder.LIMITED_MANA_SAMPLES, 1, d.size), worth, d.poolLands,
                liveLands(d.spells.keySet(), d.landCards), 50);
        final double solveMs = (System.nanoTime() - t0) / 1e6;
        final Profile a = limitedProfile(ld, d.own, facts, orders);
        final Profile b = limitedProfile(ld, solved, facts, orders);
        final StringBuilder o = new StringBuilder();
        o.append(String.format("own lands:    %s%nsolved lands: %s  (solved in %.0f ms over %d orders)%n", d.own, solved,
                solveMs, NetBuilder.LIMITED_MANA_SAMPLES));
        o.append(String.format("%-28s %3s %7s %9s %9s %9s %9s%n", "card", "n", "wwc0", "cast own", "cast sol", "hand own",
                "hand sol"));
        double va = 0;
        double vb = 0;
        for (int j = 0; j < worth.length; j++) {
            for (int t = 0; t < TURNS; t++) {
                va += a.castBy[t][j] * worth[j] / TURNS;
                vb += b.castBy[t][j] * worth[j] / TURNS;
            }
            o.append(String.format("%-28s %3d %+7.3f %9.2f %9.2f %9.2f %9.2f%s%n", ld.sp.names.get(j), ld.sp.counts[j],
                    worth[j], a.castBy[TURNS - 1][j], b.castBy[TURNS - 1][j], a.handEnd[j], b.handEnd[j],
                    ld.src[j] != null ? "  (mana source)" : ""));
        }
        o.append(String.format("value cast, averaged over turns 1..%d: own %.4f, solved %.4f; mana spent own %.2f, "
                + "solved %.2f%n", TURNS, va, vb, a.spent, b.spent));
        return o.toString();
    }

    /** The dir command: every one of our seats' decks under root, lands solved, profiles written beside the dumps. */
    static String solveDir(Path root, String name, Map<String, Fact> facts, Map<String, Double> tab, int samples,
                           boolean ownLands, java.util.concurrent.ExecutorService pool) throws Exception {
        final StringBuilder o = new StringBuilder();
        final List<Path> legs = new ArrayList<>();
        try (var st = Files.list(root)) {
            st.filter(x -> x.getFileName().toString().endsWith("_T0")).sorted().forEach(legs::add);
        }
        int decks = 0;
        for (Path leg : legs) {
            final boolean oneSeat = leg.getFileName().toString().contains("_1v7_");
            final List<Path> files = new ArrayList<>();
            try (var st = Files.list(leg)) {
                st.filter(x -> x.getFileName().toString().matches("pod\\d+_seat\\d+\\.deck\\.txt")).sorted()
                        .forEach(files::add);
            }
            final List<java.util.concurrent.Future<String>> fs = new ArrayList<>();
            for (Path f : files) {
                final String fn = f.getFileName().toString();
                final int pod = Integer.parseInt(fn.substring(3, fn.indexOf('_')));
                final int seat = Integer.parseInt(fn.substring(fn.indexOf("seat") + 4, fn.indexOf('.')));
                if (oneSeat ? seat != 0 : seat == 7) {
                    continue;                               // a Forge seat
                }
                fs.add(pool.submit(() -> solvedRows(pod, seat, readDump(f), facts, tab, samples, ownLands)));
            }
            final StringBuilder sb = new StringBuilder("pod\tseat\tcard\tcopies\tdraws\tx");
            for (int t = 1; t <= TURNS; t++) {
                sb.append("\tcast").append(t);
            }
            sb.append("\thand\tspent\tlands\n");
            for (java.util.concurrent.Future<String> f : fs) {
                sb.append(f.get());
            }
            Files.writeString(leg.resolve(name), sb.toString(), StandardCharsets.UTF_8);
            decks += fs.size();
            o.append(leg.getFileName()).append(": ").append(fs.size()).append(" decks -> ").append(name).append('\n');
        }
        o.append(decks).append(" decks in all\n");
        return o.toString();
    }

    private static final Map<Integer, int[][]> LAB_ORDERS = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * The hands command: per deck of our seats under root (its own lands), over SAMPLES opening 7s, the share a simple
     * keep rule mulligans -- fewer than 2 or more than 5 lands, or 2-5 lands with no spell of mana value <= min(lands, 3)
     * that those lands pay ("screw") -- written as ROOT/<leg>/hands.tsv (pod, seat, mull, screw) and summed per leg.
     */
    static String handsDir(Path root, int samples, Map<String, Fact> facts, java.util.concurrent.ExecutorService pool)
            throws Exception {
        final StringBuilder o = new StringBuilder();
        final List<Path> legs = new ArrayList<>();
        try (var st = Files.list(root)) {
            st.filter(x -> x.getFileName().toString().endsWith("_T0")).sorted().forEach(legs::add);
        }
        for (Path leg : legs) {
            final boolean oneSeat = leg.getFileName().toString().contains("_1v7_");
            final List<java.util.concurrent.Future<String>> fs = new ArrayList<>();
            try (var st = Files.list(leg)) {
                for (Path f : st.filter(x -> x.getFileName().toString().matches("pod\\d+_seat\\d+\\.deck\\.txt"))
                        .sorted().toList()) {
                    final String fn = f.getFileName().toString();
                    final int pod = Integer.parseInt(fn.substring(3, fn.indexOf('_')));
                    final int seat = Integer.parseInt(fn.substring(fn.indexOf("seat") + 4, fn.indexOf('.')));
                    if (oneSeat ? seat != 0 : seat == 7) {
                        continue;
                    }
                    fs.add(pool.submit(() -> {
                        final DumpedDeck d = readDump(f);
                        final LimitedDeck ld = new LimitedDeck(d.spells, d.landCards);
                        final double[] r = handStats(ld, d.own, facts,
                                LAB_ORDERS.computeIfAbsent(d.size, k -> orders(samples, 1, d.size)));
                        return pod + "\t" + seat + "\t" + String.format(java.util.Locale.ROOT, "%.4f\t%.4f", r[0], r[1]) + "\n";
                    }));
                }
            }
            final StringBuilder sb = new StringBuilder("pod\tseat\tmull\tscrew\n");
            double m = 0;
            double sc = 0;
            for (java.util.concurrent.Future<String> f : fs) {
                final String row = f.get();
                sb.append(row);
                final String[] x = row.trim().split("\t");
                m += Double.parseDouble(x[2]);
                sc += Double.parseDouble(x[3]);
            }
            Files.writeString(leg.resolve("hands.tsv"), sb.toString(), StandardCharsets.UTF_8);
            o.append(String.format("%s: %d decks, mulligan %.1f%% (screw %.1f%%)%n", leg.getFileName(), fs.size(),
                    100 * m / Math.max(1, fs.size()), 100 * sc / Math.max(1, fs.size())));
        }
        return o.toString();
    }

    /** {share mulliganed, share screwed} of the opening 7s of these orders (handsDir's rule). */
    static double[] handStats(LimitedDeck ld, TreeMap<String, Integer> lands, Map<String, Fact> facts, int[][] orders) {
        final Object[] lay = limitedLayout(ld, canonicalSlots(lands), facts, orders);
        final int[] deck = (int[]) lay[0];
        final Land[] types = (Land[]) lay[1];
        final int nL = types.length;
        int mull = 0;
        int screw = 0;
        final Land[] hand = new Land[7];
        for (int[] o : orders) {
            int nh = 0;
            final int[] spells = new int[7];
            int ns = 0;
            for (int i = 0; i < 7; i++) {
                final int c = deck[o[i]];
                if (c < nL) {
                    hand[nh++] = types[c];
                } else {
                    spells[ns++] = c - nL;
                }
            }
            if (nh < 2 || nh > 5) {
                mull++;
                continue;
            }
            final Land[] g = granted(hand, nh);
            boolean ok = false;
            for (int k = 0; k < ns && !ok; k++) {
                final int t = spells[k];
                ok = ld.sp.mv[t] <= Math.min(nh, 3) && pay(g, nh, ld.sp.pips[t], ld.sp.mv[t]) >= 0;
            }
            if (!ok) {
                mull++;
                screw++;
            }
        }
        return new double[]{(double) mull / orders.length, (double) screw / orders.length};
    }

    private static String solvedRows(int pod, int seat, DumpedDeck d, Map<String, Fact> facts, Map<String, Double> tab,
                                     int samples, boolean ownLands) {
        final LimitedDeck ld = new LimitedDeck(d.spells, d.landCards);
        final double[] worth = worthOf(ld, tab);
        final TreeMap<String, Integer> lands = ownLands ? d.own : solveLimited(ld, d.nLands, facts,
                LAB_ORDERS.computeIfAbsent(-d.size, k -> orders(NetBuilder.LIMITED_MANA_SAMPLES, 1, d.size)), worth,
                d.poolLands, liveLands(d.spells.keySet(), d.landCards), 50);
        final Profile pr = limitedProfile(ld, lands, facts,
                LAB_ORDERS.computeIfAbsent(d.size, k -> orders(samples, 1, d.size)));
        final StringBuilder landStr = new StringBuilder();
        for (Map.Entry<String, Integer> e : lands.entrySet()) {
            landStr.append(landStr.length() == 0 ? "" : " ").append(e.getValue()).append(' ').append(e.getKey());
        }
        final StringBuilder sb = new StringBuilder();
        for (int j = 0; j < ld.sp.names.size(); j++) {
            sb.append(pod).append('\t').append(seat).append('\t').append(ld.sp.names.get(j)).append('\t')
                    .append(ld.sp.counts[j]).append('\t').append(ld.draws[j]).append('\t').append(ld.xs[j] ? 1 : 0);
            for (int t = 0; t < TURNS; t++) {
                sb.append('\t').append(String.format(java.util.Locale.ROOT, "%.4f", pr.castBy[t][j]));
            }
            sb.append('\t').append(String.format(java.util.Locale.ROOT, "%.4f", pr.handEnd[j])).append('\t')
                    .append(String.format(java.util.Locale.ROOT, "%.4f", pr.spent)).append('\t').append(landStr)
                    .append('\n');
        }
        return sb.toString();
    }

    public static void main(String[] args) throws IOException {
        System.out.println(AzFlags.describe());   // what this run resolved every switch to
        if (args.length > 0 && args[0].equals("--batch")) {
            batch(args);
            return;
        }
        if (args.length > 0 && args[0].equals("--hull-batch")) {
            hullBatch(args);
            return;
        }
        if (args.length > 0 && args[0].equals("--replay")) {
            try {
                replay(Paths.get(args[1]), Paths.get(args[2]), Integer.parseInt(args[3]),
                        args.length > 4 ? Integer.parseInt(args[4]) : 8);
            } catch (Exception e) {
                throw new IOException(e);
            }
            System.exit(0);
        }
        // *** EVERY CHUNK IN ONE JVM. *** --replay-all TURNS THREADS CHUNK OUT [CHUNK OUT ...] and --castability-all
        // ORDERS VARIANTS THREADS CHUNK OUT [...] run --replay / --castability on each pair in turn: the same function
        // per chunk (each resumes its own OUT and opens and closes its own pool), with Forge's start-up paid once, not
        // once per chunk. The loop's joint refit replays every kept generation every generation.
        if (args.length > 0 && (args[0].equals("--replay-all") || args[0].equals("--castability-all"))) {
            final boolean rep = args[0].equals("--replay-all");
            final int first = rep ? 3 : 4;
            if (args.length < first + 2 || (args.length - first) % 2 != 0) {
                throw new IllegalArgumentException(args[0] + " needs " + (rep ? "TURNS THREADS" : "ORDERS VARIANTS THREADS")
                        + " then CHUNK OUT pairs");
            }
            try {
                for (int k = first; k < args.length; k += 2) {
                    if (rep) {
                        replay(Paths.get(args[k]), Paths.get(args[k + 1]), Integer.parseInt(args[1]),
                                Integer.parseInt(args[2]));
                    } else {
                        castability(Paths.get(args[k]), Paths.get(args[k + 1]), Integer.parseInt(args[1]),
                                Integer.parseInt(args[2]), Integer.parseInt(args[3]));
                    }
                }
            } catch (Exception e) {
                throw new IOException(e);
            }
            System.exit(0);
        }
        if (args.length > 0 && args[0].equals("--castability")) {
            try {
                castability(Paths.get(args[1]), Paths.get(args[2]), Integer.parseInt(args[3]), Integer.parseInt(args[4]),
                        args.length > 5 ? Integer.parseInt(args[5]) : 8);
            } catch (Exception e) {
                throw new IOException(e);
            }
            System.exit(0);
        }
        if (args.length > 0 && args[0].equals("--limited-serve")) {
            try {
                limitedServe(Paths.get(args[1]));
            } catch (Exception e) {
                throw new IOException(e);
            }
            System.exit(0);
        }
        final Map<String, Fact> facts = readFacts(Paths.get(args[0]));
        final TreeMap<String, int[]> costs = new TreeMap<>();
        final Map<String, Integer> copies = new HashMap<>();
        for (String l : Files.readAllLines(Paths.get(args[1]), StandardCharsets.UTF_8)) {
            if (l.isBlank()) {
                continue;
            }
            final String[] f = l.split("\t");
            costs.put(f[0], new int[]{Integer.parseInt(f[2]), Integer.parseInt(f[3]), Integer.parseInt(f[4]),
                    Integer.parseInt(f[5]), Integer.parseInt(f[6]), Integer.parseInt(f[7]),
                    f.length > 8 ? Integer.parseInt(f[8]) : 0, f.length > 9 ? Integer.parseInt(f[9]) : 0});
            copies.put(f[0], Integer.parseInt(f[1]));
        }
        final TreeMap<String, Integer> own = new TreeMap<>();
        for (String l : Files.readAllLines(Paths.get(args[2]), StandardCharsets.UTF_8)) {
            if (!l.isBlank()) {
                final String[] f = l.split("\t");
                own.put(f[0], Integer.parseInt(f[1]));
            }
        }
        final int[][] ords = orders(Integer.parseInt(args[3]), Long.parseLong(args[4]));
        setParallelism(args.length > 5 ? Integer.parseInt(args[5]) : 1);
        final Spells sp = new Spells(costs, copies);
        final long[] o = evaluate(sp, own, facts, ords);
        int nLands = 0;
        for (int q : own.values()) {
            nLands += q;
        }
        final Teacher[] ts = teachers(sp, nLands, facts, ords);
        System.out.println("own\t" + o[0] + "\t" + o[1]);
        for (int k = 0; k < ts.length; k++) {
            System.out.println("teacher\t" + TEACHERS[k] + "\t" + ts[k].spent + "\t" + ts[k].life);
            final StringBuilder b = new StringBuilder("base\t" + TEACHERS[k]);
            for (Map.Entry<String, Integer> e : ts[k].base.entrySet()) {
                b.append('\t').append(e.getKey()).append('=').append(e.getValue());
            }
            System.out.println(b);
        }
        final List<Teacher> hl = hull(sp, nLands, facts, ords, 50);
        for (int k = 0; k < hl.size(); k++) {
            final StringBuilder b = new StringBuilder("hull\t" + k + "\t" + hl.get(k).spent + "\t" + hl.get(k).life);
            for (Map.Entry<String, Integer> e : hl.get(k).base.entrySet()) {
                b.append('\t').append(e.getKey()).append('=').append(e.getValue());
            }
            System.out.println(b);
        }
        final Teacher t = ts[0];
        final List<String> names = new ArrayList<>(new java.util.TreeSet<>(facts.keySet()));
        final Map<String, long[]> d = deltas(sp, t, facts, names, ords);
        for (String n : names) {
            final long[] x = d.get(n);
            System.out.println("delta\t" + n + "\t" + x[0] + "\t" + x[1]);
        }
        setParallelism(1);
    }
}
