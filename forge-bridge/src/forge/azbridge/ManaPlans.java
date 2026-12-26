package forge.azbridge;

import forge.card.mana.ManaAtom;
import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostShard;
import forge.game.Game;
import forge.game.ability.AbilityUtils;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.card.CardLists;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayLife;
import forge.game.cost.CostSacrifice;
import forge.game.cost.CostTap;
import forge.game.cost.CostTapType;
import forge.game.keyword.Keyword;
import forge.game.mana.Mana;
import forge.game.mana.ManaPool;
import forge.game.player.Player;
import forge.game.replacement.ReplacementType;
import forge.game.spellability.AbilityManaPart;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Which sources should pay a cost -- enumerated, canonicalised on the RESIDUAL, and dominance-filtered.
 *
 * <p>Forge decides this ({@code ComputerUtilMana}) unless a spell candidate carries a plan. The choice matters
 * whenever two payments leave you in genuinely different positions: tapping Llanowar Elves for {G} costs a blocker,
 * tapping a Forest costs a mana, a painland's colour costs a life, delving costs graveyard cards, convoking costs the
 * creatures' attacks and blocks. None dominates the others, so it is a real decision -- and it is NOT expressible as a
 * "don't tap creatures" heuristic.
 *
 * <p>Canonicalise on what SURVIVES the payment, not on which physical permanents were used: two plans leaving the
 * same colours producible, the same side effects incurred, the same life paid and the same number of cards delved
 * are interchangeable. Then drop dominated plans -- A dominates B when A leaves at least as much of every colour and
 * incurs no cost B does not. In the common case exactly one plan survives and there is nothing to ask.
 *
 * <p>Three things make up "what survives": untapped sources, mana already FLOATING in the pool, and the SURPLUS a
 * plan itself leaves behind (tapping a 2-mana rock for a 1-mana spell floats one). Triggered mana abilities (Wild
 * Growth, Crypt Ghast) are safe without being modelled: they can only ADD mana, so the worst case is a bigger surplus
 * than predicted, and that surplus lands in the pool where the next plan reads it.
 *
 * <p>A source is modelled from its mana abilities as they are NOW: each colour it can make, how much one activation
 * makes (a formula -- devotion, counters -- evaluated now, an ability whose condition fails now not counted), the life
 * it costs (a PayLife part, a painland's damage), the mana it costs itself (Nykthos), and any other cost it carries
 * (sacrificing itself, tapping a creature) as a named side effect. Those are its COLOUR MODES (0..5), one colour per
 * activation. An activation that makes several mana at once in more than one colour, or costs coloured mana (a Signet's
 * {W}{U} for {1}, a bounce land's {W}{U}, a filter land's {W}{W}/{W}{U}/{U}{U} for {W/U}) is a BUNDLE MODE ({@link
 * Bundle}, numbered from {@link #BUNDLE}): it yields a fixed mix of colours, and its own cost, coloured or not, is paid
 * by the plan's other mana before its mana exists. An ability we cannot express in either form is left out, and COUNTED
 * BY CARD ({@link #unmodelledReadout}): the source's other abilities still count, and a silent omission once turned
 * every filter land into a colourless land unnoticed. Only an effect that REPLACES mana production (Contamination)
 * refuses the whole board, because it changes what every tap yields.
 *
 * <p>This class stays SIDE-EFFECT FREE: it reads the game and returns plans, it never taps anything. {@link
 * ExternalController} executes a chosen plan: it floats the plan's mana, stages its convoke creatures and delve count
 * for Forge's cost adjustment, and lets Forge's own payment spend the pool (see its {@code payManaCost}).
 */
final class ManaPlans {
    private ManaPlans() {
    }

    /** WUBRG plus colorless. Colorless pays generic only; there are no {C} pips to plan for. */
    private static final String[] COLORS = {"W", "U", "B", "R", "G", "C"};
    private static final String[] COLOR_LONG = {"white", "blue", "black", "red", "green", "colorless"};
    private static final int COLORLESS = 5;
    /**
     * {@link Mana#getColor()} returns a MANA ATOM, not a MagicColor. The two agree on WUBRG
     * (1/2/4/8/16) and disagree on colorless: {@code ManaAtom.COLORLESS} is 32 while
     * {@code MagicColor.COLORLESS} is 0. Using the MagicColor constants here matched every colored
     * mana and silently dropped every colorless one -- which looked exactly like "the surplus from a
     * two-mana rock never reached the pool".
     */
    private static final byte[] COLOR_BYTES = {
            (byte) ManaAtom.WHITE, (byte) ManaAtom.BLUE, (byte) ManaAtom.BLACK,
            (byte) ManaAtom.RED, (byte) ManaAtom.GREEN, (byte) ManaAtom.COLORLESS,
    };
    private static final ManaCostShard[] SHARDS = {
            ManaCostShard.WHITE, ManaCostShard.BLUE, ManaCostShard.BLACK,
            ManaCostShard.RED, ManaCostShard.GREEN,
    };
    /** Order in which floating mana is spent on generic: colorless first, then WUBRG. */
    private static final int[] GENERIC_PREFERENCE = {COLORLESS, 0, 1, 2, 3, 4};
    /** Enumeration is a product over groups of identical sources; refuse rather than hang past this many. */
    private static final int MAX_COMBOS = 40_000;
    private static final int NONE = Integer.MAX_VALUE;

    /** Set while plans are being computed: delve and convoke answer "none" so the cost due is read without them. */
    static final ThreadLocal<Boolean> PLANNING = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /** A source of mana, or of payment: one activation (or one convoke tap) of one card. */
    static final class Source {
        final Card card;
        final boolean[] colors = new boolean[COLORS.length];
        /** Mana of each colour one activation makes. A source is activated ONCE, in one colour. */
        final int[] amt = new int[COLORS.length];
        /** Life paid to make each colour (the cheapest ability making it). */
        final int[] life = new int[COLORS.length];
        /** Tapping this costs something beyond the mana -- see {@link #forfeitsMoreThanMana}. */
        final boolean nonFungible;
        /** The loose measurement path's per-activation amount. */
        int amount = 1;
        /** Generic mana the activation for each colour itself costs (Nykthos's devotion: {2}; its {C}: nothing), paid
         *  by the plan's other mana. Per colour, like amount and life: one card's abilities differ in it. */
        final int[] cost = new int[COLORS.length];
        /** A named cost beyond the tap (sacrificing it, tapping another creature); null when none. */
        String sideEffect;
        /** A creature tapped for convoke: one generic, or one mana of a colour it has. It makes no mana later. */
        boolean convoke;
        /** The activation chooses its colour while resolving (Nykthos); the plan's colour is staged at execution. */
        boolean choosesColor;
        /** Bundle modes, mode {@link #BUNDLE} + i: activations the colour modes cannot express (see the class note). */
        final List<Bundle> bundles = new ArrayList<>(0);
        private String bundlesKey;

        /** The bundles as text, built once: sources are complete before plans compare them. */
        String bundlesKey() {
            if (bundlesKey == null) {
                bundlesKey = bundles.toString();
            }
            return bundlesKey;
        }
        /** The activation also taps ONE other permanent (Springleaf Drum's "tap an untapped creature you control"), and
         *  the ability that does: each plan names the permanent ({@link #assignTapOther}), or null. */
        CostTapType tapOther;
        SpellAbility tapOtherSa;

        Source(Card card, boolean nonFungible) {
            this.card = card;
            this.nonFungible = nonFungible;
            Arrays.fill(life, NONE);
        }

        private String keyCache;

        /** Identical sources share a key, so a plan counts how many of them it taps rather than which. */
        String key() {
            if (keyCache == null) {
                keyCache = keyOf();
            }
            return keyCache;
        }

        private String keyOf() {
            return (convoke ? "convoke:" : "") + (nonFungible || convoke ? card.getName() : "") + Arrays.toString(colors)
                    + Arrays.toString(amt) + Arrays.toString(life) + "|" + Arrays.toString(cost) + "|" + sideEffect + "|"
                    + choosesColor + (bundles.isEmpty() ? "" : "|B" + bundles);
        }
    }

    /** The first bundle mode: modes below it are the colour modes, one colour per activation. */
    static final int BUNDLE = 6;

    /**
     * One activation as a bundle: the mana of each colour it makes at once, the life it costs, and the mana it costs
     * (generic, coloured pips, two-colour hybrid pips), which the plan's OTHER mana pays before this mana exists.
     */
    static final class Bundle {
        final int[] yield = new int[COLORS.length];
        final int life;
        final int costGeneric;
        final int[] costPips = new int[COLORS.length];
        final List<boolean[]> costHybrid;
        /** The ability's position among the card's mana abilities, and the express choice of a combo or any-colour
         *  ability ("W U"), or null: what execution activates, exactly as planned. */
        final int ability;
        final String express;
        /** Tapping the card pays the spell directly (convoke, improvise): no mana, no activation, only this spell. */
        final boolean tapPay;
        /** The mana may be spent only on what this allows (Cavern of Souls, Eldrazi Temple), or null: a spell's plans
         *  keep the mode only when the spell qualifies ({@link #forSpell}). */
        final AbilityManaPart restrict;
        /** The card whose ability this mode activates when it is not the source's own (an altar sacrificing this
         *  source), or null; and what the mode alone forfeits ("sacrifice X to Ashnod's Altar"), or null. */
        final Card host;
        final String side;
        /** The colour staged while the activation runs when it is not the yield's own mask: a land enchanted by Verdant
         *  Haven yields its colour plus one more, and only the extra colour is a choice (its trigger reads the stage). */
        byte stageOverride;

        Bundle(int[] yield, int life, int costGeneric, int[] costPips, List<boolean[]> costHybrid, int ability,
               String express) {
            this(yield, life, costGeneric, costPips, costHybrid, ability, express, false);
        }

        Bundle(int[] yield, int life, int costGeneric, int[] costPips, List<boolean[]> costHybrid, int ability,
               String express, boolean tapPay) {
            this(yield, life, costGeneric, costPips, costHybrid, ability, express, tapPay, null);
        }

        Bundle(int[] yield, int life, int costGeneric, int[] costPips, List<boolean[]> costHybrid, int ability,
               String express, boolean tapPay, AbilityManaPart restrict) {
            this(yield, life, costGeneric, costPips, costHybrid, ability, express, tapPay, restrict, null, null);
        }

        Bundle(int[] yield, int life, int costGeneric, int[] costPips, List<boolean[]> costHybrid, int ability,
               String express, boolean tapPay, AbilityManaPart restrict, Card host, String side) {
            this.host = host;
            this.side = side;
            this.tapPay = tapPay;
            this.restrict = restrict;
            System.arraycopy(yield, 0, this.yield, 0, this.yield.length);
            this.life = life;
            this.costGeneric = costGeneric;
            System.arraycopy(costPips, 0, this.costPips, 0, this.costPips.length);
            this.costHybrid = costHybrid;
            this.ability = ability;
            this.express = express;
        }

        boolean costly() {
            if (costGeneric > 0 || !costHybrid.isEmpty()) {
                return true;
            }
            for (int v : costPips) {
                if (v > 0) {
                    return true;
                }
            }
            return false;
        }

        int total() {
            int n = 0;
            for (int v : yield) {
                n += v;
            }
            return n;
        }

        @Override
        public String toString() {
            final StringBuilder sb = new StringBuilder(Arrays.toString(yield)).append('L').append(life).append('G')
                    .append(costGeneric).append(Arrays.toString(costPips));
            for (boolean[] h : costHybrid) {
                sb.append('H').append(Arrays.toString(h));
            }
            return sb.append(express == null ? "" : "E" + express).append(tapPay ? "T" : "")
                    .append(restrict == null ? "" : "R" + restrict.getManaRestrictions() + "/" + restrict.getExtraManaRestriction())
                    .append(host == null ? "" : "@" + host.getName()).toString();
        }
    }

    /** Mana of colour {@code c} that source {@code s} makes in mode {@code m}. */
    static int out(Source s, int m, int c) {
        return m < BUNDLE ? (m == c ? s.amt[c] : 0) : s.bundles.get(m - BUNDLE).yield[c];
    }

    private static int lifeOf(Source s, int m) {
        return m < BUNDLE ? (s.life[m] == NONE ? 0 : s.life[m]) : s.bundles.get(m - BUNDLE).life;
    }

    private static int genericCostOf(Source s, int m) {
        return m < BUNDLE ? s.cost[m] : s.bundles.get(m - BUNDLE).costGeneric;
    }

    /** Mode {@code m} of {@code s} taps the card to pay the spell itself (convoke, improvise): it makes no mana, pays
     *  only a pip or generic of this spell, never an activation's cost, and leaves nothing floating. */
    static boolean isTapPay(Source s, int m) {
        return s.convoke || (m >= BUNDLE && s.bundles.get(m - BUNDLE).tapPay);
    }

    /** Mode {@code m} of {@code s} is restricted mana: it pays only a spell it was kept for, never an activation cost. */
    private static boolean isRestricted(Source s, int m) {
        return m >= BUNDLE && s.bundles.get(m - BUNDLE).restrict != null;
    }

    /** Mode {@code m} of {@code s} can pay another activation's own cost: it makes plain mana and costs none itself. */
    private static boolean paysCosts(Source s, int m) {
        return !isTapPay(s, m) && !costly(s, m) && !isRestricted(s, m);
    }

    /** Mode {@code m} of {@code s} costs mana itself, so it cannot pay another activation's cost. */
    private static boolean costly(Source s, int m) {
        return m < BUNDLE ? s.cost[m] > 0 : s.bundles.get(m - BUNDLE).costly();
    }

    /** The largest single activation of {@code s}, over its colour and bundle modes. */
    private static int maxAmount(Source s) {
        int mx = 0;
        for (int a : s.amt) {
            mx = Math.max(mx, a);
        }
        for (Bundle b : s.bundles) {
            mx = Math.max(mx, b.total());
        }
        return mx;
    }

    /**
     * What a payment LEAVES, exactly: the mana sources still untapped (each with its colours, amounts and costs), the
     * mana floating (the pool's leftover and the payment's own surplus), the named side effects incurred, the life paid
     * and the cards delved. Per-colour totals are NOT enough: a tri-land left with a Forest totals W1 B1 G2 and
     * a Plains left with a Swamp totals W1 B1, yet only the second can make {W}{B}; on totals the first would
     * "dominate" it and the one plan keeping {W}{B} open would be pruned.
     */
    static final class Residual {
        final int[] pool = new int[COLORS.length];
        final List<Source> left = new ArrayList<>();
        final Set<String> sideEffects = new java.util.TreeSet<>();
        int life;
        int delve;
        private String sig;

        /** After the life or the choice pips change: the signature is recomputed. */
        void invalidate() {
            sig = null;
            cap = null;
        }

        private int[] cap;

        /** Two payments with the same signature are interchangeable. */
        String signature() {
            if (sig == null) {
                sig = noLife() + "|L" + life;
            }
            return sig;
        }

        String noLife() {
            final List<String> keys = new ArrayList<>();
            for (Source s : left) {
                keys.add(s.key());
            }
            java.util.Collections.sort(keys);
            return Arrays.toString(pool) + "|" + String.join(";", keys) + "|" + String.join("+", sideEffects)
                    + "|D" + delve;
        }

        /** Mana producible per colour afterwards (each source counted in every colour it makes): the net's view.
         *  Computed once (the dominance pass asks it of every pair of plans); read only. */
        int[] capability() {
            if (cap == null) {
                cap = capability0();
            }
            return cap;
        }

        private int[] capability0() {
            final int[] out = pool.clone();
            for (Source s : left) {
                for (int c = 0; c < COLORS.length; c++) {
                    int v = s.colors[c] ? s.amt[c] : 0;
                    for (Bundle b : s.bundles) {
                        if (!b.tapPay && b.restrict == null) {
                            v = Math.max(v, b.yield[c]);
                        }
                    }
                    out[c] += v;
                }
            }
            return out;
        }

        /**
         * How far this leaves more than {@code o} when it is at least as good in every respect -- every source o leaves
         * matched to a distinct one here that makes all its colours, as much, for no more life, no more mana and no
         * worse a tap; as much floating; no side effect, life or delve o does not incur -- or -1.
         */
        int covers(Residual o) {
            if (life > o.life || delve > o.delve || !o.sideEffects.containsAll(sideEffects)
                    || left.size() < o.left.size()) {
                return -1;
            }
            int gap = 0;
            for (int c = 0; c < COLORS.length; c++) {
                if (pool[c] < o.pool[c]) {
                    return -1;
                }
                gap += pool[c] - o.pool[c];
            }
            final int[] ca = capability();
            final int[] cb = o.capability();
            for (int c = 0; c < COLORS.length; c++) {
                if (ca[c] < cb[c]) {
                    return -1;               // necessary for a matching; cheap
                }
            }
            final int[] matchOf = new int[left.size()];
            Arrays.fill(matchOf, -1);
            for (int j = 0; j < o.left.size(); j++) {
                if (!augment(o.left.get(j), j, o, new boolean[left.size()], matchOf)) {
                    return -1;
                }
            }
            return gap + (left.size() - o.left.size()) + (o.life - life) + (o.delve - delve)
                    + (o.sideEffects.size() - sideEffects.size());
        }

        private boolean augment(Source want, int j, Residual o, boolean[] seen, int[] matchOf) {
            for (int i = 0; i < left.size(); i++) {
                if (seen[i] || !sourceCovers(left.get(i), want)) {
                    continue;
                }
                seen[i] = true;
                if (matchOf[i] < 0 || augment(o.left.get(matchOf[i]), matchOf[i], o, seen, matchOf)) {
                    matchOf[i] = j;
                    return true;
                }
            }
            return false;
        }
    }

    /** Source a can do everything source b can: its colours, as much of each, for no more life, mana or forfeit. */
    static boolean sourceCovers(Source a, Source b) {
        if ((a.nonFungible && !b.nonFungible) || (a.sideEffect != null && b.sideEffect == null)) {
            return false;
        }
        for (int c = 0; c < COLORS.length; c++) {
            if (b.colors[c] && (!a.colors[c] || a.amt[c] < b.amt[c] || a.life[c] > b.life[c] || a.cost[c] > b.cost[c])) {
                return false;
            }
        }
        // b's bundles: covered only by the same bundles (a conservative cover keeps a plan; a wrong one prunes it)
        return b.bundles.isEmpty() || b.bundlesKey().equals(a.bundlesKey());
    }

    /** A candidate payment: which sources are activated (and in which colour), what convokes, how much delves. */
    static final class Plan {
        final List<Source> tapped = new ArrayList<>();
        /** Parallel to {@link #tapped}: the colour each source is activated for (convoke: the colour it pays). */
        final List<Integer> colors = new ArrayList<>();
        /** Parallel to {@link #tapped}: a source whose mana pays the plan's mana-costing activations (Nykthos's {2}). */
        final List<Boolean> payer = new ArrayList<>();
        /** Per colour: phyrexian pips this plan pays with 2 life each, and {2/X} pips it pays as two generic. */
        final int[] phyLife = new int[COLORS.length];
        final int[] twoGeneric = new int[COLORS.length];
        /** Index into {@link #tapped} -> the permanent that source's activation taps besides itself (Springleaf Drum). */
        final Map<Integer, Card> tapOther = new java.util.HashMap<>();
        /** Per colour: floating mana the plan spends on the spell's pips (Demand.poolToPips). */
        final int[] poolKept = new int[COLORS.length];
        final Residual res = new Residual();

        boolean dominates(Plan other) {
            return res.covers(other.res) >= 0 && !res.signature().equals(other.res.signature());
        }

        String signature() {
            return res.signature() + (choices() ? "|P" + Arrays.toString(phyLife) + Arrays.toString(twoGeneric) : "");
        }

        boolean choices() {
            for (int c = 0; c < COLORS.length; c++) {
                if (phyLife[c] != 0 || twoGeneric[c] != 0) {
                    return true;
                }
            }
            return false;
        }
    }

    /**
     * A cost as plain pips per colour ({C} is the colourless pip: colourless mana only), generic, two-colour hybrid
     * pips, and the pips that are a CHOICE: a phyrexian pip ({B/P}) paid by its colour or by 2 life, and a {2/W} pip paid
     * by its colour or by two generic. {@link #plans} enumerates the choices, each assignment its own plans, and the
     * judge ranks them with everything else; the chosen plan carries its assignment to execution
     * (ExternalController.payManaCost rewrites the cost so Forge's payment makes no choice of its own).
     */
    static final class Requirement {
        final int[] pips = new int[COLORS.length];
        int generic;
        /** Two-colour hybrid pips ({G/U}, {C/W}): each payable by either kind it names. */
        final List<boolean[]> hybrid = new ArrayList<>();
        /** Phyrexian pips, by colour: each pays as that colour or as 2 life. */
        final List<Integer> phyrexian = new ArrayList<>(0);
        /** {2/W}-style pips, by colour: each pays as that colour or as two generic. */
        final List<Integer> twoOr = new ArrayList<>(0);
        /** Life the payer may spend on this payment, phyrexian pips and the sources' own life together (keeping at least
         *  1 unless it cannot lose for 0 life): {@link #lifeCapOf}. */
        int lifeCap;
        /** A shard we do not model (snow, a three-colour or phyrexian-hybrid shard). */
        boolean unsupported;
        /** {X} shards not yet announced: such a cost is planned only at a chosen X ({@link #maxPayableX}). */
        int xShards;
        /** The permanent the ability's own {T} cost taps (outlast's host), or null: no tap-another source may tap it. */
        Card costTapsHost;

        private Requirement() {
        }

        private Requirement(ManaCost cost) {
            for (ManaCostShard sh : cost) {
                if (sh == ManaCostShard.X) {
                    xShards++;                 // X is announced while casting; the cost due then has none
                    continue;
                }
                if (sh.isSnow()) {
                    unsupported = true;
                    unsupportedShard(sh);
                    continue;
                }
                final boolean[] cs = new boolean[COLORS.length];
                int n = 0;
                for (int i = 0; i < COLORS.length; i++) {
                    if ((sh.getColorMask() & COLOR_BYTES[i]) != 0) {
                        cs[i] = true;
                        n++;
                    }
                }
                if (sh.isPhyrexian() || sh.isOr2Generic()) {
                    int c = -1;
                    for (int i = 0; i < COLORLESS; i++) {
                        if (cs[i]) {
                            c = c < 0 ? i : -2;
                        }
                    }
                    if (c < 0) {
                        unsupported = true;    // a phyrexian hybrid ({G/U/P}): two colours or life
                        unsupportedShard(sh);
                    } else {
                        (sh.isPhyrexian() ? phyrexian : twoOr).add(c);
                    }
                    continue;
                }
                if (n == 1) {
                    for (int i = 0; i < COLORS.length; i++) {
                        if (cs[i]) {
                            pips[i]++;
                        }
                    }
                } else if (n == 2) {
                    hybrid.add(cs);
                } else {
                    unsupported = true;
                    unsupportedShard(sh);
                }
            }
            generic = cost.getGenericCost();
        }

        /** This cost with every choice made: {@code life[i]} pays phyrexian pip i with life, {@code two[i]} pays
         *  {2/X} pip i as two generic. */
        Requirement assigned(boolean[] life, boolean[] two) {
            final Requirement r = new Requirement();
            System.arraycopy(pips, 0, r.pips, 0, pips.length);
            r.generic = generic;
            r.hybrid.addAll(hybrid);
            for (int i = 0; i < phyrexian.size(); i++) {
                if (!life[i]) {
                    r.pips[phyrexian.get(i)]++;
                }
            }
            for (int i = 0; i < twoOr.size(); i++) {
                if (two[i]) {
                    r.generic += 2;
                } else {
                    r.pips[twoOr.get(i)]++;
                }
            }
            return r;
        }

        Requirement copy() {
            final Requirement r = new Requirement();
            System.arraycopy(pips, 0, r.pips, 0, pips.length);
            r.generic = generic;
            r.hybrid.addAll(hybrid);
            r.phyrexian.addAll(phyrexian);
            r.twoOr.addAll(twoOr);
            r.lifeCap = lifeCap;
            r.costTapsHost = costTapsHost;
            r.unsupported = unsupported;
            return r;
        }

        int total() {
            int n = generic + hybrid.size() + phyrexian.size() + 2 * twoOr.size();
            for (int p : pips) {
                n += p;
            }
            return n;
        }
    }

    /**
     * maxPayableX's answer when no plan pays the cost even at X 0: the spell is not
     * payable now at all. Distinct from -1 (the planner cannot say: an unsupported shard, X still in the cost due), which a
     * caller must not read as "no X" -- nor this one as "cannot say".
     */
    static final int NO_X_PLAN = -2;

    /** The player has a mana source that costs life to use (Mana Confluence, a pain land's coloured mana). */
    static boolean hasLifeSource(Player player) {
        for (final Source s : payableSources(player)) {
            for (final int l : s.life) {
                if (l > 0 && l < Integer.MAX_VALUE / 4) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * *** THE LARGEST X THE PLANNER CAN PAY, FROM ITS OWN SOURCES. *** The plans for the cost at X 0 each leave a residual
     * (the sources still untapped, the mana still floating); the most X-spendable mana any of them leaves
     * ({@link #xSpendable}) is the candidate, the card's own XMax applied, and the exact plan search at that X confirms
     * it, stepping down (counted) when the residual's arithmetic overstated it. No other count bounds it: Nykthos's
     * devotion, a Signet's net mana and a filter land all raise X as far as the planner can pay. -1 when the cost is
     * outside what we plan (an unsupported shard, X still in the cost due); {@link #NO_X_PLAN} when no plan pays even X 0.
     */
    static int maxPayableX(SpellAbility sa, Player player) {
        final long azT = System.nanoTime();
        try {
            return maxPayableX0(sa, player);
        } finally {
            PROF_MAXX.add(System.nanoTime() - azT);
        }
    }

    /**
     * How many times {@code player} can pay {@code sa}'s mana cost now, up to {@code cap}: the most k for which one plan
     * pays k times the cost due (a pump activated k times in a row: each activation's mana from a different source), from
     * the planner's own sources and the pool. 0 when one activation has no plan; -1 when the cost is outside what we plan.
     */
    static int maxRepeats(SpellAbility sa, Player player, int cap) {
        final Object[] hs = tapPays(sa) || costTapsHost(sa) != null ? null : ManaTable.hallState(player);
        if (hs != null) {
            final Integer k = repeatsClosed(sa, player, cap, (int[]) hs[0], (Integer) hs[1], (Boolean) hs[2],
                    poolCounts(player));
            if (k != null) {
                return k;
            }
        }
        return maxRepeatsFrom(sa, player, cap, payableSources(player), poolCounts(player));
    }

    /** {@link #maxRepeats} from counts (ManaHall.maxRepeats), or null when they do not express it. */
    private static Integer repeatsClosed(SpellAbility sa, Player player, int cap, int[] n, int complex, boolean outlets,
                                        int[] pool) {
        final ManaCost due = manaDueQuietly(sa, player);
        if (due == null) {
            return null;
        }
        if (due.getCMC() == 0) {
            return cap;
        }
        final Integer k = ManaHall.maxRepeats(n, complex, outlets, pool, new Requirement(due), cap);
        if (k != null) {
            ManaHall.CLOSED_REPEATS.increment();
            if (ManaHall.AUDIT) {
                ManaHall.auditInt(k, maxRepeatsFrom(sa, player, cap, payableSources(player), pool), "repeats of " + sa);
            }
        }
        return k;
    }

    /**
     * {@link #maxRepeats} on {@code player}'s NEXT turn ({@link #sourcesNextTurn}, the pool empty): the crack-back's and
     * the race's question. Kept by the mana table until the player's sources change.
     */
    static int maxRepeatsNextTurn(SpellAbility sa, Player player, int cap) {
        final ManaCost due = manaDueQuietly(sa, player);
        final String key = "rep|" + sa.getId() + "|" + due + "|" + cap;
        return ManaTable.nextTurnAnswer(player, key, () -> {
            final List<Source> next = sourcesNextTurn(player);
            if (!tapPays(sa) && costTapsHost(sa) == null) {
                final int[][] cx = ManaHall.countsOf(next);
                final ManaCost d = manaDueQuietly(sa, player);
                if (d != null) {
                    final Integer k = d.getCMC() == 0 ? Integer.valueOf(cap)
                            : ManaHall.maxRepeats(cx[0], cx[1][0], false, new int[COLORS.length], new Requirement(d), cap);
                    if (k != null) {
                        ManaHall.CLOSED_REPEATS.increment();
                        return k;
                    }
                }
            }
            return maxRepeatsFrom(sa, player, cap, next, new int[COLORS.length]);
        });
    }

    private static int maxRepeatsFrom(SpellAbility sa, Player player, int cap, List<Source> base, int[] pool) {
        return maxRepeatsFrom(sa, null, player, cap, base, pool, null);
    }

    private static int maxRepeatsFrom(SpellAbility sa, ManaCost due1, Player player, int cap, List<Source> base,
                                      int[] pool, Set<Integer> tapFree) {
        final boolean was = PLANNING.get();
        PLANNING.set(Boolean.TRUE);
        try {
            sa.setActivatingPlayer(player);           // the cost's adjustments read who pays it
            final ManaCost due = due1 != null ? due1 : manaDue(sa, player);
            if (due == null) {
                return -1;
            }
            if (due.getCMC() == 0) {
                return cap;
            }
            final List<Source> sources = withTapPay(player, base, sa, tapFree);
            for (int n = 1; n <= cap; n++) {
                final Requirement r = repeatRequirement(sa, due, player, n);
                if (r == null) {
                    return n == 1 ? -1 : n - 1;
                }
                if (withoutSacAlone(plans(sources, r, pool, 0)).isEmpty()) {
                    return n - 1;
                }
            }
            return cap;
        } catch (Throwable t) {
            Failures.rethrowRetired(t);
            Failures.fail("ManaPlans.maxRepeats", t);
            return -1;
        } finally {
            PLANNING.set(was);
        }
    }

    /**
     * *** ONE REQUIREMENT FOR A REPEATED COST. *** {@code k} activations of {@code sa} in a row, each paying {@code due1}
     * (null: its own cost due now): the costs added up, with the ability's life cap and a cost that taps its host, as one
     * requirement. The count of repeats ({@link #maxRepeatsOn}, {@link #maxRepeats}) and the joint plans that pay them
     * ({@link #judgePlansRepeat}) all read this one requirement, so a count the search offers is one the judge can pay.
     * Null when the cost is outside what we plan.
     */
    static Requirement repeatRequirement(SpellAbility sa, ManaCost due1, Player player, int k) {
        final ManaCost due = due1 != null ? due1 : manaDue(sa, player);
        if (due == null || k < 1) {
            return null;
        }
        ManaCost total = due;
        for (int i = 1; i < k; i++) {
            total = ManaCost.combine(total, due);
        }
        final Requirement r = new Requirement(total);
        if (r.unsupported) {
            return null;
        }
        r.lifeCap = lifeCapOf(player, sa);
        r.costTapsHost = costTapsHost(sa);
        return r;
    }

    /**
     * {@link #maxRepeats} from {@code base} (the sources a search question leaves free) rather than everything the player
     * has, each activation paying {@code due1} (null: {@code sa}'s own cost), convoke and improvise tapping only
     * {@code tapFree}: in closed form on base's counts when they express it (ManaHall.maxRepeats), else the planner on
     * {@link #repeatRequirement}. -Daz.manahallaudit compares the closed answer with the planner's.
     */
    static int maxRepeatsOn(SpellAbility sa, ManaCost due1, Player player, int cap, List<Source> base,
                            Set<Integer> tapFree) {
        final int[] pool = poolCounts(player);
        if (!tapPays(sa) && costTapsHost(sa) == null) {
            final ManaCost due = due1 != null ? due1 : manaDueQuietly(sa, player);
            if (due != null) {
                if (due.getCMC() == 0) {
                    return cap;
                }
                final Object[] hs = ManaTable.hallState(player);
                final int[][] cx = ManaHall.countsOf(base);
                final Integer k = ManaHall.maxRepeats(cx[0], cx[1][0], hs == null || (Boolean) hs[2], pool,
                        new Requirement(due), cap);
                if (k != null) {
                    ManaHall.CLOSED_REPEATS.increment();
                    if (ManaHall.AUDIT) {
                        ManaHall.auditInt(k, maxRepeatsFrom(sa, due1, player, cap, base, pool, tapFree),
                                "repeats of " + sa + " on a free set");
                    }
                    return k;
                }
            }
        }
        return maxRepeatsFrom(sa, due1, player, cap, base, pool, tapFree);
    }

    /**
     * Every non-dominated plan paying {@code k} activations of {@code sa} together (each {@code due1}, null: its own
     * cost) from {@code payable}, convoke and improvise tapping only {@code tapFree}: {@link #judgePlans} on
     * {@link #repeatRequirement}, for the judge to rank by the board all k leave. Null when outside what we plan or
     * past {@code max}.
     */
    static List<Commitment> judgePlansRepeat(List<Source> payable, SpellAbility sa, ManaCost due1, Player player, int k,
                                             int max, Set<Integer> tapFree) {
        final Requirement req = repeatRequirement(sa, due1, player, k);
        if (req == null || req.total() == 0) {
            return null;
        }
        final List<Plan> plans = withoutSacAlone(plans(withTapPay(player, payable, sa, tapFree), req, poolCounts(player),
                0));
        final int np = plans.size();
        if (np == 0 || np > max) {
            if (np > max) {
                TOO_MANY_PLANS.incrementAndGet();
                Failures.fail("plans.pastCap", "more non-dominated plans than the judge ranks: Forge's AI pays");
            }
            return null;
        }
        final List<Commitment> out = new ArrayList<>();
        for (Plan p : plans) {
            out.add(new Commitment(p));
        }
        return out;
    }

    /**
     * *** A JOINT PLAN, PAID ONE CAST AT A TIME. *** {@code joint} pays {@code k} activations together, but each
     * activation is its own cast with its own payment. Activation n takes, from the joint plan's sources not yet spent,
     * the first plan (the planner's order) for one activation after which those left still pay the remaining
     * activations together: the k plans spend exactly the joint plan's sources, so the board the judge ranked is the
     * board they leave, and no activation strands the colour a later one needs. A source making more than its cast
     * needs leaves the rest floating for the next cast (the plan's residual pool), as the mana pool does within a step.
     * Null when no order of single-cast plans spends the joint plan's sources (counted).
     */
    static List<Commitment> splitRepeat(Commitment joint, SpellAbility sa, ManaCost due1, Player player, int k,
                                        List<Source> payable) {
        final Set<Integer> rem = new HashSet<>();
        for (int id : joint.cardIds) {
            rem.add(id);
        }
        for (int id : joint.convokeIds) {
            rem.add(id);
        }
        final int[] pool = poolCounts(player).clone();
        final Requirement one = repeatRequirement(sa, due1, player, 1);
        if (one == null) {
            return null;
        }
        final List<Commitment> out = new ArrayList<>();
        for (int n = 0; n < k; n++) {
            final List<Plan> plans = withoutSacAlone(plans(withTapPay(player, within(payable, rem), sa, rem), one,
                    pool, 0));
            Commitment pick = null;
            for (Plan p : plans) {
                final Commitment c = new Commitment(p);
                final Set<Integer> left = new HashSet<>(rem);
                for (int id : c.cardIds) {
                    left.remove(id);
                }
                for (int id : c.convokeIds) {
                    left.remove(id);
                }
                // what floats after this cast: the pool less what its pips took, plus its sources' surplus (Elvish
                // Archdruid's second {G}), which the next activation spends from the pool
                final int[] poolLeft = c.res.pool.clone();
                final Requirement rest = n == k - 1 ? null : repeatRequirement(sa, due1, player, k - n - 1);
                if (n == k - 1 || (rest != null && !withoutSacAlone(plans(withTapPay(player, within(payable, left), sa,
                        left), rest, poolLeft, 0)).isEmpty())) {
                    pick = c;
                    rem.clear();
                    rem.addAll(left);
                    System.arraycopy(poolLeft, 0, pool, 0, pool.length);
                    break;
                }
            }
            if (pick == null) {
                REPEAT_UNSPLIT.incrementAndGet();
                return null;
            }
            out.add(pick);
        }
        return out;
    }

    static final java.util.concurrent.atomic.AtomicLong REPEAT_UNSPLIT = new java.util.concurrent.atomic.AtomicLong();

    /** The sources of {@code payable} whose card is in {@code ids}, in order. */
    private static List<Source> within(List<Source> payable, Set<Integer> ids) {
        final List<Source> out = new ArrayList<>();
        for (Source x : payable) {
            if (x.card != null && ids.contains(x.card.getId())) {
                out.add(x);
            }
        }
        return out;
    }

    /**
     * Can {@code player} pay all of {@code sas} on their NEXT turn, together -- their costs due added up, each mana from a
     * different source, on {@link #sourcesNextTurn} less the cards {@code without} (a host whose cost taps or sacrifices
     * it makes no mana for the set), the pool empty? False when a cost is outside what we plan. Kept by the mana table
     * until the player's sources change.
     */
    static boolean paysTogetherNextTurn(List<SpellAbility> sas, Player player, java.util.Set<Integer> without) {
        final StringBuilder key = new StringBuilder("set|");
        for (SpellAbility sa : sas) {
            key.append(sa.getId()).append(':').append(manaDueQuietly(sa, player)).append(',');
        }
        key.append('|').append(new java.util.TreeSet<>(without));
        return ManaTable.nextTurnAnswer(player, key.toString(), () -> paysTogetherNextTurn0(sas, player, without) ? 1 : 0)
                == 1;
    }

    private static boolean paysTogetherNextTurn0(List<SpellAbility> sas, Player player, java.util.Set<Integer> without) {
        final boolean was = PLANNING.get();
        PLANNING.set(Boolean.TRUE);
        try {
            ManaCost total = null;
            for (SpellAbility sa : sas) {
                sa.setActivatingPlayer(player);       // the cost's adjustments read who pays it
                final ManaCost due = manaDue(sa, player);
                if (due == null) {
                    return false;
                }
                total = total == null ? due : ManaCost.combine(total, due);
            }
            if (total == null || total.getCMC() == 0) {
                return true;
            }
            final Requirement r = new Requirement(total);
            if (r.unsupported) {
                return false;
            }
            r.lifeCap = lifeCapOf(player, sas.get(0));
            final List<Source> src = new ArrayList<>();
            for (Source x : sourcesNextTurn(player)) {
                if (!without.contains(x.card.getId())) {
                    src.add(x);
                }
            }
            // Hall's condition on that turn's counts; the planner only where they do not express the board
            final int[][] cx = ManaHall.countsOf(src);
            final Boolean hall = ManaHall.answer(cx[0], cx[1][0], false, new int[COLORS.length], r, false, false);
            if (hall != null) {
                ManaHall.CLOSED_SETS.increment();
                if (ManaHall.AUDIT) {
                    ManaHall.audit(hall, !withoutSacAlone(plans(src, r, new int[COLORS.length], 0)).isEmpty(),
                            "a removal set next turn");
                }
                return hall;
            }
            return !withoutSacAlone(plans(src, r, new int[COLORS.length], 0)).isEmpty();
        } catch (Throwable t) {
            Failures.rethrowRetired(t);
            Failures.fail("ManaPlans.paysTogetherNextTurn", t);
            return false;
        } finally {
            PLANNING.set(was);
        }
    }

    /** {@link #manaDue} for a key: the cost due as text, or null; never throws. */
    private static ManaCost manaDueQuietly(SpellAbility sa, Player player) {
        final boolean was = PLANNING.get();
        PLANNING.set(Boolean.TRUE);
        try {
            sa.setActivatingPlayer(player);           // the cost's adjustments read who pays it
            return manaDue(sa, player);
        } finally {
            PLANNING.set(was);
        }
    }

    /**
     * The player's mana sources on their NEXT turn: the planner's own model of each card ({@link #sourceOf}) as that
     * turn finds it -- untapped, and no creature summoning-sick -- except a tapped card its controller's untap step will
     * not untap ({@link #staysTapped}), which keeps only its abilities that do not tap. From the mana table's maintained
     * models where it serves; else read from the battlefield. The pool is empty then.
     */
    static List<Source> sourcesNextTurn(Player player) {
        final List<Source> t = ManaTable.sourcesNextTurn(player);
        if (t != null) {
            return t;
        }
        if (player == null || manaProductionIsReplaced(player.getGame())) {
            return List.of();
        }
        final List<Source> out = new ArrayList<>();
        for (Card c : player.getZone(ZoneType.Battlefield).getCards()) {
            final Source x = sourceOf(c, player, true, staysTapped(c));
            if (x != null) {
                out.add(x);
            }
        }
        return withFodder(player, out, null, null, null);
    }

    /** A tapped card its controller's untap step will not untap: the engine's own answer (Sleep, Claustrophobia, frost). */
    static boolean staysTapped(Card c) {
        try {
            return c.isTapped() && !c.canUntap(c.getController(), true);
        } catch (RuntimeException e) {
            Failures.fail("ManaPlans.staysTapped", e);
            return c.isTapped();
        }
    }

    /** X candidates the exact search refuted, summed over the steps down: the residual arithmetic's overstatement. */
    static final java.util.concurrent.atomic.AtomicLong X_BOUND_STEPPED = new java.util.concurrent.atomic.AtomicLong();

    private static int maxPayableX0(SpellAbility sa, Player player) {
        if (sa == null || player == null || sa.getPayCosts() == null || sa.getPayCosts().getCostMana() == null
                || sa.getPayCosts().getCostMana().getAmountOfX() == 0) {
            return -1;
        }
        final Integer closed = maxPayableXClosed(sa, player);
        if (closed != null) {
            ManaHall.CLOSED_X.increment();
            if (ManaHall.AUDIT) {
                ManaHall.auditInt(closed, maxPayableXPlanned(sa, player), "max X of " + sa);
            }
            return closed;
        }
        return maxPayableXPlanned(sa, player);
    }

    /**
     * {@link #maxPayableX} from the mana table's maintained counts (ManaHall.maxX: Hall's condition in closed form), the
     * card's XMax applied; null when the counts do not express the board or the cost (an unexpressed source, an outlet,
     * convoke, improvise or delve, a cost that taps its own host, Phyrexian pips, "one mana of each colour on X"): the
     * planner answers those.
     */
    private static Integer maxPayableXClosed(SpellAbility sa, Player player) {
        final Object[] hs = ManaTable.hallState(player);
        if (hs == null) {
            return null;
        }
        return maxXOnCounts(sa, player, (int[]) hs[0], (Integer) hs[1], (Boolean) hs[2]);
    }

    /**
     * The most X {@code sa} can be paid at from {@code sources} alone (an attack's free sources: its attackers tapped),
     * in closed form on their counts (ManaHall.countsOf), the card's XMax applied; null when the counts do not express
     * them or the cost (the planner's own rules as {@link #maxPayableXClosed}).
     */
    static Integer maxPayableXFrom(SpellAbility sa, Player player, List<Source> sources) {
        final Object[] hs = ManaTable.hallState(player);
        final int[][] cx = ManaHall.countsOf(sources);
        return maxXOnCounts(sa, player, cx[0], cx[1][0], hs == null || (Boolean) hs[2]);
    }

    private static Integer maxXOnCounts(SpellAbility sa, Player player, int[] n, int complex, boolean outlets) {
        if (delves(sa) || tapPays(sa) || costTapsHost(sa) != null || (sa.getHostCard() != null && sa.getHostCard().hasKeyword(
                "Spend only colored mana on X. No more than one mana of each color may be spent this way."))) {
            return null;
        }
        final boolean was = PLANNING.get();
        final Integer xWas = sa.getXManaCostPaid();
        PLANNING.set(Boolean.TRUE);
        try {
            sa.setActivatingPlayer(player);
            sa.setXManaCostPaid(0);
            final ManaCost due0 = forge.ai.ComputerUtilMana.calculateManaCost(sa.getPayCosts(), sa, player, true, 0,
                    false).toManaCost();
            if (due0 == null || due0.countX() > 0) {
                return null;
            }
            final boolean[] allowed = xColours(sa);
            int mask = 0;
            for (int c = 0; c < COLORS.length; c++) {
                mask |= allowed[c] ? 1 << c : 0;
            }
            Integer x = ManaHall.maxX(n, complex, outlets, poolCounts(player),
                    new Requirement(due0), mask, sa.getPayCosts().getCostMana().getAmountOfX());
            if (x != null && x >= 0 && sa.hasParam("XMax")) {
                x = Math.min(x, Math.max(0, forge.game.ability.AbilityUtils.calculateAmount(sa.getHostCard(),
                        sa.getParam("XMax"), sa)));
            }
            return x;
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("ManaPlans.maxPayableXClosed", e);
            return null;
        } finally {
            sa.setXManaCostPaid(xWas);
            PLANNING.set(was);
        }
    }

    /** {@link #maxPayableX} by the planner: the plans at X 0, their residuals, the exact search at the candidate. */
    private static int maxPayableXPlanned(SpellAbility sa, Player player) {
        final boolean was = PLANNING.get();
        final Integer xWas = sa.getXManaCostPaid();
        PLANNING.set(Boolean.TRUE);
        try {
            final List<Source> sources = withTapPay(player, payableSources(player), sa);
            final int[] pool = poolCounts(player);
            final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
            final List<Plan> base = plansAtX(sa, player, 0, sources, pool, delveMax);
            if (base == null) {
                return -1;
            }
            if (base.isEmpty()) {
                xNone(sa, 0, "no plan pays the cost at X 0");
                return NO_X_PLAN;
            }
            final boolean[] allowed = xColours(sa);
            final boolean oneEach = sa.getHostCard() != null && sa.getHostCard().hasKeyword(
                    "Spend only colored mana on X. No more than one mana of each color may be spent this way.");
            int spend = 0;
            for (Plan pl : base) {
                spend = Math.max(spend, xSpendable(pl.res, allowed, oneEach, delveMax));
            }
            int x = spend / sa.getPayCosts().getCostMana().getAmountOfX();
            if (sa.hasParam("XMax")) {
                // the card's own rule ("X can't be greater than ..."), read at the board as it is
                x = Math.min(x, Math.max(0, forge.game.ability.AbilityUtils.calculateAmount(sa.getHostCard(),
                        sa.getParam("XMax"), sa)));
            }
            final int candidate = x;
            for (; x >= 1; x--) {
                PROF_MAXX_TRIES.incrementAndGet();
                final List<Plan> at = plansAtX(sa, player, x, sources, pool, delveMax);
                if (at == null) {
                    return -1;
                }
                if (!at.isEmpty()) {
                    X_BOUND_STEPPED.addAndGet(candidate - x);
                    return x;
                }
            }
            X_BOUND_STEPPED.addAndGet(candidate);
            return 0;
        } catch (Throwable t) {
            Failures.rethrowRetired(t);
            Failures.fail("ManaPlans.maxPayableX", t);
            xNone(sa, -1, "threw " + t);
            return -1;
        } finally {
            sa.setXManaCostPaid(xWas);
            PLANNING.set(was);
        }
    }

    /**
     * The plans paying {@code sa}'s cost due at X = {@code x} (Forge's cost arithmetic: its X pips folded in as XColor's
     * colour, every raise and reduction applied), a sacrifice-alone plan left out; null when the cost is outside what we
     * plan. A cost with nothing to pay has one plan, which taps nothing.
     */
    private static List<Plan> plansAtX(SpellAbility sa, Player player, int x, List<Source> sources, int[] pool,
                                       int delveMax) {
        sa.setXManaCostPaid(x);
        final ManaCost due = forge.ai.ComputerUtilMana.calculateManaCost(sa.getPayCosts(), sa, player, true, 0,
                false).toManaCost();
        if (due == null || due.countX() > 0) {
            xNone(sa, x, "the cost due still has X: " + due);
            return null;
        }
        final Requirement r = new Requirement(due);
        if (r.unsupported || r.total() != due.getCMC()) {
            xNone(sa, x, (r.unsupported ? "an unsupported shard" : "total " + r.total() + " != mana value "
                    + due.getCMC()) + " in " + due);
            return null;
        }
        r.lifeCap = lifeCapOf(player, sa);
        r.costTapsHost = costTapsHost(sa);
        if (r.total() == 0) {
            final Plan none = new Plan();
            none.res.left.addAll(sources);
            System.arraycopy(pool, 0, none.res.pool, 0, Math.min(pool.length, none.res.pool.length));
            return List.of(none);
        }
        final List<Plan> found = withoutSacAlone(plans(sources, r, pool, delveMax));
        if (ExternalController.traceCast() && x <= 2) {
            System.out.println("  [xplan] " + sa.getHostCard() + " x=" + x + " due=" + due + " pips="
                    + Arrays.toString(r.pips) + " generic=" + r.generic + " plans=" + found.size()
                    + " pool=" + Arrays.toString(pool) + " | sources: " + describeSources(sources));
        }
        return found;
    }

    /** The colours an X pip of {@code sa} may be paid in (XColor: Consume Spirit's black); every colour when unrestricted. */
    private static boolean[] xColours(SpellAbility sa) {
        final boolean[] out = new boolean[COLORS.length];
        final String xc = sa.getXColor();
        if (xc == null || xc.isEmpty()) {
            Arrays.fill(out, true);
            return out;
        }
        for (int c = 0; c < COLORS.length; c++) {
            out[c] = xc.toUpperCase(java.util.Locale.ROOT).contains(COLORS[c]);
        }
        return out;
    }

    /**
     * The mana a residual can still spend on X: the floating mana in an allowed colour, plus each untapped source once
     * at its best mode, net of the mana its own activation costs (Nykthos's devotion less its {2}; a Signet's two less its
     * one), counting only allowed colours, plus the graveyard still left to delve for an unrestricted X. Under "only
     * coloured mana on X, at most one of each colour" it is the number of colours still makeable. An upper bound: an
     * activation's cost is assumed payable from the rest, which the exact search at the candidate X checks.
     */
    private static int xSpendable(Residual res, boolean[] allowed, boolean oneEach, int delveMax) {
        if (oneEach) {
            int n = 0;
            for (int c = 0; c < COLORS.length; c++) {
                if (!COLORS[c].equals("C") && allowed[c] && makeable(res, c)) {
                    n++;
                }
            }
            return n;
        }
        int total = 0;
        for (int c = 0; c < COLORS.length; c++) {
            if (allowed[c]) {
                total += res.pool[c];
            }
        }
        for (Source src : res.left) {
            int best = 0;
            for (int c = 0; c < COLORS.length; c++) {
                if (allowed[c] && src.colors[c]) {
                    best = Math.max(best, src.amt[c] - src.cost[c]);
                }
            }
            for (Bundle b : src.bundles) {
                int y = -b.costGeneric;
                for (int c = 0; c < COLORS.length; c++) {
                    y += (allowed[c] ? b.yield[c] : 0) - b.costPips[c];
                }
                best = Math.max(best, y);
            }
            total += best;
        }
        boolean unrestricted = true;
        for (boolean a : allowed) {
            unrestricted &= a;
        }
        return total + (unrestricted ? Math.max(0, delveMax - res.delve) : 0);
    }

    /** Can the residual still make a mana of colour {@code c} (floating, a colour mode, or a bundle yielding it)? */
    private static boolean makeable(Residual res, int c) {
        if (res.pool[c] > 0) {
            return true;
        }
        for (Source src : res.left) {
            if (src.colors[c] && src.amt[c] > src.cost[c]) {
                return true;
            }
            for (Bundle b : src.bundles) {
                if (b.yield[c] > 0) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Trace only (-Daz.tracecast): why maxPayableX had no answer, so a cast at Forge's own X can be traced. */
    private static void xNone(SpellAbility sa, int x, String why) {
        if (ExternalController.traceCast()) {
            System.out.println("  [xplan-none] " + sa.getHostCard() + " at x=" + x + ": " + why);
        }
    }

    /** Spell cost shards the planner cannot express, by shard: the spell is left to Forge's payment, never silently. */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLong> UNSUPPORTED_SHARDS =
            new java.util.concurrent.ConcurrentHashMap<>();

    private static void unsupportedShard(ManaCostShard sh) {
        UNSUPPORTED_SHARDS.computeIfAbsent(String.valueOf(sh), k -> new java.util.concurrent.atomic.AtomicLong())
                .incrementAndGet();
    }

    /**
     * What still has to come from paying, once the pool has paid what it can, plus the pool mana left over.
     *
     * <p>Mirrors {@code ManaPool.payManaCostFromPool}, which Forge runs before touching any source and which sorts the
     * unpaid shards hardest-first: colored pips claim their own color before generic is allowed to eat it.
     */
    static final class Demand {
        final int[] pips = new int[COLORS.length];
        int generic;
        final int[] poolLeft = new int[COLORS.length];
        /** Pool mana spent on the generic cost: it could pay an activation's cost instead (see {@link #poolForCost}). */
        int poolToGeneric;
        /** Hybrid pips the pool did not pay. */
        final List<boolean[]> hybrid = new ArrayList<>();
        /** Pool mana the spell's coloured and hybrid pips take: never an activation's cost ({@link #poolForCost}). */
        final int[] poolToPips = new int[COLORS.length];
        /** The permanent the ability's own {T} taps (Requirement.costTapsHost): never a tap-another source's fodder. */
        final Card costTapsHost;

        private Demand(Requirement req, int[] pool) {
            costTapsHost = req.costTapsHost;
            System.arraycopy(req.pips, 0, pips, 0, pips.length);
            generic = req.generic;
            System.arraycopy(pool, 0, poolLeft, 0, poolLeft.length);
            for (int c = 0; c < pips.length; c++) {
                int take = Math.min(pips[c], poolLeft[c]);
                pips[c] -= take;
                poolLeft[c] -= take;
                poolToPips[c] += take;
            }
            for (boolean[] h : req.hybrid) {
                int best = -1;
                for (int c = 0; c < COLORS.length; c++) {
                    if (h[c] && poolLeft[c] > 0 && (best < 0 || poolLeft[c] > poolLeft[best])) {
                        best = c;
                    }
                }
                if (best >= 0) {
                    poolLeft[best]--;
                    poolToPips[best]++;
                } else {
                    hybrid.add(h);
                }
            }
            for (int idx : GENERIC_PREFERENCE) {
                if (generic <= 0) {
                    break;
                }
                int take = Math.min(generic, poolLeft[idx]);
                generic -= take;
                poolLeft[idx] -= take;
                poolToGeneric += take;
            }
        }

        /** Pool mana left after the spell's pips and generic. */
        int poolLeftTotal() {
            int t = 0;
            for (int v : poolLeft) {
                t += v;
            }
            return t;
        }

        /**
         * *** FLOATING MANA CAN PAY AN ACTIVATION'S OWN COST. *** The pool exists before Nykthos is activated, so its
         * {2} can come from the pool: from mana left over, or from mana that was covering the spell's generic (the
         * activation's own output then covers that generic). Counting only the plain sources' mana toward the cost
         * declared "Nykthos for {C}, floated; untap; Nykthos again for devotion" unpayable once the {C} was floating,
         * though it is the same mana as when the {C} was still a source.
         */
        int poolForCost() {
            return poolToGeneric + poolLeftTotal();
        }
    }

    static Demand demand(Requirement req, int[] pool) {
        return new Demand(req, pool);
    }

    /**
     * *** FLOATING MANA DOES NOT REACH A LATER STEP. *** The players (by object: a game copy's are other objects, so its
     * real payments read their real pool) whose pool reads as empty while a search prices actions cast in a later step
     * than the one it runs in: a declaration's after-blocks tricks, priced in the first main phase with mana floating
     * there. The pool empties at the end of every step, so that mana pays none of them; counted, the search valued a
     * Kessig Wolf Run pump at an X no copy could pay. Nested scopes add to the set; every reader of the pool goes through
     * {@link #poolCounts} or {@link #poolGone}.
     */
    private static final ThreadLocal<java.util.Set<Player>> POOL_GONE = new ThreadLocal<>();

    /** {@code body} with the pools of {@code players} read as empty ({@link #POOL_GONE}). */
    static <T> T withPoolGone(java.util.Collection<Player> players, java.util.function.Supplier<T> body) {
        final java.util.Set<Player> was = POOL_GONE.get();
        final java.util.Set<Player> now = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        if (was != null) {
            now.addAll(was);
        }
        now.addAll(players);
        POOL_GONE.set(now);
        try {
            return body.get();
        } finally {
            if (was == null) {
                POOL_GONE.remove();
            } else {
                POOL_GONE.set(was);
            }
        }
    }

    /** Is {@code player}'s pool read as empty here ({@link #POOL_GONE})? */
    static boolean poolGone(Player player) {
        final java.util.Set<Player> g = POOL_GONE.get();
        return g != null && g.contains(player);
    }

    /**
     * Plain, unrestricted mana currently floating, per color. Restricted / snow / trigger-carrying mana is NOT
     * counted: under-counting only makes a plan tap more than it had to, and the extra floats.
     */
    static int[] poolCounts(Player player) {
        int[] out = new int[COLORS.length];
        if (player == null || poolGone(player)) {
            return out;
        }
        try {
            ManaPool pool = player.getManaPool();
            if (pool == null) {
                return out;
            }
            for (Mana m : pool) {
                if (m == null || m.isRestricted() || m.isSnow() || m.triggersWhenSpent()) {
                    continue;
                }
                for (int c = 0; c < COLOR_BYTES.length; c++) {
                    if (m.getColor() == COLOR_BYTES[c]) {
                        out[c]++;
                        break;
                    }
                }
            }
        } catch (Throwable ignored) {
            Failures.fail("ManaPlans.poolCounts", ignored);
        }
        return out;
    }

    /**
     * The printed cost shape we plan for, or null. The CMC identity is the check: every exotic shard (hybrid,
     * phyrexian, snow, {C}) contributes to CMC but not to the five pip counts. X is chosen during the cast.
     */
    static Requirement requirement(SpellAbility sa) {
        if (sa == null || sa.isLandAbility() || sa.isManaAbility() || sa.getPayCosts() == null) {
            return null;
        }
        final ManaCost cost = sa.getPayCosts().getTotalMana();
        if (cost == null || (cost.getCMC() == 0 && cost.countX() == 0)) {
            return null;                        // no mana to pay
        }
        return new Requirement(cost);           // the shape that matters is the cost DUE (requirementDue)
    }

    /**
     * The cost this player actually pays for {@code sa} now -- after cost raises and reductions, before delve and
     * convoke (those are part of the plan) -- or null when we do not plan it.
     */
    static Requirement requirementDue(SpellAbility sa, Player player) {
        if (requirement(sa) == null || player == null) {
            return null;
        }
        final ManaCost due = manaDue(sa, player);
        if (due == null || due.countX() > 0) {
            return null;                    // X not announced yet (a candidate, not a cast)
        }
        final Requirement req = new Requirement(due);
        req.lifeCap = lifeCapOf(player, sa);
        req.costTapsHost = costTapsHost(sa);
        return !req.unsupported && req.total() == due.getCMC() && req.total() > 0 ? req : null;
    }

    /**
     * The mana cost {@code player} pays for {@code sa} now, after cost raises and reductions (Thalia's tax on a
     * noncreature spell), before delve and convoke; null when Forge cannot compute it.
     */
    static ManaCost manaDue(SpellAbility sa, Player player) {
        final boolean was = PLANNING.get();
        PLANNING.set(Boolean.TRUE);
        try {
            return forge.ai.ComputerUtilMana.calculateManaCost(sa.getPayCosts(), sa, player, true, 0, false).toManaCost();
        } catch (Throwable t) {
            Failures.fail("ManaPlans.manaDue", t);
            return null;
        } finally {
            PLANNING.set(was);
        }
    }

    /** A key for the cost due and the payment means it allows, for caching plans within one decision. */
    static String costKey(SpellAbility sa, Player player) {
        final Requirement r = requirementDue(sa, player);
        if (r == null) {
            return null;
        }
        final Card h = sa.getHostCard();
        return Arrays.toString(r.pips) + "+" + r.generic + "|H" + r.hybrid.size() + "|P" + r.phyrexian + "/" + r.lifeCap
                + "|2" + r.twoOr + (delves(sa) ? "|delve" : "") + (convokes(sa) ? "|convoke" : "")
                + (improvises(sa) ? "|improvise" : "") + "|R" + restrictionKey(sa, player);
    }

    static boolean delves(SpellAbility sa) {
        return sa.isSpell() && sa.getHostCard() != null && sa.getHostCard().hasKeyword(Keyword.DELVE);
    }

    static boolean convokes(SpellAbility sa) {
        return sa.isSpell() && sa.getHostCard() != null && sa.getHostCard().hasKeyword(Keyword.CONVOKE);
    }

    static boolean improvises(SpellAbility sa) {
        return sa.isSpell() && sa.getHostCard() != null && sa.getHostCard().hasKeyword(Keyword.IMPROVISE);
    }

    /** Convoke or improvise: tapping creatures or artifacts pays this spell. */
    static boolean tapPays(SpellAbility sa) {
        return convokes(sa) || improvises(sa);
    }

    /** {@code sa}'s cost due has a pip the plan chooses how to pay (phyrexian, {2/X}). */
    static boolean hasChoicePips(SpellAbility sa, Player player) {
        final Requirement r = requirementDue(sa, player);
        return r != null && (!r.phyrexian.isEmpty() || !r.twoOr.isEmpty());
    }

    /**
     * payableSources asked at a decision point -- legal-move enumeration, the decision's options -- where the game is at
     * rest. The maintained table answers it (battlefield order). *** NEVER MID-PAYMENT. *** A
     * question asked between a cost's parts (a source tapped, its counter not yet removed) would model a card in a state
     * no decision ever sees, and the table keeps a model until the card's signature moves: payment keeps the walk.
     */
    static List<Source> payableSourcesAtRest(Player player) {
        final List<Source> t = ManaTable.sources(player);
        if (t != null) {
            return t;
        }
        return payableSources(player);
    }

    /**
     * *** INSIDE A PAYMENT, THE WALK; AT REST, THE TABLE. *** The payment overrides (ExternalController's and
     * RolloutController's payManaCost, payCombatCost, payCostToPreventEffect) mark the thread while they run: a cost
     * may be half paid there, which the table must never model ({@link #payableSourcesAtRest}). A depth, since one
     * payment can reach another (a tax paid around a held trick set).
     */
    private static final ThreadLocal<int[]> PAYING = ThreadLocal.withInitial(() -> new int[1]);

    static void enterPayment() {
        PAYING.get()[0]++;
    }

    static void exitPayment() {
        PAYING.get()[0]--;
    }

    static boolean inPayment() {
        return PAYING.get()[0] > 0;
    }

    /** The sources a payment question reads now: the maintained table at rest, the walk inside a payment. */
    static List<Source> payableSourcesNow(Player player) {
        return inPayment() ? payableSources(player) : payableSourcesAtRest(player);
    }

    /**
     * Untapped mana sources this player can activate now, modelled as the class note says, by reading the battlefield:
     * every card modelled now. The table's audit and fallback.
     */
    static List<Source> payableSources(Player player) {
        if (player == null || manaProductionIsReplaced(player.getGame())) {
            return List.of();
        }
        final List<Source> out = new ArrayList<>();
        final boolean otherCreature = player.getCreaturesInPlay().anyMatch(c -> !c.isTapped());
        for (Card c : player.getZone(ZoneType.Battlefield).getCards()) {
            final Source s = sourceOf(c, player, otherCreature);
            if (s != null) {
                out.add(s);
            }
        }
        return withFodder(player, out, null, null, null);
    }

    /**
     * One battlefield card as a source of this player's mana now, or null when it makes none: payableSources' model of
     * a single card, which ManaTable keeps per card. {@code otherCreature}: whether the player has an untapped creature
     * (read only by an ability that taps another creature).
     */
    static Source sourceOf(Card c, Player player, boolean otherCreature) {
        return sourceOf(c, player, otherCreature, null);
    }

    /** As sourceOf, with the card's availability given ({@code cantTap}: its {T} abilities left out) instead of read;
     *  null reads it. ManaTable keeps both models of a card and picks one as the card taps, untaps or loses sickness. */
    static Source sourceOf(Card c, Player player, boolean otherCreature, Boolean cantTapGiven) {
        // a tapped or summoning-sick card still offers the mana abilities that do not tap it (Grand Architect's
        // "tap an untapped blue creature", an altar's sacrifice); only its {T} abilities are spent
        final boolean cantTap = cantTapGiven != null ? cantTapGiven : c.isTapped() || (c.isCreature() && c.hasSickness());
        final Source s = new Source(c, forfeitsMoreThanMana(c));
        boolean any = false;
        for (SpellAbility sa : c.getManaAbilities()) {
            if (cantTap && (sa.getPayCosts() == null || sa.getPayCosts().hasTapCost())) {
                continue;
            }
            // the ability's restriction check reads its activating player, which a card that has just changed zones (a
            // land played this turn) does not have until some other code sets it: unset, the card read as making no
            // mana, by whoever asked first. The player whose sources these are activates it.
            sa.setActivatingPlayer(player);
            any |= addAbility(s, sa, player, otherCreature);
        }
        if (!any) {
            return null;
        }
        if (!cantTap) {
            addTapTriggerMana(s, c, player);
        }
        s.amount = maxAmount(s);
        return s;
    }

    /**
     * *** MANA A TRIGGER ADDS WHEN THE LAND IS TAPPED IS THE LAND'S MANA. *** An Aura on {@code c} with "whenever
     * enchanted land is tapped for mana, its controller adds an additional mana" (Verdant Haven: one of any colour) makes
     * each tap of {@code c} yield its own colour plus that mana: a bundle mode per (land colour, extra colour), its
     * activation the land's own, the extra colour staged for the trigger's choice. Unread, the planner counted the land
     * as one mana and the Aura bought nothing.
     */
    private static void addTapTriggerMana(Source s, Card c, Player player) {
        if (!player.equals(c.getController())) {
            return;                                        // the trigger's mana goes to the land's controller
        }
        final List<SpellAbility> abilities = new ArrayList<>(c.getManaAbilities());
        for (int[] tx : tapTriggerMana(c)) {
            final int amount = tx[0];
            final List<Integer> extra = new ArrayList<>();
            for (int x = 0; x < COLORLESS; x++) {
                if (tx[1 + x] > 0) {
                    extra.add(x);
                }
            }
            {
                for (int col = 0; col < COLORS.length; col++) {
                    if (!s.colors[col] || s.amt[col] < 1) {
                        continue;
                    }
                    final int ab = tapAbilityFor(abilities, col);
                    if (ab < 0) {
                        continue;
                    }
                    for (int x : extra) {
                        final int[] y = new int[COLORS.length];
                        y[col] += s.amt[col];
                        y[x] += amount;
                        final Bundle bd = new Bundle(y, s.life[col] == NONE ? 0 : s.life[col], s.cost[col],
                                new int[COLORS.length], List.of(), ab, null);
                        bd.stageOverride = forge.card.MagicColor.WUBRG[x];
                        s.bundles.add(bd);
                    }
                }
            }
        }
    }

    /**
     * The mana Auras on land {@code c} add whenever it is tapped for mana, for its controller (Verdant Haven: one of any
     * colour): one {amount, can-be-W, U, B, R, G} per such trigger. Read by the planner (addTapTriggerMana) and the
     * encoder's mana count (StateEncoder.manaAvailability), so the two never disagree on what the land makes. An Aura
     * gone on a judged overlay is not counted.
     */
    static List<int[]> tapTriggerMana(Card c) {
        if (!c.hasCardAttachments()) {
            return List.of();
        }
        final List<int[]> out = new ArrayList<>(1);
        for (Card a : c.getAttachedCards()) {
            if (CombatOverlay.isGone(a)) {
                continue;
            }
            for (forge.game.trigger.Trigger tr : a.getTriggers()) {
                if (tr.getMode() != forge.game.trigger.TriggerType.TapsForMana || !tr.hasParam("Execute")
                        || !String.valueOf(tr.getParam("ValidCard")).contains("AttachedBy")) {
                    continue;
                }
                final Map<String, String> ex = forge.util.FileSection.parseToMap(a.getSVar(tr.getParam("Execute")),
                        forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
                if (!"Mana".equals(ex.get("DB")) || !"TriggeredCardController".equals(ex.get("Defined"))) {
                    continue;
                }
                final int amount;
                try {
                    amount = Integer.parseInt(ex.getOrDefault("Amount", "1").trim());
                } catch (NumberFormatException e) {
                    Failures.expected("ManaPlans.tapTriggerAmount", e);
                    continue;
                }
                final int[] t = new int[1 + COLORLESS];
                t[0] = amount;
                final String produced = String.valueOf(ex.get("Produced")).trim();
                if ("Any".equals(produced)) {
                    for (int x = 0; x < COLORLESS; x++) {
                        t[1 + x] = 1;
                    }
                } else if (indexOfColor(produced) >= 0 && indexOfColor(produced) < COLORLESS) {
                    t[1 + indexOfColor(produced)] = 1;
                } else {
                    continue;
                }
                if (amount >= 1) {
                    out.add(t);
                }
            }
        }
        return out;
    }

    /** The position among {@code abilities} of a {T} mana ability making colour {@code col}, or -1. */
    private static int tapAbilityFor(List<SpellAbility> abilities, int col) {
        for (int i = 0; i < abilities.size(); i++) {
            final SpellAbility sa = abilities.get(i);
            final AbilityManaPart mp = sa.getManaPart();
            if (sa.getPayCosts() == null || !sa.getPayCosts().hasTapCost() || mp == null) {
                continue;
            }
            final String orig = mp.getOrigProduced();
            if (orig != null && (orig.contains(COLORS[col]) || mp.isAnyMana())) {
                return i;
            }
        }
        return -1;
    }

    /**
     * payableSources' sources from a list of single-card sources, the outlets' fodder modes added from the mana table's
     * maintained sets instead of the battlefield: the outlets and the fodder (every
     * card some outlet may use), each in battlefield order, and whether the player has an untapped creature. Each outlet
     * still tests each fodder card as the walk does; a card in no outlet's fodder set is one the walk would skip.
     */
    static List<Source> withFodderOf(Player player, List<Source> sources, List<Card> outlets, List<Card> fodder,
                                     boolean otherCreature) {
        return withFodder(player, sources, outlets, fodder, otherCreature);
    }

    /** The one part of an outlet that taps nothing of its own and sacrifices or taps ONE other permanent (Ashnod's
     *  Altar, Phyrexian Altar, Skirk Prospector; Grand Architect's "tap an untapped blue creature"), or null. */
    static CostPart fodderPart(SpellAbility ma) {
        if (ma == null || ma.getPayCosts() == null || ma.getPayCosts().hasTapCost()) {
            return null;
        }
        CostPart out = null;
        for (CostPart part : ma.getPayCosts().getCostParts()) {
            if ((part instanceof CostSacrifice || part instanceof CostTapType) && !part.payCostFromSource()) {
                if (out != null || !"1".equals(part.getAmount())) {
                    return null;
                }
                out = part;
            }
        }
        return out;
    }

    /** Set while an outlet's mana is read for {@link #withFodder}: its sacrifice part is the fodder, not a cost. */
    private static final ThreadLocal<Boolean> AS_FODDER = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /**
     * *** AN OUTLET IS ACTIVATED ONCE PER PERMANENT IT SACRIFICES, SO THE PERMANENT IS THE SOURCE. *** Ashnod's Altar
     * makes {C}{C} for each creature, Skirk Prospector {R} for each Goblin: as one source used once it was undercounted,
     * Forge's check counted every creature, and the payment Forge then made failed. Here each permanent the outlet may
     * sacrifice -- tapped or summoning-sick too, which sacrificing does not mind -- gains a mode per outlet yielding the
     * outlet's mana, the sacrifice that mode's own side effect; a plan uses each permanent once, for its own mana or as
     * fodder, and executes the outlet with that permanent staged as the sacrifice.
     */
    private static List<Source> withFodder(Player player, List<Source> sources, List<Card> outlets, List<Card> fodder,
                                           Boolean otherGiven) {
        List<Source> out = null;
        Map<Card, Integer> at = null;
        Set<Card> copied = null;
        final boolean otherCreature = otherGiven != null ? otherGiven : player.getCreaturesInPlay().anyMatch(c -> !c.isTapped());
        for (Card a : outlets != null ? outlets : player.getCardsIn(ZoneType.Battlefield)) {
            int idx = -1;
            for (SpellAbility ma : a.getManaAbilities()) {
                idx++;
                final CostPart cs = fodderPart(ma);
                if (cs == null) {
                    continue;
                }
                final boolean taps = cs instanceof CostTapType;
                final Source tmp = new Source(a, false);
                boolean ok;
                AS_FODDER.set(Boolean.TRUE);
                try {
                    ma.setActivatingPlayer(player);
                    ok = addAbility(tmp, ma, player, otherCreature, true);
                } finally {
                    AS_FODDER.set(Boolean.FALSE);
                }
                if (!ok) {
                    continue;
                }
                boolean expressed = false;
                for (SpellAbility x = ma; x != null; x = x.getSubAbility()) {
                    if (x.getManaPart() != null) {
                        expressed = x.getManaPart().isComboMana() || x.getManaPart().isAnyMana();
                    }
                }
                for (Card f : CardLists.getValidCards(fodder != null ? fodder : player.getCardsIn(ZoneType.Battlefield),
                        cs.getType().split(";"), player, a, ma)) {
                    if (taps ? f.isTapped() || (f == a && !((CostTapType) cs).canTapSource)
                            : !f.canBeSacrificedBy(ma, true)) {
                        continue;
                    }
                    if (out == null) {
                        out = new ArrayList<>(sources);
                        at = new java.util.HashMap<>();
                        copied = new java.util.HashSet<>();
                        for (int i = 0; i < out.size(); i++) {
                            at.put(out.get(i).card, i);
                        }
                    }
                    final Integer i = at.get(f);
                    final Source fs;
                    if (i == null) {
                        fs = new Source(f, f.isCreature() || forfeitsMoreThanMana(f));
                        out.add(fs);
                        at.put(f, out.size() - 1);
                        copied.add(f);
                    } else if (copied.add(f)) {
                        fs = copyOf(out.get(i));
                        out.set(i, fs);
                    } else {
                        fs = out.get(i);
                    }
                    final String side = (taps ? "tap " : "sacrifice ") + f.getName() + (taps ? " for " : " to ")
                            + a.getName();
                    for (int c = 0; c < COLORS.length; c++) {
                        if (tmp.colors[c]) {
                            final int[] y = new int[COLORS.length];
                            y[c] = tmp.amt[c];
                            fs.bundles.add(new Bundle(y, tmp.life[c] == NONE ? 0 : tmp.life[c], tmp.cost[c],
                                    new int[COLORS.length], List.of(), idx, expressed ? COLORS[c] : null, false, null, a,
                                    side));
                        }
                    }
                    for (Bundle b : tmp.bundles) {
                        fs.bundles.add(new Bundle(b.yield, b.life, b.costGeneric, b.costPips, b.costHybrid, idx,
                                b.express, false, b.restrict, a, side));
                    }
                    fs.amount = maxAmount(fs);
                    FODDER_MODES.incrementAndGet();
                }
            }
        }
        return out == null ? sources : out;
    }

    static final java.util.concurrent.atomic.AtomicLong FODDER_MODES = new java.util.concurrent.atomic.AtomicLong();

    /**
     * One card's mana abilities as a source, WHETHER OR NOT IT IS TAPPED; null when it makes no mana we model. For the
     * untap step (UntapRamp): a land an untap ability would make available again is priced as one more activation of
     * that land.
     */
    static Source sourceOfCard(Card c, Player player) {
        if (c == null || player == null || manaProductionIsReplaced(player.getGame())) {
            return null;
        }
        final boolean otherCreature = player.getCreaturesInPlay().anyMatch(x -> !x.isTapped());
        final Source s = new Source(c, forfeitsMoreThanMana(c));
        boolean any = false;
        for (SpellAbility sa : c.getManaAbilities()) {
            any |= addAbility(s, sa, player, otherCreature);
        }
        if (!any) {
            return null;
        }
        s.amount = maxAmount(s);
        return s;
    }

    /** Every non-dominated plan for paying {@code sa} from exactly {@code sources} (plus, for a convoke or improvise
     *  spell, what can tap to pay it) and the pool; null when the spell is outside what we plan. */
    static List<Commitment> plansFrom(List<Source> sources, SpellAbility sa, Player player) {
        final Requirement req = requirementDue(sa, player);
        if (req == null) {
            return null;
        }
        sources = withTapPay(player, sources, sa);
        final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
        final List<Commitment> out = new ArrayList<>();
        // *** NO SACRIFICE ALONE HERE TOO. *** The planner's plans make a spell legal that Forge's check refused, and
        // that check runs after the sacrifice-alone rule has withheld a spell: unfiltered, a Lotus on the battlefield (a source of
        // more than one mana, so the planner is always consulted) put every withheld spell straight back, paid by
        // cracking Lotus alone.
        for (Plan p : withoutSacAlone(plans(sources, req, poolCounts(player), delveMax))) {
            out.add(new Commitment(p));
        }
        return out;
    }

    /** Fold one mana ability into its source; false when the ability cannot be expressed or used now. */
    private static boolean addAbility(Source s, SpellAbility sa, Player player, boolean otherCreature) {
        return addAbility(s, sa, player, otherCreature, true);
    }

    /** {@code checkRestrictions} false: a land still in hand, whose abilities cannot be played until it is down. */
    private static boolean addAbility(Source s, SpellAbility sa, Player player, boolean otherCreature,
                                      boolean checkRestrictions) {
        try {
            if (checkRestrictions && sa.getRestrictions() != null && !sa.getRestrictions().canPlay(s.card, sa)) {
                return false;                         // a condition that fails now (ferocious, threshold)
            }
            AbilityManaPart mp = null;
            SpellAbility manaSa = null;
            boolean chooses = false;
            int life = 0;
            String rider = null;
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (x.getManaPart() != null) {
                    if (mp != null) {
                        return unmodelled(s, "two mana parts");
                    }
                    mp = x.getManaPart();
                    manaSa = x;
                } else if (x.getApi() == ApiType.ChooseColor && x == sa) {
                    chooses = true;
                } else if (x.getApi() == ApiType.Cleanup) {
                    continue;
                } else if ((x.getApi() == ApiType.DealDamage || x.getApi() == ApiType.LoseLife)
                        && "You".equals(x.getParam("Defined"))) {
                    life += AbilityUtils.calculateAmount(s.card,
                            x.getParam(x.getApi() == ApiType.DealDamage ? "NumDmg" : "LifeAmount"), x);
                } else {
                    // another effect riding on the mana (a counter, a card drawn, a token): the mode stays usable and
                    // names the rider, so plans that trigger it are told apart from plans that do not
                    rider = rider == null ? String.valueOf(x.getApi()) : rider + ", " + x.getApi();
                }
            }
            if (mp == null) {
                return false;
            }
            if (mp.isSpecialMana()) {
                return unmodelled(s, "special mana");
            }
            final boolean restricted = (mp.getManaRestrictions() != null && !mp.getManaRestrictions().isEmpty())
                    || (mp.getExtraManaRestriction() != null && !mp.getExtraManaRestriction().isEmpty());
            int manaCost = 0;
            ManaCost colouredCost = null;
            String side = rider == null ? null : s.card.getName() + " also: " + rider;
            CostTapType tapOther = null;
            if (sa.getPayCosts() != null) {
                for (CostPart part : sa.getPayCosts().getCostParts()) {
                    if (part == fodderPart(sa)) {
                        if (AS_FODDER.get()) {
                            continue;                 // the permanent it sacrifices is the source (withFodder)
                        }
                        return false;                 // repeatable once per permanent: modes of each (withFodder)
                    }
                    if (part instanceof CostTap) {
                        continue;
                    }
                    if (part instanceof CostPayLife) {
                        life += part.getAbilityAmount(sa);
                    } else if (part instanceof CostPartMana pm) {
                        final ManaCost mc = pm.getMana();
                        if (mc == null || colouredCost != null) {
                            return unmodelled(s, "mana cost");
                        }
                        if (mc.getCMC() != mc.getGenericCost()) {
                            colouredCost = mc;        // a coloured cost: the activation is a bundle (filter lands)
                            continue;
                        }
                        manaCost += mc.getGenericCost();
                    } else if (part instanceof CostSacrifice cs && cs.payCostFromSource()) {
                        side = join(side, "sacrifice " + s.card.getName());
                    } else if (part instanceof CostTapType ct && otherCreature) {
                        side = join(side, "tap a creature for " + s.card.getName());
                        tapOther = ct;
                    } else if (part instanceof CostTapType) {
                        return false;                 // no other untapped creature to tap now
                    } else if (part.getAmount() != null && part.getAmount().contains("X")) {
                        return unmodelled(s, "X in " + part.getClass().getSimpleName());
                    } else {
                        // *** ANY OTHER COST FORGE CAN PAY NOW IS A NAMED SIDE EFFECT. *** Removing a counter, exiling
                        // or discarding a card, sacrificing another permanent: the mode stays usable, the plan names
                        // what it forfeits (so the judge weighs it, and identical forfeits group), and the cost solver
                        // makes the choice when the activation is paid.
                        if (!part.canPay(sa, player, false)) {
                            return false;
                        }
                        side = join(side, part.toString() + " for " + s.card.getName());
                    }
                }
            }
            if (abilityCostsModified(player.getGame())) {
                // the mana the activation costs as Forge will charge it, raises and reductions applied
                final ManaCost due = manaDue(sa, player);
                if (due == null || due.countX() > 0) {
                    return unmodelled(s, "modified mana cost");
                }
                if (due.getCMC() != due.getGenericCost()) {
                    colouredCost = due;
                    manaCost = 0;
                } else {
                    colouredCost = null;
                    manaCost = due.getGenericCost();
                }
            }
            final String produced = mp.getOrigProduced() == null ? "" : mp.getOrigProduced().trim();
            final boolean single = chooses || produced.contains("Chosen") || mp.isAnyMana() || mp.isComboMana()
                    || (produced.length() == 1 && indexOfColor(produced) >= 0);
            if (colouredCost != null || !single || restricted) {
                if (chooses || produced.contains("Chosen")) {
                    return unmodelled(s, "chosen colour for a coloured cost or restricted mana");
                }
                final boolean added = addBundles(s, sa, mp, manaSa, produced, life, manaCost, colouredCost, side, false,
                        restricted ? mp : null);
                if (added && tapOther != null) {
                    s.tapOther = tapOther;
                    s.tapOtherSa = sa;
                }
                return added;
            }
            final boolean[] cols = new boolean[COLORS.length];
            if (chooses || produced.contains("Chosen")) {
                for (int i = 0; i < COLORLESS; i++) {
                    cols[i] = true;
                }
                chooses = true;
            } else if (mp.isAnyMana()) {
                for (int i = 0; i < COLORLESS; i++) {
                    cols[i] = true;           // "Any" is any colour, never colourless
                }
            } else if (mp.isComboMana()) {
                for (String t : mp.getComboColors(manaSa).trim().split("\\s+")) {
                    final int i = indexOfColor(t);
                    if (i >= 0) {
                        cols[i] = true;
                    }
                }
            } else {
                cols[indexOfColor(produced)] = true;   // one symbol (several at once are bundles, above)
            }
            boolean any = false;
            for (int i = 0; i < COLORS.length; i++) {
                if (!cols[i]) {
                    continue;
                }
                final int n = amountFor(s.card, manaSa, i, chooses);
                if (n < 1) {
                    continue;
                }
                // per colour, the ability making the most of it net of its own cost, then the least life
                final int net = n - manaCost;
                final int cur = s.amt[i] - s.cost[i];
                if (!s.colors[i] || net > cur || (net == cur && life < s.life[i])) {
                    s.colors[i] = true;
                    s.amt[i] = n;
                    s.life[i] = life;
                    s.cost[i] = manaCost;
                }
                any = true;
            }
            if (any) {
                if (side != null) {
                    s.sideEffect = side;
                }
                if (tapOther != null) {
                    s.tapOther = tapOther;
                    s.tapOtherSa = sa;
                }
                s.choosesColor |= chooses;
                // a combo making several mana: its mixed choices ({W}{U}) are bundles; one colour twice is a colour mode
                if (mp.isComboMana() && !chooses && manaSa.hasParam("Amount")) {
                    addBundles(s, sa, mp, manaSa, produced, life, manaCost, null, side, true, null);
                }
            }
            return any;
        } catch (Throwable t) {
            Failures.fail("ManaPlans.addAbility", t);
            return unmodelled(s, "unreadable: " + t.getClass().getSimpleName());
        }
    }

    /**
     * {@code sa} as bundle modes of {@code s}: one per mix of colours it can make (a combo: every multiset of its colours
     * of its amount; any colour: each colour; fixed symbols: their counts), each with the activation's life, generic and
     * coloured cost. {@code mixedOnly}: only the mixes of more than one colour (the rest are colour modes already).
     */
    private static boolean addBundles(Source s, SpellAbility sa, AbilityManaPart mp, SpellAbility manaSa, String produced,
                                      int life, int genericCost, ManaCost colouredCost, String side, boolean mixedOnly,
                                      AbilityManaPart restrict) {
        if (manaSa.hasParam("Each")) {
            return mixedOnly ? false : unmodelled(s, "Each");
        }
        final int amount = manaSa.hasParam("Amount")
                ? AbilityUtils.calculateAmount(s.card, manaSa.getParam("Amount"), manaSa) : 1;
        if (amount < 1) {
            return false;
        }
        int gen = genericCost;
        final int[] pips = new int[COLORS.length];
        final List<boolean[]> hyb = new ArrayList<>(0);
        if (colouredCost != null) {
            if (colouredCost.countX() > 0) {
                return unmodelled(s, "X in a mana ability's cost");
            }
            for (ManaCostShard sh : colouredCost) {
                if (sh.isPhyrexian() || sh.isOr2Generic() || sh.isSnow()) {
                    return unmodelled(s, "cost shard " + sh);
                }
                final boolean[] cs = new boolean[COLORS.length];
                int n = 0;
                for (int i = 0; i < SHARDS.length; i++) {
                    if ((sh.getColorMask() & COLOR_BYTES[i]) != 0) {
                        cs[i] = true;
                        n++;
                    }
                }
                if (n == 1) {
                    for (int i = 0; i < SHARDS.length; i++) {
                        if (cs[i]) {
                            pips[i]++;
                        }
                    }
                } else if (n == 2) {
                    hyb.add(cs);
                } else if (n != 0) {
                    return unmodelled(s, "cost shard " + sh);
                }
            }
            gen += colouredCost.getGenericCost();
        }
        final List<int[]> yields = new ArrayList<>();
        final List<String> express = new ArrayList<>();
        if (mp.isComboMana()) {
            final List<Integer> cs = new ArrayList<>();
            for (String tok : mp.getComboColors(manaSa).trim().split("\\s+")) {
                final int i = indexOfColor(tok);
                if (i >= 0 && !cs.contains(i)) {
                    cs.add(i);
                }
            }
            if (cs.isEmpty() || amount > 3) {
                return mixedOnly ? false : unmodelled(s, "combo of " + amount);
            }
            multisets(cs, amount, 0, new int[amount], 0, yields, express, mixedOnly);
        } else if (mp.isAnyMana()) {
            for (int c = 0; c < COLORLESS; c++) {
                final int[] y = new int[COLORS.length];
                y[c] = amount;
                yields.add(y);
                express.add(COLORS[c]);
            }
        } else {
            final int[] y = new int[COLORS.length];
            for (String tok : produced.split("\\s+")) {
                final int i = indexOfColor(tok);
                if (i < 0) {
                    return unmodelled(s, "produces " + produced);
                }
                y[i] += amount;
            }
            yields.add(y);
            express.add(null);
        }
        if (yields.isEmpty()) {
            return false;
        }
        int ability = -1;
        int at = 0;
        for (SpellAbility x : s.card.getManaAbilities()) {
            if (x == sa) {
                ability = at;
                break;
            }
            at++;
        }
        if (ability < 0) {
            return unmodelled(s, "ability not on the card");
        }
        for (int i = 0; i < yields.size(); i++) {
            s.bundles.add(new Bundle(yields.get(i), life, gen, pips, hyb, ability, express.get(i), false, restrict));
        }
        if (side != null) {
            s.sideEffect = side;
        }
        return true;
    }

    /** Every multiset of {@code amount} of the colours {@code cs}, as yields and express choices ("W U"). */
    private static void multisets(List<Integer> cs, int amount, int from, int[] pick, int n, List<int[]> yields,
                                  List<String> express, boolean mixedOnly) {
        if (n == amount) {
            final int[] y = new int[COLORS.length];
            final StringBuilder sb = new StringBuilder();
            for (int k : pick) {
                y[k]++;
                sb.append(sb.length() == 0 ? "" : " ").append(COLORS[k]);
            }
            int kinds = 0;
            for (int v : y) {
                kinds += v > 0 ? 1 : 0;
            }
            if (!mixedOnly || kinds > 1) {
                yields.add(y);
                express.add(sb.toString());
            }
            return;
        }
        for (int j = from; j < cs.size(); j++) {
            pick[n] = cs.get(j);
            multisets(cs, amount, j, pick, n + 1, yields, express, mixedOnly);
        }
    }

    /** The source is sacrificed for its mana (Black Lotus): gone after the payment, not merely tapped. */
    static boolean sacrificesItself(Source s) {
        return s.sideEffect != null && s.sideEffect.contains("sacrifice " + s.card.getName());
    }

    /** Side effects of one activation, in the order its costs and riders name them; a lone one reads as before. */
    private static String join(String side, String more) {
        return side == null ? more : side + "; " + more;
    }

    /** Mana abilities the planner cannot express, by card and reason: left out of every plan, so never silent. */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLong> UNMODELLED =
            new java.util.concurrent.ConcurrentHashMap<>();

    private static boolean unmodelled(Source s, String why) {
        UNMODELLED.computeIfAbsent(s.card.getName() + " (" + why + ")",
                k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        BLIND.set(Boolean.TRUE);
        return false;
    }

    /** Set when this thread's source reading left an ability out, or an enumeration hit its cap: a plan missing then
     *  says nothing about payability. */
    private static final ThreadLocal<Boolean> BLIND = ThreadLocal.withInitial(() -> Boolean.FALSE);
    /**
     * A spell's own spending restriction ({@code ManaRestriction$}, Myr Superion's "spend only mana
     * produced by creatures"): only sources whose card it admits may pay, as SpellAbility.allowsPayingWithShard tests
     * each mana's source card. "None" and "ChosenColor", and mana already floating (whose source cards the pool counts do
     * not keep), are not modelled: the cost is then one the planner cannot say about (costKey null).
     */
    static List<Source> allowedBySpell(List<Source> sources, SpellAbility sa) {
        if (sa == null || !sa.hasParam("ManaRestriction")) {
            return sources;
        }
        final String res = sa.getParam("ManaRestriction");
        final List<Source> out = new ArrayList<>(sources.size());
        for (final Source src : sources) {
            if (src.card != null && src.card.isValid(res, null, null, sa)) {
                out.add(src);
            }
        }
        return out;
    }

    /** Whether the planner can model {@code sa}'s own spending restriction now (see allowedBySpell). */
    static boolean restrictionModelled(SpellAbility sa, Player player) {
        if (sa == null || !sa.hasParam("ManaRestriction")) {
            return true;
        }
        final String res = sa.getParam("ManaRestriction");
        return !res.equals("None") && !res.equals("ChosenColor")
                && (poolGone(player) || player.getManaPool().totalMana() == 0);
    }

    /**
     * *** THE PLANNER IS THE AUTHORITY ON WHAT OUR SEAT CAN PAY. *** Forge's check counts each source on its own, so two
     * Grand Architects with one untapped blue creature between them read as {C}{C} twice, and the cast Forge then
     * paid failed. False when no plan pays {@code sa} now and the planner saw everything (every mana ability
     * expressed, no enumeration cap); true when a plan pays it; null when the planner cannot say (a cost it does not
     * model, an unannounced X, a board it did not fully read).
     */
    static Boolean hasPlan(SpellAbility sa, Player player) {
        final String key = planKey(sa, player);
        if (key == null) {
            return null;
        }
        return hasPlanFrom(sa, player, payableSources(player));
    }

    /** What decides hasPlan's answer besides the sources: the cost due, and the host when the ability taps it; null when
     *  the cost is not one the planner models. */
    static String planKey(SpellAbility sa, Player player) {
        final String cost = costKey(sa, player);
        if (cost == null || !restrictionModelled(sa, player)) {
            return null;
        }
        // an ability planned without its own card (withoutTappedHost): its card is part of the key
        return hostStaysUntapped(sa) ? cost + "|T" + sa.getHostCard().getId() : cost;
    }

    /**
     * -Daz.tracecast: why castability and the payment disagree. Re-runs hasPlan's existence search on the walk's
     * sources and says what it answered (true / false / null = cannot say, with BLIND or the enumeration cap) and, when
     * it found plans, the first one: each source it taps with the colour it pays, and the creature each "tap another"
     * source taps. Read where the judge found no plan for a cast the legal set offered.
     */
    static String explainExistence(SpellAbility sa, Player player) {
        final Boolean table = ManaTable.hasPlan(sa, player);
        final Boolean has = hasPlan(sa, player);
        final StringBuilder sb = new StringBuilder("table=" + table + " walk=" + has + " blind=" + BLIND.get());
        final Requirement req = requirementDue(sa, player);
        if (req == null) {
            return sb.append(" req=null").toString();
        }
        sb.append(" lifeCap=").append(req.lifeCap);
        final List<Source> srcs = withTapPay(player, payableSources(player), sa);
        final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
        List<Plan> raw;
        EXISTENCE_ONLY.set(Boolean.TRUE);
        try {
            raw = plans(srcs, req, poolCounts(player), delveMax);
        } finally {
            EXISTENCE_ONLY.set(Boolean.FALSE);
        }
        final List<Plan> full = withoutSacAlone(plans(srcs, req, poolCounts(player), delveMax));
        sb.append(" existencePlans=").append(raw.size()).append(" fullPlans=").append(full.size());
        if (!raw.isEmpty()) {
            final Plan p = raw.get(0);
            sb.append(" first=[");
            for (int i = 0; i < p.tapped.size(); i++) {
                final Source s = p.tapped.get(i);
                sb.append(i > 0 ? ", " : "").append(s.card == null ? "?" : s.card.getName() + "#" + s.card.getId())
                        .append(" c").append(i < p.colors.size() ? p.colors.get(i) : -1);
            }
            sb.append("] tapOther=");
            for (Map.Entry<Integer, Card> e : p.tapOther.entrySet()) {
                sb.append(e.getKey()).append("->").append(e.getValue() == null ? "?" : e.getValue().getName() + "#"
                        + e.getValue().getId() + (e.getValue().isTapped() ? "(T)" : "")
                        + (e.getValue().hasSickness() ? "(sick)" : "")).append(' ');
            }
            sb.append("life=").append(p.res.life);
        }
        return sb.toString();
    }

    /** hasPlan's search over the given sources (payableSources' list, or ManaTable's). */
    static Boolean hasPlanFrom(SpellAbility sa, Player player, List<Source> sources) {
        Boolean out;
        BLIND.set(Boolean.FALSE);
        try {
            final Requirement req = requirementDue(sa, player);
            if (req == null) {
                out = null;
            } else {
                final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
                final long capsBefore = TOO_MANY_COMBOS.get();
                final List<Source> srcs = withTapPay(player, sources, sa);
                List<Plan> raw;
                EXISTENCE_ONLY.set(Boolean.TRUE);
                try {
                    raw = plans(srcs, req, poolCounts(player), delveMax);
                } finally {
                    EXISTENCE_ONLY.set(Boolean.FALSE);
                }
                boolean anySac = false;
                for (Plan p : raw) {
                    anySac |= sacAlone(p);
                }
                final boolean any = anySac ? !withoutSacAlone(plans(srcs, req, poolCounts(player), delveMax)).isEmpty()
                        : !raw.isEmpty();
                if (PLAN_WALK_AUDIT && !anySac) {
                    EXISTENCE_AUDITED.incrementAndGet();
                    if (any != !withoutSacAlone(plans(srcs, req, poolCounts(player), delveMax)).isEmpty()) {
                        EXISTENCE_MISMATCH.incrementAndGet();
                    }
                }
                out = any ? Boolean.TRUE : BLIND.get() || TOO_MANY_COMBOS.get() != capsBefore ? null : Boolean.FALSE;
            }
        } catch (Throwable t) {
            Failures.fail("ManaPlans.hasPlanFrom", t);
            out = null;
        }
        return out;
    }

    static String unmodelledReadout() {
        return String.format("fodder modes %,d; own-tap hosts left out of their ability's plans %,d; restricted modes "
                + "kept %,d / dropped %,d for the spell; ", FODDER_MODES.get(), TAPPED_HOST_DROPPED.get(),
                RESTRICT_KEPT.get(), RESTRICT_DROPPED.get()) + (UNMODELLED.isEmpty() ? "every mana ability expressed"
                : "mana abilities NOT expressed (left out of plans): " + new java.util.TreeMap<>(UNMODELLED));
    }

    /**
     * CandidateFeatures.LAND_NAMES for playing {@code land} from hand now: {cards in hand castable this turn that are
     * not castable without a land drop / 5, largest mana value castable after the drop / 10}. A land that enters
     * tapped adds no source this turn. Castable = the planner finds a payment for the cost due, from the pool and
     * the untapped sources (the same model and arithmetic every payment plan uses).
     */
    static float[] landUnlock(Player player, Card land) {
        try {
            final List<Source> base = payableSources(player);
            final int[] pool = poolCounts(player);
            final List<Source> with = new ArrayList<>(base);
            // *** A LAND THAT GIVES LANDS A BASIC TYPE MAKES THEM ALL SOURCES OF ITS COLOUR. *** Urborg makes every land a
            // Swamp: it has no mana ability of its own, so reading only the dropped land's abilities, it unlocked nothing
            // even when it turned on a double-black spell this turn. Once it is down Forge grants the type and the live
            // planner reads the real abilities; this is only the "if I play it" estimate.
            final boolean[] granted = grantedLandColors(land);
            if (granted != null) {
                for (int i = 0; i < with.size(); i++) {
                    if (with.get(i).card != null && with.get(i).card.isLand()) {
                        with.set(i, withColors(with.get(i), granted));
                    }
                }
            }
            if (!entersTapped(land)) {
                Source ls = handLandSource(land, player);
                if (granted != null) {
                    ls = withColors(ls != null ? ls : new Source(land, false), granted);
                }
                if (ls != null) {
                    with.add(ls);
                }
            }
            int unlocks = 0;
            int maxMv = 0;
            for (Card c : player.getCardsIn(ZoneType.Hand)) {
                if (c == land || c.isLand()) {
                    continue;
                }
                boolean before = false;
                boolean after = false;
                for (SpellAbility sa : c.getSpellAbilities()) {
                    if (!sa.isSpell()) {
                        continue;
                    }
                    sa.setActivatingPlayer(player);
                    final Requirement req = requirementDue(sa, player);
                    if (req == null) {
                        continue;
                    }
                    before |= !plans(forSpell(base, sa), req, pool, 0).isEmpty();
                    after |= before || !plans(forSpell(with, sa), req, pool, 0).isEmpty();
                    if (after) {
                        break;
                    }
                }
                if (after && !before) {
                    unlocks++;
                }
                if (after) {
                    maxMv = Math.max(maxMv, c.getCMC());
                }
            }
            LAND_UNLOCK_COMPUTED.incrementAndGet();
            if (unlocks > 0) {
                LAND_UNLOCK_POSITIVE.incrementAndGet();
            }
            return new float[]{unlocks / 5f, maxMv / 10f};
        } catch (Throwable t) {
            Failures.fail("ManaPlans.landUnlock", t);
            LAND_UNLOCK_FAILED.incrementAndGet();
            return null;
        }
    }

    /** The colours of the basic land types a land's static ability adds to lands ("each land is a Swamp in addition to
     *  its other types"), or null when it adds none. Read from the effect's parameters, never the card's name. */
    static boolean[] grantedLandColors(Card land) {
        boolean[] out = null;
        for (forge.game.staticability.StaticAbility st : land.getStaticAbilities()) {
            if (!"Continuous".equals(st.getParam("Mode")) || !st.hasParam("AddType") || !st.hasParam("Affected")
                    || !st.getParam("Affected").startsWith("Land")) {
                continue;
            }
            for (String t : st.getParam("AddType").split(" & |,")) {
                final int i = switch (t.trim()) {
                    case "Plains" -> 0; case "Island" -> 1; case "Swamp" -> 2; case "Mountain" -> 3; case "Forest" -> 4;
                    default -> -1;
                };
                if (i >= 0) {
                    if (out == null) {
                        out = new boolean[COLORS.length];
                    }
                    out[i] = true;
                }
            }
        }
        if (out != null) {
            LAND_TYPE_GRANTS.incrementAndGet();
        }
        return out;
    }

    /** A copy of {@code s} that can also tap for each granted colour, as a basic land of that type does ({T}: one). */
    private static Source withColors(Source s, boolean[] granted) {
        final Source o = new Source(s.card, s.nonFungible);
        System.arraycopy(s.colors, 0, o.colors, 0, s.colors.length);
        System.arraycopy(s.amt, 0, o.amt, 0, s.amt.length);
        System.arraycopy(s.life, 0, o.life, 0, s.life.length);
        System.arraycopy(s.cost, 0, o.cost, 0, s.cost.length);
        o.amount = s.amount; o.sideEffect = s.sideEffect; o.convoke = s.convoke; o.choosesColor = s.choosesColor;
        o.tapOther = s.tapOther; o.tapOtherSa = s.tapOtherSa;
        o.bundles.addAll(s.bundles);
        for (int i = 0; i < granted.length; i++) {
            if (granted[i] && !o.colors[i]) {
                o.colors[i] = true;
                o.amt[i] = 1;
                o.life[i] = 0;
                o.cost[i] = 0;
            }
        }
        return o;
    }

    static final java.util.concurrent.atomic.AtomicLong LAND_TYPE_GRANTS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LAND_UNLOCK_COMPUTED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LAND_UNLOCK_POSITIVE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LAND_UNLOCK_FAILED = new java.util.concurrent.atomic.AtomicLong();

    /** A land in hand as the source it would be once down: its mana abilities, their restrictions not yet asked. */
    private static Source handLandSource(Card land, Player player) {
        final Source s = new Source(land, forfeitsMoreThanMana(land));
        boolean any = false;
        for (SpellAbility sa : land.getManaAbilities()) {
            sa.setActivatingPlayer(player);
            any |= addAbility(s, sa, player, false, false);
        }
        // *** A FETCHLAND IS AN UNTAPPED SOURCE TOO. *** It has no mana ability, but its ability puts a land from the
        // library onto the battlefield, untapped unless it says Tapped$ -- so this turn it is a source of each colour a
        // basic land type it can fetch makes, for the life the activation costs. Recognised by the kind of ability
        // (ChangeZone, Library -> Battlefield, the land among its ChangeType), never by name; read as tapped -- no
        // source -- when it fetches tapped (Evolving Wilds) or its types name no basic.
        if (!any) {
            for (SpellAbility sa : land.getSpellAbilities()) {
                if (sa.getApi() != ApiType.ChangeZone || !"Library".equals(sa.getParam("Origin"))
                        || !"Battlefield".equals(sa.getParam("Destination")) || sa.hasParam("Tapped")) {
                    continue;
                }
                final String types = sa.getParamOrDefault("ChangeType", "");
                final String[][] basic = {{"Plains", "W"}, {"Island", "U"}, {"Swamp", "B"}, {"Mountain", "R"},
                        {"Forest", "G"}};
                int lifeCost = 0;
                if (sa.getPayCosts() != null) {
                    for (CostPart part : sa.getPayCosts().getCostParts()) {
                        if (part instanceof CostPayLife) {
                            lifeCost += part.getAbilityAmount(sa);
                        }
                    }
                }
                for (String[] b : basic) {
                    if (types.contains(b[0])) {
                        final int i = indexOfColor(b[1]);
                        if (i >= 0) {
                            s.colors[i] = true;
                            s.amt[i] = 1;
                            s.life[i] = lifeCost;
                            any = true;
                        }
                    }
                }
            }
        }
        if (!any) {
            return null;
        }
        s.amount = maxAmount(s);
        return s;
    }

    /**
     * Whether {@code land} enters the battlefield tapped if played now: a replacement of its own move to the battlefield
     * whose effect taps it (Temples, gain lands, tri-lands, checklands). By the kind of replacement, never by name.
     *
     * <p>*** A CONDITIONAL TAP IS READ ON THE BOARD AS IT IS. *** A checkland "enters tapped unless you control a Swamp
     * or a Mountain": Forge's own condition check on the tap (its Condition* parameters, read for the land's controller)
     * and the replacement's own requirements decide, as they will when it is played. Counting every conditional tap as
     * tapped told the land-drop choice that a checkland unlocks nothing on the turns it enters untapped. A check that
     * throws counts as tapped, the conservative reading, and is counted in Failures.
     */
    static boolean entersTapped(Card land) {
        for (forge.game.replacement.ReplacementEffect re : land.getReplacementEffects()) {
            if (re.getMode() != forge.game.replacement.ReplacementType.Moved
                    || !"Battlefield".equals(re.getParam("Destination"))) {
                continue;
            }
            final SpellAbility o = re.getOverridingAbility();
            if (o == null || o.getApi() != forge.game.ability.ApiType.Tap) {
                continue;
            }
            try {
                o.setActivatingPlayer(land.getController());
                if (re.requirementsCheck(land.getGame()) && o.metConditions()) {
                    return true;
                }
            } catch (Throwable t) {
                Failures.fail("ManaPlans.entersTapped", t);
                return true;
            }
        }
        return false;
    }

    /** {life, amount, the activation's own generic cost} for activating {@code ma} of {@code card} in colour {@code c},
     *  or null if it cannot make it. */
    static int[] profile(Card card, SpellAbility ma, int c) {
        if (c < 0 || c >= COLORS.length) {
            return null;
        }
        final Source one = new Source(card, false);
        // the restriction check reads the ability's activating player, unset on a card nobody has asked about yet (a
        // fresh copy's): sourceOf sets it for the same reason. Left to whoever walked the board first, the answer
        // depended on whether a walk had run -- with the mana table answering, none had, and every ability read as
        // making nothing
        ma.setActivatingPlayer(card.getController());
        if (!addAbility(one, ma, card.getController(), true) || !one.colors[c]) {
            return null;
        }
        return new int[]{one.life[c], one.amt[c], one.cost[c]};
    }

    /** How much of colour {@code c} one activation makes now: its Amount, evaluated; "Chosen" read as that colour. */
    private static int amountFor(Card host, SpellAbility manaSa, int c, boolean chosen) {
        if (!manaSa.hasParam("Amount")) {
            return 1;
        }
        String amount = manaSa.getParam("Amount").trim();
        if (chosen) {
            String expr = host.hasSVar(amount) ? host.getSVar(amount) : amount;
            if (expr.contains("Chosen")) {
                if (c == COLORLESS) {
                    return 0;
                }
                expr = expr.replace("Chosen", Character.toUpperCase(COLOR_LONG[c].charAt(0)) + COLOR_LONG[c].substring(1));
                return AbilityUtils.calculateAmount(host, expr, manaSa);
            }
        }
        return AbilityUtils.calculateAmount(host, amount, manaSa);
    }

    private static int indexOfColor(String symbol) {
        for (int i = 0; i < COLORS.length; i++) {
            if (COLORS[i].equals(symbol)) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Is anything in play REPLACING mana production -- Mana Reflection, Gauntlet of Power, Contamination? It can
     * change the colour or amount any tap yields, so a plan could under-cover the cost. Refuse outright. Scans BOTH
     * battlefields.
     */
    /**
     * *** A COST RAISE REACHES MANA ABILITIES TOO. *** Oppressive Rays makes the enchanted creature's {T}: Add cost {3}
     * more; the printed cost reads free, so a plan counted the creature as a free source, and Forge paid the {3} from the
     * mana the plan had floated for the spell. True when a RaiseCost, ReduceCost or SetCost static that is not limited to
     * spells sits on a battlefield or in a command zone: only then does a source's ability pay for Forge's cost
     * calculation (which walks every static in the game) to price it at its due cost.
     */
    static boolean abilityCostsModified(Game game) {
        if (game == null) {
            return false;
        }
        // the cards holding a cost-modifying static, from the zones' maintained per-mode lists
        try {
            for (final Card c : game.azStaticSourceCarriers(forge.game.staticability.StaticAbilityMode.RaiseCost,
                    forge.game.staticability.StaticAbilityMode.ReduceCost, forge.game.staticability.StaticAbilityMode.SetCost)) {
                final forge.game.zone.Zone z = c.getZone();
                if (z == null || !(z.is(ZoneType.Battlefield) || z.is(ZoneType.Command))) {
                    continue;
                }
                for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                    if ((st.checkMode(forge.game.staticability.StaticAbilityMode.RaiseCost)
                            || st.checkMode(forge.game.staticability.StaticAbilityMode.ReduceCost)
                            || st.checkMode(forge.game.staticability.StaticAbilityMode.SetCost))
                            && !"Spell".equals(st.getParam("Type"))) {
                        return true;
                    }
                }
            }
            return false;
        } catch (Throwable t) {
            Failures.fail("ManaPlans.abilityCostsModified", t);
            return true;
        }
    }

    /** Activating {@code ma} costs mana: printed, or added by a raise ({@link #abilityCostsModified}). */
    static boolean activationCostsMana(SpellAbility ma, Player player) {
        if (ma.getPayCosts() != null && !ma.getPayCosts().hasNoManaCost()) {
            return true;
        }
        if (!abilityCostsModified(player.getGame())) {
            return false;
        }
        final ManaCost due = manaDue(ma, player);
        return due == null || due.getCMC() > 0;
    }

    static boolean manaProductionIsReplaced(Game game) {
        if (game == null) {
            return true;
        }
        // the game's maintained replacement-type index: no ProduceMana replacement anywhere, none on the battlefield
        if (EnumScope.repTypeAbsentNow(game, ReplacementType.ProduceMana)) {
            return false;
        }
        try {
            // the battlefield's maintained ProduceMana carriers, not every permanent's replacements
            for (Player p : game.getPlayers()) {
                final forge.game.zone.Zone bf = p.getZone(ZoneType.Battlefield);
                for (Card c : ZoneCarriers.getMode(bf, ReplacementType.ProduceMana.ordinal(),
                        () -> ((forge.game.zone.PlayerZoneBattlefield) bf).getCards(false))) {
                    if (!c.isPhasedOut()) {
                        return true;
                    }
                }
            }
            return false;
        } catch (Throwable t) {
            Failures.fail("ManaPlans.manaProductionIsReplaced", t);
            return true;
        }
    }

    /**
     * Does tapping this permanent for mana cost anything BEYOND the mana? A creature could attack or block; a manland
     * could become one; a {T} ability that is not mana is spent. Deliberately a boolean: the plan records the card's
     * NAME as the forgone side effect, so a 5/5 and a 1/1 stay incomparable.
     */
    private static boolean forfeitsMoreThanMana(Card c) {
        if (c.isCreature()) {
            return true;
        }
        try {
            for (SpellAbility sa : c.getNonManaAbilities()) {
                if (sa == null) {
                    continue;
                }
                if (sa.getApi() == ApiType.Animate || sa.getApi() == ApiType.AnimateAll) {
                    return true;
                }
                if (sa.getPayCosts() != null && sa.getPayCosts().hasTapCost()) {
                    return true;
                }
            }
        } catch (Throwable ignored) {
            Failures.fail("ManaPlans.forfeitsMoreThanMana", ignored);
            return true;
        }
        return false;
    }

    /** The sources as the model sees them, for diagnostics. */
    static String describeSources(List<Source> sources) {
        final StringBuilder sb = new StringBuilder();
        for (Source s : sources) {
            sb.append(sb.length() == 0 ? "" : " ; ").append(s.card.getName()).append('#').append(s.card.getId())
                    .append(" amt").append(Arrays.toString(s.amt)).append(" life").append(Arrays.toString(s.life))
                    .append(" cost").append(Arrays.toString(s.cost)).append(s.sideEffect == null ? "" : " " + s.sideEffect)
                    .append(s.bundles.isEmpty() ? "" : " bundles" + s.bundles);
        }
        return sb.toString();
    }

    /** Non-dominated plans per planned spell: [0..9], 10-15, 16-31, 32-63, 64-127, 128-255, 256+. */
    private static final java.util.concurrent.atomic.AtomicLongArray PLAN_COUNTS =
            new java.util.concurrent.atomic.AtomicLongArray(16);

    static String planCountHistogram() {
        final StringBuilder sb = new StringBuilder();
        final String[] lab = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10-15", "16-31", "32-63", "64-127",
                "128-255", "256+"};
        for (int i = 0; i < lab.length; i++) {
            if (PLAN_COUNTS.get(i) > 0) {
                sb.append(sb.length() == 0 ? "" : " ").append(lab[i]).append(':').append(PLAN_COUNTS.get(i));
            }
        }
        return sb.toString();
    }

    /** How often the enumeration gave the payment back to Forge, and why. */
    static final java.util.concurrent.atomic.AtomicLong TOO_MANY_COMBOS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TOO_MANY_PLANS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * A plan that SACRIFICES a mana source (Black Lotus) and taps no land is not a plan.
     * Cracked with every land already spent, such a source buys one more cheap spell this turn and gives up the turn it
     * would have powered out a much bigger one; our seat may not do it (a plainly correct rule while limited is
     * learned). The judge never sees those plans, and a spell whose only payments are of that kind is not offered
     * (LegalMoves.enumerateLegalFor), so Forge's own payment is never left to crack the source for it either.
     */
    static final java.util.concurrent.atomic.AtomicLong SAC_ALONE_PLANS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SAC_ALONE_SPELLS = new java.util.concurrent.atomic.AtomicLong();

    /** The plan sacrifices a mana source and taps no land. */
    static boolean sacAlone(Plan p) {
        boolean sac = false;
        for (Source s : p.tapped) {
            if (s.card.isLand()) {
                return false;
            }
            sac |= sacrificesItself(s);
        }
        return sac;
    }

    private static List<Plan> withoutSacAlone(List<Plan> plans) {
        final List<Plan> out = new ArrayList<>(plans.size());
        for (Plan p : plans) {
            if (sacAlone(p)) {
                SAC_ALONE_PLANS.incrementAndGet();
            } else {
                out.add(p);
            }
        }
        return out;
    }

    /**
     * Whether every way to pay {@code sa} now sacrifices a mana source with no land tapped (see SAC_ALONE_PLANS): false
     * when no payable source is sacrificed for its mana (the cheap common case), or when the spell is outside what we
     * plan.
     */
    static boolean onlySacAlone(List<Source> payable, SpellAbility sa, Player player) {
        boolean anySac = false;
        for (Source s : payable) {
            anySac |= sacrificesItself(s);
        }
        if (!anySac) {
            return false;
        }
        final Requirement req = requirementDue(sa, player);
        if (req == null) {
            return false;
        }
        final List<Source> all = withTapPay(player, payable, sa);
        final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
        final List<Plan> plans = plans(all, req, poolCounts(player), delveMax);
        if (plans.isEmpty()) {
            return false;
        }
        for (Plan p : plans) {
            if (!sacAlone(p)) {
                return false;
            }
        }
        SAC_ALONE_SPELLS.incrementAndGet();
        return true;
    }

    /**
     * Whether every way to pay {@code sa} now sacrifices a mana source (Black Lotus), land or no land: casting it now
     * spends the source. False when nothing payable is sacrificed for mana, when some plan keeps it, or when the spell
     * is outside what we plan.
     */
    static boolean needsSacrifice(List<Source> payable, SpellAbility sa, Player player) {
        boolean anySac = false;
        for (Source s : payable) {
            anySac |= sacrificesItself(s);
        }
        if (!anySac) {
            return false;
        }
        final Requirement req = requirementDue(sa, player);
        if (req == null) {
            return false;
        }
        final List<Source> all = withTapPay(player, payable, sa);
        final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
        final List<Plan> plans = plans(all, req, poolCounts(player), delveMax);
        if (plans.isEmpty()) {
            return false;
        }
        for (Plan p : plans) {
            boolean sac = false;
            for (Source s : p.tapped) {
                sac |= sacrificesItself(s);
            }
            if (!sac) {
                return false;
            }
        }
        return true;
    }

    /**
     * {@code sources} plus what can tap to pay {@code sa} (convoke: each untapped creature, one pip of a colour it has
     * or one generic; improvise: each untapped artifact, one generic). A card that is not a mana source becomes a
     * tap-pay source; one that is -- a mana creature, a mana rock -- keeps its mana modes and gains tap-pay modes
     * ({@link Bundle#tapPay}), so a plan taps it once, for mana or to pay, never both. Copies: the shared list is not
     * changed. A summoning-sick creature cannot tap for mana but can convoke.
     */
    static List<Source> withTapPay(Player player, List<Source> sources, SpellAbility sa) {
        return withTapPay(player, sources, sa, null);
    }

    /**
     * {@link #withTapPay}, its tap-pay candidates only those in {@code tapFree} (null: every untapped one): a search
     * paying on a board where its attackers are not yet tapped must not convoke with them.
     */
    static List<Source> withTapPay(Player player, List<Source> sources, SpellAbility sa, Set<Integer> tapFree) {
        sources = allowedBySpell(sources, sa);
        sources = forSpell(sources, sa);
        sources = withoutTappedHost(sources, sa);
        sources = keepingTapCostCards(player, sources, sa);
        final boolean conv = convokes(sa);
        final boolean impr = improvises(sa);
        if (!conv && !impr) {
            return new ArrayList<>(sources);
        }
        final Map<Card, Integer> at = new java.util.HashMap<>();
        final List<Source> out = new ArrayList<>(sources);
        for (int i = 0; i < out.size(); i++) {
            at.put(out.get(i).card, i);
        }
        for (Card c : player.getCardsIn(ZoneType.Battlefield)) {
            if (c.isTapped() || !((conv && c.isCreature()) || (impr && c.isArtifact()))
                    || (tapFree != null && !tapFree.contains(c.getId()))) {
                continue;
            }
            final boolean[] pays = new boolean[COLORS.length];
            pays[COLORLESS] = true;           // one generic
            if (conv && c.isCreature()) {
                for (int i = 0; i < COLORLESS; i++) {
                    pays[i] = c.getColor().hasAnyColor(COLOR_BYTES[i]);
                }
            }
            final Integer idx = at.get(c);
            if (idx == null) {
                final Source s = new Source(c, c.isCreature() || forfeitsMoreThanMana(c));
                s.convoke = true;
                for (int i = 0; i < COLORS.length; i++) {
                    if (pays[i]) {
                        s.colors[i] = true;
                        s.amt[i] = 1;
                        s.life[i] = 0;
                    }
                }
                out.add(s);
            } else {
                final Source s = copyOf(out.get(idx));
                for (int i = 0; i < COLORS.length; i++) {
                    if (pays[i]) {
                        final int[] y = new int[COLORS.length];
                        y[i] = 1;
                        s.bundles.add(new Bundle(y, 0, 0, new int[COLORS.length], List.of(), -1, null, true));
                    }
                }
                s.amount = maxAmount(s);
                out.set(idx, s);
            }
        }
        return out;
    }

    /**
     * *** AN ABILITY THAT TAPS ITS OWN CARD CANNOT BE PAID WITH THAT CARD'S MANA. *** Gavony Township's {2}{G}{W}, {T}:
     * the planner counted Township's own {T}: add {C} toward the {2}, the plan floated it, and the activation's tap then
     * had nothing to tap: the play failed. {@code sources} without {@code sa}'s host when its cost taps it.
     */
    static List<Source> withoutTappedHost(List<Source> sources, SpellAbility sa) {
        if (!hostStaysUntapped(sa)) {
            return sources;
        }
        final Card host = sa.getHostCard();
        boolean has = false;
        for (Source s : sources) {
            has |= s.card == host;
        }
        if (!has) {
            return sources;
        }
        final List<Source> out = new ArrayList<>(sources.size());
        for (Source s : sources) {
            if (s.card != host) {
                out.add(s);
            }
        }
        TAPPED_HOST_DROPPED.incrementAndGet();
        return out;
    }

    static final java.util.concurrent.atomic.AtomicLong TAPPED_HOST_DROPPED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Must {@code sa}'s own card stay untapped through its payment, so its own mana is not a source for it? Its cost taps
     * it ({@link #withoutTappedHost}), or it animates the land it is on (a manland: Mutavault's {1}): tapped for its own
     * mana, the creature it becomes can neither attack nor block, which is the reason to make it.
     */
    static boolean hostStaysUntapped(SpellAbility sa) {
        if (sa == null || sa.getHostCard() == null || sa.getPayCosts() == null) {
            return false;
        }
        if (sa.getPayCosts().hasTapCost()) {
            return true;
        }
        return sa.getApi() == ApiType.Animate && sa.getHostCard().isLand() && !sa.usesTargeting()
                && (!sa.hasParam("Defined") || "Self".equals(sa.getParam("Defined")));
    }

    /**
     * *** A SPELL THAT TAPS CREATURES AS A COST KEEPS THEM UNTAPPED IN ITS PLANS. *** Shared Discovery's "tap four
     * untapped creatures": a plan that tapped Birds of Paradise for the {U} left three, and the cast failed. Of the
     * cards {@code sa}'s tap-another cost may tap, the plans may use at most (that many minus the cost's count); the
     * rest are left out of its sources.
     */
    static List<Source> keepingTapCostCards(Player player, List<Source> sources, SpellAbility sa) {
        if (sa == null || sa.getPayCosts() == null || player == null) {
            return sources;
        }
        for (CostPart part : sa.getPayCosts().getCostParts()) {
            if (!(part instanceof CostTapType ct) || part.payCostFromSource()) {
                continue;
            }
            final int need = part.getAbilityAmount(sa);
            final List<Card> valid = new ArrayList<>();
            for (Card c : CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), ct.getType().split(";"),
                    player, sa.getHostCard(), sa)) {
                if (!c.isTapped() && (ct.canTapSource || c != sa.getHostCard())) {
                    valid.add(c);
                }
            }
            int spare = valid.size() - need;
            final List<Source> out = new ArrayList<>(sources.size());
            boolean dropped = false;
            for (Source s : sources) {
                if (valid.contains(s.card)) {
                    if (spare <= 0) {
                        dropped = true;
                        continue;
                    }
                    spare--;
                }
                out.add(s);
            }
            if (dropped) {
                TAP_COST_KEPT.incrementAndGet();
                sources = out;
            }
        }
        return sources;
    }

    static final java.util.concurrent.atomic.AtomicLong TAP_COST_KEPT = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The convoke and improvise taps of the planner's plan for paying {@code cost} with the fewest of them, each tap
     * paying the symbol the plan gives it (a pip of its colour while the cost has one, else one generic); null when no
     * plan pays it. For a payment the planner does not execute (a lookahead copy's cast, paid by Forge's cost payment),
     * so the taps the copy makes are a payment that exists.
     */
    static Map<Card, ManaCostShard> planTaps(SpellAbility sa, Player player, ManaCost cost) {
        try {
            final Requirement req = new Requirement(cost);
            if (req.unsupported || req.xShards > 0 || req.total() == 0) {
                return null;
            }
            req.lifeCap = lifeCapOf(player, sa);
            req.costTapsHost = costTapsHost(sa);
            final List<Plan> plans = withoutSacAlone(plans(withTapPay(player, payableSources(player), sa), req,
                    poolCounts(player), 0));
            Plan best = null;
            int bestTaps = Integer.MAX_VALUE;
            for (Plan p : plans) {
                int taps = 0;
                for (int i = 0; i < p.tapped.size(); i++) {
                    taps += isTapPay(p.tapped.get(i), p.colors.get(i)) ? 1 : 0;
                }
                if (taps > 0 && taps < bestTaps) {
                    best = p;
                    bestTaps = taps;
                }
            }
            if (best == null) {
                return null;
            }
            final List<ManaCostShard> left = new ArrayList<>();
            for (ManaCostShard sh : cost) {
                left.add(sh);
            }
            int generic = cost.getGenericCost();
            final Map<Card, ManaCostShard> out = new java.util.LinkedHashMap<>();
            for (int i = 0; i < best.tapped.size(); i++) {
                final Source s = best.tapped.get(i);
                final int m = best.colors.get(i);
                if (!isTapPay(s, m)) {
                    continue;
                }
                int c = -1;
                for (int k = 0; k < COLORLESS; k++) {
                    if (out(s, m, k) > 0) {
                        c = k;
                    }
                }
                ManaCostShard pick = null;
                if (c >= 0) {
                    for (ManaCostShard sh : left) {
                        if (!sh.isSnow() && !sh.isPhyrexian() && (sh.getColorMask() & COLOR_BYTES[c]) != 0) {
                            pick = sh;
                            break;
                        }
                    }
                }
                if (pick != null) {
                    left.remove(pick);
                } else if (generic > 0) {
                    pick = ManaCostShard.GENERIC;
                    generic--;
                }
                if (pick != null) {
                    out.put(s.card, pick);
                }
            }
            return out.isEmpty() ? null : out;
        } catch (Throwable t) {
            Failures.fail("ManaPlans.planTaps", t);
            return null;
        }
    }

    /** A convoke or improvise spell has a plan now, taps included (legality: LegalMoves.canPayCostSafely). */
    static boolean tapPayLegal(SpellAbility sa, Player player) {
        try {
            final Requirement req = requirementDue(sa, player);
            if (req == null) {
                return false;
            }
            final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
            return !withoutSacAlone(plans(withTapPay(player, payableSources(player), sa), req, poolCounts(player),
                    delveMax)).isEmpty();
        } catch (Throwable t) {
            Failures.fail("ManaPlans.tapPayLegal", t);
            return false;
        }
    }

    /**
     * {@code sources} as they can pay {@code sa}: a restricted bundle stays only when Forge's own restriction check
     * passes for the spell ({@code AbilityManaPart.meetsManaRestrictions}), so Cavern of Souls' coloured mana is in the
     * plans of a creature of the chosen type and in no others. Copies only the sources it changes.
     */
    static List<Source> forSpell(List<Source> sources, SpellAbility sa) {
        List<Source> out = null;
        for (int i = 0; i < sources.size(); i++) {
            final Source s = sources.get(i);
            boolean drop = false;
            for (Bundle b : s.bundles) {
                if (b.restrict != null) {
                    final boolean ok = meets(b.restrict, sa);
                    (ok ? RESTRICT_KEPT : RESTRICT_DROPPED).incrementAndGet();
                    drop |= !ok;
                }
            }
            if (!drop) {
                continue;
            }
            if (out == null) {
                out = new ArrayList<>(sources);
            }
            final Source o = copyOf(s);
            o.bundles.clear();
            for (Bundle b : s.bundles) {
                if (b.restrict == null || meets(b.restrict, sa)) {
                    o.bundles.add(b);
                }
            }
            o.amount = maxAmount(o);
            boolean any = o.amount > 0;
            for (boolean c : o.colors) {
                any |= c;
            }
            if (any) {
                out.set(i, o);
            } else {
                out.set(i, null);
            }
        }
        if (out == null) {
            return sources;
        }
        out.removeIf(java.util.Objects::isNull);
        return out;
    }

    /** Restricted bundle modes kept for a spell that qualifies, and dropped for one that does not. */
    static final java.util.concurrent.atomic.AtomicLong RESTRICT_KEPT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong RESTRICT_DROPPED = new java.util.concurrent.atomic.AtomicLong();

    private static boolean meets(AbilityManaPart mp, SpellAbility sa) {
        try {
            return sa != null && mp.meetsManaRestrictions(sa);
        } catch (Throwable t) {
            Failures.fail("ManaPlans.meets", t);
            return false;
        }
    }

    /** Which restricted mana abilities on {@code player}'s battlefield {@code sa} qualifies for, for cache keys. */
    static String restrictionKey(SpellAbility sa, Player player) {
        final StringBuilder sb = new StringBuilder();
        // the restricted modes of the player's MAINTAINED sources (a restricted ability is a bundle with
        // its mana part), not a battlefield read; a tapped source pays nothing, so it decides no plan and no key
        final List<Source> table = ManaTable.sources(player);
        if (table != null) {
            for (final Source s : table) {
                for (final Bundle b : s.bundles) {
                    if (b.restrict != null) {
                        sb.append(meets(b.restrict, sa) ? '1' : '0');
                    }
                }
            }
            return sb.toString();
        }
        for (Card c : player.getCardsIn(ZoneType.Battlefield)) {
            for (SpellAbility ma : c.getManaAbilities()) {
                final AbilityManaPart mp = ma.getManaPart();
                if (mp != null && ((mp.getManaRestrictions() != null && !mp.getManaRestrictions().isEmpty())
                        || (mp.getExtraManaRestriction() != null && !mp.getExtraManaRestriction().isEmpty()))) {
                    sb.append(meets(mp, sa) ? '1' : '0');
                }
            }
        }
        return sb.toString();
    }

    /** A copy of {@code s} with its own bundle list. */
    /**
     * {@code s} for a copy of its game: the same model, every game object in it (its card, an outlet host, the ability
     * and cost part it taps another permanent with, a restricted mana part) replaced by the copy's. Null when one does not
     * map exactly; a source never refers to another game's objects, which execution would act on.
     */
    static Source remap(Source s, java.util.function.Function<Card, Card> map) {
        final Card c = map.apply(s.card);
        if (c == null) {
            return null;
        }
        final Source o = new Source(c, s.nonFungible);
        System.arraycopy(s.colors, 0, o.colors, 0, s.colors.length);
        System.arraycopy(s.amt, 0, o.amt, 0, s.amt.length);
        System.arraycopy(s.life, 0, o.life, 0, s.life.length);
        System.arraycopy(s.cost, 0, o.cost, 0, s.cost.length);
        o.amount = s.amount; o.sideEffect = s.sideEffect; o.convoke = s.convoke; o.choosesColor = s.choosesColor;
        if (s.tapOtherSa != null) {
            final SpellAbility sa = sameManaAbility(s.card, c, s.tapOtherSa);
            if (sa == null || sa.getPayCosts() == null) {
                return null;
            }
            final int pi = s.tapOtherSa.getPayCosts().getCostParts().indexOf(s.tapOther);
            if (pi < 0 || pi >= sa.getPayCosts().getCostParts().size()
                    || !(sa.getPayCosts().getCostParts().get(pi) instanceof CostTapType ct)) {
                return null;
            }
            o.tapOtherSa = sa;
            o.tapOther = ct;
        } else if (s.tapOther != null) {
            return null;
        }
        for (final Bundle b : s.bundles) {
            final Card h = b.host == null ? null : map.apply(b.host);
            if (b.host != null && h == null) {
                return null;
            }
            AbilityManaPart r = null;
            if (b.restrict != null) {
                r = sameManaPart(b.host == null ? s.card : b.host, b.host == null ? c : h, b.restrict);
                if (r == null) {
                    return null;
                }
            }
            final Bundle ob = new Bundle(b.yield, b.life, b.costGeneric, b.costPips, b.costHybrid, b.ability, b.express,
                    b.tapPay, r, h, b.side);
            // *** THE STAGE TRAVELS WITH THE MODE. *** Dropped here, a copy staged the whole yield (a Verdant Haven
            // land's own colour AND the extra one) for the trigger's single-colour choice, and Forge read the two-colour
            // answer as colourless: the extra mana the plan counted on paid nothing.
            ob.stageOverride = b.stageOverride;
            o.bundles.add(ob);
        }
        return o;
    }

    /** The copy card's mana ability at the live one's position, when it is the same ability (same parameters). */
    private static SpellAbility sameManaAbility(Card live, Card copy, SpellAbility sa) {
        int i = 0;
        for (final SpellAbility x : live.getManaAbilities()) {
            if (x == sa) {
                int j = 0;
                for (final SpellAbility y : copy.getManaAbilities()) {
                    if (j++ == i) {
                        return y.getMapParams().equals(x.getMapParams()) ? y : null;
                    }
                }
                return null;
            }
            i++;
        }
        return null;
    }

    /** The copy card's mana part at the live part's place (which mana ability, how deep in its sub-abilities). */
    private static AbilityManaPart sameManaPart(Card live, Card copy, AbilityManaPart part) {
        for (final SpellAbility x : live.getManaAbilities()) {
            int depth = 0;
            for (SpellAbility d = x; d != null; d = d.getSubAbility(), depth++) {
                if (d.getManaPart() == part) {
                    SpellAbility e = sameManaAbility(live, copy, x);
                    for (int k = 0; k < depth && e != null; k++) {
                        e = e.getSubAbility();
                    }
                    return e == null ? null : e.getManaPart();
                }
            }
        }
        return null;
    }

    /** Whether every game object {@code s} refers to belongs to {@code g} (the copy audit). */
    static boolean ownedBy(Source s, Game g) {
        if (s.card.getGame() != g || (s.tapOtherSa != null && s.tapOtherSa.getHostCard().getGame() != g)) {
            return false;
        }
        for (final Bundle b : s.bundles) {
            if ((b.host != null && b.host.getGame() != g)
                    || (b.restrict != null && b.restrict.getSourceCard() != null && b.restrict.getSourceCard().getGame() != g)) {
                return false;
            }
        }
        return true;
    }

    private static Source copyOf(Source s) {
        final Source o = new Source(s.card, s.nonFungible);
        System.arraycopy(s.colors, 0, o.colors, 0, s.colors.length);
        System.arraycopy(s.amt, 0, o.amt, 0, s.amt.length);
        System.arraycopy(s.life, 0, o.life, 0, s.life.length);
        System.arraycopy(s.cost, 0, o.cost, 0, s.cost.length);
        o.amount = s.amount; o.sideEffect = s.sideEffect; o.convoke = s.convoke; o.choosesColor = s.choosesColor;
        o.tapOther = s.tapOther; o.tapOtherSa = s.tapOtherSa;
        o.bundles.addAll(s.bundles);
        return o;
    }

    /**
     * Non-dominated plans for {@code req}, paid from the pool, {@code sources}, and up to {@code delveMax} graveyard
     * cards. Empty when the cost cannot be covered or the board is too large to enumerate.
     */
    static List<Plan> plans(List<Source> sources, Requirement req, int[] pool, int delveMax) {
        final long azT = System.nanoTime();
        try {
            final List<Plan> out = plans0(sources, req, pool, delveMax);
            // *** A PAYMENT NEVER PAYS THE PAYER'S LAST LIFE. *** Mana Confluence or a pain land at 1 life, or phyrexian
            // pips with them: the payer would lose at the next state-based check, before the spell resolved. The cap
            // counted phyrexian pips only, so such plans were offered and judged.
            final int before = out.size();
            out.removeIf(p -> p.res.life > req.lifeCap);
            if (out.size() < before) {
                LIFE_CAPPED.addAndGet(before - out.size());
            }
            return out;
        } finally {
            PROF_PLANS.add(System.nanoTime() - azT);
        }
    }

    /** Where planning time goes: calls and nanoseconds per entry point (readout only). */
    static final class Prof {
        final java.util.concurrent.atomic.AtomicLong n = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong ns = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong max = new java.util.concurrent.atomic.AtomicLong();

        void add(long dt) {
            n.incrementAndGet();
            ns.addAndGet(dt);
            max.accumulateAndGet(dt, Math::max);
        }

        @Override
        public String toString() {
            return String.format("%,d calls %.1f s (max %.0f ms)", n.get(), ns.get() / 1e9, max.get() / 1e6);
        }
    }

    static final Prof PROF_PLANS = new Prof();
    /**
     * *** WHETHER A PLAN EXISTS NEEDS NO DOMINANCE PASS. *** hasPlan asks only that, for every option of every decision,
     * and the pass compares every pair of plans: on two land-heavy boards a control mirror spent most of each
     * decision there and ran into the game cap. A dominated plan's dominator is kept, so the pass never empties a
     * list -- except that a sacrifice-alone plan (withoutSacAlone) can be the only survivor; so the pass is skipped only
     * when no feasible plan is one, and the answer is the same (-Daz.planwalkaudit compares both).
     */
    private static final ThreadLocal<Boolean> EXISTENCE_ONLY = ThreadLocal.withInitial(() -> Boolean.FALSE);
    static final java.util.concurrent.atomic.AtomicLong EXISTENCE_AUDITED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong EXISTENCE_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    /** Plans dropped for paying the payer's last life (see plans). */
    static final java.util.concurrent.atomic.AtomicLong LIFE_CAPPED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The life {@code player} may pay for {@code sa}'s mana: all but the last point, unless it cannot lose for 0 life.
     *
     * *** THE ABILITY'S OWN LIFE COST COMES OUT OF THE SAME LIFE. *** Sentry of the Underworld's "{W}{B}, Pay 3 life":
     * a pain land's point paid for the {W} leaves too little for the 3, and Forge's re-check after the mana refused the
     * whole cost while the planner had called it payable. The mana may spend only what the cost's life parts leave.
     */
    static int lifeCapOf(Player player, SpellAbility sa) {
        if (player == null) {
            return Integer.MAX_VALUE / 4;
        }
        if (player.cantLoseForZeroOrLessLife()) {
            return player.canPayLife(1, false, sa) ? Integer.MAX_VALUE / 4 : 0;
        }
        return player.canPayLife(1, false, sa) ? Math.max(0, player.getLife() - 1 - ownLifeCost(sa)) : 0;
    }

    /** The permanent {@code sa}'s own cost taps ({T} on its host), or null: a spell, or an ability that does not tap. */
    static Card costTapsHost(SpellAbility sa) {
        return sa != null && !sa.isSpell() && sa.getPayCosts() != null && sa.getPayCosts().hasTapCost()
                ? sa.getHostCard() : null;
    }

    /** The life {@code sa}'s own cost pays besides its mana (its Pay N life parts), 0 when it has none. */
    static int ownLifeCost(SpellAbility sa) {
        if (sa == null || sa.getPayCosts() == null) {
            return 0;
        }
        int n = 0;
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof CostPayLife pl) {
                n += pl.getAbilityAmount(sa);
            }
        }
        return n;
    }
    static final Prof PROF_MAXX = new Prof();
    static final Prof PROF_ALLOC = new Prof();
    static final java.util.concurrent.atomic.AtomicLong PROF_MAXX_TRIES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_SEARCH_LEAVES = new java.util.concurrent.atomic.AtomicLong();

    static String profReadout() {
        return "PLANNER TIME: plans " + PROF_PLANS + "; maxPayableX " + PROF_MAXX + ", " + String.format("%,d", PROF_MAXX_TRIES.get())
                + " X values tried; allocate " + PROF_ALLOC + ", " + String.format("%,d", PROF_SEARCH_LEAVES.get())
                + " mode assignments reached";
    }

    private static List<Plan> plans0(List<Source> sources, Requirement req, int[] pool, int delveMax) {
        final int np = req.phyrexian.size();
        final int nt = req.twoOr.size();
        if (np == 0 && nt == 0) {
            return plainPlans(sources, req, pool, delveMax);
        }
        // every assignment of the choice pips, each with its own plans; then dominance across all of them (life paid
        // is part of what a payment leaves, so paying 2 life and keeping a land open are compared like any two plans)
        final List<Plan> all = new ArrayList<>();
        final Set<String> seen = new LinkedHashSet<>();
        for (int lm = 0; lm < (1 << np); lm++) {
            final int lifePips = Integer.bitCount(lm);
            if (2 * lifePips > req.lifeCap) {
                continue;
            }
            for (int tm = 0; tm < (1 << nt); tm++) {
                final boolean[] life = new boolean[np];
                final boolean[] two = new boolean[nt];
                for (int i = 0; i < np; i++) {
                    life[i] = (lm & (1 << i)) != 0;
                }
                for (int i = 0; i < nt; i++) {
                    two[i] = (tm & (1 << i)) != 0;
                }
                final Requirement r = req.assigned(life, two);
                if (r.total() == 0) {
                    final Plan p = new Plan();                  // everything paid in life
                    System.arraycopy(pool, 0, p.res.pool, 0, p.res.pool.length);
                    p.res.left.addAll(sources);
                    p.res.left.removeIf(s -> s.convoke);
                    stamp(p, req, life, two);
                    if (seen.add(p.signature())) {
                        all.add(p);
                    }
                    continue;
                }
                for (Plan p : plainPlans(sources, r, pool, delveMax)) {
                    stamp(p, req, life, two);
                    if (seen.add(p.signature())) {
                        all.add(p);
                    }
                }
            }
        }
        final List<Plan> out = new ArrayList<>();
        for (Plan a : all) {
            boolean dominated = false;
            for (Plan b : all) {
                if (b != a && !EXISTENCE_ONLY.get() && b.dominates(a)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                out.add(a);
            }
        }
        return out;
    }

    /** Records a plan's choice-pip assignment and adds the life it pays. */
    private static void stamp(Plan p, Requirement req, boolean[] life, boolean[] two) {
        for (int i = 0; i < life.length; i++) {
            if (life[i]) {
                p.phyLife[req.phyrexian.get(i)]++;
                p.res.life += 2;
            }
        }
        for (int i = 0; i < two.length; i++) {
            if (two[i]) {
                p.twoGeneric[req.twoOr.get(i)]++;
            }
        }
        p.res.invalidate();
    }

    private static List<Plan> plainPlans(List<Source> sources, Requirement req, int[] pool, int delveMax) {
        final Demand base = new Demand(req, pool);
        final Map<String, List<Source>> groupsByKey = new LinkedHashMap<>();
        for (Source s : sources) {
            groupsByKey.computeIfAbsent(s.key(), k -> new ArrayList<>()).add(s);
        }
        final List<List<Source>> groups = new ArrayList<>(groupsByKey.values());
        final int dMax = Math.max(0, Math.min(delveMax, base.generic));
        final Budget budget = new Budget(groups, base);
        long combos = 0;
        for (int d = 0; d <= dMax && combos <= MAX_COMBOS; d++) {
            combos += budget.count(d, MAX_COMBOS + 1 - combos);
        }
        if (combos > MAX_COMBOS) {
            return greedyPlan(groups, base, dMax);
        }
        final Set<String> seen = new LinkedHashSet<>();
        final List<Plan> feasible = new ArrayList<>();
        final int[] t = new int[groups.size()];
        for (int d = 0; d <= dMax; d++) {
            final int dd = d;
            Arrays.fill(t, 0);
            budget.walk(t, dd, () -> {
                final List<Source> chosen = chosen(groups, t);
                final Alloc alloc = allocate(chosen, base, dd);
                if (alloc != null && minimal(groups, t, base, dd)) {
                    final Plan plan = buildPlan(groups, t, chosen, alloc, base, dd);
                    if (plan != null && seen.add(plan.signature())) {
                        feasible.add(plan);
                    }
                }
            });
        }
        if (PLAN_WALK_AUDIT) {
            auditWalk(groups, base, dMax, feasible);
        }
        final List<Plan> out = new ArrayList<>();
        for (Plan a : feasible) {
            boolean dominated = false;
            for (Plan b : feasible) {
                if (b != a && !EXISTENCE_ONLY.get() && b.dominates(a)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                out.add(a);
            }
        }
        return out;
    }

    /**
     * *** A MINIMAL PLAN TAKES NO MORE SOURCES THAN THE MANA IT NEEDS. *** Every source makes at least one mana, and a
     * plan of more sources than the units its payment needs has a source whose mana goes unused, so dropping it still
     * pays: not minimal. The units needed are the spell's pips, hybrid and generic left after the pool, less the cards
     * delved, plus the chosen sources' own activation costs. Counting a group's sources at (1 - its largest activation
     * cost) each, a count vector over the budget is never minimal and is not visited. Walking every count vector instead
     * grew as the product of (group size + 1) whatever the cost: a ramp board of nine source kinds passed the combination
     * cap for a {G}, the planner answered nothing, and Green Sun's Zenith announced an X no plan capped. The walk visits
     * the vectors within budget in the order the full walk did (group 0 fastest), so the plans and their order are those
     * the full walk found.
     */
    private static final class Budget {
        private final List<List<Source>> groups;
        private final int[] unit;
        /** minRest[g]: the least that groups 0..g-1 can add (their negative units, every source taken). */
        private final long[] minRest;
        private final int need;

        Budget(List<List<Source>> groups, Demand base) {
            this.groups = groups;
            final int n = groups.size();
            unit = new int[n];
            minRest = new long[n + 1];
            for (int g = 0; g < n; g++) {
                unit[g] = 1 - maxActivationCost(groups.get(g).get(0));
                minRest[g + 1] = minRest[g] + (long) Math.min(0, unit[g]) * groups.get(g).size();
            }
            int u = base.generic + base.hybrid.size();
            for (int v : base.pips) {
                u += v;
            }
            need = u;
        }

        /** Count vectors within budget at delve {@code d}, stopping once past {@code limit}. */
        long count(int d, long limit) {
            final long[] n = {0};
            walk(new int[groups.size()], groups.size() - 1, 0, need - d, () -> n[0]++, n, limit);
            return n[0];
        }

        void walk(int[] t, int d, Runnable leaf) {
            walk(t, groups.size() - 1, 0, need - d, leaf, null, Long.MAX_VALUE);
        }

        private void walk(int[] t, int g, long lhs, int cap, Runnable leaf, long[] n, long limit) {
            if (n != null && n[0] >= limit) {
                return;
            }
            if (g < 0) {
                if (lhs <= cap) {
                    leaf.run();
                }
                return;
            }
            final int size = groups.get(g).size();
            for (int k = 0; k <= size; k++) {
                final long here = lhs + (long) k * unit[g];
                if (here + minRest[g] > cap) {
                    if (unit[g] >= 0) {
                        break;                         // more of this group only adds
                    }
                    continue;
                }
                t[g] = k;
                walk(t, g - 1, here, cap, leaf, n, limit);
            }
            t[g] = 0;
        }
    }

    /** The most mana any mode of {@code s} costs to activate: generic, coloured and hybrid pips. */
    private static int maxActivationCost(Source s) {
        int m = 0;
        for (int c = 0; c < COLORS.length; c++) {
            if (s.colors[c]) {
                m = Math.max(m, s.cost[c]);
            }
        }
        for (Bundle b : s.bundles) {
            int c = b.costGeneric + b.costHybrid.size();
            for (int v : b.costPips) {
                c += v;
            }
            m = Math.max(m, c);
        }
        return m;
    }

    /** Above this many mode assignments of the whole board, {@link #greedyPlan} does not search it. */
    private static final long MAX_GREEDY_WIDTH = 200_000;

    /**
     * *** PAST THE COMBINATION CAP, ONE MINIMAL PLAN, NEVER NO ANSWER. *** Whether the board pays the cost is the exact
     * allocation of every source; a plan is then cut down from the whole board, source by source while the rest still
     * pays, dropping first what tapping forfeits most (side effects, creatures and other non-fungible sources), then
     * the most flexible (most colours), so plain lands pay; the fewest cards delved. The judge sees one plan where the
     * walk would have offered several; legality and the largest payable X keep an exact answer. Empty when the board
     * cannot pay. Only a board too wide to search even once is left unanswered ({@link #TOO_MANY_COMBOS}).
     */
    private static List<Plan> greedyPlan(List<List<Source>> groups, Demand base, int dMax) {
        double width = 1;
        for (List<Source> g : groups) {
            final Source s = g.get(0);
            int modes = s.bundles.size();
            for (boolean b : s.colors) {
                modes += b ? 1 : 0;
            }
            // multisets of g.size() modes out of `modes`
            double w = 1;
            for (int i = 1; i <= g.size(); i++) {
                w = w * (Math.max(1, modes) + i - 1) / i;
            }
            width *= w;
        }
        if (width > MAX_GREEDY_WIDTH) {
            TOO_MANY_COMBOS.incrementAndGet();
            Failures.fail("plans.boardTooWide", "a board too wide to plan even greedily: unanswered");
            return new ArrayList<>();
        }
        COMBOS_GREEDY.incrementAndGet();
        final Integer[] order = new Integer[groups.size()];
        for (int g = 0; g < order.length; g++) {
            order[g] = g;
        }
        Arrays.sort(order, java.util.Comparator
                .comparingInt((Integer g) -> forfeits(groups.get(g).get(0)) ? 0 : 1)
                .thenComparingInt(g -> -colourCount(groups.get(g).get(0))));
        final int[] t = new int[groups.size()];
        for (int d = 0; d <= dMax; d++) {
            for (int g = 0; g < t.length; g++) {
                t[g] = groups.get(g).size();
            }
            if (allocate(chosen(groups, t), base, d) == null) {
                continue;
            }
            for (int g : order) {
                while (t[g] > 0) {
                    t[g]--;
                    if (allocate(chosen(groups, t), base, d) == null) {
                        t[g]++;
                        break;
                    }
                }
            }
            final List<Source> chosen = chosen(groups, t);
            final Plan plan = buildPlan(groups, t, chosen, allocate(chosen, base, d), base, d);
            return plan == null ? new ArrayList<>() : new ArrayList<>(List.of(plan));
        }
        return new ArrayList<>();
    }

    private static boolean forfeits(Source s) {
        return s.nonFungible || s.sideEffect != null || s.convoke || s.tapOther != null;
    }

    private static int colourCount(Source s) {
        int n = s.bundles.size();
        for (boolean b : s.colors) {
            n += b ? 1 : 0;
        }
        return n;
    }

    /** -Daz.planwalkaudit (default off): every board the full walk can enumerate is walked both ways and compared. */
    static final boolean PLAN_WALK_AUDIT = AzFlags.on("planwalkaudit");
    static final java.util.concurrent.atomic.AtomicLong PLAN_WALK_AUDITED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PLAN_WALK_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    /** The full walk over every count vector (what {@link Budget} replaced), its plans compared in order. */
    private static void auditWalk(List<List<Source>> groups, Demand base, int dMax, List<Plan> bounded) {
        long product = (long) dMax + 1;
        for (List<Source> g : groups) {
            product *= g.size() + 1;
            if (product > MAX_COMBOS) {
                return;
            }
        }
        final Set<String> seen = new LinkedHashSet<>();
        final List<String> full = new ArrayList<>();
        final int[] t = new int[groups.size()];
        for (int d = 0; d <= dMax; d++) {
            Arrays.fill(t, 0);
            while (true) {
                final List<Source> chosen = chosen(groups, t);
                final Alloc alloc = allocate(chosen, base, d);
                if (alloc != null && minimal(groups, t, base, d)) {
                    final Plan plan = buildPlan(groups, t, chosen, alloc, base, d);
                    if (plan != null && seen.add(plan.signature())) {
                        full.add(plan.signature());
                    }
                }
                int i = 0;
                while (i < t.length && t[i] == groups.get(i).size()) {
                    t[i] = 0;
                    i++;
                }
                if (i == t.length) {
                    break;
                }
                t[i]++;
            }
        }
        final List<String> mine = new ArrayList<>();
        for (Plan p : bounded) {
            mine.add(p.signature());
        }
        PLAN_WALK_AUDITED.incrementAndGet();
        if (!full.equals(mine) && PLAN_WALK_MISMATCH.incrementAndGet() <= 5) {
            System.out.println("  [planwalk] MISMATCH full " + full + " | bounded " + mine);
        }
    }

    /** Boards past the combination cap that {@link #greedyPlan} planned. */
    static final java.util.concurrent.atomic.AtomicLong COMBOS_GREEDY = new java.util.concurrent.atomic.AtomicLong();

    private static List<Source> chosen(List<List<Source>> groups, int[] t) {
        final List<Source> out = new ArrayList<>();
        for (int g = 0; g < t.length; g++) {
            out.addAll(groups.get(g).subList(0, t[g]));
        }
        return out;
    }

    /** Nothing is spent for nothing: one source fewer, or one card less delved, no longer covers the cost. */
    private static boolean minimal(List<List<Source>> groups, int[] t, Demand base, int d) {
        for (int g = 0; g < t.length; g++) {
            if (t[g] > 0) {
                t[g]--;
                final boolean still = allocate(chosen(groups, t), base, d) != null;
                t[g]++;
                if (still) {
                    return false;
                }
            }
        }
        return d == 0 || allocate(chosen(groups, t), base, d - 1) == null;
    }

    /**
     * Allocate the chosen sources against the demand less {@code delve} generic, plus the chosen sources' own mana
     * costs, or null if they cannot cover it. Returns {colourPerSource, leftoverPerSource}. A source is activated once,
     * in one colour, so the allocation is a colour per source: EXACT, by search over those colours -- a greedy pass
     * (scarcest colour first) declared feasible sets infeasible (Plains, Temple of Malady and a tri-land paying {W}{B}{G}
     * when the tri-land took {W} first), and a plan missed is a payment that can neither be chosen nor recorded.
     * Identical sources are consecutive (groups), so their colours are taken in non-decreasing order: one assignment per
     * multiset. Of the feasible assignments, the least life paid; ties keep the first.
     */
    /** An allocation: the mode each chosen source is activated in, the mana of each colour it leaves floating, and
     *  which plain sources pay the costing activations (1). */
    private static final class Alloc {
        final int[] mode;
        final int[][] free;
        final int[] payer;

        Alloc(int[] mode, int[][] free, int[] payer) {
            this.mode = mode;
            this.free = free;
            this.payer = payer;
        }
    }

    private static Alloc allocate(List<Source> chosen, Demand demand, int delve) {
        final long azT = System.nanoTime();
        try {
            return allocate0(chosen, demand, delve);
        } finally {
            PROF_ALLOC.add(System.nanoTime() - azT);
        }
    }

    private static Alloc allocate0(List<Source> chosen, Demand demand, int delve) {
        final int k = chosen.size();
        int generic = demand.generic - delve;
        if (generic < 0) {
            return null;
        }
        final int[] color = new int[k];
        final int[] best = new int[k];
        final int[] bestLife = {Integer.MAX_VALUE};
        search(chosen, 0, color, new int[COLORS.length], 0, 0, demand.pips, demand.hybrid, generic, best, bestLife,
                demand.poolForCost(), demand.poolLeftTotal(), new int[COLORS.length], new ArrayList<>(0),
                new Reach(chosen));
        if (PLAN_WALK_AUDIT) {
            final int[] best2 = new int[k];
            final int[] bestLife2 = {Integer.MAX_VALUE};
            search(chosen, 0, new int[k], new int[COLORS.length], 0, 0, demand.pips, demand.hybrid, generic, best2,
                    bestLife2, demand.poolForCost(), demand.poolLeftTotal(), new int[COLORS.length], new ArrayList<>(0),
                    null);
            ALLOC_AUDITED.incrementAndGet();
            if (bestLife2[0] != bestLife[0] || (bestLife[0] != Integer.MAX_VALUE && !Arrays.equals(best, best2))) {
                if (ALLOC_MISMATCH.incrementAndGet() <= 5) {
                    System.out.println("  [allocprune] MISMATCH life " + bestLife[0] + " vs " + bestLife2[0] + " modes "
                            + Arrays.toString(best) + " vs " + Arrays.toString(best2));
                }
            }
        }
        if (bestLife[0] == Integer.MAX_VALUE) {
            return null;
        }
        // spend: each colour's pips (and the bundles' coloured costs) from the sources making it, then generic,
        // colourless first; what is left floats
        final int[][] free = new int[k][COLORS.length];
        final int[] cPips = new int[COLORS.length];
        final List<boolean[]> cHyb = new ArrayList<>(0);
        for (int i = 0; i < k; i++) {
            final Source s = chosen.get(i);
            for (int c = 0; c < COLORS.length; c++) {
                free[i][c] = out(s, best[i], c);
            }
            if (best[i] >= BUNDLE) {
                final Bundle bd = s.bundles.get(best[i] - BUNDLE);
                for (int c = 0; c < COLORS.length; c++) {
                    cPips[c] += bd.costPips[c];
                }
                cHyb.addAll(bd.costHybrid);
            }
        }
        final int[] pips = demand.pips.clone();
        for (int c = 0; c < COLORS.length; c++) {
            pips[c] += cPips[c];
        }
        final List<boolean[]> hyb = cHyb.isEmpty() ? demand.hybrid : concat(demand.hybrid, cHyb);
        if (!hyb.isEmpty()) {
            // the hybrid pips' colours, as the fit found them
            final int[] left = new int[COLORS.length];
            for (int i = 0; i < k; i++) {
                for (int c = 0; c < COLORS.length; c++) {
                    left[c] += free[i][c];
                }
            }
            for (int c = 0; c < COLORS.length; c++) {
                left[c] -= pips[c];
            }
            final int[] hc = new int[hyb.size()];
            fitHybrid(left, hyb, 0, hc);
            for (int c : hc) {
                pips[c]++;
            }
        }
        for (int i = 0; i < k; i++) {
            for (int c = 0; c < COLORS.length; c++) {
                final int take = Math.min(free[i][c], pips[c]);
                free[i][c] -= take;
                pips[c] -= take;
            }
        }
        int g = generic;
        int costs = 0;
        for (int i = 0; i < k; i++) {
            costs += genericCostOf(chosen.get(i), best[i]);  // what the activations themselves cost
        }
        // the pool pays what it can of the costs: leftover pool outright, re-routed generic pool leaving that generic
        // to the sources (Demand.poolForCost)
        final int fromPool = Math.min(costs, demand.poolForCost());
        g += costs - Math.min(fromPool, demand.poolLeftTotal());
        for (int pref : GENERIC_PREFERENCE) {
            for (int i = 0; i < k && g > 0; i++) {
                final int take = Math.min(free[i][pref], g);
                free[i][pref] -= take;
                g -= take;
            }
        }
        return new Alloc(best, free, payers(chosen, best, demand.pips, demand.hybrid, fromPool, cPips, cHyb));
    }

    /** Every colour this mode makes fits in {@code spare}. */
    private static boolean fitsSpare(Source s, int m, int[] spare) {
        for (int c = 0; c < COLORS.length; c++) {
            if (out(s, m, c) > spare[c]) {
                return false;
            }
        }
        return true;
    }

    private static int takePayer(Source s, int m, int[] spare) {
        int n = 0;
        for (int c = 0; c < COLORS.length; c++) {
            spare[c] -= out(s, m, c);
            n += out(s, m, c);
        }
        return n;
    }

    /** 1 for each plain source whose mana pays the costing activations, chosen within each colour's spare: the coloured
     *  costs' colours first, then generic. */
    private static int[] payers(List<Source> chosen, int[] best, int[] pips, List<boolean[]> hybrid, int fromPool,
                                int[] cPips, List<boolean[]> cHyb) {
        final int k = chosen.size();
        final int[] out = new int[k];
        int cost = 0;
        for (int i = 0; i < k; i++) {
            final Source s = chosen.get(i);
            if (!isTapPay(s, best[i]) && costly(s, best[i])) {
                cost += genericCostOf(s, best[i]);
            }
        }
        cost -= Math.min(cost, fromPool);          // what the pool pays needs no payer
        boolean coloured = !cHyb.isEmpty();
        for (int v : cPips) {
            coloured |= v > 0;
        }
        if (cost == 0 && !coloured) {
            return out;
        }
        final int[] spare = spareByColour(chosen, best, pips, hybrid);
        if (coloured) {
            final int[] need = cPips.clone();
            for (int c = 0; c < COLORS.length; c++) {
                for (int i = 0; i < k && need[c] > 0; i++) {
                    final Source s = chosen.get(i);
                    final int m = best[i];
                    if (out[i] == 0 && paysCosts(s, m) && out(s, m, c) > 0 && fitsSpare(s, m, spare)) {
                        out[i] = 1;
                        for (int d = 0; d < COLORS.length; d++) {
                            need[d] -= Math.min(need[d], out(s, m, d));
                        }
                        takePayer(s, m, spare);
                    }
                }
            }
            for (boolean[] h : cHyb) {
                for (int i = 0; i < k; i++) {
                    final Source s = chosen.get(i);
                    final int m = best[i];
                    boolean makes = false;
                    for (int c = 0; c < COLORS.length; c++) {
                        makes |= h[c] && out(s, m, c) > 0;
                    }
                    if (out[i] == 0 && makes && paysCosts(s, m) && fitsSpare(s, m, spare)) {
                        out[i] = 1;
                        takePayer(s, m, spare);
                        break;
                    }
                }
            }
        }
        for (int pref : GENERIC_PREFERENCE) {
            for (int i = 0; i < k && cost > 0; i++) {
                final Source s = chosen.get(i);
                final int m = best[i];
                if (out[i] == 0 && out(s, m, pref) > 0 && paysCosts(s, m) && fitsSpare(s, m, spare)) {
                    out[i] = 1;
                    cost -= takePayer(s, m, spare);
                }
            }
        }
        return out;
    }

    /**
     * *** AN ACTIVATION'S OWN MANA COST IS PAID BEFORE ITS MANA EXISTS. *** Nykthos's {2} cannot come from Nykthos's
     * devotion mana, nor from mana a pip needs: it is paid from the pool when Nykthos is activated, and Forge's pool
     * payment spends generic in its own colour order (white first), so a Plains floated for {W} paid the {2} and the
     * cast failed with only green left. The costs therefore come from the plain (no-cost, non-convoke) sources' mana
     * that the pips can spare, given what the costing activations make: per colour, plain - max(0, pips - costly).
     * Counting the costing source's output toward its own cost declared such plans feasible.
     */
    private static int spare(List<Source> chosen, int[] color, int[] pips, List<boolean[]> hybrid) {
        int sp = 0;
        for (int v : spareByColour(chosen, color, pips, hybrid)) {
            sp += v;
        }
        return sp;
    }

    /**
     * {@link #spare} per colour. A convoking creature pays a pip, never an activation cost. *** THE SPELL'S HYBRID PIPS
     * CLAIM MANA BEFORE ANY ACTIVATION COST DOES. *** Tasigur's {2}{G/U}{G/U} planned with Jungle Hollow, Sylvan Caryatid,
     * Temple of Malady and Nykthos for black: the {2} of Nykthos was counted against the green sources the hybrid pips
     * needed, and the activation failed with one green for two pips. Each hybrid pip takes a costing source's leftover
     * output first (that mana can never pay a cost), then the plain spare of a colour it names.
     */
    private static int[] spareByColour(List<Source> chosen, int[] color, int[] pips, List<boolean[]> hybrid) {
        final int[] plain = new int[COLORS.length];
        final int[] costly = new int[COLORS.length];
        for (int i = 0; i < chosen.size(); i++) {
            final Source s = chosen.get(i);
            final int m = color[i];
            final int[] into = paysCosts(s, m) ? plain : costly;
            for (int c = 0; c < COLORS.length; c++) {
                into[c] += out(s, m, c);
            }
        }
        final int[] sp = new int[COLORS.length];
        final int[] costlyLeft = new int[COLORS.length];
        for (int c = 0; c < COLORS.length; c++) {
            sp[c] = Math.max(0, plain[c] - Math.max(0, pips[c] - costly[c]));
            costlyLeft[c] = Math.max(0, costly[c] - pips[c]);
        }
        for (boolean[] h : hybrid) {
            int best = -1;
            for (int c = 0; c < COLORS.length && best < 0; c++) {
                if (h[c] && costlyLeft[c] > 0) {
                    best = c;
                }
            }
            if (best >= 0) {
                costlyLeft[best]--;
                continue;
            }
            for (int c = 0; c < COLORS.length; c++) {
                if (h[c] && sp[c] > 0 && (best < 0 || sp[c] > sp[best])) {
                    best = c;
                }
            }
            if (best >= 0) {
                sp[best]--;
            }
        }
        return sp;
    }

    /**
     * The activations' coloured costs ({@code cPips}, {@code cHyb}) and then {@code genericNeed} come out of the plain
     * sources' spare mana, as {@link #spare} does for generic costs alone: a filter land's {W/U} is paid by a Plains'
     * {W} floated before the filter land is activated, never by the filter land's own mana. The pool pays only generic.
     */
    private static boolean spareCovers(List<Source> chosen, int[] color, int[] pips, List<boolean[]> hybrid,
                                       int[] cPips, List<boolean[]> cHyb, int genericNeed) {
        final int[] sp = spareByColour(chosen, color, pips, hybrid);
        for (int c = 0; c < COLORS.length; c++) {
            if (sp[c] < cPips[c]) {
                return false;
            }
            sp[c] -= cPips[c];
        }
        if (!cHyb.isEmpty() && !fitHybrid(sp, cHyb, 0, new int[cHyb.size()])) {
            return false;
        }
        int tot = -cHyb.size();
        for (int v : sp) {
            tot += v;
        }
        return tot >= genericNeed;
    }

    private static List<boolean[]> concat(List<boolean[]> a, List<boolean[]> b) {
        final List<boolean[]> out = new ArrayList<>(a.size() + b.size());
        out.addAll(a);
        out.addAll(b);
        return out;
    }

    /** Each hybrid pip from its index on gets a colour it names that {@code left} still has; false if none fits. */
    private static boolean fitHybrid(int[] left, List<boolean[]> hyb, int i, int[] chosen) {
        if (i == hyb.size()) {
            return true;
        }
        for (int c = 0; c < COLORS.length; c++) {
            if (hyb.get(i)[c] && left[c] > 0) {
                left[c]--;
                chosen[i] = c;
                final boolean ok = fitHybrid(left, hyb, i + 1, chosen);
                left[c]++;
                if (ok) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * The modes of the chosen sources, least life first: {@code cPips} and {@code cHyb} accumulate the bundles' coloured
     * activation costs, which are spent like the spell's pips and must come from the plain sources' spare mana
     * ({@link #spareCovers}).
     */
    /**
     * *** WHAT THE SOURCES FROM i ON CAN STILL MAKE, AT MOST. *** Proving that a set of sources cannot pay walked every
     * colour assignment of every flexible source (Caryatids, tri-lands, mana creatures), and the walk's minimality checks
     * ask exactly that, one source fewer, for every plan: a ramp board spent most of a game there. Per colour, the most
     * each remaining source makes of it in any mode; and the most it makes in total. A branch whose supply, with all of
     * that added, still misses a colour's pips or the total the leaf requires is infeasible and is not walked: the leaf
     * test is unchanged, so the search finds the same assignment (-Daz.planwalkaudit compares).
     */
    private static final class Reach {
        final int[][] col;
        final int[] tot;

        Reach(List<Source> chosen) {
            final int k = chosen.size();
            col = new int[k + 1][COLORS.length];
            tot = new int[k + 1];
            for (int i = k - 1; i >= 0; i--) {
                final Source s = chosen.get(i);
                int mt = 0;
                final int[] mc = new int[COLORS.length];
                for (int m = 0; m < COLORS.length + s.bundles.size(); m++) {
                    final int mode = m < COLORS.length ? m : BUNDLE + (m - COLORS.length);
                    if (m < COLORS.length && !s.colors[m]) {
                        continue;
                    }
                    int t = 0;
                    for (int c = 0; c < COLORS.length; c++) {
                        final int o = out(s, mode, c);
                        mc[c] = Math.max(mc[c], o);
                        t += o;
                    }
                    mt = Math.max(mt, t);
                }
                for (int c = 0; c < COLORS.length; c++) {
                    col[i][c] = col[i + 1][c] + mc[c];
                }
                tot[i] = tot[i + 1] + mt;
            }
        }
    }

    static final java.util.concurrent.atomic.AtomicLong ALLOC_AUDITED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong ALLOC_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    private static void search(List<Source> chosen, int i, int[] color, int[] supply, int life, int extra, int[] pips,
                               List<boolean[]> hybrid, int generic, int[] best, int[] bestLife, int poolForCost,
                               int poolLeft, int[] cPips, List<boolean[]> cHyb, Reach reach) {
        if (life >= bestLife[0]) {
            return;
        }
        if (reach != null && i < chosen.size()) {
            int have = 0;
            int need = generic + hybrid.size() + cHyb.size() + extra - Math.min(extra, Math.min(poolForCost, poolLeft));
            for (int c = 0; c < COLORS.length; c++) {
                if (supply[c] + reach.col[i][c] < pips[c] + cPips[c]) {
                    return;
                }
                have += supply[c];
                need += pips[c] + cPips[c];
            }
            if (have + reach.tot[i] < need) {
                return;
            }
        }
        if (i == chosen.size()) {
            PROF_SEARCH_LEAVES.incrementAndGet();
            int slack = 0;
            boolean coloured = !cHyb.isEmpty();
            final int[] left = new int[COLORS.length];
            for (int c = 0; c < COLORS.length; c++) {
                coloured |= cPips[c] > 0;
                if (supply[c] < pips[c] + cPips[c]) {
                    return;
                }
                left[c] = supply[c] - pips[c] - cPips[c];
                slack += left[c];
            }
            final List<boolean[]> hyb = cHyb.isEmpty() ? hybrid : concat(hybrid, cHyb);
            if (!hyb.isEmpty() && !fitHybrid(left, hyb, 0, new int[hyb.size()])) {
                return;
            }
            final int fromPool = Math.min(extra, poolForCost);
            if (coloured) {
                if (!spareCovers(chosen, color, pips, hybrid, cPips, cHyb, extra - fromPool)) {
                    return;
                }
            } else if (extra > fromPool && spare(chosen, color, pips, hybrid) < extra - fromPool) {
                return;
            }
            if (slack - hyb.size() >= generic + extra - Math.min(fromPool, poolLeft)) {
                System.arraycopy(color, 0, best, 0, color.length);
                bestLife[0] = life;
            }
            return;
        }
        final Source s = chosen.get(i);
        final boolean sameAsPrev = i > 0 && chosen.get(i - 1).key().equals(s.key());
        for (int c = 0; c < COLORS.length; c++) {
            if (!s.colors[c] || (sameAsPrev && c < color[i - 1])) {
                continue;
            }
            color[i] = c;
            supply[c] += s.amt[c];
            search(chosen, i + 1, color, supply, life + (s.life[c] == NONE ? 0 : s.life[c]), extra + s.cost[c], pips,
                    hybrid, generic, best, bestLife, poolForCost, poolLeft, cPips, cHyb, reach);
            supply[c] -= s.amt[c];
        }
        for (int b = 0; b < s.bundles.size(); b++) {
            final int m = BUNDLE + b;
            if (sameAsPrev && m < color[i - 1]) {
                continue;
            }
            final Bundle bd = s.bundles.get(b);
            color[i] = m;
            for (int c = 0; c < COLORS.length; c++) {
                supply[c] += bd.yield[c];
                cPips[c] += bd.costPips[c];
            }
            cHyb.addAll(bd.costHybrid);
            search(chosen, i + 1, color, supply, life + bd.life, extra + bd.costGeneric, pips, hybrid, generic, best,
                    bestLife, poolForCost, poolLeft, cPips, cHyb, reach);
            for (int h = 0; h < bd.costHybrid.size(); h++) {
                cHyb.remove(cHyb.size() - 1);
            }
            for (int c = 0; c < COLORS.length; c++) {
                supply[c] -= bd.yield[c];
                cPips[c] -= bd.costPips[c];
            }
        }
    }

    /** The colour to activate a source in for generic: most mana, then least life, then convoke's generic. */
    private static int bestColor(Source s) {
        int best = -1;
        for (int c = COLORS.length - 1; c >= 0; c--) {
            if (!s.colors[c]) {
                continue;
            }
            if (best < 0 || s.amt[c] > s.amt[best] || (s.amt[c] == s.amt[best] && s.life[c] < s.life[best])) {
                best = c;
            }
        }
        return best;
    }

    private static Plan buildPlan(List<List<Source>> groups, int[] t, List<Source> chosen, Alloc alloc,
                                  Demand demand, int delve) {
        final Plan plan = new Plan();
        final Residual r = plan.res;
        System.arraycopy(demand.poolLeft, 0, r.pool, 0, r.pool.length);
        System.arraycopy(demand.poolToPips, 0, plan.poolKept, 0, plan.poolKept.length);
        r.delve = delve;
        for (int i = 0; i < chosen.size(); i++) {
            final Source s = chosen.get(i);
            final int c = alloc.mode[i];
            plan.tapped.add(s);
            plan.colors.add(c);
            plan.payer.add(alloc.payer[i] == 1);
            if (!isTapPay(s, c)) {
                for (int col = 0; col < COLORS.length; col++) {
                    r.pool[col] += alloc.free[i][col];   // surplus floats in the colours activated
                }
            }
            r.life += lifeOf(s, c);
            if (s.nonFungible) {
                r.sideEffects.add(s.card.getName());
            }
            if (s.sideEffect != null) {
                r.sideEffects.add(s.sideEffect);
            }
            if (c >= BUNDLE && s.bundles.get(c - BUNDLE).side != null) {
                r.sideEffects.add(s.bundles.get(c - BUNDLE).side);
            }
        }
        for (int g = 0; g < t.length; g++) {
            final List<Source> grp = groups.get(g);
            for (int j = t[g]; j < grp.size(); j++) {
                if (!grp.get(j).convoke) {
                    r.left.add(grp.get(j));        // a creature that did not convoke makes no mana later
                }
            }
        }
        // *** THE ABILITY'S OWN {T} TAPS ITS HOST TOO. *** Abzan Falconer's outlast taps Falconer; with Springleaf Drum
        // the only white source, the Drum's "tap an untapped creature" took Falconer as well, and the payment found
        // Falconer tapped by its own cost. The host is used before any tap-another source chooses.
        final Set<Card> used = new java.util.HashSet<>(cardsOf(plan.tapped));
        if (demand.costTapsHost != null) {
            used.add(demand.costTapsHost);
        }
        if (!assignTapOther(plan, 0, used)) {
            TAP_OTHER_SHORT.incrementAndGet();
            return null;
        }
        if (!plan.tapOther.isEmpty()) {
            r.left.removeIf(x -> plan.tapOther.containsValue(x.card));
            r.invalidate();
        }
        return plan;
    }

    private static List<Card> cardsOf(List<Source> sources) {
        final List<Card> out = new ArrayList<>(sources.size());
        for (Source x : sources) {
            out.add(x.card);
        }
        return out;
    }

    /**
     * *** A SOURCE THAT ALSO TAPS ANOTHER PERMANENT NEEDS ONE THE PLAN DOES NOT TAP. *** Springleaf Drum taps itself and
     * a creature: a plan that tapped the only creature (an Ensoul Artifact'd Darksteel Citadel) for its own mana and
     * counted on the Drum too was declared feasible, and the Drum's payment failed mid-plan. Each such source in the
     * plan, from the {@code k}-th on, gets a distinct untapped permanent of its cost's type that no source of the plan
     * is; false when none is left, and the plan is dropped. Execution stages exactly that permanent.
     */
    private static boolean assignTapOther(Plan plan, int k, Set<Card> used) {
        for (int i = k; i < plan.tapped.size(); i++) {
            final Source s = plan.tapped.get(i);
            if (s.tapOther == null || isTapPay(s, plan.colors.get(i))) {
                continue;
            }
            final Player p = s.card.getController();
            for (Card f : CardLists.getValidCards(p.getCardsIn(ZoneType.Battlefield), s.tapOther.getType().split(";"),
                    p, s.card, s.tapOtherSa)) {
                if (f.isTapped() || !used.add(f)) {
                    continue;
                }
                plan.tapOther.put(i, f);
                if (assignTapOther(plan, i + 1, used)) {
                    return true;
                }
                plan.tapOther.remove(i);
                used.remove(f);
            }
            return false;
        }
        return true;
    }

    /** Plans dropped because a source's tap-another cost had no permanent left to tap. */
    static final java.util.concurrent.atomic.AtomicLong TAP_OTHER_SHORT = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** FLOATING MANA THE SPELL'S PIPS TAKE IS NOT THERE WHILE AN ACTIVATION PAYS ITS OWN COST. *** The planner gives
     * floating mana to the pips first and lets only the rest pay activation costs (Demand.poolForCost); Forge's pool
     * payment does not know that. Frontier Siege's {G}{G} floated for Whisperwood Elemental's pips, Plains and Mountain
     * floated to pay Nykthos's {2}, and Forge paid the {2} with the {G}{G}: the cast failed with no green left. Removes
     * up to {@code kept[c]} plain floating mana of each colour (the kind {@link #poolCounts} counts) and returns it, for
     * {@link #restorePool} once the activation is paid.
     */
    static List<Mana> setAsidePool(Player player, int[] kept) {
        final List<Mana> out = new ArrayList<>();
        final ManaPool pool = player.getManaPool();
        final int[] left = kept.clone();
        for (Mana m : toList(pool)) {
            if (m == null || m.isRestricted() || m.isSnow() || m.triggersWhenSpent()) {
                continue;
            }
            for (int c = 0; c < COLOR_BYTES.length; c++) {
                if (m.getColor() == COLOR_BYTES[c] && left[c] > 0 && pool.removeManaNoEvent(m)) {
                    left[c]--;
                    out.add(m);
                    break;
                }
            }
        }
        return out;
    }

    /**
     * *** FLOATING MANA A LATER ACTIVATION NEEDS IS NOT THERE FOR THIS ONE'S COST EITHER. *** Boon Satyr's bestow plan:
     * Battlefield Forge, Shivan Reef and Plains floated R, C and W, then Nykthos's {2} was paid from the pool, and
     * Forge spent the R and the C, so Satyr Hedonist's {R} activation after it found no red. What activation {@code i}
     * of {@code toActivate} sets aside: the plan's pip reserve ({@code poolKept}) plus the coloured pips of every later
     * activation's own cost, each colour never more than the pool holds beyond the reserve and this activation's own
     * coloured pips, so this cost can still be paid.
     */
    static int[] keptForActivation(Player player, int[] poolKept, List<SpellAbility> toActivate, int i) {
        final int[] kept = poolKept.clone();
        final int[] later = new int[COLORS.length];
        for (int j = i + 1; j < toActivate.size(); j++) {
            addCostPips(toActivate.get(j), later);
        }
        final int[] own = new int[COLORS.length];
        addCostPips(toActivate.get(i), own);
        final int[] pool = poolCounts(player);
        for (int c = 0; c < kept.length; c++) {
            kept[c] += Math.min(later[c], Math.max(0, pool[c] - poolKept[c] - own[c]));
        }
        return kept;
    }

    /** The coloured pips of {@code ma}'s own mana cost (an activation's {R}), counted per colour into {@code into}. */
    private static void addCostPips(SpellAbility ma, int[] into) {
        if (ma == null || ma.getPayCosts() == null || ma.getPayCosts().getCostMana() == null) {
            return;
        }
        for (ManaCostShard sh : ma.getPayCosts().getCostMana().getMana()) {
            for (int c = 0; c < COLOR_BYTES.length; c++) {
                if (sh.isMonoColor() && sh.isColor(COLOR_BYTES[c]) && !sh.isPhyrexian() && !sh.isOr2Generic()) {
                    into[c]++;
                }
            }
        }
    }

    private static List<Mana> toList(ManaPool pool) {
        final List<Mana> out = new ArrayList<>();
        for (Mana m : pool) {
            out.add(m);
        }
        return out;
    }

    static void restorePool(Player player, List<Mana> aside) {
        for (Mana m : aside) {
            player.getManaPool().addManaNoEvent(m);
        }
    }

    /**
     * The cast itself adds costs to {@code sa} (GameActionUtil.addExtraKeywordCost: multikicker, replicate, squad,
     * offspring, casualty, conspire, harmonize, a permanent letting creature spells pay any amount of mana): a plan made
     * before the cast pays the wrong cost, so a copy plans such a cast when it pays (RolloutController.COPY_PLAN_AT_PAY).
     * Every other cast is planned before it, as convoke needs: Forge picks a copy's convoking creatures before payment.
     */
    static boolean castAddsCosts(SpellAbility sa, Player player) {
        final Card host = sa == null ? null : sa.getHostCard();
        if (host == null || !sa.isSpell()) {
            return false;
        }
        if (sa.isHarmonize()) {
            return true;
        }
        for (forge.game.keyword.KeywordInterface ki : host.getKeywords()) {
            final String o = ki.getOriginal();
            if (o.startsWith("Multikicker") || o.startsWith("Replicate") || o.startsWith("Squad")
                    || o.startsWith("Offspring") || o.startsWith("Casualty") || o.equals("Conspire")) {
                return true;
            }
        }
        if (host.isCreature() && player != null) {
            for (Card c : player.getCardsIn(ZoneType.Battlefield)) {
                for (forge.game.keyword.KeywordInterface ki : c.getKeywords()) {
                    if (ki.getOriginal().startsWith("As an additional cost to cast creature spells, you may pay any amount of mana")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** The part of a mana ability that taps one other permanent besides the source (Springleaf Drum), or null. */
    static CostTapType tapOtherPart(SpellAbility ma) {
        if (ma == null || ma.getPayCosts() == null) {
            return null;
        }
        for (CostPart part : ma.getPayCosts().getCostParts()) {
            if (part instanceof CostTapType ct && !part.payCostFromSource()) {
                return ct;
            }
        }
        return null;
    }

    /** A plan reduced to what executing it needs. */
    static final class Commitment {
        /** Mana sources to activate, in activation order (those costing mana last), with their modes: a colour, or a
         *  bundle ({@link #BUNDLE} and up). */
        final int[] cardIds;
        final int[] colors;
        final String[] names;
        /** Per activation: a bundle's ability position among the card's mana abilities (-1 for a colour mode), its
         *  express choice (or null), and the colour mask to stage for a colour the activation asks for. */
        final int[] abilities;
        final String[] express;
        final byte[] stage;
        /** Per activation: the card whose ability is activated when it is not the source's (an outlet sacrificing
         *  the source), or -1. */
        final int[] hosts;
        /** Per activation: the permanent its cost taps besides the source (Springleaf Drum's creature), or -1. */
        final int[] tapOther;
        /** Per colour: floating mana the spell's pips take, set aside while an activation pays its own mana cost. */
        final int[] poolKept;
        /** Creatures that convoke and artifacts that improvise, and the colour each pays (COLORLESS = one generic). */
        final int[] convokeIds;
        final int[] convokeColors;
        /** Graveyard cards delved. */
        final int delve;
        /** What the payment LEAVES -- the plan's identity (two plans sharing it were canonicalised into one). */
        final String signature;
        /** The same without the life paid: matches a payment that leaves the same board at a different life cost. */
        final String residualSignature;
        /** Mana still producible per colour afterwards, for the net. */
        final int[] residual;
        /** Forgone side effects, life paid and cards delved: what the payment costs beyond mana. */
        final int sideEffectCount;
        /** What the payment leaves, exactly: for matching another payment to this plan. */
        final Residual res;
        /** The sources the payment SACRIFICES (Black Lotus): gone from play after it, not merely tapped. */
        final List<Card> sacrificed = new ArrayList<>();
        /** A plan for several activations of one ability ({@link #judgePlansRepeat}): each activation's own plan, in
         *  order ({@link #splitRepeat}), set once by the judge that ranked it; null for a plan of one cast. */
        List<Commitment> perActivation;
        /** Per colour: phyrexian pips paid with 2 life each, and {2/X} pips paid as two generic (the rest as their
         *  colour): what ExternalController.payManaCost rewrites the cost with. */
        final int[] phyLife;
        final int[] twoGeneric;

        private Commitment(Plan p) {
            final List<Integer> mana = new ArrayList<>();
            final List<Integer> conv = new ArrayList<>();
            for (int i = 0; i < p.tapped.size(); i++) {
                (isTapPay(p.tapped.get(i), p.colors.get(i)) ? conv : mana).add(i);
            }
            // *** ORDER: THE PAYERS, THEN THE ACTIVATIONS THAT COST MANA, THEN THE REST. *** A costing activation pays
            // from the pool, so when it is activated the pool must hold the payers' spare mana and nothing a pip needs:
            // the rest floats only after it. (Stable sort: plan order within each rank.)
            mana.sort(java.util.Comparator.comparingInt(a -> rank(p, a)));
            cardIds = new int[mana.size()];
            colors = new int[mana.size()];
            abilities = new int[mana.size()];
            express = new String[mana.size()];
            stage = new byte[mana.size()];
            hosts = new int[mana.size()];
            tapOther = new int[mana.size()];
            poolKept = p.poolKept.clone();
            names = new String[mana.size() + conv.size() + (p.res.delve > 0 ? 1 : 0)];
            for (int j = 0; j < mana.size(); j++) {
                final Source s = p.tapped.get(mana.get(j));
                cardIds[j] = s.card.getId();
                colors[j] = p.colors.get(mana.get(j));
                names[j] = s.card.getName();
                hosts[j] = -1;
                final Card tf = p.tapOther.get(mana.get(j));
                tapOther[j] = tf == null ? -1 : tf.getId();
                if (colors[j] >= BUNDLE) {
                    final Bundle bd = s.bundles.get(colors[j] - BUNDLE);
                    abilities[j] = bd.ability;
                    express[j] = bd.express;
                    if (bd.host != null) {
                        hosts[j] = bd.host.getId();
                    }
                    byte mask = 0;
                    for (int c = 0; c < COLORLESS; c++) {
                        if (bd.yield[c] > 0) {
                            mask |= forge.card.MagicColor.WUBRG[c];
                        }
                    }
                    stage[j] = bd.stageOverride != 0 ? bd.stageOverride : mask;
                } else {
                    abilities[j] = -1;
                    stage[j] = colorMask(colors[j]);
                }
            }
            convokeIds = new int[conv.size()];
            convokeColors = new int[conv.size()];
            for (int j = 0; j < conv.size(); j++) {
                final Source s = p.tapped.get(conv.get(j));
                final int m = p.colors.get(conv.get(j));
                int col = m;
                if (m >= BUNDLE) {
                    for (int c = 0; c < COLORS.length; c++) {
                        if (s.bundles.get(m - BUNDLE).yield[c] > 0) {
                            col = c;
                        }
                    }
                }
                convokeIds[j] = s.card.getId();
                convokeColors[j] = col;
                names[mana.size() + j] = (s.card.isCreature() ? "convoke " : "improvise ") + s.card.getName();
            }
            if (p.res.delve > 0) {
                names[names.length - 1] = "delve " + p.res.delve;
            }
            for (int i = 0; i < p.tapped.size(); i++) {
                final Source s = p.tapped.get(i);
                final int m = p.colors.get(i);
                if (sacrificesItself(s) || (m >= BUNDLE && s.bundles.get(m - BUNDLE).side != null
                        && s.bundles.get(m - BUNDLE).side.startsWith("sacrifice " + s.card.getName()))) {
                    sacrificed.add(s.card);
                }
            }
            delve = p.res.delve;
            phyLife = p.phyLife.clone();
            twoGeneric = p.twoGeneric.clone();
            res = p.res;
            signature = p.res.signature();
            residualSignature = p.res.noLife();
            residual = p.res.capability().clone();
            sideEffectCount = p.res.sideEffects.size() + p.res.life + p.res.delve;
        }

        private static int rank(Plan p, int i) {
            if (i < p.payer.size() && p.payer.get(i)) {
                return 0;
            }
            if (!costly(p.tapped.get(i), p.colors.get(i))) {
                return 3;
            }
            // *** A SACRIFICE GOES AFTER THE ACTIVATIONS THAT READ THE BOARD. *** Boon Satyr's plan sacrificed Satyr
            // Hedonist for {R}{R}{R} before Nykthos, whose green devotion the plan counted with Hedonist's pip: Nykthos
            // then added no green and the cast failed. Among the activations that cost mana, one that sacrifices a
            // permanent runs after the others, so what they count is still on the battlefield.
            return sacrificesItself(p.tapped.get(i)) ? 2 : 1;
        }

        /** Whether executing this plan needs any action at all (it may be entirely the pool). */
        boolean acts() {
            return cardIds.length > 0 || convokeIds.length > 0 || delve > 0 || choices();
        }

        /** The plan pays a phyrexian or {2/X} pip its own way. */
        boolean choices() {
            for (int c = 0; c < COLORS.length; c++) {
                if (phyLife[c] != 0 || twoGeneric[c] != 0) {
                    return true;
                }
            }
            return false;
        }

        /**
         * {@code cost} with this plan's choices made: each phyrexian pip becomes its colour, or is removed (its 2 life
         * paid by the caller, {@link #lifeToPay}); each {2/X} pip becomes its colour or two generic. Null when the cost
         * has none of them.
         */
        ManaCost assign(ManaCost cost) {
            boolean any = false;
            for (ManaCostShard sh : cost) {
                any |= sh.isPhyrexian() || sh.isOr2Generic();
            }
            if (!any) {
                return null;
            }
            final forge.game.mana.ManaCostBeingPaid b = new forge.game.mana.ManaCostBeingPaid(cost);
            final int[] life = phyLife.clone();
            final int[] two = twoGeneric.clone();
            for (ManaCostShard sh : cost) {
                if (!sh.isPhyrexian() && !sh.isOr2Generic()) {
                    continue;
                }
                int c = -1;
                for (int i = 0; i < COLORLESS; i++) {
                    if ((sh.getColorMask() & COLOR_BYTES[i]) != 0) {
                        c = i;
                    }
                }
                if (c < 0) {
                    continue;
                }
                b.decreaseShard(sh, 1);
                if (sh.isPhyrexian()) {
                    if (life[c] > 0) {
                        life[c]--;
                    } else {
                        b.increaseShard(SHARDS[c], 1);
                    }
                } else if (two[c] > 0) {
                    two[c]--;
                    b.increaseGenericMana(2);
                } else {
                    b.increaseShard(SHARDS[c], 1);
                }
            }
            return b.toManaCost();
        }

        int lifeToPay() {
            int n = 0;
            for (int v : phyLife) {
                n += 2 * v;
            }
            return n;
        }
    }

    /** The color symbol a commitment slot is activated for, or null if out of range. */
    static String colorName(int colorIndex) {
        return colorIndex < 0 || colorIndex >= COLORS.length ? null : COLORS[colorIndex];
    }

    /** The colour mask a commitment slot is activated for (MagicColor), 0 for colorless or out of range. */
    static byte colorMask(int colorIndex) {
        return colorIndex < 0 || colorIndex >= COLORLESS ? 0 : forge.card.MagicColor.WUBRG[colorIndex];
    }

    /**
     * One commitment per non-dominated plan -- or null when there is nothing to decide (a single plan, including
     * floating mana covering the cost) or the spell or board is outside what we plan. Deterministic: groups come in
     * battlefield order and combinations in counting order.
     */
    /**
     * Every non-dominated plan for paying {@code sa} now (one plan included: it may convoke or delve), for the judge to
     * choose among; null when the spell or board is outside what we plan, or past {@code max}.
     */
    static List<Commitment> judgePlans(List<Source> payable, SpellAbility sa, Player player, int max) {
        return judgePlans(payable, sa, player, max, null);
    }

    /** {@link #judgePlans}, convoke and improvise tapping only cards of {@code tapFree} (null: any untapped one). */
    static List<Commitment> judgePlans(List<Source> payable, SpellAbility sa, Player player, int max,
                                       Set<Integer> tapFree) {
        final Requirement req = requirementDue(sa, player);
        if (req == null) {
            return null;
        }
        final List<Source> all = withTapPay(player, payable, sa, tapFree);
        final int delveMax = delves(sa) ? player.getCardsIn(ZoneType.Graveyard).size() : 0;
        final List<Plan> plans = withoutSacAlone(plans(all, req, poolCounts(player), delveMax));
        final int np = plans.size();
        PLAN_COUNTS.incrementAndGet(np < 10 ? np : np < 16 ? 10 : np < 32 ? 11 : np < 64 ? 12 : np < 128 ? 13
                : np < 256 ? 14 : 15);
        if (np == 0 || np > max) {
            if (np > max) {
                TOO_MANY_PLANS.incrementAndGet();
                Failures.fail("plans.pastCap", "more non-dominated plans than the judge ranks: Forge's AI pays");
            }
            return null;
        }
        final List<Commitment> out = new ArrayList<>();
        for (Plan p : plans) {
            out.add(new Commitment(p));
        }
        return out;
    }

    /**
     * Every non-dominated plan for paying a GIVEN mana cost {@code due} as an effect payment -- an unless-cost's "pay
     * {1}" -- for the judge to choose among; null when outside what we plan or past {@code max}.
     *
     * *** THE COST IS THE ONE ASKED, NOT {@code sa}'s OWN. *** {@code sa} is the ability making the demand (often the
     * opponent's: Mogis's trigger, a "counter unless its controller pays" spell), so its cast-only means -- convoke,
     * tap-to-pay, delve -- never apply, and its own life cost is not ours to pay. {@code lifeKept}: the life the rest of
     * this payment takes (the unless-cost's own life parts), which the mana may not spend.
     */
    static List<Commitment> judgePlansFor(List<Source> payable, ManaCost due, SpellAbility sa, Player player,
                                          int lifeKept, int max) {
        if (due == null || player == null || due.countX() > 0) {
            return null;
        }
        final Requirement req = new Requirement(due);
        final int cap = lifeCapOf(player, sa);
        req.lifeCap = cap >= Integer.MAX_VALUE / 4 ? cap : Math.max(0, cap + ownLifeCost(sa) - lifeKept);
        if (req.unsupported || req.total() != due.getCMC() || req.total() == 0) {
            return null;
        }
        final List<Plan> plans = withoutSacAlone(plans(payable, req, poolCounts(player), 0));
        final int np = plans.size();
        PLAN_COUNTS.incrementAndGet(np < 10 ? np : np < 16 ? 10 : np < 32 ? 11 : np < 64 ? 12 : np < 128 ? 13
                : np < 256 ? 14 : 15);
        if (np == 0 || np > max) {
            if (np > max) {
                TOO_MANY_PLANS.incrementAndGet();
                Failures.fail("plans.pastCap", "more non-dominated plans than the judge ranks: Forge's AI pays");
            }
            return null;
        }
        final List<Commitment> out = new ArrayList<>();
        for (Plan p : plans) {
            out.add(new Commitment(p));
        }
        return out;
    }

    /**
     * What the payment Forge's AI would make leaves: {@code payment}, the mana abilities of its dry run, plus the
     * creatures it convoked and how many cards it delved. Null when it uses a source we do not plan with.
     */
    static Residual paymentResidual(List<Source> payable, SpellAbility sa, Player player, List<SpellAbility> payment,
                                    java.util.Collection<Card> convoked, int delved) {
        final Requirement req = requirementDue(sa, player);
        if (req == null || payment == null) {
            return null;
        }
        final Demand demand = demand(req, poolCounts(player));
        final Residual r = new Residual();
        System.arraycopy(demand.poolLeft, 0, r.pool, 0, r.pool.length);
        r.delve = delved;
        final Set<Card> tapped = new java.util.HashSet<>();
        for (SpellAbility ma : payment) {
            final Card host = ma.getHostCard();
            Source src = null;
            for (Source x : payable) {
                if (x.card == host) {
                    src = x;
                    break;
                }
            }
            if (src == null || !tapped.add(host)) {
                return null;
            }
            final Source one = new Source(host, src.nonFungible);
            if (addAbility(one, ma, player, true)) {
                int life = NONE;
                for (int c = 0; c < COLORS.length; c++) {
                    if (one.colors[c]) {
                        life = Math.min(life, one.life[c]);
                    }
                }
                for (Bundle b : one.bundles) {
                    life = Math.min(life, b.life);
                }
                r.life += life == NONE ? 0 : life;
            }
            if (src.nonFungible) {
                r.sideEffects.add(host.getName());
            }
            if (src.sideEffect != null) {
                r.sideEffects.add(src.sideEffect);
            }
        }
        if (convoked != null) {
            for (Card c : convoked) {
                r.sideEffects.add(c.getName());
            }
        }
        for (Source x : payable) {
            if (!tapped.contains(x.card)) {
                r.left.add(x);
            }
        }
        return r;
    }
}
