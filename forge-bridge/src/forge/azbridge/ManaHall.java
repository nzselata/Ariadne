package forge.azbridge;

/**
 * Payability as COUNTS kept by the mana table's per-source changes, not a plan search. Each source the
 * model expresses is a unit able to make some set of colours (W U B R G C); the pool's floating mana and the life a payment
 * may spend on Phyrexian pips are more units. Per player, for every subset S of the six colours, the table keeps
 *
 *   N(S) = how many units can make at least one colour in S
 *
 * updated by +-1 on the subsets a source's colours touch whenever its entry changes (tapped, untapped, arrived, left,
 * gained or lost an ability). A cost is payable exactly when, for every S (with the life units as a seventh "colour"),
 *
 *   (its pips that must be paid from inside S) <= N(S) + (pool mana of colours in S) + (life units, when S has life)
 *
 * -- Hall's condition for assigning units to pips: a pip of colour c needs {c}, a hybrid pip either of its two, a generic pip
 * any colour, a Phyrexian pip its colour or life. So a question is 128 comparisons and no source is read.
 *
 * <p>NOT EXPRESSED YET (the planner answers, and the readout counts them): a source that costs life, takes input mana
 * (Signets, filter lands), makes more than one mana or a bundle, has a side effect, is not fungible, taps another
 * permanent, or feeds an outlet; a cost with X, {2/c} or an unsupported shard, or one paid with convoke, improvise or delve.
 * -Daz.manahallaudit compares every answer it gives with the planner's.
 */
public final class ManaHall {
    static final boolean AUDIT = AzFlags.on("manahallaudit");
    static final java.util.concurrent.atomic.LongAdder ASKED = new java.util.concurrent.atomic.LongAdder(),
            ANSWERED = new java.util.concurrent.atomic.LongAdder(), AGREE = new java.util.concurrent.atomic.LongAdder(),
            DISAGREE = new java.util.concurrent.atomic.LongAdder();
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> WHY_NOT = new java.util.concurrent.ConcurrentHashMap<>();

    private ManaHall() {
    }

    /** The source's colour set as a 6-bit mask when the model expresses it as one unit, else -1. */
    static int unitMask(ManaPlans.Source s) {
        // not fungible (tapping it forfeits an attack or its other ability) changes which plan is preferred, not whether
        // one exists: it is a unit like any other here
        if (s == null || s.amount != 1 || !s.bundles.isEmpty() || s.sideEffect != null || s.convoke
                || s.tapOther != null) {
            return -1;
        }
        int m = 0;
        for (int c = 0; c < 6; c++) {
            if (s.cost[c] != 0 || s.life[c] != Integer.MAX_VALUE && s.life[c] != 0) {
                return -1;
            }
            if (s.colors[c]) {
                m |= 1 << c;
            }
        }
        return m == 0 ? -1 : m;
    }

    /** Adds ({@code sign} +1) or removes (-1) a source's unit in the counts; a source the model cannot express is counted. */
    static void apply(int[] n, int[] complex, ManaPlans.Source s, int sign) {
        if (s == null) {
            return;
        }
        final int u = unitMask(s);
        if (u < 0) {
            complex[0] += sign;
            if (sign > 0) {
                SOURCES_NOT.computeIfAbsent(reason(s) + ": " + (s.card == null ? "?" : s.card.getName()),
                        k -> new java.util.concurrent.atomic.LongAdder()).increment();
            }
            return;
        }
        for (int mask = 1; mask < 64; mask++) {
            if ((mask & u) != 0) {
                n[mask] += sign;
            }
        }
    }

    /** Diagnostic: the sources the model does not express, by why and by card (each time an entry takes one). */
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> SOURCES_NOT = new java.util.concurrent.ConcurrentHashMap<>();

    private static String reason(ManaPlans.Source s) {
        if (s.amount != 1) {
            return "makes " + s.amount + " mana";
        }
        if (!s.bundles.isEmpty()) {
            return "bundles";
        }
        if (s.sideEffect != null) {
            return "side effect";
        }
        if (s.nonFungible) {
            return "not fungible";
        }
        if (s.convoke) {
            return "convoke";
        }
        if (s.tapOther != null) {
            return "taps another";
        }
        for (int c = 0; c < 6; c++) {
            if (s.cost[c] != 0) {
                return "takes input mana";
            }
            if (s.life[c] != Integer.MAX_VALUE && s.life[c] != 0) {
                return "costs life";
            }
        }
        return "makes no colour";
    }

    private static void whyNot(String k) {
        WHY_NOT.computeIfAbsent(k, x -> new java.util.concurrent.atomic.LongAdder()).increment();
    }

    /**
     * Whether the requirement is payable from the counts, or null when the model does not express it (the planner answers).
     * {@code complex}: how many of the player's sources the model cannot express; {@code outlets}: whether an outlet feeds.
     */
    static Boolean answer(int[] n, int complex, boolean outlets, int[] pool, ManaPlans.Requirement r, boolean tapPays,
                          boolean delves) {
        return answer(n, complex, outlets, pool, r, tapPays, delves, 0);
    }

    /** {@code without}: the colour mask of a unit to leave out -- an ability that taps its own host cannot use its mana. */
    static Boolean answer(int[] n, int complex, boolean outlets, int[] pool, ManaPlans.Requirement r, boolean tapPays,
                          boolean delves, int without) {
        ASKED.increment();
        if (complex > 0) {
            whyNot("a source the model does not express");
            return null;
        }
        if (outlets) {
            whyNot("a sacrifice outlet");
            return null;
        }
        if (tapPays || delves) {
            whyNot("convoke, improvise or delve");
            return null;
        }
        if (r == null || r.unsupported || r.xShards > 0 || !r.twoOr.isEmpty()) {
            whyNot("X, {2/c} or an unsupported shard");
            return null;
        }
        final int lifeUnits = r.phyrexian.isEmpty() ? 0 : Math.max(0, Math.min(r.lifeCap, 1 << 20)) / 2;
        for (int mask = 1; mask < 128; mask++) {
            final int s6 = mask & 63;
            final boolean life = (mask & 64) != 0;
            int demand = 0;
            for (int c = 0; c < 6; c++) {
                if ((s6 & (1 << c)) != 0) {
                    demand += r.pips[c];
                }
            }
            for (final boolean[] h : r.hybrid) {
                boolean inside = true;
                for (int c = 0; c < 6 && inside; c++) {
                    inside = !h[c] || (s6 & (1 << c)) != 0;
                }
                if (inside) {
                    demand++;
                }
            }
            if (s6 == 63) {
                demand += r.generic;
            }
            if (life) {
                for (final int c : r.phyrexian) {
                    if ((s6 & (1 << c)) != 0) {
                        demand++;
                    }
                }
            }
            if (demand == 0) {
                continue;
            }
            int supply = s6 == 0 ? 0 : n[s6] - ((without & s6) != 0 ? 1 : 0);
            for (int c = 0; c < 6; c++) {
                if ((s6 & (1 << c)) != 0) {
                    supply += pool[c];
                }
            }
            if (life) {
                supply += lifeUnits;
            }
            if (demand > supply) {
                ANSWERED.increment();
                return Boolean.FALSE;
            }
        }
        ANSWERED.increment();
        return Boolean.TRUE;
    }

    /** Units able to make a colour of {@code s6}, plus the floating mana of its colours. */
    private static int supply(int[] n, int[] pool, int s6) {
        int sup = n[s6];
        for (int c = 0; c < 6; c++) {
            if ((s6 & (1 << c)) != 0) {
                sup += pool[c];
            }
        }
        return sup;
    }

    /** Whether the counts can answer for {@code r}: every source expressed, no outlet, a plain cost (no life units). */
    private static boolean expressed(int complex, boolean outlets, ManaPlans.Requirement r) {
        return complex == 0 && !outlets && r != null && !r.unsupported && r.xShards == 0 && r.twoOr.isEmpty()
                && r.phyrexian.isEmpty();
    }

    /**
     * *** THE MOST X, IN CLOSED FORM. *** {@code base}'s cost plus {@code xShards} pips per X, each payable in the
     * colours of {@code xMask} (generic X: all six). An X pip must be paid from inside S exactly when {@code xMask} is
     * inside S, so Hall's condition bounds X by the slack of those subsets: the most X is the least
     * (supply(S) - demand_base(S)) / xShards over them -- 63 comparisons, no source read. ManaPlans.NO_X_PLAN when the
     * base cost alone is not payable; null when the counts do not express the board (the planner answers).
     */
    static Integer maxX(int[] n, int complex, boolean outlets, int[] pool, ManaPlans.Requirement base, int xMask,
                        int xShards) {
        if (!expressed(complex, outlets, base) || xShards <= 0 || xMask == 0) {
            return null;
        }
        int best = Integer.MAX_VALUE;
        for (int s6 = 1; s6 < 64; s6++) {
            final int slack = supply(n, pool, s6) - demand(base, s6);
            if (slack < 0) {
                return ManaPlans.NO_X_PLAN;
            }
            if ((xMask & ~s6) == 0) {
                best = Math.min(best, slack / xShards);
            }
        }
        return best == Integer.MAX_VALUE ? null : best;
    }

    /**
     * The most k (up to {@code cap}) for which {@code k} copies of {@code one} are payable together: every demand scales
     * by k, so k is the least supply(S) / demand_one(S) over the subsets it loads. Null when the counts do not express it.
     */
    static Integer maxRepeats(int[] n, int complex, boolean outlets, int[] pool, ManaPlans.Requirement one, int cap) {
        if (!expressed(complex, outlets, one)) {
            return null;
        }
        int best = cap;
        for (int s6 = 1; s6 < 64; s6++) {
            final int d = demand(one, s6);
            if (d > 0) {
                best = Math.min(best, supply(n, pool, s6) / d);
            }
        }
        return Math.max(0, best);
    }

    /** N(S) and how many sources the model does not express, counted from a list of sources (a next turn's). */
    static int[][] countsOf(java.util.List<ManaPlans.Source> sources) {
        final int[] n = new int[64];
        final int[] complex = new int[1];
        for (ManaPlans.Source s : sources) {
            final int u = unitMask(s);
            if (u < 0) {
                complex[0]++;
                continue;
            }
            for (int mask = 1; mask < 64; mask++) {
                if ((mask & u) != 0) {
                    n[mask]++;
                }
            }
        }
        return new int[][]{n, complex};
    }

    static final java.util.concurrent.atomic.LongAdder CLOSED_X = new java.util.concurrent.atomic.LongAdder(),
            CLOSED_REPEATS = new java.util.concurrent.atomic.LongAdder(), CLOSED_SETS = new java.util.concurrent.atomic.LongAdder(),
            CLOSED_DISAGREE = new java.util.concurrent.atomic.LongAdder();

    /** -Daz.manahallaudit: a closed-form answer beside the planner's. */
    static void auditInt(Integer hall, int planner, Object what) {
        if (hall == null) {
            return;
        }
        if (hall == planner) {
            AGREE.increment();
        } else {
            CLOSED_DISAGREE.increment();
            DISAGREE.increment();
            if (DISAGREE.sum() <= 20) {
                System.out.println("[manahallaudit] counts say " + hall + ", the planner " + planner + " for " + what);
            }
        }
    }

    /** The pips of {@code r} that must be paid from inside the colour subset {@code s6} (no life units). */
    static int demand(ManaPlans.Requirement r, int s6) {
        int demand = 0;
        for (int c = 0; c < 6; c++) {
            if ((s6 & (1 << c)) != 0) {
                demand += r.pips[c];
            }
        }
        for (final boolean[] hy : r.hybrid) {
            boolean inside = true;
            for (int c = 0; c < 6 && inside; c++) {
                inside = !hy[c] || (s6 & (1 << c)) != 0;
            }
            if (inside) {
                demand++;
            }
        }
        if (s6 == 63) {
            demand += r.generic;
        }
        return demand;
    }

    static void audit(Boolean hall, Boolean planner, Object what) {
        if (hall == null || planner == null) {
            return;
        }
        if (hall.equals(planner)) {
            AGREE.increment();
        } else {
            DISAGREE.increment();
            if (DISAGREE.sum() <= 20) {
                System.out.println("[manahallaudit] counts say " + hall + ", the planner " + planner + " for " + what);
            }
        }
    }

    static String report() {
        final StringBuilder sb = new StringBuilder();
        WHY_NOT.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum()))
                .forEach(e -> sb.append(sb.length() == 0 ? "" : ", ").append(e.getKey()).append('=').append(e.getValue().sum()));
        return String.format("MANA COUNTS: %,d payability questions, %,d answered from the counts, the rest by "
                        + "the planner (%s)%s", ASKED.sum(), ANSWERED.sum(), sb,
                AUDIT ? String.format("; audit: %,d agreed with the planner, %,d DISAGREED (MUST be 0)", AGREE.sum(),
                        DISAGREE.sum()) : "") + " | sources not expressed (entry changes): " + SOURCES_NOT.entrySet().stream()
                .sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(16)
                .map(e -> e.getKey() + "=" + e.getValue().sum()).collect(java.util.stream.Collectors.joining(", "));
    }
}
