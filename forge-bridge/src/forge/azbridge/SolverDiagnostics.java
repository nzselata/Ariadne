package forge.azbridge;

import forge.game.card.Card;
import forge.game.combat.CombatUtil;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The combat solver's diagnostics: the switches that turn each measurement on, the files they append to (header
 * first, flushed per row, so a killed run keeps what it wrote), the tallies they keep and their readouts. A
 * diagnostic observes beside the search and never steers it: the solver calls in here at its hooks with what it
 * already holds, and nothing here is read back by a search.
 */
final class SolverDiagnostics {

    private SolverDiagnostics() {
    }

    /**
     * -Daz.trace=solverdecl logs the first N declarations (turn, options, states, the chosen play and its value), which
     * is how "did the new rule PRUNE a play, or just reach more distinct ones" gets answered on one game.
     */
    static final AtomicLong DECL_LOG = new AtomicLong(AzFlags.on("solverdecl") ? 50L : 0L);

    /** set -> {declarations, with a trick in hand, with a trick castable now, with an eligible attacker} */
    static final java.util.concurrent.ConcurrentHashMap<String, long[]> TRICKS = new java.util.concurrent.ConcurrentHashMap<>();


    private static boolean isTrick(forge.game.spellability.SpellAbility sa) {
        final forge.game.ability.ApiType api = sa.getApi();
        if (api == forge.game.ability.ApiType.Pump || api == forge.game.ability.ApiType.PumpAll) {
            final String na = sa.getParam("NumAtt");
            final String nd = sa.getParam("NumDef");
            final boolean neg = (na != null && na.trim().startsWith("-")) || (nd != null && nd.trim().startsWith("-"));
            return !neg && (na != null || nd != null || sa.hasParam("KW"));
        }
        return api == forge.game.ability.ApiType.PutCounter && "P1P1".equals(sa.getParam("CounterType"));
    }

    static String trickReadout() {
        if (TRICKS.isEmpty()) {
            return "";
        }
        final StringBuilder sb = new StringBuilder("TRICK CENSUS (attack declarations): set: declarations, trick in hand, castable now, castable + an attacker\n");
        TRICKS.entrySet().stream().sorted(java.util.Map.Entry.comparingByKey()).forEach(e -> {
            final long[] a = e.getValue();
            sb.append(String.format("  %-5s %,7d  in hand %5.1f%%  castable %5.1f%%  castable+attacker %5.1f%%%n", e.getKey(), a[0],
                    100.0 * a[1] / Math.max(1, a[0]), 100.0 * a[2] / Math.max(1, a[0]), 100.0 * a[3] / Math.max(1, a[0])));
        });
        return sb.toString();
    }

    /**
     * -Daz.trace=untapprobe (DIAGNOSTIC): at each attack this solver declares, the outcome its pick is valued on (the
     * defender's best response, when the overlay holds it) is valued by the judge three ways for every attacker of ours
     * that ends it tapped: as it is, with that attacker untapped, and untapped with vigilance. A creature untapped
     * after combat can block the swing back, so a judge that values the board right never scores it lower.
     */
    static final String UNTAP_PROBE = AzFlags.tracePath("untapprobe");
    private static java.io.PrintWriter untapLog;

    static synchronized void untapLine(String line) {
        if (untapLog == null) {
            try {
                final java.nio.file.Path f = java.nio.file.Paths.get(UNTAP_PROBE);
                final boolean fresh = !java.nio.file.Files.exists(f);
                untapLog = new java.io.PrintWriter(java.nio.file.Files.newBufferedWriter(f,
                        java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND));
                if (fresh) {
                    untapLog.println("game\tturn\tmy_life\topp_life\topp_life_after\tattacker\tpower\ttoughness"
                            + "\tn_attackers\topp_creatures\tv_tapped\tv_untapped\tv_untapped_vigilant");
                }
            } catch (java.io.IOException e) {
                throw new RuntimeException("cannot write the untap probe " + UNTAP_PROBE, e);
            }
        }
        untapLog.println(line);
        untapLog.flush();
    }

    /**
     * -Daz.trace=solverdecllog (DIAGNOSTIC): one line per declaration, flushed as written -- the board's size, both
     * race clocks on it (-1 = never), the solver's time, and what it declared -- so stalled boards can be counted and
     * what the solver does on them read. Runs inside the declaration's own generator, so the games are unchanged.
     */
    static final String DECL_FILE = AzFlags.tracePath("solverdecllog");
    private static java.io.PrintWriter declLog;

    static synchronized void declLine(String line) {
        if (declLog == null) {
            try {
                final java.nio.file.Path f = java.nio.file.Paths.get(DECL_FILE);
                final boolean fresh = !java.nio.file.Files.exists(f);
                declLog = new java.io.PrintWriter(java.nio.file.Files.newBufferedWriter(f,
                        java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND));
                if (fresh) {
                    declLog.println("thread	game	player	board	turn	decl	my_creatures	opp_creatures	my_life	opp_life"
                            + "	clock_on_us	clock_on_them	ms	declared");
                }
            } catch (java.io.IOException e) {
                throw new RuntimeException("cannot write the declaration log " + DECL_FILE, e);
            }
        }
        declLog.println(line);
        declLog.flush();
    }

    /**
     * -Daz.trace=solverstats=<tsv> (DIAGNOSTIC, off by default): one row per attack option of every attack declaration and one
     * per block declaration -- how big the search was (options, plans generated, whether the plan cap cut it, plans
     * kept by the cheap prune and by dominance), the values, and for each attack option whether FREE-EAT DOMINANCE
     * would have skipped it: an attacker some defender blocker kills and survives, where the best response to the
     * option without that attacker leaves such a blocker unused. Every 25th declaration also lists its responses.
     * Appended and flushed per row, so a killed run keeps what it wrote.
     */
    static final String STATS_PATH = AzFlags.tracePath("solverstats");
    private static java.io.PrintWriter statsOut;
    static final AtomicLong STATS_DECL = new AtomicLong();

    static synchronized void statsRow(String row) {
        try {
            if (statsOut == null) {
                final java.io.File f = new java.io.File(STATS_PATH);
                final boolean fresh = !f.exists() || f.length() == 0;
                statsOut = new java.io.PrintWriter(new java.io.FileWriter(f, true));
                if (fresh) {
                    statsOut.println("kind\tdecl\tturn\tlife_me\tlife_opp\tn_eligible\tn_classes\tn_options\tn_legal"
                            + "\topt\tattackers\tn_plans\tcap\tcap_hit\tn_kept\tn_valued\tvalue\tis_pick"
                            + "\tfree_eaten\tdominated\tresponses");
                }
            }
            statsOut.println(row);
            statsOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot append to " + STATS_PATH, e);
        }
    }

    /**
     * -Daz.trace=solverdiag=<tsv> (DIAGNOSTIC, off by default): where the solver's caps bind and where a slow declaration's
     * time goes. Row kinds: ACAP -- the attack-option cap cut the combinations of our attacking classes; PCAP -- a
     * block-plan search stopped at its plan cap (the plans it emitted, by what each attacker meets: unblocked, eaten,
     * traded, walled, double-blocked, thrown, and how many distinct outcomes they reach); SLOW -- a declaration over
     * DIAG_SLOW_NS, with its time by stage. Read-only: it changes no choice. Flushed per row.
     */
    static final String DIAG = AzFlags.tracePath("solverdiag");
    static final long DIAG_SLOW_NS = 1000L * 1_000_000L;
    private static java.io.PrintWriter diagOut;

    static synchronized void diagRow(String row) {
        try {
            if (diagOut == null) {
                diagOut = new java.io.PrintWriter(new java.io.FileWriter(DIAG, true));
                diagOut.println("kind\tgame\tturn\tside\tfields");
            }
            diagOut.println(row);
            diagOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot append to " + DIAG, e);
        }
    }

    /**
     * -Daz.trace=solverdeclog=<tsv> (DIAGNOSTIC, off by default): every attack declaration, one row per option -- its
     * attackers, the value the search judged it at, whether it was the pick -- with every response it was judged
     * against: the plan, its value, and where that value came from (overlay; engine roll; settled by the attack probe;
     * ruled out as impossible; gated but left to the overlay because the roll cap ran out). Written after the pick from
     * what the search already holds: it triggers no roll and changes no choice. Two runs diffed on it show why a pick
     * changed without ablating anything. Flushed per row.
     */
    static final String DECLOG = AzFlags.tracePath("solverdeclog");
    private static java.io.PrintWriter declogOut;

    static synchronized void declogRow(String row) {
        DecisionRecord.Notes.add("[attack] " + row);
        if (DECLOG.isEmpty()) {
            return;                                    // kept with a recorded decision only
        }
        try {
            if (declogOut == null) {
                declogOut = new java.io.PrintWriter(new java.io.FileWriter(DECLOG, true));
                declogOut.println("game\tseat\tturn\tlife_me\tlife_opp\toption\tattackers\tvalue\tis_pick\tn_resp\tresponses");
            }
            declogOut.println(row);
            declogOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot append to " + DECLOG, e);
        }
    }

    /**
     * -Daz.banddupcount (measurement only): of the finished plans, how many repeat an earlier plan's multiset of bands
     * at the structural-class level within one enumeration -- the duplicates a band-level check would skip before the
     * outcome is built, against the outcome-level duplicates found later (DEDUPED).
     */
    static final boolean BAND_DUP_COUNT = AzFlags.on("banddupcount");

    /**
     * -Daz.trace=jtcount=<table> (MEASUREMENT, plays nothing differently): for every ranked response list, the share of
     * responses the judge table ({@link JudgeTable}) puts more than delta behind the table's best for the chooser, and
     * on a judge-valued sample of the list (all of it when small; else the table's best, the heuristic's best and a
     * seeded random rest) whether the judge's best response would have been cut and the judge value lost. Today's
     * heuristic cut (the first {@code k} by {@link #heuristicForMe}) is scored on the same sample as the baseline.
     * Values are in atanh(judge), the scale the table adds in.
     */
    static final double[] JT_DELTAS = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5};
    static final int JT_SAMPLE = 256;
    /** [chooser: 0 opponent defends, 1 we block] */
    static final long[] JT_LISTS = new long[2];
    static final long[] JT_DISTINCT = new long[2];
    static final long[] JT_VALUED = new long[2];
    static final long[][] JT_PRUNED = new long[2][JT_DELTAS.length];
    static final long[][] JT_BEST_CUT = new long[2][JT_DELTAS.length];
    static final double[][] JT_LOSS = new double[2][JT_DELTAS.length];
    static final long[] JT_HEUR_BEST_CUT = new long[2];
    static final double[] JT_HEUR_LOSS = new double[2];
    static final long[] JT_HEUR_KEPT = new long[2];
    static final AtomicLong JT_TRACED = new AtomicLong();

    static String judgeTableReadout() {
        if (!JudgeTable.ON) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(" [judge-table cut COUNT (").append(JudgeTable.describe()).append(")");
        synchronized (JT_LISTS) {
            for (int ch = 0; ch < 2; ch++) {
                final long l = Math.max(1, JT_LISTS[ch]);
                sb.append(String.format("; %s: %,d lists, %,d distinct, %,d judged; heuristic cut keeps %,d, judge best"
                                + " cut in %,d lists, mean loss %.4f; table cut by delta (pruned%% / best cut / mean loss):",
                        ch == 0 ? "opponent defending" : "us blocking", JT_LISTS[ch], JT_DISTINCT[ch], JT_VALUED[ch],
                        JT_HEUR_KEPT[ch], JT_HEUR_BEST_CUT[ch], JT_HEUR_LOSS[ch] / l));
                for (int d = 0; d < JT_DELTAS.length; d++) {
                    sb.append(String.format(" %.1f: %.1f%% / %,d / %.4f", JT_DELTAS[d],
                            100.0 * JT_PRUNED[ch][d] / Math.max(1, JT_DISTINCT[ch]), JT_BEST_CUT[ch][d],
                            JT_LOSS[ch][d] / l));
                }
            }
        }
        return sb.append("]").toString();
    }

    /**
     * -Daz.deathprobe=1: DOES THE VALUE NET SAY A CREATURE DYING IS GOOD FOR ITS OWN CONTROLLER? At each attack
     * declaration, every creature on the battlefield is removed alone (its auras with it, nothing else changed) and
     * the board valued as the solver values a post-combat state. A measurement of the net, not of any decision:
     * the change is tallied from the CONTROLLER's side, where a positive number says the net prefers that creature
     * dead.
     */
    static final boolean DEATH_PROBE = AzFlags.on("deathprobe");
    /** The four ways each removal is valued: which value net, and where the removed creature goes. */
    static final String[] PROBE_ARMS = {"solver net, to graveyard", "solver net, exiled unseen",
            "POLICY net, to graveyard", "POLICY net, exiled unseen"};
    static final java.util.concurrent.ConcurrentHashMap<String, double[]> DEATH_BY = new java.util.concurrent.ConcurrentHashMap<>();
    static final double[] DEATH_TOT = new double[PROBE_ARMS.length * 5];   // per arm: n, positive, sum, n own, pos own
    static final java.util.concurrent.ConcurrentHashMap<String, double[]> DEATH_BY_POWER = new java.util.concurrent.ConcurrentHashMap<>();

    static String deathProbeReadout() {
        if (!DEATH_PROBE || DEATH_TOT[0] == 0) {
            return "";
        }
        // -Daz.trace=deathprobeout=<tsv>: the whole per-card table, rewritten at every readout so a stopped run keeps it.
        final String out = AzFlags.tracePath("deathprobeout");
        if (!out.isEmpty()) {
            final StringBuilder t = new StringBuilder("card\tn");
            for (String arm : new String[]{"solver_grave", "solver_exile", "policy_grave", "policy_exile"}) {
                t.append("\t").append(arm).append("_good\t").append(arm).append("_mean");
            }
            t.append(System.lineSeparator());
            DEATH_BY.forEach((k, a) -> {
                synchronized (a) {
                    t.append(k).append('\t').append((long) a[0]);
                    for (int arm = 0; arm < PROBE_ARMS.length; arm++) {
                        t.append('\t').append(a[1 + 2 * arm] / a[0]).append('\t').append(a[2 + 2 * arm] / a[0]);
                    }
                    t.append(System.lineSeparator());
                }
            });
            try {
                final java.nio.file.Path pth = java.nio.file.Paths.get(out);
                final java.nio.file.Path tmp = pth.resolveSibling(pth.getFileName() + ".tmp");
                java.nio.file.Files.writeString(tmp, t.toString(), java.nio.charset.StandardCharsets.UTF_8);
                java.nio.file.Files.move(tmp, pth, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            } catch (java.io.IOException e) {
                Failures.fail("CombatSolver.deathProbeReadout", e);
                System.out.println("[deathprobe] could not write " + out + ": " + e);
            }
        }
        final StringBuilder sb = new StringBuilder("DEATH PROBE (each creature removed alone; change in value FOR ITS"
                + " CONTROLLER; positive = the net prefers it gone):" + System.lineSeparator());
        synchronized (DEATH_TOT) {
            for (int arm = 0; arm < PROBE_ARMS.length; arm++) {
                final int o = 5 * arm;
                sb.append(String.format("    %-28s %,.0f positions, %.1f%% better gone for the owner (own %.1f%%, opp %.1f%%),"
                                + " mean change %+.4f%n", PROBE_ARMS[arm], DEATH_TOT[o], 100 * DEATH_TOT[o + 1] / DEATH_TOT[o],
                        100 * DEATH_TOT[o + 4] / Math.max(1, DEATH_TOT[o + 3]),
                        100 * (DEATH_TOT[o + 1] - DEATH_TOT[o + 4]) / Math.max(1, DEATH_TOT[o] - DEATH_TOT[o + 3]),
                        DEATH_TOT[o + 2] / DEATH_TOT[o]));
            }
        }
        sb.append("    by power (share better gone / mean change, per arm):").append(System.lineSeparator());
        DEATH_BY_POWER.entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(e -> {
            final double[] a = e.getValue();
            sb.append(String.format("      %-10s %,7.0f", e.getKey(), a[0]));
            for (int arm = 0; arm < PROBE_ARMS.length; arm++) {
                sb.append(String.format("   %5.1f%% %+.4f", 100 * a[1 + 2 * arm] / a[0], a[2 + 2 * arm] / a[0]));
            }
            sb.append(System.lineSeparator());
        });
        sb.append("    the 30 creatures the SOLVER net most prefers gone (n >= 20), mean change per arm:").append(System.lineSeparator());
        DEATH_BY.entrySet().stream().filter(e -> e.getValue()[0] >= 20)
                .sorted((x, y) -> Double.compare(y.getValue()[2] / y.getValue()[0], x.getValue()[2] / x.getValue()[0]))
                .limit(30).forEach(e -> {
                    final double[] a = e.getValue();
                    sb.append(String.format("      %5.0f", a[0]));
                    for (int arm = 0; arm < PROBE_ARMS.length; arm++) {
                        sb.append(String.format("  %+.4f", a[2 + 2 * arm] / a[0]));
                    }
                    sb.append("  ").append(e.getKey()).append(System.lineSeparator());
                });
        return sb.toString();
    }

    private static void tally(double[] a, boolean pos, double d) {
        synchronized (a) {
            a[0]++;
            a[1] += pos ? 1 : 0;
            a[2] += d;
        }
    }

    /** -Daz.trace=solverlog: print the first N block declarations' candidates with their values. */
    static final AtomicLong LOG_LEFT = new AtomicLong(AzFlags.on("solverlog") ? 50L : 0L);
}
