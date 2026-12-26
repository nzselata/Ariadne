package forge.azbridge;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicLongArray;

/**
 * The combat solver's counters and their readout: what the searches did, how often each rule changed a pick, where the
 * time went. Counting only: nothing here is read back by a search, and the readout's lines are parsed by tools and
 * compared across runs, so their text is part of the contract. CombatRollout counts into the same fields.
 */
final class SolverStats {

    private SolverStats() {
    }

    static final AtomicLong GATE_MULTIBLOCK = new AtomicLong();
    static final AtomicLong MULTIBLOCK_PLANS = new AtomicLong();
    static final AtomicLong WALKER_CHIPS = new AtomicLong();
    static final AtomicLong REQUIRED_ATTACK_OPTIONS = new AtomicLong();
    static final AtomicLong WALKER_DECLS = new AtomicLong();
    static final AtomicLong WALKER_OPTIONS = new AtomicLong();
    static final AtomicLong WALKER_PICKS = new AtomicLong();
    static final AtomicLong WALKER_KILLS = new AtomicLong();
    static final AtomicLong GATE_WALKER = new AtomicLong();
    /** Attack picks replaced by a free planeswalker kill (the combat solver's free walker kill). */
    static final AtomicLong WALKER_KILL_CHANGED = new AtomicLong();
    /** Free planeswalker kills the trickless board offered that a world of the attack read did not. */
    static final AtomicLong WALKER_KILL_NOT_FREE = new AtomicLong();
    static final AtomicLong TRICK_GAMES = new AtomicLong();
    /** Trick-game pairs valued through a first-strike node (CombatSolver.fsNode). */
    static final AtomicLong FS_NODES = new AtomicLong();
    /** First-strike nodes dropped because a step could not be modelled. */
    static final AtomicLong FS_UNMODELLED = new AtomicLong();
    /** Outcomes rebuilt as two damage steps because a lord died in the first (CombatSolver.needsEngine). */
    static final AtomicLong FS_LORD_STEPS = new AtomicLong();
    /** Multi-block divisions (CombatSolver.divisionChoices): outcomes given alternatives, the alternatives, outcomes whose
     *  choice moved off the default, outcomes left at the default because the engine resolves them or past the cap, and
     *  alternatives left out because the engine would resolve them. */
    static final AtomicLong DIV_OUTCOMES = new AtomicLong(), DIV_ALTS = new AtomicLong(), DIV_CHANGED = new AtomicLong(),
            DIV_GATED = new AtomicLong(), DIV_CAPPED = new AtomicLong(), DIV_ALT_GATED = new AtomicLong();

    /** Trick-game leaves the gate's carries were laid on whole, and those where a gate stopped them partway. */
    static final AtomicLong LEAF_CARRIED = new AtomicLong();
    static final AtomicLong LEAF_CARRY_STOPPED = new AtomicLong();
    /** Step leaves that could not be modelled, by cause and card (CombatSolver.stepDamage). */
    static final java.util.concurrent.ConcurrentHashMap<String, Long> FS_FAIL = new java.util.concurrent.ConcurrentHashMap<>();

    static String topFsFail() {
        final List<Map.Entry<String, Long>> es = new ArrayList<>(FS_FAIL.entrySet());
        es.sort((x, y) -> Long.compare(y.getValue(), x.getValue()));
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(15, es.size()); i++) {
            sb.append(i == 0 ? "" : "; ").append(es.get(i).getValue()).append(' ').append(es.get(i).getKey());
        }
        return sb.toString();
    }
    /** Live trick searches in the first-strike damage step, and those handed to the policy. */
    static final AtomicLong FS_LIVE = new AtomicLong();
    static final AtomicLong FS_LIVE_HANDOFF = new AtomicLong();
    /** Attack outcomes judged throws because an unblocked attacker of ours died to their board. */
    static final AtomicLong TRICK_LEAVES = new AtomicLong();
    static final AtomicLong TRICK_OURS = new AtomicLong();
    static final AtomicLong TRICK_THEIRS = new AtomicLong();
    static final AtomicLong TRICK_NS = new AtomicLong();
    static final AtomicLong TRICK_PLAYED = new AtomicLong();
    /** After blocks: a planned action no candidate carried out (the policy decided; should stay small, it is where
     *  the plan is not forced), and decisions passed with the opponent's action on the stack, to re-plan after it. */
    static final AtomicLong TRICK_UNMATCHED = new AtomicLong();
    static final AtomicLong TRICK_HANDOFF = new AtomicLong();
    /** Where the trick plan played nothing: decisions offering a cast at a combatant the catalogue does not model
     * , and those where the policy's preference among pass and such casts was a cast. */
    static final AtomicLong TRICK_UNMODELLED = new AtomicLong();
    static final AtomicLong TRICK_DELEGATED = new AtomicLong();
    /** The unmodelled casts at a combatant offered where the trick plan played nothing, by card: what the catalogue
     *  misses in the games actually played. */
    static final java.util.concurrent.ConcurrentHashMap<String, AtomicLong> TRICK_UNMODELLED_BY_CARD =
            new java.util.concurrent.ConcurrentHashMap<>();

    static String unmodelledByCard() {
        final StringBuilder sb = new StringBuilder();
        TRICK_UNMODELLED_BY_CARD.entrySet().stream()
                .sorted((x, y) -> Long.compare(y.getValue().get(), x.getValue().get())).limit(30)
                .forEach(e -> sb.append(sb.length() == 0 ? "" : ", ").append(e.getKey()).append(' ')
                        .append(e.getValue().get()));
        return sb.length() == 0 ? "none" : sb.toString();
    }
    static final AtomicLong TRICK_RESPONSES = new AtomicLong();
    static final AtomicLong RACE_REMOVAL_BOARDS = new AtomicLong();
    static final AtomicLong CRACK_REMOVED = new AtomicLong();
    /** The attack rules' change counters, for ExternalController's attack trace. */
    static final String[] ATTACK_RULE_NAMES = {"crackback", "throwsdropped", "walkerkill"};

    static long[] attackRuleCounts() {
        return new long[]{CRACKBACK_DROPPED.get(), THROWS_DROPPED.get(), WALKER_KILL_CHANGED.get()};
    }

    static final AtomicLong CRACK_ASKED = new AtomicLong();
    static final AtomicLong CRACK_RUN = new AtomicLong();
    static final AtomicLong RACE_BOARDS_BUILT = new AtomicLong();
    static final AtomicLong RACE_BOARDS_REUSED = new AtomicLong();
    static final AtomicLong RACE_CLOCKS_RUN = new AtomicLong();
    static final AtomicLong RACE_CLOCKS_ASKED = new AtomicLong();
    static final AtomicLong REGEN_SAVED = new AtomicLong();
    static final AtomicLong CRACKBACK_DROPPED = new AtomicLong();
    static final AtomicLong CRACKBACK_ALL_UNSAFE = new AtomicLong();

    /** Attack declarations whose pick was safe only by the hand; by what it rests on; responses skipped as engine-judged. */
    static final AtomicLong REL_DECLS = new AtomicLong();
    static final AtomicLong REL_CREATURES = new AtomicLong();
    static final AtomicLong REL_SORCERIES = new AtomicLong();
    static final AtomicLong REL_INSTANTS = new AtomicLong();
    static final AtomicLong REL_GATED = new AtomicLong();
    static final AtomicLong THEIR_PUMP_LETHAL = new AtomicLong();
    static final AtomicLong OUR_PUMP_LETHAL = new AtomicLong();
    /** Our attack outcomes our hand's burn finishes in the second main phase (CombatSolver.burnReaches). */
    static final AtomicLong OUR_BURN_LETHAL = new AtomicLong();
    static final AtomicLong PREVENTED_BY_ASSIGNMENT = new AtomicLong();
    static final AtomicLong DFS_SEARCHES = new AtomicLong();
    static final AtomicLong DFS_NODES_MAX = new AtomicLong();
    static final AtomicLong DFS_OVER_1E4 = new AtomicLong();
    static final AtomicLong DFS_OVER_1E5 = new AtomicLong();
    static final AtomicLong DFS_OVER_1E6 = new AtomicLong();
    static final AtomicLong DFS_CAPPED = new AtomicLong();

    static void recordDfsNodes(long n) {
        DFS_SEARCHES.incrementAndGet();
        DFS_NODES_MAX.accumulateAndGet(n, Math::max);
        if (n > 10_000) {
            DFS_OVER_1E4.incrementAndGet();
        }
        if (n > 100_000) {
            DFS_OVER_1E5.incrementAndGet();
        }
        if (n > 1_000_000) {
            DFS_OVER_1E6.incrementAndGet();
        }
        if (n > CombatSolver.DFS_NODE_CAP) {
            DFS_CAPPED.incrementAndGet();
        }
    }

    static final AtomicLong ATTACK_DECISIONS = new AtomicLong();
    static final AtomicLong BLOCK_DECISIONS = new AtomicLong();
    static final AtomicLong VALUED = new AtomicLong();
    static final AtomicLong PRUNED = new AtomicLong();
    static final AtomicLong FALLBACK = new AtomicLong();
    static final AtomicLong DECLINE_DUMPS = new AtomicLong();
    /** Why the solver's declaration was not used: its errors (with their first stack) and the fallbacks' reasons. */
    static final FailureKinds FAIL_KINDS = new FailureKinds();
    static final AtomicLong ERRORS = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();
    /** The declaring thread's own CPU inside the same span as NANOS; the rest of NANOS is that thread waiting (on the GPU nets). */
    static final AtomicLong CPU_NANOS = new AtomicLong();
    private static final java.lang.management.ThreadMXBean TMX = java.lang.management.ManagementFactory.getThreadMXBean();

    static long cpuNow() {
        return TMX.getCurrentThreadCpuTime();
    }

    /** Declarations by how many engine rolls they spent (none, 1-8, 9-32, 33 to under the cap, at the cap): count, rolls,
     *  wall nanos. A gated outcome taken off the engine frees a roll only where its declaration is under the cap. */
    private static final int[] ROLL_BAND_TOP = {0, 8, 32, CombatRollout.MAX_PER_DECL - 1, Integer.MAX_VALUE};
    static final java.util.concurrent.atomic.AtomicLongArray RB_N = new java.util.concurrent.atomic.AtomicLongArray(5);
    static final java.util.concurrent.atomic.AtomicLongArray RB_ROLLS = new java.util.concurrent.atomic.AtomicLongArray(5);
    static final java.util.concurrent.atomic.AtomicLongArray RB_NS = new java.util.concurrent.atomic.AtomicLongArray(5);

    static void rollBand(int rolls, long ns) {
        int b = 0;
        while (rolls > ROLL_BAND_TOP[b]) {
            b++;
        }
        RB_N.incrementAndGet(b);
        RB_ROLLS.addAndGet(b, rolls);
        RB_NS.addAndGet(b, ns);
    }

    /** Attack declarations by kind (live/copy x ours/theirs x declared/dry): count, time, rolls, and their options
     *  by how lazy enumeration met them (from memory, remembered but no longer legal, not plain or read, nothing
     *  remembered). */
    private static final AtomicLongArray DK_N = new AtomicLongArray(8), DK_NS = new AtomicLongArray(8),
            DK_ROLLS = new AtomicLongArray(8), DK_OPT = new AtomicLongArray(32);

    static void declKind(int k, long ns, int rolls, boolean counted) {
        if (counted) {
            DK_N.incrementAndGet(k);
        }
        DK_NS.addAndGet(k, ns);
        DK_ROLLS.addAndGet(k, rolls);
    }

    static void lazyKind(int k, int why) {
        DK_OPT.incrementAndGet(k * 4 + why);
    }

    static String kindReport() {
        final StringBuilder b = new StringBuilder("  attack declarations by kind (decls / s / rolls / options: memory, no"
                + " longer legal, not plain or read, nothing remembered):");
        final String[] names = {"live declared", "live dry", "live theirs", "live theirs dry", "copy declared", "copy dry",
                "copy theirs", "copy theirs dry"};
        for (int k = 0; k < 8; k++) {
            if (DK_N.get(k) > 0) {
                b.append(String.format(" | %s: %,d / %.1f / %,d / %,d %,d %,d %,d", names[k], DK_N.get(k),
                        DK_NS.get(k) / 1e9, DK_ROLLS.get(k), DK_OPT.get(k * 4), DK_OPT.get(k * 4 + 1),
                        DK_OPT.get(k * 4 + 2), DK_OPT.get(k * 4 + 3)));
            }
        }
        return b.toString();
    }

    static String rollBandReport() {
        final String[] lab = {"0", "1-8", "9-32", "33-" + (CombatRollout.MAX_PER_DECL - 1), "at cap"};
        final StringBuilder sb = new StringBuilder("  declarations by engine rolls spent (decls / rolls / ms):");
        for (int b = 0; b < 5; b++) {
            sb.append(String.format(" %s: %,d / %,d / %,.0f", lab[b], RB_N.get(b), RB_ROLLS.get(b), RB_NS.get(b) / 1e6));
            if (b < 4) sb.append(" |");
        }
        return sb.toString();
    }
    static final AtomicLong MAX_VALUED = new AtomicLong();
    static final AtomicLong DEDUPED = new AtomicLong();
    static final AtomicLong CUTOFFS = new AtomicLong();

    /**
     * Print readout() every PRINT_EVERY decisions. The solver's counters -- memo hit rate,
     * per-phase timings, fallbacks -- used to surface only if something asked for them, so a
     * memo leak stayed invisible until the heap died: a draft step took repeated
     * OutOfMemoryErrors with no readout at all, because the only one was at shutdown and
     * shutdown never came. A run you had to kill must still tell you what it was doing.
     */
    private static final long PRINT_EVERY = 2000;
    private static final java.util.concurrent.atomic.AtomicLong SINCE_PRINT =
            new java.util.concurrent.atomic.AtomicLong();

    static void tickPrint() {
        if (SINCE_PRINT.incrementAndGet() % PRINT_EVERY == 0) {
            System.out.println("[combat] " + readout());
            final String copies = CopyStats.readout();
            if (!copies.isEmpty()) {
                System.out.println("[copy] " + copies);
            }
            System.out.println(String.format("[propfast] fast %,d, chain %,d, mismatches %,d",
                    forge.game.card.CardProperty.AZ_FAST.get(), forge.game.card.CardProperty.AZ_CHAIN.get(),
                    forge.game.card.CardProperty.AZ_MISMATCH.get()));
            if (forge.ai.ComputerUtilCombat.AZ_TRIG_REQ_PROBE) {
                System.out.println("[trigreq] " + forge.ai.ComputerUtilCombat.azTrigReqTop(25));
            }
            if (forge.game.card.CardProperty.AZ_CHAIN_PROBE) {
                System.out.println("[propchain] " + forge.game.card.CardProperty.azChainTop(40));
            }
            System.out.println(String.format("[lkiskip] speculative sweeps skipped %,d, run %,d",
                    forge.game.replacement.ReplacementHandler.AZ_LKI_SKIPPED.get(),
                    forge.game.replacement.ReplacementHandler.AZ_LKI_RUN.get()));
            final String lazy = LazyLibrary.readout();
            if (!lazy.isEmpty()) {
                System.out.println("[copy] " + lazy);
            }
            final String repIndex = RepIndex.report();
            if (!repIndex.isEmpty()) {
                System.out.println(repIndex);
            }
            System.out.flush();
        }
    }

    static void resetCounters() {
        for (AtomicLong a : new AtomicLong[]{ATTACK_DECISIONS, BLOCK_DECISIONS, VALUED, PRUNED,
                FALLBACK, ERRORS, NANOS, MAX_VALUED, DEDUPED, CUTOFFS,
                Valuer.SOLVER_ENCODE_NS,
                Valuer.SOLVER_TRUNK_NS, Valuer.SOLVER_ZONEENC_NS}) {
            a.set(0);
        }
    }

    /**
     * Zero the solver's TIMING and THROUGHPUT counters at the warmup barrier, so its per-declaration
     * split describes the same warm games as Net's counters (which Net.resetProf already zeroes) --
     * mixing a warmup-inclusive numerator with a warm-only one inflates whichever share it lands in.
     * ERRORS and FALLBACK are deliberately NOT reset: a solver
     * error during warmup must never vanish from the readout.
     */
    static void resetProf() {
        ATTACK_DECISIONS.set(0);
        BLOCK_DECISIONS.set(0);
        VALUED.set(0);
        DEDUPED.set(0);
        PRUNED.set(0);
        CUTOFFS.set(0);
        NANOS.set(0);
        CPU_NANOS.set(0);
        for (int b = 0; b < 5; b++) {
            RB_N.set(b, 0);
            RB_ROLLS.set(b, 0);
            RB_NS.set(b, 0);
        }
    }

    static String failKinds() {
        final StringBuilder sb = new StringBuilder();
        FAIL_KINDS.appendTo(sb, "      ");
        return sb.length() == 0 ? "" : System.lineSeparator() + sb.toString().stripTrailing();
    }

    static String readout() {
        final long n = Math.max(1, ATTACK_DECISIONS.get() + BLOCK_DECISIONS.get());
        return String.format("COMBAT SOLVER: %,d attack + %,d block declarations, %,d distinct states"
                        + " valued (%.1f/decl, max %,d), %,d duplicate outcomes skipped, %,d plans"
                        + " pruned, %,d fallbacks to Forge, %,d errors, %.2f ms/decl",
                ATTACK_DECISIONS.get(), BLOCK_DECISIONS.get(), VALUED.get(),
                VALUED.get() / (double) n, MAX_VALUED.get(), DEDUPED.get(), PRUNED.get(),
                FALLBACK.get(), ERRORS.get(), NANOS.get() / 1e6 / n)
                + String.format(" (declaring thread's CPU %.2f ms, waiting %.2f ms)", CPU_NANOS.get() / 1e6 / n,
                        (NANOS.get() - CPU_NANOS.get()) / 1e6 / n)
                + (SolverDiagnostics.BAND_DUP_COUNT ? String.format(" [band-identical finished plans: %,d of %,d]", BAND_DUPS.get(),
                        BAND_LEAVES.get()) : "")
                // each part of the encode is named: the trunk input, layer 0 per card, and the overlay apply is what
                // ENCODE leaves after the zone encode, the trunk input and layer 0
                + String.format(" [per decl: java encoder %.2f ms, trunk input %.2f ms (project %.2f + edges %.2f"
                        + " + pool %.2f), layer-0 per-card %.2f ms, overlay apply+clone %.2f ms,"
                        + " batched trunk (layers 1+, head) %.2f ms, enumeration/bands/other %.2f ms]",
                Valuer.SOLVER_ZONEENC_NS.get() / 1e6 / n,
                Valuer.SOLVER_TRUNKIN_NS.get() / 1e6 / n,
                Net.PROF_PROJECT_V.get() / 1e6 / n, Net.PROF_EDGES_V.get() / 1e6 / n,
                Net.PROF_POOL_V.get() / 1e6 / n,
                Valuer.SOLVER_L0_NS.get() / 1e6 / n,
                (Valuer.SOLVER_ENCODE_NS.get() - Valuer.SOLVER_ZONEENC_NS.get()
                        - Valuer.SOLVER_TRUNKIN_NS.get() - Valuer.SOLVER_L0_NS.get()) / 1e6 / n,
                Valuer.SOLVER_TRUNK_NS.get() / 1e6 / n,
                (NANOS.get() - Valuer.SOLVER_ENCODE_NS.get() - Valuer.SOLVER_TRUNK_NS.get())
                        / 1e6 / n)
                + String.format(" [attack refine cutoffs: %,d]", CUTOFFS.get())
                + String.format(" [trick leaves valued %,d; on responses of options cut at their first response %,d;"
                        + " after the cutting response %,d; distinct new states valued for trick games: %,d in the attack"
                        + " option loop, %,d elsewhere, of %,d valued in all]", LEAVES_VALUED.get(), LEAVES_UNNEEDED_FIRST.get(),
                        LEAVES_UNNEEDED_AFTER.get(), TRICK_NEW_OPTLOOP.get(), TRICK_NEW_ELSEWHERE.get(), VALUED.get())
                + String.format(" [crackback: %,d picks vetoed, %,d declarations all-unsafe]",
                        CRACKBACK_DROPPED.get(), CRACKBACK_ALL_UNSAFE.get())
                + String.format(" [crackback on the hand: %,d picks safe only by the"
                                + " hand (%,d creatures to cast, %,d sorceries to aim, %,d instants to hold), %,d"
                                + " engine-judged responses not read]",
                        REL_DECLS.get(), REL_CREATURES.get(),
                        REL_SORCERIES.get(), REL_INSTANTS.get(), REL_GATED.get())
                + String.format(" [walker targets: %,d declarations with one, %,d options added, %,d attacks declared"
                                + " at one, %,d outcomes remove one, %,d sent to the engine for loyalty, %,d chipped on the"
                                + " overlay]",
                        WALKER_DECLS.get(), WALKER_OPTIONS.get(), WALKER_PICKS.get(),
                        WALKER_KILLS.get(), GATE_WALKER.get(), WALKER_CHIPS.get())
                + String.format(" [overlay regeneration: %,d deaths regenerated]", REGEN_SAVED.get())
                + String.format(" [attack probe (lazy): %,d probes (%,d simple, %,d failed, %,d ended before blocks: %,d outcomes valued from it), %,d outcomes settled, %,d ruled out, %.2f ms/decl;"
                                + " always-attack: %,d options dropped]",
                        CombatRollout.PROBES.get(), CombatRollout.PROBES_SIMPLE.get(),
                        CombatRollout.PROBES_FAILED.get(), CombatRollout.PROBES_ENDED.get(), PROBE_ENDED_SETTLED.get(),
                        PROBE_GATES_SKIPPED.get(), PROBE_RULED_OUT.get(),
                        CombatRollout.PROBE_NANOS.get() / 1e6 / n,
                        ALWAYS_DROPPED.get())
                + String.format(" [lazy enumeration: %,d options valued on last turn's worst response, %,d remembered"
                                + " responses no longer in the response set, %,d options enumerated after all (led %,d,"
                                + " led after deepening %,d, race math %,d, race speed %,d, forced chumps %,d,"
                                + " planeswalker kills %,d); when refined: %,d cut by rolling their one response, %,d enumerated"
                                + " then; options enumerated in full: %,d read candidates, %,d not plain,"
                                + " %,d with nothing remembered; responses from this decision's root %,d, the pool %,d,"
                                + " a smaller attack completed %,d, a larger one cut down %,d]",
                        LAZY_USED.get(), LAZY_REJECTED.get(), LAZY_MATERIALIZED.get(),
                        LAZY_SITE.get(0), LAZY_SITE.get(1), LAZY_SITE.get(2), LAZY_SITE.get(3), LAZY_SITE.get(4),
                        LAZY_SITE.get(5), LAZY_SITE.get(6), LAZY_SITE.get(7), LAZY_NOT.get(0), LAZY_NOT.get(1), LAZY_NOT.get(2), LAZY_FROM.get(0),
                        LAZY_FROM.get(1), LAZY_FROM.get(2), LAZY_FROM.get(3))
                + String.format(" [attack hint: %,d declarations tried last turn's attack first, %,d picked it;"
                                + " on an unchanged creature board %,d tried, %,d picked]",
                        HINT_TRIED.get(), HINT_PICKED.get(), HINT_TRIED_SAME.get(),
                        HINT_PICKED_SAME.get())
                + String.format(" [throw prune: %,d plans with a throw, %,d dropped, %.2f ms/decl]",
                        THROWS_SEEN.get(), THROWS_DROPPED.get(), THROW_NS.get() / 1e6 / n)
                + SolverDiagnostics.judgeTableReadout()
                + (CombatSolver.DOM_SIG_AUDIT ? String.format(" [domsig AUDIT: %,d pairs compared, %,d MISMATCHED]",
                        DOM_SIG_AUDITED.get(), DOM_SIG_MISMATCH.get()) : "")
                + String.format(" [block-plan search nodes: %,d searches, max %,d, over 1e4 %,d, over 1e5 %,d, over 1e6 %,d;"
                                + " %,d stopped at the node budget %,d]", DFS_SEARCHES.get(), DFS_NODES_MAX.get(),
                        DFS_OVER_1E4.get(), DFS_OVER_1E5.get(), DFS_OVER_1E6.get(), DFS_CAPPED.get(), CombatSolver.DFS_NODE_CAP)
                + String.format(" [crackback memo: %,d asked, %,d run; attack-option cap bound %,d declarations]",
                        CRACK_ASKED.get(), CRACK_RUN.get(), ATTACK_CAP_BINDS.get())
                + String.format(" [attack generation: %,d declarations, %,d attackers fixed in, %,d fixed out, %,d"
                                + " candidates, %,d open to crack-back skipped, %,d cut at the cap, %,d all open, %,d too"
                                + " many combinations]", GEN_DECLS.get(), GEN_FIXED_IN.get(),
                        GEN_FIXED_OUT.get(), GEN_CANDIDATES.get(), GEN_OPEN.get(), GEN_TRUNCATED.get(),
                        GEN_ALL_OPEN.get(), GEN_TOO_MANY.get())
                + String.format(" [plan regrow: %,d searches re-run, %,d responses added]",
                        REGROWS.get(), REGROW_ADDED.get())
                + String.format(" [forced: %,d attackers fixed in, %,d plans missing a must-block creature completed]",
                        FORCED_ATTACKERS.get(), MUST_BLOCK_COMPLETED.get())
                + String.format(" [taxes: %,d unaffordable attacks cut while generating; overlay paid on %,d outcomes]",
                        GEN_UNAFFORDABLE.get(), OVERLAY_TAX_PAID.get())
                + String.format(" [crackback first: %,d options dropped before valuation, %,d declarations all"
                                + " open (loop skipped), %,d leaders dropped before deepening]",
                        CRACK_FIRST_DROPPED.get(), CRACK_FIRST_ALL.get(), CRACK_LOOP_EARLY.get())
                + String.format(" [race boards: %,d built, %,d reused; clocks: %,d asked, %,d run]",
                        RACE_BOARDS_BUILT.get(), RACE_BOARDS_REUSED.get(), RACE_CLOCKS_ASKED.get(), RACE_CLOCKS_RUN.get())
                + String.format(" [throw test split: %,d plans tested; board compose %.2f ms/decl, clock runs %.2f ms/decl]",
                        THROW_TESTED.get(), THROW_COMPOSE_NS.get() / 1e6 / n, RACE_RUN_NS.get() / 1e6 / n)
                + String.format(" [race boards by group: %,d groups composed, %,d plans not composable]",
                        RACE_INC_GROUPS.get(), RACE_INC_FALLBACK.get())
                + String.format(" [attack pumps predicted on: %,d attacker-states pumped]", ATTACK_PUMPS.get())
                + String.format(" [deepening: %,d declarations, %,d responses added, %,d picks changed; %,d ended"
                                + " certified, %,d out of budget; %.2f ms/decl]", DEEP_DECLS.get(),
                        DEEP_ADDED.get(), DEEP_CHANGED.get(), DEEP_CERTIFIED.get(), DEEP_OUT_OF_BUDGET.get(),
                        DEEP_NS.get() / 1e6 / n)
                + String.format(" [dominance first: %,d budget cuts, %,d distinct responses, %,d dominated dropped;"
                                + " ranking still cut %,d of them (%,d undominated responses cut), %.2f ms/decl]",
                        DOMF_CALLS.get(), DOMF_DISTINCT.get(), DOMF_DROPPED.get(),
                        DOMF_CUTS.get(), DOMF_CUT_FRONT.get(), DOMF_NS.get() / 1e6 / n)
                + " [watcher gates by board: " + topWatchers() + "]"
                + String.format(" [free-eat: %,d of %,d attack options dropped; eat-first: %,d plans]",
                        FREE_EAT_DROPPED.get(), FREE_EAT_OPTIONS.get(), EAT_PLANS.get())
                + String.format(" [block plans: %,d searches, %,d cut at the plan cap; lethal collapse: %,d subtrees]",
                        PLAN_CALLS.get(), PLAN_CAP_HITS.get(), LETHAL_COLLAPSED.get())
                + String.format(" [our burn after combat: %,d outcomes made lethal]", OUR_BURN_LETHAL.get())
                + String.format(" [our pumps: %,d outcomes made lethal, %,d lethal-pump sacrifices guarded]",
                        OUR_PUMP_LETHAL.get(), Lethal.GUARDED.get())
                + String.format(" [tricks: %,d trick games, %,d leaves, ours played in %,d, theirs answered in %,d,"
                                + " %,d of our actions played after blocks, %,d planned but unmatched, %,d of their stack"
                                + " actions handed to the policy (not modelled), %,d answered by plan; nothing planned:"
                                + " %,d with an unmodelled cast at a combatant, %,d of them cast by the policy"
                                + " (by card: %s); the wide trick shapes: %,d entries"
                                + " catalogued, %,d charm modes chained on copies, %.2f ms/decl; combination nodes paying"
                                + " their own action %,d, paying their set again for a host %,d, for a further target %,d]",
                        TRICK_GAMES.get(), TRICK_LEAVES.get(), TRICK_OURS.get(), TRICK_THEIRS.get(),
                        TRICK_PLAYED.get(), TRICK_UNMATCHED.get(), TRICK_HANDOFF.get(), TRICK_RESPONSES.get(),
                        TRICK_UNMODELLED.get(), TRICK_DELEGATED.get(), unmodelledByCard(),
                        CombatTricks.WIDE_ENTRIES.get(), CombatRollout.MODE_CHAINED.get(),
                        TRICK_NS.get() / 1e6 / n, CombatTricks.COMBO_EXTENDED.get(), CombatTricks.COMBO_REPAID_HOST.get(),
                        CombatTricks.COMBO_REPAID_CAST.get())
                + String.format(" [first strike: %,d pairs valued through the node, %,d nodes not modelled, %,d live"
                                + " searches after first-strike damage, %,d handed to the policy, %,d outcomes rebuilt"
                                + " as two steps for a lord dead in the first; step leaves not modelled, by cause: %s]",
                        FS_NODES.get(), FS_UNMODELLED.get(), FS_LIVE.get(), FS_LIVE_HANDOFF.get(),
                        FS_LORD_STEPS.get(), topFsFail())
                + String.format(" [lazy trick games: crack-first verdicts %,d from agreeing leaves, %,d games valued for one;"
                                + " %,d later responses' games deferred, %,d of them built]",
                        LAZY_CRACK_AGREED.get(), LAZY_CRACK_RESOLVED.get(), TRICKS_DEFERRED.get(),
                        TRICKS_DEFERRED_BUILT.get())
                + String.format(" [trick leaves: %,d carried whole, %,d stopped at a gate]", LEAF_CARRIED.get(),
                        LEAF_CARRY_STOPPED.get())
                + String.format(" [damage divisions: %,d outcomes with a choice of kills, %,d alternatives composed, %,d"
                                + " chosen off the default; default kept: %,d sent to the engine, %,d past the cap; %,d"
                                + " alternatives left to the engine]", DIV_OUTCOMES.get(), DIV_ALTS.get(), DIV_CHANGED.get(),
                        DIV_GATED.get(), DIV_CAPPED.get(), DIV_ALT_GATED.get())
                + String.format(" [their pumps: %,d block outcomes lost to their pump]", THEIR_PUMP_LETHAL.get())
                + String.format(" [race removal: %,d race boards with removal, %,d crack-back attackers removed by"
                                + " ours]", RACE_REMOVAL_BOARDS.get(), CRACK_REMOVED.get())
                + String.format(" [damage divisions chosen: %,d]", DAMAGE_CHOSEN.get())
                + String.format(" [free planeswalker kills: %,d attacks changed, %,d not free in a world of the attack"
                                + " read]", WALKER_KILL_CHANGED.get(), WALKER_KILL_NOT_FREE.get())

                + " [" + LureMemo.readout() + "]"
                + (SolverDiagnostics.DEATH_PROBE ? System.lineSeparator() + SolverDiagnostics.deathProbeReadout() : "")
                + String.format(" [attack-trigger targets: %,d extra options, %,d options modelled in place; staged %,d live"
                        + " (%,d no longer legal), %,d on copies]", TRIGGER_TARGET_OPTIONS.get(), TRIGGER_TARGETS_MODELLED.get(),
                        ExternalController.STAGED_TRIGGER_TARGETS.get(), ExternalController.STAGED_TRIGGER_MISSED.get(),
                        RolloutController.STAGED_TARGETS.get())
                + String.format(" [optional attack triggers paid: %,d options (%,d paying a sacrifice), %,d picked; answers"
                        + " staged %,d live, %,d on copies; sacrifices staged %,d live, %,d on copies | the declaration"
                        + " attack requirements demand: %,d options]", TRIGGER_PAY_OPTIONS.get(), TRIGGER_SAC_OPTIONS.get(),
                        TRIGGER_PAY_PICKS.get(), ExternalController.STAGED_ATTACK_TRIGGERS.get(),
                        RolloutController.STAGED_TRIGGERS.get(), ExternalController.STAGED_ATTACK_SACRIFICES.get(),
                        CombatRollout.STAGED_SACRIFICES.get(), REQUIRED_ATTACK_OPTIONS.get())
                + String.format(" [bloodthirst: %,d outcomes credited the counters' worth, %,d held"
                        + " a creature but no damage got through, %,d could not pay for it; the walker-kill rule stood"
                        + " down in %,d declarations; main 2: %,d cast with"
                        + " counters, %,d of them over the policy's pick; encoded in hand or on the stack %,d with counters"
                        + " on, %,d off]",
                        Bloodthirst.CREDITED.get(), Bloodthirst.NO_DAMAGE.get(), Bloodthirst.UNPAYABLE.get(),
                        Bloodthirst.WALKER_RULE_OFF.get(),
                        Bloodthirst.CAST.get(), Bloodthirst.CAST_FORCED.get(), Bloodthirst.FEATURE_ON.get(),
                        Bloodthirst.FEATURE_OFF.get())
                + String.format(" [raid: %,d outcomes credited a main-2 cast, %,d an end-step trigger; main 1: %,d casts"
                        + " handed to the root, %,d held for main 2; main 2: %,d cast, %,d of them over the policy's pick;"
                        + " effects not modelled are under tap engines]",
                        Raid.CREDITED_CAST.get(), Raid.CREDITED_END.get(), Raid.HANDED.get(), Raid.HELD.get(),
                        Raid.CAST.get(), Raid.CAST_FORCED.get())
                + TapEngine.readout()
                + failKinds();
    }

    static final AtomicLong ROOT_CUT = new AtomicLong();
    static final AtomicLong ROOT_STOPPED = new AtomicLong();
    static final AtomicLong BESIDE_FAILED = new AtomicLong();
    static final AtomicLong HINT_TRIED = new AtomicLong();
    static final AtomicLong HINT_PICKED = new AtomicLong();
    static final AtomicLong HINT_TRIED_SAME = new AtomicLong();
    static final AtomicLong HINT_PICKED_SAME = new AtomicLong();
    static final AtomicLong COMMITTED = new AtomicLong();
    static final AtomicLong TRIGGER_PAY_OPTIONS = new AtomicLong();
    /** Attack options that pay a sacrifice attack trigger (CombatSolver.attackTriggerSac). */
    static final AtomicLong TRIGGER_SAC_OPTIONS = new AtomicLong();
    static final AtomicLong TRIGGER_PAY_PICKS = new AtomicLong();
    static final AtomicLong TRIGGER_TARGET_OPTIONS = new AtomicLong();
    static final AtomicLong TRIGGER_TARGETS_MODELLED = new AtomicLong();
    static final AtomicLong RACE_INC_FALLBACK = new AtomicLong();
    static final AtomicLong RACE_INC_GROUPS = new AtomicLong();
    static final AtomicLong ILLEGAL_PLANS = new AtomicLong();
    static final AtomicLong UNPAYABLE_TAX = new AtomicLong();
    static final AtomicLong FORCED_ATTACKERS = new AtomicLong();
    static final AtomicLong MUST_BLOCK_COMPLETED = new AtomicLong();
    static final AtomicLong OVERLAY_TAX_PAID = new AtomicLong();
    static final AtomicLong ATTACK_CAP_BINDS = new AtomicLong();
    static final AtomicLong GEN_DECLS = new AtomicLong();
    static final AtomicLong GEN_FIXED_IN = new AtomicLong();
    static final AtomicLong GEN_FIXED_OUT = new AtomicLong();
    static final AtomicLong GEN_CANDIDATES = new AtomicLong();
    static final AtomicLong GEN_OPEN = new AtomicLong();
    static final AtomicLong GEN_TRUNCATED = new AtomicLong();
    static final AtomicLong GEN_ALL_OPEN = new AtomicLong();
    static final AtomicLong GEN_TOO_MANY = new AtomicLong();
    static final AtomicLong GEN_UNAFFORDABLE = new AtomicLong();
    static final AtomicLong REGROWS = new AtomicLong();
    static final AtomicLong REGROW_ADDED = new AtomicLong();
    static final AtomicLong CRACK_FIRST_DROPPED = new AtomicLong();
    static final AtomicLong CRACK_FIRST_ALL = new AtomicLong();
    static final AtomicLong CRACK_LOOP_EARLY = new AtomicLong();
    static final AtomicLong DEEP_DECLS = new AtomicLong();
    static final AtomicLong DEEP_ADDED = new AtomicLong();
    static final AtomicLong DEEP_CHANGED = new AtomicLong();
    static final AtomicLong DEEP_CERTIFIED = new AtomicLong();
    static final AtomicLong DEEP_OUT_OF_BUDGET = new AtomicLong();
    static final AtomicLong DEEP_NS = new AtomicLong();
    static final AtomicLong DOMF_DISTINCT = new AtomicLong();
    static final AtomicLong DOMF_DROPPED = new AtomicLong();
    static final AtomicLong DOMF_CUTS = new AtomicLong();
    static final AtomicLong DOMF_CUT_FRONT = new AtomicLong();
    static final AtomicLong DOMF_CALLS = new AtomicLong();
    static final AtomicLong DOMF_NS = new AtomicLong();
    static final AtomicLong THROW_TESTED = new AtomicLong();
    static final AtomicLong THROW_COMPOSE_NS = new AtomicLong();
    static final AtomicLong RACE_RUN_NS = new AtomicLong();
    static final AtomicLong THROWS_SEEN = new AtomicLong();
    static final AtomicLong THROWS_DROPPED = new AtomicLong();
    static final AtomicLong THROW_NS = new AtomicLong();
    static final AtomicLong PROBE_GATES_SKIPPED = new AtomicLong();
    static final AtomicLong ALWAYS_DROPPED = new AtomicLong();
    /** Watcher gate firings by the board's watchers (names), to see which watchers cost the most rolls. */
    static final java.util.concurrent.ConcurrentHashMap<String, Long> WATCHER_GATES = new java.util.concurrent.ConcurrentHashMap<>();
    static final AtomicLong PROBE_RULED_OUT = new AtomicLong();
    static final AtomicLong PROBE_ENDED_SETTLED = new AtomicLong();
    static final AtomicLong FREE_EAT_DROPPED = new AtomicLong();
    static final AtomicLong FREE_EAT_OPTIONS = new AtomicLong();
    static final AtomicLong EAT_PLANS = new AtomicLong();
    static final AtomicLong LETHAL_COLLAPSED = new AtomicLong();
    static final AtomicLong PLAN_CAP_HITS = new AtomicLong();
    static final AtomicLong PLAN_CALLS = new AtomicLong();
    static final AtomicLong BAND_LEAVES = new AtomicLong();
    static final AtomicLong BAND_DUPS = new AtomicLong();
    static final AtomicLong ATTACK_PUMPS = new AtomicLong();
    static final AtomicLong LAZY_CRACK_AGREED = new AtomicLong();
    /** Later responses whose trick games the option loop left for the refine, and how many of them it built. */
    static final AtomicLong TRICKS_DEFERRED = new AtomicLong();
    static final AtomicLong TRICKS_DEFERRED_BUILT = new AtomicLong();
    static final AtomicLong LAZY_CRACK_RESOLVED = new AtomicLong();
    static final AtomicLong DAMAGE_CHOSEN = new AtomicLong();
    static final AtomicLong GATE_LIFE = new AtomicLong();

    static String topWatchers() {
        final List<Map.Entry<String, Long>> es = new ArrayList<>(WATCHER_GATES.entrySet());
        es.sort((x, y) -> Long.compare(y.getValue(), x.getValue()));
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(12, es.size()); i++) {
            sb.append(i == 0 ? "" : "; ").append(es.get(i).getValue()).append(' ').append(es.get(i).getKey());
        }
        return sb.toString();
    }

    static final AtomicLong WATCH_SKIPPED = new AtomicLong();
    /** Outcomes no precise watcher (CombatSolver.preciseWatch) fired on and no coarse class gated: not sent. */
    static final AtomicLong WATCH_PRECISE_SKIPPED = new AtomicLong();
    static final AtomicLong DEATH_DRAIN_LIFE = new AtomicLong();
    static final AtomicLong APPROX_CUT = new AtomicLong();
    static final AtomicLong APPROX_SKIP = new AtomicLong();
    static final AtomicLong BLOCK_SKIP = new AtomicLong();
    static final AtomicLong AUDIT_PICK_WORSE = new AtomicLong();
    static final AtomicLong AUDIT_LOSS_E6 = new AtomicLong();
    static final AtomicLong BLOCK_AUDIT_DECLS = new AtomicLong();
    static final AtomicLong BLOCK_AUDIT_WORSE = new AtomicLong();
    static final AtomicLong BLOCK_AUDIT_LOSS_E6 = new AtomicLong();
    static final AtomicLong PRUNED_ROLLS = new AtomicLong();
    static final AtomicLong PRUNED_OPTIONS = new AtomicLong();
    static final AtomicLong AUDIT_DECLS = new AtomicLong();
    static final AtomicLong AUDIT_MISMATCH = new AtomicLong();
    static final AtomicLong UNSCORED = new AtomicLong();
    static final AtomicLong ROLLS_ATTACK = new AtomicLong();
    static final AtomicLong ROLLS_BLOCK = new AtomicLong();
    /** Attack options cut by a ROLLED response, by the roll's 1-based position within the option; [5] = never cut. */
    static final java.util.concurrent.atomic.AtomicLongArray ROLL_CUT = new java.util.concurrent.atomic.AtomicLongArray(6);
    /** Gated responses of an option left unrolled because a wave of its rolls already cut it. */
    static final AtomicLong WAVE_SAVED = new AtomicLong();
    /** Gated responses an exact valuation left unrolled because its option fell to the bar it was measured against. */
    static final AtomicLong EXACT_STOPPED = new AtomicLong();
    /** Where in an option's (heuristic-ordered) responses its first at-or-below-best one sits, for chunked scoring. */
    static final java.util.concurrent.atomic.AtomicLongArray CUT_POS = new java.util.concurrent.atomic.AtomicLongArray(6);
    static final AtomicLong RESP_N = new AtomicLong();
    static final AtomicLong RESP_OPTS = new AtomicLong();

    /** Trick leaves valued by resolvePending, and those on responses an exact cut never needed (readout). */
    static final AtomicLong LEAVES_VALUED = new AtomicLong();
    /** Distinct new states the trick games sent to the judge: from the attack option loop, and from elsewhere. */
    static final AtomicLong TRICK_NEW_OPTLOOP = new AtomicLong();
    static final AtomicLong TRICK_NEW_ELSEWHERE = new AtomicLong();
    static final AtomicLong LEAVES_UNNEEDED_FIRST = new AtomicLong();
    static final AtomicLong LEAVES_UNNEEDED_AFTER = new AtomicLong();
    static final AtomicLong ILLEGAL_ALL = new AtomicLong();
    static final AtomicLong BATCHES = new AtomicLong();
    static final AtomicLong BATCHED = new AtomicLong();
    static final AtomicLong LAZY_USED = new AtomicLong();
    /** Where an option's lazy response came from: this decision's root, the pool, a smaller neighbour completed, a
     *  larger neighbour cut down. */
    static final AtomicLongArray LAZY_FROM = new AtomicLongArray(4);
    static final AtomicLong LAZY_REJECTED = new AtomicLong();
    /** Attack options enumerated in full without trying memory: read candidates, not plain, nothing remembered. */
    static final java.util.concurrent.atomic.AtomicLongArray LAZY_NOT = new java.util.concurrent.atomic.AtomicLongArray(3);
    static final AtomicLong LAZY_MATERIALIZED = new AtomicLong();
    /** Where lazy options were enumerated after all: led after pruning, after deepening, race math, race speed, chumps. */
    static final java.util.concurrent.atomic.AtomicLongArray LAZY_SITE = new java.util.concurrent.atomic.AtomicLongArray(8);
    static final AtomicLong DOM_SIG_AUDITED = new AtomicLong();
    static final AtomicLong DOM_SIG_MISMATCH = new AtomicLong();
}
