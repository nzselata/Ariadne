package forge.azbridge;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Properties;

/**
 * *** ONE SELFPLAY BATCH'S SETTINGS, RESOLVED ONCE AND PRINTED. ***
 *
 * <p>A one-shot SelfPlay run takes its batch from the command line (the deck and count arguments and -D properties); a
 * serve JVM takes each batch from that batch's cmd.properties, falling back to the command line only where it always
 * did (the solver seats). Both used to be read into two dozen mutable locals at the top of SelfPlay.main and re-read
 * per batch in serve mode; this is the one place each setting is read, with its default, and the one line that says
 * what a batch ran with ({@link #describe}, "BATCH CONFIG:"). Every value here is the RESOLVED one (clamped, parsed),
 * because a printed intention hides exactly the dead switch the log exists to show.
 *
 * <p>The settings that live as statics of other classes (the solver seats, Forge grafts, the mulligan head) are
 * installed by {@link #installCli} and {@link #installServe}, in the order and with the lines the guard
 * (tools/pilot_config.py) reads. JVM-wide switches (AzFlags, the rollout curricula, best-of-3) are not per batch and
 * stay where they are.
 */
final class BatchConfig {
    // ---- what the batch plays
    final int games;
    final long seed;
    final Path weights;
    final Path corpus;
    final String forgeAi;
    /**
     * seats a stock, non-bridge player takes, as seat:kind pairs, e.g. "1:random"; empty: none. Kinds: random
     * (RandomController, the calibration's floor).
     */
    final String stockSeats;
    final String weightsB;
    final String solverValue;
    /** Sampling temperature of the net seats: 1 for self-play (mu is what was played), 0 for evaluation. */
    final float temp;
    /** cmd "dealrepeat": every deal played K times in a row (games K*d..K*d+K-1 share deal d); 1 = once. */
    final int dealRepeat;
    /**
     * cmd "pairoffset": game gi plays pairing (offset + gi) % n, so a loop over a large decklist advances through its
     * pairings across generations instead of replaying the first ones; evaluations keep 0 so their deals are fixed.
     */
    final int pairOffset;
    /** cmd "dealindices" = "3,17,44": game gi plays deal dealIndices[gi] (its pairing and library seed in a full batch). */
    final String dealIndicesSpec;
    /** -Daz.dealindices / cmd "dealindices" parsed, or null. */
    final int[] dealIndices;
    final boolean resume;
    // ---- rollouts
    /** The requested rollout count as given (a non-rollout batch is any value <= 0); {@link #rollK} is it clamped. */
    final int rollout;
    final int rollK;
    /** A replay's alternative is within the policy's top k, probability at least rollMinP, not tied with the pick. */
    final int rollTopK;
    /**
     * cmd "rolltrunc" = H (0 off): a replay stops once the deviating seat decides H turns after the deviation, if the
     * base game got that far too: the graded label at horizon H is then fixed.
     */
    final int rollTrunc;
    /** cmd "rollaim" = value gap (0 off): base games aim replays at spell choices another spell beats by this gap. */
    final double rollAim;
    final float rollMinP;
    /**
     * Decision types never deviated at: mulligan by default (taking one reshuffles the library, so the replay is an
     * independent game, not a same-draws counterfactual). "solver" skips every decision a solver made.
     */
    final String rollSkipSpec;
    final java.util.Set<String> rollSkip;
    /** "type:w,...": a listed type is deviated at even when the policy is confident, sampled with weight w. */
    final String rollForceSpec;
    final java.util.Map<String, Double> rollForce;
    /** Branch pairs (tools/branch_pairs.py): replay deviation pairs of a finished rollout corpus. Empty = off. */
    final String branchSrc;
    final String branchPlan;
    /**
     * A decision of a seat that is winning (value past V, or past pos of the base game while V > 0) is sampled as a
     * deviation point with weight w instead of 1; a losing seat keeps weight 1. w = 1 is the uniform draw.
     */
    final double rollDecidedW;
    final double rollDecidedV;
    final double rollDecidedPos;
    /** -Daz.rollcombat: combat deviations per base game on top of the policy ones. */
    final int rollCombat;
    // ---- the batch's JVM-side setup, read from -D per batch
    final Path matrix;
    final int threads;
    final int warmup;
    final String terminalCorpus;
    // ---- the statics this batch installs into other classes (serve mode; the CLI installs only the solver seats)
    final int solverCombat;
    final int solverMull;
    final int solverDiscard;
    final int forgeCombat;
    final int forgeSpells;
    /** Parts of the pilot taken from one seat (Ablation), a serve batch only. */
    final String ablate;
    final int ablateSeat;
    final double graftP;
    final boolean mullGate;
    final String mullHead;
    final int mullHeadSeat;
    /** True for a serve batch (from cmd.properties). */
    final boolean served;

    /** The command line's solver seats as written: a serve batch falls back to them when its command names none. */
    private final String cliSolverCombat;
    private final String cliSolverDiscard;
    private final String cliSolverMull;

    private BatchConfig(Properties p, boolean served, String[] args, BatchConfig cli) {
        this.served = served;
        this.cliSolverCombat = cli != null ? cli.cliSolverCombat : Job.str("solvercombat", "-1");
        this.cliSolverDiscard = cli != null ? cli.cliSolverDiscard : Job.str("solverdiscard", "-1");
        this.cliSolverMull = "-1";                     // the mulligan solver: a serve batch's (cmd "solvermull") only
        if (served) {
            games = Integer.parseInt(p.getProperty("games"));
            seed = Long.parseLong(p.getProperty("seed", "1"));
            weights = Paths.get(p.getProperty("weights"));
            corpus = Paths.get(p.getProperty("corpus"));
            forgeAi = p.getProperty("forgeai", "");
            stockSeats = p.getProperty("stockseats", "");
            weightsB = p.getProperty("weights_b", "");
            solverValue = p.getProperty("solvervalue", "");
            temp = Float.parseFloat(p.getProperty("temp", "1.0"));
            dealRepeat = Math.max(1, Integer.parseInt(p.getProperty("dealrepeat", "1")));
            rollout = Integer.parseInt(p.getProperty("rollout", "0"));
            resume = Boolean.parseBoolean(p.getProperty("resume", "false"));
            pairOffset = Math.max(0, Integer.parseInt(p.getProperty("pairoffset", "0")));
            dealIndicesSpec = p.getProperty("dealindices", "");
            rollTopK = Math.max(2, Integer.parseInt(p.getProperty("rolltopk", "3")));
            rollTrunc = Math.max(0, Integer.parseInt(p.getProperty("rolltrunc", "0")));
            rollAim = Math.max(0.0, Double.parseDouble(p.getProperty("rollaim", "0")));
            rollMinP = Float.parseFloat(p.getProperty("rollminp", "0.02"));
            rollSkipSpec = p.getProperty("rollskip", "mulligan");
            rollForceSpec = p.getProperty("rollforce", "");
            branchSrc = p.getProperty("branchsrc", "");
            branchPlan = p.getProperty("branchplan", "");
            rollDecidedW = Math.max(1e-6, Double.parseDouble(p.getProperty("rolldecidedw", "1.0")));
            rollDecidedV = Double.parseDouble(p.getProperty("rolldecidedv", "0.8"));
            rollDecidedPos = Double.parseDouble(p.getProperty("rolldecidedpos", "0.8"));
            forgeCombat = Integer.parseInt(p.getProperty("forgecombat", "-1"));
            forgeSpells = Integer.parseInt(p.getProperty("forgespells", "-1"));
            ablate = p.getProperty("ablate", "");
            ablateSeat = Integer.parseInt(p.getProperty("ablateseat", "-1"));
            graftP = Double.parseDouble(p.getProperty("graftp", "1.0"));
            solverCombat = Integer.parseInt(p.getProperty("solvercombat", cliSolverCombat));
            solverMull = Integer.parseInt(p.getProperty("solvermull", cliSolverMull));
            solverDiscard = Integer.parseInt(p.getProperty("solverdiscard", cliSolverDiscard));
            mullGate = Boolean.parseBoolean(p.getProperty("mullgate", "false"));
            mullHead = p.getProperty("mullhead", "");
            mullHeadSeat = Integer.parseInt(p.getProperty("mullheadseat", "-1"));
        } else {
            games = args.length > 2 ? Integer.parseInt(args[2]) : 1;
            seed = args.length > 3 ? Long.parseLong(args[3]) : 1L;
            weights = Paths.get(Pilot.file(Pilot.NET).isEmpty() ? "data/az/weights.bin" : Pilot.file(Pilot.NET));
            corpus = Paths.get(Job.str("corpus", "data/az/corpus"));
            forgeAi = Job.str("forgeai", "");
            stockSeats = Job.str("stockseats", "");
            weightsB = "";                              // a serve batch only (weights_b)
            solverValue = Job.str("solvervalue", "");
            temp = Float.parseFloat(Job.str("temp", "1.0"));
            dealRepeat = 1;                             // a serve batch only (dealrepeat)
            rollout = Job.i("rollout", 0);
            resume = false;                             // a serve batch only (resume)
            pairOffset = 0;                             // a serve batch only (pairoffset)
            dealIndicesSpec = "";                       // a serve batch only (dealindices)
            rollTopK = 3;                               // a serve batch only (rolltopk)
            rollTrunc = 0;                              // a serve batch only (rolltrunc)
            rollAim = 0.0;                              // a serve batch only (cmd "rollaim")
            rollMinP = 0.02f;                           // a serve batch only (rollminp)
            rollSkipSpec = Job.str("rollskip", "mulligan");
            rollForceSpec = "";                         // a serve batch only (rollforce)
            branchSrc = "";                             // branch pairs: a serve batch only
            branchPlan = "";
            rollDecidedW = 1.0;                         // decided-position weighting: a serve batch only
            rollDecidedV = 0.8;
            rollDecidedPos = 0.8;
            // grafts, the mulligan gate and the mulligan head are a serve batch's only: a one-shot run leaves those
            // statics as they are (these are not installed, and describe() leaves them out)
            forgeCombat = -1;
            forgeSpells = -1;
            ablate = "";
            ablateSeat = -1;
            graftP = 1.0;
            solverCombat = Integer.parseInt(cliSolverCombat);
            solverMull = Integer.parseInt(cliSolverMull);
            solverDiscard = Integer.parseInt(cliSolverDiscard);
            mullGate = false;
            mullHead = "";
            mullHeadSeat = -1;
        }
        rollK = Math.max(0, rollout);
        dealIndices = dealIndicesSpec.isEmpty() ? null
                : java.util.Arrays.stream(dealIndicesSpec.split(",")).map(String::trim).mapToInt(Integer::parseInt)
                .toArray();
        final java.util.Set<String> skip = new java.util.HashSet<>();
        for (final String s : rollSkipSpec.split(",")) {
            if (!s.trim().isEmpty()) {
                skip.add(s.trim());
            }
        }
        rollSkip = java.util.Collections.unmodifiableSet(skip);
        final java.util.Map<String, Double> force = new java.util.HashMap<>();
        for (final String s : rollForceSpec.split(",")) {
            final String[] kv = s.trim().split(":");
            if (kv.length == 2 && !kv[0].trim().isEmpty()) {
                force.put(kv[0].trim(), Math.max(1e-6, Double.parseDouble(kv[1].trim())));
            }
        }
        rollForce = java.util.Collections.unmodifiableMap(force);
        rollCombat = Job.i("rollcombat", 0);
        matrix = Paths.get(Pilot.cardMatrix());
        threads = Math.max(1, Job.i("threads", 1));
        warmup = Math.max(0, Job.i("warmup", 0));
        terminalCorpus = Job.str("terminalcorpus", "");
    }

    /** The one-shot batch: the deck/count/seed arguments and -D properties. */
    static BatchConfig cli(String[] args) {
        return new BatchConfig(null, false, args, null);
    }

    /** A serve batch: its cmd.properties, the command line's solver seats as the fallback. */
    static BatchConfig serve(Properties cmd, BatchConfig cli) {
        return new BatchConfig(cmd, true, null, cli);
    }

    /**
     * *** THE SOLVERS MUST BE SETTABLE ON THE DIRECT CLI PATH, NOT ONLY IN SERVE MODE. *** The solver seats are statics
     * of their classes; a one-shot run sets them from -D here, or every measurement taken through the harness plays a
     * different game than the loop (the loop's pilot defaults to both seats), with the absent "COMBAT SOLVER:" line as
     * the only tell.
     */
    void installCli() {
        CombatSolver.SEAT = solverCombat;
        HandSolver.DISCARD_SEAT = solverDiscard;
        HandSolver.MULL_SEAT = solverMull;
        if (CombatSolver.SEAT >= 0) {
            printCombatSolver();
        }
        if (HandSolver.MULL_SEAT >= 0 || HandSolver.DISCARD_SEAT >= 0) {
            System.out.printf("HAND SOLVER: mulligans for seat %d, discards for seat %d%n",
                    HandSolver.MULL_SEAT, HandSolver.DISCARD_SEAT);
        }
        if (CombatSolver.SEAT >= 0 && solverValue.isEmpty()) {
            System.out.println("NOTE: combat solver is ON but -Daz.solvervalue is empty, so it "
                    + "ranks with the seat's OWN net. The loop passes a separate value net.");
        }
    }

    /** A serve batch's statics (grafts, solver seats, mulligan head), their counters reset, and their lines. */
    void installServe(int batch) {
        ExternalController.FORGE_COMBAT_SEAT = forgeCombat;
        ExternalController.FORGE_SPELL_SEAT = forgeSpells;
        Ablation.install(ablate, ablateSeat);
        ExternalController.FORGE_GRAFT_P = graftP;
        CombatSolver.SEAT = solverCombat;
        CombatSolver.resetCounters();
        HandSolver.MULL_SEAT = solverMull;
        HandSolver.DISCARD_SEAT = solverDiscard;
        HandSolver.GATE_ONLY = mullGate;
        MulliganHead.SEAT = mullHeadSeat;
        MulliganHead.resetCounters();
        if (!mullHead.isEmpty() && MulliganHead.SEAT >= 0) {
            try {
                MulliganHead.ACTIVE = MulliganHead.load(Paths.get(mullHead));
            } catch (Exception e) {
                throw new IllegalStateException("could not load mulligan head " + mullHead, e);
            }
            System.out.println("MULLIGAN HEAD: decides mulligans for net seat " + MulliganHead.SEAT
                    + " (" + MulliganHead.ACTIVE.ckpt + ")");
        } else {
            MulliganHead.ACTIVE = null;
        }
        HandSolver.resetCounters();
        if (HandSolver.MULL_SEAT >= 0 || HandSolver.DISCARD_SEAT >= 0) {
            System.out.printf("HAND SOLVER: mulligans for seat %d, discards for seat %d (value net; "
                    + "-1 = off, 2 = both)%n", HandSolver.MULL_SEAT, HandSolver.DISCARD_SEAT);
        }
        if (CombatSolver.SEAT >= 0) {
            printCombatSolver();
        }
        if (ExternalController.FORGE_GRAFT_P < 1.0) {
            System.out.println("GRAFT P: Forge takes each grafted decision with p="
                    + ExternalController.FORGE_GRAFT_P);
        }
        if (ExternalController.FORGE_SPELL_SEAT >= 0) {
            System.out.println("SPELL GRAFT: Forge answers spell decisions for net seat "
                    + ExternalController.FORGE_SPELL_SEAT);
        }
        if (ExternalController.FORGE_COMBAT_SEAT >= 0) {
            System.out.println("COMBAT GRAFT: Forge declares combat for net seat "
                    + (ExternalController.FORGE_COMBAT_SEAT == 2 ? "0 AND 1"
                       : String.valueOf(ExternalController.FORGE_COMBAT_SEAT)));
        }
        System.out.printf("%n=== SERVE batch %d: %d games, seed %d, corpus %s ===%n", batch, games, seed, corpus);
    }

    /** The combat solver's two lines; tools/pilot_config.py compares them with every recorded pilot. */
    private static void printCombatSolver() {
        System.out.println("COMBAT SOLVER: declares combat for net seat "
                + (CombatSolver.SEAT == 2 ? "0 AND 1" : String.valueOf(CombatSolver.SEAT))
                + ", budget " + CombatSolver.BUDGET + " valuations/declaration");
        // tools/pilot_config.py compares this line with every recorded pilot (retired fragments: its RETIRED)
        System.out.println("COMBAT ROLL-FORWARD: max " + CombatRollout.MAX_PER_DECL
                + " per declaration"
                + (CombatSolver.ROLL_AUDIT ? ", AUDITED" : "")
                + ", approximate bounds up/down " + (CombatSolver.APPROX ? CombatSolver.boundsInfo() : "OFF"));
    }

    /** Every resolved setting of the batch on one line. */
    String describe() {
        return "BATCH CONFIG: " + (served ? "serve" : "cli") + " games=" + games + " seed=" + seed + " weights="
                + weights + " corpus=" + corpus + " forgeai=" + forgeAi + " stockseats=" + stockSeats + " weights_b=" + weightsB + " solvervalue="
                + solverValue + " temp=" + temp + " dealrepeat=" + dealRepeat + " pairoffset=" + pairOffset
                + " dealindices=" + dealIndicesSpec + " resume=" + resume + " rollout=" + rollK + " rolltopk=" + rollTopK
                + " rolltrunc=" + rollTrunc + " rollaim=" + rollAim + " rollminp=" + rollMinP + " rollskip=" + rollSkip
                + " rollforce=" + rollForce + " rolldecided=" + rollDecidedW + "/" + rollDecidedV + "/" + rollDecidedPos
                + " rollcombat=" + rollCombat + " branchsrc=" + branchSrc + " branchplan=" + branchPlan
                + " solvercombat=" + solverCombat + " solvermull=" + solverMull + " solverdiscard=" + solverDiscard
                + (served ? " forgecombat=" + forgeCombat + " forgespells=" + forgeSpells + " ablate=" + ablate + " ablateseat=" + ablateSeat + " graftp=" + graftP
                + " mullgate=" + mullGate + " mullhead=" + mullHead + " mullheadseat=" + mullHeadSeat : "")
                + " matrix=" + matrix + " threads=" + threads + " warmup=" + warmup + " terminalcorpus="
                + terminalCorpus;
    }
}
