package forge.azbridge;

import forge.game.Game;
import forge.game.player.Player;

import java.util.Random;

/**
 * -Daz.branchturn: replay one deal many times, identical until turn N and independent after it.
 *
 * <h2>What this measures</h2>
 * The NOISE FLOOR on a value estimate. Every AUC and MSE quoted for the value head is measured
 * against a single realised outcome, so none of them says how much of the residual is the head being
 * wrong and how much is a game that had not been decided yet. The best any evaluator can do from a
 * state is name the probability that state wins; the outcome still lands +1 or -1 around it. Playing
 * one state forward many times estimates that probability directly, and the spread around it is the
 * part no evaluator can remove.
 *
 * <h2>Why it can be done without a snapshot</h2>
 * A game here is a deterministic function of its seed: {@code MyRandom} is patched to an
 * InheritableThreadLocal that {@code GameSession.startMatch} seeds per game, so two games with the
 * same deal and seed play identically, on any thread. So N replays of one deal need no clone and no
 * resume -- run the deal N times and DIVERGE it at turn N by reshuffling both libraries and
 * reseeding the generator. Everything before the branch is bit-identical by construction; everything
 * after is an independent future.
 *
 * <p>The alternative was {@code GameSnapshot} plus a restore path, which is the machinery search
 * used and which was deleted with it. This needs neither.
 *
 * <h2>*** THE BRANCH RESEEDS THE AI, NOT ONLY THE DECK. ***</h2>
 * Forge's AI is stochastic -- 26 {@code MyRandom} calls in the core controllers, including the
 * randomised threshold inside {@code ComputerUtilCombat.lifeInDanger} that gates every blocking
 * pass. A branch that reshuffled libraries but kept the generator would hold the AI's coin flips
 * fixed and measure only draw variance, understating the floor. Both are future randomness and both
 * are branched.
 *
 * <h2>What it does NOT do</h2>
 * It does not change cards already in hand or on the battlefield. "Different draws past turn N"
 * means the library order from that point, which is the randomness a player at turn N genuinely
 * cannot see -- the hand they hold is part of the state being evaluated, not part of the future.
 */
public final class Branch {

    // PUBLIC because the hook site is forge.game.phase.PhaseHandler, a different package.

    /** Turn at which to diverge. 0 disables everything here. */
    public static final int TURN = Job.i("branchturn", 0);

    /**
     * Which deal every game in the batch replays. With branching on, game index selects the ROLLOUT
     * rather than the deal -- otherwise each game would be a different deal and there would be
     * nothing to average over.
     */
    public static final int DEAL = 0;

    /**
     * Rollouts per deal. The game index splits into {@code deal = DEAL + gi / ROLLOUTS} and
     * {@code rollout = gi % ROLLOUTS}, so ONE batch sweeps many deals at one branch turn.
     *
     * <p>It is a batch layout rather than a loop outside because TURN and DEAL are read once at
     * class load: a JVM is pinned to one branch turn, and 40 deals x 5 turns as separate launches
     * would pay Forge's ~11 s card-database startup 200 times for 18 minutes of actual play.
     */
    public static final int ROLLOUTS = 1;

    /**
     * Per-game rollout seed, set by {@link SelfPlay} before the game starts. InheritableThreadLocal
     * for the same reason {@code MyRandom} is: the harness thread sets it and the game thread that
     * actually branches is its child.
     */
    private static final ThreadLocal<long[]> STATE = new InheritableThreadLocal<>() {
        @Override
        protected long[] initialValue() {
            return new long[]{-1L, 0L, 0L, -1L};  // [rollout seed, already branched, armed turn, deviating seat]
        }
    };

    private Branch() {
    }

    public static boolean enabled() {
        return TURN > 0;
    }

    /** Called once per game, before it starts. */
    public static void beginGame(long rolloutSeed) {
        STATE.set(new long[]{rolloutSeed, 0L, 0L, -1L});
    }

    /**
     * *** A PER-GAME BRANCH POINT: the turn after a deviation. *** Called by NetAgent when a branch-pair replay takes
     * its deviation (tools/branch_pairs.py): the game will branch at the start of the NEXT turn, re-determinised from
     * {@code devSeat}'s point of view (see {@link #redeterminise}). Mutates the per-game array in place, because the
     * deviation is taken on the game thread and the array was set by the harness thread that created it.
     */
    public static void armAt(int turn, int devSeat) {
        final long[] st = STATE.get();
        if (st[0] < 0 || st[2] != 0L) {
            return;
        }
        st[2] = turn;
        st[3] = devSeat;
    }

    /**
     * Called from the patched {@code PhaseHandler} immediately after {@code turn++}.
     *
     * <p>Fires at most once per game. Reshuffles each player's library and reseeds the AI's
     * generator from the rollout seed, so every rollout of a deal shares one history and takes an
     * independent future.
     */
    public static void maybeBranch(Game game, int turn) {
        final long[] st = STATE.get();
        if (st[0] >= 0 && st[1] == 0L && st[2] > 0L && turn == st[2]) {
            st[1] = 1L;
            redeterminise(game, (int) st[3], st[0]);
            return;
        }
        if (TURN <= 0 || turn != TURN) {
            return;
        }
        if (st[0] < 0 || st[1] != 0L) {
            return;
        }
        st[1] = 1L;
        // A distinct stream per player, derived from the rollout seed, so the two libraries are not
        // permutations of one shared sequence -- that would correlate the two players' futures.
        int i = 0;
        for (Player p : game.getPlayers()) {
            LibraryOrder.shuffle(p, new Random(st[0] * 1_000_003L + 17L * (i++)));
        }
        forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(st[0] * 7_919L + 101L));
        if (AzFlags.on("branchlog")) {
            System.out.printf("[branch] turn %d, rollout %d%n", turn, st[0]);
        }
    }

    /**
     * *** RE-DETERMINISE: SAMPLE WHAT THE DEVIATING SEAT CANNOT SEE. *** Its own hand is part of the state; its
     * library ORDER is not, and neither are the opponent's hand or library order. So its library is shuffled, the
     * opponent's hand goes back into the opponent's library, that pool is shuffled and the same number of cards is
     * dealt back, and the generator (the AIs' coin flips too, see the class comment) is reseeded. With the same
     * {@code seed} for both arms of a pair, each branch k is one shared future the two actions are compared in.
     */
    static void redeterminise(Game game, int devSeat, long seed) {
        final java.util.List<Player> players = game.getRegisteredPlayers();
        for (int i = 0; i < players.size(); i++) {
            final Player p = players.get(i);
            final Random rng = new Random(seed * 1_000_003L + 17L * i + 5L);
            if (i == devSeat) {
                LibraryOrder.shuffle(p, rng);
            } else {
                final int n = LibraryOrder.returnHandToLibrary(p);
                LibraryOrder.shuffle(p, rng);
                LibraryOrder.dealToHand(p, n);
            }
        }
        forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(seed * 7_919L + 101L));
        REDETERMINISED.incrementAndGet();
    }

    public static final java.util.concurrent.atomic.AtomicLong REDETERMINISED = new java.util.concurrent.atomic.AtomicLong();
}
