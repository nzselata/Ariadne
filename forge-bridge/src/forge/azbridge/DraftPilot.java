package forge.azbridge;

import forge.deck.CardPool;
import forge.deck.Deck;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * *** OUR PILOT IN DRAFTPLAY'S GAMES (gameplay plan, Phase 3a). *** Until now Forge's AI piloted every draft-loop
 * game, so the drafter learned "cards Forge plays well" (Fireball #56 vs Forge's #9). With a pilot (-Daz.pilot) the
 * agent seats are played by its net -- GREEDY (T=0), with the combat solver ranking combat by its solver value net
 * and its mulligan head owning mulligans and bottoms -- exactly the assembly SelfPlay runs. Forge seats (1v7 / 7v1) keep Forge's AI: a seat is Forge's iff forgeAi[seat].
 *
 * <p>Greedy keeps every game a function of its seed, which paired replays (DraftRollout, DraftPlay --loaddecks) need. One
 * NetAgent per game thread (its projection memo stays warm across games), bound as that thread's decider before
 * the game thread exists, so the game thread inherits it -- SelfPlay's pattern. The weights load once per
 * generation: a serve JVM keeps no stale net across a weights change.
 */
final class DraftPilot {

    final Net net;
    final Net solverValue;
    final CardTable cards;
    final String describe;
    private final ThreadLocal<NetAgent> agents = new ThreadLocal<>();

    private DraftPilot(Net net, Net solverValue, CardTable cards, String describe) {
        this.net = net;
        this.solverValue = solverValue;
        this.cards = cards;
        this.describe = describe;
    }

    /** The pilot these flags name, or null (Forge's AI pilots every seat, as before). */
    /** The card index path {@link #prepareCardIndex} loaded, or null before it has. */
    private static String indexLoaded;

    /**
     * The card index every net reads (Pilot.cardIndex), and -Daz.cardsets's kept matrix rows, both set before any
     * matrix is loaded; returns the index's matrix signature. Once per index path: a Forge-hosted draft loads its
     * drafter's matrix before the first game loads the pilot's, and both must keep the same rows of the same index.
     */
    static synchronized String prepareCardIndex() throws java.io.IOException {
        final String path = Pilot.cardIndex();
        if (!path.equals(indexLoaded)) {
            ZoneEncode.loadCardIndex(Paths.get(path));
            final String sets = Job.str("cardsets", "");
            if (!sets.isEmpty()) {
                CardMatrix.KEEP = keepRows(sets);
                System.out.println("CARD SUBSET: " + CardMatrix.KEEP.length + " matrix rows kept, the cards of " + sets);
            }
            indexLoaded = path;
        }
        return ZoneEncode.matrixSig();
    }

    /**
     * The pilot's mulligan head made the active one (MulliganHead.ACTIVE is static: an app hosting two
     * pilots calls this again when it switches, and the head is loaded once per path); returns the path, "" for none.
     */
    static String applyMulliganHead() throws Exception {
        final String mh = Pilot.file(Pilot.MULL_HEAD);
        if (!mh.isEmpty()) {
            MulliganHead.ACTIVE = MulliganHead.load(Paths.get(mh));
            MulliganHead.SEAT = 2;
        } else {
            MulliganHead.ACTIVE = null;
            MulliganHead.SEAT = -1;
        }
        return mh;
    }

    static DraftPilot load() throws Exception {
        // read at load, not once per JVM: an app hosting two pilots loads each under its own (AppProfile)
        final String weights = Pilot.file(Pilot.NET);
        if (weights.isEmpty()) {
            return null;
        }
        final String indexSig = prepareCardIndex();
        final Path matrix = Paths.get(Pilot.cardMatrix());
        final Net net = Net.load(Paths.get(weights), matrix, CorpusFormat.layoutHash(), indexSig);
        final String sv = Pilot.file(Pilot.SOLVER_VALUE);
        final Net solverValue = sv.isEmpty() ? null : SelfPlay.loadSolverValueNet(Paths.get(sv), matrix, indexSig);
        // The solver and the head are keyed by SEAT and read from statics; "both seats" is safe in a mixed game
        // because a Forge-AI seat returns to Forge before either is consulted (ExternalController.declareAttackers
        // / declareBlockersOnce / azMulliganKeepHand, and the tuck's !isForgeAiSession guard).
        CombatSolver.SEAT = 2;
        // Discards by the value net too, as in rnad_loop training (--solver-discard): the policy cannot imitate them.
        HandSolver.DISCARD_SEAT = 2;
        final String mh = applyMulliganHead();
        final String d = String.format("PILOT: %s (greedy), solver %s discard %s value %s, mulligan head %s", weights,
                CombatSolver.SEAT >= 0 ? "on" : "OFF", HandSolver.DISCARD_SEAT >= 0 ? "on" : "OFF",
                sv.isEmpty() ? "own net" : sv, mh.isEmpty() ? "OFF" : mh);
        System.out.println(d);
        // The resolved combat settings, not the intended ones: a default-on switch is invisible in the launch line.
        System.out.println("PILOT COMBAT: roll-forward max " + CombatRollout.MAX_PER_DECL + " per declaration");
        return new DraftPilot(net, solverValue, new CardTable(indexSig), d);
    }

    /**
     * -Daz.cardsets=M10,M11,...: the matrix rows of every card Forge lists in those editions (basic lands included,
     * since the editions print them) plus the pad row. Read from Forge's own edition files and resolved through the
     * encoder's name index, so a kept row is exactly the row the encoder will ask for. A card outside these sets reads
     * as unknown and is counted (CardMatrix.DROPPED_HITS), never silently.
     */
    static int[] keepRows(String sets) {
        final java.util.TreeSet<Integer> rows = new java.util.TreeSet<>();
        rows.add(ZoneEncode.padIdx());
        for (final String code : sets.split(",")) {
            final forge.card.CardEdition ed = forge.StaticData.instance().getEditions().get(code.trim());
            if (ed == null) {
                throw new IllegalArgumentException("-Daz.cardsets names " + code + ", which Forge has no edition for");
            }
            for (final forge.card.CardEdition.EditionEntry e : ed.getAllCardsInSet()) {
                final int r = ZoneEncode.indexOf(e.name());
                if (r != ZoneEncode.padIdx()) {
                    rows.add(r);
                }
            }
        }
        return rows.stream().mapToInt(Integer::intValue).toArray();
    }

    NetAgent agent(Deck d0, Deck d1) {
        NetAgent a = agents.get();
        if (a == null) {
            a = new NetAgent(new Net[]{net, net}, new CardPool[]{d0.getMain(), d1.getMain()},
                    Thread.currentThread().getId(), 0f, null, cards);
            if (solverValue != null) {
                a.valuer().setSolverValueNet(solverValue);
            }
            agents.set(a);
        }
        return a;
    }

    /**
     * A fresh agent for one game Forge itself hosts (ForgeHost): the same assembly as {@link #agent}, but bound to no
     * thread, because Forge creates and runs that game's thread and the controller is handed its decider directly.
     */
    NetAgent newAgent(CardPool[] pools) {
        final NetAgent a = new NetAgent(new Net[]{net, net}, pools, Thread.currentThread().getId(), 0f, null, cards);
        if (solverValue != null) {
            a.valuer().setSolverValueNet(solverValue);
        }
        return a;
    }

    /** Start a game on this thread: the pilot on every seat not given to Forge. The caller awaits and closes it. */
    GameSession start(String id, Deck d0, Deck d1, boolean[] forgeAi, long seed, List<String> slots0,
                      List<String> slots1) throws Exception {
        final NetAgent a = agent(d0, d1);
        a.setPools(new CardPool[]{d0.getMain(), d1.getMain()});
        ExternalController.setDefaultDecider(a);            // before the game thread exists: it inherits this
        final GameSession s = slots0 != null || slots1 != null
                ? GameSession.create(id, d0, d1, forgeAi, seed, slots0, slots1)
                : GameSession.create(id, d0, d1, forgeAi, seed);
        a.beginGame(s);
        return s;
    }

    /** This thread's agent's decisions in its last game: {seat, turn} and value, for a graded advantage. */
    float[][] lastDecisions() {
        final NetAgent a = agents.get();
        if (a == null) {
            return new float[0][];
        }
        final List<NetAgent.Decision> ds = a.decisions();
        final float[][] out = new float[ds.size()][];
        for (int i = 0; i < ds.size(); i++) {
            final NetAgent.Decision d = ds.get(i);
            out[i] = new float[]{d.seat, d.turn, d.value};
        }
        return out;
    }

    /**
     * The gameplay trainer's label rule (train_rollout --tail-v): the seat's value at its first decision on or after
     * {@code turn}; if the game ended before that, the seat's LAST recorded value when {@code tail} -- passed only
     * for pairs whose outcome did not flip, where the shared result would cancel to 0 -- else the result.
     */
    static double valueAtTail(float[][] dec, int seat, int turn, int winner, boolean tail) {
        float[] last = null;
        for (float[] d : dec) {
            if ((int) d[0] == seat) {
                if ((int) d[1] >= turn) {
                    return d[2];
                }
                last = d;
            }
        }
        if (tail && last != null) {
            return last[2];
        }
        return SelfPlay.scoreFor(winner, seat);
    }
}
