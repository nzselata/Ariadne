package forge.azbridge;

import java.util.List;
import java.util.Map;
import java.util.Random;

import forge.deck.CardPool;
import forge.game.Game;
import forge.game.player.Player;

/**
 * The policy, playing. Encodes the state, scores every legal option, samples one.
 *
 * <p>*** THIS IS THE ACTOR THE WHOLE PORT EXISTS FOR. ***
 * It answers on the GAME THREAD through {@link ExternalController.InProcessDecider} -- no HTTP, no
 * parking, no quiescence, no drain buffer. Under the bridge each decision paid an HTTP handshake,
 * and every recorder bug found in its last weeks was an artifact of that boundary.
 *
 * <h2>mu IS RECORDED, AND IT IS NOT OPTIONAL</h2>
 * v-trace's importance ratio is {@code pi/mu}, where mu is the probability the BEHAVIOUR policy
 * gave the action actually taken. It is not recoverable after the fact: two agents can offer the
 * same candidates and pick the same action while assigning it wildly different probabilities. So
 * the sampling distribution is captured at the moment of sampling, and
 * {@link Decision#mu} is what the corpus stores.
 *
 * <h2>SAMPLED, NOT ARGMAX</h2>
 * R-NaD is self-play over the LEARNING policy and v-trace assumes actions came from a distribution
 * it can evaluate. An argmax actor has no mu worth the name, and a corpus generated from one cannot
 * be corrected -- which is the same reason Forge's heuristic AI cannot be an R-NaD behaviour policy
 * however convenient it is as a baseline.
 */
final class NetAgent implements ExternalController.InProcessDecider {

    /** One recorded decision. The corpus writer's input. */
    static final class Decision {
        int seat;
        String type;
        int nCandidates;
        int chosen;              // index into the option list, NOT a move id
        int moveId;              // the ACTION taken: what a fast-prefix replay checks it is re-applying
        float mu;                // behaviour probability of the chosen action
        int turn;
        float value;             // the value head, for diagnostics
        /** The solver that made this pick instead of the policy (lethal, trick, crack, precombat, aim), null when the
         *  policy's own ranking did. A rollout never deviates at a solver's pick under rollskip "solver": the
         *  policy's choice there is not what gets played, so a replay of it measures nothing the policy owns. */
        String solver;
        /** The cast veto (Fizzle) replaced the policy's pick with the next option down its ranking: the played option
         *  is not the policy's sample, so the corpus marks the row as a rule's (by_rule) and a sampled-exploration
         *  trainer gives it no policy update. Kept apart from `solver`, which also decides where rollouts deviate. */
        boolean vetoSub;
        float[] probs;           // the full policy, kept only in rollout mode (keepProbs)
        /** The hold candidates of this decision (HoldOptions): their indices, the cards they hold, whether each holds its
         *  card's spell (not an ability), and each one's window (HoldOptions.PASS_TURN for pass the turn); null if none. */
        int[] holdIdx;
        String[] holdNames;
        boolean[] holdSpell;
        int[] holdWindow;
        /** What the pick cast, for the hold curriculum: the card's name and spell vs ability (null: not a cast of a card or
         *  an ability -- a pass, a land, a hold). */
        String castName;
        /** -Daz.rolleot: at the opponent's end step where we passed, the options that cast a card from our hand or crack a
         *  fetchland (the end-step curriculum's deviations); null otherwise. */
        int[] eotIdx;
        /** -Daz.rollidleall: where the pick was an idle cast ({@link NetAgent#idlePass}), the plain pass; null otherwise. */
        int[] idleIdx;
        /** -Daz.rollsweephold: where the pick cast a creature into our own sweeper ({@link NetAgent#sweepHold}), the
         *  policy's best option casting no creature; null otherwise. */
        int[] sweepIdx;
        /** -Daz.rollsweepnow: where a sweeper taking one of their creatures was castable and not picked
         *  ({@link NetAgent#sweepNow}), its best cast; null otherwise. */
        int[] sweepNowIdx;
        boolean castSpell;
        /** Aimed rollouts: the spell candidate whose resolved board the policy's value head rates at least the aim
         *  threshold above the pick's (-1 = none), and that gap. Set in base games only. */
        int aimAlt = -1;
        float aimGap;
        /** Every aim probe, BOTH judges whichever one aims (probed.tsv): each one's best spell and its gap over the
         *  pick (0 when it agrees with the pick, NaN when it could not value the pick or the solver net is absent). */
        boolean probed;
        int polBest = -1, solBest = -1;
        float polGap = Float.NaN, solGap = Float.NaN;
    }

    /**
     * *** A SINGLE-DEVIATION ROLLOUT REPLAY. *** Greedy everywhere except decision index {@code devT},
     * which plays {@code devAlt} instead of the argmax.
     *
     * <p>The replay re-plays the base game's deal with the same seed, and a game here is an exact
     * function of its seed, so every decision before {@code devT} must reproduce the base game's pick
     * and candidate count. Each is checked, and any mismatch marks the replay {@code diverged}: the
     * comparison "deviation vs greedy from the same state" is then not what was measured, and the
     * trainer drops it rather than learning from a different state's outcome.
     */
    /** -Daz.trace=divlog (DIAGNOSTIC, off by default): where a replay first left its base game, printed once per replay. */
    static final boolean DIV_LOG = AzFlags.on("divlog");
    /** -Daz.trace=divlog also prints every recorded decision with the game generator's draw count. */
    static final boolean DEC_LOG = DIV_LOG;

    private void divergedAt(ExternalController ctl, Rollout r, int idx, String type, List<ExternalDecisionOption> options,
                            int best) {
        if (!DIV_LOG || r.diverged) {
            return;
        }
        final Game g = ctl.getGame();
        final boolean known = idx < r.baseChosen.length;
        final int bn = known ? r.baseN[idx] : -1;
        final int bc = known ? r.baseChosen[idx] : -1;
        final int bm = known ? r.baseMove[idx] : -1;
        final StringBuilder sb = new StringBuilder();
        sb.append(String.format("REPLAY DIVERGED game %d at decision %d (dev_t %d) turn %d %s type %s seat %d: base n=%d "
                        + "pick=%d move=%d | replay n=%d best=%d%n", gameId(), idx, r.devT,
                g == null || g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn(),
                g == null || g.getPhaseHandler() == null ? "?" : g.getPhaseHandler().getPhase(), type, ctl.seatIndex(),
                bn, bc, bm, options.size(), best));
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            sb.append(String.format("    %s%d move %d %s%n", i == best ? "*" : " ", i, o.moveId,
                    o.isPass ? "(pass)" : o.description));
        }
        System.out.print(sb);
        System.out.flush();
    }

    private void decLine(String who, Game g, int seat, String type, List<ExternalDecisionOption> options, int pick) {
        final StringBuilder life = new StringBuilder();
        for (Player p : g.getRegisteredPlayers()) {
            life.append(p.getLife()).append('/').append(p.getCardsIn(forge.game.zone.ZoneType.Battlefield).size())
                    .append('/').append(p.getCardsIn(forge.game.zone.ZoneType.Hand).size()).append(' ');
        }
        if (DIV_LOG) {
            for (Player p : g.getRegisteredPlayers()) {
                final List<String> bf = new java.util.ArrayList<>();
                for (forge.game.card.Card c : p.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                    bf.add(c.getName() + "#" + c.getId() + (c.isAttachedToEntity() ? "@" + c.getEntityAttachedTo() : ""));
                }
                java.util.Collections.sort(bf);
                System.out.printf("BF %s game %d idx %d player %s: %s%n", who, gameId(), decisionIndex, p.getName(), bf);
                final List<String> hand = new java.util.ArrayList<>();
                for (forge.game.card.Card c : p.getCardsIn(forge.game.zone.ZoneType.Hand)) {
                    hand.add(c.getName() + "#" + c.getId());
                }
                java.util.Collections.sort(hand);
                final List<String> gy = new java.util.ArrayList<>();
                for (forge.game.card.Card c : p.getCardsIn(forge.game.zone.ZoneType.Graveyard)) {
                    gy.add(c.getName());
                }
                System.out.printf("HAND %s game %d idx %d player %s: %s | graveyard %s%n", who, gameId(), decisionIndex,
                        p.getName(), hand, gy);
                final List<String> links = new java.util.ArrayList<>();
                for (forge.game.card.Card c : p.getCardsIn(forge.game.zone.ZoneType.Exile)) {
                    links.add(c.getName() + "#" + c.getId() + " exiledWith=" + (c.getExiledWith() == null ? "-"
                            : c.getExiledWith().getName() + "#" + c.getExiledWith().getId()));
                }
                for (forge.game.card.Card c : p.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                    if (c.hasRemembered()) {
                        links.add(c.getName() + "#" + c.getId() + " remembers=" + c.getRemembered());
                    }
                    if (!c.getExiledCards().isEmpty()) {
                        links.add(c.getName() + "#" + c.getId() + " exiledCards=" + c.getExiledCards());
                    }
                }
                java.util.Collections.sort(links);
                System.out.printf("LINK %s game %d idx %d player %s: %s%n", who, gameId(), decisionIndex, p.getName(), links);
            }
        }
        System.out.printf("DEC %s game %d idx %d turn %d %s seat %d %s n=%d pick=%d draws=%d life/bf/hand %s| %s%n", who,
                gameId(), decisionIndex, g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn(),
                g.getPhaseHandler() == null ? "?" : g.getPhaseHandler().getPhase(), seat, type, options.size(), pick,
                forge.util.MyRandom.draws(), life, options.get(pick).isPass ? "(pass)" : options.get(pick).description);
    }

    static final class Rollout {
        final int devT;
        final int devAlt;
        final int[] baseChosen;
        final int[] baseN;
        final int[] baseMove;
        /** A COMBAT deviation instead of a policy one: take the solver's runner-up at this declaration (-1 = none). */
        int combatAt = -1;
        /** A branch-pair replay: arm {@link Branch} for the turn after the deviation (tools/branch_pairs.py). */
        boolean branchArm;
        /** The BASE arm of a combat branch pair: at {@code combatAt} take the solver's own pick, not the runner-up. */
        boolean combatBase;
        boolean diverged;
        /** The deviation's alternative was a cast that changes nothing (Fizzle): the base pick was played instead and
         *  the replay retires at its next decision -- a pair with nothing to measure, dropped like a diverged one but
         *  counted apart from divergence. */
        boolean vetoed;
        /** The alternative actually played when {@code devAlt} was vetoed (-1 = devAlt was played). */
        int altPlayed = -1;
        int deviatedAt = -1;
        /** Replay truncation (SelfPlay rolltrunc): once the deviation has been played and seat {@code truncSeat}
         *  decides at turn {@code truncTurn} or later, the graded label is fixed and the rest of the game is
         *  wasted -- {@code truncReached} tells the worker to retire it. MAX_VALUE = play to the end. */
        int truncTurn = Integer.MAX_VALUE;
        int truncSeat = -1;
        volatile boolean truncReached;
        /** The base game's combat declarations, {attack?1:0, options, chosen} per COUNTED declaration (see
         *  combatPiano). Null = none recorded: every declaration is solved. */
        int[][] baseCombat;
        /** The base game's attack declarations' other results (see {@link NetAgent#attackLog}); null = none recorded. */
        int[][] baseAttack;
        /** The base game's damage divisions (see {@link NetAgent#damageLog}); null = none recorded. */
        int[][] baseDamage;
        /** The base game's pre-combat lines (see {@link NetAgent#lineLog}); null = none recorded. */
        int[][] baseLine;
        /** The base game's staged pre-combat choices (see {@link NetAgent#stageLog}); null = none recorded. */
        int[][] baseStage;
        /** At the deviation, after the choice, LabelRedeal redeals what the deciding seat cannot see from this seed
         *  (a branch-pair replay: SelfPlay gives every role >= 100 one). 0 = no redeal. */
        long redealSeed;

        Rollout(int devT, int devAlt, int[] baseChosen, int[] baseN, int[] baseMove) {
            this.devT = devT;
            this.devAlt = devAlt;
            this.baseChosen = baseChosen;
            this.baseN = baseN;
            this.baseMove = baseMove;
        }
    }

    private Rollout rollout;
    private boolean keepProbs;

    /** null = plain play. Set before beginGame; it applies to this agent's next game. */
    void setRollout(Rollout r) {
        this.rollout = r;
    }

    /** -Daz.rollneedabil: this game is a base game to check before it plays (SelfPlay sets it per game). */
    private boolean dealFilter;
    private boolean dealChecked;
    /** The checked game offered no card for the end-step curriculum's abilities and was stopped at its first decision. */
    volatile boolean dealSkipped;

    /** Applies to this agent's next game: check its deal (base games under -Daz.rollneedabil), or not. */
    void setDealFilter(boolean on) {
        dealFilter = on;
        dealChecked = false;
        dealSkipped = false;
    }

    /**
     * Whether a deal can offer the end-step curriculum an ability (-Daz.rollneedabil): some player's opening hand or
     * next three library cards hold a nonland permanent card with an ability {@link #endStepCasts} would offer -- a
     * non-mana activated ability, not of a kind the end step leaves nothing to read ({@link #END_STEP_NOOP}), with no
     * sacrifice in its cost, not a loyalty ability and not sorcery-speed. The same test as the deviations, so a deal it
     * drops is one the curriculum could not have used from those cards.
     */
    static boolean dealOffersEndStepAbility(Game g) {
        for (Player p : g.getPlayers()) {
            final List<forge.game.card.Card> cards =
                    new java.util.ArrayList<>(p.getCardsIn(forge.game.zone.ZoneType.Hand));
            final List<forge.game.card.Card> lib =
                    new java.util.ArrayList<>(p.getCardsIn(forge.game.zone.ZoneType.Library));
            cards.addAll(lib.subList(0, Math.min(3, lib.size())));
            for (forge.game.card.Card c : cards) {
                if (c.isLand() || !c.isPermanent()) {
                    continue;
                }
                for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
                    if (sa.isActivatedAbility() && !sa.isManaAbility() && !sa.isPwAbility()
                            && !sa.hasParam("SorcerySpeed") && !END_STEP_NOOP.contains(sa.getApi()) && !sacrifices(sa)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    void keepProbs(boolean b) {
        this.keepProbs = b;
    }

    // *** ONE NET PER SEAT, so a generation can be played against another generation. ***
    // Ordinary self-play passes the same Net twice and nothing changes. An ARENA match passes two
    // different ones, which is the only way to ask whether the run is getting stronger: every
    // other number in the journal is a training metric, and a policy can sharpen, fit its critic
    // and converge to its anchor while getting no better -- or while CYCLING, beating its
    // predecessor and losing to its predecessor's predecessor. A fixed opponent cannot see that.
    //
    // Scratch is per seat too, not shared: it holds the encode/candidate working buffers, and two
    // nets have different shapes of nothing in common to reuse.
    private final Net[] netBySeat;
    private final Net.Scratch[] scratchBySeat;
    /** Every valuation of a state this agent or its solvers ask for (the policy net's value head, the judge's). */
    private final Valuer valuer;

    Valuer valuer() {
        return valuer;
    }
    // NOT final: under a round robin the deck pairing changes per game, and libIdx needs the
    // pools of the decks actually being played. Everything else here is deck-independent.
    private CardPool[] pools;                // by seat, for the library zones
    /**
     * The session for the game in progress. MUTABLE, so one agent -- and therefore ONE PROJECTION
     * MEMO -- spans every game of a deck pairing.
     *
     * <p>A fresh agent per game threw the memo away each time, and it showed: encode cost in real
     * play was several times the warm bench figure. The cache is valid across games
     * by construction (a card in a given state projects to the same vector in any game), so the
     * only thing a new game changes is which session answers "how many cards do I know".
     */
    private GameSession session;
    private final Random rng;
    private final float temperature;

    /** Optional: when present, every non-forced decision is recorded as it is made. */
    private final CorpusWriter writer;
    private final CardTable cards;
    /**
     * *** ENCODE SCRATCH, ALLOCATED ONCE. AN OBJECT YOU REUSE IS NEVER GARBAGE. ***
     *
     * <p>These are fixed-size and pure scratch, and were allocated fresh on EVERY decision -- a small
     * share of what a game allocates. Small on its own,
     * but it is garbage that never has to exist, and reused buffers are promoted once and then
     * cost the collector nothing -- which beats making collections cheaper.
     *
     * <p>Safe to hold per agent because an agent belongs to ONE worker thread, and safe to reuse
     * across decisions because nothing retains them: {@code CorpusWriter.addDecision} serialises
     * them into byte streams within the call, and {@code Decision} holds no arrays.
     *
     * <p>It matters more under {@code -Daz.threads=N} than the raw percentage suggests. N workers
     * share ONE heap, so every young collection is stop-the-world for ALL of them -- allocation
     * that used to cost one process a pause now costs N workers one each.
     *
     * <p>What an encode produces is not scratch: it is an {@link Encoding}, which owns its arrays.
     */
    private final int[] localZone = new int[ZoneEncode.NUM_ZONES * ZoneEncode.MAX_CARDS];
    private final int[] localLib = new int[ZoneEncode.NUM_LIB_ZONES * ZoneEncode.MAX_LIB_CARDS];

    /** Trace only: which part of which game this agent is deciding in. */
    String replayTag() {
        final Rollout rp = rollout;
        if (rp == null) {
            return "base d" + decisionIndex;
        }
        return (rp.deviatedAt < 0 && decisionIndex < rp.devT ? "replay-prefix" : "replay-free") + " d" + decisionIndex
                + "/dev" + rp.devT;
    }

    /** Prefix decisions of a replay that re-applied the base game's action instead of re-scoring it (the player piano
     *  in decide). */
    static final java.util.concurrent.atomic.AtomicLong FAST_PREFIX_SKIPS =
            new java.util.concurrent.atomic.AtomicLong();
    /** *** THE COMBAT HALF OF THE PLAYER PIANO. ***
     *  The policy piano above re-applies the base game's recorded move, but combat is declared by the SOLVER, which
     *  re-solved every declaration of a replay's prefix -- valuing every candidate board with the value net -- only
     *  to reach the answer the base game already recorded. The option index names the same plan in the base and
     *  the replay (identical enumeration from the same seed), so a prefix declaration takes the recorded index once
     *  its kind and option count match, and skips all valuation. Any mismatch marks the replay diverged and solves
     *  it, exactly as the policy piano does. Never at a combat deviation's own declaration, which needs the
     *  runner-up. */
    static final java.util.concurrent.atomic.AtomicLong COMBAT_PIANO_SKIPS =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong COMBAT_PIANO_MISMATCH =
            new java.util.concurrent.atomic.AtomicLong();

    // *** COMBAT IS A DEVIATION AXIS (memory combat-is-absent-from-the-deviations). ***
    // The combat solver -- not the policy -- declares attacks and blocks, so combat decisions are absent from the
    // corpus and the rollouts could never test one. That left the value head that RANKS combat trained only on the
    // outcomes of spell rows: it never saw a board from a plan the solver rejected, so it could not learn where its
    // own ranking was wrong. These count the solver's declarations per game, exactly as decisionIndex counts the
    // policy's, so a replay can be told "take your runner-up at declaration N" and the pair measures that one
    // ranking decision with the deal luck cancelled.
    int combatDecl;                       // declarations made so far in this game
    int combatDevAt = -1;                 // replay: deviate at this declaration (-1 = none)
    int combatAlt = -1;                   // replay: the option index to take instead
    boolean combatDeviated;               // replay: the deviation actually landed
    /** Replay: what the solver saw at the deviation, {attack?1:0, options, chosen, runnerUp, prefix diverged?1:0} --
     *  checked against the base's row, because a pair is a comparison only if both arms left the base game's own
     *  position. The prefix flag is taken HERE: the rollout's diverged flag keeps being set by every policy choice
     *  after the deviation, where the game is meant to differ. */
    int[] combatDevSeen;
    /** Base: {decl, attack?1:0, options, chosen, runnerUp, seat, turn} + {vChosen, vRunnerUp} per declaration. */
    final java.util.List<int[]> combatRows = new java.util.ArrayList<>();
    final java.util.List<float[]> combatVals = new java.util.ArrayList<>();
    /** Base: {attack?1:0, options, chosen} for EVERY counted declaration, in order -- what a replay's piano replays. */
    final java.util.List<int[]> combatLog = new java.util.ArrayList<>();

    /**
     * The solver asks which of its enumerated options to play, and this is where a replay overrides it.
     * Returns the option index to declare.
     */
    int combatChoice(boolean attack, int seat, int chosen, int runnerUp, float vChosen, float vRunnerUp,
                     int nOptions, int turn) {
        final int d = combatDecl++;
        final Rollout rp = rollout;
        if (rp != null && rp.combatAt == d && runnerUp >= 0 && runnerUp < nOptions) {
            final int take = rp.combatBase ? chosen : runnerUp;
            combatAlt = take;
            combatDevSeen = new int[]{attack ? 1 : 0, nOptions, chosen, runnerUp, rp.diverged ? 1 : 0};
            combatDeviated = true;                 // and the piano stops here: the game is a different game now
            if (rp.branchArm) {
                Branch.armAt(turn + 1, seat);
            }
            return take;
        }
        if (rp == null) {
            combatLog.add(new int[]{attack ? 1 : 0, nOptions, chosen});
        }
        if (rp == null && nOptions > 1 && runnerUp >= 0) {
            combatRows.add(new int[]{d, attack ? 1 : 0, nOptions, chosen, runnerUp, seat, turn});
            combatVals.add(new float[]{vChosen, vRunnerUp});
        }
        return chosen;
    }

    /** A new game on this agent: the declaration counter restarts with it. */
    /** Whether this declaration is inside a replay's piano prefix at all (a cheap test before any enumeration). */
    boolean combatPianoActive() {
        final Rollout rp = rollout;
        return rp != null && rp.baseCombat != null && !rp.diverged && rp.deviatedAt < 0
                && !combatDeviated && (rp.combatAt < 0 || combatDecl < rp.combatAt);
    }

    /**
     * The base game's choice at this COUNTED declaration (one with more than one option, as combatChoice counts
     * them), or -1 to solve it. On a match the declaration counter advances exactly as combatChoice would.
     */
    int combatPiano(boolean attack, int nOptions) {
        if (!combatPianoActive()) {
            return -1;
        }
        final Rollout rp = rollout;
        final int d = combatDecl;
        final int[] b = d < rp.baseCombat.length ? rp.baseCombat[d] : null;
        if (b == null || b[0] != (attack ? 1 : 0) || b[1] != nOptions || b[2] < 0 || b[2] >= nOptions) {
            if (DIV_LOG) {
                System.out.printf("REPLAY DIVERGED IN COMBAT game %d declaration %d: base %s n=%d pick=%d | "
                                + "replay %s n=%d%n", gameId(), d,
                        b == null ? "-" : (b[0] == 1 ? "attack" : "block"), b == null ? -1 : b[1], b == null ? -1 : b[2],
                        attack ? "attack" : "block", nOptions);
                System.out.flush();
            }
            rp.diverged = true;                    // solve it and play on; the pair is discarded
            COMBAT_PIANO_MISMATCH.incrementAndGet();
            return -1;
        }
        combatDecl++;
        COMBAT_PIANO_SKIPS.incrementAndGet();
        return b[2];
    }

    /**
     * *** WHAT AN ATTACK DECLARATION LEAVES BESIDES ITS ATTACKERS. *** The solver's valuation also answers the attack's
     * optional paid triggers (CombatSolver.optionPays, staged for confirmTrigger) and makes its crack-back plan, which
     * later picks follow. The piano declares without valuing, so the base records both per attack declaration and the
     * piano restores them: without the answers a replay's policy was asked a trigger its base never asked, and the
     * replay left its base game there. One row per attack declaration that reached the pick:
     * {decl, crack (-1 untouched, 0 none, 1 a plan), [turn, reserve, nCast, cast.., nAim, (id, target).., nHold,
     * hold..], nTriggers, (attacker id, pays?1:0)..}. Declarations are numbered as the solver reaches them outside a
     * dry search, which a base and its replay's prefix do at the same points.
     */
    final java.util.List<int[]> attackLog = new java.util.ArrayList<>();
    int attackDecl;

    /**
     * *** OUR DAMAGE DIVISION IS A COMBAT CHOICE TOO. *** CombatSolver.chooseDamage picks among an attacker's kill sets
     * by value, and a replay's prefix chose it again: on a near tie a value read from a memo the base had filled
     * differed in its last bits from a fresh one, the base's Sun Titan killed Skaab Ruinator and the replay's killed
     * Skinrender, and the replay left its base game. The base records {candidates, pick} per division it chose, in
     * order; the piano prefix takes the base's pick without valuing.
     */
    final java.util.List<int[]> damageLog = new java.util.ArrayList<>();

    /**
     * Base: {decision index, option (-1: nothing)} for every pre-combat line (PreCombat.Line) the game made. A replay's
     * prefix re-applies its base's picks without running the window, so it rebuilds each line from here at the same
     * decision: Bind then passes the same stops of our turn, and the decisions keep their indices.
     */
    final java.util.List<int[]> lineLog = new java.util.ArrayList<>();

    /**
     * Base: {decision index, host id, extra target count, extra targets...} for every pre-combat choice staged for a live
     * cast (PreCombat.stageChoices). A replay's prefix re-applies its base's picks without the windows, so it stages them
     * from here at the same decision: the cast then asks no target decision the base did not ask.
     */
    final java.util.List<int[]> stageLog = new java.util.ArrayList<>();

    /** A row: {decision, host, extras' count, the extras..., the line's X (-1: none)}. */
    void stageAt(int hostId, java.util.List<Integer> extras, int x) {
        final int[] r = new int[4 + extras.size()];
        r[0] = decisionIndex;
        r[1] = hostId;
        r[2] = extras.size();
        for (int i = 0; i < extras.size(); i++) {
            r[3 + i] = extras.get(i);
        }
        r[3 + extras.size()] = x;
        stageLog.add(r);
    }

    /** In a replay's prefix: the choices the base staged at this decision, staged again. */
    private void stageFromBase(ExternalController ctl) {
        final Rollout rp = rollout;
        if (rp == null || rp.baseStage == null) {
            return;
        }
        for (int[] x : rp.baseStage) {
            if (x[0] == decisionIndex) {
                final java.util.List<Integer> extras = new java.util.ArrayList<>();
                for (int i = 0; i < x[2]; i++) {
                    extras.add(x[3 + i]);
                }
                if (!extras.isEmpty()) {
                    ctl.stageCastTargets(x[1], extras);
                }
                // a row written before the line's X was logged ends at its extras
                if (x.length > 3 + x[2] && x[3 + x[2]] >= 0) {
                    ctl.stageLineX(x[1], x[3 + x[2]]);
                }
                stageLog.add(x.clone());
                return;
            }
        }
    }

    /** The window of this decision made a pre-combat line playing {@code option} (-1: nothing). */
    void lineAt(int option) {
        lineLog.add(new int[]{decisionIndex, option});
    }

    /** In a replay's prefix: the line the base game made at this decision, rebuilt without its search. */
    private void lineFromBase(ExternalController ctl, Game g, List<ExternalDecisionOption> options) {
        final Rollout rp = rollout;
        if (rp == null || rp.baseLine == null) {
            return;
        }
        for (int[] x : rp.baseLine) {
            if (x[0] == decisionIndex) {
                final int turn = g.getPhaseHandler().getTurn();
                if (x[1] < 0) {
                    ctl.preLine = new PreCombat.Line(turn, -1, -1, null, PreCombat.boardStamp(g));
                } else {
                    final forge.game.card.Card host = x[1] < options.size() && options.get(x[1]).sourceAbility != null
                            ? options.get(x[1]).sourceAbility.getHostCard() : null;
                    ctl.preLine = new PreCombat.Line(turn, x[1], host == null ? -1 : host.getId(), null, null);
                }
                lineLog.add(x.clone());
                return;
            }
        }
    }
    int damageDecl;
    static final java.util.concurrent.atomic.AtomicLong DAMAGE_PIANO_SKIPS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong DAMAGE_PIANO_MISMATCH = new java.util.concurrent.atomic.AtomicLong();

    /** In a replay's piano prefix, the base game's pick for this damage division of {@code nOptions} kill sets; else -1. */
    int damagePiano(int nOptions) {
        final Rollout rp = rollout;
        if (rp == null || rp.baseDamage == null || !combatPianoActive()) {
            return -1;
        }
        final int d = damageDecl++;
        final int[] b = d < rp.baseDamage.length ? rp.baseDamage[d] : null;
        if (b == null || b[0] != nOptions || b[1] < 0 || b[1] >= nOptions) {
            if (DIV_LOG) {
                System.out.printf("REPLAY DIVERGED IN COMBAT DAMAGE game %d division %d: base n=%d pick=%d | replay n=%d%n",
                        gameId(), d, b == null ? -1 : b[0], b == null ? -1 : b[1], nOptions);
                System.out.flush();
            }
            rp.diverged = true;
            DAMAGE_PIANO_MISMATCH.incrementAndGet();
            return -1;
        }
        DAMAGE_PIANO_SKIPS.incrementAndGet();
        return b[1];
    }

    /** A base game's damage division: recorded for its replays' prefixes. */
    void logDamage(int nOptions, int chosen) {
        if (rollout == null) {
            damageDecl++;
            damageLog.add(new int[]{nOptions, chosen});
        }
    }

    int nextAttackDecl() {
        return attackDecl++;
    }

    void logAttack(int decl, boolean cracked, CombatSolver.CrackPlan plan, Map<Integer, Boolean> triggers,
                   Map<Integer, Integer> sac, Map<Integer, Integer> xs, Map<Integer, Integer> aims) {
        if (rollout != null || decl < 0) {
            return;
        }
        final java.util.List<Integer> r = new java.util.ArrayList<>();
        r.add(decl);
        if (!cracked) {
            r.add(-1);
        } else if (plan == null) {
            r.add(0);
        } else {
            r.add(1);
            r.add(plan.turn);
            r.add(plan.reserve);
            r.add(plan.cast.size());
            r.addAll(plan.cast);
            r.add(plan.aim.size());
            for (int[] a : plan.aim) {
                r.add(a[0]);
                r.add(a[1]);
            }
            r.add(plan.hold.size());
            r.addAll(plan.hold);
        }
        final java.util.List<Integer> ids = new java.util.ArrayList<>(triggers.keySet());
        java.util.Collections.sort(ids);
        r.add(ids.size());
        for (int id : ids) {
            r.add(id);
            // paid: 1 + the X it is paid at (0 for a plain cost, so a plain trigger's row is 1 as it always was)
            r.add(triggers.get(id) ? 1 + (xs == null ? 0 : xs.getOrDefault(id, 0)) : 0);
        }
        // the attack triggers' targets, after the answers (a row written before they were kept ends here)
        final java.util.List<Integer> hosts = new java.util.ArrayList<>(aims == null ? java.util.Set.of() : aims.keySet());
        java.util.Collections.sort(hosts);
        r.add(hosts.size());
        for (int id : hosts) {
            r.add(id);
            r.add(aims.get(id));
        }
        // the sacrifices paid to attack triggers, attacker to fodder, after the targets (an older row ends before them)
        final java.util.List<Integer> payers = new java.util.ArrayList<>(sac == null ? java.util.Set.of() : sac.keySet());
        java.util.Collections.sort(payers);
        r.add(payers.size());
        for (int id : payers) {
            r.add(id);
            r.add(sac.get(id));
        }
        attackLog.add(r.stream().mapToInt(Integer::intValue).toArray());
    }

    /** A replay's piano: the base game's trigger answers and crack-back plan of attack declaration {@code decl}. */
    void restoreAttack(int decl, ExternalController ctl) {
        final Rollout rp = rollout;
        int[] row = null;
        if (rp != null && rp.baseAttack != null) {
            for (int[] x : rp.baseAttack) {
                if (x[0] == decl) {
                    row = x;
                    break;
                }
            }
        }
        if (row == null) {
            ctl.stageAttackTriggers(null, null);
            ctl.stageAttackTriggerTargets(null);
            return;
        }
        int i = 1;
        final int crack = row[i++];
        if (crack == 0) {
            ctl.solverMemo.crackPlan = null;
        } else if (crack == 1) {
            final CombatSolver.CrackPlan plan = new CombatSolver.CrackPlan(row[i++]);
            plan.reserve = row[i++];
            for (int n = row[i++]; n > 0; n--) {
                plan.cast.add(row[i++]);
            }
            for (int n = row[i++]; n > 0; n--) {
                plan.aim.add(new int[]{row[i++], row[i++]});
            }
            for (int n = row[i++]; n > 0; n--) {
                plan.hold.add(row[i++]);
            }
            ctl.solverMemo.crackPlan = plan;
        }
        final Map<Integer, Boolean> answers = new java.util.HashMap<>();
        final Map<Integer, Integer> xs = new java.util.HashMap<>();
        for (int n = row[i++]; n > 0; n--) {
            final int id = row[i++];
            final int v = row[i++];
            answers.put(id, v >= 1);
            if (v > 1) {
                xs.put(id, v - 1);
            }
        }
        ctl.stageAttackTriggers(answers, xs);
        final Map<Integer, Integer> aims = new java.util.HashMap<>();
        if (i < row.length) {
            for (int n = row[i++]; n > 0; n--) {
                aims.put(row[i++], row[i++]);
            }
        }
        ctl.stageAttackTriggerTargets(aims);
        final Map<Integer, Integer> sac = new java.util.HashMap<>();
        if (i < row.length) {
            for (int n = row[i++]; n > 0; n--) {
                sac.put(row[i++], row[i++]);
            }
        }
        ctl.stageAttackSacrifices(sac);
        ATTACK_RESTORED.incrementAndGet();
    }

    static final java.util.concurrent.atomic.AtomicLong ATTACK_RESTORED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A PROBE TOUCHES ONLY ITS COPY. *** Every target of {@code sa} is an object of {@code copy}; one that is not
     * would have the copy's resolution act on another game (Jace, Memory Adept's mill aimed at the live player milled the
     * live library, and the live game then went on with that card gone). Counted and named, with each game's id.
     */
    static boolean targetsIn(forge.game.spellability.SpellAbility sa, Game copy) {
        if (sa.getTargets() == null) {
            return true;
        }
        for (forge.game.GameObject o : sa.getTargets()) {
            final Game og = o instanceof forge.game.card.Card c ? c.getGame()
                    : o instanceof Player p ? p.getGame()
                    : o instanceof forge.game.spellability.SpellAbility s2 && s2.getHostCard() != null ? s2.getHostCard().getGame()
                    : copy;
            if (og != copy) {
                if (PROBE_FOREIGN_TARGET.incrementAndGet() <= 20) {
                    System.out.println("  [probe-foreign-target] " + sa + " -> " + o + " of game#" + (og == null ? -1 : og.getId())
                            + ", copy game#" + copy.getId() + ", host " + sa.getHostCard() + " of game#"
                            + (sa.getHostCard() == null || sa.getHostCard().getGame() == null ? -1 : sa.getHostCard().getGame().getId())
                            + ", root host of game#" + (sa.getRootAbility().getHostCard() == null ? -1
                            : sa.getRootAbility().getHostCard().getGame().getId()) + LogTag.where(copy));
                }
                return false;
            }
        }
        return true;
    }

    static final java.util.concurrent.atomic.AtomicLong PROBE_FOREIGN_TARGET = new java.util.concurrent.atomic.AtomicLong();

    /** Combat-only static modes: an effect holding one changes how creatures attack or block. */
    private static final java.util.Set<String> COMBAT_MODES = java.util.Set.of("CantBlock", "CantBlockBy", "CantAttack",
            "CantAttackUnless", "CantBlockUnless", "MustAttack", "MustBlock", "MinMaxBlocker", "AttackVigilance");

    /**
     * Does {@code sa} make a combat effect that ends with this turn, after this turn's combat (Fizzle.TEMP_COMMAND)?
     * An effect (ApiType.Effect, no Duration: until end of turn) whose statics change how creatures attack or block, or
     * change creatures (a Continuous static over creatures: Seismic Stomp's "can't block", a team pump made as an
     * effect). Once this turn's combat is over nothing can use it.
     */
    static boolean combatEffectSpent(Game g, forge.game.spellability.SpellAbility sa) {
        final forge.game.phase.PhaseType ph = g.getPhaseHandler().getPhase();
        if (sa == null || ph == null || !ph.isAfter(forge.game.phase.PhaseType.COMBAT_DECLARE_BLOCKERS)) {
            return false;
        }
        for (forge.game.spellability.SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final forge.game.card.Card host = x.getHostCard();
            if (x.getApi() != forge.game.ability.ApiType.Effect || x.hasParam("Duration") || host == null
                    || !x.hasParam("StaticAbilities")) {
                continue;
            }
            for (String nm : x.getParam("StaticAbilities").split(",")) {
                final String st = host.getSVar(nm.trim());
                final java.util.regex.Matcher m = java.util.regex.Pattern.compile("Mode\\$\\s*(\\w+)").matcher(st);
                final String mode = m.find() ? m.group(1) : "";
                if (COMBAT_MODES.contains(mode)
                        || "Continuous".equals(mode) && java.util.regex.Pattern.compile("Affected\\$\\s*Creature").matcher(st).find()) {
                    return true;
                }
            }
        }
        return false;
    }

    /** The untap step of an UntapRamp option, played on a probe's copy as the live pick plays it (UntapRamp.begin):
     *  each land's mana floated first if it is untapped, then the untap aimed at them all, resolved at once. */
    static boolean untapStep(Game copy, Player me, forge.game.spellability.SpellAbility untap,
                             List<forge.game.card.Card> lands, int[] floatColors) {
        for (int i = 0; i < lands.size(); i++) {
            final forge.game.card.Card land = lands.get(i);
            if (floatColors[i] >= 0 && !land.isTapped() && !PaymentExecutor.floatOne(copy, me, land, floatColors[i])) {
                return false;
            }
        }
        untap.setActivatingPlayer(me);
        ExternalController.resetAllTargets(untap);
        for (forge.game.card.Card land : lands) {
            untap.getTargets().add(land);
        }
        if (!forge.ai.ComputerUtil.playNoStack(me, untap, copy, false)) {
            return false;
        }
        for (forge.game.card.Card land : lands) {
            if (land.isTapped()) {
                return false;
            }
        }
        return true;
    }

    /** A step's lands as {@code find} maps them onto a copy, or null when one is missing there. */
    static List<forge.game.card.Card> stepLandsOn(UntapRamp.Step st,
            java.util.function.Function<forge.game.GameObject, forge.game.GameObject> find) {
        final List<forge.game.card.Card> out = new java.util.ArrayList<>();
        for (forge.game.card.Card l : st.lands()) {
            if (!(find.apply(l) instanceof forge.game.card.Card c)) {
                return null;
            }
            out.add(c);
        }
        return out;
    }

    /** The ids of a step's lands (on the copy) whose first activation the step floats: untapped, a colour to float. */
    static java.util.Set<Integer> stepFloats(UntapRamp.Step st, List<forge.game.card.Card> landsOnCopy) {
        final java.util.Set<Integer> out = new java.util.HashSet<>();
        for (int i = 0; landsOnCopy != null && i < landsOnCopy.size(); i++) {
            if (st.floatColors()[i] >= 0 && !landsOnCopy.get(i).isTapped()) {
                out.add(landsOnCopy.get(i).getId());
            }
        }
        return out;
    }

    void resetCombatDecl() {
        combatDecl = 0;
        attackDecl = 0;
        attackLog.clear();
        damageDecl = 0;
        damageLog.clear();
        lineLog.clear();
        stageLog.clear();
        combatDeviated = false;
        combatDevSeen = null;
        combatLog.clear();
        combatRows.clear();
        combatVals.clear();
    }

    /** The writer's id for the game this agent is currently playing. */
    private int gameId;

    /** Point the library encoder at this game's deck pairing. Call before beginGame. */
    void setPools(CardPool[] p) {
        this.pools = p;
    }

    /** This game's deck pool for a seat (a per-deck object, stable for the JVM: HandSolver keys on it). */
    CardPool pool(int seat) {
        return pools == null || seat < 0 || seat >= pools.length ? null : pools[seat];
    }

    int gameId() {
        return gameId;
    }
    private int decisionIndex;
    private final java.util.List<Integer> seatsThisGame = new java.util.ArrayList<>();

    private final java.util.List<Decision> decisions = new java.util.ArrayList<>();
    // *** THREE TIMERS, BECAUSE "NET" AND "ENCODER" ARE DIFFERENT ANSWERS. ***
    // The first version wrapped the ZoneEncode/StateEncoder calls and net.encode in ONE timer and
    // called the total "net". That is wrong and it flattered the network: reading the board out of
    // Forge's object graph is four separate walks plus allocation, and it is engine-side work. It
    // read several times the bench figure per decision while the memo was hitting nearly always,
    // which is what exposed it.
    private long encoderNanos;      // Forge object graph -> tensors
    private long netNanos;          // trunk forward
    private long scoreNanos;        // candidate scoring
    private int forcedWindows;
    /**
     * This many forced windows in a row, on either seat and within one turn, end the game as a loop draw
     * (GameSession.declareLoop). A real decision or a new turn starts the count over: a board where both seats only
     * pass across several turns is slow, not a loop, and a loop never advances the turn. Not final: the loop finder
     * raises it far above its own resolution cap, or the copies' loop guard (LoopGuard, same count) would end a loop
     * as a draw before the finder sees it.
     */
    static int LOOP_FORCED = 100;
    private int forcedRun;
    private int forcedRunTurn = -1;
    static final java.util.concurrent.atomic.AtomicLong LOOP_DRAWS = new java.util.concurrent.atomic.AtomicLong();
    /** This game's recurring decisions (LoopBreak). */
    private final LoopBreak loopBreak = new LoopBreak();

    NetAgent(Net net, CardPool[] pools, long seed, float temperature,
             CorpusWriter writer, CardTable cards) {
        this(new Net[]{net, net}, pools, seed, temperature, writer, cards);
    }

    NetAgent(Net[] netBySeat, CardPool[] pools, long seed, float temperature,
             CorpusWriter writer, CardTable cards) {
        this.netBySeat = netBySeat;
        // *** THE NET'S CANDIDATE WIDTH MUST BE THE ENCODER'S, AND NOTHING ELSE CHECKS IT. ***
        // scoreCandidate reads the first candFeatDim floats of the vector it is handed and ignores
        // the rest, so a net trained before a candidate-block change silently DROPS every slot
        // added since -- it scores plausibly, using a strictly smaller function than the one the
        // corpus recorded. The layout hash cannot catch this: it is derived from
        // `data/encoder_layout.txt`, which has no candidate section (Forge's ApiType enum is not
        // enumerable from Python, so CandidateFeatures owns that block). Refuse here instead.
        for (Net n : netBySeat) {
            if (n != null && n.candFeatDim != CandidateFeatures.DIM) {
                throw new IllegalStateException(
                        "weights were exported at cand_feat_dim " + n.candFeatDim + " but this "
                        + "build's encoder emits " + CandidateFeatures.DIM + ". Re-export the "
                        + "weights (tools/export_weights.py); do NOT play a net across a "
                        + "candidate-block change.");
            }
        }
        this.scratchBySeat = new Net.Scratch[netBySeat.length];
        for (int i = 0; i < netBySeat.length; i++) {
            // Same net on both seats in ordinary self-play: ONE scratch, because the projection
            // memo lives there and splitting it would halve the hit rate for nothing.
            // a seat with no net (a batch where no seat is the net's: SelfPlay loads none) has no scratch either
            this.scratchBySeat[i] = netBySeat[i] == null ? null
                    : (i > 0 && netBySeat[i] == netBySeat[0]) ? this.scratchBySeat[0] : netBySeat[i].scratch();
        }
        this.valuer = new Valuer(this, netBySeat, scratchBySeat);
        this.writer = writer;
        this.cards = cards;
        this.pools = pools;
        this.rng = new Random(seed);
        this.temperature = temperature;
    }

    /** The cards of each player's hand the other seat knows, this game (KnownHand). */
    private final KnownHand knownHand = new KnownHand();
    /** What each seat knows of the libraries' tops, as of its latest recorded decision (-Daz.topzones). */
    private final ZoneEncode.TopKnown[] topKnown = {ZoneEncode.TopKnown.NONE, ZoneEncode.TopKnown.NONE};

    /** Point the agent at the next game. The memo deliberately SURVIVES this. */
    /**
     * Per seat: the opponent-estimate this seat's LAST LIVE decision of the game read (card name -> expected unseen
     * copies; ZoneEncode.oppPool of that decision's library grid). Lookahead copies encode through the same code, so it
     * is taken in decide, right after the live encode, never from the encoder's last call. What a best-of-3 match
     * carries from one game into the next (SelfPlay -Daz.bo3); null until the seat decides.
     */
    @SuppressWarnings("unchecked")
    private final Map<String, Double>[] lastOppPool = new Map[2];

    Map<String, Double> lastOppPool(int seat) {
        return seat == 0 || seat == 1 ? lastOppPool[seat] : null;
    }

    /**
     * *** A RESTARTED GAME KEEPS COUNTING TURNS. *** Karn Liberated restarts the game (RestartGameEffect resets the
     * phase handler to turn 0), and rows recorded after it went back to turn 0 inside one game id: the corpus's order
     * check refused the whole batch, and the rollout labels, which match base and replay legs by turn, would have read
     * the wrong positions. The recorded turn is the phase handler's plus every turn played before a restart.
     */
    private int lastRawTurn = -1;
    private int turnOffset = 0;

    private int recordedTurn(Game g) {
        final int raw = g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn();
        if (raw >= 0 && raw < lastRawTurn) {
            turnOffset += lastRawTurn;
        }
        if (raw >= 0) {
            lastRawTurn = raw;
        }
        return raw < 0 ? raw : raw + turnOffset;
    }

    synchronized void beginGame(GameSession s) {
        this.session = s;
        this.lastRawTurn = -1;
        this.turnOffset = 0;
        this.lastOppPool[0] = null;
        this.lastOppPool[1] = null;
        this.knownHand.reset();
        this.loopBreak.reset();
        this.topKnown[0] = ZoneEncode.TopKnown.NONE;
        this.topKnown[1] = ZoneEncode.TopKnown.NONE;
        this.decisions.clear();
        this.decisionIndex = 0;
        this.seatsThisGame.clear();
        this.windowsOpened.clear();
        if (writer != null) {
            gameId = writer.beginGame();
        }
    }

    /** The seat of each recorded decision, in order -- the footer is written seat-relative. */
    int[] seats() {
        int[] out = new int[seatsThisGame.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = seatsThisGame.get(i);
        }
        return out;
    }

    String memoStats() {
        return netBySeat[0] == null ? "memo: no net (no seat is the net's)" : netBySeat[0].memoReport(scratchBySeat[0]);
    }

    List<Decision> decisions() {
        return decisions;
    }

    long encoderNanos() {
        return encoderNanos;
    }

    long netNanos() {
        return netNanos;
    }

    long scoreNanos() {
        return scoreNanos;
    }

    String stats() {
        return String.format("%d decisions (%d forced), encoder %.1f ms, net %.1f ms, score %.1f ms",
                decisions.size(), forcedWindows,
                encoderNanos / 1e6, netNanos / 1e6, scoreNanos / 1e6)
                + (windowsOpened.isEmpty() ? "" : " windows=" + String.join(",", windowsOpened));
    }

    /**
     * *** WHICH SEARCH WINDOWS THIS GAME OPENED, WHETHER OR NOT THE SEARCH IS ON. *** A window marks itself when it has
     * a candidate (RespondSearch, Ambush, PreCombat, OppPreCombat), its search on or off; off, it does nothing else, so
     * the game is played exactly as it would be. Printed with the game's stats ("windows="): a deal whose games opened
     * none of a search's windows plays identically with that search on, so an eval of the search replays only the
     * deals that did (tools/eval_vs_forge --window-deals).
     */
    private final java.util.TreeSet<String> windowsOpened = new java.util.TreeSet<>();

    void windowOpened(String name) {
        windowsOpened.add(name);
    }

    /** The policy's logits over the options of this agent's last scored decision, and the move it played (Hints). */
    volatile float[] lastLogits;
    volatile int lastChosenMove;

    @Override
    public int decide(ExternalController ctl, String type, String prompt,
                      List<ExternalDecisionOption> options) {
        return valuer.deciding(ctl.seatIndex(), () -> decideInternal(ctl, type, prompt, options));
    }

    private int decideInternal(ExternalController ctl, String type, String prompt,
                               List<ExternalDecisionOption> options) {
        // *** A TRUNCATED REPLAY STOPS ITSELF. *** Its last row is written before truncReached is set, and the worker
        // flushes the game once it sees the flag; this thread must write nothing after that, or a row half-written
        // while the worker flushes lands in the corpus as a partial row and misaligns every column after it. Checking
        // the worker's retirement is not enough: this thread can be past that check when it happens.
        if (rollout != null && rollout.vetoed) {
            rollout.truncReached = true;           // set here, before this decision writes anything (see above)
        }
        if (rollout != null && rollout.truncReached) {
            throw new RetiredGameException();
        }
        final Game g = ctl.getGame();
        final int seat = ctl.seatIndex();
        if (g == null || seat < 0 || options.isEmpty()) {
            return options.isEmpty() ? 0 : options.get(0).moveId;
        }
        // -Daz.rollneedabil: a base game whose deal cannot offer the end-step curriculum an ability stops here, at its
        // first decision, before it records anything (SelfPlay counts it, the writer discards it, no replay follows)
        if (dealFilter && !dealChecked) {
            dealChecked = true;
            if (!dealOffersEndStepAbility(g)) {
                dealSkipped = true;
                g.setGameOver(forge.game.GameEndReason.Draw);
                throw new RetiredGameException();
            }
        }
        // Before any shortcut, so a replay's prefix records the same evidence its base game did (OppEstimate.observe).
        if (OppEstimate.ON && ctl.getPlayer() != null) {
            for (Player o : ctl.getPlayer().getOpponents()) {
                OppEstimate.observe(g, o);
            }
        }
        // *** KNOWN HAND: AT EVERY DECISION A CORPUS RECORDS, BEFORE ANY SHORTCUT. *** A replay's fast prefix must build
        // the knowledge its base game built, and a forced window (one option) is no row, so it is no update either:
        // the tracker steps exactly where tools/known_hand.py steps over a corpus.
        if (options.size() > 1) {
            knownHand.update(g, seat, type);
            if (ZoneEncode.TOP_ZONES && seat >= 0 && seat < 2 && session != null) {
                topKnown[seat] = ZoneEncode.TopKnown.of(g, seat, session.knownLibraryTop(seat));
            }
            if (rollout == null) {
                CreatureProbe.maybe(this, g, seat, type, decisionIndex);   // the creatureprobe trace: base games only
            }
        }
        final StateProbe probe = StateProbe.ACTIVE;
        if (probe != null) {
            probe.onDecision(this, g, seat, type, options);
            final int forcedPick = probe.forced(this, options);
            if (forcedPick >= 0) {
                if (options.get(forcedPick).holdWindow >= 0) {
                    HoldOptions.chose(ctl, options.get(forcedPick));   // a forced hold is planned as a chosen one is
                }
                return options.get(forcedPick).moveId;
            }
            if (AzFlags.on("probefizzle") && "spell".equals(type)) {
                // A state probe's readout of the fizzle check on EVERY cast offered, not only the one the net picks.
                for (int i = 0; i < options.size(); i++) {
                    if (!isSpell(options.get(i))) {
                        continue;
                    }
                    final boolean veto = fizzles(ctl, g, seat, type, options, i, true);
                    final String[] fz = LAST_FIZZLE.get();
                    System.out.println("  PROBE FIZZLE " + options.get(i).description + ": " + (veto ? "VETO"
                            : fz == null ? "not checked" : !"judged".equals(fz[1]) ? "not judged (" + fz[1] + ")"
                            : "keep: " + fz[0]) + (fz == null || fz[2] == null ? "" : " || " + fz[2]));
                }
            }
        }
        // *** THE PREFIX OF A REPLAY IS A PLAYER PIANO. ***
        // A rollout replay reproduces its base game up to the deviation. It used to do that by ENCODING the state
        // and running the net at every prefix decision, only to check that its argmax equalled the base's choice --
        // a large share of a replay's decisions at a large share of a decision's cost, and it recorded rows the
        // trainer never reads (the policy loss uses ONE row per replay, the deviation itself; value and keep-KL rows
        // come from base games). Re-applying the base's action is the same game for a fraction of the work. The
        // guarantee is kept by checking the base's recorded MOVE ID, not just the option count: a differently
        // ordered option list with the same size would otherwise apply a different action silently.
        final Rollout rp = rollout;
        // NOT after a combat deviation: from there this is a different game, and re-applying the base's recorded
        // action would force it down a line that no longer exists. The option-count and move-id guards below would
        // usually catch that, but "usually" is not a guarantee worth taking on a training corpus.
        if (!combatDeviated && rp != null && rp.deviatedAt < 0 && !rp.diverged && decisionIndex < rp.devT
                && decisionIndex < rp.baseChosen.length && options.size() > 1) {
            final int bi = rp.baseChosen[decisionIndex];
            if (options.size() == rp.baseN[decisionIndex] && bi >= 0 && bi < options.size()
                    && options.get(bi).moveId == rp.baseMove[decisionIndex]) {
                FAST_PREFIX_SKIPS.incrementAndGet();
                if ("spell".equals(type) && !ctl.holdPlans.isEmpty()) {
                    HoldOptions.takeDue(ctl, g);                  // the plans' lifecycle, as the base game ran it
                }
                if (options.get(bi).holdWindow >= 0) {
                    HoldOptions.chose(ctl, options.get(bi));     // the base game's plan, so the replay keeps it too
                }
                if ("spell".equals(type)) {
                    lineFromBase(ctl, g, options);               // the base game's pre-combat line, so Bind keeps it too
                    stageFromBase(ctl);                          // and what its window staged for the cast
                }
                // *** AN UNTAP STEP'S LIFECYCLE, AS THE BASE GAME RAN IT. *** The base made these picks by the rule
                // (UntapRamp.pick); the prefix re-applies the recorded action without running it, so the rule runs
                // here to keep the plan's state, and must agree with what the base recorded.
                if ("spell".equals(type) && ctl.untapPending != null) {
                    final int ur = UntapRamp.pick(ctl, g, options);
                    if (ur >= 0 && ur != bi) {
                        UntapRamp.PREFIX_DISAGREE.incrementAndGet();
                    }
                }
                if (DEC_LOG) {
                    decLine("R", g, seat, type, options, bi);
                }
                decisionIndex++;                           // the deviation must still land at index devT
                return options.get(bi).moveId;
            }
            divergedAt(ctl, rp, decisionIndex, type, options, -1);
            rp.diverged = true;                            // fall through and play it out; the pair is discarded
        }
        // A ZOMBIE: a timed-out game still running on this worker's agent (GameSession.retire). Throwing
        // ends its thread at this decision, before it touches the scratch or the next game's rows.
        final GameSession owner = ctl.ownerSession();
        if (owner != null && owner.isRetired()) {
            ZOMBIE_DECISIONS.incrementAndGet();
            throw new RetiredGameException();
        }
        // The net for THIS seat. Identical on both seats in ordinary self-play; different only in
        // an arena match, where the point is to find out which generation actually plays better.
        final Net seatNet = netBySeat[Math.min(seat, netBySeat.length - 1)];
        final Net.Scratch seatScratch = scratchBySeat[Math.min(seat, scratchBySeat.length - 1)];
        // *** A FORCED WINDOW IS NOT A DECISION AND IS NOT RECORDED. ***
        // One option means the policy had no choice, so the row carries no information about what
        // the policy would do and its mu is 1 by construction. Recording it would dilute every
        // average with rows nobody decided. Exact at gamma=1 (plan item M4): dropping a state with
        // a single action changes no return.
        if ("spell".equals(type)) {
            crackAudit(ctl, g);
        }
        if (options.size() == 1) {
            forcedWindows++;
            final int turn = g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn();
            if (turn != forcedRunTurn) {
                forcedRunTurn = turn;
                forcedRun = 0;
            }
            if (++forcedRun == LOOP_FORCED && LOOP_FORCED > 0 && session != null) {
                LOOP_DRAWS.incrementAndGet();
                System.out.println("[loop] game " + gameId() + ": " + LOOP_FORCED + " forced windows in a row on turn "
                        + turn + " (" + g.getPhaseHandler().getPhase() + "), last: seat " + seat + " " + type + " "
                        + options.get(0).description + " | stack " + g.getStack().size() + ": "
                        + (g.getStack().isEmpty() ? "-" : g.getStack().peekAbility()) + " -> draw");
                System.out.flush();
                session.declareLoop();
            }
            return options.get(0).moveId;
        }
        forcedRun = 0;

        long t0 = System.nanoTime();
        final Encoding enc = encodeState(g, seat, type, seatNet, seatScratch);
        if (seat == 0 || seat == 1) {
            final Map<String, Double> est = enc.lib.oppPool();
            if (est != null) {
                lastOppPool[seat] = est;
            }
        }

        t0 = System.nanoTime();
        seatNet.beginCandidates(seatScratch);
        final long azB = System.nanoTime();
        final Map<Integer, int[]> slots = ZoneEncode.entitySlots(g, seat);
        final long azS = System.nanoTime();
        SCORE_BEGIN_NS.addAndGet(azB - t0);
        SCORE_SLOTS_NS.addAndGet(azS - azB);
        final float[] zeroFeat = new float[ZoneEncode.CARD_FEAT_DIM];
        final float[] logits = new float[options.size()];
        final int chosenMove;
        chosenMove = decideScored(ctl, type, prompt, options, g, seat, seatNet, seatScratch,
                enc, slots, zeroFeat, logits, t0);
        lastLogits = logits;
        lastChosenMove = chosenMove;
        if (DIGEST != null) {
            digest(g, seat, type, enc, options, logits, chosenMove);
        }
        return chosenMove;
    }





    /**
     * True for an option whose targeting link deals damage (recognised by the ability's kind, never by name) and whose
     * bundled target is anything WE control (our creature, our planeswalker, our face), or an OPPONENT the damage does not
     * kill. Lethal damage to an opponent is kept: that cast ends the game. The global self-harm rule keeps damage at our
     * own creatures legal (a death trigger can want it), so the end-step curriculum, which picks its casts uniformly,
     * must drop it itself or most of its burn deviations shoot our own board.
     */
    static boolean wastedEndStepDamage(ExternalDecisionOption o) {
        if (o.secondaryEntityId < 0 || o.sourceAbility == null) {
            return false;
        }
        final forge.game.spellability.SpellAbility link = ExternalController.bundleLink(o.sourceAbility);
        if (link == null || link.getApi() != forge.game.ability.ApiType.DealDamage) {
            return false;
        }
        if (o.secondaryOwnedByDecider) {
            return true;
        }
        if (!o.secondaryIsPlayerEntity || !link.hasParam("NumDmg")) {
            return false;
        }
        final forge.game.card.Card host = o.sourceAbility.getHostCard();
        if (host == null) {
            return false;
        }
        for (forge.game.player.Player p : host.getGame().getPlayers()) {
            if (ExternalController.targetKey(p) == o.secondaryEntityId) {   // a player's key, not its bare id
                final int dmg = forge.game.ability.AbilityUtils.calculateAmount(host, link.getParam("NumDmg"), link);
                return dmg < p.getLife();
            }
        }
        return false;
    }

    /**
     * The end-step curriculum's deviations at a pass in the opponent's end step: each option that casts a card from our
     * hand, or cracks a fetchland (a land's own non-mana ability putting a card onto the battlefield, recognised by kind,
     * never by name). Holds are not among them, and neither is damage aimed at something we control or at an opponent it
     * does not kill ({@link #wastedEndStepDamage}): the curriculum's deviations are spent on what an end-step cast can
     * change, damage to the face is the same damage whenever it is dealt, and burning our own board teaches nothing.
     * Null if there are none.
     */
    /**
     * Abilities whose effect ends with the turn or matters only in a combat (a pump, regeneration, an untap, an
     * animation, a protection, a this-turn effect): played in the opponent's end step they change nothing the next turn
     * reads, so a replay or a rule spent on one tests nothing.
     */
    static final java.util.Set<forge.game.ability.ApiType> END_STEP_NOOP = java.util.EnumSet.of(
            forge.game.ability.ApiType.Pump, forge.game.ability.ApiType.PumpAll, forge.game.ability.ApiType.Regenerate,
            forge.game.ability.ApiType.Untap, forge.game.ability.ApiType.Effect, forge.game.ability.ApiType.Animate,
            forge.game.ability.ApiType.Debuff, forge.game.ability.ApiType.ChooseColor, forge.game.ability.ApiType.Charm,
            forge.game.ability.ApiType.Protection, forge.game.ability.ApiType.ProtectionAll);

    /**
     * Whether {@code sa}'s cost sacrifices a permanent (Brindle Boar, Arms Dealer, Gnawing Zombie): a sacrifice in the
     * opponent's end step with nothing about to die is the wrong play nearly always, so a replay spent on one teaches
     * little the outcome labels would not say anyway.
     */
    private static boolean sacrifices(forge.game.spellability.SpellAbility sa) {
        if (sa.getPayCosts() == null) {
            return false;
        }
        for (forge.game.cost.CostPart p : sa.getPayCosts().getCostParts()) {
            if (p instanceof forge.game.cost.CostSacrifice) {
                return true;
            }
        }
        return false;
    }

    /**
     * A non-mana activated ability of a nonland permanent of ours on the battlefield whose effect lasts past the end step
     * ({@link #END_STEP_NOOP}) and whose cost sacrifices nothing ({@link #sacrifices}): what the end-step curriculum
     * deviates to and what the end-step rule plays (eotRulePick).
     */
    static boolean endStepAbility(ExternalDecisionOption o) {
        final forge.game.spellability.SpellAbility sa = o.sourceAbility;
        if (o.isPass || o.holdWindow >= 0 || sa == null || sa.getHostCard() == null) {
            return false;
        }
        final forge.game.card.Card host = sa.getHostCard();
        return !host.isLand() && sa.isActivatedAbility() && !sa.isManaAbility()
                && host.isInZone(forge.game.zone.ZoneType.Battlefield) && !END_STEP_NOOP.contains(sa.getApi())
                && !sacrifices(sa);
    }

    /**
     * What the end-step rule plays besides {@link #endStepAbility}: a permanent spell from our hand (castable there only
     * because it has flash: Ambush Wolf, Spectral Sailor), a card-drawing spell from our hand or, by flashback, our
     * graveyard (Think Twice), and an ability of a noncreature permanent whose cost sacrifices that permanent and nothing
     * else (Food, Clue). Left to the policy, these go unplayed at their end step, and the mana they would have used
     * untaps unspent: instant-speed value is played where its mana is otherwise idle, not out of our own turn's mana.
     * Out: a creature that sacrifices itself (Brindle Boar: a body thrown away for its effect),
     * and removal and damage (when to spend an answer is a targeting decision, not idle mana).
     */
    static boolean endStepCast(ExternalDecisionOption o) {
        final forge.game.spellability.SpellAbility sa = o.sourceAbility;
        if (o.isPass || o.holdWindow >= 0 || sa == null || sa.getHostCard() == null || sa.isManaAbility()) {
            return false;
        }
        final forge.game.card.Card host = sa.getHostCard();
        final forge.game.ability.ApiType api = sa.getApi();
        if (sa.isSpell()) {
            if (host.isInZone(forge.game.zone.ZoneType.Hand) && (api == forge.game.ability.ApiType.PermanentCreature
                    || api == forge.game.ability.ApiType.PermanentNoncreature)) {
                return true;
            }
            return (host.isInZone(forge.game.zone.ZoneType.Hand) || host.isInZone(forge.game.zone.ZoneType.Graveyard))
                    && (api == forge.game.ability.ApiType.Draw || api == forge.game.ability.ApiType.Dig);
        }
        if (!sa.isActivatedAbility() || host.isCreature() || host.isLand()
                || !host.isInZone(forge.game.zone.ZoneType.Battlefield) || END_STEP_NOOP.contains(api)
                || sa.getPayCosts() == null) {
            return false;
        }
        boolean self = false;
        for (forge.game.cost.CostPart p : sa.getPayCosts().getCostParts()) {
            if (p instanceof forge.game.cost.CostSacrifice) {
                if (!p.payCostFromSource()) {
                    return false;
                }
                self = true;
            }
        }
        return self;
    }

    /**
     * -Daz.eotrule (default on): *** AT THEIR END STEP, WHAT WE WOULD LEAVE UNUSED IS USED. *** Where we would pass with
     * the stack empty in the opponent's end step, our permanents' lasting abilities ({@link #endStepAbility}: Krenko's
     * goblins, a looter's draw, a pinger, Jade Mage's saproling) and the casts of {@link #endStepCast} (a flash
     * creature, a draw spell, a Food) are played: everything untaps or refills before it is
     * needed again, so mana and taps left idle there are simply lost. A rule, not a policy to train: each candidate and
     * the pass are valued on a copy one ply deep (probeValues, the judge), the best is played -- the copy picks the
     * target and the order when they compete for mana -- unless it is worse than passing by -Daz.eotrulegap (damage that
     * can only hit our own board, a card handed to the opponent). It asks again at the next priority, so it plays on
     * while something is left, at most {@link #EOT_RULE_MAX} times in one end step.
     */
    static final double EOT_RULE_GAP = 0;
    static final int EOT_RULE_MAX = 12;
    static final java.util.concurrent.atomic.AtomicLong EOT_RULE_ASKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong EOT_RULE_PLAYED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong EOT_RULE_FLOORED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> EOT_RULE_BY =
            new java.util.concurrent.ConcurrentHashMap<>();
    /** This seat's activations in the end step now under way: (game, turn) and how many. */
    private long eotRuleKey = Long.MIN_VALUE;
    private int eotRuleCount;

    static {
        // a plain self-play batch never reaches SelfPlay's end-of-run block that prints this, so it is printed at exit
        // too, as the fizzle veto's is: a run must show how often the rule played and what
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            if (EOT_RULE_ASKED.get() > 0) {
                System.out.print(eotRuleReadout());
            }
        }));
    }

    static String eotRuleReadout() {
        return String.format("  END-STEP RULE: %,d end-step passes with an ability up, %,d activations played, "
                + "%,d left as worse than passing; played by card %s%n", EOT_RULE_ASKED.get(), EOT_RULE_PLAYED.get(),
                EOT_RULE_FLOORED.get(), new java.util.TreeMap<>(EOT_RULE_BY));
    }

    /**
     * *** THE SORCERY RULE: A SORCERY-SPEED ACTIVATION PLAYED WHEN OUR SECOND MAIN PHASE HAS NOTHING ELSE TO DO. *** An
     * activation that may only be used as a sorcery (Tinybones' discard, Treetop Snarespinner's counter, an equip) can
     * never reach the end-step rule, which plays what would be left unused at THEIR end step. It competes with our spells
     * for the same mana and the same phase, so it is asked about only where nothing does compete: the policy passes our
     * second main phase and no option casts a spell that costs mana, holds mana for a card for their turn, or plays a
     * land (which can change what the hand can cast) ({@link #nothingElseToDo}). An ability that costs no mana (a
     * looter's tap) does not compete; nor does an instant-speed one that does, which keeps its own chance at their end
     * step (the end-step rule). There each candidate ({@link #sorceryActivation}) and the pass are valued on a copy one
     * ply deep (probeValues, the judge), and the best is played unless it is worse than passing; asked again at the next
     * priority, so leftover mana keeps being spent, at most {@link #SORC_MAIN2_MAX} times in one turn.
     */
    static final int SORC_MAIN2_MAX = 12;
    static final java.util.concurrent.atomic.AtomicLong SORC_MAIN2_ASKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SORC_MAIN2_PLAYED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SORC_MAIN2_FLOORED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> SORC_MAIN2_BY =
            new java.util.concurrent.ConcurrentHashMap<>();
    /** Every sorcery-speed activation played, by card and by what chose it (the policy, or a rule's label). */
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> SORC_PLAYED_BY =
            new java.util.concurrent.ConcurrentHashMap<>();
    private long sorcMain2Key = Long.MIN_VALUE;
    private int sorcMain2Count;

    static {
        // printed at exit as the end-step rule's is, so a run that never reaches SelfPlay's end-of-run block shows it too
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            if (SORC_MAIN2_ASKED.get() > 0 || !SORC_PLAYED_BY.isEmpty()) {
                System.out.print(sorcMain2Readout());
            }
        }));
    }

    static String sorcMain2Readout() {
        return String.format("  SORCERY RULE: %,d main-2 passes with nothing else to do and a sorcery-speed activation up, "
                + "%,d activations played, %,d left as worse than passing; played by card %s; every sorcery-speed "
                + "activation played, by card and chooser: %s%n", SORC_MAIN2_ASKED.get(), SORC_MAIN2_PLAYED.get(),
                SORC_MAIN2_FLOORED.get(), new java.util.TreeMap<>(SORC_MAIN2_BY), new java.util.TreeMap<>(SORC_PLAYED_BY));
    }

    /** An {@link #endStepAbility} that may only be activated as a sorcery: the sorcery rule's candidate. */
    static boolean sorceryActivation(ExternalDecisionOption o) {
        return endStepAbility(o) && (o.sourceAbility.hasParam("SorcerySpeed") || o.sourceAbility.hasParam("Equip"));
    }

    /**
     * No option spends mana on a card in hand -- a spell that costs mana, or a hold of mana for one on their turn -- and
     * none plays a land: what the sorcery rule requires. An unknown option counts as one that competes.
     */
    static boolean nothingElseToDo(List<ExternalDecisionOption> options) {
        for (ExternalDecisionOption o : options) {
            if (o.isPass && o.holdWindow < 0) {
                continue;
            }
            final forge.game.spellability.SpellAbility sa = o.sourceAbility;
            if (o.holdWindow >= 0 || sa == null || sa.isLandAbility()
                    || (sa.isSpell() && (sa.getPayCosts() == null || sa.getPayCosts().hasManaCost()))) {
                return false;
            }
        }
        return true;
    }

    /** The sorcery rule: the activation to play instead of the policy's pass at {@code pass}, or -1 to pass. */
    private int sorcMain2Pick(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options, int pass) {
        final long key = (long) gameId() * 100_000L + g.getPhaseHandler().getTurn();
        if (key != sorcMain2Key) {
            sorcMain2Key = key;
            sorcMain2Count = 0;
        }
        if (sorcMain2Count >= SORC_MAIN2_MAX || !nothingElseToDo(options)) {
            return -1;
        }
        final boolean[] only = new boolean[options.size()];
        int n = 0;
        for (int i = 0; i < options.size(); i++) {
            if (sorceryActivation(options.get(i))) {
                only[i] = true;
                n++;
            }
        }
        if (n == 0) {
            return -1;
        }
        only[pass] = true;
        SORC_MAIN2_ASKED.incrementAndGet();
        final String[] desc = new String[options.size()];
        final float[][] v = probeValues(ctl, g, seat, options, desc, only, true);
        if (TargetSearch.TRACE) {
            for (int i = 0; i < options.size(); i++) {
                if (only[i]) {
                    System.out.printf("  [sorcmain2] %s: judge %+.4f%s%n", desc[i], v[1][i], i == pass ? " (pass)" : "");
                }
            }
        }
        int best = -1;
        for (int i = 0; i < options.size(); i++) {
            if (i != pass && only[i] && !Float.isNaN(v[1][i]) && (best < 0 || v[1][i] > v[1][best])) {
                best = i;
            }
        }
        if (best < 0) {
            return -1;
        }
        if (!Float.isNaN(v[1][pass]) && v[1][best] < v[1][pass]) {
            SORC_MAIN2_FLOORED.incrementAndGet();
            return -1;
        }
        sorcMain2Count++;
        SORC_MAIN2_PLAYED.incrementAndGet();
        SORC_MAIN2_BY.computeIfAbsent(options.get(best).sourceAbility.getHostCard().getName(),
                k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        return best;
    }

    static final double PW_MAIN2_GAP = 0;
    static final java.util.concurrent.atomic.AtomicLong PW_MAIN2_ASKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PW_MAIN2_PLAYED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PW_MAIN2_FLOORED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> PW_MAIN2_BY =
            new java.util.concurrent.ConcurrentHashMap<>();

    static String pwMain2Readout() {
        return String.format("  WALKER RULE: %,d main-phase priorities with a loyalty ability up, %,d "
                + "changed the policy's pick to an ability, %,d to passing; changed by card %s%n", PW_MAIN2_ASKED.get(),
                PW_MAIN2_PLAYED.get(), PW_MAIN2_FLOORED.get(), new java.util.TreeMap<>(PW_MAIN2_BY));
    }

    /** A loyalty ability option (the walker rule's candidates; a self-animation is not one). */
    private static boolean loyaltyOption(ExternalDecisionOption o) {
        return !o.isPass && o.holdWindow < 0 && o.sourceAbility != null && o.sourceAbility.isPwAbility()
                && !PreCombat.animatesItself(o.sourceAbility);
    }

    /** The policy's pick of a self-animating loyalty ability (Gideon Jura's 0): the pre-combat root's, never the rule's. */
    private static boolean selfAnimation(ExternalDecisionOption o) {
        return !o.isPass && o.holdWindow < 0 && o.sourceAbility != null && o.sourceAbility.isPwAbility()
                && PreCombat.animatesItself(o.sourceAbility);
    }

    /**
     * Each loyalty option's one-ply gain over passing on the logit scale (PreCombat.logit of the judge's values), NaN
     * for any other option and for a self-animation; null without a pass or a judge. The pre-combat root charges a
     * branch that spends a walker's activation with it (PreCombat.walkerCharges).
     */
    float[] loyaltyGains(ExternalController ctl, Game g, List<ExternalDecisionOption> options) {
        if (!valuer.hasJudge()) {
            return null;
        }
        int pass = -1;
        final boolean[] only = new boolean[options.size()];
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass && o.holdWindow < 0 && pass < 0) {
                pass = i;
            }
            only[i] = loyaltyOption(o);
        }
        if (pass < 0) {
            return null;
        }
        only[pass] = true;
        final int seat = ctl.seatIndex();
        final float[][] v = probeValues(ctl, g, seat, options, new String[options.size()], only, true);
        final float[] gain = new float[options.size()];
        java.util.Arrays.fill(gain, Float.NaN);
        if (Float.isNaN(v[1][pass])) {
            return gain;
        }
        for (int i = 0; i < options.size(); i++) {
            if (i != pass && only[i] && !Float.isNaN(v[1][i])) {
                gain[i] = PreCombat.logit(v[1][i]) - PreCombat.logit(v[1][pass]);
            }
        }
        return gain;
    }

    /** The walker rule: the option to play instead of the policy's {@code pick} (the pass at {@code pass}, or a loyalty
     *  ability), or -1 to keep the policy's pick. */
    private int pwMain2Pick(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options, int pass,
                            int policyPick) {
        // the policy's self-animation is not a candidate: weighed as the pass it amounts to after combat, and replaced
        final int pick = selfAnimation(options.get(policyPick)) ? pass : policyPick;
        final boolean[] only = new boolean[options.size()];
        int n = 0;
        for (int i = 0; i < options.size(); i++) {
            if (loyaltyOption(options.get(i))) {
                only[i] = true;
                n++;
            }
        }
        if (n == 0) {
            return -1;
        }
        only[pass] = true;
        PW_MAIN2_ASKED.incrementAndGet();
        final String[] desc = new String[options.size()];
        final float[][] v = probeValues(ctl, g, seat, options, desc, only, true);
        if (TargetSearch.TRACE) {
            for (int i = 0; i < options.size(); i++) {
                if (only[i]) {
                    System.out.printf("  [pwmain2] %s: judge %+.4f%s%n", desc[i], v[1][i], i == pick ? " (policy)" : "");
                }
            }
        }
        if (pick != pass && Float.isNaN(v[1][pick])) {
            return -1;                                     // the policy's ability cannot be valued: its pick stands
        }
        int best = -1;
        for (int i = 0; i < options.size(); i++) {
            if (i != pass && only[i] && !Float.isNaN(v[1][i]) && (best < 0 || v[1][i] > v[1][best])) {
                best = i;
            }
        }
        if (best < 0) {
            return -1;
        }
        if (pick != pass && v[1][pick] >= v[1][best]) {
            best = pick;                                   // a tie keeps the policy's own ability
        }
        final int out = !Float.isNaN(v[1][pass]) && v[1][best] < v[1][pass] - PW_MAIN2_GAP ? pass : best;
        if (out == policyPick) {
            return -1;
        }
        if (out == pass) {
            PW_MAIN2_FLOORED.incrementAndGet();
        } else {
            PW_MAIN2_PLAYED.incrementAndGet();
        }
        final ExternalDecisionOption named = options.get(out == pass ? policyPick : out);
        PW_MAIN2_BY.computeIfAbsent(named.sourceAbility == null ? "(pass)" : named.sourceAbility.getHostCard().getName(),
                k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        return out;
    }

    /** The end-step rule: the ability to play instead of passing at index {@code pass}, or -1. */
    private int eotRulePick(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options, int pass) {
        final long key = (long) gameId() * 100_000L + g.getPhaseHandler().getTurn();
        if (key != eotRuleKey) {
            eotRuleKey = key;
            eotRuleCount = 0;
        }
        if (eotRuleCount >= EOT_RULE_MAX) {
            return -1;
        }
        final boolean[] only = new boolean[options.size()];
        int n = 0;
        for (int i = 0; i < options.size(); i++) {
            if (endStepAbility(options.get(i)) || endStepCast(options.get(i))) {
                only[i] = true;
                n++;
            }
        }
        if (n == 0) {
            return -1;
        }
        only[pass] = true;
        EOT_RULE_ASKED.incrementAndGet();
        final String[] desc = new String[options.size()];
        final float[][] v = probeValues(ctl, g, seat, options, desc, only, true);
        int best = -1;
        for (int i = 0; i < options.size(); i++) {
            if (i != pass && only[i] && !Float.isNaN(v[1][i]) && (best < 0 || v[1][i] > v[1][best])) {
                best = i;
            }
        }
        if (best < 0) {
            return -1;
        }
        if (!Float.isNaN(v[1][pass]) && v[1][best] < v[1][pass] - EOT_RULE_GAP) {
            EOT_RULE_FLOORED.incrementAndGet();
            return -1;
        }
        eotRuleCount++;
        EOT_RULE_PLAYED.incrementAndGet();
        EOT_RULE_BY.computeIfAbsent(options.get(best).sourceAbility.getHostCard().getName(),
                k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        return best;
    }

    static int[] endStepCasts(List<ExternalDecisionOption> options) {
        final List<Integer> out = new java.util.ArrayList<>();
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            final forge.game.spellability.SpellAbility sa = o.sourceAbility;
            if (o.isPass || o.holdWindow >= 0 || sa == null || sa.getHostCard() == null) {
                continue;
            }
            final forge.game.card.Card host = sa.getHostCard();
            final boolean fromHand = sa.isSpell() && host.isInZone(forge.game.zone.ZoneType.Hand);
            final boolean fetch = host.isLand() && !sa.isManaAbility() && sa.isActivatedAbility()
                    && host.isInZone(forge.game.zone.ZoneType.Battlefield)
                    && sa.getApi() == forge.game.ability.ApiType.ChangeZone
                    && "Battlefield".equalsIgnoreCase(sa.getParam("Destination"));
            if ((fromHand || fetch) && !wastedEndStepDamage(o)) {
                out.add(i);
            }
        }
        return out.isEmpty() ? null : out.stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * -Daz.trace=decisiondigest=<tsv> (DIAGNOSTIC, off by default): one row per net decision with a hash of each part of what
     * the policy read -- zone cards, zone features, library view, edges, scalars, library tail, the options and their
     * candidate features -- and of the probabilities it produced. Two runs that should play alike are diffed on it: the
     * first row that differs, and in which part, names state that leaked into the decision. Flushed per row.
     */
    static final String DIGEST = AzFlags.tracePathOrNull("decisiondigest");
    private static java.io.PrintWriter digestOut;

    private void digest(Game g, int seat, String type, Encoding enc, List<ExternalDecisionOption> options,
                        float[] probs, int chosenMove) {
        int hOpt = 1;
        int hCand = 1;
        String chosenDesc = "";
        for (ExternalDecisionOption o : options) {
            hOpt = 31 * hOpt + java.util.Objects.hash(o.moveId, o.description);
            hCand = 31 * hCand + java.util.Arrays.hashCode(o.actionFeatures());
            if (o.moveId == chosenMove) {
                chosenDesc = o.description;
            }
        }
        final int ce = Math.min(enc.ce.length, Math.max(0, enc.nEdges) * ZoneEncode.CARD_EDGE_COLS);
        final String row = gameId() + "	" + decisionIndex + "	" + g.getPhaseHandler().getTurn() + "	"
                + g.getPhaseHandler().getPhase() + "	" + seat + "	" + type
                + "	" + java.util.Arrays.hashCode(enc.zi) + "	" + java.util.Arrays.hashCode(enc.zf)
                + "	" + java.util.Arrays.hashCode(enc.li) + "	" + java.util.Arrays.hashCode(java.util.Arrays.copyOf(enc.ce, ce))
                + "	" + java.util.Arrays.hashCode(enc.scalars) + "	" + java.util.Arrays.hashCode(enc.libH)
                + "	" + (enc.libTail() == null ? 0 : java.util.Arrays.hashCode(enc.libTail().p()))
                + "	" + hOpt + "	" + hCand + "	" + java.util.Arrays.hashCode(probs) + "	" + chosenMove
                + "	" + chosenDesc.replace('	', ' ');
        synchronized (NetAgent.class) {
            try {
                if (digestOut == null) {
                    digestOut = new java.io.PrintWriter(new java.io.FileWriter(DIGEST, true));
                    digestOut.println("game	decision	turn	phase	seat	type	zone_cards	zone_feats	library	edges"
                            + "	scalars	lib_hand	lib_tail	options	cand_feats	probs	chosen	chosen_desc");
                }
                digestOut.println(row);
                digestOut.flush();
            } catch (java.io.IOException e) {
                throw new RuntimeException("cannot append to " + DIGEST, e);
            }
        }
    }

    /**
     * Encode (g, seat) as a decision of {@code type} and run the trunk. The returned {@link Encoding} owns its arrays.
     *
     * <p>*** ONE ENCODE PATH. *** The decision path and the combat solver's hypothetical
     * post-combat states ({@link #postCombatValues}, under a {@link CombatOverlay}) both come
     * through here, so the solver ranks outcomes with exactly the function the policy plays with.
     */
    Encoding encodeState(Game g, int seat, String type, Net seatNet, Net.Scratch seatScratch) {
        return encodeState(g, seat, type, seatNet, seatScratch, true, null, null);
    }

    /**
     * -Daz.precombatrootaudit: the judge's input for the board as it reads now (an overlay installed, or the live one),
     * encoded as the solver encodes a leaf, its library grid computed afresh: {zone card indices, card features,
     * scalars, library grid}, each a copy. Null without a judge.
     */
    Object[] judgeInput(Game g, int seat) {
        if (!valuer.hasJudge()) {
            return null;
        }
        final Encoding e = encodeState(g, seat, "spell", valuer.judge(), valuer.judgeScratch(), false, null, null);
        final float[] sc = e.scalars;
        final int[][] lastZi = e.zi2;
        final float[][][] lastZf = e.zf2;
        final int[][] lastLi = e.lib.grid();
        final int[][] zi = new int[lastZi.length][];
        for (int i = 0; i < zi.length; i++) {
            zi[i] = lastZi[i] == null ? null : lastZi[i].clone();
        }
        final float[][][] zf = new float[lastZf.length][][];
        for (int i = 0; i < zf.length; i++) {
            zf[i] = new float[lastZf[i].length][];
            for (int k = 0; k < zf[i].length; k++) {
                zf[i][k] = lastZf[i][k] == null ? null : lastZf[i][k].clone();
            }
        }
        final int[][] li = new int[lastLi.length][];
        for (int i = 0; i < li.length; i++) {
            li[i] = lastLi[i] == null ? null : lastLi[i].clone();
        }
        return new Object[]{zi, zf, sc.clone(), li};
    }

    /** Where two judge inputs ({@link #judgeInput}) differ, by name: scalars, card slots and their features, library grid. */
    static String inputDiff(Object[] a, Object[] b) {
        final StringBuilder sb = new StringBuilder();
        final float[] sa = (float[]) a[2];
        final float[] sb2 = (float[]) b[2];
        for (int i = 0; i < Math.min(sa.length, sb2.length); i++) {
            if (Float.compare(sa[i], sb2[i]) != 0) {
                sb.append(String.format("%n      scalar %s: modelled %.4f, real %.4f",
                        i < EncoderLayout.SCALAR_SLOTS.length ? EncoderLayout.SCALAR_SLOTS[i] : "#" + i, sa[i], sb2[i]));
            }
        }
        final int[][] za = (int[][]) a[0];
        final int[][] zb = (int[][]) b[0];
        final float[][][] fa = (float[][][]) a[1];
        final float[][][] fb = (float[][][]) b[1];
        for (int z = 0; z < Math.min(za.length, zb.length); z++) {
            if (za[z] == null || zb[z] == null) {
                continue;
            }
            for (int k = 0; k < Math.min(za[z].length, zb[z].length); k++) {
                if (za[z][k] != zb[z][k]) {
                    sb.append(String.format("%n      zone %d slot %d: card %d modelled, %d real", z, k, za[z][k], zb[z][k]));
                    continue;
                }
                if (fa[z][k] == null || fb[z][k] == null) {
                    continue;
                }
                for (int f = 0; f < Math.min(fa[z][k].length, fb[z][k].length); f++) {
                    if (Float.compare(fa[z][k][f], fb[z][k][f]) != 0) {
                        sb.append(String.format("%n      zone %d slot %d (card %d) %s: modelled %.4f, real %.4f", z, k,
                                za[z][k], f < EncoderLayout.CARD_FEAT_SLOTS.length ? EncoderLayout.CARD_FEAT_SLOTS[f]
                                        : "#" + f, fa[z][k][f], fb[z][k][f]));
                    }
                }
            }
        }
        final int[][] la = (int[][]) a[3];
        final int[][] lb = (int[][]) b[3];
        for (int r = 0; r < Math.min(la.length, lb.length); r++) {
            if (la[r] == null || lb[r] == null) {
                continue;
            }
            int n = 0;
            for (int k = 0; k < Math.min(la[r].length, lb[r].length); k++) {
                n += la[r][k] != lb[r][k] ? 1 : 0;
            }
            if (n > 0 || la[r].length != lb[r].length) {
                sb.append(String.format("%n      library grid row %d: %d cells differ (%d modelled, %d real)", r, n,
                        la[r].length, lb[r].length));
            }
        }
        return sb.toString();
    }

    /**
     * @param runTrunk false: stop at the trunk INPUT ({@code seatScratch.trunkX}), for
     *                 {@link Net#valueBatch}
     * @param libCache the library grid to reuse, or null to compute it. A CombatOverlay never
     *                 touches the libraries, so the solver computes it once per declaration.
     * @param into     null: the Encoding owns its arrays (the agent's encodes, which a decision's row is written from
     *                 after its searches). Otherwise the reusable arrays to build it on, for an encode nobody keeps
     *                 past the trunk input (the Valuer's); see {@link Encoding}.
     */
    Encoding encodeState(Game g, int seat, String type, Net seatNet, Net.Scratch seatScratch,
                         boolean runTrunk, ZoneEncode.LibGrid libCache, Encoding.Buffers into) {
        final boolean azOpened = CombatOverlay.encodeOpen();   // one read of each zone per encode
        try {
            return encodeState0(g, seat, type, seatNet, seatScratch, runTrunk, libCache, into);
        } finally {
            if (azOpened) {
                CombatOverlay.encodeClose();
            }
        }
    }

    private Encoding encodeState0(Game g, int seat, String type, Net seatNet, Net.Scratch seatScratch,
                                  boolean runTrunk, ZoneEncode.LibGrid libCache, Encoding.Buffers into) {
        long t0 = System.nanoTime();
        final long[] azSp = ENCODE_SPLIT ? new long[6] : null;
        // the seat's kept zones, updated from the deltas; a combat overlay's hypothetical board in full
        // (kept up to date either way; a zone too big for its slots is collapsed by the walk alone: ZoneEncode)
        final ZoneEncode.Kept kept0 = !CombatOverlay.active() ? ZoneEncode.kept(g, seat) : null;
        final ZoneEncode.Kept kept = kept0 != null && ZoneEncode.collapsing(g, seat) ? null : kept0;
        final int[][] zi = kept != null ? kept.zi2 : ZoneEncode.zoneIdx(g, seat);
        final float[][][] zf = kept != null ? kept.rows2 : ZoneEncode.zoneFeat(g, seat);
        if (azSp != null) {
            azSp[0] = System.nanoTime();
        }
        // *** THE FORMAT FLAGS WERE HARDCODED, AND WRONG. *** These were literal 40/true/false,
        // i.e. "40-card limited", while every corpus collected here is 60-card CONSTRUCTED precons.
        // Three scalars the net trains on, constant across the corpus and describing the wrong
        // format. Read the real deck instead; the pool is what the seat was dealt.
        final int deckSize = pools[seat] == null ? 60 : pools[seat].countAll();
        final float[] scalars = StateEncoder.scalars(g, seat, type, deckSize, deckSize <= 45, false,
                session.knownLibraryTop(seat), session.knownLibraryBottom(seat));
        if (azSp != null) {
            azSp[1] = System.nanoTime();
        }
        // after the zones and scalars: under -Daz.oppnet the estimated zones are computed from them
        final ZoneEncode.LibGrid li = libCache != null ? libCache
                : ZoneEncode.libIdx(g, seat, pools[seat], pools[1 - seat], zi, scalars, knownHand.of(seat),
                        seat >= 0 && seat < 2 ? topKnown[seat] : null);
        if (azSp != null) {
            azSp[2] = System.nanoTime();
        }
        AltAnswers.newDecision(li.oppPool(),   // this decision's estimate, for answer_breadth
                seat >= 0 && seat < g.getPlayers().size() ? g.getPlayers().get(seat) : null);
        final int[][] ce = kept != null ? null : ZoneEncode.cardEdges(g, seat);
        final List<ZoneEncode.MeanDraw> meanDraw = ZoneEncode.meanDraws(g, seat);
        final Encoding enc = kept != null ? Encoding.ofKept(kept, scalars, li, meanDraw, into)
                : Encoding.ofWalk(zi, zf, ce, scalars, li, meanDraw, into, ZoneEncode.zoneWeights(g, seat));

        encoderNanos += System.nanoTime() - t0;
        if (azSp != null) {
            final int k = CombatOverlay.active() ? 1 : 0;
            final long end = System.nanoTime();
            ENC_SPLIT[k][0].add(azSp[0] - t0);
            ENC_SPLIT[k][1].add(azSp[1] - azSp[0]);
            ENC_SPLIT[k][2].add(azSp[2] - azSp[1]);
            ENC_SPLIT[k][3].add(end - azSp[2]);
            ENC_SPLIT[k][4].increment();
        }
        if (!runTrunk && Valuer.IN_SOLVER_ENCODE.get()[0]) {
            Valuer.SOLVER_ZONEENC_NS.addAndGet(System.nanoTime() - t0);
        }

        t0 = System.nanoTime();
        if (runTrunk) {
            seatNet.encode(enc, seatScratch);
        } else {
            seatNet.encodeTrunkInput(enc, seatScratch);
        }
        final long azNet = System.nanoTime() - t0;
        netNanos += azNet;
        if (!runTrunk && Valuer.IN_SOLVER_ENCODE.get()[0]) {
            Valuer.SOLVER_TRUNKIN_NS.addAndGet(azNet);
        }
        return enc;
    }


    /** *** THE DECISION PATH'S "score" TIMER IS NOT ONLY THE NET. *** scoreNanos spans beginCandidates,
     *  entitySlots (an engine walk), actionFeatures() per option, scoreCandidate per option, the corpus
     *  rows and the argmax/softmax -- about half of the NET figure SelfPlay prints, never split. These
     *  split it. Accumulated in locals and published ONCE per decision, so twelve threads are not
     *  hammering shared atomics per candidate. */
    static final java.util.concurrent.atomic.AtomicLong SCORE_BEGIN_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SCORE_SLOTS_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SCORE_ACT_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SCORE_NET_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SCORE_ALL_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SCORE_DECISIONS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SCORE_CANDS = new java.util.concurrent.atomic.AtomicLong();

    /** Warmup-barrier reset, paired with Net.resetProf and CombatSolver.resetProf. */
    static void resetProf() {
        Valuer.resetProf();
        SCORE_BEGIN_NS.set(0);
        SCORE_SLOTS_NS.set(0);
        SCORE_ACT_NS.set(0);
        SCORE_NET_NS.set(0);
        SCORE_ALL_NS.set(0);
        SCORE_DECISIONS.set(0);
        SCORE_CANDS.set(0);
    }

    static String scoreReadout() {
        final double all = SCORE_ALL_NS.get() / 1e9;
        final long d = Math.max(1, SCORE_DECISIONS.get());
        final double beg = SCORE_BEGIN_NS.get() / 1e9, slt = SCORE_SLOTS_NS.get() / 1e9;
        final double act = SCORE_ACT_NS.get() / 1e9, net = SCORE_NET_NS.get() / 1e9;
        return String.format("  candidate scoring split (%,d decisions, %.1f candidates each): total %.2f s = "
                        + "beginCandidates %.2f + entitySlots %.2f + actionFeatures %.2f + scoreCandidate %.2f "
                        + "+ rows/softmax/other %.2f  (%.0f us/decision)",
                SCORE_DECISIONS.get(), SCORE_CANDS.get() / (double) d, all, beg, slt, act, net,
                all - beg - slt - act - net, all * 1e6 / d);
    }

    /** -Daz.trace=encodesplit: the encode's parts, [live, overlay] x [zones, scalars, library grid, rest, count]. */
    static final boolean ENCODE_SPLIT = AzFlags.on("encodesplit");
    static final java.util.concurrent.atomic.LongAdder[][] ENC_SPLIT = new java.util.concurrent.atomic.LongAdder[2][5];

    static {
        for (final java.util.concurrent.atomic.LongAdder[] r : ENC_SPLIT) {
            for (int i = 0; i < r.length; i++) {
                r[i] = new java.util.concurrent.atomic.LongAdder();
            }
        }
    }

    static String encodeSplitReport() {
        if (!ENCODE_SPLIT) {
            return "";
        }
        final StringBuilder b = new StringBuilder("ENCODE SPLIT (seconds):");
        for (int k = 0; k < 2; k++) {
            final java.util.concurrent.atomic.LongAdder[] r = ENC_SPLIT[k];
            b.append(String.format(" %s %,d encodes: zones %.2f, scalars %.2f, library grid %.2f, edges+draws+encoding %.2f;",
                    k == 0 ? "live" : "overlay", r[4].sum(), r[0].sum() / 1e9, r[1].sum() / 1e9, r[2].sum() / 1e9,
                    r[3].sum() / 1e9));
        }
        return b.toString();
    }

    /** A tail's cards as LOCAL corpus indices, or null. */
    private int[] localTail(ZoneEncode.Tail t) {
        if (t == null) {
            return null;
        }
        final int[] out = new int[t.rows().length];
        for (int i = 0; i < out.length; i++) {
            out[i] = cards.localIndex(t.rows()[i]);
        }
        return out;
    }

    // ---- COPY FIDELITY (CombatRollout's control mode): the live game and its fresh GameCopier copy, the SAME
    // position, encoded under the same post-combat overlay; every field that differs is something the copy lost.
    static final java.util.concurrent.atomic.AtomicLong FIDC_N = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FIDC_EXACT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLongArray FIDC_ZONE =
            new java.util.concurrent.atomic.AtomicLongArray(ZoneEncode.NUM_ZONES);
    static final java.util.concurrent.atomic.AtomicLongArray FIDC_FEAT =
            new java.util.concurrent.atomic.AtomicLongArray(ZoneEncode.CARD_FEAT_DIM);
    static final java.util.concurrent.atomic.AtomicLongArray FIDC_SCALAR =
            new java.util.concurrent.atomic.AtomicLongArray(256);
    static final java.util.concurrent.atomic.AtomicLong FIDC_LIB = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong FIDC_PRINTED = new java.util.concurrent.atomic.AtomicLong();

    void copyFidelity(Game live, Player me, Game copy, Player copyMe) {
        copyFidelity(live, me, new CombatOverlay(), copy, copyMe, "pre");
    }

    /** Post-combat: the overlay's PREDICTED outcome on the live game against the copy's RESOLVED one. */
    static final java.util.concurrent.atomic.AtomicLong FIDP_N = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FIDP_EXACT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLongArray FIDP_FEAT =
            new java.util.concurrent.atomic.AtomicLongArray(ZoneEncode.CARD_FEAT_DIM);
    static final java.util.concurrent.atomic.AtomicLongArray FIDP_SCALAR =
            new java.util.concurrent.atomic.AtomicLongArray(256);
    static final java.util.concurrent.atomic.AtomicLongArray FIDP_ZONE =
            new java.util.concurrent.atomic.AtomicLongArray(ZoneEncode.NUM_ZONES);
    private static final java.util.concurrent.atomic.AtomicLong FIDP_PRINTED = new java.util.concurrent.atomic.AtomicLong();

    void copyFidelity(Game live, Player me, CombatOverlay liveView, Game copy, Player copyMe, String which) {
        copyFidelity(live, me, liveView, copy, copyMe, which, null);
    }

    /** Per gate cause (a gated rollout's): {pairs, exact} and how often each named field differed. */
    static final java.util.concurrent.ConcurrentHashMap<String, long[]> FIDG_N = new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.ConcurrentHashMap<String, Long>> FIDG_FIELDS =
            new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.atomic.AtomicLong FIDG_TOTAL = new java.util.concurrent.atomic.AtomicLong();
    /** -Daz.trace=fidcause:TEXT: print the leaf diffs of gated rollouts whose cause contains TEXT (MEASUREMENT). */
    static final String FID_CAUSE = AzFlags.on("fidcause") ? AzFlags.traceText("fidcause") : "";
    private static final java.util.concurrent.atomic.AtomicLong FID_CAUSE_PRINTED = new java.util.concurrent.atomic.AtomicLong();
    /** Plain outcomes (control mode): how often each named field differed. */
    static final java.util.concurrent.ConcurrentHashMap<String, Long> FIDP_FIELDS = new java.util.concurrent.ConcurrentHashMap<>();

    private static String featName(int f) {
        return f < EncoderLayout.CARD_FEAT_SLOTS.length ? EncoderLayout.CARD_FEAT_SLOTS[f] : "feat#" + f;
    }

    private static String scalarName(int i) {
        return i < EncoderLayout.SCALAR_SLOTS.length ? EncoderLayout.SCALAR_SLOTS[i] : "scalar#" + i;
    }

    /** {@code cause}: the gate cause of a gated rollout (its post-combat diff tallied under it); null for the rest. */
    void copyFidelity(Game live, Player me, CombatOverlay liveView, Game copy, Player copyMe, String which, String cause) {
        final boolean post = "post".equals(which);
        final java.util.Set<String> fields = new java.util.TreeSet<>();
        final java.util.concurrent.atomic.AtomicLong nC = post ? FIDP_N : FIDC_N;
        final java.util.concurrent.atomic.AtomicLong exC = post ? FIDP_EXACT : FIDC_EXACT;
        final java.util.concurrent.atomic.AtomicLongArray zoneC = post ? FIDP_ZONE : FIDC_ZONE;
        final java.util.concurrent.atomic.AtomicLongArray featC = post ? FIDP_FEAT : FIDC_FEAT;
        final java.util.concurrent.atomic.AtomicLongArray scalC = post ? FIDP_SCALAR : FIDC_SCALAR;
        final java.util.concurrent.atomic.AtomicLong printed = post ? FIDP_PRINTED : FIDC_PRINTED;
        final Net vn = valuer.hasJudge() ? valuer.judge() : netBySeat[0];
        final Net.Scratch sc = valuer.hasJudge() ? valuer.judgeScratch() : scratchBySeat[0];
        final int sL = live.getRegisteredPlayers().indexOf(me);
        final int sC = copy.getRegisteredPlayers().indexOf(copyMe);
        final Encoding eL = liveView.apply(() -> encodeState(live, sL, "spell", vn, sc));
        final float[] scL = eL.scalars.clone();
        final int[] ziL = eL.zi.clone();
        final float[] zfL = eL.zf.clone();
        final String liL = java.util.Arrays.deepToString(eL.lib.grid());
        final Encoding eC = new CombatOverlay().apply(() -> encodeState(copy, sC, "spell", vn, sc));
        final float[] scC = eC.scalars.clone();
        final int[] flatZi = eC.zi;
        final float[] flatZf = eC.zf;
        boolean exact = sL == sC;
        final StringBuilder what = new StringBuilder();
        final int c = ZoneEncode.MAX_CARDS;
        for (int z = 0; z < ZoneEncode.NUM_ZONES; z++) {
            for (int k = 0; k < c; k++) {
                if (flatZi[z * c + k] != ziL[z * c + k]) {
                    if (cause == null) {
                        zoneC.incrementAndGet(z);
                    }
                    fields.add("zone " + z + " cards");
                    exact = false;
                    what.append(String.format(" zone%d slot%d %d->%d;", z, k, ziL[z * c + k], flatZi[z * c + k]));
                    if (post) {
                        what.append(" zone").append(z).append(" predicted ")
                                .append(java.util.Arrays.toString(java.util.Arrays.copyOfRange(ziL, z * c, z * c + c)))
                                .append(" actual ")
                                .append(java.util.Arrays.toString(java.util.Arrays.copyOfRange(flatZi, z * c, z * c + c)))
                                .append(';');
                    }
                    break;
                }
            }
        }
        final int fd = ZoneEncode.CARD_FEAT_DIM;
        final boolean[] fDiff = new boolean[fd];
        for (int slot = 0; slot < flatZi.length; slot++) {
            for (int f = 0; f < fd; f++) {
                if (Math.abs(flatZf[slot * fd + f] - zfL[slot * fd + f]) > 1e-6f) {
                    if (!fDiff[f]) {
                        what.append(String.format(" feat%d@slot%d card%d %.3f->%.3f;", f, slot, ziL[slot],
                                zfL[slot * fd + f], flatZf[slot * fd + f]));
                    }
                    fDiff[f] = true;
                }
            }
        }
        for (int f = 0; f < fd; f++) {
            if (fDiff[f]) {
                if (cause == null) {
                    featC.incrementAndGet(f);
                }
                fields.add("card " + featName(f));
                exact = false;
            }
        }
        for (int i = 0; i < Math.min(scL.length, 256); i++) {
            if (Math.abs(scL[i] - scC[i]) > 1e-6f) {
                if (cause == null) {
                    scalC.incrementAndGet(i);
                }
                fields.add("scalar " + scalarName(i));
                exact = false;
                what.append(String.format(" scalar%d %.3f->%.3f;", i, scL[i], scC[i]));
            }
        }
        if (!post && !liL.equals(java.util.Arrays.deepToString(eC.lib.grid()))) {
            FIDC_LIB.incrementAndGet();
            exact = false;
            what.append(" library view differs;");
        }
        if (cause != null) {
            // a gated rollout: tallied under its cause only, not in the plain readout above
            FIDG_TOTAL.incrementAndGet();
            if (!exact && !FID_CAUSE.isEmpty() && cause.contains(FID_CAUSE) && FID_CAUSE_PRINTED.incrementAndGet() <= 30) {
                System.out.println("FIDELITY CAUSE DIFF [" + cause + "] game " + gameId() + " turn "
                        + live.getPhaseHandler().getTurn() + ":" + what);
            }
            final long[] a = FIDG_N.computeIfAbsent(cause, k -> new long[2]);
            synchronized (a) {
                a[0]++;
                a[1] += exact ? 1 : 0;
            }
            final java.util.concurrent.ConcurrentHashMap<String, Long> m =
                    FIDG_FIELDS.computeIfAbsent(cause, k -> new java.util.concurrent.ConcurrentHashMap<>());
            for (String f : fields) {
                m.merge(f, 1L, Long::sum);
            }
            return;
        }
        if (post) {
            for (String f : fields) {
                FIDP_FIELDS.merge(f, 1L, Long::sum);
            }
        }
        nC.incrementAndGet();
        if (exact) {
            exC.incrementAndGet();
        } else if (printed.incrementAndGet() <= 25) {
            System.out.println("COPY FIDELITY DIFF " + which + " (seat live " + sL + " copy " + sC + "):" + what);
        }
    }

    static String copyFidelityReadout() {
        return copyFidelityReadout(FIDC_N, FIDC_EXACT, FIDC_ZONE, FIDC_FEAT, FIDC_SCALAR,
                "COPY FIDELITY (fresh copy vs live, no combat)")
                + copyFidelityReadout(FIDP_N, FIDP_EXACT, FIDP_ZONE, FIDP_FEAT, FIDP_SCALAR,
                "POST-COMBAT FIDELITY (resolved copy vs overlay prediction, plain outcomes)")
                + fieldsLine("    plain outcomes, fields differing (share of pairs)", FIDP_FIELDS, FIDP_N.get())
                + causeReadout();
    }

    private static String fieldsLine(String label, java.util.Map<String, Long> m, long n) {
        if (n == 0 || m.isEmpty()) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(label).append(':');
        m.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue(), x.getValue())).limit(12)
                .forEach(e -> sb.append(String.format(" %s %.1f%%;", e.getKey(), 100.0 * e.getValue() / n)));
        return sb.append(System.lineSeparator()).toString();
    }

    private static String causeReadout() {
        if (FIDG_N.isEmpty()) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(String.format("  POST-COMBAT FIDELITY BY GATE CAUSE (gated rollouts,"
                + " %,d pairs), the 60 most rolled: pairs, exact, fields differing (share of the cause's pairs)%n",
                FIDG_TOTAL.get()));
        FIDG_N.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue()[0], x.getValue()[0])).limit(60).forEach(e -> {
            final long n = e.getValue()[0];
            sb.append(String.format("    %,6d  exact %5.1f%%  %s%n", n, 100.0 * e.getValue()[1] / n, e.getKey()));
            sb.append(fieldsLine("              ", FIDG_FIELDS.getOrDefault(e.getKey(), new java.util.concurrent.ConcurrentHashMap<>()), n));
        });
        return sb.toString();
    }

    private static String copyFidelityReadout(java.util.concurrent.atomic.AtomicLong nA,
            java.util.concurrent.atomic.AtomicLong exA, java.util.concurrent.atomic.AtomicLongArray zoneA,
            java.util.concurrent.atomic.AtomicLongArray featA, java.util.concurrent.atomic.AtomicLongArray scalA,
            String label) {
        final long n = nA.get();
        if (n == 0) {
            return "";
        }
        final StringBuilder sb = new StringBuilder(String.format(
                "  %s: %,d pairs, %.1f%% exact; zones differing:", label, n, 100.0 * exA.get() / n));
        for (int z = 0; z < zoneA.length(); z++) {
            if (zoneA.get(z) > 0) sb.append(String.format(" z%d %.1f%%", z, 100.0 * zoneA.get(z) / n));
        }
        sb.append("; card features:");
        for (int f = 0; f < featA.length(); f++) {
            if (featA.get(f) > 0) sb.append(String.format(" f%d %.1f%%", f, 100.0 * featA.get(f) / n));
        }
        sb.append("; scalars:");
        for (int i = 0; i < scalA.length(); i++) {
            if (scalA.get(i) > 0) sb.append(String.format(" s%d %.1f%%", i, 100.0 * scalA.get(i) / n));
        }
        if (nA == FIDC_N) {
            sb.append(String.format("; library view %.1f%%", 100.0 * FIDC_LIB.get() / n));
        }
        sb.append(System.lineSeparator());
        return sb.toString();
    }

    /**
     * -Daz.trace=tracenet:TEXT: print every net decision whose prompt or any option mentions TEXT (case-insensitive), with
     * each option's probability, its entity and that entity's controller, and the pick -- to read one decision exactly
     * as the policy saw it.
     */
    static final String TRACE_NET = AzFlags.on("tracenet") ? AzFlags.traceText("tracenet").toLowerCase() : "";

    private static void traceDecision(Game g, int seat, String type, String prompt, List<ExternalDecisionOption> options,
                                      float[] probs, int pick) {
        boolean hit = String.valueOf(prompt).toLowerCase().contains(TRACE_NET);
        for (ExternalDecisionOption o : options) {
            hit |= String.valueOf(o.description).toLowerCase().contains(TRACE_NET)
                    || String.valueOf(o.cardName).toLowerCase().contains(TRACE_NET);
        }
        if (!hit) {
            return;
        }
        final StringBuilder sb = new StringBuilder(String.format("NETTRACE seat %d turn %d %s type=%s prompt=%s%n", seat,
                g.getPhaseHandler().getTurn(), g.getPhaseHandler().getPhase(), type,
                String.valueOf(prompt).split("\\R")[0]));
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            String ctl = "";
            if (o.entityId > 0) {
                final forge.game.card.Card c = g.findById(o.entityId);
                if (c != null && c.getController() != null) {
                    ctl = " [entity #" + o.entityId + " " + c.getName() + " controlled by seat "
                            + g.getRegisteredPlayers().indexOf(c.getController()) + "]";
                }
            }
            if (o.entityId <= 0 && o.cardName != null && !o.cardName.isEmpty()) {
                // a candidate that names its card without a board entity (an unless-cost's or a confirm's asking card)
                ctl = " [card " + o.cardName + (ZoneEncode.indexOf(o.cardName) == ZoneEncode.padIdx() ? ", NOT IN THE CARD INDEX" : "")
                        + "]";
            }
            if (o.secondaryEntityId > 0 && !o.secondaryIsPlayerEntity) {
                final forge.game.card.Card sc = g.findById(o.secondaryEntityId);
                if (sc != null) {
                    ctl += " [second card #" + o.secondaryEntityId + " " + sc.getName() + "]";
                }
            }
            String amounts = "";
            try {
                final float[] af = o.actionFeatures();
                final int ab = CandidateFeatures.ABIL_OFF;
                final int in = CandidateFeatures.INTERACT_OFF;
                if (af[ab + 5] != 0 || af[ab + 6] != 0 || af[ab + 7] != 0 || af[in + 14] != 0 || af[in + 15] != 0) {
                    amounts = String.format(" {P/T %+.0f/%+.0f%s, damage %.0f, kills target %s}", af[ab + 5] * 10,
                            af[ab + 6] * 10, af[ab + 7] != 0 ? " variable" : "", af[in + 14] * 10,
                            af[in + 15] != 0 ? "yes" : "no");
                }
                final int et = CandidateFeatures.EXTRA_OFF + CandidateFeatures.ETB_AT;
                if (af[et] != 0) {
                    amounts += String.format(" {enters trigger: targets theirs %.0f, ours %.0f%s}", af[et + 1] * 5,
                            af[et + 2] * 5, af[et + 3] != 0 ? ", IDLE" : "");
                }
            } catch (RuntimeException ignored) {
                Failures.fail("NetAgent.traceDecision.amounts", ignored);
                // the trace must never change a decision
            }
            sb.append(String.format("  %s p=%.3f %s (%s)%s%s%n", i == pick ? "*" : " ", probs[i], o.description,
                    o.optionType, ctl, amounts));
        }
        try {
            // what the decider held: its hand, its untapped lands, and whose turn it is (read only)
            final Player me = g.getRegisteredPlayers().get(seat);
            final StringBuilder hand = new StringBuilder();
            for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Hand)) {
                hand.append(hand.length() == 0 ? "" : "; ").append(c.getName());
            }
            int lands = 0;
            int untapped = 0;
            for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                if (c.isLand()) {
                    lands++;
                    untapped += c.isTapped() ? 0 : 1;
                }
            }
            final Player active = g.getPhaseHandler().getPlayerTurn();
            sb.append(String.format("  game@%x active=seat %d lands %d untapped %d hand(%d): %s%n",
                    System.identityHashCode(g), g.getRegisteredPlayers().indexOf(active), lands, untapped,
                    me.getCardsIn(forge.game.zone.ZoneType.Hand).size(), hand));
        } catch (RuntimeException ignored) {
            Failures.fail("NetAgent.traceDecision.board", ignored);
            // the trace must never change a decision
        }
        System.out.print(sb);
    }

    /** -Daz.trace=spellprobe@6+8: at every spell decision this agent makes on those turns,
     *  each candidate is cast on a COPY and resolved, and the board it leaves is valued by the policy's value head and
     *  by the solver's value net, from the decider's seat. "(pass)" is the copy with nothing cast. Printed as PROBE
     *  lines; the live game, the decision and the corpus are untouched (the probe has its own scratch). */
    static final java.util.Set<Integer> PROBE_TURNS = new java.util.HashSet<>();
    static {
        if (AzFlags.on("spellprobe")) {
            PROBE_TURNS.addAll(AzFlags.traceTurns("spellprobe"));
        }
    }
    /** Aimed rollouts (SelfPlay rollaim): 0 = off; else the value gap at which a base game's decision is aimed. */
    private double aimGap;
    /* The aim judges the resolved boards with the combat solver's value net -- the judge, held fixed while the policy
     * trains -- not the policy's own value head, which rides on a trunk the policy loss moves: its disagreements with the
     * policy are then not the policy disagreeing with itself. */
    /** -Daz.trace=aimlog (default off): probe every main-phase spell pick with two or more spell candidates, as the
     *  aim does, and append the aiming judge's value of each candidate to PATH, one line per decision. It changes no
     *  pick: it is a measurement of how much the choice between spells matters. */
    static final String AIM_LOG = AzFlags.tracePath("aimlog");
    private static java.io.PrintWriter aimLogOut;

    private static synchronized void aimLogLine(String line) {
        if (aimLogOut == null) {
            try {
                final java.io.File f = new java.io.File(AIM_LOG);
                final boolean fresh = !f.exists() || f.length() == 0;
                aimLogOut = new java.io.PrintWriter(new java.io.FileWriter(f, true));
                if (fresh) {
                    aimLogOut.println("game\tseat\tturn\tdecision\tpick\tvalues");
                }
            } catch (java.io.IOException e) {
                throw new IllegalStateException("cannot open -Daz.trace=aimlog " + AIM_LOG, e);
            }
        }
        aimLogOut.println(line);
        aimLogOut.flush();
    }

    void setAim(double gap) {
        this.aimGap = gap;
    }

    static final java.util.concurrent.atomic.AtomicLong AIM_PROBED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AIM_FOUND = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AIM_NANOS = new java.util.concurrent.atomic.AtomicLong();
    /** Probe candidates left unvalued because the option does not fix every choice of the cast (see probeValues). */
    static final java.util.concurrent.atomic.AtomicLong PROBE_UNBUNDLED = new java.util.concurrent.atomic.AtomicLong();
    /** Trace only (-Daz.tracecast): probe failures whose stack was printed. */
    static final java.util.concurrent.atomic.AtomicLong PROBE_FAIL_DUMPS = new java.util.concurrent.atomic.AtomicLong();
    /** What a spell probe on a copy failed with, by kind, with the first stack and game of each (Fizzle's readout). */
    static final FailureKinds PROBE_FAIL_KINDS = new FailureKinds();
    static final java.util.concurrent.atomic.AtomicLong PROBE_TARGET_LOST = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROBE_PLAN_LOST = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROBE_TARGETED = new java.util.concurrent.atomic.AtomicLong();
    /** Probe candidates left unvalued because their resolution asked someone a choice (RolloutController.STRICT). */
    static final java.util.concurrent.atomic.AtomicLong PROBE_CHOICE = new java.util.concurrent.atomic.AtomicLong();
    /** Planned casts that left mana floating: Forge paid from other sources than the plan's floated mana. */
    static final java.util.concurrent.atomic.AtomicLong PROBE_POOL_LEFT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROBE_PLANNED = new java.util.concurrent.atomic.AtomicLong();

    private static boolean isSpell(ExternalDecisionOption o) {
        return !o.isPass && o.sourceAbility != null && !o.sourceAbility.isLandAbility();
    }

    /**
     * A probe's seed and whether it shuffles our library on each copy: {seed, shuffle}. Set by the pass and loot aims:
     * our library's order is hidden from us, so a draw on the copy must not read the real top card, and averaging over
     * samples needs a seed per sample. While it is set, our seat's discard on the copy is the hand solver's.
     */
    static final ThreadLocal<long[]> PROBE_SALT = new ThreadLocal<>();

    private long stateSeed(Game g, int seat) {
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        return ph.getTurn() * 1_000_003L + (ph.getPhase() == null ? 0 : ph.getPhase().ordinal()) * 7_919L
                + seat * 131L + decisionIndex * 31L;
    }

    /**
     * The judge's value of the {@code only} candidates' resolved boards, averaged over {@code samples} copies, each with
     * our library reshuffled: NaN for a candidate any sample could not value.
     */
    private float[] judgeMean(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options,
                              boolean[] only, int samples) {
        if (!valuer.hasJudge()) {
            throw new IllegalStateException("the aim needs a solver value net (solvervalue)");
        }
        final int row = 1;
        final float[] sum = new float[options.size()];
        final int[] n = new int[options.size()];
        final long t0 = System.nanoTime();
        for (int k = 0; k < samples; k++) {
            PROBE_SALT.set(new long[]{stateSeed(g, seat) + k * 0x9E3779B97F4A7C15L, 1});
            final float[][] pv;
            try {
                pv = probeValues(ctl, g, seat, options, new String[options.size()], only, valuer.hasJudge());
            } finally {
                PROBE_SALT.remove();
            }
            for (int i = 0; i < options.size(); i++) {
                if (only[i] && pv[2][i] > 0f && !Float.isNaN(pv[row][i])) {
                    sum[i] += pv[row][i];
                    n[i]++;
                }
            }
        }
        JUDGE_NANOS.addAndGet(System.nanoTime() - t0);
        final float[] m = new float[options.size()];
        for (int i = 0; i < m.length; i++) {
            m[i] = n[i] == samples ? sum[i] / samples : Float.NaN;
        }
        return m;
    }


    /**
     * The crack-back plan's override of the policy's pick, after the lethal and combat-trick picks and before the
     * rollout bookkeeping, so a base game and its replays make the same choice. -1 = keep the pick.
     */
    private int afterPick(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                          float[] logits, int pick, String[] by, VetoMask vm) {
        final int j = afterPickVetoed(ctl, g, seat, type, options, logits, pick, by, vm);
        final int played = j >= 0 ? j : pick;
        if (played >= 0 && played < options.size() && sorceryActivation(options.get(played))) {
            SORC_PLAYED_BY.computeIfAbsent(options.get(played).sourceAbility.getHostCard().getName() + " by "
                    + (j >= 0 && by[0] != null ? by[0] : "policy"), k -> new java.util.concurrent.atomic.AtomicLong())
                    .incrementAndGet();
        }
        // *** A WITHHELD CARD STAYS IN HAND FOR THE REST OF THE TURN (an idle replay, SelfPlay.ROLL_IDLE_ALL). *** Last,
        // after every rule and the fizzle fallback, any of which could otherwise land back on it.
        if (ctl.withholdName == null || !"spell".equals(type) || g.getPhaseHandler() == null
                || g.getPhaseHandler().getTurn() != ctl.withholdTurn) {
            return j;
        }
        final int fin = j >= 0 ? j : pick;
        if (fin < 0 || fin >= options.size() || !withheld(ctl, options.get(fin))) {
            return j;
        }
        int best = -1;
        for (int i = 0; i < options.size(); i++) {
            if (!withheld(ctl, options.get(i)) && (best < 0 || logits[i] > logits[best])) {
                best = i;
            }
        }
        if (best >= 0) {
            by[0] = "withhold";
            IDLE_WITHHOLD_REPLACED.incrementAndGet();
            return best;
        }
        return j;
    }

    private static boolean withheld(ExternalController ctl, ExternalDecisionOption o) {
        return !o.isPass && o.sourceAbility != null && o.sourceAbility.getHostCard() != null
                && ctl.withholdName.equals(o.sourceAbility.getHostCard().getName());
    }

    /**
     * The option to replay at an IDLE cast (SelfPlay.ROLL_IDLE_ALL): when {@code pick} casts a permanent whose own enters
     * trigger is removal with nothing of the opponent's to aim at (EtbTargets.idle), or a spell every payment of which
     * sacrifices a mana source (ManaPlans.needsSacrifice: Black Lotus), the index of the plain pass; else -1. The replay
     * passes there and keeps the card in hand for the rest of the turn: "not now", not "after combat".
     */
    static int idlePass(ExternalController ctl, List<ExternalDecisionOption> options, int pick) {
        if (pick < 0 || pick >= options.size()) {
            return -1;
        }
        final ExternalDecisionOption o = options.get(pick);
        final forge.game.spellability.SpellAbility sa = o.sourceAbility;
        if (o.isPass || o.holdWindow >= 0 || sa == null || !sa.isSpell() || sa.getHostCard() == null
                || sa.getHostCard().isLand()) {
            return -1;
        }
        final forge.game.player.Player me = ctl.getPlayer();
        boolean idle = EtbTargets.idle(EtbTargets.of(sa, me));
        if (!idle && sacrificesForMana(me)) {
            idle = ManaPlans.needsSacrifice(ManaPlans.payableSources(me), sa, me);
        }
        if (!idle) {
            return -1;
        }
        for (int i = 0; i < options.size(); i++) {
            if (options.get(i).isPass && options.get(i).holdWindow < 0 && options.get(i).sourceAbility == null) {
                return i;
            }
        }
        return -1;
    }

    /** Does this player control a mana ability that sacrifices its source? (the cheap gate before a payment solve) */
    private static boolean sacrificesForMana(forge.game.player.Player me) {
        for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            for (forge.game.spellability.SpellAbility m : c.getManaAbilities()) {
                if (m.getPayCosts() != null) {
                    for (forge.game.cost.CostPart part : m.getPayCosts().getCostParts()) {
                        if (part instanceof forge.game.cost.CostSacrifice) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    static final java.util.concurrent.atomic.AtomicLong IDLE_WITHHELD = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong IDLE_WITHHOLD_REPLACED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The option to replay at a creature cast INTO OUR OWN SWEEPER (SelfPlay.ROLL_SWEEP_HOLD): when {@code pick} casts a
     * creature spell while our hand holds a sweeper that would take that creature with the rest ({@link #sweptBy}), the
     * policy's best option (by {@code logits}) that casts no creature -- a non-creature spell, an ability, a land, a
     * hold of a non-creature, the pass; else -1. The replay plays it and keeps that creature in hand until our next turn
     * (ExternalController.sweepBanName). Never a creature: holding one creature to cast another into the same sweeper
     * asks nothing.
     */
    static int sweepHold(ExternalController ctl, List<ExternalDecisionOption> options, int pick, float[] logits) {
        if (pick < 0 || pick >= options.size() || options.get(pick).holdWindow >= 0
                || !castsCreature(options.get(pick).sourceAbility)
                || sweeperFor(ctl.getPlayer(), options.get(pick).sourceAbility.getHostCard()) == null) {
            return -1;
        }
        int best = -1;
        for (int i = 0; i < options.size() && i < logits.length; i++) {
            if (!options.get(i).searchOnly && !castsCreature(castOf(options.get(i)))
                    && (best < 0 || logits[i] > logits[best])) {
                best = i;
            }
        }
        return best;
    }

    /** The cast an option makes: its own ability, or for a hold plan the cast it holds (null for the plain pass). */
    private static forge.game.spellability.SpellAbility castOf(ExternalDecisionOption o) {
        if (o.isPass && o.holdWindow < 0) {
            return null;
        }
        return o.sourceAbility == null && o.holdOf != null ? o.holdOf.sourceAbility : o.sourceAbility;
    }

    /** Is {@code sa} a creature spell (an adventure or other non-creature half of a creature card is not)? */
    static boolean castsCreature(forge.game.spellability.SpellAbility sa) {
        return sa != null && sa.isSpell() && sa.getHostCard() != null
                && sa.getApi() == forge.game.ability.ApiType.PermanentCreature;
    }

    /**
     * The card in {@code me}'s hand, other than {@code t}, that sweeps {@code t} off the battlefield once it is cast, or
     * null. A mass
     * destroy, sacrifice or return from the battlefield whose filter takes it, or mass damage or a mass -X/-X at least
     * its toughness, read over each spell and its sub-abilities: Day of Judgment, not a one-sided sweeper that spares
     * our own side.
     */
    static forge.game.card.Card sweeperFor(forge.game.player.Player me, forge.game.card.Card t) {
        for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Hand)) {
            if (c.equals(t)) {
                continue;
            }
            for (forge.game.spellability.SpellAbility sa : c.getSpells()) {
                if (sweepsIn(sa, t, me)) {
                    return c;
                }
                // a modal spell's modes are not sub-abilities: each one read on its own (Slagstorm's "3 damage to each
                // creature"), as the spell options expand them (ExternalController.expandableModes)
                if (sa.getApi() == forge.game.ability.ApiType.Charm && sa.getActivatingPlayer() == null) {
                    sa.setActivatingPlayer(me);     // the modes' own reads (who is "you") need a caster
                }
                final List<forge.game.spellability.AbilitySub> modes = sa.getApi() == forge.game.ability.ApiType.Charm
                        ? ExternalController.expandableModes(sa) : null;
                if (modes != null) {
                    for (forge.game.spellability.AbilitySub m : modes) {
                        if (sweepsIn(m, t, me)) {
                            return c;
                        }
                    }
                }
            }
        }
        return null;
    }

    /** Does {@code sa} or one of its sub-abilities sweep {@code t}? */
    private static boolean sweepsIn(forge.game.spellability.SpellAbility sa, forge.game.card.Card t,
                                    forge.game.player.Player me) {
        for (forge.game.spellability.SpellAbility s = sa; s != null; s = s.getSubAbility()) {
            if (sweeps(s, t, me)) {
                return true;
            }
        }
        return false;
    }

    /**
     * The best cast (by {@code logits}) of a sweeper that takes at least one of their creatures, when {@code pick} is not
     * one (SelfPlay.ROLL_SWEEP_NOW); else -1. A sweep cast: a non-creature spell whose effect, or a sub-ability's, sweeps
     * a creature of theirs on the battlefield ({@link #sweeps}).
     */
    static int sweepNow(ExternalController ctl, Game g, List<ExternalDecisionOption> options, int pick, float[] logits) {
        if (pick < 0 || pick >= options.size() || sweepCast(ctl, g, options.get(pick))) {
            return -1;
        }
        int best = -1;
        for (int i = 0; i < options.size() && i < logits.length; i++) {
            if (!options.get(i).searchOnly && options.get(i).holdWindow < 0 && sweepCast(ctl, g, options.get(i))
                    && (best < 0 || logits[i] > logits[best])) {
                best = i;
            }
        }
        return best;
    }

    private static boolean sweepCast(ExternalController ctl, Game g, ExternalDecisionOption o) {
        final forge.game.spellability.SpellAbility sa = castOf(o);
        if (sa == null || !sa.isSpell() || castsCreature(sa) || sa.getHostCard() == null) {
            return false;
        }
        final forge.game.player.Player me = ctl.getPlayer();
        // a modal spell's option carries its mode on featureAbility (the charm with that mode as its sub-ability)
        final forge.game.spellability.SpellAbility read = o.sourceAbility == sa && o.featureAbility != null
                ? o.featureAbility : sa;
        boolean theirs = false;
        for (forge.game.card.Card c : g.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            if (c.isCreature() && !me.equals(c.getController()) && sweepsIn(read, c, me)) {
                theirs = true;
                break;
            }
        }
        return theirs && coversOurs(read, me);
    }

    /**
     * *** A SWEEP-NOW SWEEPER IS A WRATH: IT TAKES OUR CREATURES TOO. *** Does the sweep's filter cover a creature of
     * ours -- one we control, or, with none on the battlefield, a creature card we own (hand, library, graveyard)? Read
     * on the filter alone (no damage against toughness): Seismic Rupture is a wrath for a deck with a non-flyer; a
     * one-sided sweeper (Seeker's Folly's "creatures your opponents control") is not one, and gets no sweep-now replay.
     */
    private static boolean coversOurs(forge.game.spellability.SpellAbility sa, forge.game.player.Player me) {
        final java.util.List<forge.game.card.Card> ours = new java.util.ArrayList<>();
        for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            if (c.isCreature()) {
                ours.add(c);
            }
        }
        if (ours.isEmpty()) {
            for (forge.game.zone.ZoneType z : new forge.game.zone.ZoneType[]{forge.game.zone.ZoneType.Hand,
                    forge.game.zone.ZoneType.Library, forge.game.zone.ZoneType.Graveyard}) {
                for (forge.game.card.Card c : me.getCardsIn(z)) {
                    if (c.isCreature()) {
                        ours.add(c);
                    }
                }
            }
        }
        for (forge.game.spellability.SpellAbility s = sa; s != null; s = s.getSubAbility()) {
            final String valid = sweepFilter(s);
            if (valid == null) {
                continue;
            }
            for (forge.game.card.Card c : ours) {
                try {
                    if (c.isValid(valid.split(","), me, s.getHostCard(), s)) {
                        return true;
                    }
                } catch (RuntimeException e) {
                    Failures.fail("NetAgent.coversOurs", e);
                }
            }
        }
        return false;
    }

    /** The card filter of a sweep effect ({@link #sweeps}'s kinds), or null for any other effect. */
    private static String sweepFilter(forge.game.spellability.SpellAbility s) {
        final forge.game.ability.ApiType api = s.getApi();
        if (api == forge.game.ability.ApiType.DestroyAll || api == forge.game.ability.ApiType.DamageAll
                || api == forge.game.ability.ApiType.PumpAll || api == forge.game.ability.ApiType.SacrificeAll) {
            return s.getParam("ValidCards");
        }
        if (api == forge.game.ability.ApiType.ChangeZoneAll && "Battlefield".equals(s.getParam("Origin"))) {
            return s.getParam("ChangeType");
        }
        if (api == forge.game.ability.ApiType.Sacrifice && "Player".equals(s.getParam("Defined"))) {
            return s.getParam("SacValid");
        }
        return null;
    }

    private static boolean sweeps(forge.game.spellability.SpellAbility s, forge.game.card.Card t,
                                  forge.game.player.Player me) {
        final forge.game.ability.ApiType api = s.getApi();
        final String valid = sweepFilter(s);
        if (valid == null) {
            return false;
        }
        try {
            if (!t.isValid(valid.split(","), me, s.getHostCard(), s)) {
                return false;
            }
        } catch (RuntimeException e) {
            Failures.fail("NetAgent.sweeps", e);
            return false;
        }
        if (api == forge.game.ability.ApiType.DamageAll) {
            return CandidateFeatures.liveAmount(s.getHostCard(), s.getParam("NumDmg"), s) >= t.getNetToughness();
        }
        if (api == forge.game.ability.ApiType.PumpAll) {
            return -CandidateFeatures.liveAmount(s.getHostCard(), s.getParam("NumDef"), s) >= t.getNetToughness();
        }
        if (api == forge.game.ability.ApiType.Sacrifice) {
            // every player sacrifices N (Blasphemous Edict): t is taken for certain only when N reaches its controller's
            // creatures the filter covers, t itself counted when it is not on the battlefield yet (a creature held)
            final forge.game.player.Player p = t.getController();
            int count = t.isInZone(forge.game.zone.ZoneType.Battlefield) ? 0 : 1;
            for (forge.game.card.Card c : p.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                try {
                    if (c.isCreature() && c.isValid(valid.split(","), me, s.getHostCard(), s)) {
                        count++;
                    }
                } catch (RuntimeException e) {
                    Failures.fail("NetAgent.sweeps", e);
                }
            }
            final String amt = s.getParam("Amount");
            return (amt == null ? 1 : CandidateFeatures.liveAmount(s.getHostCard(), amt, s)) >= count;
        }
        return true;
    }

    /**
     * {@code pick}, or while a sweep-hold ban lasts and {@code pick} casts (or holds) the banned creature, the
     * best-scored option that does not. Applied to every pick, the policy's and the solvers' alike.
     */
    private static int sweepBan(ExternalController ctl, Game g, String type, List<ExternalDecisionOption> options,
                                float[] logits, int pick, String[] by) {
        if (ctl.sweepBanName == null || g.getPhaseHandler() == null || !sweepBanLive(ctl, g)
                || !"spell".equals(type) || pick < 0 || pick >= options.size() || !sweepBanned(ctl, options.get(pick))) {
            return pick;
        }
        int best = -1;
        for (int i = 0; i < options.size() && i < logits.length; i++) {
            if (!options.get(i).searchOnly && !sweepBanned(ctl, options.get(i))
                    && (best < 0 || logits[i] > logits[best])) {
                best = i;
            }
        }
        if (best < 0) {
            return pick;
        }
        by[0] = "sweepban";
        SWEEP_BAN_REPLACED.incrementAndGet();
        return best;
    }

    /** Is the sweep-hold ban on now (before our next turn)? */
    static boolean sweepBanLive(ExternalController ctl, Game g) {
        return g.getPhaseHandler().getTurn() < ctl.sweepBanUntil;
    }

    private static boolean sweepBanned(ExternalController ctl, ExternalDecisionOption o) {
        final forge.game.spellability.SpellAbility sa = castOf(o);
        return castsCreature(sa) && ctl.sweepBanName.equals(sa.getHostCard().getName());
    }

    /** Sweep-hold replays that started a ban; banned casts the ban replaced. */
    static final java.util.concurrent.atomic.AtomicLong SWEEP_HELD = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SWEEP_BAN_REPLACED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The picks of the combat search (the {@code by} labels afterPick0 gives them), which the veto never judges: the
     * pre-combat root and its combat actions, the ambush, the opponent's pre-combat window and its bind, and the forced
     * bloodthirst cast. *** A HOLD'S CAST AT ITS WINDOW IS JUDGED. *** (HoldOptions: "hold Aetherize until their combat"
     * falls back to their end step when they do not attack, where it bounces nothing.) The hold was chosen a turn
     * earlier, on a board its window may no longer have.
     */
    private static final java.util.Set<String> COMBAT_SEARCH = java.util.Set.of(
            "precombat", "combataction", "ambush", "oppprecombat", "bind", "bloodthirst", "payoffheld");

    /** Held casts the veto stopped at their window (the plan lapsed into a pass). */
    static final java.util.concurrent.atomic.AtomicLong HOLD_VETOED = new java.util.concurrent.atomic.AtomicLong();

    private int afterPickVetoed(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                                float[] logits, int pick, String[] by, VetoMask vm) {
        harmPassOf = null;                                 // a new decision: its pass is valued afresh
        int j = afterPick0(ctl, g, seat, type, options, logits, pick, by);
        // *** THE BUNDLED TARGET IS SEARCHED ONLY ON A PICK THE POLICY KEEPS. *** A cast the policy picked keeps its
        // choice of what to cast and has its bundled target searched (TargetSearch.pwPick) -- but only after every
        // search above left the policy's pick standing. Run first, a re-aimed cast returned before the searches that own
        // their windows (OppPreCombat and Bind at their beginning of combat, Ambush, holds and Bind in their combat, the
        // pre-combat search in our first main phase) could hold it or play another line.
        if (j < 0 && "spell".equals(type) && valuer.hasJudge() && !Ablation.off(Ablation.Part.SEARCHES, seat)
                && pick >= 0 && pick < options.size()) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = TargetSearch.pwPick(ctl, this, g, options, pick));
            if (out[0] >= 0 && out[0] != pick) {
                by[0] = "pwaim";
                j = out[0];
            }
        }
        final int fin = j >= 0 ? j : pick;
        // *** A VETO JUDGES EVERY PICK BUT THE COMBAT SEARCH'S. *** The combat search (COMBAT_SEARCH) values its lines
        // through the combat and after the turn ends, so a one-ply veto has nothing to add to them. Any other rule's pick
        // is a one-ply judge reading and shares the judge's blind spot for what wears off at end of turn: the walker
        // rule's -3 pump of our own creature after combat (Liliana of the Dark Realms) read as lasting and spent the
        // walker for nothing; the veto's end-step comparison is what catches it.
        if (j >= 0 && COMBAT_SEARCH.contains(by[0]) || !fizzles(ctl, g, seat, type, options, fin, j < 0)) {
            return j;
        }
        if (j >= 0 && "hold".equals(by[0])) {
            // *** A VETOED HOLD LAPSES INTO A PASS, NOT INTO THE POLICY'S NEXT CAST. *** In their combat Bind passes every
            // policy cast; falling down the policy's ranking here would cast one past it.
            for (int i = 0; i < options.size(); i++) {
                if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                    HOLD_VETOED.incrementAndGet();
                    return i;
                }
            }
        }
        // the policy's own SAMPLED pick: masked and drawn again (Fizzle.RESAMPLED); a rule's pick and greedy play fall below
        if (vm != null && j < 0) {
            final int r = resampleMasked(ctl, g, seat, type, options, logits, fin, vm);
            if (r >= 0) {
                return r;
            }
        }
        // *** A VETOED PICK FALLS TO THE POLICY'S NEXT CHOICE. *** Down the policy's own ranking: the next option is
        // taken unless it is a cast that also changes nothing, which is checked the same way, and so on.
        final Integer[] order = new Integer[options.size()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (x, y) -> Float.compare(logits[y], logits[x]));
        int checks = 1;
        int pass = -1;
        for (int k : order) {
            if (options.get(k).isPass) {
                pass = k;
            }
        }
        for (int k : order) {
            // the walk is the policy's next choice: greedy play never steps onto a search-only option
            if (k == fin || vm == null && options.get(k).searchOnly) {
                continue;
            }
            final ExternalDecisionOption o = options.get(k);
            if (o.isPass || !isSpell(o)) {
                markVetoSub(by);
                Fizzle.fellTo(o.isPass ? "pass" : "other");
                if (Fizzle.TRACE > 0) {
                    System.out.println("FIZZLE FELL TO " + (o.isPass ? "(pass)" : o.description));
                }
                return k;
            }
            if (checks >= Fizzle.MAX_CHECKS) {
                break;
            }
            checks++;
            if (!fizzles(ctl, g, seat, type, options, k, true)) {
                markVetoSub(by);
                Fizzle.fellTo("next cast");
                if (Fizzle.TRACE > 0) {
                    System.out.println("FIZZLE FELL TO " + o.description);
                }
                return k;
            }
        }
        Fizzle.fellTo("pass (cap)");
        if (pass >= 0) {
            markVetoSub(by);
        }
        return pass >= 0 ? pass : j;
    }

    /** A sampled decision's masked resample (resampleMasked): the options masked, and their total probability. */
    static final class VetoMask {
        boolean[] masked;
        /** The probability left on the unmasked options, summed: the redraw's normaliser. */
        double left;
    }

    /**
     * The policy's own sampled pick was vetoed: check EVERY cast at this decision, mask the vetoed ones, and draw again
     * from {@code probs} renormalised over the rest, with the agent's own generator.
     *
     * <p>*** EVERY CAST, NOT ONLY THE ONES DRAWN. *** The row records mu = p(pick) / p(unmasked), the probability the
     * actor really played the pick with, only if the mask is the whole vetoed set: a vetoed option never drawn still
     * takes its share of every redraw. Masking only what was drawn would record a larger mu than the actor used.
     * A pass or a non-cast is never vetoed, so the draw always lands; the mask is applied in training through cand_flags
     * bit 2, so the trainer's softmax is the one the actor sampled from.
     */
    private int resampleMasked(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                               float[] probs, int vetoedPick, VetoMask vm) {
        final int n = options.size();
        final boolean[] m = new boolean[n];
        m[vetoedPick] = true;
        int swept = 0;
        SWEEP.set(Boolean.TRUE);
        try {
            for (int k = 0; k < n; k++) {
                if (k != vetoedPick && isSpell(options.get(k)) && fizzles(ctl, g, seat, type, options, k, true)) {
                    m[k] = true;
                    swept++;
                }
            }
        } finally {
            SWEEP.remove();
        }
        double left = 0.0;
        for (int k = 0; k < n; k++) {
            if (!m[k]) {
                left += probs[k];
            }
        }
        // every option masked can only happen with no pass offered: -1, and the caller walks the ranking as before
        if (left <= 0.0) {
            return -1;
        }
        final double u = rng.nextFloat() * left;
        double acc = 0.0;
        int pick = -1;
        for (int k = 0; k < n; k++) {
            if (!m[k]) {
                pick = k;
                acc += probs[k];
                if (u < acc) {
                    break;
                }
            }
        }
        vm.masked = m;
        vm.left = left;
        Fizzle.RESAMPLED.incrementAndGet();
        Fizzle.RESAMPLE_MASKED.addAndGet(swept + 1);
        Fizzle.RESAMPLE_SWEPT.addAndGet(swept);
        Fizzle.fellTo("masked resample");
        return pick;
    }

    /** The veto's substitute is played instead of the policy's pick. A pick another rule already owns keeps that rule's
     *  mark (and its rollout behaviour); otherwise the substitution is marked so the corpus records a rule's row. */
    private static final String VETO_SUB = "veto-sub";

    private static void markVetoSub(String[] by) {
        if (by[0] == null) {
            by[0] = VETO_SUB;
        }
    }

    /** Rollout deviations whose planned alternative the veto rejected and that played the next plausible one. */
    static final java.util.concurrent.atomic.AtomicLong DEV_VETO_REPLACED = new java.util.concurrent.atomic.AtomicLong();
    /** The loop's deviation pool: the policy's top 5 above probability 0.02 (rnad_loop --roll-topk / --roll-minp). */
    static final int VETO_FALLBACK_TOPK = 5;
    static final float VETO_FALLBACK_MINP = 0.02f;

    /**
     * The deviation to play when the planned one is vetoed: the policy's most probable option, within its top
     * {@link #VETO_FALLBACK_TOPK} and above {@link #VETO_FALLBACK_MINP}, that is neither the base game's pick nor the
     * vetoed one and passes the veto itself; -1 if none. {@code probs} are the decision's softmaxed scores.
     */
    private int vetoFallback(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                             float[] probs, int basePick, int vetoed) {
        final Integer[] order = new Integer[options.size()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (x, y) -> Float.compare(probs[y], probs[x]));
        for (int r = 0; r < Math.min(VETO_FALLBACK_TOPK, order.length); r++) {
            final int k = order[r];
            if (k == basePick || k == vetoed || probs[k] < VETO_FALLBACK_MINP) {
                continue;
            }
            if (!isSpell(options.get(k)) || !fizzles(ctl, g, seat, type, options, k, true)) {
                return k;
            }
        }
        return -1;
    }

    /**
     * The fizzle veto for a cast an effect offers right now (ExternalController.playSaFromPlayEffect, "you may cast it"):
     * true when the cast, probed on a copy, changes nothing that matters. A cast the probe cannot judge is not vetoed.
     */
    boolean vetoesCastFromEffect(ExternalController ctl, forge.game.spellability.SpellAbility sa) {
        final ExternalDecisionOption o = new ExternalDecisionOption(1, "cast from effect", "spell", -1, "", false);
        o.sourceAbility = sa;
        return fizzles(ctl, ctl.getGame(), ctl.seatIndex(), "spell", new java.util.ArrayList<>(List.of(o)), 0, false);
    }

    /** The probe's cast of a pick, read by {@link Fizzle}: [0] the first change it made (null: none), [1] "judged". */
    static final ThreadLocal<String[]> FIZZLE = new ThreadLocal<>();
    /** Set while resampleMasked checks a decision's other casts: those checks are not picks, so no veto tally counts them. */
    static final ThreadLocal<Boolean> SWEEP = new ThreadLocal<>();
    /** The last check's {@link #FIZZLE} result on this thread (diagnostic: the state probe's readout). */
    static final ThreadLocal<String[]> LAST_FIZZLE = new ThreadLocal<>();

    /**
     * {@link Fizzle}: does this option's cast change nothing that matters -- or, the policy's own pick, leave us much worse
     * than passing (the harm veto)? One probe: a copy for this option, and for the policy's pick one for the pass
     * beside it, each carrying the whole live stack and resolving it; one the copy cannot cast as the net chose it is not
     * judged (false). {@code policyPick}: the pick is the policy's own, not a solver's or rule's (Fizzle.POLICY_PICK).
     */
    private boolean fizzles(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                            int pick, boolean policyPick) {
        LAST_FIZZLE.remove();
        if (Ablation.off(Ablation.Part.FIZZLE, seat)) {
            return false;
        }
        // a sweep's checks (resampleMasked) are not picks: they count as checks, never in the veto and judge tallies
        final boolean tally = !Boolean.TRUE.equals(SWEEP.get());
        if (!"spell".equals(type) || pick < 0 || pick >= options.size() || !isSpell(options.get(pick))) {
            return false;
        }
        final forge.game.spellability.SpellAbility psa = options.get(pick).sourceAbility;
        if (UntapRamp.stepOf(psa) != null) {
            return false;                        // cast only after its untap step: a probe now could not pay for it
        }
        if (Fizzle.redundantLegend(psa)) {
            Fizzle.CHECKED.incrementAndGet();
            if (tally) {
                Fizzle.LEGEND_VETOED.incrementAndGet();
            }
            return true;                         // the legend rule would undo it: vetoed without a copy
        }
        if (Fizzle.notJudgedByBoard(psa)) {
            Fizzle.CHECKED.incrementAndGet();
            if (tally) {
                Fizzle.UNJUDGED.incrementAndGet();
                Fizzle.KIND_SKIPPED.incrementAndGet();
            }
            return false;
        }
        final String[] fz = {null, null, null};
        LAST_FIZZLE.set(fz);
        final boolean[] only = new boolean[options.size()];
        only[pick] = true;
        // the harm veto: the same probe values the pass beside the pick (once per decision: a veto's fall-through to the next
        // pick reuses it), and the judge reads both
        int pass = -1;
        for (int i = 0; i < options.size() && pass < 0; i++) {
            if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                pass = i;
            }
        }
        final boolean harm = policyPick && pass >= 0;
        final boolean passKnown = harm && harmPassOf == options && !Float.isNaN(harmPassV);
        if (harm && !passKnown) {
            only[pass] = true;
        }
        final long t0 = System.nanoTime();
        final String[] pdesc = new String[options.size()];
        FIZZLE.set(fz);
        Fizzle.POLICY_PICK.set(policyPick);
        Fizzle.TEMP_COMMAND.set(combatEffectSpent(g, psa));
        // *** THE WHOLE LIVE STACK, RESOLVED. *** Each copy carries every item of the live stack (StackCopy: the copier
        // carries spells only), the pick resolves above it and the pass lets it resolve: a pass valued with their spell
        // still waiting reads every answer to it as worse than letting it through
        final Boolean stackWas = PROBE_STACK.get();
        PROBE_STACK.set(Boolean.TRUE);
        final float[][] pv;
        try {
            pv = probeValues(ctl, g, seat, options, pdesc, only, harm);
        } finally {
            if (stackWas == null) {
                PROBE_STACK.remove();
            } else {
                PROBE_STACK.set(stackWas);
            }
            FIZZLE.remove();
            Fizzle.POLICY_PICK.remove();
            Fizzle.TEMP_COMMAND.remove();
            Fizzle.NANOS.addAndGet(System.nanoTime() - t0);
        }
        if (harm && !passKnown) {
            harmPassOf = options;
            harmPassV = pv[1][pass];
        }
        Fizzle.CHECKED.incrementAndGet();
        final ExternalDecisionOption o = options.get(pick);
        if ("loses".equals(fz[1])) {
            if (tally) {
                Fizzle.LOSS_VETOED.incrementAndGet();
                Fizzle.vetoed(o.sourceAbility.getHostCard().getName() + " (loses)");
            }
            if (tally && Fizzle.trace()) {
                System.out.println("LOSS VETO turn " + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase()
                        + " seat " + seat + ": " + o.description + " || " + fz[2]);
            }
            return true;
        }
        if (!"judged".equals(fz[1])) {
            if (!tally) {
                return false;
            }
            Fizzle.UNJUDGED.incrementAndGet();
            if ("unresolved".equals(fz[1])) {
                Fizzle.UNRESOLVED.incrementAndGet();
            }
            final String d = pdesc[pick] == null ? "" : pdesc[pick];
            final int b = d.lastIndexOf('[');
            Fizzle.unjudged(fz[1] != null ? fz[1] : b >= 0 ? d.substring(b) : "(no reason)", o.sourceAbility.getHostCard().getName());
            return false;
        }
        if (fz[0] != null) {
            // it changes something; a sacrifice must also beat passing (sacrificeWorse), and the policy's pick must not
            // leave us much worse than passing (the harm veto)
            if (sacrificeWorse(ctl, g, seat, options, pick, tally)) {
                return true;
            }
            if (!harm || Float.isNaN(pv[1][pick]) || Float.isNaN(harmPassV)) {
                return false;
            }
            final boolean worse = pv[1][pick] < harmPassV - HARM_VETO_GAP;
            if (tally) {
                HARM_CHECKED.incrementAndGet();
                if (worse) {
                    HARM_VETOED.incrementAndGet();
                    HARM_VETOED_BY.computeIfAbsent(o.sourceAbility.getHostCard().getName() + String.format(" (%+.2f)",
                            pv[1][pick] - harmPassV), k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
                }
                if (worse && Fizzle.trace()) {
                    System.out.println("HARM VETO turn " + g.getPhaseHandler().getTurn() + " "
                            + g.getPhaseHandler().getPhase() + " seat " + seat + ": " + o.description
                            + String.format(" %.4f vs pass %.4f", pv[1][pick], harmPassV));
                }
            }
            return worse;
        }
        if (!tally) {
            return true;
        }
        Fizzle.VETOED.incrementAndGet();
        Fizzle.vetoed(o.sourceAbility.getHostCard().getName());
        if (Fizzle.trace()) {
            System.out.println("FIZZLE VETO turn " + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase()
                    + " seat " + seat + ": " + o.description + " || " + fz[2]);
        }
        return true;
    }

    /**
     * -Daz.sacveto (default on): *** A SACRIFICE MUST BEAT KEEPING THE PERMANENT. *** A pick whose cost sacrifices a
     * permanent (Brindle Boar's 4 life, a Siege-Gang shot) -- the policy's own, a rule's, or a held play firing at its
     * window -- is played on a copy and so is passing, each resolved with the whole stack and valued by the judge; the
     * sacrifice is vetoed when it is worse than passing by -Daz.sacvetogap. A sacrifice in response to the removal or the
     * damage that would kill the permanent anyway passes: on the pass copy the permanent dies all the same. One ply only:
     * a sacrifice whose payoff comes later, or one ahead of a threat not yet on the stack, is judged on what the copy shows.
     */
    /**
     * -Daz.harmveto (default on): *** THE POLICY'S PICK MUST NOT MAKE OUR POSITION MUCH WORSE. *** A cast or activation
     * the policy picks that does change something (it is no fizzle) is judged on the fizzle veto's own probe, which plays
     * the pick and the pass on copies carrying the whole live stack and resolves it on both, and the judge values each;
     * the pick is vetoed when it is worse than passing by more than -Daz.harmvetogap (Pacifism on our own Brood Keeper).
     * The veto falls to the policy's next choice down its ranking, as a fizzle does, never to a forced pass. The policy's
     * picks only: a solver's or rule's pick (a combat trick plan, a hold, lethal) is a search's answer, and a one-ply copy,
     * which resolves the stack and not the combat, cannot judge it.
     */
    static final double HARM_VETO_GAP = 0.2;
    static final java.util.concurrent.atomic.AtomicLong HARM_CHECKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong HARM_VETOED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> HARM_VETOED_BY =
            new java.util.concurrent.ConcurrentHashMap<>();
    /** The pass value of the decision the harm veto last checked: one pass copy per decision, shared by its checks. */
    private List<ExternalDecisionOption> harmPassOf;
    private float harmPassV = Float.NaN;

    static String harmVetoReadout() {
        return String.format("  HARM VETO: %,d policy picks checked, %,d vetoed as worse than passing by more "
                + "than %.2f %s%n", HARM_CHECKED.get(), HARM_VETOED.get(), HARM_VETO_GAP,
                new java.util.TreeMap<>(HARM_VETOED_BY));
    }

    static final double SAC_VETO_GAP = 0.02;
    static final java.util.concurrent.atomic.AtomicLong SAC_CHECKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SAC_VETOED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> SAC_VETOED_BY =
            new java.util.concurrent.ConcurrentHashMap<>();

    static String sacVetoReadout() {
        return String.format("  SACRIFICE VETO: %,d sacrifices checked, %,d vetoed as worse than passing %s%n",
                SAC_CHECKED.get(), SAC_VETOED.get(), new java.util.TreeMap<>(SAC_VETOED_BY));
    }

    /** The sacrifice veto: is option {@code pick}, a sacrifice, worse than this decision's pass by the gap? */
    private boolean sacrificeWorse(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options,
                                   int pick, boolean tally) {
        final ExternalDecisionOption o = options.get(pick);
        if (o.sourceAbility == null || !sacrifices(o.sourceAbility)) {
            return false;
        }
        int pass = -1;
        for (int i = 0; i < options.size() && pass < 0; i++) {
            if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                pass = i;
            }
        }
        if (pass < 0) {
            return false;                                  // nothing to keep instead: not this check's decision
        }
        final boolean[] only = new boolean[options.size()];
        only[pick] = true;
        only[pass] = true;
        final float[][] v = probeValues(ctl, g, seat, options, new String[options.size()], only, true);
        if (Float.isNaN(v[1][pick]) || Float.isNaN(v[1][pass])) {
            return false;
        }
        final boolean worse = v[1][pick] < v[1][pass] - SAC_VETO_GAP;
        if (tally) {
            SAC_CHECKED.incrementAndGet();
            if (worse) {
                SAC_VETOED.incrementAndGet();
                SAC_VETOED_BY.computeIfAbsent(o.sourceAbility.getHostCard().getName(),
                        k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
            }
        }
        return worse;
    }

    /** {@code by[0]} is set to the solver whose pick this returns, if any. */
    private int afterPick0(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                           float[] logits, int pick, String[] by) {
        final boolean search = valuer.hasJudge() && !Ablation.off(Ablation.Part.SEARCHES, seat);
        // a target decision (a trigger's, or a target past the one an option bundles) is the one-ply search's; an
        // effect's choice among cards asked as an entity choice is also typed "target" and carries a card choice: that
        // one is the resolution search's, below
        if ("target".equals(type) && ctl.cardChoice == null && search && pick >= 0 && pick < options.size()) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = TargetSearch.pick(ctl, this, g, options, pick));
            if (out[0] >= 0 && out[0] != pick) {
                by[0] = "targetsearch";
                return out[0];
            }
            return -1;
        }
        // our sacrifice or destroy choice while an effect resolves: the same one-ply search, on the effect's resolution
        // ("target": an effect's choice among cards asked as an entity choice -- chooseFromEntities sets the card choice
        // only for a list of cards while an effect resolves)
        if (("permanents".equals(type) || "zone_change".equals(type) || "cards".equals(type) || "target".equals(type)
                || "discard".equals(type))
                && ctl.cardChoice != null && search && pick >= 0 && pick < options.size()) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = TargetSearch.pickChoice(ctl, this, g, options, pick));
            if (out[0] >= 0 && out[0] != pick) {
                by[0] = "targetsearch";
                return out[0];
            }
            return -1;
        }
        // a creature type chosen as a permanent enters: each offered type forced on a copy and judged
        // (TargetSearch.pickType; the types offered are ExternalController.chooseSomeTypeOurs's)
        if ("type".equals(type) && ctl.choiceContextNow() != null && search
                && pick >= 0 && pick < options.size()) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = TargetSearch.pickType(ctl, this, g, options, pick));
            if (out[0] >= 0 && out[0] != pick) {
                by[0] = "typesearch";
                return out[0];
            }
            return -1;
        }
        // our answer to a generic choice while an effect resolves (Liliana of the Dark Realms' +X/+X or -X/-X, Primal
        // Clay's mold, Aetherspouts' top or bottom): the same one-ply search, each answer resolved (pickSpellChoice)
        if ("spell_choice".equals(type) && ctl.spellChoiceNow() != null && search && pick >= 0
                && pick < options.size()) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = TargetSearch.pickSpellChoice(ctl, this, g, options, pick));
            if (out[0] >= 0 && out[0] != pick) {
                by[0] = "targetsearch";
                return out[0];
            }
            return -1;
        }
        // a modal trigger's mode, chosen as it goes on the stack: each mode resolved on a copy (TargetSearch.pickMode)
        if ("mode".equals(type) && ctl.modeContextNow() != null && search && pick >= 0 && pick < options.size()) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = TargetSearch.pickMode(ctl, this, g, options, pick));
            if (out[0] >= 0 && out[0] != pick) {
                by[0] = "targetsearch";
                return out[0];
            }
            return -1;
        }
        if (("color".equals(type) || "colors".equals(type)) && pick >= 0 && pick < options.size()) {
            // a protection colour that beats a threat on the stack is named by rule; any other colour chosen while an
            // effect resolves ("colors": Forge's multi-colour call, one colour at a time) is searched on copies
            // (TargetSearch.pickColor)
            if (Protect.beatsAThreat(options)) {
                final int pc = Protect.colourPick(options, logits, pick);
                if (pc >= 0) {
                    by[0] = "protcolour";
                    return pc;
                }
                return -1;
            }
            if (ctl.choiceContextNow() != null && search) {
                final int[] out = {-1};
                keepingGenerator(() -> out[0] = TargetSearch.pickColor(ctl, this, g, options, pick));
                if (out[0] >= 0 && out[0] != pick) {
                    by[0] = "targetsearch";
                    return out[0];
                }
            }
            return -1;
        }
        if (!"spell".equals(type) || pick < 0 || pick >= options.size() || g.getPhaseHandler() == null
                || g.getPhaseHandler().getPhase() == null) {
            return -1;
        }
        // their end step, where we would pass: our lasting abilities are played (the end-step rule)
        if (search && g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.END_OF_TURN
                && !ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn()) && g.getStack().isEmpty()
                && options.get(pick).isPass && options.get(pick).holdWindow < 0) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = eotRulePick(ctl, g, seat, options, pick));
            if (out[0] >= 0) {
                by[0] = "eotrule";
                return out[0];
            }
        }
        // our second main phase, where the policy passes or uses a loyalty ability: the loyalty is chosen one ply deep
        // (PW_MAIN2)
        if (search && g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.MAIN2
                && ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn()) && g.getStack().isEmpty()
                && ((options.get(pick).isPass && options.get(pick).holdWindow < 0) || loyaltyOption(options.get(pick))
                || selfAnimation(options.get(pick)))) {
            int pass = -1;
            for (int i = 0; i < options.size() && pass < 0; i++) {
                if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                    pass = i;
                }
            }
            if (pass >= 0) {
                final int passF = pass;
                final int[] out = {-1};
                keepingGenerator(() -> out[0] = pwMain2Pick(ctl, g, seat, options, passF, pick));
                if (out[0] >= 0) {
                    by[0] = "pwmain2";
                    return out[0];
                }
            }
        }
        // our second main phase, where the policy passes with nothing else to do: a sorcery-speed activation is weighed
        // one ply deep against the pass (SORC_MAIN2)
        if (search && g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.MAIN2
                && ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn()) && g.getStack().isEmpty()
                && options.get(pick).isPass && options.get(pick).holdWindow < 0) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = sorcMain2Pick(ctl, g, seat, options, pick));
            if (out[0] >= 0) {
                by[0] = "sorcmain2";
                return out[0];
            }
        }
        // *** THEIR BEGINNING OF COMBAT IS OppPreCombat's ALONE. *** Bind lets this stop through for the search alone: it
        // plays its candidate or we pass, whatever the policy picked.
        if (g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.COMBAT_BEGIN
                && !ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn()) && g.getStack().isEmpty()) {
            final int[] out = {-1};
            if (search) {
                keepingGenerator(() -> out[0] = OppPreCombat.pick(ctl, this, g, options, logits));
            }
            if (out[0] >= 0) {
                by[0] = "oppprecombat";
                return out[0];
            }
            if (options.get(pick).isPass && options.get(pick).holdWindow < 0) {
                return -1;
            }
            for (int i = 0; i < options.size(); i++) {
                if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                    by[0] = "bind";
                    return i;
                }
            }
            return -1;
        }
        // *** FIRST: AN UNTAP STEP UNDER WAY IS FINISHED BEFORE ANYTHING ELSE DECIDES (UntapRamp). ***
        final int ur = UntapRamp.pick(ctl, g, options);
        if (ur >= 0) {
            by[0] = "untapramp";
            return ur;
        }
        Ambush.WEIGHED.get().clear();              // this decision's: a hold reads it below
        if (search) {                   // Ambush marks its window even when off
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = Ambush.pick(ctl, this, g, options, pick));
            if (out[0] >= 0) {
                by[0] = "ambush";
                return out[0];
            }
        }
        if (Bind.solverOnly(ctl)) {
            // their combat is the solvers' (Bind): a held card's combat window may still cast it; otherwise pass
            if (ctl.holdDue != null || !ctl.holdPlans.isEmpty()) {
                final int h = HoldOptions.pick(ctl, g, options, logits, pick);
                if (h >= 0) {
                    by[0] = "hold";
                    return h;
                }
            }
            if (!options.get(pick).isPass) {
                for (int i = 0; i < options.size(); i++) {
                    if (options.get(i).isPass) {
                        Bind.POLICY_REPLACED.incrementAndGet();
                        by[0] = "bind";
                        return i;
                    }
                }
            }
            return -1;
        }
        final int c = crackPick(ctl, g, options, logits, pick);
        if (c >= 0) {
            by[0] = "crack";
            return c;
        }
        final int bt = bloodthirstPick(ctl, g, options, pick);
        if (bt >= 0) {
            by[0] = "bloodthirst";
            return bt;
        }
        // *** AFTER THE CRACK-BACK PLAN. *** An attack the solver declared safe only because of cards in hand is a plan
        // the seat must play; a hold's kept mana or pass the turn would leave that attack without its blockers.
        if (ctl.holdDue != null || !ctl.holdPlans.isEmpty() || ctl.passTurn >= 0) {
            final int h = HoldOptions.pick(ctl, g, options, logits, pick);
            if (h >= 0) {
                by[0] = "hold";
                return h;
            }
        }
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        // *** OUR FIRST MAIN PHASE, THE POLICY USING A LOYALTY ABILITY: THE PRE-COMBAT ROOT FIRST. *** The root weighs
        // the walker's combat lines (Gideon Jura's 0 to attack, a -3 on a blocker), each charged for the activation it
        // spends (PreCombat.walkerCharges): a line it plays has beaten the walker's best other use. Only when it plays
        // nothing before combat is the loyalty chosen one ply deep (PW_MAIN2), the self-animation never among it.
        final boolean walkerMain1 = search && ph.getPhase() == forge.game.phase.PhaseType.MAIN1
                && ctl.getPlayer().equals(ph.getPlayerTurn()) && g.getStack().isEmpty()
                && (loyaltyOption(options.get(pick)) || selfAnimation(options.get(pick)));
        // *** A COMBAT ACTION BEFORE COMBAT IS THE ROOT'S. *** (PreCombat.combatOnly: Overrun, Overwhelm, Seismic Stomp.)
        // The policy's pick of one is handed to the root as a pass: the root casts it only if the attack it enables beats
        // attacking without it, and otherwise we go to combat with it still in hand.
        final boolean actionMain1 = !walkerMain1 && search && ph.getPhase() == forge.game.phase.PhaseType.MAIN1
                && ctl.getPlayer().equals(ph.getPlayerTurn()) && g.getStack().isEmpty() && CombatSolver.wants(seat)
                && PreCombat.combatOnly(ctl, this, g, ctl.getPlayer(), options.get(pick));
        if (actionMain1) {
            PreCombat.COMBAT_ONLY_TO_ROOT.incrementAndGet();
        }
        // *** A CREATURE THAT PAYS OFF AFTER THE ATTACK IS THE ROOT'S BEFORE IT. *** (Raid, bloodthirst: Skyship Buccaneer
        // draws only if we attacked first.) The policy's pick of casting one in main 1 is handed to the root as a pass:
        // the root casts it now only if that beats attacking first, whose outcomes credit casting it in main 2
        // (Valuer.addMain2); otherwise it stays in hand and main 2 casts it (bloodthirstPick).
        final boolean payoffMain1 = !walkerMain1 && !actionMain1 && search
                && ph.getPhase() == forge.game.phase.PhaseType.MAIN1 && ctl.getPlayer().equals(ph.getPlayerTurn())
                && g.getStack().isEmpty() && CombatSolver.wants(seat) && ctl.isNetSeat()
                && payoffAfterAttack(ctl.getPlayer(), options.get(pick));
        if (payoffMain1) {
            Raid.HANDED.incrementAndGet();
        }
        // a hold passes priority toward combat as a pass does (HoldOptions): the attack is searched for either
        if ((walkerMain1 || actionMain1 || payoffMain1 || options.get(pick).isPass || options.get(pick).holdWindow >= 0)
                && ph.getPhase() == forge.game.phase.PhaseType.MAIN1
                && ctl.getPlayer().equals(ph.getPlayerTurn()) && g.getStack().isEmpty() && CombatSolver.wants(seat)
                && search) {
            final int[] out = {-1};
            keepingGenerator(() -> out[0] = PreCombat.pick(ctl, this, g, options, logits));
            if (out[0] >= 0) {
                by[0] = "precombat";
                return out[0];
            }
            if (actionMain1 || payoffMain1) {
                for (int i = 0; i < options.size(); i++) {
                    if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                        if (payoffMain1) {
                            Raid.HELD.incrementAndGet();
                        }
                        by[0] = actionMain1 ? "combataction" : "payoffheld";
                        return i;                          // the root found no attack it improves: kept in hand
                    }
                }
                return -1;
            }
            if (!walkerMain1) {
                return -1;
            }
        }
        if (walkerMain1) {
            int pass = -1;
            for (int i = 0; i < options.size() && pass < 0; i++) {
                if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                    pass = i;
                }
            }
            if (pass >= 0) {
                final int passF = pass;
                final int[] out = {-1};
                keepingGenerator(() -> out[0] = pwMain2Pick(ctl, g, seat, options, passF, pick));
                if (out[0] >= 0) {
                    by[0] = "pwmain2";
                    return out[0];
                }
            }
        }
        return -1;
    }

    /**
     * Runs {@code body} (a search the solver makes on the live board in the middle of a decision) with the game's
     * generator kept. The decision's row needs no keeping: it is written from the decision's own {@link Encoding}.
     */
    private void keepingGenerator(Runnable body) {
        final java.util.Random priorRandom = forge.util.MyRandom.getRandom();
        try {
            body.run();
        } finally {
            forge.util.MyRandom.setRandom(priorRandom);
        }
    }


    /** Copies a judge mean over a hidden draw averages (judgeMean callers). */
    static final int AIM_LOOT_SAMPLES = 4;
    static final java.util.concurrent.atomic.AtomicLong JUDGE_NANOS = new java.util.concurrent.atomic.AtomicLong();



    /**
     * -Daz.trace=judgeeot (DIAGNOSTIC, default off): at each of our decisions in the opponent's end step with something
     * castable, the judge's value of passing and of every castable option, each the mean over AIM_LOOT_SAMPLES copies
     * with our library reshuffled (what a draw spell finds is hidden). One TSV row per option, flushed per line. It values
     * copies only and never changes the move.
     */
    static final String JUDGE_EOT = AzFlags.tracePathOrNull("judgeeot");
    /** -Daz.judgeeotupkeep (with -Daz.trace=judgeeot): value each candidate at our next upkeep, not on the resolved board. */
    static final boolean JUDGE_EOT_UPKEEP = AzFlags.on("judgeeotupkeep");
    /** Set while a probe should play each candidate's copy on to our next upkeep before valuing it. */
    static final ThreadLocal<Boolean> TO_UPKEEP = new ThreadLocal<>();

    /**
     * Plays a probe copy on until our next upkeep, every player under a RolloutController: the rest of this turn (its
     * end step and cleanup, the copy's discards included), our untap step, our upkeep. Our draw comes after it, so no
     * candidate's copy draws a card the others do not. False when the copy ends or cannot get there.
     */
    static boolean advanceToOurUpkeep(Game copy, Player me) {
        final forge.game.phase.PhaseHandler ph = copy.getPhaseHandler();
        final int[] steps = {0};
        try {
            RolloutController.runAsOurs(copy, false, () -> {
                ph.resumeTurns(ph.getTurn());
                while (!copy.isGameOver() && steps[0]++ < 200
                        && !(ph.getPhase() == forge.game.phase.PhaseType.UPKEEP && me.equals(ph.getPlayerTurn()))) {
                    ph.mainLoopStep();
                }
            });
        } catch (RuntimeException e) {
            Failures.fail("NetAgent.advanceToOurUpkeep", e);
            TO_UPKEEP_FAILED.incrementAndGet();
            return false;
        }
        final boolean there = copy.isGameOver()
                || (ph.getPhase() == forge.game.phase.PhaseType.UPKEEP && me.equals(ph.getPlayerTurn()));
        if (!there) {
            TO_UPKEEP_FAILED.incrementAndGet();
            Failures.fail("NetAgent.advanceToOurUpkeep.notReached", "the copy did not reach our upkeep");
        }
        return there;
    }

    static final java.util.concurrent.atomic.AtomicLong TO_UPKEEP_FAILED = new java.util.concurrent.atomic.AtomicLong();
    private static java.io.PrintWriter judgeEotOut;

    private void judgeEot(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options, int pick) {
        final boolean[] only = new boolean[options.size()];
        int pass = -1, n = 0;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass) {
                pass = i;
                only[i] = true;
            } else if (o.holdWindow < 0 && o.sourceAbility != null) {
                only[i] = true;
                n++;
            }
        }
        if (pass < 0 || n == 0) {
            return;
        }
        if (JUDGE_EOT_UPKEEP) {
            TO_UPKEEP.set(Boolean.TRUE);
        }
        final float[] m;
        try {
            m = judgeMean(ctl, g, seat, options, only, AIM_LOOT_SAMPLES);
        } finally {
            TO_UPKEEP.remove();
        }
        synchronized (NetAgent.class) {
            try {
                if (judgeEotOut == null) {
                    judgeEotOut = new java.io.PrintWriter(new java.io.FileWriter(JUDGE_EOT, true));
                    judgeEotOut.println("game	turn	seat	hand_size	my_untapped_lands	option	is_pass	is_pick	judge	judge_pass	at_upkeep");
                }
                final Player me = ctl.getPlayer();
                int untapped = 0;
                for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                    untapped += c.isLand() && !c.isTapped() ? 1 : 0;
                }
                for (int i = 0; i < options.size(); i++) {
                    if (!only[i]) {
                        continue;
                    }
                    judgeEotOut.printf("%d	%d	%d	%d	%d	%s	%d	%d	%.5f	%.5f	%d%n", gameId(), g.getPhaseHandler().getTurn(),
                            seat, me.getCardsIn(forge.game.zone.ZoneType.Hand).size(), untapped,
                            options.get(i).description.replace('	', ' '), i == pass ? 1 : 0, i == pick ? 1 : 0, m[i], m[pass],
                            JUDGE_EOT_UPKEEP ? 1 : 0);
                }
                judgeEotOut.flush();
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        }
    }


    // ---- the crack-back plan (CombatSolver.CrackPlan) ----

    static final java.util.concurrent.atomic.AtomicLong CRACK_CAST_FORCED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_AIM_FORCED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_RESERVED = new java.util.concurrent.atomic.AtomicLong();
    /** Audit: planned creatures on the battlefield / still in hand at our end step; sorcery answers cast / not; instant
     *  answers held with their mana into the opponent's turn / not. */
    static final java.util.concurrent.atomic.AtomicLong CRACK_CAST_DONE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_CAST_MISSED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_AIM_DONE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_AIM_MISSED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_HOLD_KEPT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CRACK_HOLD_BROKEN = new java.util.concurrent.atomic.AtomicLong();

    private static boolean inZone(Player p, forge.game.zone.ZoneType z, int id) {
        for (forge.game.card.Card c : p.getCardsIn(z)) {
            if (c.getId() == id) {
                return true;
            }
        }
        return false;
    }

    /**
     * Did the seat do what its last attack's crack-back assumed? The casts are read once our turn has reached its end
     * step (or anything later), the holds once the opponent's turn has begun; a plan older than that is dropped.
     */
    private static void crackAudit(ExternalController ctl, Game g) {
        final CombatSolver.CrackPlan plan = ctl.solverMemo.crackPlan;
        if (plan == null || g.getPhaseHandler() == null || g.getPhaseHandler().getPhase() == null) {
            return;
        }
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        final Player me = ctl.getPlayer();
        final boolean ourTurn = me.equals(ph.getPlayerTurn());
        final boolean afterOurs = ph.getTurn() > plan.turn
                || (ourTurn && ph.getPhase().isAfter(forge.game.phase.PhaseType.MAIN2));
        if (afterOurs && plan.audited == false) {
            plan.audited = true;
            for (int id : plan.cast) {
                (inZone(me, forge.game.zone.ZoneType.Battlefield, id) ? CRACK_CAST_DONE : CRACK_CAST_MISSED)
                        .incrementAndGet();
            }
            for (int[] a : plan.aim) {
                (inZone(me, forge.game.zone.ZoneType.Hand, a[0]) ? CRACK_AIM_MISSED : CRACK_AIM_DONE).incrementAndGet();
            }
        }
        if (ph.getTurn() > plan.turn && !plan.hold.isEmpty()) {
            boolean kept = CombatSolver.untappedLands(me) >= plan.reserve;
            for (int id : plan.hold) {
                kept &= inZone(me, forge.game.zone.ZoneType.Hand, id);
            }
            (kept && ph.getTurn() == plan.turn + 1 ? CRACK_HOLD_KEPT : CRACK_HOLD_BROKEN).incrementAndGet();
            plan.hold.clear();
        }
        if (ph.getTurn() > plan.turn + 1 || (ph.getTurn() == plan.turn + 1 && ph.getPhase().isAfter(
                forge.game.phase.PhaseType.COMBAT_DECLARE_ATTACKERS))) {
            ctl.solverMemo.crackPlan = null;               // their combat is under way: the block solver's from here
        }
    }

    private static int manaOf(ExternalDecisionOption o) {
        if (o.isPass || o.sourceAbility == null || o.sourceAbility.isLandAbility()) {
            return 0;
        }
        final forge.game.cost.Cost c = o.sourceAbility.getPayCosts();
        return c == null || c.getTotalMana() == null ? 0 : c.getTotalMana().getCMC();
    }

    private static int hostId(ExternalDecisionOption o) {
        return o.isPass || o.sourceAbility == null || o.sourceAbility.getHostCard() == null ? -1
                : o.sourceAbility.getHostCard().getId();
    }

    /**
     * The seat plays the plan its attack's crack-back rested on. In our second main phase the planned
     * creatures are cast and the sorcery answers aimed at their attacker; from then until the opponent's attack, a
     * cast that would leave fewer untapped lands than the held instant answers need, or that spends a held answer on
     * our own turn, is replaced by the policy's best choice that keeps them (passing, at worst).
     */
    /** Casting a creature from hand whose entering pays off only after an attack this turn: raid before we attacked,
     *  bloodthirst before an opponent was dealt damage. */
    private static boolean payoffAfterAttack(Player me, ExternalDecisionOption o) {
        if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || !o.sourceAbility.isSpell()) {
            return false;
        }
        final forge.game.card.Card c = o.sourceAbility.getHostCard();
        if (c == null || !c.isCreature() || !c.isInZone(forge.game.zone.ZoneType.Hand)) {
            return false;
        }
        return (Raid.isCreature(c) && !Raid.attacked(me, null))
                || (Bloodthirst.isBloodthirst(c) && !me.hasBloodthirst());
    }

    /**
     * *** THE PAYOFF CAST IN MAIN 2 (Bloodthirst, Raid). *** The combat search credited the attack with what a bloodthirst
     * or raid creature gains in the second main phase (Valuer.addMain2), so that cast is played: on our turn, in main 2,
     * once an opponent was dealt damage this turn (bloodthirst) or we attacked (raid), the option that casts the largest
     * such creature our sources pay for (Bloodthirst.castSet: all of them when they pay for all, one decision each).
     * After the crack-back plan, whose casts come first.
     */
    private int bloodthirstPick(ExternalController ctl, Game g, List<ExternalDecisionOption> options, int pick) {
        if (!ctl.isNetSeat()) {
            return -1;                                   // our net seat only: never a Forge-piloted seat's own choice
        }
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        final Player me = ctl.getPlayer();
        if (!me.equals(ph.getPlayerTurn()) || ph.getPhase() != forge.game.phase.PhaseType.MAIN2) {
            return -1;
        }
        final boolean btOn = me.hasBloodthirst();
        final boolean raided = Raid.attacked(me, null);
        if (!btOn && !raided) {
            return -1;
        }
        final List<forge.game.card.Card> hand = Bloodthirst.handOf(me, null);
        final List<forge.game.card.Card> cands = new java.util.ArrayList<>(btOn ? Bloodthirst.creatures(hand) : List.of());
        for (forge.game.card.Card c : raided ? Raid.creatures(hand) : List.<forge.game.card.Card>of()) {
            if (!cands.contains(c)) {
                cands.add(c);
            }
        }
        final List<forge.game.card.Card> cast = Bloodthirst.castSet(me, cands, java.util.Set.of());
        final List<forge.game.card.Card> order = new java.util.ArrayList<>(cast);
        order.sort(java.util.Comparator.<forge.game.card.Card>comparingInt(x -> -x.getCMC())
                .thenComparingInt(x -> -x.getCurrentState().getBasePower()).thenComparingInt(forge.game.card.Card::getId));
        for (forge.game.card.Card c : order) {
            for (int i = 0; i < options.size(); i++) {
                if (hostId(options.get(i)) == c.getId() && options.get(i).sourceAbility.isSpell()) {
                    final boolean isRaid = raided && Raid.isCreature(c);
                    if (i != pick) {
                        (isRaid ? Raid.CAST_FORCED : Bloodthirst.CAST_FORCED).incrementAndGet();
                    }
                    (isRaid ? Raid.CAST : Bloodthirst.CAST).incrementAndGet();
                    return i;
                }
            }
        }
        return -1;
    }

    private int crackPick(ExternalController ctl, Game g, List<ExternalDecisionOption> options, float[] logits,
                          int pick) {
        final CombatSolver.CrackPlan plan = ctl.solverMemo.crackPlan;
        if (plan == null) {
            return -1;
        }
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        final Player me = ctl.getPlayer();
        final boolean ourTurn = me.equals(ph.getPlayerTurn());
        if (ourTurn && ph.getTurn() == plan.turn && ph.getPhase() == forge.game.phase.PhaseType.MAIN2) {
            for (int id : plan.cast) {
                for (int i = 0; i < options.size(); i++) {
                    if (hostId(options.get(i)) == id && options.get(i).sourceAbility.isSpell()) {
                        if (i != pick) {
                            CRACK_CAST_FORCED.incrementAndGet();
                        }
                        return i;
                    }
                }
            }
            for (int[] a : plan.aim) {
                for (int i = 0; i < options.size(); i++) {
                    final ExternalDecisionOption o = options.get(i);
                    if (hostId(o) == a[0] && o.sourceAbility.isSpell()
                            && (a[1] < 0 || (!o.secondaryIsPlayerEntity && o.secondaryEntityId == a[1]))) {
                        if (i != pick) {
                            CRACK_AIM_FORCED.incrementAndGet();
                        }
                        return i;
                    }
                }
            }
        }
        final boolean window = (ourTurn && ph.getTurn() == plan.turn && !ph.getPhase().isBefore(
                forge.game.phase.PhaseType.MAIN2))
                || (!ourTurn && ph.getTurn() == plan.turn + 1 && !ph.getPhase().isAfter(
                forge.game.phase.PhaseType.COMBAT_DECLARE_ATTACKERS));
        if (!window || plan.hold.isEmpty()) {
            return -1;
        }
        int reserve = 0;
        for (int id : plan.hold) {
            if (inZone(me, forge.game.zone.ZoneType.Hand, id)) {
                for (forge.game.card.Card c : me.getCardsIn(forge.game.zone.ZoneType.Hand)) {
                    if (c.getId() == id) {
                        reserve += c.getCMC();
                    }
                }
            }
        }
        final int lands = CombatSolver.untappedLands(me);
        final int need = reserve;
        final java.util.function.IntPredicate keeps = i -> {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass) {
                return true;
            }
            if (plan.hold.contains(hostId(o))) {
                return !ourTurn;                           // a held answer is for their turn
            }
            return lands - manaOf(o) >= need;
        };
        if (keeps.test(pick)) {
            return -1;
        }
        int best = -1;
        for (int i = 0; i < options.size(); i++) {
            if (keeps.test(i) && (best < 0 || logits[i] > logits[best])) {
                best = i;
            }
        }
        if (best >= 0) {
            CRACK_RESERVED.incrementAndGet();
        }
        return best;
    }
    /** Set by {@link #respondPick}: the probe's copies carry the live stack (StackCopy), and the pass resolves it too. */
    static final ThreadLocal<Boolean> PROBE_STACK = new ThreadLocal<>();

    /** -Daz.trace=probeall=<tsv> (DIAGNOSTIC, off by default): the probe at EVERY spell decision with two or more candidates,
     *  one row per decision (appended, flushed): the policy's pick against the candidate whose resolved board each value
     *  head rates highest. How often, and by how much, one-ply lookahead disagrees with the policy. */
    static final String PROBE_ALL = AzFlags.tracePath("probeall");
    private static java.io.PrintWriter probeOut;

    private static synchronized void probeRow(String row) {
        try {
            if (probeOut == null) {
                final boolean fresh = !java.nio.file.Files.exists(java.nio.file.Paths.get(PROBE_ALL));
                probeOut = new java.io.PrintWriter(java.nio.file.Files.newBufferedWriter(java.nio.file.Paths.get(PROBE_ALL),
                        java.nio.charset.StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.APPEND));
                if (fresh) {
                    probeOut.println("game\tturn\tphase\tseat\tn_cand\tn_valued\tpick\tp_pick\tpick_desc\tvp_pick\tvp_pass"
                            + "\tbest_vp\tvp_best\tbest_vp_desc\tp_best_vp\tvs_pick\tbest_vs\tvs_best\tbest_vs_desc\tprobe_ms");
                }
            }
            probeOut.println(row);
            probeOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot write the probe log " + PROBE_ALL, e);
        }
    }

    /** Each candidate's resolved board valued by the policy's value head [0] and the solver net [1]; NaN where the
     *  candidate could not be played on the copy. [2][i] = 1 when valued. Descriptions go into {@code desc}. */
    private float[][] probeValues(ExternalController ctl, Game live, int seat, List<ExternalDecisionOption> options,
                                  String[] desc) {
        return probeValues(ctl, live, seat, options, desc, null, true);
    }

    /** {@code only}: value just these candidates (null = all); {@code solver}: also the solver net. */
    private float[][] probeValues(ExternalController ctl, Game live, int seat, List<ExternalDecisionOption> options,
                                  String[] desc, boolean[] only, boolean solver) {
        valuer.openProbe(seat);
        // rows: 0 the policy's value head, 1 the solver's net, 2 valued at all, 3 we won on the copy (they lost, we did not)
        final float[][] v = new float[4][options.size()];
        // each probed option's X, decided before the probe's loop (XDecision.xOf runs its own copies and generator): the
        // copy casts the option at the X its cast would play
        final Integer[] xs = new Integer[options.size()];
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption opt = options.get(i);
            if ((only == null || only[i]) && !opt.isPass && opt.sourceAbility != null) {
                xs[i] = ctl.spellXFor(opt.moveId, opt.sourceAbility);
            }
        }
        // *** THE LIVE GAME MUST NOT NOTICE THE PROBE. *** Copying and resolving draw from the game thread's generator;
        // unisolated, a probed base game plays on differently from its unprobed replays and every replay diverges
        // before its deviation. As CombatRollout.roll: a seeded generator per candidate, the live one restored.
        final CopyProbe.Saved saved = CopyProbe.save();
        if (LiveGuard.ON) {
            LiveGuard.GUARDED.set(live);
        }
        LureMemo.suspend();
        try {
        CopyProbe.simulate();
        // *** WHERE AN OPTION ORDERS OUR LIBRARY, EVERY OPTION IS VALUED WITH OUR NEXT DRAW IN HAND. *** (TargetSearch.
        // nextDrawValue) The judge cannot see library order: Liliana Vess's tutor to the top valued as nothing happening.
        boolean orders = false;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            orders |= (only == null || only[i]) && !o.isPass && TargetSearch.ordersOurLibrary(o.sourceAbility);
        }
        final java.util.Set<Integer> liveLib = new java.util.HashSet<>();
        if (orders) {
            for (forge.game.card.Card c : ctl.getPlayer().getCardsIn(forge.game.zone.ZoneType.Library)) {
                liveLib.add(c.getId());
            }
        }
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption opt = options.get(i);
            v[0][i] = Float.NaN;
            v[1][i] = Float.NaN;
            if (only != null && !only[i]) {
                desc[i] = opt.isPass ? "(pass)" : opt.description;
                continue;
            }
            // *** AN OPTION WHOSE RESOLUTION ASKS US A GENERIC CHOICE IS VALUED AT ITS BEST ANSWER. *** (Liliana of the
            // Dark Realms' -3: +X/+X or -X/-X on her target; Primal Clay's mold.) Left to the copy, Forge's AI takes the
            // first answer, and her kill was valued as a pump of their creature. Each answer is forced on its own copy
            // (RolloutController.FORCED_SPELL_CHOICE) and the best kept, as live the answer search plays it. Under the
            // fizzle veto (which refuses every choice the copy is asked) the cast changes the board when any answer does.
            final List<TargetSearch.ChoiceAnswer> answers = opt.isPass ? List.of() : TargetSearch.ourAnswers(opt.sourceAbility);
            final int runs = answers.size() >= 2 ? answers.size() : 1;
            // an answer that only helps the other side (shrinking our own target, growing theirs) is not valued
            final boolean[] pruned = new boolean[answers.size()];
            if (runs > 1 && !opt.secondaryIsPlayerEntity && opt.secondaryEntityId >= 0) {
                final forge.game.card.Card aimed = live.findById(opt.secondaryEntityId);
                int left = 0;
                for (int a = 0; a < answers.size(); a++) {
                    pruned[a] = TargetSearch.helpsTheOtherSide(answers.get(a).script(), aimed, ctl.getPlayer());
                    left += pruned[a] ? 0 : 1;
                }
                if (left == 0) {
                    java.util.Arrays.fill(pruned, false);
                }
            }
            final String[] fzAll = FIZZLE.get();
            float[] keep = null;
            String keepWhat = null;
            String[] keepFz = null;
            String[] changedFz = null;
            for (int run = 0; run < runs; run++) {
            final int answer = runs > 1 ? run : -1;
            if (answer >= 0 && pruned[answer]) {
                continue;
            }
            v[0][i] = Float.NaN;
            v[1][i] = Float.NaN;
            v[2][i] = 0f;
            v[3][i] = 0f;
            if (fzAll != null) {
                java.util.Arrays.fill(fzAll, null);
            }
            final long[] salt = PROBE_SALT.get();
            CopyProbe.seed(salt != null ? salt[0] + i * 7_919L : gameId() * 1_000_003L + decisionIndex * 7_919L + i);
            String what = opt.isPass ? "(pass)" : opt.description;
            try {
                final CopyProbe.Copy probe = CopyProbe.copy(live, ctl.getPlayer());
                final forge.ai.simulation.GameCopier copier = probe.copier;
                final Game copy = probe.game;
                final Player copyMe = probe.me;
                boolean ok = copy != null && copyMe != null;
                if (ok && Boolean.TRUE.equals(PROBE_STACK.get()) && !StackCopy.copy(live, copier, copy)) {
                    ok = false;
                    what += " [stack not copied]";
                }
                if (ok && salt != null && salt[1] != 0) {
                    // our library's order is hidden from us: a draw on the copy must not read the real top card
                    copyMe.getZone(forge.game.zone.ZoneType.Library).shuffle();
                }
                if (ok) {
                    // what the copy reveals reaches the net as the mean card, as on every lookahead copy (CopyProbe.hide)
                    CopyProbe.hide(ctl, this, live, ctl.getPlayer(), probe);
                }
                final String[] fz = FIZZLE.get();
                final Fizzle.Snap fzBefore = fz != null && ok && !opt.isPass ? Fizzle.snap(copy) : null;
                if (ok && !opt.isPass) {
                    final forge.game.spellability.SpellAbility copySa = opt.sourceAbility == null ? null
                            : XExpand.findSa(copier, opt.sourceAbility);
                    ok = copySa != null;
                    // *** THE OPTION IS CAST AS THE NET CHOSE IT, OR NOT VALUED. *** A spell option bundles its target
                    // and its mana payment; the live cast applies both (ExternalController.chooseTargetsFor,
                    // payManaCost). Forge's cast path chooses no targets unless told to, so without this a targeted
                    // spell was valued as cast at nothing, and a payment Forge picked could tap other sources. A cast
                    // whose choices the option does not fix (a target it does not bundle, a second targeted part, a
                    // mode) would be the probe's choice rather than the net's, so it is left unvalued.
                    final int key = ctl.spellTargetFor(opt.moveId);
                    final ManaPlans.Commitment optPlan = ctl.spellPlanFor(opt.moveId);
                    if (copySa != null) {
                        copySa.setActivatingPlayer(copyMe);
                        if (xs[i] != null) {
                            copySa.setXManaCostPaid(xs[i]);      // before its plan: the plan pays the cost at this X
                        }
                    }
                    // a cast that adds its own costs, without the option's own plan, is planned when the copy pays it
                    final boolean atPay = optPlan == null && copySa != null && ManaPlans.castAddsCosts(copySa, copyMe);
                    final ManaPlans.Commitment plan = optPlan != null || copySa == null || atPay ? optPlan
                            : ctl.judgeOnCopy(copySa, copyMe);
                    forge.game.spellability.SpellAbility tgtSa = null;
                    if (ok) {
                        int nTargeted = 0;
                        for (forge.game.spellability.SpellAbility x = copySa; x != null; x = x.getSubAbility()) {
                            if (x.usesTargeting()) {
                                nTargeted++;
                                if (tgtSa == null) {
                                    tgtSa = x;
                                }
                            }
                        }
                        final int fighterKey = ctl.spellFighterFor(opt.moveId);
                        if ((nTargeted > 1 && !(nTargeted == 2 && fighterKey >= 0)) || (nTargeted >= 1 && key < 0)
                                || copySa.getApi() == forge.game.ability.ApiType.Charm) {
                            ok = false;
                            PROBE_UNBUNDLED.incrementAndGet();
                            what += " [cast not fixed by the option]";
                        } else if (nTargeted == 1) {
                            PROBE_TARGETED.incrementAndGet();
                        }
                    }
                    if (ok) {
                        copySa.setActivatingPlayer(copyMe);
                        ExternalController.resetAllTargets(copySa);
                        copy.copyLastState();
                        final boolean[] cast = {false};
                        final boolean[] lost = {false, false};
                        final forge.game.spellability.SpellAbility tsa = tgtSa;
                        final boolean[] refused = {false};
                        // the veto refuses every choice during resolution: a "may" the copy declines (Quickling's bounce,
                        // Phantasmal Image's copy) would read as a cast that did nothing; refused, the pick is not judged
                        RolloutController.STRICT.set(fz != null);
                        if (answer >= 0 && copySa.getHostCard() != null) {
                            RolloutController.FORCED_SPELL_CHOICE.set(new int[]{copySa.getHostCard().getId(), answer});
                        }
                        // a response cast for its enters trigger is valued with the target its live cast stages
                        // (stageEtbAnswer): the threatened creature, not the copy's own pick
                        final forge.game.card.Card answerFor = PROBE_STACK.get() == null || copySa.getHostCard() == null
                                ? null : etbAnswerTarget(ctl.getPlayer(), live, opt.sourceAbility.getHostCard());
                        if (answerFor != null) {
                            RolloutController.ETB_TARGETS.set(java.util.Map.of(copySa.getHostCard().getId(),
                                    answerFor.getId()));
                        }
                        if (fz != null) {
                            RolloutController.PAY_UNLESS.set(copyMe);
                            RolloutController.CONFIRM_YES.set(true);
                        }
                        if (salt != null) {
                            RolloutController.DISCARD_BY.set(new Object[]{this,
                                    copy.getRegisteredPlayers().indexOf(copyMe), copyMe});
                        }
                        final int refusedBefore = RolloutController.REFUSED.get()[0];
                        final java.util.List<Integer> tgtIds = new java.util.ArrayList<>();
                        try {
                        RolloutController.COPY_TAPS.set(plan == null ? null : plan.convokeIds);
                        RolloutController.COPY_PLAN.set(plan);
                        if (atPay) {
                            RolloutController.COPY_PLAN_AT_PAY.set(copySa.getHostCard().getId());
                        }
                        // *** AN UNTAP-STEP OPTION IS PROBED WITH ITS STEP. *** A spell legal only through an untap
                        // (UntapRamp: Voyaging Satyr untapping a land) is priced with that land paying again; live, the
                        // pick floats the land if it is untapped and plays the untap before the cast. The probe cast it
                        // with the land still tapped, the float failed, and the option went unvalued.
                        final UntapRamp.Step ust = opt.sourceAbility == null ? null : UntapRamp.stepOf(opt.sourceAbility);
                        final forge.game.spellability.SpellAbility untapC = ust == null ? null : XExpand.findSa(copier, ust.untapSa());
                        final List<forge.game.card.Card> landsC = ust == null ? null : stepLandsOn(ust, copier::find);
                        // the lands whose first tap the untap step floated: the plan's activations of them are done, as
                        // live (PaymentExecutor's stepDone) -- without it the plan's legal second tap of each is refused
                        final java.util.Set<Integer> stepDone = new java.util.HashSet<>();
                        RolloutController.runAsOurs(copy, true, () -> {
                            if (ust != null) {
                                stepDone.addAll(stepFloats(ust, landsC));
                                lost[1] = untapC == null || landsC == null
                                        || !untapStep(copy, copyMe, untapC, landsC, ust.floatColors());
                            }
                            cast[0] = !lost[1] && forge.ai.ComputerUtil.handlePlayingSpellAbility(copyMe, copySa, () -> {
                                if (tsa != null) {
                                    tsa.setActivatingPlayer(copyMe);
                                    lost[0] = !ExternalController.applyOptionTargets(tsa, key, ctl.spellFighterFor(opt.moveId));
                                    if (!lost[0] && !targetsIn(tsa, copy)) {
                                        lost[0] = true;              // never resolve a probe aimed into the live game
                                    }
                                }
                                if (!lost[0] && plan != null && plan.cardIds.length > 0) {
                                    lost[1] = !PaymentExecutor.floatPlan(copy, copyMe, plan, stepDone);
                                    // a probe whose plan does not float on its copy leaves the option unvalued: always
                                    // named, with why, the plan's cards as the copy has them and the free set it was
                                    // judged on (capped)
                                    if (ExternalController.traceCast()
                                            || (lost[1] && PROBE_FLOAT_FAILED.incrementAndGet() <= 20)) {
                                        final StringBuilder sb = new StringBuilder();
                                        for (int id : plan.cardIds) {
                                            final forge.game.card.Card pc = copy.findById(id);
                                            sb.append(' ').append(pc == null ? "#" + id + "(missing)" : pc + "@"
                                                    + pc.getZone() + (pc.isTapped() ? " tapped" : " untapped"));
                                        }
                                        final StringBuilder fr = new StringBuilder();
                                        for (CombatTricks.Source x : CombatTricks.sources(copyMe, java.util.Set.of())) {
                                            fr.append(x.card().getName()).append('#').append(x.card().getId())
                                                    .append(x.card().isTapped() ? "(t)" : "").append(", ");
                                        }
                                        System.out.println("  [probe-float] " + copySa.getHostCard() + " plan"
                                                + sb + " -> " + (lost[1] ? "FAILED (" + PaymentExecutor.FLOAT_FAIL.get()
                                                + ")" : "floated") + " | free set judged on: " + fr + " pool "
                                                + java.util.Arrays.toString(ManaPlans.poolCounts(copyMe))
                                                + LogTag.where(copy));
                                    }
                                }
                            });
                            lost[1] |= Boolean.TRUE.equals(RolloutController.COPY_FLOAT_FAILED.get());
                            if (cast[0] && !lost[0] && !lost[1]) {
                                if (fz != null && tsa != null && tsa.getTargets() != null) {
                                    for (forge.game.card.Card t : tsa.getTargets().getTargetCards()) {
                                        tgtIds.add(t.getId());
                                    }
                                }
                                RolloutController.resolveAll(copy);
                            }
                        });
                        } catch (RuntimeException e) {
                            // Forge's moveTo wraps what a card entering does: Mass Polymorph's revealed Clone asked
                            // which creature to copy inside it, and the refusal came back as a plain RuntimeException
                            if (!RolloutController.refusedIn(e)) {
                                throw e;
                            }
                            // expected: a copy refuses a choice it cannot make on its own; the probe values the refusal
                            Failures.expected("NetAgent.probeValues.choiceRefused", e);
                            refused[0] = true;
                        } finally {
                            RolloutController.COPY_PLAN_AT_PAY.remove();
                            RolloutController.COPY_FLOAT_FAILED.remove();
                            RolloutController.COPY_TAPS.remove();
                            RolloutController.COPY_PLAN.remove();
                            RolloutController.STRICT.set(false);
                            RolloutController.CONFIRM_YES.set(false);
                            RolloutController.PAY_UNLESS.remove();
                            RolloutController.DISCARD_BY.remove();
                            RolloutController.FORCED_SPELL_CHOICE.remove();
                            RolloutController.ETB_TARGETS.remove();
                        }
                        refused[0] |= RolloutController.REFUSED.get()[0] != refusedBefore;
                        if (refused[0]) {
                            PROBE_CHOICE.incrementAndGet();
                            what += fz != null ? " [a choice during resolution: " + RolloutController.LAST_REFUSED.get() + "]"
                                    : " [a choice during resolution]";
                        }
                        ok = cast[0] && !lost[0] && !lost[1] && !refused[0];
                        if (!cast[0] && !lost[0] && !lost[1] && !refused[0]) {
                            // Forge's cast failed on the copy (its payment did not find a source): named, so the
                            // readout neither shows it as the option's own cost nor folds it into another reason
                            what += " [cast failed on the copy]";
                        }
                        if (ok && fzBefore != null) {
                            final java.util.Set<Integer> paid = new java.util.HashSet<>();
                            if (plan != null) {
                                for (int id : plan.cardIds) {
                                    paid.add(id);
                                }
                                for (int id : plan.convokeIds) {
                                    paid.add(id);                // a creature tapped for convoke paid, like a land
                                }
                            }
                            final forge.game.card.Card fzHost = opt.sourceAbility.getHostCard();
                            if (fzHost != null && fzHost.hasKeyword(forge.game.keyword.Keyword.CONVOKE)) {
                                // paid without our plan, the copy chose its convoke taps: a creature of ours that only
                                // the cast tapped paid for it
                                for (forge.game.card.Card c : copyMe.getCreaturesInPlay()) {
                                    final forge.game.card.Card was = live.findById(c.getId());
                                    if (c.isTapped() && was != null && !was.isTapped()) {
                                        paid.add(c.getId());
                                    }
                                }
                            }
                            boolean onCreature = false;
                            for (int t : tgtIds) {
                                onCreature |= fzBefore.isCreature(t);
                            }
                            final Fizzle.Snap fzAfter = Fizzle.snap(copy);
                            if (Fizzle.lostOnCopy(copy, copyMe)) {
                                fz[1] = "loses";                 // the game ended with us lost
                                fz[2] = "before: " + Fizzle.where(fzBefore, opt.sourceAbility.getHostCard().getId())
                                        + " | after: the game is over, lost";
                            } else if (fzAfter.stack > 0) {
                                fz[1] = "unresolved";
                            } else {
                                fz[0] = Fizzle.change(fzBefore, fzAfter, opt.sourceAbility.getHostCard().getId(), paid,
                                        onCreature);
                                fz[1] = Fizzle.UNJUDGED_MARK.equals(fz[0]) ? "died on arrival" : "judged";
                                fz[2] = "before: " + Fizzle.where(fzBefore, opt.sourceAbility.getHostCard().getId())
                                        + " | after: " + Fizzle.where(fzAfter, opt.sourceAbility.getHostCard().getId());
                                for (int t : tgtIds) {
                                    fz[2] += " | target " + Fizzle.describe(fzBefore, t) + " -> " + Fizzle.describe(fzAfter, t);
                                }
                            }
                        }
                        if (ok && plan != null && plan.cardIds.length > 0) {
                            PROBE_PLANNED.incrementAndGet();
                            if (copyMe.getManaPool().totalMana() > 0) {
                                PROBE_POOL_LEFT.incrementAndGet();
                            }
                        }
                        if (lost[0]) {
                            PROBE_TARGET_LOST.incrementAndGet();
                            what += " [bundled target not legal on the copy]";
                        } else if (lost[1]) {
                            PROBE_PLAN_LOST.incrementAndGet();
                            what += " [bundled mana plan not payable on the copy]";
                        } else if (tgtSa != null && ok) {
                            what += " {target " + tgtSa.getTargets() + "}";
                        }
                        final forge.game.card.Card host = (forge.game.card.Card) copier.find(opt.sourceAbility.getHostCard());
                        if (ok && host != null && host.isAttachedToEntity()) {
                            what += " {now on " + host.getEntityAttachedTo() + "}";
                        }
                    } else {
                        what += " [no ability]";
                    }
                }
                if (ok && opt.isPass && Boolean.TRUE.equals(PROBE_STACK.get())) {
                    // passing lets the stack resolve: the pass is valued on the board the threat leaves
                    RolloutController.runAsOurs(copy, true, () -> RolloutController.resolveAll(copy));
                    if (RespondSearch.TRACE) {
                        // where the live stack's card targets ended up on the copy: the threat resolved, or not
                        final StringBuilder z = new StringBuilder();
                        for (forge.game.spellability.SpellAbilityStackInstance si : live.getStack()) {
                            for (forge.game.spellability.SpellAbility x = si.getSpellAbility(); x != null; x = x.getSubAbility()) {
                                final forge.game.spellability.SpellAbility linkSa = x instanceof forge.game.trigger.WrappedAbility wrapped
                                        ? wrapped.getWrappedAbility() : x;
                                if (linkSa == null || !linkSa.usesTargeting() || linkSa.getTargets() == null) {
                                    continue;
                                }
                                for (forge.game.card.Card t : linkSa.getTargets().getTargetCards()) {
                                    final Object ct = copier.find(t);
                                    z.append(' ').append(t.getName()).append('#').append(t.getId()).append(' ')
                                            .append(t.getZone() == null ? "?" : t.getZone().getZoneType()).append("->")
                                            .append(ct instanceof forge.game.card.Card cc && cc.getZone() != null
                                                    ? cc.getZone().getZoneType() : "gone");
                                }
                            }
                        }
                        what += " {after the stack:" + z + "; copy stack " + copy.getStack().size() + "}";
                    }
                }
                if (ok && fz == null && TO_UPKEEP.get() != null) {
                    ok = advanceToOurUpkeep(copy, copyMe);
                    if (!ok) {
                        what += " [could not reach our upkeep]";
                    }
                }
                // *** A FIZZLE CHECK THAT ASKS FOR THE SOLVER IS VALUED TOO. *** The harm veto reads the judge's value of
                // the pick and of the pass from the fizzle probe itself; without it both read NaN and it never fired
                if (ok && (fz == null || solver)) {
                    final int s = copy.getRegisteredPlayers().indexOf(copyMe);
                    v[0][i] = valuer.probeCopyPolicyValue(copy, s, seat);
                    if (solver && valuer.probeHasJudge()) {
                        v[1][i] = valuer.probeCopyJudgeValue(copy, s);
                        if (orders) {
                            final Float nd = TargetSearch.nextDrawValue(this, copy, copyMe, liveLib,
                                    opt.isPass ? null : TargetSearch.tutorToTop(opt.sourceAbility), copier);
                            if (nd != null) {
                                v[1][i] = nd;
                                what += " {next draw in hand}";
                            }
                        }
                    }
                    v[2][i] = 1f;
                    // a WIN by the one terminal rule (Valuer.terminal): the opponent out and we not -- Goblin Artillery's
                    // 3 to its own controller made a 'lethal' ping a draw at low life; "can't lose" keeps a player in
                    final List<Player> rp = copy.getRegisteredPlayers();
                    final Float term = Valuer.terminal(rp, rp.indexOf(copyMe), Player::getLife, java.util.Set.of());
                    if (term != null && term > 0f) {
                        v[3][i] = 1f;
                    }
                }
            } catch (Exception e) {
                Failures.rethrowRetired(e);
                Failures.fail("NetAgent.probeValues", e);
                what += " [probe failed: " + e.getClass().getSimpleName() + "]";
                PROBE_FAIL_KINDS.record(e);                    // its first stack and game, for the readout
                if ((ExternalController.traceCast() || e instanceof NullPointerException)
                        && PROBE_FAIL_DUMPS.incrementAndGet() <= 30) {
                    final StringBuilder st = new StringBuilder();
                    for (forge.game.spellability.SpellAbilityStackInstance si : live.getStack()) {
                        st.append(" | live stack: ").append(si.getSpellAbility().getHostCard()).append(' ')
                                .append(si.getSpellAbility());
                    }
                    System.out.println("  [probe-failed] " + what + st + LogTag.where(live));
                    e.printStackTrace(System.out);
                }
            }
            if (answer >= 0) {
                what += " {answer: " + answers.get(answer).text() + "}";
            }
            // the best answer's values stand for the option: the judge's where it values, else the policy's value head
            final int row = solver && valuer.probeHasJudge() ? 1 : 0;
            if (keep == null || (!Float.isNaN(v[row][i]) && (Float.isNaN(keep[row]) || v[row][i] > keep[row]))) {
                keep = new float[]{v[0][i], v[1][i], v[2][i], v[3][i]};
                keepWhat = what;
                keepFz = fzAll == null ? null : fzAll.clone();
            }
            if (fzAll != null && changedFz == null && "judged".equals(fzAll[1]) && fzAll[0] != null) {
                changedFz = fzAll.clone();
            }
            }
            for (int r = 0; r < 4; r++) {
                v[r][i] = keep[r];
            }
            if (fzAll != null && runs > 1) {
                // the kept answer's verdict, unless it changed nothing and another answer did
                final String[] use = keepFz != null && !("judged".equals(keepFz[1]) && keepFz[0] == null) || changedFz == null
                        ? keepFz : changedFz;
                System.arraycopy(use, 0, fzAll, 0, fzAll.length);
            }
            desc[i] = keepWhat.replace('\t', ' ');
        }
        } finally {
            saved.restore();
            LiveGuard.GUARDED.remove();
            LureMemo.resume();
        }
        return v;
    }

    static final java.util.concurrent.atomic.AtomicLong LETHAL_BURN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LETHAL_PUMP = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LETHAL_REFUTED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong LETHAL_PASS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Zero the counters a batch's readout and done.properties report (lethal, aim, probe, idle, crack-back), at the start
     * of every SelfPlay batch: a serve JVM plays many batches, and without this each batch reported the JVM's lifetime.
     * Measurement only: nothing in play reads them. PROBE_FAIL_DUMPS stays: it caps the dumps per JVM.
     */
    static void resetBatchCounters() {
        for (java.util.concurrent.atomic.AtomicLong a : new java.util.concurrent.atomic.AtomicLong[]{
                LETHAL_BURN, LETHAL_PUMP, LETHAL_REFUTED, LETHAL_PASS,
                AIM_PROBED, AIM_FOUND, AIM_NANOS,
                PROBE_UNBUNDLED, PROBE_TARGET_LOST, PROBE_PLAN_LOST, PROBE_TARGETED, PROBE_CHOICE, PROBE_POOL_LEFT,
                PROBE_PLANNED, PROBE_FOREIGN_TARGET,
                IDLE_WITHHELD, IDLE_WITHHOLD_REPLACED, SWEEP_HELD, SWEEP_BAN_REPLACED,
                JUDGE_NANOS,
                CRACK_CAST_FORCED, CRACK_AIM_FORCED, CRACK_RESERVED, CRACK_CAST_DONE, CRACK_CAST_MISSED, CRACK_AIM_DONE,
                CRACK_AIM_MISSED, CRACK_HOLD_KEPT, CRACK_HOLD_BROKEN}) {
            a.set(0);
        }
    }

    /**
     * *** A WIN THAT ARITHMETIC PROVES IS TAKEN, WHATEVER THE POLICY PREFERS. *** The policy scores candidates on a
     * learned value; lethal is exact, and a policy that aims its Shock at a creature with the opponent on 2 is simply
     * wrong. Two cases, both cheap enough to ask at every spell decision:
     *
     * <p>BURN AND LIFE LOSS: a candidate whose damage or life loss to the opponent's face covers their life
     * ({@link Lethal#faceAmount}). Confirmed by resolving it on a game copy (the probe's cast, with its bundled target
     * and payment) because prevention, "can't lose life" or a replacement is invisible to the arithmetic; only the
     * few arithmetic hits are copied, so the search cost is paid only when a win is on the table.
     *
     * <p>PUMPS AFTER BLOCKS: the combat solver credits an attack with our pumps only where they make it lethal
     * (CombatSolver's our pumps), and activating them is a later spell decision nothing else ties to that plan. When the unblocked attackers' damage plus what one pump source can
     * add by repeating ({@link Lethal#pumpPick}) covers the opponent's life, that pump is taken; each activation is
     * re-checked at the next decision, so the pumping continues exactly while it still reaches lethal. Once the
     * unblocked damage alone is lethal, the seat passes: any action then can only take damage away.
     *
     * <p>Deterministic in the state, so a rollout's base game and its replays take the same win.
     */
    private int lethalPick(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                           float[] logits) {
        final Player me = ctl.getPlayer();
        Player opp = null;
        for (Player p : g.getPlayers()) {
            if (!p.equals(me) && !p.hasLost()) {
                opp = p;
            }
        }
        if (!"spell".equals(type)) {
            // inside a live multi-action line: our drain trigger's target and its optional use or payment
            if (opp == null || options.isEmpty()) {
                return -1;
            }
            forge.game.spellability.SpellAbility ctx = null;
            if ("confirm_trigger".equals(type)) {
                final forge.game.trigger.WrappedAbility w = ctl.pendingTrigger();
                ctx = w == null ? null : w.getWrappedAbility();
            } else {
                for (ExternalDecisionOption o : options) {
                    if (o.contextAbility != null) {
                        ctx = o.contextAbility;
                        break;
                    }
                }
            }
            if ("target".equals(type) && !opp.cantLose()) {
                final int win = Lethal.targetLethalPick(opp, options, ctx);
                if (win >= 0) {
                    return win;
                }
            }
            return Lethal.linePick(g, opp, type, options, ctx);
        }
        Lethal.FODDER_GUARD.remove();
        if (options.size() < 2) {
            return -1;
        }
        if (opp == null || opp.cantLose()) {
            return -1;
        }
        final int life = opp.getLife();
        final boolean[] burn = new boolean[options.size()];
        boolean any = false;
        for (int i = 0; i < options.size(); i++) {
            // an X spell is counted at the most X it can pay; the probe below casts it at its own X (XDecision.xOf)
            final ExternalDecisionOption o = options.get(i);
            if (isSpell(o) && Lethal.faceAmount(o, me, ctl.spellXBoundFor(o.moveId, o.sourceAbility)) >= life) {
                burn[i] = true;
                any = true;
            }
        }
        if (any) {
            final float[][] v = probeValues(ctl, g, seat, options, new String[options.size()], burn, false);
            int best = -1;
            for (int i = 0; i < options.size(); i++) {
                if (burn[i] && v[3][i] > 0f && (best < 0 || logits[i] > logits[best])) {
                    best = i;
                }
            }
            if (best >= 0) {
                LETHAL_BURN.incrementAndGet();
                return best;
            }
            LETHAL_REFUTED.incrementAndGet();
        }
        final int pump = Lethal.pumpPick(g, me, opp, options, logits);
        if (pump >= 0) {
            (options.get(pump).isPass ? LETHAL_PASS : LETHAL_PUMP).incrementAndGet();
            final Object[] need = Lethal.PUMP_NEED.get();
            if (need != null && !options.get(pump).isPass) {
                stageRepeat(ctl, me, (forge.game.spellability.SpellAbility) need[0], (Integer) need[1]);
            }
            return pump;
        }
        return Lethal.reachPick(g, me, opp, options, logits);
    }

    /**
     * CombatSolver's trick game, AFTER BLOCKS: our combat actions follow the solver's plan. The solver chose its attack or its
     * blocks valuing the combat with the actions it would take once blocks were known; this is where they are taken.
     * At each of our decisions in the declare-blockers step the plan is re-made on the combat as it stands (so a pump
     * repeats only while it still pays), and its first action is matched among the candidates; with nothing left to
     * play, we pass. Our own action on the stack resolves first, then we re-plan; the opponent's action on the stack is
     * planned THROUGH -- our response resolves before it (Shock in answer to their pump, Giant Growth in answer to their
     * burn, a counterspell). An opposing stack action of a kind the plan does not model, or a plan the candidates
     * cannot carry out, leaves the decision to the policy.
     */
    /** {@link RespondSearch}: the option to play while an opponent's item on the stack would remove a permanent of ours,
     *  or -1 (no such window, nothing to do besides pass, or an option the probe could not play exactly). */
    private int respondPick(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options) {
        if (!"spell".equals(type) || !valuer.hasJudge() || g.getStack().isEmpty()) {
            return -1;
        }
        final Player me = ctl.getPlayer();
        if (me == null) {
            return -1;
        }
        final boolean removal = RespondSearch.threatened(me);
        final boolean discard = !removal && RespondSearch.discardIncoming(me) && RespondSearch.castsFromHand(options);
        if (!removal && !discard) {
            return -1;
        }
        final boolean[] only = RespondSearch.candidates(options);
        if (only == null) {
            return -1;
        }
        windowOpened("respond");
        RespondSearch.WINDOWS.incrementAndGet();
        if (discard) {
            RespondSearch.DISCARD_WINDOWS.incrementAndGet();
        }
        final long t0 = System.nanoTime();
        PROBE_STACK.set(Boolean.TRUE);
        try {
            final String[] desc = new String[options.size()];
            final float[][] v = probeValues(ctl, g, seat, options, desc, only, true);
            int pass = -1;
            for (int i = 0; i < options.size(); i++) {
                if (!only[i]) {
                    continue;
                }
                if (v[2][i] != 1f || Float.isNaN(v[1][i])) {
                    RespondSearch.HANDED_BACK.incrementAndGet();
                    if (RespondSearch.TRACE) {
                        System.out.println("  [respond] handed back: " + desc[i] + LogTag.where(g));
                    }
                    return -1;
                }
                if (pass < 0 && options.get(i).isPass) {
                    pass = i;
                }
            }
            RespondSearch.SEARCHED.incrementAndGet();
            // the pass first: an answer is played only if the board it leaves is worth more than letting the stack resolve
            int best = pass;
            for (int i = 0; i < options.size(); i++) {
                if (only[i] && i != pass && v[1][i] > v[1][best]) {
                    best = i;
                }
            }
            if (RespondSearch.TRACE) {
                for (int i = 0; i < options.size(); i++) {
                    if (only[i]) {
                        System.out.printf("  [respond] %s %+.4f %s%n", i == best ? "*" : " ", v[1][i], desc[i]);
                    }
                }
            }
            if (best == pass && RespondSearch.anyCounterspell(options)) {
                RespondSearch.PASS_TO_POLICY.incrementAndGet();
                return -1;                 // nothing beat passing; whether to counter instead is the policy's
            }
            (best == pass ? RespondSearch.PASSED : RespondSearch.ACTED).incrementAndGet();
            if (best != pass) {
                stageEtbAnswer(ctl, g, options.get(best));
            }
            return best;
        } finally {
            PROBE_STACK.remove();
            RespondSearch.NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    static final java.util.concurrent.atomic.AtomicLong ETB_ANSWER_STAGED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** AN ANSWER CAST FOR ITS ENTERS TRIGGER GOES ON THE THREATENED CREATURE. *** (Celestial Armor in response to their
     * Doom Blade: its trigger gives the creature it attaches to hexproof and indestructible; Mischievous Pup's returns it
     * to our hand.) The cast takes no target; its trigger's is asked later, where two like creatures were a coin flip.
     * The creature of ours their item on top of the stack targets, when the trigger may target it
     * ({@link #etbAnswerTarget}), is staged as that target -- live here, and on the respond copy that valued the cast.
     */
    private static void stageEtbAnswer(ExternalController ctl, Game g, ExternalDecisionOption o) {
        final forge.game.spellability.SpellAbility sa = o.sourceAbility;
        final forge.game.card.Card c = sa == null ? null : etbAnswerTarget(ctl.getPlayer(), g, sa.getHostCard());
        if (c != null) {
            ctl.stageCastTargets(sa.getHostCard().getId(), List.of(c.getId()));
            ETB_ANSWER_STAGED.incrementAndGet();
        }
    }

    /**
     * The creature of {@code me}'s that the opponent's item on top of the stack targets and that {@code host}'s own
     * enters trigger can target, or null: the target an answer cast for that trigger is played with.
     */
    static forge.game.card.Card etbAnswerTarget(Player me, Game g, forge.game.card.Card host) {
        if (me == null || host == null || host.isInstant() || host.isSorcery() || g.getStack().isEmpty()) {
            return null;
        }
        final List<forge.game.spellability.SpellAbility> etbs = new java.util.ArrayList<>();
        for (forge.game.trigger.Trigger t : host.getTriggers()) {
            if (t.getMode() == forge.game.trigger.TriggerType.ChangesZone
                    && "Battlefield".equals(t.getParam("Destination")) && "Card.Self".equals(t.getParam("ValidCard"))) {
                final forge.game.spellability.SpellAbility ex = t.ensureAbility();
                if (ex != null && ex.usesTargeting()) {
                    ex.setActivatingPlayer(me);
                    etbs.add(ex);
                }
            }
        }
        final forge.game.spellability.SpellAbility top = g.getStack().peekAbility();
        if (etbs.isEmpty() || top == null || me.equals(top.getActivatingPlayer())) {
            return null;
        }
        for (forge.game.spellability.SpellAbility x = top; x != null; x = x.getSubAbility()) {
            if (x.getTargets() == null) {
                continue;
            }
            for (forge.game.card.Card c : x.getTargets().getTargetCards()) {
                if (me.equals(c.getController())) {
                    for (forge.game.spellability.SpellAbility ex : etbs) {
                        if (ex.canTarget(c)) {
                            return c;
                        }
                    }
                }
            }
        }
        return null;
    }

    /**
     * *** A LIVE REPEAT PAYS ITS PART OF THE JOINT PLAN. *** A solver committing this seat to {@code k} activations of
     * {@code sa} (a lethal pump line) has the cast about to be made pay the first part of the joint plan for all k from
     * what is free now (ExternalController.rankFor(..., k), ManaPlans.splitRepeat): ranked alone, one activation's best
     * plan can take the colour a later one needs. The next activation, picked at the next priority, stages its part of
     * the k-1 left on the board this one leaves.
     */
    private static void stageRepeat(ExternalController ctl, Player me, forge.game.spellability.SpellAbility sa, int k) {
        if (k <= 1 || sa == null) {
            return;
        }
        final java.util.Set<Integer> free = new java.util.HashSet<>();
        for (CombatTricks.Source x : CombatTricks.sources(me, java.util.Set.of())) {
            free.add(x.card().getId());
        }
        final ManaPlans.Commitment joint = ctl.rankFor(sa, me, free, null, k);
        if (joint != null && joint.perActivation != null && !joint.perActivation.isEmpty()) {
            ctl.stagePlan(sa, me, joint.perActivation.get(0));
            REPEAT_STAGED.incrementAndGet();
        } else {
            REPEAT_UNSTAGED.incrementAndGet();
        }
    }

    static final java.util.concurrent.atomic.AtomicLong PROBE_FLOAT_FAILED = new java.util.concurrent.atomic.AtomicLong();

    static final java.util.concurrent.atomic.AtomicLong REPEAT_STAGED = new java.util.concurrent.atomic.AtomicLong(),
            REPEAT_UNSTAGED = new java.util.concurrent.atomic.AtomicLong();

    /** The combat search's trick plan at one priority: the set to play (null: none, pass), or a hand-off to the policy. */
    record TrickPlan(CombatTricks.Sel plan, boolean handoff) {
        boolean plays() {
            return plan != null && !plan.tpls.isEmpty();
        }
    }

    /**
     * The combat search's trick plan at this priority of the declare-blockers step, as {@link #trickPick} plays it.
     * Our own action on the stack resolves first (none, we re-plan after); THEIR action is answered through its
     * resolution: our response resolves before it (CombatSolver.trickPlan with it committed); one the plan does not
     * model and that touches the combat goes to the policy.
     */
    TrickPlan trickPlanNow(ExternalController ctl, Game g) {
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        final Player me = ctl.getPlayer();
        CombatTricks.Tpl cm = null;
        forge.game.spellability.SpellAbility top = null;
        if (!g.getStack().isEmpty()) {
            top = g.getStack().peekAbility();
            if (top == null || me.equals(top.getActivatingPlayer())) {
                return new TrickPlan(null, false);
            }
            cm = CombatTricks.fromStack(top);
            if (cm == null) {
                return new TrickPlan(null, !CombatTricks.leavesCombat(top));
            }
        }
        try {
            final CombatSolver cs = new CombatSolver(ctl, this, me);
            final CombatTricks.Sel plan = cs.trickPlan(ph.getCombat(), cm, top);
            return new TrickPlan(plan, cs.stepHandoff());
        } catch (RuntimeException e) {
            Failures.fail("NetAgent.trickPick", e);
            return new TrickPlan(null, true);
        }
    }

    /**
     * The creatures trick {@code t} of {@code plan} sacrifices (CombatTricks.sacrificedBy), staged for {@code sa}'s
     * sacrifice cost, so the cast pays with them (CostSolver.pick takes a staged payment). This activation takes the
     * first k; a repeat is planned again on the board it leaves, and stages its own.
     */
    private static void stageFodder(forge.game.spellability.SpellAbility sa, CombatTricks.Sel plan, CombatTricks.Tpl t) {
        if (t.fodder == null || sa == null || sa.getPayCosts() == null) {
            return;
        }
        final List<forge.game.card.Card> taken = CombatTricks.sacrificedBy(plan, t);
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostSacrifice cs && !cs.payCostFromSource()) {
                final int k = cs.getAbilityAmount(sa);
                if (k > 0 && taken.size() >= k) {
                    CostSolver.STAGED.get().put(CostSolver.stageKey(sa, part),
                            new forge.game.card.CardCollection(taken.subList(0, k)));
                    FODDER_STAGED.incrementAndGet();
                }
                return;
            }
        }
    }

    static final java.util.concurrent.atomic.AtomicLong FODDER_STAGED = new java.util.concurrent.atomic.AtomicLong();

    /** -Daz.catalogueaudit (diagnostic): at each after-blocks decision, every option with what the catalogue makes of it. */
    static final boolean CATALOGUE_AUDIT = AzFlags.on("catalogueaudit");

    /**
     * One CATAUDIT line per non-pass option of this after-blocks decision: its card, its target and whether that target
     * is in this combat, and the catalogue kinds (CombatTricks) its ability has for us, or UNMODELLED. What the trick
     * search can play is exactly the modelled ones; the audit states (tools: data/state_probes/catalogue_audit) put one
     * card at a time in a combat to list what the catalogue misses.
     */
    private static void catalogueAudit(ExternalController ctl, Game g, List<ExternalDecisionOption> options) {
        final java.util.Map<String, java.util.List<Integer>> kinds = new java.util.HashMap<>();
        for (CombatTricks.Entry e : CombatTricks.catalogue(ctl.getPlayer(), true)) {
            kinds.computeIfAbsent(CombatTricks.castKey(e.sa()), k -> new java.util.ArrayList<>()).add(e.kind());
        }
        final forge.game.combat.Combat combat = g.getPhaseHandler().getCombat();
        for (ExternalDecisionOption o : options) {
            if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null) {
                continue;
            }
            final forge.game.GameEntity t = ctl.findTargetEntity(o.secondaryEntityId);
            final boolean inCombat = t instanceof forge.game.card.Card c && combat != null
                    && (combat.isAttacking(c) || combat.isBlocking(c));
            final java.util.List<Integer> k = kinds.get(CombatTricks.castKey(o.sourceAbility));
            System.out.printf("CATAUDIT\t%s\t%s\t%s\t%s\t%s%n", o.sourceAbility.getHostCard() == null ? "?"
                            : o.sourceAbility.getHostCard().getName(), o.sourceAbility.getApi(),
                    t == null ? "-" : t.toString(), inCombat ? "combat" : "other",
                    k == null ? "UNMODELLED" : k.toString());
        }
    }


    /**
     * *** WHAT THE TRICK SEARCH CANNOT MODEL IS NOT ITS TO REFUSE. *** Where its plan is to play nothing, the casts it
     * weighed are rightly passed; but a cast aimed at a creature in this combat that its catalogue has no entry for was
     * never weighed, and passing it by rule made it uncastable in combat, whatever it would do. Among pass and those
     * casts, the one the policy prefers (its logits; never a search-only option) is played, as this search's pick, so the
     * stops of their combat that bind every other policy pick to pass (Bind) do not undo it.
     */
    private static int delegated(ExternalController ctl, Game g, List<ExternalDecisionOption> options, float[] logits,
                                 int pass) {
        final forge.game.combat.Combat combat = g.getPhaseHandler().getCombat();
        if (pass < 0 || combat == null) {
            return pass;
        }
        java.util.Set<String> modelled = null;
        int best = pass;
        boolean offered = false;
        for (int i = 0; i < options.size() && i < logits.length; i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass || o.holdWindow >= 0 || o.searchOnly || o.sourceAbility == null || o.secondaryIsPlayerEntity
                    || !(ctl.findTargetEntity(o.secondaryEntityId) instanceof forge.game.card.Card c)
                    || !(combat.isAttacking(c) || combat.isBlocking(c))) {
                continue;
            }
            if (modelled == null) {
                modelled = new java.util.HashSet<>();
                for (CombatTricks.Entry e : CombatTricks.catalogue(ctl.getPlayer(), true)) {
                    modelled.add(CombatTricks.castKey(e.sa()));
                }
            }
            if (modelled.contains(CombatTricks.castKey(o.sourceAbility))) {
                continue;                                    // weighed by the plan, and not played
            }
            offered = true;
            SolverStats.TRICK_UNMODELLED_BY_CARD.computeIfAbsent(o.sourceAbility.getHostCard() == null ? "?"
                    : o.sourceAbility.getHostCard().getName(), k -> new java.util.concurrent.atomic.AtomicLong())
                    .incrementAndGet();
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        if (offered) {
            SolverStats.TRICK_UNMODELLED.incrementAndGet();
        }
        if (best != pass) {
            SolverStats.TRICK_DELEGATED.incrementAndGet();
        }
        return best;
    }

    /**
     * Is the live option's ability {@code live} the cast the plan priced as {@code planned}? The same ability; under
     * the wide trick shapes, the same ability with the same kicker paid (a kicked option is a fresh copy, LegalMoves).
     */
    private static boolean sameCast(forge.game.spellability.SpellAbility live, forge.game.spellability.SpellAbility planned) {
        return CombatTricks.castKey(live).equals(CombatTricks.castKey(planned));
    }

    private int trickPick(ExternalController ctl, Game g, int seat, String type, List<ExternalDecisionOption> options,
                          float[] logits) {
        if (!"spell".equals(type) || options.isEmpty() || !CombatSolver.wants(seat)) {
            return -1;
        }
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        if (ph == null || !CombatSolver.trickStep(ph.getPhase()) || ph.getCombat() == null) {
            return -1;
        }
        int pass = -1;
        for (int i = 0; i < options.size(); i++) {
            if (options.get(i).isPass) {
                pass = i;
            }
        }
        final Player me = ctl.getPlayer();
        if (CATALOGUE_AUDIT) {
            catalogueAudit(ctl, g, options);
        }
        final TrickPlan tp = ctl.takeTrickPlan();          // the regeneration rule's, at this very priority
        final TrickPlan at = tp != null ? tp : trickPlanNow(ctl, g);
        if (at.handoff()) {
            CombatSolver.TRICK_HANDOFF.incrementAndGet();
            return -1;                                       // an action the plan does not model: the policy answers
        }
        final CombatTricks.Sel plan = at.plan();
        if (plan == null) {
            return delegated(ctl, g, options, logits, pass);
        }
        for (CombatTricks.Tpl t : plan.tpls) {
            // *** THE PLANNED ABILITY, NOT ONE OF ITS KIND. *** A card with two pumps (Aetherling's +1/-1 and -1/+1)
            // matched by its api alone played whichever came first; the exact ability is taken when it is offered
            boolean exactOffered = false;
            for (ExternalDecisionOption o : options) {
                exactOffered |= !o.isPass && o.sourceAbility != null && sameCast(o.sourceAbility, t.sa);
            }
            for (int i = 0; i < options.size(); i++) {
                final ExternalDecisionOption o = options.get(i);
                final forge.game.spellability.SpellAbility sa = o.sourceAbility;
                if (o.isPass || sa == null || sa.getHostCard() == null || sa.getHostCard().getId() != t.host.getId()
                        || sa.getApi() != t.sa.getApi() || (exactOffered && !sameCast(sa, t.sa))
                        || (CombatTricks.kickerMask(sa) != CombatTricks.kickerMask(t.sa))) {
                    continue;
                }
                if (t.mode != null) {
                    // a modal spell's planned mode: the option that casts with it (Fortify's +0/+2, not its +2/+0)
                    final forge.game.spellability.AbilitySub om = ctl.spellModeFor(o.moveId);
                    if (om == null || !java.util.Objects.equals(om.getDescription(), t.mode.getDescription())) {
                        continue;
                    }
                }
                if (t.kind == CombatTricks.EDICT) {
                    // an edict targets the creature's controller; the creature is that player's choice
                    if (!o.secondaryIsPlayerEntity
                            || o.secondaryEntityId != ExternalController.targetKey(t.target.getController())) {
                        continue;
                    }
                } else if (t.kind == CombatTricks.REDIRECT) {
                    // the redirect's target is its Effect link's: a player, or a creature
                    if (t.face != null ? !o.secondaryIsPlayerEntity
                            || o.secondaryEntityId != ExternalController.targetKey(t.face)
                            : t.target == null || o.secondaryIsPlayerEntity || o.secondaryEntityId != t.target.getId()) {
                        continue;
                    }
                } else if (t.helper != null) {
                    // a granted bounce (Retraction Helix): cast at the creature granted it; the bounce is the next
                    // priority's, a board ability of that creature then
                    if (o.secondaryIsPlayerEntity || o.secondaryEntityId != t.helper.getId()) {
                        continue;
                    }
                } else if (t.kind == CombatTricks.FIGHT) {
                    // a fight option carries its victim and its fighter (FightSearch); a charm's carries the fighter, its
                    // victim staged below for the cast's next target
                    if (t.source == null || t.target == null || (o.fighterKey >= 0
                            ? o.fighterKey != ExternalController.targetKey(t.source) || o.secondaryEntityId != t.target.getId()
                            : o.secondaryIsPlayerEntity || o.secondaryEntityId != t.source.getId())) {
                        continue;
                    }
                } else if (t.target != null
                        && (t.mode != null ? t.mode : CombatTricks.targetingLink(t.sa)).usesTargeting()
                        && (o.secondaryIsPlayerEntity || o.secondaryEntityId != t.target.getId())) {
                    continue;                                // the target is the mode's or the targeting link's
                }
                if (t.etb != null && t.target != null) {
                    // the cast takes no target: its enters trigger's is the planned creature, staged on the card
                    ctl.stageCastTargets(t.host.getId(), List.of(t.target.getId()));
                }
                if (t.kind == CombatTricks.FIGHT && o.fighterKey < 0) {
                    ctl.stageCastTargets(t.host.getId(), List.of(t.target.getId()));   // the victim, the cast's next target
                }
                CombatSolver.TRICK_PLAYED.incrementAndGet();
                ctl.stageColour(t.host.getId(), CombatTricks.chosenProtection(t));
                if (t.kind == CombatTricks.REDIRECT) {
                    ctl.stageSource(t.host.getId(), t.source);   // the source whose damage the plan moved
                }
                stageFodder(sa, plan, t);
                // *** A REPEAT IS PAID AS THE SEARCH DIVIDED IT. *** The set plans k activations as one joint plan
                // divided per cast; this cast pays the first part, so the next activation, planned again on the board
                // it leaves, still finds the sources the rest of the joint plan kept for it
                final List<ManaPlans.Commitment> parts = plan.plans == null ? null : plan.plans.get(t);
                final int ti = plan.tpls.indexOf(t);
                if (parts != null && !parts.isEmpty() && parts.get(0) != null && ti >= 0 && plan.counts.get(ti) > 1) {
                    ctl.stagePlan(sa, me, parts.get(0));
                    REPEAT_STAGED.incrementAndGet();
                }
                return i;
            }
        }
        CombatSolver.TRICK_UNMATCHED.incrementAndGet();
        return -1;
    }

    private void probe(ExternalController ctl, Game live, int seat, List<ExternalDecisionOption> options, float[] logits) {
        final String[] desc = new String[options.size()];
        final float[][] v = probeValues(ctl, live, seat, options, desc);
        final StringBuilder sb = new StringBuilder();
        sb.append(String.format("PROBE game %d turn %d seat %d (%s):%n", gameId(),
                live.getPhaseHandler().getTurn(), seat, live.getPhaseHandler().getPhase()));
        for (int i = 0; i < options.size(); i++) {
            sb.append(String.format("  %-90s policy logit %+7.3f  V_policy %+.3f  V_solver %+.3f%n",
                    desc[i].length() > 90 ? desc[i].substring(0, 90) : desc[i], logits[i], v[0][i], v[1][i]));
        }
        System.out.print(sb);
        System.out.flush();
    }

    /**
     * -Daz.trace=gapcalib=<tsv> (DIAGNOSTIC, off by default): at each spell decision offering a sacrifice ({@link #sacrifices}) or,
     * in the opponent's end step, an end-step ability ({@link #endStepAbility}), the judge's 1-ply values on two copies
     * seeded apart (PROBE_SALT): the pass under each seed -- their difference is the copy noise the veto and rule margins
     * must clear -- and each such option under each. One row per option, flushed per row. Changes no choice: the probe
     * restores the live game's generator.
     */
    static final String GAP_CALIB = AzFlags.tracePath("gapcalib");
    private static java.io.PrintWriter gapOut;

    private static synchronized void gapRow(String row) {
        try {
            if (gapOut == null) {
                final boolean fresh = !java.nio.file.Files.exists(java.nio.file.Paths.get(GAP_CALIB));
                gapOut = new java.io.PrintWriter(java.nio.file.Files.newBufferedWriter(java.nio.file.Paths.get(GAP_CALIB),
                        java.nio.charset.StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.APPEND));
                if (fresh) {
                    gapOut.println("game\tturn\tphase\ttheir_turn\tseat\tkind\toption\tv_pass_s0\tv_pass_s1\tv_opt_s0"
                            + "\tv_opt_s1\tstack_empty");
                }
            }
            gapOut.println(row);
            gapOut.flush();
        } catch (java.io.IOException e) {
            throw new RuntimeException("cannot write the gap calibration log " + GAP_CALIB, e);
        }
    }

    private void gapCalib(ExternalController ctl, Game g, int seat, List<ExternalDecisionOption> options) {
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        final boolean theirEnd = ph.getPhase() == forge.game.phase.PhaseType.END_OF_TURN
                && !ctl.getPlayer().equals(ph.getPlayerTurn());
        int pass = -1;
        final boolean[] only = new boolean[options.size()];
        final String[] kind = new String[options.size()];
        boolean any = false;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass && o.holdWindow < 0 && pass < 0) {
                pass = i;
            } else if (o.sourceAbility != null && o.holdWindow < 0 && sacrifices(o.sourceAbility)) {
                kind[i] = "sac";
            } else if (theirEnd && endStepAbility(o)) {
                kind[i] = "eot";
            }
            if (kind[i] != null) {
                only[i] = true;
                any = true;
            }
        }
        if (!any || pass < 0) {
            return;
        }
        only[pass] = true;
        final float[][] vs = new float[2][];
        for (int k = 0; k < 2; k++) {
            PROBE_SALT.set(new long[]{stateSeed(g, seat) + (k + 11) * 0x9E3779B97F4A7C15L, 1});
            try {
                vs[k] = probeValues(ctl, g, seat, options, new String[options.size()], only, true)[1];
            } finally {
                PROBE_SALT.remove();
            }
        }
        for (int i = 0; i < options.size(); i++) {
            if (kind[i] == null) {
                continue;
            }
            gapRow(gameId() + "\t" + ph.getTurn() + "\t" + ph.getPhase() + "\t" + !ctl.getPlayer().equals(ph.getPlayerTurn())
                    + "\t" + seat + "\t" + kind[i] + "\t" + options.get(i).description.replace('\t', ' ')
                    + "\t" + vs[0][pass] + "\t" + vs[1][pass] + "\t" + vs[0][i] + "\t" + vs[1][i] + "\t"
                    + g.getStack().isEmpty());
        }
    }

    /** The PROBE_ALL row for one decision: the pick (argmax of the logits at temperature 0, as the pilot plays) against
     *  each value head's best candidate. */
    private void probeAll(ExternalController ctl, Game live, int seat, List<ExternalDecisionOption> options, float[] logits) {
        final long t0 = System.nanoTime();
        final String[] desc = new String[options.size()];
        final float[][] v = probeValues(ctl, live, seat, options, desc);
        int pick = 0;
        double mx = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < logits.length && i < options.size(); i++) {
            if (logits[i] > mx) {
                mx = logits[i];
                pick = i;
            }
        }
        double z = 0.0;
        for (int i = 0; i < options.size(); i++) {
            z += Math.exp(logits[i] - mx);
        }
        int bp = -1;
        int bs = -1;
        int pass = -1;
        int nv = 0;
        for (int i = 0; i < options.size(); i++) {
            if (options.get(i).isPass) {
                pass = i;
            }
            if (v[2][i] == 0f) {
                continue;
            }
            nv++;
            if (bp < 0 || v[0][i] > v[0][bp]) {
                bp = i;
            }
            if (!Float.isNaN(v[1][i]) && (bs < 0 || v[1][i] > v[1][bs])) {
                bs = i;
            }
        }
        final int fp = pick;
        final double fmx = mx;
        final double fz = z;
        final java.util.function.IntFunction<String> p = i -> i < 0 ? "nan"
                : String.format("%.4f", Math.exp(logits[i] - fmx) / fz);
        final java.util.function.BiFunction<Integer, Integer, String> val = (h, i) -> i < 0 ? "nan"
                : String.format("%.4f", v[h][i]);
        probeRow(gameId() + "\t" + live.getPhaseHandler().getTurn() + "\t" + live.getPhaseHandler().getPhase() + "\t"
                + seat + "\t" + options.size() + "\t" + nv + "\t" + fp + "\t" + p.apply(fp) + "\t" + desc[fp] + "\t"
                + val.apply(0, fp) + "\t" + val.apply(0, pass) + "\t" + bp + "\t" + val.apply(0, bp) + "\t"
                + (bp < 0 ? "-" : desc[bp]) + "\t" + p.apply(bp) + "\t" + val.apply(1, fp) + "\t" + bs + "\t"
                + val.apply(1, bs) + "\t" + (bs < 0 ? "-" : desc[bs]) + "\t"
                + String.format("%.1f", (System.nanoTime() - t0) / 1e6));
    }

    private int decideScored(ExternalController ctl, String type, String prompt,
                             List<ExternalDecisionOption> options, Game g,
                             int seat, Net seatNet, Net.Scratch seatScratch, Encoding enc,
                             Map<Integer, int[]> slots, float[] zeroFeat,
                             float[] logits, long t0) {
        final int[][] zi = enc.zi2;
        final float[][][] zf = enc.zf2;
        final float[] scalars = enc.scalars;
        final int nEdges = enc.nEdges;
        final java.util.List<CorpusWriter.CandidateRow> rows =
                writer == null ? null : new java.util.ArrayList<>(options.size());
        long azAct = 0, azNetC = 0;
        // the targets' slot vectors, once per targeted slot per decision (Net.slotVector); only for a net that trained it
        final java.util.Map<Integer, float[]> slotVecs = seatNet.targetSlotLive() ? new java.util.HashMap<>() : null;
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption opt = options.get(i);
            final int[] pSlot = opt.isPlayerEntity ? null : slots.get(opt.entityId);
            final int[] sSlot = opt.secondaryIsPlayerEntity ? null : slots.get(opt.secondaryEntityId);
            final int pIdx = pSlot != null ? zi[pSlot[0]][pSlot[1]]
                    : ZoneEncode.indexOf(opt.cardName);
            final float[] pFeat = pSlot != null ? zf[pSlot[0]][pSlot[1]] : zeroFeat;
            final int sIdx = sSlot != null ? zi[sSlot[0]][sSlot[1]] : ZoneEncode.padIdx();
            final float[] sFeat = sSlot != null ? zf[sSlot[0]][sSlot[1]] : zeroFeat;
            final long azA0 = System.nanoTime();
            final float[] action = opt.actionFeatures();
            final long azA1 = System.nanoTime();
            final int tslot = sSlot == null ? -1 : sSlot[0] * ZoneEncode.MAX_CARDS + sSlot[1];
            final float[] tvec = slotVecs == null || tslot < 0 ? null
                    : slotVecs.computeIfAbsent(tslot, k -> seatNet.slotVector(enc.zi, enc.zf, enc.ce, nEdges, k));
            logits[i] = seatNet.scoreCandidate(seatScratch, pIdx, pFeat, 0, sIdx, sFeat, 0,
                    opt.secondaryIsPlayerEntity, opt.secondaryOwnedByDecider, action, 0, tvec);
            azNetC += System.nanoTime() - azA1;
            azAct += azA1 - azA0;
            if (rows != null) {
                final CorpusWriter.CandidateRow r = new CorpusWriter.CandidateRow();
                // LOCAL indices: the corpus numbers only the cards it contains. Assigned here,
                // where the card is provably present, so the table can never miss one.
                r.primary = cards.localIndex(pIdx);
                r.secondary = cards.localIndex(sIdx);
                r.owned = opt.secondaryOwnedByDecider;
                r.isPlayer = opt.secondaryIsPlayerEntity;
                r.action = action;
                r.primaryFeat = pFeat;
                r.secondaryFeat = sFeat;
                r.tslot = tslot;
                rows.add(r);
            }
        }
        // *** THE ROW RECORDS THE BOARD THE CANDIDATES WERE SCORED ON. *** From here to the write, a pick may search on
        // the live board (the trick plan in the declare-blockers step, lethal's probe, the crack and fizzle checks, the
        // aim probe), and a search encodes boards of its own and runs the net on this decision's scratch. The row is
        // written from `enc`, which no search can change; the value is read from the scratch before any of them runs.
        final float scoredValue = seatNet.value(seatScratch);
        if (!PROBE_TURNS.isEmpty() && "spell".equals(type) && g.getPhaseHandler() != null
                && PROBE_TURNS.contains(g.getPhaseHandler().getTurn())) {
            probe(ctl, g, seat, options, logits);
        }
        if (!PROBE_ALL.isEmpty() && "spell".equals(type) && options.size() >= 2 && g.getPhaseHandler() != null) {
            probeAll(ctl, g, seat, options, logits);
        }
        if (!GAP_CALIB.isEmpty() && "spell".equals(type) && options.size() >= 2 && g.getPhaseHandler() != null
                && valuer.hasJudge()) {
            gapCalib(ctl, g, seat, options);
        }
        // *** TEMPERATURE 0 IS ARGMAX, NOT A DIVISION BY ZERO. ***
        // Sampling at temperature 1 is what R-NaD requires of the ACTOR: mu must be the
        // distribution the policy actually played, and v-trace and NeuRD are both defined against
        // it. It is NOT what you want when ASKING HOW STRONG THE POLICY IS. At a high normalised
        // entropy a sampled seat is still throwing away a large share of its own preference on every
        // decision, so a temperature-1 evaluation measures the policy blurred by its own
        // exploration rather than the policy.
        //
        // A greedy corpus is EVALUATION ONLY: mu is 1 for the chosen action by construction, so
        // pi/mu is meaningless and the rows are not valid R-NaD training data -- the same reason a
        // Forge-AI seat is excluded.
        // the plans' lifecycle at every spell decision, before any solver may take it (HoldOptions.takeDue)
        ctl.holdDue = "spell".equals(type) && !ctl.holdPlans.isEmpty() ? HoldOptions.takeDue(ctl, g) : null;
        final boolean noSearch = Ablation.off(Ablation.Part.SEARCHES, seat);
        final int lethal0 = noSearch ? -1 : lethalPick(ctl, g, seat, type, options, logits);
        final int trick = lethal0 >= 0 ? lethal0
                : trickPick(ctl, g, seat, type, options, logits);
        final int respond = trick >= 0 || noSearch ? -1 : respondPick(ctl, g, seat, type, options);
        final int lethal = trick >= 0 ? trick : respond;
        final String[] solverBy = {lethal0 >= 0 ? "lethal" : trick >= 0 ? "trick" : respond >= 0 ? "respond" : null};
        VetoMask vetoMask = null;
        int pick;
        if (temperature <= 0.0f) {
            int best = -1;
            for (int i = 0; i < logits.length; i++) {
                if ((i >= options.size() || !options.get(i).searchOnly) && (best < 0 || logits[i] > logits[best])) {
                    best = i;
                }
            }
            if (best < 0) {
                best = 0;
            }
            if (lethal >= 0) {
                best = lethal;
            } else {
                final int j = afterPick(ctl, g, seat, type, options, logits, best, solverBy, null);
                if (j >= 0) {
                    best = j;
                }
            }
            best = sweepBan(ctl, g, type, options, logits, best, solverBy);
            if (ConfTrace.ON) {
                ConfTrace.row(this, ctl, g, seat, type, options, logits, best, solverBy[0]);
            }
            // Softmax anyway: the recorded mu and the value diagnostics read from these, and
            // leaving raw logits there would put un-normalised numbers in the corpus.
            Linalg.softmax(logits);
            int chosenIdx = best;
            if (HoldOptions.TRACE && "spell".equals(type) && (!ctl.holdPlans.isEmpty() || ctl.passTurn >= 0)
                    && ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn())) {
                HoldOptions.trace(ctl, g, "final pick " + options.get(best).description + " by "
                        + (solverBy[0] == null ? "policy" : solverBy[0]) + " (plans " + ctl.holdPlans.size()
                        + ", pass turn " + ctl.passTurn + ")");
            }
            final Rollout ro = rollout;
            if (ro != null && ro.deviatedAt < 0) {
                final int idx = decisionIndex;
                final boolean same = idx < ro.baseChosen.length && options.size() == ro.baseN[idx]
                        && best == ro.baseChosen[idx];
                if (idx < ro.devT) {
                    if (!same) {
                        divergedAt(ctl, ro, idx, type, options, best);
                        ro.diverged = true;
                    }
                } else if (idx == ro.devT) {
                    if (!same) {
                        divergedAt(ctl, ro, idx, type, options, best);
                    }
                    int alt = ro.devAlt;
                    // *** A SWEEP HOLD IS KNOWN BY ITS SCHEDULED ALTERNATIVE, NOT THE ONE PLAYED. *** The fizzle veto
                    // below may swap the scheduled option (a discard spell into an empty hand) for another; the replay
                    // still holds the creature, so the ban must still start.
                    final boolean sweep = SelfPlay.ROLL_SWEEP_HOLD > 0 && same && !ro.diverged
                            && sweepHold(ctl, options, best, logits) == ro.devAlt;
                    if (same && !ro.diverged && alt < options.size() && "spell".equals(type)
                            && fizzles(ctl, g, seat, type, options, alt, true)) {
                        // a cast the policy could never play: the replay already holds the base game's board, so take
                        // the policy's next plausible alternative instead of discarding the replay
                        alt = vetoFallback(ctl, g, seat, type, options, logits, ro.baseChosen[idx], alt);
                        if (sweep && alt >= 0 && castsCreature(castOf(options.get(alt)))) {
                            alt = -1;           // a hold that casts another creature asks nothing: retire the replay
                        }
                        if (alt < 0) {
                            ro.vetoed = true;
                        } else {
                            ro.altPlayed = alt;
                            DEV_VETO_REPLACED.incrementAndGet();
                        }
                    }
                    if (ro.vetoed) {
                        // nothing plausible survives the veto: the replay retires at its next decision
                    } else if (same && !ro.diverged && alt < options.size()) {
                        chosenIdx = alt;
                        ro.deviatedAt = idx;
                        if (SelfPlay.ROLL_IDLE_ALL > 0 && options.get(alt).isPass && idlePass(ctl, options, best) >= 0) {
                            ctl.withholdName = options.get(best).sourceAbility.getHostCard().getName();
                            ctl.withholdTurn = g.getPhaseHandler().getTurn();
                            IDLE_WITHHELD.incrementAndGet();
                        }
                        if (sweep) {
                            ctl.sweepBanName = options.get(best).sourceAbility.getHostCard().getName();
                            ctl.sweepBanUntil = g.getPhaseHandler().getTurn() + 2;
                            SWEEP_HELD.incrementAndGet();
                        }
                        if (ro.branchArm) {
                            Branch.armAt(ctl.getGame().getPhaseHandler().getTurn() + 1, ctl.seatIndex());
                        }
                        if (ro.redealSeed != 0) {
                            LabelRedeal.atDeviation(ctl, ro.redealSeed);
                        }
                    } else {
                        ro.diverged = true;
                    }
                }
            }
            pick = chosenIdx;
        } else {
            if (temperature != 1.0f) {
                for (int i = 0; i < logits.length; i++) {
                    logits[i] /= temperature;
                }
            }
            Linalg.softmax(logits);
            pick = lethal >= 0 ? lethal : sample(logits);
            if (lethal < 0) {
                vetoMask = new VetoMask();
                final int j = afterPick(ctl, g, seat, type, options, logits, pick, solverBy, vetoMask);
                if (j >= 0) {
                    pick = j;
                }
            }
            pick = sweepBan(ctl, g, type, options, logits, pick, solverBy);
        }
        // A decision of ours recurring on one board within the turn is a loop's (LoopBreak). Never at a
        // rollout's own deviation point, whose pick is the replay's subject.
        if (rollout == null || rollout.deviatedAt != decisionIndex) {
            final int lb = loopBreak.pick(g, seat, type, prompt, options, logits, pick);
            if (lb < 0) {
                if (session != null) {
                    LOOP_DRAWS.incrementAndGet();
                    session.declareLoop();
                }
            } else if (lb != pick) {
                pick = lb;
                solverBy[0] = "loop";
            }
        }
        final long azAll = System.nanoTime() - t0;
        scoreNanos += azAll;
        SCORE_ALL_NS.addAndGet(azAll);
        SCORE_ACT_NS.addAndGet(azAct);
        SCORE_NET_NS.addAndGet(azNetC);
        SCORE_DECISIONS.incrementAndGet();
        SCORE_CANDS.addAndGet(options.size());
        if (!TRACE_NET.isEmpty()) {
            traceDecision(g, seat, type, prompt, options, logits, pick);
        }

        synchronized (this) {
        // Re-checked under the agent's lock, which beginGame also takes: a game retired DURING this decision
        // must not write into the game that replaced it.
        final GameSession owner = ctl.ownerSession();
        if (owner != null && owner.isRetired()) {
            ZOMBIE_DECISIONS.incrementAndGet();
            throw new RetiredGameException();
        }
        int aimAlt = -1;
        float aimBy = 0f;
        final int aimRow = 1;      // probeValues row: 0 the policy's value head, 1 the solver's net
        boolean probed = false;
        final int[] judgeBest = {-1, -1};
        final float[] judgeGap = {Float.NaN, Float.NaN};
        // *** AIMED ROLLOUTS: WHICH SPELL, NEVER WHETHER. *** Only when the pick is itself a spell, and only against
        // other spells, in a main phase: one ply ahead, acting almost always looks better than holding (a pump or
        // an ability looks permanent on the resolved board), so a pass or a land is never compared.
        if ((aimGap > 0 || !AIM_LOG.isEmpty()) && "spell".equals(type)
                && g.getPhaseHandler() != null
                && g.getPhaseHandler().getPhase() != null && g.getPhaseHandler().getPhase().isMain()
                && pick >= 0 && pick < options.size()
                && isSpell(options.get(pick))) {
            final boolean[] only = new boolean[options.size()];
            int nSpells = 0;
            for (int i = 0; i < options.size(); i++) {
                only[i] = isSpell(options.get(i));
                nSpells += only[i] ? 1 : 0;
            }
            if (nSpells >= 2) {
                final long ta = System.nanoTime();
                if (!valuer.hasJudge()) {
                    throw new IllegalStateException("the aim needs a solver value net (solvervalue)");
                }
                // Both judges on every probe: the second value is one encode of a board already copied and resolved.
                final float[][] pv = probeValues(ctl, g, seat, options, new String[options.size()], only,
                        valuer.hasJudge());
                AIM_NANOS.addAndGet(System.nanoTime() - ta);
                AIM_PROBED.incrementAndGet();
                probed = true;
                for (int r = 0; r < 2; r++) {
                    for (int i = 0; i < options.size(); i++) {
                        if (only[i] && !Float.isNaN(pv[r][i]) && (judgeBest[r] < 0 || pv[r][i] > pv[r][judgeBest[r]])) {
                            judgeBest[r] = i;
                        }
                    }
                    if (judgeBest[r] >= 0 && !Float.isNaN(pv[r][pick])) {
                        judgeGap[r] = pv[r][judgeBest[r]] - pv[r][pick];
                    }
                }
                int best = -1;
                for (int i = 0; i < options.size(); i++) {
                    if (only[i] && !Float.isNaN(pv[aimRow][i]) && (best < 0 || pv[aimRow][i] > pv[aimRow][best])) {
                        best = i;
                    }
                }
                if (!AIM_LOG.isEmpty()) {
                    final StringBuilder sb = new StringBuilder();
                    for (int i = 0; i < options.size(); i++) {
                        if (only[i] && !Float.isNaN(pv[aimRow][i])) {
                            sb.append(sb.length() == 0 ? "" : ",").append(i).append(':').append(pv[aimRow][i]);
                        }
                    }
                    aimLogLine(gameId() + "\t" + seat + "\t" + g.getPhaseHandler().getTurn() + "\t" + decisionIndex
                            + "\t" + pick + "\t" + sb);
                }
                if (aimGap > 0 && best >= 0 && best != pick && !Float.isNaN(pv[aimRow][pick])
                        && pv[aimRow][best] - pv[aimRow][pick] >= aimGap) {
                    aimAlt = best;
                    aimBy = pv[aimRow][best] - pv[aimRow][pick];
                    AIM_FOUND.incrementAndGet();
                }
            }
        }
        if (JUDGE_EOT != null && "spell".equals(type) && pick >= 0 && pick < options.size() && g.getPhaseHandler() != null
                && g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.END_OF_TURN
                && !ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn())) {
            judgeEot(ctl, g, seat, options, pick);
        }
        final Decision d = new Decision();
        if (pick >= 0 && pick < options.size() && options.get(pick).holdWindow >= 0) {
            HoldOptions.chose(ctl, options.get(pick));
        }
        int nHold = 0;
        for (ExternalDecisionOption o : options) {
            nHold += o.holdWindow >= 0 ? 1 : 0;
        }
        if (pick >= 0 && pick < options.size()) {
            final ExternalDecisionOption po = options.get(pick);
            final forge.game.spellability.SpellAbility psa = po.sourceAbility;
            if (!po.isPass && po.holdWindow < 0 && psa != null && psa.getHostCard() != null && !psa.isLandAbility()
                    && !psa.isManaAbility() && (psa.isSpell() || psa.isActivatedAbility())) {
                d.castName = psa.getHostCard().getName();
                d.castSpell = psa.isSpell();
            }
        }
        if (nHold > 0) {
            d.holdIdx = new int[nHold];
            d.holdNames = new String[nHold];
            d.holdSpell = new boolean[nHold];
            d.holdWindow = new int[nHold];
            int k = 0;
            for (int i = 0; i < options.size(); i++) {
                if (options.get(i).holdWindow >= 0) {
                    d.holdIdx[k] = i;
                    d.holdSpell[k] = options.get(i).holdSpell;
                    d.holdWindow[k] = options.get(i).holdWindow;
                    d.holdNames[k++] = options.get(i).holdName;
                }
            }
        }
        if ((SelfPlay.ROLL_EOT > 0 || SelfPlay.ROLL_EOT_ALL > 0) && "spell".equals(type) && pick >= 0 && pick < options.size()
                && options.get(pick).isPass
                && g.getPhaseHandler() != null && g.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.END_OF_TURN
                && !ctl.getPlayer().equals(g.getPhaseHandler().getPlayerTurn())) {
            d.eotIdx = endStepCasts(options);
        }
        if (SelfPlay.ROLL_IDLE_ALL > 0 && "spell".equals(type) && pick >= 0 && pick < options.size()) {
            final int ip = idlePass(ctl, options, pick);
            if (ip >= 0) {
                d.idleIdx = new int[]{ip};
            }
        }
        if (SelfPlay.ROLL_SWEEP_HOLD > 0 && "spell".equals(type) && rollout == null) {
            final int sh = sweepHold(ctl, options, pick, logits);
            if (sh >= 0 && sh != pick) {
                d.sweepIdx = new int[]{sh};
            }
        }
        if (SelfPlay.ROLL_SWEEP_NOW > 0 && "spell".equals(type) && rollout == null) {
            final int sn = sweepNow(ctl, g, options, pick, logits);
            if (sn >= 0) {
                d.sweepNowIdx = new int[]{sn};
            }
        }
        d.aimAlt = aimAlt;
        d.aimGap = aimBy;
        d.probed = probed;
        d.polBest = judgeBest[0];
        d.solBest = judgeBest[1];
        d.polGap = judgeGap[0];
        d.solGap = judgeGap[1];
        d.seat = seat;
        d.type = type;
        d.nCandidates = options.size();
        d.chosen = pick;
        d.moveId = options.get(pick).moveId;
        d.mu = logits[pick];
        // a masked resample (resampleMasked) that stood as the policy's pick: record the probability it was really drawn
        // with, and flag the masked options so the trainer's softmax leaves them out too
        final boolean masked = vetoMask != null && vetoMask.masked != null && solverBy[0] == null;
        if (masked) {
            // *** DIVIDED BY WHAT IS LEFT, NOT BY 1 - p(masked). *** The actor's softmax does not sum to exactly 1, so
            // 1 - p(masked) drifts from the unmasked total; when the masked options carry nearly all the probability
            // that difference is the whole denominator, and the recorded mu came out above 1 or infinite.
            d.mu = (float) (logits[pick] / vetoMask.left);
            if (rows != null) {
                for (int i = 0; i < rows.size() && i < vetoMask.masked.length; i++) {
                    rows.get(i).vetoed = vetoMask.masked[i];
                }
            }
        }
        d.vetoSub = VETO_SUB.equals(solverBy[0]);
        d.solver = d.vetoSub ? null : solverBy[0];
        if (d.solver != null && options.get(pick).sourceAbility != null && options.get(pick).sourceAbility.getHostCard() != null) {
            ctl.solverCastTurn.put(options.get(pick).sourceAbility.getHostCard().getId(), g.getPhaseHandler().getTurn());
        }
        d.turn = recordedTurn(g);
        d.value = scoredValue;
        if (keepProbs) {
            d.probs = java.util.Arrays.copyOf(logits, options.size());
        }
        decisions.add(d);
        if (DEC_LOG) {
            decLine(rollout == null ? "B" : "R", g, seat, type, options, pick);
        }

        if (writer != null) {

            for (int i = 0; i < enc.zi.length; i++) {
                localZone[i] = cards.localIndex(enc.zi[i]);
            }

            for (int i = 0; i < enc.li.length; i++) {
                localLib[i] = cards.localIndex(enc.li[i]);
            }
            // the opponent's TRUE hand, as a label only (CorpusWriter "opp_hand"); the encoding above saw the estimate
            final java.util.List<Player> regs = g.getRegisteredPlayers();
            if (regs.size() == 2) {
                final forge.game.card.CardCollectionView oppHand = regs.get(1 - seat).getCardsIn(forge.game.zone.ZoneType.Hand);
                final int[] oh = new int[oppHand.size()];
                int k = 0;
                for (forge.game.card.Card c : oppHand) {
                    oh[k++] = cards.localIndex(ZoneEncode.indexOf(c.getName()));
                }
                CorpusWriter.TRUE_OPP_HAND.set(oh);
                final java.util.List<Integer> kh = new java.util.ArrayList<>();
                knownHand.of(seat).forEach((row, c) -> {
                    for (int i = 0; i < c; i++) {
                        kh.add(cards.localIndex(row));
                    }
                });
                CorpusWriter.KNOWN_OPP_HAND.set(kh.stream().mapToInt(Integer::intValue).toArray());
            }
            CorpusWriter.BY_RULE.set(d.solver != null || d.vetoSub);
            writer.addDecision(gameId, seat, decisionIndex, d.turn, type, d.value, pick, d.mu,
                    scalars, localZone, enc.zf, enc.zoneH, localLib, enc.libH, localTail(enc.libTail()),
                    enc.libTail() == null ? null : enc.libTail().p(),
                    localTail(enc.handTail()), enc.handTail() == null ? null : enc.handTail().p(), enc.ce, nEdges, rows);
            seatsThisGame.add(seat);
        }
        // After the row is written, never before: the worker retires the game on this flag, and a retired game's
        // row count must include the decision that reached the horizon (the label reads its value).
        final Rollout ro = rollout;
        if (ro != null && ro.deviatedAt >= 0 && seat == ro.truncSeat && d.turn >= ro.truncTurn) {
            ro.truncReached = true;
        }
        decisionIndex++;
        return options.get(pick).moveId;
        }
    }

    /**
     * One row per seat for the FINISHED board, written to a SEPARATE corpus for the value head.
     *
     * <p>*** NO VALUE HEAD HAS EVER SEEN A TERMINAL STATE. *** A player at or below 0 life is a
     * state-based action, so the game ends before anyone makes a decision there and a
     * decision-indexed corpus cannot contain one. The head therefore has no representation of the
     * absorbing boundary at all: it scored a WON board as losing because our own creatures died
     * taking it. A life sweep shows it is otherwise close to right near opponent life 1, so the
     * defect is a narrow discontinuity exactly at zero, and these rows are
     * what close it.
     *
     * <p>Written to its own corpus (-Daz.terminalcorpus), NOT the main one. These rows have no
     * decision, so a policy trainer must never see them: v-trace would scan a row with no legal
     * action and NeuRD would take a log-softmax over an empty candidate set. A separate directory
     * makes that impossible by construction rather than by a flag someone has to remember.
     * tools/train_value.py takes several --corpus directories, so consuming it is free.
     *
     * <p>Called with the game OVER but the session not yet closed, so the loser is still sitting at
     * <= 0 life and the board is the one that ended the game.
     */
    void recordTerminal(CorpusWriter tw, Game g, int winnerSeat) {
        if (tw == null || g == null || winnerSeat < 0 || netBySeat[0] == null) {
            return;                                  // netBySeat[0] null: no seat is the net's, nothing to encode or value
        }
        try {
            final int tGame = tw.beginGame();
            int idx = 0;
            if (TERMINAL_ROWS.get() < 12) {
                final StringBuilder in = new StringBuilder();
                for (Player p : g.getPlayers()) {
                    in.append(p.getLife()).append(p.hasLost() ? "(LOST)" : "").append(' ');
                }
                final StringBuilder reg = new StringBuilder();
                for (Player p : g.getRegisteredPlayers()) {
                    reg.append(p.getLife()).append(p.hasLost() ? "(LOST)" : "").append(' ');
                }
                System.out.printf("  [terminal] winner=%d  getPlayers[%d]: %s |  "
                                + "getRegisteredPlayers[%d]: %s%n",
                        winnerSeat, g.getPlayers().size(), in,
                        g.getRegisteredPlayers().size(), reg);
            }
            final int turn = g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn();
            final int[] seats = new int[netBySeat.length];
            for (int seat = 0; seat < netBySeat.length; seat++) {
                final Net net = netBySeat[seat];
                final Net.Scratch sc = scratchBySeat[seat];
                if (net == null) {
                    continue;                        // no net (a batch where no seat is the net's): no row to value
                }
                final Encoding e = encodeState(g, seat, "terminal", net, sc);
                final float[] scalars = e.scalars;
                final int nEdges = e.nEdges;
                for (int i = 0; i < e.zi.length; i++) {
                    localZone[i] = cards.localIndex(e.zi[i]);
                }
                for (int i = 0; i < e.li.length; i++) {
                    localLib[i] = cards.localIndex(e.li[i]);
                }
                // No candidates: there is no decision at a finished game. The value head reads only
                // the state and the footer's result, which endGame stamps from winnerSeat.
                tw.addDecision(tGame, seat, idx++, turn, "terminal", net.value(sc), 0, 1.0f,
                        scalars, localZone, e.zf, e.zoneH, localLib, e.libH, localTail(e.libTail()),
                        e.libTail() == null ? null : e.libTail().p(),
                        localTail(e.handTail()), e.handTail() == null ? null : e.handTail().p(), e.ce, nEdges,
                        java.util.Collections.emptyList());
                seats[seat] = seat;
            }
            tw.endGame(tGame, idx, winnerSeat, seats, 0);
            TERMINAL_ROWS.addAndGet(idx);
        } catch (Exception e) {
            Failures.rethrowRetired(e);
            Failures.fail("NetAgent.recordTerminal", e);
            // A terminal row is a training extra: never fail a finished game for one.
            TERMINAL_ROW_ERRORS.incrementAndGet();
        }
    }

    /** Terminal rows written, and games whose terminal row could not be produced. */
    static final java.util.concurrent.atomic.AtomicLong TERMINAL_ROWS =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TERMINAL_ROW_ERRORS =
            new java.util.concurrent.atomic.AtomicLong();

    /** Decisions refused because their game was retired (timed out) -- each one a row that would have been misfiled. */
    static final java.util.concurrent.atomic.AtomicLong ZOMBIE_DECISIONS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Sample an index from a normalised distribution.
     *
     * <p>The trailing fallback is not dead code: softmax over an all-masked or numerically extreme
     * row can sum to slightly under 1 in float, and a uniform draw above that sum would fall off
     * the end. Returning the last index is the same choice numpy's searchsorted makes, and losing
     * a game to an ArrayIndexOutOfBounds at 3am is a worse outcome than a one-in-a-million bias.
     */
    private int sample(float[] p) {
        final float u = rng.nextFloat();
        float acc = 0f;
        for (int i = 0; i < p.length; i++) {
            acc += p[i];
            if (u < acc) {
                return i;
            }
        }
        return p.length - 1;
    }
}
