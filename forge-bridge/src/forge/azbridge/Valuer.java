package forge.azbridge;

import java.util.List;
import java.util.Map;

import forge.game.Game;
import forge.game.player.Player;

/**
 * *** THE ONE OWNER OF "VALUE THIS STATE / THESE STATES". *** The seat's policy net's value head and the judge's (the
 * solver value net, {@link #setSolverValueNet}): hypothetical post-combat boards under a {@link CombatOverlay}, hand
 * overlays, lookahead copies one at a time or encoded now and valued later in one batched trunk pass, and the probes'
 * resolved copies. Solvers and the agent ask this; none of them runs a net's value head on a board of its own.
 *
 * <p>The encode itself is the agent's ({@link NetAgent#encodeState}): one encode path, so a solver ranks outcomes with
 * exactly the function the policy plays with. A finished game is never the net's to judge: every batch here goes
 * through the terminal rule before it is returned.
 */
final class Valuer {
    private final NetAgent agent;
    private final Net[] netBySeat;
    private final Net.Scratch[] scratchBySeat;
    /** Every encode here is consumed by the trunk-input build before the next one starts, so all of them are built on
     *  this one set of reusable arrays (Encoding.Buffers), never on arrays of their own. */
    private final Encoding.Buffers buffers = new Encoding.Buffers();

    Valuer(NetAgent agent, Net[] netBySeat, Net.Scratch[] scratchBySeat) {
        this.agent = agent;
        this.netBySeat = netBySeat;
        this.scratchBySeat = scratchBySeat;
    }

    /** The opponent's hidden cards as {@code ctl}'s seat estimates them (OppEstimate.unseenExpected with its pool). */
    java.util.Map<String, Double> oppUnseen(ExternalController ctl, Game g, Player opp) {
        return OppEstimate.unseenExpected(g, opp, agent.pool(ctl.seatIndex()));
    }

    /** Whether a judge (solver value net) is loaded: the solvers that need one are off without it. */
    boolean hasJudge() {
        return solverValueNet != null;
    }

    /** The judge, or null. */
    Net judge() {
        return solverValueNet;
    }

    /** The judge's own scratch (its memos never see the policy's rows), or null. */
    Net.Scratch judgeScratch() {
        return solverValueScratch;
    }

    /** Warmup-barrier reset of the valuation timers (NetAgent.resetProf). */
    static void resetProf() {
        SOLVER_ENCODE_NS.set(0);
        SOLVER_TRUNK_NS.set(0);
        SOLVER_ZONEENC_NS.set(0);
        SOLVER_TRUNKIN_NS.set(0);
        SOLVER_L0_NS.set(0);
    }

    /**
     * The probes' own scratches (NetAgent's aim, lethal and respond probes value resolved copies on them, so neither the
     * decision's nor the judge's library reuse sees a probed board): made at the first probe, for that probe's seat's
     * net, and kept for the agent's life.
     */
    private Net.Scratch probePolicy;
    private Net.Scratch probeSolver;

    void openProbe(int seat) {
        final Net pn = netBySeat[Math.min(seat, netBySeat.length - 1)];
        if (probePolicy == null) {
            probePolicy = new Net.Scratch(pn, true);
            probeSolver = solverValueNet == null ? null : new Net.Scratch(solverValueNet, true);
        }
    }

    /** A probed copy's value from the copy's seat {@code s} by {@code seat}'s policy net's value head, on the probes'
     *  own scratch ({@link #openProbe} first). */
    float probeCopyPolicyValue(Game copy, int s, int seat) {
        final Float term = probeTerminal(copy, s);
        if (term != null) {
            return term;
        }
        final Net pn = netBySeat[Math.min(seat, netBySeat.length - 1)];
        agent.encodeState(copy, s, "spell", pn, probePolicy, true, null, buffers);
        return pn.value(probePolicy);
    }

    /**
     * The one terminal rule ({@link #terminal}) on a probed copy, as {@link #valueOfGame} applies it: a copy whose cast won
     * or lost the game is scored +-1 (0 both out), never by a net that was never trained on a finished game. Valued as a
     * board, a cast that wins (Bloodhunter Bat's drain at their last life) can read worse than passing and be vetoed.
     */
    private static Float probeTerminal(Game copy, int s) {
        final Float term = terminal(copy.getRegisteredPlayers(), s, Player::getLife, java.util.Set.of());
        if (term != null) {
            TERMINAL_OVERLAYS.incrementAndGet();
        }
        return term;
    }

    /** Whether the probes have a judge scratch (a judge was loaded when they first ran). */
    boolean probeHasJudge() {
        return probeSolver != null;
    }

    /** A probed copy's value from the copy's seat {@code s} by the judge, on the probes' own judge scratch. */
    float probeCopyJudgeValue(Game copy, int s) {
        final Float term = probeTerminal(copy, s);
        if (term != null) {
            return term;
        }
        agent.encodeState(copy, s, "spell", solverValueNet, probeSolver, true, null, buffers);
        return solverValueNet.value(probeSolver);
    }

    /**
     * {@link StateProbe}: {@code seat}'s value of {@code g} as a {@code type} decision, by the policy net's value head and
     * by the solver's value net (NaN without one) -- the same encode path the decisions and the solver use. Runs at the
     * top of a decision, before that decision encodes.
     */
    float[] probeValues(Game g, int seat, String type) {
        final int k = Math.min(seat, netBySeat.length - 1);
        agent.encodeState(g, seat, type, netBySeat[k], scratchBySeat[k], true, null, buffers);
        final float v = netBySeat[k].value(scratchBySeat[k]);
        float sv = Float.NaN;
        if (solverValueNet != null) {
            agent.encodeState(g, seat, type, solverValueNet, solverValueScratch, true, null, buffers);
            sv = solverValueNet.value(solverValueScratch);
        }
        return new float[]{v, sv};
    }

    /** How many hypothetical boards were scored as finished games rather than passed to the net. */
    static final java.util.concurrent.atomic.AtomicLong TERMINAL_OVERLAYS =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** ONE TERMINAL RULE: +1 / -1 / 0 when a board has already ended the game for {@code seat}, else null. *** Every
     * board the search values -- a hypothetical overlay, a game copy -- is scored by this one rule. A player is out when
     * the game has already said so (Player.hasLost: on a copy that is poison, decking, an alternate win too), or at life
     * {@code life} <= 0 unless "can't lose the game" holds for them on that board (CombatSolver.cantLose, {@code gone}
     * the permanents the board removes). Both out is a draw, a real outcome of a symmetric sweeper, never a win.
     *
     * <p>{@code ps} is the list {@code seat} indexes.
     */
    static Float terminal(List<Player> ps, int seat, java.util.function.ToIntFunction<Player> life,
                          java.util.Set<Integer> gone) {
        boolean meDead = false;
        boolean oppDead = false;
        for (int i = 0; i < ps.size(); i++) {
            final Player p = ps.get(i);
            final boolean out = p.hasLost() || (life.applyAsInt(p) <= 0 && !CombatSolver.cantLose(p, gone));
            if (!out) {
                continue;
            }
            if (i == seat) {
                meDead = true;
            } else {
                oppDead = true;
            }
        }
        if (meDead && oppDead) {
            return 0.0f;
        }
        if (oppDead) {
            return 1.0f;
        }
        return meDead ? -1.0f : null;
    }

    /** {@link #terminal} on a hypothetical overlay board: its life totals, its removed permanents. */
    private static Float terminalValue(Game g, int seat, CombatOverlay o) {
        // The overlay EXPLICITLY, not CombatOverlay.life(): that reads the thread-local overlay currently installed, and
        // nothing is installed out here. seatIndex() is the index into getPlayers(), so this is the same numbering.
        return terminal(g.getPlayers(), seat, p -> {
            final Integer ov = o.life.get(p);
            return ov == null ? p.getLife() : ov;
        }, o.gone);
    }

    /** Measurement only (CombatSolver's death probe): value post-combat states with the seat's POLICY net's value head. */
    boolean probePolicyValue;

    /**
     * The value net's estimate, from {@code ctl}'s seat, of each hypothetical post-combat state.
     *
     * <p>Each overlay is installed only for its own encode, then removed. The state is encoded as
     * the next decision after combat would be -- a main-2 priority ("spell") decision -- which is a
     * state the value head was trained on.
     */
    float[] postCombatValues(ExternalController ctl, List<CombatOverlay> overlays) {
        checkSeat(ctl.seatIndex());
        return postCombatValues(ctl, ctl.getGame(), overlays);
    }

    /**
     * The overlays' outcomes on {@code g}, the game the solver searched: on a lookahead copy (PreCombat, Ambush) that is
     * the copy, whose board can differ from the live one in more than the overlays say (a blocker killed before combat,
     * an animated land). Live, it is the live game.
     */
    float[] postCombatValues(ExternalController ctl, Game g, List<CombatOverlay> overlays) {
        checkSeat(ctl.seatIndex());
        final float[] v = postCombatValues0(ctl, g, overlays);
        TapEngine.apply(this, ctl, g, overlays, v);
        addMain2(ctl, g, overlays, v);
        return v;
    }

    /** The judge's values of {@code overlays} on {@code g} with no per-outcome credit added (TapEngine's boards). */
    float[] rawPostCombatValues(ExternalController ctl, Game g, List<CombatOverlay> overlays) {
        checkSeat(ctl.seatIndex());
        return postCombatValues0(ctl, g, overlays);
    }

    /** The one terminal rule on an overlay board ({@link #terminal}), for callers outside this class. */
    static Float terminalOf(Game g, int seat, CombatOverlay o) {
        return terminalValue(g, seat, o);
    }

    /** The second main phase's {T} activations' worth on {@code g} as it stands after combat (a rolled copy), or 0. */
    float tapEngineBonus(ExternalController ctl, Game g) {
        checkSeat(ctl.seatIndex());
        return TapEngine.bonus(this, ctl, g);
    }

    /**
     * *** WHAT OUR SECOND MAIN PHASE AND END STEP GAIN FROM THIS COMBAT, ADDED PER OUTCOME (Bloodthirst, Raid). *** On our
     * net seat's own turn, each outcome gains, as the difference it makes (never the whole creature, which lands in main 2
     * either way):
     * <ul>
     *   <li>the main-2 casts: while we hold creatures whose entering pays off for this combat -- bloodthirst once an
     *       opponent was dealt damage, raid once we attacked -- that the outcome's sources can cast (Bloodthirst.castSet:
     *       all of them if they pay for all, else the largest), V(cast with their counters and the first raid creature's
     *       enters effect) - V(cast with neither); an effect with several boards (a target, a discard) is our best, or
     *       the worst for us where the opponent chooses (TapEngine.Boards); a "you may" one is never below declining;</li>
     *   <li>the end step: once we attacked, each raid end-step trigger of a permanent of ours on the outcome's board,
     *       V(its effect) - V(the outcome), the same way.</li>
     * </ul>
     * A terminal outcome keeps its +-1. The boards are valued without this step (postCombatValues0), so it never recurses.
     */
    private void addMain2(ExternalController ctl, Game g, List<CombatOverlay> overlays, float[] v) {
        checkSeat(ctl.seatIndex());
        final int seat = ctl.seatIndex();
        final Player me = seat >= 0 && seat < g.getPlayers().size() ? g.getPlayers().get(seat) : null;
        if (me == null || g.getPhaseHandler().getPlayerTurn() != me || !ctl.isNetSeat()) {
            return;                                      // our net seat's own turn only
        }
        final List<CombatOverlay> batch = new java.util.ArrayList<>();
        // per credit: {outcome, board it is measured against, first board, end, opponent's choice, end step, bloodthirst}
        final List<int[]> credits = new java.util.ArrayList<>();
        for (int i = 0; i < overlays.size(); i++) {
            final CombatOverlay o = overlays.get(i);
            final List<forge.game.card.Card> hand = Bloodthirst.handOf(me, o);
            final List<forge.game.card.Card> bt = Bloodthirst.creatures(hand);
            final boolean raided = Raid.attacked(me, o);
            final List<forge.game.card.Card> rc = raided ? Raid.creatures(hand) : List.of();
            final boolean endSteps = raided && anyEndStep(me, o);
            if ((bt.isEmpty() && rc.isEmpty() && !endSteps) || terminalValue(g, seat, o) != null) {
                continue;
            }
            final boolean btOn = !bt.isEmpty() && Bloodthirst.on(me, o);
            if (!bt.isEmpty() && !btOn) {
                Bloodthirst.NO_DAMAGE.incrementAndGet();
            }
            final List<forge.game.card.Card> cands = new java.util.ArrayList<>(btOn ? bt : List.of());
            for (forge.game.card.Card c : rc) {
                if (!cands.contains(c)) {
                    cands.add(c);
                }
            }
            if (!cands.isEmpty()) {
                final List<forge.game.card.Card> cast = Bloodthirst.castSet(me, cands, Bloodthirst.tappedIn(o));
                if (cast.isEmpty()) {
                    if (btOn) {
                        Bloodthirst.UNPAYABLE.incrementAndGet();
                    }
                } else {
                    final java.util.Map<Integer, Integer> n = new java.util.HashMap<>();
                    boolean btIn = false;
                    for (forge.game.card.Card c : cast) {
                        if (btOn && bt.contains(c)) {
                            n.merge(c.getId(), Bloodthirst.magnitude(c), Integer::sum);
                            btIn = true;
                        }
                        if (rc.contains(c)) {
                            n.merge(c.getId(), Raid.raidCounters(c), Integer::sum);
                        }
                    }
                    final int without = batch.size();
                    batch.add(Bloodthirst.withCast(o, me, cast, java.util.Map.of()));
                    final CombatOverlay with = Bloodthirst.withCast(o, me, cast, n);
                    TapEngine.Boards eff = null;
                    boolean optional = false;
                    for (forge.game.card.Card c : cast) {
                        final forge.game.trigger.Trigger t = rc.contains(c) ? Raid.etbTrigger(c) : null;
                        final forge.game.spellability.SpellAbility sa = t == null ? null : Raid.abilityOf(t, me);
                        if (sa != null) {
                            eff = TapEngine.chain(this, ctl, g, me, with, with, c, sa);
                            optional = Raid.optional(t);
                            break;                       // one enters effect: the largest raid creature's
                        }
                    }
                    final int from = batch.size();
                    if (eff == null || eff.boards().isEmpty() || optional) {
                        batch.add(with);                 // the counters alone, or declining a "you may"
                    }
                    if (eff != null) {
                        batch.addAll(eff.boards());
                    }
                    credits.add(new int[]{i, without, from, batch.size(), eff != null && eff.theirs() && !optional ? 1 : 0,
                            0, btIn ? 1 : 0});
                }
            }
            if (endSteps) {
                int self = -1;
                for (forge.game.card.Card p : me.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                    if (o.gone.contains(p.getId()) || o.bounced.contains(p.getId()) || o.exiledFromPlay.contains(p.getId())
                            || !Raid.hasEndStep(p)) {
                        continue;
                    }
                    for (forge.game.trigger.Trigger t : Raid.endStep(p)) {
                        final forge.game.spellability.SpellAbility sa = Raid.abilityOf(t, me);
                        final TapEngine.Boards eff = sa == null ? null : TapEngine.chain(this, ctl, g, me, o, o, p, sa);
                        if (eff == null || eff.boards().isEmpty()) {
                            continue;
                        }
                        if (self < 0) {
                            self = batch.size();
                            batch.add(o);
                        }
                        final int from = batch.size();
                        if (Raid.optional(t)) {
                            batch.add(o);
                        }
                        batch.addAll(eff.boards());
                        credits.add(new int[]{i, self, from, batch.size(), eff.theirs() && !Raid.optional(t) ? 1 : 0, 1, 0});
                    }
                }
            }
        }
        if (batch.isEmpty()) {
            return;
        }
        final float[] pv = postCombatValues0(ctl, g, batch);
        for (int[] c : credits) {
            float best = pv[c[2]];
            for (int k = c[2] + 1; k < c[3]; k++) {
                best = c[4] == 1 ? Math.min(best, pv[k]) : Math.max(best, pv[k]);
            }
            v[c[0]] += best - pv[c[1]];
            if (c[6] == 1) {
                Bloodthirst.CREDITED.incrementAndGet();
            }
            (c[5] == 1 ? Raid.CREDITED_END : Raid.CREDITED_CAST).incrementAndGet();
        }
    }

    /** Whether a permanent of ours on {@code o}'s board has a raid end-step trigger. */
    private static boolean anyEndStep(Player me, CombatOverlay o) {
        for (forge.game.card.Card p : me.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            if (!o.gone.contains(p.getId()) && Raid.hasEndStep(p)) {
                return true;
            }
        }
        return false;
    }

    /** What our second main phase and end step gain on {@code g} as it stands after combat (a rolled copy), 0 when nothing
     *  applies (addMain2). */
    float main2Bonus(ExternalController ctl, Game g) {
        checkSeat(ctl.seatIndex());
        final float[] v = new float[1];
        addMain2(ctl, g, List.of(new CombatOverlay()), v);
        return v[0];
    }

    /**
     * The solver value net's values of {@code overlays} from {@code seat}'s side, encoded with only what the reading seat
     * knows of {@code seat}'s hidden cards ({@code view}, ZoneEncode.TheirView: its hand from the outcome's
     * CombatOverlay.withHiddenHand, its library from the reader's estimate). Terminal boards are +-1 from that side.
     *
     * <p>*** WHY FROM THEIR SIDE. *** A hand is visible only to its owner: from our seat the value net reads their hand as
     * a count, so a spent Doom Blade and a spent Mind Rot are the same card to it. From theirs the trick a reading type
     * holds is a card it sees, so keeping it and spending it are priced as that card.
     *
     * <p>The same batched path as the solver's own valuations ({@link #batchValues}): under one view the library grid is
     * the same for every overlay (the holder's library is the view's estimate, the reader's side counts only the
     * reader's visible cards, which no combat overlay moves into or out of a library), as it is without one.
     */
    float[] valuesFromSeat(Game g, int seat, List<CombatOverlay> overlays, ZoneEncode.TheirView view) {
        final long t0 = System.nanoTime();
        try {
            return batchValues(g, seat, overlays, view);
        } finally {
            SEAT_NS.addAndGet(System.nanoTime() - t0);
            SEAT_STATES.addAndGet(overlays.size());
        }
    }

    /** Diagnostic: time and states valued from a holder's seat (CombatSolver.readReport). */
    static final java.util.concurrent.atomic.AtomicLong SEAT_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SEAT_STATES = new java.util.concurrent.atomic.AtomicLong();

    private float[] postCombatValues0(ExternalController ctl, Game g, List<CombatOverlay> overlays) {
        checkSeat(ctl.seatIndex());
        return batchValues(g, ctl.seatIndex(), overlays, null);
    }

    /**
     * *** THE ONE BATCHED VALUATION OF HYPOTHETICAL BOARDS. *** {@code overlays} on {@code g} from {@code seat}, by the
     * solver value net (the seat's net without one): each overlay encoded to its trunk input, the library grid computed
     * once and reused, layer 0 folded per card right after each encode, then one trunk pass over the batch, then the
     * terminal rule. {@code view} non-null: encoded with only what the reading seat knows of {@code seat}'s hidden
     * cards (ZoneEncode.TheirView), set for every encode here, the parity check's included.
     */
    private float[] batchValues(Game g, int seat, List<CombatOverlay> overlays, ZoneEncode.TheirView view) {
        if (view != null) {
            ZoneEncode.THEIR_VIEW.set(view);
        }
        try {
            return batchValues0(g, seat, overlays);
        } finally {
            if (view != null) {
                ZoneEncode.THEIR_VIEW.remove();
            }
        }
    }

    /**
     * *** THE LIBRARY GRID IS KEYED ON WHAT IT READS. *** A combat overlay never moves a card into or out of a library,
     * but it can spend the opponent's cards (a trick cast, a cost paid), and the opponent's estimated library counts a
     * spent card as revealed. So the grid is a function of the game, the seat, the view and the names of the opponent's
     * cards the overlay spent, and is shared by every board with the same four. Keying on less hands a board the grid of
     * another board in its batch, whose spent tricks it never cast. Inside a search ({@link #holding}) the grids are held
     * until the outermost search returns; outside one, for the batch. Never across decisions: between them the live
     * game's libraries, hands and revealed cards change.
     */
    private record HeldKey(Game g, int seat, ZoneEncode.TheirView view, List<String> oppSpent) {
    }

    private final Map<HeldKey, ZoneEncode.LibGrid> heldLib = new java.util.HashMap<>();
    private int holdDepth;

    <T> T holding(java.util.function.Supplier<T> body) {
        holdDepth++;
        try {
            return body.get();
        } finally {
            if (--holdDepth == 0) {
                heldLib.clear();
            }
        }
    }

    private float[] batchValues0(Game g, int seat, List<CombatOverlay> overlays) {
        // A separate solver value net (cmd "solvervalue") replaces the seat's net for these
        // valuations -- same encoder layout, its own scratch so neither memo sees the other's rows.
        final boolean solver = solverValueNet != null && !probePolicyValue;
        final Net seatNet = solver ? solverValueNet : netBySeat[Math.min(seat, netBySeat.length - 1)];
        final Net.Scratch sc = solver ? solverValueScratch : scratchBySeat[Math.min(seat, scratchBySeat.length - 1)];
        final int n = overlays.size();
        final float[][] xs = new float[n][];
        // *** PER-CARD LAYER 0 FOR THE SOLVER. ***
        // valueBatch receives already-POOLED trunk inputs and so cannot see the cards, but the
        // decomposition exists right here: each candidate is encoded one at a time, and for the
        // instant after its encode the (card, attention weight) list for THAT candidate is sitting
        // in the scratch. Folding layer 0 in now needs no snapshot of it.
        final boolean gpu = seatNet.onGpu();
        final List<GpuNetJ.Packed> raws = gpu ? new java.util.ArrayList<>(n) : null;
        final float[] pre0 = !gpu ? new float[n * seatNet.hidden] : null;
        final Map<HeldKey, ZoneEncode.LibGrid> grids = holdDepth > 0 ? heldLib : new java.util.HashMap<>();
        final ZoneEncode.TheirView view = ZoneEncode.THEIR_VIEW.get();
        final Player opp = seat >= 0 && 1 - seat < g.getPlayers().size() ? g.getPlayers().get(1 - seat) : null;
        final long t0 = System.nanoTime();
        long azL0 = 0;
        final boolean[] inWindow = IN_SOLVER_ENCODE.get();
        inWindow[0] = true;
        try {
        for (int i = 0; i < n; i++) {
            final CombatOverlay o = overlays.get(i);
            final HeldKey key = new HeldKey(g, seat, view, opp == null ? List.of() : o.spentNames(opp));
            final ZoneEncode.LibGrid lc = grids.get(key);
            final Encoding e = o.apply(() -> agent.encodeState(g, seat, "spell", seatNet, sc, false, lc, buffers));
            if (lc == null) {
                grids.put(key, e.lib);
            }
            if (gpu) {
                raws.add(sc.raw);
                continue;
            }
            xs[i] = sc.trunkX.clone();
            if (pre0 != null) {
                final long azT = System.nanoTime();
                seatNet.layer0PerCard(sc, pre0, i * seatNet.hidden);
                azL0 += System.nanoTime() - azT;
            }
        }
        } finally {
            inWindow[0] = false;
        }
        final long t1 = System.nanoTime();
        SOLVER_L0_NS.addAndGet(azL0);
        solverValueCalls += n;
        final float[] v = gpu ? seatNet.valueBatchGpu(raws, sc) : seatNet.valueBatch(xs, n, sc, pre0);
        // *** A FINISHED GAME IS NOT THE VALUE HEAD'S TO JUDGE. ***
        // The head is regressed on COMPLETED games, so no training state ever has a player at 0
        // life: asked about one it extrapolates, and extrapolates badly -- on the X solver it rated a
        // board where the opponent was dead worse than a coin flip, so the solver declined lethal
        // every time. The same overlays occur HERE, on every lethal attack the combat solver
        // evaluates, which is the path that runs in every game we play.
        // Terminal states are arithmetic. +1 / -1 also dominates any live board by construction,
        // since the head ends in tanh and cannot reach them.
        applyTerminal(g, seat, overlays, v);
        SOLVER_ENCODE_NS.addAndGet(t1 - t0);
        SOLVER_TRUNK_NS.addAndGet(System.nanoTime() - t1);
        if (SOLVER_CHECK) {
            // Parity: the batched delta path against a plain forward pass on each state.
            for (int i = 0; i < n; i++) {
                final CombatOverlay o = overlays.get(i);
                // *** SKIP TERMINAL BOARDS: applyTerminal already replaced them with +-1 above, so the
                // net never valued them and there is nothing to compare. Comparing anyway reports every
                // lethal overlay as a divergence of up to 2 (the +-1 terminal against the net's value),
                // which is the harness failing, not the net. Counted, so a skipped state is never an
                // invisible one.
                if (terminalValue(g, seat, o) != null) {
                    CHECK_TERMINAL_SKIPPED.incrementAndGet();
                    continue;
                }
                final float ref = o.apply(() -> {
                    agent.encodeState(g, seat, "spell", seatNet, sc, true, null, buffers);
                    return seatNet.value(sc);
                });
                final double d = Math.abs(ref - v[i]);
                CHECK_N.incrementAndGet();
                CHECK_MAX_E9.accumulateAndGet((long) (d * 1e9), Math::max);
            }
        }
        return v;
    }

    /**
     * The solver value net's estimate, from {@code seat}, of each hypothetical HAND state (mulligan
     * and discard solvers). Unlike {@link #postCombatValues} the library view is recomputed per
     * overlay: a different hand is a different library. {@code type} is the decision type encoded.
     * Returns null when no solver value net is loaded -- these solvers need one.
     */
    float[] handValues(Game g, int seat, List<CombatOverlay> overlays, String type) {
        if (solverValueNet == null) {
            return null;
        }
        return handValuesWith(g, seat, overlays, type, solverValueNet, solverValueScratch);
    }


    /**
     * The solver head's value of an ARBITRARY game from {@code me}'s view -- including a CLONE.
     *
     * <p>For 1-ply expansion ({@link XExpand}), where the hypothetical is a real resolved game
     * rather than an overlay on the live one. Same encoder, same head and same seat convention as
     * {@link #postCombatValues}; the terminal short-circuit applies here too, because a copy that
     * just resolved a lethal spell is exactly the state the head was never trained on.
     */
    Float valueOfGame(ExternalController ctl, Game copy, Player me) {
        checkSeat(ctl.seatIndex());
        if (copy == null) {
            return null;
        }
        final int found = copy.getRegisteredPlayers().indexOf(me);
        final int s = found < 0 ? ctl.seatIndex() : found;
        final Net vn = solverValueNet != null ? solverValueNet
                : netBySeat[Math.min(s, netBySeat.length - 1)];
        final Net.Scratch sc = solverValueNet != null ? solverValueScratch
                : scratchBySeat[Math.min(s, scratchBySeat.length - 1)];
        final Float term = terminal(copy.getRegisteredPlayers(), s, Player::getLife, java.util.Set.of());
        if (term != null) {
            TERMINAL_OVERLAYS.incrementAndGet();
            return term;
        }
        agent.encodeState(copy, s, "spell", vn, sc, true, null, buffers);
        return vn.value(sc);
    }

    /** A game encoded to its trunk input (and per-card layer 0) by {@link #encodeGameForValue}, valued in a batch later. */
    static final class EncodedState {
        final Net net;
        final Net.Scratch scratch;
        final float[] x;
        final float[] pre;
        /** -Daz.gpu: the board itself, valued on the GPU instead of from {@link #x}. */
        final GpuNetJ.Packed raw;
        /** Added to this state's value (the bloodthirst counters' worth on a rolled copy: Bloodthirst); 0 otherwise. */
        float bonus;

        EncodedState(Net net, Net.Scratch scratch, float[] x, float[] pre, GpuNetJ.Packed raw) {
            this.net = net;
            this.scratch = scratch;
            this.x = x;
            this.pre = pre;
            this.raw = raw;
        }
    }

    /**
     * {@link #valueOfGame} split in two, so many copies share one trunk pass: the same net, seat and terminal rule,
     * but the state stops at the trunk input here and {@link #valuesOfEncoded} runs the trunk over a batch. Returns a
     * Float for a finished game (arithmetic, no net), null for no copy, and an {@link EncodedState} otherwise. The
     * per-card layer 0 is folded in NOW, because the card list it needs lives in the scratch only until the next encode.
     */
    Object encodeGameForValue(ExternalController ctl, Game copy, Player me) {
        checkSeat(ctl.seatIndex());
        if (copy == null) {
            return null;
        }
        final int found = copy.getRegisteredPlayers().indexOf(me);
        final int s = found < 0 ? ctl.seatIndex() : found;
        final Net vn = solverValueNet != null ? solverValueNet
                : netBySeat[Math.min(s, netBySeat.length - 1)];
        final Net.Scratch sc = solverValueNet != null ? solverValueScratch
                : scratchBySeat[Math.min(s, scratchBySeat.length - 1)];
        final Float term = terminal(copy.getRegisteredPlayers(), s, Player::getLife, java.util.Set.of());
        if (term != null) {
            TERMINAL_OVERLAYS.incrementAndGet();
            return term;
        }
        agent.encodeState(copy, s, "spell", vn, sc, false, null, buffers);
        if (vn.onGpu()) {
            return new EncodedState(vn, sc, null, null, sc.raw);
        }
        final float[] pre = new float[vn.hidden];
        vn.layer0PerCard(sc, pre, 0);
        return new EncodedState(vn, sc, sc.trunkX.clone(), pre, null);
    }

    /** One trunk pass per net over states from {@link #encodeGameForValue}; values in input order. */
    float[] valuesOfEncoded(List<EncodedState> es) {
        final float[] out = new float[es.size()];
        final java.util.Map<Net, List<Integer>> byNet = new java.util.IdentityHashMap<>();
        for (int i = 0; i < es.size(); i++) {
            byNet.computeIfAbsent(es.get(i).net, k -> new java.util.ArrayList<>()).add(i);
        }
        for (Map.Entry<Net, List<Integer>> e : byNet.entrySet()) {
            final Net vn = e.getKey();
            final List<Integer> idx = e.getValue();
            final int n = idx.size();
            if (vn.onGpu()) {
                final List<GpuNetJ.Packed> raws = new java.util.ArrayList<>(n);
                for (int j = 0; j < n; j++) {
                    raws.add(es.get(idx.get(j)).raw);
                }
                solverValueCalls += n;
                final float[] v = vn.valueBatchGpu(raws, es.get(idx.get(0)).scratch);
                for (int j = 0; j < n; j++) {
                    out[idx.get(j)] = v[j] + es.get(idx.get(j)).bonus;
                }
                continue;
            }
            final float[][] xs = new float[n][];
            boolean allPre = true;
            for (int j = 0; j < n; j++) {
                xs[j] = es.get(idx.get(j)).x;
                allPre &= es.get(idx.get(j)).pre != null;
            }
            float[] pre0 = null;
            if (allPre) {
                pre0 = new float[n * vn.hidden];
                for (int j = 0; j < n; j++) {
                    System.arraycopy(es.get(idx.get(j)).pre, 0, pre0, j * vn.hidden, vn.hidden);
                }
            }
            solverValueCalls += n;
            final float[] v = vn.valueBatch(xs, n, es.get(idx.get(0)).scratch, pre0);
            for (int j = 0; j < n; j++) {
                out[idx.get(j)] = v[j] + es.get(idx.get(j)).bonus;
            }
        }
        return out;
    }

    /**
     * The terminal short-circuit applied to any batch of hypothetical states, by overlay index.
     *
     * <p>Shared by the post-combat and hand solvers so the guarantee is uniform: NO solver hands a
     * finished game to the value head. The hand solvers substitute a hand rather than dealing damage
     * so they are not expected to produce terminal boards, and the counter will show that -- but
     * "not expected to" is how the post-combat path went unguarded for the solver's whole life.
     */
    private static void applyTerminal(Game g, int seat, List<CombatOverlay> overlays, float[] v) {
        for (int i = 0; i < v.length; i++) {
            final Float term = terminalValue(g, seat, overlays.get(i));
            if (term != null) {
                TERMINAL_OVERLAYS.incrementAndGet();
                v[i] = term;
            }
        }
    }

    private float[] handValuesWith(Game g, int seat, List<CombatOverlay> overlays, String type,
                                   Net vn, Net.Scratch sc) {
        final int n = overlays.size();
        final float[][] xs = new float[n][];
        final boolean gpu = vn.onGpu();
        final List<GpuNetJ.Packed> raws = gpu ? new java.util.ArrayList<>(n) : null;
        final float[] pre0 = !gpu ? new float[n * vn.hidden] : null;   // see postCombatValues
        for (int i = 0; i < n; i++) {
            final CombatOverlay o = overlays.get(i);
            o.apply(() -> agent.encodeState(g, seat, type, vn, sc, false, null, buffers));
            if (gpu) {
                raws.add(sc.raw);
                continue;
            }
            xs[i] = sc.trunkX.clone();
            if (pre0 != null) {
                vn.layer0PerCard(sc, pre0, i * vn.hidden);
            }
        }
        solverValueCalls += n;
        final float[] v = gpu ? vn.valueBatchGpu(raws, sc) : vn.valueBatch(xs, n, sc, pre0);
        applyTerminal(g, seat, overlays, v);
        return v;
    }

    /** Solver valuation time: building trunk inputs (encoder + projections + pooling) vs the batched trunk. */
    static final java.util.concurrent.atomic.AtomicLong SOLVER_ENCODE_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SOLVER_TRUNK_NS = new java.util.concurrent.atomic.AtomicLong();
    /** Within the trunk-input build: the Java encoder alone. */
    static final java.util.concurrent.atomic.AtomicLong SOLVER_ZONEENC_NS = new java.util.concurrent.atomic.AtomicLong();
    /** True on this thread while postCombatValues encodes its overlays: the zone-encode and trunk-input timers count
     *  only inside that window, which SOLVER_ENCODE_NS times. Encodes outside it (tricks, probes, tail values) also
     *  skip the trunk, and counting them made the solver's "overlay apply+clone" remainder negative. */
    static final ThreadLocal<boolean[]> IN_SOLVER_ENCODE = ThreadLocal.withInitial(() -> new boolean[1]);
    /** *** THE OLD "projections+pooling" FIGURE WAS A REMAINDER, AND THE PER-CARD LAYER 0 CHANGED WHAT IT HOLDS. ***
     *  It was SOLVER_ENCODE_NS - SOLVER_ZONEENC_NS: everything in the encode window but the Java
     *  encoder. That window also runs trunk LAYER 0 (per card), and it always held the engine's
     *  overlay apply/revert. These split it: the trunk-input build (projections + edges + pool) and the
     *  per-card layer 0; what is left is overlay apply + trunkX clone. */
    static final java.util.concurrent.atomic.AtomicLong SOLVER_TRUNKIN_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SOLVER_L0_NS = new java.util.concurrent.atomic.AtomicLong();

    /** -Daz.solvercheck=1: verify every batched valuation against a plain forward pass. */
    static final boolean SOLVER_CHECK = AzFlags.on("solvercheck");
    static final java.util.concurrent.atomic.AtomicLong CHECK_N = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHECK_MAX_E9 = new java.util.concurrent.atomic.AtomicLong();

    static final java.util.concurrent.atomic.AtomicLong CHECK_TERMINAL_SKIPPED = new java.util.concurrent.atomic.AtomicLong();

    static String checkReadout() {
        return String.format("SOLVER VALUE PARITY: %,d batched valuations re-computed plainly, max |diff| %.2e"
                        + " (%,d terminal boards skipped: scored +-1 by applyTerminal, never valued by the net)",
                CHECK_N.get(), CHECK_MAX_E9.get() / 1e9, CHECK_TERMINAL_SKIPPED.get());
    }

    /** Hypothetical post-combat states the solver has valued (diagnostics). */
    long solverValueCalls;

    private Net solverValueNet;
    private Net.Scratch solverValueScratch;
    /** Ablation.OWNVALUE: each seat's judge with its own scratches, the deciding seat's in place (useSeat); else null. */
    private Net[] judgeBySeat;
    private Net.Scratch[] judgeScratchBySeat;
    private Net.Scratch[] probeBySeat;
    private int judgeSeat = -1;

    void setJudges(Net seat0, Net seat1) {
        judgeBySeat = new Net[]{seat0, seat1};
        judgeScratchBySeat = new Net.Scratch[]{new Net.Scratch(seat0, true), new Net.Scratch(seat1, true)};
        probeBySeat = new Net.Scratch[2];
        useSeat(0);
    }

    private int decisionDepth;

    /** One live decision of {@code seat}, its judge in place throughout; the one before is put back after. */
    <T> T deciding(int seat, java.util.function.Supplier<T> body) {
        if (judgeBySeat == null) {
            return body.get();
        }
        final int before = judgeSeat;
        place(seat);
        decisionDepth++;
        try {
            return body.get();
        } finally {
            decisionDepth--;
            place(before);
        }
    }

    /** The seat about to search. *** IGNORED INSIDE A DECISION OR A SEARCH ***: a search looks up the other seat's agent
     *  to read its plans, and that lookup must not hand the search the other seat's judge. */
    void useSeat(int seat) {
        if (decisionDepth == 0 && holdDepth == 0) {
            place(seat);
        }
    }

    private void place(int seat) {
        if (judgeBySeat == null || seat == judgeSeat || seat < 0 || seat > 1) {
            return;
        }
        if (judgeSeat >= 0) {
            probeBySeat[judgeSeat] = probeSolver;
        }
        judgeSeat = seat;
        solverValueNet = judgeBySeat[seat];
        solverValueScratch = judgeScratchBySeat[seat];
        if (probePolicy != null && probeBySeat[seat] == null) {
            probeBySeat[seat] = new Net.Scratch(solverValueNet, true);
        }
        probeSolver = probeBySeat[seat];
    }

    /** Counts a valuation for a seat whose judge is not the one in place (Ablation.WRONG_JUDGE). */
    private void checkSeat(int seat) {
        if (judgeBySeat != null && seat != judgeSeat) {
            Ablation.wrongJudge(seat, judgeSeat);
        }
    }

    /** Rank the combat solver's post-combat states with this net's value head instead. */
    void setSolverValueNet(Net vn) {
        this.solverValueNet = vn;
        this.solverValueScratch = vn == null ? null : new Net.Scratch(vn, true);
    }
}
