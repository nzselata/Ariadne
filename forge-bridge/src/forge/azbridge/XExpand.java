package forge.azbridge;

import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * ONE-PLY EXPANSION: pick X by actually casting the spell on a copy of the game and valuing the
 * board it leaves.
 *
 * <p>*** WHY NOT AN OVERLAY. *** {@link CombatOverlay} can express damage, deaths and life on the
 * EXISTING board, which covers Earthquake but not Protean Hydra entering with X counters, nor Mind
 * Spring drawing X cards. Hand-modelling each effect is a second implementation of Forge's rules --
 * the mistake this repo has paid for before with two encoders. Letting Forge resolve the spell on a
 * throwaway copy costs a clone and gets every effect exactly right.
 *
 * <p>*** WHY X IS NOT MONOTONE, WHICH IS THE WHOLE POINT. *** Bigger X is a bigger effect but mana is
 * shared: Consume Spirit for 4 can cost you the creature you would have cast alongside it for 2. The
 * resulting board is what prices that trade, and the encoder already carries untapped sources, pips
 * available and floating mana, so "spent everything" and "kept two up" are different states to the
 * value head.
 *
 * <p>*** THE HAZARD, WHICH HAS BITTEN TWICE. *** A controller attached to a clone is still OUR
 * controller. {@code evaluate_candidates} was documented non-mutating and measurably changed who won
 * a game; Forge's own simulator, running on the game thread where the SIMULATING thread-local is
 * false, had every hypothetical line answered by the net AND RECORDED as real play. So:
 * <ul>
 *   <li>{@link ExternalController#setSimulating} is set for the whole expansion, in a finally;</li>
 *   <li>{@code ExternalController.CLONE_DECISIONS} counts any decision that reaches the net from a
 *       non-live controller and MUST stay 0;</li>
 *   <li>Forge's {@code GameStateEvaluator} is never called -- we score the copy with OUR encoder and
 *       value head -- so the combat-advancing path that deadlocked the sim AI never runs.</li>
 * </ul>
 *
 * <p>Modes, via {@code -Daz.xexpand}: {@code 0} off, {@code shadow} compute and log but play the cap (the
 * planner's largest payable X), {@code 1} use ours (DEFAULT). *** THIS DEFAULT MUST MATCH WHAT PRODUCTION RUNS. ***
 * phase4_loop passes -Daz.xexpand=1 (its --x-expand default) into the pilot JVM; if this default
 * differed, every JVM launched OUTSIDE the loop (the value-corpus collector, eval_vs_forge, profiling
 * drivers) would silently play a different X policy.
 */
final class XExpand {

    static final String MODE = Pilot.setting("xexpand");
    static final boolean ON = !"0".equals(MODE);
    static final boolean USE_OURS = "1".equals(MODE);
    /** Hard cap on clones per decision: X is small, and a clone is not free. */
    static final int MAX_X = 8;
    /** -Daz.xexpandtrace (diagnostic): print every X line priced, with its value. */
    static final boolean TRACE = AzFlags.on("xexpandtrace");

    // *** MEAN CLONE TIME IS NOT A COST, IT IS A MIXTURE. *** Clones per decision can fall far more
    // than total time does, which no constant per-clone cost can produce. Either the first
    // clones are far more expensive than the rest (JIT -- "a cold benchmark measures warmup") or
    // there is a fixed cost per DECISION that is not the clones at all. Those imply opposite fixes,
    // so measure the split: clone time separately from the rest of choose(), and early clones
    // separately from settled ones.
    static final AtomicLong CLONE_NANOS = new AtomicLong();
    static final AtomicLong WARM_CLONES = new AtomicLong();
    static final AtomicLong WARM_NANOS = new AtomicLong();
    /** Clones to discard as warmup before WARM_* starts counting. */
    static final int WARMUP = 20;

    static final AtomicLong EXPANSIONS = new AtomicLong();
    static final AtomicLong CLONES = new AtomicLong();
    static final AtomicLong FAILED = new AtomicLong();
    static final AtomicLong DIFFERED = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();

    private XExpand() {
    }

    /** A candidate line: pay X, (for a targeted spell) aim at this entity, and (for a choice that reads X) choose this card. */
    static final class Line {
        final int x;
        final GameEntity target;
        final Card choice;

        Line(int x, GameEntity target) {
            this(x, target, null);
        }

        Line(int x, GameEntity target, Card choice) {
            this.x = x;
            this.target = target;
            this.choice = choice;
        }
    }

    /** The card a copy's resolution must choose while a chained line is valued (its id on the copy); null otherwise. */
    static final ThreadLocal<Integer> FORCED_CHOICE = new ThreadLocal<>();
    static final AtomicLong CHAINED = new AtomicLong();
    /** Lines of one chained decision, at most: each is a clone. */
    static final int MAX_CHAINED = 12;
    private static final java.util.regex.Pattern READS_X = java.util.regex.Pattern.compile("(EQ|LE|LT|GE|GT|NE)X\\b");

    /**
     * The link of {@code sa}'s chain that CHOOSES A CARD BY A RESTRICTION THAT READS X ({@code ChooseCard} with
     * {@code Choices$ ...cmcEQX...}), or null. Such an ability's X and its choice are one decision: X decides which cards
     * can be chosen, so pricing X with the copy's own answer to the choice values a line we would not play.
     */
    static SpellAbility xChoiceLink(SpellAbility sa) {
        for (SpellAbility cur = sa; cur != null; cur = cur.getSubAbility()) {
            if (cur.getApi() == forge.game.ability.ApiType.ChooseCard && cur.hasParam("Choices")
                    && READS_X.matcher(cur.getParam("Choices")).find()) {
                return cur;
            }
            if (librarySearch(cur)) {
                return cur;
            }
        }
        return null;
    }

    /**
     * A search of its controller's library whose filter reads X (Chord of Calling: a creature card with mana value X or
     * less). Its candidates are known: our library's contents are our deck less every card we have seen -- only their
     * order is hidden, and a search does not read the order -- so each card it can fetch is a line of its own.
     */
    static boolean librarySearch(SpellAbility cur) {
        return cur.getApi() == forge.game.ability.ApiType.ChangeZone && cur.hasParam("ChangeType")
                && String.valueOf(cur.getParam("Origin")).contains("Library")
                && READS_X.matcher(cur.getParam("ChangeType")).find();
    }

    /**
     * The (X, card) lines of a chained ability: for each X up to {@code maxX}, the cards its choice allows at that X, on
     * the LIVE board. X is set on the root only while the restriction is read (Count$xPaid reads the root), and restored.
     * Null when the ability is not chained; empty when no X allows any card.
     */
    private static List<Line> chainedLines(SpellAbility sa, Player me, int maxX) {
        return chainedLines(sa, me, maxX, MAX_CHAINED);
    }

    /**
     * The X-choice OPTIONS of {@code sa} ({X, card id} each): every (X, card) line on the live board, X up to what the
     * non-mana cost can pay. Null when {@code sa} is not chained or its X is (also) paid in mana, which the X solver
     * keeps deciding: the spare mana that bounds a mana X is only known as the payment is asked. Empty when no X fetches
     * anything. Every line is an option: the policy is the one choosing among them, so none is dropped.
     */
    static List<int[]> choiceOptions(SpellAbility sa, Player me, int maxNonManaX, boolean manaX) {
        if (manaX || maxNonManaX < 1 || xChoiceLink(sa) == null) {
            return null;
        }
        final List<Line> lines = chainedLines(sa, me, maxNonManaX, Integer.MAX_VALUE);
        if (lines == null) {
            return null;
        }
        final List<int[]> out = new ArrayList<>(lines.size());
        for (Line ln : lines) {
            out.add(new int[]{ln.x, ln.choice.getId()});
        }
        return out;
    }

    private static List<Line> chainedLines(SpellAbility sa, Player me, int maxX, int limit) {
        final SpellAbility link = xChoiceLink(sa);
        if (link == null || sa.getHostCard() == null) {
            return null;
        }
        final Game g = sa.getHostCard().getGame();
        if (librarySearch(link)) {
            // one line per card the search can fetch, at the least X that fetches it: more X fetches the same card for
            // more mana. One per name: two copies of a card are the same line.
            final SpellAbility root = sa.getRootAbility();
            final Integer xBefore = root.getXManaCostPaid();
            final List<Line> out = new ArrayList<>();
            final java.util.Set<String> seen = new java.util.HashSet<>();
            try {
                root.setXManaCostPaid(maxX);
                for (Card c : forge.game.card.CardLists.getValidCards(me.getCardsIn(forge.game.zone.ZoneType.Library),
                        link.getParam("ChangeType"), me, sa.getHostCard(), link)) {
                    final int x = Math.max(1, c.getCMC());
                    if (x <= maxX && seen.add(c.getName()) && out.size() < limit) {
                        out.add(new Line(x, null, c));
                    }
                }
            } finally {
                root.setXManaCostPaid(xBefore);
            }
            return out;
        }
        final List<forge.game.zone.ZoneType> zones = link.hasParam("ChoiceZone")
                ? forge.game.zone.ZoneType.listValueOf(link.getParam("ChoiceZone"))
                : List.of(forge.game.zone.ZoneType.Battlefield);
        final forge.game.card.CardCollectionView pool = g.getCardsIn(zones);
        final SpellAbility root = sa.getRootAbility();
        final Integer xBefore = root.getXManaCostPaid();
        final List<Line> out = new ArrayList<>();
        try {
            for (int x = maxX; x >= 1 && out.size() < limit; x--) {
                root.setXManaCostPaid(x);
                for (Card c : forge.game.card.CardLists.getValidCards(pool, link.getParam("Choices"), me,
                        sa.getHostCard(), link)) {
                    if (out.size() < limit) {
                        out.add(new Line(x, null, c));
                    }
                }
            }
        } finally {
            root.setXManaCostPaid(xBefore);
        }
        return out;
    }

    /** An X decision: the X, and the card a chained ability's choice takes at that X (its id), or -1. */
    record Choice(int x, int cardId) {
        static Choice of(int x) {
            return new Choice(x, -1);
        }
    }

    /**
     * Our X for {@code sa} aimed at {@code target} (null: untargeted, or the option bundles none), or {@code cap}
     * unchanged on any doubt.
     *
     * <p>{@code cap} is the planner's largest payable X (XDecision.affordableX).
     *
     * <p>*** ITS OWN GENERATOR, SEEDED FROM THE STATE. *** It is asked while a decision is made, for an option that may
     * not be picked (the lethal check, the veto's probe), so drawing from the live generator would make the live game's
     * later draws depend on which options were asked about. The seed is a function of the game, the turn, the card and
     * the target, so a rollout's replay asks the same question with the same draws.
     */
    private static final java.util.concurrent.atomic.AtomicLong NO_LINE_PRINTED = new java.util.concurrent.atomic.AtomicLong();

    static Choice choose(ExternalController ctl, NetAgent agent, Player me, SpellAbility sa, int cap,
                         GameEntity target) {
        if (!ON || agent == null || cap <= 0) {
            return Choice.of(cap);
        }
        final long t0 = System.nanoTime();
        final CopyProbe.Saved saved = CopyProbe.save();
        try {
            CopyProbe.simulate();
            CopyProbe.seed(java.util.Objects.hash(agent.gameId(), sa.getHostCard().getGame().getPhaseHandler().getTurn(),
                    sa.getHostCard().getId(), target == null ? -1 : ExternalController.targetKey(target), cap));
            final List<Line> lines = linesFor(sa, me, Math.min(cap, MAX_X), target);
            if (lines.size() < 2) {
                return Choice.of(cap);
            }
            float best = Float.NEGATIVE_INFINITY;
            int bestX = -1;
            Line bestLine = null;
            int anyPayable = -1;
            for (Line ln : lines) {
                final Float v = valueOf(ctl, agent, me, sa, ln);
                if (TRACE) {
                    System.out.println("  [xexpand] " + sa.getHostCard().getName() + " X=" + ln.x + " at " + ln.target
                            + (ln.choice == null ? "" : " choosing " + ln.choice.getName() + "#" + ln.choice.getId())
                            + " (cap " + cap + "): " + (v == null ? "could not be played on the copy" : String.format("%+.4f", v)));
                }
                if (v == null) {
                    continue;       // the clone could not cast it: not a line we can play either
                }
                // *** A LINE THAT RESOLVED IS A LINE WE CAN PAY FOR. *** The cap is the planner's, and a copy can
                // still refuse its top X (a cost the residual arithmetic overstated); an unpayable X means the cast
                // returns false and is re-proposed, a priority loop. With every candidate failed, the smallest X that
                // DID resolve, not the cap.
                if (anyPayable < 0 || ln.x < anyPayable) {
                    anyPayable = ln.x;
                }
                if (v > best) {
                    best = v;
                    bestX = ln.x;
                    bestLine = ln;
                }
            }
            if (bestX < 0) {
                bestX = anyPayable >= 0 ? anyPayable : cap;
                if (anyPayable < 0) {
                    Failures.fail("XExpand.choose.noLineResolved", "no X line resolved on its copy: the cap");
                    if (NO_LINE_PRINTED.incrementAndGet() <= 30) {
                        System.out.println("  [x-noline] " + sa.getHostCard() + " cap " + cap + " target " + target
                                + " | " + lines.size() + " lines, none resolved | " + sa + LogTag.where(sa.getHostCard().getGame()));
                    }
                }
            }
            EXPANSIONS.incrementAndGet();
            if (bestX != cap) {
                DIFFERED.incrementAndGet();
            }
            if (!USE_OURS) {
                return Choice.of(cap);
            }
            if (bestLine != null && bestLine.choice != null && bestLine.x == bestX) {
                // the card its line resolved with is the card this X is paid for: supplied when the effect asks
                CHAINED.incrementAndGet();
                return new Choice(bestX, bestLine.choice.getId());
            }
            return Choice.of(bestX);
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("XExpand.choose", e);
            FAILED.incrementAndGet();
            return Choice.of(cap);
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /**
     * The lines to try. For a TARGETED spell the target must be forced, because X is announced
     * before targets are chosen -- so "X damage" is not a board until we say to whom, and leaving it
     * to the clone's Forge AI would price a line we are not going to play.
     */
    private static List<Line> linesFor(SpellAbility sa, Player me, int maxX, GameEntity target) {
        // *** AN X THAT DECIDES A CHOICE IS PRICED TOGETHER WITH THE CHOICE. *** (Ashiok's -X: a creature card with mana
        // value X exiled with it onto the battlefield.) One line per (X, allowed card), each resolved with that card.
        final List<Line> chained = chainedLines(sa, me, maxX);
        if (chained != null && !chained.isEmpty()) {
            return chained;
        }
        final List<Line> out = new ArrayList<>();
        // the option's target, when it bundles one: an X priced against another target would be paid on this one
        final List<GameEntity> targets = target != null ? List.of(target) : targetsFor(sa, me);
        // *** THE CROSS PRODUCT IS FAR TOO BIG AND ALMOST ALL OF IT IS DOMINATED. ***
        // Enumerating every X against every target costs dozens of clones per cast.
        // For a TARGETED damage spell only two X values per target can be best: exactly lethal on
        // it -- kill it with nothing wasted -- and the maximum. Anything between overpays on the
        // same target for the same result; anything below the lethal number leaves it alive, which
        // a smaller X would have done more cheaply. X=0 is never a candidate: it is the bug.
        if (!targets.isEmpty()) {
            for (GameEntity t : targets) {
                final int lethal = lethalFor(t);
                if (lethal >= 1 && lethal <= maxX) {
                    out.add(new Line(lethal, t));
                }
                out.add(new Line(maxX, t));
            }
            return out;
        }
        // UNTARGETED (Mind Spring, Protean Hydra, Earthquake): no target axis. The max, plus a
        // couple of smaller values to price holding mana back -- which is the whole reason X is not
        // monotone: Consume Spirit for 4 can cost the creature you would have cast for 2.
        for (int x : new int[] {maxX, maxX - 2, Math.max(1, maxX / 2)}) {
            if (x >= 1 && x <= maxX && out.stream().noneMatch(l -> l.x == x)) {
                out.add(new Line(x, null));
            }
        }
        return out;
    }

    /** Damage that would finish this entity: a creature's remaining toughness, a player's life. */
    private static int lethalFor(GameEntity t) {
        try {
            if (t instanceof Player) {
                return ((Player) t).getLife();
            }
            final Card c = (Card) t;
            return c.getNetToughness() - c.getDamage();
        } catch (RuntimeException e) {
            Failures.fail("XExpand.lethalFor", e);
            return -1;
        }
    }

    /** Legal targets on the LIVE board, or empty for a spell that takes none (Earthquake, Mind Spring). */
    private static List<GameEntity> targetsFor(SpellAbility sa, Player me) {
        final List<GameEntity> out = new ArrayList<>();
        if (sa == null || !sa.usesTargeting() || sa.getHostCard() == null) {
            return out;
        }
        // *** TARGETS ARE THE COST MULTIPLIER. *** Every legal target times every X value is
        // dozens of clones per cast. A damage spell is aimed at the OPPONENT: their face, or one of
        // their creatures. Pointing it at our own board is legal and essentially never right, and
        // paying a clone to confirm that is not a good trade. BIGGEST creatures first, since
        // a damage spell that cannot kill the best threat is usually aimed at the face anyway.
        final Game g = sa.getHostCard().getGame();
        for (Player p : g.getPlayers()) {
            if (p != me && sa.canTarget(p)) {
                out.add(p);
            }
        }
        final List<Card> theirs = new ArrayList<>();
        for (Card c : g.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            if (c.getController() != me && c.isCreature() && sa.canTarget(c)) {
                theirs.add(c);
            }
        }
        theirs.sort((a, b) -> Integer.compare(b.getNetToughness(), a.getNetToughness()));
        for (int i = 0; i < Math.min(MAX_TARGETS, theirs.size()); i++) {
            out.add(theirs.get(i));
        }
        return out;
    }

    /** Opponent creatures considered per cast, biggest first. Each one costs clones. */
    static final int MAX_TARGETS = 3;

    /** Clone, cast the line, and value the board it leaves with OUR head. Null if it cannot be run. */
    private static Float valueOf(ExternalController ctl, NetAgent agent, Player me,
                                 SpellAbility sa, Line ln) {
        final long tc0 = System.nanoTime();
        try {
            return valueOfLine(ctl, agent, me, sa, ln);
        } finally {
            FORCED_CHOICE.remove();
            final long dt = System.nanoTime() - tc0;
            CLONE_NANOS.addAndGet(dt);
            if (CLONES.get() > WARMUP) {
                WARM_CLONES.incrementAndGet();
                WARM_NANOS.addAndGet(dt);
            }
        }
    }

    /**
     * Copy, put the ability on the stack with these choices, resolve JUST it, and value what is left.
     *
     * <p>*** THIS IS SIX STEPS OF {@code GameSimulator.simulateSpellAbility}, DELIBERATELY NOT THE
     * SEVENTH. *** That method ends by calling {@code GameStateEvaluator.getScoreForGameState},
     * which runs {@code simulateUpcomingCombatThisTurn} -- it advances combat and consults every
     * controller in the game. We computed that score and threw it away, paying ~0.9 s a clone for a
     * number we never read, and valuing a state that had been played forward by Forge's AI rather
     * than the board the spell actually leaves. The question is only "what does the game look like
     * if this resolves with these choices", so: no opponent decisions, no turn advanced, no
     * heuristic score.
     */
    private static Float valueOfLine(ExternalController ctl, NetAgent agent, Player me,
                                     SpellAbility sa, Line ln) {
        try {
            final Game live = sa.getHostCard().getGame();
            final CopyProbe.Copy probe = CopyProbe.copy(live, me);
            final GameCopier copier = probe.copier;
            final Game copy = probe.game;
            CLONES.incrementAndGet();
            final Player copyMe = probe.me;
            final SpellAbility copySa = findSa(copier, sa);
            if (copy == null || copyMe == null || copySa == null) {
                return null;
            }
            CopyProbe.hide(ctl, agent, live, me, probe);
            copySa.setActivatingPlayer(copyMe);
            copySa.setXManaCostPaid(ln.x);
            if (ln.choice != null) {
                final Object cc = copier.find(ln.choice);
                if (!(cc instanceof Card)) {
                    return null;        // the card did not survive the copy: not a line we can price
                }
                FORCED_CHOICE.set(((Card) cc).getId());
            }
            if (ln.target != null) {
                final Object t = copier.find(ln.target);
                if (!(t instanceof GameEntity)) {
                    return null;        // the target did not survive the copy: not a line we can price
                }
                ExternalController.resetAllTargets(copySa);
                copySa.getTargets().add((GameEntity) t);
            }
            copy.copyLastState();
            // Pays the cost (so the mana it consumes is REAL on the copy -- the whole point, since a
            // smaller X leaves a second spell castable) and puts it on the stack.
            // Casting and resolving on the copy asks questions (which colour a land makes, a "may" on a trigger). The
            // copied players still carry the live seat's ExternalController, which cannot consult the net from a copy
            // (CLONE_DECISIONS); RolloutController answers them for both players, for the whole line.
            // *** THE COPY PAYS BY OUR PLAN, AT THIS X. *** Forge's payment cannot use every source the planner can (Nykthos's
            // devotion), so a line the planner's cap allows failed on the copy and was never priced. The plan is made
            // when the copy pays, from the ability as cast (RolloutController.COPY_PLAN_AT_PAY), as the probe's are.
            final boolean[] cast = {false};
            try {
                RolloutController.COPY_PLAN_AT_PAY.set(copySa.getHostCard().getId());
                RolloutController.runAsOurs(copy, true, () -> {
                    cast[0] = forge.ai.ComputerUtil.handlePlayingSpellAbility(copyMe, copySa, null)
                            && !Boolean.TRUE.equals(RolloutController.COPY_FLOAT_FAILED.get());
                    if (cast[0]) {
                        RolloutController.resolveAll(copy);
                    }
                });
            } finally {
                RolloutController.COPY_PLAN_AT_PAY.remove();
                RolloutController.COPY_FLOAT_FAILED.remove();
                RolloutController.COPY_TAPS.remove();
                RolloutController.COPY_PLAN.remove();
            }
            if (TRACE && !cast[0]) {
                System.out.println("  [xexpand] copy refused the cast: " + copySa + " targets " + copySa.getTargets()
                        + " canPlay " + copySa.canPlay() + " X " + copySa.getXManaCostPaid());
            }
            if (TRACE && cast[0]) {
                final StringBuilder ours = new StringBuilder(), theirs = new StringBuilder();
                for (Card c : copy.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                    if (c.isCreature()) {
                        (c.getController() == copyMe ? ours : theirs).append(ours.length() == 0 && c.getController() == copyMe
                                || theirs.length() == 0 && c.getController() != copyMe ? "" : ", ").append(c.getName());
                    }
                }
                System.out.println("  [xexpand] copy after X=" + ln.x + ": our creatures [" + ours + "], theirs [" + theirs
                        + "], stack " + copy.getStack().size());
            }
            if (TRACE && cast[0] && ln.choice != null) {
                final StringBuilder bf = new StringBuilder();
                for (Card c : copyMe.getCreaturesInPlay()) {
                    bf.append(bf.length() == 0 ? "" : ", ").append(c.getName()).append('#').append(c.getId());
                }
                final Card cc = copy.findById(FORCED_CHOICE.get());
                System.out.println("  [xexpand] copy after the line: our creatures [" + bf + "], chosen #"
                        + FORCED_CHOICE.get() + " now in " + (cc == null ? "?" : cc.getZone()) + ", host loyalty "
                        + copySa.getHostCard().getCurrentLoyalty() + ", X " + copySa.getXManaCostPaid()
                        + ", stack " + copy.getStack().size());
            }
            return cast[0] ? agent.valuer().valueOfGame(ctl, copy, copyMe) : null;
        } catch (Exception e) {
            Failures.rethrowRetired(e);
            Failures.fail("XExpand.valueOfLine", e);
            FORCED_CHOICE.remove();
            // *** A SWALLOWED FAILURE SILENTLY REWEIGHTS THE DECISION. *** A dropped candidate is
            // not neutral: if the GOOD line is the one that throws, the spell gets judged on its
            // bad lines alone and we pick confidently among the survivors. Clone failures are not
            // rare, so this has to be visible rather than a null.
            FAILED.incrementAndGet();
            if (TRACE) {
                System.out.println("  [xexpand] line failed: " + e);
            }
            FORCED_CHOICE.remove();
            FAIL_KINDS.record(e);
            return null;
        }
    }

    /** What the failed clones failed WITH -- a dropped candidate reweights the choice. */
    static final FailureKinds FAIL_KINDS = new FailureKinds();

    /**
     * The copy's counterpart of {@code sa}.
     *
     * <p>GameCopier maps cards and players, not abilities, so the ability is found by POSITION among
     * its host's abilities -- the copy is built from the same card script in the same order. Matching
     * on description instead would silently pick the wrong half of a modal or split card.
     */
    static SpellAbility findSa(GameCopier copier, SpellAbility sa) {
        final Card host = sa.getHostCard();
        final Object copyHost = host == null ? null : copier.find(host);
        if (!(copyHost instanceof Card)) {
            return null;
        }
        final List<SpellAbility> orig = new ArrayList<>();
        host.getAllSpellAbilities().forEach(orig::add);
        final List<SpellAbility> copied = new ArrayList<>();
        ((Card) copyHost).getAllSpellAbilities().forEach(copied::add);
        int i = orig.indexOf(sa);
        if (i < 0) {
            // *** A CAST SPELL IS NOT AMONG ITS STACK CARD'S ABILITIES. *** Casting moves a fresh copy of the card to the
            // stack (GameAction.changeZone) and re-hosts the cast ability on it; the copy's abilities are new objects.
            // The cast ability's counterpart is the host's one ability of the same kind, api and text -- taken only
            // when exactly one matches, so a wrong ability is never resolved in its place.
            for (int j = 0; j < orig.size(); j++) {
                final SpellAbility o = orig.get(j);
                if (o.isSpell() == sa.isSpell() && o.getApi() == sa.getApi()
                        && java.util.Objects.equals(o.getDescription(), sa.getDescription())) {
                    if (i >= 0) {
                        return null;                   // two alike: not told apart
                    }
                    i = j;
                }
            }
        }
        if (i < 0 && sa.hasParam("WithoutManaCost") && sa.getDescription() != null) {
            // *** A FREE CAST IS ITS ABILITY'S NO-MANA-COST COPY. *** (Mindclaw Shaman's "cast ... without paying its mana
            // cost": SpellAbility.copyWithNoManaCost.) The copy is not among the host's abilities and its description
            // carries a suffix, so the text match above misses it; its counterpart is the host's one ability of the same
            // kind and api whose description the free cast's begins with -- again only when exactly one matches.
            for (int j = 0; j < orig.size(); j++) {
                final SpellAbility o = orig.get(j);
                final String d = o.getDescription();
                if (o.isSpell() == sa.isSpell() && o.getApi() == sa.getApi() && d != null && !d.isEmpty()
                        && sa.getDescription().startsWith(d)) {
                    if (i >= 0) {
                        return null;                   // two alike: not told apart
                    }
                    i = j;
                }
            }
        }
        if (i < 0 || i >= copied.size()) {
            return null;
        }
        // *** THE COPY'S FREE CAST IS FREE TOO. *** The counterpart found above is the host's ordinary ability, with its
        // mana cost; a probe that cast it paid the full cost on its copy, found the lands it had already tapped, and the
        // cast failed (ComputerUtilMana "cost was not paid"), leaving the free cast unvalued. Its no-mana-cost copy is the
        // ability Forge cast live (SpellAbility.copyWithNoManaCost).
        final SpellAbility c = copied.get(i);
        return sa.hasParam("WithoutManaCost") && !c.hasParam("WithoutManaCost")
                ? c.copyWithNoManaCost(c.getActivatingPlayer()) : c;
    }

    static String report() {
        final long n = EXPANSIONS.get();
        final String opts = String.format("  X-CHOICE OPTIONS: %,d (X, card) options offered, %,d"
                        + " abilities with nothing to fetch not offered%n  X PER OPTION: %,d options' X decided before the"
                        + " pick, %,d casts played their option's X, %,d casts no option staged decided at the cast%n",
                XDecision.X_CHOICE_OPTIONS.get(), XDecision.X_CHOICE_EMPTY.get(), XDecision.X_OPTION_DECIDED.get(),
                XDecision.X_STAGED_PLAYED.get(), XDecision.X_CAST_DECIDED.get());
        if (n == 0) {
            return opts;
        }
        final StringBuilder sb = new StringBuilder(opts).append(String.format(
                "  X EXPAND (%s): %,d decisions, %,d clones (%.1f per decision), %,d (%.1f%%) where "
                        + "our X differs from the cap, %,d failed, %.0f ms/decision; %,d chained X+choice decisions, "
                        + "%,d choices supplied live%n",
                MODE, n, CLONES.get(), CLONES.get() / (double) n, DIFFERED.get(),
                100.0 * DIFFERED.get() / n, FAILED.get(), NANOS.get() / 1e6 / n, CHAINED.get(),
                XDecision.X_CHOICE_SUPPLIED.get()));
        // Where the time actually is. If clone-mean >> warm-mean the cost is JIT warmup and the
        // steady state is cheap; if choose-minus-clones is large the cost is NOT the clones at all.
        final long cl = Math.max(1, CLONES.get());
        final long wc = Math.max(1, WARM_CLONES.get());
        sb.append(String.format("      per clone: %.0f ms all, %.0f ms after the first %d "
                        + "(warm n=%,d) | outside the clones: %.0f ms/decision%n",
                CLONE_NANOS.get() / 1e6 / cl, WARM_NANOS.get() / 1e6 / wc, WARMUP,
                WARM_CLONES.get(), (NANOS.get() - CLONE_NANOS.get()) / 1e6 / n));
        FAIL_KINDS.appendTo(sb, "      ");
        return sb.toString();
    }
}
