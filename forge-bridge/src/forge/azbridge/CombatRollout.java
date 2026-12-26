package forge.azbridge;

import forge.ai.simulation.GameCopier;
import forge.ai.simulation.GameSimulator;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.phase.PhaseHandler;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import forge.util.MyRandom;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

/**
 * ROLL COMBAT FORWARD: value one candidate combat outcome by resolving it with Forge's engine on a COPY of the
 * game, instead of predicting it with {@link CombatOverlay}.
 *
 * <p>*** WHY. *** The overlay writes deaths, damage, taps and life onto the live board, which is exact for a
 * combat of stats and keywords and structurally wrong for anything else: attack, block and damage triggers
 * (Scroll Thief's draw), dies triggers, an anthem that stops when its lord dies. The solver marks exactly those
 * outcomes ({@code CombatSolver.needsEngine}) and only those come here; the copy runs the declare steps with the
 * candidate's declarations, then first strike, damage, triggers and end of combat, all as Forge's own rules.
 *
 * <p>*** THREE HAZARDS, EACH GUARDED. ***
 * <ul>
 *   <li>RNG: the copy draws from a {@code Random} seeded from the candidate, installed on this thread for the
 *       duration and the live generator restored after. The live game's draw sequence is the replay-determinism
 *       guarantee; a rollout that consumed it would make a base game and its replays diverge.</li>
 *   <li>Hidden information: every library on the copy is SHUFFLED before combat resolves, so a draw is a fair
 *       sample, never the real top card. Our own draws are then valued as an EXPECTATION over the library
 *       ({@link #valueWithDraws}), which is what "I drew a card I cannot see yet" means to the value head.</li>
 *   <li>Choices inside the copy: both players run under {@link RolloutController} for the whole resolution, so
 *       combat's own choices (damage order and assignment) follow the live seat's rules, and
 *       {@link ExternalController#setSimulating} is set throughout, so no decision reaches the net or the corpus.</li>
 * </ul>
 *
 */
final class CombatRollout {

    /** Hard cap on engine-resolved outcomes per declaration; past it the overlay value stands (counted). */
    static final int MAX_PER_DECL = 64;
    /** -Daz.combatrollctl=1: also roll outcomes the gate calls plain, to measure the rollout's own error. */
    static final boolean CONTROL = AzFlags.on("combatrollctl");
    static final AtomicLong GATE_WATCHER = new AtomicLong();
    static final AtomicLong GATE_TRIGGER = new AtomicLong();
    static final AtomicLong GATE_LORD = new AtomicLong();
    static final AtomicLong GATE_PUMP = new AtomicLong();
    static final AtomicLong GATE_TAX = new AtomicLong();
    /** |rolled - overlay| for gated outcomes, by bucket: the tail an approximate (margin) prune would have to cover. */
    static final double[] ERR_EDGES = {0.01, 0.02, 0.05, 0.1, 0.2, 0.5};
    static final java.util.concurrent.atomic.AtomicLongArray ERR_HIST = new java.util.concurrent.atomic.AtomicLongArray(7);
    static final java.util.concurrent.atomic.AtomicLong ERR_MAX_E6 = new java.util.concurrent.atomic.AtomicLong();

    /** Signed rolled - overlay by gate reason and declaration kind: {n, sum e6, max e6, n positive, min e6}. */
    static final java.util.concurrent.ConcurrentHashMap<String, long[]> SIGNED = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * The same signed error as a histogram (bins of 0.01 over [-2, 2]) per (declaration, reason), so the report can give
     * QUANTILES: an approximate prune (CombatSolver.REASON_BOUNDS) is only as safe as the upper tail it assumes, and a max or
     * a mean does not describe a tail.
     */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLongArray> SIGNED_HIST =
            new java.util.concurrent.ConcurrentHashMap<>();

    static double signedQuantile(java.util.concurrent.atomic.AtomicLongArray h, double q) {
        long tot = 0;
        for (int i = 0; i < h.length(); i++) {
            tot += h.get(i);
        }
        if (tot == 0) {
            return Double.NaN;
        }
        long want = (long) Math.ceil(q * tot);
        long acc = 0;
        for (int i = 0; i < h.length(); i++) {
            acc += h.get(i);
            if (acc >= want) {
                return -2.0 + (i + 1) * 0.01;        // the bin's upper edge: a conservative quantile
            }
        }
        return 2.0;
    }

    static void recordSigned(String reason, boolean attack, float d) {
        SIGNED_HIST.computeIfAbsent((attack ? "atk " : "blk ") + reason,
                k -> new java.util.concurrent.atomic.AtomicLongArray(400))
                .incrementAndGet(Math.max(0, Math.min(399, (int) Math.floor((d + 2.0) / 0.01))));
        final long[] a = SIGNED.computeIfAbsent((attack ? "atk " : "blk ") + reason, k -> new long[]{0, 0, Long.MIN_VALUE, 0, Long.MAX_VALUE});
        synchronized (a) {
            a[0]++;
            a[1] += (long) (d * 1e6);
            a[2] = Math.max(a[2], (long) (d * 1e6));
            a[4] = Math.min(a[4], (long) (d * 1e6));
            if (d > 1e-6f) {
                a[3]++;
            }
        }
    }

    /**
     * rolled - overlay per (declaration, reason: the card behind the gate), so a bound can be read per cause as well as
     * per reason: one reason's tail may be a single card's.
     */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLongArray> CAUSE_HIST =
            new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.ConcurrentHashMap<String, long[]> CAUSE = new java.util.concurrent.ConcurrentHashMap<>();

    static void recordCause(String cause, boolean attack, float d) {
        final String k = (attack ? "atk " : "blk ") + cause;
        CAUSE_HIST.computeIfAbsent(k, x -> new java.util.concurrent.atomic.AtomicLongArray(400))
                .incrementAndGet(Math.max(0, Math.min(399, (int) Math.floor((d + 2.0) / 0.01))));
        final long[] a = CAUSE.computeIfAbsent(k, x -> new long[]{0, 0, Long.MIN_VALUE, Long.MAX_VALUE});
        synchronized (a) {
            a[0]++;
            a[1] += (long) (d * 1e6);
            a[2] = Math.max(a[2], (long) (d * 1e6));
            a[3] = Math.min(a[3], (long) (d * 1e6));
        }
    }

    /**
     * *** -Daz.combatrollnoise=1: HOW MUCH OF A ROLLOUT IS ITS OWN LUCK. *** Every gated outcome is rolled a second
     * time under another seed (SALT), so the libraries shuffle differently, and r2 - r1 is recorded per cause. What
     * the rollout samples (which cards a mill takes, a random discard) shows up here, separate from what the overlay
     * misses, which shows up in rolled - overlay. A measurement mode: it doubles every rollout.
     */
    static final boolean NOISE = AzFlags.on("combatrollnoise");
    static final ThreadLocal<long[]> SALT = ThreadLocal.withInitial(() -> new long[1]);
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLongArray> NOISE_HIST =
            new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.ConcurrentHashMap<String, long[]> NOISE_N = new java.util.concurrent.ConcurrentHashMap<>();

    static void recordNoise(String cause, boolean attack, float d) {
        final String k = (attack ? "atk " : "blk ") + cause;
        NOISE_HIST.computeIfAbsent(k, x -> new java.util.concurrent.atomic.AtomicLongArray(400))
                .incrementAndGet(Math.max(0, Math.min(399, (int) Math.floor((Math.abs(d) + 2.0) / 0.01))));
        final long[] a = NOISE_N.computeIfAbsent(k, x -> new long[]{0, 0, 0, 0});
        synchronized (a) {
            a[0]++;
            a[1] += (long) (Math.abs(d) * 1e6);
            a[2] = Math.max(a[2], (long) (Math.abs(d) * 1e6));
            if (Math.abs(d) > 1e-6f) {
                a[3]++;
            }
        }
    }

    static void recordGatedError(float diff) {
        int b = 0;
        while (b < ERR_EDGES.length && diff >= ERR_EDGES[b]) {
            b++;
        }
        ERR_HIST.incrementAndGet(b);
        ERR_MAX_E6.accumulateAndGet((long) (diff * 1e6), Math::max);
    }
    static final AtomicLong CTRL_N = new AtomicLong();
    static final AtomicLong CTRL_DIFF_E6 = new AtomicLong();
    private static final AtomicLong CTRL_PRINTED = new AtomicLong();
    static final AtomicLong FID_N = new AtomicLong();
    static final AtomicLong FID_COPY_E6 = new AtomicLong();
    static final AtomicLong FID_SHUF_E6 = new AtomicLong();

    /** The first few control outcomes where the engine and the overlay disagree, for inspection. */
    static void recordControl(float rolled, float overlay, String key) {
        if (Math.abs(rolled - overlay) > 0.02 && CTRL_PRINTED.incrementAndGet() <= 8) {
            System.out.printf("ROLL CONTROL MISMATCH: rolled %+.4f overlay %+.4f  %s%n", rolled, overlay, key);
        }
    }

    static final AtomicLong ROLLED = new AtomicLong();
    static final AtomicLong FAILED = new AtomicLong();
    static final AtomicLong CAPPED = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();
    /** Readout: time from a rollout's resolve start to its last resolution in the declare-attackers step. */
    static final AtomicLong ATTACK_STEP_NANOS = new AtomicLong();
    static final AtomicLong ATTACK_STEP_N = new AtomicLong();
    static final AtomicLong COPY_NANOS = new AtomicLong();
    /** Per-rollout wall split after the copy: hidden keywords + mapping + shuffle, the resolution, the valuation. */
    static final AtomicLong PREP_NANOS = new AtomicLong();
    static final AtomicLong RESOLVE_NANOS = new AtomicLong();
    static final AtomicLong VALUE_NANOS = new AtomicLong();
    static final AtomicLong DRAW_EXPECTATIONS = new AtomicLong();
    static final AtomicLong DRAW_ENCODES = new AtomicLong();
    static final AtomicLong MULTI_DRAW_SAMPLED = new AtomicLong();
    static final AtomicLong GAME_OVER = new AtomicLong();
    /** Sum of |rolled value - overlay value| (x1e6), for how much the engine moved the numbers. */
    static final AtomicLong ABS_DIFF_E6 = new AtomicLong();
    static final FailureKinds FAIL_KINDS = new FailureKinds();

    private CombatRollout() {
    }

    /**
     * The pre-combat set a dry declaration is searched after (CombatSolver.dryAttackValue(Sel)), {set, its caster}, or
     * null: a roll's copy plays it before attackers are declared, because the solver shows it on the overlay only.
     */
    static final ThreadLocal<Object[]> PRE = new ThreadLocal<>();
    /**
     * The player whose hand an opponent's search does not see (an inverted CombatSolver), or null: on a roll's copy that
     * hand is emptied, card by card, and the copy's own trigger table rebuilt before anything resolves.
     */
    static final ThreadLocal<Player> HIDE_HAND = new ThreadLocal<>();

    /**
     * The solver value of {@code me}'s position after this combat, resolved on a copy, or null when it could not
     * be run (the caller keeps the overlay's value). {@code attackDecl}: the live game is in the declare-attackers
     * step and {@code attackers} are to be declared against {@code defender}; otherwise the attackers are already
     * declared and only {@code plan}'s blocks are.
     */
    static Float value(ExternalController ctl, NetAgent agent, Player me, boolean attackDecl, List<Card> attackers,
                       Player defender, List<Card[]> plan, String key, CombatOverlay predicted) {
        return value(ctl, agent, me, attackDecl, attackers, defender, plan, key, predicted, null);
    }

    /**
     * As above, with {@code targets}: the attackers of an attack declaration that attack a planeswalker or battle
     * instead of {@code defender}, each mapped to that live permanent (null or absent = {@code defender}).
     */
    static Float value(ExternalController ctl, NetAgent agent, Player me, boolean attackDecl, List<Card> attackers,
                       Player defender, List<Card[]> plan, String key, CombatOverlay predicted,
                       Map<Card, forge.game.GameEntity> targets) {
        final Object r = roll(ctl, agent, me, attackDecl, attackers, defender, plan, key, predicted, targets);
        if (r instanceof Valuer.EncodedState) {
            final long tv = System.nanoTime();
            final float v = agent.valuer().valuesOfEncoded(List.of((Valuer.EncodedState) r))[0];
            VALUE_NANOS.addAndGet(System.nanoTime() - tv);
            return v;
        }
        return (Float) r;
    }

    /**
     * {@link #value} without the trunk pass: a Float (a finished game, a drawn card valued as an expectation), null
     * (could not be run), or a {@link Valuer.EncodedState} for {@link Valuer#valuesOfEncoded} to value in a batch
     * with others -- one trunk pass for many copies instead of one each.
     */
    static Object roll(ExternalController ctl, NetAgent agent, Player me, boolean attackDecl, List<Card> attackers,
                       Player defender, List<Card[]> plan, String key, CombatOverlay predicted) {
        return roll(ctl, agent, me, attackDecl, attackers, defender, plan, key, predicted, null);
    }

    /**
     * What an attack's own triggers leave behind, read ONCE per attack on a copy (CombatSolver.resolveByProbe): which
     * defender creature may still block which attacker, and whether the triggers changed anything the overlay would
     * miss beyond that. SIMPLE means the copy differs from the live board only in tapped state, evasion and blocking
     * permissions -- nothing in power, toughness, counters, damage, combat keywords, zones, life or hands -- so once
     * the plans are limited to the legal blocks, the overlay is exact for this attack's triggers.
     */
    static final class AttackProbe {
        final Map<Integer, Set<Integer>> legal = new HashMap<>();
        boolean simple = true;
        String why = "";
        /**
         * *** AN ATTACK WHOSE COPY NEVER REACHES BLOCKS HAS ONE OUTCOME. *** Non-null when the probe's rollout ran to its
         * end without the defender ever being asked for blockers (the triggers ended the game, removed the attackers, or
         * nothing could block): no block plan of this attack can happen, and every roll of it is seeded as this probe
         * was, so this result (a Float, or an EncodedState valued once) is the value of each of its outcomes.
         */
        Object ended;
        Float endedValue;
        /** With {@link #ended}: the board that rollout resolved to (CombatOverlay.Rolled). */
        CombatOverlay.Rolled board;
    }

    private static final class ProbeDone extends RuntimeException {
        ProbeDone() {
            super(null, null, false, false);
        }
    }

    private static final ThreadLocal<AttackProbe> PROBE = new ThreadLocal<>();
    static final AtomicLong PROBES = new AtomicLong();
    static final AtomicLong PROBES_SIMPLE = new AtomicLong();
    static final AtomicLong PROBES_FAILED = new AtomicLong();
    static final AtomicLong PROBES_ENDED = new AtomicLong();
    static final AtomicLong PROBE_NANOS = new AtomicLong();

    /**
     * Resolve this attack's declaration and its triggers on a copy, seeded exactly as every roll of the same attack
     * is (so a later roll sees the same trigger outcome), and read the probe at the moment blocks would be declared.
     * Null when the copy could not be run.
     */
    static AttackProbe probeAttack(ExternalController ctl, NetAgent agent, Player me, List<Card> attackers,
                                   Player defender, String attackKey, Map<Card, forge.game.GameEntity> targets,
                                   java.util.Set<Card> pays, Map<Integer, Integer> xs, Map<Integer, Integer> aims) {
        final long t0 = System.nanoTime();
        final AttackProbe pr = new AttackProbe();
        PROBE.set(pr);
        PROBE_PAYS.set(pays);
        PROBE_X.set(xs);
        PROBE_AIMS.set(aims);
        try {
            final Object r = roll(ctl, agent, me, true, attackers, defender, List.of(), attackKey + "|", null, targets);
            if (r == null) {
                // the copy failed (also counted at the roll's own site): the outcomes are rolled as usual
                PROBES_FAILED.incrementAndGet();
                Failures.fail("CombatRollout.probeAttack.copyFailed", "the attack probe's copy failed");
                return null;
            }
            if (r != PROBED) {
                // the rollout ran to its end without the defender ever being asked for blockers: its result is the
                // attack's one outcome (AttackProbe.ended)
                pr.ended = r;
                PROBES_ENDED.incrementAndGet();
                return pr;
            }
            PROBES.incrementAndGet();
            if (pr.simple) {
                PROBES_SIMPLE.incrementAndGet();
            }
            return pr;
        } finally {
            PROBE.remove();
            PROBE_PAYS.remove();
            PROBE_X.remove();
            PROBE_AIMS.remove();
            PROBE_NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    private static final Object PROBED = new Object();

    /** The probed attack's paid optional triggers (a probe has no outcome overlay to carry them). */
    private static final ThreadLocal<java.util.Set<Card>> PROBE_PAYS = new ThreadLocal<>();
    private static final ThreadLocal<Map<Integer, Integer>> PROBE_X = new ThreadLocal<>();
    /** The probed attack's trigger targets (CombatSolver.optionTrig), by attacker id. */
    private static final ThreadLocal<Map<Integer, Integer>> PROBE_AIMS = new ThreadLocal<>();

    private static final forge.game.keyword.Keyword[] COMBAT_KEYWORDS = {
            forge.game.keyword.Keyword.FIRST_STRIKE, forge.game.keyword.Keyword.DOUBLE_STRIKE,
            forge.game.keyword.Keyword.DEATHTOUCH, forge.game.keyword.Keyword.TRAMPLE,
            forge.game.keyword.Keyword.LIFELINK, forge.game.keyword.Keyword.INDESTRUCTIBLE,
            forge.game.keyword.Keyword.INFECT, forge.game.keyword.Keyword.WITHER};

    /** Fill the probe from the copy at the declare-blockers point: legal blocks, and whether the triggers were simple. */
    private static void fillProbe(AttackProbe pr, Game live, Game copy, Combat combat, Player defender) {
        for (Card a : combat.getAttackers()) {
            final Set<Integer> ok = new HashSet<>();
            for (Card b : defender.getCreaturesInPlay()) {
                if (forge.game.combat.CombatUtil.canBlock(a, b, combat)) {
                    ok.add(b.getId());
                }
            }
            pr.legal.put(a.getId(), ok);
        }
        for (Player lp : live.getPlayers()) {
            Player cp = null;
            for (Player x : copy.getPlayers()) {
                if (x.getId() == lp.getId()) {
                    cp = x;
                }
            }
            if (cp == null) {
                pr.simple = false;
                pr.why = "player missing";
                return;
            }
            if (cp.getLife() != lp.getLife() || cp.getCardsIn(ZoneType.Hand).size() != lp.getCardsIn(ZoneType.Hand).size()
                    || cp.getCardsIn(ZoneType.Graveyard).size() != lp.getCardsIn(ZoneType.Graveyard).size()
                    || cp.getCardsIn(ZoneType.Battlefield).size() != lp.getCardsIn(ZoneType.Battlefield).size()) {
                pr.simple = false;
                pr.why = "life or zones";
                return;
            }
        }
        for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
            final Card c = copy.findById(l.getId());
            if (c == null || !c.isInZone(ZoneType.Battlefield)) {
                pr.simple = false;
                pr.why = "left the battlefield: " + l.getName();
                return;
            }
            if (c.getNetPower() != l.getNetPower() || c.getNetToughness() != l.getNetToughness()
                    || c.getDamage() != l.getDamage() || !c.getCounters().equals(l.getCounters())) {
                pr.simple = false;
                pr.why = "power, toughness, damage or counters: " + l.getName();
                return;
            }
            for (forge.game.keyword.Keyword k : COMBAT_KEYWORDS) {
                if (c.hasKeyword(k) != l.hasKeyword(k)) {
                    pr.simple = false;
                    pr.why = "combat keyword " + k + ": " + l.getName();
                    return;
                }
            }
        }
    }

    static Object roll(ExternalController ctl, NetAgent agent, Player me, boolean attackDecl, List<Card> attackers,
                       Player defender, List<Card[]> plan, String key, CombatOverlay predicted,
                       Map<Card, forge.game.GameEntity> targets) {
        final long t0 = System.nanoTime();
        LAST_ILLEGAL.get()[0] = false;
        final boolean priorSim = ExternalController.isSimulating();
        final Random priorRandom = MyRandom.getRandom();
        LureMemo.suspend();
        try {
            ExternalController.setSimulating(true);
            final Game live = me.getGame();
            // *** SEEDED FROM THE ATTACK, NOT THE WHOLE OUTCOME. *** Attack triggers resolve before blocks, and
            // which creature they tap or forbid to block decides which of the opponent's responses exist. Every
            // response to one attack must see the SAME resolution of those triggers, or one response is ruled
            // illegal in a world the others never saw. (A shared seed also compares responses on the same luck.)
            final int bar = key.indexOf('|', 2);
            final String attackKey = bar > 0 ? key.substring(0, bar) : key;
            MyRandom.setRandom(forge.util.MyRandom.seeded(31L * attackKey.hashCode() + live.getPhaseHandler().getTurn()
                    + SALT.get()[0] * 0x9E3779B97F4A7C15L));
            final long tc = System.nanoTime();
            final GameCopier copier = new GameCopier(live);
            final Game copy = copier.makeCopy();
            final java.util.function.Function<forge.game.GameObject, forge.game.GameObject> find = copier::find;
            COPY_NANOS.addAndGet(System.nanoTime() - tc);
            final long tp = System.nanoTime();
            if (copy == null) {
                return fail("copy failed");
            }
            if (TRICK_TRACE && predicted != null && predicted.trickOurs != null && !predicted.trickOurs.isEmpty()) {
                final java.util.Set<Card> watch = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                for (Card l : predicted.trickOurs.paidBy) {
                    if (find.apply(l) instanceof Card cc) {
                        watch.add(cc);
                    }
                }
                for (CombatTricks.Tpl t : predicted.trickOurs.tpls) {
                    if (t.target != null && find.apply(t.target) instanceof Card cc) {
                        watch.add(cc);
                    }
                }
                Card.AZ_WATCH.set(watch);
            }
            if (TRICK_TRACE) {
                // the copy as made: every live permanent present, tapped as it is live
                final StringBuilder diff = new StringBuilder();
                for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
                    final Object c = find.apply(l);
                    if (!(c instanceof Card cc)) {
                        diff.append(' ').append(l).append(" missing;");
                    } else if (cc.isTapped() != l.isTapped()) {
                        diff.append(' ').append(l).append(" tapped live ").append(l.isTapped()).append(" copy ")
                                .append(cc.isTapped()).append(';');
                    }
                }
                if (diff.length() > 0) {
                    System.out.println("  [copy-made-differs] live game " + live.getId() + " (" + live.getPhaseHandler().getPhase()
                            + ") copy " + copy.getId() + " |" + diff + " | " + SelfPlay.GAME_LABEL.get());
                }
            }
            if (CONTROL) {
                BOOST_PRE.addAndGet(boostMismatches(live, copy));
            }
            if (CONTROL) {
                layerMismatches(live, copy, 0);
            }
            restoreHiddenKeywords(live, copy);
            if (CONTROL) {
                layerMismatches(live, copy, 1);
            }
            if (CONTROL) {
                BOOST_POST.addAndGet(boostMismatches(live, copy));
                BOOST_N.incrementAndGet();
            }
            final Player copyMe = (Player) find.apply(me);
            if (copyMe == null) {
                return fail("copy failed");
            }
            final Player hide = HIDE_HAND.get();
            if (hide != null && find.apply(hide) instanceof Player ch) {
                // card by card, then the trigger table rebuilt: a silent wholesale clear leaves the hand in the table this
                // copy holds lazily from the live game, and a later copy of it cannot map those cards
                final forge.game.zone.PlayerZone hand = ch.getZone(ZoneType.Hand);
                for (final Card x : new ArrayList<>(hand.getCards())) {
                    hand.remove(x);
                }
                copy.getTriggerHandler().resetActiveTriggers();
            }
            final Object[] preSet = attackDecl ? PRE.get() : null;
            final List<Card> cAttackers = new ArrayList<>();
            for (Card a : attackers) {
                final Object c = find.apply(a);
                if (!(c instanceof Card)) {
                    return fail("attacker missing on copy");
                }
                cAttackers.add((Card) c);
            }
            final Player cDefender = defender == null ? null : (Player) find.apply(defender);
            if (!attackers.isEmpty() && copy.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.COMBAT_DECLARE_ATTACKERS) {
                boolean odd = cDefender == null;
                for (int i = 0; i < attackers.size(); i++) {
                    odd |= cAttackers.get(i).isTapped() || attackers.get(i).isTapped();
                }
                if (odd && COPY_STATE_DUMPS.incrementAndGet() <= 5) {
                    final StringBuilder sb = new StringBuilder("  [attack-copy-state] live " + live.getPhaseHandler().getPhase()
                            + " turn " + live.getPhaseHandler().getTurn() + " | copy " + copy.getPhaseHandler().getPhase()
                            + " turn " + copy.getPhaseHandler().getTurn() + " | defender " + defender + " -> " + cDefender
                            + " | attackDecl " + attackDecl + " | " + SelfPlay.GAME_LABEL.get() + " |");
                    final StackTraceElement[] fr = new Throwable().getStackTrace();
                    for (int f = 1; f < Math.min(fr.length, 9); f++) {
                        sb.append(f == 1 ? " from " : " < ").append(fr[f].getClassName().replaceAll(".*[.]", "")).append('.')
                                .append(fr[f].getMethodName()).append(':').append(fr[f].getLineNumber());
                    }
                    sb.append(" |");
                    for (int i = 0; i < attackers.size(); i++) {
                        sb.append(' ').append(attackers.get(i)).append(" tapped live ").append(attackers.get(i).isTapped())
                                .append(" copy ").append(cAttackers.get(i).isTapped()).append(';');
                    }
                    System.out.println(sb);
                }
            }
            // An attacker sent at a planeswalker or battle attacks that permanent's copy; every other one the player.
            final Map<Card, forge.game.GameEntity> cTargets = new HashMap<>();
            if (targets != null) {
                for (int i = 0; i < attackers.size(); i++) {
                    final forge.game.GameEntity t = targets.get(attackers.get(i));
                    if (t != null) {
                        final Object ct = find.apply(t);
                        if (!(ct instanceof forge.game.GameEntity)) {
                            return fail("attack target missing on copy");
                        }
                        cTargets.put(cAttackers.get(i), (forge.game.GameEntity) ct);
                    }
                }
            }
            if (!attackDecl && live.getCombat() != null && copy.getCombat() != null && DEFENDER_DUMPS.get() < 5) {
                for (Card l : live.getCombat().getAttackers()) {
                    final Object c = find.apply(l);
                    final forge.game.GameEntity ld = live.getCombat().getDefenderByAttacker(l);
                    final forge.game.GameEntity cd = c instanceof Card cc ? copy.getCombat().getDefenderByAttacker(cc) : null;
                    if (ld != null && (cd == null || cd.getId() != ld.getId()) && DEFENDER_DUMPS.incrementAndGet() <= 5) {
                        System.out.println("  [copy-defender] live " + l + " -> " + ld + " (in play " + (ld instanceof Card lc
                                ? lc.isInPlay() + ", " + lc.getZone() : "player") + ") | copy -> " + cd + " | live defenders "
                                + live.getCombat().getDefenders() + " | copy defenders " + copy.getCombat().getDefenders()
                                + " | live phase " + live.getPhaseHandler().getPhase() + " | " + SelfPlay.GAME_LABEL.get());
                    }
                }
            }
            if (!attackDecl) {
                // *** A BLOCK ROLL'S ATTACKERS ATTACK WHAT THEY ATTACK LIVE. *** A block valued from the declare-attackers
                // step whose copy has no attackers yet declared them through the preset with no defender at all (a
                // block roll carries none), and combat damage then had nobody to hit
                final forge.game.combat.Combat lc = live.getCombat();
                for (int i = 0; i < attackers.size(); i++) {
                    if (!cTargets.containsKey(cAttackers.get(i))) {
                        final forge.game.GameEntity d = lc == null ? null : lc.getDefenderByAttacker(attackers.get(i));
                        final Object cd = d == null ? copyMe : find.apply(d);
                        if (cd instanceof forge.game.GameEntity ge) {
                            cTargets.put(cAttackers.get(i), ge);
                        }
                    }
                }
            }
            final List<Card[]> cPlan = new ArrayList<>();
            // *** THE DEFENDER'S TOKENS ARE MADE ON THE COPY, NOT FOUND THERE. *** An outcome starting from their token
            // activation (DefenderTokens) blocks with Forge's prototypes, which no game holds; the copy plays the
            // activation once our attackers are declared, and each prototype's block is made by the token it made, in
            // order. Until then the prototype holds its place in the plan.
            final CombatTricks.Sel defAct = attackDecl && predicted != null ? predicted.defAct : null;
            final List<Card> defProtos = defAct == null ? List.of() : predicted.defProtos;
            for (Card[] pr : plan) {
                final Object a = find.apply(pr[0]);
                final boolean proto = defProtos.contains(pr[1]);
                final Object b = proto ? pr[1] : find.apply(pr[1]);
                if (!(a instanceof Card) || !(b instanceof Card)) {
                    return fail("blocker missing on copy");
                }
                cPlan.add(new Card[]{(Card) a, (Card) b});
            }
            final java.util.Set<Integer> defBefore = new java.util.HashSet<>();
            // FIDELITY PROBE (control mode): the same position valued live, on the fresh copy, and on the shuffled
            // copy, with no combat resolved -- all three should be equal, and any gap localises the rollout's error.
            final boolean fid = CONTROL && FID_N.get() < 3000;
            float vLive = 0f;
            float vCopy = 0f;
            if (fid) {
                vLive = postCombat().apply(() -> agent.valuer().valueOfGame(ctl, live, me));
                vCopy = postCombat().apply(() -> agent.valuer().valueOfGame(ctl, copy, copyMe));
                agent.copyFidelity(live, me, copy, copyMe);
            }
            // Hidden information: no player's library order survives into the copy, except the positions we know.
            final Set<Integer> myLibBefore = new HashSet<>();
            final GameSession azSess = ctl.ownerSession();
            final int azKt = azSess == null ? 0 : azSess.knownLibraryTop(ctl.seatIndex());
            final int azKb = azSess == null ? 0 : azSess.knownLibraryBottom(ctl.seatIndex());
            final Determinization.Known myKnown = Determinization.knownPositions(copyMe, azKt, azKb);
            for (Player p : copy.getPlayers()) {
                p.getZone(ZoneType.Library).shuffle();
            }
            Determinization.restoreKnown(copyMe, myKnown);
            Determinization.hideOnCopy(live, me, copy, copyMe, agent.pool(ctl.seatIndex()));
            if (fid) {
                final float vShuf = postCombat().apply(() -> agent.valuer().valueOfGame(ctl, copy, copyMe));
                FID_N.incrementAndGet();
                FID_COPY_E6.addAndGet((long) (Math.abs(vCopy - vLive) * 1e6));
                FID_SHUF_E6.addAndGet((long) (Math.abs(vShuf - vCopy) * 1e6));
            }
            for (Card c : LazyLibrary.idsAndNames(copyMe.getZone(ZoneType.Library))) {   // ids only
                myLibBefore.add(c.getId());
            }
            final boolean[] illegal = new boolean[1];
            // *** THE HELD SET'S MANA IS SPOKEN FOR ON THE COPY UNTIL THE SET IS PLAYED. *** Anything our seat pays on the
            // copy before its after-block tricks -- an attack trigger, an X the engine asks for, an attack tax -- may
            // be paid by Forge's payment, which takes any untapped land, the ones the set was planned on too, and the
            // set then cannot be paid. Its non-creature sources are marked tapped from the copy's start and released
            // just before the set is played (always, by the end of the roll). A creature is never marked: tapped, it
            // could not block.
            final List<Card> reserved = new ArrayList<>();
            final Runnable release = () -> {
                for (Card r : reserved) {
                    r.setTapped(false);
                }
                reserved.clear();
            };
            final PhaseHandler.AzPresetCombat preset = new PhaseHandler.AzPresetCombat() {
                @Override
                public void declareAttackers(Combat combat) {
                    if (preSet != null && find.apply((Player) preSet[1]) instanceof Player caster) {
                        playTricks((CombatTricks.Sel) preSet[0], find, caster);   // what the solver laid before attacks
                    }
                    for (Card a : cAttackers) {
                        combat.addAttacker(a, cTargets.getOrDefault(a, cDefender));
                    }
                    addMustAttack(combat, cDefender);
                    if (defAct != null && cDefender != null) {
                        // their activation, once our attackers are declared: the tokens it makes are the new ones
                        for (Card c : cDefender.getCardsIn(ZoneType.Battlefield)) {
                            defBefore.add(c.getId());
                        }
                        DefenderTokens.ROLLED.incrementAndGet();
                        playTricks(defAct, find, cDefender);
                    }
                }

                @Override
                public void afterBlockers(Combat combat) {
                    release.run();
                    final Object[] h = RolloutController.HELD.get();
                    if (h != null && h.length > 2) {
                        ((boolean[]) h[2])[0] = true;      // the set is played now: its own payments are no stray ones
                    }
                    // *** THE LINE THE OVERLAY VALUED, IN ITS ORDER. *** Each set is played resolved, so the one played
                    // first is the one that resolves first: off, ours then their answer; under CombatTricks.STACKWISE
                    // their answer first and then ours, a trick of ours its target gone paid and fizzled; on a hold line
                    // (trickHold) our answer first and then their set, which it answered
                    final CombatTricks.Sel ours = predicted == null ? null : predicted.trickOurs;
                    final CombatTricks.Sel theirs = predicted == null ? null : predicted.trickTheirs;
                    final CombatTricks.Sel held = predicted == null ? null : predicted.trickHold;
                    final boolean playOurs = ours != null && !ours.isEmpty();
                    final boolean playTheirs = theirs != null && !theirs.isEmpty();
                    Player them = null;
                    if (playTheirs) {
                        for (Player p : copyMe.getGame().getPlayers()) {
                            if (!p.equals(copyMe)) {
                                them = p;
                            }
                        }
                        if (them == null) {
                            throw new IllegalStateException("no opponent on the copy for their trick set");
                        }
                        THEIR_TRICK_SETS.incrementAndGet();
                    }
                    if (held != null && !held.isEmpty()) {
                        playTricks(held, find, copyMe, false);
                        if (playTheirs) {
                            playTricks(theirs, find, them, true);
                        }
                    } else {
                        if (playTheirs) {
                            playTricks(theirs, find, them, false);
                        }
                        if (playOurs) {
                            playTricks(ours, find, copyMe, true);
                        }
                    }
                }

                @Override
                public void afterDamage(Combat combat) {
                    regenerateOnCopy(combat, copyMe);
                }

                @Override
                public void declareBlockers(Player p, Combat combat) {
                    final AttackProbe pr0 = PROBE.get();
                    if (pr0 != null && cDefender != null) {
                        fillProbe(pr0, live, copy, combat, cDefender);
                        throw new ProbeDone();
                    }
                    if (defAct != null && p.equals(cDefender)) {
                        // each prototype's block by the token the copy made in its place (its tokens in the order made)
                        final List<Card> made = new ArrayList<>();
                        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
                            if (c.isToken() && !defBefore.contains(c.getId())) {
                                made.add(c);
                            }
                        }
                        made.sort(java.util.Comparator.comparingInt(Card::getId));
                        for (int i = 0; i < cPlan.size(); i++) {
                            final int at = defProtos.indexOf(cPlan.get(i)[1]);
                            if (at < 0) {
                                continue;
                            }
                            if (at >= made.size()) {
                                DefenderTokens.ROLL_MISSING.incrementAndGet();
                                illegal[0] = true;             // the copy did not make the token: no such response
                                ILLEGAL_BY.merge(cPlan.get(i)[1].getName() + " (the defender's token was not made on "
                                        + "the copy)", 1L, Long::sum);
                                return;
                            }
                            cPlan.set(i, new Card[]{cPlan.get(i)[0], made.get(at)});
                        }
                    }
                    // *** A BLOCK THE COPY CANNOT MAKE IS A RESPONSE THAT DOES NOT EXIST. *** The plans are
                    // enumerated on the live board, before this attack's triggers resolve; one that taps a blocker
                    // or forbids it to block removes every plan using that creature. Adding the block anyway (Combat
                    // does not check) valued an impossible response, and since an attack is worth its WORST
                    // response, it could only understate the attack. The rollout is abandoned and reported illegal.
                    for (int i = 0; i < cPlan.size(); i++) {
                        final Card[] pr = cPlan.get(i);
                        if (p.equals(pr[1].getController())) {
                            // an attacker the attack's triggers removed from combat (killed, exiled) has nothing to block
                            if (!combat.isAttacking(pr[0])) {
                                illegal[0] = true;
                                BLOCK_ILLEGAL.incrementAndGet();
                                ILLEGAL_BY.merge(pr[1].getName() + " blocking " + pr[0].getName()
                                        + " (the attacker left combat on the copy)", 1L, Long::sum);
                                continue;
                            }
                            if (!forge.game.combat.CombatUtil.canBlock(pr[0], pr[1], combat)) {
                                illegal[0] = true;
                                BLOCK_ILLEGAL.incrementAndGet();
                                final Card lb = plan.get(i)[1];
                                ILLEGAL_BY.merge(pr[1].getName() + " blocking " + pr[0].getName() + " (live: "
                                        + (forge.game.combat.CombatUtil.canBlock(lb) ? "could block" : "COULD NOT BLOCK")
                                        + "; copy: " + (pr[1].isTapped() ? "tapped" : forge.game.combat.CombatUtil
                                        .canBlock(pr[1]) ? "can block, not this attacker" : "can't block") + ") under "
                                        + (predicted == null ? "?" : predicted.rollCause), 1L, Long::sum);
                                continue;
                            }
                            combat.addBlocker(pr[0], pr[1]);
                        }
                    }
                }
            };
            // OUR stack loop: GameSimulator.resolveStack swaps a fresh Forge-AI controller onto the opponent while
            // it resolves, which would undo the RolloutControllers installed below.
            // the last moment the copy finished resolving in the declare-attackers step: the attack step's share of
            // a rollout, which every response to the same attack repeats (readout)
            final long[] attackStepEnd = {0L};
            final Runnable resolver = () -> {
                RolloutController.resolveAll(copy);
                if (copy.getPhaseHandler().getPhase() == forge.game.phase.PhaseType.COMBAT_DECLARE_ATTACKERS) {
                    attackStepEnd[0] = System.nanoTime();
                }
            };
            if (!attackDecl && cDefender != null) {
                return fail("attack flag / defender mismatch");
            }
            final int log0 = copy.getGameLog().getAllEntries().size();
            final StringBuilder ptDiff = new StringBuilder();
            if (predicted != null && predicted.rollControl) {
                for (int i = 0; i < attackers.size(); i++) {
                    final Card l = attackers.get(i);
                    final Card c = cAttackers.get(i);
                    if (l.getNetPower() != c.getNetPower() || l.getNetToughness() != c.getNetToughness()) {
                        ptDiff.append(' ').append(l.getName()).append(" live ").append(l.getNetPower()).append('/')
                                .append(l.getNetToughness()).append(" copy ").append(c.getNetPower()).append('/')
                                .append(c.getNetToughness());
                    }
                }
                for (int i = 0; i < plan.size(); i++) {
                    final Card l = plan.get(i)[1];
                    final Card c = cPlan.get(i)[1];
                    if (l.getNetPower() != c.getNetPower() || l.getNetToughness() != c.getNetToughness()) {
                        ptDiff.append(' ').append(l.getName()).append(" live ").append(l.getNetPower()).append('/')
                                .append(l.getNetToughness()).append(" copy ").append(c.getNetPower()).append('/')
                                .append(c.getNetToughness());
                    }
                }
                // Full detail of every battlefield card whose P/T differs: base, state, face, types, zone.
                for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
                    final Card c = copy.findById(l.getId());
                    if (c != null && (l.getNetPower() != c.getNetPower() || l.getNetToughness() != c.getNetToughness())) {
                        ptDiff.append("\n    DETAIL live ").append(detail(l)).append("\n           copy ").append(detail(c));
                    }
                }
            }
            // Every choice inside this combat is OURS (RolloutController), for both players, for the whole resolution.
            final long tr = System.nanoTime();
            PREP_NANOS.addAndGet(tr - tp);
            if (attackDecl) {
                // our creatures' optional attack triggers answer as the option says, never as Forge's AI would
                final java.util.Set<Card> pays = predicted != null ? predicted.rollPays : PROBE_PAYS.get();
                final Map<Integer, Integer> xs = predicted != null ? predicted.rollX : PROBE_X.get();
                final Map<Integer, Boolean> answers = new HashMap<>();
                final Map<Integer, Integer> copyXs = new HashMap<>();
                for (Card a : attackers) {
                    if (CombatSolver.optionalAttackTrigger(a) && find.apply(a) instanceof Card ca) {
                        answers.put(ca.getId(), pays != null && pays.contains(a));
                        if (xs != null && xs.get(a.getId()) != null) {
                            copyXs.put(ca.getId(), xs.get(a.getId()));
                        }
                    }
                }
                RolloutController.TRIGGER_ANSWERS.set(answers.isEmpty() ? null : answers);
                RolloutController.TRIGGER_X.set(copyXs.isEmpty() ? null : copyXs);
                if (predicted != null && predicted.rollSac != null) {
                    stageSacrifices(predicted.rollSac, find, attackers);
                }
                RolloutController.TRIGGER_TARGETS.set(predicted != null ? predicted.rollTrig : PROBE_AIMS.get());
            } else if (ctl != null) {
                // this combat's attack triggers not yet resolved answer as they will live
                RolloutController.TRIGGER_ANSWERS.set(ctl.unresolvedAttackTriggerAnswers());
                RolloutController.TRIGGER_X.set(ctl.unresolvedAttackTriggerX());
            }
            if (predicted != null && predicted.trickOurs != null
                    && !predicted.trickOurs.isEmpty() && predicted.trickOurs.paidBy != null) {
                final java.util.Set<Integer> held = new java.util.HashSet<>();
                for (Card l : predicted.trickOurs.paidBy) {
                    if (find.apply(l) instanceof Card c) {
                        if (TRICK_TRACE && c.isTapped() && COPY_TAPPED_PRINTED.incrementAndGet() <= 40) {
                            // DIAGNOSTIC: a held source already tapped on the copy, before anything on it has run
                            System.out.println("  [held-tapped-at-copy] " + l + " live tapped " + l.isTapped()
                                    + " copy tapped true | live game " + live.getId() + " copy game " + copy.getId()
                                    + " | pre-combat branch " + (PRE.get() != null) + " | set " + predicted.trickOurs.describe());
                        }
                        held.add(c.getId());
                        if (!c.isCreature() && !c.isTapped() && c.isInZone(ZoneType.Battlefield)) {
                            c.setTapped(true);
                            reserved.add(c);
                        }
                    }
                }
                // [3]: the copy's ids of the sources the set's target taxes were planned on (Sel.taxPlans), which the
                // taxes, and only they, are paid from when Forge asks for them
                final java.util.Set<Integer> taxIds = new java.util.HashSet<>();
                for (ManaPlans.Commitment taxPlan : predicted.trickOurs.taxPlans.values()) {
                    for (int cid : taxPlan.cardIds) {
                        final Card lc = live.findById(cid);
                        if (lc != null && find.apply(lc) instanceof Card c) {
                            taxIds.add(c.getId());
                        }
                    }
                }
                RolloutController.HELD.set(new Object[]{copyMe, held, new boolean[1], taxIds});   // [2]: the set is played
            }
            try {
                RolloutController.runAsOurs(copy, false, () -> {
                    copy.getPhaseHandler().azResolveCombatOnCopy(preset, resolver);
                    if (!copy.isGameOver()) {
                        resolver.run();                      // anything the second main phase's begin put on the stack
                    }
                });
            } finally {
                release.run();                               // a roll that never reached the tricks leaves them as live
                RolloutController.HELD.remove();
            }
            RESOLVE_NANOS.addAndGet(System.nanoTime() - tr);
            if (TouchCount.ON) {
                TouchCount.record(copy, tp - tc, System.nanoTime() - tr);
            }
            if (attackDecl && attackStepEnd[0] != 0L) {
                ATTACK_STEP_NANOS.addAndGet(attackStepEnd[0] - tr);
                ATTACK_STEP_N.incrementAndGet();
            }
            if (illegal[0]) {
                // Not a value: the response cannot be chosen. For our attack (worth the MINIMUM over the opponent's
                // responses) it is +infinity, which no minimum takes; the solver keeps it out of every recorded
                // number. For our own block it would mean a plan we cannot make: the worst finite value, so it is
                // never picked over a legal one.
                LAST_ILLEGAL.get()[0] = true;
                return attackDecl ? Float.POSITIVE_INFINITY : -1f;
            }
            // the board this roll resolved to, for the rules that read facts off an outcome (CombatOverlay.Rolled)
            final CombatOverlay.Rolled board = CombatOverlay.Rolled.of(live, copy);
            if (predicted != null) {
                predicted.rolledBoard = board;
            }
            final AttackProbe probing = PROBE.get();
            if (probing != null) {
                probing.board = board;                      // read only when the probe ended here (AttackProbe.ended)
            }
            if (copy.isGameOver()) {
                if (predicted != null && attackDecl) {
                    predicted.rolledCrackback = false;      // the combat ended the game: nothing comes back
                }
                GAME_OVER.incrementAndGet();
                final Player w = copy.getOutcome() == null ? null : winnerOf(copy);
                ROLLED.incrementAndGet();
                return w == null ? 0f : (w.equals(copyMe) ? 1f : -1f);
            }
            // the copy inherited this combat's end-of-turn pre-combat layers; past combat they are gone
            PreCombat.stripEotOnCopy(copy);
            if (predicted != null && attackDecl && cDefender != null) {
                predicted.rolledCrackback = CrackBack.crackbackOnBoard(copyMe, cDefender);
            }
            if (predicted != null && predicted.rollControl && NetAgent.FIDP_N.get() < 3000) {
                agent.copyFidelity(live, me, predicted, copy, copyMe, "post");
            } else if (predicted != null && !predicted.rollControl && CombatSolver.CAUSES && predicted.rollCause != null
                    && NetAgent.FIDG_TOTAL.get() < 40000) {
                agent.copyFidelity(live, me, predicted, copy, copyMe, "post",
                        (attackDecl ? "atk " : "blk ") + predicted.rollReason + ": " + predicted.rollCause);
                if (!NetAgent.FID_CAUSE.isEmpty() && predicted.rollCause.contains(NetAgent.FID_CAUSE)
                        && FID_CAUSE_LOGS.incrementAndGet() <= 30) {
                    final StringBuilder sb = new StringBuilder("FIDELITY CAUSE COMBAT [" + predicted.rollCause + "] turn "
                            + live.getPhaseHandler().getTurn() + (attackDecl ? " attack" : " block") + "\n  attackers:");
                    for (Card x : attackers) {
                        sb.append(' ').append(x.getName()).append('#').append(x.getId()).append(' ')
                                .append(x.getNetPower()).append('/').append(x.getNetToughness());
                    }
                    sb.append("\n  blocks:");
                    for (Card[] pr : plan) {
                        sb.append(' ').append(pr[1].getName()).append('#').append(pr[1].getId()).append(" on #")
                                .append(pr[0].getId());
                    }
                    sb.append("\n  our tricks: ").append(predicted.trickOurs == null ? "none" : predicted.trickOurs.describe())
                            .append("\n  their tricks: ").append(predicted.trickTheirs == null ? "none"
                                    : predicted.trickTheirs.describe());
                    sb.append("\n  copy log since combat:");
                    final List<forge.game.GameLogEntry> le = copy.getGameLog().getAllEntries();
                    for (int k = Math.max(log0, le.size() - 40); k < le.size(); k++) {
                        sb.append("\n    ").append(le.get(k).message());
                    }
                    System.out.println(sb);
                }
            }
            if (predicted != null && (predicted.rollControl
                    || (TriggerClass.AUDIT && !attackDecl && "class".equals(predicted.rollReason)))) {
                traceControl(live, copy, predicted, attackers, plan, log0, ptDiff.toString());
            }
            final long tv = System.nanoTime();
            Object v = valueWithDraws(ctl, agent, copy, copyMe, myLibBefore);
            if (v != null) {
                // what main 2 and the end step gain on the resolved copy (Valuer.main2Bonus: bloodthirst and raid, by Forge's
                // own record of the damage dealt and the attack, the copy's own untapped sources), added to the value or
                // carried to the batch
                final float b = agent.valuer().main2Bonus(ctl, copy);
                if (b != 0f) {
                    if (v instanceof Float f) {
                        v = f + b;
                    } else if (v instanceof Valuer.EncodedState es) {
                        es.bonus += b;
                    }
                }
            }
            if (v != null) {
                // the second main phase's {T} activations on the resolved copy (TapEngine), added as bloodthirst's is
                final float b = agent.valuer().tapEngineBonus(ctl, copy);
                if (b != 0f) {
                    if (v instanceof Float f) {
                        v = f + b;
                    } else if (v instanceof Valuer.EncodedState es) {
                        es.bonus += b;
                    }
                }
            }
            VALUE_NANOS.addAndGet(System.nanoTime() - tv);
            if (v != null) {
                ROLLED.incrementAndGet();
            }
            return v;
        } catch (ProbeDone e) {
            return PROBED;
        } catch (Exception e) {
            Failures.rethrowRetired(e);
            Failures.fail("CombatRollout.roll", e);
            if (e.getCause() instanceof ProbeDone) {
                return PROBED;
            }
            FAILED.incrementAndGet();
            FAIL_KINDS.record(e);
            return null;
        } finally {
            Card.AZ_WATCH.remove();
            RolloutController.TRIGGER_ANSWERS.remove();
            RolloutController.TRIGGER_TARGETS.remove();
            MyRandom.setRandom(priorRandom);
            ExternalController.setSimulating(priorSim);
            LureMemo.resume();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    static final AtomicLong REGENERATED = new AtomicLong();

    /**
     * *** NO ONE HAS PRIORITY ON A COPY, SO NO ONE ACTIVATES REGENERATION. *** A creature its controller could have
     * regenerated would die on the copy (the overlay, applyRegeneration, saves it), valuing a fight with a regenerator
     * as if its regeneration did not exist. After damage and before the state-based check, each participant with lethal
     * damage is regenerated by a payable regeneration ability that covers it -- its own, one granted to it, or another
     * permanent's -- highest mana value first, ours as well as theirs: the overlay's rule. The ability is
     * activated and resolved with its cost paid, so the mana it spends is spent on the copy too.
     */
    private static void regenerateOnCopy(Combat combat, Player copyMe) {
        final List<Card> dying = new ArrayList<>();
        final List<Card> parts = new ArrayList<>(combat.getAttackers());
        parts.addAll(combat.getAllBlockers());
        for (Card c : parts) {
            if (c.isCreature() && c.isInPlay() && c.getNetToughness() > 0
                    && (c.getDamage() >= c.getNetToughness() || c.hasBeenDealtDeathtouchDamage())) {
                dying.add(c);
            }
        }
        dying.sort((x, y) -> Integer.compare(y.getCMC(), x.getCMC()));
        for (Card c : dying) {
            final Player ctl = c.getController();
            if (ctl == null || !c.canBeShielded()
                    || c.getShieldCount() > 0) {
                continue;
            }
            final forge.game.spellability.SpellAbility sa = regenerationFor(ctl, c);
            if (sa != null && forge.ai.ComputerUtil.playNoStack(ctl, sa, ctl.getGame(), false)) {
                REGENERATED.incrementAndGet();
            }
        }
    }

    /*
     * Only a card holding an activated Regenerate ability can answer (ZoneCarriers REGENERATORS), so regenerationFor
     * reads those -- in battlefield order, since the first payable one is used -- instead of rebuilding every permanent's
     * ability list for each dying creature, and a targeted one's target is tested on the dying creature itself (a
     * creature in play is in the battlefield list it filtered).
     */

    static boolean regenCarrier(Card c) {
        for (final forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
            if (sa.isActivatedAbility() && sa.getApi() == forge.game.ability.ApiType.Regenerate) {
                return true;
            }
        }
        return false;
    }

    private static Iterable<Card> regenSources(Player ctl) {
        final List<Card> cs = AiScans.carriers(ctl, ZoneType.Battlefield, ZoneCarriers.REGENERATORS);
        if (cs.size() <= 1) {
            return cs;
        }
        final List<Card> sorted = new ArrayList<>(cs);
        final forge.game.card.CardCollectionView order = ctl.getCardsIn(ZoneType.Battlefield);
        sorted.sort(java.util.Comparator.comparingInt(order::indexOf));
        return sorted;
    }

    /** A payable regeneration ability its controller has that covers {@code card} (ComputerUtil.canRegenerate's search),
     *  targeted at it where it targets; null if none. */
    static forge.game.spellability.SpellAbility regenerationFor(Player ctl, Card card) {
        for (Card c : regenSources(ctl)) {
            for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
                if (!sa.isActivatedAbility() || sa.getApi() != forge.game.ability.ApiType.Regenerate) {
                    continue;
                }
                sa.setActivatingPlayer(ctl);
                if (!(sa.canPlay() && forge.ai.ComputerUtilCost.canPayCost(sa, ctl, false))) {
                    continue;
                }
                final forge.game.spellability.TargetRestrictions tgt = sa.getTargetRestrictions();
                if (tgt != null) {
                    if (card.isInPlay() && !card.isPhasedOut()
                            && card.isValid(tgt.getValidTgts(), ctl, sa.getHostCard(), sa)) {
                        sa.resetTargets();
                        sa.getTargets().add(card);
                        return sa;
                    }
                } else if (forge.game.ability.AbilityUtils.getDefinedCards(sa.getHostCard(), sa.getParam("Defined"), sa)
                        .contains(card)) {
                    return sa;
                }
            }
        }
        return null;
    }

    static final AtomicLong TRACE_N = new AtomicLong();
    static final AtomicLong TRACE_DEATHS = new AtomicLong();
    static final AtomicLong TRACE_LIFE = new AtomicLong();
    static final AtomicLong TRACE_MIS_PUMPABLE = new AtomicLong();
    static final AtomicLong TRACE_MIS_OTHER = new AtomicLong();
    static final AtomicLong TRACE_MIS_PT = new AtomicLong();
    static final AtomicLong TRACE_MIS_MULTI = new AtomicLong();
    static final AtomicLong TRACE_MIS_REST = new AtomicLong();
    static final AtomicLong TRACE_WALKER = new AtomicLong();
    static final AtomicLong TRACE_WALKER_DIFF = new AtomicLong();
    private static final AtomicLong TRACE_PT_PRINTED = new AtomicLong();
    private static final java.util.concurrent.ConcurrentHashMap<String, Long> TRACE_BY_CAT =
            new java.util.concurrent.ConcurrentHashMap<>();
    private static final AtomicLong TRACE_PRINTED = new AtomicLong();

    /**
     * CONTROL TRACE: a plain outcome, where the overlay should be exact, compared on the two facts it predicts --
     * who dies and every life total -- against what the copy actually did. Mismatches are counted, and the first
     * few printed with the board, the declarations and the copy's own game log for the resolution, so a difference
     * can be read as a missed trigger, a copy defect or a prediction error.
     */
    private static void traceControl(Game live, Game copy, CombatOverlay predicted, List<Card> attackers,
                                     List<Card[]> plan, int log0, String ptDiff) {
        TRACE_N.incrementAndGet();
        final Set<Integer> liveBf = new HashSet<>();
        for (Card c : live.getCardsIn(ZoneType.Battlefield)) {
            liveBf.add(c.getId());
        }
        final Set<Integer> copyBf = new HashSet<>();
        for (Card c : copy.getCardsIn(ZoneType.Battlefield)) {
            copyBf.add(c.getId());
        }
        final Set<Integer> died = new java.util.TreeSet<>(liveBf);
        died.removeAll(copyBf);
        final Set<Integer> predictedDied = new java.util.TreeSet<>(predicted.gone);
        final StringBuilder lifeP = new StringBuilder();
        final StringBuilder lifeA = new StringBuilder();
        boolean lifeDiff = false;
        for (Player p : live.getPlayers()) {
            final int pl = predicted.life.getOrDefault(p, p.getLife());
            int al = -999;
            for (Player q : copy.getPlayers()) {
                if (q.getId() == p.getId()) {
                    al = q.getLife();
                }
            }
            lifeP.append(p.getId()).append(':').append(pl).append(' ');
            lifeA.append(p.getId()).append(':').append(al).append(' ');
            lifeDiff |= pl != al;
        }
        final boolean deathDiff = !died.equals(predictedDied);
        if (deathDiff) {
            TRACE_DEATHS.incrementAndGet();
        }
        // Planeswalkers the overlay or the engine removed: the check that combat damage on a planeswalker (an attacker
        // sent at it, or one of theirs on ours) is taken off it alike by both.
        boolean walker = false;
        for (int id : died) {
            final Card c = live.findById(id);
            walker |= c != null && c.isPlaneswalker();
        }
        for (int id : predictedDied) {
            final Card c = live.findById(id);
            walker |= c != null && c.isPlaneswalker();
        }
        if (walker) {
            TRACE_WALKER.incrementAndGet();
            if (deathDiff || lifeDiff) {
                TRACE_WALKER_DIFF.incrementAndGet();
            }
        }
        if (lifeDiff) {
            TRACE_LIFE.incrementAndGet();
        }
        // Forge's predictor counts pumps a participant COULD activate (a sac outlet, firebreathing); the copy
        // gives nobody priority, so none happen. Split mismatches on that, and print only the rest.
        boolean pumpable = false;
        final List<Card> parts = new ArrayList<>(attackers);
        for (Card[] pr : plan) {
            parts.add(pr[1]);
        }
        for (Card c : parts) {
            for (forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
                if (sa != null && sa.isActivatedAbility() && !sa.isManaAbility()) {
                    pumpable = true;
                }
            }
        }
        // Double blocks: the overlay asks Forge's predictor about each blocker ALONE, which can call every blocker
        // dead when the attacker's damage only covers some of them.
        boolean multiBlock = false;
        final Map<Integer, Integer> nb = new HashMap<>();
        for (Card[] pr : plan) {
            multiBlock |= nb.merge(pr[0].getId(), 1, Integer::sum) > 1;
        }
        if (deathDiff || lifeDiff) {
            (pumpable ? TRACE_MIS_PUMPABLE : TRACE_MIS_OTHER).incrementAndGet();
            if (!ptDiff.isEmpty()) {
                TRACE_MIS_PT.incrementAndGet();
            } else if (multiBlock) {
                TRACE_MIS_MULTI.incrementAndGet();
            } else if (!pumpable) {
                TRACE_MIS_REST.incrementAndGet();
            }
        }
        final String cat = !ptDiff.isEmpty() ? "PT" : multiBlock ? "MULTI" : pumpable ? "ACTIVATED" : "REST";
        if ((deathDiff || lifeDiff) && TRACE_BY_CAT.merge(cat, 1L, Long::sum) <= 12) {
            System.out.print("[" + cat + "] ");
            final StringBuilder sb = new StringBuilder("ROLL TRACE turn ").append(live.getPhaseHandler().getTurn())
                    .append(" phase ").append(live.getPhaseHandler().getPhase()).append('\n');
            sb.append("  attackers:");
            for (Card a : attackers) {
                sb.append(' ').append(a.getName()).append('#').append(a.getId()).append(' ').append(a.getNetPower())
                        .append('/').append(a.getNetToughness());
            }
            sb.append("\n  blocks:");
            for (Card[] pr : plan) {
                sb.append(' ').append(pr[1].getName()).append('#').append(pr[1].getId()).append(' ')
                        .append(pr[1].getNetPower()).append('/').append(pr[1].getNetToughness()).append(" blocks #")
                        .append(pr[0].getId());
            }
            if (!ptDiff.isEmpty()) {
                sb.append("\n  P/T live vs copy before combat:").append(ptDiff);
                for (Card a : attackers) {
                    sb.append("\n    LIVE ").append(a.getName()).append(" base ").append(a.getBasePower()).append('/')
                            .append(a.getBaseToughness()).append(" boosts ").append(a.getPTBoostTable())
                            .append(" counters ").append(a.getCounters());
                    final Card c = copy.findById(a.getId());
                    if (c != null) {
                        sb.append("\n    COPY ").append(c.getName()).append(" base ").append(c.getBasePower()).append('/')
                                .append(c.getBaseToughness()).append(" boosts ").append(c.getPTBoostTable())
                                .append(" counters ").append(c.getCounters());
                    }
                }
                sb.append("\n    live statics on board:");
                for (Card c : live.getCardsIn(ZoneType.Battlefield)) {
                    for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                        if ("Continuous".equals(st.getParam("Mode"))) {
                            sb.append(' ').append(c.getName()).append('[').append(st.getParam("Affected")).append(' ')
                                    .append(st.getParam("AddPower")).append('/').append(st.getParam("AddToughness"))
                                    .append(']');
                        }
                    }
                }
                sb.append("\n    live command zone:");
                for (Card c : live.getCardsIn(ZoneType.Command)) {
                    sb.append(' ').append(c.getName());
                }
                sb.append("\n    copy command zone:");
                for (Card c : copy.getCardsIn(ZoneType.Command)) {
                    sb.append(' ').append(c.getName());
                }
            }
            final Set<Integer> ids = new java.util.TreeSet<>(predictedDied);
            for (Card c : parts) {
                ids.add(c.getId());
            }
            for (int id : ids) {
                final Card l = live.findById(id);
                final Card c = copy.findById(id);
                sb.append("\n    #").append(id).append(" LIVE ").append(describe(l)).append("\n        COPY ").append(describe(c));
            }
            sb.append("\n  predicted dies ").append(predictedDied).append(" life ").append(lifeP)
                    .append("\n  actual    dies ").append(died).append(" life ").append(lifeA).append('\n');
            final List<forge.game.GameLogEntry> all = copy.getGameLog().getAllEntries();
            final int added = all.size() - log0;
            // getAllEntries is chronological: the resolution's entries are the LAST `added`.
            for (int i = Math.max(log0, all.size() - 30); i < all.size(); i++) {
                sb.append("    log: ").append(all.get(i).message()).append('\n');
            }
            if (added <= 0) {
                sb.append("    (the copy logged nothing)\n");
            }
            final List<forge.game.GameLogEntry> liveLog = live.getGameLog().getAllEntries();
            for (int i = Math.min(liveLog.size(), 14) - 1; i >= 0; i--) {
                sb.append("    LIVE log: ").append(liveLog.get(i).message()).append('\n');
            }
            System.out.print(sb);
        }
    }

    private static String describe(Card c) {
        if (c == null) {
            return "(absent)";
        }
        final StringBuilder s = new StringBuilder(c.getName()).append(' ')
                .append(c.getZone() == null ? "?" : c.getZone().getZoneType())
                .append(" ctl=").append(c.getController() == null ? "?" : c.getController().getId())
                .append(" own=").append(c.getOwner() == null ? "?" : c.getOwner().getId())
                .append(' ').append(c.getNetPower()).append('/').append(c.getNetToughness())
                .append(" tapped=").append(c.isTapped()).append(" sick=").append(c.isSick())
                .append(" phasedOut=").append(c.isPhasedOut());
        try {
            if (c.isCreature()) {
                s.append(" canAttack=").append(forge.game.combat.CombatUtil.canAttack(c))
                        .append(" canBlock=").append(forge.game.combat.CombatUtil.canBlock(c, true));
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatRollout.describe", e);
            s.append(" canX threw ").append(e);
        }
        if (c.getAttachedTo() != null) {
            s.append(" attachedTo=#").append(c.getAttachedTo().getId());
        }
        if (c.hasCardAttachments()) {
            s.append(" attachments=");
            for (Card a : c.getAttachedCards()) {
                s.append('#').append(a.getId()).append(a.getName()).append(' ');
            }
        }
        s.append(" kw=");
        for (forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            s.append('[').append(k.getOriginal()).append(']');
        }
        s.append(" hidden=").append(c.getHiddenExtrinsicKeywords());
        return s.toString();
    }

    static final AtomicLong BOOST_PRE = new AtomicLong();
    static final AtomicLong BOOST_POST = new AtomicLong();
    static final AtomicLong BOOST_N = new AtomicLong();

    /**
     * Battlefield cards whose TEMPORARY P/T boosts (static id 0: a resolved pump such as Giant Growth or Overrun)
     * differ between the live game and the copy. Static-sourced entries are excluded: their keys can legitimately
     * differ.
     */
    private static int boostMismatches(Game live, Game copy) {
        int n = 0;
        for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
            final Card c = copy.findById(l.getId());
            if (c == null || !l.getPTBoostTable().column(0L).equals(c.getPTBoostTable().column(0L))) {
                n++;
            }
        }
        return n;
    }

    /**
     * Hidden keywords the live card carries and the copy still lacks -- Sleep's "doesn't untap during your next untap
     * step" is one, and it is exactly the kind of effect the rollout must see. Only the missing ones are added, so a
     * static-granted keyword the copy already holds is not doubled.
     */
    private static void restoreHiddenKeywords(Game live, Game copy) {
        for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
            final Card c = copy.findById(l.getId());
            if (c == null) {
                continue;
            }
            final List<String> have = new ArrayList<>();
            c.getHiddenExtrinsicKeywords().forEach(have::add);
            final List<String> missing = new ArrayList<>();
            for (String k : l.getHiddenExtrinsicKeywords()) {
                if (!have.remove(k)) {
                    missing.add(k);
                }
            }
            if (!missing.isEmpty()) {
                c.addHiddenExtrinsicKeywords(copy.getNextTimestamp(), 0L, missing);
                RepIndex.touchCard(c);
                HIDDEN_RESTORED.addAndGet(missing.size());
            }
        }
    }

    static final AtomicLong HIDDEN_RESTORED = new AtomicLong();
    static final AtomicLong BLOCK_ILLEGAL = new AtomicLong();
    /** Set by the last {@link #roll} on this thread when it ruled its response out; read before anything records it. */
    static final ThreadLocal<boolean[]> LAST_ILLEGAL = ThreadLocal.withInitial(() -> new boolean[1]);
    /** Every planned block the copy refused, by blocker, attacker, why, and the gate that sent the outcome here. */
    static final java.util.concurrent.ConcurrentHashMap<String, Long> ILLEGAL_BY = new java.util.concurrent.ConcurrentHashMap<>();
    /** Outcomes whose rollout played their side of the trick game's line (trickTheirs) on the copy. */
    static final AtomicLong THEIR_TRICK_SETS = new AtomicLong();
    /** -Daz.trace=fidcause: combats printed for the cause (MEASUREMENT). */
    static final AtomicLong FID_CAUSE_LOGS = new AtomicLong();
    static final AtomicLong TRICKS_ON_COPY = new AtomicLong();
    private static final AtomicLong COPY_TAPPED_PRINTED = new AtomicLong();

    /**
     * *** A TRICK SET, CAST ON THE COPY AFTER BLOCKS (CombatSolver.outcomeOfT). *** A set the solver's trick game
     * chose for this outcome -- ours, then their answer, so the copy plays the line the overlay valued on both sides --
     * each action played as itself on the copy by {@code me}, its caster: the copy's own spell or ability, the copy's
     * target, its cost paid from the caster's sources and its effect resolved by the engine (ComputerUtil.playNoStack,
     * as regeneration is played here) -- before the damage. A spell's card then goes to its owner's graveyard, as the
     * stack would put it, and state-based actions run so what the tricks killed is gone before damage. An action that
     * cannot be played that way (a counterspell with nothing to counter, a creature cast at instant speed, a card the
     * copy does not have) throws: the rollout fails and the outcome keeps its leaf's value, tricks included.
     */
    /** Whether every card {@code plan} taps is among {@code free} on the copy. */
    private static boolean freeFor(ManaPlans.Commitment plan, java.util.Set<Integer> free) {
        for (int id : plan.cardIds) {
            if (!free.contains(id)) {
                return false;
            }
        }
        for (int id : plan.convokeIds) {
            if (!free.contains(id)) {
                return false;
            }
        }
        return true;
    }

    private static void playTricks(CombatTricks.Sel s, java.util.function.Function<forge.game.GameObject,
            forge.game.GameObject> find, Player me) {
        playTricks(s, find, me, false);
    }

    /** Tricks whose targets the other side's set, resolved first, removed (CombatTricks, the stack order): paid, no effect. */
    static final AtomicLong FIZZLE_PAID = new AtomicLong();

    /**
     * A trick cast and left without its target by the other side's set resolving first: its card from hand goes to the
     * graveyard, the sources its kept plans name are tapped, its host tapped or sacrificed as its cost says. It does
     * nothing else.
     */
    private static void payFizzled(CombatTricks.Sel s, CombatTricks.Tpl t, Card host, Player me) {
        final Game g = me.getGame();
        final List<ManaPlans.Commitment> planned = s.plans.get(t);
        if (planned != null) {
            for (ManaPlans.Commitment c : planned) {
                if (c == null) {
                    continue;                                  // an activation with nothing to pay (CombatTricks)
                }
                for (int[] ids : new int[][]{c.cardIds, c.convokeIds}) {
                    for (int id : ids) {
                        final Card x = g.findById(id);
                        if (x != null && !x.isTapped()) {
                            x.tap(true, null, me);
                        }
                    }
                }
            }
        }
        if (t.tapsHost && !host.isTapped()) {
            host.tap(true, null, me);
        }
        if (t.sacsHost || (t.fromHand && host.isInZone(ZoneType.Hand))) {
            g.getAction().moveToGraveyard(host, null);
        }
        FIZZLE_PAID.incrementAndGet();
    }

    static final AtomicLong MODE_CHAINED = new AtomicLong();

    /**
     * The creatures the plan feeds {@code t}'s sacrifice cost (CombatTricks.sacrificedBy), on the copy, staged for the
     * copy's payment (CostSolver.CopyCostDecision) as NetAgent.stageFodder stages them live: an amount read off the
     * fodder (Fling's damage is its power) is the plan's only if the copy sacrifices the same creature.
     */
    private static void stageCopyFodder(CombatTricks.Sel s, CombatTricks.Tpl t, forge.game.spellability.SpellAbility csa,
                                        java.util.function.Function<forge.game.GameObject, forge.game.GameObject> find) {
        final List<Card> taken = CombatTricks.sacrificedBy(s, t);
        if (taken.isEmpty() || csa.getPayCosts() == null) {
            return;
        }
        for (forge.game.cost.CostPart part : csa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostSacrifice cs && !cs.payCostFromSource()) {
                final forge.game.card.CardCollection onCopy = new forge.game.card.CardCollection();
                for (Card c : taken) {
                    if (find.apply(c) instanceof Card cc) {
                        onCopy.add(cc);
                    }
                }
                if (onCopy.size() == taken.size()) {
                    CostSolver.STAGED.get().put(CostSolver.stageKey(csa, part), onCopy);
                }
                return;
            }
        }
    }

    /**
     * *** A TRICK ON A COPY IS PAID BY ITS PLAN, NOT SCREENED BY FORGE'S AI. *** ComputerUtil.playNoStack first asks
     * Forge AI's own affordability check (ComputerUtilCost.canPayCost), which applies the AI's payment rules: Gut Shot's
     * Phyrexian pip is paid with life only when its damage is fatal, so a trick our plan pays with 2 life was refused
     * before the plan was consulted. What remains is the patched playNoStack's body as it is (patch-src ComputerUtil):
     * a spell moved to the stack with its extra keyword costs, every cost paid through CostPayment by the bridge's cost
     * decider (CostSolver.forPayment: a copy's sacrifice as the live seat pays it), the copy's controller paying the
     * mana by the staged plan, its life pips included (RolloutController.payManaCost), a missing division filled, and
     * the ability resolved. A cost nothing can pay still fails, at the payment.
     */
    /**
     * The second half of a granted bounce (Retraction Helix), on the copy: the ability the spell just gave the helper,
     * activated at the victim, its tap the only cost. The granted ability is told from the helper's own by the
     * description it was built with.
     */
    private static void activateGranted(CombatTricks.Tpl t, java.util.function.Function<forge.game.GameObject,
            forge.game.GameObject> find, Player me, Game g) {
        final Object hc = find.apply(t.helper);
        final Object vc = find.apply(t.target);
        if (!(hc instanceof Card helper) || !(vc instanceof Card victim)) {
            throw new IllegalStateException("granted ability's creature or target missing on the copy: " + t.describe());
        }
        forge.game.spellability.SpellAbility ab = null;
        for (forge.game.spellability.SpellAbility x : helper.getSpellAbilities()) {
            if (x.isActivatedAbility() && CombatTricks.tapBounce(x)
                    && String.valueOf(x.getDescription()).equals(String.valueOf(t.granted.getDescription()))) {
                ab = x;
            }
        }
        if (ab == null) {
            throw new IllegalStateException("granted ability not on the copy's creature: " + t.describe());
        }
        ab.setActivatingPlayer(me);
        ExternalController.resetAllTargets(ab);
        ab.getTargets().add(victim);
        if (!playPaid(me, ab, g)) {
            throw new IllegalStateException("granted ability not playable on the copy: " + t.describe());
        }
        GRANTED_ON_COPY.incrementAndGet();
    }

    static final AtomicLong GRANTED_ON_COPY = new AtomicLong();

    static boolean playPaid(Player ai, forge.game.spellability.SpellAbility sa, Game game) {
        final Card source = sa.getHostCard();
        if (sa.isSpell() && !source.isCopiedSpell()) {
            sa.setHostCard(game.getAction().moveToStack(source, sa));
            sa = forge.game.GameActionUtil.addExtraKeywordCost(sa);
        }
        final forge.game.cost.CostPayment pay = new forge.game.cost.CostPayment(sa.getPayCosts(), sa);
        if (pay.payComputerCosts(CostSolver.forPayment(ai, sa, false, false))) {
            forge.ai.ComputerUtil.azFillMissingDivision(sa);
            forge.game.ability.AbilityUtils.resolve(sa);
            return true;
        }
        return false;
    }

    /**
     * *** A CHARM PLAYED ON A COPY CARRIES ITS MODE. *** ComputerUtil.playNoStack pays and resolves; it never makes the
     * modal choice (only a cast through the stack does, CharmEffect.makeChoices), so a charm played there resolved with
     * no mode and did nothing. The plan's mode is chained onto the charm the way that choice chains it, and the chained
     * link is returned: it is what takes the target.
     */
    private static forge.game.spellability.SpellAbility chainMode(forge.game.spellability.SpellAbility charm,
                                                                 forge.game.spellability.SpellAbility mode) {
        return chainMode(charm, String.valueOf(mode.getDescription()));
    }

    /** {@link #chainMode}, the mode named by its description (TargetSearch.pickMode's forced mode). */
    static forge.game.spellability.SpellAbility chainMode(forge.game.spellability.SpellAbility charm, String modeText) {
        forge.game.spellability.AbilitySub want = null;
        for (forge.game.spellability.AbilitySub o : forge.game.ability.effects.CharmEffect.makePossibleOptions(charm)) {
            if (String.valueOf(o.getDescription()).equals(modeText)) {
                want = o;
                break;
            }
        }
        if (want == null) {
            throw new IllegalStateException("charm mode not on the copy: " + modeText);
        }
        charm.setSubAbility(null);
        forge.game.ability.effects.CharmEffect.chainAbilities(charm, new ArrayList<>(List.of(want)));
        MODE_CHAINED.incrementAndGet();
        return charm.getSubAbility();
    }

    static final java.util.concurrent.atomic.AtomicLong STAGED_SACRIFICES = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** THE FODDER THE SEARCH VALUED IS THE FODDER THE COPY PAYS. *** Each attacker's sacrifice attack trigger
     * (CombatSolver.attackTriggerSac) in {@code sac} (attacker id to fodder id, live ids) staged for the copy's payment
     * of that cost (CostSolver.STAGED, read by RolloutController.CopyCostDecision), keyed by the copy's host and part.
     */
    static void stageSacrifices(java.util.Map<Integer, Integer> sac, java.util.function.Function<forge.game.GameObject,
            forge.game.GameObject> find, List<Card> attackers) {
        for (Card a : attackers) {
            final Integer f = sac.get(a.getId());
            if (f == null || !(find.apply(a) instanceof Card ca)) {
                continue;
            }
            final Card live = a.getGame().findById(f);
            final CombatSolver.SacTrigger st = CombatSolver.attackTriggerSac(ca);
            if (live == null || st == null || !(find.apply(live) instanceof Card cf)) {
                continue;
            }
            CostSolver.STAGED.get().put(CostSolver.stageKey(st.sa(), st.part()),
                    new forge.game.card.CardCollection(List.of(cf)));
            STAGED_SACRIFICES.incrementAndGet();
        }
    }

    /** {@link #playTricks}; {@code answered}: a trick whose target is gone was cast and fizzled, so it is paid. Also
     *  plays an opponent's answer on a target search's copy (TargetSearch.pwPick). */
    static void playTricks(CombatTricks.Sel s, java.util.function.Function<forge.game.GameObject,
            forge.game.GameObject> find, Player me, boolean answered) {
        final Game g = me.getGame();
        // *** EACH ACTIVATION PAYS BY THE PLAN THE SEARCH PRICED, IN THE SET'S ORDER. *** The search paid the set once
        // (CombatTricks.payInto: the judge's plan per activation, its sources then spoken for) and kept those plans on
        // the set; the copy floats them as they are and ranks nothing. Only that activation's own mana floats before
        // it, so Forge's payment never takes a source a later activation was planned on.
        // what the copy has free: a source tapped there before the set is played (an attack trigger paid around the
        // held set) is not, whatever the live board said
        final java.util.Set<Integer> free = new java.util.HashSet<>();
        for (CombatTricks.Source x : CombatTricks.sources(me, java.util.Set.of())) {
            free.add(x.card().getId());
        }
        final ExternalController judge = CombatTricks.judge(me);
        final boolean azTrace = TRICK_TRACE && s.paidBy != null && !s.paidBy.isEmpty();
        if (azTrace) {
            System.out.println("  [tricks-begin] game " + g.getId() + " " + g.getPhaseHandler().getPhase() + " " + s.describe() + " | " + copyTapState(s.paidBy, find) + " | "
                    + SelfPlay.GAME_LABEL.get());
        }
        for (int i = 0; i < s.tpls.size(); i++) {
            final CombatTricks.Tpl t = s.tpls.get(i);
            if (CombatTricks.sameCast(s, i)) {
                continue;                                  // a further target of a cast already made with it
            }
            if (t.kind == CombatTricks.COUNTER || (t.kind == CombatTricks.CAST && !CombatTricks.fetchesLand(t))) {
                // a land fetched for its landfall is a board ability, played as any other: the copy's engine fetches
                // the land and resolves the landfall it triggers
                throw new IllegalStateException("trick not playable on the copy: " + t.describe());
            }
            final Card host = (Card) find.apply(t.host);
            if (host == null) {
                throw new IllegalStateException("trick host missing on the copy: " + t.describe());
            }
            // a kicked variant is found by its base, and cast with its kicker added below
            final forge.game.spellability.SpellAbility base = CombatTricks.baseOf(t.sa);
            int at = -1;
            int k = 0;
            for (forge.game.spellability.SpellAbility x : t.host.getSpellAbilities()) {
                if (x == base) {
                    at = k;
                }
                k++;
            }
            forge.game.spellability.SpellAbility csa0 = null;
            k = 0;
            for (forge.game.spellability.SpellAbility x : host.getSpellAbilities()) {
                if (k++ == at) {
                    csa0 = x;
                }
            }
            if (csa0 == null || !String.valueOf(csa0.getDescription()).equals(String.valueOf(base.getDescription()))) {
                throw new IllegalStateException("trick ability not matched on the copy: " + t.describe());
            }
            // *** A TRICK WHOSE TARGET IS GONE IS NOT CAST. *** The set was chosen on the board before the attack's own
            // triggers resolved on the copy; Silumgar's -1/-1 killed the Insect a Hero's Downfall was aimed at. Live, the
            // after-block responses are decided once those triggers have resolved, so nobody casts removal at a creature
            // already dead: the rest of the set is played and the trick is not.
            if (t.target != null && t.target.isInPlay()) {
                final Object tg0 = find.apply(t.target);
                if (!(tg0 instanceof Card tgc) || !tgc.isInPlay()) {
                    TRICK_TARGET_GONE.incrementAndGet();
                    if (answered) {
                        payFizzled(s, t, host, me);
                    }
                    continue;
                }
            }
            final List<ManaPlans.Commitment> planned = s.plans.get(t);
            for (int n = 0; n < s.counts.get(i); n++) {
                csa0.setActivatingPlayer(me);
                final forge.game.spellability.SpellAbility csa = CombatTricks.kickedOnCopy(csa0, t.sa);
                csa.setActivatingPlayer(me);
                ExternalController.resetAllTargets(csa);
                if (t.x >= 0) {
                    csa.setXManaCostPaid(t.x);                 // the X its cost and amounts were modelled at
                }
                // the link that takes the target: the ability itself, or the charm mode the plan chose,
                // chained onto the charm here, or the first later link that targets (Wild Slash)
                forge.game.spellability.SpellAbility tcsa = csa;
                if (t.mode != null && csa.getApi() == forge.game.ability.ApiType.Charm) {
                    tcsa = chainMode(csa, t.mode);
                } else {
                    tcsa = CombatTricks.targetingLink(csa);
                }
                if (t.kind == CombatTricks.REDIRECT) {
                    // its target is on its Effect link; the source is chosen as it resolves, by the copy's controller
                    final forge.game.spellability.SpellAbility tl = CombatTricks.redirectTargeting(csa);
                    if (tl != null) {
                        ExternalController.resetAllTargets(tl);
                        if (t.face != null) {
                            tl.getTargets().add((Player) find.apply(t.face));
                        } else if (t.target != null && find.apply(t.target) instanceof Card rt) {
                            tl.getTargets().add(rt);
                        }
                    }
                } else if (t.kind == CombatTricks.FIGHT && t.source != null) {
                    // the fighter on the first targeting link, the victim on the fight link after it (as a fight option's
                    // cast takes them: ExternalController.applyOptionTargets)
                    final Object fc = find.apply(t.source);
                    final Object vc = find.apply(t.target);
                    if (!(fc instanceof Card) || !(vc instanceof Card)) {
                        throw new IllegalStateException("fighter or victim missing on the copy: " + t.describe());
                    }
                    tcsa.getTargets().add((Card) fc);
                    forge.game.spellability.SpellAbility vl = null;
                    for (forge.game.spellability.SpellAbility x = tcsa.getSubAbility(); x != null; x = x.getSubAbility()) {
                        if (x.usesTargeting()) {
                            vl = x;
                            break;
                        }
                    }
                    if (vl == null) {
                        throw new IllegalStateException("fight link not on the copy: " + t.describe());
                    }
                    vl.setActivatingPlayer(me);
                    vl.getTargets().add((Card) vc);
                } else if (t.helper != null) {
                    // a granted bounce (Retraction Helix): the spell's target is the creature it is granted to
                    if (!(find.apply(t.helper) instanceof Card hc) || !hc.isInPlay()) {
                        throw new IllegalStateException("granted ability's creature missing on the copy: " + t.describe());
                    }
                    tcsa.getTargets().add(hc);
                } else if ((t.target != null || t.face != null) && tcsa.usesTargeting()) {
                    // every target of this one cast: its own, and those of the set's further tricks of the same ability
                    for (int j = i; j < s.tpls.size(); j++) {
                        final CombatTricks.Tpl tj = s.tpls.get(j);
                        if (j != i && tj.sa != t.sa) {
                            continue;
                        }
                        if (tj.face != null) {
                            tcsa.getTargets().add((Player) find.apply(tj.face));   // a share at a player (FACE)
                            continue;
                        }
                        if (tj.target == null) {
                            continue;
                        }
                        final Card tg = (Card) find.apply(tj.target);
                        if (tg == null) {
                            throw new IllegalStateException("trick target missing on the copy: " + tj.describe());
                        }
                        tcsa.getTargets().add(tg);
                    }
                }
                ManaPlans.Commitment plan = planned != null && n < planned.size() ? planned.get(n) : null;
                if (plan == null) {
                    final forge.card.mana.ManaCost due = t.x >= 0 ? ManaPlans.manaDue(csa, me) : null;
                    if (judge != null && judge.needsPayment(csa, me, due)) {
                        Failures.fail("CombatRollout.trickNoPlan", "a planned trick that pays has no plan kept on its "
                                + "set: Forge's payment pays it");
                    }
                } else if (!freeFor(plan, free)) {
                    Failures.fail("CombatRollout.trickPlanTaken", "a kept trick plan's source is tapped on the copy: "
                            + "Forge's payment pays it");
                    if (TRICK_DUMPED.add("taken " + t.describe()) && TRICK_DUMPED.size() <= 60) {
                        System.out.println("  [trick-plan-taken] " + t.describe() + " activation " + (n + 1) + " | plan "
                                + java.util.Arrays.toString(plan.cardIds) + " convoke "
                                + java.util.Arrays.toString(plan.convokeIds) + " | free " + free + " | set "
                                + s.describe() + " | " + SelfPlay.GAME_LABEL.get());
                    }
                    plan = null;
                }
                if (plan != null) {
                    for (int id : plan.cardIds) {
                        free.remove(id);
                    }
                    for (int id : plan.convokeIds) {
                        free.remove(id);
                    }
                    RolloutController.COPY_PLAN.set(plan);
                    RolloutController.COPY_TAPS.set(plan.convokeIds);
                    if (plan.cardIds.length > 0 && !PaymentExecutor.floatPlan(g, me, plan)) {
                        Failures.fail("CombatRollout.trickFloat", "a planned trick's plan did not float on the copy: "
                                + PaymentExecutor.FLOAT_FAIL.get());
                    }
                }
                if (t.fodder != null) {
                    stageCopyFodder(s, t, csa, find);
                }
                final boolean played;
                final byte colour = CombatTricks.chosenProtection(t);
                if (colour != 0) {
                    RolloutController.FORCED_COLOR.set(colour);   // the protection the search modelled, not Forge's pick
                }
                if (t.mode != null) {
                    RolloutController.FORCED_MODE.set(t.mode.getDescription());   // the mode the search modelled
                }
                // a trick cast for its enters trigger: the trigger's target is the creature the search pumped
                if (t.etb != null && t.target != null && find.apply(t.host) instanceof Card eh
                        && find.apply(t.target) instanceof Card et) {
                    RolloutController.ETB_TARGETS.set(java.util.Map.of(eh.getId(), et.getId()));
                }
                try {
                    played = playPaid(me, csa, g);
                } finally {
                    RolloutController.ETB_TARGETS.remove();
                    RolloutController.COPY_PLAN.remove();
                    RolloutController.COPY_TAPS.remove();
                    RolloutController.FORCED_COLOR.remove();
                    RolloutController.FORCED_MODE.remove();
                }
                if (!played) {
                    if (TRICK_DUMPED.add("unpayable " + t.describe()) && TRICK_DUMPED.size() <= 60) {
                        System.out.println("  [trick-unpayable] " + t.describe() + " activation " + (n + 1) + " of "
                                + s.counts.get(i) + " | cost " + csa.getPayCosts() + " | x " + t.x + " due on the copy "
                                + ManaPlans.manaDue(csa, me) + " due as planned " + (t.x >= 0
                                        ? CombatTricks.dueAtX(t.sa, t.x) : null) + " | plan " + (plan == null ? "none"
                                        : java.util.Arrays.toString(plan.cardIds)) + " | pool "
                                + java.util.Arrays.toString(ManaPlans.poolCounts(me)) + " | sources "
                                + ManaPlans.describeSources(ManaPlans.payableSources(me)) + " | set " + s.describe() + " | live solver sources " + s.paidBy
                                + " | those on the copy: " + copyTapState(s.paidBy, find) + " | life " + me.getLife()
                                + " | canPlay " + csa.canPlay() + " restrictions " + csa.getRestrictions().canPlay(csa.getHostCard(), csa)
                                + " activations this turn " + csa.getActivationsThisTurn() + " | Forge can pay "
                                + forge.ai.ComputerUtilMana.canPayManaCost(csa, me, 0, false) + " | " + SelfPlay.GAME_LABEL.get());
                    }
                    throw new IllegalStateException("trick not payable on the copy: " + t.describe());
                }
                if (azTrace) {
                    System.out.println("  [trick-paid] game " + g.getId() + " " + t.describe() + " #" + (n + 1) + " | " + copyTapState(s.paidBy, find)
                            + " pool " + java.util.Arrays.toString(ManaPlans.poolCounts(me)));
                }
                final Card h = csa.getHostCard();
                if (csa.isSpell() && h != null && h.isInZone(ZoneType.Stack)) {
                    g.getAction().moveToGraveyard(h, null);
                }
                if (t.helper != null) {
                    activateGranted(t, find, me, g);
                }
            }
            TRICKS_ON_COPY.incrementAndGet();
        }
        g.getAction().checkStateEffects(true);
    }

    /** [stage][layer]: stage 0 after makeCopy, 1 after the hidden keywords are restored; layers below. */
    static final java.util.concurrent.atomic.AtomicLongArray LAYER_MIS = new java.util.concurrent.atomic.AtomicLongArray(2 * 5);
    static final AtomicLong LAYER_N = new AtomicLong();
    private static final String[] LAYERS = {"setPT(0)", "keywords(0)", "type line", "net P/T", "name"};

    /** Battlefield cards whose NON-static (static id 0) effect layers, type line, net P/T or name differ from live. */
    private static void layerMismatches(Game live, Game copy, int stage) {
        if (stage == 0) {
            LAYER_N.incrementAndGet();
        }
        for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
            final Card c = copy.findById(l.getId());
            if (c == null) {
                continue;
            }
            if (!l.getSetPTTable().column(0L).equals(c.getSetPTTable().column(0L))) {
                LAYER_MIS.incrementAndGet(stage * 5);
            }
            if (!String.valueOf(l.getChangedCardKeywords().column(0L)).equals(String.valueOf(c.getChangedCardKeywords().column(0L)))) {
                LAYER_MIS.incrementAndGet(stage * 5 + 1);
            }
            if (!String.valueOf(l.getType()).equals(String.valueOf(c.getType()))) {
                LAYER_MIS.incrementAndGet(stage * 5 + 2);
            }
            if (l.getNetPower() != c.getNetPower() || l.getNetToughness() != c.getNetToughness()) {
                LAYER_MIS.incrementAndGet(stage * 5 + 3);
            }
            if (!l.getName().equals(c.getName())) {
                LAYER_MIS.incrementAndGet(stage * 5 + 4);
            }
        }
    }
    /** Control mode: which cards (and trigger) make the board-watcher rule fire, per declaration. */
    static final java.util.concurrent.ConcurrentHashMap<String, Long> WATCHERS =
            new java.util.concurrent.ConcurrentHashMap<>();

    private static String detail(Card c) {
        return String.format("%s#%d net %d/%d base %d/%d state=%s faceDown=%s types=%s zone=%s setPT=%s cdPT=%s boosts=%s "
                        + "tempBoost=%d/%d counters=%s paper=%s",
                c.getName(), c.getId(), c.getNetPower(), c.getNetToughness(), c.getBasePower(), c.getBaseToughness(),
                c.getCurrentStateName(), c.isFaceDown(), c.getType(), c.getZone() == null ? null : c.getZone().getZoneType(),
                c.getSetPTTable(), c.getSetPTCharacterDefiningTable(), c.getPTBoostTable(), c.getTempPowerBoost(),
                c.getTempToughnessBoost(), c.getCounters(), c.getPaperCard() == null ? null : c.getPaperCard().getName());
    }

    /**
     * The player who won the ended copy, or null on a draw. *** READ FROM THE PLAYERS, NEVER BY LOBBY-PLAYER EQUALITY. ***
     * Forge's outcome keys its winner by the REGISTERED lobby player, and LobbyPlayer.equals needs the same class as
     * well as the same name. A seat ForgeHost hands to our agent (the play server's bot, registered as a LobbyPlayerAi)
     * plays as an ExternalLobbyPlayer, so asking the outcome about it never matched: a roll that won scored as a draw,
     * and the solver declined lethal attacks whose value came from a roll.
     */
    private static Player winnerOf(Game copy) {
        for (Player p : copy.getRegisteredPlayers()) {
            if (p.hasWon()) {
                return p;
            }
        }
        return null;
    }

    /**
     * The value of the resolved copy, with any cards WE drew during the combat replaced by the expectation over
     * our library: one valuation per distinct card name left in the library (plus the drawn card itself, which
     * came from it), weighted by copies, each with that card substituted into the drawn card's hand slot through
     * the overlay's hand substitution. One draw is the common case (Scroll Thief); two or more are valued on the
     * sampled draw alone (counted), since their joint expectation grows combinatorially.
     */
    private static Object valueWithDraws(ExternalController ctl, NetAgent agent, Game copy, Player copyMe,
                                         Set<Integer> myLibBefore) {
        final List<Card> hand = new ArrayList<>(copyMe.getCardsIn(ZoneType.Hand));
        final List<Integer> drawnAt = new ArrayList<>();
        for (int i = 0; i < hand.size(); i++) {
            if (myLibBefore.contains(hand.get(i).getId())) {
                drawnAt.add(i);
            }
        }
        if (drawnAt.isEmpty()) {
            return postCombat().apply(() -> agent.valuer().encodeGameForValue(ctl, copy, copyMe));
        }
        if (drawnAt.size() > 1) {
            MULTI_DRAW_SAMPLED.incrementAndGet();
            return postCombat().apply(() -> agent.valuer().encodeGameForValue(ctl, copy, copyMe));
        }
        DRAW_EXPECTATIONS.incrementAndGet();
        final int slot = drawnAt.get(0);
        final Map<String, List<Card>> byName = new HashMap<>();
        byName.computeIfAbsent(hand.get(slot).getName(), k -> new ArrayList<>()).add(hand.get(slot));
        for (Card c : copyMe.getCardsIn(ZoneType.Library)) {
            byName.computeIfAbsent(c.getName(), k -> new ArrayList<>()).add(c);
        }
        // ONE BATCH: each substituted hand is encoded (the library view is recomputed per state, since a
        // different hand is a different library), then the trunk runs once over all of them -- the hand
        // solvers' path, same solver value net and terminal handling as valueOfGame.
        final List<CombatOverlay> outs = new ArrayList<>();
        final List<Integer> weights = new ArrayList<>();
        for (List<Card> copies : byName.values()) {
            final List<Card> h = new ArrayList<>(hand);
            h.set(slot, copies.get(0));
            final CombatOverlay o = postCombat();
            o.hand.put(copyMe, h);
            outs.add(o);
            weights.add(copies.size());
        }
        final int seat = copy.getRegisteredPlayers().indexOf(copyMe);
        final float[] vs = agent.valuer().handValues(copy, seat, outs, "spell");
        DRAW_ENCODES.addAndGet(outs.size());
        if (vs == null) {
            return null;                                     // no solver value net: the overlay value stands
        }
        double sum = 0;
        int weight = 0;
        for (int i = 0; i < vs.length; i++) {
            sum += vs[i] * weights.get(i);
            weight += weights.get(i);
        }
        return weight == 0 ? null : (float) (sum / weight);
    }

    /**
     * An EMPTY overlay (nothing gone, tapped, damaged or changed; phase MAIN2), installed only so the copy is encoded
     * under the same post-combat conventions as the overlay states it is ranked against. The encoder reads
     * can_attack / can_block differently once combat is over (ZoneEncode: attacks are done for the turn); a copy
     * encoded without it read can_attack 1 for every untapped creature, and so differed from every overlay state
     * by a feature the combat did not change.
     */
    private static CombatOverlay postCombat() {
        return new CombatOverlay();
    }

    static final java.util.concurrent.atomic.AtomicLong TRICK_FAIL_DUMPS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong DEFENDER_DUMPS = new java.util.concurrent.atomic.AtomicLong();
    /** The trick failures already printed, by kind and trick: each distinct one once. */
    static final java.util.Set<String> TRICK_DUMPED = java.util.concurrent.ConcurrentHashMap.newKeySet();

    /** Planned tricks not cast on a copy because their target had left play before them (see playTricks). */
    static final java.util.concurrent.atomic.AtomicLong TRICK_TARGET_GONE = new java.util.concurrent.atomic.AtomicLong();

    /** Creatures the copy required to attack that the preset declaration did not hold (addMustAttack). */
    static final java.util.concurrent.atomic.AtomicLong MUST_ATTACK_ADDED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A CREATURE THAT MUST ATTACK, ATTACKS. *** The preset declares what the search chose, but the copy's beginning
     * of combat can make a creature the search never saw (Goblin Rabblemaster's token: haste, and "other Goblins attack
     * each combat if able"), and Forge then refuses the declaration and the roll fails. Every creature Forge requires
     * to attack (AttackConstraints) that is not attacking is added: at the defender its requirement names first, else
     * the declaration's. The outcome valued is the one the rules play.
     */
    private static void addMustAttack(Combat combat, forge.game.GameEntity defender) {
        final java.util.Map<Card, forge.game.combat.AttackRequirement> req =
                new forge.game.combat.AttackConstraints(combat).getRequirements();
        for (java.util.Map.Entry<Card, forge.game.combat.AttackRequirement> e : req.entrySet()) {
            final Card c = e.getKey();
            if (c == null || e.getValue() == null || !e.getValue().hasRequirement() || combat.isAttacking(c)) {
                continue;
            }
            forge.game.GameEntity at = defender;
            for (org.apache.commons.lang3.tuple.Pair<forge.game.GameEntity, Integer> r : e.getValue().getSortedRequirements()) {
                if (r.getLeft() != null && forge.game.combat.CombatUtil.canAttack(c, r.getLeft())) {
                    at = r.getLeft();
                    break;
                }
            }
            if (at == null && !combat.getDefenders().isEmpty()) {
                at = combat.getDefenders().get(0);
            }
            if (at != null && forge.game.combat.CombatUtil.canAttack(c, at)) {
                combat.addAttacker(c, at);
                MUST_ATTACK_ADDED.incrementAndGet();
            }
        }
    }

    /** -Daz.tricktrace (default off): every trick set played on a copy, its sources' tapped state before and after each. */
    static final boolean TRICK_TRACE = AzFlags.on("tricktrace");

    private static String copyTapState(List<Card> live, java.util.function.Function<forge.game.GameObject,
            forge.game.GameObject> find) {
        final StringBuilder sb = new StringBuilder();
        for (Card l : live) {
            final Object c = find.apply(l);
            sb.append(l).append(" live tapped ").append(l.isTapped()).append(" copy ")
                    .append(c instanceof Card cc ? "tapped " + cc.isTapped() + " in " + cc.getZone() : "missing").append("; ");
        }
        return sb.toString();
    }

    static final java.util.concurrent.atomic.AtomicLong COPY_STATE_DUMPS = new java.util.concurrent.atomic.AtomicLong();

    private static Float fail(String kind) {
        FAILED.incrementAndGet();
        FAIL_KINDS.record(kind, null);
        Failures.fail("CombatRollout.roll[" + kind + "]", kind);    // the outcome keeps the overlay's value
        return null;
    }

    static String report() {
        final long r = ROLLED.get();
        final long f = FAILED.get();
        if (r + f + CAPPED.get() == 0) {
            // no outcome rolled: the reads still report, since they run in searches that roll nothing
            return "      " + CombatSolver.attackReadReport() + "      " + CombatSolver.trickReadReport();
        }
        final StringBuilder sb = new StringBuilder(String.format(
                "  COMBAT ROLL-FORWARD: %,d outcomes resolved on a copy, %,d failed (overlay value kept), %,d over the "
                        + "per-declaration cap (%d); %.1f ms per rollout (copy %.1f ms); %,d ended the game; "
                        + "mean |rolled - overlay| %.4f%n",
                r, f, CAPPED.get(), MAX_PER_DECL, NANOS.get() / 1e6 / Math.max(1, r + f),
                COPY_NANOS.get() / 1e6 / Math.max(1, r + f), GAME_OVER.get(),
                ABS_DIFF_E6.get() / 1e6 / Math.max(1, r)));
        sb.append(String.format("      combat memos: pairmemo %,d hits, %,d misses, %,d bypassed | %s%n",
                PairMemo.HITS.get(), PairMemo.MISSES.get(), PairMemo.BYPASS.get(), CombatIndex.report()));
        sb.append(MemoWhere.report());
        sb.append(TriggerClass.report());
        sb.append(String.format("      regeneration on copies: %,d creatures regenerated%n", REGENERATED.get()));
        sb.append(String.format("      last-state snapshots: %,d calls; battlefield %,d cards %.1f s, graveyard %,d cards %.1f s; "
                        + "graveyard snapshot read %,d times%n", forge.game.Game.AZ_LS_CALLS.get(),
                forge.game.Game.AZ_LS_BF_CARDS.get(), forge.game.Game.AZ_LS_BF_NS.get() / 1e9,
                forge.game.Game.AZ_LS_GY_CARDS.get(), forge.game.Game.AZ_LS_GY_NS.get() / 1e9,
                forge.game.Game.AZ_LS_GY_READS.get()));
        sb.append(String.format("      our draws valued as an expectation: %,d (%,d encodes); multi-draw sampled: %,d%n",
                DRAW_EXPECTATIONS.get(), DRAW_ENCODES.get(), MULTI_DRAW_SAMPLED.get()));
        sb.append(String.format("      our trick sets cast on copies after blocks: %,d actions;"
                        + " %,d tricks not cast, their target gone before them; unless costs around a held trick's"
                        + " mana: %,d paid from other sources, %,d declined; paid attack triggers around it: %,d%n",
                TRICKS_ON_COPY.get(), TRICK_TARGET_GONE.get(),
                RolloutController.UNLESS_PAID_AROUND_PLAN.get(), RolloutController.UNLESS_DECLINED_FOR_PLAN.get(),
                RolloutController.TRIGGER_PAID_AROUND_PLAN.get()));
        sb.append(String.format("      creatures added to a preset attack because they must attack: %,d%n",
                MUST_ATTACK_ADDED.get()));
        sb.append("      ").append(CombatSolver.attackReadReport());
        sb.append("      ").append(CombatSolver.trickReadReport());
        sb.append(String.format("      gate fired (per outcome): board watcher %,d, participant trigger %,d, dying lord %,d, "
                + "opposing pump %,d, combat tax %,d, one creature on several attackers %,d (of %,d such plans"
                + "); watcher outcomes left to the overlay (event absent) %,d, of them with only precise watchers "
                + "none of whose own event happened %,d%n",
                GATE_WATCHER.get(), GATE_TRIGGER.get(), GATE_LORD.get(), GATE_PUMP.get(), GATE_TAX.get(),
                SolverStats.GATE_MULTIBLOCK.get(), SolverStats.MULTIBLOCK_PLANS.get(),
                SolverStats.WATCH_SKIPPED.get(), SolverStats.WATCH_PRECISE_SKIPPED.get()));
        {
            long tot = 0;
            for (int i = 0; i < ERR_HIST.length(); i++) {
                tot += ERR_HIST.get(i);
            }
            sb.append(String.format("      gated |rolled - overlay| (%,d): <.01 %.1f%% <.02 %.1f%% <.05 %.1f%% <.1 %.1f%% "
                    + "<.2 %.1f%% <.5 %.1f%% >=.5 %.1f%%; max %.3f%n", tot,
                    100.0 * ERR_HIST.get(0) / Math.max(1, tot), 100.0 * ERR_HIST.get(1) / Math.max(1, tot),
                    100.0 * ERR_HIST.get(2) / Math.max(1, tot), 100.0 * ERR_HIST.get(3) / Math.max(1, tot),
                    100.0 * ERR_HIST.get(4) / Math.max(1, tot), 100.0 * ERR_HIST.get(5) / Math.max(1, tot),
                    100.0 * ERR_HIST.get(6) / Math.max(1, tot), ERR_MAX_E6.get() / 1e6));
            final long rr = Math.max(1, ROLLED.get() + FAILED.get());
            sb.append(String.format("      per rollout: copy %.2f ms, prep (hidden keywords+map+shuffle) %.2f ms, resolve %.2f ms, "
                    + "value %.2f ms (value timed on the %,d that reached it); attack step %.2f ms of resolve on the %,d attack "
                    + "rollouts timed%n", COPY_NANOS.get() / 1e6 / rr,
                    PREP_NANOS.get() / 1e6 / rr, RESOLVE_NANOS.get() / 1e6 / rr,
                    VALUE_NANOS.get() / 1e6 / Math.max(1, ROLLED.get() - GAME_OVER.get()),
                    ROLLED.get() - GAME_OVER.get(), ATTACK_STEP_NANOS.get() / 1e6 / Math.max(1, ATTACK_STEP_N.get()),
                    ATTACK_STEP_N.get()));
            sb.append("      cut position (1-based, heuristic order, first response at or below the best):");
            final String[] lab = {"1", "2", "3-4", "5-8", "9-16", "17+"};
            long cn = 0;
            for (int i = 0; i < 6; i++) {
                cn += SolverStats.CUT_POS.get(i);
            }
            for (int i = 0; i < 6; i++) {
                sb.append(String.format(" %s %.1f%%", lab[i], 100.0 * SolverStats.CUT_POS.get(i) / Math.max(1, cn)));
            }
            sb.append(String.format(" (%,d cuts; mean responses per option %.1f)%n", cn,
                    SolverStats.RESP_N.get() / (double) Math.max(1, SolverStats.RESP_OPTS.get())));
            sb.append("      ").append(Determinization.redealReadout()).append(String.format("%n"));
            sb.append(String.format("      rollouts by declaration: our attacks %,d, our blocks %,d; valued in %,d batches of mean %.1f%n",
                    SolverStats.ROLLS_ATTACK.get(), SolverStats.ROLLS_BLOCK.get(),
                    SolverStats.BATCHES.get(), SolverStats.BATCHED.get() / (double) Math.max(1, SolverStats.BATCHES.get())));
            sb.append(String.format("      attack options cut by a rolled response at roll 1 %,d, in a later wave %,d, 3 %,d, 4+ %,d; refined without a cut %,d;"
                            + " responses left unrolled by a wave's cut %,d, by an exact valuation stopped at its bar %,d%n",
                    SolverStats.ROLL_CUT.get(0), SolverStats.ROLL_CUT.get(1), SolverStats.ROLL_CUT.get(2),
                    SolverStats.ROLL_CUT.get(3), SolverStats.ROLL_CUT.get(5), SolverStats.WAVE_SAVED.get(), SolverStats.EXACT_STOPPED.get()));
            sb.append("      signed rolled - overlay by (declaration, gate reason): n, mean, MAX (overlay is an upper bound iff max <= 0), share above\n");
            SIGNED.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue()[0], x.getValue()[0])).forEach(e -> {
                final long[] a = e.getValue();
                final java.util.concurrent.atomic.AtomicLongArray h = SIGNED_HIST.get(e.getKey());
                sb.append(String.format("        %-14s %,8d  mean %+.4f  min %+.4f max %+.4f  above %.1f%%  q001 %+.2f q01 %+.2f q99 %+.2f q999 %+.2f%n",
                        e.getKey(), a[0], a[1] / 1e6 / Math.max(1, a[0]), a[4] / 1e6, a[2] / 1e6, 100.0 * a[3] / Math.max(1, a[0]),
                        h == null ? Double.NaN : signedQuantile(h, 0.001) - 0.01, h == null ? Double.NaN : signedQuantile(h, 0.01) - 0.01,
                        h == null ? Double.NaN : signedQuantile(h, 0.99), h == null ? Double.NaN : signedQuantile(h, 0.999)));
            });
            if (!CAUSE.isEmpty()) {     // filled only under -Daz.combatrollcauses (or the control / noise runs)
                sb.append("      signed rolled - overlay by CAUSE (the card behind the gate), the 100 most rolled: n, mean, min, max, q01, q99\n");
            }
            CAUSE.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue()[0], x.getValue()[0])).limit(100).forEach(e -> {
                final long[] a = e.getValue();
                final java.util.concurrent.atomic.AtomicLongArray h = CAUSE_HIST.get(e.getKey());
                sb.append(String.format("        %,7d  mean %+.4f  min %+.4f max %+.4f  q01 %+.2f q99 %+.2f  %s%n",
                        a[0], a[1] / 1e6 / Math.max(1, a[0]), a[3] / 1e6, a[2] / 1e6,
                        h == null ? Double.NaN : signedQuantile(h, 0.01) - 0.01,
                        h == null ? Double.NaN : signedQuantile(h, 0.99), e.getKey()));
            });
            if (NOISE) {
                sb.append("      rollout NOISE by CAUSE (the same outcome rolled under a second seed), the 40 most rolled: n, "
                        + "share that differ, mean |r2 - r1|, q99, max\n");
                NOISE_N.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue()[0], x.getValue()[0])).limit(40).forEach(e -> {
                    final long[] a = e.getValue();
                    final java.util.concurrent.atomic.AtomicLongArray h = NOISE_HIST.get(e.getKey());
                    sb.append(String.format("        %,7d  differ %5.1f%%  mean %.4f  q99 %.2f  max %.4f  %s%n", a[0],
                            100.0 * a[3] / Math.max(1, a[0]), a[1] / 1e6 / Math.max(1, a[0]),
                            h == null ? Double.NaN : signedQuantile(h, 0.99), a[2] / 1e6, e.getKey()));
                });
            }
            sb.append(String.format("      APPROXIMATE PRUNING (bounds up/down: %s%s): attack options cut unrolled %,d, "
                            + "attack responses skipped %,d, block plans skipped %,d; AUDIT: attack picks worse than "
                            + "full-roll %,d of %,d (mean value lost %.4f), block picks worse %,d of %,d (mean value lost %.4f)%n",
                    CombatSolver.boundsInfo(), CombatSolver.APPROX ? "" : "; OFF", SolverStats.APPROX_CUT.get(),
                    SolverStats.APPROX_SKIP.get(), SolverStats.BLOCK_SKIP.get(), SolverStats.AUDIT_PICK_WORSE.get(),
                    SolverStats.AUDIT_DECLS.get(), SolverStats.AUDIT_LOSS_E6.get() / 1e6 / Math.max(1, SolverStats.AUDIT_DECLS.get()),
                    SolverStats.BLOCK_AUDIT_WORSE.get(), SolverStats.BLOCK_AUDIT_DECLS.get(),
                    SolverStats.BLOCK_AUDIT_LOSS_E6.get() / 1e6 / Math.max(1, SolverStats.BLOCK_AUDIT_DECLS.get())));
            sb.append(String.format("      PRUNING (attacks, exact): %,d rollouts skipped, %,d options cut, %,d responses never "
                    + "scored; audit %,d declarations, %,d MISMATCHED (must be 0)%n", SolverStats.PRUNED_ROLLS.get(),
                    SolverStats.PRUNED_OPTIONS.get(), SolverStats.UNSCORED.get(), SolverStats.AUDIT_DECLS.get(),
                    SolverStats.AUDIT_MISMATCH.get()));
        }
        sb.append(String.format("      declarations dropped for a combat tax their controller cannot pay: %,d; taxes on "
                + "copies paid %,d, UNPAID %,d (must be 0)%n", SolverStats.UNPAYABLE_TAX.get(),
                RolloutController.TAX_PAID.get(), RolloutController.TAX_UNPAID.get()));
        if (FID_N.get() > 0) {
            sb.append(String.format("      FIDELITY (no combat, %,d states): |copy - live| %.4f, |shuffled copy - copy| %.4f%n",
                    FID_N.get(), FID_COPY_E6.get() / 1e6 / FID_N.get(), FID_SHUF_E6.get() / 1e6 / FID_N.get()));
        }
        sb.append(NetAgent.copyFidelityReadout());
        sb.append(RolloutController.report());
        if (!WATCHERS.isEmpty()) {
            sb.append("      board watchers (declarations):");
            WATCHERS.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue(), a.getValue())).limit(30)
                    .forEach(e -> sb.append(System.lineSeparator()).append("        ").append(e.getValue()).append("  ")
                            .append(e.getKey()));
            sb.append(System.lineSeparator());
        }
        if (LAYER_N.get() > 0) {
            final String[] st = {"after makeCopy", "after hidden keywords"};
            for (int k = 0; k < 2; k++) {
                sb.append("      layer mismatches (cards per rollout) ").append(st[k]).append(':');
                for (int j = 0; j < 5; j++) {
                    sb.append(String.format(" %s %.3f", LAYERS[j], LAYER_MIS.get(k * 5 + j) / (double) LAYER_N.get()));
                }
                sb.append(System.lineSeparator());
            }
        }
        if (SolverStats.ILLEGAL_PLANS.get() > 0) {
            sb.append(String.format("      block plans dropped as illegal (can't block alone etc.): %,d%n",
                    SolverStats.ILLEGAL_PLANS.get()));
        }
        sb.append(String.format("      their trick sets cast on copies after ours (the trick game's answer): %,d sets%n",
                THEIR_TRICK_SETS.get()));
        if (BLOCK_ILLEGAL.get() > 0) {
            sb.append(String.format("      planned blocks illegal on the copy (the response ruled out): %,d; attack options with EVERY "
                    + "kept response ruled out (valued at their overlay minimum): %,d%n", BLOCK_ILLEGAL.get(),
                    SolverStats.ILLEGAL_ALL.get()));
            ILLEGAL_BY.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue(), x.getValue())).limit(30)
                    .forEach(e -> sb.append(String.format("        %,6d  %s%n", e.getValue(), e.getKey())));
        }
        if (HIDDEN_RESTORED.get() > 0) {
            sb.append(String.format("      hidden keywords restored on copies: %,d%n", HIDDEN_RESTORED.get()));
        }
        if (BOOST_N.get() > 0) {
            sb.append(String.format("      P/T BOOSTS differing live vs copy (cards per rollout): right after makeCopy %.3f, "
                    + "after hidden keywords %.3f%n", BOOST_PRE.get() / (double) BOOST_N.get(),
                    BOOST_POST.get() / (double) BOOST_N.get()));
        }
        if (TRACE_N.get() > 0) {
            sb.append(String.format("      CONTROL TRACE: %,d plain outcomes; deaths differ %,d (%.1f%%), life differs %,d (%.1f%%)%n",
                    TRACE_N.get(), TRACE_DEATHS.get(), 100.0 * TRACE_DEATHS.get() / TRACE_N.get(),
                    TRACE_LIFE.get(), 100.0 * TRACE_LIFE.get() / TRACE_N.get()));
            sb.append(String.format("        mismatches with a participant that has an activated ability: %,d; without: %,d%n",
                    TRACE_MIS_PUMPABLE.get(), TRACE_MIS_OTHER.get()));
            sb.append(String.format("        by cause: participant P/T differs live vs copy %,d; multi-block %,d; "
                    + "activated ability only %,d; unexplained %,d%n", TRACE_MIS_PT.get(), TRACE_MIS_MULTI.get(),
                    TRACE_MIS_PUMPABLE.get() + TRACE_MIS_OTHER.get() - TRACE_MIS_PT.get() - TRACE_MIS_MULTI.get()
                            - TRACE_MIS_REST.get(), TRACE_MIS_REST.get()));
            sb.append(String.format("        planeswalker removed by the overlay or the engine: %,d outcomes, deaths or life differ %,d%n",
                    TRACE_WALKER.get(), TRACE_WALKER_DIFF.get()));
        }
        if (CTRL_N.get() > 0) {
            sb.append(String.format("      CONTROL (plain outcomes, measured only): %,d, mean |rolled - overlay| %.4f%n",
                    CTRL_N.get(), CTRL_DIFF_E6.get() / 1e6 / CTRL_N.get()));
        }
        FAIL_KINDS.appendTo(sb, "      ");
        return sb.toString();
    }
}
