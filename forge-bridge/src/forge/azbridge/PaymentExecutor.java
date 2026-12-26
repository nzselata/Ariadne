package forge.azbridge;

import forge.ai.AiCostDecision;
import forge.ai.ComputerUtilAbility;
import forge.ai.ComputerUtilCost;
import forge.ai.ComputerUtilMana;
import forge.ai.PlayerControllerAi;
import forge.card.ColorSet;
import forge.card.mana.ManaCost;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayment;
import forge.game.mana.ManaConversionMatrix;
import forge.game.player.DelayedReveal;
import forge.game.player.Player;
import forge.game.player.PlayerController;
import forge.game.player.PlayerActionConfirmMode;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.OptionalCostValue;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.LobbyPlayer;
import forge.game.Game;
import forge.game.zone.ZoneType;
import forge.game.zone.MagicStack;
import forge.util.collect.FCollectionView;

import org.apache.commons.lang3.tuple.ImmutablePair;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Carries out the payment plan chosen for our seat: the plan's mana floated before Forge's payment runs, its
 * phyrexian and {2/X} choices applied to the cost Forge pays, its convoke, improvise and delve answers and its
 * card-choosing costs staged for Forge's cost steps, and the untap step's floated land skipped by the cast it was made
 * for. Choosing the plan is the judge's ({@code ExternalController.judgePlan}) and planning it the planner's
 * ({@link ManaPlans}); this class only executes a chosen plan. One per controller, because its staged one-shots belong
 * to that seat's next payment; lookahead copies pay through the static {@link #floatPlan} and {@link #floatOne}.
 */
final class PaymentExecutor {
    private final ExternalController ec;

    PaymentExecutor(ExternalController ec) {
        this.ec = ec;
    }

    /** The plan bundled into the chosen spell option (spellChoiceFromMoveId), paid by the next payment: one-shot. */
    volatile ManaPlans.Commitment pendingForcedPlan = null;
    /** Forced (chosen) casts whose plan no longer floated at payment and were re-ranked from the board as it is. */
    static final java.util.concurrent.atomic.AtomicLong FORCED_REPLANNED = new java.util.concurrent.atomic.AtomicLong();
    /** The graveyard cards the judged plan delves, in the order the judge would give them up. */
    private volatile List<Card> stagedDelveCards = null;
    /** The plan being paid: its convoke creatures and delve count, consumed by Forge's cost adjustment. */
    private volatile ManaPlans.Commitment stagedConvoke = null;
    /** The lands the untap step under way floated before untapping them (UntapRamp.begin), or none: its cast skips those
     *  activations of the plan (floatPlan). Cleared when the plan is dropped and by the payment that uses them. */
    java.util.Set<Integer> untapFloatedLands = java.util.Set.of();
    /** The host card id of the spell {@link #untapFloatedLands} were floated for. */
    int untapFloatedFor = -1;
    private volatile int stagedDelve = -1;
    /** Inside the live payment of a cast (payManaCost): only there are delve and convoke OUR decisions. Forge also
     *  asks them in its dry runs (payability, its own planning), which are its estimates, not choices. */
    private volatile boolean inLivePayment = false;
    /** The colour a planned mana activation makes, for an ability that chooses it while resolving. */
    static final ThreadLocal<Byte> STAGED_COLOR = new ThreadLocal<>();
    /** Cards the convoke/improvise plans tapped (the spells those plans made legal: LegalMoves.TAP_PAY_LEGAL). */
    static final java.util.concurrent.atomic.AtomicLong TAP_PAY_TAPPED = new java.util.concurrent.atomic.AtomicLong();
    /** -Daz.tracecast: what the last payManaCost did with its mana plan (diagnostic). */
    volatile String lastPlanNote;

    /**
     * Pay with the sources the chosen candidate committed to, by FLOATING exactly their mana first.
     *
     * <p>Forge picks payment sources inside {@code ComputerUtilMana}, a static utility with no
     * controller hook -- {@code chooseManaFromPool} only picks among mana already floating, so it
     * is far too late. This method, run by ExternalController.payManaCost before Forge's payment, is the one seam: it
     * owns the whole payment. It returns the cost Forge then pays, the plan's phyrexian and {2/X} choices made in it.
     *
     * <p>The obvious lever, Forge's own mana reservation ({@code HELD_MANA_SOURCES_FOR_NEXT_SPELL},
     * which {@code canPayShardWithSpellAbility} honours), does NOT work here: every static in
     * {@code AiCardMemory} is gated on {@code ai.getController().isAI()}, and this controller
     * deliberately reports false (returning true breaks priority-pass semantics). Reserving is a
     * silent no-op for us -- it looked like it worked, right up to checking which lands got tapped.
     *
     * <p>So instead the plan's sources are activated up front, putting exactly the planned mana in
     * the pool. Forge's payment starts with {@code payManaCostFromPool} and that pass sorts the
     * unpaid shards hardest-first, so colored pips claim their colors before generic eats them: a
     * plan that covers the cost is fully paid from the pool and no other permanent is ever
     * consulted. Nothing here reimplements payment -- Forge still pays, it just finds the mana
     * already there.
     *
     * <p>Validated BEFORE anything taps, because a failed real payment does not roll back (it
     * refunds mana but leaves sources tapped and sets {@code sa.setSkip(true)}). If any source is
     * missing, already tapped, or has no ability for its assigned color, the plan is abandoned
     * whole and the payment proceeds exactly as it would without this feature.
     */
    ManaCost floatChosen(ManaCost toPay, SpellAbility sa, boolean effect) {
        if (ExternalController.AZ_TRACE_CAST && sa != null && XDecision.hasXCost(sa)) {
            System.out.println("  [xtrace] payManaCost " + sa.getHostCard() + " X=" + sa.getXManaCostPaid() + " toPay="
                    + toPay + " sa@" + System.identityHashCode(sa) + " root@" + System.identityHashCode(sa.getRootAbility()));
        }
        ManaPlans.Commitment plan = pendingForcedPlan;
        // One-shot: the plan belongs to the main cost of the chosen cast, not to any additional
        // mana cost the resolution might ask for afterwards.
        pendingForcedPlan = null;
        Player me = ec.getPlayer();
        stagedDelveCards = null;
        final boolean forced = plan != null;
        // an unless-cost's mana is an effect payment that is still OUR choice: planned as the cost asked (judgePlan with
        // the due cost); every other effect payment stays Forge's as before
        // (Forge runs every cost's mana part through here, an empty one too: Mogis's sacrifice has nothing to plan)
        final boolean unlessMana = effect && ec.unlessPaying != null && toPay != null && toPay.getCMC() > 0;
        if (plan == null && (!effect || unlessMana) && sa != null && !ec.useForgeAiDelegate()
                && !FLOATING_ONE.get()) {
            plan = unlessMana ? ec.judgePlan(sa, toPay, ec.unlessLifeKept) : ec.judgePlan(sa, null, 0);
        }
        if (ExternalController.AZ_TRACE_CAST && sa != null && sa.isSpell()) {
            System.out.println("  [pay] " + sa.getHostCard() + " toPay=" + toPay + " effect=" + effect + " forced=" + forced
                    + " floatingOne=" + FLOATING_ONE.get() + " delegate=" + ec.useForgeAiDelegate() + " plan="
                    + (plan == null ? "null" : java.util.Arrays.toString(plan.names) + " colours "
                            + java.util.Arrays.toString(plan.colors) + " stage " + java.util.Arrays.toString(plan.stage)
                            + " tapOther " + java.util.Arrays.toString(plan.tapOther) + " acts=" + plan.acts())
                    + " pool " + java.util.Arrays.toString(ManaPlans.poolCounts(ec.getPlayer())) + " sa-game#"
                    + (sa.getHostCard() == null || sa.getHostCard().getGame() == null ? -1 : sa.getHostCard().getGame().getId())
                    + " payer-game#" + (ec.getGame() == null ? -1 : ec.getGame().getId()) + LogTag.where(ec.getGame()));
        }
        if (ExternalController.AZ_TRACE_CAST && sa != null && plan != null && !plan.acts()) {
            System.out.println("  [noplan] plan for " + sa + " does nothing: " + java.util.Arrays.toString(plan.names)
                    + " pool " + java.util.Arrays.toString(ManaPlans.poolCounts(ec.getPlayer())));
        }
        if (ExternalController.AZ_TRACE_CAST && sa != null && XDecision.hasXCost(sa)) {
            System.out.println("  [xtrace] after judgePlan X=" + sa.getXManaCostPaid() + " plan="
                    + (plan == null ? "none" : java.util.Arrays.toString(plan.names) + " colours "
                    + java.util.Arrays.toString(plan.colors) + " stage " + java.util.Arrays.toString(plan.stage)
                    + " residual " + java.util.Arrays.toString(plan.residual))
                    + " | sources " + ManaPlans.describeSources(ManaPlans.payableSources(ec.getPlayer())));
        }
        // the untap step's floated activation belongs to ITS spell's payment only: Forge also pays the untap ability's
        // own (empty) mana cost through here while the spell's plan is pending
        final boolean stepSpell = forced && !untapFloatedLands.isEmpty() && sa != null && sa.getHostCard() != null
                && sa.getHostCard().getId() == untapFloatedFor;
        final java.util.Set<Integer> stepDone = stepSpell ? untapFloatedLands : java.util.Set.of();
        if (stepSpell) {
            untapFloatedLands = java.util.Set.of();        // one-shot: consumed by the cast it was made for
        }
        boolean floated = plan != null && plan.acts() && me != null
                && (plan.cardIds.length == 0 || floatPlan(ec.getGame(), me, plan, stepDone));
        if (!floated && forced && plan != null && plan.acts() && me != null && sa != null && !effect
                && !ec.useForgeAiDelegate()) {
            // *** A FORCED PLAN THAT NO LONGER FITS THE BOARD IS RE-RANKED, NOT ABANDONED. *** The chosen cast's plan was
            // made when it was picked; by the payment the board can differ -- an untap step that found its land already
            // tapped floated nothing, so the plan's two taps of that land became one (Arbor Elf, Centaur Courser).
            // floatPlan validates before anything taps, so nothing is spent yet: the judge plans the cost again from the
            // board as it is, as an unforced cast is planned, and only a cost no plan pays falls to Forge's AI.
            final String why = FLOAT_FAIL.get();
            final ManaPlans.Commitment again = ec.judgePlan(sa, null, 0);
            if (again != null && again.acts() && (again.cardIds.length == 0 || floatPlan(ec.getGame(), me, again))) {
                FORCED_REPLANNED.incrementAndGet();
                if (ExternalController.AZ_TRACE_CAST || FORCED_REPLANNED.get() <= 10) {
                    System.out.println("  [replanned] " + sa.getHostCard() + " plan " + java.util.Arrays.toString(plan.names)
                            + " (" + why + ") -> " + java.util.Arrays.toString(again.names) + LogTag.where(ec.getGame()));
                }
                plan = again;
                floated = true;
            } else {
                FLOAT_FAIL.set(why);
            }
        }
        if (floated) {
            MANA_PLAN_APPLIED.incrementAndGet();
            if (ExternalController.AZ_TRACE_CAST && sa != null && sa.isSpell()) {
                System.out.println("  [floated] " + sa.getHostCard() + " pool " + java.util.Arrays.toString(ManaPlans.poolCounts(me)) + " " + poolList(me) + " toPay " + toPay);
            }
            // the plan's phyrexian and {2/X} choices: the cost Forge pays has them made, the life paid here
            if (ExternalController.AZ_TRACE_CAST && sa != null && XDecision.hasXCost(sa)) {
                System.out.println("  [xtrace] after floatPlan X=" + sa.getXManaCostPaid());
            }
            final ManaCost assigned = plan.assign(toPay);
            if (assigned != null) {
                final int life = plan.lifeToPay();
                if (life > 0 && me.canPayLife(life, false, sa)) {
                    me.payLife(life, sa, false);
                    sa.setSpendPhyrexianMana(true);
                    PHYREXIAN_LIFE.addAndGet(life / 2);
                }
                CHOICE_PIPS_ASSIGNED.incrementAndGet();
                toPay = assigned;
            }
            lastPlanNote = ExternalController.AZ_TRACE_CAST ? "applied " + java.util.Arrays.toString(plan.cardIds) : null;
            // convoke and delve belong to casting sa; an unless payment's plan has neither
            stagedConvoke = !unlessMana && (plan.convokeIds.length > 0 || ManaPlans.tapPays(sa)) ? plan : null;
            stagedDelve = !unlessMana && ManaPlans.delves(sa) ? plan.delve : -1;
            if (unlessMana) {
                ExternalController.UNLESS_MANA_PLANNED.incrementAndGet();
            }
        } else if (plan != null && plan.acts()) {
            MANA_PLAN_ABANDONED.incrementAndGet();
            Failures.fail("pay.planAbandoned", "the judged plan could not be floated: Forge's AI pays the rest");
            if (ExternalController.AZ_TRACE_CAST || MANA_PLAN_ABANDONED.get() <= 30) {
                System.out.println("  [abandoned] " + sa + " plan " + java.util.Arrays.toString(plan.names) + " : "
                        + FLOAT_FAIL.get());
            }
            if (UntapRamp.TRACE) {
                System.out.println("PLANTRACE abandoned for " + sa + " | plan " + java.util.Arrays.toString(plan.names)
                        + " | " + FLOAT_FAIL.get() + " | untap step of this spell " + (UntapRamp.stepOf(sa) != null)
                        + " | pending " + ec.untapPending);
                if (PLAN_STACKS.getAndIncrement() < 2) {
                    new Throwable("PLANTRACE stack").printStackTrace(System.out);
                }
            }
            lastPlanNote = ExternalController.AZ_TRACE_CAST ? "abandoned " + java.util.Arrays.toString(plan.cardIds) : null;
        } else {
            lastPlanNote = "none";
        }
        if (ExternalController.AZ_TRACE_CAST && sa != null && XDecision.hasXCost(sa)) {
            System.out.println("  [xtrace] before Forge's payment X=" + sa.getXManaCostPaid() + " toPay=" + toPay);
        }
        return toPay;
    }

    /** Enter Forge's payment of the plan floated by {@link #floatChosen}: only inside it are delve and convoke ours. */
    boolean enterLive() {
        final boolean wasLive = inLivePayment;
        inLivePayment = true;
        return wasLive;
    }

    /** Leave Forge's payment: the convoke and delve staged for it are consumed or dropped with it. */
    void exitLive(boolean wasLive) {
        inLivePayment = wasLive;
        stagedConvoke = null;
        stagedDelve = -1;
    }

    /** Inside the live payment of a cast (payManaCost). */
    boolean inLivePayment() {
        return inLivePayment;
    }

    /** The judged plan's delve, taken once: the cards the judge gives up first, or null when none is staged. */
    CardCollection takeStagedDelve(int genericAmount, CardCollection grave) {
        final int max = Math.min(genericAmount, grave.size());
        final int staged = stagedDelve;
        stagedDelve = -1;
        if (staged >= 0 && !ec.isForgeAiSession()) {
            final int k = Math.min(staged, max);
            final CardCollection out = new CardCollection();
            final List<Card> order = stagedDelveCards == null ? List.of() : stagedDelveCards;
            for (Card c : order) {
                if (out.size() < k && grave.contains(c)) {
                    out.add(c);
                }
            }
            for (Card c : grave) {                // the judge's order ran short (a card left): fill from the graveyard
                if (out.size() < k && !out.contains(c)) {
                    out.add(c);
                }
            }
            stagedDelveCards = null;
            return out;
        }
        return null;
    }

    /** The judged plan's convoke / improvise taps, taken once (Forge's shard assignment for that set), or null when none
     *  is staged. */
    Map<Card, forge.card.mana.ManaCostShard> takeStagedConvoke(forge.card.mana.ManaCost manaCost,
            CardCollectionView untappedCards, boolean artifacts, boolean creatures) {
        final ManaPlans.Commitment staged = stagedConvoke;
        stagedConvoke = null;
        if (staged != null && !ec.isForgeAiSession()) {
            final List<Card> picked = new ArrayList<>();
            for (int id : staged.convokeIds) {
                for (Card c : untappedCards) {
                    if (c.getId() == id) {
                        picked.add(c);
                    }
                }
            }
            TAP_PAY_TAPPED.addAndGet(picked.size());
            return picked.isEmpty() ? new HashMap<>()
                    : forge.ai.ComputerUtilMana.getConvokeOrImproviseFromList(manaCost, picked, artifacts, creatures);
        }
        return null;
    }

    /** The judge is about to choose: no card choice of an earlier plan stays staged for this payment's activations. */
    void unstageCardChoices() {
        CostSolver.STAGED.get().clear();
    }

    /** The judge's pick: its card-choosing costs staged for the activations, its delve's cards in the judge's order. */
    void stageJudged(ManaPlans.Commitment pick, java.util.Map<String, forge.game.card.CardCollection> stageKey,
                     List<Card> delveOrder) {
        if (stageKey != null) {
            CostSolver.STAGED.get().putAll(stageKey);
        }
        stagedDelveCards = pick.delve > 0 ? new ArrayList<>(delveOrder.subList(0, Math.min(pick.delve,
                delveOrder.size()))) : null;
    }

    /** The untap step floated {@code landIds} for the spell of host {@code hostId}: that cast skips those activations. */
    void stageStepFloat(java.util.Collection<Integer> landIds, int hostId) {
        untapFloatedLands = java.util.Set.copyOf(landIds);
        untapFloatedFor = hostId;
    }

    /** The untap step under way floated nothing, or its plan was dropped. */
    void clearStepFloat() {
        untapFloatedLands = java.util.Set.of();
    }

    /**
     * Activate one mana ability per planned source, or nothing at all.
     *
     * <p>Two passes on purpose: resolve every source and ability first, and only then tap. A
     * half-executed plan would tap lands for a payment that then happens differently, which is
     * strictly worse than not planning at all.
     */
    private boolean floatPlan(Player me, ManaPlans.Commitment plan) {
        return floatPlan(ec.getGame(), me, plan);
    }

    /** Trace only (-Daz.untaptrace): why the last floatPlan on this thread gave up. */
    static final ThreadLocal<String> FLOAT_FAIL = new ThreadLocal<>();

    /** Trace only: each floating mana with its colour and source. */
    static String poolList(Player me) {
        final StringBuilder sb = new StringBuilder("[");
        for (forge.game.mana.Mana m : me.getManaPool()) {
            sb.append(sb.length() > 1 ? ", " : "").append(m.toString()).append('@')
                    .append(m.getSourceCard() == null ? "?" : m.getSourceCard().getName());
        }
        return sb.append(']').toString();
    }

    static boolean floatPlan(Game game, Player me, ManaPlans.Commitment plan) {
        return floatPlan(game, me, plan, java.util.Set.of());
    }

    /** Plans refused because they tap one card twice with no untap between (counted, never executed). */
    static final java.util.concurrent.atomic.AtomicLong FLOAT_DOUBLE_TAP = new java.util.concurrent.atomic.AtomicLong();
    /** Untap-step casts whose plan ran without the activation the step had already made. */
    static final java.util.concurrent.atomic.AtomicLong FLOAT_STEP_DONE = new java.util.concurrent.atomic.AtomicLong();

    /**
     * {@link #floatPlan(Game, Player, ManaPlans.Commitment)} with the plan's first activation of each card of
     * {@code doneIds} already made. *** AN UNTAP STEP EXECUTES THE PLAN'S FIRST ACTIVATION OF EACH OF ITS LANDS. *** The
     * plan taps each such land twice, the untap between: the step floated the first (its mana is in the pool) and
     * untapped it, so the cast runs the rest. Run whole, the land's tap cost was "paid" again while tapped -- Forge's
     * cost payment does not refuse it -- and made a mana the board does not have. A plan that taps one card twice is
     * refused, never executed.
     */
    static boolean floatPlan(Game game, Player me, ManaPlans.Commitment plan, java.util.Set<Integer> doneIds) {
        FLOAT_FAIL.remove();
        if (game == null) {
            return false;
        }
        try {
            final boolean[] done = new boolean[plan.cardIds.length];
            final java.util.Set<Integer> left = new java.util.HashSet<>(doneIds);
            for (int i = 0; i < plan.cardIds.length && !left.isEmpty(); i++) {
                if (plan.hosts[i] < 0 && left.remove(plan.cardIds[i])) {
                    done[i] = true;
                    FLOAT_STEP_DONE.incrementAndGet();
                }
            }
            final java.util.Set<Integer> tapping = new java.util.HashSet<>();
            List<SpellAbility> toActivate = new ArrayList<>();
            for (int i = 0; i < plan.cardIds.length; i++) {
                if (done[i]) {
                    toActivate.add(null);                  // made by the untap step already
                    continue;
                }
                if (plan.hosts[i] >= 0) {
                    // an outlet sacrificing this source: the outlet's ability, the source staged as its sacrifice
                    final Card host = battlefieldCard(me, plan.hosts[i]);
                    final Card fodder = battlefieldCard(me, plan.cardIds[i]);
                    final SpellAbility oma = host == null ? null : manaAbilityAt(host, plan.abilities[i]);
                    if (fodder == null || oma == null || ManaPlans.fodderPart(oma) == null) {
                        FLOAT_FAIL.set("outlet " + plan.hosts[i] + " or fodder " + plan.names[i] + " gone");
                        return false;
                    }
                    toActivate.add(oma);
                    continue;
                }
                Card src = battlefieldCard(me, plan.cardIds[i]);
                if (src == null) {
                    FLOAT_FAIL.set("source " + plan.names[i] + "#" + plan.cardIds[i] + " not on the battlefield");
                    return false;
                }
                SpellAbility ma = plan.abilities[i] >= 0 ? manaAbilityAt(src, plan.abilities[i])
                        : manaAbilityFor(src, plan.colors[i]);
                if (ma == null) {
                    FLOAT_FAIL.set("no ability of " + plan.names[i] + " makes colour " + plan.colors[i]);
                    return false;
                }
                // tapped matters only to an ability that taps: an Eldrazi Spawn tapped by its attack still sacrifices
                // for its {C}, and the planner counts it; refused here, Primeval Titan's plan on it was abandoned
                if (src.isTapped() && ma.getPayCosts() != null && ma.getPayCosts().hasTapCost()) {
                    FLOAT_FAIL.set("source " + plan.names[i] + "#" + plan.cardIds[i] + " already tapped");
                    return false;
                }
                if (ma.getPayCosts() != null && ma.getPayCosts().hasTapCost() && !tapping.add(plan.cardIds[i])) {
                    FLOAT_DOUBLE_TAP.incrementAndGet();
                    FLOAT_FAIL.set("plan taps " + plan.names[i] + "#" + plan.cardIds[i] + " twice");
                    // the caller named: several copy paths float plans, and only some play an untap step first
                    final StringBuilder by = new StringBuilder();
                    final StackTraceElement[] st = Thread.currentThread().getStackTrace();
                    for (int k = 2; k < Math.min(st.length, 7); k++) {
                        by.append(" < ").append(st[k].getClassName().replace("forge.azbridge.", "")).append('.')
                                .append(st[k].getMethodName()).append(':').append(st[k].getLineNumber());
                    }
                    System.out.println("FLOAT REFUSED: plan " + java.util.Arrays.toString(plan.names) + " taps "
                            + plan.names[i] + "#" + plan.cardIds[i] + " twice with no untap between |" + by
                            + LogTag.where(game));
                    return false;
                }
                if (plan.tapOther[i] >= 0) {
                    final Card tf = battlefieldCard(me, plan.tapOther[i]);
                    if (tf == null || tf.isTapped() || ManaPlans.tapOtherPart(ma) == null) {
                        FLOAT_FAIL.set("the permanent " + plan.names[i] + " taps (#" + plan.tapOther[i] + ") is gone");
                        return false;
                    }
                }
                toActivate.add(ma);
            }
            for (int i = 0; i < toActivate.size(); i++) {
                final SpellAbility ma = toActivate.get(i);
                if (ma == null) {
                    continue;                              // the untap step's activation, already in the pool
                }
                ma.setActivatingPlayer(me);
                // the plan's colour for an activation that otherwise asks: combo and any-colour mana take it as the
                // express choice ("W U" for a bundle's mix); an ability that chooses a colour while resolving (Nykthos)
                // reads it from the stage
                final String col = plan.abilities[i] >= 0 ? plan.express[i] : ManaPlans.colorName(plan.colors[i]);
                for (SpellAbility x = ma; x != null; x = x.getSubAbility()) {
                    if (x.getManaPart() != null && col != null
                            && (x.getManaPart().isComboMana() || x.getManaPart().isAnyMana())) {
                        x.getManaPart().setExpressChoice(col);
                    }
                }
                STAGED_COLOR.set(plan.stage[i]);
                if (plan.hosts[i] >= 0) {
                    final Card fodder = battlefieldCard(me, plan.cardIds[i]);
                    CostSolver.STAGED.get().put(CostSolver.stageKey(ma, ManaPlans.fodderPart(ma)),
                            new forge.game.card.CardCollection(fodder));
                }
                if (plan.tapOther[i] >= 0) {
                    // the permanent the plan reserved for this source's tap-another cost, never one it taps for mana
                    CostSolver.STAGED.get().put(CostSolver.stageKey(ma, ManaPlans.tapOtherPart(ma)),
                            new forge.game.card.CardCollection(battlefieldCard(me, plan.tapOther[i])));
                }
                final List<forge.game.mana.Mana> aside = ManaPlans.activationCostsMana(ma, me)
                        ? ManaPlans.setAsidePool(me, ManaPlans.keptForActivation(me, plan.poolKept, toActivate, i))
                        : new ArrayList<>();
                try {
                    CostPayment pay = new CostPayment(ma.getPayCosts(), ma);
                    final boolean paid = pay.payComputerCosts(CostSolver.forPayment(me, ma, false, true));
                    ManaPlans.restorePool(me, aside);
                    aside.clear();
                    if (!paid) {
                        FLOAT_FAIL.set("paying the activation cost of " + ma.getHostCard() + " failed, pool "
                                + me.getManaPool().totalMana());
                        return false;     // partial: the rest of the payment simply falls back to Forge
                    }
                    game.getStack().addAndUnfreeze(ma);
                    if (ExternalController.AZ_TRACE_CAST) {
                        System.out.println("  [float-step] " + ma.getHostCard() + " colour " + plan.colors[i] + " ability#"
                                + plan.abilities[i] + " '" + ma + "' faceDown=" + ma.getHostCard().isFaceDown() + " -> pool "
                                + java.util.Arrays.toString(ManaPlans.poolCounts(me)) + " total "
                                + me.getManaPool().totalMana() + " " + poolList(me) + LogTag.where(game));
                    }
                    if (plan.abilities[i] >= 0) {
                        BUNDLES_FLOATED.computeIfAbsent(plan.names[i], k -> new java.util.concurrent.atomic.AtomicLong())
                                .incrementAndGet();
                    }
                } finally {
                    STAGED_COLOR.remove();
                    ManaPlans.restorePool(me, aside);
                }
            }
            return true;
        } catch (Throwable t) {
            Failures.fail("pay.floatPlanThrew", t);
            return false;
        }
    }

    /**
     * Set while UntapRamp floats a land: the activation's own cost is Forge's to pay from the pool. *** WITHOUT IT, THE
     * PAYMENT HOOK PLANNED A PAYMENT FOR THE MANA ABILITY ITSELF *** from the sources the spell's plan counts on, found them
     * tapped and abandoned the plan -- a plan for something that is not a cast.
     */
    static final ThreadLocal<Boolean> FLOATING_ONE = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /** Activate one land's mana ability for {@code colorIndex}, its mana left floating (UntapRamp's first step). */
    static boolean floatOne(Game game, Player me, Card src, int colorIndex) {
        FLOATING_ONE.set(Boolean.TRUE);
        try {
            if (game == null || src == null || src.isTapped()) {
                return false;
            }
            final SpellAbility ma = manaAbilityFor(src, colorIndex);
            if (ma == null) {
                return false;
            }
            ma.setActivatingPlayer(me);
            final String col = ManaPlans.colorName(colorIndex);
            for (SpellAbility x = ma; x != null; x = x.getSubAbility()) {
                if (x.getManaPart() != null && col != null
                        && (x.getManaPart().isComboMana() || x.getManaPart().isAnyMana())) {
                    x.getManaPart().setExpressChoice(col);
                }
            }
            STAGED_COLOR.set(ManaPlans.colorMask(colorIndex));
            try {
                final CostPayment pay = new CostPayment(ma.getPayCosts(), ma);
                if (!pay.payComputerCosts(CostSolver.forPayment(me, ma, false, true))) {
                    return false;
                }
                game.getStack().addAndUnfreeze(ma);
            } finally {
                STAGED_COLOR.remove();
            }
            return true;
        } catch (Throwable t) {
            Failures.fail("PaymentExecutor.floatOne", t);
            return false;
        } finally {
            FLOATING_ONE.set(Boolean.FALSE);
        }
    }

    /** The card's mana ability at {@code index} (a bundle's ability, ManaPlans.Bundle.ability), or null. */
    static SpellAbility manaAbilityAt(Card src, int index) {
        int at = 0;
        for (SpellAbility ma : src.getManaAbilities()) {
            if (at++ == index) {
                return ma;
            }
        }
        return null;
    }

    /**
     * The source's mana ability the plan priced for {@code colorIndex}, chosen by the planner's own rule
     * (ManaPlans.addAbility): the most mana net of the activation's own cost, then the least life. *** NOT THE MOST
     * MANA. *** Under Urborg, Nykthos's free {T}: add {B} was the plan's black, but "most mana" picked its devotion
     * ability ({2}, {T}: two black), whose {2} spent the mana the plan had for the spell, and the cast failed one short.
     */
    static SpellAbility manaAbilityFor(Card src, int colorIndex) {
        SpellAbility best = null;
        int bestNet = Integer.MIN_VALUE;
        int bestLife = Integer.MAX_VALUE;
        for (SpellAbility ma : src.getManaAbilities()) {
            final int[] prof = ManaPlans.profile(src, ma, colorIndex);
            if (prof == null) {
                continue;
            }
            final int net = prof[1] - prof[2];
            if (net > bestNet || (net == bestNet && prof[0] < bestLife)) {
                best = ma;
                bestNet = net;
                bestLife = prof[0];
            }
        }
        return best;
    }

    static final AtomicInteger MANA_PLAN_APPLIED = new AtomicInteger();
    /** Payments whose phyrexian / {2/X} pips the plan chose, and phyrexian pips it paid with life. */
    static final AtomicInteger CHOICE_PIPS_ASSIGNED = new AtomicInteger();
    static final AtomicInteger PHYREXIAN_LIFE = new AtomicInteger();
    /** Bundle activations (a Signet, a filter land, a bounce land) floated by a plan, by card. */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLong>
            BUNDLES_FLOATED = new java.util.concurrent.ConcurrentHashMap<>();
    static final AtomicInteger PLAN_STACKS = new AtomicInteger();
    static final AtomicInteger MANA_PLAN_ABANDONED = new AtomicInteger();

    /** The card {@code p} controls on the battlefield with this id, or null: a plan's source, outlet or tapped permanent. */
    static Card battlefieldCard(Player p, int cardId) {
        if (p == null) {
            return null;
        }
        // the battlefield's id table (the list's own object, phased out or not, as the list holds it), not a walk
        final forge.game.zone.Zone bf = p.getZone(ZoneType.Battlefield);
        return ZoneCarriers.byId(bf, cardId, () -> ((forge.game.zone.PlayerZoneBattlefield) bf).getCards(false));
    }
}
