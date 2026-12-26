package forge.azbridge;

import forge.ai.PlayerControllerAi;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.WrappedAbility;
import forge.LobbyPlayer;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The controller of BOTH players on a {@link CombatRollout} game copy, for the whole resolution.
 *
 * <p>*** A ROLLOUT ANSWERS "IF EXACTLY THIS IS DONE", SO EVERY CHOICE IN IT IS OURS. *** The declarations are
 * preset (PhaseHandler.AzPresetCombat); the combat mechanics that follow -- blocker and attacker damage order,
 * damage assignment, exert, enlist -- are answered here by the SAME rules the live seat uses
 * ({@link ExternalController#assignLethalDownOrder}), never by Forge's AI, whose choices would make the copy a
 * different combat from the one being valued.
 *
 * <p>Decisions a trigger or effect asks for during the combat (targets, "may", modes, card or entity choices) are
 * COUNTED and, for now, answered by the Forge AI this class extends: the policy net cannot be consulted from a
 * copy without a decider that never records. The counters say how often that path is taken.
 */
final class RolloutController extends PlayerControllerAi {

    static final AtomicLong TRIGGER_CHOICES = new AtomicLong();
    static final java.util.concurrent.ConcurrentHashMap<String, Long> CHOICE_KINDS =
            new java.util.concurrent.ConcurrentHashMap<>();

    static final AtomicLong XEXPAND_CHOICES = new AtomicLong();

    /** Which kind of copy this controls: its choices are counted apart ("roll" for combat, "x" for X-expansion). */
    private final boolean xexpand;
    /** The live seat's controller of this copy's player (the payment judge, {@link ExternalController#judgeOnCopy}), or
     *  null when the player is not one of ours. */
    private final ExternalController live;

    RolloutController(Game game, Player p, LobbyPlayer lp) {
        this(game, p, lp, false, null);
    }

    private RolloutController(Game game, Player p, LobbyPlayer lp, boolean xexpand, ExternalController live) {
        super(game, p, lp);
        this.xexpand = xexpand;
        this.live = live;
    }

    /** The live seat's controller behind {@code p} on a copy: the one GameCopier gave it, or the one an enclosing
     *  runAsOurs recorded; null for a player that is not ours. */
    private static ExternalController liveOf(Player p) {
        final Object c = p.getController();
        if (c instanceof RolloutController r) {
            return r.live;
        }
        return c instanceof ExternalController ec ? ec : null;
    }

    /**
     * Runs {@code r} with EVERY player of the copy under a RolloutController, and resolves nothing itself. The copy's
     * players otherwise keep the controllers GameCopier gave them -- the live seat's ExternalController, which on a
     * copy is not the live controller and cannot consult the net (ExternalController.CLONE_DECISIONS).
     */
    static void runAsOurs(Game copy, boolean xexpand, Runnable r) {
        Runnable wrapped = r;
        for (Player p : copy.getPlayers()) {
            final Runnable inner = wrapped;
            final RolloutController rc = new RolloutController(copy, p, p.getLobbyPlayer(), xexpand, liveOf(p));
            wrapped = () -> p.runWithController(inner, rc);
        }
        wrapped.run();
    }

    /**
     * Resolves the copy's stack to empty with state checks and triggers between items -- GameSimulator.resolveStack's
     * loop, without its swap of a fresh Forge-AI controller onto the opponent, which would undo runAsOurs.
     */
    static void resolveAll(Game copy) {
        final java.util.Set<Card> affected = new java.util.HashSet<>();
        copy.getAction().checkStateEffects(false, affected);
        copy.getStack().addAllTriggeredAbilitiesToStack();
        while (!copy.getStack().isEmpty() && !copy.isGameOver()) {
            // the second choke point beside the net's (GameSession.haltCheck): a trigger loop on a copy resolves here
            // forever without one net call, and the live game's game-over flag does not reach the copy
            GameSession.haltCheck();
            copy.getStack().resolveStack();
            if (LoopGuard.resolvedOnCopy(copy)) {
                break;                                   // a loop: the copy is now a drawn game
            }
            copy.getAction().checkStateEffects(false, affected);
            copy.getStack().addAllTriggeredAbilitiesToStack();
        }
    }

    /**
     * *** STRICT: A CHOICE ABORTS THE COPY. *** Set by the aim's one-ply probe, which values a candidate only as the net
     * would play it: a choice during its resolution (a trigger's target, a "may", an entity or cards to choose -- the
     * opponent's included, since every player of the copy is under this controller) would be Forge's AI's rather than
     * the net's, and Forge's choice code can also fail to return on a copy, which once hung a worker for good. So the
     * choice is refused and the candidate is left unvalued.
     */
    static final ThreadLocal<Boolean> STRICT = ThreadLocal.withInitial(() -> false);

    /**
     * {agent, seat on the copy, the copy's player}: set by NetAgent's state-seeded probes (the judge's veto and loot),
     * so that player's discard on the copy is the hand solver's, as its live discard would be. Unset, Forge's AI
     * discards, as for every other copy.
     */
    static final ThreadLocal<Object[]> DISCARD_BY = new ThreadLocal<>();

    /**
     * The player of the copy that PAYS an "unless" cost whenever it can (Fizzle's check: Quickling's "sacrifice it unless
     * you return another creature" bounces a creature when there is one, and dies only on a board where it would). Forge's
     * AI would first ask whether it wants to pay; here only whether it can. Every other payer answers as Forge's AI.
     */
    static final ThreadLocal<Player> PAY_UNLESS = new ThreadLocal<>();

    /**
     * Set by Fizzle's check: a "you may" confirm during resolution is answered YES instead of refused. The veto asks
     * whether the cast can change anything, so the cast is let do everything it may: a may taken can only show more
     * change, never less, so the answer never adds a veto that a refusal would not. Refused, the activation is not
     * judged and stands -- Garruk, Caller of Beasts' -3 with no green creature in hand was never vetoed. A choice the
     * may leads to (which card) is still refused.
     *
     * <p>*** THE OPPONENT TAKES ITS OPTIONAL TRIGGERS. *** With it, an optional trigger of any player but the caster
     * ({@link #PAY_UNLESS}) is confirmed too ({@link #confirmTrigger}): Blood Seeker's "you may have that player lose 1
     * life" on our creature entering. Refused, every cast such a trigger answers went unjudged, and the loss veto let a
     * creature be cast at 1 life into it. Taken, it shows every change the opponent's option makes, so a cast it
     * answers is judged at its busiest; such a cast is now judged at all, by both vetoes, where a refusal left it
     * standing. The caster's own optional triggers are still refused.
     */
    static final ThreadLocal<Boolean> CONFIRM_YES = ThreadLocal.withInitial(() -> false);

    /**
     * *** AN UNLESS COST ON THE COPY NEVER SPENDS THE MANA A PLANNED TRICK IS PAID WITH. *** {the copy's player, the ids
     * of the sources its trick set is assigned}, while a roll plays that set after blocks. Frost Titan's "counter it
     * unless its controller pays {2}" was paid by Forge's AI with the two lands the solver had kept for a Doom Blade,
     * and the planned Doom Blade could not be cast. Held, such a cost is paid from the player's other sources (floated
     * first, so Forge's payment takes that mana) or declined.
     */
    static final ThreadLocal<Object[]> HELD = new ThreadLocal<>();
    static final AtomicLong UNLESS_DECLINED_FOR_PLAN = new AtomicLong();
    static final AtomicLong UNLESS_PAID_AROUND_PLAN = new AtomicLong();

    @Override
    public boolean payCostToPreventEffect(forge.game.cost.Cost cost, SpellAbility sa, boolean alreadyPaid,
                                          forge.util.collect.FCollectionView<Player> allPayers) {
        ManaPlans.enterPayment();
        try {
            return payCostToPreventEffectPaying(cost, sa, alreadyPaid, allPayers);
        } finally {
            ManaPlans.exitPayment();
        }
    }

    /** {@link #payCostToPreventEffect}'s body, inside the payment mark (ManaPlans.inPayment). */
    private boolean payCostToPreventEffectPaying(forge.game.cost.Cost cost, SpellAbility sa, boolean alreadyPaid,
                                          forge.util.collect.FCollectionView<Player> allPayers) {
        final Player forced = PAY_UNLESS.get();
        if (forced != null && forced.equals(getPlayer())) {
            if (!forge.ai.ComputerUtilCost.canPayCost(cost, sa, getPlayer(), true)) {
                return false;
            }
            return new forge.game.cost.CostPayment(cost, sa).payComputerCosts(
                    new forge.ai.AiCostDecision(getPlayer(), sa, true));
        }
        final Object[] held = HELD.get();
        if (held != null && held[0] == getPlayer() && cost != null && cost.isOnlyManaCost() && cost.getTotalMana() != null) {
            final int[] need = CombatTricks.costOf(cost.getTotalMana());
            if (need != null) {
                // a target tax on a spell of the set (ward) is paid from the sources the search planned it on as well
                @SuppressWarnings("unchecked")
                final java.util.Set<Integer> taxIds = held.length > 3 && CombatTricks.taxedSpell(sa) != null
                        ? (java.util.Set<Integer>) held[3] : java.util.Set.of();
                if (!floatAroundHeld(sa, cost.getTotalMana(), held, taxIds)) {
                    UNLESS_DECLINED_FOR_PLAN.incrementAndGet();
                    return false;
                }
                UNLESS_PAID_AROUND_PLAN.incrementAndGet();
            }
        }
        try {
            return super.payCostToPreventEffect(cost, sa, alreadyPaid, allPayers);
        } finally {
            FLOATED_AROUND.remove();                       // the unless cost's float is spent
        }
    }

    /**
     * *** NOTHING ELSE IS PAID FROM A HELD SET'S MANA WITHOUT BEING NAMED. *** While our trick set is held on a copy and not
     * yet played, a mana payment for our seat that no held-set path floated around it first (our paid attack trigger,
     * our attack tax, an unless cost) is Forge's AI choosing the lands, which can take the ones the set was planned on:
     * counted in the failure book by the paying card, and Forge pays as before.
     */
    static final ThreadLocal<Boolean> FLOATED_AROUND = new ThreadLocal<>();
    static final java.util.Set<String> PAID_WHILE_HELD_PRINTED = java.util.concurrent.ConcurrentHashMap.newKeySet();

    /** Is our seat's trick set held on this copy and not yet played? */
    private boolean holding() {
        final Object[] held = HELD.get();
        return held != null && held[0] == getPlayer() && !(held.length > 2 && ((boolean[]) held[2])[0]);
    }

    /** Floats {@code due}, demanded by {@code sa}, from this player's sources outside {@code held}'s set, paid by the
     *  judge's plan among them (CombatTricks.paySet); false (nothing floated) when they cannot pay it. */
    private boolean floatAroundHeld(SpellAbility sa, forge.card.mana.ManaCost due, Object[] held) {
        return floatAroundHeld(sa, due, held, java.util.Set.of());
    }

    /** {@link #floatAroundHeld}, the held sources in {@code alsoFrom} usable too (a target tax's planned sources). */
    private boolean floatAroundHeld(SpellAbility sa, forge.card.mana.ManaCost due, Object[] held,
                                    java.util.Set<Integer> alsoFrom) {
        @SuppressWarnings("unchecked")
        final java.util.Set<Integer> ids = (java.util.Set<Integer>) held[1];
        final java.util.List<CombatTricks.Source> spare = new java.util.ArrayList<>();
        for (CombatTricks.Source s : CombatTricks.sources(getPlayer(), java.util.Set.of())) {
            if (!ids.contains(s.card().getId()) || alsoFrom.contains(s.card().getId())) {
                spare.add(s);
            }
        }
        final java.util.List<Integer> colours = new java.util.ArrayList<>();
        final java.util.List<Card> paid = CombatTricks.paySet(List.of(new CombatTricks.Use(sa, due, 1)), spare, colours);
        if (paid == null) {
            return false;
        }
        for (int i = 0; i < paid.size(); i++) {
            PaymentExecutor.floatOne(getGame(), getPlayer(), paid.get(i), colours.get(i) < 0 ? 5 : colours.get(i));
        }
        FLOATED_AROUND.set(Boolean.TRUE);
        return true;
    }

    /**
     * *** AN OPTION'S PAID ATTACK TRIGGER IS PAID AROUND ITS TRICK SET TOO. *** The combat solver reserves the trigger's
     * mana and plans the after-block tricks on the sources left; Forge's AI, paying the trigger on the copy, chose its own
     * lands: Alesha's {W/B}{W/B} took the two the planned Lightning Strike was assigned, and the strike went unpaid. While
     * a set is held, our paid attack trigger's mana is floated from the other sources first (as an unless cost's is),
     * whether the roll staged its answer or it was already on the stack when the copy was made; when they cannot pay it,
     * Forge pays as before.
     */
    private void payAttackTriggerAroundHeld(forge.card.mana.ManaCost toPay, SpellAbility sa, boolean effect) {
        final Object[] held = HELD.get();
        if (held == null || held[0] != getPlayer() || effect || sa == null || toPay == null || toPay.getCMC() == 0) {
            return;                                    // a {0} payment (a declined trigger's) takes no source
        }
        final SpellAbility root = sa.getRootAbility();
        if (root == null || root.getTrigger() == null || root.getHostCard() == null
                || root.getTrigger().getMode() != forge.game.trigger.TriggerType.Attacks
                || CombatSolver.attackTriggerCost(root.getHostCard()) == null) {
            return;
        }
        if (floatAroundHeld(sa, toPay, held)) {
            TRIGGER_PAID_AROUND_PLAN.incrementAndGet();
        } else {
            Failures.fail("RolloutController.payAttackTriggerAroundHeld",
                    "the held set's other sources cannot pay our attack trigger: Forge's AI pays it");
            if (AROUND_HELD_PRINTED.incrementAndGet() <= 30) {
                final StringBuilder spare = new StringBuilder();
                for (CombatTricks.Source s : CombatTricks.sources(getPlayer(), java.util.Set.of())) {
                    spare.append(' ').append(s.card()).append(s.tapOnly() ? "(tap-only)" : "");
                }
                System.out.println("  [around-held-unpaid] " + root.getHostCard() + " trigger cost " + toPay + " | held "
                        + held[1] + " | untapped sources:" + spare + " | answers " + TRIGGER_ANSWERS.get()
                        + LogTag.where(getGame()));
            }
        }
    }
    private static final AtomicLong AROUND_HELD_PRINTED = new AtomicLong();
    static final AtomicLong TRIGGER_PAID_AROUND_PLAN = new AtomicLong();
    static final AtomicLong TAX_PLANNED = new AtomicLong();
    private static final AtomicLong TAX_NO_PLAN_PRINTED = new AtomicLong();
    static final AtomicLong SOLVER_DISCARDS = new AtomicLong();

    @Override
    public CardCollection chooseCardsToDiscardFrom(Player player, SpellAbility sa, CardCollection cards, int min, int max) {
        final CardCollectionView fc = forcedPermanents(cards, min, max);
        if (fc != null) {
            return new CardCollection(fc);           // the resolution search's pick (TargetSearch.pickChoice: Duress)
        }
        final Object[] by = DISCARD_BY.get();
        if (by != null && player == by[2] && player == getPlayer()) {
            final List<Card> pick = HandSolver.chooseDiscard((NetAgent) by[0], getGame(), player, (Integer) by[1],
                    new java.util.ArrayList<>(cards), min, max);
            if (pick != null) {
                SOLVER_DISCARDS.incrementAndGet();
                return new CardCollection(pick);
            }
        }
        return new CardCollection(super.chooseCardsToDiscardFrom(player, sa, cards, min, max));
    }

    /** The overload an effect's discard asks (Duress: we choose from their revealed hand): the forced pick first. */
    @Override
    public CardCollection chooseCardsToDiscardFrom(Player p, SpellAbility sa, CardCollection validCards, int min,
                                                   int max, CardCollectionView visibleToChooser) {
        final CardCollectionView fc = forcedPermanents(validCards, min, max);
        if (fc != null) {
            return new CardCollection(fc);           // the resolution search's pick (TargetSearch.pickChoice)
        }
        return super.chooseCardsToDiscardFrom(p, sa, validCards, min, max, visibleToChooser);
    }

    /**
     * {host card id, answer index}: the answer the copy gives the next generic choice that card's effect asks
     * (TargetSearch.pickSpellChoice and the probe's answers, NetAgent.probeValues); consumed by that choice. Unset, the
     * copy's answer is Forge's AI, which takes the first answer where the card names no logic: Liliana of the Dark
     * Realms' -3 resolved as +X/+X on the creature it was aimed to kill.
     */
    static final ThreadLocal<int[]> FORCED_SPELL_CHOICE = new ThreadLocal<>();

    @Override
    public SpellAbility chooseSingleSpellForEffect(List<SpellAbility> spells, SpellAbility sa, String title,
                                                   Map<String, Object> params) {
        final int[] f = FORCED_SPELL_CHOICE.get();
        if (f != null && sa != null && sa.getHostCard() != null && sa.getHostCard().getId() == f[0]
                && spells != null && f[1] >= 0 && f[1] < spells.size()) {
            FORCED_SPELL_CHOICE.remove();
            return spells.get(f[1]);                     // the search's answer
        }
        return super.chooseSingleSpellForEffect(spells, sa, title, params);
    }

    /** The options picked in this copy's last generic choice: see ExternalController.committedMin. */
    private List<SpellAbility> lastGenericChoice = List.of();

    @Override
    public List<SpellAbility> chooseSpellAbilitiesForEffect(List<SpellAbility> spells, SpellAbility sa, String title,
                                                            int num, Map<String, Object> params) {
        final List<SpellAbility> chosen = super.chooseSpellAbilitiesForEffect(
                ExternalController.withoutEmptyPuts(spells, getPlayer()), sa, title, num, params);
        lastGenericChoice = chosen == null ? List.of() : List.copyOf(chosen);
        return chosen;
    }

    @Override
    public Card chooseSingleCardForZoneChange(forge.game.zone.ZoneType destination,
                                              List<forge.game.zone.ZoneType> origin, SpellAbility sa,
                                              CardCollection fetchList, forge.game.player.DelayedReveal delayedReveal,
                                              String selectPrompt, boolean isOptional, Player decider) {
        final Card c = chooseSingleCardForZoneChangeOn(destination, origin, sa, fetchList, delayedReveal, selectPrompt,
                isOptional, decider);
        if (c != null) {
            Determinization.chosenKnown(getGame(), decider, List.of(c));   // our search's card is known on the copy
        }
        return c;
    }

    private Card chooseSingleCardForZoneChangeOn(forge.game.zone.ZoneType destination,
                                                 List<forge.game.zone.ZoneType> origin, SpellAbility sa,
                                                 CardCollection fetchList, forge.game.player.DelayedReveal delayedReveal,
                                                 String selectPrompt, boolean isOptional, Player decider) {
        final CardCollectionView fc = forcedPermanents(fetchList, isOptional ? 0 : 1, 1);
        if (fc != null && fc.size() == 1) {
            return fc.get(0);                        // the resolution search's pick (TargetSearch.pickChoice)
        }
        final Integer forced = XExpand.FORCED_CHOICE.get();
        if (forced != null) {
            for (Card c : fetchList) {
                if (c.getId() == forced) {
                    return c;                        // an X line's search pick (XExpand.chainedLines: Chord of Calling)
                }
            }
        }
        return super.chooseSingleCardForZoneChange(destination, origin, sa, fetchList, delayedReveal, selectPrompt,
                isOptional && ExternalController.committedMin(sa, lastGenericChoice, 0, fetchList.size()) == 0,
                decider);
    }

    @Override
    public List<Card> chooseCardsForZoneChange(forge.game.zone.ZoneType destination,
                                               List<forge.game.zone.ZoneType> origin, SpellAbility sa,
                                               CardCollection fetchList, int min, int max,
                                               forge.game.player.DelayedReveal delayedReveal, String selectPrompt,
                                               Player decider) {
        final List<Card> cs = chooseCardsForZoneChangeOn(destination, origin, sa, fetchList, min, max, delayedReveal,
                selectPrompt, decider);
        Determinization.chosenKnown(getGame(), decider, cs);   // our search's cards are known on the copy
        return cs;
    }

    private List<Card> chooseCardsForZoneChangeOn(forge.game.zone.ZoneType destination,
                                                  List<forge.game.zone.ZoneType> origin, SpellAbility sa,
                                                  CardCollection fetchList, int min, int max,
                                                  forge.game.player.DelayedReveal delayedReveal, String selectPrompt,
                                                  Player decider) {
        final CardCollectionView fc = forcedPermanents(fetchList, min, max);
        if (fc != null) {
            return new java.util.ArrayList<>(fc);   // the resolution search's pick (TargetSearch.pickChoice)
        }
        final Integer forced = XExpand.FORCED_CHOICE.get();
        if (forced != null && max >= 1) {
            for (Card c : fetchList) {
                if (c.getId() == forced) {
                    return new java.util.ArrayList<>(List.of(c));   // an X line's search pick (XExpand.chainedLines)
                }
            }
        }
        return super.chooseCardsForZoneChange(destination, origin, sa, fetchList,
                ExternalController.committedMin(sa, lastGenericChoice, min, fetchList.size()), max, delayedReveal,
                selectPrompt, decider);
    }

    /** Whether {@code e} is, or was caused by, a refused choice: Forge wraps exceptions thrown inside a zone change. */
    static boolean refusedIn(Throwable e) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            if (t instanceof ChoiceRefused) {
                return true;
            }
            if (t.getCause() == t) {
                break;
            }
        }
        return false;
    }

    static final class ChoiceRefused extends RuntimeException {
        ChoiceRefused(String kind) {
            super(kind, null, false, false);
        }
    }

    /** Refusals on this thread, so a caller sees one even if Forge code catches the exception and carries on. */
    static final ThreadLocal<int[]> REFUSED = ThreadLocal.withInitial(() -> new int[1]);

    /** The kind and source of the last choice refused on this thread (diagnostic). */
    static final ThreadLocal<String> LAST_REFUSED = new ThreadLocal<>();

    private void counted(String kind, SpellAbility sa) {
        if (STRICT.get()) {
            REFUSED.get()[0]++;
            LAST_REFUSED.set(kind + (sa == null ? "" : " by " + sa.getApi()));
            throw new ChoiceRefused(kind);
        }
        if (xexpand) {
            XEXPAND_CHOICES.incrementAndGet();
            return;
        }
        TRIGGER_CHOICES.incrementAndGet();
        if (CHOICE_KINDS.size() < 40) {
            final String src = sa == null || sa.getHostCard() == null ? "?" : sa.getHostCard().getName();
            CHOICE_KINDS.merge(kind + " (" + src + ")", 1L, Long::sum);
        }
    }

    /**
     * Cards going to a graveyard: Forge's only ordering rule looks for a Volrath's Shapeshifter among every card in the
     * game, a walk that would build every unbuilt library of the copy. With none, Forge returns the cards as passed;
     * the same question is asked here of the built cards and the unbuilt slots' source cards.
     */
    @Override
    public forge.game.card.CardCollectionView orderMoveToZoneList(forge.game.card.CardCollectionView cards,
            forge.game.zone.ZoneType destinationZone, forge.game.spellability.SpellAbility source) {
        if (destinationZone == forge.game.zone.ZoneType.Graveyard && !cards.isEmpty()
                && !LazyLibrary.anyCardNamed(getGame(), "Volrath's Shapeshifter")) {
            return cards;
        }
        return super.orderMoveToZoneList(cards, destinationZone, source);
    }

    // ---- combat mechanics: ours, exactly as the live seat ----

    @Override
    public CardCollection orderBlockers(Card attacker, CardCollection blockers) {
        return blockers;
    }

    @Override
    public CardCollection orderBlocker(Card attacker, Card blocker, CardCollection blockers) {
        return blockers;
    }

    @Override
    public CardCollection orderAttackers(Card defender, CardCollection attackers) {
        return attackers;
    }

    @Override
    public Map<Card, Integer> assignCombatDamage(Card attacker, CardCollectionView blockers, CardCollectionView remaining,
                                                 int damageDealt, GameEntity defender, boolean overrideOrder) {
        return ExternalController.assignLethalDownOrder(attacker, blockers, damageDealt, defender);
    }

    static final AtomicLong TAX_PAID = new AtomicLong();
    static final AtomicLong TAX_UNPAID = new AtomicLong();

    /**
     * A combat tax (Oppressive Rays: can't attack or block unless its controller pays {3}) on a preset declaration:
     * the declaration was chosen, so it is paid. The solver offers only declarations whose taxes can be paid
     * together, so an unpaid one means the copy and the solver disagree about the mana.
     */
    @Override
    public boolean payCombatCost(Card c, forge.game.cost.Cost cost, SpellAbility sa, String prompt) {
        ManaPlans.enterPayment();
        try {
            return payCombatCostPaying(c, cost, sa, prompt);
        } finally {
            ManaPlans.exitPayment();
        }
    }

    /** {@link #payCombatCost}'s body, inside the payment mark (ManaPlans.inPayment). */
    private boolean payCombatCostPaying(Card c, forge.game.cost.Cost cost, SpellAbility sa, String prompt) {
        // *** OUR ATTACK TAX IS PAID BY THE JUDGE'S PLAN, AS LIVE (ExternalController.payWithOurSolvers). *** The
        // attack is ours; which sources pay its tax is the judge's, from the sources a held trick set does not use. The
        // plan's mana floats first, so Forge's payment only spends that pool. Never Forge's AI choosing the lands.
        if (c != null && getPlayer().equals(c.getController()) && cost != null && cost.getTotalMana() != null
                && !cost.getTotalMana().isNoCost()) {
            final Object[] held = HELD.get();
            final Object[] around = held != null && held[0] == getPlayer() ? held
                    : new Object[]{getPlayer(), java.util.Set.<Integer>of()};
            if (floatAroundHeld(sa, cost.getTotalMana(), around)) {
                TAX_PLANNED.incrementAndGet();
            } else {
                Failures.fail("RolloutController.taxNoPlan", "no judged plan pays our attack tax on the copy");
                if (TAX_NO_PLAN_PRINTED.incrementAndGet() <= 30) {
                    System.out.println("  [tax-noplan] " + c + " tax " + cost.toSimpleString() + " | held "
                            + around[1] + LogTag.where(getGame()));
                }
            }
        }
        final boolean paid = super.payCombatCost(c, cost, sa, prompt);
        FLOATED_AROUND.remove();                           // the tax's float is spent: it excuses no later payment
        if (xexpand) {
            return paid;
        }
        (paid ? TAX_PAID : TAX_UNPAID).incrementAndGet();
        if (!paid && TAX_UNPAID.get() <= 5) {
            System.out.printf("ROLL TAX UNPAID: %s#%d cost %s; untapped lands %d, canPayCost %s%n", c.getName(), c.getId(),
                    cost.toSimpleString(), c.getController().getCardsIn(forge.game.zone.ZoneType.Battlefield).stream()
                            .filter(x -> x.isLand() && !x.isTapped()).count(),
                    forge.ai.ComputerUtilCost.canPayCost(sa, c.getController(), false));
        }
        return paid;
    }

    @Override
    public List<Card> exertAttackers(List<Card> attackers) {
        return Collections.emptyList();
    }

    @Override
    public List<Card> enlistAttackers(List<Card> attackers) {
        return Collections.emptyList();
    }

    // ---- choices triggers and effects ask for: counted (Forge AI answers, for now) ----

    @Override
    public boolean chooseTargetsFor(SpellAbility currentAbility) {
        // the attack option being valued aims its creatures' attack triggers (CombatSolver.optionTrig): that target
        if (currentAbility != null && currentAbility.getTargets().isEmpty()) {
            final forge.game.GameEntity t = stagedTriggerTarget(currentAbility);
            if (t != null) {
                aimAt(currentAbility, t);
                STAGED_TARGETS.incrementAndGet();
                return currentAbility.isTargetNumberValid();
            }
        }
        counted("targets", currentAbility);
        return super.chooseTargetsFor(currentAbility);
    }

    /**
     * *** A COPY'S ATTACK TRIGGER TAKES THE OPTION'S TARGET. *** Forge's AI puts a trigger on the stack through its own
     * targeting (doTrigger), which never asks chooseTargetsFor: an attack trigger with a staged target is aimed here and
     * played as the live controller plays one (ExternalController.prepareTrigger), any other through Forge's AI.
     */
    @Override
    public void orderAndPlaySimultaneousSa(List<SpellAbility> activePlayerSAs) {
        if (TRIGGER_TARGETS.get() == null && ETB_TARGETS.get() == null) {
            super.orderAndPlaySimultaneousSa(activePlayerSAs);
            return;
        }
        for (final SpellAbility sa : orderSimultaneousSa(activePlayerSAs)) {
            if (sa.isTrigger() && !sa.isCopied() && aimStaged(sa)) {
                forge.ai.ComputerUtil.playStack(sa, getPlayer(), getGame());
            } else {
                super.orderAndPlaySimultaneousSa(new java.util.ArrayList<>(List.of(sa)));
            }
        }
    }

    @Override
    public boolean playTrigger(Card host, WrappedAbility wrapperAbility, boolean isMandatory) {
        if (aimStaged(wrapperAbility)) {
            return forge.ai.ComputerUtil.playNoStack(wrapperAbility.getActivatingPlayer(), wrapperAbility, getGame(), true);
        }
        return super.playTrigger(host, wrapperAbility, isMandatory);
    }

    /**
     * The staged target of trigger {@code sa}, still legal: an attack trigger's from the valued attack option
     * ({@link #TRIGGER_TARGETS}), an enters trigger's or a "when you do" trigger's from the trick cast for it
     * ({@link #ETB_TARGETS}); null otherwise.
     */
    private static GameEntity stagedTriggerTarget(SpellAbility sa) {
        if (sa == null || sa.getHostCard() == null || sa.getTrigger() == null || sa.getTargetRestrictions() == null) {
            return null;
        }
        final forge.game.trigger.TriggerType mode = sa.getTrigger().getMode();
        final Map<Integer, Integer> aims = mode == forge.game.trigger.TriggerType.Attacks
                || mode == forge.game.trigger.TriggerType.AttackersDeclared ? TRIGGER_TARGETS.get()
                : mode == forge.game.trigger.TriggerType.ChangesZone || mode == forge.game.trigger.TriggerType.Immediate
                ? ETB_TARGETS.get() : null;
        final Integer want = aims == null ? null : aims.get(sa.getHostCard().getId());
        final GameEntity t = want == null ? null : entityOf(sa.getHostCard().getGame(), want);
        return t != null && ExternalDecisionSupport.filterTargetCandidates(sa, sa.getTargetRestrictions()).contains(t)
                ? t : null;
    }

    /**
     * By the trick's host card id on this copy: the creature id its enters trigger aims at (CombatRollout.playTricks sets
     * it around the cast of a trick read by its enters trigger, CombatTricks.etbEntry).
     */
    static final ThreadLocal<Map<Integer, Integer>> ETB_TARGETS = new ThreadLocal<>();

    /** Aims {@code sa} at its staged target ({@link #stagedTriggerTarget}); true if aimed. */
    private static boolean aimStaged(SpellAbility sa) {
        final GameEntity t = stagedTriggerTarget(sa);
        if (t == null) {
            return false;
        }
        ExternalController.resetAllTargets(sa);
        aimAt(sa, t);
        STAGED_TARGETS.incrementAndGet();
        return sa.isTargetNumberValid();
    }

    /**
     * *** A STAGED TARGET, DIVISION INCLUDED. *** {@code t} added as {@code sa}'s target; damage divided as its caster
     * chooses (Inferno Titan's 3 among one, two or three targets) goes all to it, the one target the search aimed: added
     * without its amount, the ability resolves with none and throws. Every staged aim -- live and on copies -- goes here.
     */
    static void aimAt(SpellAbility sa, GameEntity t) {
        sa.getTargets().add(t);
        if (sa.isDividedAsYouChoose() && sa.getStillToDivide() > 0) {
            sa.addDividedAllocation(t, sa.getStillToDivide());
        }
    }

    /** By attacker id: the target the valued attack option gives its creature's attack trigger on this copy. */
    static final ThreadLocal<Map<Integer, Integer>> TRIGGER_TARGETS = new ThreadLocal<>();
    static final java.util.concurrent.atomic.AtomicLong STAGED_TARGETS = new java.util.concurrent.atomic.AtomicLong();

    /** A target key (CombatSolver.entityKey) on {@code g}: a card by id, a player by seat. */
    static forge.game.GameEntity entityOf(forge.game.Game g, int key) {
        if (key < 0) {
            final int seat = -key - 1;
            return seat < g.getRegisteredPlayers().size() ? g.getRegisteredPlayers().get(seat) : null;
        }
        return g.findById(key);
    }

    @Override
    public boolean confirmTrigger(WrappedAbility wrapper) {
        final Boolean staged = stagedAttackTrigger(TRIGGER_ANSWERS.get(), wrapper);
        if (staged != null) {
            STAGED_TRIGGERS.incrementAndGet();
            if (staged) {
                applyStagedX(TRIGGER_X.get(), wrapper);
            }
            return staged;
        }
        if (CONFIRM_YES.get() && PAY_UNLESS.get() != null && !PAY_UNLESS.get().equals(triggerController(wrapper))) {
            return true;                               // the opponent takes its "may" (CONFIRM_YES)
        }
        counted("confirm trigger", wrapper);
        return super.confirmTrigger(wrapper);
    }

    /** Who controls this trigger: its activating player, else its host's controller; null when neither is known. */
    private static Player triggerController(WrappedAbility wrapper) {
        if (wrapper.getActivatingPlayer() != null) {
            return wrapper.getActivatingPlayer();
        }
        return wrapper.getHostCard() == null ? null : wrapper.getHostCard().getController();
    }

    /** By card id: the answer the valued attack option gives its creatures' optional attack triggers on this copy. */
    static final ThreadLocal<Map<Integer, Boolean>> TRIGGER_ANSWERS = new ThreadLocal<>();

    /**
     * The cards a copy's next card choice takes -- a sacrifice, a destroy, a zone change, cards for an effect, a single
     * card (TargetSearch.pickChoice: the candidate being priced) -- by card id; consumed by that choice. Null: the copy
     * decides as Forge's AI.
     */
    static final ThreadLocal<java.util.Set<Integer>> FORCED_CARDS = new ThreadLocal<>();

    /** The forced choice among {@code valid}, if one is staged and every card of it is offered; consumes it. */
    private static CardCollectionView forcedPermanents(Iterable<Card> valid, int min, int max) {
        final java.util.Set<Integer> want = FORCED_CARDS.get();
        if (want == null) {
            return null;
        }
        FORCED_CARDS.remove();
        final CardCollection out = new CardCollection();
        for (Card c : valid) {
            if (want.contains(c.getId())) {
                out.add(c);
            }
        }
        return out.size() == want.size() && out.size() >= min && out.size() <= max ? out : null;
    }

    @Override
    public CardCollectionView choosePermanentsToSacrifice(SpellAbility sa, int min, int max, CardCollectionView valid,
                                                          String message) {
        final CardCollectionView f = forcedPermanents(valid, min, max);
        return f != null ? f : super.choosePermanentsToSacrifice(sa, min, max, valid, message);
    }

    @Override
    public CardCollectionView choosePermanentsToDestroy(SpellAbility sa, int min, int max, CardCollectionView valid,
                                                        String message) {
        final CardCollectionView f = forcedPermanents(valid, min, max);
        return f != null ? f : super.choosePermanentsToDestroy(sa, min, max, valid, message);
    }
    /** By card id: the X a paid X attack trigger is paid at on this copy (CombatSolver.triggerUses). */
    static final ThreadLocal<Map<Integer, Integer>> TRIGGER_X = new ThreadLocal<>();

    /**
     * A paid X attack trigger is paid at the search's X: set on its ability before Forge pays it, so neither the amount
     * nor the payment's size is Forge's AI's. A paid X trigger with no staged X is counted.
     */
    static void applyStagedX(Map<Integer, Integer> xs, forge.game.spellability.SpellAbility wrapper) {
        final forge.game.spellability.SpellAbility sa = wrapper instanceof WrappedAbility w ? w.getWrappedAbility()
                : wrapper;
        if (sa == null || sa.getPayCosts() == null || sa.getPayCosts().getTotalMana() == null
                || sa.getPayCosts().getTotalMana().countX() == 0) {
            return;
        }
        final Integer x = xs == null || wrapper.getHostCard() == null ? null : xs.get(wrapper.getHostCard().getId());
        if (x == null) {
            Failures.fail("RolloutController.triggerXUnstaged", "a paid X attack trigger with no X staged");
            return;
        }
        sa.setXManaCostPaid(x);
    }
    static final java.util.concurrent.atomic.AtomicLong STAGED_TRIGGERS = new java.util.concurrent.atomic.AtomicLong();

    /** {@code answers}' entry for the attack trigger {@code wrapper} wraps, or null when none is staged for it. */
    static Boolean stagedAttackTrigger(Map<Integer, Boolean> answers, SpellAbility wrapper) {
        if (answers == null || wrapper == null || wrapper.getHostCard() == null || wrapper.getTrigger() == null
                || wrapper.getTrigger().getMode() != forge.game.trigger.TriggerType.Attacks) {
            return null;
        }
        return answers.get(wrapper.getHostCard().getId());
    }

    @Override
    public <T extends GameEntity> T chooseSingleEntityForEffect(forge.util.collect.FCollectionView<T> optionList,
            forge.game.player.DelayedReveal delayedReveal, SpellAbility sa, String title, boolean isOptional,
            Player targetedPlayer, Map<String, Object> params) {
        if (FORCED_CARDS.get() != null) {
            final java.util.List<Card> cards = new java.util.ArrayList<>();
            for (T o : optionList) {
                if (o instanceof Card c) {
                    cards.add(c);
                }
            }
            final CardCollectionView fc = forcedPermanents(cards, isOptional ? 0 : 1, 1);
            if (fc != null && fc.size() == 1) {
                for (T o : optionList) {
                    if (o == fc.get(0)) {
                        return o;                    // the resolution search's pick (TargetSearch.pickChoice)
                    }
                }
            }
        }
        // One mandatory option is no choice: an aura or equipment is attached by "choosing" among its targets, a list
        // of one. Refusing it under STRICT would leave every aura unvalued. Only under STRICT, so every other copy
        // still asks Forge's AI exactly as before (its answer path may draw from the game's RNG).
        if (STRICT.get() && !isOptional && optionList.size() == 1 && delayedReveal == null) {
            return optionList.get(0);
        }
        final Integer forced = XExpand.FORCED_CHOICE.get();
        if (forced != null) {
            for (T o : optionList) {
                if (o instanceof Card c && c.getId() == forced) {
                    return o;                // an X line's chained choice (XExpand.chainedLines)
                }
            }
        }
        counted("choose entity", sa);
        return ExternalController.azRealChoice(optionList, super.chooseSingleEntityForEffect(optionList, delayedReveal,
                sa, title, isOptional, targetedPlayer, params), isOptional);
    }

    @Override
    public <T extends GameEntity> List<T> chooseEntitiesForEffect(forge.util.collect.FCollectionView<T> optionList,
            int min, int max, forge.game.player.DelayedReveal delayedReveal, SpellAbility sa, String title,
            Player targetedPlayer, Map<String, Object> params) {
        if (FORCED_CARDS.get() != null) {
            final java.util.List<Card> cards = new java.util.ArrayList<>();
            for (T o : optionList) {
                if (o instanceof Card c) {
                    cards.add(c);
                }
            }
            final CardCollectionView fc = forcedPermanents(cards, min, max);
            if (fc != null) {
                final List<T> out = new java.util.ArrayList<>();
                for (T o : optionList) {
                    if (o instanceof Card c && fc.contains(c)) {
                        out.add(o);                  // the resolution search's pick (TargetSearch.pickChoice)
                    }
                }
                return out;
            }
        }
        return super.chooseEntitiesForEffect(optionList, min, max, delayedReveal, sa, title, targetedPlayer, params);
    }

    @Override
    public CardCollectionView chooseCardsForEffect(CardCollectionView sourceList, SpellAbility sa, String title,
                                                   int min, int max, boolean isOptional, Map<String, Object> params) {
        final CardCollectionView fc = forcedPermanents(sourceList, min, max);
        if (fc != null) {
            return fc;                               // the resolution search's pick (TargetSearch.pickChoice)
        }
        final Integer forced = XExpand.FORCED_CHOICE.get();
        if (forced != null && max >= 1) {
            for (Card c : sourceList) {
                if (c.getId() == forced) {
                    return new CardCollection(c);   // an X line's chained choice (XExpand.chainedLines)
                }
            }
        }
        counted("choose cards", sa);
        return super.chooseCardsForEffect(sourceList, sa, title, min, max, isOptional, params);
    }

    @Override
    public String chooseSomeType(String kind, SpellAbility sa, java.util.Collection<String> validTypes,
                                 boolean isOptional) {
        // the type being priced on this copy (TargetSearch.pickType: FORCED_TYPE), consumed by this choice
        final String want = FORCED_TYPE.get();
        if (want != null && validTypes != null && validTypes.contains(want)) {
            FORCED_TYPE.remove();
            return want;
        }
        return super.chooseSomeType(kind, sa, validTypes, isOptional);
    }

    @Override
    public boolean confirmAction(SpellAbility sa, forge.game.player.PlayerActionConfirmMode mode, String message,
                                 List<String> options, Card cardToShow, Map<String, Object> params) {
        if (CONFIRM_YES.get()) {
            return true;
        }
        counted("confirm action", sa);
        return super.confirmAction(sa, mode, message, options, cardToShow, params);
    }

    static String report() {
        if (TRIGGER_CHOICES.get() == 0) {
            return "      choices inside rollouts (triggers/effects, answered by Forge AI for now): 0"
                    + System.lineSeparator();
        }
        final StringBuilder sb = new StringBuilder(String.format(
                "      choices inside rollouts (triggers/effects, answered by Forge AI for now): %,d:",
                TRIGGER_CHOICES.get()));
        CHOICE_KINDS.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue(), a.getValue())).limit(12)
                .forEach(e -> sb.append(' ').append(e.getKey()).append(" x").append(e.getValue()).append(';'));
        return sb.append(System.lineSeparator()).toString();
    }

    /**
     * *** A COPY CONVOKES AND IMPROVISES WHEN ITS OTHER MANA FALLS SHORT. *** Forge's AI never convokes on its own turn
     * before attacking (PlayerControllerAi: "AI needs to learn how to use Convoke") and never taps a creature that has
     * a mana ability for it, so a convoke cast our seat's plans make legal -- Stoke the Flames paid by lands and
     * creatures -- failed to pay on every lookahead copy, and the line was valued as unplayable. Forge's answer stands
     * when it taps anything; otherwise the copy taps as many of its other untapped creatures or artifacts as the cost
     * exceeds the mana it can make, coloured pips first (Forge's own assignment).
     */
    @Override
    public Map<Card, forge.card.mana.ManaCostShard> chooseCardsForConvokeOrImprovise(SpellAbility sa,
            forge.card.mana.ManaCost manaCost, CardCollectionView untappedCards, boolean artifacts, boolean creatures,
            Integer maxReduction) {
        // *** THE PLANNER READS THE COST BEFORE CONVOKE, ON A COPY AS LIVE. *** Answered here while it reads (ManaPlans
        // .PLANNING), the cost it planned was already reduced by a creature it then left out of the plan; the plan's
        // empty convoke set answered the payment's own question, the reduction was gone, and the lands fell short.
        if (ManaPlans.PLANNING.get()) {
            return new java.util.HashMap<>();
        }
        final int[] stagedNow = COPY_TAPS.get();
        final Map<Card, forge.card.mana.ManaCostShard> r = convokeWhenShort(sa, manaCost, untappedCards, artifacts,
                creatures, maxReduction,
                super.chooseCardsForConvokeOrImprovise(sa, manaCost, untappedCards, artifacts, creatures, maxReduction));
        if (ExternalController.traceCast()) {
            final StringBuilder un = new StringBuilder();
            if (untappedCards != null) {
                for (Card c : untappedCards) {
                    un.append(' ').append(c.getName()).append('#').append(c.getId());
                }
            }
            final StringBuilder st = new StringBuilder();
            if (stagedNow != null) {
                for (int id : stagedNow) {
                    final Card c = getGame() == null ? null : getGame().findById(id);
                    st.append(' ').append(c == null ? "?" : c.getName()).append('#').append(id);
                }
            }
            System.out.println("  [convoke] RolloutController cost=" + manaCost + " untapped=" + un + " staged="
                    + (stagedNow == null ? "none" : "[" + st + " ]") + " answer=" + (r == null ? "null" : r.keySet())
                    + LogTag.where(getGame()));
        }
        return r;
    }

    /** Delve: none while our planner reads a cost (ManaPlans.PLANNING), as on our live seat: the planner pays delve
     *  itself, and a cost already reduced by Forge's pick would be planned short. Otherwise Forge's AI's pick. */
    @Override
    public CardCollectionView chooseCardsToDelve(int genericAmount, forge.game.card.CardCollection grave) {
        if (ManaPlans.PLANNING.get()) {
            return new forge.game.card.CardCollection();
        }
        return super.chooseCardsToDelve(genericAmount, grave);
    }

    /** {@code forgeAnswer} when it taps anything; otherwise the cards that cover what the payer's other mana cannot
     *  (see above). Shared by our seat's controller, whose copy payments reach this question outside a live payment. */
    /** The convoke and improvise taps of the plan a lookahead copy's cast is paid with (the judge's, judgeOnCopy), set by
     *  the probe around that cast; their symbols are Forge's own assignment for that set. */
    static final ThreadLocal<int[]> COPY_TAPS = new ThreadLocal<>();
    /** The plan a lookahead copy's cast is paid with, for its phyrexian and {2/X} choices (life paid, cost rewritten),
     *  as ExternalController.payManaCost applies a live plan's. */
    static final ThreadLocal<ManaPlans.Commitment> COPY_PLAN = new ThreadLocal<>();

    /**
     * *** A COPY'S CAST THAT ADDS ITS OWN COSTS IS PLANNED WHEN IT PAYS, FROM THE ABILITY AS CAST. *** Multikicker and its
     * kin are added to a new ability inside Forge's cast path, after the probe could plan: Wolfbriar Elemental kicked once
     * was planned unkicked and failed for the {G} ({@link ManaPlans#castAddsCosts}). The id of the card whose spell the
     * probe casts: its payment plans and floats here, as the live seat's payManaCost does; {@link #COPY_FLOAT_FAILED}
     * reports a plan that did not float. Only those casts: a convoke spell's creatures are picked before payment, so it
     * keeps the plan made before the cast.
     */
    static final ThreadLocal<Integer> COPY_PLAN_AT_PAY = new ThreadLocal<>();
    static final ThreadLocal<Boolean> COPY_FLOAT_FAILED = new ThreadLocal<>();

    /** A plan's mana activation asking for its colour on a copy (Nykthos's devotion, an any-colour source): the plan's
     *  staged colour, as our seat's live controller answers it; Forge's AI answer otherwise. */
    /**
     * The colour a copy's next colour choice takes -- a colour chosen as an effect resolves (Brave the Elements), a
     * protection colour (Stave Off) -- as a colour mask; consumed by that choice. Set by TargetSearch.pickColor (the
     * candidate being priced) and by CombatRollout.playTricks (the colour a protection trick was modelled with).
     */
    static final ThreadLocal<Byte> FORCED_COLOR = new ThreadLocal<>();

    /** The type a copy's next type choice takes (a creature type chosen as a permanent enters: Obelisk of Urd); consumed
     *  by that choice. Set by TargetSearch.pickType, the candidate being priced. */
    static final ThreadLocal<String> FORCED_TYPE = new ThreadLocal<>();

    /** The mode a copy's next modal cast takes (a combat trick's planned mode: Fortify's +0/+2), matched by its
     *  description; consumed by that choice (CombatRollout.playTricks). */
    static final ThreadLocal<String> FORCED_MODE = new ThreadLocal<>();

    @Override
    public List<forge.game.spellability.AbilitySub> chooseModeForAbility(SpellAbility sa,
            List<forge.game.spellability.AbilitySub> options, int min, int max, boolean allowRepeat) {
        final String want = FORCED_MODE.get();
        if (want != null && options != null) {
            for (forge.game.spellability.AbilitySub o : options) {
                if (want.equals(o.getDescription())) {
                    FORCED_MODE.remove();
                    return new java.util.ArrayList<>(List.of(o));
                }
            }
        }
        return super.chooseModeForAbility(sa, options, min, max, allowRepeat);
    }

    /** The protection colour {@link #FORCED_COLOR} stages, when it is offered; consumes it. */
    @Override
    public String chooseProtectionType(SpellAbility sa, List<String> choices) {
        final Byte f = FORCED_COLOR.get();
        if (f != null && choices != null) {
            for (String c : choices) {
                try {
                    if (forge.card.MagicColor.fromName(c) == f) {
                        FORCED_COLOR.remove();
                        return c;
                    }
                } catch (RuntimeException e) {
                    Failures.expected("RolloutController.chooseProtectionType.notAColour", e);
                }
            }
        }
        return super.chooseProtectionType(sa, choices);
    }

    @Override
    public byte chooseColor(String message, SpellAbility sa, forge.card.ColorSet colors) {
        final byte ans = chooseColorTraced(message, sa, colors);
        if (ExternalController.AZ_TRACE_CAST) {
            System.out.println("  [copy-colour] " + (sa == null ? "?" : sa.getHostCard()) + " '" + sa + "' staged "
                    + PaymentExecutor.STAGED_COLOR.get() + " forced " + FORCED_COLOR.get() + " menu " + colors
                    + " -> " + ans + (sa == null ? "" : LogTag.where(sa.getHostCard().getGame())));
        }
        return ans;
    }

    private byte chooseColorTraced(String message, SpellAbility sa, forge.card.ColorSet colors) {
        final Byte f = FORCED_COLOR.get();
        if (f != null && colors != null && colors.hasAnyColor(f)) {
            FORCED_COLOR.remove();
            return f;                                    // the colour search's candidate (TargetSearch.pickColor)
        }
        final Byte staged = PaymentExecutor.STAGED_COLOR.get();
        if (staged != null && staged != 0 && colors != null && colors.hasAnyColor(staged)) {
            return (byte) (staged & colors.getColor());
        }
        return super.chooseColor(message, sa, colors);
    }

    @Override
    public forge.card.ColorSet chooseColors(String message, SpellAbility sa, int min, int max, forge.card.ColorSet options) {
        final Byte f = FORCED_COLOR.get();
        if (f != null && min <= 1 && max >= 1 && options != null && options.hasAnyColor(f)) {
            FORCED_COLOR.remove();
            return forge.card.ColorSet.fromMask(f);      // the colour search's candidate (Brave the Elements' colour)
        }
        final Byte staged = PaymentExecutor.STAGED_COLOR.get();
        if (staged != null && staged != 0 && min <= 1 && max >= 1 && options != null && options.hasAnyColor(staged)) {
            return forge.card.ColorSet.fromMask(staged & options.getColor());
        }
        return super.chooseColors(message, sa, min, max, options);
    }

    @Override
    public boolean payManaCost(forge.card.mana.ManaCost toPay, forge.game.cost.CostPartMana costPartMana,
                               SpellAbility sa, String prompt, forge.game.mana.ManaConversionMatrix matrix,
                               boolean effect) {
        ManaPlans.enterPayment();
        try {
            return payManaCostPaying(toPay, costPartMana, sa, prompt, matrix, effect);
        } finally {
            ManaPlans.exitPayment();
        }
    }

    /** {@link #payManaCost}'s body, inside the payment mark (ManaPlans.inPayment). */
    private boolean payManaCostPaying(forge.card.mana.ManaCost toPay, forge.game.cost.CostPartMana costPartMana,
                               SpellAbility sa, String prompt, forge.game.mana.ManaConversionMatrix matrix,
                               boolean effect) {
        payAttackTriggerAroundHeld(toPay, sa, effect);
        final Integer atPay = COPY_PLAN_AT_PAY.get();
        if (atPay != null && !effect && sa != null && !sa.isManaAbility() && sa.getHostCard() != null
                && sa.getHostCard().getId() == atPay) {
            COPY_PLAN_AT_PAY.remove();
            final Player me = sa.getActivatingPlayer();
            final ManaPlans.Commitment p = live == null ? null : live.judgeOnCopy(sa, me);
            if (p != null && p.acts()) {
                COPY_TAPS.set(p.convokeIds);
                COPY_PLAN.set(p);
                if (p.cardIds.length > 0 && !PaymentExecutor.floatPlan(me.getGame(), me, p)) {
                    COPY_FLOAT_FAILED.set(Boolean.TRUE);
                }
            }
        }
        final ManaPlans.Commitment plan = COPY_PLAN.get();
        if (ExternalController.traceCast() && plan != null) {
            System.out.println("  [copyplan] payManaCost " + sa + " effect=" + effect + " choices=" + plan.choices()
                    + " toPay=" + toPay + " plan " + java.util.Arrays.toString(plan.names) + " life " + plan.lifeToPay());
        }
        final boolean floated = Boolean.TRUE.equals(FLOATED_AROUND.get());
        FLOATED_AROUND.remove();
        if (!floated && plan == null && atPay == null && !effect && sa != null && !sa.isManaAbility() && toPay != null
                && toPay.getCMC() > 0 && holding()) {
            final String who = sa.getHostCard() == null ? "?" : sa.getHostCard().getName();
            Failures.fail("RolloutController.paidWhileHeld", "Forge's AI pays " + toPay + " for " + who
                    + " while our trick set is held");
            if (PAID_WHILE_HELD_PRINTED.size() < 30 && PAID_WHILE_HELD_PRINTED.add(who)) {
                System.out.println("  [paid-while-held] " + who + " pays " + toPay + " | " + sa + " | held " + HELD.get()[1]
                        + LogTag.where(getGame()));
            }
        }
        // only the cost that has the plan's choice pips: the plan's own mana activations pay through here first
        final forge.card.mana.ManaCost assigned = plan == null || effect ? null : plan.assign(toPay);
        if (assigned != null) {
            COPY_PLAN.remove();
            {
                final Player me = sa.getActivatingPlayer();
                final int life = plan.lifeToPay();
                if (life > 0 && me.canPayLife(life, false, sa)) {
                    me.payLife(life, sa, false);
                    sa.setSpendPhyrexianMana(true);
                }
                toPay = assigned;
            }
        }
        return super.payManaCost(toPay, costPartMana, sa, prompt, matrix, effect);
    }

    static Map<Card, forge.card.mana.ManaCostShard> convokeWhenShort(SpellAbility sa, forge.card.mana.ManaCost manaCost,
            CardCollectionView untappedCards, boolean artifacts, boolean creatures, Integer maxReduction,
            Map<Card, forge.card.mana.ManaCostShard> forgeAnswer) {
        final int[] staged = COPY_TAPS.get();
        if (staged != null && untappedCards != null) {
            COPY_TAPS.remove();
            final List<Card> picked = new java.util.ArrayList<>();
            for (int id : staged) {
                for (Card c : untappedCards) {
                    if (c.getId() == id) {
                        picked.add(c);
                    }
                }
            }
            COPY_CONVOKES.incrementAndGet();
            return picked.isEmpty() ? new java.util.HashMap<>()
                    : forge.ai.ComputerUtilMana.getConvokeOrImproviseFromList(manaCost, picked, artifacts, creatures);
        }
        if ((forgeAnswer != null && !forgeAnswer.isEmpty()) || untappedCards == null || untappedCards.isEmpty()) {
            return forgeAnswer;
        }
        // the planner's own payment when it has one: it covers colours as well as the total
        final Map<Card, forge.card.mana.ManaCostShard> planned = ManaPlans.planTaps(sa, sa.getActivatingPlayer(), manaCost);
        if (planned != null) {
            final Map<Card, forge.card.mana.ManaCostShard> ok = new java.util.LinkedHashMap<>();
            for (Map.Entry<Card, forge.card.mana.ManaCostShard> e : planned.entrySet()) {
                if (untappedCards.contains(e.getKey())) {
                    ok.put(e.getKey(), e.getValue());
                }
            }
            if (ok.size() == planned.size()) {
                COPY_CONVOKES.incrementAndGet();
                return ok;
            }
        }
        try {
            final Player me = sa.getActivatingPlayer();
            int mana = me.getManaPool().totalMana();
            final java.util.Set<Card> sources = new java.util.HashSet<>();
            for (ManaPlans.Source s : ManaPlans.payableSources(me)) {
                mana += s.amount;
                sources.add(s.card);
            }
            int shortBy = manaCost.getCMC() - mana;
            if (maxReduction != null) {
                shortBy = Math.min(shortBy, maxReduction);
            }
            if (shortBy <= 0) {
                return forgeAnswer;
            }
            final List<Card> list = new java.util.ArrayList<>();
            for (Card c : untappedCards) {
                if (!sources.contains(c)) {
                    list.add(c);
                }
            }
            final Map<Card, forge.card.mana.ManaCostShard> all =
                    forge.ai.ComputerUtilMana.getConvokeOrImproviseFromList(manaCost, list, artifacts, creatures);
            final Map<Card, forge.card.mana.ManaCostShard> out = new java.util.LinkedHashMap<>();
            for (Map.Entry<Card, forge.card.mana.ManaCostShard> e : all.entrySet()) {
                if (out.size() < shortBy && e.getValue() != forge.card.mana.ManaCostShard.GENERIC) {
                    out.put(e.getKey(), e.getValue());
                }
            }
            for (Map.Entry<Card, forge.card.mana.ManaCostShard> e : all.entrySet()) {
                if (out.size() < shortBy && e.getValue() == forge.card.mana.ManaCostShard.GENERIC) {
                    out.put(e.getKey(), e.getValue());
                }
            }
            COPY_CONVOKES.incrementAndGet();
            return out;
        } catch (RuntimeException e) {
            Failures.fail("RolloutController.convokeWhenShort", e);
            return forgeAnswer;
        }
    }

    static final AtomicLong COPY_CONVOKES = new AtomicLong();
}
